"""torch.compile on a booted bridge: one graph, same outputs, hooks still fire."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch._dynamo
from transformers import AutoConfig, AutoModelForCausalLM

from transformer_lens.conversion_utils.conversion_steps import AttentionAutoConversion
from transformer_lens.model_bridge import TransformerBridge

TINY = dict(
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    intermediate_size=64,
    vocab_size=100,
    max_position_embeddings=64,
)
# (model_type, extra config, name boot uses for its tokenizer)
ARCHS = {
    "qwen2": ({"num_key_value_heads": 2}, "Qwen/Qwen2-0.5B"),
    "llama": ({"num_key_value_heads": 2}, "Qwen/Qwen2-0.5B"),
    "gpt2": ({"n_embd": 32, "n_layer": 2, "n_head": 4, "n_positions": 64}, "gpt2"),
    "mixtral": ({"num_key_value_heads": 2, "num_local_experts": 4}, "Qwen/Qwen2-0.5B"),
}


def _hf_model(model_type: str, **config_overrides) -> torch.nn.Module:
    extra, _ = ARCHS[model_type]
    cfg = AutoConfig.for_model(model_type, **{**TINY, **extra, **config_overrides})
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg).eval()


def _bridge(model_type: str, **config_overrides) -> TransformerBridge:
    hf_model = _hf_model(model_type, **config_overrides)
    return TransformerBridge.boot_transformers(
        ARCHS[model_type][1], hf_model=hf_model, device="cpu"
    )


def _graph_breaks(model: torch.nn.Module) -> int:
    torch._dynamo.reset()
    with torch.no_grad():
        return torch._dynamo.explain(model)(TOKENS).graph_break_count


@pytest.fixture(autouse=True)
def _reset_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


TOKENS = torch.tensor([[1, 5, 9, 2, 7, 3]])


# Compared against the same model unbridged rather than against 0, so a graph break that a
# transformers release adds to the HF model itself doesn't fail this test.
@pytest.mark.parametrize("model_type", list(ARCHS))
def test_first_forward_has_no_more_graph_breaks_than_hf(model_type):
    bridge = _bridge(model_type)
    assert _graph_breaks(bridge.original_model) <= _graph_breaks(_hf_model(model_type))


def test_first_forward_with_output_attentions_has_no_more_graph_breaks_than_hf():
    # Booting by name sets output_attentions, so transformers takes a lock on the first
    # forward to install its output-capturing hooks unless the bridge installed them already
    bridge = _bridge("qwen2", output_attentions=True)
    assert _graph_breaks(bridge.original_model) <= _graph_breaks(_hf_model("qwen2"))


def test_compiled_logits_hooks_and_cache_match_eager():
    bridge = _bridge("qwen2")
    with torch.no_grad():
        eager_logits = bridge(TOKENS)
        _, eager_cache = bridge.run_with_cache(TOKENS)
        # The HF model is what generate() compiles; the bridge's own forward wraps it.
        bridge.original_model.compile(backend="aot_eager")
        torch.testing.assert_close(bridge(TOKENS), eager_logits)

        bridge.blocks[0].hook_out.add_hook(lambda t, hook: torch.zeros_like(t))
        hooked = bridge(TOKENS)
        assert not torch.allclose(hooked, eager_logits)
        bridge.reset_hooks()
        torch.testing.assert_close(bridge(TOKENS), eager_logits)

        _, cache = bridge.run_with_cache(TOKENS)
    assert set(cache.keys()) == set(eager_cache.keys())
    for name in eager_cache.keys():
        torch.testing.assert_close(cache[name], eager_cache[name])


@pytest.mark.parametrize("model_type", ["llama", "qwen2"])
def test_compatibility_mode_compiles_and_matches_eager(model_type):
    # Processed weights send the gated MLP through the bridge's own forward, not HF's
    bridge = _bridge(model_type)
    bridge.enable_compatibility_mode()
    assert _graph_breaks(bridge.original_model) <= _graph_breaks(_hf_model(model_type))
    with torch.no_grad():
        eager_logits = bridge(TOKENS)
        bridge.original_model.compile(backend="aot_eager")
        torch.testing.assert_close(bridge(TOKENS), eager_logits)


def test_backward_hook_added_after_compiling_fires():
    bridge = _bridge("qwen2")
    bridge.original_model.compile(backend="aot_eager")
    bridge(TOKENS).sum().backward()  # compile with no hooks attached

    grads = []
    bridge.blocks[0].hook_out.add_hook(lambda g, hook: grads.append(g), dir="bwd")
    bridge.zero_grad()
    bridge(TOKENS).sum().backward()

    assert len(grads) == 1
    assert grads[0].shape == (1, TOKENS.shape[1], TINY["hidden_size"])


def test_attention_auto_conversion_traces_in_one_graph():
    conversion = AttentionAutoConversion(SimpleNamespace(n_heads=4))
    pattern = torch.rand(1, 6, 4, 6)  # (batch, query_pos, head_index, key_pos)

    def convert(x):
        # A pattern computed inside the graph, as at a hook point
        return conversion.handle_conversion(x * 2)

    compiled = torch.compile(convert, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(pattern), convert(pattern))


_RUN_WITH_CACHE_BREAKS = """
import sys
import torch
from torch._dynamo.utils import counters
from transformers import AutoConfig, AutoModelForCausalLM
from transformer_lens.model_bridge import TransformerBridge

cfg = AutoConfig.for_model(
    sys.argv[1], n_embd=32, n_layer=2, n_head=4, n_positions=64, vocab_size=100, rotary_dim=4
)
torch.manual_seed(0)
hf_model = AutoModelForCausalLM.from_config(cfg).eval()
bridge = TransformerBridge.boot_transformers("gpt2", hf_model=hf_model, device="cpu")
tokens = torch.tensor([[1, 5, 9, 2, 7, 3]])
edit = [("blocks.0.attn.hook_pattern", lambda pattern, hook: pattern * 0.5)]
with torch.no_grad():
    expected = bridge.run_with_hooks(tokens, fwd_hooks=edit)
    bridge.original_model.compile(backend="eager")
    bridge(tokens)
    counters.clear()
    bridge.run_with_cache(tokens)
    torch.testing.assert_close(bridge.run_with_hooks(tokens, fwd_hooks=edit), expected)
print(sum(counters["graph_break"].values()))
"""


# The bridge computes GPT-2's attention and leaves GPT-J's to HF.
@pytest.mark.parametrize("model_type", ["gpt2", "gptj"])
def test_run_with_cache_compiles_without_graph_breaks(model_type):
    # In a fresh interpreter: jaxtyping's runtime checks under pytest add breaks of their own
    result = subprocess.run(
        [sys.executable, "-c", _RUN_WITH_CACHE_BREAKS, model_type],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip().splitlines()[-1] == "0", result.stdout
