"""HF-collected attentions and hidden states on a bridged model match the unbridged model.

HF is only asked for attentions the caller wants or the bridge's hooks need.
"""

import copy
from typing import Any

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    PreTrainedTokenizerFast,
)

from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.generalized_components.attention import (
    AttentionBridge,
    needs_hf_attentions,
)

TOKENS = torch.tensor([[1, 5, 9, 2, 7, 3]])
N_LAYERS = 3

# model_type: (HF class, extra config)
ARCHS: dict[str, tuple[Any, dict[str, Any]]] = {
    # The bridge calls HF's attention module.
    "opt": (AutoModelForCausalLM, {"ffn_dim": 64, "word_embed_proj_dim": 32}),
    "bert": (AutoModelForMaskedLM, {"intermediate_size": 64}),
    "nanochat": (
        AutoModelForCausalLM,
        {
            "intermediate_size": 64,
            "num_key_value_heads": 2,
            "architectures": ["NanoChatForCausalLM"],
        },
    ),
    # The bridge computes attention itself: rotary, joint QKV, joint QKV with rotary, MLA.
    "llama": (AutoModelForCausalLM, {"intermediate_size": 64, "num_key_value_heads": 2}),
    "gpt2": (AutoModelForCausalLM, {}),
    "gpt_neox": (AutoModelForCausalLM, {"intermediate_size": 64}),
    "deepseek_v3": (
        AutoModelForCausalLM,
        {
            "intermediate_size": 64,
            "num_key_value_heads": 4,
            "q_lora_rank": 16,
            "kv_lora_rank": 8,
            "qk_rope_head_dim": 4,
            "qk_nope_head_dim": 4,
            "v_head_dim": 8,
            "first_k_dense_replace": N_LAYERS,
            "architectures": ["DeepseekV3ForCausalLM"],
        },
    ),
}


def _tokenizer():
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>")),
        unk_token="<unk>",
        eos_token="<unk>",
        pad_token="<unk>",
    )


def _hf_model(model_type):
    model_cls, extra = ARCHS[model_type]
    cfg = AutoConfig.for_model(
        model_type,
        hidden_size=32,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        vocab_size=100,
        max_position_embeddings=64,
        **extra,
    )
    torch.manual_seed(0)
    return model_cls.from_config(cfg, attn_implementation="eager").eval()


@pytest.mark.parametrize("model_type", list(ARCHS))
def test_output_attentions_and_hidden_states_match_unbridged(model_type):
    hf_model = _hf_model(model_type)
    reference = copy.deepcopy(hf_model)
    bridge = TransformerBridge.boot_transformers(
        "tiny-random", hf_model=hf_model, tokenizer=_tokenizer(), device="cpu"
    )

    with torch.no_grad():
        expected = reference(TOKENS, output_attentions=True, output_hidden_states=True)
        actual = bridge.original_model(TOKENS, output_attentions=True, output_hidden_states=True)

    # Each layer is recorded once: not skipped where the bridge computes attention itself,
    # nor repeated by output-capture hooks installed after bridging.
    assert len(expected.attentions) == N_LAYERS
    assert len(actual.attentions) == len(expected.attentions)
    assert len(actual.hidden_states) == len(expected.hidden_states)
    for got, want in zip(actual.attentions, expected.attentions):
        torch.testing.assert_close(got, want)
    for got, want in zip(actual.hidden_states, expected.hidden_states):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("model_type", ["llama", "gpt2", "gpt_neox", "deepseek_v3"])
def test_paired_hooks_on_a_preloaded_attention_module_both_fire(model_type):
    """As in a profiler, whose forward hook pops the start time its pre-hook pushed."""
    hf_model = _hf_model(model_type)
    started: list[int] = []
    timed: list[int] = []
    for name, module in hf_model.named_modules():
        if name.rpartition(".")[2] in ("self_attn", "attn", "attention"):
            module.register_forward_pre_hook(lambda *_: started.append(1))
            module.register_forward_hook(lambda *_: timed.append(started.pop()))
    bridge = TransformerBridge.boot_transformers(
        "tiny-random", hf_model=hf_model, tokenizer=_tokenizer(), device="cpu"
    )

    with torch.no_grad():
        bridge(TOKENS, output_attentions=False)

    assert len(timed) == N_LAYERS
    assert not started


def _boot_by_name(model_type, path, **kwargs):
    """Boot from a saved checkpoint, which loads the config with output_attentions on."""
    _hf_model(model_type).save_pretrained(path)
    _tokenizer().save_pretrained(path)
    return TransformerBridge.boot_transformers(str(path), device="cpu", **kwargs)


def _n_attentions(bridge, run):
    """How many layers' attentions HF's output holds when ``run`` calls the model."""
    seen = []
    handle = bridge.original_model.register_forward_hook(
        lambda _module, _args, output: seen.append(len(output.attentions or ()))
    )
    with torch.no_grad():
        run()
    handle.remove()
    assert len(seen) == 1
    return seen[0]


@pytest.mark.parametrize("model_type", ["llama", "gpt2", "gpt_neox", "deepseek_v3"])
def test_attentions_are_held_only_on_request(model_type, tmp_path):
    bridge = _boot_by_name(model_type, tmp_path)
    cache = {}

    assert _n_attentions(bridge, lambda: bridge(TOKENS)) == 0
    assert _n_attentions(bridge, lambda: cache.update(bridge.run_with_cache(TOKENS)[1])) == 0
    assert all(f"blocks.{i}.attn.hook_pattern" in cache for i in range(N_LAYERS))

    explicit = {"output_attentions": True}
    assert _n_attentions(bridge, lambda: bridge.run_with_cache(TOKENS, **explicit)) == N_LAYERS
    assert _n_attentions(bridge, lambda: bridge.original_model(TOKENS, **explicit)) == N_LAYERS


def test_attentions_asked_for_at_boot_are_kept(tmp_path):
    bridge = _boot_by_name("llama", tmp_path, hf_config_overrides={"output_attentions": True})
    assert _n_attentions(bridge, lambda: bridge(TOKENS)) == N_LAYERS


def test_attentions_are_still_requested_where_the_bridge_calls_hf_attention(tmp_path):
    # NanoChat's adapter leaves attention to HF on purpose (maintain_native_attention).
    bridge = _boot_by_name("nanochat", tmp_path)
    assert _n_attentions(bridge, lambda: bridge(TOKENS)) == N_LAYERS
    assert _n_attentions(bridge, lambda: bridge.run_with_cache(TOKENS)) == N_LAYERS


class _WeightsOnRequest(torch.nn.Module):
    def forward(self, hidden_states, output_attentions=False):
        return hidden_states, hidden_states if output_attentions else None


def test_a_wrapped_module_that_returns_weights_on_request_needs_the_request():
    """As in a model whose text attention the bridge computes and whose vision tower it wraps."""
    bridge = TransformerBridge.boot_transformers(
        "tiny-random", hf_model=_hf_model("llama"), tokenizer=_tokenizer(), device="cpu"
    )
    model = bridge.original_model
    assert not needs_hf_attentions(model)

    wrapped = AttentionBridge(name="attn", config=bridge.cfg)
    wrapped.set_original_component(_WeightsOnRequest())
    assert needs_hf_attentions(torch.nn.ModuleList([model, wrapped]))
