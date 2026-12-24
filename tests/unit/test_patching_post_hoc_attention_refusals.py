"""Pattern patching works on attention that HF computes, and refuses hooks that fire too late."""

from functools import partial
from typing import Any, Callable, Dict

import pytest
import torch
from transformers import AutoModelForCausalLM, GPT2Config, GPTNeoConfig

from transformer_lens import patching
from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.sources import build_bridge_from_module

CLEAN = torch.tensor([[1, 2, 3, 4, 5, 6]])
CORRUPT = torch.tensor([[7, 8, 9, 10, 11, 12]])

PATTERN_ENTRY_POINTS: Dict[str, Callable[..., Any]] = {
    "pattern_all_pos": patching.get_act_patch_attn_head_pattern_all_pos,
    "pattern_by_pos": patching.get_act_patch_attn_head_pattern_by_pos,
    "pattern_dest_src_pos": patching.get_act_patch_attn_head_pattern_dest_src_pos,
    "head_all_pos_every": patching.get_act_patch_attn_head_all_pos_every,
    "head_by_pos_every": patching.get_act_patch_attn_head_by_pos_every,
    "generic_pattern": partial(
        patching.generic_activation_patch,
        patch_setter=patching.layer_head_pattern_patch_setter,
        activation_name="pattern",
        index_axis_names=("layer", "head_index"),
    ),
}

ATTN_SCORES = partial(
    patching.generic_activation_patch,
    patch_setter=patching.layer_head_pattern_patch_setter,
    activation_name="attn_scores",
    index_axis_names=("layer", "head_index"),
)


def _metric(logits: torch.Tensor) -> torch.Tensor:
    return logits[0, -1, 0] - logits[0, -1, 1]


def _hf_bridge(architecture: str, config):
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        hf = AutoModelForCausalLM.from_config(config).eval()
    return build_bridge_from_module(hf, architecture, hf_config=config, device="cpu").eval()


@pytest.fixture(scope="module")
def gpt_neo():
    # initializer_range widened so the attention is far from uniform and patches move the metric.
    config = GPTNeoConfig(
        hidden_size=16,
        num_layers=2,
        num_heads=4,
        intermediate_size=32,
        attention_types=[[["global", "local"], 1]],
        max_position_embeddings=32,
        vocab_size=32,
        initializer_range=0.5,
    )
    return _hf_bridge("GPTNeoForCausalLM", config)


@pytest.fixture(scope="module")
def gpt2():
    config = GPT2Config(
        n_embd=16, n_layer=2, n_head=4, n_positions=32, vocab_size=32, initializer_range=0.5
    )
    return _hf_bridge("GPT2LMHeadModel", config)


def _native_bridge():
    cfg = TransformerBridgeConfig(
        n_layers=2, d_model=16, n_ctx=8, d_head=4, n_heads=4, d_vocab=32, act_fn="gelu"
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return TransformerBridge.boot_native(cfg).eval()


@pytest.fixture(scope="module")
def native():
    return _native_bridge()


class _AttentionWithoutSoftmax(torch.nn.Module):
    """Returns weights that it did not get from a softmax, so the bridge only sees them afterwards."""

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any):
        batch, seq, _ = hidden_states.shape
        weights = hidden_states.new_ones(batch, 4, seq, seq) / seq
        return weights[:, 0] @ hidden_states, weights


@pytest.fixture(scope="module")
def fires_too_late():
    model = _native_bridge()
    for block in model.blocks:
        block.attn.set_original_component(_AttentionWithoutSoftmax())
    return model.eval()


def _count_forwards(model) -> list:
    calls: list = []
    model.register_forward_pre_hook(lambda module, args: calls.append(1))
    return calls


@pytest.mark.parametrize("entry", list(PATTERN_ENTRY_POINTS))
@torch.no_grad()
def test_pattern_patching_refuses_a_hook_that_fires_too_late(fires_too_late, entry):
    _, cache = fires_too_late.run_with_cache(CLEAN)
    calls = _count_forwards(fires_too_late)
    try:
        with pytest.raises(
            ValueError,
            match=r"blocks\.0\.attn\.hook_pattern.*attention pattern cannot be patched",
        ):
            PATTERN_ENTRY_POINTS[entry](fires_too_late, CORRUPT, cache, _metric)
    finally:
        fires_too_late._forward_pre_hooks.clear()
    assert calls == []


@torch.no_grad()
def test_attn_scores_patching_refuses_a_hook_that_fires_too_late(fires_too_late):
    _, cache = fires_too_late.run_with_cache(CLEAN)
    with pytest.raises(ValueError, match=r"hook_attn_scores.*attention scores cannot be patched"):
        ATTN_SCORES(fires_too_late, CORRUPT, cache, _metric)


@pytest.mark.parametrize("entry", list(PATTERN_ENTRY_POINTS))
@pytest.mark.parametrize("model_name", ["gpt2", "gpt_neo", "native"])
@torch.no_grad()
def test_pattern_patching_moves_the_metric(request, model_name, entry):
    model = request.getfixturevalue(model_name)
    _, cache = model.run_with_cache(CLEAN)
    baseline = _metric(model(CORRUPT))
    result = PATTERN_ENTRY_POINTS[entry](model, CORRUPT, cache, _metric)
    if entry.endswith("_every"):
        result = result[-1]
    assert (result - baseline).abs().max() > 1e-2


@pytest.mark.parametrize("model_name", ["gpt2", "gpt_neo", "native"])
@torch.no_grad()
def test_attn_scores_patching_moves_the_metric(request, model_name):
    model = request.getfixturevalue(model_name)
    _, cache = model.run_with_cache(CLEAN)
    baseline = _metric(model(CORRUPT))
    assert (ATTN_SCORES(model, CORRUPT, cache, _metric) - baseline).abs().max() > 1e-2
