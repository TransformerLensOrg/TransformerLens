"""`pos_slice` leaves MoE activations flattened to `[batch * pos, ...]` whole.

HF sparse blocks flatten tokens before routing, so the router, shared-expert and
expert hooks carry no position axis; slicing their dim 1 would cut experts or
features instead. Each case compares the sliced cache against the unsliced one.
"""

from __future__ import annotations

import copy

import pytest
import torch
import transformers

from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_from_module,
)

BATCH, POS, N_EXPERTS, TOP_K = 2, 5, 4, 2
COMMON = dict(
    vocab_size=128,
    hidden_size=64,
    num_attention_heads=4,
    max_position_embeddings=64,
)
SPECS = {
    # Layer 1 is dense, so its MoE-block hooks keep a [batch, pos, ...] layout.
    "Qwen2MoeForCausalLM": (
        "Qwen2MoeConfig",
        dict(
            num_hidden_layers=2,
            num_key_value_heads=2,
            intermediate_size=96,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=96,
            num_experts=N_EXPERTS,
            num_experts_per_tok=TOP_K,
            decoder_sparse_step=1,
            mlp_only_layers=[1],
        ),
    ),
    # The attention-side router sits outside any MoE block.
    "JetMoeForCausalLM": (
        "JetMoeConfig",
        dict(
            num_hidden_layers=1,
            num_key_value_heads=4,
            kv_channels=16,
            intermediate_size=32,
            num_local_experts=N_EXPERTS,
            num_experts_per_tok=TOP_K,
        ),
    ),
    # Fires the block-level hook_router_scores.
    "GptOssForCausalLM": (
        "GptOssConfig",
        dict(
            num_hidden_layers=1,
            num_key_value_heads=2,
            head_dim=16,
            intermediate_size=32,
            num_local_experts=N_EXPERTS,
            num_experts_per_tok=TOP_K,
            layer_types=["full_attention"],
        ),
    ),
}
ROUTER_HOOKS = {
    "Qwen2MoeForCausalLM": {
        "blocks.0.mlp.gate.hook_out": N_EXPERTS,
        "blocks.0.mlp.gate.hook_expert_weights": N_EXPERTS,
        "blocks.0.mlp.gate.hook_expert_indices": TOP_K,
        "blocks.0.mlp.hook_expert_weights": N_EXPERTS,
        "blocks.0.mlp.shared_expert_gate.hook_out": 1,
    },
    "JetMoeForCausalLM": {
        "blocks.0.attn.experts.router.hook_out": N_EXPERTS,
        "blocks.0.mlp.gate.hook_out": N_EXPERTS,
    },
    "GptOssForCausalLM": {
        "blocks.0.mlp.router.hook_out": N_EXPERTS,
        "blocks.0.mlp.router.hook_expert_weights": N_EXPERTS,
        "blocks.0.mlp.router.hook_expert_indices": TOP_K,
        "blocks.0.mlp.hook_router_scores": TOP_K,
    },
}
# Hooks that keep [batch, pos, ...] next to the flattened ones, with their position axis.
POSITIONAL_HOOKS = {
    "blocks.0.mlp.hook_in": 1,
    "blocks.0.mlp.hook_out": 1,
    "blocks.0.hook_resid_post": 1,
    "blocks.0.attn.hook_pattern": -2,
}
DENSE_LAYER_HOOKS = {
    "blocks.1.mlp.hook_pre": 1,
    "blocks.1.mlp.dense_in.hook_out": 1,
}
SLICES = [-1, (1, 3)]


@pytest.fixture(scope="module", params=list(SPECS))
def arch_and_bridge(request):
    arch = request.param
    config_name, kwargs = SPECS[arch]
    cfg = getattr(transformers, config_name)(**COMMON, **kwargs)
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    model = getattr(transformers, arch)(cfg).eval()
    bridge = build_bridge_from_module(
        model, arch, hf_config=copy.deepcopy(cfg), tokenizer=None, device="cpu"
    ).eval()
    return arch, bridge


def _tokens() -> torch.Tensor:
    return torch.randint(0, 128, (BATCH, POS), generator=torch.Generator().manual_seed(1))


def _index(pos_slice) -> torch.Tensor:
    # An int Slice keeps its axis, like HookedTransformer's pos_slice.
    return torch.arange(POS)[
        slice(*pos_slice) if isinstance(pos_slice, tuple) else pos_slice
    ].reshape(-1)


def _sliced_caches(bridge, tokens, names, pos_slice):
    """The same slice through run_with_cache and through get_caching_hooks."""
    with torch.no_grad():
        _, via_run = bridge.run_with_cache(tokens, names_filter=names, pos_slice=pos_slice)
        via_hooks, fwd_hooks, _ = bridge.get_caching_hooks(names_filter=names, pos_slice=pos_slice)
        with bridge.hooks(fwd_hooks=fwd_hooks):
            bridge(tokens)
    return {"run_with_cache": via_run, "get_caching_hooks": via_hooks}


@pytest.mark.parametrize("pos_slice", SLICES)
def test_router_hooks_keep_every_token_and_expert(arch_and_bridge, pos_slice):
    arch, bridge = arch_and_bridge
    tokens = _tokens()
    names = list(ROUTER_HOOKS[arch])
    with torch.no_grad():
        _, full = bridge.run_with_cache(tokens, names_filter=names)
    for api, cache in _sliced_caches(bridge, tokens, names, pos_slice).items():
        for name, width in ROUTER_HOOKS[arch].items():
            assert full[name].shape == (BATCH * POS, width), name
            assert cache[name].shape == full[name].shape, f"{api}: {name} was sliced"
            assert torch.equal(cache[name], full[name]), f"{api}: {name} values changed"


@pytest.mark.parametrize("pos_slice", SLICES)
def test_every_flattened_hook_is_left_whole(arch_and_bridge, pos_slice):
    """Shared experts and router inputs are flattened too, not just router outputs."""
    _, bridge = arch_and_bridge
    tokens = _tokens()
    with torch.no_grad():
        _, full = bridge.run_with_cache(tokens)
        _, sliced = bridge.run_with_cache(tokens, pos_slice=pos_slice)
    flat = [
        name
        for name, value in full.items()
        if isinstance(value, torch.Tensor) and value.dim() == 2 and value.shape[0] == BATCH * POS
    ]
    assert flat
    for name in flat:
        assert torch.equal(sliced[name], full[name]), f"{name} was sliced"


@pytest.mark.parametrize("pos_slice", SLICES)
def test_positional_hooks_are_still_sliced(arch_and_bridge, pos_slice):
    arch, bridge = arch_and_bridge
    tokens = _tokens()
    expected_dims = dict(POSITIONAL_HOOKS)
    if arch == "Qwen2MoeForCausalLM":
        expected_dims.update(DENSE_LAYER_HOOKS)
    names = list(expected_dims)
    with torch.no_grad():
        _, full = bridge.run_with_cache(tokens, names_filter=names)
    index = _index(pos_slice)
    for api, cache in _sliced_caches(bridge, tokens, names, pos_slice).items():
        for name, dim in expected_dims.items():
            expected = full[name].index_select(dim, index)
            assert cache[name].shape == expected.shape, f"{api}: {name}"
            torch.testing.assert_close(cache[name], expected, atol=0, rtol=0)
