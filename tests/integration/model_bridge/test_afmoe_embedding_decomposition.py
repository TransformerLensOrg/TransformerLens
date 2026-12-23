"""Offline regressions for AFMoE's muP embedding scale.

HF multiplies the embeddings by sqrt(hidden_size) before block 0 when ``mup_enabled`` is set, as
on the Trinity checkpoints; its default, and the tiny hub checkpoint, leave it off.
"""

import copy

import pytest
import torch
from transformers import AfmoeConfig, AfmoeForCausalLM

from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_from_module,
)

TOKENS = torch.tensor([[3, 4, 5, 6]])


@pytest.fixture(params=[False, True], ids=["mup_off", "mup_on"])
def afmoe(request):
    torch.manual_seed(0)
    config = AfmoeConfig(
        vocab_size=32,
        hidden_size=24,  # not a square, so the scale is not exact in floating point
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_dense_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        layer_types=["sliding_attention", "full_attention"],
        max_position_embeddings=32,
        mup_enabled=request.param,
        attn_implementation="eager",
    )
    model = AfmoeForCausalLM(config).eval()
    reference = copy.deepcopy(model)
    bridge = build_bridge_from_module(model, "AfmoeForCausalLM", hf_config=config, device="cpu")
    yield bridge, reference
    bridge.close()


def _hf_logits_and_block0_input(reference):
    captured = []
    handle = reference.model.layers[0].register_forward_pre_hook(
        lambda module, args: captured.append(args[0].clone())
    )
    try:
        with torch.no_grad():
            logits = reference(TOKENS).logits
    finally:
        handle.remove()
    return logits, captured[0]


def test_mup_enabled_reaches_bridge_config(afmoe):
    bridge, reference = afmoe
    assert bridge.cfg.mup_enabled == reference.config.mup_enabled


def test_embedding_hook_is_hf_block0_input_and_leaves_logits_unchanged(afmoe):
    bridge, reference = afmoe
    hf_logits, hf_block0_input = _hf_logits_and_block0_input(reference)
    with torch.no_grad():
        logits, cache = bridge.run_with_cache(TOKENS)
    torch.testing.assert_close(cache["hook_embed"], hf_block0_input, rtol=0, atol=0)
    torch.testing.assert_close(logits, hf_logits, rtol=0, atol=0)


@pytest.mark.parametrize("compatibility", [False, True])
def test_decompositions_reconstruct_residual(afmoe, compatibility):
    bridge, _ = afmoe
    if compatibility:
        bridge.enable_compatibility_mode()
    with torch.no_grad():
        _, cache = bridge.run_with_cache(TOKENS)

    def assert_sums_to(stack, name):
        torch.testing.assert_close(stack.sum(0), cache[name], rtol=1e-5, atol=1e-6)

    assert_sums_to(cache.decompose_resid(layer=0), "blocks.0.hook_in")
    assert_sums_to(cache.decompose_resid(), "blocks.1.hook_out")
    assert_sums_to(cache.get_full_resid_decomposition(expand_neurons=False), "blocks.1.hook_out")
    # Block 1 is a mixture of experts, whose neurons cannot be expanded.
    assert_sums_to(
        cache.get_full_resid_decomposition(layer=1, expand_neurons=True), "blocks.0.hook_out"
    )


def test_embedding_edit_lands_in_residual_stream(afmoe):
    bridge, _ = afmoe
    replacement = torch.randn(1, TOKENS.shape[1], bridge.cfg.d_model)
    bridge.add_hook("hook_embed", lambda value, hook: replacement)
    try:
        with torch.no_grad():
            _, cache = bridge.run_with_cache(TOKENS)
    finally:
        bridge.reset_hooks()
    torch.testing.assert_close(cache["blocks.0.hook_in"], replacement)
