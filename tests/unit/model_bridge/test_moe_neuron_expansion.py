"""Neuron expansion on sparse mixture-of-experts layers fails clearly, and the
unexpanded decomposition still sums to the residual stream."""

import copy

import pytest
import torch
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_from_module,
)

N_LAYERS = 3
D_MODEL = 64
DENSE_LAYER = 0
SPARSE_LAYER = 1


@pytest.fixture(scope="module")
def cache():
    torch.manual_seed(0)
    cfg = Qwen2MoeConfig(
        vocab_size=128,
        hidden_size=D_MODEL,
        intermediate_size=96,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=96,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=64,
        decoder_sparse_step=1,
        mlp_only_layers=[DENSE_LAYER],
    )
    cfg._attn_implementation = "eager"
    model = Qwen2MoeForCausalLM(cfg).eval()
    bridge = build_bridge_from_module(
        model, "Qwen2MoeForCausalLM", hf_config=copy.deepcopy(cfg), tokenizer=None, device="cpu"
    ).eval()
    assert bridge.blocks[DENSE_LAYER].mlp.bound_dense
    assert not bridge.blocks[SPARSE_LAYER].mlp.bound_dense
    with torch.no_grad():
        _, cache = bridge.run_with_cache(torch.randint(0, 128, (2, 6)))
    return cache


def _resid(cache, layer: int) -> torch.Tensor:
    if layer < N_LAYERS:
        return cache[f"blocks.{layer}.hook_resid_pre"]
    return cache[f"blocks.{N_LAYERS - 1}.hook_resid_post"]


def test_full_resid_decomposition_default_rejects_moe(cache):
    with pytest.raises(
        NotImplementedError, match=r"blocks\.1\.mlp is a mixture-of-experts.*expand_neurons=False"
    ):
        cache.get_full_resid_decomposition()


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"apply_ln": True, "project_output_onto": torch.randn(D_MODEL)}],
    ids=["plain", "ln_projected"],
)
def test_stack_neuron_results_rejects_moe(cache, kwargs):
    with pytest.raises(NotImplementedError, match=r"mixture-of-experts.*expand_neurons=False"):
        cache.stack_neuron_results(N_LAYERS, **kwargs)


def test_get_neuron_results_rejects_moe(cache):
    with pytest.raises(NotImplementedError, match=r"mixture-of-experts.*blocks\.1\.hook_mlp_out"):
        cache.get_neuron_results(SPARSE_LAYER)


@pytest.mark.parametrize("layer", range(N_LAYERS + 1))
def test_unexpanded_decomposition_sums_to_residual(cache, layer):
    with torch.no_grad():
        components = cache.get_full_resid_decomposition(layer=layer, expand_neurons=False)
    torch.testing.assert_close(components.sum(0), _resid(cache, layer), atol=1e-5, rtol=0)


def test_dense_layer_of_moe_model_still_expands(cache):
    with torch.no_grad():
        neurons = cache.get_neuron_results(DENSE_LAYER)
        components = cache.get_full_resid_decomposition(layer=SPARSE_LAYER)
    # The dense Qwen2-MoE MLP has no output bias, so its neurons sum to its output.
    torch.testing.assert_close(
        neurons.sum(-2), cache[f"blocks.{DENSE_LAYER}.hook_mlp_out"], atol=1e-5, rtol=0
    )
    torch.testing.assert_close(components.sum(0), _resid(cache, SPARSE_LAYER), atol=1e-5, rtol=0)
