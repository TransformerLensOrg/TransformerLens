"""Residual decompositions sum to the residual stream on shortformer models,
whose positional embedding feeds queries and keys but never the residual."""

import pytest
import torch

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge import TransformerBridge

N_LAYERS = 3


def _cached_run(positional_embedding_type: str):
    cfg = TransformerBridgeConfig(
        d_model=32,
        d_head=16,
        n_heads=4,
        n_layers=N_LAYERS,
        n_ctx=8,
        d_vocab=16,
        d_mlp=64,
        act_fn="silu",
        normalization_type="LN",
        attention_dir="causal",
        positional_embedding_type=positional_embedding_type,
        seed=0,
    )
    bridge = TransformerBridge.boot_native(cfg)
    with torch.no_grad():
        # Norms initialise to the identity; perturb them so no weight is trivial.
        for name, param in bridge.original_model.named_parameters():
            if ".ln" in name or name.startswith("ln_out"):
                param.add_(0.5 * torch.randn_like(param))
        _, cache = bridge.run_with_cache(torch.tensor([[1, 5, 3, 5, 2, 7], [4, 4, 0, 9, 9, 1]]))
    assert cache["hook_pos_embed"].abs().max() > 0.1
    return cache


def _resid(cache, layer: int) -> torch.Tensor:
    if layer < N_LAYERS:
        return cache[f"blocks.{layer}.hook_resid_pre"]
    return cache[f"blocks.{N_LAYERS - 1}.hook_resid_post"]


@pytest.mark.parametrize(
    "positional_embedding_type, expect_pos_embed",
    [("shortformer", False), ("standard", True)],
)
@pytest.mark.parametrize("layer", [0, 1, N_LAYERS])
def test_decompose_resid_sums_to_residual(positional_embedding_type, expect_pos_embed, layer):
    cache = _cached_run(positional_embedding_type)
    with torch.no_grad():
        components, labels = cache.decompose_resid(layer=layer, apply_ln=False, return_labels=True)
    assert ("pos_embed" in labels) is expect_pos_embed
    torch.testing.assert_close(components.sum(0), _resid(cache, layer), atol=1e-5, rtol=0)


@pytest.mark.parametrize(
    "positional_embedding_type, expect_pos_embed",
    [("shortformer", False), ("standard", True)],
)
@pytest.mark.parametrize("layer", [0, 1, N_LAYERS])
@pytest.mark.parametrize("expand_neurons", [False, True])
def test_full_resid_decomposition_sums_to_residual(
    positional_embedding_type, expect_pos_embed, layer, expand_neurons
):
    cache = _cached_run(positional_embedding_type)
    with torch.no_grad():
        components, labels = cache.get_full_resid_decomposition(
            layer=layer, expand_neurons=expand_neurons, return_labels=True
        )
    assert ("pos_embed" in labels) is expect_pos_embed
    torch.testing.assert_close(components.sum(0), _resid(cache, layer), atol=1e-5, rtol=0)
