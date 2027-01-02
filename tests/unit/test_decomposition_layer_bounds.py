"""Layer bounds of the residual-decomposition family: -1/None mean the full stack, below -1 raises.

stack_activation, stack_head_results and stack_neuron_results annotate ``layer: int``, so only
-1 reaches them under beartype.
"""

import pytest
import torch

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge import TransformerBridge

N_LAYERS = 4


@pytest.fixture(scope="module")
def cache():
    cfg = TransformerBridgeConfig(
        n_layers=N_LAYERS,
        d_model=16,
        n_ctx=8,
        d_head=4,
        n_heads=4,
        d_vocab=32,
        act_fn="gelu",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = TransformerBridge.boot_native(cfg)
    with torch.no_grad():
        _, cache = model.run_with_cache(torch.tensor([[1, 2, 3, 4, 5]]))
    return cache


def _resid_at(cache, layer: int) -> torch.Tensor:
    if layer == N_LAYERS:
        return cache[("resid_post", N_LAYERS - 1)]
    return cache[("resid_pre", layer)]


CALLS = {
    "decompose_resid": lambda c, layer: c.decompose_resid(layer),
    "get_full_resid_decomposition": lambda c, layer: c.get_full_resid_decomposition(layer),
    "accumulated_resid": lambda c, layer: c.accumulated_resid(layer),
    "stack_activation": lambda c, layer: c.stack_activation("resid_post", layer=layer),
}


@pytest.mark.parametrize("name", list(CALLS))
@pytest.mark.parametrize("layer", [-2, -3])
@torch.no_grad()
def test_layer_below_minus_one_raises(cache, name, layer):
    with pytest.raises(ValueError, match=r"layer must be >= -1 \(-1/None mean n_layers\)"):
        CALLS[name](cache, layer)


@pytest.mark.parametrize("name", list(CALLS))
@torch.no_grad()
def test_minus_one_and_none_mean_the_full_stack(cache, name):
    full = CALLS[name](cache, N_LAYERS)
    torch.testing.assert_close(CALLS[name](cache, -1), full, rtol=0, atol=0)
    if name != "stack_activation":
        torch.testing.assert_close(CALLS[name](cache, None), full, rtol=0, atol=0)


@pytest.mark.parametrize("layer", [None, -1, *range(N_LAYERS + 1)])
@torch.no_grad()
def test_valid_layers_still_sum_to_the_residual(cache, layer):
    target = N_LAYERS if layer in (None, -1) else layer
    resid = _resid_at(cache, target)
    torch.testing.assert_close(cache.decompose_resid(layer).sum(0), resid, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        cache.get_full_resid_decomposition(layer).sum(0), resid, rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(cache.accumulated_resid(layer)[-1], resid, rtol=0, atol=0)
    if target > 0 and layer is not None:
        stacked = cache.stack_activation("resid_post", layer=layer)
        assert stacked.shape[0] == target
        torch.testing.assert_close(stacked[-1], cache[("resid_post", target - 1)], rtol=0, atol=0)


@torch.no_grad()
def test_head_and_neuron_remainder_stacks_accept_the_full_stack(cache):
    resid = _resid_at(cache, N_LAYERS)
    heads = cache.stack_head_results(-1, incl_remainder=True)
    torch.testing.assert_close(heads.sum(0), resid, rtol=1e-5, atol=1e-5)
    neurons = cache.stack_neuron_results(-1, incl_remainder=True)
    torch.testing.assert_close(neurons.sum(0), resid, rtol=1e-5, atol=1e-5)
