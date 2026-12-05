"""stack_head_results with a remainder at the final layer, spelled as the default or as -1."""

from typing import Any

import pytest
import torch

from transformer_lens import ActivationCache
from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge import TransformerBridge


@pytest.fixture(scope="module")
def cache() -> ActivationCache:
    cfg = TransformerBridgeConfig(
        n_layers=2, d_model=16, n_ctx=8, d_head=4, n_heads=4, d_vocab=32, act_fn="gelu"
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = TransformerBridge.boot_native(cfg)
    _, cache = model.run_with_cache(torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]))
    return cache


@pytest.mark.parametrize("layer_kwargs", [{}, {"layer": -1}], ids=["default", "minus-one"])
@torch.no_grad()
def test_final_layer_remainder_completes_the_residual(
    cache: ActivationCache, layer_kwargs: dict[str, Any]
) -> None:
    n_layers, n_heads = cache.model.cfg.n_layers, cache.model.cfg.n_heads
    stack, labels = cache.stack_head_results(
        **layer_kwargs, incl_remainder=True, return_labels=True
    )
    assert stack.shape[0] == n_layers * n_heads + 1
    assert labels == [f"L{l}H{h}" for l in range(n_layers) for h in range(n_heads)] + ["remainder"]
    torch.testing.assert_close(
        stack.sum(0), cache[f"blocks.{n_layers - 1}.hook_resid_post"], atol=1e-5, rtol=1e-5
    )
    # The head rows are every layer's heads, not a truncated stack padded by the remainder.
    torch.testing.assert_close(stack[:-1], cache.stack_head_results(n_layers), atol=1e-6, rtol=1e-6)
