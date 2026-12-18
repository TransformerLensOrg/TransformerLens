"""Edits returned by LLaDA's ``hook_resid_mid`` reach the residual stream."""

import pytest
import torch

from tests.integration.model_bridge.test_llada_adapter import TinyModels, _build_models


@pytest.fixture(scope="module")
def models() -> TinyModels:
    return _build_models()


@pytest.mark.parametrize("use_hook_mlp_in", [False, True])
def test_resid_mid_replacement_reaches_resid_post(
    models: TinyModels, use_hook_mlp_in: bool
) -> None:
    bridge = models.bridge
    tokens = torch.tensor([[1, 2, 3, 4]])
    mid = "blocks.0.hook_resid_mid"
    fwd_hooks = [(mid, lambda act, hook: act + 1.0)]
    if use_hook_mlp_in:
        fwd_hooks.append(("blocks.0.hook_mlp_in", lambda act, hook: act.clone()))

    _, base = bridge.run_with_cache(tokens)
    bridge.set_use_hook_mlp_in(use_hook_mlp_in)
    try:
        with bridge.hooks(fwd_hooks=fwd_hooks):
            _, steered = bridge.run_with_cache(tokens)
    finally:
        bridge.set_use_hook_mlp_in(False)

    torch.testing.assert_close(steered[mid], base[mid] + 1.0)
    torch.testing.assert_close(
        steered["blocks.0.hook_resid_post"], steered[mid] + steered["blocks.0.hook_mlp_out"]
    )
