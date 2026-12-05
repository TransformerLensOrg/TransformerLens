"""Edits through LLaDA's hook_rot_q / hook_rot_k reach the output."""

import pytest
import torch

from tests.integration.model_bridge.test_llada_adapter import TinyModels, _build_models


@pytest.fixture(scope="module")
def models() -> TinyModels:
    return _build_models()


@pytest.mark.parametrize("hook_name", ["hook_rot_q", "hook_rot_k"])
def test_edit_at_rotary_hook_reaches_the_output(models: TinyModels, hook_name: str) -> None:
    # Bidirectional and unpadded, so zeroing either rotated tensor zeroes every score.
    bridge = models.bridge
    tokens = torch.tensor([[5, 63, 7, 9, 11]])
    seen: list[torch.Size] = []

    def zero(tensor, hook):
        seen.append(tensor.shape)
        return torch.zeros_like(tensor)

    with torch.no_grad():
        clean = bridge(tokens)
        via_hook = bridge.run_with_hooks(tokens, fwd_hooks=[(f"blocks.0.attn.{hook_name}", zero)])
        via_scores = bridge.run_with_hooks(
            tokens, fwd_hooks=[("blocks.0.attn.hook_attn_scores", zero)]
        )
    assert len(seen) == 2 and seen[0][1] == tokens.shape[1]
    assert (via_hook - clean).abs().max() > 1e-3
    torch.testing.assert_close(via_hook, via_scores)
