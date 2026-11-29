"""Falcon-H1 weight processing: ln1 has two readers, attention and the Mamba in_proj.

The decoder-only fold expects per-head 3-D Q/K/V, so on Falcon-H1's 2-D grouped
K/V it raised a shape error at every checkpoint size and compatibility mode
could not be enabled at all. Folding Q/K/V alone would also be wrong: the Mamba
branch reads the same norm.
"""

import pytest
import torch

from tests.integration.model_bridge.test_ssm_hybrid_resid_decomposition import (
    TOKENS,
    _falcon_h1,
)


@pytest.fixture()
def bridge():
    return _falcon_h1()


def _log_probs(bridge) -> torch.Tensor:
    with torch.no_grad():
        return torch.log_softmax(bridge(TOKENS).double(), dim=-1)


def test_compatibility_mode_preserves_output(bridge) -> None:
    reference = _log_probs(bridge)
    bridge.enable_compatibility_mode(disable_warnings=True)
    assert torch.allclose(_log_probs(bridge), reference, atol=1e-4)


def test_fold_removes_every_norm_gain(bridge) -> None:
    bridge.process_weights(fold_ln=True, center_unembed=False)
    state = bridge.state_dict()
    gains = [
        k for k in state if k.endswith((".ln1.weight", ".ln2.weight")) or k == "ln_final.weight"
    ]
    assert len(gains) == 2 * bridge.cfg.n_layers + 1
    for key in gains:
        assert torch.equal(state[key], torch.ones_like(state[key])), key


def test_fold_scales_the_mamba_reader(bridge) -> None:
    """Dropping the Mamba in_proj from the readers leaves the mixer on an unscaled input."""
    before = bridge.state_dict()
    gain = before["blocks.0.ln1.weight"].clone()
    in_proj = before["blocks.0.mamba.in_proj.weight"].clone()
    reference = _log_probs(bridge)

    bridge.process_weights(fold_ln=True, center_unembed=False)

    folded = bridge.state_dict()["blocks.0.mamba.in_proj.weight"]
    assert torch.allclose(folded, in_proj * gain, atol=1e-6)
    assert not torch.allclose(folded, in_proj, atol=1e-3)
    assert torch.allclose(_log_probs(bridge), reference, atol=1e-4)


def test_processed_mlp_keeps_both_mlp_multipliers(bridge) -> None:
    """The processed MLP path bypasses HF's forward, which applies the gate and down scalars."""
    with torch.no_grad():
        _, raw = bridge.run_with_cache(TOKENS)
        bridge.process_weights(
            fold_ln=False,
            center_writing_weights=False,
            center_unembed=False,
            fold_value_biases=False,
        )
        _, processed = bridge.run_with_cache(TOKENS)
    for name in ("blocks.0.mlp.out.hook_in", "blocks.0.mlp.out.hook_out", "blocks.0.mlp.hook_out"):
        assert torch.allclose(processed[name], raw[name], atol=1e-6), name
