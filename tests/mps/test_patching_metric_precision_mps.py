"""Check CPU fallback for FP64 patching metrics without moving an MPS model."""

import numpy as np
import pytest
import torch

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.patching import get_act_patch_block_every, get_act_patch_resid_pre

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")


@pytest.fixture
def tiny_sweep():
    cfg = TransformerBridgeConfig(
        n_layers=1, d_model=16, n_heads=2, d_head=8, d_mlp=32, d_vocab=16, n_ctx=8, act_fn="relu"
    )
    model = TransformerBridge.boot_native(cfg, device="mps").eval()
    tokens = torch.tensor([[1, 2, 3]], device="mps")
    _, cache = model.run_with_cache(tokens)
    return model, tokens, cache


def test_patching_keeps_wide_metrics_on_cpu(tiny_sweep):
    model, tokens, cache = tiny_sweep
    calls = 0
    clean = 1.0 + 1e-9

    def wide(logits):
        nonlocal calls
        assert logits.device.type == "mps"
        calls += 1
        if calls <= 2:
            return logits.new_tensor(1.0)
        return np.float64(clean)

    result = get_act_patch_resid_pre(
        model, tokens, cache, {"ordinary": lambda x: x.new_tensor(0.0), "wide": wide}, baseline=True
    )["wide"]

    assert result.values.device.type == "cpu"
    assert result.values.dtype == torch.float64
    assert result.baseline is not None and result.baseline.device.type == "cpu"
    expected = torch.tensor([[0.0, 1.0, 1.0]], dtype=torch.float64)
    torch.testing.assert_close(result.normalized(clean), expected)


def test_normalized_uses_cpu_for_wide_clean_baseline(tiny_sweep):
    model, tokens, cache = tiny_sweep
    calls = 0

    def metric(logits):
        nonlocal calls
        calls += 1
        return logits.new_tensor(1.0 if calls == 1 else 1.25)

    result = get_act_patch_resid_pre(model, tokens, cache, metric, baseline=True)
    assert result.values.device.type == "mps"

    recovery = result.normalized(torch.tensor(1.0 + 1e-9, dtype=torch.float64))
    assert recovery.device.type == "cpu"
    expected = torch.full_like(recovery, 0.25 / ((1.0 + 1e-9) - 1.0), dtype=torch.float64)
    torch.testing.assert_close(recovery, expected)


def test_block_sweep_stacks_mps_and_cpu_results(tiny_sweep):
    model, tokens, cache = tiny_sweep
    calls = 0
    clean = 1.0 + 1e-9

    def metric(logits):
        nonlocal calls
        calls += 1
        # The baseline and first sweep stay on MPS; only the second sweep needs FP64.
        return np.float64(clean) if calls == 5 else logits.new_tensor(1.0)

    result = get_act_patch_block_every(model, tokens, cache, metric, baseline=True)
    assert result.baseline is not None and result.baseline.device.type == "cpu"
    expected = torch.zeros((3, 1, 3), dtype=torch.float64)
    expected[1, 0, 0] = clean - 1.0
    torch.testing.assert_close(result.effect(), expected, rtol=0, atol=0)
