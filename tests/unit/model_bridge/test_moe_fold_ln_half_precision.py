"""Half-precision and ``rmsnorm_uses_offset`` coverage for MoE ``fold_ln`` paths.

Covers:
1. ``TransformerBridge._fold_layer_norms_into_batched_experts`` and
   ``fold_scale_into_moe_block`` in ``bf16``, ``fp16``, and ``fp64`` with and
   without ``rmsnorm_uses_offset=True``.
2. ``ProcessWeights._fold_mlp_layer_norm`` on ``ModuleList`` MoE layers in
   ``bf16``, ``fp16``, and ``fp64`` with and without ``rmsnorm_uses_offset=True``,
   alternate ``ln_2`` key reset, and skipping the fold when ``ln2_b`` is present.
"""

from types import SimpleNamespace
from typing import Dict, cast

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge.generalized_components.moe import (
    fold_scale_into_moe_block,
)
from transformer_lens.model_bridge.transformer_bridge import TransformerBridge
from transformer_lens.weight_processing import ProcessWeights

N_EXPERTS = 4
D_MODEL = 32
D_MLP = 48


class _BatchedExperts(nn.Module):
    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.is_transposed = False
        self.gate_up_proj = nn.Parameter(
            (torch.randn(N_EXPERTS, 2 * D_MLP, D_MODEL) * 0.2).to(dtype)
        )
        self.down_proj = nn.Parameter((torch.randn(N_EXPERTS, D_MODEL, D_MLP) * 0.2).to(dtype))


class _BatchedMoEBlock(nn.Module):
    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.gate = nn.Linear(D_MODEL, N_EXPERTS, bias=False).to(dtype)
        self.experts = _BatchedExperts(dtype)


class _RMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight)
        self.bias = None


def _batched_forward(
    x: torch.Tensor,
    ln2_w: torch.Tensor,
    moe: _BatchedMoEBlock,
    uses_offset: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_f = x.float()
    x_norm = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + 1e-6)
    scale = (1.0 + ln2_w.float()) if uses_offset else ln2_w.float()
    h = x_norm * scale
    router = h @ moe.gate.weight.float().T
    expert_out = torch.einsum("bd,emd->bem", h, moe.experts.gate_up_proj.float())
    gate, up = expert_out.chunk(2, dim=-1)
    hidden = F.silu(gate) * up
    out = torch.einsum("bem,edm->bed", hidden, moe.experts.down_proj.float())
    return router, out


def _moe_cfg(uses_offset: bool) -> TransformerBridgeConfig:
    cfg = TransformerBridgeConfig(
        n_layers=1,
        d_model=D_MODEL,
        d_head=8,
        n_heads=4,
        d_mlp=D_MLP,
        d_vocab=16,
        n_ctx=16,
        act_fn="silu",
        normalization_type="RMS",
        gated_mlp=True,
        rmsnorm_uses_offset=uses_offset,
    )
    cfg.num_experts = N_EXPERTS
    return cfg


def _moe_state_dict(ln2_w: torch.Tensor, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
    sd: Dict[str, torch.Tensor] = {
        "blocks.0.ln2.w": ln2_w.clone(),
        "blocks.0.mlp.W_gate.weight": (torch.randn(N_EXPERTS, D_MODEL) * 0.2).to(dtype),
    }
    for e in range(N_EXPERTS):
        sd[f"blocks.0.mlp.experts.{e}.W_in.weight"] = (torch.randn(D_MLP, D_MODEL) * 0.2).to(dtype)
        sd[f"blocks.0.mlp.experts.{e}.W_gate.weight"] = (torch.randn(D_MLP, D_MODEL) * 0.2).to(
            dtype
        )
    return sd


def _modulelist_forward(
    x: torch.Tensor, sd: Dict[str, torch.Tensor], uses_offset: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    x_f = x.float()
    x_norm = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + 1e-6)
    scale = (1.0 + sd["blocks.0.ln2.w"].float()) if uses_offset else sd["blocks.0.ln2.w"].float()
    h = x_norm * scale
    router = h @ sd["blocks.0.mlp.W_gate.weight"].float().T
    e0_gate = h @ sd["blocks.0.mlp.experts.0.W_gate.weight"].float().T
    e0_in = h @ sd["blocks.0.mlp.experts.0.W_in.weight"].float().T
    return router, F.silu(e0_gate) * e0_in


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("uses_offset", [False, True])
def test_batched_moe_fold_ln_matches_fp32_reference(dtype: torch.dtype, uses_offset: bool) -> None:
    """Folding batched experts in bf16/fp16 matches fp32 folding rounded to dtype."""
    torch.manual_seed(42)
    # Small offsets around 0 vanish under bf16 (1.0 + w) if not promoted to fp32 first.
    raw_ln2 = (
        torch.randn(D_MODEL, dtype=torch.float32) * 0.004
        if uses_offset
        else torch.rand(D_MODEL, dtype=torch.float32) + 0.5
    )
    ln2_w = raw_ln2.to(dtype)
    moe = _BatchedMoEBlock(dtype)
    ln2 = _RMSNorm(ln2_w.clone())
    gate_before = moe.gate.weight.detach().clone()
    gate_up_before = moe.experts.gate_up_proj.detach().clone()
    down_before = moe.experts.down_proj.detach().clone()
    x = torch.randn(4, D_MODEL, dtype=torch.float32)
    router_before, out_before = _batched_forward(x, ln2_w, moe, uses_offset)

    fake_bridge = cast(
        TransformerBridge,
        SimpleNamespace(
            adapter=SimpleNamespace(supports_fold_ln=True),
            cfg=SimpleNamespace(rmsnorm_uses_offset=uses_offset),
            blocks=[SimpleNamespace(ln2=ln2, mlp=moe)],
            encoder_blocks=None,
            decoder_blocks=None,
        ),
    )
    TransformerBridge._fold_layer_norms_into_batched_experts(fake_bridge)

    scale_ref = (ln2_w.float() + 1.0) if uses_offset else ln2_w.float()
    expected_gate = (gate_before.float() * scale_ref.reshape(1, -1)).to(dtype)
    expected_gate_up = (gate_up_before.float() * scale_ref.reshape(1, 1, -1)).to(dtype)
    expected_ln2 = torch.zeros_like(ln2_w) if uses_offset else torch.ones_like(ln2_w)

    assert moe.gate.weight.dtype == dtype
    assert moe.experts.gate_up_proj.dtype == dtype
    torch.testing.assert_close(moe.gate.weight, expected_gate, atol=0.0, rtol=0.0)
    torch.testing.assert_close(moe.experts.gate_up_proj, expected_gate_up, atol=0.0, rtol=0.0)
    torch.testing.assert_close(moe.experts.down_proj, down_before, atol=0.0, rtol=0.0)
    torch.testing.assert_close(ln2.weight, expected_ln2, atol=0.0, rtol=0.0)

    router_after, out_after = _batched_forward(x, ln2.weight, moe, uses_offset)
    atol = 2e-2 if dtype == torch.bfloat16 else 3e-3
    torch.testing.assert_close(router_after, router_before, atol=atol, rtol=atol)
    torch.testing.assert_close(out_after, out_before, atol=atol, rtol=atol)


def test_batched_moe_fold_ln_preserves_fp64_offset_precision() -> None:
    """float64 weights accumulate 1 + offset in float64 rather than truncating to float32."""
    torch.manual_seed(0)
    tiny_offset = torch.full((D_MODEL,), 1e-10, dtype=torch.float64)
    moe = _BatchedMoEBlock(torch.float64)
    ln2 = _RMSNorm(tiny_offset.clone())
    gate_up_before = moe.experts.gate_up_proj.detach().clone()

    fake_bridge = cast(
        TransformerBridge,
        SimpleNamespace(
            adapter=SimpleNamespace(supports_fold_ln=True),
            cfg=SimpleNamespace(rmsnorm_uses_offset=True),
            blocks=[SimpleNamespace(ln2=ln2, mlp=moe)],
            encoder_blocks=None,
            decoder_blocks=None,
        ),
    )
    TransformerBridge._fold_layer_norms_into_batched_experts(fake_bridge)

    expected = gate_up_before * (1.0 + tiny_offset).reshape(1, 1, -1)
    torch.testing.assert_close(moe.experts.gate_up_proj, expected, atol=0.0, rtol=0.0)
    assert not torch.equal(moe.experts.gate_up_proj, gate_up_before)


def test_fold_scale_into_moe_block_uses_fp32_product_for_half_target() -> None:
    """An fp32 scale near 1.0 must multiply bf16/fp16 targets in fp32 before casting."""
    torch.manual_seed(7)
    scale_fp32 = 1.0 + torch.full((D_MODEL,), 0.003, dtype=torch.float32)
    for dtype in (torch.bfloat16, torch.float16):
        moe = _BatchedMoEBlock(dtype)
        gate_up_before = moe.experts.gate_up_proj.detach().clone()
        assert fold_scale_into_moe_block(moe, scale_fp32) is True
        expected = (gate_up_before.float() * scale_fp32.reshape(1, 1, -1)).to(dtype)
        torch.testing.assert_close(moe.experts.gate_up_proj, expected, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("uses_offset", [False, True])
def test_modulelist_moe_fold_ln_half_precision_and_offset(
    dtype: torch.dtype, uses_offset: bool
) -> None:
    """ProcessWeights._fold_mlp_layer_norm handles bf16/fp16 and rmsnorm_uses_offset."""
    torch.manual_seed(42)
    raw_ln2 = (
        torch.randn(D_MODEL, dtype=torch.float32) * 0.004
        if uses_offset
        else torch.rand(D_MODEL, dtype=torch.float32) + 0.5
    )
    ln2_w = raw_ln2.to(dtype)
    cfg = _moe_cfg(uses_offset)
    original = _moe_state_dict(ln2_w, dtype)
    # Also verify alternate ln_2 key receives the matching identity value.
    original["blocks.0.ln_2.w"] = ln2_w.clone()

    processed = ProcessWeights._fold_mlp_layer_norm(
        {k: v.clone() for k, v in original.items()},
        cfg,
        layer=0,
        fold_biases=False,
        center_weights=False,
        adapter=None,
    )

    scale_ref = (ln2_w.float() + 1.0) if uses_offset else ln2_w.float()
    expected_ln2 = torch.zeros_like(ln2_w) if uses_offset else torch.ones_like(ln2_w)
    target_keys = ["blocks.0.mlp.W_gate.weight"] + [
        f"blocks.0.mlp.experts.{e}.{suffix}.weight"
        for e in range(N_EXPERTS)
        for suffix in ("W_in", "W_gate")
    ]
    for key in target_keys:
        assert processed[key].dtype == dtype
        expected = (original[key].float() * scale_ref[None, :]).to(dtype)
        torch.testing.assert_close(processed[key], expected, atol=0.0, rtol=0.0, msg=key)

    torch.testing.assert_close(processed["blocks.0.ln2.w"], expected_ln2, atol=0.0, rtol=0.0)
    torch.testing.assert_close(processed["blocks.0.ln_2.w"], expected_ln2, atol=0.0, rtol=0.0)

    x = torch.randn(4, D_MODEL, dtype=torch.float32)
    r_before, e_before = _modulelist_forward(x, original, uses_offset)
    r_after, e_after = _modulelist_forward(x, processed, uses_offset)
    atol = 2e-2 if dtype == torch.bfloat16 else 3e-3
    torch.testing.assert_close(r_after, r_before, atol=atol, rtol=atol)
    torch.testing.assert_close(e_after, e_before, atol=atol, rtol=atol)


def test_modulelist_moe_fold_ln_preserves_fp64_offset_precision() -> None:
    """ModuleList MoE fold preserves float64 precision under rmsnorm_uses_offset=True."""
    torch.manual_seed(0)
    tiny_offset = torch.full((D_MODEL,), 1e-10, dtype=torch.float64)
    cfg = _moe_cfg(uses_offset=True)
    original = _moe_state_dict(tiny_offset, torch.float64)
    processed = ProcessWeights._fold_mlp_layer_norm(
        {k: v.clone() for k, v in original.items()},
        cfg,
        layer=0,
        fold_biases=False,
        center_weights=False,
        adapter=None,
    )
    key = "blocks.0.mlp.experts.0.W_in.weight"
    expected = original[key] * (1.0 + tiny_offset)[None, :]
    torch.testing.assert_close(processed[key], expected, atol=0.0, rtol=0.0)
    assert not torch.equal(processed[key], original[key])
    torch.testing.assert_close(
        processed["blocks.0.ln2.w"], torch.zeros_like(tiny_offset), atol=0.0, rtol=0.0
    )


def test_modulelist_moe_fold_ln_skips_when_ln2_bias_present() -> None:
    """ModuleList MoE fold declines when ln2.b exists so output is not corrupted."""
    torch.manual_seed(1)
    ln2_w = torch.rand(D_MODEL, dtype=torch.float32) + 0.5
    ln2_b = torch.randn(D_MODEL, dtype=torch.float32) * 0.1
    cfg = _moe_cfg(uses_offset=False)
    cfg.normalization_type = "LN"
    original = _moe_state_dict(ln2_w, torch.float32)
    original["blocks.0.ln2.b"] = ln2_b.clone()

    processed = ProcessWeights._fold_mlp_layer_norm(
        {k: v.clone() for k, v in original.items()},
        cfg,
        layer=0,
        fold_biases=True,
        center_weights=False,
        adapter=None,
    )
    for key, tensor in original.items():
        torch.testing.assert_close(processed[key], tensor, atol=0.0, rtol=0.0, msg=key)
