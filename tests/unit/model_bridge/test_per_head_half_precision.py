"""Half-precision parity tests for per-head QKV projection and attention-result paths."""

from __future__ import annotations

import copy
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, GPT2Config, Olmo2Config, Qwen2Config
from transformers.pytorch_utils import Conv1D

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge.generalized_components.linear import LinearBridge
from transformer_lens.model_bridge.generalized_components.position_embeddings_attention import (
    PositionEmbeddingsAttentionBridge,
)
from transformer_lens.model_bridge.sources import build_bridge_from_module


def _cfg(
    *,
    d_model: int = 256,
    n_heads: int = 8,
    n_kv_heads: int = 8,
    d_head: int = 32,
    dtype: torch.dtype = torch.bfloat16,
) -> TransformerBridgeConfig:
    return TransformerBridgeConfig(
        d_model=d_model,
        d_head=d_head,
        n_layers=1,
        n_ctx=32,
        n_heads=n_heads,
        d_vocab=64,
        d_mlp=512,
        n_key_value_heads=n_kv_heads,
        default_prepend_bos=True,
        dtype=dtype,
        architecture="llama",
    )


class _FakeRoPEAttn(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        n_kv_heads: int,
        *,
        has_bias: bool,
        use_conv1d: bool,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.num_key_value_groups = n_heads // n_kv_heads
        self.scaling = head_dim**-0.5
        self.attention_dropout = 0.0
        self.layer_idx = 0

        def _proj(in_dim: int, out_dim: int) -> nn.Module:
            mod: nn.Module = (
                Conv1D(out_dim, in_dim) if use_conv1d else nn.Linear(in_dim, out_dim, bias=has_bias)
            )
            mod = mod.to(dtype=dtype)
            with torch.no_grad():
                mod.weight.normal_(0.0, in_dim**-0.5)
                if isinstance(mod, Conv1D) and not has_bias:
                    mod.bias = nn.Parameter(torch.zeros(out_dim, dtype=dtype))
                elif getattr(mod, "bias", None) is not None:
                    mod.bias.normal_(0.0, 0.1)
            return mod

        self.q_proj = _proj(d_model, n_heads * head_dim)
        self.k_proj = _proj(d_model, n_kv_heads * head_dim)
        self.v_proj = _proj(d_model, n_kv_heads * head_dim)
        self.o_proj = _proj(n_heads * head_dim, d_model)


def _wire_pea(
    cfg: TransformerBridgeConfig,
    *,
    has_bias: bool,
    use_conv1d: bool,
    dtype: torch.dtype,
) -> tuple[PositionEmbeddingsAttentionBridge, _FakeRoPEAttn]:
    attn = PositionEmbeddingsAttentionBridge(
        name="self_attn",
        config=cfg,
        submodules={
            "q": LinearBridge(name="q_proj"),
            "k": LinearBridge(name="k_proj"),
            "v": LinearBridge(name="v_proj"),
            "o": LinearBridge(name="o_proj"),
        },
    )
    hf = _FakeRoPEAttn(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        head_dim=cfg.d_head,
        n_kv_heads=cfg.n_key_value_heads or cfg.n_heads,
        has_bias=has_bias,
        use_conv1d=use_conv1d,
        dtype=dtype,
    )
    attn.set_original_component(hf)
    for name in ("q", "k", "v", "o"):
        sub = attn.submodules[name]
        sub.set_original_component(getattr(hf, f"{name}_proj"))
        if name not in attn._modules:
            attn.add_module(name, sub)
    attn.setup_hook_compatibility()
    return attn, hf


def _rope_inputs(cfg: TransformerBridgeConfig, batch: int = 2, seq: int = 12):
    torch.manual_seed(123)
    hidden = torch.randn(batch, seq, cfg.d_model, dtype=cfg.dtype)
    cos = torch.ones(1, seq, cfg.d_head, dtype=cfg.dtype)
    sin = torch.zeros(1, seq, cfg.d_head, dtype=cfg.dtype)
    return hidden, cos, sin


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("has_bias", [True, False], ids=["bias", "nobias"])
@pytest.mark.parametrize("n_kv_heads", [8, 2], ids=["mha", "gqa"])
@pytest.mark.parametrize("use_conv1d", [False, True], ids=["linear", "conv1d"])
def test_split_qkv_matches_unsplit_bit_exact_in_half_precision(
    dtype: torch.dtype,
    has_bias: bool,
    n_kv_heads: int,
    use_conv1d: bool,
) -> None:
    torch.manual_seed(0)
    cfg = _cfg(d_model=256, n_heads=8, n_kv_heads=n_kv_heads, d_head=32, dtype=dtype)
    attn, _ = _wire_pea(cfg, has_bias=has_bias, use_conv1d=use_conv1d, dtype=dtype)
    hidden, cos, sin = _rope_inputs(cfg)

    def _run(mode: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cfg.use_split_qkv_input = mode == "split_qkv"
        cfg.use_attn_in = mode == "attn_in"
        captured: dict[str, torch.Tensor] = {}
        handles = []
        for slot in ("q", "k", "v"):
            sub = attn.submodules[slot]

            def _make_cap(key: str):
                def _cap(tensor: torch.Tensor, hook: Any) -> torch.Tensor:
                    captured[key] = tensor.detach().clone()
                    return tensor

                return _cap

            handles.append(sub.hook_out.add_hook(_make_cap(slot)))
        try:
            with torch.no_grad():
                out, _ = attn(
                    hidden_states=hidden,
                    position_embeddings=(cos, sin),
                    attention_mask=None,
                )
        finally:
            for handle in handles:
                handle.hook.remove()
            for slot in ("q", "k", "v"):
                attn.submodules[slot].hook_out.remove_hooks()
        return out, captured

    ref_out, ref_qkv = _run("default")
    for mode in ("split_qkv", "attn_in"):
        cur_out, cur_qkv = _run(mode)
        for slot in ("q", "k", "v"):
            assert torch.equal(
                cur_qkv[slot], ref_qkv[slot]
            ), f"{mode} {slot} drifted in {dtype} (bias={has_bias}, conv1d={use_conv1d})"
        assert torch.equal(
            cur_out, ref_out
        ), f"{mode} attn output drifted in {dtype} (bias={has_bias}, conv1d={use_conv1d})"


def _build_bf16_bridge(arch: str, hf_config: Any, *, compat_fold: bool = False) -> Any:
    hf_config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        hf_model = AutoModelForCausalLM.from_config(hf_config).to(dtype=torch.bfloat16).eval()
        with torch.no_grad():
            for name, param in hf_model.named_parameters():
                if param.ndim > 1:
                    param.normal_(0.0, 0.05)
                elif name.endswith("bias"):
                    param.normal_(0.0, 0.1)
                elif name.endswith("weight"):
                    param.copy_(torch.rand_like(param) + 0.5)
    bridge = build_bridge_from_module(
        hf_model, arch, hf_config=copy.deepcopy(hf_config), device="cpu", dtype=torch.bfloat16
    ).eval()
    if compat_fold:
        bridge.enable_compatibility_mode(fold_ln=True)
    return bridge


@pytest.mark.parametrize(
    "arch,make_cfg,compat_fold",
    [
        (
            "Qwen2ForCausalLM",
            lambda: Qwen2Config(
                vocab_size=64,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=4,
                num_attention_heads=8,
                num_key_value_heads=2,
                max_position_embeddings=32,
            ),
            False,
        ),
        (
            "Olmo2ForCausalLM",
            lambda: Olmo2Config(
                vocab_size=64,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=4,
                num_attention_heads=8,
                num_key_value_heads=8,
                max_position_embeddings=32,
            ),
            False,
        ),
        (
            "GPT2LMHeadModel",
            lambda: GPT2Config(
                vocab_size=64,
                n_positions=32,
                n_embd=128,
                n_layer=4,
                n_head=8,
            ),
            True,
        ),
    ],
    ids=["qwen2_bf16", "olmo2_bf16", "gpt2_bf16_folded"],
)
def test_multilayer_bf16_kv_patching_has_zero_self_patch_drift(
    arch: str,
    make_cfg: Any,
    compat_fold: bool,
) -> None:
    bridge = _build_bf16_bridge(arch, make_cfg(), compat_fold=compat_fold)
    prompt_a = torch.tensor([[1, 5, 9, 13, 17, 21, 25, 29]])
    prompt_b = torch.tensor([[2, 6, 10, 14, 18, 22, 26, 30]])

    with torch.no_grad():
        baseline = bridge(prompt_b)

    bridge.set_use_split_qkv_input(True)
    try:
        with torch.no_grad():
            split_unpatched = bridge(prompt_b)
        assert torch.equal(
            split_unpatched, baseline
        ), f"{arch}: enabling use_split_qkv_input drifted bf16 logits"

        for slot in ("hook_k_input", "hook_v_input"):
            hook_name = f"blocks.1.attn.{slot}"
            cap_a: dict[str, torch.Tensor] = {}
            cap_b: dict[str, torch.Tensor] = {}

            def _capture(store: dict[str, torch.Tensor]):
                def _fn(tensor: torch.Tensor, hook: Any) -> torch.Tensor:
                    store["v"] = tensor.detach().clone()
                    return tensor

                return _fn

            def _patch(store: dict[str, torch.Tensor]):
                def _fn(tensor: torch.Tensor, hook: Any) -> torch.Tensor:
                    return store["v"]

                return _fn

            with torch.no_grad():
                bridge.run_with_hooks(prompt_a, fwd_hooks=[(hook_name, _capture(cap_a))])
                bridge.run_with_hooks(prompt_b, fwd_hooks=[(hook_name, _capture(cap_b))])
                self_patched = bridge.run_with_hooks(
                    prompt_b, fwd_hooks=[(hook_name, _patch(cap_b))]
                )
                cross_patched = bridge.run_with_hooks(
                    prompt_b, fwd_hooks=[(hook_name, _patch(cap_a))]
                )

            assert torch.equal(
                self_patched, baseline
            ), f"{arch}: self-patching {hook_name} drifted bf16 logits"
            assert not torch.equal(
                cross_patched, baseline
            ), f"{arch}: cross-patching {hook_name} had no effect"
    finally:
        bridge.set_use_split_qkv_input(False)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("has_bias", [True, False], ids=["bias", "nobias"])
@pytest.mark.parametrize("scale", [1.0, 0.25], ids=["scale1", "scale025"])
def test_use_attn_result_half_precision_parity_self_patch_and_gradients(
    dtype: torch.dtype,
    has_bias: bool,
    scale: float,
) -> None:
    torch.manual_seed(0)
    n_heads, d_head = 32, 32
    d_model = n_heads * d_head
    cfg = _cfg(d_model=d_model, n_heads=n_heads, n_kv_heads=n_heads, d_head=d_head, dtype=dtype)
    attn, hf = _wire_pea(cfg, has_bias=has_bias, use_conv1d=False, dtype=dtype)
    attn._result_contribution_scale = scale

    z_4d = torch.randn(2, 8, n_heads, d_head, dtype=dtype)
    z_flat = z_4d.reshape(2, 8, d_model)
    with torch.no_grad():
        ref = F.linear(z_flat, hf.o_proj.weight, hf.o_proj.bias)
        unhooked = attn._compute_per_head_result(z_4d, n_heads, d_head)

    tol = 1e-2 if dtype == torch.bfloat16 else 1e-3
    torch.testing.assert_close(unhooked, ref, atol=tol, rtol=tol)
    assert (unhooked.float() - ref.float()).abs().mean().item() < 1e-4

    # Capture hook_result and verify dtype + exact 0.0 self-patch drift.
    captured: dict[str, torch.Tensor] = {}

    def _cap(tensor: torch.Tensor, hook: Any) -> torch.Tensor:
        captured["result"] = tensor.detach().clone()
        return tensor

    attn.hook_result.add_hook(_cap)
    with torch.no_grad():
        cached_out = attn._compute_per_head_result(z_4d, n_heads, d_head)
    attn.hook_result.remove_hooks()
    assert captured["result"].dtype == dtype
    assert torch.equal(cached_out, unhooked)

    def _self_patch(tensor: torch.Tensor, hook: Any) -> torch.Tensor:
        return captured["result"].clone()

    attn.hook_result.add_hook(_self_patch)
    with torch.no_grad():
        self_patched = attn._compute_per_head_result(z_4d, n_heads, d_head)
    attn.hook_result.remove_hooks()
    assert torch.equal(self_patched, unhooked)

    # Head-0 ablation must match zeroing only head 0's fp32 contribution
    # (keeping the 32-head reduction shape so float32 lane rounding matches).
    w_per_head = hf.o_proj.weight.view(d_model, n_heads, d_head).permute(1, 2, 0)
    per_head_fp32 = torch.einsum("bshd,hdm->bshm", z_4d.float(), w_per_head.float())
    ablated_fp32 = per_head_fp32.clone()
    ablated_fp32[:, :, 0, :] = 0.0
    expected_ablated = (
        ablated_fp32.sum(dim=-2) + (hf.o_proj.bias.float() if has_bias else 0.0)
    ).to(dtype)

    def _ablate_head0(tensor: torch.Tensor, hook: Any) -> torch.Tensor:
        edited = tensor.clone()
        edited[:, :, 0, :] = 0
        return edited

    bwd_grads: list[torch.Tensor] = []

    def _cap_bwd(grad: torch.Tensor, hook: Any) -> None:
        bwd_grads.append(grad.detach().clone())

    z_req = z_4d.detach().clone().requires_grad_(True)
    attn.hook_result.add_hook(_ablate_head0)
    attn.hook_result.add_hook(_cap_bwd, dir="bwd")
    ablated = attn._compute_per_head_result(z_req, n_heads, d_head)
    ablated.float().sum().backward()
    attn.hook_result.remove_hooks(dir="both")

    assert torch.equal(ablated, expected_ablated)
    assert len(bwd_grads) == 1
    assert bwd_grads[0].dtype == dtype
    assert z_req.grad is not None
    assert torch.count_nonzero(z_req.grad[:, :, 0, :]) == 0
    assert torch.count_nonzero(z_req.grad[:, :, 1:, :]) > 0
