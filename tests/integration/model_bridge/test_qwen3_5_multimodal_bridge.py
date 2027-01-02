"""Integration tests for the Qwen3.5 multimodal TransformerBridge.

Asserts the gated-q_proj gate signal (``hook_q_gate``) is hookable under the nested
``model.language_model.layers.*`` path — the verify suite's ``gated_hooks_fire`` benchmark
never exercises it, so this guards the gate as an interpretability surface.
"""

import pytest
import torch
from transformers import (
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
)

from transformer_lens.model_bridge import TransformerBridge

MODEL_NAME = "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink"


def _gate_hooks(bridge) -> list[str]:
    return sorted(n for n in bridge.hook_dict if n.rsplit(".", 1)[-1] == "hook_q_gate")


@pytest.fixture(scope="module")
def bridge():
    text_config = Qwen3_5TextConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        intermediate_size=32,
        vocab_size=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        full_attention_interval=2,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "rope_type": "default",
        },
    )
    vision_config = Qwen3_5VisionConfig(
        depth=1,
        hidden_size=16,
        intermediate_size=32,
        num_heads=2,
        in_channels=3,
        patch_size=2,
        spatial_merge_size=1,
        out_hidden_size=16,
        num_position_embeddings=16,
    )
    config = Qwen3_5Config(text_config=text_config, vision_config=vision_config)
    model = Qwen3_5ForConditionalGeneration(config).eval()
    return build_bridge_from_module(
        model,
        "Qwen3_5ForConditionalGeneration",
        hf_config=config,
        device="cpu",
        dtype=torch.float32,
    )


def test_hook_q_gate_fires_under_nested_language_model_path(bridge):
    """hook_q_gate must register AND fire on full-attention layers nested under
    model.language_model.layers.*, with the correct gate shape."""
    assert getattr(bridge.cfg, "gated_q_proj", False) is True

    gate_hooks = _gate_hooks(bridge)
    # Layer 1 is the full-attention layer; layer 0 is GatedDeltaNet (no full attn,
    # hence no gate hook). The tiny fixture has exactly one full-attention layer.
    assert gate_hooks == ["blocks.1.attn.hook_q_gate"], gate_hooks

    captured: dict[str, torch.Tensor] = {}

    def capture(name):
        def fn(tensor, hook):
            captured[name] = tensor.detach()
            return tensor

        return fn

    with torch.no_grad():
        bridge.run_with_hooks(
            torch.tensor([[1, 2, 3]]),
            fwd_hooks=[(n, capture(n)) for n in gate_hooks],
        )

    gate = captured.get("blocks.1.attn.hook_q_gate")
    assert gate is not None, "hook_q_gate did not fire under the nested path"
    # Gate is per-head over the query: (batch, seq, n_heads * d_head).
    assert gate.shape[-1] == bridge.cfg.n_heads * bridge.cfg.d_head
    assert torch.isfinite(gate).all()
    # A real (non-degenerate) gate signal, not an all-zero placeholder.
    assert gate.float().std() > 0


@pytest.mark.filterwarnings("ignore:A forward hook edited")
@pytest.mark.parametrize("norm", ["blocks.0.ln1", "ln_final"])
def test_identity_norm_edit_preserves_logits(bridge, norm):
    """HF's Qwen3_5RMSNorm scales by (1 + weight); the bridge's edit fallback must match it."""
    tokens = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        clean = bridge(tokens)
        edited = bridge.run_with_hooks(
            tokens,
            fwd_hooks=[(f"{norm}.hook_scale", lambda t, hook: t.clone())],
        )
    assert ((edited - clean).norm() / clean.norm()).item() < 1e-5
