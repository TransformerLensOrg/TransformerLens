"""Integration tests for the Qwen3.5-MoE architecture adapters."""

import pytest
import torch
from transformers import (
    Qwen3_5MoeConfig,
    Qwen3_5MoeForConditionalGeneration,
    Qwen3_5MoeTextConfig,
    Qwen3_5MoeVisionConfig,
)

from transformer_lens.model_bridge.sources import build_bridge_from_module


@pytest.fixture(scope="module")
def bridge():
    text_config = Qwen3_5MoeTextConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        intermediate_size=32,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=2,
        num_experts_per_tok=1,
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
    vision_config = Qwen3_5MoeVisionConfig(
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
    config = Qwen3_5MoeConfig(text_config=text_config, vision_config=vision_config)
    model = Qwen3_5MoeForConditionalGeneration(config).eval()
    return build_bridge_from_module(
        model,
        "Qwen3_5MoeForConditionalGeneration",
        hf_config=config,
        device="cpu",
        dtype=torch.float32,
    )


class TestQwen3_5MoeBridgeCreation:
    def test_routes_to_multimodal_moe_adapter(self, bridge):
        from transformer_lens.model_bridge.supported_architectures.qwen3_5_moe import (
            Qwen3_5MoeMultimodalArchitectureAdapter,
        )

        assert isinstance(bridge.adapter, Qwen3_5MoeMultimodalArchitectureAdapter)
        assert bridge.cfg.is_multimodal is True

    def test_has_vision_and_language_components(self, bridge):
        assert hasattr(bridge, "vision_encoder")
        assert hasattr(bridge, "vision_projector")
        assert hasattr(bridge, "embed")
        assert hasattr(bridge, "unembed")

    def test_hybrid_layer_types_respected(self, bridge):
        """Layer 0 is GatedDeltaNet (linear_attn), layer 1 full attention in the tiny checkpoint."""
        layer_types = bridge.original_model.config.text_config.layer_types
        assert layer_types == ["linear_attention", "full_attention"]
        hook_keys = set(bridge.hook_dict.keys())
        # startswith: the vision tower registers its own vision_encoder.blocks.*.attn hooks
        assert any(k.startswith("blocks.0.linear_attn") for k in hook_keys)
        assert not any(k.startswith("blocks.0.attn.") for k in hook_keys)
        assert any(k.startswith("blocks.1.attn.") for k in hook_keys)
        assert not any(k.startswith("blocks.1.linear_attn") for k in hook_keys)


class TestQwen3_5MoeForwardEquivalence:
    def test_forward_matches_hf(self, bridge, sample_tokens):
        hf_model = bridge.original_model
        with torch.no_grad():
            bridge_out = bridge(sample_tokens)
            hf_out = hf_model(input_ids=sample_tokens).logits
        max_diff = (bridge_out - hf_out).abs().max().item()
        assert max_diff < 1e-5, f"Bridge vs HF max diff = {max_diff}"


class TestQwen3_5MoeHooks:
    def test_moe_mlp_and_hybrid_attention_hooks_fire(self, bridge, sample_tokens):
        d_model = bridge.cfg.d_model
        captured = {}

        def grab(tensor, hook):
            captured[hook.name] = tuple(tensor.shape)

        hooks = [
            "blocks.0.mlp.hook_out",
            "blocks.0.linear_attn.hook_out",
            "blocks.1.attn.hook_out",
        ]
        with torch.no_grad():
            bridge.run_with_hooks(
                sample_tokens,
                use_cache=False,
                fwd_hooks=[(name, grab) for name in hooks],
            )
        seq = sample_tokens.shape[1]
        for name in hooks:
            assert captured.get(name) == (1, seq, d_model), f"{name}: {captured.get(name)}"

    def test_moe_block_is_delegated_hf_module(self, bridge):
        from transformer_lens.model_bridge.generalized_components import MoEBridge

        hf_model = bridge.original_model
        assert isinstance(bridge.blocks[0].mlp, MoEBridge)
        assert bridge.blocks[0].mlp is hf_model.model.language_model.layers[0].mlp


class TestQwen3_5MoeRMSNormOffset:
    @pytest.mark.filterwarnings("ignore:A forward hook edited")
    @pytest.mark.parametrize("norm", ["blocks.0.ln1", "ln_final"])
    def test_identity_norm_edit_preserves_logits(self, bridge, sample_tokens, norm):
        """HF's Qwen3_5MoeRMSNorm scales by (1 + weight); the bridge's edit fallback must too."""
        with torch.no_grad():
            clean = bridge(sample_tokens)
            edited = bridge.run_with_hooks(
                sample_tokens, fwd_hooks=[(f"{norm}.hook_scale", lambda t, hook: t.clone())]
            )
        assert ((edited - clean).norm() / clean.norm()).item() < 1e-5
