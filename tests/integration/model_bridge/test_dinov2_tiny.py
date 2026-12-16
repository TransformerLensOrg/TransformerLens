"""Tiny from_config DINOv2 tests: CI stand-in for the slow real-weights parity file."""

import copy

import pytest
import torch
from transformers import (
    AutoModel,
    Dinov2Config,
    Dinov2WithRegistersConfig,
    PreTrainedConfig,
)

from transformer_lens.model_bridge.sources import build_bridge_from_module

N_LAYERS = 2
# The checkpoints use 4; another ratio shows mlp_ratio reaches the adapter.
MLP_RATIO = 3
ATOL = 1e-5


def _config(variant: str) -> PreTrainedConfig:
    kwargs = dict(
        hidden_size=32,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        mlp_ratio=MLP_RATIO,
        image_size=28,
        patch_size=7,
    )
    if variant == "registers":
        return Dinov2WithRegistersConfig(num_register_tokens=2, **kwargs)
    return Dinov2Config(use_swiglu_ffn=variant == "swiglu", **kwargs)


@pytest.fixture(scope="module", params=["plain", "swiglu", "registers"])
def reference(request):
    torch.manual_seed(0)
    model = AutoModel.from_config(_config(request.param), attn_implementation="eager").eval()
    # HF initializes biases to zero and each layer scale to a constant, which would hide
    # a misplaced hook or fold.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("lambda1"):
                param.uniform_(0.5, 1.5)
            elif name.endswith("bias"):
                param.uniform_(-0.5, 0.5)
    return model


def _bridge(reference):
    return build_bridge_from_module(
        copy.deepcopy(reference),
        type(reference).__name__,
        hf_config=copy.deepcopy(reference.config),
        tokenizer=None,
        dtype=torch.float32,
        device="cpu",
    )


@pytest.fixture(scope="module")
def bridge(reference):
    return _bridge(reference)


@pytest.fixture(scope="module")
def pixel_values():
    # 35x42 is off the 28x28 grid the position embeddings were built for.
    return torch.randn(2, 3, 35, 42, generator=torch.Generator().manual_seed(1))


@pytest.fixture(scope="module")
def run(bridge, pixel_values):
    with torch.no_grad():
        return bridge.run_with_cache(pixel_values)


class TestDinov2TinyBridgeCreation:
    def test_d_mlp_matches_hf_mlp_width(self, bridge):
        assert bridge.cfg.d_mlp == bridge.blocks[0].mlp.out.original_component.in_features


class TestDinov2TinyForwardEquivalence:
    def test_forward_matches_hf(self, reference, pixel_values, run):
        out, _ = run
        with torch.no_grad():
            expected = reference(pixel_values=pixel_values).last_hidden_state
        torch.testing.assert_close(out, expected, rtol=0, atol=ATOL)


class TestDinov2TinyHFDelegation:
    def test_bridges_are_installed_in_the_hf_modules(self, bridge):
        layer = bridge.original_model.encoder.layer[0]
        attention = layer.attention
        # transformers 5.18 flattened Dinov2Attention; before it, _Dinov2AttentionBridge
        # calls attention.attention and attention.output itself.
        if hasattr(attention, "q_proj"):
            q, o = attention.q_proj, attention.o_proj
        else:
            q, o = attention.attention.query, attention.output.dense
        assert bridge.blocks[0].attn.q is q
        assert bridge.blocks[0].attn.o is o
        assert bridge.blocks[0].ls1 is layer.layer_scale1
        assert bridge.blocks[0].ls2 is layer.layer_scale2


class TestDinov2TinyHookShapes:
    def test_head_and_neuron_hooks_fire_with_expected_shapes(self, bridge, run):
        out, cache = run
        batch, seq, _ = out.shape
        heads = (batch, seq, bridge.cfg.n_heads, bridge.cfg.d_head)
        for i in range(N_LAYERS):
            for name in ("hook_q", "hook_k", "hook_v", "hook_z"):
                assert cache[f"blocks.{i}.attn.{name}"].shape == heads
            assert cache[f"blocks.{i}.mlp.hook_post"].shape == (batch, seq, bridge.cfg.d_mlp)


class TestDinov2TinyLayerScale:
    def test_residual_stream_is_the_sum_of_hooked_writes(self, run):
        _, cache = run
        for i in range(N_LAYERS):
            resid_mid = cache[f"blocks.{i}.hook_resid_pre"] + cache[f"blocks.{i}.hook_attn_out"]
            torch.testing.assert_close(cache[f"blocks.{i}.hook_resid_mid"], resid_mid)
            resid_post = resid_mid + cache[f"blocks.{i}.hook_mlp_out"]
            torch.testing.assert_close(cache[f"blocks.{i}.hook_resid_post"], resid_post)

    def test_weight_processing_leaves_layer_scaled_writes_uncentered(self, reference, pixel_values):
        bridge = _bridge(reference)
        # fold_ln and center_unembed need an unembedding, which a bare encoder lacks.
        with pytest.warns(UserWarning, match="center_writing_weights"):
            bridge.process_weights(fold_ln=False, center_unembed=False)
        with torch.no_grad():
            expected = reference(pixel_values=pixel_values).last_hidden_state
            torch.testing.assert_close(bridge(pixel_values), expected, rtol=0, atol=ATOL)


class TestDinov2TinyAttentionPattern:
    def test_hook_pattern_matches_hf_attentions(self, reference, pixel_values, run):
        _, cache = run
        with torch.no_grad():
            attentions = reference(pixel_values=pixel_values, output_attentions=True).attentions
        for i in range(N_LAYERS):
            torch.testing.assert_close(cache[f"blocks.{i}.attn.hook_pattern"], attentions[i])
