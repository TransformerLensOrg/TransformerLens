"""Unit tests for Dinov2ArchitectureAdapter's component mapping.

Forward parity, hook placement, d_mlp and weight processing run on random weights in
tests/integration/model_bridge/test_dinov2_tiny.py.
"""

from transformers import Dinov2Config, Dinov2Model

from transformer_lens.config.transformer_bridge_config import TransformerBridgeConfig
from transformer_lens.model_bridge.generalized_components import (
    GatedMLPBridge,
    JointGateUpMLPBridge,
    MLPBridge,
)
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)
from transformer_lens.model_bridge.supported_architectures.dinov2 import (
    Dinov2ArchitectureAdapter,
)


def _adapter(use_swiglu_ffn: bool = False) -> Dinov2ArchitectureAdapter:
    cfg = TransformerBridgeConfig(
        d_model=32,
        d_head=8,
        n_heads=4,
        n_layers=2,
        n_ctx=17,
        d_vocab=1,
        architecture="Dinov2Model",
    )
    setattr(cfg, "use_swiglu_ffn", use_swiglu_ffn)
    return Dinov2ArchitectureAdapter(cfg)


def _hf_layer(use_swiglu_ffn: bool = False):
    """Layer 0 of a tiny Dinov2Model from the installed transformers."""
    config = Dinov2Config(
        hidden_size=32, num_hidden_layers=1, num_attention_heads=4, use_swiglu_ffn=use_swiglu_ffn
    )
    return Dinov2Model(config).encoder.layer[0]


def _names(component: GeneralizedComponent) -> dict[str, str]:
    return {key: sub.name for key, sub in component.submodules.items()}


class TestDinov2ComponentMapping:
    def test_top_level_paths(self) -> None:
        mapping = _adapter().component_mapping
        assert {key: component.name for key, component in mapping.items()} == {
            "embed": "embeddings",
            "blocks": "encoder.layer",
            "ln_final": "layernorm",
        }

    def test_block_paths_include_both_layer_scales(self) -> None:
        assert _names(_adapter().component_mapping["blocks"]) == {
            "ln1": "norm1",
            "attn": "attention",
            "ls1": "layer_scale1",
            "ln2": "norm2",
            "mlp": "mlp",
            "ls2": "layer_scale2",
        }

    def test_attention_paths_match_installed_transformers(self) -> None:
        """transformers 5.18 flattened Dinov2Attention into q_proj/k_proj/v_proj/o_proj."""
        attn = _adapter().component_mapping["blocks"].submodules["attn"]
        if hasattr(_hf_layer().attention, "q_proj"):
            expected = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj"}
        else:
            expected = {
                "q": "attention.query",
                "k": "attention.key",
                "v": "attention.value",
                "o": "output.dense",
            }
        assert _names(attn) == expected

    def test_mlp_wraps_fc1_and_fc2(self) -> None:
        mlp = _adapter().component_mapping["blocks"].submodules["mlp"]
        assert type(mlp) is MLPBridge
        assert _names(mlp) == {"in": "fc1", "out": "fc2"}


class TestDinov2SwiGLU:
    def test_swiglu_mlp_paths_match_installed_transformers(self) -> None:
        """transformers 5.18 split the fused weights_in into gate_proj and up_proj."""
        mlp = _adapter(use_swiglu_ffn=True).component_mapping["blocks"].submodules["mlp"]
        if hasattr(_hf_layer(use_swiglu_ffn=True).mlp, "gate_proj"):
            assert type(mlp) is GatedMLPBridge
            assert _names(mlp) == {"gate": "gate_proj", "in": "up_proj", "out": "down_proj"}
        else:
            assert isinstance(mlp, JointGateUpMLPBridge)
            assert mlp.fused_attr == "weights_in"
            assert mlp.submodules["out"].name == "weights_out"
