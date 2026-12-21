"""Unit tests for SiglipArchitectureAdapter's component mapping and config."""

from types import SimpleNamespace
from typing import Any

from transformers import AutoModel, AutoModelForImageClassification

from transformer_lens.config.transformer_bridge_config import TransformerBridgeConfig
from transformer_lens.model_bridge.generalized_components import (
    BlockBridge,
    NormalizationBridge,
)
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)
from transformer_lens.model_bridge.generalized_components.vision_classifier_head import (
    VisionClassifierHeadBridge,
)
from transformer_lens.model_bridge.sources._hf_format import (
    determine_architecture_from_hf_config,
)
from transformer_lens.model_bridge.sources.transformers import (
    get_hf_model_class_for_architecture,
)
from transformer_lens.model_bridge.supported_architectures.siglip import (
    SiglipArchitectureAdapter,
)

NUM_PATCHES = 196  # a 224 px image in 16 px patches, with no CLS token


def _adapter(vision_config: Any = None, d_vocab: int = -1) -> SiglipArchitectureAdapter:
    cfg = TransformerBridgeConfig(
        d_model=32,
        d_head=8,
        n_heads=4,
        n_layers=2,
        n_ctx=197,  # the generic mapping counts a CLS token SigLIP does not have
        d_vocab=d_vocab,
        architecture="SiglipVisionModel",
    )
    if vision_config is not None:
        setattr(cfg, "vision_config", vision_config)
    return SiglipArchitectureAdapter(cfg)


def _tower(head: Any = None) -> SimpleNamespace:
    return SimpleNamespace(embeddings=SimpleNamespace(num_patches=NUM_PATCHES), head=head)


def _names(component: GeneralizedComponent) -> dict[str, str]:
    return {key: sub.name for key, sub in component.submodules.items()}


class TestSiglipComponentMapping:
    def test_bare_tower_maps_its_modules_at_the_root(self) -> None:
        adapter = _adapter()
        adapter.prepare_model(_tower())
        assert {key: component.name for key, component in adapter.component_mapping.items()} == {
            "embed": "embeddings",
            "blocks": "encoder.layers",
            "ln_final": "post_layernorm",
        }

    def test_blocks_map_the_encoder_layer_modules(self) -> None:
        blocks = _adapter().component_mapping["blocks"]
        assert _names(blocks) == {
            "ln1": "layer_norm1",
            "attn": "self_attn",
            "ln2": "layer_norm2",
            "mlp": "mlp",
        }
        assert _names(blocks.submodules["attn"]) == {
            "q": "q_proj",
            "k": "k_proj",
            "v": "v_proj",
            "o": "out_proj",
        }
        assert _names(blocks.submodules["mlp"]) == {"in": "fc1", "out": "fc2"}

    def test_classifier_maps_the_tower_under_vision_model_and_leaves_its_head_out(self) -> None:
        adapter = _adapter()
        adapter.prepare_model(
            SimpleNamespace(vision_model=_tower(head=object()), classifier=object())
        )
        mapping = adapter.component_mapping
        assert {key: (type(component), component.name) for key, component in mapping.items()} == {
            # VisionEmbeddingsBridge would pass bool_masked_pos, which SiglipVisionEmbeddings rejects.
            "embed": (GeneralizedComponent, "vision_model.embeddings"),
            "blocks": (BlockBridge, "vision_model.encoder.layers"),
            "ln_final": (NormalizationBridge, "vision_model.post_layernorm"),
            "unembed": (VisionClassifierHeadBridge, "classifier"),
        }

    def test_bare_tower_maps_its_attention_pooling_head_as_pooler(self) -> None:
        adapter = _adapter()
        adapter.prepare_model(_tower(head=object()))
        pooler = adapter.component_mapping["pooler"]
        assert (type(pooler), pooler.name) == (GeneralizedComponent, "head")


class TestSiglipNoClsToken:
    def test_n_ctx_counts_patches_only(self) -> None:
        adapter = _adapter()
        adapter.prepare_model(_tower())
        assert adapter.cfg.n_ctx == NUM_PATCHES


class TestSiglipTwoTowerCheckpoint:
    def test_a_two_tower_config_is_read_from_its_vision_tower(self) -> None:
        # The generic mapping filled cfg from the text tower: its vocabulary and shapes.
        vision = SimpleNamespace(
            hidden_size=48,
            num_attention_heads=6,
            num_hidden_layers=3,
            intermediate_size=96,
            layer_norm_eps=1e-6,
            hidden_act="gelu_pytorch_tanh",
        )
        cfg = _adapter(vision_config=vision, d_vocab=32000).cfg
        assert (cfg.d_model, cfg.n_heads, cfg.d_head, cfg.n_layers, cfg.d_mlp) == (48, 6, 8, 3, 96)
        assert (cfg.eps, cfg.act_fn) == (1e-6, "gelu_pytorch_tanh")
        assert cfg.d_vocab == -1

    def test_tower_loaded_from_a_two_tower_checkpoint_routes_to_the_adapter(self) -> None:
        config = SimpleNamespace(model_type="siglip_vision_model", architectures=None)
        assert determine_architecture_from_hf_config(config) == "SiglipVisionModel"


class TestSiglipLoaderClass:
    """boot_transformers picks the HF auto class from the vision sets in utilities/architectures.py."""

    def test_classifier_loads_via_image_classification_auto_class(self) -> None:
        assert (
            get_hf_model_class_for_architecture("SiglipForImageClassification")
            is AutoModelForImageClassification
        )

    def test_bare_tower_loads_via_auto_model(self) -> None:
        assert get_hf_model_class_for_architecture("SiglipVisionModel") is AutoModel
