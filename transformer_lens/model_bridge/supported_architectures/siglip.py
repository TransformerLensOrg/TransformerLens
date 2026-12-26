"""SigLIP vision adapter: `SiglipForImageClassification` and the bare `SiglipVisionModel`."""

from typing import Any, Dict

from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.generalized_components import (
    BlockBridge,
    LinearBridge,
    MLPBridge,
    NormalizationBridge,
    VisionAttentionBridge,
)
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)
from transformer_lens.model_bridge.generalized_components.vision_classifier_head import (
    VisionClassifierHeadBridge,
)


class SiglipArchitectureAdapter(ArchitectureAdapter):
    """Architecture adapter for SigLIP vision towers, bare or with an image classifier."""

    supports_generation: bool = False
    applicable_phases: list[int] = [1]

    def __init__(self, cfg: Any) -> None:
        super().__init__(cfg)

        tower = getattr(cfg, "vision_config", None)
        if tower is not None:
            # SiglipConfig nests both towers, and the generic mapping read the unused text one.
            self.cfg.d_vocab = -1
            self.cfg.d_model = tower.hidden_size
            self.cfg.n_heads = tower.num_attention_heads
            self.cfg.d_head = tower.hidden_size // tower.num_attention_heads
            self.cfg.n_layers = tower.num_hidden_layers
            self.cfg.d_mlp = tower.intermediate_size
            self.cfg.eps = tower.layer_norm_eps
            self.cfg.act_fn = tower.hidden_act
        self.cfg.is_visual_model = True
        self.cfg.normalization_type = "LN"
        self.cfg.positional_embedding_type = "standard"
        self.cfg.final_rms = False
        self.cfg.gated_mlp = False
        self.cfg.attn_only = False

        self.weight_processing_conversions = {
            **self._qkvo_weight_conversions(include_biases=True),
        }

        self.component_mapping = self._build_component_mapping(prefix="", with_classifier=False)

    def _build_component_mapping(self, prefix: str, with_classifier: bool) -> Dict[str, Any]:
        p = prefix
        mapping: Dict[str, Any] = {
            # VisionEmbeddingsBridge passes bool_masked_pos, which SiglipVisionEmbeddings rejects.
            "embed": GeneralizedComponent(name=f"{p}embeddings"),
            "blocks": BlockBridge(
                name=f"{p}encoder.layers",
                submodules={
                    "ln1": NormalizationBridge(
                        name="layer_norm1", config=self.cfg, use_native_layernorm_autograd=True
                    ),
                    "attn": VisionAttentionBridge(
                        name="self_attn",
                        config=self.cfg,
                        dropout_attr="dropout",
                        submodules={
                            "q": LinearBridge(name="q_proj"),
                            "k": LinearBridge(name="k_proj"),
                            "v": LinearBridge(name="v_proj"),
                            "o": LinearBridge(name="out_proj"),
                        },
                    ),
                    "ln2": NormalizationBridge(
                        name="layer_norm2", config=self.cfg, use_native_layernorm_autograd=True
                    ),
                    "mlp": MLPBridge(
                        name="mlp",
                        config=self.cfg,
                        submodules={
                            "in": LinearBridge(name="fc1"),
                            "out": LinearBridge(name="fc2"),
                        },
                    ),
                },
            ),
            "ln_final": NormalizationBridge(
                name=f"{p}post_layernorm", config=self.cfg, use_native_layernorm_autograd=True
            ),
        }
        if with_classifier:
            # HF averages post_layernorm over positions first, so unembed.hook_in holds that mean.
            mapping["unembed"] = VisionClassifierHeadBridge(name="classifier")
        return mapping

    def prepare_model(self, hf_model: Any) -> None:
        """Map the tower inside a classifier under `vision_model`, or a bare tower at the root."""
        with_classifier = hasattr(hf_model, "classifier")
        tower = hf_model.vision_model if with_classifier else hf_model
        self.component_mapping = self._build_component_mapping(
            prefix="vision_model." if with_classifier else "", with_classifier=with_classifier
        )
        # The classifier runs the attention-pooling head too, but its logits read the mean instead.
        if not with_classifier and getattr(tower, "head", None) is not None:
            self.component_mapping["pooler"] = GeneralizedComponent(name="head")
        # Patch tokens only: SigLIP has no CLS token.
        self.cfg.n_ctx = tower.embeddings.num_patches
