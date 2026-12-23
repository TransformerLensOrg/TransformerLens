"""Nemotron architecture adapter.

NVIDIA's dense Nemotron-3/4 and Minitron families (``NemotronForCausalLM``):
llama-shaped GQA decoder with three quirks — LayerNorm1P normalization
(zero-centered gamma, applied as ``weight + 1``), a non-gated squared-ReLU
MLP (``up_proj``/``down_proj`` only), and partial rotary embeddings
(rotary factor 0.5).
"""

from typing import Any

from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.generalized_components import (
    BlockBridge,
    EmbeddingBridge,
    LinearBridge,
    NormalizationBridge,
    PositionEmbeddingsAttentionBridge,
    RotaryEmbeddingBridge,
    UnembeddingBridge,
)


class NemotronArchitectureAdapter(ArchitectureAdapter):
    """Architecture adapter for NemotronForCausalLM models."""

    _testing_eager = "config"
    # LayerNorm1P stores gamma as an offset from 1; subclasses with plain LayerNorm set False.
    _layernorm_weight_offset = True

    def __init__(self, cfg: Any) -> None:
        """Initialize the Nemotron architecture adapter."""
        super().__init__(cfg)

        self.cfg.normalization_type = "LN"
        self.cfg.positional_embedding_type = "rotary"
        self.cfg.final_rms = False
        self.cfg.gated_mlp = False
        self.cfg.attn_only = False

        offset = self._layernorm_weight_offset
        # Block folding would fold the stored weight without the offset, so block norms stay raw;
        # the ln_final fold applies rmsnorm_uses_offset.
        self.supports_fold_ln = not offset
        self.supports_fold_final_ln = True
        self.supports_center_writing_weights = not offset
        # Read by analysis tools (DLA, path patching, SVD); the bridge's own norm paths
        # use the per-norm uses_weight_offset below.
        self.cfg.rmsnorm_uses_offset = offset

        self.weight_processing_conversions = {
            **self._qkvo_weight_conversions(),
        }

        self.component_mapping = {
            "embed": EmbeddingBridge(name="model.embed_tokens"),
            "rotary_emb": RotaryEmbeddingBridge(name="model.rotary_emb", config=self.cfg),
            "blocks": BlockBridge(
                name="model.layers",
                submodules={
                    # LayerNorm1P applies gamma as (weight + 1); delegate to the
                    # native module rather than reimplementing LN without the offset.
                    "ln1": NormalizationBridge(
                        name="input_layernorm",
                        config=self.cfg,
                        use_native_layernorm_autograd=True,
                        uses_weight_offset=offset,
                    ),
                    "attn": PositionEmbeddingsAttentionBridge(
                        name="self_attn",
                        config=self.cfg,
                        submodules={
                            "q": LinearBridge(name="q_proj"),
                            "k": LinearBridge(name="k_proj"),
                            "v": LinearBridge(name="v_proj"),
                            "o": LinearBridge(name="o_proj"),
                        },
                        requires_attention_mask=True,
                        requires_position_embeddings=True,
                    ),
                    "ln2": NormalizationBridge(
                        name="post_attention_layernorm",
                        config=self.cfg,
                        use_native_layernorm_autograd=True,
                        uses_weight_offset=offset,
                    ),
                    "mlp": self._ungated_mlp(),
                },
            ),
            "ln_final": NormalizationBridge(
                name="model.norm",
                config=self.cfg,
                use_native_layernorm_autograd=True,
                uses_weight_offset=offset,
            ),
            "unembed": UnembeddingBridge(name="lm_head", config=self.cfg),
        }
