"""XGLM architecture adapter.

Supports XGLMForCausalLM (facebook/xglm-*).
Assumes add_cross_attention=False (all published XGLM checkpoints).
"""

from typing import Any, Optional

import torch

from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.generalized_components import (
    BlockBridge,
    EmbeddingBridge,
    LinearBridge,
    MLPBridge,
    NormalizationBridge,
    PosEmbedBridge,
    UnembeddingBridge,
)
from transformer_lens.model_bridge.supported_architectures.opt import (
    _OptAttentionBridge,
)


class _XGLMAttentionBridge(_OptAttentionBridge):
    """XGLM's attention is OPT's, except in how HF masks and softmaxes the scores."""

    def _mask_scores(
        self, scores: torch.Tensor, attention_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        scores = super()._mask_scores(scores, attention_mask)
        if self.compatibility_mode:
            return scores
        # A negative score plus HF's finite mask value overflows to -inf in float16.
        return scores.clamp(min=torch.finfo(scores.dtype).min)

    def _softmax(self, scores: torch.Tensor) -> torch.Tensor:
        dtype = torch.float32 if scores.dtype == torch.float16 else None
        return self._masked_softmax(scores, dtype=dtype).to(scores.dtype)


class XGLMArchitectureAdapter(ArchitectureAdapter):
    """Architecture adapter for XGLM models.

    XGLM uses pre-norm LayerNorm, sinusoidal positional embeddings (no
    learnable weights), standard MHA with separate q/k/v/out_proj, and a
    2-layer MLP (fc1/fc2) that lives directly on the decoder block rather
    than inside an mlp sub-module.

    All attention projections and fc1/fc2 carry biases. lm_head has no bias.
    Embeddings are scaled by sqrt(d_model) at runtime in XGLMScaledWordEmbedding.

    Optional Parameters (may not exist in state_dict):
    --------------------------------------------------
    None — all published XGLM checkpoints include all parameters listed above.
    """

    def __init__(self, cfg: Any) -> None:
        """Initialize the XGLM architecture adapter."""
        super().__init__(cfg)

        # LayerNorm throughout (not RMSNorm)
        self.cfg.normalization_type = "LN"
        # Sinusoidal positional embeddings — added to token embeddings before blocks,
        # no learnable weights, no RoPE
        self.cfg.positional_embedding_type = "standard"
        self.cfg.final_rms = False
        # Standard 2-layer MLP (fc1 -> gelu -> fc2), no gate projection
        self.cfg.gated_mlp = False
        self.cfg.attn_only = False
        self.cfg.uses_rms_norm = False

        # Sinusoidal positional embeddings have no weights in the state_dict, so
        # center_writing_weights cannot center pos_embed.  Disable it for XGLM.
        self.supports_center_writing_weights = False

        # Standard MHA: n_heads == n_kv_heads for all XGLM sizes
        self.weight_processing_conversions = {
            **self._qkvo_weight_conversions(),
        }

        self.component_mapping = {
            "embed": EmbeddingBridge(name="model.embed_tokens"),
            # Sinusoidal table (a non-persistent "weights" buffer, not in the
            # state_dict). HF adds it to the scaled token embedding before block 0.
            "pos_embed": PosEmbedBridge(name="model.embed_positions"),
            "blocks": BlockBridge(
                name="model.layers",
                # fc2 IS the mlp output (no container fires hook_out). No
                # hook_mlp_in override: pre-norm, the block already provides it.
                hook_alias_overrides={"hook_mlp_out": "mlp.out.hook_out"},
                submodules={
                    "ln1": NormalizationBridge(
                        name="self_attn_layer_norm",  # pre-attn norm on XGLMDecoderLayer
                        config=self.cfg,
                        use_native_layernorm_autograd=True,
                    ),
                    "attn": _XGLMAttentionBridge(
                        name="self_attn",
                        config=self.cfg,
                        requires_attention_mask=True,
                        attention_mask_4d=True,  # (batch, 1, tgt_len, src_len)
                        submodules={
                            "q": LinearBridge(name="q_proj"),
                            "k": LinearBridge(name="k_proj"),
                            "v": LinearBridge(name="v_proj"),
                            "o": LinearBridge(name="out_proj"),  # out_proj, not o_proj
                        },
                    ),
                    "ln2": NormalizationBridge(
                        name="final_layer_norm",  # pre-MLP norm on XGLMDecoderLayer
                        config=self.cfg,
                        use_native_layernorm_autograd=True,
                    ),
                    # fc1/fc2 live directly on XGLMDecoderLayer — no "mlp" container.
                    # Containerless fc1/fc2, as BERT (XGLM stays 3D — no
                    # unflatten needed, unlike OPT).
                    "mlp": MLPBridge(
                        name=None,
                        config=self.cfg,
                        submodules={
                            "in": LinearBridge(name="fc1"),
                            "out": LinearBridge(name="fc2"),
                        },
                    ),
                },
            ),
            "ln_final": NormalizationBridge(
                name="model.layer_norm",  # note: layer_norm, not norm
                config=self.cfg,
                use_native_layernorm_autograd=True,
            ),
            "unembed": UnembeddingBridge(name="lm_head"),
        }
