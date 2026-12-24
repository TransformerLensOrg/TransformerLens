"""T5 architecture adapter."""

import inspect
from typing import Any, Optional

import torch

from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.generalized_components import (
    AttentionBridge,
    EmbeddingBridge,
    LinearBridge,
    MLPBridge,
    PosEmbedBridge,
    RMSNormalizationBridge,
    T5BlockBridge,
    UnembeddingBridge,
)


class _T5AttentionBridge(AttentionBridge):
    """Runs the eager steps of HF's T5Attention itself, so hook_attn_scores holds the
    pre-softmax scores and edits to it or hook_pattern reach the output.

    Covers encoder and decoder self-attention and cross-attention, with their caches. The
    position bias is computed by a stack's first layer and handed on to the others.
    """

    computes_attention_itself: bool = True

    def set_original_component(self, original_component: torch.nn.Module) -> None:
        """Set the HF module and replace its forward."""
        # Before transformers 5.15, T5Attention adds the mask to the position bias it hands on,
        # softmaxes in float32 and returns the pattern only when asked to.
        parameters = inspect.signature(original_component.forward).parameters
        self._mask_in_position_bias = "output_attentions" in parameters
        # Under sdpa HF passes a causal decoder no mask and relies on this flag. Set it before
        # wrapping: afterwards the assignment would go to the HF module.
        self.is_causal = getattr(original_component, "is_causal", False)
        super().set_original_component(original_component)
        setattr(original_component, "forward", self._attend)

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        attention: Any = self.original_component
        output, *rest = attention(self.hook_in(hidden_states), *args, **kwargs)
        return self.hook_out(output), *rest

    def _attend(
        self,
        hidden_states: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        key_value_states: Optional[torch.Tensor] = None,
        position_bias: Optional[torch.Tensor] = None,
        past_key_values: Any = None,
        output_attentions: bool = False,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, ...]:
        """HF's eager attention, returning the output, the position bias and the pattern."""
        attention: Any = self.original_component
        cache = self._kv_cache_from_kwargs({"past_key_values": past_key_values, **kwargs})
        cached_tokens = 0 if cache is None else cache.get_seq_length(self._layer_idx)
        if isinstance(cached_tokens, torch.Tensor):
            # A StaticCache returns its own counter, which the update below advances.
            cached_tokens = cached_tokens.clone()
        q = self.q(hidden_states)
        q = q.reshape(*hidden_states.shape[:-1], self._get_n_heads(), -1).transpose(1, 2)
        k, v = self._project_kv(hidden_states, key_value_states, cache)
        q_len, kv_len = q.shape[-2], k.shape[-2]
        if position_bias is None:
            if attention.has_relative_attention_bias:
                position_bias = attention.compute_bias(
                    q_len, kv_len, device=q.device, past_seen_tokens=cached_tokens
                )
            else:
                position_bias = q.new_zeros(1, q.shape[1], q_len, kv_len)
            if self._mask_in_position_bias and mask is not None:
                mask = self._normalize_compatibility_mask_sentinel(mask)
                position_bias = position_bias + mask[..., :kv_len]
        scores = torch.matmul(q, k.transpose(2, 3)) + position_bias
        if not self._mask_in_position_bias:
            scores = self._apply_reconstruct_attention_mask(
                scores, mask, seq_len=kv_len, q_seq_len=q_len
            )
        scores = self.hook_attn_scores(scores)
        softmax_dtype = torch.float32 if self._mask_in_position_bias else None
        pattern = self._masked_softmax(scores, dtype=softmax_dtype).to(scores.dtype)
        pattern = torch.nn.functional.dropout(
            pattern, p=attention.dropout, training=attention.training
        )
        pattern = self.hook_pattern(pattern)
        z = torch.matmul(pattern, v).transpose(1, 2).contiguous()
        output = self.o(z.reshape(*hidden_states.shape[:-1], -1))
        if self._mask_in_position_bias and not output_attentions:
            return output, position_bias
        return output, position_bias, pattern


class T5ArchitectureAdapter(ArchitectureAdapter):
    """Architecture adapter for T5 models.

    T5 is an encoder-decoder model with:
    - Shared embeddings
    - Encoder stack (self-attention + FFN)
    - Decoder stack (self-attention + cross-attention + FFN)
    - Language modeling head

    Supports both standard T5 (DenseReluDense with wi/wo) and gated variants
    like Flan-T5 (T5DenseGatedActDense with wi_0/wi_1/wo).
    """

    def __init__(self, cfg: Any) -> None:
        """Initialize the T5 architecture adapter.

        Args:
            cfg: The configuration object.
        """
        super().__init__(cfg)

        # T5 RMSNorm: disable fold_ln to avoid corrupting weights.
        self.supports_fold_ln = False

        # Set config variables for weight processing
        self.cfg.normalization_type = "RMS"
        self.cfg.positional_embedding_type = "relative_positional_bias"
        self.cfg.final_rms = False
        self.cfg.attn_only = False

        # Detect gated MLP variant (Flan-T5 uses T5DenseGatedActDense)
        is_gated = getattr(cfg, "is_gated_act", False)
        self.cfg.gated_mlp = is_gated

        self.weight_processing_conversions = {}

        # Build MLP bridges via the seam (Switch swaps in sparse MoE FFs).
        encoder_mlp = self._build_ff_bridge("layer.1")
        decoder_mlp = self._build_ff_bridge("layer.2")

        self.component_mapping = {
            # Shared embeddings
            "embed": EmbeddingBridge(name="shared"),
            # Encoder positional embeddings (relative attention bias)
            "pos_embed": PosEmbedBridge(
                name="encoder.block.0.layer.0.SelfAttention.relative_attention_bias"
            ),
            # Encoder blocks (2 layers: self-attn, FFN)
            "encoder_blocks": T5BlockBridge(
                name="encoder.block",
                config=self.cfg,
                is_decoder=False,
                submodules={
                    "ln1": RMSNormalizationBridge(name="layer.0.layer_norm", config=self.cfg),
                    "attn": _T5AttentionBridge(
                        name="layer.0.SelfAttention",
                        config=self.cfg,
                        submodules={
                            "q": LinearBridge(name="q"),
                            "k": LinearBridge(name="k"),
                            "v": LinearBridge(name="v"),
                            "o": LinearBridge(name="o"),
                        },
                        requires_relative_position_bias=True,
                    ),
                    "ln2": RMSNormalizationBridge(name="layer.1.layer_norm", config=self.cfg),
                    "mlp": encoder_mlp,
                },
            ),
            # Encoder final layer norm
            "encoder_ln_final": RMSNormalizationBridge(
                name="encoder.final_layer_norm", config=self.cfg
            ),
            # Decoder positional embeddings (relative attention bias)
            "decoder_pos_embed": PosEmbedBridge(
                name="decoder.block.0.layer.0.SelfAttention.relative_attention_bias"
            ),
            # Decoder blocks (3 layers: self-attn, cross-attn, FFN)
            "decoder_blocks": T5BlockBridge(
                name="decoder.block",
                config=self.cfg,
                is_decoder=True,
                submodules={
                    "ln1": RMSNormalizationBridge(name="layer.0.layer_norm", config=self.cfg),
                    "self_attn": _T5AttentionBridge(
                        name="layer.0.SelfAttention",
                        config=self.cfg,
                        submodules={
                            "q": LinearBridge(name="q"),
                            "k": LinearBridge(name="k"),
                            "v": LinearBridge(name="v"),
                            "o": LinearBridge(name="o"),
                        },
                        requires_relative_position_bias=True,
                    ),
                    "ln2": RMSNormalizationBridge(name="layer.1.layer_norm", config=self.cfg),
                    "cross_attn": _T5AttentionBridge(
                        name="layer.1.EncDecAttention",
                        config=self.cfg,
                        submodules={
                            "q": LinearBridge(name="q"),
                            "k": LinearBridge(name="k"),
                            "v": LinearBridge(name="v"),
                            "o": LinearBridge(name="o"),
                        },
                        requires_relative_position_bias=True,
                        is_cross_attention=True,
                    ),
                    "ln3": RMSNormalizationBridge(name="layer.2.layer_norm", config=self.cfg),
                    "mlp": decoder_mlp,
                },
            ),
            # Decoder final layer norm
            "decoder_ln_final": RMSNormalizationBridge(
                name="decoder.final_layer_norm", config=self.cfg
            ),
            # Language modeling head
            "unembed": UnembeddingBridge(name="lm_head"),
        }

    def _build_ff_bridge(self, layer_prefix: str):
        """Feed-forward bridge for one stack (gated or plain wi/wo); Switch
        overrides with a sparse MoE variant."""
        if self.cfg.gated_mlp:
            return self._gated_mlp(
                name=f"{layer_prefix}.DenseReluDense", gate="wi_0", up="wi_1", down="wo"
            )
        return MLPBridge(
            name=f"{layer_prefix}.DenseReluDense",
            submodules={
                "in": LinearBridge(name="wi"),
                "out": LinearBridge(name="wo"),
            },
        )
