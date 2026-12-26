"""BART adapter and the shared BART-family encoder-decoder base (BART, Marian,
MBart, Pegasus, Blenderbot, M2M100/NLLB, Whisper); per-member differences are declarative."""

from typing import Any, Dict, Optional

import torch

from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.generalized_components import (
    AttentionBridge,
    BlockBridge,
    EmbeddingBridge,
    LinearBridge,
    MLPBridge,
    NormalizationBridge,
    PosEmbedBridge,
    UnembeddingBridge,
)
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)


class _BartAttentionBridge(AttentionBridge):
    """Runs the eager steps of HF's BartAttention itself, so hook_attn_scores holds the
    pre-softmax scores and edits to it or hook_pattern reach the output.

    Covers encoder and decoder self-attention and cross-attention, with their caches.
    """

    computes_attention_itself: bool = True

    def __init__(self, *args: Any, scales_queries: bool = False, **kwargs: Any):
        """Initialize the attention bridge.

        Args:
            *args: As for AttentionBridge
            scales_queries: Scale the queries rather than the scores, which rounds
                differently. Follows the wrapped HF module.
            **kwargs: As for AttentionBridge
        """
        super().__init__(*args, **kwargs)
        self.scales_queries = scales_queries

    def set_original_component(self, original_component: torch.nn.Module) -> None:
        """Set the HF module and replace its forward.

        Running the attention as the module's own forward keeps the forward hooks on it
        firing, which HF records output_attentions with.
        """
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
        key_value_states: Optional[torch.Tensor] = None,
        past_key_values: Any = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> tuple[Any, ...]:
        """HF's eager attention, returning the projected output and the pattern."""
        attention: Any = self.original_component
        scaling = attention.scaling
        q = self.q(hidden_states)
        if self.scales_queries:
            q = q * scaling
        q = q.reshape(*hidden_states.shape[:-1], self._get_n_heads(), -1).transpose(1, 2)
        cache = self._kv_cache_from_kwargs({"past_key_values": past_key_values, **kwargs})
        k, v = self._project_kv(hidden_states, key_value_states, cache)
        scores = torch.matmul(q, k.transpose(2, 3))
        if not self.scales_queries:
            scores = scores * scaling
        scores = self._apply_reconstruct_attention_mask(
            scores, attention_mask, seq_len=k.shape[-2], q_seq_len=q.shape[-2]
        )
        scores = self.hook_attn_scores(scores)
        pattern = torch.nn.functional.dropout(
            self._masked_softmax(scores, attention_mask=attention_mask),
            p=attention.dropout,
            training=attention.training,
        )
        pattern = self.hook_pattern(pattern)
        z = torch.matmul(pattern, v).transpose(1, 2).contiguous()
        return self.o(z.reshape(*hidden_states.shape[:-1], -1)), pattern


class BartFamilyArchitectureAdapter(ArchitectureAdapter):
    """Shared base for the BART-family encoder-decoder adapters."""

    # Blenderbot ships asymmetric stacks (e.g. 2 encoder / 24 decoder layers) and
    # follows the decoder; every other member requires symmetric stacks.
    require_symmetric_layers: bool = True
    n_layers_from: str = "encoder"
    # BART checkpoints don't scale embeddings; the rest default scale_embedding on.
    force_scale_embedding: bool = True
    # layernorm_embedding after the token+position embeds (BART, MBart).
    has_layernorm_embedding: bool = False
    # Trailing per-stack layer_norm — the pre-LN members (MBart, Pegasus,
    # Blenderbot, M2M100, Whisper).
    has_final_stack_norm: bool = False
    # Output projection; Whisper names it proj_out.
    unembed_name: str = "lm_head"
    # HF scales the queries instead of the scores (Whisper, LED).
    attention_scales_queries: bool = False
    attention_bridge_cls: type[_BartAttentionBridge] = _BartAttentionBridge

    def __init__(self, cfg: Any) -> None:
        """Validate the config, set family flags, and build the mapping."""
        super().__init__(cfg)

        name = type(self).__name__
        encoder_layers = getattr(self.cfg, "encoder_layers", self.cfg.n_layers)
        decoder_layers = getattr(self.cfg, "decoder_layers", self.cfg.n_layers)
        if self.require_symmetric_layers and encoder_layers != decoder_layers:
            raise ValueError(
                f"{name} only supports symmetric configs for now: "
                f"encoder_layers={encoder_layers}, decoder_layers={decoder_layers}."
            )

        encoder_heads = getattr(self.cfg, "encoder_attention_heads", self.cfg.n_heads)
        decoder_heads = getattr(self.cfg, "decoder_attention_heads", self.cfg.n_heads)
        if encoder_heads != decoder_heads:
            raise ValueError(
                f"{name} only supports symmetric attention heads for now: "
                f"encoder_attention_heads={encoder_heads}, decoder_attention_heads={decoder_heads}."
            )

        encoder_ffn_dim = getattr(self.cfg, "encoder_ffn_dim", self.cfg.d_mlp)
        decoder_ffn_dim = getattr(self.cfg, "decoder_ffn_dim", self.cfg.d_mlp)
        if encoder_ffn_dim != decoder_ffn_dim:
            raise ValueError(
                f"{name} only supports symmetric FFN dims for now: "
                f"encoder_ffn_dim={encoder_ffn_dim}, decoder_ffn_dim={decoder_ffn_dim}."
            )

        self.cfg.n_layers = decoder_layers if self.n_layers_from == "decoder" else encoder_layers
        self.cfg.n_heads = encoder_heads
        self.cfg.d_head = self.cfg.d_model // encoder_heads
        self.cfg.d_mlp = encoder_ffn_dim
        self.cfg.normalization_type = "LN"
        self.cfg.positional_embedding_type = "standard"
        self.cfg.final_rms = False
        self.cfg.gated_mlp = False
        self.cfg.attn_only = False
        if self.force_scale_embedding and self.cfg.scale_embedding is None:
            self.cfg.scale_embedding = True

        # Post-LN members break fold-LN's pre-LN assumption; pre-LN members keep
        # the family-wide conservative default (per-stack final norms + embed
        # scaling sit outside the folding machinery).
        self.supports_fold_ln = False
        self.supports_center_writing_weights = False
        self.weight_processing_conversions = {}

        self.component_mapping = self._build_component_mapping()

    def _norm(self, name: str) -> NormalizationBridge:
        return NormalizationBridge(name=name, config=self.cfg, use_native_layernorm_autograd=True)

    def _attention(self, name: str, *, is_cross_attention: bool = False) -> AttentionBridge:
        return self.attention_bridge_cls(
            name=name,
            config=self.cfg,
            submodules={
                "q": LinearBridge(name="q_proj"),
                "k": LinearBridge(name="k_proj"),
                "v": LinearBridge(name="v_proj"),
                "o": LinearBridge(name="out_proj"),
            },
            is_cross_attention=is_cross_attention,
            scales_queries=self.attention_scales_queries,
        )

    def _encoder_attention(self) -> AttentionBridge:
        """Encoder self-attention seam; LED swaps in its Longformer variant."""
        return self._attention("self_attn")

    def _mlp(self) -> MLPBridge:
        """MLPBridge(name=None), not SymbolicBridge: the latter exposes no
        hook_pre/hook_post. fc1/fc2 sit directly on the block with no MLP
        container, and component setup promotes on `name is None` rather than
        on the bridge type, so the mlp.in/mlp.out weight paths are unchanged
        and MLPBridge.forward is never invoked. Same shape as BERT."""
        return MLPBridge(
            name=None,
            config=self.cfg,
            submodules={
                "in": LinearBridge(name="fc1"),
                "out": LinearBridge(name="fc2"),
            },
        )

    def _encoder_block(self) -> BlockBridge:
        return BlockBridge(
            name="model.encoder.layers",
            hook_alias_overrides={
                "hook_mlp_in": "mlp.in.hook_in",
                "hook_mlp_out": "mlp.out.hook_out",
            },
            submodules={
                "attn": self._encoder_attention(),
                "ln1": self._norm("self_attn_layer_norm"),
                "ln2": self._norm("final_layer_norm"),
                "mlp": self._mlp(),
            },
        )

    def _decoder_block(self) -> BlockBridge:
        return BlockBridge(
            name="model.decoder.layers",
            hook_alias_overrides={
                "hook_attn_in": "self_attn.hook_attn_in",
                "hook_attn_out": "self_attn.hook_out",
                "hook_q_input": "self_attn.hook_q_input",
                "hook_k_input": "self_attn.hook_k_input",
                "hook_v_input": "self_attn.hook_v_input",
                "hook_mlp_in": "mlp.in.hook_in",
                "hook_mlp_out": "mlp.out.hook_out",
            },
            submodules={
                "self_attn": self._attention("self_attn"),
                "ln1": self._norm("self_attn_layer_norm"),
                "cross_attn": self._attention("encoder_attn", is_cross_attention=True),
                "ln2": self._norm("encoder_attn_layer_norm"),
                "ln3": self._norm("final_layer_norm"),
                "mlp": self._mlp(),
            },
        )

    def _encoder_embeddings(self) -> Dict[str, GeneralizedComponent]:
        """Encoder input stage seam; Whisper swaps in its audio conv front end."""
        mapping: Dict[str, GeneralizedComponent] = {
            "embed": EmbeddingBridge(name="model.encoder.embed_tokens"),
            "pos_embed": PosEmbedBridge(name="model.encoder.embed_positions"),
        }
        if self.has_layernorm_embedding:
            mapping["embed_ln"] = self._norm("model.encoder.layernorm_embedding")
        return mapping

    def _build_component_mapping(self) -> Dict[str, GeneralizedComponent]:
        mapping = self._encoder_embeddings()
        mapping["encoder_blocks"] = self._encoder_block()
        if self.has_final_stack_norm:
            mapping["encoder_ln_final"] = self._norm("model.encoder.layer_norm")
        mapping["decoder_embed"] = EmbeddingBridge(name="model.decoder.embed_tokens")
        mapping["decoder_pos_embed"] = PosEmbedBridge(name="model.decoder.embed_positions")
        if self.has_layernorm_embedding:
            mapping["decoder_embed_ln"] = self._norm("model.decoder.layernorm_embedding")
        mapping["decoder_blocks"] = self._decoder_block()
        if self.has_final_stack_norm:
            mapping["decoder_ln_final"] = self._norm("model.decoder.layer_norm")
        mapping["unembed"] = UnembeddingBridge(name=self.unembed_name)
        return mapping

    def setup_hook_compatibility(self, bridge: Any) -> None:
        """Fold the trained final_logits_bias into the unembed bias.

        HF adds the buffer after lm_head, so b_U would read fabricated zeros
        and unembed.hook_out would fire pre-bias (Marian opus-mt trains it).
        Moving it into the bias UnembeddingBridge injects is numerically
        identity; zeroing the buffer keeps the (re-run) fold idempotent.
        """
        model = getattr(bridge, "original_model", None)
        buf = getattr(model, "final_logits_bias", None)
        lm_head = getattr(model, "lm_head", None)
        if buf is None or lm_head is None or getattr(lm_head, "bias", None) is None:
            return
        with torch.no_grad():
            lm_head.bias.add_(buf.reshape(-1).to(lm_head.bias.dtype))
            buf.zero_()
        # Accelerate's offload map snapshotted the bias before this fold ran,
        # so re-sync it or offloaded forwards keep using the pre-fold value.
        # Post-wrap, lm_head is the bridge; the offload hook sits on the Linear.
        UnembeddingBridge._update_offloaded_bias(
            getattr(lm_head, "original_component", None) or lm_head
        )


class BartArchitectureAdapter(BartFamilyArchitectureAdapter):
    """Architecture adapter for BartForConditionalGeneration models.

    Post-LN with layernorm_embedding; checkpoints ship scale_embedding=False,
    so the family default-on is disabled.
    """

    force_scale_embedding = False
    has_layernorm_embedding = True
