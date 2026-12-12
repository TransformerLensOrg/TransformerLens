"""Lfm3 architecture adapter.

LiquidAI's LFM3 (``Lfm3ForCausalLM``, native in transformers >= 5.23) keeps
LFM2's hybrid short-conv / attention stack and adds:

- **Sliding-window attention layers.** ``layer_types`` mixes ``conv``,
  ``sliding_attention`` and ``full_attention``; HF builds one mask and one
  rotary (cos, sin) pair per attention type and hands each layer its own, so
  the bridge receives the right ones without extra wiring.
- **Sandwich norms** (``use_sandwich_norm``): ``post_operator_norm`` and
  ``post_ffn_norm`` normalize the operator (attention or conv) and MLP outputs
  before the residual add. Mapped as ``ln1_post`` / ``ln2_post``, so
  ``hook_attn_out`` / ``hook_mlp_out`` read the normalized residual writes.
  Both are ``nn.Identity`` when the flag is off, and are then left unmapped.
- **Per-head sigmoid output gate** (``use_attention_gate``): ``g_proj`` maps
  the attention input to one logit per head and scales that head's output
  before ``o_proj``. Exposed as ``attn.gate`` (``attn.hook_gate`` fires on the
  pre-sigmoid logits). ``hook_z`` is the gated per-head output, i.e. exactly
  what ``o_proj`` reads, so per-head result decomposition stays exact.
- Qwen3-style attention (``q_norm`` / ``k_norm``, ``o_proj``) and an un-adjusted
  SwiGLU MLP (``w1`` / ``w3`` / ``w2``, width ``intermediate_size``).
"""

from typing import Any

from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.generalized_components import (
    BlockBridge,
    DepthwiseConv1DBridge,
    EmbeddingBridge,
    Lfm2ShortConvBridge,
    LinearBridge,
    PositionEmbeddingsAttentionBridge,
    RMSNormalizationBridge,
    RotaryEmbeddingBridge,
    UnembeddingBridge,
)
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)
from transformer_lens.utilities.attn_implementation import force_eager_attention


class Lfm3ArchitectureAdapter(ArchitectureAdapter):
    """Architecture adapter for Lfm3 models."""

    # fold_ln scales q/k/v (and the conv in_proj) by ln1's weight but not g_proj,
    # which also reads ln1's output, so folding would change the gate.
    supports_fold_ln = False

    def __init__(self, cfg: Any) -> None:
        """Initialize the Lfm3 architecture adapter."""
        super().__init__(cfg)

        self._set_rms_rotary_defaults()
        self.cfg.act_fn = "silu"
        self.cfg.attn_implementation = "eager"

        if hasattr(cfg, "n_key_value_heads") and cfg.n_key_value_heads is not None:
            self.cfg.n_key_value_heads = cfg.n_key_value_heads

        # HF defaults both to True; the released checkpoints omit use_attention_gate.
        use_sandwich_norm = bool(getattr(cfg, "use_sandwich_norm", True))
        use_attention_gate = bool(getattr(cfg, "use_attention_gate", True))
        self.cfg.use_sandwich_norm = use_sandwich_norm
        self.cfg.use_attention_gate = use_attention_gate

        self.weight_processing_conversions = {
            **self._qkvo_weight_conversions(),
        }

        attn_submodules: dict[str, GeneralizedComponent] = {
            "q": LinearBridge(name="q_proj"),
            "k": LinearBridge(name="k_proj"),
            "v": LinearBridge(name="v_proj"),
            "o": LinearBridge(name="o_proj"),
            "q_norm": RMSNormalizationBridge(name="q_norm", config=self.cfg),
            "k_norm": RMSNormalizationBridge(name="k_norm", config=self.cfg),
        }
        if use_attention_gate:
            attn_submodules["gate"] = LinearBridge(name="g_proj")

        block_submodules: dict[str, GeneralizedComponent] = {
            "ln1": RMSNormalizationBridge(name="operator_norm", config=self.cfg),
            "ln2": RMSNormalizationBridge(name="ffn_norm", config=self.cfg),
            "attn": PositionEmbeddingsAttentionBridge(
                name="self_attn",
                config=self.cfg,
                optional=True,
                submodules=attn_submodules,
                requires_attention_mask=True,
                requires_position_embeddings=True,
            ),
            "conv": Lfm2ShortConvBridge(
                name="conv",
                config=self.cfg,
                optional=True,
                submodules={
                    "in": LinearBridge(name="in_proj"),
                    "conv": DepthwiseConv1DBridge(name="conv"),
                    "out": LinearBridge(name="out_proj"),
                },
            ),
            "mlp": self._gated_mlp(name="feed_forward", gate="w1", up="w3", down="w2"),
        }
        if use_sandwich_norm:
            block_submodules["ln1_post"] = RMSNormalizationBridge(
                name="post_operator_norm", config=self.cfg
            )
            block_submodules["ln2_post"] = RMSNormalizationBridge(
                name="post_ffn_norm", config=self.cfg
            )

        self.component_mapping = {
            "embed": EmbeddingBridge(name="model.embed_tokens"),
            "rotary_emb": RotaryEmbeddingBridge(name="model.rotary_emb"),
            "blocks": BlockBridge(name="model.layers", submodules=block_submodules),
            "ln_final": RMSNormalizationBridge(name="model.embedding_norm", config=self.cfg),
            "unembed": UnembeddingBridge(name="lm_head", config=self.cfg),
        }

    def setup_component_testing(self, hf_model: Any, bridge_model: Any = None) -> None:
        """Set up model-specific references for component testing."""
        rotary_emb = hf_model.model.rotary_emb

        force_eager_attention(hf_model, per_layer=True)

        if bridge_model is not None and hasattr(bridge_model, "blocks"):
            for block in bridge_model.blocks:
                if hasattr(block, "attn"):
                    block.attn.set_rotary_emb(rotary_emb)

        # Layer 0 is a conv layer in the released checkpoints; wire the template
        # on the first attention layer of either kind.
        layer_types = getattr(self.cfg, "layer_types", None) or []
        attn_idx = next((i for i, t in enumerate(layer_types) if t != "conv"), None)
        if attn_idx is not None:
            attn_bridge = self.get_generalized_component(f"blocks.{attn_idx}.attn")
            attn_bridge.set_rotary_emb(rotary_emb)
