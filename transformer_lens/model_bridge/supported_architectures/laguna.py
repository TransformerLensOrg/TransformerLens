"""Laguna architecture adapter.

poolside's Laguna coding models (``LagunaForCausalLM``, remote code):
Llama-shaped causal decoders with two first-of-kind mechanisms —
heterogeneous per-layer attention head counts
(``num_attention_heads_per_layer``) and per-head softplus output gating
(``g_proj``) — over a batched-expert MoE (FlexOlmo-style 3D expert
parameters, top-k router, always-on shared experts) with per-layer
dense/sparse selection via ``mlp_layer_types``.

Attention delegates to HF: the bridge reimplementation assumes one
uniform head count, and the softplus gate has no reconstruction. The
per-layer head heterogeneity also rules out uniform Q/K/V reshape
conversions, so no HookedTransformer-format conversions ship and LN
folding is disabled.
"""

from typing import Any

from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.generalized_components import (
    AttentionBridge,
    BlockBridge,
    EmbeddingBridge,
    LinearBridge,
    MoEBridge,
    RMSNormalizationBridge,
    RotaryEmbeddingBridge,
    UnembeddingBridge,
)
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)
from transformer_lens.model_bridge.supported_architectures._remote_code_compat import (
    use_native_config,
)


class LagunaArchitectureAdapter(ArchitectureAdapter):
    """Architecture adapter for LagunaForCausalLM models."""

    # Per-layer head counts: no uniform "(n h) m -> n m h" reshape exists.
    supports_fold_ln = False
    # Delegated attention computes rotary inside HF; nothing to wire.
    _testing_eager = None
    _testing_wire_rotary = False

    def __init__(self, cfg: Any) -> None:
        """Initialize the Laguna architecture adapter."""
        super().__init__(cfg)

        self._set_rms_rotary_defaults()

        self.weight_processing_conversions = {}

        self.component_mapping = {
            "embed": EmbeddingBridge(name="model.embed_tokens"),
            "rotary_emb": RotaryEmbeddingBridge(name="model.rotary_emb"),
            "blocks": BlockBridge(
                name="model.layers",
                config=self.cfg,
                submodules={
                    "ln1": RMSNormalizationBridge(name="input_layernorm", config=self.cfg),
                    "ln2": RMSNormalizationBridge(name="post_attention_layernorm", config=self.cfg),
                    # Heterogeneous head counts + softplus output gating:
                    # delegate; projections and the gate are hookable.
                    "attn": AttentionBridge(
                        name="self_attn",
                        config=self.cfg,
                        submodules={
                            "q": LinearBridge(name="q_proj"),
                            "k": LinearBridge(name="k_proj"),
                            "v": LinearBridge(name="v_proj"),
                            "o": LinearBridge(name="o_proj"),
                            "gate": LinearBridge(name="g_proj"),
                            "q_norm": RMSNormalizationBridge(name="q_norm", config=self.cfg),
                            "k_norm": RMSNormalizationBridge(name="k_norm", config=self.cfg),
                        },
                        maintain_native_attention=True,
                    ),
                    # Dense or sparse per mlp_layer_types; router and shared
                    # experts optional so dense layers skip them.
                    "mlp": MoEBridge(
                        name="mlp",
                        config=self.cfg,
                        sparse_required=("gate",),
                        submodules={
                            "gate": GeneralizedComponent(name="gate", optional=True),
                            "shared_experts": self._gated_mlp(name="shared_experts", optional=True),
                            # Dense-layer projections (absent on MoE layers).
                            "dense_gate": LinearBridge(name="gate_proj", optional=True),
                            "dense_in": LinearBridge(name="up_proj", optional=True),
                            "dense_out": LinearBridge(name="down_proj", optional=True),
                        },
                    ),
                },
            ),
            "ln_final": RMSNormalizationBridge(name="model.norm", config=self.cfg),
            "unembed": UnembeddingBridge(name="lm_head"),
        }

    def prepare_loading(self, model_name: str, model_kwargs: dict) -> None:
        """User-register Laguna's native conversion mapping so the per-expert->batched
        expert merge runs under remote code (transformers skips it for custom-code
        modules, leaving the batched experts at random init). From transformers 5.25 the Hub's
        modeling code raises on import, so the native class is used. It is not used earlier:
        on 5.9 and 5.13 its rotary sizes depend on the string hash seed."""
        use_native_config(model_kwargs)
        try:
            from transformers.conversion_mapping import (
                USER_REGISTERED_MAPPINGS,
                get_checkpoint_conversion_mapping,
                register_checkpoint_conversion_mapping,
            )
        except ImportError:
            pass  # transformers predates the conversion-mapping API; nothing to register
        else:
            if "laguna" not in USER_REGISTERED_MAPPINGS:
                mapping = get_checkpoint_conversion_mapping("laguna")
                if mapping:
                    register_checkpoint_conversion_mapping("laguna", mapping, overwrite=True)
        super().prepare_loading(model_name, model_kwargs)
