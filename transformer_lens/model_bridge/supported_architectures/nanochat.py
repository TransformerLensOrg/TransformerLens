"""NanoChat (``NanoChatForCausalLM``) adapter: Llama-style decoder with weightless
RMSNorm (so nothing for fold_ln to fold), ungated relu^2 MLP, and soft-capped logits;
attention delegated (full-width q/k norm after RoPE)."""

import copy
from typing import Any

import torch

from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.generalized_components import (
    AttentionBridge,
    BlockBridge,
    EmbeddingBridge,
    LinearBridge,
    RMSNormalizationBridge,
    RotaryEmbeddingBridge,
    UnembeddingBridge,
)


class _FinalNormBridge(RMSNormalizationBridge):
    """``model.norm`` on its final call, handing the embedding call to ``embed_ln``.

    HF runs the one module twice per forward: on the embeddings before block 0 and on
    the last block's output. Sharing a bridge would fire the ln_final hooks on both.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Boxed in a list so it is not registered as a submodule.
        self._pending_embed_norm: list[torch.nn.Module] = []

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Run the embedding norm on a forward's first call, the final norm after that."""
        if self._pending_embed_norm:
            return self._pending_embed_norm.pop()(hidden_states)
        return super().forward(hidden_states, **kwargs)


def _arm_embed_norm(model: torch.nn.Module, args: Any) -> None:
    """Forward pre-hook: route the coming forward's first norm call to ``embed_norm``."""
    norm, embed_norm = model.norm, model.embed_norm
    if isinstance(norm, _FinalNormBridge) and isinstance(embed_norm, torch.nn.Module):
        norm._pending_embed_norm = [embed_norm]


def _disarm_embed_norm(model: torch.nn.Module, args: Any, output: Any) -> None:
    """Forward hook, also run on errors: a forward that failed early leaves nothing armed."""
    if isinstance(model.norm, _FinalNormBridge):
        model.norm._pending_embed_norm = []


class NanoChatArchitectureAdapter(ArchitectureAdapter):
    """Architecture adapter for NanoChatForCausalLM models."""

    # Weightless RMSNorms: no scale to fold into downstream projections.
    supports_fold_ln = False

    def __init__(self, cfg: Any) -> None:
        """Initialize the NanoChat architecture adapter."""
        super().__init__(cfg)

        self._set_rms_rotary_defaults(gated=False)
        soft_cap = getattr(cfg, "final_logit_softcapping", None) or getattr(
            cfg, "logits_soft_cap", None
        )
        if soft_cap:
            self.cfg.output_logits_soft_cap = float(soft_cap)

        self.weight_processing_conversions = {
            **self._qkvo_weight_conversions(),
        }

        self.component_mapping = {
            "embed": EmbeddingBridge(name="model.embed_tokens"),
            # Added by prepare_model; HF reuses model.norm here.
            "embed_ln": RMSNormalizationBridge(name="model.embed_norm", config=self.cfg),
            "rotary_emb": RotaryEmbeddingBridge(name="model.rotary_emb"),
            "blocks": BlockBridge(
                name="model.layers",
                config=self.cfg,
                submodules={
                    "ln1": RMSNormalizationBridge(name="input_layernorm", config=self.cfg),
                    "ln2": RMSNormalizationBridge(name="post_attention_layernorm", config=self.cfg),
                    # q/k norms run AFTER rope here; the bridge reimplementation
                    # applies them before, so delegate attention to HF.
                    "attn": AttentionBridge(
                        name="self_attn",
                        config=self.cfg,
                        submodules={
                            "q": LinearBridge(name="q_proj"),
                            "k": LinearBridge(name="k_proj"),
                            "v": LinearBridge(name="v_proj"),
                            "o": LinearBridge(name="o_proj"),
                            "q_norm": RMSNormalizationBridge(name="q_norm", config=self.cfg),
                            "k_norm": RMSNormalizationBridge(name="k_norm", config=self.cfg),
                        },
                        maintain_native_attention=True,
                    ),
                    "mlp": self._ungated_mlp(up="fc1", down="fc2"),
                },
            ),
            "ln_final": _FinalNormBridge(name="model.norm", config=self.cfg),
            "unembed": UnembeddingBridge(name="lm_head", config=self.cfg),
        }

    def prepare_model(self, hf_model: Any) -> None:
        """Give the embedding norm a (weightless) module of its own to hook."""
        super().prepare_model(hf_model)
        hf_model.model.embed_norm = copy.deepcopy(hf_model.model.norm)
        hf_model.model.register_forward_pre_hook(_arm_embed_norm)
        hf_model.model.register_forward_hook(_disarm_embed_norm, always_call=True)
