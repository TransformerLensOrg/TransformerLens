"""GPTJ architecture adapter."""

from typing import Any, Optional

import torch

from transformer_lens.conversion_utils.conversion_steps import RearrangeTensorConversion
from transformer_lens.conversion_utils.param_processing_conversion import (
    ParamProcessingConversion,
)
from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.generalized_components import (
    AttentionBridge,
    EmbeddingBridge,
    LinearBridge,
    MLPBridge,
    NormalizationBridge,
    ParallelBlockBridge,
    UnembeddingBridge,
)


class _GPTJAttentionBridge(AttentionBridge):
    """Computes GPT-J's scores and pattern itself, so edits to hook_attn_scores or
    hook_pattern reach the output. HF keeps the projections, the rotary embeddings, the
    cache and the dropouts."""

    computes_attention_itself: bool = True

    def set_original_component(self, original_component: torch.nn.Module) -> None:
        """Set the HF module and replace the method that turns Q, K and V into the output."""
        from transformers.models.gptj.modeling_gptj import GPTJAttention

        super().set_original_component(original_component)
        if type(original_component).forward is GPTJAttention.forward:
            setattr(original_component, "_attn", self._attend)
        else:
            # HF's FlashAttention class has its own forward, which never calls _attn.
            self.computes_attention_itself = False

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if not self.computes_attention_itself:
            return super().forward(hidden_states, *args, **kwargs)
        attention: Any = self.original_component
        output, pattern = attention(self.hook_in(hidden_states), *args, **kwargs)
        return self.hook_out(output), pattern

    def _attend(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attention: Any = self.original_component
        # HF softmaxes in float32 whatever the model's dtype.
        scores = torch.matmul(query.float(), key.float().transpose(-1, -2)) / attention.scale_attn
        if attention_mask is not None:
            scores = scores + self._normalize_compatibility_mask_sentinel(attention_mask)
        scores = self.hook_attn_scores(scores)
        pattern = attention.attn_dropout(self._masked_softmax(scores).to(value.dtype))
        pattern = self.hook_pattern(pattern)
        return torch.matmul(pattern, value), pattern


class GptjArchitectureAdapter(ArchitectureAdapter):
    """Architecture adapter for GPTJ models."""

    def __init__(self, cfg: Any) -> None:
        """Initialize the GPTJ architecture adapter."""
        super().__init__(cfg)

        # Set config variables for weight processing
        self.cfg.normalization_type = "LN"
        self.cfg.positional_embedding_type = "rotary"
        self.cfg.final_rms = False
        self.cfg.gated_mlp = False
        self.cfg.attn_only = False
        self.cfg.parallel_attn_mlp = True

        self.weight_processing_conversions = {
            "blocks.{i}.attn.q.weight": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion("(n h) m -> n m h", n=self.cfg.n_heads),
            ),
            "blocks.{i}.attn.k.weight": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion("(n h) m -> n m h", n=self.cfg.n_heads),
            ),
            "blocks.{i}.attn.v.weight": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion("(n h) m -> n m h", n=self.cfg.n_heads),
            ),
            "blocks.{i}.attn.o.weight": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion("m (n h) -> n h m", n=self.cfg.n_heads),
            ),
        }

        self.component_mapping = {
            "embed": EmbeddingBridge(name="transformer.wte"),
            "blocks": ParallelBlockBridge(
                name="transformer.h",
                submodules={
                    "ln1": NormalizationBridge(name="ln_1", config=self.cfg),
                    "attn": _GPTJAttentionBridge(
                        name="attn",
                        config=self.cfg,
                        submodules={
                            "q": LinearBridge(name="q_proj"),
                            "k": LinearBridge(name="k_proj"),
                            "v": LinearBridge(name="v_proj"),
                            "o": LinearBridge(name="out_proj"),
                        },
                    ),
                    "mlp": MLPBridge(
                        name="mlp",
                        submodules={
                            "in": LinearBridge(name="fc_in"),
                            "out": LinearBridge(name="fc_out"),
                        },
                    ),
                },
            ),
            "ln_final": NormalizationBridge(name="transformer.ln_f", config=self.cfg),
            "unembed": UnembeddingBridge(name="lm_head"),
        }
