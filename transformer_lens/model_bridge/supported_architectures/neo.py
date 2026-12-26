"""Neo architecture adapter."""

from typing import Any, Optional

import einops
import torch

from transformer_lens.conversion_utils.conversion_steps import (
    RearrangeTensorConversion,
    TransposeTensorConversion,
)
from transformer_lens.conversion_utils.param_processing_conversion import (
    ParamProcessingConversion,
)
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


class _GPTNeoAttentionBridge(AttentionBridge):
    """Computes GPT-Neo's scores and pattern itself, so edits to hook_attn_scores or
    hook_pattern reach the output. HF keeps the projections, the cache and the dropouts."""

    computes_attention_itself: bool = True

    def set_original_component(self, original_component: torch.nn.Module) -> None:
        """Set the HF module and replace the method that turns Q, K and V into the output."""
        from transformers.models.gpt_neo.modeling_gpt_neo import GPTNeoSelfAttention

        super().set_original_component(original_component)
        if type(original_component).forward is GPTNeoSelfAttention.forward:
            setattr(original_component, "_attn", self._attend)
        else:
            # HF's FlashAttention class has its own forward, which never calls _attn.
            self.computes_attention_itself = False

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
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
        scores = torch.matmul(query.float(), key.float().transpose(-1, -2))
        q_len, kv_len = scores.shape[-2:]
        # The buffer holds the layer's local window as well as the causal mask.
        visible = attention.bias[:, :, kv_len - q_len : kv_len, :kv_len]
        masked = -torch.inf if self.compatibility_mode else torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~visible, masked)
        if attention_mask is not None:
            scores = scores + self._normalize_compatibility_mask_sentinel(attention_mask)
        scores = self.hook_attn_scores(scores)
        pattern = attention.attn_dropout(self._masked_softmax(scores).to(value.dtype))
        pattern = self.hook_pattern(pattern)
        return torch.matmul(pattern, value), pattern


class NeoLinearTransposeConversion(TransposeTensorConversion):
    """Transpose Linear weights to Conv1D format and rearrange for GPT-Neo.

    GPT-Neo uses standard PyTorch Linear layers with weights shaped [out_features, in_features].
    This conversion transposes them to Conv1D format [in_features, out_features] and then
    applies einops rearrangement for attention heads.
    """

    def __init__(self, rearrange_pattern: str | None = None, **axes_lengths):
        """Initialize the conversion.

        Args:
            rearrange_pattern: Optional einops pattern for rearrangement after transpose
            **axes_lengths: Additional axes lengths for einops (e.g., n=n_heads)
        """
        super().__init__()
        self.rearrange_pattern = rearrange_pattern
        self.axes_lengths = axes_lengths

    def handle_conversion(self, input_value: torch.Tensor, *full_context) -> torch.Tensor:
        """Transpose from Linear to Conv1D format and optionally rearrange."""
        # Transpose: [out_features, in_features] -> [in_features, out_features]
        transposed = input_value.T

        # Apply rearrangement if specified
        if self.rearrange_pattern:
            return einops.rearrange(transposed, self.rearrange_pattern, **self.axes_lengths)

        return transposed

    def revert(self, input_value: torch.Tensor, *full_context) -> torch.Tensor:
        """Revert rearrangement and transpose back to Linear format."""
        result = input_value

        # Reverse rearrangement if specified
        if self.rearrange_pattern:
            # Reverse the einops pattern
            left, right = self.rearrange_pattern.split("->")
            reversed_pattern = f"{right.strip()} -> {left.strip()}"
            result = einops.rearrange(result, reversed_pattern, **self.axes_lengths)

        # Transpose back: [in_features, out_features] -> [out_features, in_features]
        return result.T

    def __repr__(self):
        return f"NeoLinearTransposeConversion({self.rearrange_pattern!r})"


class NeoArchitectureAdapter(ArchitectureAdapter):
    """Architecture adapter for Neo models."""

    def __init__(self, cfg: Any) -> None:
        """Initialize the Neo architecture adapter."""
        super().__init__(cfg)

        # Set config variables for weight processing
        self.cfg.normalization_type = "LN"
        self.cfg.positional_embedding_type = "standard"
        self.cfg.final_rms = False
        self.cfg.gated_mlp = False
        self.cfg.attn_only = False

        # GPT-Neo uses BOS tokens (inherits default_prepend_bos = True)

        self.weight_processing_conversions = {
            # Property access keys (used by component tree) - for attention
            "blocks.{i}.attn.q.weight": ParamProcessingConversion(
                tensor_conversion=NeoLinearTransposeConversion(
                    "d_model (n h) -> n d_model h", n=self.cfg.n_heads
                ),
            ),
            "blocks.{i}.attn.k.weight": ParamProcessingConversion(
                tensor_conversion=NeoLinearTransposeConversion(
                    "d_model (n h) -> n d_model h", n=self.cfg.n_heads
                ),
            ),
            "blocks.{i}.attn.v.weight": ParamProcessingConversion(
                tensor_conversion=NeoLinearTransposeConversion(
                    "d_model (n h) -> n d_model h", n=self.cfg.n_heads
                ),
            ),
            "blocks.{i}.attn.o.weight": ParamProcessingConversion(
                tensor_conversion=NeoLinearTransposeConversion(
                    "(n h) d_model -> n h d_model", n=self.cfg.n_heads
                ),
            ),
            # Property access keys - for MLP
            "blocks.{i}.mlp.in.weight": ParamProcessingConversion(
                tensor_conversion=NeoLinearTransposeConversion(),  # Just transpose, no rearrange needed,
                source_key="transformer.h.{i}.mlp.c_fc.weight",
            ),
            "blocks.{i}.mlp.out.weight": ParamProcessingConversion(
                tensor_conversion=NeoLinearTransposeConversion(),  # Just transpose, no rearrange needed,
            ),
            "blocks.{i}.attn.q.bias": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion("(n h) -> n h", n=self.cfg.n_heads),
            ),
            "blocks.{i}.attn.k.bias": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion("(n h) -> n h", n=self.cfg.n_heads),
            ),
            "blocks.{i}.attn.v.bias": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion("(n h) -> n h", n=self.cfg.n_heads),
            ),
        }

        self.component_mapping = {
            "embed": EmbeddingBridge(name="transformer.wte"),
            "pos_embed": PosEmbedBridge(name="transformer.wpe"),
            "blocks": BlockBridge(
                name="transformer.h",
                config=self.cfg,
                submodules={
                    "ln1": NormalizationBridge(name="ln_1", config=self.cfg),
                    "attn": _GPTNeoAttentionBridge(
                        name="attn.attention",
                        config=self.cfg,
                        submodules={
                            "q": LinearBridge(name="q_proj"),
                            "k": LinearBridge(name="k_proj"),
                            "v": LinearBridge(name="v_proj"),
                            "o": LinearBridge(name="out_proj"),
                        },
                    ),
                    "ln2": NormalizationBridge(name="ln_2", config=self.cfg),
                    "mlp": MLPBridge(
                        name="mlp",
                        config=self.cfg,
                        submodules={
                            "in": LinearBridge(name="c_fc"),
                            "out": LinearBridge(name="c_proj"),
                        },
                    ),
                },
            ),
            "ln_final": NormalizationBridge(name="transformer.ln_f", config=self.cfg),
            "unembed": UnembeddingBridge(name="lm_head"),
        }
