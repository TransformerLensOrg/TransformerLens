"""Bridge component for the plain self-attention of vision encoders (ViT, DeiT, SigLIP, DINOv2)."""

from operator import attrgetter
from typing import Any, Dict, Optional

import torch

from transformer_lens.model_bridge.generalized_components.attention import (
    AttentionBridge,
)
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)


class VisionAttentionBridge(AttentionBridge):
    """Runs a vision encoder's dot-product attention itself (HF's eager steps), so
    hook_attn_scores holds the pre-softmax scores and edits to it or hook_pattern reach
    the output.

    For bidirectional attention with separate Q/K/V/O projections and one K/V head per
    query head: rotary embeddings, Q/K norms and KV caches are not applied.
    """

    computes_attention_itself: bool = True
    # The dtype HF's eager attention softmaxes in; None for the dtype of the scores.
    softmax_dtype: Optional[torch.dtype] = torch.float32

    def __init__(
        self,
        name: str,
        config: Any,
        submodules: Dict[str, GeneralizedComponent],
        dropout_attr: str = "attention_dropout",
    ):
        """Initialize the vision attention bridge.

        Args:
            name: The name of the attention module in the HF block
            config: Model configuration
            submodules: The q, k, v and o projections
            dropout_attr: Where the HF module keeps its attention dropout probability,
                as a dotted path
        """
        super().__init__(name, config, submodules, is_causal=False)
        self.dropout_attr = dropout_attr

    def set_original_component(self, original_component: torch.nn.Module) -> None:
        """Set the HF module and replace its forward.

        Running the attention as the module's own forward keeps the forward hooks on it
        firing, which HF records output_attentions with.
        """
        super().set_original_component(original_component)
        setattr(original_component, "forward", self._attend)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Any:
        hf_attention: Any = self.original_component
        output, pattern = hf_attention(self.hook_in(hidden_states), attention_mask)
        return self.hook_out(output), pattern

    def _attend(
        self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """HF's eager attention, returning the projected output and the pattern."""
        hf_attention: Any = self.original_component
        heads = (*hidden_states.shape[:-1], self._get_n_heads(), -1)
        q = self.q(hidden_states).reshape(heads).transpose(1, 2)
        k = self.k(hidden_states).reshape(heads).transpose(1, 2)
        v = self.v(hidden_states).reshape(heads).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(2, 3)) * q.shape[-1] ** -0.5
        scores = self._apply_reconstruct_attention_mask(scores, attention_mask, seq_len=k.shape[-2])
        scores = self.hook_attn_scores(scores)
        pattern = self._masked_softmax(scores, self.softmax_dtype, attention_mask).to(q.dtype)
        pattern = torch.nn.functional.dropout(
            pattern,
            p=attrgetter(self.dropout_attr)(hf_attention),
            training=hf_attention.training,
        )
        pattern = self.hook_pattern(pattern)
        z = torch.matmul(pattern, v).transpose(1, 2).contiguous()
        return self.o(z.reshape(*hidden_states.shape[:-1], -1)), pattern
