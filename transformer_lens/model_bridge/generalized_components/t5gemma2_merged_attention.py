"""Bridge for T5Gemma2's merged self+cross decoder attention.

T5Gemma2MergedAttention runs decoder self-attention and encoder-decoder
cross-attention through one module with shared q/k/v/o projections: it projects
``encoder_hidden_states`` through the same ``k_proj``/``v_proj``, concatenates the
encoder K/V onto the decoder K/V, and does a single softmax.

This bridge delegates the math to the native module (the merged/cross logic
cannot be reimplemented by the manual attention path) while exposing both slices of
the merged pattern: ``hook_pattern`` for the leading, self-attention keys and
``hook_cross_pattern`` for the trailing, cross-attention keys. ``hook_attn_scores``
carries the merged scores, since the softmax normalizes over both.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge.generalized_components.attention import (
    AttentionBridge,
)


class T5Gemma2MergedAttentionBridge(AttentionBridge):
    """Native-delegating attention bridge that also hooks the cross-attention pattern."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # The native module unpacks position_embeddings unconditionally, so
        # component testing must always supply a (cos, sin) tuple.
        kwargs.setdefault("requires_position_embeddings", True)
        super().__init__(*args, **kwargs)
        self.hook_cross_pattern = HookPoint()
        # [batch, heads, q_pos, k_pos]: slice the query position like hook_pattern.
        self.hook_cross_pattern.pos_dim = -2
        self._cross_len = 0

    def get_random_inputs(
        self,
        batch_size: int = 2,
        seq_len: int = 8,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, Any]:
        """Add the merged-attention inputs the native module requires positionally."""
        inputs = super().get_random_inputs(
            batch_size=batch_size, seq_len=seq_len, device=device, dtype=dtype
        )
        hidden_states = inputs["hidden_states"]
        inputs["merged_attention_mask"] = None
        inputs["encoder_hidden_states"] = torch.randn_like(hidden_states)
        return inputs

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Remember how many of the merged keys are the encoder's, then delegate."""
        self._cross_len = kwargs["encoder_hidden_states"].shape[1]
        return super().forward(*args, **kwargs)

    def _softmax_hooks(self) -> Tuple[HookPoint, ...]:
        return (*super()._softmax_hooks(), self.hook_cross_pattern)

    def _hook_softmaxed(self, pattern: torch.Tensor) -> torch.Tensor:
        self_len = pattern.shape[-1] - self._cross_len
        self_pattern = self.hook_pattern(pattern[..., :self_len])
        cross_pattern = self.hook_cross_pattern(pattern[..., self_len:])
        return torch.cat([self_pattern, cross_pattern], dim=-1)
