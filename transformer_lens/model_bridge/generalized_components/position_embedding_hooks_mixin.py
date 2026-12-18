"""Mixin for position embedding hooks (cos/sin) shared across attention bridges."""
from __future__ import annotations

from typing import Any

import torch
from torch.nn.modules import module as module_hooks

from transformer_lens.hook_points import HookPoint


class PositionEmbeddingHooksMixin:
    """Mixin providing hook_cos/hook_sin and _apply_position_embedding_hooks().

    Used by both PositionEmbeddingsAttentionBridge and
    JointQKVPositionEmbeddingsAttentionBridge to avoid duplicating this logic.
    """

    def _init_position_embedding_hooks(self):
        """Initialize rotary embedding state and hooks. Call from __init__."""
        self._rotary_emb = None
        self.hook_cos = HookPoint()
        self.hook_sin = HookPoint()

    def set_rotary_emb(self, rotary_emb: Any) -> None:
        """Set reference to the model's rotary embedding component."""
        self._rotary_emb = rotary_emb

    def _apply_position_embedding_hooks(self, position_embeddings):
        """Apply hook_cos/hook_sin to a (cos, sin) position embeddings tuple."""
        if isinstance(position_embeddings, tuple) and len(position_embeddings) == 2:
            cos, sin = position_embeddings
            hooked_cos = self.hook_cos(_layer_copy(self.hook_cos, cos))
            hooked_sin = self.hook_sin(_layer_copy(self.hook_sin, sin))
            return (hooked_cos, hooked_sin)
        return position_embeddings


def _layer_copy(point: HookPoint, value: Any) -> Any:
    """Copy the table HF shares across layers, so an in-place edit stays in this layer."""
    # torch's own registries, so hooks attached without HookPoint.add_hook count too.
    hooked = (
        point._forward_hooks
        or point._forward_pre_hooks
        or module_hooks._global_forward_hooks
        or module_hooks._global_forward_pre_hooks
    )
    if hooked and isinstance(value, torch.Tensor):
        return value.clone()
    return value
