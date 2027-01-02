"""Attention Auto Conversion

This module provides automatic conversion for attention activation tensors flowing through hooks.
"""

from typing import Any

import einops
import torch

from .base_tensor_conversion import BaseTensorConversion


class AttentionAutoConversion(BaseTensorConversion):
    """Converts attention hook inputs (activation tensors) to HookedTransformer format."""

    def __init__(self, config: Any):
        """Initialize the attention auto conversion.

        Args:
            config: Model configuration containing attention head information
        """
        super().__init__()
        self.config = config

    def handle_conversion(self, input_value: Any, *full_context) -> Any:
        """Convert tensor to HookedTransformer format.

        Args:
            input_value: The tensor input (activation) flowing through the hook
            *full_context: Additional context (not used)

        Returns:
            The tensor reshaped to match HookedTransformer expectations
        """
        if not isinstance(input_value, torch.Tensor):
            return input_value

        original_shape = input_value.shape
        n_heads = getattr(self.config, "n_heads", None) or getattr(
            self.config, "num_attention_heads", None
        )

        output = input_value
        # Handle 4D attention patterns - ensure (batch, head_index, query_pos, key_pos) format
        if len(original_shape) == 4:
            batch, dim1, dim2, dim3 = original_shape

            # Case 1: (batch, query_pos, head_index, key_pos) -> (batch, head_index, query_pos, key_pos)
            if n_heads and dim2 == n_heads and dim1 == dim3:
                output = einops.rearrange(
                    input_value,
                    "batch query_pos head_index key_pos -> batch head_index query_pos key_pos",
                )

            # Case 2: Already correct (batch, head_index, query_pos, key_pos)
            elif n_heads and dim1 == n_heads and dim2 == dim3:
                pass

            # Case 3: Simple transpose for square matrices
            elif dim1 == dim3 and dim2 == dim3:
                output = input_value.transpose(1, 2)

        return output

    def __repr__(self) -> str:
        """String representation of the conversion."""
        return f"AttentionAutoConversion(config={self.config})"
