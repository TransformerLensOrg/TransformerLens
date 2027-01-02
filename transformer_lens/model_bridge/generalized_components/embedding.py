"""Embedding bridge component.

This module contains the bridge component for embedding layers.
"""
from typing import Any, Dict, Optional

import torch

from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)


class EmbeddingBridge(GeneralizedComponent):
    """Embedding bridge that wraps transformer embedding layers.

    This component provides standardized input/output hooks.
    """

    property_aliases = {"W_E": "e.weight", "W_pos": "pos.weight"}
    _reads_forward_params: bool = True

    def __init__(
        self,
        name: str,
        config: Optional[Any] = None,
        submodules: Optional[Dict[str, GeneralizedComponent]] = {},
        output_contribution_scale: float = 1.0,
    ):
        """Initialize the embedding bridge.

        Args:
            name: The name of this component
            config: Optional configuration (unused for EmbeddingBridge)
            submodules: Dictionary of GeneralizedComponent submodules to register
            output_contribution_scale: Outer HF runtime scale exposed by hook_out.
                Observation preserves the raw forward; edits are unscaled before returning.
        """
        super().__init__(name, config, submodules=submodules)
        self._output_contribution_scale = float(output_contribution_scale)

    @property
    def W_E(self) -> torch.Tensor:
        """Return the embedding weight matrix."""
        if hasattr(self, "_use_processed_weights") and self._use_processed_weights:
            if hasattr(self, "_processed_weight"):
                return self._processed_weight
        if self.original_component is None:
            raise RuntimeError(f"Original component not set for {self.name}")
        if hasattr(self.original_component, "inv_freq") and (
            not hasattr(self.original_component, "weight")
        ):
            inv_freq = self.original_component.inv_freq
            assert isinstance(inv_freq, torch.Tensor), f"inv_freq is not a tensor for {self.name}"
            return inv_freq
        assert hasattr(
            self.original_component, "weight"
        ), f"Component {self.name} has neither weight nor inv_freq attribute"
        weight = self.original_component.weight
        assert isinstance(weight, torch.Tensor), f"Weight is not a tensor for {self.name}"
        return weight

    def forward(
        self, input_ids: torch.Tensor, position_ids: torch.Tensor | None = None, **kwargs: Any
    ) -> torch.Tensor:
        """Forward pass through the embedding bridge.

        Args:
            input_ids: Input token IDs
            position_ids: Optional position IDs (ignored if not supported)
            **kwargs: Additional arguments to pass to the original component

        Returns:
            Embedded output
        """
        if self.original_component is None:
            raise RuntimeError(
                f"Original component not set for {self.name}. Call set_original_component() first."
            )
        target_dtype = None
        try:
            target_dtype = next(self.original_component.parameters()).dtype
        except StopIteration:
            pass
        input_ids = self.hook_in(input_ids)
        param_names, _ = self._original_forward_params()
        supports_position_ids = "position_ids" in param_names
        if not hasattr(self.original_component, "forward") or not supports_position_ids:
            kwargs.pop("position_ids", None)
            output = self.original_component(input_ids, **kwargs)
        else:
            output = self.original_component(input_ids, position_ids=position_ids, **kwargs)
        if isinstance(output, tuple):
            output = output[0]
        if target_dtype is not None and output.dtype != target_dtype:
            output = output.to(dtype=target_dtype)
        output = self._hook_scaled_output(output, self.hook_out, self._output_contribution_scale)
        return output
