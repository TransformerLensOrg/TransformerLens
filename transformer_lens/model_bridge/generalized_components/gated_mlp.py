"""Gated MLP bridge component.

This module contains the bridge component for gated MLP layers (e.g., LLaMA, Gemma).
"""
from typing import Any, Callable, Dict, Mapping, Optional

import torch

from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)
from transformer_lens.model_bridge.generalized_components.mlp import MLPBridge


def _resolve_activation_fn_name(config: Any) -> Optional[str]:
    """The raw activation-name attribute a config exposes, in adapter priority order."""
    if config is None:
        return None
    for attr in ("activation_function", "hidden_activation", "hidden_act", "act_fn"):
        name = getattr(config, attr, None)
        if name is not None:
            return str(name)
    return None


def resolve_activation_fn(config: Any) -> Callable:
    """Resolve activation function from a model config.

    Checks config attributes in order: activation_function, hidden_activation,
    hidden_act, act_fn. Maps common aliases to torch.nn.functional callables.
    """
    act_fn_name = _resolve_activation_fn_name(config)

    if act_fn_name is None or act_fn_name in ("silu", "swish"):
        return torch.nn.functional.silu
    if act_fn_name == "gelu":
        return torch.nn.functional.gelu
    if act_fn_name in ("gelu_new", "gelu_pytorch_tanh"):

        def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.gelu(x, approximate="tanh")

        return gelu_tanh
    if act_fn_name == "relu":
        return torch.nn.functional.relu
    if act_fn_name in ("relu2", "relu_2", "relu_squared"):

        def relu_squared(x: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.relu(x).square()

        return relu_squared
    return torch.nn.functional.silu


class GatedMLPBridge(MLPBridge):
    """Bridge component for gated MLP layers.

    This component wraps a gated MLP layer from a remote model (e.g., LLaMA, Gemma)
    and provides a consistent interface for accessing its weights and performing MLP operations.

    Gated MLPs have the structure:
    output = down_proj(act_fn(gate_proj(x)) * up_proj(x))

    Where:
    - gate_proj: The gating projection (produces the activation to be gated)
    - up_proj (in): The input projection (produces the linear component)
    - down_proj (out): The output projection
    """

    hook_aliases = {
        "hook_pre": "gate.hook_out",
        "hook_pre_linear": "in.hook_out",
        "hook_post": "out.hook_in",
    }
    # property_aliases inherited from MLPBridge (W_gate, b_gate, W_in, b_in, W_out, b_out)

    def __init__(
        self,
        name: Optional[str],
        config: Optional[Any] = None,
        submodules: Optional[Dict[str, GeneralizedComponent]] = None,
        optional: bool = False,
    ):
        """Initialize the gated MLP bridge.

        Args:
            name: The name of the component in the model (None if no container exists)
            config: Optional configuration (unused for GatedMLPBridge)
            submodules: Dictionary of submodules to register (e.g., gate_proj, up_proj, down_proj)
            optional: If True, setup skips this bridge when absent (hybrid architectures).
        """
        super().__init__(name, config, submodules=submodules or {}, optional=optional)

    def forward(self, *args, **kwargs) -> torch.Tensor:
        """Forward pass through the gated MLP bridge.

        Intermediate hooks (gate.hook_out, in.hook_out, out.hook_in) only fire in
        compatibility mode with processed weights enabled. In non-compatibility mode,
        the HF component is called as an opaque forward and only hook_in/hook_out fire.

        Args:
            *args: Positional arguments for the original component
            **kwargs: Keyword arguments for the original component

        Returns:
            Output hidden states
        """
        if hasattr(self, "_use_processed_weights") and self._use_processed_weights:
            W_gate, b_gate = self._processed_projection("gate")
            W_in, b_in = self._processed_projection("in")
            W_out, b_out = self._processed_projection("out")
            hidden_states = args[0]
            hidden_states = self.hook_in(hidden_states)
            gate_output = torch.nn.functional.linear(hidden_states, W_gate, b_gate)
            if hasattr(self, "gate") and hasattr(self.gate, "hook_out"):
                gate_output = self.gate.hook_out(gate_output)
            linear_output = torch.nn.functional.linear(hidden_states, W_in, b_in)
            # _modules lookup: dynamo's guard codegen chokes on getattr(self, "in").
            in_module: Any = self._modules.get("in")
            if in_module is not None and hasattr(in_module, "hook_out"):
                linear_output = in_module.hook_out(linear_output)
            act_fn = resolve_activation_fn(self.config)
            # This path bypasses the HF forward, so the scalars it applies inline
            # (Falcon-H1's MLP multipliers) are re-applied here, after the hooks
            # that expose the raw projections.
            gate_scale = getattr(self, "_gate_pre_activation_scale", 1.0)
            activated = act_fn(gate_output * gate_scale if gate_scale != 1.0 else gate_output)
            hidden = activated * linear_output
            if hasattr(self, "out") and hasattr(self.out, "hook_in"):
                hidden = self.out.hook_in(hidden)
            output = torch.nn.functional.linear(hidden, W_out, b_out)
            # The functional path bypasses the wrapped `out` projection, so fire
            # its hook_out here — it is the down-projection output.
            if hasattr(self, "out") and hasattr(self.out, "hook_out"):
                output = self.out.hook_out(output)
            output_scale = getattr(self, "_neuron_contribution_scale", 1.0)
            if output_scale != 1.0:
                output = output * output_scale
            output = self.hook_out(output)
            return output
        if self.original_component is None:
            raise RuntimeError(
                f"Original component not set for {self.name}. Call set_original_component() first."
            )
        hidden_states = args[0]
        hidden_states = self.hook_in(hidden_states)
        new_args = (hidden_states,) + args[1:]
        output = self.original_component(*new_args, **kwargs)
        output = self.hook_out(output)
        return output

    def _processed_projection(self, name: str) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Current weight and bias of a projection, still attached to autograd so they train."""
        projection = getattr(self, name)
        return projection.weight, projection.bias

    def set_processed_weights(
        self, weights: Mapping[str, torch.Tensor | None], verbose: bool = False
    ) -> None:
        """Set the processed weights to use when layer norm is folded.

        Args:
            W_gate: The processed MLP gate weight tensor
            W_in: The processed MLP input weight tensor
            W_out: The processed MLP output weight tensor
            b_gate: The processed MLP gate bias tensor (optional)
            b_in: The processed MLP input bias tensor (optional)
            b_out: The processed MLP output bias tensor (optional)
            verbose: If True, print detailed information about weight setting
        """
        if verbose:
            print(
                f"\n  set_processed_weights: GatedMLPBridge (name={getattr(self, 'name', 'unknown')})"
            )
            print(f"    Received {len(weights)} weight keys")

        super().set_processed_weights(weights, verbose=verbose)  # type: ignore[arg-type]
        W_gate = weights.get("gate.weight")
        if W_gate is None:
            return
        b_gate = weights.get("gate.bias")

        W_in = weights.get("in.weight")
        b_in = weights.get("in.bias")
        W_out = weights.get("out.weight")
        b_out = weights.get("out.bias")

        if verbose:
            print(f"    Setting W_gate with shape: {W_gate.shape}")
            if b_gate is not None:
                print(f"    Setting b_gate with shape: {b_gate.shape}")
            if W_in is not None:
                print(f"    Setting W_in with shape: {W_in.shape}")
            if W_out is not None:
                print(f"    Setting W_out with shape: {W_out.shape}")

        self._use_processed_weights = True

        # Distribute to submodules if they support it
        gate_module = getattr(self, "gate", None)
        if gate_module and hasattr(gate_module, "set_processed_weights"):
            gate_weights: Dict[str, torch.Tensor] = {"weight": W_gate}
            if b_gate is not None:
                gate_weights["bias"] = b_gate
            gate_module.set_processed_weights(gate_weights, verbose=verbose)

        in_module = getattr(self, "in", None)
        if in_module and hasattr(in_module, "set_processed_weights") and W_in is not None:
            in_weights: Dict[str, torch.Tensor] = {"weight": W_in}
            if b_in is not None:
                in_weights["bias"] = b_in
            in_module.set_processed_weights(in_weights, verbose=verbose)

        out_module = getattr(self, "out", None)
        if out_module and hasattr(out_module, "set_processed_weights") and W_out is not None:
            out_weights: Dict[str, torch.Tensor] = {"weight": W_out}
            if b_out is not None:
                out_weights["bias"] = b_out
            out_module.set_processed_weights(out_weights, verbose=verbose)
