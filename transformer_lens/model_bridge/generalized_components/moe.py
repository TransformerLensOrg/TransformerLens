"""Mixture of Experts bridge component.

This module contains the bridge component for Mixture of Experts layers.
"""

from __future__ import annotations

import logging
import warnings
from functools import wraps
from inspect import currentframe, getclosurevars
from threading import Lock
from types import CodeType, FunctionType, MethodType
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import torch
import transformers
from packaging import version
from torch import nn

from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)
from transformer_lens.model_bridge.generalized_components.linear import LinearBridge
from transformer_lens.model_bridge.generalized_components.mlp import (
    normalize_mlp_weight,
    weight_layout_in_out,
)

# transformers stores a whole expert stack in one 3-D Parameter under a fixed
# vocabulary of names. The role has to come from the name: in the untransposed
# layout down_proj is [n_experts, d_model, d_mlp], so its d_model axis is
# indistinguishable by shape from an input projection's.
_BATCHED_INPUT_PROJECTIONS = frozenset({"gate_up_proj", "gate_proj", "up_proj"})
_BATCHED_OUTPUT_PROJECTIONS = frozenset({"down_proj"})
_BATCHED_PROJECTIONS = _BATCHED_INPUT_PROJECTIONS | _BATCHED_OUTPUT_PROJECTIONS

_MPS_OUTPUT_SLICE_RESULTS: Dict[Tuple[torch.device, torch.dtype], bool] = {}
_MPS_OUTPUT_SLICE_LOCK = Lock()
_MPS_EXPERTS_WARNED = False
_MPS_EXPERTS_WARNING_LOCK = Lock()


def _warn_mps_experts_once() -> None:
    """Warn once at the first caller outside the model and runtime-checking libraries."""
    global _MPS_EXPERTS_WARNED
    with _MPS_EXPERTS_WARNING_LOCK:
        if _MPS_EXPERTS_WARNED:
            return
        _MPS_EXPERTS_WARNED = True
    frame = None
    emitted = False
    try:
        frame = currentframe()
        stacklevel = 1
        while frame is not None:
            module = frame.f_globals.get("__name__", "")
            if not any(
                module == prefix or module.startswith(prefix + ".")
                for prefix in ("transformer_lens", "transformers", "torch", "jaxtyping", "beartype")
            ):
                break
            frame = frame.f_back
            stacklevel += 1
        warnings.warn(
            "Using eager experts on MPS after detecting incorrect "
            "matmul output-slice writes; expert execution may be slower.",
            RuntimeWarning,
            stacklevel=stacklevel,
        )
        emitted = True
    finally:
        del frame
        if not emitted:
            with _MPS_EXPERTS_WARNING_LOCK:
                _MPS_EXPERTS_WARNED = False


def _probe_mps_output_slice_writes(device: torch.device, dtype: torch.dtype) -> bool:
    """Check for incorrect nonzero-offset matmul output writes using isolated tensors."""
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        generator = torch.Generator(device="cpu").manual_seed(0)
        inputs = torch.randn(10, 64, generator=generator).to(device=device, dtype=dtype)
        weights = torch.randn(4, 64, 32, generator=generator).to(device=device, dtype=dtype)
        output = torch.zeros(10, 32, device=device, dtype=dtype)
        expected = inputs[5:] @ weights[3]
        torch.mm(inputs[5:], weights[3], out=output[5:])
        rtol = max(1e-5, 2 * torch.finfo(dtype).eps)
        prefix_intact = torch.count_nonzero(output[:5]).item() == 0
        products_match = torch.allclose(output[5:], expected, rtol=rtol, atol=1e-5)
        return not (prefix_intact and products_match)


def _mps_output_slice_writes_are_broken(device: torch.device, dtype: torch.dtype) -> bool:
    """Cache the primitive check once per device and dtype, including concurrent first use."""
    key = (device, dtype)
    with _MPS_OUTPUT_SLICE_LOCK:
        if key not in _MPS_OUTPUT_SLICE_RESULTS:
            try:
                _MPS_OUTPUT_SLICE_RESULTS[key] = _probe_mps_output_slice_writes(device, dtype)
            except (RuntimeError, TypeError) as error:
                raise RuntimeError(
                    f"Cannot verify MPS matmul output-slice writes on {device} with {dtype}. "
                    "Select eager experts explicitly or use CPU execution."
                ) from error
        return _MPS_OUTPUT_SLICE_RESULTS[key]


def _mps_experts_forward(experts: nn.Module, *args: Any, **kwargs: Any) -> Any:
    """Dispatch locally, without changing the config shared by other expert layers."""
    hidden_states = args[0] if args else kwargs.get("hidden_states")
    forward = type(experts).forward
    config: Any = getattr(experts, "config", None)
    eager = None
    if (
        isinstance(hidden_states, torch.Tensor)
        and hidden_states.device.type == "mps"
        # transformers >= 5.27 defaults to "auto", which picks grouped_mm on MPS.
        and getattr(config, "_experts_implementation", None) in ("grouped_mm", "auto")
    ):
        eager = _hf_eager_experts_forward(forward)
        if eager is not None:
            dtypes = {
                parameter.dtype
                for parameter in experts.parameters(recurse=False)
                if parameter.ndim == 3 and parameter.is_floating_point()
            } or {hidden_states.dtype}
            if any(
                _mps_output_slice_writes_are_broken(hidden_states.device, dtype) for dtype in dtypes
            ):
                _warn_mps_experts_once()
                return eager(experts, *args, **kwargs)
    return forward(experts, *args, **kwargs)


def _hf_eager_experts_forward(forward: Any) -> Optional[Callable[..., Any]]:
    """Recognize HF's shared grouped dispatcher and recover its original eager forward."""
    from transformers.integrations.moe import (
        ExpertsInterface,
        grouped_mm_experts_forward,
        use_experts_implementation,
    )

    if not isinstance(forward, FunctionType):
        return None
    if not any(
        forward.__code__ is candidate
        for wrapper in use_experts_implementation.__code__.co_consts
        if isinstance(wrapper, CodeType) and wrapper.co_name == "wrapper"
        for candidate in wrapper.co_consts
        if isinstance(candidate, CodeType) and candidate.co_name == "forward"
    ):
        return None
    closure = getclosurevars(forward).nonlocals
    original = closure.get("original_forward")
    interface = closure.get("experts_interface")
    if (
        not callable(original)
        or original is not getattr(forward, "__wrapped__", None)
        or not isinstance(interface, ExpertsInterface)
        or interface.get_interface("grouped_mm", original) is not grouped_mm_experts_forward
    ):
        return None
    return original


def _guard_mps_experts(component: nn.Module) -> None:
    """Install instance-local dispatch only for HF's shared grouped expert implementation.

    The bound method preserves the forward signature, nn.Module hooks, and deepcopy
    semantics. Configs and global dispatch tables remain untouched, including during
    concurrent forwards.
    """
    experts = getattr(component, "experts", None)
    if not isinstance(experts, nn.Module):
        return
    experts = unwrap_bridge(experts)
    forward = type(experts).forward
    if getattr(experts.forward, "__func__", None) is not forward:
        return
    if _hf_eager_experts_forward(forward) is None:
        return

    @wraps(forward)
    def guarded_forward(experts: nn.Module, *args: Any, **kwargs: Any) -> Any:
        return _mps_experts_forward(experts, *args, **kwargs)

    setattr(experts, "forward", MethodType(guarded_forward, experts))


def _mark_tokens_flattened(module: nn.Module) -> None:
    """Flag every HookPoint under ``module`` as possibly firing on flattened tokens."""
    for child in module.modules():
        if isinstance(child, HookPoint):
            child.tokens_flattened = True
    # Nested submodules are only attached as child modules during setup.
    for submodule in getattr(module, "submodules", {}).values():
        _mark_tokens_flattened(submodule)


class UnfoldableMoEParameter(Exception):
    """A parameter whose relationship to the MoE block's input cannot be established."""


def unwrap_bridge(module: nn.Module) -> nn.Module:
    """Descend through bridge wrappers to the module that owns the weights."""
    while True:
        original = getattr(module, "original_component", None)
        if not isinstance(original, nn.Module):
            return module
        module = original


def has_batched_experts(module: nn.Module) -> bool:
    """Whether this MoE block stores its experts as batched 3-D Parameters.

    Those parameters are not ``weight``/``bias`` leaves of a declared bridge
    submodule, so ``TransformerBridge.state_dict()`` drops them and no state-dict
    pass can reach them.
    """
    return any(
        parameter.ndim == 3 and name.rpartition(".")[2] in _BATCHED_PROJECTIONS
        for name, parameter in unwrap_bridge(module).named_parameters()
    )


def _input_axis(
    owner: nn.Module, leaf: str, parameter: torch.Tensor, d_model: int
) -> Optional[int]:
    """Axis the block's input flows into, or None when the parameter never reads it.

    Raises UnfoldableMoEParameter when the role cannot be established, so the caller
    can decline rather than guess — a fold that misses one reader is silently wrong.
    """
    if leaf == "bias" or leaf.endswith("_bias"):
        return None  # folding a norm's gain never touches a downstream bias
    if parameter.ndim == 1:
        raise UnfoldableMoEParameter(
            f"{leaf}: 1-D weight inside the MoE block looks like a normalization gain, "
            "which would re-normalize away the scale being folded"
        )
    if parameter.ndim == 2:
        in_features = getattr(owner, "in_features", None)
        if in_features is not None:
            return -1 if in_features == d_model else None
        # Routers hold a bare Parameter and consume it through F.linear, i.e. [out, in].
        if parameter.shape[0] == d_model and parameter.shape[-1] != d_model:
            raise UnfoldableMoEParameter(
                f"{leaf}: 2-D {tuple(parameter.shape)} on {type(owner).__name__} has "
                "d_model on the output axis, so its orientation is not F.linear's"
            )
        if parameter.shape[-1] != d_model:
            return None
        if parameter.shape[0] == d_model:
            raise UnfoldableMoEParameter(f"{leaf}: square {tuple(parameter.shape)} is ambiguous")
        return -1
    if parameter.ndim == 3:
        if leaf in _BATCHED_OUTPUT_PROJECTIONS:
            return None  # reads the expert intermediate, not the block input
        if leaf not in _BATCHED_INPUT_PROJECTIONS:
            raise UnfoldableMoEParameter(f"{leaf}: unrecognized batched expert parameter")
        transposed = getattr(owner, "is_transposed", None)
        if transposed is not None:
            axis = 1 if transposed else -1
            if parameter.shape[axis] != d_model:
                raise UnfoldableMoEParameter(
                    f"{leaf}: {tuple(parameter.shape)} has no d_model on the axis "
                    f"is_transposed={transposed} implies"
                )
            return axis
        # A few experts classes (Llama4) predate the layout flag; fall back to shape.
        candidates = [axis for axis in (1, -1) if parameter.shape[axis] == d_model]
        if len(candidates) != 1:
            raise UnfoldableMoEParameter(
                f"{leaf}: {type(owner).__name__} declares no is_transposed and "
                f"{tuple(parameter.shape)} does not pin d_model to one axis"
            )
        return candidates[0]
    raise UnfoldableMoEParameter(f"{leaf}: unexpected {parameter.ndim}-D parameter")


def fold_scale_into_moe_block(module: nn.Module, scale: torch.Tensor) -> bool:
    """Scale every parameter of a MoE block that reads the block's input, in place.

    Routed experts, shared experts and the router all read the preceding norm's
    output; only the down-projections read the expert intermediate. Returns False
    without touching anything when any parameter's role is unclear, because a fold
    that reaches some readers and not others changes what the model computes.
    """
    block = unwrap_bridge(module)
    d_model = int(scale.shape[0])
    plan: List[Tuple[torch.Tensor, int]] = []
    try:
        for name, parameter in block.named_parameters():
            prefix, _, leaf = name.rpartition(".")
            owner = block.get_submodule(prefix) if prefix else block
            axis = _input_axis(owner, leaf, parameter, d_model)
            if axis is not None:
                plan.append((parameter, axis))
    except UnfoldableMoEParameter as reason:
        logging.warning("Not folding the layer norm into %s: %s", type(block).__name__, reason)
        return False
    if not plan:
        return False
    with torch.no_grad():
        for target, axis in plan:
            shape = [1] * target.ndim
            shape[axis] = d_model
            acc_dtype = (
                torch.float64
                if (target.dtype == torch.float64 or scale.dtype == torch.float64)
                else torch.float32
            )
            target.copy_(
                (
                    target.to(acc_dtype)
                    * scale.to(dtype=acc_dtype, device=target.device).reshape(shape)
                ).to(dtype=target.dtype)
            )
    return True


class MoEBridge(GeneralizedComponent):
    """Bridge component for Mixture of Experts layers.

    This component wraps a Mixture of Experts layer from a remote model and provides a consistent interface
    for accessing its weights and performing MoE operations.

    hook_router_scores fires only when the wrapped block returns a tuple
    (gpt_oss, LLaDA2 remote); 5.13-native SparseMoeBlocks return a plain
    tensor, so router observability comes from the ``gate`` submodule's
    hook_out instead.
    """

    hook_aliases = {"hook_pre": "hook_in", "hook_post": "hook_out"}

    # Deliberately NOT gate/in/out: ``gate`` is the ROUTER on sparse layers of
    # the same model, so reusing it would flip the meaning of
    # blocks.N.mlp.gate.hook_out per layer (#1645's own confusion). dense_gate
    # is absent on ungated feed-forwards (Switch's wi/wo); the alias set
    # follows the bound shape.
    DENSE_SUBMODULE_KEYS = ("dense_in", "dense_out")
    DENSE_GATE_KEY = "dense_gate"
    _DENSE_HOOK_ALIASES = {
        "hook_pre": "dense_in.hook_out",
        "hook_post": "dense_out.hook_in",
    }
    _DENSE_GATED_HOOK_ALIASES = {
        "hook_pre": "dense_gate.hook_out",
        "hook_pre_linear": "dense_in.hook_out",
        "hook_post": "dense_out.hook_in",
    }
    _DENSE_PROPERTY_ALIASES = {
        "b_gate": "dense_gate.bias",
        "b_in": "dense_in.bias",
        "b_out": "dense_out.bias",
    }

    def __init__(
        self,
        name: str,
        config: Optional[Any] = None,
        submodules: Optional[Dict[str, GeneralizedComponent]] = {},
        optional: bool = False,
        sparse_required: Tuple[str, ...] = (),
    ):
        """Initialize the MoE bridge.

        Args:
            name: The name of the component in the model
            config: Optional configuration (unused for MoEBridge)
            submodules: Dictionary of GeneralizedComponent submodules to register
            optional: If True, setup skips this subtree when absent (dense layers)
            sparse_required: Submodule keys that must be declared ``optional``
                (dense layers of an interleaved stack do not have them) but whose
                absence on a SPARSE layer is an error rather than a silent skip.
                Routers belong here: HF creates them unconditionally on sparse
                blocks, so a skip means the attribute was renamed or moved, and
                plain ``optional`` would drop their hooks without a word.
        """
        super().__init__(name, config, submodules=submodules, optional=optional)
        self.hook_router_scores = HookPoint()
        self.hook_router_scores.tokens_flattened = True
        # Most HF sparse blocks flatten tokens before routing, so the router, shared
        # experts and experts fire on [batch * pos, ...].
        for submodule in (submodules or {}).values():
            _mark_tokens_flattened(submodule)
        self._bound_dense = False
        self._bound_dense_gate = False
        # A misspelled key would silently disable the very guard that exists to
        # stop silent degradation, so the opt-in is validated on construction.
        unknown = set(sparse_required) - set(submodules or {})
        if unknown:
            raise ValueError(
                f"{name}: sparse_required {sorted(unknown)} are not declared "
                f"submodules (declared: {sorted(submodules or {})})"
            )
        self._sparse_required = sparse_required
        # HookedTransformer exposes the routing observables on the MoE block
        # itself; the bridge fires them on the router submodule, whose adapter
        # key differs ("gate" on 5.13 SparseMoeBlocks, "router" on GPT-OSS).
        # Alias so code migrated from HT finds them under the HT name.
        self._router_hook_aliases = self._build_router_hook_aliases(submodules or {})
        self.hook_aliases = {**self.hook_aliases, **self._router_hook_aliases}

    @staticmethod
    def _build_router_hook_aliases(
        submodules: Mapping[str, GeneralizedComponent],
    ) -> Dict[str, str]:
        """Map HT's block-level routing hook names onto the router submodule."""
        aliases: Dict[str, str] = {}
        for key, component in submodules.items():
            if not isinstance(component, MoERouterBridge):
                continue
            if component.weights_index is not None:
                aliases["hook_expert_weights"] = f"{key}.hook_expert_weights"
            if component.indices_index is not None:
                aliases["hook_expert_indices"] = f"{key}.hook_expert_indices"
            break
        return aliases

    def _binds_dense_projections(self, component: torch.nn.Module) -> bool:
        """Whether this layer is the dense variant of an interleaved MoE stack.

        Positive detection only: the adapter must have declared the dense
        projections AND the wrapped module must actually expose them. Guessing
        from the absence of ``experts`` would risk silently stripping hooks off
        a sparse block whose experts are named differently.
        """
        declared = [self.submodules.get(key) for key in self.DENSE_SUBMODULE_KEYS]
        if not all(declared):
            return False
        return all(
            sub is not None and sub.name is not None and hasattr(component, sub.name)
            for sub in declared
        )

    def _binds_dense_gate(self, component: torch.nn.Module) -> bool:
        """Whether the bound dense MLP is gated (SiLU-gated) rather than plain.

        A declared-but-unresolvable gate means the HF attribute was renamed,
        not that the MLP is ungated — binding it as ungated would silently
        alias hook_pre to the UP projection, so raise instead.
        """
        gate = self.submodules.get(self.DENSE_GATE_KEY)
        if gate is None or gate.name is None:
            return False  # never declared: a genuinely ungated dense MLP
        if hasattr(component, gate.name):
            return True
        raise ValueError(
            f"{self.name}: dense layer wrapped {type(component).__name__} which has "
            f"no {gate.name!r}, but this adapter declares {self.DENSE_GATE_KEY!r} — "
            "so its dense MLPs are gated and the attribute was renamed or moved. "
            "Binding it as ungated would alias hook_pre to the up projection. "
            "Update the adapter's submodule name, or drop the declaration if this "
            "architecture's dense layers really are ungated."
        )

    def set_original_component(self, component: torch.nn.Module) -> None:
        """Bind the layer, adopting gated-MLP semantics on dense layers.

        Dense layers of interleaved MoE stacks get neuron-basis hooks and
        weight accessors instead of MoE boundary tensors under those names.
        """
        super().set_original_component(component)
        is_dense = self._binds_dense_projections(component)
        if is_dense == self._bound_dense:
            # First sparse bind, or an idempotent rebind: nothing to morph.
            if not is_dense:
                return
        self._bound_dense = is_dense
        if is_dense:
            self._bound_dense_gate = self._binds_dense_gate(component)
            self.hook_aliases = dict(
                self._DENSE_GATED_HOOK_ALIASES
                if self._bound_dense_gate
                else self._DENSE_HOOK_ALIASES
            )
            dense_props = dict(self._DENSE_PROPERTY_ALIASES)
            if not self._bound_dense_gate:
                dense_props.pop("b_gate", None)
            self.property_aliases = {**self.property_aliases, **dense_props}
            # A dense layer has no router; leaving the hook in hook_dict would
            # advertise an intervention point that can never fire.
            if hasattr(self, "hook_router_scores"):
                self._hook_registry.pop("hook_router_scores", None)
                del self.hook_router_scores
        else:
            # Symmetric restore so a rebinding harness cannot leave a chimera.
            self.hook_aliases = {**type(self).hook_aliases, **self._router_hook_aliases}
            self.property_aliases = {
                key: value
                for key, value in self.property_aliases.items()
                if key not in self._DENSE_PROPERTY_ALIASES
            }
            self._bound_dense_gate = False
            if not hasattr(self, "hook_router_scores"):
                self.hook_router_scores = HookPoint()
                self.hook_router_scores.tokens_flattened = True

    def validate_after_setup(self, skipped_optional: list[str]) -> None:
        """Fail loudly when a sparse layer is missing a submodule only dense
        layers may lack (see ``sparse_required``).

        Called by setup_submodules once every submodule has resolved — the
        skipped set is not knowable at bind time.
        """
        if self._bound_dense or not self._sparse_required:
            return
        missing = [key for key in self._sparse_required if key in skipped_optional]
        if missing:
            component = type(self.original_component).__name__
            raise ValueError(
                f"{self.name}: sparse MoE layer wrapped {component} but required "
                f"submodule(s) {missing} were absent. These are optional only so "
                "dense layers of an interleaved stack can skip them; on a sparse "
                "layer their absence means the HF attribute was renamed or moved. "
                "Update the adapter's submodule name(s) rather than losing the hooks."
            )

    @property
    def bound_dense(self) -> bool:
        """Whether this layer bound the dense variant of an interleaved MoE stack.

        Public so weight-collection helpers can find the projections under
        ``DENSE_SUBMODULE_KEYS`` instead of the sparse ``gate`` (the router).
        """
        return self._bound_dense

    def _dense_projection(self, key: str) -> Any:
        """Return a bound dense projection.

        Raises AttributeError on sparse layers (per-expert weights, no single
        W_*) so ``hasattr`` stays False and weight collection skips them.
        """
        if not self._bound_dense:
            raise AttributeError(f"{self.name}: {key} exists only on dense layers")
        module = getattr(self, key, None)
        if module is None:
            raise AttributeError(f"{self.name}: dense projection {key!r} is not bound")
        return module

    @property
    def W_gate(self) -> torch.Tensor:
        """Gated dense layer's gate weight in TL orientation [d_model, d_mlp]."""
        if not self._bound_dense_gate:
            raise AttributeError(f"{self.name}: this dense layer is ungated (no W_gate)")
        module = self._dense_projection("dense_gate")
        return normalize_mlp_weight(
            module.weight, weight_layout_in_out(module), module, pattern="in"
        )

    @property
    def W_in(self) -> torch.Tensor:
        """Dense-layer input weight in TL orientation [d_model, d_mlp]."""
        module = self._dense_projection("dense_in")
        return normalize_mlp_weight(
            module.weight, weight_layout_in_out(module), module, pattern="in"
        )

    @property
    def W_out(self) -> torch.Tensor:
        """Dense-layer output weight in TL orientation [d_mlp, d_model]."""
        module = self._dense_projection("dense_out")
        return normalize_mlp_weight(
            module.weight, weight_layout_in_out(module), module, pattern="out"
        )

    def get_random_inputs(
        self,
        batch_size: int = 2,
        seq_len: int = 8,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, Any]:
        """Generate random inputs for component testing.

        Args:
            batch_size: Batch size for generated inputs
            seq_len: Sequence length for generated inputs
            device: Device to place tensors on
            dtype: Dtype for generated tensors (defaults to float32)

        Returns:
            Dictionary of input tensors matching the component's expected input signature
        """
        if device is None:
            device = torch.device("cpu")
        if dtype is None:
            dtype = torch.float32
        d_model = self.config.d_model if self.config and hasattr(self.config, "d_model") else 768
        # Use positional args to avoid parameter name mismatches across MoE implementations
        # (e.g., Mixtral uses "hidden_states", GraniteMoe uses "layer_input")
        return {"args": (torch.randn(batch_size, seq_len, d_model, device=device, dtype=dtype),)}

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Forward pass through the MoE bridge.

        Args:
            *args: Input arguments
            **kwargs: Input keyword arguments

        Returns:
            Same return type as original component (tuple or tensor).
            For MoE models that return (hidden_states, router_scores), preserves the tuple.
            Router scores are also captured via hook for inspection.
        """
        if self.original_component is None:
            raise RuntimeError(
                f"Original component not set for {self.name}. Call set_original_component() first."
            )
        if len(args) > 0:
            hooked = self.hook_in(args[0])
            args = (hooked,) + args[1:]
        elif "hidden_states" in kwargs:
            hooked = self.hook_in(kwargs["hidden_states"])
            kwargs = {**kwargs, "hidden_states": hooked}
        _guard_mps_experts(self.original_component)
        output = self.original_component(*args, **kwargs)
        if isinstance(output, tuple):
            if not output:
                raise TypeError(
                    f"{self.name}: expected a non-empty tuple whose first "
                    "element is a torch.Tensor from the wrapped MoE component, "
                    "got an empty tuple."
                )

            hidden_states = output[0]
            if not isinstance(hidden_states, torch.Tensor):
                raise TypeError(
                    f"{self.name}: expected the first tuple element from the "
                    f"wrapped MoE component to be a torch.Tensor, got "
                    f"{type(hidden_states).__name__}."
                )
            if len(output) > 1:
                router_scores = output[1]
                # Some MoEs pack extras with the logits (LLaDA2 returns
                # (router_logits, topk_idx)); hook the first tensor.
                if isinstance(router_scores, tuple):
                    router_scores = next(
                        (t for t in router_scores if isinstance(t, torch.Tensor)), None
                    )
                # The hook is removed on dense binds (no router exists there), so
                # a dense layer whose wrapped module still returns a tuple must
                # pass the extras through untouched rather than raise.
                if isinstance(router_scores, torch.Tensor) and hasattr(self, "hook_router_scores"):
                    self.hook_router_scores(router_scores)
            hidden_states = self.hook_out(hidden_states)
            return (hidden_states,) + output[1:]
        else:
            hidden_states = self.hook_out(output)
            return hidden_states


def hf_routers_return_logits_weights_indices() -> bool:
    """Whether the installed transformers has the router changes of 5.21.

    transformers 5.21 (huggingface/transformers#49206) made the GraniteMoe-family
    routers return ``(router_logits, top_k_weights, top_k_index)``, the order
    MoERouterBridge expects by default, instead of
    ``(top_k_index, top_k_weights, router_logits)``; and it replaced Jamba's
    ``nn.Linear`` router, which returned the logits, with a ``JambaTopKRouter``
    that returns that tuple.
    """
    return version.parse(transformers.__version__).release >= (5, 21)


class MoERouterBridge(LinearBridge):
    """Bridge MoE router logits while preserving HF's tuple return.

    5.13 TopKRouters return ``(router_logits, topk_weights, topk_indices)``;
    hook_out fires on the logits (element ``logits_index`` — JetMoe puts them
    last) and the tuple is re-packed so HF's unpacking is undisturbed. Editing
    ``hook_out`` on these routers does not change which experts run: HF's blocks
    use the router's own top-k weights and indices, so edit
    ``hook_expert_weights`` or ``hook_expert_indices`` to re-route.

    ``hook_expert_weights`` / ``hook_expert_indices`` mirror the HookedTransformer
    MoE routing hooks. HF routers hand back top-k-shaped weights
    ``[tokens, top_k]``, so the weights are scattered to HT's
    ``[tokens, num_experts]`` before firing and gathered back afterwards — an
    unedited round trip returns the values bit-for-bit. Any weight edit
    re-derives the top-k selection from the edited tensor, so boosting a
    suppressed expert re-routes the token (HT's pre-top-k contract); unlike
    HT's mixtral component, edited weights are used as-is with no
    renormalization after the hook.
    """

    def __init__(
        self,
        *args: Any,
        logits_index: int = 0,
        weights_index: Optional[int] = 1,
        indices_index: Optional[int] = 2,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.logits_index = logits_index
        self.weights_index = weights_index
        self.indices_index = indices_index
        # None means this router's tuple has no clean [tokens, top_k] pair
        # (JetMoe returns a sorted-expert layout); registering the hook anyway
        # would advertise an intervention point that can never fire.
        if weights_index is not None:
            self.hook_expert_weights = HookPoint()
        if indices_index is not None:
            self.hook_expert_indices = HookPoint()
        _mark_tokens_flattened(self)

    def forward(self, input: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if self.original_component is None:
            raise RuntimeError(
                f"Original component not set for {self.name}. Call set_original_component() first."
            )
        input = self.hook_in(input)
        output = self.original_component(input, *args, **kwargs)
        if not isinstance(output, tuple) or len(output) == 0:
            return self.hook_out(output)
        parts = list(output)
        count = len(parts)
        logits_at = self.logits_index % count
        parts[logits_at] = self.hook_out(parts[logits_at])

        weights_at = None if self.weights_index is None else self.weights_index % count
        indices_at = None if self.indices_index is None else self.indices_index % count
        if weights_at is None and indices_at is None:
            return tuple(parts)

        indices = None if indices_at is None else parts[indices_at]
        expanded = None
        if weights_at is not None:
            scattered = self._expand_expert_weights(parts[weights_at], indices, parts[logits_at])
            expanded = self.hook_expert_weights(scattered)
            if (
                indices is not None
                and expanded.shape != parts[weights_at].shape
                # Identity check first: skips the data-dependent compare (a graph break) when unhooked.
                and expanded is not scattered
                and not torch.equal(expanded, scattered)
            ):
                # An edit outside the current top-k would otherwise be discarded
                # by the gather below (those columns have no downstream reader in
                # the [tokens, top_k] layout). Re-derive the selection from the
                # edited tensor so boosting a suppressed expert re-routes, as it
                # does on HookedTransformer's pre-top-k hook. The edited values
                # are used as-is — no per-arch renormalization is re-applied.
                _, new_indices = torch.topk(expanded, indices.shape[-1], dim=-1)
                indices = new_indices.to(indices.dtype)
                if indices_at is not None:
                    parts[indices_at] = indices
        if indices_at is not None:
            indices = self.hook_expert_indices(indices)
            parts[indices_at] = indices
        if weights_at is not None:
            # Gathered after the indices hook so re-routing picks up the weight
            # sitting at the newly selected expert, as HookedTransformer does.
            parts[weights_at] = self._collapse_expert_weights(expanded, indices, parts[weights_at])
        return tuple(parts)

    def _expand_expert_weights(
        self,
        weights: torch.Tensor,
        indices: Optional[torch.Tensor],
        logits: torch.Tensor,
    ) -> torch.Tensor:
        """Scatter top-k weights into HT's ``[tokens, num_experts]`` layout."""
        if not self._is_top_k_shaped(weights, indices, logits):
            return weights
        assert indices is not None
        scattered = torch.zeros(
            (*weights.shape[:-1], logits.shape[-1]),
            dtype=weights.dtype,
            device=weights.device,
        )
        scattered.scatter_(-1, indices.long(), weights)
        return scattered

    def _collapse_expert_weights(
        self,
        expanded: Optional[torch.Tensor],
        indices: Optional[torch.Tensor],
        original: torch.Tensor,
    ) -> torch.Tensor:
        """Gather the expanded weights back to the top-k layout HF expects."""
        if expanded is None or indices is None or expanded.shape == original.shape:
            return expanded if expanded is not None else original
        return expanded.gather(-1, indices.long())

    @staticmethod
    def _is_top_k_shaped(
        weights: torch.Tensor,
        indices: Optional[torch.Tensor],
        logits: torch.Tensor,
    ) -> bool:
        """Whether the weights are the top-k slice rather than full expert width."""
        return (
            indices is not None
            and isinstance(weights, torch.Tensor)
            and isinstance(logits, torch.Tensor)
            and weights.shape == indices.shape
            and weights.shape[-1] != logits.shape[-1]
        )

    def set_processed_weights(
        self, weights: Mapping[str, Optional[torch.Tensor]], verbose: bool = False
    ) -> None:
        """Copy router weights onto nested params by dotted path (JetMoe nests its
        Linear at ``router.layer.weight``); router weights are never processed."""
        if "weight" in weights:
            super().set_processed_weights(weights, verbose=verbose)
            return
        if self.original_component is None:
            raise RuntimeError(f"Original component not set for {self.name}")
        for key, tensor in weights.items():
            if tensor is None:
                continue
            target: Any = self.original_component
            *path, leaf = key.split(".")
            for part in path:
                target = getattr(target, part)
            param = getattr(target, leaf)
            if param.shape != tensor.shape:
                raise ValueError(
                    f"Router weight {key} shape {tuple(tensor.shape)} does not match "
                    f"parameter shape {tuple(param.shape)} on {self.name}"
                )
            with torch.no_grad():
                param.copy_(tensor.to(dtype=param.dtype, device=param.device))
