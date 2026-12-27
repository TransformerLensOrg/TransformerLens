"""Normalization bridge component implementation."""
import contextlib
import warnings
from typing import Any, ContextManager, Dict, Optional, cast

import torch
from torch.nn.modules import module as module_hooks

from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)

# The native-autograd path returns HF's own output, so hook edits and backward hooks
# can only be honored by switching to the python-norm computation, whose numerics
# differ from HF's at float-rounding scale.
NATIVE_PATH_BWD_FALLBACK_WARNING = (
    "Backward hooks on hook_scale/hook_normalized require grad-connected hook tensors; "
    "falling back from the native-autograd path to the python-norm path. Output numerics "
    "may differ from the unhooked forward at float-rounding scale."
)
NATIVE_PATH_EDIT_FALLBACK_WARNING = (
    "A forward hook edited hook_scale/hook_normalized on the native-autograd path; the "
    "output is reconstructed from the hooked values instead of HF's native forward. "
    "Output numerics may differ from the unhooked forward at float-rounding scale."
)


def _run_intermediate_hook(point: HookPoint, value: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Detect replacement and tensor writes while protecting autograd's saved intermediates."""
    if not point.fwd_hooks:
        result = point(value)
        return result, result is not value
    hook_input = value.clone()
    # Compare values, not _version: writes through .data skip the version counter
    # and inference tensors have none.
    before = hook_input.detach().clone()
    result = point(hook_input)
    mutated = not torch.allclose(hook_input, before, rtol=0, atol=0, equal_nan=True)
    return result, result is not hook_input or mutated


class NormalizationBridge(GeneralizedComponent):
    """Normalization bridge that wraps transformer normalization layers but implements the calculation from scratch.

    This component provides standardized input/output hooks.
    """

    property_aliases = {"w": "weight", "b": "bias"}

    def __init__(
        self,
        name: str,
        config: Any,
        submodules: Optional[Dict[str, GeneralizedComponent]] = {},
        use_native_layernorm_autograd: bool = False,
        uses_rms_norm: Optional[bool] = None,
        optional: bool = False,
        uses_weight_offset: Optional[bool] = None,
    ):
        """Initialize the normalization bridge.

        Args:
            name: The name of this component
            config: Optional configuration
            submodules: Dictionary of GeneralizedComponent submodules to register
            use_native_layernorm_autograd: If True, use HuggingFace's native LayerNorm
                                          autograd for exact gradient matching. If False,
                                          use custom implementation. Defaults to False.
            uses_rms_norm: Force RMSNorm vs LayerNorm; None defers to introspection
                then ``config.uses_rms_norm``.
            optional: If True, setup skips this subtree when absent (hybrid architectures).
            uses_weight_offset: Override the affine weight convention independently of
                RMS vs LayerNorm. None uses the RMSNorm configuration flag.
        """
        super().__init__(name, config, submodules=submodules, optional=optional)
        self.hook_normalized = HookPoint()
        self.hook_scale = HookPoint()
        self.use_native_layernorm_autograd = use_native_layernorm_autograd
        self._uses_rms_norm_override = uses_rms_norm
        self._uses_weight_offset_override = uses_weight_offset
        # True when BlockBridge already ran hook_in (aliased as hook_resid_mid) on this
        # call's input, so forward must not run it again. See run_hook_resid_mid.
        self._resid_mid_hooked: bool = False

    @property
    def uses_rms_norm(self) -> bool:
        """Whether this bridge treats the wrapped module as RMSNorm.

        Override > module introspection > config. Introspection guards against
        a shared config (RMSNorm LM + LayerNorm vision tower) misclassifying
        a real ``nn.LayerNorm``.
        """
        if self._uses_rms_norm_override is not None:
            return self._uses_rms_norm_override
        component = self.original_component
        if component is not None:
            if isinstance(component, torch.nn.LayerNorm):
                return False
            if "RMSNorm" in type(component).__name__:
                return True
        return bool(getattr(self.config, "uses_rms_norm", False))

    @property
    def uses_weight_offset(self) -> bool:
        """Whether affine scaling uses 1 + weight, including explicit LayerNorm1P slots."""
        if self._uses_weight_offset_override is not None:
            return self._uses_weight_offset_override
        return self.uses_rms_norm and bool(getattr(self.config, "rmsnorm_uses_offset", False))

    @property
    def w_eff(self) -> Optional[torch.Tensor]:
        """The vector the normalized input is multiplied by: ``1 + w`` when this norm stores its
        scale as an offset from 1 (``uses_weight_offset``: Gemma's RMSNorm, LayerNorm1P), else ``w``.
        None for a norm without a learnable scale.

        ``w`` is the wrapped module's raw ``weight``, so code that applies the norm's scale by hand
        (frozen-scale attributions, folding a norm into a reading vector) should use ``w_eff``.
        It is what this bridge's own forward multiplies by, and is computed on access, so it
        follows edits to ``w``.

        The offset is added in float32 when ``w`` is half precision, as Gemma's HF forward does
        (``1.0 + weight.float()``): in bf16, ``1 + 1/256`` rounds to ``1.0``.
        """
        weight = getattr(self.original_component, "weight", None)
        if weight is None:
            return None
        if not self.uses_weight_offset:
            return weight
        if weight.dtype not in (torch.float32, torch.float64):
            weight = weight.float()
        return 1.0 + weight

    def _eps(self) -> float | torch.Tensor:
        """The wrapped norm's epsilon (``eps`` or ``variance_epsilon``), else the config's."""
        for attr in ("eps", "variance_epsilon"):
            value = getattr(self.original_component, attr, None)
            if value is not None:
                return value
        return getattr(self.config, "eps", 1e-05)

    def run_hook_resid_mid(self, residual: torch.Tensor) -> Optional[torch.Tensor]:
        """Run ``hook_in`` (aliased as ``hook_resid_mid``) on a copy of ``residual``.

        Returns the hooked tensor, or None when nothing is hooked. The block calls this
        before ``forward`` and routes the result into the residual stream; ``forward``
        then skips ``hook_in``. The copy keeps in-place edits off ``residual``.
        """
        hook_in = self.hook_in
        # torch's own registries, so hooks attached without HookPoint.add_hook count too.
        if not (
            hook_in._forward_hooks
            or hook_in._forward_pre_hooks
            or hook_in._backward_hooks
            or hook_in._backward_pre_hooks
            or module_hooks._global_forward_hooks
            or module_hooks._global_forward_pre_hooks
        ):
            return None
        self._resid_mid_hooked = True
        return hook_in(residual.clone())

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Forward pass through the normalization bridge.

        Args:
            hidden_states: Input hidden states
            **kwargs: Additional arguments to pass to the original component

        Returns:
            Normalized output
        """
        if self.original_component is None:
            raise RuntimeError(
                f"Original component not set for {self.name}. Call set_original_component() first."
            )
        assert self.config is not None
        if self._resid_mid_hooked:
            self._resid_mid_hooked = False
        else:
            hidden_states = self.hook_in(hidden_states)
        if self.use_native_layernorm_autograd:
            result = self._hf_autograd_forward_with_hooks(hidden_states)
        elif hasattr(self.config, "layer_norm_folding") and self.config.layer_norm_folding:
            result = self._hf_autograd_forward_with_hooks(hidden_states)
        else:
            result = self._python_norm_forward(hidden_states)
        output = self.hook_out(result)
        return output

    def _python_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """From-scratch normalization with live hooks: edits propagate, gradients flow."""
        # Upcast to float32 for normalization precision (matches HT's RMSNorm behavior)
        input_dtype = hidden_states.dtype
        if input_dtype not in (torch.float32, torch.float64):
            hidden_states = hidden_states.float()
        if not self.uses_rms_norm:
            hidden_states = hidden_states - hidden_states.mean(-1, keepdim=True)
        # sqrt saves its output for backward; the clone keeps in-place hook edits off it.
        scale = self.hook_scale(
            (hidden_states.pow(2).mean(-1, keepdim=True) + self._eps()).sqrt().clone()
        )
        hidden_states = self.hook_normalized(hidden_states / scale)
        return self._apply_weight_and_bias(hidden_states, input_dtype)

    def _apply_weight_and_bias(
        self, hidden_states: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        """Apply weight/bias in float32 before casting back (matches HF precision)."""
        component = self.original_component
        # Parameterless norms (HRM-Text, NanoChat, elementwise_affine=False) have no gain.
        # Gemma RMSNorm and LayerNorm1P store affine weight as an offset from 1 (see w_eff).
        weight = self.w_eff
        if weight is not None:
            hidden_states = hidden_states * weight
        if (
            not self.uses_rms_norm
            and component is not None
            and hasattr(component, "bias")
            and component.bias is not None
        ):
            hidden_states = hidden_states + cast(torch.Tensor, component.bias)
        result = hidden_states.to(input_dtype)
        if not self.uses_rms_norm and not result.is_contiguous():
            # F.layer_norm materializes a contiguous output while these
            # pointwise ops preserve the input's strides; downstream HF code
            # may .view() the result (e.g. Idefics3 pixel_shuffle).
            result = result.contiguous()
        return result

    def _hf_autograd_forward_with_hooks(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass that preserves HF's autograd while firing intermediate hooks.

        When hooks only observe (return ``None``, e.g. ``run_with_cache``), the result is
        HF's own forward — bit-identical numerics and exact autograd. When a forward hook
        edits ``hook_scale`` / ``hook_normalized`` (including in-place edits), the output is
        reconstructed from the hooked values so the edit propagates. With backward hooks, the whole
        computation takes the python-norm path so hook tensors stay in the autograd graph.
        Both fallbacks warn, since their numerics differ from HF's at rounding scale.

        Args:
            x: Input tensor

        Returns:
            Normalized output tensor
        """
        if self.original_component is None:
            raise RuntimeError(f"Original component not set for {self.name}")
        if isinstance(self.original_component, torch.nn.Identity):
            # Non-normalizing slot (ModernBertDecoder layer 0): fire hooks with
            # pass-through values instead of fabricated LN stats.
            _ = self.hook_scale(torch.ones_like(x[..., :1]))
            _ = self.hook_normalized(x)
            return x
        if self.hook_scale.bwd_hooks or self.hook_normalized.bwd_hooks:
            warnings.warn(NATIVE_PATH_BWD_FALLBACK_WARNING)
            return self._python_norm_forward(x)
        # Global module hooks keep the intermediates in view, as in AttentionBridge._fire_post_hoc_hook.
        if not (
            module_hooks._global_forward_hooks
            or module_hooks._global_forward_pre_hooks
            or any(
                p._forward_hooks or p._forward_pre_hooks
                for p in (self.hook_scale, self.hook_normalized)
            )
        ):
            return self.original_component(x).to(x.dtype)
        has_fwd_hooks = bool(self.hook_scale.fwd_hooks or self.hook_normalized.fwd_hooks)
        # No hooks: skip building a graph for observation-only intermediates. With hooks,
        # keep grad so an edited value stays connected to the input.
        grad_ctx: ContextManager[Any] = (
            contextlib.nullcontext() if has_fwd_hooks else torch.no_grad()
        )
        with grad_ctx:
            # Upcast to float32 for hook precision (matches HT's RMSNorm/LayerNorm behavior)
            x_float = x.float() if x.dtype not in (torch.float32, torch.float64) else x
            if not self.uses_rms_norm:
                x_centered = x_float - x_float.mean(-1, keepdim=True)
            else:
                x_centered = x_float
            eps_value = self._eps()
            variance = x_centered.pow(2).mean(-1, keepdim=True)
            if isinstance(eps_value, torch.Tensor):
                inv_rms = torch.rsqrt(variance + eps_value)
                scale = (variance + eps_value).sqrt()
            else:
                inv_rms = torch.rsqrt(variance + float(eps_value))
                scale = (variance + float(eps_value)).sqrt()
            # Use rsqrt for x_normalized to match HF's actual computation path
            # (LlamaRMSNorm uses x * rsqrt(variance + eps)). Keep scale as sqrt
            # for hook_scale (denominator convention used by HookedTransformer).
            x_normalized = x_centered * inv_rms
            hooked_scale, scale_edited = _run_intermediate_hook(self.hook_scale, scale)
            if scale_edited:
                # Edited scale: recompute with the denominator convention so the edit
                # feeds hook_normalized, mirroring the python-norm path's ordering.
                x_normalized = x_centered / hooked_scale
            hooked_normalized, normalized_edited = _run_intermediate_hook(
                self.hook_normalized, x_normalized
            )
        input_dtype = x.dtype
        if not scale_edited and not normalized_edited:
            result = self.original_component(x)
            if result.dtype != input_dtype:
                result = result.to(input_dtype)
            return result
        warnings.warn(NATIVE_PATH_EDIT_FALLBACK_WARNING)
        return self._apply_weight_and_bias(hooked_normalized, input_dtype)


class LayerNormPreBridge(NormalizationBridge):
    """Param-free LayerNorm (LNPre): hook_scale / hook_normalized, no weight or bias."""

    property_aliases: Dict[str, str] = {}

    def __init__(
        self,
        name: str,
        config: Any,
        submodules: Optional[Dict[str, GeneralizedComponent]] = None,
        optional: bool = False,
    ):
        """Initialize the param-free LayerNorm bridge."""
        super().__init__(
            name,
            config,
            submodules=submodules or {},
            use_native_layernorm_autograd=False,
            uses_rms_norm=False,
            optional=optional,
        )

    def _apply_weight_and_bias(
        self, hidden_states: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        """No weight or bias to apply — only restore the input dtype."""
        return hidden_states.to(input_dtype)


class RMSNormPreBridge(NormalizationBridge):
    """Param-free RMSNorm (RMSPre): hook_scale / hook_normalized, no learnable scale."""

    property_aliases: Dict[str, str] = {}

    def __init__(
        self,
        name: str,
        config: Any,
        submodules: Optional[Dict[str, GeneralizedComponent]] = None,
        optional: bool = False,
    ):
        """Initialize the param-free RMSNorm bridge."""
        super().__init__(
            name,
            config,
            submodules=submodules or {},
            use_native_layernorm_autograd=False,
            uses_rms_norm=True,
            optional=optional,
        )

    def _apply_weight_and_bias(
        self, hidden_states: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        """No learnable scale to apply — only restore the input dtype."""
        return hidden_states.to(input_dtype)


def norm_uses_weight_offset(norm: Optional[torch.nn.Module], cfg: Any) -> bool:
    """Whether ``norm`` scales by ``1 + w``: the mounted bridge's own flag, else the config's."""
    # Mixed adapters declare offset block norms per-norm while cfg describes ln_final.
    if isinstance(norm, NormalizationBridge):
        return norm.uses_weight_offset
    return bool(getattr(cfg, "rmsnorm_uses_offset", False))
