"""NormalizationBridge's fused fast path for the python-norm configuration.

When hook_scale / hook_normalized can't affect the output (no hooks, or only the
library's caching hooks), the python-norm computation runs as one fused
``layer_norm`` / ``rms_norm`` kernel. Caching must never change a run's numerics,
any other hook must still take the python path, and edits must still propagate.
"""

import pytest
import torch
import torch.nn as nn

from transformer_lens.hook_points import HookPoint, _mark_caching_hook
from transformer_lens.model_bridge.generalized_components.normalization import (
    NormalizationBridge,
)


class _Cfg:
    def __init__(self, uses_rms_norm: bool = False, rmsnorm_uses_offset: bool = False):
        self.uses_rms_norm = uses_rms_norm
        self.eps = 1e-5
        self.rmsnorm_uses_offset = rmsnorm_uses_offset


class _TinyRMSNorm(nn.Module):
    def __init__(self, d: int, offset: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(d) * 0.1 + (0.0 if offset else 1.0))
        self.variance_epsilon = 1e-5

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # never called on the python path
        raise AssertionError("python-norm configuration must not call the wrapped norm")


def _make(kind: str, d: int = 16) -> NormalizationBridge:
    layer: nn.Module
    if kind == "layernorm":
        layer = nn.LayerNorm(d, eps=1e-5)
        nn.init.normal_(layer.weight, std=0.1)
        nn.init.normal_(layer.bias, std=0.1)
    else:
        layer = _TinyRMSNorm(d, offset=kind == "gemma_rms")
    bridge = NormalizationBridge(
        name="ln",
        config=_Cfg(uses_rms_norm=kind != "layernorm", rmsnorm_uses_offset=kind == "gemma_rms"),
    )
    bridge.set_original_component(layer)
    return bridge


KINDS = ["layernorm", "rmsnorm", "gemma_rms"]


def _forbid(monkeypatch, bridge, method):
    def fail(*args, **kwargs):
        raise AssertionError(f"{method} should not run here")

    monkeypatch.setattr(bridge, method, fail)


@pytest.mark.parametrize("kind", KINDS)
def test_unhooked_takes_fused_path_and_matches_python_path(kind, monkeypatch):
    bridge = _make(kind)
    x = torch.randn(3, 7, 16)
    expected = bridge._python_norm_forward(x)
    _forbid(monkeypatch, bridge, "_python_norm_forward")
    torch.testing.assert_close(bridge(x), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_caching_hooks_keep_output_bit_identical(kind):
    bridge = _make(kind)
    x = torch.randn(3, 7, 16)
    unhooked = bridge(x)
    cache = {}
    for point in (bridge.hook_scale, bridge.hook_normalized):

        def store(t, hook):
            cache[hook.name or id(hook)] = t.detach().clone()
            return t

        point.add_hook(_mark_caching_hook(store))
    try:
        cached_run = bridge(x)
    finally:
        bridge.hook_scale.remove_hooks()
        bridge.hook_normalized.remove_hooks()
    torch.testing.assert_close(cached_run, unhooked, rtol=0, atol=0)
    assert len(cache) == 2


@pytest.mark.parametrize("kind", KINDS)
def test_cached_intermediates_equal_python_path_values(kind):
    """What a caching hook records is bit-identical to what a user hook sees on the python path."""
    bridge = _make(kind)
    x = torch.randn(3, 7, 16)
    seen: dict = {"cache": {}, "user": {}}

    def recorder(bucket):
        def rec(t, hook):
            seen[bucket][hook is bridge.hook_scale] = t.detach().clone()

        return rec

    for point in (bridge.hook_scale, bridge.hook_normalized):
        point.add_hook(_mark_caching_hook(recorder("cache")))
    bridge(x)
    bridge.hook_scale.remove_hooks()
    bridge.hook_normalized.remove_hooks()
    for point in (bridge.hook_scale, bridge.hook_normalized):
        point.add_hook(recorder("user"))  # unmarked: python path
    bridge(x)
    bridge.hook_scale.remove_hooks()
    bridge.hook_normalized.remove_hooks()
    for key in (True, False):
        torch.testing.assert_close(seen["cache"][key], seen["user"][key], rtol=0, atol=0)


@pytest.mark.parametrize("hook_type", ["user_fwd", "pre", "bwd"])
def test_other_hooks_take_python_path(hook_type, monkeypatch):
    bridge = _make("layernorm")
    x = torch.randn(2, 5, 16, requires_grad=True)
    if hook_type == "user_fwd":
        bridge.hook_normalized.add_hook(lambda t, hook: None)
    elif hook_type == "pre":
        bridge.hook_scale.register_forward_pre_hook(lambda m, args: None)
    else:
        bridge.hook_normalized.add_hook(lambda g, hook: None, dir="bwd")
    _forbid(monkeypatch, bridge, "_fused_norm_forward")
    bridge(x).sum().backward()


def test_edit_still_propagates():
    bridge = _make("layernorm")
    x = torch.randn(2, 5, 16)
    bridge.hook_normalized.add_hook(lambda t, hook: torch.zeros_like(t))
    try:
        out = bridge(x)
    finally:
        bridge.hook_normalized.remove_hooks()
    bias = bridge.original_component.bias
    torch.testing.assert_close(out, bias.expand_as(out))


@pytest.mark.parametrize("kind", KINDS)
def test_fused_path_gradients_match_python_path(kind):
    bridge = _make(kind)
    x1 = torch.randn(2, 5, 16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    (bridge(x1) ** 2).sum().backward()
    (bridge._python_norm_forward(x2) ** 2).sum().backward()
    torch.testing.assert_close(x1.grad, x2.grad, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float64])
def test_fused_path_preserves_dtype(dtype):
    bridge = _make("rmsnorm").to(dtype)
    x = torch.randn(2, 5, 16, dtype=dtype)
    out = bridge(x)
    assert out.dtype == dtype
    torch.testing.assert_close(
        out.float(), bridge._python_norm_forward(x).float(), rtol=1e-2, atol=1e-2
    )


class _ZeroingHookPoint(HookPoint):
    """Stands in for a module spliced in at a hook point (e.g. an SAE) that changes the value."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


def test_spliced_module_at_hook_point_still_runs():
    bridge = _make("layernorm")
    x = torch.randn(2, 5, 16)
    bridge.hook_normalized = _ZeroingHookPoint()
    out = bridge(x)
    torch.testing.assert_close(out, bridge.original_component.bias.expand_as(out))
