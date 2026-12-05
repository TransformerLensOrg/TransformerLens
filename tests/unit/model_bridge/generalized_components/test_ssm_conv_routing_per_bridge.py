"""Each mixer bridge routes a transformers >= 5.15 kernel-style conv call through its conv bridge.

The stand-ins call a module-level ``causal_conv1d_fn`` with their conv's weight, as
the transformers >= 5.15 mixers do, so each bridge's own routing call site runs on
any installed transformers.
"""

from __future__ import annotations

import copy
import sys

import pytest
import torch
import torch.nn.functional as F

from transformer_lens.model_bridge.generalized_components.depthwise_conv1d import (
    DepthwiseConv1DBridge,
)
from transformer_lens.model_bridge.generalized_components.lfm2_gated_short_conv import (
    Lfm2ShortConvBridge,
)
from transformer_lens.model_bridge.generalized_components.ssm2_mixer import (
    SSM2MixerBridge,
)
from transformer_lens.model_bridge.generalized_components.ssm_mixer import (
    SSMMixerBridge,
)


def causal_conv1d_fn(hidden_states, weight, bias=None, activation=None, **kwargs):
    """Copy of the torch path of transformers' ``causal_conv1d_fn``."""
    seq_len = hidden_states.shape[-1]
    out = F.conv1d(
        hidden_states.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=weight.shape[-1] - 1,
        groups=hidden_states.shape[1],
    )[:, :, :seq_len]
    if activation is not None:
        out = F.silu(out)
    return out.to(hidden_states.dtype)


_ORIGINAL_FN = causal_conv1d_fn


class _KernelStyleMixer(torch.nn.Module):
    """Mamba / Mamba-2 layout: the conv lives at ``conv1d``."""

    def __init__(self, channels: int = 6, kernel: int = 4) -> None:
        super().__init__()
        self.conv1d = torch.nn.Conv1d(
            channels, channels, kernel, groups=channels, padding=kernel - 1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return causal_conv1d_fn(x, self.conv1d.weight.squeeze(1), self.conv1d.bias, "silu")


class _KernelStyleShortConv(torch.nn.Module):
    """LFM2 layout: the conv lives at ``conv``."""

    def __init__(self, channels: int = 6, kernel: int = 4) -> None:
        super().__init__()
        self.conv = torch.nn.Conv1d(channels, channels, kernel, groups=channels, padding=kernel - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return causal_conv1d_fn(x, self.conv.weight.squeeze(1), self.conv.bias)


BRIDGES = [
    pytest.param(SSMMixerBridge, _KernelStyleMixer, "conv1d", id="ssm_mixer"),
    pytest.param(SSM2MixerBridge, _KernelStyleMixer, "conv1d", id="ssm2_mixer"),
    pytest.param(Lfm2ShortConvBridge, _KernelStyleShortConv, "conv", id="lfm2_short_conv"),
]


def _wire(bridge_cls, mixer_cls, conv_attr):
    torch.manual_seed(0)
    mixer = mixer_cls()
    reference = copy.deepcopy(mixer)
    conv = DepthwiseConv1DBridge(name=conv_attr)
    conv.set_original_component(getattr(mixer, conv_attr))
    setattr(mixer, conv_attr, conv)
    bridge = bridge_cls(name="mixer")
    bridge.set_original_component(mixer)
    return bridge, reference, conv


@pytest.mark.parametrize("bridge_cls,mixer_cls,conv_attr", BRIDGES)
def test_bridge_fires_conv_hooks_on_a_kernel_style_mixer(bridge_cls, mixer_cls, conv_attr) -> None:
    bridge, reference, conv = _wire(bridge_cls, mixer_cls, conv_attr)
    seen: dict = {}

    def record(name):
        def hook(tensor, hook):
            seen[name] = tensor.detach().clone()
            return tensor

        return hook

    conv.hook_in.add_hook(record("in"))
    conv.hook_out.add_hook(record("out"))
    x = torch.randn(2, 6, 5)
    with torch.no_grad():
        out = bridge(x)
        expected = reference(x)
    torch.testing.assert_close(out, expected, rtol=0.0, atol=0.0)
    assert set(seen) == {"in", "out"}
    assert seen["in"].shape == (2, 6, 5)
    assert seen["out"].shape == (2, 6, 5 + 4 - 1)
    assert sys.modules[__name__].causal_conv1d_fn is _ORIGINAL_FN


@pytest.mark.parametrize("bridge_cls,mixer_cls,conv_attr", BRIDGES)
def test_bridge_conv_hook_patch_reaches_the_output(bridge_cls, mixer_cls, conv_attr) -> None:
    bridge, reference, conv = _wire(bridge_cls, mixer_cls, conv_attr)
    conv.hook_out.add_hook(lambda tensor, hook: torch.zeros_like(tensor))
    x = torch.randn(2, 6, 5)
    with torch.no_grad():
        out = bridge(x)
        expected = reference(x)
    assert not torch.allclose(out, expected)
    torch.testing.assert_close(out, torch.zeros_like(out), rtol=0.0, atol=0.0)
