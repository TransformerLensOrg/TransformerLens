"""The eager scan applies FalconMamba's dt/B/C RMS once when the mixer holds it as modules.

From transformers 5.15 the mixer also carries ``dt_layernorm`` / ``b_layernorm`` /
``c_layernorm`` modules; the stand-in adds them to the installed mixer so the scan's
module branch runs on any transformers version.
"""

from __future__ import annotations

import copy

import torch
from transformers import FalconMambaConfig
from transformers.models.falcon_mamba import modeling_falcon_mamba
from transformers.models.falcon_mamba.modeling_falcon_mamba import FalconMambaMixer

from transformer_lens.model_bridge.generalized_components.ssm_mixer import (
    SSMMixerBridge,
)

# Large enough that RMS applied twice is far from RMS applied once.
RMS_EPS = 0.5

# transformers 5.15 dropped the module-level ``rms_forward``; from then on the installed
# mixer applies the RMS through its ``dt_layernorm`` / ``b_layernorm`` / ``c_layernorm``.
_HAS_RMS_FORWARD = hasattr(modeling_falcon_mamba, "rms_forward")


class _WeightlessRMSNorm(torch.nn.Module):
    """Copy of transformers 5.15's ``FalconMambaWeightlessRMSNorm``."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Buffer(torch.ones(hidden_size), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x)


class _MixerWithNormModules(FalconMambaMixer):
    def __init__(self, config: FalconMambaConfig, layer_idx: int) -> None:
        # The installed mixer's own init touches buffers it registers later.
        super().__init__(config, layer_idx, initialize_mixer_weights=False)
        self.init_falcon_mamba_weights()
        eps = config.mixer_rms_eps
        self.dt_layernorm = _WeightlessRMSNorm(self.intermediate_size, eps)
        self.b_layernorm = _WeightlessRMSNorm(self.ssm_state_size, eps)
        self.c_layernorm = _WeightlessRMSNorm(self.ssm_state_size, eps)


def _mixer() -> _MixerWithNormModules:
    cfg = FalconMambaConfig(
        hidden_size=32,
        state_size=8,
        expand=2,
        conv_kernel=4,
        num_hidden_layers=1,
        vocab_size=64,
        mixer_rms_eps=RMS_EPS,
    )
    torch.manual_seed(0)
    return _MixerWithNormModules(cfg, layer_idx=0).eval()


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).abs().max() / b.abs().max()).item()


def test_eager_scan_matches_the_fused_path_with_norm_modules(monkeypatch) -> None:
    mixer = _mixer()
    reference = copy.deepcopy(mixer)
    bridge = SSMMixerBridge(name="mixer")
    bridge.set_original_component(mixer)
    bridge.eager_scan = True
    torch.manual_seed(1)
    x = torch.randn(2, 7, 32)

    with torch.no_grad():
        eager = bridge(x)
        once = reference(x)
        if _HAS_RMS_FORWARD:
            rms_forward = modeling_falcon_mamba.rms_forward
            monkeypatch.setattr(
                modeling_falcon_mamba,
                "rms_forward",
                lambda h, variance_epsilon: rms_forward(
                    rms_forward(h, variance_epsilon), variance_epsilon
                ),
            )
        else:
            for norm in (reference.dt_layernorm, reference.b_layernorm, reference.c_layernorm):
                monkeypatch.setattr(norm, "forward", lambda h, f=norm.forward: f(f(h)))
        twice = reference(x)

    assert _rel(twice, once) > 1e-3
    assert _rel(eager, once) < 1e-5
