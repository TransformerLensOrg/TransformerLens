"""NormalizationBridge.w_eff is the vector the normalized input is multiplied by.

`w` is the wrapped module's raw `weight`. Gemma's RMSNorm and Nemotron's LayerNorm1P apply it as
`1 + weight`, so for those norms (`uses_weight_offset`) the effective scale is `w + 1`. Each test checks
`w_eff` against what the Hugging Face module actually computes.
"""

from types import SimpleNamespace

import torch
from transformers.models.gemma.modeling_gemma import GemmaRMSNorm
from transformers.models.llama.modeling_llama import LlamaRMSNorm
from transformers.models.nemotron.modeling_nemotron import NemotronLayerNorm1P

from transformer_lens.model_bridge.generalized_components.normalization import (
    NormalizationBridge,
)

D, EPS = 16, 1e-6


def _bridge(component, uses_rms_norm, rmsnorm_uses_offset, uses_weight_offset=None):
    with torch.no_grad():
        component.weight.copy_(torch.linspace(-0.4, 0.7, D))
        if getattr(component, "bias", None) is not None:
            component.bias.copy_(torch.linspace(-0.1, 0.2, D))
    return _bridge_for(component, uses_rms_norm, rmsnorm_uses_offset, uses_weight_offset)


def _bridge_for(component, uses_rms_norm, rmsnorm_uses_offset, uses_weight_offset=None):
    bridge = NormalizationBridge(
        "ln",
        SimpleNamespace(
            uses_rms_norm=uses_rms_norm, rmsnorm_uses_offset=rmsnorm_uses_offset, eps=EPS
        ),
        uses_weight_offset=uses_weight_offset,
    )
    bridge.set_original_component(component)
    return bridge


def _rms_normalized(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)


def test_gemma_rmsnorm_w_eff_is_one_plus_w():
    component = GemmaRMSNorm(D, eps=EPS)
    bridge = _bridge(component, uses_rms_norm=True, rmsnorm_uses_offset=True)
    x = torch.randn(2, 3, D)

    torch.testing.assert_close(bridge.w_eff, component.weight + 1)
    torch.testing.assert_close(_rms_normalized(x) * bridge.w_eff, component(x))


def test_llama_rmsnorm_w_eff_is_w():
    component = LlamaRMSNorm(D, eps=EPS)
    bridge = _bridge(component, uses_rms_norm=True, rmsnorm_uses_offset=False)
    x = torch.randn(2, 3, D)

    torch.testing.assert_close(bridge.w_eff, component.weight)
    torch.testing.assert_close(_rms_normalized(x) * bridge.w_eff, component(x))


def test_layernorm1p_w_eff_is_one_plus_w():
    component = NemotronLayerNorm1P(D, eps=EPS)
    bridge = _bridge(
        component, uses_rms_norm=False, rmsnorm_uses_offset=True, uses_weight_offset=True
    )
    x = torch.randn(2, 3, D)
    normalized = torch.nn.functional.layer_norm(x, (D,), eps=EPS)

    torch.testing.assert_close(bridge.w_eff, component.weight + 1)
    torch.testing.assert_close(normalized * bridge.w_eff + component.bias, component(x))


def test_per_norm_override_beats_the_config_flag():
    # Mixed adapters declare offset norms per norm; the config flag only describes ln_final.
    component = LlamaRMSNorm(D, eps=EPS)
    bridge = _bridge(
        component, uses_rms_norm=True, rmsnorm_uses_offset=True, uses_weight_offset=False
    )

    torch.testing.assert_close(bridge.w_eff, component.weight)


def test_w_eff_is_what_the_bridge_applies():
    component = GemmaRMSNorm(D, eps=EPS)
    bridge = _bridge(component, uses_rms_norm=True, rmsnorm_uses_offset=True)
    x = torch.randn(2, 3, D)

    torch.testing.assert_close(bridge(x), _rms_normalized(x) * bridge.w_eff)


def test_parameterless_norm_has_no_w_eff():
    bridge = NormalizationBridge("ln", SimpleNamespace(uses_rms_norm=False, eps=EPS))
    bridge.set_original_component(torch.nn.LayerNorm(D, elementwise_affine=False))

    assert bridge.w_eff is None


def test_w_eff_follows_edits_to_w():
    component = GemmaRMSNorm(D, eps=EPS)
    bridge = _bridge(component, uses_rms_norm=True, rmsnorm_uses_offset=True)
    with torch.no_grad():
        component.weight.fill_(2.0)

    torch.testing.assert_close(bridge.w_eff, torch.full((D,), 3.0))


def test_bf16_gemma_w_eff_adds_the_offset_in_float32():
    # Gemma's HF forward multiplies by `1.0 + weight.float()`. In bf16, 1 + 1/256 rounds to 1.0.
    component = GemmaRMSNorm(D, eps=EPS).to(torch.bfloat16)
    with torch.no_grad():
        component.weight.fill_(1 / 256)
    bridge = _bridge_for(component, uses_rms_norm=True, rmsnorm_uses_offset=True)
    x = torch.randn(2, 3, D, dtype=torch.bfloat16)

    assert bridge.w_eff.dtype == torch.float32
    torch.testing.assert_close(bridge.w_eff, torch.full((D,), 1.00390625), rtol=0, atol=0)
    torch.testing.assert_close(bridge.w_eff, 1.0 + component.weight.float(), rtol=0, atol=0)
    torch.testing.assert_close(bridge(x), component(x), rtol=0, atol=0)
