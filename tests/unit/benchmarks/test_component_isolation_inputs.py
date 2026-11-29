"""Isolated attention probes must reach HF with the inputs the full model would pass.

MLA bridges probe with ``attention_mask=None``; eager HF attention then runs
bidirectional while the bridge masks causally, so every MLA layer read as a
critical P1 failure (MiniCPM3 max diff ~1.6, DeepSeek-V2 ~4e-3) although the
full forward matched. T5Gemma's cross-attention takes ``encoder_hidden_states``
and a required ``attention_mask``, so the generic ``key_value_states`` probe
raised before reaching it.
"""

from typing import Optional

import pytest
import torch

from transformer_lens.benchmarks.component_outputs import ComponentBenchmarker


class _CausalAttn:
    is_causal = True


def _probe(**extra):
    return {"hidden_states": torch.randn(2, 4, 8), **extra}


def test_explicit_none_mask_gets_causal_mask() -> None:
    inputs = _probe(attention_mask=None)
    ComponentBenchmarker._add_direct_attention_mask_if_needed(inputs, _CausalAttn(), 2, 4)
    mask = inputs["attention_mask"]
    assert mask is not None and mask.shape == (2, 1, 4, 4)
    assert mask[0, 0, 0, 1] < -1e30 and mask[0, 0, 1, 0] == 0


def test_given_mask_is_kept() -> None:
    given = torch.zeros(2, 1, 4, 4)
    inputs = _probe(attention_mask=given)
    ComponentBenchmarker._add_direct_attention_mask_if_needed(inputs, _CausalAttn(), 2, 4)
    assert inputs["attention_mask"] is given


class _T5GemmaStyleCrossAttn(torch.nn.Module):
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        encoder_hidden_states: Optional[torch.Tensor],
        **kwargs,
    ):
        return hidden_states


class _BartStyleCrossAttn(torch.nn.Module):
    def forward(self, hidden_states, key_value_states=None, attention_mask=None, **kwargs):
        return hidden_states


def test_cross_attention_probe_renamed_for_encoder_hidden_states() -> None:
    kv = torch.randn(2, 4, 8)
    inputs = _probe(key_value_states=kv)
    ComponentBenchmarker._match_cross_attention_kwargs(inputs, _T5GemmaStyleCrossAttn())
    assert "key_value_states" not in inputs
    assert inputs["encoder_hidden_states"] is kv
    assert "attention_mask" in inputs and inputs["attention_mask"] is None
    _T5GemmaStyleCrossAttn()(**inputs)


def test_cross_attention_probe_untouched_for_key_value_states() -> None:
    kv = torch.randn(2, 4, 8)
    inputs = _probe(key_value_states=kv)
    ComponentBenchmarker._match_cross_attention_kwargs(inputs, _BartStyleCrossAttn())
    assert inputs["key_value_states"] is kv
    assert "encoder_hidden_states" not in inputs and "attention_mask" not in inputs


@pytest.mark.parametrize(
    "path, internal",
    [
        ("blocks.0.mamba.out_proj", True),
        ("blocks.0.mamba.in_proj", True),
        ("blocks.0.mamba", False),
        ("blocks.0.mixer.out_proj", True),
        ("blocks.0.attn.q", False),
    ],
)
def test_falcon_h1_mamba_slot_internals_are_skipped(path: str, internal: bool) -> None:
    """Falcon-H1's out_proj takes d_inner, not the d_model probe; only the mixer node is isolated."""
    from transformer_lens.benchmarks.component_outputs import _is_ssm_mixer_internal

    assert _is_ssm_mixer_internal(path) is internal


def _report(model_id: str):
    from transformer_lens.benchmarks.component_outputs import benchmark_model

    try:
        return benchmark_model(model_id, device="cpu")
    except (OSError, ConnectionError, TimeoutError) as exc:
        pytest.skip(f"fixture unavailable offline: {exc}")


def test_mla_attention_components_pass() -> None:
    report = _report("optimum-intel-internal-testing/tiny-random-minicpm3")
    attn = [r for r in report.component_results if r.component_path.endswith(".attn")]
    assert attn, "MLA attention must stay under isolation test"
    assert all(r.passed for r in attn), [(r.component_path, r.max_diff) for r in attn]


def test_t5gemma_cross_attention_runs_and_passes() -> None:
    from transformers import AutoModelForSeq2SeqLM

    from transformer_lens.model_bridge import TransformerBridge

    model_id = "hf-tiny-v2/tiny-random-T5GemmaForConditionalGeneration"
    try:
        bridge = TransformerBridge.boot_transformers(model_id, device="cpu")
        hf = AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype=torch.float32).eval()
    except (OSError, ConnectionError, TimeoutError) as exc:
        pytest.skip(f"fixture unavailable offline: {exc}")
    bridge.adapter.setup_component_testing(hf, bridge_model=bridge)
    report = ComponentBenchmarker(bridge, hf, bridge.adapter, bridge.cfg).benchmark_all_components()

    cross = [r for r in report.component_results if r.component_path.endswith(".cross_attn")]
    assert cross, "cross-attention must stay under isolation test"
    assert all(r.passed for r in cross), [(r.component_path, r.error_message) for r in cross]


def test_block_level_fused_experts_are_skipped() -> None:
    """Gemma 4 mounts router-fed experts at blocks.N.experts, outside any mlp path."""
    report = _report("AlexKoff88/gemma4_tinystories")
    tested = {r.component_path for r in report.component_results}
    assert not any(p.endswith(".experts") for p in tested), sorted(tested)
    assert any(p.endswith(".router") for p in tested), "router must remain under test"
    failed = [(r.component_path, r.error_message) for r in report.component_results if not r.passed]
    assert not failed, failed


@pytest.mark.parametrize(
    "module, width",
    [
        (torch.nn.Linear(4, 3), 4),
        (torch.nn.Sequential(torch.nn.Linear(12, 3), torch.nn.SiLU(), torch.nn.Linear(3, 3)), 12),
        (torch.nn.Linear(8, 3), 8),
        (torch.nn.LayerNorm(8), 8),
    ],
)
def test_probe_is_fitted_to_the_declared_input_width(module: torch.nn.Module, width: int) -> None:
    """BD3LM's sigma_map and adaln_modulation read a condition embedding, not d_model."""
    probe = torch.randn(2, 4, 8)
    fitted = ComponentBenchmarker._fit_probe_to_declared_width(module, probe)
    assert fitted.shape == (2, 4, width)
    assert torch.equal(fitted, ComponentBenchmarker._fit_probe_to_declared_width(module, probe))
    if width == 8:
        assert fitted is probe
    module(fitted)
