"""Phase-3 centering checks on a model whose stacks are not called ``blocks``.

HRM-Text registers ``L_blocks`` / ``H_blocks`` and declares centering unsupported.
Both checks read ``bridge.blocks`` and reported "no attribute 'blocks'" as a
failure on any non-tiny checkpoint, and with centering declared unsupported
they scored the untouched weights as a failed centering.
"""

import pytest

from tests.integration.model_bridge.test_hrm_text_adapter import (
    _HRM_TEXT_AVAILABLE,
    _make_bridge,
    _make_tiny_hf_model,
)
from transformer_lens.benchmarks.utils import BenchmarkSeverity
from transformer_lens.benchmarks.weight_processing import (
    benchmark_attention_output_centering,
    benchmark_mlp_output_centering,
)

pytestmark = pytest.mark.skipif(
    not _HRM_TEXT_AVAILABLE, reason="HrmTextForCausalLM not available in installed transformers"
)

CHECKS = [benchmark_attention_output_centering, benchmark_mlp_output_centering]


@pytest.fixture()
def bridge():
    bridge = _make_bridge(_make_tiny_hf_model())
    # The checks return early on names that look like tiny random fixtures.
    bridge.cfg.model_name = "hrm-text"
    return bridge


@pytest.mark.parametrize("check", CHECKS)
def test_unsupported_centering_is_skipped(bridge, check) -> None:
    assert bridge.adapter.supports_center_writing_weights is False
    result = check(bridge, "")
    assert result.severity == BenchmarkSeverity.SKIPPED, result.message
    assert result.passed


@pytest.mark.parametrize("check", CHECKS)
def test_stacks_are_found_without_a_blocks_attribute(bridge, check, monkeypatch) -> None:
    assert not hasattr(bridge, "blocks")
    monkeypatch.setattr(bridge.adapter, "supports_center_writing_weights", True)
    result = check(bridge, "")
    assert result.severity != BenchmarkSeverity.ERROR, result.message
    assert result.details is not None and "mean" in result.details
