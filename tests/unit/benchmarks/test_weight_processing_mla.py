"""MLA exposes no W_V / b_V, so the phase-3 value checks do not apply to it.

MLABridge raises NotImplementedError for the standard weight names; ``hasattr``
only absorbs AttributeError, so both checks reported a failure on every MLA
checkpoint (MiniCPM3, DeepSeek-V2) for a weight the architecture does not have.
"""

import pytest
import torch

from transformer_lens.benchmarks.utils import BenchmarkSeverity
from transformer_lens.benchmarks.weight_processing import (
    benchmark_value_bias_folding,
    benchmark_weight_modification,
)
from transformer_lens.model_bridge import TransformerBridge

TEXT = "The quick brown fox jumps over the lazy dog."


@pytest.fixture(scope="module")
def mla_bridge():
    try:
        return TransformerBridge.boot_transformers(
            "optimum-intel-internal-testing/tiny-random-minicpm3",
            device="cpu",
            dtype=torch.float32,
        )
    except (OSError, ConnectionError, TimeoutError) as exc:
        pytest.skip(f"fixture unavailable offline: {exc}")


def test_value_bias_folding_reports_no_value_bias(mla_bridge) -> None:
    result = benchmark_value_bias_folding(mla_bridge, TEXT)
    assert result.passed, result.message
    assert result.details == {"has_bias": False}


def test_weight_modification_is_skipped_not_failed(mla_bridge) -> None:
    result = benchmark_weight_modification(mla_bridge, TEXT)
    assert result.severity == BenchmarkSeverity.SKIPPED, result.message
    assert result.passed
