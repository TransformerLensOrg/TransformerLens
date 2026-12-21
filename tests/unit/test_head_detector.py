"""Unit tests for head_detector edge cases."""

import math
from typing import Any

import pytest
import torch

from transformer_lens.ActivationCache import ActivationCache
from transformer_lens.config import TransformerLensConfig
from transformer_lens.head_detector import (
    compute_head_attention_similarity_score,
    detect_head,
    get_duplicate_token_head_detection_pattern,
    get_induction_head_detection_pattern,
    get_previous_token_head_detection_pattern,
)


class _StubModel:
    """Minimal structural match for TransformerLensModel used in unit tests."""

    def __init__(self, device: torch.device) -> None:
        self._cfg = TransformerLensConfig(
            n_layers=1,
            d_model=8,
            n_ctx=16,
            d_head=4,
            n_heads=1,
            d_vocab=32,
            device=str(device),
            dtype=torch.float32,
        )

    @property
    def cfg(self) -> TransformerLensConfig:
        return self._cfg

    def to_tokens(self, seq: str, truncate: bool = False) -> torch.Tensor:
        n = len(seq.split()) + 1
        return torch.arange(n, dtype=torch.long).unsqueeze(0)

    def run_with_cache(
        self, tokens: torch.Tensor, remove_batch_dim: bool = True
    ) -> tuple[None, ActivationCache]:
        seq_len = tokens.shape[-1]
        attn = torch.tril(torch.ones(1, seq_len, seq_len, device=self._cfg.device))
        attn = attn / attn.sum(dim=-1, keepdim=True)
        return None, ActivationCache(
            {"blocks.0.attn.hook_pattern": attn},
            self,
            has_batch_dim=not remove_batch_dim,
        )

    def run_with_hooks(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


def _accelerator_device() -> torch.device | None:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return None


def test_mul_score_zero_remaining_attention_returns_zero_not_nan() -> None:
    # A 2-token sequence has only BOS (col 0) and current-token (diagonal) entries.
    pattern_2 = torch.tensor([[1.0, 0.0], [0.4, 0.6]])
    det_2 = get_previous_token_head_detection_pattern(torch.tensor([[0, 1]]))
    score = compute_head_attention_similarity_score(
        pattern_2,
        detection_pattern=det_2,
        exclude_bos=True,
        exclude_current_token=True,
        error_measure="mul",
    )
    assert not math.isnan(score)
    assert score == 0.0

    # A longer attention-sink head that puts all weight on BOS and the current token.
    pattern_sink = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [0.7, 0.0, 0.3, 0.0],
            [0.8, 0.0, 0.0, 0.2],
        ]
    )
    det_4 = get_previous_token_head_detection_pattern(torch.tensor([[0, 1, 2, 3]]))
    sink_score = compute_head_attention_similarity_score(
        pattern_sink,
        detection_pattern=det_4,
        exclude_bos=True,
        exclude_current_token=True,
        error_measure="mul",
    )
    assert not math.isnan(sink_score)
    assert sink_score == 0.0


def test_mul_score_preserves_nonzero_behavior() -> None:
    pattern = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.2, 0.6, 0.2],
        ]
    )
    det = get_previous_token_head_detection_pattern(torch.tensor([[0, 1, 2]]))
    score = compute_head_attention_similarity_score(
        pattern,
        detection_pattern=det,
        exclude_bos=True,
        exclude_current_token=True,
        error_measure="mul",
    )
    assert score == pytest.approx(1.0)


def test_detect_head_list_excludes_zero_remaining_attention_prompts_from_mean() -> None:
    model = _StubModel(torch.device("cpu"))
    normal_only = detect_head(
        model,
        "hello world again",
        "previous_token_head",
        exclude_bos=True,
        exclude_current_token=True,
        error_measure="mul",
    )
    mixed = detect_head(
        model,
        ["hello", "hello world again"],
        "previous_token_head",
        exclude_bos=True,
        exclude_current_token=True,
        error_measure="mul",
    )
    assert torch.isfinite(mixed).all()
    assert torch.allclose(mixed, normal_only)

    # When every prompt has zero remaining attention, return 0.0 (no NaN).
    all_empty = detect_head(
        model,
        ["hello", "world"],
        "previous_token_head",
        exclude_bos=True,
        exclude_current_token=True,
        error_measure="mul",
    )
    assert torch.equal(all_empty, torch.zeros_like(all_empty))


def test_duplicate_and_induction_patterns_on_accelerator_if_available() -> None:
    tokens_cpu = torch.tensor([[0, 1, 2, 1, 2]])
    expected_dup = get_duplicate_token_head_detection_pattern(tokens_cpu)
    expected_ind = get_induction_head_detection_pattern(tokens_cpu)

    device = _accelerator_device()
    if device is None:
        pytest.skip("No accelerator available")

    tokens_dev = tokens_cpu.to(device)
    assert torch.equal(get_duplicate_token_head_detection_pattern(tokens_dev), expected_dup)
    assert torch.equal(get_induction_head_detection_pattern(tokens_dev), expected_ind)


def test_detect_head_follows_attention_pattern_device() -> None:
    device = _accelerator_device()
    if device is None:
        pytest.skip("No accelerator available")

    model = _StubModel(device)
    cpu_pattern = get_previous_token_head_detection_pattern(torch.tensor([[0, 1, 2, 3]]))

    # Accelerator cache with CPU tensor detection pattern.
    scores_dev_cache = detect_head(model, "one two three", cpu_pattern, error_measure="mul")
    assert torch.isfinite(scores_dev_cache).all()

    # CPU cache passed to an accelerator model (e.g. cache.to("cpu")) with CPU and
    # accelerator tensor patterns as well as a named string pattern.
    cpu_attn = torch.tril(torch.ones(1, 4, 4, device=torch.device("cpu")))
    cpu_attn = cpu_attn / cpu_attn.sum(dim=-1, keepdim=True)
    cpu_cache = ActivationCache(
        {"blocks.0.attn.hook_pattern": cpu_attn}, model, has_batch_dim=False
    )

    scores_cpu_cache_cpu_pat = detect_head(
        model, "one two three", cpu_pattern, cache=cpu_cache, error_measure="mul"
    )
    scores_cpu_cache_dev_pat = detect_head(
        model, "one two three", cpu_pattern.to(device), cache=cpu_cache, error_measure="mul"
    )
    scores_cpu_cache_str_pat = detect_head(
        model, "one two three", "previous_token_head", cache=cpu_cache, error_measure="mul"
    )
    assert torch.allclose(scores_cpu_cache_cpu_pat, scores_dev_cache)
    assert torch.allclose(scores_cpu_cache_dev_pat, scores_dev_cache)
    assert torch.allclose(scores_cpu_cache_str_pat, scores_dev_cache)
