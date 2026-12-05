"""A model that draws random state at inference is detected and compared under one seed.

Huginn initialises its latent with ``torch.randn_like`` on every forward, so an
unseeded bridge-vs-HF comparison reads two different draws as a parity failure.
"""

import torch

from transformer_lens.benchmarks.main_benchmark import _pin_stochastic_forward
from transformer_lens.benchmarks.utils import (
    SEEDED_FORWARD_RESULT,
    BenchmarkResult,
    BenchmarkSeverity,
    forward_is_stochastic,
    pin_forward_noise,
)
from transformer_lens.tools.model_registry.verify_models import _build_verified_note

TOKENS = torch.arange(6).unsqueeze(0)


class _NoisyLatent(torch.nn.Module):
    """Deterministic readout of a freshly drawn latent, as in a depth-recurrent model."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.embed = torch.nn.Embedding(8, 4)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        embedded = self.embed(tokens)
        return embedded + torch.randn_like(embedded)


class _Drifting(torch.nn.Module):
    """Changes between calls for a reason no seed controls."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return tokens.float() + self.calls


class _Bridge:
    def __init__(self, model: torch.nn.Module) -> None:
        self.original_model = model

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.original_model(tokens)


def test_noise_is_detected_and_a_deterministic_forward_is_not() -> None:
    noisy, plain = _NoisyLatent(), torch.nn.Embedding(8, 4)
    assert forward_is_stochastic(lambda: noisy(TOKENS))
    assert not forward_is_stochastic(lambda: plain(TOKENS))


def test_pinned_forwards_agree_and_undo_restores_the_draw() -> None:
    model = _NoisyLatent()
    undo = pin_forward_noise(model)
    assert torch.equal(model(TOKENS), model(TOKENS))
    undo()
    assert not torch.equal(model(TOKENS), model(TOKENS))


def test_pinning_leaves_the_callers_rng_stream_alone() -> None:
    """P4 samples after each forward; a reseed that leaked would repeat one draw per token."""
    model = _NoisyLatent()
    pin_forward_noise(model)
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    model(TOKENS)
    assert torch.equal(torch.rand(3), expected)


def test_stochastic_bridge_and_its_reference_are_pinned_to_the_same_draw() -> None:
    bridge_model, reference = _NoisyLatent(), _NoisyLatent()
    assert _pin_stochastic_forward(_Bridge(bridge_model), TOKENS, reference)
    assert torch.equal(bridge_model(TOKENS), reference(TOKENS))


def test_deterministic_model_is_left_unpinned() -> None:
    model, reference = torch.nn.Embedding(8, 4), _NoisyLatent()
    assert not _pin_stochastic_forward(_Bridge(model), TOKENS, reference)
    assert "forward" not in model.__dict__ and "forward" not in reference.__dict__


def test_disagreement_a_seed_cannot_remove_is_left_unpinned() -> None:
    model = _Drifting()
    assert not _pin_stochastic_forward(_Bridge(model), TOKENS, None)
    assert "forward" not in model.__dict__


def test_registry_note_says_the_parity_was_seeded() -> None:
    passed = BenchmarkResult(
        name="forward_pass_logits",
        severity=BenchmarkSeverity.INFO,
        message="",
        passed=True,
        phase=1,
    )
    seeded = BenchmarkResult(
        name=SEEDED_FORWARD_RESULT, severity=BenchmarkSeverity.INFO, message="", passed=True
    )
    assert "fixed seed" not in _build_verified_note({1: 100.0}, [passed])
    assert _build_verified_note({1: 100.0}, [passed, seeded]).endswith(
        "stochastic forward, compared under a fixed seed"
    )
