"""Model-free statistics over a per-example axis of an analysis result.

No model access: standard errors, a vectorized percentile bootstrap, a paired
sign-flip permutation test and an exact Clopper-Pearson interval for success
rates, plus the seeded-generator convention shared with sparse probing so every
consumer derives independent, reproducible streams the same way.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Iterator, Optional, Sequence, Tuple

import torch

_ALTERNATIVES = ("two-sided", "greater", "less")
_STATISTICS = ("mean", "median")
_SIGN_FLIP_CHUNK = 256


def derive_generator(seed: int, *labels: object) -> torch.Generator:
    """CPU generator keyed on ``seed`` and any labels (metric name, arm, repeat...).

    SHA-256 rather than ``hash`` keeps the derived seed stable across processes;
    the mask keeps it in torch's accepted int64 range.
    """
    key = ":".join([str(seed), *(str(label) for label in labels)]).encode()
    derived = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") & 0x7FFFFFFFFFFFFFFF
    return torch.Generator(device="cpu").manual_seed(derived)


def _to_last(x: torch.Tensor, dim: int) -> torch.Tensor:
    if not isinstance(x, torch.Tensor) or not x.is_floating_point():
        raise TypeError("expected a floating-point tensor")
    if x.ndim == 0:
        raise ValueError("expected at least one dimension to resample over")
    return x.movedim(dim, -1)


def standard_error(x: torch.Tensor, *, dim: int = -1) -> torch.Tensor:
    """Standard error of the mean along ``dim`` (unbiased std over sqrt(n)); needs n >= 2."""
    moved = _to_last(x, dim)
    n = moved.shape[-1]
    if n < 2:
        raise ValueError(f"standard_error needs at least 2 samples along dim {dim}, got {n}")
    return moved.std(dim=-1, unbiased=True) / math.sqrt(n)


def _sample_median(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sample median along ``dim``: the mean of the two middle values when the length is even.

    ``torch.median`` returns the lower of the two middle values instead, which biases the
    statistic downward and makes ``median(-x) != -median(x)``.
    """
    ordered = t.sort(dim=dim).values
    n = ordered.shape[dim]
    lower = ordered.select(dim, (n - 1) // 2)
    upper = ordered.select(dim, n // 2)
    # Halving each value first keeps the midpoint finite whenever both values are finite (no
    # overflow in ``upper - lower``) and infinite when one of them is (no ``inf - inf``).
    # Equal middle values, including an odd length, are returned unchanged.
    return torch.where(lower == upper, lower, lower / 2 + upper / 2)


def bootstrap_ci(
    x: torch.Tensor,
    *,
    dim: int = -1,
    statistic: str = "mean",
    confidence: float = 0.95,
    n_resamples: int = 1000,
    generator: Optional[torch.Generator] = None,
    chunk_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Percentile bootstrap interval of ``statistic`` along ``dim``, vectorized over the rest.

    Resamples with replacement using a CPU ``generator`` (``derive_generator(0)``
    when omitted), ``chunk_size`` resamples at a time so memory stays at
    ``chunk_size × n`` per leading cell. Returns ``(low, high)`` with ``dim``
    removed.

    A percentile bootstrap cannot express uncertainty a sample does not contain:
    a constant vector resamples to itself and the interval collapses to a point
    whatever ``n`` is, and intervals on 4-8 samples are wide and skewed. For
    binary success rates prefer an exact interval (:func:`success_rate_ci`).
    """
    if statistic not in _STATISTICS:
        raise ValueError(f"statistic must be one of {_STATISTICS}, got {statistic!r}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if n_resamples < 1 or chunk_size < 1:
        raise ValueError("n_resamples and chunk_size must be >= 1")
    moved = _to_last(x, dim)
    n = moved.shape[-1]
    if n < 1:
        raise ValueError("cannot bootstrap an empty axis")
    gen = generator if generator is not None else derive_generator(0)
    reduce = torch.mean if statistic == "mean" else _sample_median
    draws_dtype = torch.promote_types(x.dtype, torch.float32)
    scale: Optional[torch.Tensor] = None
    if statistic == "mean":
        moved = moved.to(draws_dtype)
        # Bound both the resampled sum and the span used by quantile interpolation.
        divisor = 2.0 ** max(2, n.bit_length())
        peak = moved.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(
            peak > torch.finfo(moved.dtype).max / divisor,
            torch.full_like(peak, divisor),
            torch.ones_like(peak),
        )
        moved = moved / scale
    stats = []
    for start in range(0, n_resamples, chunk_size):
        count = min(chunk_size, n_resamples - start)
        idx = torch.randint(0, n, (count, n), generator=gen).to(moved.device)
        resampled = moved[..., idx]  # [..., count, n]
        stats.append(reduce(resampled, dim=-1))
    draws = torch.cat(stats, dim=-1).to(draws_dtype)
    alpha = (1.0 - confidence) / 2.0
    low = torch.quantile(draws, alpha, dim=-1)
    high = torch.quantile(draws, 1.0 - alpha, dim=-1)
    if scale is not None:
        low = low * scale.squeeze(-1)
        high = high * scale.squeeze(-1)
    return low.to(x.dtype), high.to(x.dtype)


def sign_flip_permutation_pvalue(
    effects: torch.Tensor,
    *,
    dim: int = -1,
    n_permutations: int = 1000,
    generator: Optional[torch.Generator] = None,
    alternative: str = "two-sided",
    exact_max_n: int = 12,
) -> torch.Tensor:
    """Paired sign-flip permutation p-value that the mean effect along ``dim`` is zero.

    The null is that each per-example effect is symmetric about zero, so every
    pattern of sign flips is equally likely. With ``n <= exact_max_n`` examples
    all ``2**n`` patterns are enumerated and the p-value is exact and
    deterministic; otherwise ``n_permutations`` random patterns are drawn from
    the CPU ``generator`` and the p-value is ``(hits + 1) / (n_permutations + 1)``.
    ``alternative`` is ``"two-sided"`` (``|null| >= |observed|``), ``"greater"``
    or ``"less"``. A null mean within a relative ``100 * eps`` of the observed one
    counts as a tie, absorbing summation-order error; there is no absolute floor, so
    near-zero observed effects get essentially no tolerance. Sign patterns are
    evaluated 256 at a time in both modes, so memory stays at ``256 × n`` per
    leading cell. A leading cell with any non-finite effect gets a NaN p-value. Returns a
    tensor with ``dim`` removed.
    """
    if alternative not in _ALTERNATIVES:
        raise ValueError(f"alternative must be one of {_ALTERNATIVES}, got {alternative!r}")
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1")
    moved = _to_last(effects, dim).to(torch.promote_types(effects.dtype, torch.float32))
    n = moved.shape[-1]
    if n < 1:
        raise ValueError("cannot permute an empty axis")
    # A positive power-of-two rescale preserves comparisons and bounds every signed sum.
    divisor = 2.0 ** n.bit_length()
    peak = moved.abs().amax(dim=-1, keepdim=True)
    samples = torch.where(peak > torch.finfo(moved.dtype).max / divisor, moved / divisor, moved)
    observed = samples.mean(dim=-1, keepdim=True)  # [..., 1]
    if n <= exact_max_n:
        hits = _sign_flip_hits(samples, observed, alternative, _exact_sign_chunks(n, samples))
        pvalue = hits / 2**n
    else:
        gen = generator if generator is not None else derive_generator(0)
        signs = _random_sign_chunks(n, n_permutations, gen, samples)
        hits = _sign_flip_hits(samples, observed, alternative, signs)
        pvalue = (hits + 1.0) / (n_permutations + 1.0)
    # NaN compares false against every null mean and an infinite effect makes the tie
    # tolerance infinite, so either would read as a maximally significant 0.
    return pvalue.masked_fill((~moved.isfinite()).any(dim=-1), math.nan)


def _sign_flip_hits(
    moved: torch.Tensor,
    observed: torch.Tensor,
    alternative: str,
    sign_chunks: Iterator[torch.Tensor],
) -> torch.Tensor:
    hits = torch.zeros(moved.shape[:-1], dtype=moved.dtype, device=moved.device)
    for signs in sign_chunks:
        null = (moved.unsqueeze(-2) * signs).mean(dim=-1)  # [..., chunk]
        hits = hits + _count_hits(null, observed, alternative)
    return hits


def _exact_sign_chunks(n: int, like: torch.Tensor) -> Iterator[torch.Tensor]:
    # Bit i of the row index, most significant first, reproduces itertools.product((1, -1)) order.
    shifts = torch.arange(n - 1, -1, -1, device=like.device)
    for start in range(0, 2**n, _SIGN_FLIP_CHUNK):
        rows = torch.arange(start, min(start + _SIGN_FLIP_CHUNK, 2**n), device=like.device)
        bits = (rows.unsqueeze(-1) >> shifts) & 1
        yield (1 - 2 * bits).to(like.dtype)


def _random_sign_chunks(
    n: int, n_permutations: int, gen: torch.Generator, like: torch.Tensor
) -> Iterator[torch.Tensor]:
    for start in range(0, n_permutations, _SIGN_FLIP_CHUNK):
        count = min(_SIGN_FLIP_CHUNK, n_permutations - start)
        signs = torch.randint(0, 2, (count, n), generator=gen).to(like.device).to(like.dtype)
        yield signs * 2 - 1


def _count_hits(null: torch.Tensor, observed: torch.Tensor, alternative: str) -> torch.Tensor:
    # Relative to the observed statistic: tolerate reduction-order ties without an absolute floor.
    tolerance = observed.abs() * (100 * torch.finfo(null.dtype).eps)
    if alternative == "two-sided":
        hit = null.abs() >= observed.abs() - tolerance
    elif alternative == "greater":
        hit = null >= observed - tolerance
    else:
        hit = null <= observed + tolerance
    return hit.sum(dim=-1).to(null.dtype)


@dataclass(frozen=True)
class SuccessRateInterval:
    """An exact Clopper-Pearson confidence interval around a success rate.

    ``n_trials`` and ``n_successes`` are the counts behind the bounds.
    """

    point_estimate: float
    ci_low: float
    ci_high: float
    n_trials: int
    n_successes: int
    confidence: float


# A cap: bisection exits once float midpoints stop moving, typically after 53-90 halvings.
_CLOPPER_PEARSON_STEPS = 200


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """Exact ``P(X <= k)`` for ``X ~ Binomial(n, p)``.

    Sums ``exp(log_term - peak)`` in log space: ``comb(n, i)`` and ``p ** i`` overflow at large
    ``n``, and a recurrence from ``(1 - p) ** n`` underflows once ``n log(1 - p) < -745``.
    """
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    log_n_factorial = math.lgamma(n + 1)
    log_terms = [
        log_n_factorial - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        for i in range(k + 1)
    ]
    peak = max(log_terms)
    return min(1.0, math.exp(peak) * math.fsum(math.exp(term - peak) for term in log_terms))


def _clopper_pearson_bound(n_successes: int, n_trials: int, tail: float, *, upper: bool) -> float:
    """Solve one Clopper-Pearson bound by bisecting the exact binomial CDF.

    Lower solves ``P(X >= k) = tail``, upper ``P(X <= k) = tail``; swapping their bracket
    directions collapses every interval to ``[0, 1]``.
    """
    if upper and n_successes == n_trials:
        return 1.0
    if not upper and n_successes == 0:
        return 0.0
    low, high = 0.0, 1.0
    for _ in range(_CLOPPER_PEARSON_STEPS):
        midpoint = (low + high) / 2.0
        # Every later step would re-test this same midpoint and leave the result unchanged.
        if midpoint == low or midpoint == high:
            break
        if upper:
            # P(X <= k) decreases in p, so a CDF above the tail puts the bound above the midpoint.
            if _binomial_cdf(n_successes, n_trials, midpoint) > tail:
                low = midpoint
            else:
                high = midpoint
        else:
            # P(X >= k) increases in p, so a value above the tail puts the bound below the midpoint.
            if 1.0 - _binomial_cdf(n_successes - 1, n_trials, midpoint) > tail:
                high = midpoint
            else:
                low = midpoint
    return (low + high) / 2.0


def success_rate_ci(
    successes: Sequence[bool],
    *,
    confidence: float = 0.95,
) -> SuccessRateInterval:
    """Computes an exact Clopper-Pearson confidence interval for a success rate.

    Unlike a percentile bootstrap, which collapses to ``[0, 0]`` on an all-failure sample
    regardless of size, the interval widens as the trial count shrinks (``[0.0, 0.459]`` for
    zero successes out of six). Deterministic: no resampling and no seed.

    Raises:
        ValueError: If ``successes`` is empty or ``confidence`` is not in (0, 1).
    """
    if len(successes) == 0:
        raise ValueError("successes must be a non-empty sequence")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    n_trials = len(successes)
    n_successes = sum(1 for success in successes if success)
    tail = (1.0 - confidence) / 2.0
    return SuccessRateInterval(
        point_estimate=n_successes / n_trials,
        ci_low=_clopper_pearson_bound(n_successes, n_trials, tail, upper=False),
        ci_high=_clopper_pearson_bound(n_successes, n_trials, tail, upper=True),
        n_trials=n_trials,
        n_successes=n_successes,
        confidence=confidence,
    )
