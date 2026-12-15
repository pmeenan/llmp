#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The M6 acceptance pass rule (docs/retention-policy.md "Statistics and pass rule").

Pure functions, no I/O. Bounds are distribution-free binomial order statistics:
with n samples sorted ascending x(1) <= ... <= x(n) and a continuous quantile
xi_q,

- x(k) is a one-sided upper bound at confidence c when
  P(Binomial(n, q) <= k - 1) >= c (the smallest such k is used);
- x(k) is a one-sided lower bound at confidence c when
  P(Binomial(n, q) >= k) >= c (the largest such k is used).

At n = 72, q = 0.95 and c = 0.975 the upper bound is the sample maximum
(0.95^72 < 0.025). Arithmetic is exact (fractions), so a bound never flips on
rounding at the edge.

A comparison (orientation, direction, cache condition, floor arm, statistic)
passes only when llmpalooza's upper bound is at most the smallest lower bound
among the valid reference arms. No valid reference arm, or a bound the sample
count cannot give, is inconclusive; neither inconclusive nor failed passes.
"""

from __future__ import annotations

import dataclasses
import math
from fractions import Fraction
from typing import Iterable, Mapping, Sequence

CONFIDENCE = Fraction(975, 1000)
STATISTICS = {"median": Fraction(1, 2), "p95": Fraction(95, 100)}


def _binomial_pmf(n: int, k: int, q: Fraction) -> Fraction:
    return math.comb(n, k) * q**k * (1 - q) ** (n - k)


def upper_rank(n: int, q: Fraction, confidence: Fraction = CONFIDENCE) -> int | None:
    """The 1-based order-statistic rank of the upper bound, or None if n is too small."""
    if n <= 0 or not 0 < q < 1 or not 0 < confidence < 1:
        raise ValueError("need n > 0, 0 < q < 1 and 0 < confidence < 1")
    cumulative = Fraction(0)
    for k in range(1, n + 1):
        cumulative += _binomial_pmf(n, k - 1, q)  # P(Binomial <= k - 1)
        if cumulative >= confidence:
            return k
    return None


def lower_rank(n: int, q: Fraction, confidence: Fraction = CONFIDENCE) -> int | None:
    """The 1-based order-statistic rank of the lower bound, or None if n is too small."""
    if n <= 0 or not 0 < q < 1 or not 0 < confidence < 1:
        raise ValueError("need n > 0, 0 < q < 1 and 0 < confidence < 1")
    tail = Fraction(0)
    for k in range(n, 0, -1):
        tail += _binomial_pmf(n, k, q)  # P(Binomial >= k)
        if tail >= confidence:
            return k
    return None


@dataclasses.dataclass(frozen=True)
class Bounds:
    n: int
    estimate: float  # the sample quantile (nearest-rank), for reporting
    lower: float | None
    upper: float | None


def bounds(samples: Sequence[float], q: Fraction, confidence: Fraction = CONFIDENCE) -> Bounds:
    if not samples:
        raise ValueError("no samples")
    ordered = sorted(float(s) for s in samples)
    if any(math.isnan(s) for s in ordered):
        raise ValueError("NaN sample")
    n = len(ordered)
    nearest = max(1, math.ceil(q * n))
    lo, hi = lower_rank(n, q, confidence), upper_rank(n, q, confidence)
    return Bounds(n=n, estimate=ordered[nearest - 1],
                  lower=None if lo is None else ordered[lo - 1],
                  upper=None if hi is None else ordered[hi - 1])


@dataclasses.dataclass(frozen=True)
class Comparison:
    key: tuple  # (orientation, direction, cache, floor_arm, statistic)
    verdict: str  # "pass" | "fail" | "inconclusive"
    llmp: Bounds | None  # None: no accepted floor-arm trials
    reference_floor: float | None  # the smallest valid reference lower bound
    floor_arm: str | None  # the reference arm that set it
    reason: str


def compare(key: tuple, llmp_samples: Sequence[float],
            references: Mapping[str, Sequence[float]], statistic: str,
            confidence: Fraction = CONFIDENCE) -> Comparison:
    """One comparison. `references` holds only valid reference arms' samples."""
    q = STATISTICS[statistic]
    mine = bounds(llmp_samples, q, confidence)
    if not references:
        return Comparison(key, "inconclusive", mine, None, None, "no valid reference arm")
    floors = {arm: bounds(samples, q, confidence) for arm, samples in references.items()}
    missing = sorted(arm for arm, b in floors.items() if b.lower is None)
    if mine.upper is None or missing:
        why = "llmpalooza's upper bound" if mine.upper is None else f"lower bound of {missing}"
        return Comparison(key, "inconclusive", mine, None, None,
                          f"sample count gives no {why}")
    arm = min(floors, key=lambda a: (floors[a].lower, a))
    floor = floors[arm].lower
    if mine.upper <= floor:
        return Comparison(key, "pass", mine, floor, arm, "upper bound at most every reference lower bound")
    return Comparison(key, "fail", mine, floor, arm, "upper bound above a reference lower bound")


def gate(comparisons: Iterable[Comparison]) -> str:
    """'pass' only if every comparison passes; any fail fails; otherwise inconclusive."""
    verdicts = [c.verdict for c in comparisons]
    if not verdicts:
        return "inconclusive"
    if "fail" in verdicts:
        return "fail"
    return "pass" if all(v == "pass" for v in verdicts) else "inconclusive"
