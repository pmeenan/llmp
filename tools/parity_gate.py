#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""D-142 performance parity qualification gate for interleaved ABBA comparisons.

Evaluates paired ABBA blocks per workload cell (prefill, decode, wall cross-check,
depth, concurrency) against the fastest applicable reference engine:
  - Ratio convention: llmp / ref for throughput (higher is better) and
    ref / llmp for latency (lower is better), so > 1.000x always means
    llmpalooza is faster and < 1.000x means slower.
  - Computes paired block log-ratios, geometric mean ratio, 95% two-sided
    Student-t CI, 95% one-sided non-inferiority lower bound, and spread.
  - Classifies each cell strictly as:
      faster     : n >= 2 and 95% two-sided CI lower bound > 1.000
      slower     : n >= 2 and 95% two-sided CI upper bound < 1.000
                   (any reproducible loss < 1.000x is an open gap, however small)
      parity     : ONLY when a positive --equiv-bound is explicitly predeclared,
                   n >= 3, not reproducibly slower (ci_high >= 1.000), and the
                   95% one-sided lower bound >= 1.0 - equiv_bound. Overlapping
                   raw ranges alone NEVER establish parity.
      unresolved : n == 1, or n >= 2 inconclusive near 1.000x without a
                   satisfied predeclared equivalence bound.
      unmeasured : n == 0 paired blocks.
  - Enforces NO OFFSETTING across phases, depths, or concurrencies:
    verdict is QUALIFIED iff at least one required cell exists, EVERY required
    cell is faster or parity, and NO wall cross-check cell is slower.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import sys
from typing import Any, Iterable, Sequence

sys.dont_write_bytecode = True


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta I_x(a, b) (Lentz)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_upper_tail(t_val: float, df: int) -> float:
    """Exact upper-tail probability P(T >= t_val) for Student's t (t_val >= 0)."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if t_val <= 0.0:
        return 0.5
    x = df / (df + t_val * t_val)
    return 0.5 * _regularized_incomplete_beta(0.5 * df, 0.5, x)


def student_t_critical(df: int, upper_tail_prob: float) -> float:
    """Exact Student-t critical value t such that P(T >= t) = upper_tail_prob."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if not (0.0 < upper_tail_prob < 0.5):
        raise ValueError(f"upper_tail_prob must be in (0, 0.5), got {upper_tail_prob}")
    lo = 0.0
    hi = 1.0
    while student_t_upper_tail(hi, df) > upper_tail_prob:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_upper_tail(mid, df) > upper_tail_prob:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _as_positive_floats(value: Any, field: str) -> list[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        vals = [float(value)]
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        vals = [float(v) for v in value]
    else:
        raise ValueError(f"{field} must be a positive number or sequence of positive numbers")
    if not vals:
        raise ValueError(f"{field} must not be empty")
    for v in vals:
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"{field} values must be finite and > 0, got {v!r}")
    return vals


def _geomean(values: Sequence[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))


@dataclasses.dataclass(frozen=True)
class BlockSample:
    llmp: tuple[float, ...]
    ref: tuple[float, ...]


@dataclasses.dataclass(frozen=True)
class CellResult:
    name: str
    phase: str
    metric: str
    reference: str
    required: bool
    blocks: int
    block_ratios: tuple[float, ...]
    block_log_ratios: tuple[float, ...]
    ratio: float | None
    ci_low: float | None
    ci_high: float | None
    ci_low_one_sided: float | None
    ratio_min: float | None
    ratio_max: float | None
    spread: float | None
    llmp_range: tuple[float, float] | None
    ref_range: tuple[float, float] | None
    ranges_overlap: bool | None
    equiv_bound: float | None
    status: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "phase": self.phase,
            "metric": self.metric,
            "reference": self.reference,
            "required": self.required,
            "blocks": self.blocks,
            "block_ratios": list(self.block_ratios),
            "block_log_ratios": list(self.block_log_ratios),
            "ratio": self.ratio,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "ci_low_one_sided": self.ci_low_one_sided,
            "ratio_min": self.ratio_min,
            "ratio_max": self.ratio_max,
            "spread": self.spread,
            "llmp_range": list(self.llmp_range) if self.llmp_range is not None else None,
            "ref_range": list(self.ref_range) if self.ref_range is not None else None,
            "ranges_overlap": self.ranges_overlap,
            "equiv_bound": self.equiv_bound,
            "status": self.status,
            "reason": self.reason,
        }


@dataclasses.dataclass(frozen=True)
class GateResult:
    model: str
    verdict: str
    cells: tuple[CellResult, ...]
    failing_cells: tuple[str, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "verdict": self.verdict,
            "failing_cells": list(self.failing_cells),
            "reasons": list(self.reasons),
            "cells": [c.to_dict() for c in self.cells],
        }


def parse_blocks(raw_cell: dict[str, Any]) -> list[BlockSample]:
    """Parse paired ABBA blocks from either `blocks` or equal-length `llmp`/`ref`."""
    if "blocks" in raw_cell and raw_cell["blocks"] is not None:
        raw_blocks = raw_cell["blocks"]
        if not isinstance(raw_blocks, list):
            raise ValueError(f"cell {raw_cell.get('name')!r}: blocks must be a list")
        parsed: list[BlockSample] = []
        for idx, b in enumerate(raw_blocks):
            if not isinstance(b, dict) or "llmp" not in b or "ref" not in b:
                raise ValueError(
                    f"cell {raw_cell.get('name')!r}: block[{idx}] must have 'llmp' and 'ref'"
                )
            llmp_vals = _as_positive_floats(b["llmp"], f"block[{idx}].llmp")
            ref_vals = _as_positive_floats(b["ref"], f"block[{idx}].ref")
            parsed.append(BlockSample(tuple(llmp_vals), tuple(ref_vals)))
        return parsed

    if "llmp" in raw_cell or "ref" in raw_cell:
        llmp_list = raw_cell.get("llmp")
        ref_list = raw_cell.get("ref")
        if llmp_list is None:
            llmp_list = []
        if ref_list is None:
            ref_list = []
        if not isinstance(llmp_list, list) or not isinstance(ref_list, list):
            raise ValueError(
                f"cell {raw_cell.get('name')!r}: 'llmp' and 'ref' must be lists"
            )
        if len(llmp_list) != len(ref_list):
            raise ValueError(
                f"cell {raw_cell.get('name')!r}: llmp ({len(llmp_list)}) and ref ({len(ref_list)}) must have equal length"
            )
        return [
            BlockSample(
                tuple(_as_positive_floats(a, f"llmp[{i}]")),
                tuple(_as_positive_floats(b, f"ref[{i}]")),
            )
            for i, (a, b) in enumerate(zip(llmp_list, ref_list))
        ]
    return []


def evaluate_cell(
    *,
    name: str,
    phase: str,
    metric: str,
    blocks: Sequence[BlockSample],
    reference: str = "",
    required: bool | None = None,
    equiv_bound: float | None = None,
    confidence: float = 0.95,
) -> CellResult:
    """Evaluate one workload cell under D-142."""
    if metric not in ("throughput", "latency"):
        raise ValueError(f"cell {name!r}: metric must be 'throughput' or 'latency', got {metric!r}")
    if equiv_bound is not None:
        if not math.isfinite(equiv_bound) or equiv_bound <= 0.0 or equiv_bound >= 1.0:
            raise ValueError(
                f"cell {name!r}: equiv_bound must be in (0, 1), got {equiv_bound!r}"
            )
    if not (0.5 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0.5, 1.0), got {confidence!r}")

    is_required = (phase != "wall") if required is None else bool(required)
    n = len(blocks)
    if n == 0:
        return CellResult(
            name=name,
            phase=phase,
            metric=metric,
            reference=reference,
            required=is_required,
            blocks=0,
            block_ratios=(),
            block_log_ratios=(),
            ratio=None,
            ci_low=None,
            ci_high=None,
            ci_low_one_sided=None,
            ratio_min=None,
            ratio_max=None,
            spread=None,
            llmp_range=None,
            ref_range=None,
            ranges_overlap=None,
            equiv_bound=equiv_bound,
            status="unmeasured",
            reason="no paired blocks recorded",
        )

    all_llmp: list[float] = []
    all_ref: list[float] = []
    block_ratios: list[float] = []
    block_log_ratios: list[float] = []
    for blk in blocks:
        all_llmp.extend(blk.llmp)
        all_ref.extend(blk.ref)
        a = _geomean(blk.llmp)
        b = _geomean(blk.ref)
        r = (a / b) if metric == "throughput" else (b / a)
        block_ratios.append(r)
        block_log_ratios.append(math.log(r))

    llmp_range = (min(all_llmp), max(all_llmp))
    ref_range = (min(all_ref), max(all_ref))
    ranges_overlap = llmp_range[0] <= ref_range[1] and ref_range[0] <= llmp_range[1]

    mean_log = sum(block_log_ratios) / n
    ratio = math.exp(mean_log)
    ratio_min = min(block_ratios)
    ratio_max = max(block_ratios)
    spread = ratio_max - ratio_min

    if n < 2:
        return CellResult(
            name=name,
            phase=phase,
            metric=metric,
            reference=reference,
            required=is_required,
            blocks=n,
            block_ratios=tuple(block_ratios),
            block_log_ratios=tuple(block_log_ratios),
            ratio=ratio,
            ci_low=None,
            ci_high=None,
            ci_low_one_sided=None,
            ratio_min=ratio_min,
            ratio_max=ratio_max,
            spread=spread,
            llmp_range=llmp_range,
            ref_range=ref_range,
            ranges_overlap=ranges_overlap,
            equiv_bound=equiv_bound,
            status="unresolved",
            reason=f"only {n} paired block (need >= 2 interleaved blocks for uncertainty)",
        )

    df = n - 1
    var_log = sum((d - mean_log) ** 2 for d in block_log_ratios) / df
    se_log = math.sqrt(var_log / n)
    alpha = 1.0 - confidence
    t_two_sided = student_t_critical(df, alpha / 2.0)
    t_one_sided = student_t_critical(df, alpha)

    ci_low = math.exp(mean_log - t_two_sided * se_log)
    ci_high = math.exp(mean_log + t_two_sided * se_log)
    ci_low_one_sided = math.exp(mean_log - t_one_sided * se_log)

    if ci_high < 1.0:
        status = "slower"
        reason = f"reproducible loss: 95% CI [{ci_low:.4f}x, {ci_high:.4f}x] < 1.0000x"
    elif ci_low > 1.0:
        status = "faster"
        reason = f"reproducibly faster: 95% CI [{ci_low:.4f}x, {ci_high:.4f}x] > 1.0000x"
    elif equiv_bound is not None and n >= 3 and ci_low_one_sided >= (1.0 - equiv_bound):
        status = "parity"
        reason = (
            f"within predeclared equiv_bound={equiv_bound:.4f}: "
            f"one-sided 95% lower bound {ci_low_one_sided:.4f}x >= {1.0 - equiv_bound:.4f}x"
        )
    else:
        status = "unresolved"
        if equiv_bound is None:
            overlap_note = (
                "; raw ranges overlap (never proves parity under D-142)"
                if ranges_overlap
                else ""
            )
            reason = (
                f"inconclusive near 1.0000x: 95% CI [{ci_low:.4f}x, {ci_high:.4f}x] "
                f"spans 1.0000x with no predeclared equiv_bound{overlap_note}"
            )
        elif n < 3:
            reason = (
                f"inconclusive: only {n} paired blocks (need >= 3 interleaved blocks "
                f"for parity under equiv_bound={equiv_bound:.4f})"
            )
        else:
            reason = (
                f"inconclusive: one-sided 95% lower bound {ci_low_one_sided:.4f}x < "
                f"{1.0 - equiv_bound:.4f}x (equiv_bound={equiv_bound:.4f})"
            )

    return CellResult(
        name=name,
        phase=phase,
        metric=metric,
        reference=reference,
        required=is_required,
        blocks=n,
        block_ratios=tuple(block_ratios),
        block_log_ratios=tuple(block_log_ratios),
        ratio=ratio,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_low_one_sided=ci_low_one_sided,
        ratio_min=ratio_min,
        ratio_max=ratio_max,
        spread=spread,
        llmp_range=llmp_range,
        ref_range=ref_range,
        ranges_overlap=ranges_overlap,
        equiv_bound=equiv_bound,
        status=status,
        reason=reason,
    )


def evaluate_gate(
    payload: dict[str, Any],
    *,
    equiv_bound_override: float | None = None,
    confidence: float = 0.95,
) -> GateResult:
    """Evaluate all cells in a gate payload with strict D-142 no-offsetting."""
    model = str(payload.get("model", ""))
    default_ref = str(payload.get("reference", ""))
    default_equiv = (
        equiv_bound_override
        if equiv_bound_override is not None
        else payload.get("equiv_bound")
    )
    raw_cells = payload.get("cells")
    if not isinstance(raw_cells, list):
        raise ValueError("payload must contain a 'cells' list")

    results: list[CellResult] = []
    for idx, raw in enumerate(raw_cells):
        if not isinstance(raw, dict):
            raise ValueError(f"cells[{idx}] must be an object")
        name = str(raw.get("name") or f"cell_{idx}")
        phase = str(raw.get("phase") or "decode")
        metric = str(raw.get("metric") or "throughput")
        reference = str(raw.get("reference") or default_ref)
        required = raw.get("required")
        cell_equiv = raw.get("equiv_bound", default_equiv)
        if equiv_bound_override is not None:
            cell_equiv = equiv_bound_override
        blocks = parse_blocks(raw)
        results.append(
            evaluate_cell(
                name=name,
                phase=phase,
                metric=metric,
                blocks=blocks,
                reference=reference,
                required=required,
                equiv_bound=cell_equiv,
                confidence=confidence,
            )
        )

    failing_cells: list[str] = []
    reasons: list[str] = []
    required_count = 0
    for c in results:
        if c.required:
            required_count += 1
            if c.status not in ("faster", "parity"):
                failing_cells.append(c.name)
                reasons.append(f"{c.name} ({c.phase}): {c.status} — {c.reason}")
        elif c.phase == "wall" and c.status == "slower":
            failing_cells.append(c.name)
            reasons.append(f"{c.name} (wall cross-check): slower — {c.reason}")

    if required_count == 0:
        verdict = "NOT_QUALIFIED"
        reasons.append("no required cells present")
    elif failing_cells:
        verdict = "NOT_QUALIFIED"
    else:
        verdict = "QUALIFIED"

    return GateResult(
        model=model,
        verdict=verdict,
        cells=tuple(results),
        failing_cells=tuple(failing_cells),
        reasons=tuple(reasons),
    )


def format_report(result: GateResult) -> str:
    lines: list[str] = []
    header = f"D-142 Parity Gate: {result.verdict}"
    if result.model:
        header += f" ({result.model})"
    lines.append(header)
    lines.append("")
    lines.append(
        f"{'Cell':<24} {'Phase':<8} {'Metric':<10} {'N':>3} "
        f"{'Ratio':>8} {'95% CI':<19} {'Spread':>8} {'Status':<11} {'Reference'}"
    )
    lines.append("-" * 108)
    for c in result.cells:
        ratio_s = f"{c.ratio:.4f}x" if c.ratio is not None else "-"
        ci_s = (
            f"[{c.ci_low:.4f}, {c.ci_high:.4f}]"
            if c.ci_low is not None and c.ci_high is not None
            else "-"
        )
        spread_s = f"{c.spread:.4f}" if c.spread is not None else "-"
        lines.append(
            f"{c.name:<24} {c.phase:<8} {c.metric:<10} {c.blocks:>3} "
            f"{ratio_s:>8} {ci_s:<19} {spread_s:>8} {c.status:<11} {c.reference}"
        )
    if result.reasons:
        lines.append("")
        lines.append("Blocking findings (no offsetting under D-142):")
        for r in result.reasons:
            lines.append(f"  - {r}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate D-142 interleaved ABBA performance parity comparisons."
    )
    parser.add_argument(
        "input",
        help="Path to JSON comparison file, or '-' to read from stdin.",
    )
    parser.add_argument(
        "--equiv-bound",
        type=float,
        default=None,
        help="Predeclared equivalence bound in (0, 1) (e.g. 0.005 for 0.5%%) for parity classification.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="Confidence level for Student-t intervals (default: 0.95).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of a human-readable table.",
    )
    args = parser.parse_args(argv)

    try:
        raw_text = (
            sys.stdin.read()
            if args.input == "-"
            else pathlib.Path(args.input).read_text(encoding="utf-8")
        )
        payload = json.loads(raw_text)
        if not isinstance(payload, dict):
            raise ValueError("top-level JSON must be an object")
        result = evaluate_gate(
            payload,
            equiv_bound_override=args.equiv_bound,
            confidence=args.confidence,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(format_report(result))
    return 0 if result.verdict == "QUALIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
