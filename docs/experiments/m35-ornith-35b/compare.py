#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Pair native and reference scores.jsonl against prereg.json's bounds (README.md).

    compare.py --native SCORES --reference SCORES --phase short|depth [--json OUT]

Exit 0 when every bound holds, 1 when one fails, 2 when the inputs are refused
(different positions or targets, a non-finite score).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent


def load(path: pathlib.Path) -> dict[int, dict]:
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["position"] in rows:
            raise SystemExit(f"{path}: duplicate position {row['position']}")
        if not math.isfinite(row["nll"]) or row["nll"] < 0:
            raise SystemExit(f"{path}: invalid NLL at {row['position']}")
        rows[row["position"]] = row
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=pathlib.Path, required=True)
    parser.add_argument("--reference", type=pathlib.Path, required=True)
    parser.add_argument("--phase", choices=["short", "depth"], required=True)
    parser.add_argument("--json", type=pathlib.Path)
    args = parser.parse_args()
    prereg = json.loads((HERE / "prereg.json").read_text())
    bounds = prereg["bounds"]
    phase = prereg["phases"][args.phase]
    native, ref = load(args.native), load(args.reference)
    expected = set(range(phase["first_scored"], phase["ids"]))
    if set(native) != expected or set(ref) != expected:
        print("refused: scored positions differ from the phase's", file=sys.stderr)
        return 2
    diffs, mismatches, near = [], [], []
    for p in sorted(expected):
        n, r = native[p], ref[p]
        if n["target"] != r["target"]:
            print(f"refused: target differs at {p}", file=sys.stderr)
            return 2
        diffs.append(n["nll"] - r["nll"])
        margin = r["top"][0][1] - r["top"][1][1]
        if n["top"][0][0] != r["top"][0][0]:
            entry = {"position": p, "native_top1": n["top"][0][0], "reference_top1": r["top"][0][0],
                     "reference_margin": margin}
            (near if margin < bounds["near_tie_margin_nats"] else mismatches).append(entry)
    count = len(diffs)
    n_nll = sum(native[p]["nll"] for p in expected) / count
    r_nll = sum(ref[p]["nll"] for p in expected) / count
    ppl_delta = (math.exp(n_nll) / math.exp(r_nll) - 1) * 100
    mean_abs = sum(abs(d) for d in diffs) / count
    worst = max(range(count), key=lambda i: abs(diffs[i]))
    checks = {
        "abs_ppl_delta_pct": abs(ppl_delta) <= bounds["max_abs_ppl_delta_pct"],
        "mean_abs_nll_diff": mean_abs <= bounds["max_mean_abs_nll_diff"],
        "greedy_outside_near_ties": len(mismatches) <= bounds["max_greedy_mismatch_outside_near_ties"],
    }
    report = {
        "phase": args.phase, "targets": count,
        "native": {"mean_nll": n_nll, "ppl": math.exp(n_nll)},
        "reference": {"mean_nll": r_nll, "ppl": math.exp(r_nll)},
        "ppl_delta_pct": ppl_delta, "mean_abs_nll_diff": mean_abs,
        "max_abs_nll_diff": abs(diffs[worst]), "max_at": sorted(expected)[worst],
        "greedy_equal": count - len(mismatches) - len(near),
        "near_tie_mismatches": near, "mismatches_outside_near_ties": mismatches,
        "checks": checks, "pass": all(checks.values()),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
