#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Writes bounds-KEY-PHASE.json from a reference's self-variance (prereg.json "bound_rule").

    bounds.py --variance VARIANCE.json --key KEY --phase short|depth --out BOUNDS.json

VARIANCE.json is m35-qwen38-27b/variance.py --all-pairs --json over the
reference's geometry dumps of that key and phase. Rule: hard <= max(3, 3 x the
worst pair's hard mismatches); mean |dNLL| <= the worst pair's + 25%, rounded
up at the third significant digit, floor 0.02; |PPL delta| <= 2.0%; near tie 0.5.
"""
import argparse
import json
import math
import pathlib


def round_up_3sig(x: float) -> float:
    if x <= 0:
        return 0.0
    step = 10 ** (math.floor(math.log10(x)) - 2)
    return math.ceil(x / step - 1e-9) * step


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--variance", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--phase", choices=["short", "depth"], required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    v = json.loads(pathlib.Path(a.variance).read_text())
    pairs = v["pairs"]
    if len(pairs) < 2:
        raise SystemExit("fewer than two geometries")
    hard = max(len(x["hard"]) for x in pairs)
    mean = max(x["mean_abs_nll_diff"] for x in pairs)
    ppl = max(abs(x["ppl_delta_pct"]) for x in pairs)
    bounds = {
        "expected_targets": 1023 if a.phase == "short" else 9215,
        "near_tie": 0.5,
        "max_hard_mismatches": max(3, 3 * hard),
        "max_abs_ppl_delta_pct": 2.0,
        "max_mean_abs_nll_diff": round(max(0.02, round_up_3sig(mean * 1.25)), 6),
    }
    geoms = sorted({x["candidate"] for x in pairs})
    note = (f"F17 {a.key} {a.phase}: prereg.json bound_rule over the reference's {len(geoms)} geometries "
            f"({', '.join(geoms)}; {len(pairs)} ordered pairs): worst hard {hard}, worst mean |dNLL| "
            f"{mean:.5f}, worst |PPL delta| {ppl:.4f}%")
    pathlib.Path(a.out).write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note,
                                               "bounds": bounds}, indent=1) + "\n")
    print(note)
    print(json.dumps(bounds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
