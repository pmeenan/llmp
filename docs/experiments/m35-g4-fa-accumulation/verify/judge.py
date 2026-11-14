#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""G4's verify re-gate (../prereg-verify.json): per region, each arm's one-row (decode) and
four-row (verify) dumps against the truth (0022's F32 forward at 512-row chunks), mean |dNLL|
and argmax disagreements; the truth's own spread (512 against 2,048 rows); the rule: 0022's
decode-to-truth and verify-to-truth at most 1.10 x main's. Exit 1 when a bound fails.

    judge.py DIR
"""
import json, pathlib, sys

REGIONS = {"below_window": (1, 1024), "across_window_and_ring": (1024, 2048)}


def load(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if "position" in r:
            rows[r["position"]] = r
    return rows


def dist(a, b, lo, hi):
    keys = [p for p in a if lo <= p < hi]
    d = sum(abs(a[p]["nll"] - b[p]["nll"]) for p in keys) / len(keys)
    arg = sum(a[p]["argmax"] != b[p]["argmax"] for p in keys)
    return {"targets": len(keys), "mean_abs_dnll": round(d, 5), "argmax_differs": arg}


d = pathlib.Path(sys.argv[1])
truth, truth2 = load(d / "truth-c512.jsonl"), load(d / "truth-c2048.jsonl")
arms = {k: load(d / f"{k}.jsonl") for k in ("main-c1", "main-c4", "g4-c1", "g4-c4")}
bad = 0
for name, (lo, hi) in REGIONS.items():
    rep = {"region": name, "truth_spread": dist(truth, truth2, lo, hi)}
    for k, rows in arms.items():
        rep[k] = dist(rows, truth, lo, hi)
    rep["verify_vs_decode"] = {a: dist(arms[f"{a}-c4"], arms[f"{a}-c1"], lo, hi) for a in ("main", "g4")}
    for path in ("c1", "c4"):
        m, g = rep[f"main-{path}"]["mean_abs_dnll"], rep[f"g4-{path}"]["mean_abs_dnll"]
        ok = g <= 1.10 * m
        rep[f"gate_{path}"] = {"g4": g, "bound": round(1.10 * m, 5), "pass": ok}
        bad += not ok
    print(json.dumps(rep))
sys.exit(1 if bad else 0)
