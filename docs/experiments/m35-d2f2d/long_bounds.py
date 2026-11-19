#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The long cell's bounds (prereg-addendum3.json): D3b's rule over ExLlamaV3's own geometries.

    long_bounds.py --ref tools/reference --truth truth.jsonl --out bounds.json arm1.jsonl arm2.jsonl ...

Each ExLlamaV3 arm is compared with the truth under a deliberately wide bound to read its
result; the bounds are max_hard_mismatches = max(1, 3 x worst), max_mean_abs_nll_diff = worst + 25%
rounded up to three decimals, near_tie 0.5, max_abs_ppl_delta_pct = max(2.0, 2 x worst).
"""
import argparse, json, math, pathlib, subprocess, sys, tempfile

p = argparse.ArgumentParser()
p.add_argument("--ref", required=True)
p.add_argument("--truth", required=True)
p.add_argument("--out", required=True)
p.add_argument("arms", nargs="+")
a = p.parse_args()
wide = {"format": "llmp-logit-bounds/1", "bounds": {"near_tie": 0.5, "max_hard_mismatches": 10**9,
        "max_abs_ppl_delta_pct": 10**6, "max_mean_abs_nll_diff": 10**6}}
worst = {"hard": 0, "nll": 0.0, "ppl": 0.0}
notes = []
with tempfile.TemporaryDirectory() as t:
    bp = pathlib.Path(t, "wide.json"); bp.write_text(json.dumps(wide))
    for arm in a.arms:
        r = subprocess.run([sys.executable, "-I", "-B", f"{a.ref}/logits.py", "compare", "--candidate", arm,
                            "--reference", a.truth, "--bounds", str(bp), "--json"],
                           capture_output=True, text=True)
        res = json.loads(r.stdout)["result"]
        worst["hard"] = max(worst["hard"], res["hard_mismatches"])
        worst["nll"] = max(worst["nll"], res["mean_abs_nll_diff"])
        worst["ppl"] = max(worst["ppl"], abs(res["ppl_delta_pct"]))
        notes.append(f"{pathlib.Path(arm).name} {res['mean_abs_nll_diff']:.4f}/{res['hard_mismatches']}/{res['ppl_delta_pct']:+.3f}%")
        expected = res.get("expected_targets") or res.get("targets")
out = {"format": "llmp-logit-bounds/1",
       "note": "D2f-2d long cell, D3b's rule over ExLlamaV3 arms against the BF16 sdpa truth: " + "; ".join(notes),
       "bounds": {"expected_targets": expected, "near_tie": 0.5,
                  "max_hard_mismatches": max(1, 3 * worst["hard"]),
                  "max_abs_ppl_delta_pct": max(2.0, round(2 * worst["ppl"], 4)),
                  "max_mean_abs_nll_diff": math.ceil(worst["nll"] * 1.25 * 1000) / 1000}}
pathlib.Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out["bounds"]))
