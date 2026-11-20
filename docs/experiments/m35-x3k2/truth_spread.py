#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""prereg.json quality addendum: a candidate dump's distances to the BF16 truth against the
spread of distances its arithmetic variants show (main same-day, the reference's geometries).

    truth_spread.py CANDIDATE.jsonl TRUTH.jsonl VARIANT.jsonl...

Distances (mean |dNLL|, hard mismatches at near tie 0.5, |PPL delta| %) come from logits.py's
own compare, as truth_verdict.py computes them. Prints one JSON line; exit 0 when the candidate
is within the variants' maximum on every metric.
"""
import json, pathlib, subprocess, sys

LOGITS = pathlib.Path(__file__).resolve().parents[3] / "tools" / "reference" / "logits.py"


def distance(candidate: pathlib.Path, truth: pathlib.Path) -> dict:
    bounds = pathlib.Path("/tmp") / f"x3k2-truthbounds-{candidate.name}.json"
    report = pathlib.Path("/tmp") / f"x3k2-vs-truth-{candidate.name}.json"
    bounds.write_text(json.dumps({"format": "llmp-logit-bounds/1",
                                  "bounds": {"near_tie": 0.5, "max_hard_mismatches": 10**9}}))
    subprocess.run([sys.executable, "-I", "-B", str(LOGITS), "compare", "--candidate", str(candidate),
                    "--reference", str(truth), "--bounds", str(bounds), "--report", str(report), "--json"],
                   check=False, stdout=subprocess.DEVNULL)
    r = json.loads(report.read_text())["result"]
    bounds.unlink(); report.unlink()
    return {"mean": r["mean_abs_nll_diff"], "hard": r["hard_mismatches"], "ppl": abs(r["ppl_delta_pct"])}


cand, truth, variants = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), map(pathlib.Path, sys.argv[3:])
c = distance(cand, truth)
v = {p.name: distance(p, truth) for p in variants}
most = {m: max(x[m] for x in v.values()) for m in c}
ok = {m: c[m] <= most[m] for m in c}
print(json.dumps({"candidate": c, "variants": v, "variants_max": most, "within": ok, "pass": all(ok.values())}))
sys.exit(0 if all(ok.values()) else 1)
