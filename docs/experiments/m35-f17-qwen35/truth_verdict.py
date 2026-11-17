#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""prereg.json "truth_regate": native and reference distances to the BF16 truth.

    truth_verdict.py --q DIR --key KEY --phase short|depth --truth TRUTH.jsonl [--json OUT]

For each of mean |dNLL|, hard mismatches (near tie 0.5) and |PPL delta|:
native's distance to the truth must be <= the reference's governing-geometry
distance + the reference's worst self-pair (variance-KEY-PHASE.json, all
ordered pairs of its geometries). Distances come from logits.py's own compare.
"""
import argparse
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
LOGITS = HERE.parents[2] / "tools" / "reference" / "logits.py"
NEAR = 0.5


def distance(candidate: pathlib.Path, truth: pathlib.Path) -> dict:
    bounds = {"format": "llmp-logit-bounds/1", "bounds": {"near_tie": NEAR, "max_hard_mismatches": 10**9}}
    tmp = candidate.with_suffix(".truthbounds.json")
    report = candidate.with_suffix(".vs-truth.json")
    tmp.write_text(json.dumps(bounds))
    subprocess.run([sys.executable, "-I", "-B", str(LOGITS), "compare", "--candidate", str(candidate),
                    "--reference", str(truth), "--bounds", str(tmp), "--report", str(report), "--json"],
                   check=False, stdout=subprocess.DEVNULL)
    tmp.unlink()
    r = json.loads(report.read_text())["result"]
    return {"mean": r["mean_abs_nll_diff"], "hard": r["hard_mismatches"], "ppl": abs(r["ppl_delta_pct"])}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--q", type=pathlib.Path, required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--phase", required=True)
    p.add_argument("--truth", type=pathlib.Path, required=True)
    p.add_argument("--json")
    a = p.parse_args()
    native = distance(a.q / f"native-{a.key}-{a.phase}.jsonl", a.truth)
    ref = distance(a.q / f"reference-{a.key}-{a.phase}.jsonl", a.truth)
    pairs = json.loads((a.q / f"variance-{a.key}-{a.phase}.json").read_text())["pairs"]
    self_pair = {"mean": max(x["mean_abs_nll_diff"] for x in pairs),
                 "hard": max(len(x["hard"]) for x in pairs),
                 "ppl": max(abs(x["ppl_delta_pct"]) for x in pairs)}
    verdict = {m: native[m] <= ref[m] + self_pair[m] for m in native}
    out = {"key": a.key, "phase": a.phase, "native": native, "reference": ref,
           "reference_self_pair": self_pair, "per_metric_pass": verdict, "pass": all(verdict.values())}
    print(json.dumps(out))
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(out, indent=1) + "\n")
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
