#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""bounds-MODEL.json by prereg.json's "quality" rule, before any governing native run.

Each ExLlamaV3 geometry's dump is compared with the transformers BF16 truth;
for each statistic, bound = max over geometries + (max - min) over
geometries (the reference's own distance to the truth plus its spread), as
F16's prereg-q4km-quality.json. Refuses to overwrite.
"""
import argparse
import json
import math
import pathlib
import sys

p = argparse.ArgumentParser()
p.add_argument("--logits", required=True, help="tools/reference")
p.add_argument("--truth", required=True)
p.add_argument("--out", required=True)
p.add_argument("dumps", nargs="+")
a = p.parse_args()
target = pathlib.Path(a.out)
if target.exists():
    raise SystemExit(f"{target} exists: bounds are never rewritten")
sys.path.insert(0, a.logits)
import logits  # noqa: E402

truth = logits.Dump(a.truth)
rows = []
for d in a.dumps:
    r = logits.compare(logits.Dump(d), truth, 0.5)
    rows.append((pathlib.Path(d).name, r))
targets = {r["targets"] for _, r in rows}
assert len(targets) == 1, targets


def bound(values):
    return max(values) + (max(values) - min(values))


bounds = {
    "expected_targets": targets.pop(), "near_tie": 0.5,
    "max_hard_mismatches": int(math.ceil(bound([r["hard_mismatches"] for _, r in rows]))),
    "max_abs_ppl_delta_pct": math.ceil(bound([abs(r["ppl_delta_pct"]) for _, r in rows]) * 1e4) / 1e4,
    "max_mean_abs_nll_diff": math.ceil(bound([r["mean_abs_nll_diff"] for _, r in rows]) * 1e3) / 1e3,
}
note = ("D2f-2 quality gate (prereg.json \"quality\"): ExLlamaV3 v1.6.6's geometries against the "
        "transformers BF16 truth, max + spread; name mean|dNLL|/hard/PPL change: " +
        ", ".join(f"{n} {r['mean_abs_nll_diff']:.4f}/{r['hard_mismatches']}/{r['ppl_delta_pct']:+.3f}%"
                  for n, r in rows))
target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                             indent=1) + "\n")
pathlib.Path(f"{target}.license").write_text(
    "SPDX-FileCopyrightText: 2026 llmpalooza contributors\nSPDX-License-Identifier: Apache-2.0\n")
print(target.name, bounds)
print(note)
