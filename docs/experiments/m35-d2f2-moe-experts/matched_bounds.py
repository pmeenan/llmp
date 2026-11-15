#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""bounds-MODEL-matchedPHASE.json by prereg.json's "quality_matched" rule.

ExLlamaV3's geometries (one uncached forward; 512-, 64- and 8-token cached
forwards) compared with one another, every pair both ways: for each
statistic the bound is the largest pairwise distance, ExLlamaV3's own spread
along the geometry axis. Native at a chunk is then compared with ExLlamaV3 at
the matching geometry under these bounds (run.sh q-matched). Refuses to
overwrite.
"""
import argparse
import itertools
import json
import math
import pathlib
import sys

p = argparse.ArgumentParser()
p.add_argument("--logits", required=True, help="tools/reference")
p.add_argument("--out", required=True)
p.add_argument("dumps", nargs="+")
a = p.parse_args()
target = pathlib.Path(a.out)
if target.exists():
    raise SystemExit(f"{target} exists: bounds are never rewritten")
sys.path.insert(0, a.logits)
import logits  # noqa: E402

dumps = [(pathlib.Path(d).name, logits.Dump(d)) for d in a.dumps]
rows = []
for (an, ad), (bn, bd) in itertools.permutations(dumps, 2):
    rows.append((f"{an} vs {bn}", logits.compare(ad, bd, 0.5)))
targets = {r["targets"] for _, r in rows}
assert len(targets) == 1, targets
bounds = {
    "expected_targets": targets.pop(), "near_tie": 0.5,
    "max_hard_mismatches": max(r["hard_mismatches"] for _, r in rows),
    "max_abs_ppl_delta_pct": math.ceil(max(abs(r["ppl_delta_pct"]) for _, r in rows) * 1e4) / 1e4,
    "max_mean_abs_nll_diff": math.ceil(max(r["mean_abs_nll_diff"] for _, r in rows) * 1e3) / 1e3,
}
note = ("D2f-2 matched-geometry check (prereg.json \"quality_matched\"): ExLlamaV3 v1.6.6's "
        "geometries against one another, largest pairwise distance; mean|dNLL|/hard/PPL change: " +
        ", ".join(f"{n} {r['mean_abs_nll_diff']:.4f}/{r['hard_mismatches']}/{r['ppl_delta_pct']:+.3f}%"
                  for n, r in rows))
target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                             indent=1) + "\n")
pathlib.Path(f"{target}.license").write_text(
    "SPDX-FileCopyrightText: 2026 llmpalooza contributors\nSPDX-License-Identifier: Apache-2.0\n")
print(target.name, bounds)
print(note)
