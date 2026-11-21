#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""bounds-MODEL-truthspread.json by prereg.json's "quality_phase1_truth_spread" rule.

Per statistic: bound = max(E_max, P_max, T) + (E_max - E_min), where E are
ExLlamaV3's geometries against the sdpa truth, P the geometries against one
another (every ordered pair) and T the eager truth against the sdpa truth:
the truth's own measured variance on the first phase's prompt plus the
prereg's spread margin. Refuses to overwrite.
"""
import argparse
import itertools
import json
import math
import pathlib
import sys

p = argparse.ArgumentParser()
p.add_argument("--logits", required=True, help="tools/reference")
p.add_argument("--truth", required=True, help="truth-sdpa.jsonl")
p.add_argument("--eager", required=True, help="truth-eager.jsonl")
p.add_argument("--out", required=True)
p.add_argument("--label", default="first-phase", help="the phase named in the note")
p.add_argument("--truth-additive", action="store_true",
               help="prereg-large.json: the PPL and hard-row bounds are max(E_max, P_max) + T + spread, "
                    "the truth's own eager-vs-sdpa statistic added rather than a candidate for the max")
p.add_argument("dumps", nargs="+")
a = p.parse_args()
target = pathlib.Path(a.out)
if target.exists():
    raise SystemExit(f"{target} exists: bounds are never rewritten")
sys.path.insert(0, a.logits)
import logits  # noqa: E402

truth = logits.Dump(a.truth)
dumps = [(pathlib.Path(d).name, logits.Dump(d)) for d in a.dumps]
e = [(n, logits.compare(d, truth, 0.5)) for n, d in dumps]
pw = [(f"{an} vs {bn}", logits.compare(ad, bd, 0.5))
      for (an, ad), (bn, bd) in itertools.permutations(dumps, 2)]
t = logits.compare(logits.Dump(a.eager), truth, 0.5)
targets = {r["targets"] for _, r in e + pw} | {t["targets"]}
assert len(targets) == 1, targets


def stat(r, key):
    return abs(r[key]) if key == "ppl_delta_pct" else r[key]


def bound(key):
    ev = [stat(r, key) for _, r in e]
    top = max(max(ev), max(stat(r, key) for _, r in pw), stat(t, key))
    if a.truth_additive and key in ("hard_mismatches", "ppl_delta_pct"):
        top = max(max(ev), max(stat(r, key) for _, r in pw)) + stat(t, key)
    return top + (max(ev) - min(ev))


bounds = {
    "expected_targets": targets.pop(), "near_tie": 0.5,
    "max_hard_mismatches": int(math.ceil(bound("hard_mismatches"))),
    "max_abs_ppl_delta_pct": math.ceil(bound("ppl_delta_pct") * 1e4) / 1e4,
    "max_mean_abs_nll_diff": math.ceil(bound("mean_abs_nll_diff") * 1e3) / 1e3,
}


def fmt(n, r):
    return f"{n} {r['mean_abs_nll_diff']:.4f}/{r['hard_mismatches']}/{r['ppl_delta_pct']:+.3f}%"


rule = ("max(ExLlamaV3 vs truth, ExLlamaV3 pairwise, eager vs sdpa truth) + ExLlamaV3's spread "
        "against the truth" if not a.truth_additive else
        "mean |dNLL|: that rule; hard rows and PPL change: max(ExLlamaV3 vs truth, ExLlamaV3 pairwise) "
        "+ eager vs sdpa truth + ExLlamaV3's spread against the truth (prereg-large.json)")
note = (f"D2f-2 {a.label} truth-spread bounds (prereg.json \"quality_phase1_truth_spread\" rule): "
        + rule + "; mean|dNLL|/hard/PPL change: truth-eager vs truth-sdpa " +
        fmt("", t).strip() + "; " + ", ".join(fmt(n, r) for n, r in e) + "; pairwise max " +
        f"{max(r['mean_abs_nll_diff'] for _, r in pw):.4f}/"
        f"{max(r['hard_mismatches'] for _, r in pw)}/"
        f"{max(abs(r['ppl_delta_pct']) for _, r in pw):.3f}%")
target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                             indent=1) + "\n")
pathlib.Path(f"{target}.license").write_text(
    "SPDX-FileCopyrightText: 2026 llmpalooza contributors\nSPDX-License-Identifier: Apache-2.0\n")
print(target.name, bounds)
print(note)
