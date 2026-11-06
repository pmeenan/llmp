#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice P3a-3's score bounds for a Gemma 4 tower's answer rows alone.

    bounds_gemma4_answer.py --tower NAME --logits FILE --first P --rows N --out FILE

Written before the answer-row gate's rerun, from mtmd's runs alone, after
round 2's review found the whole-prompt bounds near vacuous on the answer
rows (AJoinedImagePromptScoresWithinTheBounds scores the teacher-forced
answer's rows, the positions after the last image, not the whole prompt).
The rule is P3a's v2 rule applied to that subset: twice mtmd's worst spread
over every ordered pair of its eight scoring geometries (text flash
attention on/off, decodes of 512/16, encoder flash attention auto/off),
each statistic over the answer rows only (``compare.py logits --after``),
governed against ``on16_eoff``. ``--first``/``--rows`` state the subset the
gate scores; a report over other rows is refused. The native subset numbers
of round 2 (p3a3b-gpu1) were known when this was written; the rule has no
free parameter.
"""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--tower", required=True)
p.add_argument("--logits", required=True)
p.add_argument("--first", type=int, required=True)
p.add_argument("--rows", type=int, required=True)
p.add_argument("--out", required=True)
a = p.parse_args()

report = json.loads(Path(a.logits).read_text())
if report.get("after") != a.first - 1:
    raise SystemExit(f"the report is over the rows after {report.get('after')}, not {a.first - 1}")
pairs = report["pairs"]
if len(pairs) != 56 or any(v["rows"] != a.rows for v in pairs.values()):
    raise SystemExit("the report is not 8 geometries' 56 ordered pairs over the answer's rows")
w = lambda f: max(f(v) for v in pairs.values())
out = {
    "format": "llmp-p3a3-answer-bounds/1",
    "tower": a.tower,
    "rule": __doc__.split("\n\n", 2)[2].strip(),
    "rows": {"first": a.first, "count": a.rows},
    "logits": {"reference": "on16_eoff", "near_tie": 0.05,
               "mean_abs_nll_diff": 2 * w(lambda v: v["abs_nll_diff"]["mean"]),
               "p99_abs_nll_diff": 2 * w(lambda v: v["abs_nll_diff"]["p99"]),
               "mean_topk_diff": 2 * w(lambda v: v["topk_max_abs_logprob_diff"]["mean"]),
               "p99_topk_diff": 2 * w(lambda v: v["topk_max_abs_logprob_diff"]["p99"]),
               "max_hard_mismatches": 2 * w(lambda v: v["hard_mismatches"]),
               "worst_pair_hard_mismatches": w(lambda v: v["hard_mismatches"])},
}
Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
print(json.dumps(out, indent=1, sort_keys=True))
