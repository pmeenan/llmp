#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The v2 gate's bounds from compare.py's all-pairs reports, mtmd's pairs only.

    bounds_v2.py --encoder FILE --logits FILE --out FILE

Each bound is twice mtmd's worst spread over every pair of its geometries
(the native run's pairs excluded), the rule of v1 and slice I3; the
governing reference is the median geometry (named in the file).
"""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--encoder", required=True)
p.add_argument("--logits", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
enc = {k: v for k, v in json.loads(Path(a.encoder).read_text())["pairs"].items() if "native" not in k}
log = {k: v for k, v in json.loads(Path(a.logits).read_text())["pairs"].items() if "native" not in k}
rel = max(x["rel_rms"] for v in enc.values() for x in v)
cos = min(x["min_row_cosine"] for v in enc.values() for x in v)
mab = max(x["max_abs"] for v in enc.values() for x in v)
w = lambda f: max(f(v) for v in log.values())
out = {
    "format": "llmp-p3a-bounds/2",
    "rule": "Twice mtmd's worst spread over every pair of its geometries (encoder: flash attention auto/on, off, CPU; scores: text flash attention on/off, decodes of 512/16/7, encoder flash attention auto or off), from compare.py's reports before the v2 native run; governed against the median geometry: encoder flash attention off (all_off) for the rows, text on with decodes of 16 and encoder off (on16_eoff) for the scores.",
    "encoder": {"reference": "all_off", "max_rel_rms": 2 * rel, "min_row_cosine": 1 - 2 * (1 - cos), "max_abs": 2 * mab},
    "logits": {"reference": "on16_eoff", "near_tie": 0.05,
               "mean_abs_nll_diff": 2 * w(lambda v: v["abs_nll_diff"]["mean"]),
               "p99_abs_nll_diff": 2 * w(lambda v: v["abs_nll_diff"]["p99"]),
               "mean_topk_diff": 2 * w(lambda v: v["topk_max_abs_logprob_diff"]["mean"]),
               "p99_topk_diff": 2 * w(lambda v: v["topk_max_abs_logprob_diff"]["p99"]),
               "max_hard_mismatches": 2 * w(lambda v: v["hard_mismatches"])},
}
Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
print(json.dumps(out, indent=1, sort_keys=True))
