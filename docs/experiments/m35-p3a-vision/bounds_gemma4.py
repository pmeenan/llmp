#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice P3a-3's bounds for a Gemma 4 tower, from compare.py's all-pairs reports.

    bounds_gemma4.py --tower NAME --encoder FILE --logits FILE --experiment DIR
                     --hf-file FILE --hf-quick-experiment DIR --hf-quick-file FILE --out FILE

Written before any native run of the tower, from the references alone:

- ``encoder`` (the tower against mtmd's median geometry, encoder flash
  attention off): per image, twice mtmd's worst spread over every pair of
  its geometries that hold the image (flash attention auto, on, off; the
  CPU backend where it ran). Per image, not over all images, because mtmd's
  spread grows with the image (its two largest images' geometries part by
  relative RMS 0.11 to 0.14, the small ones' by 0.01 to 0.02): one bound
  from the worst image would not govern the small ones at all.
- ``hf`` (the served tower, the checkpoint's GELU-tanh MLP, against HF
  transformers' tower on the release's weights) and ``hf_quick`` (a
  diagnostic copy of the tower whose MLP runs GELU-quick, llama.cpp's
  gemma4v ffn_op, against transformers with quick_gelu): twice mtmd's
  spread between its two F32 encoder geometries (``cpu`` against ``off``),
  over the images the CPU run holds: the spread two F32 implementations of
  this tower show.
- ``logits``: P3a's v2 rule, twice mtmd's worst spread over every pair of
  its scoring geometries (text flash attention on/off, decodes of 512/16,
  encoder flash attention auto/off), governed against ``on16_eoff``.
"""
import argparse
import json
from pathlib import Path

NAMES = ["photo", "tall", "wide", "shapes", "small", "screen1", "large"]

p = argparse.ArgumentParser()
p.add_argument("--tower", required=True)
p.add_argument("--encoder", required=True)
p.add_argument("--logits", required=True)
p.add_argument("--experiment", required=True)
p.add_argument("--hf-file", required=True)
p.add_argument("--hf-quick-experiment", required=True)
p.add_argument("--hf-quick-file", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()


def mtmd_only(pairs: dict) -> dict:
    # mtmd's geometries of the served mmproj: not native, transformers or
    # another archived mmproj's (qat, google: other weights).
    skip = ("native", "hf", "qat", "google")
    return {k: v for k, v in pairs.items() if not any(s in k for s in skip)}


enc = mtmd_only(json.loads(Path(a.encoder).read_text())["pairs"])
log = mtmd_only(json.loads(Path(a.logits).read_text())["pairs"])
images = {}
for i, name in enumerate(NAMES):
    entries = [x for v in enc.values() for x in v if x["image"] == i]
    images[name] = {"max_rel_rms": 2 * max(x["rel_rms"] for x in entries),
                    "min_row_cosine": 1 - 2 * (1 - min(x["min_row_cosine"] for x in entries)),
                    "max_abs": 2 * max(x["max_abs"] for x in entries),
                    "pairs": len(entries)}
f32 = enc["cpu_vs_off"]
f32_rel = max(x["rel_rms"] for x in f32)
f32_cos = min(x["min_row_cosine"] for x in f32)
f32_bound = {"max_rel_rms": 2 * f32_rel, "min_row_cosine": 1 - 2 * (1 - f32_cos),
             "cpu_images": [NAMES[x["image"]] for x in f32]}
w = lambda f: max(f(v) for v in log.values())
out = {
    "format": "llmp-p3a3-bounds/1",
    "tower": a.tower,
    "rule": __doc__.split("Written before", 1)[1].strip(),
    "encoder": {"reference": "off", "images": images},
    "hf": dict(f32_bound, experiment=a.experiment, file=a.hf_file),
    "hf_quick": dict(f32_bound, experiment=a.hf_quick_experiment, file=a.hf_quick_file),
    "logits": {"reference": "on16_eoff", "near_tie": 0.05,
               "mean_abs_nll_diff": 2 * w(lambda v: v["abs_nll_diff"]["mean"]),
               "p99_abs_nll_diff": 2 * w(lambda v: v["abs_nll_diff"]["p99"]),
               "mean_topk_diff": 2 * w(lambda v: v["topk_max_abs_logprob_diff"]["mean"]),
               "p99_topk_diff": 2 * w(lambda v: v["topk_max_abs_logprob_diff"]["p99"]),
               "max_hard_mismatches": 2 * w(lambda v: v["hard_mismatches"])},
}
Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
print(json.dumps(out, indent=1, sort_keys=True))
