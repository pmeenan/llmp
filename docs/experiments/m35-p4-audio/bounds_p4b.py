#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice P4b's pre-registered bounds, from transformers' own runs alone.

    bounds_p4b.py --f32 DIR --bf16 DIR --transcripts JSON --out FILE

Written before any native P4b run, from transformers' whole-model runs
(tools/reference/audio_gemma4_golden.py hf-transcribe), one input each: the
four 16 kHz clips, and lights and library at 24, 44.1 and 48 kHz (their
16 kHz by the reference pipeline's soxr HQ; the native side resamples the
24/44.1/48 kHz file itself). The truth is transformers in F32.

- scores: each input's ground-truth transcript teacher-forced as the
  assistant's answer. The bound is transformers' own BF16-vs-F32 spread on
  that input, once: the mean |Δnll| over the answer's positions, and the
  top-1 agreement (the answer positions where BF16's argmax is the
  target). Native: mean |Δnll| against F32 at most the spread's, and at
  least BF16's top-1 agreement.
- wer: the greedy transcript's word error rate against the clip's ground
  truth (lower case, letters, digits and apostrophes). The bound: the worse
  of transformers' F32 and BF16 WERs, plus their two transcripts' own WER
  apart (transformers' own precision spread on the transcript).
"""
import argparse
import json
import math
import re
from pathlib import Path

FILES = ["lights.wav", "library.wav", "forecast.wav", "garden.wav",
         "lights.24k.wav", "lights.44k.wav", "lights.48k.wav",
         "library.24k.wav", "library.44k.wav", "library.48k.wav"]


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def wer(hyp, ref):
    h, r = words(hyp), words(ref)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        cur = [i] + [0] * len(h)
        for j in range(1, len(h) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
        prev = cur
    return prev[len(h)] / len(r)


def rows(run: Path, i: int):
    return [json.loads(line) for line in (run / f"scores.{i}.jsonl").read_text().splitlines()]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--f32", required=True)
    p.add_argument("--bf16", required=True)
    p.add_argument("--transcripts", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    f32, bf16 = Path(a.f32), Path(a.bf16)
    s32 = json.loads((f32 / "settings.json").read_text())
    s16 = json.loads((bf16 / "settings.json").read_text())
    if s32["dtype"] != "float32" or s16["dtype"] != "bfloat16":
        raise SystemExit("the runs are not F32 and BF16")
    truths = {c["name"]: c["text"] for c in json.loads(Path(a.transcripts).read_text())["clips"]}
    scores, wers = {}, {}
    for i, name in enumerate(FILES):
        c32, c16 = s32["clips"][i], s16["clips"][i]
        if c32["truth_name"] != name.split(".")[0] or c32.get("ids") != c16.get("ids"):
            raise SystemExit(f"input {i}: the runs differ")
        if (f32 / f"ids.{i}.i32").read_bytes() != (bf16 / f"ids.{i}.i32").read_bytes():
            raise SystemExit(f"input {i}: other token IDs")
        a32, a16 = rows(f32, i), rows(bf16, i)
        diffs = [abs(x["target_logprob"] - y["target_logprob"]) for x, y in zip(a32, a16)]
        agree = sum(1 for y in a16 if y["top"][0][0] == y["target"])
        scores[name] = {"positions": len(a32), "mean_abs_nll": sum(diffs) / len(diffs),
                        "min_agree": agree,
                        "f32_agree": sum(1 for x in a32 if x["top"][0][0] == x["target"])}
        truth = truths[c32["truth_name"]]
        w32, w16 = wer(c32["transcript"], truth), wer(c16["transcript"], truth)
        apart = wer(c16["transcript"], c32["transcript"])
        wers[name] = {"hf_f32": c32["transcript"], "hf_bf16": c16["transcript"],
                      "wer_f32": w32, "wer_bf16": w16, "apart": apart,
                      "max_wer": max(w32, w16) + apart}
    out = {"format": "llmp-p4b-bounds/1",
           "rule": "Written before" + __doc__.split("Written before", 1)[1].rstrip(),
           "scores": scores, "wer": wers}
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
