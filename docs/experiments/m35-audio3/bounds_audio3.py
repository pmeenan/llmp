#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice AUDIO-3's pre-registered image + audio score bounds, from transformers alone.

    bounds_audio3.py --runs DIR --out FILE

Rule, written before any native run from the arms of
tools/reference/mixed_gemma4_golden.py (transformers' Gemma4ForConditionalGeneration
on google/gemma-4-E4B-it, eager attention, one user turn holding one image
(fitted as llama.cpp mtmd fits it) and one audio clip, the instruction
after both; the F32 arm's greedy answer, at most 96 new tokens, teacher-forced
as the assistant's answer in every arm). The arms are F32 (the truth), F32
again (repeatability: the F32-vs-F32 distance) and BF16 (the whole model in
BF16). The AUDIO-G rule (docs/experiments/m35-p4-audio/README.md,
"Multi-sample precision spreads") applies, the pool being these samples:

- a sample's spread is the mean |dlog-prob| of the answer's tokens over the
  answer positions, BF16 against F32 (float64 log-softmax each);
- score bound (mean_abs_nll) on a sample: the larger of its own spread and
  the largest spread among the OTHER samples (leave-one-out: a sample never
  sets its own bound's pool). The pool is not independent draws (images and
  clips repeat across samples), so this is a conservative extreme, not a
  stated probability;
- top-1 agreement bound (min_agree): the smaller of the sample's own BF16
  count (positions where BF16's argmax equals F32's argmax) and
  floor(positions x the pool's lowest BF16 agreement fraction). The answer
  is F32's greedy text, so F32's argmax is the target at nearly every
  position; min_agree_target is the same rule counting argmax == the scored
  target token (what a native Score counts), for the positions where the
  re-tokenized answer's target is not F32's argmax.

Also recorded, as the truth's own variance (not a bound): the F32-vs-F32
repeat distance (0 when the stack is deterministic).
"""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path


def rows(run: Path, i: int):
    return [json.loads(x) for x in (run / f"scores.{i}.jsonl").read_text().splitlines()]


def distance(a, b) -> float:
    if [r["position"] for r in a] != [r["position"] for r in b] or \
            [r["target"] for r in a] != [r["target"] for r in b]:
        raise SystemExit("the runs score other positions")
    return sum(abs(x["target_logprob"] - y["target_logprob"]) for x, y in zip(a, b)) / len(a)


def settings(run: Path, dtype: str) -> dict:
    s = json.loads((run / "settings.json").read_text())
    if s["dtype"] != dtype or s["attn"] != "eager":
        raise SystemExit(f"{run}: not {dtype} with eager attention")
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = Path(a.runs)
    f32, f32b, bf = runs / "f32", runs / "f32b", runs / "bf16"
    s32, s32b, s16 = settings(f32, "float32"), settings(f32b, "float32"), settings(bf, "bfloat16")
    samples = s32["samples"]
    for other in (s32b, s16):
        if [x["id"] for x in other["samples"]] != [x["id"] for x in samples]:
            raise SystemExit("the arms ran other samples")
    pool = []
    for i, sample in enumerate(samples):
        for d in (f32b, bf):
            if (d / f"ids.{i}.i32").read_bytes() != (f32 / f"ids.{i}.i32").read_bytes():
                raise SystemExit(f"{sample['id']}: the arms scored other ids")
            if (d / f"pixels.{i}.u8").read_bytes() != (f32 / f"pixels.{i}.u8").read_bytes():
                raise SystemExit(f"{sample['id']}: the arms fed other pixels")
        ref, rep, low = rows(f32, i), rows(f32b, i), rows(bf, i)
        pool.append({
            "input": sample["id"], "order": sample["order"], "parts": sample["parts"],
            "image_tokens": sample["image_tokens"],
            "positions": len(ref), "spread": distance(low, ref),
            "f32_repeat": distance(rep, ref),
            "f32_agree_target": sum(1 for r in ref if r["top"][0][0] == r["target"]),
            "bf16_agree": sum(1 for x, y in zip(low, ref) if x["top"][0][0] == y["top"][0][0]),
            "bf16_agree_target": sum(1 for r in low if r["top"][0][0] == r["target"])})
    values = [p["spread"] for p in pool]
    mean = sum(values) / len(values)
    sd = math.sqrt(sum((x - mean) ** 2 for x in values) / (len(values) - 1))
    frac = min(Fraction(p["bf16_agree"], p["positions"]) for p in pool)
    frac_t = min(Fraction(p["bf16_agree_target"], p["positions"]) for p in pool)
    bounds = {}
    for k, p in enumerate(pool):
        p["loo_max"] = max(v for j, v in enumerate(values) if j != k)
        bounds[p["input"]] = {
            "mean_abs_nll": max(p["spread"], p["loo_max"]),
            "min_agree": min(p["bf16_agree"], math.floor(p["positions"] * frac)),
            "min_agree_target": min(p["bf16_agree_target"], math.floor(p["positions"] * frac_t)),
            "positions": p["positions"]}
    out = {"format": "llmp-audio3-bounds/1",
           "rule": "Rule," + __doc__.split("Rule,", 1)[1].rstrip(),
           "pool": {"n": len(pool), "samples": pool, "mean": mean, "sd": sd, "max": max(values),
                    "min_agree_fraction": float(frac), "min_agree_target_fraction": float(frac_t),
                    "f32_repeat_max": max(p["f32_repeat"] for p in pool)},
           "bounds": bounds}
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"pool": {k: v for k, v in out["pool"].items() if k != "samples"},
                      "spreads": {p["input"]: p["spread"] for p in pool}, "bounds": bounds},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
