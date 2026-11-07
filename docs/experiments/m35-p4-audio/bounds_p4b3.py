#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice P4b's resampled-score re-gate, pre-registered in two stages.

    bounds_p4b3.py spread --hq-short DIR --hq-card DIR --runs DIR --out FILE
    bounds_p4b3.py measure --spread FILE --runs DIR --out FILE

Why: four teacher-forced score cases of resampled library input failed
bounds-p4b.json and bounds-p4b2.json. Their bound was transformers'
BF16-vs-F32 spread on soxr HQ's 16 kHz, while the native side encodes its
own resampler's (llmp.resample.kaiser-sinc/1): the bound held no resampler
variance. The re-gate splits the two questions, on the six resampled
inputs (lights and library at 24, 44.1 and 48 kHz) and both prompts
(`short`, P4b's first; `card`, the model card's ASR prompt):

- (b) resampler quality. Written first (`spread`), from transformers in F32
  alone: on each input, the distance between two 16 kHz versions is the
  mean |Δ log-prob| of the ground-truth answer's tokens, teacher-forced.
  The spread is the largest distance between any two reference resamplers
  (soxr HQ, soxr VHQ, scipy resample_poly). Our resampler passes on an
  input when its distance to soxr HQ is within that spread.
- (a) the model path. Its truth is transformers fed our resampler's own
  16 kHz, and its bound transformers' BF16-vs-F32 spread on that same input:
  the native mean |Δnll| against that F32 truth at most the spread, and
  top-1 agreement at least BF16's. `measure` derives these bounds by this
  rule from transformers' F32 and BF16 runs on our resampler's output, and
  computes (b)'s distances, before any native run of (a).

A (b) failure belongs to the resampler, never to the bound.
"""
import argparse
import itertools
import json
from pathlib import Path

INPUTS = ["lights.24k.wav", "lights.44k.wav", "lights.48k.wav",
          "library.24k.wav", "library.44k.wav", "library.48k.wav"]
HQ_OFFSET = 4  # the six resampled inputs' first index in the hf-transcribe runs
PROMPTS = ("short", "card")
REFERENCES = ("soxr_hq", "soxr_vhq", "poly")


def rows(run: Path, i: int):
    return [json.loads(line) for line in (run / f"scores.{i}.jsonl").read_text().splitlines()]


def ids(run: Path, i: int) -> bytes:
    return (run / f"ids.{i}.i32").read_bytes()


def distance(a, b) -> float:
    if [r["position"] for r in a] != [r["position"] for r in b] or \
            [r["target"] for r in a] != [r["target"] for r in b]:
        raise SystemExit("the runs score other positions")
    return sum(abs(x["target_logprob"] - y["target_logprob"]) for x, y in zip(a, b)) / len(a)


def settings(run: Path, dtype: str, prompt: str):
    s = json.loads((run / "settings.json").read_text())
    if s["dtype"] != dtype or s.get("instruction_first", False) != (prompt == "card"):
        raise SystemExit(f"{run}: not {dtype} with the {prompt} prompt")
    return s


def spread(a) -> int:
    runs = Path(a.runs)
    out = {"format": "llmp-p4b3-bounds/1", "stage": "spread",
           "rule": "Why:" + __doc__.split("Why:", 1)[1].rstrip(), "prompts": {}}
    for prompt in PROMPTS:
        hq = Path(a.hq_short if prompt == "short" else a.hq_card)
        settings(hq, "float32", prompt)
        refs = {"soxr_hq": (hq, HQ_OFFSET)}
        for kind in REFERENCES[1:]:
            run = runs / f"hfs-{prompt}-{kind}"
            settings(run, "float32", prompt)
            refs[kind] = (run, 0)
        per = {}
        for j, name in enumerate(INPUTS):
            scored = {k: rows(r, o + j) for k, (r, o) in refs.items()}
            if len({ids(r, o + j) for r, o in refs.values()}) != 1:
                raise SystemExit(f"{prompt} {name}: other token IDs")
            pairs = {f"{x}-{y}": distance(scored[x], scored[y])
                     for x, y in itertools.combinations(REFERENCES, 2)}
            per[name] = {"positions": len(scored["soxr_hq"]), "pairs": pairs,
                         "spread": max(pairs.values())}
        out["prompts"][prompt] = per
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


def measure(a) -> int:
    pre = json.loads(Path(a.spread).read_text())
    runs = Path(a.runs)
    out = {"format": "llmp-p4b3-measured/1", "spread_file": Path(a.spread).name,
           "rule": pre["rule"], "a": {}, "b": {}}
    for prompt in PROMPTS:
        f32, bf16 = runs / f"hfl-{prompt}-f32", runs / f"hfl-{prompt}-bf16"
        settings(f32, "float32", prompt)
        settings(bf16, "bfloat16", prompt)
        hq = Path(a.hq_short if prompt == "short" else a.hq_card)
        a_bounds, b_result = {}, {}
        for j, name in enumerate(INPUTS):
            if ids(f32, j) != ids(bf16, j) or ids(f32, j) != ids(hq, HQ_OFFSET + j):
                raise SystemExit(f"{prompt} {name}: other token IDs")
            r32, r16 = rows(f32, j), rows(bf16, j)
            a_bounds[name] = {
                "positions": len(r32),
                "mean_abs_nll": distance(r32, r16),
                "min_agree": sum(1 for y in r16 if y["top"][0][0] == y["target"]),
                "f32_agree": sum(1 for x in r32 if x["top"][0][0] == x["target"])}
            ours = distance(rows(hq, HQ_OFFSET + j), r32)
            limit = pre["prompts"][prompt][name]["spread"]
            b_result[name] = {"to_soxr_hq": ours, "spread": limit, "pass": ours <= limit}
        out["a"][prompt] = a_bounds
        out["b"][prompt] = b_result
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="stage", required=True)
    for name in ("spread", "measure"):
        s = sub.add_parser(name)
        s.add_argument("--hq-short", required=True)
        s.add_argument("--hq-card", required=True)
        s.add_argument("--runs", required=True)
        s.add_argument("--out", required=True)
        if name == "measure":
            s.add_argument("--spread", required=True)
    a = p.parse_args()
    return spread(a) if a.stage == "spread" else measure(a)


if __name__ == "__main__":
    raise SystemExit(main())
