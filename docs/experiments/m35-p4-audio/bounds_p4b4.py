#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice AUDIO-G's multi-sample precision spreads, pre-registered from references alone.

    bounds_p4b4.py --runs DIR --out FILE

Why: the earlier audio score gates took each input's bound from one BF16 run
of transformers on that input alone. One sample is a poor estimate of a
spread: the accepted exception (card prompt, library at 44.1 kHz, bound
0.00253 against its siblings' 0.0107 and 0.0132) failed on exactly that.
This file estimates the spread from many samples instead:

- twelve more clips (inputs/spread/: twelve Kokoro voices, 4 to 13 s), each
  scored by transformers in F32 (eager attention; the truth) and in BF16, by
  two attention kernels (eager, sdpa) and the eager arms twice, on both
  prompts (`short`, P4b's first; `card`, the model card's);
- the pool: those twelve clips' spreads, the four 16 kHz clips' (bounds-p4b.json
  for `short`, bounds-p4b2.json for `card`) and the six resampled inputs'
  (bounds-p4b3-measured.json, `a`): 22 samples a prompt.

A sample's spread is the mean |Δ log-prob| of the ground-truth answer's tokens,
teacher-forced, between BF16 and F32 (the worst of the new clips' BF16 arms).
Rule, applied to any input of that prompt:

- mean |Δnll| at most the larger of the input's own spread and the largest
  of the OTHER 21 samples (leave-one-out: an input never sets its own
  bound's pool; review finding). The pool is not 22 independent draws (the
  resampled inputs share two base clips), so this is a conservative-by-
  construction extreme, not a stated probability;
- top-1 agreement (the ground-truth token is the argmax) at least the smaller
  of the input's own BF16 count and floor(positions x the pool's lowest BF16
  agreement fraction);
- WER, the new clips as a corpus (all errors over all reference words): at
  most the largest corpus error count of transformers' arms (F32 and BF16,
  both kernels) plus one word (the served Q8_0 decoder is not one of the
  arms; the arms were identical, so they carry no variance); each clip's
  own WER is printed.

Also recorded, as the truth's own variance and sanity checks (not bounds):
the repeated eager runs' distance (0 when the stack is deterministic), and
the distance between the eager and sdpa F32 runs.
"""
import argparse
import json
import math
import re
from pathlib import Path

CLIPS = [f"sp{i:02d}" for i in range(1, 13)]
PROMPTS = ("short", "card")
ARMS = {"f32e": ("float32", "eager"), "f32s": ("float32", "sdpa"),
        "bf16e": ("bfloat16", "eager"), "bf16s": ("bfloat16", "sdpa")}
HERE = Path(__file__).resolve().parent


def rows(run: Path, i: int):
    return [json.loads(x) for x in (run / f"scores.{i}.jsonl").read_text().splitlines()]


def distance(a, b) -> float:
    if [r["position"] for r in a] != [r["position"] for r in b] or \
            [r["target"] for r in a] != [r["target"] for r in b]:
        raise SystemExit("the runs score other positions")
    return sum(abs(x["target_logprob"] - y["target_logprob"]) for x, y in zip(a, b)) / len(a)


def agree(r) -> int:
    return sum(1 for y in r if y["top"][0][0] == y["target"])


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def errors(hyp, ref) -> int:
    h, r = words(hyp), words(ref)
    prev = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        cur = [i] + [0] * len(h)
        for j in range(1, len(h) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
        prev = cur
    return prev[len(h)]


def run_dir(runs: Path, prompt: str, arm: str, rep: int, dtype_attn) -> Path:
    d = runs / f"spg-{prompt}-{arm}-r{rep}"
    s = json.loads((d / "settings.json").read_text())
    if (s["dtype"], s.get("attn")) != dtype_attn or s["instruction_first"] != (prompt == "card"):
        raise SystemExit(f"{d}: not {dtype_attn} with the {prompt} prompt")
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = Path(a.runs)
    truth = {c["name"]: c["text"] for c in json.loads(
        (HERE / "inputs/spread/transcripts.json").read_text())["clips"]}
    old = {"short": json.loads((HERE / "bounds-p4b.json").read_text())["scores"],
           "card": json.loads((HERE / "bounds-p4b2.json").read_text())["card"]["scores"]}
    measured = json.loads((HERE / "bounds-p4b3-measured.json").read_text())["a"]
    out = {"format": "llmp-p4b4-bounds/1",
           "rule": "Why:" + __doc__.split("Why:", 1)[1].rstrip(), "prompts": {}}
    for prompt in PROMPTS:
        f32 = run_dir(runs, prompt, "f32e", 1, ARMS["f32e"])
        f32b = run_dir(runs, prompt, "f32e", 2, ARMS["f32e"])
        f32s = run_dir(runs, prompt, "f32s", 1, ARMS["f32s"])
        bf = [run_dir(runs, prompt, "bf16e", 1, ARMS["bf16e"]),
              run_dir(runs, prompt, "bf16e", 2, ARMS["bf16e"]),
              run_dir(runs, prompt, "bf16s", 1, ARMS["bf16s"])]
        clips, pool = {}, []
        for i, name in enumerate(CLIPS):
            ref = rows(f32, i)
            spreads = [distance(rows(d, i), ref) for d in bf]
            agrees = [agree(rows(d, i)) for d in bf]
            clips[name] = {
                "positions": len(ref), "f32_agree": agree(ref),
                "spreads": spreads, "spread": max(spreads),
                "bf16_agree": min(agrees),
                "f32_repeat": distance(rows(f32b, i), ref),
                "bf16_repeat": distance(rows(bf[1], i), rows(bf[0], i)),
                "f32_eager_vs_sdpa": distance(rows(f32s, i), ref)}
            pool.append({"input": name, "positions": len(ref), "spread": max(spreads),
                         "bf16_agree": min(agrees)})
        for file, v in old[prompt].items():
            if file in ("lights.wav", "library.wav", "forecast.wav", "garden.wav"):
                pool.append({"input": file, "positions": v["positions"],
                             "spread": v["mean_abs_nll"], "bf16_agree": v["min_agree"]})
        for file, v in measured[prompt].items():
            pool.append({"input": file, "positions": v["positions"],
                         "spread": v["mean_abs_nll"], "bf16_agree": v["min_agree"]})
        values = [p["spread"] for p in pool]
        mean = sum(values) / len(values)
        sd = math.sqrt(sum((x - mean) ** 2 for x in values) / (len(values) - 1))
        frac = min(p["bf16_agree"] / p["positions"] for p in pool)
        for k, p_ in enumerate(pool):
            p_["loo_max"] = max(v for j, v in enumerate(values) if j != k)
        bounds = {}
        for name, c in clips.items():
            loo = next(p_["loo_max"] for p_ in pool if p_["input"] == name)
            bounds[name] = {
                "mean_abs_nll": max(c["spread"], loo),
                "min_agree": min(c["bf16_agree"], math.floor(c["positions"] * frac))}
        # WER: the corpus of the twelve clips, per arm.
        wer = {}
        for label, dirs in (("f32e", [f32, f32b]), ("f32s", [f32s]),
                            ("bf16e", bf[:2]), ("bf16s", [bf[2]])):
            for k, d in enumerate(dirs):
                t = json.loads((d / "transcripts.json").read_text())
                e = sum(errors(t[f"{n}.wav"], truth[n]) for n in CLIPS)
                w = sum(len(words(truth[n])) for n in CLIPS)
                wer[f"{label}.r{k + 1}"] = {"errors": e, "words": w, "wer": e / w}
        t32 = json.loads((f32 / "transcripts.json").read_text())
        out["prompts"][prompt] = {
            "pool": {"n": len(pool), "samples": pool, "mean": mean, "sd": sd,
                     "max": max(values), "min_agree_fraction": frac},
            "clips": clips, "bounds": bounds,
            "wer": {"arms": wer, "max_corpus_wer": max(v["wer"] for v in wer.values()),
                    "bound_corpus_wer": (max(v["errors"] for v in wer.values()) + 1)
                    / next(iter(wer.values()))["words"],
                    "per_clip_f32": {n: errors(t32[f"{n}.wav"], truth[n]) for n in CLIPS},
                    "f32_transcripts": {n: t32[f"{n}.wav"] for n in CLIPS}}}
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({p: {"pool": {k: v for k, v in d["pool"].items() if k != "samples"},
                          "wer": d["wer"]["max_corpus_wer"]} for p, d in out["prompts"].items()},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
