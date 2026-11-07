#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice P4b's second pre-registered bounds (review S1/S2), from references alone.

    bounds_p4b2.py --card-f32 DIR --card-bf16 DIR --follow-f32 DIR --follow-bf16 DIR
                   --mtmd DIR --transcripts JSON --out FILE

Written before any native run of the gates they bound, from transformers'
whole-model runs (tools/reference/audio_gemma4_golden.py hf-transcribe) with
the model card's ASR prompt before the clip (what /v1/audio/transcriptions
asks: the clip_audio mapping's `transcribe`), and from llama.cpp mtmd's
transcript of the 41.5 s clip. The truth is transformers in F32, or the
clip's ground truth.

- card.scores, card.wer: as bounds-p4b.json's rules, on the card prompt's
  runs (the ten inputs). The route's transcript (its cohort path) and the
  teacher-forced ground truth.
- follow.scores, follow.wer: the same rules on library asked after an
  earlier turn (lights, its ground truth the answer): a continued
  conversation.
- regenerate: a transcription re-sent unchanged (its turn checkpoint
  restored, its tail prefilled, alone and joined with a text peer) and a
  ground truth teacher-forced from a restored turn: each within its
  input's card bounds.
- batched: two clips in one cohort, and a clip beside a text prompt: each
  clip's transcript within its card WER bound.
- long: the 41.5 s clip (garden, 0.5 s of silence, forecast; two 30 s
  windows), its transcript's WER against the two clips' ground truths
  joined. Transformers truncates at 30 s, so the reference is llama.cpp's
  mtmd (the same Q8_0 decoder, one wrap around both windows): the bound is
  mtmd's WER plus transformers' card spread on the two halves (their
  max_wer, weighted by their words). Each of the two wraps (each window in
  its own, or one around the clip) is run; the one with the lower WER is
  the model's (a tie: mtmd's, one wrap), and it must be within the bound.
"""
import argparse
import json
import re
from pathlib import Path

CARD_FILES = ["lights.wav", "library.wav", "forecast.wav", "garden.wav",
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


def spread(f32: Path, bf16: Path, files, truths):
    s32 = json.loads((f32 / "settings.json").read_text())
    s16 = json.loads((bf16 / "settings.json").read_text())
    if s32["dtype"] != "float32" or s16["dtype"] != "bfloat16":
        raise SystemExit("the runs are not F32 and BF16")
    if not (s32.get("instruction_first") and s16.get("instruction_first")):
        raise SystemExit("the runs are not the card prompt's")
    if s32.get("history") != s16.get("history"):
        raise SystemExit("the runs' histories differ")
    scores, wers = {}, {}
    for i, name in enumerate(files):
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
    return {"history": s32.get("history"), "instruction": s32["instruction"],
            "scores": scores, "wer": wers}


def main() -> int:
    p = argparse.ArgumentParser()
    for name in ("card-f32", "card-bf16", "follow-f32", "follow-bf16", "mtmd", "transcripts",
                 "out"):
        p.add_argument(f"--{name}", required=True)
    a = p.parse_args()
    truths = {c["name"]: c["text"] for c in json.loads(Path(a.transcripts).read_text())["clips"]}
    card = spread(Path(a.card_f32), Path(a.card_bf16), CARD_FILES, truths)
    follow = spread(Path(a.follow_f32), Path(a.follow_bf16), ["library.wav"], truths)
    if follow["history"] != "lights.wav":
        raise SystemExit("the follow-up runs' earlier turn is not lights")
    mtmd = (Path(a.mtmd) / "transcript.txt").read_text().strip()
    long_truth = truths["garden"] + " " + truths["forecast"]
    n_garden, n_forecast = len(words(truths["garden"])), len(words(truths["forecast"]))
    halves = (card["wer"]["garden.wav"]["max_wer"] * n_garden +
              card["wer"]["forecast.wav"]["max_wer"] * n_forecast) / (n_garden + n_forecast)
    mtmd_wer = wer(mtmd, long_truth)
    out = {"format": "llmp-p4b2-bounds/1",
           "rule": "Written before" + __doc__.split("Written before", 1)[1].rstrip(),
           "card": card, "follow": follow,
           "regenerate": {"inputs": ["lights.wav", "library.wav"], "bounds": "card"},
           "batched": {"pairs": [["lights.wav", "library.wav"], ["library.wav", "text"]],
                       "bounds": "card.wer"},
           "long": {"clip": "garden.wav+forecast.wav", "truth": long_truth, "mtmd": mtmd,
                    "mtmd_pin": (Path(a.mtmd) / "pin.txt").read_text().strip(),
                    "mtmd_wer": mtmd_wer, "halves_spread": halves,
                    "max_wer": mtmd_wer + halves}}
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
