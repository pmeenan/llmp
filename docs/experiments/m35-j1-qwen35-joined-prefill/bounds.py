#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Writes slice J1's joined-vs-solo decision bounds (bounds-j1.json in each
P1 experiment directory) from the references' own spreads, before any
joined native run (README.md, "The gate").

Per request c, bound(c) = max(2 * spread(c), 1e-3), where spread(c) is:
- BF16 (upstream over transformers): the largest per-option |delta p| of
  the golden's BF16 batched and reversed-batch runs from BF16 alone
  (clef_decision_golden.json);
- GGUF (llama.cpp v0.6.0 /v1/systemone): the larger of its -np 4 vs -np 1
  spread (golden/batched-j1.json, this slice's run) and its flash-attention
  on vs off spread (clef_gguf_golden.json), the only geometry its decision
  arch lets vary: -np 4 runs each record alone (one encoder pass a record),
  so its batched spread is 0 and does not measure batching.
"""
import json
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
FLOOR = 1e-3


def worst(a, b):
    return max(max(abs(x - y) for x, y in zip(pa, pb)) for pa, pb in zip(a, b))


def bf16(directory, key):
    g = json.loads((EXP / directory / "golden" / "clef_decision_golden.json").read_text())
    spread = {}
    for c, case in enumerate(g["cases"]):
        alone = [q["probabilities_bf16"] for q in case["questions"]]
        spread[str(c)] = max(worst([q[m] for q in case["questions"]], alone)
                             for m in ("probabilities_bf16_batched", "probabilities_bf16_order"))
    return key, spread, {"basis": "transformers BF16 batched and reversed vs alone"}


def gguf(directory, key):
    g = json.loads((EXP / directory / "golden" / "clef_gguf_golden.json").read_text())
    np4 = json.loads((EXP / directory / "golden" / "batched-j1.json").read_text())["per_case"]
    fa = {str(c): worst(a["probabilities"], b["probabilities"])
          for c, (a, b) in enumerate(zip(g["fa_on"]["cases"], g["fa_off"]["cases"]))}
    spread = {c: max(fa[c], np4[c]) for c in fa}
    return key, spread, {"np4_vs_np1": np4, "fa_on_vs_off": fa}


def main():
    for directory, make, key in (
            ("m35-p1-clef-decision", bf16, "clef-flash-bf16"),
            ("m35-p1-clef-decision-clef", bf16, "clef-bf16"),
            ("m35-p1-clef-decision-gguf-q4-k-m", gguf, "clef-flash-gguf"),
            ("m35-p1-clef-decision-gguf-q8-0", gguf, "clef-flash-gguf"),
            ("m35-p1-clef-decision-clef-gguf-q4-k-m", gguf, "clef-gguf"),
            ("m35-p1-clef-decision-clef-gguf-q8-0", gguf, "clef-gguf")):
        key, spread, parts = make(directory, key)
        bounds = {c: round(max(2 * s, FLOOR), 6) for c, s in spread.items()}
        doc = {key: {"basis": "slice J1, written before any joined native run: per request "
                              "max(2 x the reference's own spread, 1e-3); " + __doc__.split(
                                  "spread(c) is:")[1].strip().replace("\n", " "),
                     "spread": spread, "parts": parts, "per_case_batched_abs": bounds}}
        (EXP / directory / "bounds-j1.json").write_text(json.dumps(doc, indent=1) + "\n")
        print(directory, bounds)


if __name__ == "__main__":
    main()
