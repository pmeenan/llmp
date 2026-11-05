#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice J1's chat cells (chat.sh): medians and the gate.

    chat_gate.py spread LLAMA_BENCH.json
        llama.cpp's own batched-vs-solo spread: per request, the largest
        first-step |delta log p| (the prompt's last row) over its C2 and C4
        runs, and its greedy partings.
    chat_gate.py gate BOUNDS.json NATIVE_BENCH.json LLAMA_BENCH.json
        per cell the median of five aggregate decode rates of each engine
        and native against llama.cpp; per request native's first-step
        |delta log p| against its bound; F1's greedy rule in every run.
        Exit 1 on any failure.
"""
import json
import statistics
import sys
from pathlib import Path


def cells(bench):
    out = {}
    for row in json.loads(Path(bench).read_text())["result"]["cells"]:
        out.setdefault(row["cell"], []).append(row)
    return out


def first_deltas(rows):
    per = {}
    for row in rows:
        for g in row["greedy"]:
            d = g["first_delta"]
            key = str(g["request"])
            per[key] = max(per.get(key, 0.0), float("inf") if d is None else d)
    return per


def spread(args):
    by = cells(args[0])
    rows = [r for c in (2, 4) for r in by.get(c, [])]
    per = first_deltas(rows)
    greedy_ok = all(r["greedy_ok"] for r in rows)
    print(json.dumps({"per_request_first_delta": per, "greedy_ok": greedy_ok,
                      "runs": {c: len(v) for c, v in by.items()}}, indent=1))


def gate(args):
    bounds = json.loads(Path(args[0]).read_text())
    native, llama = cells(args[1]), cells(args[2])
    ok = True
    table = {}
    for c in sorted(native):
        n = statistics.median(r["decode_tok_s"] for r in native[c])
        l = statistics.median(r["decode_tok_s"] for r in llama[c])
        np_ = statistics.median(r["prefill_wall_s"] for r in native[c])
        lp = statistics.median(r["prefill_wall_s"] for r in llama[c])
        rel = n / l - 1
        passed = rel >= -bounds["max_slower"]
        ok &= passed
        table[c] = {"native_decode_tok_s": n, "llama_decode_tok_s": l, "native_vs_llama": rel,
                    "native_prefill_wall_s": np_, "llama_prefill_wall_s": lp,
                    "runs": len(native[c]), "pass": passed}
    rows = [r for c in (2, 4) for r in native.get(c, [])]
    per = first_deltas(rows)
    deltas = {}
    for k, d in per.items():
        bound = bounds["per_request_first_delta"][k]
        deltas[k] = {"native": d, "bound": bound, "pass": d <= bound}
        ok &= d <= bound
    greedy = all(r["greedy_ok"] for c in native for r in native[c])
    ok &= greedy
    print(json.dumps({"cells": table, "first_delta": deltas, "greedy_ok": greedy, "pass": ok},
                     indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1] == "spread":
        spread(sys.argv[2:])
        sys.exit(0)
    sys.exit(gate(sys.argv[2:]))
