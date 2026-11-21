#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Speed table of G4-31: native (sp8k-MODEL, b1k-MODEL) against ExLlamaV3 (exl3-MODEL), medians [min-max].

    speed_summary.py DIR_OUT MODEL...
Native `speed` gives 8,192-token prefill and decode after it (3 repeats); `batch` gives C1/C2/C4 decode
after 1,024-token prompts (3 repeats, one cell row each, so the batch's own repeats are in the files
beside it; this reads the last). ExLlamaV3's exl3_speed.py files give the same cells (3 repeats each).
"""
import glob
import json
import os
import statistics
import sys

out = sys.argv[1]


def rng(v):
    return f"{statistics.median(v):.2f} [{min(v):.2f}-{max(v):.2f}]"


def exl3(m, depth, conc, key):
    p = os.path.join(out, f"exl3-{m}", f"speed-{depth}-c{conc}.json")
    if not os.path.exists(p):
        return None
    return [r[key] for r in json.load(open(p))["result"]]


for m in sys.argv[2:]:
    print(f"== {m}")
    p = os.path.join(out, f"sp8k-{m}", "bench.json")
    if os.path.exists(p):
        r = json.load(open(p))["result"]
        n_pre = [x["prefill_tok_s"] for x in r]
        n_dec = [x["decode_tok_s"] for x in r]
        e_pre, e_dec = exl3(m, 8192, 1, "prefill_tok_s"), exl3(m, 8192, 1, "decode_tok_s")
        print(f"8K prefill tok/s native {rng(n_pre)}  exl3 {rng(e_pre) if e_pre else '-'}  ratio {statistics.median(n_pre)/statistics.median(e_pre):.3f}" if e_pre else "8K prefill: no exl3")
        print(f"decode after 8K native {rng(n_dec)}  exl3 {rng(e_dec) if e_dec else '-'}  ratio {statistics.median(n_dec)/statistics.median(e_dec):.3f}" if e_dec else "")
    p = os.path.join(out, f"b1k-{m}", "bench.json")
    if os.path.exists(p):
        cells = json.load(open(p))["result"]["cells"]
        for c in cells:
            e = exl3(m, 1024, c["cell"], "decode_tok_s")
            print(f"C{c['cell']} decode after 1K: native {c['decode_tok_s']:.2f} (greedy_ok {c['greedy_ok']})  exl3 {rng(e) if e else '-'}"
                  + (f"  ratio {c['decode_tok_s']/statistics.median(e):.3f}" if e else ""))
