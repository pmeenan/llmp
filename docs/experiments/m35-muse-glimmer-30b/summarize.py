#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Medians of bench.py runs, native against llama.cpp (README.md sections 3 and 4).

    summarize.py speed NATIVE.json... --ref REF.json...
    summarize.py batch NATIVE.json... --ref REF.json...

Each argument is a bench.json. Speed: per depth, the median over every repeat of every file of
prefill and decode tok/s. Batch: per cell, the median over files of the aggregate decode tok/s
(a file without the cell is skipped). Prints every value and the native/reference ratio.
"""
import argparse
import json
import pathlib
import statistics


def load(paths):
    return [json.loads(pathlib.Path(p).read_text())["result"] for p in paths]


def speed(native, ref):
    for depth in sorted({r["depth"] for run in native for r in run}):
        row = {}
        for name, runs in (("native", native), ("ref", ref)):
            rows = [r for run in runs for r in run if r["depth"] == depth]
            row[name] = (statistics.median(r["prefill_tok_s"] for r in rows),
                         statistics.median(r["decode_tok_s"] for r in rows),
                         [round(r["prefill_tok_s"], 1) for r in rows],
                         [round(r["decode_tok_s"], 2) for r in rows])
        for i, what in ((0, "prefill"), (1, "decode")):
            n, r = row["native"][i], row["ref"][i]
            print(f"{depth:>6} {what:<7} native {n:8.2f}  ref {r:8.2f}  {100 * (n / r - 1):+6.1f}%  "
                  f"native {row['native'][i + 2]}  ref {row['ref'][i + 2]}")


def batch(native, ref):
    for cell in sorted({c["cell"] for run in native for c in run["cells"]}):
        vals = {}
        for name, runs in (("native", native), ("ref", ref)):
            vals[name] = [c["decode_tok_s"] for run in runs for c in run["cells"] if c["cell"] == cell]
        n, r = statistics.median(vals["native"]), statistics.median(vals["ref"])
        print(f"C{cell:<3} native {n:7.2f}  ref {r:7.2f}  {100 * (n / r - 1):+6.1f}%  "
              f"native {[round(v, 1) for v in vals['native']]}  ref {[round(v, 1) for v in vals['ref']]}")


p = argparse.ArgumentParser()
p.add_argument("mode", choices=["speed", "batch"])
p.add_argument("native", nargs="+")
p.add_argument("--ref", nargs="+", required=True)
a = p.parse_args()
{"speed": speed, "batch": batch}[a.mode](load(a.native), load(a.ref))
