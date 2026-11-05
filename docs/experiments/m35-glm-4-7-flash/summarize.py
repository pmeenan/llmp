#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Medians of bench.py runs, native against llama.cpp (README.md sections 5 and 6).

    summarize.py speed NATIVE.json... --ref REF.json... [--key decode_slope_tok_s]
    summarize.py batch NATIVE.json... --ref REF.json...

Each argument is a bench.json (one job). Speed: per depth, per job the median of its repeats, then
the median over jobs (prereg.json: medians of five runs, engines alternated); every job's value is
printed, and with --all the median over every repeat. `--key` names the decode field
(decode_tok_s, the wall difference; decode_slope_tok_s, the slope between two generation lengths).
Batch: per cell, the median over files of the aggregate decode tok/s.
"""
import argparse
import json
import pathlib
import statistics


def load(paths):
    return [json.loads(pathlib.Path(p).read_text())["result"] for p in paths]


def speed(native, ref, key, every):
    for depth in sorted({r["depth"] for run in native for r in run}):
        out = {}
        for name, runs in (("native", native), ("ref", ref)):
            per_job = [[r for r in run if r["depth"] == depth] for run in runs]
            if every:
                rows = [r for job in per_job for r in job]
                pre = statistics.median(r["prefill_tok_s"] for r in rows)
                dec = statistics.median(r[key] for r in rows)
                vals = ([round(r["prefill_tok_s"], 1) for r in rows], [round(r[key], 2) for r in rows])
            else:
                pres = [statistics.median(r["prefill_tok_s"] for r in job) for job in per_job]
                decs = [statistics.median(r[key] for r in job) for job in per_job]
                pre, dec = statistics.median(pres), statistics.median(decs)
                vals = ([round(v, 1) for v in pres], [round(v, 2) for v in decs])
            out[name] = (pre, dec, vals)
        for i, what in ((0, "prefill"), (1, "decode")):
            n, r = out["native"][i], out["ref"][i]
            print(f"{depth:>6} {what:<7} native {n:8.2f}  ref {r:8.2f}  {100 * (n / r - 1):+6.1f}%  "
                  f"native {out['native'][2][i]}  ref {out['ref'][2][i]}")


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
p.add_argument("--key", default="decode_tok_s")
p.add_argument("--all", action="store_true")
a = p.parse_args()
if a.mode == "speed":
    speed(load(a.native), load(a.ref), a.key, a.all)
else:
    batch(load(a.native), load(a.ref))
