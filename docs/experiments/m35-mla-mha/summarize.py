#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The MLA-MHA speed runs' table (README.md): for each run directory (speed.sh's OUT, whose
bench.json is F1's bench.py speed output) and depth, prefill and decode (decode_slope_tok_s)
tok/s as min-max (and the prefill median) over the repeats; runs whose names differ only by a
trailing -N pool.

    summarize.py DIR...
"""
import json
import pathlib
import re
import statistics
import sys
from collections import defaultdict

cells = defaultdict(lambda: {"prefill": [], "decode": []})
for d in sys.argv[1:]:
    path = pathlib.Path(d)
    bench = path / "bench.json"
    if not bench.exists():
        print(f"{path.name}: no bench.json", file=sys.stderr)
        continue
    name = re.sub(r"-r\d+$", "", path.name)
    for r in json.loads(bench.read_text())["result"]:
        c = cells[(name, r["depth"])]
        c["prefill"].append(r["prefill_tok_s"])
        if r.get("decode_slope_tok_s"):
            c["decode"].append(r["decode_slope_tok_s"])


def rng(v):
    return f"{min(v):,.1f}-{max(v):,.1f}" if v else "-"


print("| run | depth | prefill tok/s | median | decode tok/s | n |")
print("| --- | --- | --- | --- | --- | --- |")
for (name, depth), c in sorted(cells.items()):
    med = f"{statistics.median(c['prefill']):,.1f}" if c["prefill"] else "-"
    print(f"| {name} | {depth:,} | {rng(c['prefill'])} | {med} | {rng(c['decode'])} | "
          f"{len(c['prefill'])} |")
