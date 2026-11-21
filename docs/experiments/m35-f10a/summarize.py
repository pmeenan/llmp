#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""speed_gate.sh's table: per cell the median (min-max) of native and reference over the rounds, and their ratio."""
import json, pathlib, statistics, sys

out, key = pathlib.Path(sys.argv[1]), sys.argv[2]
cells = {}  # (arm, cell) -> [values]


def add(arm, cell, v):
    cells.setdefault((arm, cell), []).append(v)


for d in sorted(out.glob(f"{key}-*-[0-9]*")):
    if not d.is_dir():
        continue
    arm = d.name.split("-")[-2]
    sp, ba = d / "bench-speed.json", d / "bench-batch.json"
    if sp.exists():
        rows = json.loads(sp.read_text())
        rows = rows.get("result", rows) if isinstance(rows, dict) else rows
        rows = [r for r in rows if r.get("depth") == 8192] if isinstance(rows, list) else rows
        for r in rows:
            add(arm, "prefill8k", r["prefill_tok_s"])
            add(arm, "decode8k", r["decode_tok_s"])
    if ba.exists():
        res = json.loads(ba.read_text())
        res = res.get("result", res)
        for c in res["cells"]:
            add(arm, f"c{c['cell']}", c["decode_tok_s"])
    for f in d.glob("exl3-d*-c*.json"):
        name = f.stem  # exl3-d8192-c1
        depth, conc = int(name.split("-")[1][1:]), int(name.split("-")[2][1:])
        for r in json.loads(f.read_text())["result"]:
            if depth == 8192:
                add(arm, "prefill8k", r["prefill_tok_s"])
                add(arm, "decode8k", r["decode_tok_s"])
            else:
                add(arm, f"c{conc}", r["decode_tok_s"])
row = {"key": key, "cells": {}}
for cell in ("prefill8k", "decode8k", "c1", "c2", "c4"):
    n, r = cells.get(("native", cell)), cells.get(("reference", cell))
    if not n or not r:
        continue
    entry = {"native": [round(statistics.median(n), 2), round(min(n), 2), round(max(n), 2), len(n)],
             "reference": [round(statistics.median(r), 2), round(min(r), 2), round(max(r), 2), len(r)],
             "ratio": round(statistics.median(n) / statistics.median(r), 3)}
    entry["meets_0.909"] = entry["ratio"] >= 0.909
    row["cells"][cell] = entry
print(json.dumps(row))
(out / f"{key}-summary.json").write_text(json.dumps(row, indent=1))
