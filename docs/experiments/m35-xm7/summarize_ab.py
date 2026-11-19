#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""ab.sh's results by prereg-speed.json: per key and cell, each arm's median and range of
ms a decode step over its runs, B/A (the speedup), and the verdict (win: >= 1.05 with A's
range below B's; win-disjoint: a smaller gain with 3+ runs an arm and A's range below B's;
slower: A's median above B's maximum; else within).

    summarize_ab.py OUT [--json FILE]
"""
import argparse
import json
import pathlib
import re
import statistics

p = argparse.ArgumentParser()
p.add_argument("out", type=pathlib.Path)
p.add_argument("--json", type=pathlib.Path)
a = p.parse_args()
runs = {}
for f in sorted(a.out.glob("*.json")):
    m = re.fullmatch(r"(.+)\.([AB])\.(\d+)\.json", f.name)
    if not m:
        continue
    for cell in json.loads(f.read_text())["summary"]:
        runs.setdefault((m[1], cell["conc"]), {}).setdefault(m[2], []).append(cell["ms_per_step"])
rows = []
for (key, conc), arms in sorted(runs.items()):
    if set(arms) != {"A", "B"}:
        continue
    ma, mb = statistics.median(arms["A"]), statistics.median(arms["B"])
    speed = mb / ma
    disjoint = len(arms["A"]) >= 3 and len(arms["B"]) >= 3 and max(arms["A"]) < min(arms["B"])
    if speed >= 1.05 and max(arms["A"]) < min(arms["B"]):
        verdict = "win"
    elif speed > 1.0 and disjoint:
        verdict = "win-disjoint"  # a smaller gain, 3+ runs an arm, ranges apart (AGENTS.md 11)
    elif ma > max(arms["B"]):
        verdict = "slower"
    else:
        verdict = "within"
    rows.append({"key": key, "cell": conc, "a_ms": arms["A"], "b_ms": arms["B"], "a_median": ma,
                 "b_median": mb, "speedup": round(speed, 4), "verdict": verdict})
    print(f"{key} C{conc}: A {ma:.2f} [{min(arms['A']):.2f}-{max(arms['A']):.2f}] "
          f"B {mb:.2f} [{min(arms['B']):.2f}-{max(arms['B']):.2f}] x{speed:.3f} {verdict}")
if a.json:
    a.json.write_text(json.dumps({"format": "llmp-xm7-ab/1", "cells": rows}, indent=1) + "\n")
