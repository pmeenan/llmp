#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""X3K2's gate summary (prereg.json): per arm and cell (C1, C2, C4, C1 at 8K) the median and
range of the rounds' decode tok/s; the candidate against main (prereg "speed") and against
ExLlamaV3.

    summarize.py OUT KEY
"""
import json, pathlib, statistics, sys

out, key = pathlib.Path(sys.argv[1]), sys.argv[2]
arms = {}
for arm in ("cand", "main", "ref"):
    for f in sorted(out.glob(f"{key}-{arm}-*.json")):
        for c, v in json.loads(f.read_text())["cells"].items():
            arms.setdefault(arm, {}).setdefault(c, []).append(float(v))
order = ("1", "2", "4", "8k")
row = lambda v: f"{statistics.median(v):.2f} ({min(v):.2f}-{max(v):.2f})"
for arm, cells in arms.items():
    print(key, arm, " / ".join(f"C{c} {row(cells[c])}" for c in order if c in cells))
med = statistics.median
if "cand" in arms and "main" in arms:
    for c in order:
        cand, main = arms["cand"][c], arms["main"][c]
        ratio = med(cand) / med(main)
        regress = med(cand) < min(main) - (max(main) - min(main))
        disjoint = min(cand) > max(main)
        print(key, f"C{c} cand/main {ratio:.3f}", "REGRESSION" if regress else "no regression",
              "(ranges disjoint)" if disjoint else "(ranges overlap)")
if "cand" in arms and "ref" in arms:
    for c in order:
        print(key, f"C{c} cand/ExLlamaV3 {med(arms['cand'][c]) / med(arms['ref'][c]):.3f}",
              f"main/ExLlamaV3 {med(arms['main'][c]) / med(arms['ref'][c]):.3f}" if "main" in arms else "")
