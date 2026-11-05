#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Applies prereg_drafterless_v4.json: median of 5 run means of the uncached first-chunk time.

    analyze_v4.py DIR   # DIR holds v4-<model>-<arm>-<run>/bench.json
"""
import json
import pathlib
import statistics
import sys

root = pathlib.Path(sys.argv[1])
ok_all = True
for model in ("llama32", "qwen25"):
    med = {}
    for arm in ("plain", "h7"):
        for w in (2, 4):
            runs = []
            for r in range(1, 6):
                d = json.loads((root / f"v4-{model}-{arm}-{r}" / "bench.json").read_text())
                c = next(c for c in d["cells"] if c["width"] == w)
                f = [q["first"] for q in c["requests"] if q.get("first")]
                runs.append(sum(f) / len(f))
            med[(arm, w)] = statistics.median(runs)
            print(model, arm, f"C{w}", "runs", [round(x, 4) for x in runs], "median", round(med[(arm, w)], 4))
    for w in (2, 4):
        ratio = med[("h7", w)] / med[("plain", w)]
        ok = ratio <= 1.05
        ok_all &= ok
        print(f"{model} C{w}: median h7/plain = {ratio:.3f} => {'PASS' if ok else 'FAIL'}")
print("default 7 on the dense recipe:", ok_all)
