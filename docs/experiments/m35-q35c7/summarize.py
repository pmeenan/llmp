#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Q35-C7's gate summary (prereg.json): per arm and cell the median and range of the rounds'
decode tok/s, the candidate's C4 ratio to ExLlamaV3 against 0.909, and the candidate against
main's rounds.

    summarize.py OUT KEY
"""
import json, pathlib, statistics, sys

out, key = pathlib.Path(sys.argv[1]), sys.argv[2]
arms = {}
for arm in ("cand", "main", "ref"):
    for f in sorted(out.glob(f"{key}-{arm}-*.json")):
        d = json.loads(f.read_text())
        for c in d["result"]["cells"]:
            arms.setdefault(arm, {}).setdefault(int(c["cell"]), []).append(float(c["decode_tok_s"]))
row = lambda v: f"{statistics.median(v):.2f} ({min(v):.2f}-{max(v):.2f})"
for arm, cells in arms.items():
    print(key, arm, " / ".join(f"C{c} {row(v)}" for c, v in sorted(cells.items())))
if "cand" in arms and "ref" in arms:
    r = statistics.median(arms["cand"][4]) / statistics.median(arms["ref"][4])
    print(key, f"C4 ratio {r:.3f}", "meets 0.909" if r >= 0.909 else "below 0.909")
if "cand" in arms and "main" in arms:
    for c in sorted(arms["cand"]):
        m = arms["main"][c]
        regress = statistics.median(arms["cand"][c]) < min(m) - (max(m) - min(m))
        print(key, f"C{c} cand/main {statistics.median(arms['cand'][c]) / statistics.median(m):.3f}",
              "REGRESSION" if regress else "no regression")
