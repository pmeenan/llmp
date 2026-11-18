# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Summarises run.sh speed outputs (DIR/*/bench.json): prefill and decode tok/s, median [min-max],
and new/main per cell where both arms ran (directory names CELL-ARM or CELL-ARM-N)."""
import json, pathlib, re, statistics, sys

cells = {}
for f in sorted(pathlib.Path(sys.argv[1]).glob("*/bench.json")):
    m = re.match(r"(.+)-(new|main)(?:-\d+)?$", f.parent.name)
    if not m:
        continue
    r = json.loads(f.read_text())["result"]
    d = cells.setdefault(m.group(1), {}).setdefault(m.group(2), {"p": [], "d": []})
    d["p"] += [x["prefill_tok_s"] for x in r]
    d["d"] += [x["decode_tok_s"] for x in r if x.get("decode_tok_s")]
fmt = lambda v: f"{statistics.median(v):.1f} [{min(v):.1f}-{max(v):.1f}]" if v else "-"
for c, arms in cells.items():
    line = f"{c}: " + "; ".join(f"{a} prefill {fmt(v['p'])} decode {fmt(v['d'])}" for a, v in sorted(arms.items()))
    if "new" in arms and "main" in arms and arms["main"]["p"]:
        n, o = arms["new"]["p"], arms["main"]["p"]
        line += f"; new/main {statistics.median(n) / statistics.median(o):.2f} apart={min(n) > max(o) or max(n) < min(o)}"
    print(line)
