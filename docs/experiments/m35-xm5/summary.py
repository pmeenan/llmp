# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""gate.sh's table: per arm and cell, the median (range) over rounds of prefill tok/s at each
depth (each round the median of repeats 2-3), and C1/C2/C4 prefill wall and decode tok/s; the
new arm's ratio to main and whether the ranges are disjoint."""
import json, pathlib, statistics, sys

out = pathlib.Path(sys.argv[1])
arms = {}
for f in sorted(out.glob("*-*-[0-9]*.json")):
    arm, mode, _ = f.stem.split("-")
    res = json.loads(f.read_text())["result"]
    a = arms.setdefault(arm, {})
    if mode == "speed":
        rows = res if isinstance(res, list) else res.get("rows", res.get("speed", []))
        for depth in sorted({r["depth"] for r in rows}):
            warm = [r["prefill_tok_s"] for r in rows if r["depth"] == depth and r["repeat"] >= 1]
            a.setdefault(f"prefill{depth}_tok_s", []).append(statistics.median(warm))
    else:
        for c in res["cells"]:
            a.setdefault(f"c{c['cell']}_prefill_s", []).append(c["prefill_wall_s"])
            a.setdefault(f"c{c['cell']}_decode_tok_s", []).append(c["decode_tok_s"])
table = {}
for cell in arms.get("new", {}):
    n, m = arms["new"][cell], arms.get("main", {}).get(cell)
    if not m:
        continue
    higher = not cell.endswith("_s") or cell.endswith("tok_s")
    ratio = statistics.median(n) / statistics.median(m) if higher else statistics.median(m) / statistics.median(n)
    better = min(n) > max(m) if higher else max(n) < min(m)
    worse = max(n) < min(m) if higher else min(n) > max(m)
    table[cell] = {"new": [round(statistics.median(n), 3), round(min(n), 3), round(max(n), 3)],
                   "main": [round(statistics.median(m), 3), round(min(m), 3), round(max(m), 3)],
                   "new_speedup": round(ratio, 3),
                   "ranges": "new better, disjoint" if better else ("new worse, disjoint" if worse else "overlap")}
print(json.dumps(table, indent=1))
