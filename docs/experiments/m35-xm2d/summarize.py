# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""XM2d speed.sh results: median, min, max prefill tok/s per (family, depth, arm), and the ratio.
   python3 summarize.py OUT"""
import json
import pathlib
import statistics
import sys

cells = {}
for f in sorted(pathlib.Path(sys.argv[1]).glob("*/bench.json")):
    family, _, arm = f.parent.name.split("-")
    result = json.loads(f.read_text())["result"]
    for row in result if isinstance(result, list) else result.get("rows", []):
        if "prefill_tok_s" in row:
            cells.setdefault((family, row["depth"]), {}).setdefault(arm, []).append(row["prefill_tok_s"])
for (family, depth), arms in sorted(cells.items()):
    text = []
    for arm in ("main", "xm2d"):
        v = arms.get(arm, [])
        text.append(f"{arm} {min(v):.0f}-{max(v):.0f} ({statistics.median(v):.0f}) n={len(v)}" if v else f"{arm} -")
    ratio = (statistics.median(arms["xm2d"]) / statistics.median(arms["main"])
             if arms.get("xm2d") and arms.get("main") else float("nan"))
    print(f"{family} {depth}: " + " | ".join(text) + f" | {ratio:.3f}")
