#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Speed cells from speed.sh outputs: DIR/KEY-ARM-{speed,batch}/bench.json.

    summarize.py DIR [--json OUT]

8K prefill tok/s: median over repeats after the first (the first warms
either engine's plans or extensions); C1/C2/C4: batch aggregate decode tok/s.
The ratio is native / reference, bound 0.909 (prereg.json "speed").
"""
import json, pathlib, statistics, sys

root = pathlib.Path(sys.argv[1])
cells = {}
for f in sorted(root.glob("*/bench.json")):
    name = f.parent.name
    key, arm, mode = name.rsplit("-", 2)
    d = json.loads(f.read_text())["result"]
    c = cells.setdefault(key, {}).setdefault(arm, {})
    if mode == "speed":
        rows = [r for r in d if r["repeat"] > 0] or d
        c["prefill8k"] = statistics.median(r["prefill_tok_s"] for r in rows)
    else:
        for r in d["cells"]:
            c[f"C{r['cell']}"] = r["decode_tok_s"]
out = {}
for key, arms in cells.items():
    n, r = arms.get("native", {}), arms.get("reference", {})
    out[key] = {m: {"native": round(n[m], 2), "reference": round(r[m], 2), "ratio": round(n[m] / r[m], 3),
                    "pass": n[m] / r[m] >= 0.909}
                for m in ("prefill8k", "C1", "C2", "C4") if m in n and m in r and r[m] > 0}
for key, ms in out.items():
    print(key, " ".join(f"{m} {v['native']}/{v['reference']}={v['ratio']}{'' if v['pass'] else '!'}" for m, v in ms.items()))
if len(sys.argv) > 3 and sys.argv[2] == "--json":
    pathlib.Path(sys.argv[3]).write_text(json.dumps(out, indent=1) + "\n")
