# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Q35-C9 gate.sh's table: per arm, 8K prefill tok/s (each round the median of repeats 2-3) and C1/C2/C4
decode tok/s, median (range) over rounds; the new arm's ratios to the reference and to main."""
import json, pathlib, statistics, sys

out = pathlib.Path(sys.argv[1])
arms = {}
for f in sorted(out.glob("*-*-[0-9]*.json")):
    arm, mode, _ = f.stem.split("-")
    res = json.loads(f.read_text())["result"]
    a = arms.setdefault(arm, {})
    if mode == "speed":
        rows = [r for r in (res if isinstance(res, list) else res.get("rows", res.get("speed", [])))
                if r.get("depth") == 8192]
        warm = [r["prefill_tok_s"] for r in rows if r.get("repeat", 0) >= 1] or [r["prefill_tok_s"] for r in rows]
        a.setdefault("prefill", []).append(statistics.median(warm))
    else:
        for c in res["cells"]:
            a.setdefault(f"c{c['cell']}", []).append(c["decode_tok_s"])
row = {}
for arm, cells in arms.items():
    for cell, v in cells.items():
        row[f"{arm}_{cell}"] = {"median": round(statistics.median(v), 2), "min": round(min(v), 2),
                                "max": round(max(v), 2), "n": len(v)}
for cell in ("prefill", "c1", "c2", "c4"):
    for base in ("ref", "main"):
        if f"new_{cell}" in row and f"{base}_{cell}" in row:
            row[f"{cell}_new_over_{base}"] = round(row[f"new_{cell}"]["median"] / row[f"{base}_{cell}"]["median"], 3)
print(json.dumps(row, indent=1))
(out / "summary.json").write_text(json.dumps(row, indent=1))
