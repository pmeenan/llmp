# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""gate.sh's table: per arm and cell, the median (range) decode tok/s over rounds; C4 ratio."""
import json, pathlib, statistics, sys

out, key = pathlib.Path(sys.argv[1]), sys.argv[2]
arms = {}
for f in sorted(out.glob(f"{key}-*-[0-9]*.json")):
    arm = f.stem.split("-")[-2]
    for c in json.loads(f.read_text())["result"]["cells"]:
        arms.setdefault(arm, {}).setdefault(c["cell"], []).append(c["decode_tok_s"])
row = {"key": key}
for arm, cells in arms.items():
    for cell, v in sorted(cells.items()):
        row[f"{arm}_c{cell}"] = {"median": round(statistics.median(v), 2), "min": round(min(v), 2),
                                 "max": round(max(v), 2), "n": len(v)}
if "native" in arms and "ref" in arms and 4 in arms["native"] and 4 in arms["ref"]:
    row["c4_ratio"] = round(statistics.median(arms["native"][4]) / statistics.median(arms["ref"][4]), 3)
    row["c4_meets_0.909"] = row["c4_ratio"] >= 0.909
print(json.dumps(row))
(out / f"{key}-summary.json").write_text(json.dumps(row, indent=1))
