# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""GLM-MX's speed table (README.md): per run directory under DATA, prefill and decode-slope
tok/s at each depth (the median of its repeats), or a batch run's per-cell aggregate decode.

    table.py DATA NAME...
"""
import json
import pathlib
import statistics
import sys


def load(path):
    text = path.read_text()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, dict):
        data = data["result"]
    if isinstance(data, dict) and "cells" in data:
        data = [{k: v for k, v in c.items() if k != "greedy"} for c in data["cells"]]
    return data


def main():
    data = pathlib.Path(sys.argv[1])
    for name in sys.argv[2:]:
        rows = load(data / name / "bench.json")
        cells = []
        if rows and "depth" in rows[0]:
            for depth in sorted({r["depth"] for r in rows}):
                rs = [r for r in rows if r["depth"] == depth]
                pre = statistics.median(r["prefill_tok_s"] for r in rs)
                dec = statistics.median(r.get("decode_slope_tok_s", r["decode_tok_s"]) for r in rs)
                cells.append(f"{depth // 1024}K prefill {pre:8.1f} decode {dec:6.2f}")
        else:
            for r in rows:
                cells.append(json.dumps({k: v for k, v in r.items() if not isinstance(v, (list, dict))}))
        print(name, " | ".join(cells))


main()
