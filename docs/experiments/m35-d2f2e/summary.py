#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Prefill and decode tok/s per depth (median [min-max]) of bench.py speed runs.

    summary.py OUT_DIR PREFIX [--json FILE]

Reads OUT_DIR/PREFIX*/bench.json; a run's name is its directory. Runs whose names differ only
by a trailing -rN (repeat blocks) are pooled.
"""
import argparse
import json
import pathlib
import re
import statistics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("prefix")
    ap.add_argument("--json", type=pathlib.Path)
    args = ap.parse_args()
    cells: dict[str, dict[int, dict[str, list[float]]]] = {}
    for bench in sorted(args.out.glob(f"{args.prefix}*/bench.json")):
        name = re.sub(r"-r\d+$", "", bench.parent.name)
        data = json.loads(bench.read_text())
        for row in data["result"]:
            cell = cells.setdefault(name, {}).setdefault(row["depth"], {"prefill": [], "decode": []})
            cell["prefill"].append(row["prefill_tok_s"])
            cell["decode"].append(row["decode_tok_s"])
        cells[name].setdefault("peak_gib", []).append(data.get("peak_gib"))  # type: ignore[arg-type]
    out = {}
    for name, depths in cells.items():
        peaks = depths.pop("peak_gib")  # type: ignore[arg-type]
        out[name] = {"peak_gib": max(p for p in peaks if p is not None)}
        for depth, cell in sorted(depths.items()):
            p, d = cell["prefill"], cell["decode"]
            out[name][str(depth)] = {
                "prefill": [statistics.median(p), min(p), max(p), len(p)],
                "decode": [statistics.median(d), min(d), max(d), len(d)],
            }
            print(f"{name:32s} {depth:6d}  prefill {statistics.median(p):8.1f} [{min(p):.1f}-{max(p):.1f}]"
                  f"  decode {statistics.median(d):6.2f} [{min(d):.2f}-{max(d):.2f}]  n={len(p)}")
        print(f"{name:32s} peak {out[name]['peak_gib']:.2f} GiB")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
