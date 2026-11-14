#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice J3's speed medians (prereg-j3.json speed rule):

    summarize.py RUNS [--out FILE]

RUNS holds job.sh speed's output directories, named <model><cell>-<k> (26W-1,
31L-2, ...), each with main/ and j3/ arms (bench.py batch's bench.json). Per
model, geometry and cell: the median over runs of each arm's prefill_wall_s,
wall_s and decode_tok_s, their j3/main ratios, the prereg's verdict (time
ratios <= 1.10, decode >= 1/1.10) and the greedy partings (reported).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args()
    values: dict = {}
    peaks: dict = {}
    for run in sorted(args.runs.iterdir()):
        if not run.is_dir() or "-" not in run.name or run.name.startswith("st-"):
            continue
        group = run.name.split("-")[0]
        for arm in ("main", "j3"):
            bench = run / arm / "bench.json"
            if not bench.exists():
                continue
            data = json.loads(bench.read_text())
            peaks.setdefault((group, arm), []).append(data.get("peak_gib"))
            for row in data["result"]["cells"]:
                key = (group, row["cell"])
                cell = values.setdefault(key, {}).setdefault(arm, {
                    "prefill_wall_s": [], "wall_s": [], "decode_tok_s": [], "greedy_ok": []})
                for k in ("prefill_wall_s", "wall_s", "decode_tok_s", "greedy_ok"):
                    cell[k].append(row[k])
    out = []
    failed = False
    for (group, cell), arms in sorted(values.items()):
        if "main" not in arms or "j3" not in arms:
            continue
        m = {k: statistics.median(v) for k, v in arms["main"].items() if k != "greedy_ok"}
        j = {k: statistics.median(v) for k, v in arms["j3"].items() if k != "greedy_ok"}
        ratio = {k: j[k] / m[k] for k in m}
        ok = (ratio["prefill_wall_s"] <= 1.10 and ratio["wall_s"] <= 1.10
              and ratio["decode_tok_s"] >= 1 / 1.10)
        failed |= not ok
        row = {"group": group, "cell": cell, "runs": len(arms["j3"]["wall_s"]), "main": m,
               "j3": j, "ratio": ratio, "pass": ok,
               "greedy_ok": {"main": arms["main"]["greedy_ok"], "j3": arms["j3"]["greedy_ok"]}}
        out.append(row)
        print(f"{group} C{cell}: prefill {m['prefill_wall_s']:.3f}/{j['prefill_wall_s']:.3f} s "
              f"({ratio['prefill_wall_s']:.3f}), wall {ratio['wall_s']:.3f}, decode "
              f"{m['decode_tok_s']:.2f}/{j['decode_tok_s']:.2f} tok/s ({ratio['decode_tok_s']:.3f})"
              f" {'pass' if ok else 'FAIL'}")
    for (group, arm), v in sorted(peaks.items()):
        print(f"{group} {arm}: bench peak_gib {v}")
    if args.out:
        args.out.write_text(json.dumps(out, indent=1) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
