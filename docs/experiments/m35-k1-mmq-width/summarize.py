#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice K1's A/B medians (README.md): pools arms.py's summary.json files of
one comparison (the two jobs whose arm order alternates) and prints, per
chunk, each arm's median wave wall over every timed wave, its prefill rate,
grouped / upstream, and the runtime binaries that ran.

    summarize.py SUMMARY.json [SUMMARY.json ...] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("summaries", type=pathlib.Path, nargs="+")
    parser.add_argument("--json", type=pathlib.Path)
    args = parser.parse_args()
    walls: dict[tuple[int, str], list[float]] = {}
    rows_per_wave = None
    binaries = set()
    for path in args.summaries:
        data = json.loads(path.read_text())
        binaries.add(data["runtime_sha256"])
        wave = data["length"] * data["cells"]
        if rows_per_wave not in (None, wave):
            raise SystemExit("the summaries measure different waves")
        rows_per_wave = wave
        for row in data["rows"]:
            if row["walls"]:
                walls.setdefault((row["chunk"], row["arm"]), []).extend(row["walls"])
    out = []
    for chunk in sorted({c for c, _ in walls}):
        cell = {"chunk": chunk}
        for arm in ("upstream", "grouped"):
            values = walls.get((chunk, arm), [])
            median = statistics.median(values) if values else None
            cell[arm] = {"waves": len(values), "median_s": median,
                         "tok_s": rows_per_wave / median if median else None}
        if cell["upstream"]["median_s"] and cell["grouped"]["median_s"]:
            cell["grouped_over_upstream"] = cell["grouped"]["median_s"] / cell["upstream"]["median_s"]
        out.append(cell)
        print(f"chunk {chunk}: upstream {cell['upstream']['median_s']:.3f} s "
              f"({cell['upstream']['tok_s']:.0f} tok/s, n={cell['upstream']['waves']}), "
              f"grouped {cell['grouped']['median_s']:.3f} s ({cell['grouped']['tok_s']:.0f} tok/s, "
              f"n={cell['grouped']['waves']}), time ratio {cell.get('grouped_over_upstream', 0):.3f}")
    print("runtimes:", ", ".join(sorted(b[:12] for b in binaries)))
    if args.json:
        args.json.write_text(json.dumps({"rows_per_wave": rows_per_wave,
                                         "runtime_sha256": sorted(binaries), "chunks": out},
                                        indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
