#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""RingW's speed table from bench.py's outputs under OUT (prereg.json's pass rules).

    summarize.py OUT [--json SUMMARY.json] [--prefix c1] [--arm new]

Runs are PREFIX-MODEL-CHUNK-ARMk (ABBA: main1 new1 new2 main2; A4's a4 prefix adds s1024 1 and 2),
each bench.py speed at its depths; --arm names the candidate compared with main.
Per model, chunk and depth: prefill and decode tok/s medians and [min, max] of both arms'
pooled repeats, new/main, and the pass (>= 0.97 or overlapping ranges) for each; peak GiB.
"""
import argparse
import json
import pathlib
import re
import statistics
import sys


def stats(values):
    return {"median": round(statistics.median(values), 2), "min": round(min(values), 2),
            "max": round(max(values), 2), "n": len(values)}


def passes(new, main):
    x = round(new["median"] / main["median"], 3)
    return x, x >= 0.97 or new["max"] >= main["min"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--json", type=pathlib.Path)
    p.add_argument("--prefix", default="c1")
    p.add_argument("--arm", default="new")
    a = p.parse_args()
    runs = {}
    for d in a.out.iterdir():
        m = re.fullmatch(re.escape(a.prefix) + r"-(.+)-(\d+)-(main|new|s1024)(\d)", d.name)
        if m and (d / "bench.json").is_file():
            runs.setdefault((m.group(1), int(m.group(2))), {}).setdefault(m.group(3), []).append(
                json.loads((d / "bench.json").read_text()))
    summary, ok = {}, True
    for (model, chunk), arms in sorted(runs.items()):
        if not {"main", a.arm} <= set(arms):
            continue
        arms = {"main": arms["main"], "new": arms[a.arm]}
        cells = []
        for depth in sorted({r["depth"] for b in arms["main"] for r in b["result"]}):
            cell = {"depth": depth}
            for arm, bodies in arms.items():
                rows = [r for b in bodies for r in b["result"] if r["depth"] == depth]
                cell[arm] = {k: stats([r[k] for r in rows]) for k in ("prefill_tok_s", "decode_tok_s")}
            for k, name in (("prefill_tok_s", "prefill"), ("decode_tok_s", "decode")):
                cell[f"{name}_x"], cell[f"{name}_pass"] = passes(cell["new"][k], cell["main"][k])
                ok &= cell[f"{name}_pass"]
            cells.append(cell)
        peak = {arm: max(b["peak_gib"] for b in bodies) for arm, bodies in arms.items()}
        summary.setdefault(model, {})[str(chunk)] = {"cells": cells, "peak_gib": peak}
        print(f"{model} chunk {chunk}: peak GiB main {peak['main']} new {peak['new']}")
        for c in cells:
            print(f"  {c['depth']:>5}  prefill x{c['prefill_x']} {'ok' if c['prefill_pass'] else 'FAIL'} "
                  f"(main {c['main']['prefill_tok_s']['median']} new {c['new']['prefill_tok_s']['median']})"
                  f" | decode x{c['decode_x']} {'ok' if c['decode_pass'] else 'FAIL'} "
                  f"(main {c['main']['decode_tok_s']['median']} new {c['new']['decode_tok_s']['median']})")
    print("ALL PASS" if ok else "SOME CELL FAILS")
    if a.json:
        a.json.write_text(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
