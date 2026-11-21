#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Implementation-spread bounds for the Clef GGUF decisions (slice DSF-3, RE-090).

Reads the `DSF3-CELL` lines `DecisionServingGpu` prints (one per set, arm,
composition and case: its answers in full and its largest option distance
dT from the same-weights F32 truth) from job logs, one log per comparison
arm, and writes the per-case bound the prereg (m35-dsf3-fresh/prereg.json)
registers:

    bound(c) = D(c) + S(c)

D(c) is the largest dT(c) over every cell of the comparison arms (the old
64 x 64 tile and GGML's own kernel; solo and every composition holding c);
S(c) the largest option difference between any two of those cells' answers
to c (the arms' own spread: how far equally accurate implementations of the
same operation move this decision, added to their distance from the truth,
in the spirit of G4's --truth-additive). The default arm is never an input.
Standard library only.

    clef_spread_bounds.py --set SET [--test CASE] --key KEY --arm NAME=LOG ... [--out FILE]
"""
import argparse
import json
import re
import sys
from pathlib import Path

LINE = re.compile(r"DSF3-CELL set=(\S+) arm=(\S+) cell=(\S+) case=(\d+) dT=(\S+) p=(\S*)")


def cells(path, wanted, test=""):
    """The DSF3-CELL lines of `wanted` (inside gtest case `test` where given: the old and the
    fresh image tests label their set alike)."""
    out = []
    inside = not test
    for line in Path(path).read_text(errors="replace").splitlines():
        if test and line.startswith("[ RUN      ]"):
            inside = line.split()[-1] == test
        if not inside:
            continue
        m = LINE.search(line)
        if m and m.group(1) == wanted:
            probs = [[float(x) for x in q.split(",") if x] for q in m.group(6).split(";") if q]
            out.append({"arm": m.group(2), "cell": m.group(3), "case": int(m.group(4)),
                        "dT": float(m.group(5)), "p": probs})
    return out


def distance(a, b):
    return max(abs(x - y) for qa, qb in zip(a, b) for x, y in zip(qa, qb))


def bounds(runs):
    per_case = {}
    for c in sorted({k["case"] for run in runs.values() for k in run}):
        mine = [dict(k, arm=arm) for arm, run in runs.items() for k in run if k["case"] == c]
        d = max(k["dT"] for k in mine)
        s = max((distance(a["p"], b["p"]) for i, a in enumerate(mine) for b in mine[i + 1:]),
                default=0.0)
        per_case[c] = {"D": d, "S": s, "bound": d + s,
                       "D_by_arm": {arm: max(k["dT"] for k in mine if k["arm"] == arm)
                                    for arm in runs}, "cells": len(mine)}
    return per_case


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", required=True, help="the DSF3-CELL set label to read")
    parser.add_argument("--key", required=True, help="the bounds file's key")
    parser.add_argument("--arm", action="append", required=True, metavar="NAME=LOG")
    parser.add_argument("--test", default="", help="only the lines of this gtest case, e.g. "
                        "DecisionServingGpu.ClefImagesQ4KmAgainstLlamaCpp")
    parser.add_argument("--basis", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    runs = {}
    for item in args.arm:
        name, _, log = item.partition("=")
        runs[name] = cells(log, args.set, args.test)
        if not runs[name]:
            sys.exit(f"no DSF3-CELL lines for set {args.set} in {log}")
    result = bounds(runs)
    entry = {"basis": args.basis,
             "probability_abs": max(v["bound"] for v in result.values()),
             "per_case_abs": {str(c): v["bound"] for c, v in result.items()},
             "components": {str(c): v for c, v in result.items()}}
    text = json.dumps({args.key: entry}, indent=1, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
