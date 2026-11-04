#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Each engine's own variance against the governing depth comparison (README.md, section 2).

    variance.py --base REFERENCE.jsonl DUMP... [--positions 6216,6568] [--near-tie 0.5]

For every DUMP (an llmp-logits/1 file over the same prompts) against BASE:
mean |dNLL| over all targets and per 1,024-position bin (does the
difference grow with depth?), the greedy mismatches split by R0's two-way
near-tie rule (logits.py compare: a near tie when each side ranks the
other's argmax within NEAR_TIE of its own top 1; the other's argmax outside
a side's top K counts hard), and at each named position every dump's two
candidate tokens' log probabilities.
"""
from __future__ import annotations

import argparse
import json
import pathlib


def load(path):
    rows = {}
    with open(path) as f:
        header = json.loads(f.readline())
        for line in f:
            r = json.loads(line)
            rows[(r["document"], r["position"])] = r
    return header, rows


def lp_of(row, token):
    return next((lp for t, lp in row["top"] if t == token), None)


def compare(a, b, near):
    diffs, hard, ties, bins = [], [], 0, {}
    for key in sorted(a):
        x, y = a[key], b[key]
        d = abs(x["nll"] - y["nll"])
        diffs.append(d)
        bins.setdefault(key[1] // 1024, []).append(d)
        ax, ay = x["top"][0][0], y["top"][0][0]
        if ax != ay:
            gx = lp_of(x, ay)
            gy = lp_of(y, ax)
            gap_x = None if gx is None else x["top"][0][1] - gx
            gap_y = None if gy is None else y["top"][0][1] - gy
            if gap_x is not None and gap_y is not None and gap_x <= near and gap_y <= near:
                ties += 1
            else:
                hard.append({"position": key[1], "argmax": ax, "base_argmax": ay,
                             "gap_to_base_pick": gap_x, "base_gap_to_pick": gap_y})
    return {"targets": len(diffs), "mean_abs_nll_diff": sum(diffs) / len(diffs),
            "max_abs_nll_diff": max(diffs), "near_ties": ties, "hard": hard,
            "bins": {k * 1024: round(sum(v) / len(v), 5) for k, v in sorted(bins.items())}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("dumps", nargs="+")
    p.add_argument("--positions", default="6216,6568")
    p.add_argument("--near-tie", type=float, default=0.5)
    p.add_argument("--json")
    args = p.parse_args()
    _, base = load(args.base)
    out = {"base": args.base, "near_tie": args.near_tie, "pairs": {}, "positions": {}}
    dumps = {pathlib.Path(d).name: load(d)[1] for d in args.dumps}
    for name, rows in dumps.items():
        if set(rows) != set(base):
            raise SystemExit(f"{name}: other positions than the base")
        out["pairs"][name] = compare(rows, base, args.near_tie)
        c = out["pairs"][name]
        print(f"{name}: mean|dNLL| {c['mean_abs_nll_diff']:.5f} max {c['max_abs_nll_diff']:.3f} "
              f"near ties {c['near_ties']} hard {len(c['hard'])} "
              f"{[h['position'] for h in c['hard']]}")
        print("   by bin:", c["bins"])
    for pos in (int(x) for x in args.positions.split(",")):
        key = (0, pos)
        tokens = {base[key]["top"][0][0]} | {rows[key]["top"][0][0] for rows in dumps.values()}
        table = {}
        for name, rows in [(pathlib.Path(args.base).name, base), *dumps.items()]:
            table[name] = {str(t): lp_of(rows[key], t) for t in sorted(tokens)} | {
                "argmax": rows[key]["top"][0][0], "target_nll": rows[key]["nll"]}
        out["positions"][pos] = table
        print(f"position {pos}:")
        for name, t in table.items():
            print(f"   {name}: {t}")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
