#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Applies prereg_drafterless_v2.json's rule (3') to the exactness captures.

    analyze_exactness.py DIR   # DIR holds x-<model>-<arm>/tops.json (run.py capture --top 5)
"""
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
NEAR = 0.5


def load(model, arm):
    d = json.loads((root / f"x-{model}-{arm}" / "tops.json").read_text())
    return {p["id"]: p for p in d}


def compare(plain, other):
    equal, parted, bad = 0, [], []
    for k, p in plain.items():
        o = other.get(k)
        if o is None:
            bad.append((k, "missing"))
            continue
        a, b = p["tokens"], o["tokens"]
        n = min(len(a), len(b))
        pos = next((i for i in range(n) if a[i] != b[i]), None)
        if pos is None and len(a) == len(b):
            equal += 1
            continue
        if pos is None:
            pos = n  # one ended first
        if pos >= len(p["top"]):
            bad.append((k, f"length differs at {pos}"))
            continue
        top = sorted(p["top"][pos].items(), key=lambda kv: -kv[1])
        margin = top[0][1] - top[1][1] if len(top) > 1 else float("inf")
        other_tok = str(b[pos]) if pos < len(b) else None
        second = top[1][0] if len(top) > 1 else None
        ok = margin <= NEAR and other_tok == second
        parted.append((k, pos, round(margin, 4), ok))
        if not ok:
            bad.append((k, f"position {pos}, margin {margin:.3f}, other token is plain's "
                           f"{'2nd' if other_tok == second else 'not 2nd'}"))
    return equal, parted, bad


for model in ("gemma3", "llama32"):
    plain = load(model, "plain")
    print(f"== {model}: {len(plain)} prompts")
    for arm in ("plain_b", "h3", "h7"):
        equal, parted, bad = compare(plain, load(model, arm))
        print(f"{arm}: equal {equal}, parted {len(parted)} (near ties: "
              f"{sum(1 for x in parted if x[3])}), rule 3' violations {len(bad)}")
        for x in parted:
            print("   ", x)
        for x in bad:
            print("   VIOLATION", x)
