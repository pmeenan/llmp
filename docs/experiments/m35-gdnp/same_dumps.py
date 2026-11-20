#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""GDNP2's quality check (prereg-3.json "quality"): whether two llmp-logits/1
dumps of the same prompts (gate.sh native) hold the same rows after their
headers (which name the runtime). Prints one JSON line: rows, differing rows,
the first differing row and the largest top-k logprob difference."""
import json
import sys


def rows(path):
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    return json.loads(lines[0]), [json.loads(x) for x in lines[1:]]


def numbers(x, out):
    if isinstance(x, dict):
        for k in sorted(x):
            numbers(x[k], out)
    elif isinstance(x, list):
        for v in x:
            numbers(v, out)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        out.append(float(x))
    return out


def main():
    (ha, a), (hb, b) = rows(sys.argv[1]), rows(sys.argv[2])
    if ha["prompts_sha256"] != hb["prompts_sha256"] or len(a) != len(b):
        print(json.dumps({"error": "different prompts or row counts"}))
        return 1
    differing, first, worst = 0, None, 0.0
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            differing += 1
            first = i if first is None else first
            nx, ny = numbers(x, []), numbers(y, [])
            if len(nx) == len(ny):
                worst = max([worst] + [abs(p - q) for p, q in zip(nx, ny)])
            else:
                worst = float("inf")
    print(json.dumps({"rows": len(a), "differing": differing, "first": first, "max_abs": worst}))
    return 0 if differing == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
