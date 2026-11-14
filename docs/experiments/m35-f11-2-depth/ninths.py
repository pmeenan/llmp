#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""ninths.py TRUTH DUMP... : mean |dNLL| against TRUTH per ninth of positions (and slope)."""
import json, sys
def load(p):
    rows = {}
    with open(p) as f:
        next(f)
        for line in f:
            r = json.loads(line); rows[(r["document"], r["position"])] = r["nll"]
    return rows
truth = load(sys.argv[1]); keys = sorted(truth); n = len(keys); bins = int(__import__("os").environ.get("BINS", 9))
for p in sys.argv[2:]:
    d = load(p); assert set(d) == set(truth), p
    out = []
    for b in range(bins):
        ks = keys[b * n // bins:(b + 1) * n // bins]
        out.append(sum(abs(d[k] - truth[k]) for k in ks) / len(ks))
    tot = sum(abs(d[k] - truth[k]) for k in keys) / n
    print(f"{p.split('/')[-1]:40s} all {tot:.4f} | " + " ".join(f"{v:.4f}" for v in out))
