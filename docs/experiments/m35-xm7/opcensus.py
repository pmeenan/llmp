#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""XM7 operator census: the kernels that differ between arms (by name) plus activation
quantization, ms a decode step, per run and tag; writes DIR/KEY.opcensus.json.

    opcensus.py DIR KEY    (DIR/<run>/KEY.kernels.json from census.sh; runs named A*, B*)
"""
import json, sys, os, re
d, key = sys.argv[1], sys.argv[2]
runs = sorted(r for r in os.listdir(d) if os.path.exists(f"{d}/{r}/{key}.kernels.json"))
data = {r: json.load(open(f"{d}/{r}/{key}.kernels.json")) for r in runs}
tags = sorted(next(iter(data.values())).keys())
out = {}
for tag in tags:
    names = {r: {k["name"]: k["ms"] for k in data[r][tag]["kernels"]} for r in runs}
    a = set().union(*(names[r] for r in runs if r.startswith("A")))
    b = set().union(*(names[r] for r in runs if r.startswith("B")))
    changed = (a ^ b) | {n for n in a | b if re.search(r"(?i)quantize|q8_1", n)}
    per = {r: round(sum(v for n, v in names[r].items() if n in changed), 3) for r in runs}
    out[tag] = {"op_ms": per, "kernels": sorted(changed)}
    A = [per[r] for r in runs if r.startswith("A")]; B = [per[r] for r in runs if r.startswith("B")]
    print(tag, "A", A, "B", B, "B/A %.3f" % (sum(B) / len(B) / (sum(A) / len(A))), "disjoint", max(A) < min(B))
json.dump(out, open(f"{d}/{key}.opcensus.json", "w"), indent=1)
