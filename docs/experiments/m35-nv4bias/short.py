#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Each dump's first 1,023 targets against the short truth. short.py TRUTH DUMP..."""
import json, sys, math
def load(p):
    return {(r["document"], r["position"]): r["nll"] for r in map(json.loads, open(p)) if "nll" in r}
t = load(sys.argv[1])
for f in sys.argv[2:]:
    a = load(f); ks = sorted(k for k in a if k in t)[:1023]
    d = [a[k] - t[k] for k in ks]; m = sum(d) / len(d)
    print(f, len(d), f"short-like PPL {100*(math.exp(m)-1):+.3f}% mean|d| {sum(map(abs,d))/len(d):.4f}")
