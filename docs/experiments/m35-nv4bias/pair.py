#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Paired per-target dNLL of two logits.py dumps: mean, PPL change, block-bootstrap SE. pair.py A B [BLOCK]"""
import json, sys, math, random
def load(p):
    d = {}
    for line in open(p):
        r = json.loads(line)
        if "nll" in r: d[(r["document"], r["position"])] = r["nll"]
    return d
a, b = load(sys.argv[1]), load(sys.argv[2])
keys = sorted(set(a) & set(b))
x = [a[k] - b[k] for k in keys]
n = len(x); m = sum(x) / n
sd = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1))
B = int(sys.argv[3]) if len(sys.argv) > 3 else 128
blocks = [x[i:i + B] for i in range(0, n, B)]
random.seed(1); bs = []
for _ in range(2000):
    s = [v for _ in blocks for v in random.choice(blocks)]
    bs.append(sum(s) / len(s))
bm = sum(bs) / len(bs); bse = math.sqrt(sum((v - bm) ** 2 for v in bs) / len(bs))
print(f"n {n} mean dNLL {m:+.4f} (PPL {100*(math.exp(m)-1):+.3f}%) naive SE {sd/math.sqrt(n):.4f} block{B} SE {bse:.4f} -> z {m/bse:.2f}; mean|d| {sum(map(abs,x))/n:.4f}")
