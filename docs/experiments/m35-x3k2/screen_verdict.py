#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""X3K2 screen verdict: for every screened product cell (llmp_exl3_decode_screen with
SCREEN_CHECK_ONLY=1 SCREEN_BATCHES=30; its "current" column is main's plan), the plan this
slice's rules choose (packed_tuning.cc DeviceDeclinesGemv and the 2-3 bpw tie) against main's, as
a CSV of medians (us) and their ratio.

    screen_verdict.py SCREEN.log...
"""
import sys, collections
d = collections.OrderedDict()
for f in sys.argv[1:]:
    for line in open(f):
        p = line.strip().split(",")
        if len(p) < 9 or p[2] not in ("gemv", "gemm"): continue
        key = (p[0], int(p[1])); lab = ("v" if p[2] == "gemv" else "s") + p[3]
        d.setdefault(key, {})[lab] = (float(p[6]), float(p[7]), float(p[8]), p[5] == "1", int(p[4]))
def new_tile(k, n, bits=2):
    cand = [s for s, tn, tk in ((1,128,16),(2,128,32),(3,256,32),(4,512,16)) if n % tn == 0 and k % tk == 0]
    def key(s):
        tn = {1:128,2:128,3:256,4:512}[s]; tk={1:16,2:32,3:32,4:16}[s]
        c = n // tn; w = c >= 16; area = tn*tk
        return (w, area if w else c, (-c if bits in (2, 3) and n // 512 >= 24 else c) if w else area)
    return max(cand, key=key)
rows = []
for (case, r), v in d.items():
    cb, bits, k, n, out = case.split(":"); bits, k, n = int(bits), int(k), int(n)
    old = [l for l, t in v.items() if t[3]][0]
    newl = None
    if old.startswith("v"):
        cfg = int(old[1]); blocks = v[old][4]
        declined = (cfg == 0 and blocks < n // 32) or (cfg == 1 and bits == 2 and k >= 5120)
        newl = "s%d" % new_tile(k, n, bits) if declined else old
    else:
        newl = "s%d" % new_tile(k, n, bits)
    if newl == old: continue
    o, nw = v[old], v[newl]
    disjoint = nw[2] < o[1]
    rows.append((case, r, old, newl, o[0] / nw[0], disjoint, nw[2] > o[1] and nw[0] > o[0]))
print("case,rows,main_plan,new_plan,main_us,new_us,main_over_new")
for x in rows:
    print(f"{x[0]},{x[1]},{x[2]},{x[3]},{d[(x[0], x[1])][x[2]][0]:.1f},{d[(x[0], x[1])][x[3]][0]:.1f},{x[4]:.3f}")
print(f"# {len(rows)} changed cells, main/new min {min(x[4] for x in rows):.3f}, max {max(x[4] for x in rows):.3f}")
