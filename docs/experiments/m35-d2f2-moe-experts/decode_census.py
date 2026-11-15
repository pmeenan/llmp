#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-decode-step kernel census of the last request in an nsys trace.

    decode_census.py TRACE.nsys-rep [--steps 32] [--top 25]

Takes the last kernel burst (gap > 1 s), finds step boundaries as the STEPS largest gaps
between consecutive kernels, and over the last STEPS - 1 steps (decode) reports per step: wall
time, kernel busy time (union), kernel count, and the kernels by total time (count, ms).
"""
import argparse, collections, pathlib, sqlite3, subprocess

p = argparse.ArgumentParser()
p.add_argument("trace", type=pathlib.Path)
p.add_argument("--steps", type=int, default=32)
p.add_argument("--top", type=int, default=25)
a = p.parse_args()
db = a.trace.with_suffix(".sqlite")
if not db.exists():
    subprocess.run(["nsys", "export", "--type", "sqlite", "--output", str(db), str(a.trace)], check=True,
                   stdout=subprocess.DEVNULL)
c = sqlite3.connect(db)
try:
    names = dict(c.execute("select id, value from StringIds"))
    rows = c.execute("select start, end, demangledName, shortName from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    ks = sorted((s, e, names.get(d) or names.get(sh) or str(d)) for s, e, d, sh in rows)
except sqlite3.OperationalError:
    ks = sorted(c.execute("select start, end, coalesce(demangledName, shortName) from CUPTI_ACTIVITY_KIND_KERNEL"))
bursts, cur, end = [], [], 0
for k in ks:
    if cur and k[0] - end > 1e9:
        bursts.append(cur); cur = []
    cur.append(k); end = max(end, k[1])
bursts.append(cur)
b = bursts[-1]
gaps = sorted(((b[i][0] - max(x[1] for x in b[max(0, i - 64):i]), i) for i in range(1, len(b))), reverse=True)
cuts = sorted(i for _, i in gaps[:a.steps - 1])
steps = [b[s:e] for s, e in zip([0] + cuts, cuts + [len(b)])]
dec = steps[1:]
def busy(seg):
    t = 0; s0 = e0 = None
    for s, e, _ in sorted(seg):
        if e0 is None or s > e0:
            if e0 is not None: t += e0 - s0
            s0, e0 = s, e
        else: e0 = max(e0, e)
    return t + (e0 - s0 if e0 is not None else 0)
n = len(dec)
wall = (dec[-1][-1][1] - dec[0][0][0]) / n / 1e6
print(f"{len(ks)} kernels, {len(bursts)} bursts; last burst {len(b)} kernels in {len(steps)} steps")
print(f"decode steps {n}: wall/step {wall:.3f} ms (first kernel to last), busy/step "
      f"{sum(busy(s) for s in dec) / n / 1e6:.3f} ms, kernels/step {sum(len(s) for s in dec) / n:.1f}")
agg = collections.defaultdict(lambda: [0, 0])
for s in dec:
    for k in s:
        agg[k[2]][0] += 1; agg[k[2]][1] += k[1] - k[0]
for name, (cnt, t) in sorted(agg.items(), key=lambda x: -x[1][1])[:a.top]:
    print(f"{t / n / 1e6:8.3f} ms/step {cnt / n:7.1f}/step  {name[:150]}")
