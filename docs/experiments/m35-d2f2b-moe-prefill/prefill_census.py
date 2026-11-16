#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Kernel census of the last request's prefill in an nsys trace (a --gen 1 request).

    prefill_census.py TRACE.nsys-rep [--top 10]

Takes the last kernel burst (gap > 1 s) and reports its wall time (first kernel start to last
kernel end), kernel busy time (union), kernel count, and the kernels by total GPU time with
their share of the summed kernel time.
"""
import argparse, collections, pathlib, sqlite3, subprocess

p = argparse.ArgumentParser()
p.add_argument("trace", type=pathlib.Path)
p.add_argument("--top", type=int, default=10)
a = p.parse_args()
db = a.trace.with_suffix(".sqlite")
if not db.exists():
    subprocess.run(["nsys", "export", "--type", "sqlite", "--output", str(db), str(a.trace)], check=True,
                   stdout=subprocess.DEVNULL)
c = sqlite3.connect(db)
names = dict(c.execute("select id, value from StringIds"))
rows = c.execute("select start, end, demangledName, shortName from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
ks = sorted((s, e, names.get(d) or names.get(sh) or str(d)) for s, e, d, sh in rows)
bursts, cur, end = [], [], 0
for k in ks:
    if cur and k[0] - end > 1e9:
        bursts.append(cur); cur = []
    cur.append(k); end = max(end, k[1])
bursts.append(cur)
b = bursts[-1]
t = 0; s0 = e0 = None
for s, e, _ in sorted(b):
    if e0 is None or s > e0:
        if e0 is not None: t += e0 - s0
        s0, e0 = s, e
    else: e0 = max(e0, e)
t += e0 - s0
total = sum(k[1] - k[0] for k in b)
print(f"{len(ks)} kernels, {len(bursts)} bursts; last burst {len(b)} kernels")
print(f"prefill wall {(b[-1][1] - b[0][0]) / 1e6:.1f} ms (first kernel start to last end; last end "
      f"{max(k[1] for k in b) - b[0][0]} ns), busy {t / 1e6:.1f} ms, summed kernel time {total / 1e6:.1f} ms")
agg = collections.defaultdict(lambda: [0, 0])
for k in b:
    agg[k[2]][0] += 1; agg[k[2]][1] += k[1] - k[0]
for name, (cnt, tt) in sorted(agg.items(), key=lambda x: -x[1][1])[:a.top]:
    print(f"{tt / 1e6:9.2f} ms {100 * tt / total:5.1f}%  x{cnt:<6d} {name[:140]}")
