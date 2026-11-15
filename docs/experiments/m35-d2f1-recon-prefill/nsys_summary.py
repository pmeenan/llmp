#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-burst summary of an nsys trace: kernel bursts separated by gaps over --gap seconds.

    nsys_summary.py TRACE.nsys-rep [--last N] [--gap 1.0] [--top 8]

Exports the trace to sqlite, then for each of the last N bursts prints its span, kernel busy time
(union of kernel intervals), kernel count, the top kernels by total time and the CUDA runtime API
calls whose names mention cublas or heuristic (none are traced without --trace=cublas).
"""
import argparse
import collections
import pathlib
import sqlite3
import subprocess

p = argparse.ArgumentParser()
p.add_argument("trace", type=pathlib.Path)
p.add_argument("--last", type=int, default=2)
p.add_argument("--gap", type=float, default=1.0)
p.add_argument("--top", type=int, default=8)
a = p.parse_args()
db = a.trace.with_suffix(".sqlite")
if not db.exists():
    subprocess.run(["nsys", "export", "--type", "sqlite", "--output", str(db), str(a.trace)], check=True,
                   stdout=subprocess.DEVNULL)
c = sqlite3.connect(db)
strings = dict(c.execute("select id, value from StringIds"))
kernels = sorted(c.execute("select start, end, coalesce(demangledName, shortName) from CUPTI_ACTIVITY_KIND_KERNEL"))
api = list(c.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME"))
bursts, cur = [], []
for k in kernels:
    if cur and k[0] - max(x[1] for x in cur[-50:]) > a.gap * 1e9:
        bursts.append(cur); cur = []
    cur.append(k)
bursts.append(cur)
print(f"{len(kernels)} kernels, {len(bursts)} bursts")
for n, b in list(enumerate(bursts))[-a.last:]:
    t0, t1 = b[0][0], max(x[1] for x in b)
    busy, end = 0, 0
    for s, e, _ in b:
        busy += max(0, e - max(s, end)); end = max(end, e)
    per = collections.defaultdict(lambda: [0, 0])
    for s, e, name in b:
        per[strings[name]][0] += e - s; per[strings[name]][1] += 1
    print(f"burst {n}: span {(t1 - t0) / 1e6:.2f} ms, kernel busy {busy / 1e6:.2f} ms, {len(b)} kernels")
    for name, (tot, cnt) in sorted(per.items(), key=lambda kv: -kv[1][0])[:a.top]:
        print(f"   {tot / 1e6:9.3f} ms  x{cnt:<6} {name[:80]}")
    calls = collections.defaultdict(lambda: [0, 0])
    for s, e, nid in api:
        if t0 <= s <= t1:
            nm = strings.get(nid, "")
            if "cublas" in nm.lower() or "heur" in nm.lower():
                calls[nm][0] += e - s; calls[nm][1] += 1
    print("   cublas/heuristic API calls:", dict(calls) or "none visible")
    allapi = collections.defaultdict(lambda: [0, 0])
    for s, e, nid in api:
        if t0 <= s <= t1:
            allapi[strings.get(nid, "")][0] += e - s; allapi[strings.get(nid, "")][1] += 1
    for nm, (tot, cnt) in sorted(allapi.items(), key=lambda kv: -kv[1][0])[:4]:
        print(f"   api {tot / 1e6:9.3f} ms  x{cnt:<6} {nm[:60]}")
