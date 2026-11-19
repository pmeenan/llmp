#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""XM7's per-kernel decode census of one nsys trace taken with m35-xm3/client.py.

    kernels.py TRACE.sqlite CLIENT.json [--json OUT] [--top 25] [--routed REGEX]

The trace is cut into client.py's rounds by epoch time and into device jobs
at the runtime's `cuEventRecord` fences, as m35-xm3/census.py cuts it. For
each decode round (cN-gen) the jobs whose first op starts in the middle of
the round (30-85% of its span, past the prompts) are the decode steps; per
step this prints the GPU busy time (union of op intervals) and each kernel's
summed time and launch count, by name (the demangled name up to its argument
list), largest first. --routed: a regex of kernel names that are the
routed-expert products (and their routing preparation); their per-step sum
is reported apart as `routed_ms`. It reads the trace only; it runs nothing.
"""

import argparse
import bisect
import collections
import json
import re
import sqlite3
import statistics

p = argparse.ArgumentParser()
p.add_argument("db")
p.add_argument("client")
p.add_argument("--top", type=int, default=25)
p.add_argument("--json")
p.add_argument("--routed", default="")
a = p.parse_args()
c = sqlite3.connect(a.db)
names = dict(c.execute("select id, value from StringIds"))


def short(n):
    n = names.get(n, str(n))
    depth, out = 0, []
    for ch in n:  # cut at the first '(' outside template brackets
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == "(" and depth == 0:
            break
        out.append(ch)
    s = "".join(out)
    s = re.sub(r"^void ", "", s)
    return s[:110]


ops = [(s, e, short(d), k) for s, e, d, k in
       c.execute("select start, end, demangledName, correlationId from CUPTI_ACTIVITY_KIND_KERNEL")]
ops.sort()
api = []
tables = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
for t in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
    if t in tables:
        api += [(s, names.get(n, str(n)), k)
                for s, n, k in c.execute(f"select start, nameId, correlationId from {t}")]
api.sort()
api_at = {x[2]: x[0] for x in api}
fences = [x[0] for x in api if x[1] == "cuEventRecord"]
base = c.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
starts = [o[0] for o in ops]
routed = re.compile(a.routed) if a.routed else None


def union(seg):
    t, s0, e0 = 0, None, None
    for s, e, *_ in sorted(seg):
        if e0 is None or s > e0:
            if e0 is not None:
                t += e0 - s0
            s0, e0 = s, e
        else:
            e0 = max(e0, e)
    return t + (e0 - s0 if e0 is not None else 0)


result = {}
for rd in json.load(open(a.client))["rounds"]:
    if rd["tag"] != "gen":
        continue
    tag = f"c{rd['conc']}-gen"
    lo, hi = rd["epoch_ns"][0] - base, rd["epoch_ns"][1] - base
    r = ops[bisect.bisect_left(starts, lo):bisect.bisect_left(starts, hi)]
    if not r:
        continue
    t0, t1 = r[0][0], max(o[1] for o in r)
    w0, w1 = t0 + 0.3 * (t1 - t0), t0 + 0.85 * (t1 - t0)
    jobs = collections.defaultdict(list)
    for o in r:
        at = api_at.get(o[3])
        if at is not None:
            jobs[bisect.bisect_left(fences, at)].append(o)
    ks = sorted(k for k, v in jobs.items() if w0 <= min(o[0] for o in v) < w1)
    if len(ks) < 2:
        continue
    per = collections.defaultdict(lambda: [0, 0])
    busy, rsum = [], []
    for k in ks:
        v = jobs[k]
        busy.append(union(v) / 1e6)
        rs = 0
        for s, e, n, _ in v:
            per[n][0] += (e - s) / 1e6
            per[n][1] += 1
            if routed and routed.search(n):
                rs += (e - s) / 1e6
        rsum.append(rs)
    n = len(ks)
    top = sorted(per.items(), key=lambda kv: -kv[1][0])[:a.top]
    result[tag] = {
        "steps": n, "busy_ms": round(statistics.median(busy), 3),
        "routed_ms": round(statistics.median(rsum), 3) if routed else None,
        "kernels": [{"name": k, "ms": round(t / n, 4), "launches": round(c_ / n, 2)} for k, (t, c_) in top]}
    print(f"{tag}: steps {n} busy {result[tag]['busy_ms']} ms routed {result[tag]['routed_ms']} ms")
    for x in result[tag]["kernels"]:
        print(f"  {x['ms']:8.4f} ms  x{x['launches']:<6} {x['name']}")
if a.json:
    open(a.json, "w").write(json.dumps(result, indent=1))
