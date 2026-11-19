# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""XM6's per-kernel census of one nsys trace taken with client.py (README.md).

    kernels.py TRACE.sqlite CLIENT.json [--json OUT] [--tail 10] [--top 12]

As XM3's census.py, device jobs are cut at the fence `cuEventRecord` each
direct step records, and GPU ops are assigned to jobs by CUPTI correlation.
For the middle of each generation round (30-85% of its span), per job:
  tail  the job's last --tail GPU ops in launch order (name, grid, block,
        bytes for copies), with their median, minimum and maximum durations
        (us) over the jobs whose tail has the same signature (the commonest
        one is reported)
  top   kernels by median time per job, grouped by (name, grid, block)
  d2h   device-to-host copy bytes per job (median) and copies per job
"""
import argparse, bisect, collections, json, re, sqlite3, statistics

p = argparse.ArgumentParser()
p.add_argument("db")
p.add_argument("client")
p.add_argument("--tail", type=int, default=10)
p.add_argument("--top", type=int, default=12)
p.add_argument("--json")
a = p.parse_args()
c = sqlite3.connect(a.db)
tables = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
names = dict(c.execute("select id, value from StringIds"))
ops = []  # (start, end, sig, correlation, bytes, kind)


def short(n):
    n = re.sub(r"\(.*", "", n) if not n.startswith("void ") else re.sub(r"\(.*", "", n[5:])
    return n[:90]


for s, e, d, k, gx, gy, gz, bx, by, bz in c.execute(
        "select start, end, demangledName, correlationId, gridX, gridY, gridZ, blockX, blockY, blockZ "
        "from CUPTI_ACTIVITY_KIND_KERNEL"):
    ops.append((s, e, f"{short(names.get(d, str(d)))} g{gx}x{gy}x{gz} b{bx}x{by}x{bz}", k, 0, "k"))
if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
    for s, e, kind, k, nb in c.execute("select start, end, copyKind, correlationId, bytes from CUPTI_ACTIVITY_KIND_MEMCPY"):
        ops.append((s, e, f"[memcpy{kind} {nb}B]", k, nb, f"c{kind}"))
if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
    for s, e, k, nb in c.execute("select start, end, correlationId, bytes from CUPTI_ACTIVITY_KIND_MEMSET"):
        ops.append((s, e, f"[memset {nb}B]", k, nb, "s"))
ops.sort()
api = []
for t in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
    if t in tables:
        api += [(s, names.get(n, str(n)), k) for s, n, k in c.execute(f"select start, nameId, correlationId from {t}")]
api.sort()
api_at = {x[2]: x[0] for x in api}
fences = [x[0] for x in api if x[1] == "cuEventRecord"]
base = c.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
starts = [o[0] for o in ops]
result = {}
for rd in json.load(open(a.client))["rounds"]:
    if rd["tag"] != "gen":
        continue
    tag = f"c{rd['conc']}"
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
    per_sig = collections.defaultdict(list)
    tails = collections.defaultdict(list)
    d2h_b, d2h_n, busy = [], [], []
    for k in ks:
        v = sorted(jobs[k])
        agg = collections.Counter()
        for o in v:
            agg[o[2]] += (o[1] - o[0]) / 1e3
        for s_, t_ in agg.items():
            per_sig[s_].append(t_)
        tail = v[-a.tail:]
        tails[tuple(o[2] for o in tail)].append([(o[1] - o[0]) / 1e3 for o in tail])
        d = [o for o in v if o[5] == "c2"]
        d2h_b.append(sum(o[4] for o in d)); d2h_n.append(len(d))
        busy.append(sum((o[1] - o[0]) for o in v) / 1e3)
    n = len(ks)
    top = sorted(((sum(t) / n, s_, len(t)) for s_, t in per_sig.items()), reverse=True)[:a.top]
    sig, rows = max(tails.items(), key=lambda kv: len(kv[1]))
    med = [round(statistics.median(x[i] for x in rows), 2) for i in range(len(sig))]
    lo = [round(min(x[i] for x in rows), 2) for i in range(len(sig))]
    hi = [round(max(x[i] for x in rows), 2) for i in range(len(sig))]
    result[tag] = {"jobs": n, "kernel_sum_us": round(statistics.median(busy), 1),
                   "d2h_bytes": statistics.median(d2h_b), "d2h_copies": statistics.median(d2h_n),
                   "tail_share": f"{len(rows)}/{n}",
                   "tail": [[s_, m, l, h] for s_, m, l, h in zip(sig, med, lo, hi)],
                   "top": [[s_, round(t, 2), cnt] for t, s_, cnt in top]}
for k, v in result.items():
    print(f"== {k}: jobs {v['jobs']} kernel-sum {v['kernel_sum_us']} us, d2h {v['d2h_bytes']} B in {v['d2h_copies']} copies, tail {v['tail_share']}")
    for s_, m, l, h in v["tail"]:
        print(f"   tail {m:9.2f} [{l:.2f}, {h:.2f}]  {s_}")
    for s_, t, cnt in v["top"]:
        print(f"   top  {t:9.2f}  {s_}  (in {cnt} jobs)")
if a.json:
    open(a.json, "w").write(json.dumps(result, indent=1))
