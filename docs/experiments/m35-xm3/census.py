# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""XM3's idle-gap census of one nsys trace taken with client.py (README.md).

    census.py TRACE.sqlite CLIENT.json [--json OUT] [--top 12]

The trace's GPU work (kernels, memcpys, memsets) is cut into client.py's
rounds by their epoch times (the trace's session start plus its offsets). The runtime's device jobs are cut at their fences
(each direct step records one `cuEventRecord` after its work, paged_node's
DirectStep); every GPU op belongs to the job whose API window launched it
(CUPTI correlation IDs). In each round, over the jobs of its middle 60% of
time (gen rounds: decode, past the prompts), per job:
  span    first op start to last op end (ms); busy: union of op intervals
  intra   span - busy: GPU idle inside the job
  gap     last op end to the next job's first op: GPU idle between jobs
  host    last op end to the next job's first launch call
  ops     GPU ops; graphs / kernels: graph launches and eager kernel launches
and per round: wall over the window, busy share (idle %), and the CUDA API
calls per job by name (top --top).
"""
import argparse, bisect, collections, json, re, sqlite3, statistics

p = argparse.ArgumentParser()
p.add_argument("db")
p.add_argument("client")
p.add_argument("--top", type=int, default=12)
p.add_argument("--json")
p.add_argument("--jobs", type=int, default=0, help="print the first N jobs of each gen round")
a = p.parse_args()
c = sqlite3.connect(a.db)
tables = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
names = dict(c.execute("select id, value from StringIds"))
ops = []  # (start, end, name, correlation)
for s, e, d, k in c.execute("select start, end, demangledName, correlationId from CUPTI_ACTIVITY_KIND_KERNEL"):
    ops.append((s, e, names.get(d, str(d)), k))
for t in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
    if t in tables:
        q = f"select start, end, {'copyKind' if 'MEMCPY' in t else '0'}, correlationId from {t}"
        for s, e, kind, k in c.execute(q):
            ops.append((s, e, f"[{'memcpy' if 'MEMCPY' in t else 'memset'}{kind}]", k))
ops.sort()
api = []  # (start, end, name, correlation)
for t in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
    if t in tables:
        api += [(s, e, names.get(n, str(n)), k)
                for s, e, n, k in c.execute(f"select start, end, nameId, correlationId from {t}")]
api.sort()
api_at = {x[3]: x[0] for x in api}
fences = [x[0] for x in api if x[2] == "cuEventRecord"]
LAUNCH = re.compile(r"GraphLaunch|LaunchKernel|cuLaunch|cudaLaunch|Memcpy|Memset")
GRAPH = re.compile(r"GraphLaunch")
KERNEL = re.compile(r"LaunchKernel|cuLaunch")


def job_of(t):
    return bisect.bisect_left(fences, t)  # job k: API calls in (fence k-1, fence k]


base = c.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
starts = [o[0] for o in ops]
rounds, tags = [], []
for rd in json.load(open(a.client))["rounds"]:
    lo, hi = rd["epoch_ns"][0] - base, rd["epoch_ns"][1] - base
    seg = ops[bisect.bisect_left(starts, lo):bisect.bisect_left(starts, hi)]
    if seg:
        rounds.append(seg); tags.append(f"c{rd['conc']}-{rd['tag']}" if rd["tag"] in ("warm", "ttft", "gen") else rd["tag"])


def union(seg):
    t = 0; s0 = e0 = None
    for s, e, *_ in sorted(seg):
        if e0 is None or s > e0:
            if e0 is not None:
                t += e0 - s0
            s0, e0 = s, e
        else:
            e0 = max(e0, e)
    return t + (e0 - s0 if e0 is not None else 0)


def med(x):
    return round(statistics.median(x), 4) if x else None


api_starts = [x[0] for x in api]
result = {}
for tag, r in zip(tags, rounds):
    t0, t1 = r[0][0], max(o[1] for o in r)
    if tag in ("prefill", "pwarm") or tag.endswith("-ttft"):
        # The whole round: its span, busy share, launches and largest idle gaps.
        ends, m = [], 0
        for o in r:
            m = max(m, o[1]); ends.append(m)
        gaps = sorted(((r[i + 1][0] - ends[i], i) for i in range(len(r) - 1)), reverse=True)[:6]
        calls = api[bisect.bisect_left(api_starts, t0):bisect.bisect_right(api_starts, t1)]
        cnt = collections.Counter(x[2] for x in calls)
        b = union(r)
        top = []
        for g, i in gaps:
            gc = collections.Counter(x[2] for x in api[bisect.bisect_left(api_starts, ends[i]):
                                                        bisect.bisect_left(api_starts, r[i + 1][0])])
            top.append({"ms": round(g / 1e6, 3), "after": r[i][2][:50], "api": dict(gc.most_common(4))})
        result[tag] = {"span_ms": round((t1 - t0) / 1e6, 2), "busy_ms": round(b / 1e6, 2),
                       "idle_pct": round(100 * (1 - b / (t1 - t0)), 2), "ops": len(r),
                       "graphs": sum(v for k, v in cnt.items() if GRAPH.search(k)),
                       "kernels": sum(v for k, v in cnt.items() if KERNEL.search(k)),
                       "idle_gt_50us_ms": round(sum(g for g, _ in sorted(((r[i + 1][0] - ends[i], i) for i in range(len(r) - 1))) if g > 5e4) / 1e6, 3),
                       "largest_gaps": top, "api": dict(cnt.most_common(a.top))}
        continue
    if tag.endswith("-gen"):
        w0, w1 = t0 + 0.3 * (t1 - t0), t0 + 0.85 * (t1 - t0)
        jobs = collections.defaultdict(list)
        for o in r:
            at = api_at.get(o[3])
            if at is not None:
                jobs[job_of(at)].append(o)
        ks = sorted(k for k, v in jobs.items() if w0 <= min(o[0] for o in v) < w1)
        if len(ks) < 2:
            result[tag] = {"note": "fewer than two jobs", "ops": len(r)}
            continue
        span, busy, intra, gap, host, nops, graphs, kernels = [], [], [], [], [], [], [], []
        apic = collections.Counter()
        for k, k2 in zip(ks, ks[1:]):
            v = jobs[k]
            s, e = min(o[0] for o in v), max(o[1] for o in v)
            b = union(v)
            span.append((e - s) / 1e6); busy.append(b / 1e6); intra.append((e - s - b) / 1e6)
            nxt = min(o[0] for o in jobs[k2])
            gap.append(max(0, nxt - e) / 1e6)
            lo = fences[k - 1] if k > 0 else 0
            hi = fences[k] if k < len(fences) else float("inf")
            calls = api[bisect.bisect_right(api_starts, lo):bisect.bisect_right(api_starts, hi)]
            apic.update(x[2] for x in calls)
            graphs.append(sum(1 for x in calls if GRAPH.search(x[2])))
            kernels.append(sum(1 for x in calls if KERNEL.search(x[2])))
            nops.append(len(v))
            lo2 = fences[k2 - 1] if k2 > 0 else 0
            nl = [x for x in api[bisect.bisect_right(api_starts, lo2):] if LAUNCH.search(x[2])][:1]
            if nl:
                host.append(max(0, nl[0][0] - e) / 1e6)
        n = len(span)
        if a.jobs:
            for j, k in enumerate(ks[:-1][:a.jobs]):
                print(f"  {tag} job {k}: ops {nops[j]} graphs {graphs[j]} kernels {kernels[j]} "
                      f"busy {busy[j]:.3f} span {span[j]:.3f} gap {gap[j]:.3f}")
        win = min(o[0] for o in jobs[ks[-1]]) - min(o[0] for o in jobs[ks[0]])
        result[tag] = {"jobs": n, "wall_per_job_ms": round(win / n / 1e6, 4), "span_ms": med(span),
                       "busy_ms": med(busy), "intra_idle_ms": med(intra), "gap_ms": med(gap),
                       "host_ms": med(host), "ops": med(nops), "graphs": med(graphs), "kernels": med(kernels),
                       "idle_pct": round(100 * (1 - sum(busy) / (win / 1e6)), 2) if win else None,
                       "eager_jobs": sum(1 for x in kernels if x > 0), "graph_jobs": sum(1 for x in graphs if x > 0),
                       "api_per_job": {k: round(v / n, 1) for k, v in apic.most_common(a.top)}}
    else:
        result[tag] = {"span_ms": round((t1 - t0) / 1e6, 2), "busy_ms": round(union(r) / 1e6, 2), "ops": len(r)}
for k, v in result.items():
    print(k, json.dumps(v))
if a.json:
    open(a.json, "w").write(json.dumps(result, indent=1))
