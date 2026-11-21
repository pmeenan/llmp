# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Q35PF: ../m35-fp8p/prefill_census.py with --gap-ms: segments split at idle gaps (no kernel
running for GAP ms) instead of a marker kernel, for engines whose prefill is several
ubatches each led by the same kernels (llama-server, TensorFold). Per-kernel census of one long prefill.

    prefill_census.py TRACE.nsys-rep [--marker REGEX] [--top 60] [--which -1]

Kernels are cut into segments at the sampling kernel (--marker, an argmax), as census.py does;
the prefill segments are those whose kernel busy time is at least half the largest one's, and
--which picks one of them (default the last: a warm request). Prints the segment's wall (first
kernel start to last kernel end), busy (union) and per kernel (name, grid, block) its count and
time, then the time by class (--classes: NAME=REGEX, first match wins).
"""
import argparse, collections, pathlib, re, sqlite3, subprocess

p = argparse.ArgumentParser()
p.add_argument("trace", type=pathlib.Path)
p.add_argument("--marker", default=r"(?i)argmax")
p.add_argument("--top", type=int, default=60)
p.add_argument("--which", type=int, default=-1)
p.add_argument("--classes", nargs="*", default=[])
p.add_argument("--gap-ms", type=float, default=0.0)
a = p.parse_args()
db = a.trace.with_suffix(".sqlite")
if not db.exists():
    subprocess.run(["nsys", "export", "--type", "sqlite", "--output", str(db), str(a.trace)], check=True,
                   stdout=subprocess.DEVNULL)
c = sqlite3.connect(db)
names = dict(c.execute("select id, value from StringIds"))
rows = c.execute("select start, end, demangledName, shortName, gridX, gridY, gridZ, blockX, blockY, blockZ "
                 "from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
ks = sorted((s, e, names.get(d) or names.get(sh) or str(d), (gx, gy, gz), (bx, by, bz))
            for s, e, d, sh, gx, gy, gz, bx, by, bz in rows)


def busy(seg):
    t = 0; s0 = e0 = None
    for s, e, *_ in sorted(seg):
        if e0 is None or s > e0:
            if e0 is not None:
                t += e0 - s0
            s0, e0 = s, e
        else:
            e0 = max(e0, e)
    return t + (e0 - s0 if e0 is not None else 0)


if a.gap_ms > 0:
    segs, cur, end = [], [], None
    for k in ks:
        if cur and k[0] - end > a.gap_ms * 1e6:
            segs.append(cur); cur = []
        cur.append(k); end = k[1] if end is None or not cur[:-1] else max(end, k[1])
    if cur:
        segs.append(cur)
else:
    mk = re.compile(a.marker)
    cuts = [-1] + [i for i, k in enumerate(ks) if mk.search(k[2])]
    segs = [ks[s + 1:e + 1] for s, e in zip(cuts, cuts[1:]) if e > s + 1]
b = [busy(s) for s in segs]
top = max(b)
pre = [i for i, x in enumerate(b) if x >= top / 2]
seg = segs[pre[a.which]]
wall = (seg[-1][1] - seg[0][0]) / 1e6
bz = busy(seg) / 1e6
print(f"{len(ks)} kernels, {len(segs)} segments, prefill segments {pre} (busy ms "
      f"{[round(b[i] / 1e6, 1) for i in pre]}); census of segment {pre[a.which]}")
print(f"prefill: wall {wall:.2f} ms, busy {bz:.2f} ms, kernels {len(seg)}")
agg = collections.defaultdict(lambda: [0, 0])
for k in seg:
    key = (k[2], k[3], k[4]); agg[key][0] += 1; agg[key][1] += k[1] - k[0]
tot = sum(t for _, t in agg.values())
print(f"{'ms':>9} {'n':>5} {'us avg':>8}  grid / block  name")
for (name, g, bl), (cnt, t) in sorted(agg.items(), key=lambda x: -x[1][1])[:a.top]:
    print(f"{t / 1e6:9.3f} {cnt:5d} {t / cnt / 1e3:8.1f}  {g[0]}x{g[1]}x{g[2]}/{bl[0]}x{bl[1]}x{bl[2]}  {name[:170]}")
print(f"(kernel time {tot / 1e6:.3f} ms over {len(agg)} distinct name/grid/block)")
if a.classes:
    cls = [(c.split("=", 1)[0], re.compile(c.split("=", 1)[1])) for c in a.classes]
    by = collections.Counter()
    for k in seg:
        by[next((n for n, r in cls if r.search(k[2])), "other")] += k[1] - k[0]
    for n, t in by.most_common():
        print(f"class {n:24s} {t / 1e6:9.3f} ms")
