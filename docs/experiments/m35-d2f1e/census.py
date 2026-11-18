# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-decode-step kernel census of an nsys trace, steps cut at the sampling kernel.

    census.py TRACE.nsys-rep [--marker REGEX] [--last 24] [--min-kernels 40] [--top 60]

A step ends at its sampling kernel (--marker, default an argmax: `argmax`/`ArgMax`); markers
closer than --min-kernels kernels to the previous cut (one argmax per row) join that step. The
census covers the last --last complete steps before the final marker, so prefill (which comes
first) is excluded when the request generated more than --last tokens after every prefill
finished; the kernel-count spread printed shows whether the steps are alike. Per step: wall time
(first kernel start to last kernel end, over the steps), kernel busy time (union), kernel count,
and per kernel (name, grid, block) its count and time.
"""
import argparse, collections, pathlib, re, sqlite3, statistics, subprocess

p = argparse.ArgumentParser()
p.add_argument("trace", type=pathlib.Path)
p.add_argument("--marker", default=r"(?i)argmax")
p.add_argument("--last", type=int, default=24)
p.add_argument("--min-kernels", type=int, default=40)
p.add_argument("--top", type=int, default=60)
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
mk = re.compile(a.marker)
marks = [i for i, k in enumerate(ks) if mk.search(k[2])]
if not marks:
    cnt = collections.Counter(k[2][:120] for k in ks)
    raise SystemExit("no marker kernel; most frequent:\n" + "\n".join(f"{n} {k}" for k, n in cnt.most_common(30)))
cuts = []
for i in marks:
    if cuts and i - cuts[-1] < a.min_kernels:
        cuts[-1] = i
    else:
        cuts.append(i)
steps = [ks[s + 1:e + 1] for s, e in zip(cuts, cuts[1:])]
dec = steps[-a.last:]
n = len(dec)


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


counts = [len(s) for s in dec]
walls = [(s[-1][1] - s[0][0]) / 1e6 for s in dec]
print(f"{len(ks)} kernels, {len(marks)} markers, {len(steps)} steps; census of the last {n}")
print(f"kernels/step min {min(counts)} median {statistics.median(counts)} max {max(counts)}; "
      f"step wall (first-last kernel) median {statistics.median(walls):.3f} ms, min {min(walls):.3f}, max {max(walls):.3f}")
span = (dec[-1][-1][1] - dec[0][0][0]) / n / 1e6
print(f"decode: wall/step {span:.3f} ms (span/n), busy/step {sum(busy(s) for s in dec) / n / 1e6:.3f} ms, "
      f"kernels/step {sum(counts) / n:.1f}")
agg = collections.defaultdict(lambda: [0, 0])
for s in dec:
    for k in s:
        key = (k[2], k[3], k[4]); agg[key][0] += 1; agg[key][1] += k[1] - k[0]
tot = sum(t for _, t in agg.values())
print(f"{'ms/step':>8} {'n/step':>6} {'us avg':>7}  grid / block  name")
for (name, g, b), (cnt, t) in sorted(agg.items(), key=lambda x: -x[1][1])[:a.top]:
    print(f"{t / n / 1e6:8.3f} {cnt / n:6.1f} {t / cnt / 1e3:7.1f}  {g[0]}x{g[1]}x{g[2]}/{b[0]}x{b[1]}x{b[2]}  {name[:170]}")
print(f"(kernel time {tot / n / 1e6:.3f} ms/step over {len(agg)} distinct name/grid/block)")
