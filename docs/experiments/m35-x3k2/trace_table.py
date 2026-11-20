# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-kernel table of a torch.profiler chrome trace (exl3_ops.py --profile's export).

    trace_table.py TRACE.json --steps N [--top 80]

Groups the CUDA kernel events by (name, grid, block) and prints, per decode step (the
profiled window holds N steps), each group's launches and time, longest first.
"""
import argparse, collections, json

p = argparse.ArgumentParser()
p.add_argument("trace")
p.add_argument("--steps", type=float, required=True)
p.add_argument("--top", type=int, default=80)
a = p.parse_args()
ev = [e for e in json.load(open(a.trace))["traceEvents"] if e.get("cat") == "kernel"]
agg = collections.defaultdict(lambda: [0, 0.0])
for e in ev:
    g = e.get("args", {})
    k = (e["name"], tuple(g.get("grid", ())), tuple(g.get("block", ())))
    agg[k][0] += 1
    agg[k][1] += e["dur"]
tot = sum(v[1] for v in agg.values())
print(f"{len(ev)} kernels, {len(ev) / a.steps:.1f}/step, kernel time {tot / a.steps / 1e3:.3f} ms/step")
print(f"{'ms/step':>8} {'n/step':>6} {'us avg':>7}  grid / block  name")
for (name, grid, block), (cnt, t) in sorted(agg.items(), key=lambda kv: -kv[1][1])[: a.top]:
    gs = "x".join(map(str, grid)); bs = "x".join(map(str, block))
    print(f"{t / a.steps / 1e3:8.3f} {cnt / a.steps:6.1f} {t / cnt:7.1f}  {gs}/{bs}  {name[:170]}")
