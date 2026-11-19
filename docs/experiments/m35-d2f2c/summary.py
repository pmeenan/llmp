# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Summarizes run.sh ab TAG runs and ExLlamaV3's exl3-speed runs (README.md tables).

    summary.py OUT_DIR TAG MODEL...

Per model and cell: each arm's median [min-max] decode tokens/s over its repeats, new / main, whether
the ranges are disjoint, and new / ExLlamaV3 (median of its repeats, speed-1024-cC.json).
"""
import json, pathlib, statistics, sys

out, tag, models = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3:]


def arm(model, name):
    cells = {}
    for p in sorted(out.glob(f"ab-{tag}-{model}-{name}-*/bench.json")):
        for r in json.loads(p.read_text())["result"]["cells"]:
            cells.setdefault(r["cell"], []).append(r["decode_tok_s"])
    return cells


def exl3(model, cell):
    p = out / f"exl3-{model}" / f"speed-1024-c{cell}.json"
    if not p.exists():
        return None
    rates = [r["decode_tok_s"] for r in json.loads(p.read_text())["result"]]
    return statistics.median(rates) if rates else None


fmt = lambda v: f"{statistics.median(v):.1f} [{min(v):.1f}-{max(v):.1f}]"
print("| model, cell | main | new | new / main | ExLlamaV3 | new / ExLlamaV3 |")
print("| --- | --- | --- | --- | --- | --- |")
for m in models:
    a, b = arm(m, "main"), arm(m, "new")
    for c in sorted(set(a) | set(b)):
        va, vb = a.get(c, []), b.get(c, [])
        if not va or not vb:
            continue
        ratio = statistics.median(vb) / statistics.median(va)
        disjoint = min(vb) > max(va) or max(vb) < min(va)
        e = exl3(m, c)
        print(f"| {m} C{c} | {fmt(va)} | {fmt(vb)} | {ratio:.3f}{' d' if disjoint else ''} | "
              f"{'' if e is None else f'{e:.1f}'} | {'' if e is None else f'{statistics.median(vb) / e:.3f}'} |")

# Solo greedy tokens (bench.py's solo_tokens, where recorded): identical across arms and repeats?
for m in models:
    seen = {}
    for p in sorted(out.glob(f"ab-{tag}-{m}-*-*/bench.json")):
        toks = json.loads(p.read_text())["result"].get("solo_tokens")
        if toks is not None:
            seen[p.parent.name] = json.dumps(toks)
    if seen:
        print(f"{m}: solo tokens over {len(seen)} runs: {len(set(seen.values()))} distinct")
