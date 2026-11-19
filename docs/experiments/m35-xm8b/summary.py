# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Summarizes run.sh ab TAG runs (README.md tables).

    summary.py OUT_DIR TAG MODEL...

Per model and cell: each arm's median [min-max] decode tokens/s over its repeats, new / main,
whether the ranges are disjoint, and whether the solo greedy tokens are identical across runs.
"""
import json, pathlib, statistics, sys

out, tag, models = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3:]


def arm(model, name):
    cells = {}
    for p in sorted(out.glob(f"{tag}-{model}-{name}-*/bench.json")):
        for r in json.loads(p.read_text())["result"]["cells"]:
            cells.setdefault(r["cell"], []).append(r["decode_tok_s"])
    return cells


fmt = lambda v: f"{statistics.median(v):.1f} [{min(v):.1f}-{max(v):.1f}]"
print("| model, cell | main | new | new / main |")
print("| --- | --- | --- | --- |")
for m in models:
    a, b = arm(m, "main"), arm(m, "new")
    for c in sorted(set(a) | set(b)):
        va, vb = a.get(c, []), b.get(c, [])
        if not va or not vb:
            continue
        ratio = statistics.median(vb) / statistics.median(va)
        disjoint = min(vb) > max(va) or max(vb) < min(va)
        below = min(vb) < min(va)
        print(f"| {m} C{c} | {fmt(va)} | {fmt(vb)} | {ratio:.3f}{' d' if disjoint else ''}"
              f"{' (new min below main min)' if below else ''} |")
for m in models:
    seen = {}
    for p in sorted(out.glob(f"{tag}-{m}-*-*/bench.json")):
        toks = json.loads(p.read_text())["result"].get("solo_tokens")
        if toks is not None:
            seen[p.parent.name] = json.dumps(toks)
    if seen:
        print(f"{m}: solo tokens over {len(seen)} runs: {len(set(seen.values()))} distinct")
