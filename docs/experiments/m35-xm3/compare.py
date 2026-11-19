# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""XM3's A/B summary (README.md): reads ab.sh's $OUT/<key>.<arm>.<rep>.json and
prints, per key and cell, each arm's generation-round wall (sum of the varied
rounds) and steady rounds per rep, the B/A speedup of the medians, whether the
ranges are disjoint, and whether every reply's text matches across arms and
reps (C1: bit-identical expected; joined cells may batch differently).

    compare.py OUT [--json FILE]
"""
import json, pathlib, statistics, sys
from collections import defaultdict

out = pathlib.Path(sys.argv[1])
data = defaultdict(lambda: defaultdict(list))
texts = defaultdict(dict)
for f in sorted(out.glob("*.json")):
    parts = f.stem.rsplit(".", 2)
    if len(parts) != 3:
        continue
    key, arm, rep = parts
    j = json.loads(f.read_text())
    data[key][arm].append(j)
    for i, r in enumerate(j["rounds"]):
        for k, x in enumerate(r["per"]):
            if isinstance(x, dict):
                texts[(key, r["conc"], i, k)][(arm, rep)] = x["text"]
result = {}
for key, arms in data.items():
    metrics = sorted({m for j in arms.get("A", []) for s in j["summary"] for m in s
                      if m not in ("conc", "gen_tokens")})
    for c in sorted({s["conc"] for j in arms.get("A", []) for s in j["summary"]}):
        row = {}
        for arm in ("A", "B"):
            for metric in metrics:
                row[(arm, metric)] = [s[metric] for j in arms.get(arm, []) for s in j["summary"] if s["conc"] == c]
        same = all(len(set(v.values())) == 1 for (k, cc, _, _), v in texts.items() if k == key and cc == c)
        line = {"same_text": same}
        for metric in metrics:
            a, b = row[("A", metric)], row[("B", metric)]
            if not a or not b:
                continue
            line[metric] = {"A": a, "B": b, "speedup": statistics.median(a) / statistics.median(b),
                            "disjoint": max(b) < min(a) or max(a) < min(b)}
        result[f"{key}/C{c}"] = line
        cells = "; ".join(
            f"{m} A {['%.3f' % x for x in line[m]['A']]} B {['%.3f' % x for x in line[m]['B']]}"
            f" x{line[m]['speedup']:.3f}{' disjoint' if line[m]['disjoint'] else ''}"
            for m in metrics if m in line)
        print(f"{key} C{c}: {cells}; same text={same}")
if len(sys.argv) > 3 and sys.argv[2] == "--json":
    pathlib.Path(sys.argv[3]).write_text(json.dumps(result, indent=1))
