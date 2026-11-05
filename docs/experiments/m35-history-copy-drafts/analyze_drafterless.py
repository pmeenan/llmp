#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Applies prereg_drafterless.json's rule to the bench.json files of each model.

    analyze_drafterless.py DIR   # DIR holds <model>-<arm>/ (run.py --out directories)
"""
import json
import math
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
widths = (1, 2, 4)
verdicts = {}
for model in ("gemma3", "llama32"):
    arms = {a: json.loads((root / f"{model}-{a}" / "bench.json").read_text())
            for a in ("plain", "plain_b", "h3", "h7")}

    def cell(arm, w):
        return next(c for c in arms[arm]["cells"] if c["width"] == w)

    def agg(arm, w):
        r = cell(arm, w)["per_request_decode_tps"]
        return w * sum(r) / len(r) if r else 0.0

    def texts(arm, w):
        return {r["id"]: r.get("text", "") for r in cell(arm, w)["requests"]}

    def diffs(a, b, w):
        ta, tb = texts(a, w), texts(b, w)
        out = []
        for k in ta:
            if ta[k] != tb.get(k):
                n = next((i for i, (x, y) in enumerate(zip(ta[k], tb[k])) if x != y),
                         min(len(ta[k]), len(tb[k])))
                out.append((k, n, len(ta[k])))
        return out

    print(f"== {model}: aggregate decode tok/s")
    print("arm," + ",".join(f"C{w}" for w in widths))
    for a in arms:
        fs = arms[a].get("final_stats") or {}
        print(a + "," + ",".join(f"{agg(a, w):.2f}" for w in widths),
              f"  drafted={fs.get('drafted')} accepted={fs.get('accepted')}",
              f"speculative_units={fs.get('speculative_units')}")
    n = {w: abs(agg("plain_b", w) / agg("plain", w) - 1) for w in widths}
    print("self-variance plain_b/plain:", {w: round(n[w], 4) for w in widths})
    for h in ("h3", "h7"):
        r = {w: agg(h, w) / agg("plain", w) for w in widths}
        gm = math.exp(sum(math.log(r[w]) for w in widths) / len(widths))
        d = {w: diffs(h, "plain", w) for w in widths}
        db = {w: diffs("plain_b", "plain", w) for w in widths}
        c1 = all(r[w] >= 0.98 for w in widths)
        c2 = gm >= 1.05 and gm >= 1 + 2 * max(n.values())
        c3 = all(len(d[w]) <= len(db[w]) + 2 for w in widths)
        print(f"{h}/plain:", {w: round(r[w], 3) for w in widths}, "geomean", round(gm, 3))
        print(f"  text differences vs plain (prompt, first divergent char, length): {d}")
        print(f"  plain_b vs plain: { {w: len(db[w]) for w in widths} }")
        print(f"  rule: (1) {c1} (2) {c2} (3) {c3} => {'PASS' if c1 and c2 and c3 else 'FAIL'}")
        verdicts[(model, h)] = (c1 and c2 and c3, gm)
print("overall:", {f"{m}/{h}": ("PASS" if v[0] else "FAIL", round(v[1], 3))
                   for (m, h), v in verdicts.items()})
