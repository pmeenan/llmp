#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Applies prereg.json's adoption rule to the arms' bench.json files.

    analyze.py DIR   # DIR holds plain/ mtp/ mtp_b/ hist/ (run.py --out directories)
"""
import json
import math
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
arms = {a: json.loads((root / a / "bench.json").read_text()) for a in ("plain", "mtp", "mtp_b", "hist")}


def agg(arm, w):
    cell = next(c for c in arms[arm]["cells"] if c["width"] == w)
    return w * sum(cell["per_request_decode_tps"]) / len(cell["per_request_decode_tps"])


def texts(arm, w):
    cell = next(c for c in arms[arm]["cells"] if c["width"] == w)
    return {r["id"]: r["text"] for r in cell["requests"]}


widths = (1, 2, 4)
print("aggregate decode tok/s")
print("arm," + ",".join(f"C{w}" for w in widths))
for a in arms:
    print(a + "," + ",".join(f"{agg(a, w):.2f}" for w in widths))
r = {w: agg("hist", w) / agg("mtp", w) for w in widths}
n = {w: abs(agg("mtp_b", w) / agg("mtp", w) - 1) for w in widths}
gm = math.exp(sum(math.log(r[w]) for w in widths) / len(widths))
print("hist/mtp:", {w: round(r[w], 4) for w in widths}, "geomean", round(gm, 4))
print("mtp_b/mtp self-variance:", {w: round(n[w], 4) for w in widths})
print("mtp/plain:", {w: round(agg("mtp", w) / agg("plain", w), 3) for w in widths})
print("hist/plain:", {w: round(agg("hist", w) / agg("plain", w), 3) for w in widths})


def differ(a, b):
    out = {}
    for w in widths:
        ta, tb = texts(a, w), texts(b, w)
        out[w] = sum(1 for k in ta if ta[k] != tb.get(k))
    return out


d_hist, d_b = differ("hist", "mtp"), differ("mtp_b", "mtp")
print("prompts differing from mtp, by width: hist", d_hist, "mtp_b", d_b)
for a in ("mtp", "hist"):
    fs = arms[a].get("final_stats") or {}
    print(a, {k: fs.get(k) for k in ("speculative_units", "drafted", "accepted", "history_drafted",
                                     "history_accepted")})
c1 = (r[1] >= 0.98 and r[2] >= 0.98 and r[4] >= 0.98)
c2 = gm >= 1.05 and gm >= 1 + 2 * max(n.values())
c3 = all(d_hist[w] <= d_b[w] + 2 for w in widths)
print("rule: (1) every width >= 0.98:", c1, "| (2) geomean >= 1.05 and >= 1+2*N:", c2,
      "| (3) text:", c3, "=> ADOPT" if (c1 and c2 and c3) else "=> DO NOT ADOPT")
