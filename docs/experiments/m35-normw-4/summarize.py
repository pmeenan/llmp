#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""summarize.py SPEED_DIR: per cell old and new rounds, the new/old median ratio and the prereg bound
(new median >= old min less old range) as JSON on stdout. Cells: 8K prefill (median of repeats 2-3
a round), C1/C2/C4 decode tok/s."""
import glob, json, statistics as st, sys
d = sys.argv[1]
def get(arm):
    out = {}
    for f in sorted(glob.glob(f"{d}/{arm}-speed-*.json")):
        res = json.load(open(f))["result"]
        rows = res if isinstance(res, list) else res.get("rows", res.get("speed", []))
        out.setdefault("prefill", []).append(st.median([r["prefill_tok_s"] for r in rows if r.get("depth") == 8192 and r["repeat"] >= 1]))
    for f in sorted(glob.glob(f"{d}/{arm}-batch-*.json")):
        for c in json.load(open(f))["result"]["cells"]:
            out.setdefault("c%d" % c["cell"], []).append(c["decode_tok_s"])
    return out
o, n = get("old"), get("new")
res = {}
for k in o:
    a, b = o[k], n[k]
    bound = min(a) - (max(a) - min(a))
    res[k] = {"old": [round(x, 2) for x in a], "new": [round(x, 2) for x in b], "ratio": round(st.median(b) / st.median(a), 4),
              "bound": round(bound, 2), "ok": st.median(b) >= bound, "old_range_pct": round(100 * (max(a) - min(a)) / st.median(a), 2)}
print(json.dumps(res, indent=1))
