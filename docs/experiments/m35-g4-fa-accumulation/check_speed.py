#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""prereg-g4b speed bound: each cell (prefill/decode per depth) of f32b within 10% of f16 (median of warm repeats)."""
import json, glob, statistics as st, sys
root, model = sys.argv[1], sys.argv[2]
cells = {}
for f in sorted(glob.glob(f"{root}/{model}-*/bench.json")):
    arm = "f32b" if "-g4-f32" in f else "f16"
    for r in json.load(open(f))["result"]:
        if r["repeat"] == 0 and "decode_slope_tok_s" not in r:
            continue
        for kind, key in (("prefill", "prefill_tok_s"), ("decode", "decode_slope_tok_s" if "decode_slope_tok_s" in r else "decode_tok_s")):
            cells.setdefault((kind, r["depth"]), {}).setdefault(arm, []).append(r[key])
bad = 0
for (kind, depth), arms in sorted(cells.items()):
    a, b = st.median(arms["f16"]), st.median(arms["f32b"])
    ok = b >= 0.9 * a
    print(json.dumps({"model": model, "cell": f"{kind} {depth}", "f16": round(a, 1), "f32b": round(b, 1),
                      "change_pct": round(100 * (b / a - 1), 2), "pass": ok}))
    bad += not ok
sys.exit(1 if bad else 0)
