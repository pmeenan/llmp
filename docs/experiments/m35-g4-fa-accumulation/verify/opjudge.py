#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""G4's operator-level verify gate judge (../prereg-verify.json, amendment 2): per shape and
data, 0022's relative RMS and worst absolute error against FP64 no worse than main's.

    opjudge.py F16.jsonl F32.jsonl
"""
import json, sys

def load(p):
    return {(d["shape"], d["data"]): d for d in map(json.loads, open(p))}

main, g4 = load(sys.argv[1]), load(sys.argv[2])
bad = 0
for key in sorted(main):
    m, g = main[key]["device"], g4[key]["device"]
    ok = (g["nonfinite"] == 0 and g["rel_rms"] <= m["rel_rms"] and g["worst"] <= m["worst"])
    bad += not ok
    print(json.dumps({"shape": key[0], "data": key[1], "implementation": g4[key]["implementation"],
                      "main_rel_rms": m["rel_rms"], "g4_rel_rms": g["rel_rms"], "main_worst": m["worst"],
                      "g4_worst": g["worst"], "pass": ok}))
print(json.dumps({"shapes": len(main), "failed": bad}))
sys.exit(1 if bad else 0)
