#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""prereg-g4b quality bound: f32b's rel RMS within 2x the F16-operand floor (flat, sharp), no non-finite."""
import json, sys
bad = 0
for line in open(sys.argv[1]):
    d = json.loads(line)
    v, f = d["device"], d["f16_operand_floor"]
    ok = v["nonfinite"] == 0 and (d["data"] == "coherent" or v["rel_rms"] <= 2 * f["rel_rms"])
    print(d["case"], d["data"], d["cells"], d["implementation"], "%.3e floor %.3e" % (v["rel_rms"], f["rel_rms"]), "ok" if ok else "BAD")
    bad += not ok
sys.exit(1 if bad else 0)
