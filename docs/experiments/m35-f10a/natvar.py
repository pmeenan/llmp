#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Native's own geometry variance: chunk-64 dump against chunk-512 dump (logits.compare with the independent-engine
check lifted, as F17's natvar rows did). natvar.py LOGITS_DIR CAND REF OUT"""
import json, sys
sys.path.insert(0, sys.argv[1])
import logits  # noqa: E402
ref = logits.Dump(sys.argv[3])
ref.header["engine"] = "native-geometry-512"
r = logits.compare(logits.Dump(sys.argv[2]), ref, 0.5)
open(sys.argv[4], "w").write(json.dumps({k: v for k, v in r.items() if k != "hard"}))
print(sys.argv[4].rsplit("/", 1)[-1], round(r["mean_abs_nll_diff"], 4), r["hard_mismatches"], round(r["ppl_delta_pct"], 3))
