#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Quality table of G4-31: every tcompare-MODEL-TAG-turn-text-truth.json of the data directory's q/.

    summary.py DIR_Q [BOUNDS_DIR]    prints native mean |dNLL| / hard mismatches / PPL change, bound, pass
"""
import glob
import json
import os
import re
import sys

q = sys.argv[1]
for f in sorted(glob.glob(os.path.join(q, "tcompare-*-turn-text-truth.json"))):
    m = re.match(r"tcompare-(q\d+|m\d+)-(n\d+)-turn-text-truth\.json", os.path.basename(f))
    d = json.load(open(f))
    r = d["result"]
    b = d["bounds"]
    print(f"{m.group(1)} {m.group(2):>5}  {r['mean_abs_nll_diff']:.4f} / {r['hard_mismatches']} / {r['ppl_delta_pct']:+.3f}%  "
          f"bound {b.get('max_mean_abs_nll_diff')} / {b.get('max_hard_mismatches')} / {b.get('max_abs_ppl_delta_pct')}%  pass={d['pass']}")
