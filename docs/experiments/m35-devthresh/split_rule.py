# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
import json, sys, collections, re
# per shape above MINKIB: for each forced split, min over rows of auto/forced (>=1.05 at every row => a rule candidate)
sms=int(sys.argv[1]); minkib=float(sys.argv[2]); files=sys.argv[3:]
cells = collections.defaultdict(lambda: collections.defaultdict(list))
for path in files:
    for line in open(path):
        if not line.startswith('{"template"'): continue
        r = json.loads(line); c = r["candidate"]; m = re.search(r"\.tiles\.s(\d)$", c)
        key = (r["shape"], r["template"].split(".",1)[1], r["rows"])
        if m: cells[key]["s"+m.group(1)].append(r["us"])
        elif c.endswith(".tiles"): cells[key]["auto"].append(r["us"])
def codes(shape):
    k, n = map(int, re.search(r"K(\d+) N(\d+)", shape).groups()); name = shape.split(" ")[0]
    return k*n//2*(2 if ("gate_up" in name or "glu" in name) else 1)
by = collections.defaultdict(dict)
for (shape, fmt, rows), v in cells.items():
    if v["auto"]: by[(shape, fmt)][rows] = v
for (shape, fmt), d in sorted(by.items(), key=lambda x: codes(x[0][0])):
    if codes(shape)/1024/sms < minkib: continue
    out = {}
    for s in ("s1","s2","s4"):
        if all(v[s] for v in d.values()):
            out[s] = round(min(min(v["auto"])/min(v[s]) for v in d.values()),2), round(max(min(v["auto"])/min(v[s]) for v in d.values()),2)
    print(shape.split(' bytes')[0], fmt, "runs", min(len(v["auto"]) for v in d.values()), out)
