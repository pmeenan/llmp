# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
import sys, statistics, collections
# Ruling (a): per (shape, rows): fused and recon vs packed: pass if median packed/x >= 1.05 or max(x) < min(packed) (>=3 runs)
d = collections.defaultdict(list)
for path in sys.argv[1:]:
    for line in open(path):
        if "exl3 timing" not in line: continue
        f = [x.strip() for x in line.split("|")]
        shape = f[1] + " " + f[2].replace("  "," "); rows = int(f[3].split()[1])
        d[(shape, rows)].append(tuple(float(f[i].split()[1]) for i in (4,5,6)))
def ok(p, x): return statistics.median(p)/statistics.median(x) >= 1.05 or (len(p)>=3 and max(x) < min(p))
for shape in dict.fromkeys(k[0] for k in d):
    out = []
    for (s, r), v in sorted(d.items()):
        if s != shape: continue
        p = [a for a,_,_ in v]; rc = [b for _,b,_ in v]; fu = [c for _,_,c in v]
        out.append(f"{r}:{statistics.median(p)/statistics.median(fu):.3f}{'+' if ok(p,fu) else '-'}{'' if not ok(rc,fu) else 'u<f'}")
    print(shape, "packed/fused:", " ".join(out))
