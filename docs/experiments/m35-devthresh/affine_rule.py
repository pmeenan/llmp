# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
import json, sys, re, statistics, collections
# Ruling (ii), per form, kind (plain or GLU) and measured row count: the smallest measured size
# (KiB of codes an SM) above the largest size failing rule (a) at that row (median F32/tiles
# >= 1.05, or all of >= 3 runs faster). usage: SMS FILES...
sms = int(sys.argv[1]); files = sys.argv[2:]
cells = collections.defaultdict(lambda: collections.defaultdict(list))
for path in files:
    seen = set()
    for line in open(path):
        if not line.startswith('{"template"'): continue
        r = json.loads(line); c = r["candidate"]
        fmt = r["template"].split(".",1)[1]
        key = (fmt, r["shape"], r["rows"])
        kind = "f32" if c.endswith(".f32") else "tiles" if c.endswith(".tiles") else None
        if kind is None or (key, kind) in seen: continue
        seen.add((key, kind)); cells[key][kind].append(r["us"])
def codes(shape):
    k, n = map(int, re.search(r"K(\d+) N(\d+)", shape).groups()); name = shape.split(" ")[0]
    return k*n//2*(2 if ("gate_up" in name or "glu" in name) else 1)
isglu = lambda s: "gate_up" in s or "glu" in s
res = collections.defaultdict(lambda: collections.defaultdict(list))
for (fmt, shape, rows), v in cells.items():
    f, t = v["f32"], v["tiles"]
    if not f or not t: continue
    med = statistics.median(f)/statistics.median(t)
    proven = len(f) >= 3 and len(t) >= 3 and max(t) < min(f)
    res[(fmt, isglu(shape))][rows].append((codes(shape)/1024/sms, shape.split(" ")[0], med, med >= 1.05 or proven))
for (fmt, glu), byrow in sorted(res.items()):
    out = []
    for r in sorted(byrow):
        L = sorted(byrow[r])
        fails = [x for x in L if not x[3]]
        t = max((x[0] for x in fails), default=0)
        nxt = min((x for x in L if x[0] > t), default=None)
        out.append(f"{r}:{'never' if nxt is None else int(nxt[0])}({nxt[1] if nxt else ''},fail {t:.1f})")
    print(fmt, 'glu' if glu else 'plain', ' '.join(out))
