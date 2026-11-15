# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
import sys, collections
sw = collections.defaultdict(dict); glu = collections.defaultdict(dict); swi = {}
for line in open(sys.argv[1]):
    f = line.split()
    if not f: continue
    if f[0] == "sweep": sw[(f[1], f[2])][int(f[3])] = (float(f[4]), float(f[5]))
    elif f[0] == "sweepglu": glu[(f[1], f[2])][int(f[3])] = (float(f[4]), float(f[5]))
    elif f[0] == "sweepswiglu": swi[(f[1], int(f[2]))] = float(f[3])
types = sorted(set(t for t, _ in sw))
shapes = sorted(set(s for _, s in sw))
print("shapes", shapes)
print("MMVQ band (first cols from which upstream >10% faster on every shape through 8):")
for t in types:
    ok = [c for c in range(1, 9) if all(sw[(t, s)].get(c, (1, 9))[1] < sw[(t, s)].get(c, (1, 9))[0] / 1.1 for s in shapes)]
    start = next((c for c in range(1, 9) if all(x in ok for x in range(c, 9))), None)
    print(f"  {t}: {start}-8" if start else f"  {t}: none", " ratios@2:", [round(sw[(t, s)][2][1] / sw[(t, s)][2][0], 2) for s in shapes if 2 in sw[(t, s)]])
print("GLU: cols where decomposition (2x upstream + swiglu) >5% faster than fused on every shape (fused_us, dec_us at the first):")
for t in sorted(set(t for t, _ in glu)):
    cols = [c for c in range(1, 9) if all((glu[(t, s)][c][1] + swi.get((s, c), 0)) * 1.05 < glu[(t, s)][c][0] for s in shapes if c in glu[(t, s)])]
    print(f"  {t}: {cols}")
