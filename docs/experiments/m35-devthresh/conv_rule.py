# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
# DevThresh ruling (a) on media_ops_gpu_test's conv1d timing lines: per shape,
# the implicit GEMM against the decomposition and, where llmp.conv1d.direct is
# admitted (field <= 224), against it too. A cell passes when the median
# speedup is >= 1.05 or all of >= 3 runs are faster. usage: SMS FILES...
import sys, statistics, collections
d = collections.defaultdict(lambda: collections.defaultdict(list))
for path in sys.argv[2:]:
    for line in open(path):
        if not line.startswith("conv1d timing"): continue
        f = [x.strip() for x in line.split("|")]
        key = (f[1], int(f[2].split()[1]), int(f[8].split()[1]))
        for name, i in (("direct", 3), ("gemm", 4), ("dec", 5)):
            d[key][name].append(float(f[i].split()[1]))
sms = int(sys.argv[1])
def wins(base, x):
    return statistics.median(base) / statistics.median(x) >= 1.05 or (
        len(base) >= 3 and len(x) >= 3 and max(x) < min(base))
print(f"| shape | field | tiles/SM ({sms}) | gemm/dec | gemm/direct | passes |")
print("|---|---|---|---|---|---|")
for (name, field, tiles), v in sorted(d.items(), key=lambda x: (x[0][1], x[0][2])):
    g, dec, dr = v["gemm"], v["dec"], v["direct"]
    ok = wins(dec, g) and (field > 224 or wins(dr, g))
    print(f"| {name} | {field} | {tiles/sms:.1f} | {statistics.median(g)/statistics.median(dec):.2f} |"
          f" {statistics.median(g)/statistics.median(dr):.2f} | {'yes' if ok else 'no'} |")
