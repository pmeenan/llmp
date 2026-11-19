# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""FP8P's operator screen (decode_templates --case fp8_gemm JSON lines): per shape and rows the
tiles' and the GEMM's median us (batch range), the speedup and whether the ranges are disjoint;
then prereg.json's min-rows rule: the smallest rows from which the GEMM is >= 1.05x with disjoint
ranges on every shape at that and every larger row count.

    screen.py SCREEN.jsonl [--markdown]
"""
import collections, json, sys

rows = collections.defaultdict(dict)
for line in open(sys.argv[1]):
    if not line.startswith("{"):
        continue
    d = json.loads(line)
    if "us" not in d:
        continue
    rows[(d["shape"], d["rows"])]["gemm" if "fp8_gemm" in d["candidate"] else "tiles"] = d
md = "--markdown" in sys.argv
wins = collections.defaultdict(list)
if md:
    print("| Shape | Rows | Tiles us | FP8 GEMM us | Speedup |\n| --- | --- | --- | --- | --- |")
for (shape, r), c in sorted(rows.items(), key=lambda x: (x[0][0], x[0][1])):
    if "gemm" not in c or "tiles" not in c:
        continue
    t, g = c["tiles"], c["gemm"]
    sp = t["us"] / g["us"]
    win = sp >= 1.05 and g["high"] < t["low"]
    wins[r].append(win)
    if md:
        print(f"| {shape} | {r} | {t['us']:.1f} | {g['us']:.1f} | {sp:.2f} |")
    else:
        print(f"{shape:32s} {r:5d} tiles {t['us']:10.1f} ({t['low']:.1f}-{t['high']:.1f}) "
              f"gemm {g['us']:10.1f} ({g['low']:.1f}-{g['high']:.1f}) x{sp:6.2f} {'win' if win else 'NO'}")
ok = [r for r in sorted(wins) if all(all(wins[q]) for q in wins if q >= r)]
print(f"min rows (every shape wins from here up): {ok[0] if ok else 'none'}")
