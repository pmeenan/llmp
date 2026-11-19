#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""XM8 census summary (prereg.json): per format, shape and row count, the production
decode product's time and GB/s, and the W4A8 ceilings ceiling = t / (bytes/220 GB/s) and
ceiling_act = t / max(t(1), bytes/220 GB/s), floored at 1. Usage: census.py DIR."""
import json, pathlib, re, sys

RATE = 220e9  # prereg attainable_rate, bytes/s


def nvfp4_vector_rows(n):  # src/kernels/decode/launch.h Nvfp4VectorRows, sm_121
    return 7 if n >= 5120 else 15


def main():
    d = pathlib.Path(sys.argv[1])
    t = {}  # (format, shape) -> {rows: (us, bytes)}
    for f in sorted(d.glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if not line.startswith("{"):
                continue
            j = json.loads(line)
            if "candidate" not in j:
                continue
            c, rows, us = j["candidate"], j["rows"], j["us"]
            if j["template"].startswith("affine_decode."):
                if not c.endswith(".rows"):
                    continue
                m = re.match(r"(\S+) K(\d+) N(\d+) bytes (\d+)", j["shape"])
                key = (j["template"].split(".", 1)[1], m.group(1))
                t.setdefault(key, {})[rows] = (us, int(m.group(4)))
            elif j["template"] == "nvfp4_dense":
                m = re.match(r"nvfp4 (glu )?K(\d+) N(\d+)", j["shape"])
                glu, k, n = bool(m.group(1)), int(m.group(2)), int(m.group(3))
                vector = rows <= nvfp4_vector_rows(n)
                want = ("llmp.decode.vector_glu.nvfp4.split" if vector else "2x llmp.decode.matrix.nvfp4.split") \
                    if glu else ("llmp.decode.vector.nvfp4.split" if vector else "llmp.decode.matrix.nvfp4.split")
                if c != want:
                    continue
                b = (k // 2 * n + k // 16 * n) * (2 if glu else 1)
                key = ("nvfp4", f"{'glu.' if glu else ''}K{k}xN{n}")
                t.setdefault(key, {})[rows] = (us, b)
    worst = {}
    print("format shape rows us GB/s ceiling ceiling_act")
    for (fmt, shape), r in sorted(t.items()):
        if 1 not in r:
            continue
        t1 = r[1][0]
        for rows in sorted(r):
            us, b = r[rows]
            floor = b / RATE * 1e6
            ceil = max(1.0, us / floor)
            act = max(1.0, us / max(t1, floor))
            if rows <= 8:  # prereg: r in {1, 2, 4, 8}
                worst[fmt] = max(worst.get(fmt, (1.0, 1.0, "")), (act, ceil, f"{shape} r{rows}"))
            print(f"{fmt} {shape} {rows} {us:.1f} {b / us / 1e3:.0f} {ceil:.3f} {act:.3f}")
    print("max ceiling_act per format (ceiling_act, ceiling, where):")
    for fmt, w in sorted(worst.items()):
        print(f"  {fmt}: {w[0]:.3f} {w[1]:.3f} {w[2]}")


if __name__ == "__main__":
    main()
