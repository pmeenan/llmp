# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Kernel table (README.md section 2): GGML's selected kernel, the FA2 port and, where given,
vLLM's FA2 / FlashInfer, TFLOP/s on visible pairs and the port's ratio to GGML.
   python3 table.py LLMP_CSV [REF_CSV]"""
import sys

rows, order = {}, []
for path in sys.argv[1:]:
    for line in open(path):
        f = line.strip().split(",")
        if len(f) < 6 or f[2] == "ERR":
            continue
        if f[0] not in rows:
            order.append(f[0])
        rows.setdefault(f[0], {})[f[1]] = (float(f[2]), float(f[5]), f[6] if len(f) > 6 else "")
print("| shape | GGML kernel | GGML TF/s | port TF/s | port/GGML | vLLM FA2 TF/s | FlashInfer TF/s |")
print("| --- | --- | --- | --- | --- | --- | --- |")
for name in order:
    r = rows[name]
    g, p = r.get("llmp"), r.get("fa2-llmp")
    cell = lambda k: f"{r[k][1]:.1f}" if k in r else "-"
    ratio = f"{g[0] / p[0]:.2f}" if g and p else "-"
    print(f"| {name} | {g[2] if g else '-'} | {cell('llmp')} | {cell('fa2-llmp')} | {ratio} | "
          f"{cell('fa2')} | {cell('flashinfer')} |")
