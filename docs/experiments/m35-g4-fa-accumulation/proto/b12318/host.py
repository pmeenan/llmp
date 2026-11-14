#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2023-2026 The ggml authors
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: MIT AND Apache-2.0
"""G4b, applied after edit.py, thin.py and dvsplit.py (b12318 form): the host side.

- Turing's D256 at 64 columns takes 256 threads at occupancy 1, as Ampere's does, so
  thin tiles cover the columns there too (an sm_75 build refused "bad nwarps").
- The combine's shared memory counts the device's columns a warp: 8 with thin tiles.
- The DV split's gather needs ncols x DV floats of dynamic shared memory: checked.
The quoted text is GGML's (MIT).
"""
import sys

path = sys.argv[1]
s = open(path).read()


def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        raise SystemExit(f"expected {count} occurrence(s), found {n}:\n{old}")
    s = s.replace(old, new)


sub("    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 64, 128, 2,  64, 128, 128,  64, 2, true);",
    "    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 64, LLMP_VKQ_PICK(128, 256), LLMP_VKQ_PICK(2, 1),  64, 128, 128,  64, 2, true);")
sub("    const int cols_per_warp = std::min(ncols, get_cols_per_warp(cc));",
    "    const int cols_per_warp = std::min(ncols, llmp_fattn_thin_f32(DKQ) ? 8 : get_cols_per_warp(cc)); // thin tiles: 8 (G4b)",
    count=1)
sub("""    const size_t nbytes_shared_total = std::max(nbytes_shared_combine, Q_in_reg ?""",
    """    const size_t nbytes_shared_total = std::max(nbytes_shared_combine, Q_in_reg ?""", count=1)
open(path, "w").write(s)

# The gather check, after the nbytes_shared_total definition.
lines = s.split("\n")
out = []
i = 0
while i < len(lines):
    out.append(lines[i])
    if lines[i].startswith("    const size_t nbytes_shared_total = std::max(nbytes_shared_combine, Q_in_reg ?"):
        # the statement continues to the line ending in ');'
        while not lines[i].rstrip().endswith(");"):
            i += 1
            out.append(lines[i])
        out.append("    // G4b: the DV split gathers each column's ncols x DV F32 accumulators in dynamic shared memory.")
        out.append("    GGML_ASSERT(!llmp_fattn_dv_split(DV, ncols, cols_per_warp, nwarps*cols_per_warp/ncols) || DKQ == 576 ||")
        out.append("                nbytes_shared_total >= size_t(ncols)*DV*sizeof(float));")
    i += 1
open(path, "w").write("\n".join(out))
print("host", path)
