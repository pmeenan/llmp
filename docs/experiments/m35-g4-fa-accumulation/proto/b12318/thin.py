#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2023-2026 The ggml authors
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: MIT AND Apache-2.0
"""G4b prototype, applied after edit.py: thin (8-column) tiles for F32 accumulators.

F32 P.V accumulators double the wide (16-column) tile's registers: DV/2 floats a
thread, which spills at D256/D512 (cuobjdump: up to 1,328 bytes of stack). The
thin tile holds DV/4. Under LLMP_FATTN_VKQ_F32, head sizes of 256 and up take the
thin tiles, and the one configuration whose warps could not cover 64 columns at 8
a warp (D256 at 64 columns: 128 threads) takes 256 threads at occupancy 1. D64
stays wide: thin D64 cost gpt-oss-120b 10.4% of 32K prefill (g4b-m4b), wide F32
nothing (g4-m2). Measurement-only; the quoted text is GGML's (MIT).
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


# The switch must precede the configuration tables.
sub("""#ifndef LLMP_FATTN_VKQ_F32
#define LLMP_FATTN_VKQ_F32 1
#endif
""", "")
sub("using namespace ggml_cuda_mma;\n", """using namespace ggml_cuda_mma;

#ifndef LLMP_FATTN_VKQ_F32
#define LLMP_FATTN_VKQ_F32 1
#endif
#define LLMP_VKQ_PICK(f16_value, f32_value) (LLMP_FATTN_VKQ_F32 ? (f32_value) : (f16_value))
// Head sizes whose F32 accumulators take the thin (8-column) tiles (G4b).
static constexpr __host__ __device__ bool llmp_fattn_thin_f32(const int DKQ) {
    return LLMP_FATTN_VKQ_F32 && DKQ >= 256;
}
""")

# 64 columns at 8 a warp need 8 warps.
sub("    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 64, 128, 2,  32, 128, 128, 128, 2, true);",
    "    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 64, LLMP_VKQ_PICK(128, 256), LLMP_VKQ_PICK(2, 1),  32, 128, 128, 128, 2, true);")

# The generic Turing-class tile choice.
sub("""template<int DKQ, int ncols> struct mma_tile_sizes {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile<16,  8, half2>; // column-major
    using T_C_KQ  = tile<16, 16, float>; // column-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile<16,  8, half2>; // column-major
    using T_C_VKQ = llmp_vkq_wide_t;
};""", """struct llmp_mma_tiles_wide {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile<16,  8, half2>; // column-major
    using T_C_KQ  = tile<16, 16, float>; // column-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile<16,  8, half2>; // column-major
    using T_C_VKQ = llmp_vkq_wide_t;
};
struct llmp_mma_tiles_thin {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile< 8,  8, half2>; // column-major
    using T_C_KQ  = tile<16,  8, float>; // row-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile< 8,  8, half2>; // column-major
    using T_C_VKQ = llmp_vkq_thin_t;
};
template<int DKQ, int ncols> struct mma_tile_sizes
    : std::conditional_t<llmp_fattn_thin_f32(DKQ), llmp_mma_tiles_thin, llmp_mma_tiles_wide> {};""")

open(path, "w").write(s)
print("thinned", path)
