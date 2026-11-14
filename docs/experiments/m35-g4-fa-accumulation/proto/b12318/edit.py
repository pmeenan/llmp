#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2023-2026 The ggml authors
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: MIT AND Apache-2.0
"""G4 prototype: F32 P.V accumulators for the Turing-class MMA flash attention.

Measurement-only edit of the prepared fattn-mma-f16.cuh (not a landing patch); the
quoted text is GGML's (MIT), the replacements are its own code reshaped.
Compile-time switch LLMP_FATTN_VKQ_F32 (default on in this tree).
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


# 1. Tile types (Turing).
sub("""template<int DKQ, int ncols> struct mma_tile_sizes {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile<16,  8, half2>; // column-major
    using T_C_KQ  = tile<16, 16, float>; // column-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile<16,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  8, half2>; // column-major
};""", """#ifndef LLMP_FATTN_VKQ_F32
#define LLMP_FATTN_VKQ_F32 1
#endif
#if LLMP_FATTN_VKQ_F32
using llmp_vkq_wide_t = tile<16, 16, float>; // column-major, F32 P.V accumulators (G4)
using llmp_vkq_thin_t = tile<16,  8, float>; // row-major, F32 P.V accumulators (G4)
#else
using llmp_vkq_wide_t = tile<16,  8, half2>; // column-major
using llmp_vkq_thin_t = tile<16,  4, half2>; // row-major
#endif
template<int DKQ, int ncols> struct mma_tile_sizes {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile<16,  8, half2>; // column-major
    using T_C_KQ  = tile<16, 16, float>; // column-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile<16,  8, half2>; // column-major
    using T_C_VKQ = llmp_vkq_wide_t;
};""")
sub("""    using T_B_VKQ = tile< 8,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  4, half2>; // row-major""",
    """    using T_B_VKQ = tile< 8,  8, half2>; // column-major
    using T_C_VKQ = llmp_vkq_thin_t;""", count=4)

# 2. Rescale at a new running maximum (main loop and sinks), Turing branch.
old_rescale = """#if defined(TURING_MMA_AVAILABLE)
        if constexpr (cols_per_warp == 8) {
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[0], KQ_max_scale[cols_per_thread - 1]);
#pragma unroll
            for (int i = 0; i < DVp/T_C_VKQ::I; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale_h2;
                }
            }
        } else {"""
new_rescale = """#if defined(TURING_MMA_AVAILABLE)
        if constexpr (std::is_same_v<decltype(T_C_VKQ::x), float[T_C_VKQ::ne]>) {
            if constexpr (cols_per_warp == 8) {
#pragma unroll
                for (int i = 0; i < DVp/T_C_VKQ::I; ++i) {
#pragma unroll
                    for (int l = 0; l < T_C_VKQ::ne; ++l) {
                        VKQ_C[i].x[l] *= KQ_max_scale[(l % 2) * (cols_per_thread - 1)];
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < DVp/T_C_VKQ::J; ++i) {
#pragma unroll
                    for (int l = 0; l < T_C_VKQ::ne; ++l) {
                        VKQ_C[i].x[l] *= KQ_max_scale[(l / 2) % 2];
                    }
                }
            }
        } else if constexpr (cols_per_warp == 8) {
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[0], KQ_max_scale[cols_per_thread - 1]);
#pragma unroll
            for (int i = 0; i < DVp/T_C_VKQ::I; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale_h2;
                }
            }
        } else {"""
sub(old_rescale, new_rescale, count=2)

# 3. Accumulator count (Turing): F32 column-major tiles hold J values in DV.
sub("""    T_C_VKQ VKQ_C[cols_per_warp == 8 ? DVp/T_C_VKQ::I : DVp/(2*T_C_VKQ::J)];""",
    """    T_C_VKQ VKQ_C[cols_per_warp == 8 ? DVp/T_C_VKQ::I :
        (std::is_same_v<decltype(T_C_VKQ::x), float[T_C_VKQ::ne]> ? DVp/T_C_VKQ::J : DVp/(2*T_C_VKQ::J))];""")

# 4. Combine, thin (row-major) tiles: round the F32 accumulators to F16 once, then as before.
sub("""        if constexpr (cols_per_warp == 8) {
            static_assert(std::is_same_v<decltype(T_C_VKQ::x), half2[T_C_VKQ::ne]>, "bad VKQ type");
            const int jc_cwd = threadIdx.y*T_B_KQ::I + T_B_KQ::get_i(-1); // jc combine write data
#pragma unroll
            for (int k1 = 0; k1 < nbatch_combine; k1 += T_B_KQ::J) {
                const T_B_KQ B = get_transposed(VKQ_C[(k00 + k1)/T_B_KQ::J]); // Conversion of C to B matrix puts it in column-major format.
""", """        if constexpr (cols_per_warp == 8) {
            const int jc_cwd = threadIdx.y*T_B_KQ::I + T_B_KQ::get_i(-1); // jc combine write data
#pragma unroll
            for (int k1 = 0; k1 < nbatch_combine; k1 += T_B_KQ::J) {
#if defined(TURING_MMA_AVAILABLE)
                tile<16, 4, half2> VKQ_h;
                if constexpr (std::is_same_v<decltype(T_C_VKQ::x), float[T_C_VKQ::ne]>) {
#pragma unroll
                    for (int l = 0; l < VKQ_h.ne; ++l) {
                        VKQ_h.x[l] = make_half2(VKQ_C[(k00 + k1)/T_B_KQ::J].x[2*l], VKQ_C[(k00 + k1)/T_B_KQ::J].x[2*l + 1]);
                    }
                } else {
                    VKQ_h = VKQ_C[(k00 + k1)/T_B_KQ::J];
                }
                const T_B_KQ B = get_transposed(VKQ_h); // Conversion of C to B matrix puts it in column-major format.
#else
                static_assert(std::is_same_v<decltype(T_C_VKQ::x), half2[T_C_VKQ::ne]>, "bad VKQ type");
                const T_B_KQ B = get_transposed(VKQ_C[(k00 + k1)/T_B_KQ::J]); // Conversion of C to B matrix puts it in column-major format.
#endif
""")

# 5. The combine's meta data (KQ max and row sum per Q column) is placed by the
#    half2 accumulator tile's layout; keep that layout for F32 tiles.
sub("""        const int jc_cwmo = (threadIdx.x % (2*T_C_VKQ::J)) / T_C_VKQ::J; // jc combine write meta offset
        const int jc_cwm = threadIdx.y*(2*T_C_VKQ::J) + 2*T_C_VKQ::get_j(-1) + jc_cwmo; // jc combine write meta""",
    """#if defined(TURING_MMA_AVAILABLE)
        using T_C_VKQ_meta = tile<16, 4, half2>; // the meta layout of the thin accumulator tile
#else
        using T_C_VKQ_meta = T_C_VKQ;
#endif
        const int jc_cwmo = (threadIdx.x % (2*T_C_VKQ_meta::J)) / T_C_VKQ_meta::J; // jc combine write meta offset
        const int jc_cwm = threadIdx.y*(2*T_C_VKQ_meta::J) + 2*T_C_VKQ_meta::get_j(-1) + jc_cwmo; // jc combine write meta""")
sub("""        if (((!needs_fixup && !is_fixup) || np > 1) && threadIdx.x < 2*T_C_VKQ::J) {""",
    """        if (((!needs_fixup && !is_fixup) || np > 1) && threadIdx.x < 2*T_C_VKQ_meta::J) {""")
sub("""        const int jc_cwm = threadIdx.y*cols_per_warp + T_C_VKQ::get_i(threadIdx.x % 4);""",
    """        const int jc_cwm = threadIdx.y*cols_per_warp + tile<16, 8, half2>::get_i(threadIdx.x % 4); // the wide half2 tile's rows""")

open(path, "w").write(s)
print("edited", path)
