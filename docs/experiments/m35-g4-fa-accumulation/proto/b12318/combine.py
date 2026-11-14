#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2023-2026 The ggml authors
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: MIT AND Apache-2.0
"""G4b, applied after edit.py, thin.py, dvsplit.py and host.py (b12318 form): an F32 combine.

The combine stored each warp's unnormalized P.V sums to shared memory as F16
before adding the warps in F32: the last F16 rounding of an F32 accumulator.
Under LLMP_FATTN_VKQ_F32 on Turing-class MMA it stores them as F32: a row of the
combine buffer holds 2*nbatch_combine floats of data and the meta data after
them (llmp_fattn_mma_combine_row(), in 4-byte units), and the host sizes the
buffer with llmp_fattn_mma_combine_bytes(), which llmpalooza's launchers call
too, so the copies cannot drift. The quoted text is GGML's (MIT).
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


# The helpers, after the DV split's (a host and device constexpr pair).
sub("""// The DV split's scratch (the group maxima, then the P tiles): one static""",
    """// The combine stores F32 partial sums where the accumulators are F32 (G4b).
// A buffer row, in 4-byte units: the data (nbatch_combine half2 or 2 x
// nbatch_combine floats), then 4 units of which the first two hold the meta
// data (KQ max, row sum) as a float2.
static constexpr __host__ __device__ int llmp_fattn_mma_combine_data(const int nbatch_combine, const bool f32) {
    return f32 ? 2*nbatch_combine : nbatch_combine;
}
static constexpr __host__ __device__ int llmp_fattn_mma_combine_row(const int nbatch_combine, const bool f32) {
    return llmp_fattn_mma_combine_data(nbatch_combine, f32) + 4;
}
// Whether a device's tensor-core attention stores F32 partials (Turing-class MMA under F32 accumulators).
static __host__ bool llmp_fattn_mma_combine_f32(const int cc) {
    return LLMP_FATTN_VKQ_F32 && GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc);
}
// The combine buffer's bytes for a launch: every launcher sizes it here.
static __host__ size_t llmp_fattn_mma_combine_bytes(const int nwarps, const int cols_per_warp, const int nbatch_combine, const int cc) {
    return size_t(nwarps)*cols_per_warp*llmp_fattn_mma_combine_row(nbatch_combine, llmp_fattn_mma_combine_f32(cc))*4;
}
// The DV split's scratch (the group maxima, then the P tiles): one static""")

# Device: the row stride and the meta offset.
sub("""    constexpr int tile_stride = nbatch_combine + 4;
    static_assert((DVp/2) % nbatch_combine == 0, "bad nbatch_combine");""",
    """#if defined(TURING_MMA_AVAILABLE)
    constexpr bool combine_f32 = LLMP_FATTN_VKQ_F32; // F32 partial sums (G4b)
#else
    constexpr bool combine_f32 = false;
#endif
    constexpr int tile_stride = llmp_fattn_mma_combine_row(nbatch_combine, combine_f32); // 4-byte units
    constexpr int meta_offset = llmp_fattn_mma_combine_data(nbatch_combine, combine_f32); // 4-byte units
    static_assert((DVp/2) % nbatch_combine == 0, "bad nbatch_combine");""")
sub("((float2 *) tile_Q)[jc_cwm*(tile_stride/2) + nbatch_combine/2] = KQ_cmr;",
    "((float2 *) tile_Q)[jc_cwm*(tile_stride/2) + meta_offset/2] = KQ_cmr;", count=2)
sub("float2 * const meta_ptr = ((float2 *) tile_Q) + jc_meta*(tile_stride/2) + nbatch_combine/2;",
    "float2 * const meta_ptr = ((float2 *) tile_Q) + jc_meta*(tile_stride/2) + meta_offset/2;")
sub("const float * meta_j = (const float *) tile_Q + jc_tile_K*tile_stride + nbatch_combine;",
    "const float * meta_j = (const float *) tile_Q + jc_tile_K*tile_stride + meta_offset;")

# Device: the thin tiles' data, stored as floats.
sub("""#pragma unroll
            for (int k1 = 0; k1 < nbatch_combine; k1 += T_B_KQ::J) {
#if defined(TURING_MMA_AVAILABLE)
                tile<16, 4, half2> VKQ_h;""",
    """#pragma unroll
            for (int k1 = 0; k1 < nbatch_combine; k1 += T_B_KQ::J) {
#if defined(TURING_MMA_AVAILABLE)
                if constexpr (combine_f32) {
                    // Row-major C: get_i is the DV row in the tile, get_j the column.
                    float * tile_Q_f = (float *) tile_Q;
#pragma unroll
                    for (int l = 0; l < T_C_VKQ::ne; ++l) {
                        const int jc = threadIdx.y*T_B_KQ::I + T_C_VKQ::get_j(l);
                        tile_Q_f[jc*tile_stride + 2*k1 + T_C_VKQ::get_i(l)] = VKQ_C[(k00 + k1)/T_B_KQ::J].x[l];
                    }
                    continue;
                }
                tile<16, 4, half2> VKQ_h;""")

# Device: the wide tiles' data, stored as floats.
sub("""                half * tile_Q_h = (half *) tile_Q;
#pragma unroll
                for (int k1 = 0; k1 < nbatch_combine; k1 += T_C_VKQ::J/2) {
#pragma unroll
                    for (int l = 0; l < T_C_VKQ::ne; ++l) {
                        const int j = j0 + T_C_VKQ::get_i(l);
                        const int k = 2*k1 + T_C_VKQ::get_j(l);

                        tile_Q_h[j*(2*tile_stride) + k] = VKQ_C[(k00 + k1)/(T_C_VKQ::J/2)].x[l];
                    }
                }""",
    """                if constexpr (combine_f32) {
                    float * tile_Q_f = (float *) tile_Q;
#pragma unroll
                    for (int k1 = 0; k1 < nbatch_combine; k1 += T_C_VKQ::J/2) {
#pragma unroll
                        for (int l = 0; l < T_C_VKQ::ne; ++l) {
                            const int j = j0 + T_C_VKQ::get_i(l);
                            const int k = 2*k1 + T_C_VKQ::get_j(l);

                            tile_Q_f[j*tile_stride + k] = VKQ_C[(k00 + k1)/(T_C_VKQ::J/2)].x[l];
                        }
                    }
                } else {
                half * tile_Q_h = (half *) tile_Q;
#pragma unroll
                for (int k1 = 0; k1 < nbatch_combine; k1 += T_C_VKQ::J/2) {
#pragma unroll
                    for (int l = 0; l < T_C_VKQ::ne; ++l) {
                        const int j = j0 + T_C_VKQ::get_i(l);
                        const int k = 2*k1 + T_C_VKQ::get_j(l);

                        tile_Q_h[j*(2*tile_stride) + k] = VKQ_C[(k00 + k1)/(T_C_VKQ::J/2)].x[l];
                    }
                }
                }""")

# Device: the reduction reads floats.
sub("""                            const float2 dstk_val_add = __half22float2(tile_Q[(jc_tile_K + ip*cols_per_warp) * tile_stride + k]);""",
    """                            const float2 dstk_val_add = combine_f32 ?
                                ((const float2 *) tile_Q)[(jc_tile_K + ip*cols_per_warp) * (tile_stride/2) + k] :
                                __half22float2(tile_Q[(jc_tile_K + ip*cols_per_warp) * tile_stride + k]);""")

# The DV split's head/remainder gather is now moot: the combine adds F32 partials,
# so the first warp takes the whole sum (review, 2026-11-13: full - head was dead
# code and turned an infinite sum into NaN).
sub("""        // into the group's first two warps (the F16 head and its remainder); the
        // others contribute zeros to the combine.""",
    """        // into the group's first warp; the others contribute zeros to the F32
        // combine.""")
sub("""                // The combine stores each warp's sums as F16 before adding them in F32: give the
                // first warp the F16 value of the sum and the second its remainder, so the two
                // roundings lose only the remainder's (about eps^2 of the sum), not a full eps.
                const float full = llmp_dv_buf[T_C_VKQ::get_j(l)*DV + t*T_C_VKQ::I + T_C_VKQ::get_i(l)];
                const float head = __half2float(__float2half(full));
                VKQ_C[t].x[l] = threadIdx.y % np == 0 ? head : threadIdx.y % np == 1 ? full - head : 0.0f;""",
    """                // The combine adds each warp's partial sums in F32: the first warp takes the
                // whole gathered sum, the others zeros. (The split exists only under F32
                // accumulation; an F16 combine would need the sum split here into an F16
                // head and its remainder.)
                const float full = llmp_dv_buf[T_C_VKQ::get_j(l)*DV + t*T_C_VKQ::I + T_C_VKQ::get_i(l)];
                VKQ_C[t].x[l] = threadIdx.y % np == 0 ? full : 0.0f;""")

# Host: GGML's launcher sizes the combine with the helper and refuses what cannot fit.
sub("""    const size_t nbytes_shared_combine   = nwarps*cols_per_warp * (nbatch_combine + 4)                    * sizeof(half2);""",
    """    const size_t nbytes_shared_combine   = llmp_fattn_mma_combine_bytes(nwarps, cols_per_warp, nbatch_combine, cc); // G4b""")
sub("""    // G4b: the DV split gathers each column's ncols x DV F32 accumulators in dynamic shared memory.""",
    """    // G4b: the configuration must fit the device's shared memory, F32 combine included.
    GGML_ASSERT(nbytes_shared_total <= ggml_cuda_info().devices[id].smpbo);
    // G4b: the DV split gathers each column's ncols x DV F32 accumulators in dynamic shared memory.""")

open(path, "w").write(s)
print("combine", path)
