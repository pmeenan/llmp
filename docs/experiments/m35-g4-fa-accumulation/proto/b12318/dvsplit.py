#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2023-2026 The ggml authors
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: MIT AND Apache-2.0
"""G4b prototype, applied after edit.py and thin.py: split DV across a column's warps.

A thin D512 tile with F32 accumulators holds DV/4 = 128 floats a thread; at one
query row (decode, 8 columns, 4 warps a column) it spills. Here the np warps that
share a column group still compute Q.K for their own 16-key slices, but take one
running maximum (exchanged through shared memory), publish their P tiles, and each
accumulates P.V for all of the tile's keys over its own DV/np rows. After the KV
loop the slices are gathered into the group's first warp (the others hold zeros),
so the existing combine (which sums the np warps' partials under their maxima and
row sums) is unchanged. Measurement-only; the quoted text is GGML's (MIT).
"""
import sys

path = sys.argv[1]
s = open(path).read()


def sub(old, new, count=1, first_only=False):
    global s
    n = s.count(old)
    if (first_only and n < 1) or (not first_only and n != count):
        raise SystemExit(f"expected {count} occurrence(s), found {n}:\n{old}")
    s = s.replace(old, new, 1) if first_only else s.replace(old, new)


sub("""    return LLMP_FATTN_VKQ_F32 && DKQ >= 256;
}
""", """    return LLMP_FATTN_VKQ_F32 && DKQ >= 256;
}
// Thin D512 tiles at 8 columns split DV across the column's np warps (G4b).
static constexpr __host__ __device__ bool llmp_fattn_dv_split(const int DV, const int ncols, const int cols_per_warp, const int np) {
    return LLMP_FATTN_VKQ_F32 && cols_per_warp == 8 && np > 1 && DV == 512 && ncols == 8;
}
// The DV split's scratch (the group maxima, then the P tiles): one static
// allocation for every instantiation of the KV iteration in a kernel, as all
// of them ask for the same size.
template <int nfloats>
static __device__ __forceinline__ float * llmp_fattn_dv_scratch() {
    __shared__ float scratch[nfloats];
    return scratch;
}
""")

# iter: the split's constants.
sub("""    const int k_VKQ_0 = kb0 * nbatch_fa;
#if defined(TURING_MMA_AVAILABLE)
    T_C_KQ KQ_C[""", """    const int k_VKQ_0 = kb0 * nbatch_fa;
    constexpr bool dv_split = llmp_fattn_dv_split(DV, ncols, cols_per_warp, np) && !V_is_K_view; // not MLA's shared K/V
    constexpr int  dv_rows  = dv_split ? DV/np : DVp; // DV rows this warp accumulates
    // The maxima (nwarps x 8 floats), then each group's P tiles (half2, one float each).
    constexpr int  llmp_dv_scratch_floats = nwarps*cols_per_warp + (nwarps/np)*(nbatch_fa/16)*2*32;
    static_assert(!dv_split || (nstages <= 1 && DV % (np*16) == 0), "bad DV split");
#if defined(TURING_MMA_AVAILABLE)
    T_C_KQ KQ_C[""")

# iter: one running maximum for the column group.
sub("""        // Values per KQ column are spread across 8 threads:
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
#pragma unroll
            for (int offset = 16; offset >= 4; offset >>= 1) {
                KQ_max_new[col] = fmaxf(KQ_max_new[col], __shfl_xor_sync(0xFFFFFFFF, KQ_max_new[col], offset, warp_size));
            }
        }
""", """        // Values per KQ column are spread across 8 threads:
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
#pragma unroll
            for (int offset = 16; offset >= 4; offset >>= 1) {
                KQ_max_new[col] = fmaxf(KQ_max_new[col], __shfl_xor_sync(0xFFFFFFFF, KQ_max_new[col], offset, warp_size));
            }
        }
        if constexpr (dv_split) {
            // The group's warps hold disjoint keys: take one maximum (G4b).
            float * llmp_dv_max = llmp_fattn_dv_scratch<llmp_dv_scratch_floats>();
            if (threadIdx.x < 4) {
#pragma unroll
                for (int col = 0; col < cols_per_thread; ++col) {
                    llmp_dv_max[threadIdx.y*cols_per_warp + 2*threadIdx.x + col] = KQ_max_new[col];
                }
            }
            __syncthreads();
            const int g0 = (threadIdx.y/np)*np;
#pragma unroll
            for (int col = 0; col < cols_per_thread; ++col) {
                float m = llmp_dv_max[g0*cols_per_warp + 2*(threadIdx.x % 4) + col];
#pragma unroll
                for (int ip = 1; ip < np; ++ip) {
                    m = fmaxf(m, llmp_dv_max[(g0 + ip)*cols_per_warp + 2*(threadIdx.x % 4) + col]);
                }
                KQ_max_new[col] = m;
            }
        }
""")

# iter: the rescale covers this warp's rows only (the first occurrence; the sinks' rescale
# in process_tile runs after the gather, over all of DV).
sub("""                for (int i = 0; i < DVp/T_C_VKQ::I; ++i) {
#pragma unroll
                    for (int l = 0; l < T_C_VKQ::ne; ++l) {
                        VKQ_C[i].x[l] *= KQ_max_scale[(l % 2) * (cols_per_thread - 1)];""",
    """                for (int i = 0; i < dv_rows/T_C_VKQ::I; ++i) {
#pragma unroll
                    for (int l = 0; l < T_C_VKQ::ne; ++l) {
                        VKQ_C[i].x[l] *= KQ_max_scale[(l % 2) * (cols_per_thread - 1)];""", first_only=True)

# iter: publish P, read the group's P for all keys.
sub("""    if constexpr (nstages > 1) {
        static_assert(!use_sparse, "sparse gather not implemented for multi-stage loading");
        static_assert(!V_is_K_view, "K data reuse not implemented multi-stage loading");""",
    """    constexpr int dv_chunks = nbatch_fa/(2*T_B_VKQ::J); // 16-key P tiles in the KV tile
    T_B_VKQ B_all[dv_split ? dv_chunks : 1];
    if constexpr (dv_split) {
        half2 * llmp_dv_P = (half2 *) (llmp_fattn_dv_scratch<llmp_dv_scratch_floats>() + nwarps*cols_per_warp);
        static_assert(nwarps*cols_per_warp + (nwarps/np)*dv_chunks*T_B_VKQ::ne*32 <= llmp_dv_scratch_floats, "DV split scratch too small");
        const int g = threadIdx.y/np;
        const int p = threadIdx.y%np;
#pragma unroll
        for (int k = 0; k < nbatch_fa/(np*2*T_B_VKQ::J); ++k) {
#pragma unroll
            for (int e = 0; e < T_B_VKQ::ne; ++e) {
                llmp_dv_P[((g*dv_chunks + k*np + p)*T_B_VKQ::ne + e)*32 + threadIdx.x] = B[k].x[e];
            }
        }
        __syncthreads();
#pragma unroll
        for (int kc = 0; kc < dv_chunks; ++kc) {
#pragma unroll
            for (int e = 0; e < T_B_VKQ::ne; ++e) {
                B_all[kc].x[e] = llmp_dv_P[((g*dv_chunks + kc)*T_B_VKQ::ne + e)*32 + threadIdx.x];
            }
        }
    }

    if constexpr (nstages > 1) {
        static_assert(!use_sparse, "sparse gather not implemented for multi-stage loading");
        static_assert(!V_is_K_view, "K data reuse not implemented multi-stage loading");""")

# iter: the P.V products over this warp's DV rows and every key of the tile.
sub("""#if defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
#pragma unroll
        for (int i_VKQ_0 = i0_start; i_VKQ_0 < i0_stop; i_VKQ_0 += T_A_VKQ::I) {""",
    """#if defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
        if constexpr (dv_split) {
#pragma unroll
            for (int li = 0; li < dv_rows/T_A_VKQ::I; ++li) {
                const int i_VKQ_0 = (threadIdx.y % np)*dv_rows + li*T_A_VKQ::I;
                if (i_VKQ_0 < i0_start || i_VKQ_0 >= i0_stop) {
                    continue;
                }
#pragma unroll
                for (int kc = 0; kc < dv_chunks; ++kc) {
                    T_A_VKQ A; // Transposed in SRAM but not in registers, gets transposed on load.
                    load_ldmatrix_trans_swizzled<stride_tile_V>(A, tile_V, tile_V_offset_i + 2*(kc*T_A_VKQ::J)*stride_tile_V + (i_VKQ_0 - i0_start)/2);
                    mma(VKQ_C[li], A, B_all[kc]);
                }
            }
        } else {
#pragma unroll
        for (int i_VKQ_0 = i0_start; i_VKQ_0 < i0_stop; i_VKQ_0 += T_A_VKQ::I) {""")
sub("""                }
            }
        }
#else // Volta
        constexpr int i0_stride = 2*T_C_VKQ::J;""", """                }
            }
        }
        }
#else // Volta
        constexpr int i0_stride = 2*T_C_VKQ::J;""")

# process_tile: gather the slices into the group's first warp before the row sums and sinks.
sub("""    // Finally, sum up partial KQ rowsums.
    {""", """    if constexpr (llmp_fattn_dv_split(DV, ncols, cols_per_warp, np) && !V_is_K_view) {
        // G4b: each warp holds DV/np rows of its group's accumulators. Gather them
        // into the group's first two warps (the F16 head and its remainder); the
        // others contribute zeros to the combine.
        constexpr int dv_rows = DV/np;
        float * llmp_dv_buf = ((float *) tile_Q) + (threadIdx.y/np)*(cols_per_warp*DV);
        __syncthreads();
#pragma unroll
        for (int li = 0; li < dv_rows/T_C_VKQ::I; ++li) {
#pragma unroll
            for (int l = 0; l < T_C_VKQ::ne; ++l) {
                llmp_dv_buf[T_C_VKQ::get_j(l)*DV + (threadIdx.y % np)*dv_rows + li*T_C_VKQ::I + T_C_VKQ::get_i(l)] = VKQ_C[li].x[l];
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < DV/T_C_VKQ::I; ++t) {
#pragma unroll
            for (int l = 0; l < T_C_VKQ::ne; ++l) {
                // The combine stores each warp's sums as F16 before adding them in F32: give the
                // first warp the F16 value of the sum and the second its remainder, so the two
                // roundings lose only the remainder's (about eps^2 of the sum), not a full eps.
                const float full = llmp_dv_buf[T_C_VKQ::get_j(l)*DV + t*T_C_VKQ::I + T_C_VKQ::get_i(l)];
                const float head = __half2float(__float2half(full));
                VKQ_C[t].x[l] = threadIdx.y % np == 0 ? head : threadIdx.y % np == 1 ? full - head : 0.0f;
            }
        }
        __syncthreads();
    }

    // Finally, sum up partial KQ rowsums.
    {""")

open(path, "w").write(s)
print("split", path)
