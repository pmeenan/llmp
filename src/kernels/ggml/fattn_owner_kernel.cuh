// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// GGML's outer stream-K controller selects independent owner roots. The
// optional bounded variant clamps aligned nonempty ranges and emits original
// neutral fixup data for absent partitions. Tile processing, query conversion,
// MMA/softmax/reduction and fixups use pinned helpers. Common capped instances
// opt into the shared post-MMA policy; qualified instances keep its default false.
#pragma once

#include <type_traits>

#include "kernels/ggml/fattn_owner_range.cuh"
#pragma clang system_header

namespace llmp_fattn_owner {
struct OwnerBases {
  const char* k[4];
  const char* v[4];
};
static_assert(sizeof(OwnerBases) == 64);
struct BoundedOwnerBases : OwnerBases {
  int cells[4];
};
static_assert(sizeof(BoundedOwnerBases) == 80);
template <bool Bounded>
using OwnerRootBases = std::conditional_t<Bounded, BoundedOwnerBases, OwnerBases>;
// clang-format off
// A wholly absent logical partition has the exact original all-masked
// contribution. Never invoke process_tile: it preloads one tile unconditionally.
// Layout is the unchanged upstream first/second metadata banks and numerator bank.
template<int DV, int ncols1, int ncols2, bool needs_fixup, bool is_fixup>
static __device__ __forceinline__ void empty_owner_tile(
        float2 * dstk, float2 * meta, const uint3 ne01, int ne02, int gqa_ratio,
        int jt, int zt_gqa) {
    constexpr int ncols = ncols1*ncols2;
    const int tid = threadIdx.y*32 + threadIdx.x;
    const int threads = blockDim.y*32;
    if constexpr (needs_fixup || is_fixup) {
        const int bank = is_fixup ? gridDim.x : 0;
        for (int col = tid; col < ncols; col += threads) {
            meta[(bank + blockIdx.x)*ncols + col] = make_float2(-FLT_MAX/2.0f, 0.0f);
        }
    }
    for (int index = tid; index < ncols*(DV/2); index += threads) {
        const int col = index/(DV/2), k = index%(DV/2);
        if constexpr (is_fixup) {
            meta[gridDim.x*(2*ncols) + blockIdx.x*(ncols*(DV/2)) + index] = make_float2(0.0f, 0.0f);
        } else {
            const int j = col/ncols2, c = col%ncols2;
            if (jt*ncols1 + j < int(ne01.z) && zt_gqa*ncols2 + c < gqa_ratio) {
                dstk[((jt*ncols1 + j)*ne02 + c)*(DV/2) + k] = make_float2(0.0f, 0.0f);
            }
        }
    }
}

template<int DKQ, int DV, int ncols1, int ncols2, int nwarps,
         bool use_logit_softcap, bool V_is_K_view, bool use_sparse,
         bool needs_fixup, bool is_fixup, bool Bounded, bool Common = false>
static __device__ __forceinline__ void process_owner_tile(
        const float2 * Q, const half2 * K, const half2 * V, const half * mask,
        const int32_t * indices, const float * sinks, float2 * dst, float2 * meta,
        float scale, float slope, float softcap, uint3 ne01, int ne02, int gqa_ratio,
        int ne11, int stride_Q1, int stride_Q2, int stride_K, int stride_V,
        int stride_mask, int jt, int zt_gqa, int kb0_start, int kb0_stop, int actual_tiles,
        int kb0_max = -1) {
    if constexpr (Bounded) {
        static_assert(!Bounded || Common ||
                      (((DKQ == 256 && DV == 256 && ncols1 == 4 && ncols2 == 2) ||
                        (DKQ == 512 && DV == 512 && ncols1 == 1 && ncols2 == 8 && !use_logit_softcap)) &&
                       !V_is_K_view && !use_sparse),
                      "bounded roots require the common or single-column MMA kernel");
        // Bound only absent physical storage; keep original KV_max/all-invisible
        // mask behavior when the initial tile is inside the real root.
        if (kb0_start >= actual_tiles) {
            empty_owner_tile<DV, ncols1, ncols2, needs_fixup, is_fixup>
                (dst, meta, ne01, ne02, gqa_ratio, jt, zt_gqa);
            return;
        }
        kb0_stop = min(kb0_stop, actual_tiles);
    }
    const int eff_max = kb0_max >= 0 ? kb0_max : kb0_stop;
    flash_attn_ext_f16_process_tile<DKQ, DV, ncols1, ncols2, nwarps,
        use_logit_softcap, /*bias_indexed=*/false, V_is_K_view, use_sparse, needs_fixup, is_fixup, half2, half2, Common && use_logit_softcap>
        (Q, K, V, mask, indices, sinks, dst, meta, scale, slope, softcap,
         ne01, ne02, gqa_ratio, ne11, stride_Q1, stride_Q2, stride_K, stride_V,
         stride_mask, fattn_bias_indexed{}, jt, zt_gqa, kb0_start, kb0_stop, eff_max);
}
// clang-format on
// clang-format off
template<int DKQ, int DV, int ncols1, int ncols2, bool use_logit_softcap, bool V_is_K_view, bool use_sparse, bool Bounded = false, bool Common = false>
__launch_bounds__(ggml_cuda_fattn_mma_get_nthreads(DKQ, DV, ncols1*ncols2), ggml_cuda_fattn_mma_get_occupancy(DKQ, DV, ncols1*ncols2))
static __global__ void flash_attn_owner_f16(
        const char * Q_ptr,
        const OwnerRootBases<Bounded> bases,
        const char * mask_ptr,
        const char * sinks_ptr,
        const int  * KV_max_ptr,
        float      * dst_ptr,
        float2     * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t nb31, const int32_t nb32, const int64_t nb33) {
    ggml_cuda_pdl_sync(); // TODO optimize placement
#if defined(FLASH_ATTN_AVAILABLE) && (defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE))
    const char * GGML_CUDA_RESTRICT Q              = Q_ptr;
    GGML_UNUSED_VARS(nb13, nb23);
    const char * GGML_CUDA_RESTRICT mask           = mask_ptr;
    const char * GGML_CUDA_RESTRICT sinks          = sinks_ptr;
    const int  * GGML_CUDA_RESTRICT KV_max         = KV_max_ptr;
    const int  * GGML_CUDA_RESTRICT sparse_indices = use_sparse ? KV_max_ptr : nullptr;
    float      * GGML_CUDA_RESTRICT dst            = dst_ptr;
    float2     * GGML_CUDA_RESTRICT dst_meta       = dst_meta_ptr;

    // Skip unused kernel variants for faster compilation:
    if (use_logit_softcap && !(DKQ == 128 || DKQ == 256 || DKQ == 512)) {
        NO_DEVICE_CODE;
        return;
    }
    constexpr bool common192 = Common && ncols2 == 1 && (DV == 128 || DV == 192) &&
        (ncols1 == 8 || ncols1 == 32);
    if (DKQ == 192 && ncols2 != 8 && ncols2 != 16 && !common192) {
        NO_DEVICE_CODE;
        return;
    }

    if (!ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, ncols1, ncols2) && use_sparse) {
        NO_DEVICE_CODE;
        return;
    }
#ifdef VOLTA_MMA_AVAILABLE
    if (ncols1*ncols2 < 32) {
        NO_DEVICE_CODE;
        return;
    }
#endif // VOLTA_MMA_AVAILABLE

#if __CUDA_ARCH__ == GGML_CUDA_CC_TURING
    if (ncols1*ncols2 > 32) {
        NO_DEVICE_CODE;
        return;
    }
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_TURING

#if defined(AMD_WMMA_AVAILABLE)
    if (ncols1*ncols2 < 16 || ncols2 == 1 || DKQ > 256) {
        NO_DEVICE_CODE;
        return;
    }
#endif // defined(AMD_WMMA_AVAILABLE)

#if defined(AMD_MFMA_AVAILABLE)
    if (ncols1*ncols2 < 16 || DKQ > 256) {
        NO_DEVICE_CODE;
        return;
    }
#endif // defined(AMD_MFMA_AVAILABLE)

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int ncols     = ncols1 * ncols2;
    constexpr int nbatch_fa = ggml_cuda_fattn_mma_get_nbatch_fa(DKQ, DV, ncols);
    constexpr int nthreads  = ggml_cuda_fattn_mma_get_nthreads(DKQ, DV, ncols);
    constexpr int nwarps    = nthreads / warp_size;

    const int gqa_ratio = ne02 / ne12; // With grouped query attention there are > 1 Q matrices per K, V matrix.

    const int stride_Q1   = nb01 / sizeof(float2);
    const int stride_Q2   = nb02 / sizeof(float2);
    const int stride_K    = nb11 / sizeof(half2);
    const int stride_mask = nb31 / sizeof(half);

    const int stride_V = V_is_K_view ? stride_K : nb21 / sizeof(half2);

    const int iter_k     = (ne11      + (nbatch_fa - 1)) / nbatch_fa;
    const int iter_j     = (ne01.z    + (ncols1    - 1)) / ncols1;
    const int iter_z_gqa = (gqa_ratio + (ncols2    - 1)) / ncols2;

    if (use_sparse) {
        KV_max = KV_max_ptr + int64_t(iter_j)*ne33*ne11;
    }
    // The owner pre-pass (fattn_owner_range.cuh) packs each (owner, query
    // tile)'s first and last visible KV batch into KV_max's int: a block
    // starts at the first live batch and stops after the last. Hidden cells
    // add exp(-inf) = 0 to every sum, so a block whose whole share is hidden
    // contributes the all-masked partial (empty_owner_tile), except the
    // block that writes dst with sinks, which scores one hidden batch so its
    // sink term is kept (below). A row with no visible cell and no sinks is
    // 0 now (it was 0/0).

    // kbc == k block continuous, current index in continuous ijk space.
    int       kbc      = int64_t(blockIdx.x + 0)*(iter_k*iter_j*iter_z_gqa*ne12*ne03) / gridDim.x;
    const int kbc_stop = int64_t(blockIdx.x + 1)*(iter_k*iter_j*iter_z_gqa*ne12*ne03) / gridDim.x;

    // If the seams of 2 CUDA blocks fall within an output tile their results need to be combined.
    // For this we need to track both the block that starts the tile (needs_fixup) and the block that finishes the tile (is_fixup).
    // In the most general case >2 seams can fall into the same tile.

    // kb0 == k start index when in the output tile.
    int kb0_start = kbc % iter_k;
    int kb0_stop  = min(iter_k, kb0_start + kbc_stop - kbc);

    constexpr bool rotate = !Bounded && !use_sparse &&
        ggml_cuda_fattn_mma_get_nstages(DKQ, DV, ncols1, ncols2, use_sparse) > 1;
    const int kbc0     = kbc;
    int       kbc_tile = kbc;
    if (rotate && kb0_start != 0) {
        const int64_t nkbc    = int64_t(iter_k)*iter_j*iter_z_gqa*ne12*ne03;
        const int64_t b_first = ((kbc - kb0_start + 1)*int64_t(gridDim.x) - 1) / nkbc;
        kbc_tile = b_first*nkbc / gridDim.x;
    }

    while (kbc < kbc_stop && kb0_stop == iter_k) {
        // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
        const int sequence =  kbc /(iter_k*iter_j*iter_z_gqa*ne12);
        int actual_tiles = iter_k;
        if constexpr (Bounded) actual_tiles = bases.cells[sequence]/nbatch_fa;
        const int z_KV     = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence)/(iter_k*iter_j*iter_z_gqa);
        const int zt_gqa   = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV)/(iter_k*iter_j);
        const int jt       = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV - iter_k*iter_j * zt_gqa) / iter_k;

        const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

        const float2 * Q_f2   = (const float2 *) (Q + nb03*sequence + nb02*zt_Q);
        const half2  * K_h2   = (const half2  *) (bases.k[sequence] + nb12*z_KV);
        const half   * mask_h = ncols2 == 1 && !mask ? nullptr :
            (const half *) (mask + nb33*(sequence % ne33));
        float2       * dstk   = ((float2 *) dst) + (sequence*ne01.z*ne02 + zt_Q) * (DV/2);

        const half2 * V_h2 = V_is_K_view ? K_h2 : (const half2 *) (bases.v[sequence] + nb22*z_KV);
        const float * sinks_f = sinks ? (const float *) sinks + zt_Q : nullptr;
        const int32_t * indices = use_sparse ? sparse_indices + (int64_t(sequence % ne33)*iter_j + jt)*ne11 : nullptr;

        const float slope = ncols2 == 1 ? get_alibi_slope(max_bias, zt_Q, n_head_log2, m0, m1) : 1.0f;

        int kb0_begin = kb0_start;
        int kb0_end = kb0_stop;
        int kb0_max = -1;
        if (use_sparse) {
            kb0_end = min(kb0_end, (KV_max[(sequence % ne33)*iter_j + jt] + nbatch_fa - 1) / nbatch_fa);
        } else if (KV_max) {
            const int range = KV_max[sequence*iter_j + jt];
            const int r_start = OwnerRangeStart(range);
            const int r_end   = OwnerRangeEnd(range);
            if (rotate && r_start == 0 && r_end > 0) {
                kb0_begin = (kbc - kbc_tile) % iter_k;
                kb0_end   = kb0_begin + kb0_stop - kb0_start;
                kb0_max   = r_end;
            } else {
                kb0_end   = min(kb0_end, r_end);
                kb0_begin = max(kb0_begin, r_start);
            }
        } else if (rotate) {
            kb0_begin = (kbc - kbc_tile) % iter_k;
            kb0_end   = kb0_begin + kb0_stop - kb0_start;
            kb0_max   = iter_k;
        }
        constexpr bool is_fixup = false; // All but (potentially) the last iterations write their data to dst rather than the fixup buffer.
        // The block that writes dst adds the sinks in its last iteration (process_tile, !is_fixup):
        // with its share hidden (a dst-writing block's hidden share lies past the visible end, so
        // its own first batch is hidden) it still scores that one batch (exp(-inf) = 0 plus the
        // sinks) rather than the empty partial, which carries no sink term.
        if (sinks_f && kb0_begin >= kb0_end) {
            kb0_begin = kb0_start;
            kb0_end   = kb0_start + 1;
            kb0_max   = -1;
        }
        if (kb0_start == 0) {
            constexpr bool needs_fixup = false; // CUDA block is working on an entire tile.
            if (kb0_begin >= kb0_end) {
                empty_owner_tile<DV, ncols1, ncols2, needs_fixup, is_fixup>(dstk, dst_meta, ne01, ne02, gqa_ratio, jt, zt_gqa);
            } else {
            process_owner_tile<DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, use_sparse, needs_fixup, is_fixup, Bounded, Common>
                (Q_f2, K_h2, V_h2, mask_h, indices, sinks_f, dstk, dst_meta, scale, slope, logit_softcap,
                 ne01, ne02, gqa_ratio, ne11, stride_Q1, stride_Q2, stride_K, stride_V, stride_mask, jt, zt_gqa, kb0_begin, kb0_end, actual_tiles, kb0_max);
            }
        } else {
            constexpr bool needs_fixup = true; // CUDA block is missing the beginning of a tile.
            if (kb0_begin >= kb0_end) {
                empty_owner_tile<DV, ncols1, ncols2, needs_fixup, is_fixup>(dstk, dst_meta, ne01, ne02, gqa_ratio, jt, zt_gqa);
            } else {
            process_owner_tile<DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, use_sparse, needs_fixup, is_fixup, Bounded, Common>
                (Q_f2, K_h2, V_h2, mask_h, indices, sinks_f, dstk, dst_meta, scale, slope, logit_softcap,
                 ne01, ne02, gqa_ratio, ne11, stride_Q1, stride_Q2, stride_K, stride_V, stride_mask, jt, zt_gqa, kb0_begin, kb0_end, actual_tiles, kb0_max);
            }
        }

        kbc += iter_k;
        kbc -= kbc % iter_k;
        kbc_tile = kbc0;

        kb0_start = 0;
        kb0_stop  = min(iter_k, kbc_stop - kbc);
    }

    if (kbc >= kbc_stop) {
        return;
    }

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index.
    const int sequence =  kbc /(iter_k*iter_j*iter_z_gqa*ne12);
    int actual_tiles = iter_k;
    if constexpr (Bounded) actual_tiles = bases.cells[sequence]/nbatch_fa;
    const int z_KV     = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence)/(iter_k*iter_j*iter_z_gqa);
    const int zt_gqa   = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV)/(iter_k*iter_j);
    const int jt       = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV - iter_k*iter_j * zt_gqa) / iter_k;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    const float2 * Q_f2   = (const float2 *) (Q + nb03*sequence + nb02*zt_Q);
    const half2  * K_h2   = (const half2  *) (bases.k[sequence] + nb12*z_KV);
    const half   * mask_h = ncols2 == 1 && !mask ? nullptr :
        (const half *) (mask + nb33*(sequence % ne33));
    float2       * dstk   = ((float2 *) dst) + (sequence*ne01.z*ne02 + zt_Q) * (DV/2);

    const half2 * V_h2 = V_is_K_view ? K_h2 : (const half2 *) (bases.v[sequence] + nb22*z_KV);
    const float * sinks_f = sinks ? (const float *) sinks + zt_Q : nullptr;
    const int32_t * indices = use_sparse ? sparse_indices + (int64_t(sequence % ne33)*iter_j + jt)*ne11 : nullptr;

    const float slope = ncols2 == 1 ? get_alibi_slope(max_bias, zt_Q, n_head_log2, m0, m1) : 1.0f;

    int kb0_begin = kb0_start;
    int kb0_end = kb0_stop;
    int kb0_max = -1;
    if (use_sparse) {
        kb0_end = min(kb0_end, (KV_max[(sequence % ne33)*iter_j + jt] + nbatch_fa - 1) / nbatch_fa);
    } else if (KV_max) {
        const int range = KV_max[sequence*iter_j + jt];
        const int r_start = OwnerRangeStart(range);
        const int r_end   = OwnerRangeEnd(range);
        if (rotate && r_start == 0 && r_end > 0) {
            kb0_begin = (kbc - kbc_tile) % iter_k;
            kb0_end   = kb0_begin + kb0_stop - kb0_start;
            kb0_max   = r_end;
        } else {
            kb0_end   = min(kb0_end, r_end);
            kb0_begin = max(kb0_begin, r_start);
        }
    } else if (rotate) {
        kb0_begin = (kbc - kbc_tile) % iter_k;
        kb0_end   = kb0_begin + kb0_stop - kb0_start;
        kb0_max   = iter_k;
    }

    constexpr bool is_fixup = true; // Last index writes its data to fixup buffer to avoid data races with other blocks.
    constexpr bool needs_fixup = false;
    if (kb0_begin >= kb0_end) {
        empty_owner_tile<DV, ncols1, ncols2, needs_fixup, is_fixup>(dstk, dst_meta, ne01, ne02, gqa_ratio, jt, zt_gqa);
        return;
    }
    process_owner_tile<DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, use_sparse, needs_fixup, is_fixup, Bounded, Common>
        (Q_f2, K_h2, V_h2, mask_h, indices, sinks_f, dstk, dst_meta, scale, slope, logit_softcap,
         ne01, ne02, gqa_ratio, ne11, stride_Q1, stride_Q2, stride_K, stride_V, stride_mask, jt, zt_gqa, kb0_begin, kb0_end, actual_tiles, kb0_max);
#else
    GGML_UNUSED_VARS(Q_ptr, bases, mask_ptr, sinks_ptr, KV_max_ptr, dst_ptr, dst_meta_ptr, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03,
              nb01, nb02, nb03,
        ne10, ne11, ne12, ne13,
              nb11, nb12, nb13,
              nb21, nb22, nb23,
              ne31, ne32, ne33,
              nb31, nb32, nb33);
    NO_DEVICE_CODE;
#endif // defined(FLASH_ATTN_AVAILABLE) && (defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE))
}

// clang-format on
}  // namespace llmp_fattn_owner
