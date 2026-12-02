// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Blackwell sm_121a 2-CTA/SM cp.async-pipelined INT8 (m16n8k32.s8.s8.s32) MMA
// GEMM for GGUF Q4_K and Q8_0 (q4k_q80_int8_mma.cuh).
//
// Reads GGML's raw on-disk block_q4_K (144 B = 9 x 16 B, naturally 16 B
// aligned) and block_q8_0 (34 B, staged via 16 B aligned cp.async.cg chunks)
// weights alongside GGML's 144 B (9 x 16 B) block_q8_1_mmq activations,
// keeping SMEM <= 48 KiB and registers <= 128/thread for 2 CTAs/SM (16
// warps/SM) on GB10.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "common.cuh"
#include "kernels/ggml/q4k_q80_int8_mma.cuh"
#include "unary.cuh"

namespace llmp::kernels::ggml {
namespace {

constexpr int kQ4KBlockBytes = sizeof(block_q4_K);    // 144 B = 9 x 16 B
constexpr int kQ80BlockBytes = sizeof(block_q8_0);    // 34 B
constexpr int kColYBytes = sizeof(block_q8_1_mmq);    // 144 B = 9 x 16 B

static_assert(kQ4KBlockBytes == 144);
static_assert(kQ80BlockBytes == 34);
static_assert(kColYBytes == 144);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

constexpr int kColYU4 = kColYBytes / 16;   // 9
constexpr int kColYU32 = kColYBytes / 4;   // 36
constexpr int kQ4KU4 = kQ4KBlockBytes / 16;  // 9
constexpr int kQ4KU32 = kQ4KBlockBytes / 4;  // 36

__device__ __forceinline__ void CpAsyncCg16(void* smem_ptr, const void* gmem_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr)
               : "memory");
}

__device__ __forceinline__ void CpAsyncCg16Partial(void* smem_ptr, const void* gmem_ptr,
                                                   int src_bytes) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr), "l"(gmem_ptr),
               "r"(src_bytes)
               : "memory");
}

__device__ __forceinline__ void CpAsyncCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kPending>
__device__ __forceinline__ void CpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}

__device__ __forceinline__ void MmaS8S8S32Zero(int32_t d[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                               uint32_t a3, uint32_t b0, uint32_t b1) {
  const int32_t zero = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(zero));
}

__device__ __forceinline__ uint32_t LoadUnalignedU32(const uint32_t* row_u32, uint32_t byte_off) {
  const uint32_t w = byte_off >> 2;
  const uint32_t bit_shift = (byte_off & 3U) << 3;
  const uint32_t lo = row_u32[w];
  const uint32_t hi = row_u32[w + 1];
  return __funnelshift_r(lo, hi, bit_shift);
}

// Unpacks 4 6-bit scales (ksc=0,1) or 4 6-bit mins (ksc=2,3) from block_q4_K::scales[12].
__device__ __forceinline__ uint32_t UnpackQ4KScales(uint32_t s0, uint32_t s1, uint32_t s2,
                                                    int ksc) {
  if (ksc == 0) {
    return s0 & 0x3F3F3F3FU;
  }
  if (ksc == 1) {
    return (s2 & 0x0F0F0F0FU) | ((s0 >> 2) & 0x30303030U);
  }
  if (ksc == 2) {
    return s1 & 0x3F3F3F3FU;
  }
  return ((s2 >> 4) & 0x0F0F0F0FU) | ((s1 >> 2) & 0x30303030U);
}

// Shared epilogue for dense / batched-head / MoE, supporting optional residual
// add, fused gate+up GLU, and fused GLU -> block_q8_1_mmq write-back.
template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kMTiles, int kNTiles,
          bool kIds, bool kGlu>
__device__ __forceinline__ void WriteEpilogue(
    const float acc[kMTiles][kNTiles][4], uint8_t* smem_raw, const int32_t* ids_dst_s,
    float* __restrict__ dst_plane, const float* __restrict__ add_plane, void* __restrict__ q8_dst,
    int q8_dst_layout, ggml_glu_op glu_op, float glu_limit, int row_base_global, int valid_rows,
    int col_low, int col_diff, int64_t ncols_dst, int64_t stride_col_dst, int64_t stride_col_add,
    int tid, int warp_id, int lane, int warp_m, int warp_n) {
  constexpr int kWarpM = kBM / kWarpsM;
  constexpr int kWarpN = kBN / kWarpsN;
  const int g = lane >> 2;
  const int l = lane & 3;
  const int warp_row0 = warp_m * kWarpM;
  const int warp_col0 = warp_n * kWarpN;

  if constexpr (!kGlu) {
#pragma unroll
    for (int n = 0; n < kNTiles; ++n) {
      const int j0 = warp_col0 + n * 8 + l * 2;
      const int j1 = j0 + 1;
      const int64_t out_col0 = kIds ? (j0 < col_diff ? ids_dst_s[j0] : 0) : (col_low + j0);
      const int64_t out_col1 = kIds ? (j1 < col_diff ? ids_dst_s[j1] : 0) : (col_low + j1);
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const int r0 = warp_row0 + m * 16 + g;
        const int r8 = r0 + 8;
        const int gr0 = row_base_global + r0;
        const int gr8 = row_base_global + r8;
        if (j0 < col_diff) {
          if (r0 < valid_rows) {
            float v = acc[m][n][0];
            if (add_plane != nullptr) v += add_plane[out_col0 * stride_col_add + gr0];
            dst_plane[out_col0 * stride_col_dst + gr0] = v;
          }
          if (r8 < valid_rows) {
            float v = acc[m][n][2];
            if (add_plane != nullptr) v += add_plane[out_col0 * stride_col_add + gr8];
            dst_plane[out_col0 * stride_col_dst + gr8] = v;
          }
        }
        if (j1 < col_diff) {
          if (r0 < valid_rows) {
            float v = acc[m][n][1];
            if (add_plane != nullptr) v += add_plane[out_col1 * stride_col_add + gr0];
            dst_plane[out_col1 * stride_col_dst + gr0] = v;
          }
          if (r8 < valid_rows) {
            float v = acc[m][n][3];
            if (add_plane != nullptr) v += add_plane[out_col1 * stride_col_add + gr8];
            dst_plane[out_col1 * stride_col_dst + gr8] = v;
          }
        }
      }
    }
  } else {
    // kGlu == true: rows 0..kOutRows-1 are `up`, rows kOutRows..kBM-1 are `gate`.
    constexpr int kOutRows = kBM / 2;
    constexpr int kStageLd = kOutRows + 4;  // bank-conflict-free
    float* const stage_up = reinterpret_cast<float*>(smem_raw);
    float* const stage_gate = stage_up + static_cast<size_t>(kBN) * kStageLd;

    __syncthreads();
#pragma unroll
    for (int n = 0; n < kNTiles; ++n) {
      const int j0 = warp_col0 + n * 8 + l * 2;
      const int j1 = j0 + 1;
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const int r0 = warp_row0 + m * 16 + g;
        const int r8 = r0 + 8;
        float* const dst_buf0 = (r0 < kOutRows) ? stage_up : stage_gate;
        const int lr0 = r0 & (kOutRows - 1);
        float* const dst_buf8 = (r8 < kOutRows) ? stage_up : stage_gate;
        const int lr8 = r8 & (kOutRows - 1);
        if (j0 < col_diff) {
          dst_buf0[j0 * kStageLd + lr0] = acc[m][n][0];
          dst_buf8[j0 * kStageLd + lr8] = acc[m][n][2];
        }
        if (j1 < col_diff) {
          dst_buf0[j1 * kStageLd + lr0] = acc[m][n][1];
          dst_buf8[j1 * kStageLd + lr8] = acc[m][n][3];
        }
      }
    }
    __syncthreads();

    if (q8_dst != nullptr) {
      // Quantize each column's kOutRows features into block_q8_1_mmq (D4, DS4, or D2S6).
      block_q8_1_mmq* const q8_blocks = static_cast<block_q8_1_mmq*>(q8_dst);
      if constexpr (kOutRows == 64) {
        // Each 16-lane half-warp quantizes one column's 64 features (4 floats/lane),
        // matching mmq.cuh's exact D4 / DS4 / D2S6 layout.
        const int half = lane >> 4;         // 0..1
        const int lane_in_half = lane & 15;  // 0..15
        const int hw_id = warp_id * 2 + half;
        constexpr int kHalfWarps = (kNumThreads / 32) * 2;
        const int i = lane_in_half * 4;
        const int feature = row_base_global + i;
        const int k_block = feature / QK8_1_MMQ;
        const int iqs = feature % QK8_1_MMQ;
        for (int j0 = 0; j0 < kBN; j0 += kHalfWarps) {
          const int j = j0 + hw_id;
          const bool active = j < col_diff;
          float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          if (active) {
            const float4 up4 = *reinterpret_cast<const float4*>(stage_up + j * kStageLd + i);
            const float4 gt4 = *reinterpret_cast<const float4*>(stage_gate + j * kStageLd + i);
            xi.x = ggml_cuda_op_glu_single(glu_op, gt4.x, up4.x, glu_limit);
            xi.y = ggml_cuda_op_glu_single(glu_op, gt4.y, up4.y, glu_limit);
            xi.z = ggml_cuda_op_glu_single(glu_op, gt4.z, up4.z, glu_limit);
            xi.w = ggml_cuda_op_glu_single(glu_op, gt4.w, up4.w, glu_limit);
          }
          float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
          if (q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
#pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
              amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, offset, 32));
            }
          } else {
#pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
              amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, offset, 32));
            }
          }
          const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
          char4 q;
          q.x = static_cast<signed char>(roundf(xi.x * d_inv));
          q.y = static_cast<signed char>(roundf(xi.y * d_inv));
          q.z = static_cast<signed char>(roundf(xi.z * d_inv));
          q.w = static_cast<signed char>(roundf(xi.w * d_inv));
          const float d = amax > 0.0f ? (1.0f / d_inv) : 0.0f;
          float s = 0.0f;
          if (q8_dst_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
            int sum_q = static_cast<int>(q.x) + static_cast<int>(q.y) + static_cast<int>(q.z) +
                        static_cast<int>(q.w);
            if (q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
#pragma unroll
              for (int offset = 2; offset > 0; offset >>= 1) {
                sum_q += __shfl_xor_sync(0xFFFFFFFFU, sum_q, offset, 32);
              }
            } else {
#pragma unroll
              for (int offset = 4; offset > 0; offset >>= 1) {
                sum_q += __shfl_xor_sync(0xFFFFFFFFU, sum_q, offset, 32);
              }
            }
            s = d * static_cast<float>(sum_q);
          }
          if (active) {
            const int64_t ib = static_cast<int64_t>(k_block) * ncols_dst + col_low + j;
            reinterpret_cast<char4*>(q8_blocks[ib].qs)[iqs / 4] = q;
            if (q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
              if (iqs % 16 == 0 && iqs < 96) {
                q8_blocks[ib].d2s6[2 + iqs / 16] = __float2half(s);
                if (iqs % 64 == 0) {
                  q8_blocks[ib].d2s6[iqs / 64] = __float2half(d);
                }
              }
            } else if (iqs % 32 == 0) {
              if (q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                q8_blocks[ib].ds4[iqs / 32] = make_half2(d, s);
              } else {
                q8_blocks[ib].d4[iqs / 32] = d;
              }
            }
          }
        }
      } else {
        // kOutRows == 32: each 8-lane quarter-warp quantizes 32 features (D4 or DS4).
        const int quarter = lane >> 3;
        const int lane_in_q = lane & 7;
        const int q_id = warp_id * 4 + quarter;
        constexpr int kQuartersPerBlock = (kNumThreads / 32) * 4;
        const int i = lane_in_q * 4;
        const int feature = row_base_global + i;
        const int k_block = feature / QK8_1_MMQ;
        const int iqs = feature % QK8_1_MMQ;
        for (int j0 = 0; j0 < kBN; j0 += kQuartersPerBlock) {
          const int j = j0 + q_id;
          const bool active = j < col_diff;
          float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          if (active) {
            const float4 up4 = *reinterpret_cast<const float4*>(stage_up + j * kStageLd + i);
            const float4 gt4 = *reinterpret_cast<const float4*>(stage_gate + j * kStageLd + i);
            xi.x = ggml_cuda_op_glu_single(glu_op, gt4.x, up4.x, glu_limit);
            xi.y = ggml_cuda_op_glu_single(glu_op, gt4.y, up4.y, glu_limit);
            xi.z = ggml_cuda_op_glu_single(glu_op, gt4.z, up4.z, glu_limit);
            xi.w = ggml_cuda_op_glu_single(glu_op, gt4.w, up4.w, glu_limit);
          }
          float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
#pragma unroll
          for (int offset = 4; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, offset, 32));
          }
          const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
          char4 q;
          q.x = static_cast<signed char>(roundf(xi.x * d_inv));
          q.y = static_cast<signed char>(roundf(xi.y * d_inv));
          q.z = static_cast<signed char>(roundf(xi.z * d_inv));
          q.w = static_cast<signed char>(roundf(xi.w * d_inv));
          const float d = amax > 0.0f ? (1.0f / d_inv) : 0.0f;
          float s = 0.0f;
          if (q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
            int sum_q = static_cast<int>(q.x) + static_cast<int>(q.y) + static_cast<int>(q.z) +
                        static_cast<int>(q.w);
#pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
              sum_q += __shfl_xor_sync(0xFFFFFFFFU, sum_q, offset, 32);
            }
            s = d * static_cast<float>(sum_q);
          }
          if (active) {
            const int64_t ib = static_cast<int64_t>(k_block) * ncols_dst + col_low + j;
            reinterpret_cast<char4*>(q8_blocks[ib].qs)[iqs / 4] = q;
            if (lane_in_q == 0) {
              if (q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                q8_blocks[ib].ds4[iqs / 32] = make_half2(d, s);
              } else {
                q8_blocks[ib].d4[iqs / 32] = d;
              }
            }
          }
        }
      }
    } else {
      constexpr int kTotalOut = kBN * kOutRows;
#pragma unroll
      for (int idx = tid; idx < kTotalOut; idx += kNumThreads) {
        const int j = idx / kOutRows;
        const int r = idx % kOutRows;
        if (j < col_diff && r < valid_rows) {
          const float up_v = stage_up[j * kStageLd + r];
          const float gt_v = stage_gate[j * kStageLd + r];
          const float act = ggml_cuda_op_glu_single(glu_op, gt_v, up_v, glu_limit);
          const int64_t out_col = kIds ? ids_dst_s[j] : (col_low + j);
          dst_plane[out_col * stride_col_dst + row_base_global + r] = act;
        }
      }
    }
  }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

// ---------------------------------------------------------------------------
// Q4_K kernel: BK_X=256 (1 block_q4_K = 144 B/row), BK_Y=128 (144 B/col).
// 2 stages of X + 3 stages of Y (1 __syncthreads() per 128 K-elements):
//   - BM=64, BN<=64, 256 thr: <= 45 KiB SMEM -> 2 CTAs/SM (16 warps/SM)
//   - BM=128, BN=128, 512 thr: 90 KiB SMEM -> 1 CTA/SM (16 warps/SM), 2x AI
// ---------------------------------------------------------------------------
template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStagesY,
          int kMinBlocks, bool kIds, bool kGlu>
__launch_bounds__(kNumThreads, kMinBlocks) __global__
    void Q4KInt8MmaKernel(const char* __restrict__ x, const char* __restrict__ x_gate,
                          const int* __restrict__ y, const int32_t* __restrict__ ids_dst,
                          const ggml_cuda_mm_id_tile_spec* __restrict__ tile_spec,
                          float* __restrict__ dst, const float* __restrict__ add,
                          void* __restrict__ q8_dst, int q8_dst_layout, ggml_glu_op glu_op,
                          float glu_limit, int nrows_x, int ncols_dst, int blocks_per_row,
                          int64_t stride_row_x, int64_t stride_channel_x, int64_t stride_sample_x,
                          int64_t ncols_y, int64_t stride_channel_y, int64_t stride_sample_y,
                          int64_t stride_col_dst, int64_t stride_channel_dst,
                          int64_t stride_sample_dst, int64_t stride_col_add,
                          int64_t stride_channel_add, int64_t stride_sample_add, int nchannels_y,
                          int channel_ratio, int sample_ratio, int m_tiles, int n_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr int kStagesX = 2;
  static_assert(kWarpsM * kWarpsN == kNumThreads / 32);
  constexpr int kWarpM = kBM / kWarpsM;
  constexpr int kWarpN = kBN / kWarpsN;
  constexpr int kMTiles = kWarpM / 16;
  constexpr int kNTiles = kWarpN / 8;

  extern __shared__ uint8_t smem_raw[];
  constexpr size_t kStageXBytes = static_cast<size_t>(kBM) * kQ4KBlockBytes;  // 9 KiB
  constexpr size_t kStageYBytes = static_cast<size_t>(kBN) * kColYBytes;      // 2.25..18 KiB
  uint8_t* const smem_x_base = smem_raw;
  uint8_t* const smem_y_base = smem_x_base + kStagesX * kStageXBytes;
  int32_t* const ids_dst_s =
      kIds ? reinterpret_cast<int32_t*>(smem_y_base + kStagesY * kStageYBytes) : nullptr;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / kWarpsN;
  const int warp_n = warp_id % kWarpsN;

  int it = 0;
  int col_low = 0;
  int col_diff = 0;
  int64_t base_block_x = 0;
  const int* y_plane = y;
  float* dst_plane = dst;
  const float* add_plane = add;

  if constexpr (kIds) {
    const ggml_cuda_mm_id_tile_spec tile = tile_spec[blockIdx.y];
    col_low = tile.col_low;
    col_diff = tile.col_high - tile.col_low;
    if (col_diff <= 0) {
      return;
    }
    if (tid < kBN) {
      ids_dst_s[tid] = tid < col_diff ? ids_dst[col_low + tid] : 0;
    }
    it = static_cast<int>(blockIdx.x);
    base_block_x = static_cast<int64_t>(tile.expert) * stride_channel_x +
                   static_cast<int64_t>(it * kOutRows) * stride_row_x;
  } else {
    constexpr int kGroupN = 8;
    const int linear = static_cast<int>(blockIdx.x);
    const int group_size = m_tiles * kGroupN;
    const int group_idx = linear / group_size;
    const int first_n = group_idx * kGroupN;
    const int width_n = min(kGroupN, n_tiles - first_n);
    const int in_group = linear - group_idx * group_size;
    const int nt = first_n + (in_group % width_n);
    it = in_group / width_n;

    col_low = nt * kBN;
    col_diff = min(kBN, ncols_dst - col_low);
    if (col_diff <= 0) {
      return;
    }
    const int plane = static_cast<int>(blockIdx.y);
    const int ch_y = plane % nchannels_y;
    const int sp_y = plane / nchannels_y;
    const int ch_x = ch_y / channel_ratio;
    const int sp_x = sp_y / sample_ratio;
    base_block_x = static_cast<int64_t>(sp_x) * stride_sample_x +
                   static_cast<int64_t>(ch_x) * stride_channel_x +
                   static_cast<int64_t>(it * kOutRows) * stride_row_x;
    y_plane = y + static_cast<int64_t>(sp_y) * stride_sample_y +
              static_cast<int64_t>(ch_y) * stride_channel_y;
    dst_plane = dst + static_cast<int64_t>(sp_y) * stride_sample_dst +
                static_cast<int64_t>(ch_y) * stride_channel_dst;
    add_plane = add != nullptr ? add + static_cast<int64_t>(sp_y) * stride_sample_add +
                                     static_cast<int64_t>(ch_y) * stride_channel_add
                               : nullptr;
  }

  const int row_base_global = it * kOutRows;
  const int valid_rows = min(kOutRows, nrows_x - row_base_global);

  constexpr int kTotalXU4 = kBM * kQ4KU4;
  auto issue_x = [&](int x_stage, int x_buf) {
    uint4* const sx_u4 =
        reinterpret_cast<uint4*>(smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes);
#pragma unroll
    for (int idx = tid; idx < kTotalXU4; idx += kNumThreads) {
      const int r = idx / kQ4KU4;
      const int v = idx % kQ4KU4;
      const int local_r = kGlu ? (r & (kOutRows - 1)) : r;
      if (local_r < valid_rows) {
        const char* src_ptr = (kGlu && r >= kOutRows) ? x_gate : x;
        const int64_t blk = base_block_x + static_cast<int64_t>(local_r) * stride_row_x + x_stage;
        const uint4* gx_u4 = reinterpret_cast<const uint4*>(src_ptr + blk * kQ4KBlockBytes);
        CpAsyncCg16(&sx_u4[idx], &gx_u4[v]);
      }
    }
  };

  auto issue_y = [&](int y_stage, int y_buf) {
    uint4* const sy_u4 =
        reinterpret_cast<uint4*>(smem_y_base + static_cast<size_t>(y_buf) * kStageYBytes);
    const uint4* const gy_u4 =
        reinterpret_cast<const uint4*>(y_plane) +
        (static_cast<int64_t>(y_stage) * ncols_y + col_low) * kColYU4;
    constexpr int kTotalYU4 = kBN * kColYU4;
#pragma unroll
    for (int idx = tid; idx < kTotalYU4; idx += kNumThreads) {
      const int c = idx / kColYU4;
      if (c < col_diff) {
        CpAsyncCg16(&sy_u4[idx], &gy_u4[idx]);
      } else {
        CpAsyncCg16Partial(&sy_u4[idx], gy_u4, 0);
      }
    }
  };

  float acc[kMTiles][kNTiles][4];
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
#pragma unroll
    for (int n = 0; n < kNTiles; ++n) {
      acc[m][n][0] = 0.0f;
      acc[m][n][1] = 0.0f;
      acc[m][n][2] = 0.0f;
      acc[m][n][3] = 0.0f;
    }
  }

  const int g = lane >> 2;
  const int l = lane & 3;
  const int warp_row0 = warp_m * kWarpM;
  const int warp_col0 = warp_n * kWarpN;

  auto compute_half = [&](const uint32_t* sx_u32, const uint32_t* sy_u32, int half) {
    // Load scales/mins for this half (4 sub-blocks) for each m-tile.
    // Match GGML's half2 scale*dm arithmetic (ggml_cuda_mmq_load_tiles_q4_K).
    half2 dm0_h[kMTiles], dm8_h[kMTiles];
    uint32_t sc0[kMTiles], mn0[kMTiles], sc8[kMTiles], mn8[kMTiles];
#pragma unroll
    for (int m = 0; m < kMTiles; ++m) {
      const int r0 = warp_row0 + m * 16 + g;
      const int r8 = r0 + 8;
      const uint32_t* row0 = sx_u32 + static_cast<size_t>(r0) * kQ4KU32;
      const uint32_t* row8 = sx_u32 + static_cast<size_t>(r8) * kQ4KU32;
      dm0_h[m] = __hmul2(*reinterpret_cast<const half2*>(&row0[0]), make_half2(1.0f, -1.0f));
      dm8_h[m] = __hmul2(*reinterpret_cast<const half2*>(&row8[0]), make_half2(1.0f, -1.0f));
      sc0[m] = UnpackQ4KScales(row0[1], row0[2], row0[3], half);
      mn0[m] = UnpackQ4KScales(row0[1], row0[2], row0[3], half + 2);
      sc8[m] = UnpackQ4KScales(row8[1], row8[2], row8[3], half);
      mn8[m] = UnpackQ4KScales(row8[1], row8[2], row8[3], half + 2);
    }

    // Two pairs of 32-element sub-blocks per 128-element half.
#pragma unroll
    for (int p_local = 0; p_local < 2; ++p_local) {
      const int p = half * 2 + p_local;
      const uint32_t qs_off = 4U + static_cast<uint32_t>(p * 8 + l);
      uint32_t q0_lo[kMTiles], q0_hi[kMTiles], q8_lo[kMTiles], q8_hi[kMTiles];
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const int r0 = warp_row0 + m * 16 + g;
        const int r8 = r0 + 8;
        const uint32_t* row0 = sx_u32 + static_cast<size_t>(r0) * kQ4KU32;
        const uint32_t* row8 = sx_u32 + static_cast<size_t>(r8) * kQ4KU32;
        q0_lo[m] = row0[qs_off];
        q0_hi[m] = row0[qs_off + 4U];
        q8_lo[m] = row8[qs_off];
        q8_hi[m] = row8[qs_off + 4U];
      }

      // Sub-block 0 (low nibbles) and Sub-block 1 (high nibbles) of the pair.
#pragma unroll
      for (int nib = 0; nib < 2; ++nib) {
        const int kb = p_local * 2 + nib;
        const int shift = kb * 8;
        uint32_t a0[kMTiles], a1[kMTiles], a2[kMTiles], a3[kMTiles];
        float2 dm0_f[kMTiles], dm8_f[kMTiles];
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
          if (nib == 0) {
            a0[m] = q0_lo[m] & 0x0F0F0F0FU;
            a1[m] = q8_lo[m] & 0x0F0F0F0FU;
            a2[m] = q0_hi[m] & 0x0F0F0F0FU;
            a3[m] = q8_hi[m] & 0x0F0F0F0FU;
          } else {
            a0[m] = (q0_lo[m] >> 4) & 0x0F0F0F0FU;
            a1[m] = (q8_lo[m] >> 4) & 0x0F0F0F0FU;
            a2[m] = (q0_hi[m] >> 4) & 0x0F0F0F0FU;
            a3[m] = (q8_hi[m] >> 4) & 0x0F0F0F0FU;
          }
          const half2 sm0 = make_half2(static_cast<float>((sc0[m] >> shift) & 0xFFU),
                                       static_cast<float>((mn0[m] >> shift) & 0xFFU));
          const half2 sm8 = make_half2(static_cast<float>((sc8[m] >> shift) & 0xFFU),
                                       static_cast<float>((mn8[m] >> shift) & 0xFFU));
          dm0_f[m] = __half22float2(__hmul2(dm0_h[m], sm0));
          dm8_f[m] = __half22float2(__hmul2(dm8_h[m], sm8));
        }

        const uint32_t y_qs_off = 4U + static_cast<uint32_t>(kb * 8 + l);
#pragma unroll
        for (int n = 0; n < kNTiles; ++n) {
          const int col_b = warp_col0 + n * 8 + g;
          const uint32_t* col_b_u32 = sy_u32 + static_cast<size_t>(col_b) * kColYU32;
          const uint32_t b0 = col_b_u32[y_qs_off];
          const uint32_t b1 = col_b_u32[y_qs_off + 4U];

          const int c0 = warp_col0 + n * 8 + l * 2;
          const float2 y_ds0 =
              __half22float2(*reinterpret_cast<const half2*>(&sy_u32[c0 * kColYU32 + kb]));
          const float2 y_ds1 =
              __half22float2(*reinterpret_cast<const half2*>(&sy_u32[(c0 + 1) * kColYU32 + kb]));

          int32_t c[kMTiles][4];
#pragma unroll
          for (int m = 0; m < kMTiles; ++m) {
            MmaS8S8S32Zero(c[m], a0[m], a1[m], a2[m], a3[m], b0, b1);
          }
#pragma unroll
          for (int m = 0; m < kMTiles; ++m) {
            acc[m][n][0] = fmaf(static_cast<float>(c[m][0]), dm0_f[m].x * y_ds0.x,
                                fmaf(dm0_f[m].y, y_ds0.y, acc[m][n][0]));
            acc[m][n][1] = fmaf(static_cast<float>(c[m][1]), dm0_f[m].x * y_ds1.x,
                                fmaf(dm0_f[m].y, y_ds1.y, acc[m][n][1]));
            acc[m][n][2] = fmaf(static_cast<float>(c[m][2]), dm8_f[m].x * y_ds0.x,
                                fmaf(dm8_f[m].y, y_ds0.y, acc[m][n][2]));
            acc[m][n][3] = fmaf(static_cast<float>(c[m][3]), dm8_f[m].x * y_ds1.x,
                                fmaf(dm8_f[m].y, y_ds1.y, acc[m][n][3]));
          }
        }
      }
    }
  };

  if constexpr (kStagesY == 3) {
    // 2 stages of X + 3 stages of Y: 1 __syncthreads() per 128 K-elements!
    issue_x(0, 0);
    issue_y(0, 0);
    CpAsyncCommit();
    issue_y(1, 1);
    CpAsyncCommit();

    int y_buf0 = 0;
    int y_buf1 = 1;
    int y_buf2 = 2;
    for (int x_stage = 0; x_stage < blocks_per_row; ++x_stage) {
      const int x_buf = x_stage & 1;
      const bool has_next_x = (x_stage + 1) < blocks_per_row;

      CpAsyncWait<1>();
      __syncthreads();

      const uint32_t* const sx =
          reinterpret_cast<const uint32_t*>(smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes);
      const uint32_t* const sy0 =
          reinterpret_cast<const uint32_t*>(smem_y_base + static_cast<size_t>(y_buf0) * kStageYBytes);
      compute_half(sx, sy0, 0);

      if (has_next_x) {
        issue_x(x_stage + 1, x_buf ^ 1);
        issue_y((x_stage + 1) * 2, y_buf2);
        CpAsyncCommit();
        CpAsyncWait<1>();
      } else {
        CpAsyncWait<0>();
      }
      __syncthreads();

      const uint32_t* const sy1 =
          reinterpret_cast<const uint32_t*>(smem_y_base + static_cast<size_t>(y_buf1) * kStageYBytes);
      compute_half(sx, sy1, 1);

      if (has_next_x) {
        issue_y((x_stage + 1) * 2 + 1, y_buf0);
        CpAsyncCommit();
      }

      // Rotate Y buffers: next iter uses (y_buf2, y_buf0, y_buf1).
      const int old0 = y_buf0;
      y_buf0 = y_buf2;
      y_buf2 = y_buf1;
      y_buf1 = old0;
    }
  } else {
    // 2 stages of X + 2 stages of Y (for kBN == 128).
    issue_x(0, 0);
    issue_y(0, 0);
    CpAsyncCommit();

    for (int x_stage = 0; x_stage < blocks_per_row; ++x_stage) {
      const int x_buf = x_stage & 1;
      const bool has_next_x = (x_stage + 1) < blocks_per_row;

      issue_y(x_stage * 2 + 1, 1);
      CpAsyncCommit();
      CpAsyncWait<1>();
      __syncthreads();

      const uint32_t* const sx =
          reinterpret_cast<const uint32_t*>(smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes);
      const uint32_t* const sy0 = reinterpret_cast<const uint32_t*>(smem_y_base);
      compute_half(sx, sy0, 0);

      __syncthreads();
      if (has_next_x) {
        issue_x(x_stage + 1, x_buf ^ 1);
        issue_y((x_stage + 1) * 2, 0);
        CpAsyncCommit();
        CpAsyncWait<1>();
      } else {
        CpAsyncWait<0>();
      }
      __syncthreads();

      const uint32_t* const sy1 =
          reinterpret_cast<const uint32_t*>(smem_y_base + kStageYBytes);
      compute_half(sx, sy1, 1);
      __syncthreads();
    }
  }

  WriteEpilogue<kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kMTiles, kNTiles, kIds, kGlu>(
      acc, smem_raw, ids_dst_s, dst_plane, add_plane, q8_dst, q8_dst_layout, glu_op, glu_limit,
      row_base_global, valid_rows, col_low, col_diff, ncols_dst, stride_col_dst, stride_col_add,
      tid, warp_id, lane, warp_m, warp_n);
#else
  GGML_UNUSED_VARS(x, x_gate, y, ids_dst, tile_spec, dst, add, q8_dst, q8_dst_layout, glu_op,
                   glu_limit, nrows_x, ncols_dst, blocks_per_row, stride_row_x, stride_channel_x,
                   stride_sample_x, ncols_y, stride_channel_y, stride_sample_y, stride_col_dst,
                   stride_channel_dst, stride_sample_dst, stride_col_add, stride_channel_add,
                   stride_sample_add, nchannels_y, channel_ratio, sample_ratio, m_tiles, n_tiles);
#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
}

// ---------------------------------------------------------------------------
// Q8_0 kernel: BK=128 (4 blocks = 136 B/row in 176 B bank-conflict-free SMEM):
//   - BM=64, BN<=64, 256 thr: <= 40 KiB SMEM -> 2 CTAs/SM (16 warps/SM)
//   - BM=128, BN=128, 512 thr: 80 KiB SMEM -> 1 CTA/SM (16 warps/SM), 2x AI
// ---------------------------------------------------------------------------
template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStages, int kMinBlocks,
          bool kIds, bool kGlu>
__launch_bounds__(kNumThreads, kMinBlocks) __global__
    void Q80Int8MmaKernel(const char* __restrict__ x, const char* __restrict__ x_gate,
                          const int* __restrict__ y, const int32_t* __restrict__ ids_dst,
                          const ggml_cuda_mm_id_tile_spec* __restrict__ tile_spec,
                          float* __restrict__ dst, const float* __restrict__ add,
                          void* __restrict__ q8_dst, int q8_dst_layout, ggml_glu_op glu_op,
                          float glu_limit, int nrows_x, int ncols_dst, int blocks_per_row,
                          int64_t stride_row_x, int64_t stride_channel_x, int64_t stride_sample_x,
                          int64_t total_x_bytes, int64_t ncols_y, int64_t stride_channel_y,
                          int64_t stride_sample_y, int64_t stride_col_dst,
                          int64_t stride_channel_dst, int64_t stride_sample_dst,
                          int64_t stride_col_add, int64_t stride_channel_add,
                          int64_t stride_sample_add, int nchannels_y, int channel_ratio,
                          int sample_ratio, int m_tiles, int n_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr int kBlocksPerBK = 4;  // 128 K-elements
  constexpr int kRowXBytes = 176;  // 11 x 16 B (44 u32 -> 0 SMEM bank conflicts); shift+136 <= 150
  static_assert(kWarpsM * kWarpsN == kNumThreads / 32);
  constexpr int kWarpM = kBM / kWarpsM;
  constexpr int kWarpN = kBN / kWarpsN;
  constexpr int kMTiles = kWarpM / 16;
  constexpr int kNTiles = kWarpN / 8;

  extern __shared__ uint8_t smem_raw[];
  constexpr size_t kStageXBytes = static_cast<size_t>(kBM) * kRowXBytes;  // 10 KiB
  constexpr size_t kStageYBytes = static_cast<size_t>(kBN) * kColYBytes;  // 2.25..18 KiB
  uint8_t* const smem_x_base = smem_raw;
  uint8_t* const smem_y_base = smem_x_base + kStages * kStageXBytes;
  int32_t* const ids_dst_s =
      kIds ? reinterpret_cast<int32_t*>(smem_y_base + kStages * kStageYBytes) : nullptr;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / kWarpsN;
  const int warp_n = warp_id % kWarpsN;

  int it = 0;
  int col_low = 0;
  int col_diff = 0;
  int64_t base_block_x = 0;
  const int* y_plane = y;
  float* dst_plane = dst;
  const float* add_plane = add;

  if constexpr (kIds) {
    const ggml_cuda_mm_id_tile_spec tile = tile_spec[blockIdx.y];
    col_low = tile.col_low;
    col_diff = tile.col_high - tile.col_low;
    if (col_diff <= 0) {
      return;
    }
    if (tid < kBN) {
      ids_dst_s[tid] = tid < col_diff ? ids_dst[col_low + tid] : 0;
    }
    it = static_cast<int>(blockIdx.x);
    base_block_x = static_cast<int64_t>(tile.expert) * stride_channel_x +
                   static_cast<int64_t>(it * kOutRows) * stride_row_x;
  } else {
    constexpr int kGroupN = 8;
    const int linear = static_cast<int>(blockIdx.x);
    const int group_size = m_tiles * kGroupN;
    const int group_idx = linear / group_size;
    const int first_n = group_idx * kGroupN;
    const int width_n = min(kGroupN, n_tiles - first_n);
    const int in_group = linear - group_idx * group_size;
    const int nt = first_n + (in_group % width_n);
    it = in_group / width_n;

    col_low = nt * kBN;
    col_diff = min(kBN, ncols_dst - col_low);
    if (col_diff <= 0) {
      return;
    }
    const int plane = static_cast<int>(blockIdx.y);
    const int ch_y = plane % nchannels_y;
    const int sp_y = plane / nchannels_y;
    const int ch_x = ch_y / channel_ratio;
    const int sp_x = sp_y / sample_ratio;
    base_block_x = static_cast<int64_t>(sp_x) * stride_sample_x +
                   static_cast<int64_t>(ch_x) * stride_channel_x +
                   static_cast<int64_t>(it * kOutRows) * stride_row_x;
    y_plane = y + static_cast<int64_t>(sp_y) * stride_sample_y +
              static_cast<int64_t>(ch_y) * stride_channel_y;
    dst_plane = dst + static_cast<int64_t>(sp_y) * stride_sample_dst +
                static_cast<int64_t>(ch_y) * stride_channel_dst;
    add_plane = add != nullptr ? add + static_cast<int64_t>(sp_y) * stride_sample_add +
                                     static_cast<int64_t>(ch_y) * stride_channel_add
                               : nullptr;
  }

  const int row_base_global = it * kOutRows;
  const int valid_rows = min(kOutRows, nrows_x - row_base_global);
  const int num_k_stages = (blocks_per_row + kBlocksPerBK - 1) / kBlocksPerBK;

  // kBM rows x 10 active uint4s (11th uint4 is bank-conflict padding).
  constexpr int kActiveXU4 = 10;
  constexpr int kTotalXU4 = kBM * kActiveXU4;
  auto issue_stage = [&](int k_stage, int buf_idx) {
    const int kb0 = k_stage * kBlocksPerBK;
    uint8_t* const sx = smem_x_base + static_cast<size_t>(buf_idx) * kStageXBytes;
    uint4* const sy_u4 =
        reinterpret_cast<uint4*>(smem_y_base + static_cast<size_t>(buf_idx) * kStageYBytes);

#pragma unroll
    for (int idx = tid; idx < kTotalXU4; idx += kNumThreads) {
      const int r = idx / kActiveXU4;
      const int v = idx % kActiveXU4;
      const int local_r = kGlu ? (r & (kOutRows - 1)) : r;
      if (local_r < valid_rows) {
        const char* src_ptr = (kGlu && r >= kOutRows) ? x_gate : x;
        const int64_t row_blk = base_block_x + static_cast<int64_t>(local_r) * stride_row_x;
        const int64_t g_off = (row_blk + kb0) * kQ80BlockBytes;
        const uint32_t shift = static_cast<uint32_t>(g_off & 15LL);
        if (v < 9 || shift > 8U) {
          const int64_t g_addr = (g_off & ~15LL) + static_cast<int64_t>(v) * 16LL;
          uint8_t* dst_s = sx + static_cast<size_t>(r) * kRowXBytes + static_cast<size_t>(v) * 16;
          if (g_addr + 16LL <= total_x_bytes) {
            CpAsyncCg16(dst_s, src_ptr + g_addr);
          } else if (g_addr < total_x_bytes) {
            CpAsyncCg16Partial(dst_s, src_ptr + g_addr, static_cast<int>(total_x_bytes - g_addr));
          }
        }
      }
    }

    const uint4* const gy_u4 =
        reinterpret_cast<const uint4*>(y_plane) +
        (static_cast<int64_t>(k_stage) * ncols_y + col_low) * kColYU4;
    constexpr int kTotalYU4 = kBN * kColYU4;
#pragma unroll
    for (int idx = tid; idx < kTotalYU4; idx += kNumThreads) {
      const int c = idx / kColYU4;
      if (c < col_diff) {
        CpAsyncCg16(&sy_u4[idx], &gy_u4[idx]);
      } else {
        CpAsyncCg16Partial(&sy_u4[idx], gy_u4, 0);
      }
    }
    CpAsyncCommit();
  };

  const int preload = min(kStages - 1, num_k_stages);
  for (int s = 0; s < preload; ++s) {
    issue_stage(s, s);
  }

  float acc[kMTiles][kNTiles][4];
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
#pragma unroll
    for (int n = 0; n < kNTiles; ++n) {
      acc[m][n][0] = 0.0f;
      acc[m][n][1] = 0.0f;
      acc[m][n][2] = 0.0f;
      acc[m][n][3] = 0.0f;
    }
  }

  const int g = lane >> 2;
  const int l = lane & 3;
  const int warp_row0 = warp_m * kWarpM;
  const int warp_col0 = warp_n * kWarpN;

  uint32_t row_off_mod16_0[kMTiles];
  uint32_t row_off_mod16_8[kMTiles];
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
    const int r0 = warp_row0 + m * 16 + g;
    const int r8 = r0 + 8;
    const int lr0 = kGlu ? (r0 & (kOutRows - 1)) : r0;
    const int lr8 = kGlu ? (r8 & (kOutRows - 1)) : r8;
    row_off_mod16_0[m] = static_cast<uint32_t>(
        ((base_block_x + static_cast<int64_t>(lr0) * stride_row_x) * kQ80BlockBytes) & 15LL);
    row_off_mod16_8[m] = static_cast<uint32_t>(
        ((base_block_x + static_cast<int64_t>(lr8) * stride_row_x) * kQ80BlockBytes) & 15LL);
  }

  for (int k_stage = 0; k_stage < num_k_stages; ++k_stage) {
    const int next_stage = k_stage + (kStages - 1);
    if (next_stage < num_k_stages) {
      issue_stage(next_stage, next_stage % kStages);
      CpAsyncWait<kStages - 1>();
    } else {
      CpAsyncWait<0>();
    }
    __syncthreads();

    const int buf = k_stage % kStages;
    const uint8_t* const sx = smem_x_base + static_cast<size_t>(buf) * kStageXBytes;
    const uint32_t* const sy_u32 =
        reinterpret_cast<const uint32_t*>(smem_y_base + static_cast<size_t>(buf) * kStageYBytes);

    const int kb0 = k_stage * kBlocksPerBK;
    const uint32_t kb0_off_mod16 = static_cast<uint32_t>((kb0 * kQ80BlockBytes) & 15);

    auto run_kb = [&](int kb) {
      const uint32_t kb_bytes = static_cast<uint32_t>(kb * kQ80BlockBytes);
      uint32_t a0[kMTiles], a1[kMTiles], a2[kMTiles], a3[kMTiles];
      float dA0[kMTiles], dA8[kMTiles];
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const int r0 = warp_row0 + m * 16 + g;
        const int r8 = r0 + 8;
        const uint32_t sh0 = (row_off_mod16_0[m] + kb0_off_mod16) & 15U;
        const uint32_t sh8 = (row_off_mod16_8[m] + kb0_off_mod16) & 15U;
        const uint8_t* const row0_b = sx + static_cast<size_t>(r0) * kRowXBytes;
        const uint8_t* const row8_b = sx + static_cast<size_t>(r8) * kRowXBytes;
        const uint32_t* const row0_u32 = reinterpret_cast<const uint32_t*>(row0_b);
        const uint32_t* const row8_u32 = reinterpret_cast<const uint32_t*>(row8_b);
        const uint32_t off0 = sh0 + kb_bytes;
        const uint32_t off8 = sh8 + kb_bytes;
        dA0[m] = __half2float(*reinterpret_cast<const half*>(row0_b + off0));
        dA8[m] = __half2float(*reinterpret_cast<const half*>(row8_b + off8));
        const uint32_t qs_l = 2U + static_cast<uint32_t>(l * 4);
        a0[m] = LoadUnalignedU32(row0_u32, off0 + qs_l);
        a1[m] = LoadUnalignedU32(row8_u32, off8 + qs_l);
        a2[m] = LoadUnalignedU32(row0_u32, off0 + qs_l + 16U);
        a3[m] = LoadUnalignedU32(row8_u32, off8 + qs_l + 16U);
      }

      const uint32_t y_qs_off = 4U + static_cast<uint32_t>(kb * 8 + l);
#pragma unroll
      for (int n = 0; n < kNTiles; ++n) {
        const int col_b = warp_col0 + n * 8 + g;
        const uint32_t* col_b_u32 = sy_u32 + static_cast<size_t>(col_b) * kColYU32;
        const uint32_t b0 = col_b_u32[y_qs_off];
        const uint32_t b1 = col_b_u32[y_qs_off + 4U];

        const int c0 = warp_col0 + n * 8 + l * 2;
        const float dB0 = *reinterpret_cast<const float*>(&sy_u32[c0 * kColYU32 + kb]);
        const float dB1 = *reinterpret_cast<const float*>(&sy_u32[(c0 + 1) * kColYU32 + kb]);

        int32_t c[kMTiles][4];
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
          MmaS8S8S32Zero(c[m], a0[m], a1[m], a2[m], a3[m], b0, b1);
        }
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
          acc[m][n][0] = fmaf(static_cast<float>(c[m][0]), dA0[m] * dB0, acc[m][n][0]);
          acc[m][n][1] = fmaf(static_cast<float>(c[m][1]), dA0[m] * dB1, acc[m][n][1]);
          acc[m][n][2] = fmaf(static_cast<float>(c[m][2]), dA8[m] * dB0, acc[m][n][2]);
          acc[m][n][3] = fmaf(static_cast<float>(c[m][3]), dA8[m] * dB1, acc[m][n][3]);
        }
      }
    };

    if (kb0 + kBlocksPerBK <= blocks_per_row) {
#pragma unroll
      for (int kb = 0; kb < kBlocksPerBK; ++kb) {
        run_kb(kb);
      }
    } else {
      const int active_kb = blocks_per_row - kb0;
      for (int kb = 0; kb < active_kb; ++kb) {
        run_kb(kb);
      }
    }
    __syncthreads();
  }

  WriteEpilogue<kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kMTiles, kNTiles, kIds, kGlu>(
      acc, smem_raw, ids_dst_s, dst_plane, add_plane, q8_dst, q8_dst_layout, glu_op, glu_limit,
      row_base_global, valid_rows, col_low, col_diff, ncols_dst, stride_col_dst, stride_col_add,
      tid, warp_id, lane, warp_m, warp_n);
#else
  GGML_UNUSED_VARS(x, x_gate, y, ids_dst, tile_spec, dst, add, q8_dst, q8_dst_layout, glu_op,
                   glu_limit, nrows_x, ncols_dst, blocks_per_row, stride_row_x, stride_channel_x,
                   stride_sample_x, total_x_bytes, ncols_y, stride_channel_y, stride_sample_y,
                   stride_col_dst, stride_channel_dst, stride_sample_dst, stride_col_add,
                   stride_channel_add, stride_sample_add, nchannels_y, channel_ratio, sample_ratio,
                   m_tiles, n_tiles);
#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
}

template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStagesY,
          int kMinBlocks, bool kIds, bool kGlu>
cudaError_t DispatchQ4K(const mmq_args& args, cudaStream_t stream) {
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr int kStagesX = 2;
  constexpr size_t kMainSmem = kStagesX * static_cast<size_t>(kBM) * kQ4KBlockBytes +
                               kStagesY * static_cast<size_t>(kBN) * kColYBytes +
                               (kIds ? static_cast<size_t>(kBN) * sizeof(int32_t) : 0);
  constexpr size_t kGluSmem =
      kGlu ? (2 * static_cast<size_t>(kBN) * (kOutRows + 4) * sizeof(float)) : 0;
  constexpr size_t kSmemBytes = kMainSmem > kGluSmem ? kMainSmem : kGluSmem;

  auto kernel = Q4KInt8MmaKernel<kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kStagesY, kMinBlocks,
                                 kIds, kGlu>;
  if (kSmemBytes > 48 * 1024) {
    cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(kSmemBytes));
    if (err != cudaSuccess) return err;
  }

  const int blocks_per_row = static_cast<int>(args.ncols_x / QK_K);
  const int m_tiles = static_cast<int>((args.nrows_x + kOutRows - 1) / kOutRows);
  const int n_tiles = static_cast<int>((args.ncols_dst + kBN - 1) / kBN);
  const int channel_ratio = static_cast<int>(args.nchannels_y / args.nchannels_x);
  const int sample_ratio = static_cast<int>(args.nsamples_y / args.nsamples_x);
  const dim3 grid =
      kIds ? dim3(static_cast<unsigned>(m_tiles), static_cast<unsigned>(args.ntj), 1)
           : dim3(static_cast<unsigned>(m_tiles * n_tiles),
                  static_cast<unsigned>(args.nchannels_y * args.nsamples_y), 1);

  kernel<<<grid, kNumThreads, kSmemBytes, stream>>>(
      args.x, static_cast<const char*>(args.fusion.gate), args.y, args.ids_dst, args.tile_spec,
      args.dst, args.add, args.q8_dst, args.q8_dst_layout, args.fusion.glu_op,
      args.fusion.glu_limit, static_cast<int>(args.nrows_x), static_cast<int>(args.ncols_dst),
      blocks_per_row, args.stride_row_x, args.stride_channel_x, args.stride_sample_x, args.ncols_y,
      args.stride_channel_y, args.stride_sample_y, args.nrows_dst, args.stride_channel_dst,
      args.stride_sample_dst, args.stride_col_add, args.stride_channel_add, args.stride_sample_add,
      static_cast<int>(args.nchannels_y), channel_ratio, sample_ratio, m_tiles, n_tiles);
  return cudaGetLastError();
}

template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStages, int kMinBlocks,
          bool kIds, bool kGlu>
cudaError_t DispatchQ80(const mmq_args& args, cudaStream_t stream) {
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr size_t kMainSmem = kStages * (static_cast<size_t>(kBM) * 176 +
                                          static_cast<size_t>(kBN) * kColYBytes) +
                               (kIds ? static_cast<size_t>(kBN) * sizeof(int32_t) : 0);
  constexpr size_t kGluSmem =
      kGlu ? (2 * static_cast<size_t>(kBN) * (kOutRows + 4) * sizeof(float)) : 0;
  constexpr size_t kSmemBytes = kMainSmem > kGluSmem ? kMainSmem : kGluSmem;

  auto kernel = Q80Int8MmaKernel<kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kStages, kMinBlocks,
                                 kIds, kGlu>;
  if (kSmemBytes > 48 * 1024) {
    cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(kSmemBytes));
    if (err != cudaSuccess) return err;
  }

  const int blocks_per_row = static_cast<int>(args.ncols_x / QK8_0);
  const int m_tiles = static_cast<int>((args.nrows_x + kOutRows - 1) / kOutRows);
  const int n_tiles = static_cast<int>((args.ncols_dst + kBN - 1) / kBN);
  const int channel_ratio = static_cast<int>(args.nchannels_y / args.nchannels_x);
  const int sample_ratio = static_cast<int>(args.nsamples_y / args.nsamples_x);
  const int64_t row_span = (args.nrows_x - 1) * args.stride_row_x + blocks_per_row;
  const int64_t chan_span = args.nchannels_x > 1 ? (args.nchannels_x - 1) * args.stride_channel_x : 0;
  const int64_t samp_span = args.nsamples_x > 1 ? (args.nsamples_x - 1) * args.stride_sample_x : 0;
  const int64_t total_x_bytes = (samp_span + chan_span + row_span) * kQ80BlockBytes;

  const dim3 grid =
      kIds ? dim3(static_cast<unsigned>(m_tiles), static_cast<unsigned>(args.ntj), 1)
           : dim3(static_cast<unsigned>(m_tiles * n_tiles),
                  static_cast<unsigned>(args.nchannels_y * args.nsamples_y), 1);

  kernel<<<grid, kNumThreads, kSmemBytes, stream>>>(
      args.x, static_cast<const char*>(args.fusion.gate), args.y, args.ids_dst, args.tile_spec,
      args.dst, args.add, args.q8_dst, args.q8_dst_layout, args.fusion.glu_op,
      args.fusion.glu_limit, static_cast<int>(args.nrows_x), static_cast<int>(args.ncols_dst),
      blocks_per_row, args.stride_row_x, args.stride_channel_x, args.stride_sample_x, total_x_bytes,
      args.ncols_y, args.stride_channel_y, args.stride_sample_y, args.nrows_dst,
      args.stride_channel_dst, args.stride_sample_dst, args.stride_col_add, args.stride_channel_add,
      args.stride_sample_add, static_cast<int>(args.nchannels_y), channel_ratio, sample_ratio,
      m_tiles, n_tiles);
  return cudaGetLastError();
}

template <bool kIds, bool kGlu>
cudaError_t LaunchQ4KMode(const mmq_args& args, cudaStream_t stream) {
  const int64_t cols = kIds ? static_cast<int64_t>(args.J_best) : args.ncols_dst;
  if (cols >= 128 || (kIds && cols > 64)) {
    return DispatchQ4K<128, 128, 256, 2, 4, 3, 1, kIds, kGlu>(args, stream);
  }
  if (cols <= 16) return DispatchQ4K<64, 16, 256, 4, 2, 3, 2, kIds, kGlu>(args, stream);
  if (cols <= 32) return DispatchQ4K<64, 32, 256, 4, 2, 3, 2, kIds, kGlu>(args, stream);
  return DispatchQ4K<64, 64, 256, 4, 2, 3, 2, kIds, kGlu>(args, stream);
}

template <bool kIds, bool kGlu>
cudaError_t LaunchQ80Mode(const mmq_args& args, cudaStream_t stream) {
  const int64_t cols = kIds ? static_cast<int64_t>(args.J_best) : args.ncols_dst;
  if (cols >= 128 || (kIds && cols > 64)) {
    return DispatchQ80<128, 128, 512, 4, 4, 2, 1, kIds, kGlu>(args, stream);
  }
  if (cols <= 16) return DispatchQ80<64, 16, 256, 4, 2, 3, 2, kIds, kGlu>(args, stream);
  if (cols <= 32) return DispatchQ80<64, 32, 256, 4, 2, 3, 2, kIds, kGlu>(args, stream);
  return DispatchQ80<64, 64, 256, 4, 2, 2, 2, kIds, kGlu>(args, stream);
}

}  // namespace

bool CanUseQ4KQ80Int8Mma(int device_cc, const mmq_args& args) {
  if (!blackwell_mma_available(device_cc)) {
    return false;
  }
  if (args.type_x != GGML_TYPE_Q4_K && args.type_x != GGML_TYPE_Q8_0) {
    return false;
  }
  const int blck = (args.type_x == GGML_TYPE_Q4_K) ? QK_K : QK8_0;
  if (args.ncols_x <= 0 || args.ncols_x % blck != 0 || args.nrows_x <= 0 || args.ncols_dst <= 0 ||
      args.y_scale != nullptr || args.fusion.x_bias != nullptr ||
      args.fusion.gate_bias != nullptr || args.fusion.x_scale != nullptr ||
      args.fusion.gate_scale != nullptr || args.fusion.shared_up != nullptr ||
      args.fusion.shared_gate != nullptr || args.fusion.shared_dst != nullptr ||
      (reinterpret_cast<uintptr_t>(args.x) & 15U) != 0 ||
      (reinterpret_cast<uintptr_t>(args.y) & 15U) != 0 || (args.stride_channel_y & 3) != 0 ||
      (args.stride_sample_y & 3) != 0) {
    return false;
  }
  const bool has_gate = args.fusion.gate != nullptr;
  if (has_gate) {
    if (args.type_x == GGML_TYPE_Q8_0 || args.add != nullptr ||
        (reinterpret_cast<uintptr_t>(args.fusion.gate) & 15U) != 0) {
      return false;
    }
  }
  if (args.q8_dst != nullptr) {
    if (!has_gate || args.ids_dst != nullptr || args.add != nullptr ||
        args.nchannels_x != 1 || args.nchannels_y != 1 || args.nsamples_x != 1 ||
        args.nsamples_y != 1 || (args.nrows_x % QK8_1_MMQ) != 0 ||
        (args.q8_dst_layout != MMQ_Q8_1_DS_LAYOUT_D4 &&
         args.q8_dst_layout != MMQ_Q8_1_DS_LAYOUT_DS4 &&
         args.q8_dst_layout != MMQ_Q8_1_DS_LAYOUT_D2S6) ||
        (args.q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 && args.ncols_dst < 128)) {
      return false;
    }
  }
  const bool has_ids = args.ids_dst != nullptr;
  if (has_ids != (args.tile_spec != nullptr)) {
    return false;
  }
  if (has_ids) {
    // Routed MoE: gate on measured profitable tile widths (J_best in [32, 128]).
    if (has_gate || args.ntj <= 0 || args.ntj > 65535 || args.J_best < 32 || args.J_best > 128 ||
        args.nchannels_x <= 0 || args.nchannels_y != 1 || args.nsamples_x != 1 ||
        args.nsamples_y != 1) {
      return false;
    }
  } else {
    // Dense / batched-head: gate strictly on measured GB10 winning regimes
    // (Q4_K >= 128 wins +6%..+46%; Q8_0 >= 3072 wins +18%..+25% without
    // regressing M=512..2048).
    const int64_t min_cols = (args.type_x == GGML_TYPE_Q4_K) ? 128 : 3072;
    if (args.ncols_dst < min_cols) {
      return false;
    }
    const int64_t planes = args.nchannels_y * args.nsamples_y;
    if (planes <= 0 || planes > 65535 || args.nchannels_x <= 0 || args.nsamples_x <= 0 ||
        args.nchannels_y % args.nchannels_x != 0 || args.nsamples_y % args.nsamples_x != 0) {
      return false;
    }
  }
  return true;
}

cudaError_t LaunchQ4KQ80Int8Mma(const mmq_args& args, cudaStream_t stream) {
  const bool has_ids = args.ids_dst != nullptr;
  const bool has_gate = args.fusion.gate != nullptr;
  if (args.type_x == GGML_TYPE_Q4_K) {
    if (has_ids) {
      return LaunchQ4KMode<true, false>(args, stream);
    }
    return has_gate ? LaunchQ4KMode<false, true>(args, stream)
                    : LaunchQ4KMode<false, false>(args, stream);
  }
  if (has_ids) {
    return LaunchQ80Mode<true, false>(args, stream);
  }
  return has_gate ? LaunchQ80Mode<false, true>(args, stream)
                  : LaunchQ80Mode<false, false>(args, stream);
}

}  // namespace llmp::kernels::ggml
