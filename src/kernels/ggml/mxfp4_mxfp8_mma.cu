// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Blackwell sm_121a pipelined cp.async block-scaled MXFP4 x MXFP8 GEMM
// (mxfp4_mxfp8_mma.cuh).
//
// Reads GGML's raw 17-byte block_mxfp4 weights directly into shared memory
// via 16-byte aligned cp.async.cg transfers and unpacks E2M1 nibbles in
// registers (zero weight repacking). Reads GGML's 144-byte (9 x uint4)
// block_q8_1_mmq MXFP8 activations via coalesced 16-byte cp.async.cg
// transfers with zero SMEM bank conflicts.
//
// Two specialized tile geometries share the same MMA core:
//   - Dense / batched-head (kIds=false): BM=64, BK_X=128 (4 blocks, 68B/row
//     in 96B SMEM), 2 stages -> <= 48 KiB SMEM and <= 128 regs -> 2 CTAs/SM
//     (16 warps/SM) even at BN=128, maximizing Tensor Core occupancy.
//   - Routed MoE (kIds=true): BM=128, BK_X=256 (8 blocks, 136B/row in 160B
//     SMEM), 2 stages of X + 2 stages of Y (128 K-elements each) -> halves
//     activation loads per weight row and cuts 17B-block edge over-fetch in
//     half on DRAM-bound MoE shapes, while supporting both BN=64 and BN=128
//     for fused GLU / GLU->MXFP8 write-back.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "common.cuh"
#include "kernels/device/cuda_smem_cache.cuh"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/mxfp4_mxfp8_mma.cuh"
#include "kernels/ggml/mxfp8_quant.cuh"
#include "unary.cuh"

namespace llmp::kernels::ggml {
namespace {

constexpr int kBlockBytes = 17;                     // sizeof(block_mxfp4)
constexpr int kColYBytes = sizeof(block_q8_1_mmq);  // 144B = 9 x 16B
constexpr int kThreads = 256;                       // 8 warps

static_assert(sizeof(block_mxfp4) == kBlockBytes);
static_assert(sizeof(block_q8_1_mmq) == 144);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

constexpr int kColYU4 = kColYBytes / 16;  // 9
constexpr int kColYU32 = kColYBytes / 4;  // 36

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

__device__ __forceinline__ void MmaE2m1E4m3(float d[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                            uint32_t a3, uint32_t b0, uint32_t b1, uint32_t a_scale,
                                            uint32_t b_scale) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3."
      "f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "%10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(a_scale), "r"(b_scale));
}

__device__ __forceinline__ uint32_t LoadUnalignedU32(const uint32_t* row_u32, uint32_t byte_off) {
  const uint32_t w = byte_off >> 2;
  const uint32_t bit_shift = (byte_off & 3U) << 3;
  const uint32_t lo = row_u32[w];
  const uint32_t hi = row_u32[w + 1];
  return __funnelshift_r(lo, hi, bit_shift);
}

__device__ __forceinline__ float ClampedRelu2MmaElem(float x, float clamp_scale) {
  if (!(x > 0.0f)) return 0.0f;
  if (clamp_scale > 0.0f) {
    x = __bfloat162float(__float2bfloat16_rn(clamp_scale * tanhf(x / clamp_scale)));
  }
  return x * x;
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

// Dense / batched-head kernel: BM=64, BK=128 (4 blocks, 68B/row -> 96B SMEM).
template <int kBN, int kStages, int kMinBlocks>
__launch_bounds__(kThreads, kMinBlocks) __global__
    void Mxfp4Mxfp8DenseKernel(const char* __restrict__ x, const int* __restrict__ y,
                               float* __restrict__ dst, const float* __restrict__ add, int nrows_x,
                               int ncols_dst, int blocks_per_row, int64_t stride_row_x,
                               int64_t stride_channel_x, int64_t stride_sample_x,
                               int64_t total_x_bytes, int64_t ncols_y, int64_t stride_channel_y,
                               int64_t stride_sample_y, int64_t stride_col_dst,
                               int64_t stride_channel_dst, int64_t stride_sample_dst,
                               int64_t stride_col_add, int64_t stride_channel_add,
                               int64_t stride_sample_add, int nchannels_y, int channel_ratio,
                               int sample_ratio, int m_tiles, int n_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr int kBM = 64;
  constexpr int kBlocksPerBK = 4;
  constexpr int kRowXBytes = 96;  // 6 x 16B: shift (0..15) + 68B <= 83B
  constexpr int kRowXU4 = kRowXBytes / 16;
  constexpr int kWarpsM = (kBN >= 64) ? 2 : 4;
  constexpr int kWarpsN = (kBN >= 64) ? 4 : 2;
  static_assert(kWarpsM * kWarpsN == 8);
  constexpr int kWarpM = kBM / kWarpsM;
  constexpr int kWarpN = kBN / kWarpsN;
  constexpr int kMTiles = kWarpM / 16;
  constexpr int kNTiles = kWarpN / 8;

  extern __shared__ uint8_t smem_raw[];
  constexpr size_t kStageXBytes = static_cast<size_t>(kBM) * kRowXBytes;
  constexpr size_t kStageYBytes = static_cast<size_t>(kBN) * kColYBytes;
  uint8_t* const smem_x_base = smem_raw;
  uint8_t* const smem_y_base = smem_x_base + kStages * kStageXBytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / kWarpsN;
  const int warp_n = warp_id % kWarpsN;

  constexpr int kGroupN = 8;
  const int linear = static_cast<int>(blockIdx.x);
  const int group_size = m_tiles * kGroupN;
  const int group_idx = linear / group_size;
  const int first_n = group_idx * kGroupN;
  const int width_n = min(kGroupN, n_tiles - first_n);
  const int in_group = linear - group_idx * group_size;
  const int nt = first_n + (in_group % width_n);
  const int it = in_group / width_n;

  const int col_low = nt * kBN;
  const int col_diff = min(kBN, ncols_dst - col_low);
  if (col_diff <= 0) {
    return;
  }
  const int plane = static_cast<int>(blockIdx.y);
  const int ch_y = plane % nchannels_y;
  const int sp_y = plane / nchannels_y;
  const int ch_x = ch_y / channel_ratio;
  const int sp_x = sp_y / sample_ratio;
  const int64_t base_block_x = static_cast<int64_t>(sp_x) * stride_sample_x +
                               static_cast<int64_t>(ch_x) * stride_channel_x +
                               static_cast<int64_t>(it * kBM) * stride_row_x;
  const int* const y_plane = y + static_cast<int64_t>(sp_y) * stride_sample_y +
                             static_cast<int64_t>(ch_y) * stride_channel_y;
  float* const dst_plane = dst + static_cast<int64_t>(sp_y) * stride_sample_dst +
                           static_cast<int64_t>(ch_y) * stride_channel_dst;
  const float* const add_plane = add != nullptr
                                     ? add + static_cast<int64_t>(sp_y) * stride_sample_add +
                                           static_cast<int64_t>(ch_y) * stride_channel_add
                                     : nullptr;

  const int row_base_global = it * kBM;
  const int valid_rows = min(kBM, nrows_x - row_base_global);
  const int num_k_stages = (blocks_per_row + kBlocksPerBK - 1) / kBlocksPerBK;

  constexpr int kTotalXU4 = kBM * kRowXU4;  // 384
  const int x_r0 = tid / kRowXU4;
  const int x_v0 = tid % kRowXU4;
  const int64_t x_blk0 = base_block_x + static_cast<int64_t>(x_r0) * stride_row_x;
  const int idx1 = tid + kThreads;
  const int x_r1 = idx1 < kTotalXU4 ? idx1 / kRowXU4 : kBM;
  const int x_v1 = idx1 < kTotalXU4 ? idx1 % kRowXU4 : 0;
  const int64_t x_blk1 = base_block_x + static_cast<int64_t>(x_r1) * stride_row_x;

  auto issue_x_one = [&](uint8_t* sx, int r, int v, int64_t row_blk, int kb0) {
    uint8_t* dst_s = sx + static_cast<size_t>(r) * kRowXBytes + static_cast<size_t>(v) * 16;
    if (r < valid_rows) {
      const int64_t g_off = (row_blk + kb0) * kBlockBytes;
      const uint32_t shift = static_cast<uint32_t>(g_off & 15LL);
      if (v < 5 || shift > 12U) {
        const int64_t g_addr = (g_off & ~15LL) + static_cast<int64_t>(v) * 16LL;
        if (g_addr + 16LL <= total_x_bytes) {
          CpAsyncCg16(dst_s, x + g_addr);
        } else if (g_addr < total_x_bytes) {
          CpAsyncCg16Partial(dst_s, x + g_addr, static_cast<int>(total_x_bytes - g_addr));
        } else {
          CpAsyncCg16Partial(dst_s, x, 0);
        }
      } else {
        CpAsyncCg16Partial(dst_s, x, 0);
      }
    } else {
      CpAsyncCg16Partial(dst_s, x, 0);
    }
  };

  auto issue_stage = [&](int k_stage, int buf_idx) {
    const int kb0 = k_stage * kBlocksPerBK;
    uint8_t* const sx = smem_x_base + static_cast<size_t>(buf_idx) * kStageXBytes;
    uint4* const sy_u4 =
        reinterpret_cast<uint4*>(smem_y_base + static_cast<size_t>(buf_idx) * kStageYBytes);

    issue_x_one(sx, x_r0, x_v0, x_blk0, kb0);
    if (idx1 < kTotalXU4) {
      issue_x_one(sx, x_r1, x_v1, x_blk1, kb0);
    }

    const uint4* const gy_u4 = reinterpret_cast<const uint4*>(y_plane) +
                               (static_cast<int64_t>(k_stage) * ncols_y + col_low) * kColYU4;
    constexpr int kTotalYU4 = kBN * kColYU4;
#pragma unroll
    for (int idx = tid; idx < kTotalYU4; idx += kThreads) {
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

  uint32_t row_blk_mod16_0[kMTiles];
  uint32_t row_blk_mod16_8[kMTiles];
  uint32_t row_blk_mod16_sc[kMTiles];
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
    const int r0 = warp_row0 + m * 16 + g;
    const int r8 = r0 + 8;
    const int rsc = warp_row0 + m * 16 + g + (lane & 1) * 8;
    row_blk_mod16_0[m] =
        static_cast<uint32_t>((base_block_x + static_cast<int64_t>(r0) * stride_row_x) & 15LL);
    row_blk_mod16_8[m] =
        static_cast<uint32_t>((base_block_x + static_cast<int64_t>(r8) * stride_row_x) & 15LL);
    row_blk_mod16_sc[m] =
        static_cast<uint32_t>((base_block_x + static_cast<int64_t>(rsc) * stride_row_x) & 15LL);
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
    const uint32_t kb0_mod16 = static_cast<uint32_t>(kb0 & 15);

    auto run_kb = [&](int kb) {
      const uint32_t kb_bytes = static_cast<uint32_t>(kb * kBlockBytes);
      uint32_t a0[kMTiles], a1[kMTiles], a2[kMTiles], a3[kMTiles], sc_a[kMTiles];
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const int r0 = warp_row0 + m * 16 + g;
        const int r8 = r0 + 8;
        const int rsc = warp_row0 + m * 16 + g + (lane & 1) * 8;
        const uint32_t sh0 = (row_blk_mod16_0[m] + kb0_mod16) & 15U;
        const uint32_t sh8 = (row_blk_mod16_8[m] + kb0_mod16) & 15U;
        const uint32_t shs = (row_blk_mod16_sc[m] + kb0_mod16) & 15U;
        const uint32_t* row0_u32 =
            reinterpret_cast<const uint32_t*>(sx + static_cast<size_t>(r0) * kRowXBytes);
        const uint32_t* row8_u32 =
            reinterpret_cast<const uint32_t*>(sx + static_cast<size_t>(r8) * kRowXBytes);
        const uint32_t q0 =
            LoadUnalignedU32(row0_u32, sh0 + kb_bytes + 1U + static_cast<uint32_t>(l * 4));
        const uint32_t q8 =
            LoadUnalignedU32(row8_u32, sh8 + kb_bytes + 1U + static_cast<uint32_t>(l * 4));
        a0[m] = (q0 & 0x0F0F0F0FU) << 2;
        a1[m] = (q8 & 0x0F0F0F0FU) << 2;
        a2[m] = (q0 >> 2) & 0x3C3C3C3CU;
        a3[m] = (q8 >> 2) & 0x3C3C3C3CU;
        sc_a[m] = sx[static_cast<size_t>(rsc) * kRowXBytes + shs + kb_bytes];
      }
#pragma unroll
      for (int n = 0; n < kNTiles; ++n) {
        const int col = warp_col0 + n * 8 + g;
        const uint32_t* col_u32 = sy_u32 + static_cast<size_t>(col) * kColYU32;
        const uint32_t sc_b = col_u32[kb];
        const uint32_t y_qs_off = 4U + static_cast<uint32_t>(kb * 8 + l);
        const uint32_t b0 = col_u32[y_qs_off];
        const uint32_t b1 = col_u32[y_qs_off + 4U];
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
          MmaE2m1E4m3(acc[m][n], a0[m], a1[m], a2[m], a3[m], b0, b1, sc_a[m], sc_b);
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

#pragma unroll
  for (int n = 0; n < kNTiles; ++n) {
    const int j0 = warp_col0 + n * 8 + l * 2;
    const int j1 = j0 + 1;
    const int64_t out_col0 = col_low + j0;
    const int64_t out_col1 = col_low + j1;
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
#else
  GGML_UNUSED_VARS(x, y, dst, add, nrows_x, ncols_dst, blocks_per_row, stride_row_x,
                   stride_channel_x, stride_sample_x, total_x_bytes, ncols_y, stride_channel_y,
                   stride_sample_y, stride_col_dst, stride_channel_dst, stride_sample_dst,
                   stride_col_add, stride_channel_add, stride_sample_add, nchannels_y,
                   channel_ratio, sample_ratio, m_tiles, n_tiles);
#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
}

// Routed-MoE kernel: BM=128, BK_X=256 (8 blocks = 136B/row in 160B SMEM),
// 2 stages of X + 2 stages of Y (128 K-elements each).
template <int kBN, int kMinBlocks, bool kGlu, bool kGluMxfp8, bool kRelu2Mxfp8 = false>
__launch_bounds__(kThreads, kMinBlocks) __global__
    void Mxfp4Mxfp8MoeKernel(const char* __restrict__ x, const int* __restrict__ y,
                             const int32_t* __restrict__ ids_dst,
                             const ggml_cuda_mm_id_tile_spec* __restrict__ tile_spec,
                             float* __restrict__ dst, const float* __restrict__ add,
                             const float* __restrict__ gate, ggml_glu_op glu_op, float glu_limit,
                             void* __restrict__ mxfp8_out, int nrows_x, int blocks_per_row,
                             int64_t stride_row_x, int64_t stride_channel_x, int64_t total_x_bytes,
                             int64_t ncols_y, int64_t stride_col_dst, int64_t stride_col_add) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr int kBM = 128;
  constexpr int kBlocksPerXStage = 8;       // 256 K-elements per X stage
  constexpr int kBlocksPerYStage = 4;       // 128 K-elements per Y stage
  constexpr int kRowXBytes = 160;           // 10 x 16B: shift (0..15) + 8*17 = 136B <= 151B
  constexpr int kRowXU4 = kRowXBytes / 16;  // 10
  constexpr int kStagesX = 2;
  constexpr int kStagesY = 2;
  constexpr int kWarpsM = (kBN == 16) ? 8 : 4;
  constexpr int kWarpsN = (kBN == 16) ? 1 : 2;
  static_assert(kWarpsM * kWarpsN == 8);
  constexpr int kWarpM = kBM / kWarpsM;
  constexpr int kWarpN = kBN / kWarpsN;
  constexpr int kMTiles = kWarpM / 16;
  constexpr int kNTiles = kWarpN / 8;

  extern __shared__ uint8_t smem_raw[];
  constexpr size_t kStageXBytes = static_cast<size_t>(kBM) * kRowXBytes;  // 20 KiB
  constexpr size_t kStageYBytes = static_cast<size_t>(kBN) * kColYBytes;  // 2.25..18 KiB
  uint8_t* const smem_x_base = smem_raw;
  uint8_t* const smem_y_base = smem_x_base + kStagesX * kStageXBytes;
  int32_t* const ids_dst_s = reinterpret_cast<int32_t*>(smem_y_base + kStagesY * kStageYBytes);

  const ggml_cuda_mm_id_tile_spec tile = tile_spec[blockIdx.y];
  const int col_low = tile.col_low;
  const int col_diff = tile.col_high - tile.col_low;
  if (col_diff <= 0) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / kWarpsN;
  const int warp_n = warp_id % kWarpsN;

  if (tid < kBN) {
    ids_dst_s[tid] = tid < col_diff ? ids_dst[col_low + tid] : 0;
  }

  const int it = static_cast<int>(blockIdx.x);
  const int row_base_global = it * kBM;
  const int valid_rows = min(kBM, nrows_x - row_base_global);
  const int64_t base_block_x = static_cast<int64_t>(tile.expert) * stride_channel_x +
                               static_cast<int64_t>(row_base_global) * stride_row_x;

  // 128 rows x 10 uint4s = 1280 uint4s = 5 per thread (exact multiple of 256!).
  int x_r[5];
  int x_v[5];
  int64_t x_blk[5];
#pragma unroll
  for (int step = 0; step < 5; ++step) {
    const int idx = step * kThreads + tid;
    x_r[step] = idx / kRowXU4;
    x_v[step] = idx % kRowXU4;
    x_blk[step] = base_block_x + static_cast<int64_t>(x_r[step]) * stride_row_x;
  }

  auto issue_x = [&](int x_stage, int x_buf) {
    const int kb0 = x_stage * kBlocksPerXStage;
    uint8_t* const sx = smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes;
#pragma unroll
    for (int step = 0; step < 5; ++step) {
      const int r = x_r[step];
      const int v = x_v[step];
      uint8_t* dst_s = sx + static_cast<size_t>(r) * kRowXBytes + static_cast<size_t>(v) * 16;
      if (r < valid_rows) {
        const int64_t g_off = (x_blk[step] + kb0) * kBlockBytes;
        const uint32_t shift = static_cast<uint32_t>(g_off & 15LL);
        if (v < 9 || shift > 8U) {
          const int64_t g_addr = (g_off & ~15LL) + static_cast<int64_t>(v) * 16LL;
          if (g_addr + 16LL <= total_x_bytes) {
            CpAsyncCg16(dst_s, x + g_addr);
          } else if (g_addr < total_x_bytes) {
            CpAsyncCg16Partial(dst_s, x + g_addr, static_cast<int>(total_x_bytes - g_addr));
          } else {
            CpAsyncCg16Partial(dst_s, x, 0);
          }
        } else {
          CpAsyncCg16Partial(dst_s, x, 0);
        }
      } else {
        CpAsyncCg16Partial(dst_s, x, 0);
      }
    }
  };

  auto issue_y = [&](int y_stage, int y_buf) {
    uint4* const sy_u4 =
        reinterpret_cast<uint4*>(smem_y_base + static_cast<size_t>(y_buf) * kStageYBytes);
    const uint4* const gy_u4 = reinterpret_cast<const uint4*>(y) +
                               (static_cast<int64_t>(y_stage) * ncols_y + col_low) * kColYU4;
    constexpr int kTotalYU4 = kBN * kColYU4;
#pragma unroll
    for (int idx = tid; idx < kTotalYU4; idx += kThreads) {
      const int c = idx / kColYU4;
      if (c < col_diff) {
        CpAsyncCg16(&sy_u4[idx], &gy_u4[idx]);
      } else {
        CpAsyncCg16Partial(&sy_u4[idx], gy_u4, 0);
      }
    }
  };

  const int num_y_stages = (blocks_per_row + kBlocksPerYStage - 1) / kBlocksPerYStage;
  const int num_x_stages = (blocks_per_row + kBlocksPerXStage - 1) / kBlocksPerXStage;

  // Prime stage 0: load X stage 0 and Y stage 0 together in group 0.
  issue_x(0, 0);
  issue_y(0, 0);
  CpAsyncCommit();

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

  uint32_t row_blk_mod16_0[kMTiles];
  uint32_t row_blk_mod16_8[kMTiles];
  uint32_t row_blk_mod16_sc[kMTiles];
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
    const int r0 = warp_row0 + m * 16 + g;
    const int r8 = r0 + 8;
    const int rsc = warp_row0 + m * 16 + g + (lane & 1) * 8;
    row_blk_mod16_0[m] =
        static_cast<uint32_t>((base_block_x + static_cast<int64_t>(r0) * stride_row_x) & 15LL);
    row_blk_mod16_8[m] =
        static_cast<uint32_t>((base_block_x + static_cast<int64_t>(r8) * stride_row_x) & 15LL);
    row_blk_mod16_sc[m] =
        static_cast<uint32_t>((base_block_x + static_cast<int64_t>(rsc) * stride_row_x) & 15LL);
  }

  auto compute_half = [&](const uint8_t* sx, const uint32_t* sy_u32, int kb0_x, int half,
                          int kb0_y) {
    const uint32_t kb0_x_mod16 = static_cast<uint32_t>(kb0_x & 15);
    const uint32_t half_bytes = static_cast<uint32_t>(half * 4 * kBlockBytes);

    auto run_kb = [&](int kb) {
      const uint32_t kb_bytes = half_bytes + static_cast<uint32_t>(kb * kBlockBytes);
      uint32_t a0[kMTiles], a1[kMTiles], a2[kMTiles], a3[kMTiles], sc_a[kMTiles];
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const int r0 = warp_row0 + m * 16 + g;
        const int r8 = r0 + 8;
        const int rsc = warp_row0 + m * 16 + g + (lane & 1) * 8;
        const uint32_t sh0 = (row_blk_mod16_0[m] + kb0_x_mod16) & 15U;
        const uint32_t sh8 = (row_blk_mod16_8[m] + kb0_x_mod16) & 15U;
        const uint32_t shs = (row_blk_mod16_sc[m] + kb0_x_mod16) & 15U;
        const uint32_t* row0_u32 =
            reinterpret_cast<const uint32_t*>(sx + static_cast<size_t>(r0) * kRowXBytes);
        const uint32_t* row8_u32 =
            reinterpret_cast<const uint32_t*>(sx + static_cast<size_t>(r8) * kRowXBytes);
        const uint32_t q0 =
            LoadUnalignedU32(row0_u32, sh0 + kb_bytes + 1U + static_cast<uint32_t>(l * 4));
        const uint32_t q8 =
            LoadUnalignedU32(row8_u32, sh8 + kb_bytes + 1U + static_cast<uint32_t>(l * 4));
        a0[m] = (q0 & 0x0F0F0F0FU) << 2;
        a1[m] = (q8 & 0x0F0F0F0FU) << 2;
        a2[m] = (q0 >> 2) & 0x3C3C3C3CU;
        a3[m] = (q8 >> 2) & 0x3C3C3C3CU;
        sc_a[m] = sx[static_cast<size_t>(rsc) * kRowXBytes + shs + kb_bytes];
      }
#pragma unroll
      for (int n = 0; n < kNTiles; ++n) {
        const int col = warp_col0 + n * 8 + g;
        const uint32_t* col_u32 = sy_u32 + static_cast<size_t>(col) * kColYU32;
        const uint32_t sc_b = col_u32[kb];
        const uint32_t y_qs_off = 4U + static_cast<uint32_t>(kb * 8 + l);
        const uint32_t b0 = col_u32[y_qs_off];
        const uint32_t b1 = col_u32[y_qs_off + 4U];
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
          MmaE2m1E4m3(acc[m][n], a0[m], a1[m], a2[m], a3[m], b0, b1, sc_a[m], sc_b);
        }
      }
    };

    if (kb0_y + kBlocksPerYStage <= blocks_per_row) {
#pragma unroll
      for (int kb = 0; kb < kBlocksPerYStage; ++kb) {
        run_kb(kb);
      }
    } else {
      const int active_kb = blocks_per_row - kb0_y;
      for (int kb = 0; kb < active_kb; ++kb) {
        run_kb(kb);
      }
    }
  };

  for (int x_stage = 0; x_stage < num_x_stages; ++x_stage) {
    const int x_buf = x_stage & 1;
    const int y_stage0 = x_stage * 2;
    const int y_stage1 = y_stage0 + 1;
    const bool has_y1 = y_stage1 < num_y_stages;
    const bool has_next_x = (x_stage + 1) < num_x_stages;

    // Wait for (X[x_stage], Y[y_stage0]) to arrive, while issuing Y[y_stage1] if present.
    if (has_y1) {
      issue_y(y_stage1, 1);
      CpAsyncCommit();
      CpAsyncWait<1>();
    } else {
      CpAsyncWait<0>();
    }
    __syncthreads();

    const uint8_t* const sx = smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes;
    const uint32_t* const sy0 = reinterpret_cast<const uint32_t*>(smem_y_base);
    compute_half(sx, sy0, x_stage * kBlocksPerXStage, 0, y_stage0 * kBlocksPerYStage);

    if (has_y1) {
      // Wait for Y[y_stage1] to arrive, while prefetching next X and next Y0 into the other bufs!
      __syncthreads();
      if (has_next_x) {
        issue_x(x_stage + 1, x_buf ^ 1);
        issue_y(y_stage0 + 2, 0);
        CpAsyncCommit();
        CpAsyncWait<1>();
      } else {
        CpAsyncWait<0>();
      }
      __syncthreads();

      const uint32_t* const sy1 = reinterpret_cast<const uint32_t*>(smem_y_base + kStageYBytes);
      compute_half(sx, sy1, x_stage * kBlocksPerXStage, 1, y_stage1 * kBlocksPerYStage);
      __syncthreads();
    } else {
      __syncthreads();
    }
  }

  if constexpr (kGluMxfp8 || kRelu2Mxfp8) {
    constexpr int kLd = kBM + 4;  // 132 floats
    float* const stage = reinterpret_cast<float*>(smem_raw);
    static_assert(static_cast<size_t>(kBN) * kLd * sizeof(float) <=
                  kStagesX * kStageXBytes + kStagesY * kStageYBytes);

#pragma unroll
    for (int n = 0; n < kNTiles; ++n) {
      const int j0 = warp_col0 + n * 8 + l * 2;
      const int j1 = j0 + 1;
      const int dst_col0 = (kGluMxfp8 && j0 < col_diff) ? ids_dst_s[j0] : 0;
      const int dst_col1 = (kGluMxfp8 && j1 < col_diff) ? ids_dst_s[j1] : 0;
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const int r0 = warp_row0 + m * 16 + g;
        const int r8 = r0 + 8;
        const int gr0 = row_base_global + r0;
        const int gr8 = row_base_global + r8;
        if (j0 < col_diff) {
          if (r0 < valid_rows) {
            if constexpr (kRelu2Mxfp8) {
              stage[j0 * kLd + r0] = ClampedRelu2MmaElem(acc[m][n][0], glu_limit);
            } else {
              const float gv = gate[static_cast<int64_t>(dst_col0) * stride_col_dst + gr0];
              stage[j0 * kLd + r0] = ggml_cuda_op_glu_single(glu_op, gv, acc[m][n][0], glu_limit);
            }
          }
          if (r8 < valid_rows) {
            if constexpr (kRelu2Mxfp8) {
              stage[j0 * kLd + r8] = ClampedRelu2MmaElem(acc[m][n][2], glu_limit);
            } else {
              const float gv = gate[static_cast<int64_t>(dst_col0) * stride_col_dst + gr8];
              stage[j0 * kLd + r8] = ggml_cuda_op_glu_single(glu_op, gv, acc[m][n][2], glu_limit);
            }
          }
        }
        if (j1 < col_diff) {
          if (r0 < valid_rows) {
            if constexpr (kRelu2Mxfp8) {
              stage[j1 * kLd + r0] = ClampedRelu2MmaElem(acc[m][n][1], glu_limit);
            } else {
              const float gv = gate[static_cast<int64_t>(dst_col1) * stride_col_dst + gr0];
              stage[j1 * kLd + r0] = ggml_cuda_op_glu_single(glu_op, gv, acc[m][n][1], glu_limit);
            }
          }
          if (r8 < valid_rows) {
            if constexpr (kRelu2Mxfp8) {
              stage[j1 * kLd + r8] = ClampedRelu2MmaElem(acc[m][n][3], glu_limit);
            } else {
              const float gv = gate[static_cast<int64_t>(dst_col1) * stride_col_dst + gr8];
              stage[j1 * kLd + r8] = ggml_cuda_op_glu_single(glu_op, gv, acc[m][n][3], glu_limit);
            }
          }
        }
      }
    }
    __syncthreads();

    block_q8_1_mmq* const out_blocks = static_cast<block_q8_1_mmq*>(mxfp8_out);
    const int quarter = lane >> 3;
    const int lane_in_q = lane & 7;
    constexpr int kChunks = kBM / 32;  // 4
    constexpr int kQuartersPerBlock = (kThreads / 32) * 4;
    for (int base = 0; base < kBN * kChunks; base += kQuartersPerBlock) {
      const int u = base + warp_id * 4 + quarter;
      const int j = u / kChunks;
      const int i = (u % kChunks) * 32 + lane_in_q * 4;
      const bool active = j < col_diff && (i + 3) < valid_rows;
      const float4 xi = active ? *reinterpret_cast<const float4*>(stage + j * kLd + i)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
#pragma unroll
      for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, offset, 32));
      }
      const uint32_t e = mxfp8::ScaleCode(amax);
      const float inv = mxfp8::InverseScale(e);
      const uint32_t q = mxfp8::Pack4(xi.x, xi.y, xi.z, xi.w, inv);
      if (j < col_diff) {
        const int feature = row_base_global + i;
        const int k_block = feature / QK8_1_MMQ;
        const int iqs = feature % QK8_1_MMQ;
        const int64_t ib = static_cast<int64_t>(k_block) * ncols_y + col_low + j;
        reinterpret_cast<uint32_t*>(out_blocks[ib].qs)[iqs / 4] = q;
        if (iqs % 32 == 0) {
          reinterpret_cast<uint32_t*>(out_blocks[ib].d4)[iqs / 32] = e;
        }
      }
    }
  } else {
#pragma unroll
    for (int n = 0; n < kNTiles; ++n) {
      const int j0 = warp_col0 + n * 8 + l * 2;
      const int j1 = j0 + 1;
      const int64_t out_col0 = j0 < col_diff ? ids_dst_s[j0] : 0;
      const int64_t out_col1 = j1 < col_diff ? ids_dst_s[j1] : 0;
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const int r0 = warp_row0 + m * 16 + g;
        const int r8 = r0 + 8;
        const int gr0 = row_base_global + r0;
        const int gr8 = row_base_global + r8;
        if (j0 < col_diff) {
          if (r0 < valid_rows) {
            float v = acc[m][n][0];
            if constexpr (kGlu) {
              v = ggml_cuda_op_glu_single(glu_op, gate[out_col0 * stride_col_dst + gr0], v,
                                          glu_limit);
            } else if (add != nullptr) {
              v += add[out_col0 * stride_col_add + gr0];
            }
            dst[out_col0 * stride_col_dst + gr0] = v;
          }
          if (r8 < valid_rows) {
            float v = acc[m][n][2];
            if constexpr (kGlu) {
              v = ggml_cuda_op_glu_single(glu_op, gate[out_col0 * stride_col_dst + gr8], v,
                                          glu_limit);
            } else if (add != nullptr) {
              v += add[out_col0 * stride_col_add + gr8];
            }
            dst[out_col0 * stride_col_dst + gr8] = v;
          }
        }
        if (j1 < col_diff) {
          if (r0 < valid_rows) {
            float v = acc[m][n][1];
            if constexpr (kGlu) {
              v = ggml_cuda_op_glu_single(glu_op, gate[out_col1 * stride_col_dst + gr0], v,
                                          glu_limit);
            } else if (add != nullptr) {
              v += add[out_col1 * stride_col_add + gr0];
            }
            dst[out_col1 * stride_col_dst + gr0] = v;
          }
          if (r8 < valid_rows) {
            float v = acc[m][n][3];
            if constexpr (kGlu) {
              v = ggml_cuda_op_glu_single(glu_op, gate[out_col1 * stride_col_dst + gr8], v,
                                          glu_limit);
            } else if (add != nullptr) {
              v += add[out_col1 * stride_col_add + gr8];
            }
            dst[out_col1 * stride_col_dst + gr8] = v;
          }
        }
      }
    }
  }
#else
  GGML_UNUSED_VARS(x, y, ids_dst, tile_spec, dst, add, gate, glu_op, glu_limit, mxfp8_out, nrows_x,
                   blocks_per_row, stride_row_x, stride_channel_x, total_x_bytes, ncols_y,
                   stride_col_dst, stride_col_add);
#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
}

template <int kBN, int kStages, int kMinBlocks>
cudaError_t DispatchDense(const mmq_args& args, cudaStream_t stream) {
  constexpr int kBM = 64;
  constexpr size_t kSmemBytes =
      kStages * (static_cast<size_t>(kBM) * 96 + static_cast<size_t>(kBN) * kColYBytes);
  auto kernel = Mxfp4Mxfp8DenseKernel<kBN, kStages, kMinBlocks>;
  if constexpr (kSmemBytes > 48 * 1024) {
    static device::PerDeviceMaxSmem smem_cache;
    cudaError_t err = smem_cache.EnsureCurrentDevice(kernel, static_cast<int>(kSmemBytes));
    if (err != cudaSuccess) return err;
  }
  const int blocks_per_row = static_cast<int>(args.ncols_x / QK_MXFP4);
  const int m_tiles = static_cast<int>((args.nrows_x + kBM - 1) / kBM);
  const int n_tiles = static_cast<int>((args.ncols_dst + kBN - 1) / kBN);
  const int channel_ratio = static_cast<int>(args.nchannels_y / args.nchannels_x);
  const int sample_ratio = static_cast<int>(args.nsamples_y / args.nsamples_x);
  const int64_t row_span = (args.nrows_x - 1) * args.stride_row_x + blocks_per_row;
  const int64_t chan_span =
      args.nchannels_x > 1 ? (args.nchannels_x - 1) * args.stride_channel_x : 0;
  const int64_t samp_span = args.nsamples_x > 1 ? (args.nsamples_x - 1) * args.stride_sample_x : 0;
  const int64_t total_x_bytes = (samp_span + chan_span + row_span) * kBlockBytes;
  const dim3 grid(static_cast<unsigned>(m_tiles * n_tiles),
                  static_cast<unsigned>(args.nchannels_y * args.nsamples_y), 1);
  kernel<<<grid, kThreads, kSmemBytes, stream>>>(
      args.x, args.y, static_cast<float*>(args.dst), args.add, static_cast<int>(args.nrows_x),
      static_cast<int>(args.ncols_dst), blocks_per_row, args.stride_row_x, args.stride_channel_x,
      args.stride_sample_x, total_x_bytes, args.ncols_y, args.stride_channel_y,
      args.stride_sample_y, args.nrows_dst, args.stride_channel_dst, args.stride_sample_dst,
      args.stride_col_add, args.stride_channel_add, args.stride_sample_add,
      static_cast<int>(args.nchannels_y), channel_ratio, sample_ratio, m_tiles, n_tiles);
  return cudaGetLastError();
}

template <int kBN, int kMinBlocks, bool kGlu, bool kGluMxfp8, bool kRelu2Mxfp8 = false>
cudaError_t DispatchMoe(const mmq_args& args, const float* gate, ggml_glu_op glu_op,
                        float glu_limit, void* mxfp8_out, cudaStream_t stream) {
  constexpr int kBM = 128;
  constexpr size_t kSmemBytes = 2 * static_cast<size_t>(kBM) * 160 +
                                2 * static_cast<size_t>(kBN) * kColYBytes +
                                static_cast<size_t>(kBN) * sizeof(int32_t);
  auto kernel = Mxfp4Mxfp8MoeKernel<kBN, kMinBlocks, kGlu, kGluMxfp8, kRelu2Mxfp8>;
  if constexpr (kSmemBytes > 48 * 1024) {
    static device::PerDeviceMaxSmem smem_cache;
    cudaError_t err = smem_cache.EnsureCurrentDevice(kernel, static_cast<int>(kSmemBytes));
    if (err != cudaSuccess) return err;
  }
  const int blocks_per_row = static_cast<int>(args.ncols_x / QK_MXFP4);
  const int m_tiles = static_cast<int>((args.nrows_x + kBM - 1) / kBM);
  const int64_t row_span = (args.nrows_x - 1) * args.stride_row_x + blocks_per_row;
  const int64_t chan_span =
      args.nchannels_x > 1 ? (args.nchannels_x - 1) * args.stride_channel_x : 0;
  const int64_t total_x_bytes = (chan_span + row_span) * kBlockBytes;
  const dim3 grid(static_cast<unsigned>(m_tiles), static_cast<unsigned>(args.ntj), 1);
  kernel<<<grid, kThreads, kSmemBytes, stream>>>(
      args.x, args.y, args.ids_dst, args.tile_spec, static_cast<float*>(args.dst), args.add, gate,
      glu_op, glu_limit, mxfp8_out, static_cast<int>(args.nrows_x), blocks_per_row,
      args.stride_row_x, args.stride_channel_x, total_x_bytes, args.ncols_y, args.nrows_dst,
      args.stride_col_add);
  return cudaGetLastError();
}

template <typename KernelFn>
bool KernelImageVersionAtLeast(KernelFn fn, int required_version) {
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const int effective_version = attr.ptxVersion > 0 ? attr.ptxVersion : attr.binaryVersion;
  return effective_version >= required_version;
}

}  // namespace

bool CanUseMxfp4Mxfp8Mma(int device_cc, const mmq_args& args) {
  const std::uint32_t arch = device_cc > 0 ? static_cast<std::uint32_t>(device_cc / 10) : 0U;
  if (!blackwell_mma_available(device_cc) || !CompiledForBlockScaledMma(arch) ||
      args.type_x != GGML_TYPE_MXFP4 || args.ncols_x <= 0 || args.ncols_x % QK_MXFP4 != 0 ||
      args.nrows_x <= 0 || args.ncols_dst <= 0 || args.y_scale != nullptr ||
      args.q8_dst != nullptr || args.fusion.gate != nullptr || args.fusion.x_bias != nullptr ||
      args.fusion.gate_bias != nullptr || args.fusion.x_scale != nullptr ||
      args.fusion.gate_scale != nullptr || args.fusion.shared_up != nullptr ||
      args.fusion.shared_gate != nullptr || args.fusion.shared_dst != nullptr ||
      (reinterpret_cast<uintptr_t>(args.x) & 15U) != 0 ||
      (reinterpret_cast<uintptr_t>(args.y) & 15U) != 0 || (args.stride_channel_y & 3) != 0 ||
      (args.stride_sample_y & 3) != 0) {
    return false;
  }
  const bool has_ids = args.ids_dst != nullptr;
  if (has_ids != (args.tile_spec != nullptr)) {
    return false;
  }
  const bool image_ok =
      has_ids ? KernelImageVersionAtLeast(Mxfp4Mxfp8MoeKernel<64, 1, false, false>, 120)
              : KernelImageVersionAtLeast(Mxfp4Mxfp8DenseKernel<64, 2, 2>, 120);
  if (!image_ok) {
    return false;
  }
  if (has_ids) {
    if (args.ntj <= 0 || args.ntj > 65535 || args.J_best <= 0 || args.J_best > 128 ||
        args.nchannels_x <= 0 || args.nchannels_y != 1 || args.nsamples_x != 1 ||
        args.nsamples_y != 1) {
      return false;
    }
  } else {
    const int64_t planes = args.nchannels_y * args.nsamples_y;
    if (planes <= 0 || planes > 65535 || args.nchannels_x <= 0 || args.nsamples_x <= 0 ||
        args.nchannels_y % args.nchannels_x != 0 || args.nsamples_y % args.nsamples_x != 0) {
      return false;
    }
  }
  return true;
}

cudaError_t LaunchMxfp4Mxfp8Mma(const mmq_args& args, cudaStream_t stream) {
  if (args.ids_dst != nullptr) {
    const int j = args.J_best;
    if (j <= 16) {
      return DispatchMoe<16, 2, false, false>(args, nullptr, GGML_GLU_OP_COUNT, 0.0f, nullptr,
                                              stream);
    }
    if (j <= 32) {
      return DispatchMoe<32, 2, false, false>(args, nullptr, GGML_GLU_OP_COUNT, 0.0f, nullptr,
                                              stream);
    }
    if (j <= 64) {
      return DispatchMoe<64, 1, false, false>(args, nullptr, GGML_GLU_OP_COUNT, 0.0f, nullptr,
                                              stream);
    }
    return DispatchMoe<128, 1, false, false>(args, nullptr, GGML_GLU_OP_COUNT, 0.0f, nullptr,
                                             stream);
  }
  const int64_t cols = args.ncols_dst;
  if (cols <= 16) return DispatchDense<16, 3, 2>(args, stream);
  if (cols <= 32) return DispatchDense<32, 2, 2>(args, stream);
  if (cols <= 64) return DispatchDense<64, 2, 2>(args, stream);
  return DispatchDense<128, 2, 2>(args, stream);
}

cudaError_t LaunchMxfp4Mxfp8MmaGlu(const mmq_args& args, const float* gate, ggml_glu_op glu_op,
                                   float limit, void* mxfp8, cudaStream_t stream) {
  if (args.ids_dst == nullptr || args.tile_spec == nullptr || args.J_best <= 0 ||
      args.J_best > 128 || (mxfp8 != nullptr && args.nrows_x % 128 != 0)) {
    return cudaErrorInvalidValue;
  }
  if (args.J_best <= 64) {
    return mxfp8 != nullptr
               ? DispatchMoe<64, 1, true, true>(args, gate, glu_op, limit, mxfp8, stream)
               : DispatchMoe<64, 1, true, false>(args, gate, glu_op, limit, nullptr, stream);
  }
  return mxfp8 != nullptr
             ? DispatchMoe<128, 1, true, true>(args, gate, glu_op, limit, mxfp8, stream)
             : DispatchMoe<128, 1, true, false>(args, gate, glu_op, limit, nullptr, stream);
}

cudaError_t LaunchMxfp4Mxfp8MmaRelu2Q8(const mmq_args& args, float clamp_scale, void* mxfp8,
                                       cudaStream_t stream) {
  if (args.ids_dst == nullptr || args.tile_spec == nullptr || mxfp8 == nullptr ||
      args.J_best <= 0 || args.J_best > 128 || args.nrows_x % 128 != 0) {
    return cudaErrorInvalidValue;
  }
  if (args.J_best <= 16) {
    return DispatchMoe<16, 2, false, false, true>(args, nullptr, GGML_GLU_OP_COUNT, clamp_scale,
                                                  mxfp8, stream);
  }
  if (args.J_best <= 32) {
    return DispatchMoe<32, 2, false, false, true>(args, nullptr, GGML_GLU_OP_COUNT, clamp_scale,
                                                  mxfp8, stream);
  }
  if (args.J_best <= 64) {
    return DispatchMoe<64, 1, false, false, true>(args, nullptr, GGML_GLU_OP_COUNT, clamp_scale,
                                                  mxfp8, stream);
  }
  return DispatchMoe<128, 1, false, false, true>(args, nullptr, GGML_GLU_OP_COUNT, clamp_scale,
                                                 mxfp8, stream);
}

}  // namespace llmp::kernels::ggml
