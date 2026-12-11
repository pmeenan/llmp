// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// sm_80+ cp.async-pipelined INT8 MMA GEMM for GGUF Q4_0, Q4_1, Q5_0, Q5_1,
// Q4_K, Q8_0, and dispatch across Q2_K, Q3_K, Q5_K, Q6_K, IQ4_NL, and IQ4_XS
// (q4k_q80_int8_mma.cuh).

#include "kernels/ggml/q4k_q80_int8_mma_common.cuh"

namespace llmp::kernels::ggml {
namespace {

using namespace int8_mma_detail;
static_assert(kInt8MmaMinCudaArch > 0);

// ---------------------------------------------------------------------------
// Q4_K kernel: BK_X=256 (1 block_q4_K = 144 B/row), BK_Y=128 (144 B/col).
// ---------------------------------------------------------------------------
template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStagesY,
          int kMinBlocks, bool kIds, bool kGlu>
__launch_bounds__(kNumThreads, kMinBlocks) __global__
    void Q4KInt8MmaKernel(const char* __restrict__ x, const char* __restrict__ x_gate,
                          const int* __restrict__ y, const int32_t* __restrict__ ids_dst,
                          const ggml_cuda_mm_id_tile_spec* __restrict__ tile_spec,
                          float* __restrict__ dst, const float* __restrict__ add,
                          const float* __restrict__ gate_f32, void* __restrict__ q8_dst,
                          int q8_dst_layout, ggml_glu_op glu_op, float glu_limit, bool dst_bf16,
                          int nrows_x, int ncols_dst, int blocks_per_row, int64_t stride_row_x,
                          int64_t stride_channel_x, int64_t stride_sample_x, int64_t ncols_y,
                          int64_t stride_channel_y, int64_t stride_sample_y, int64_t stride_col_dst,
                          int64_t stride_channel_dst, int64_t stride_sample_dst,
                          int64_t stride_col_add, int64_t stride_channel_add,
                          int64_t stride_sample_add, int nchannels_y, int channel_ratio,
                          int sample_ratio, int m_tiles, int n_tiles, int dst_used, int dst_slots) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr int kStagesX = 2;
  static_assert(kWarpsM * kWarpsN == kNumThreads / 32);
  constexpr int kWarpM = kBM / kWarpsM;
  constexpr int kWarpN = kBN / kWarpsN;
  constexpr int kMTiles = kWarpM / 16;
  constexpr int kNTiles = kWarpN / 8;

  extern __shared__ uint8_t smem_raw[];
  constexpr size_t kStageXBytes = static_cast<size_t>(kBM) * kQ4KBlockBytes;
  constexpr size_t kStageYBytes = static_cast<size_t>(kBN) * kColYBytes;
  constexpr size_t kIdsOff =
      IdsOffsetOf<kBM, kBN, kIds, kGlu>(kStagesX * kStageXBytes + kStagesY * kStageYBytes);
  uint8_t* const smem_x_base = smem_raw;
  uint8_t* const smem_y_base = smem_x_base + kStagesX * kStageXBytes;
  int32_t* const ids_dst_s = kIds ? reinterpret_cast<int32_t*>(smem_raw + kIdsOff) : nullptr;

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
    if (col_diff <= 0) return;
    if (tid < kBN) {
      ids_dst_s[tid] = tid < col_diff ? MapIdsDstCol(ids_dst[col_low + tid], dst_used, dst_slots)
                                      : 0;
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
    if (col_diff <= 0) return;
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
      } else {
        CpAsyncCg16Partial(&sx_u4[idx], x, 0);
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

#pragma unroll
      for (int nib = 0; nib < 2; ++nib) {
        const int kb = p_local * 2 + nib;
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
          const half2 sm0 = UnpackScaleMinHalf2(sc0[m], mn0[m], kb);
          const half2 sm8 = UnpackScaleMinHalf2(sc8[m], mn8[m], kb);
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

      const int old0 = y_buf0;
      y_buf0 = y_buf2;
      y_buf2 = y_buf1;
      y_buf1 = old0;
    }
  } else {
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
      acc, smem_raw, ids_dst_s, dst_plane, add_plane, gate_f32, q8_dst, q8_dst_layout, glu_op,
      glu_limit, dst_bf16, row_base_global, valid_rows, col_low, col_diff, ncols_dst,
      stride_col_dst, stride_col_add, tid, warp_id, lane, warp_m, warp_n);
#else
  GGML_UNUSED_VARS(x, x_gate, y, ids_dst, tile_spec, dst, add, gate_f32, q8_dst, q8_dst_layout,
                   glu_op, glu_limit, dst_bf16, nrows_x, ncols_dst, blocks_per_row, stride_row_x,
                   stride_channel_x, stride_sample_x, ncols_y, stride_channel_y, stride_sample_y,
                   stride_col_dst, stride_channel_dst, stride_sample_dst, stride_col_add,
                   stride_channel_add, stride_sample_add, nchannels_y, channel_ratio, sample_ratio,
                   m_tiles, n_tiles);
#endif
}


// ---------------------------------------------------------------------------
// Q8_0 kernel: BK=128 (4 blocks = 136 B/row in 176 B bank-conflict-free SMEM).
// ---------------------------------------------------------------------------
template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStages, int kMinBlocks,
          bool kIds, bool kGlu>
__launch_bounds__(kNumThreads, kMinBlocks) __global__
    void Q80Int8MmaKernel(const char* __restrict__ x, const char* __restrict__ x_gate,
                          const int* __restrict__ y, const int32_t* __restrict__ ids_dst,
                          const ggml_cuda_mm_id_tile_spec* __restrict__ tile_spec,
                          float* __restrict__ dst, const float* __restrict__ add,
                          const float* __restrict__ gate_f32, void* __restrict__ q8_dst,
                          int q8_dst_layout, ggml_glu_op glu_op, float glu_limit, bool dst_bf16,
                          int nrows_x, int ncols_dst, int blocks_per_row, int64_t stride_row_x,
                          int64_t stride_channel_x, int64_t stride_sample_x, int64_t total_x_bytes,
                          int64_t ncols_y, int64_t stride_channel_y, int64_t stride_sample_y,
                          int64_t stride_col_dst, int64_t stride_channel_dst,
                          int64_t stride_sample_dst, int64_t stride_col_add,
                          int64_t stride_channel_add, int64_t stride_sample_add, int nchannels_y,
                          int channel_ratio, int sample_ratio, int m_tiles, int n_tiles,
                          int dst_used, int dst_slots) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr int kBlocksPerBK = 4;  // 128 K-elements
  constexpr int kRowXBytes = 176;  // 11 x 16 B (44 u32 -> 0 SMEM bank conflicts); shift+136 <= 150
  static_assert(kWarpsM * kWarpsN == kNumThreads / 32);
  constexpr int kWarpM = kBM / kWarpsM;
  constexpr int kWarpN = kBN / kWarpsN;
  constexpr int kMTiles = kWarpM / 16;
  constexpr int kNTiles = kWarpN / 8;

  extern __shared__ uint8_t smem_raw[];
  constexpr size_t kStageXBytes = static_cast<size_t>(kBM) * kRowXBytes;
  constexpr size_t kStageYBytes = static_cast<size_t>(kBN) * kColYBytes;
  constexpr size_t kIdsOff =
      IdsOffsetOf<kBM, kBN, kIds, kGlu>(kStages * (kStageXBytes + kStageYBytes));
  uint8_t* const smem_x_base = smem_raw;
  uint8_t* const smem_y_base = smem_x_base + kStages * kStageXBytes;
  int32_t* const ids_dst_s = kIds ? reinterpret_cast<int32_t*>(smem_raw + kIdsOff) : nullptr;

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
    if (col_diff <= 0) return;
    if (tid < kBN) {
      ids_dst_s[tid] = tid < col_diff ? MapIdsDstCol(ids_dst[col_low + tid], dst_used, dst_slots)
                                      : 0;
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
    if (col_diff <= 0) return;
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
      uint8_t* dst_s = sx + static_cast<size_t>(r) * kRowXBytes + static_cast<size_t>(v) * 16;
      if (local_r < valid_rows) {
        const char* src_ptr = (kGlu && r >= kOutRows) ? x_gate : x;
        const int64_t row_blk = base_block_x + static_cast<int64_t>(local_r) * stride_row_x;
        const int64_t g_off = (row_blk + kb0) * kQ80BlockBytes;
        const uint32_t shift = static_cast<uint32_t>(g_off & 15LL);
        if (v < 9 || shift > 8U) {
          const int64_t g_addr = (g_off & ~15LL) + static_cast<int64_t>(v) * 16LL;
          if (g_addr + 16LL <= total_x_bytes) {
            CpAsyncCg16(dst_s, src_ptr + g_addr);
          } else if (g_addr < total_x_bytes) {
            CpAsyncCg16Partial(dst_s, src_ptr + g_addr, static_cast<int>(total_x_bytes - g_addr));
          } else {
            CpAsyncCg16Partial(dst_s, src_ptr, 0);
          }
        } else {
          CpAsyncCg16Partial(dst_s, src_ptr, 0);
        }
      } else {
        CpAsyncCg16Partial(dst_s, x, 0);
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
      acc, smem_raw, ids_dst_s, dst_plane, add_plane, gate_f32, q8_dst, q8_dst_layout, glu_op,
      glu_limit, dst_bf16, row_base_global, valid_rows, col_low, col_diff, ncols_dst,
      stride_col_dst, stride_col_add, tid, warp_id, lane, warp_m, warp_n);
#else
  GGML_UNUSED_VARS(x, x_gate, y, ids_dst, tile_spec, dst, add, gate_f32, q8_dst, q8_dst_layout,
                   glu_op, glu_limit, dst_bf16, nrows_x, ncols_dst, blocks_per_row, stride_row_x,
                   stride_channel_x, stride_sample_x, total_x_bytes, ncols_y, stride_channel_y,
                   stride_sample_y, stride_col_dst, stride_channel_dst, stride_sample_dst,
                   stride_col_add, stride_channel_add, stride_sample_add, nchannels_y,
                   channel_ratio, sample_ratio, m_tiles, n_tiles);
#endif
}


template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStagesY,
          int kMinBlocks, bool kIds, bool kGlu>
cudaError_t DispatchQ4K(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                        float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                        int dst_used, cudaStream_t stream) {
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr size_t kMainNoIds = 2 * static_cast<size_t>(kBM) * kQ4KBlockBytes +
                                kStagesY * static_cast<size_t>(kBN) * kColYBytes;
  constexpr size_t kSmemBytes = TotalSmemOf<kBM, kBN, kIds, kGlu>(kMainNoIds);

  auto kernel = Q4KInt8MmaKernel<kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kStagesY, kMinBlocks,
                                 kIds, kGlu>;
  if constexpr (kSmemBytes > 48 * 1024) {
    static device::PerDeviceMaxSmem smem_cache;
    cudaError_t err = smem_cache.EnsureCurrentDevice(kernel, static_cast<int>(kSmemBytes));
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
      args.dst, args.add, gate_f32, q8_dst, q8_dst_layout, glu_op, glu_limit, dst_bf16,
      static_cast<int>(args.nrows_x), static_cast<int>(args.ncols_dst), blocks_per_row,
      args.stride_row_x, args.stride_channel_x, args.stride_sample_x, args.ncols_y,
      args.stride_channel_y, args.stride_sample_y, args.nrows_dst, args.stride_channel_dst,
      args.stride_sample_dst, args.stride_col_add, args.stride_channel_add, args.stride_sample_add,
      static_cast<int>(args.nchannels_y), channel_ratio, sample_ratio, m_tiles, n_tiles, dst_used,
      kIds ? IdsDstSlotsOf(args, dst_used) : 0);
  return cudaGetLastError();
}

template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStages, int kMinBlocks,
          bool kIds, bool kGlu>
cudaError_t DispatchQ80(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                        float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                        int dst_used, cudaStream_t stream) {
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr size_t kMainNoIds =
      kStages * (static_cast<size_t>(kBM) * 176 + static_cast<size_t>(kBN) * kColYBytes);
  constexpr size_t kSmemBytes = TotalSmemOf<kBM, kBN, kIds, kGlu>(kMainNoIds);

  auto kernel = Q80Int8MmaKernel<kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kStages, kMinBlocks,
                                 kIds, kGlu>;
  if constexpr (kSmemBytes > 48 * 1024) {
    static device::PerDeviceMaxSmem smem_cache;
    cudaError_t err = smem_cache.EnsureCurrentDevice(kernel, static_cast<int>(kSmemBytes));
    if (err != cudaSuccess) return err;
  }

  const int blocks_per_row = static_cast<int>(args.ncols_x / QK8_0);
  const int m_tiles = static_cast<int>((args.nrows_x + kOutRows - 1) / kOutRows);
  const int n_tiles = static_cast<int>((args.ncols_dst + kBN - 1) / kBN);
  const int channel_ratio = static_cast<int>(args.nchannels_y / args.nchannels_x);
  const int sample_ratio = static_cast<int>(args.nsamples_y / args.nsamples_x);
  const int64_t total_x_bytes = TotalXBytes(args, blocks_per_row, kQ80BlockBytes);
  const dim3 grid =
      kIds ? dim3(static_cast<unsigned>(m_tiles), static_cast<unsigned>(args.ntj), 1)
           : dim3(static_cast<unsigned>(m_tiles * n_tiles),
                  static_cast<unsigned>(args.nchannels_y * args.nsamples_y), 1);

  kernel<<<grid, kNumThreads, kSmemBytes, stream>>>(
      args.x, static_cast<const char*>(args.fusion.gate), args.y, args.ids_dst, args.tile_spec,
      args.dst, args.add, gate_f32, q8_dst, q8_dst_layout, glu_op, glu_limit, dst_bf16,
      static_cast<int>(args.nrows_x), static_cast<int>(args.ncols_dst), blocks_per_row,
      args.stride_row_x, args.stride_channel_x, args.stride_sample_x, total_x_bytes, args.ncols_y,
      args.stride_channel_y, args.stride_sample_y, args.nrows_dst, args.stride_channel_dst,
      args.stride_sample_dst, args.stride_col_add, args.stride_channel_add, args.stride_sample_add,
      static_cast<int>(args.nchannels_y), channel_ratio, sample_ratio, m_tiles, n_tiles, dst_used,
      kIds ? IdsDstSlotsOf(args, dst_used) : 0);
  return cudaGetLastError();
}

template <bool kIds, bool kGlu>
cudaError_t LaunchQ4KMode(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                          float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                          int dst_used, cudaStream_t stream) {
  if constexpr (!kIds) {
    const bool needs_out64 =
        kGlu && q8_dst != nullptr && q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_D2S6;
    if (!needs_out64 && args.ncols_dst <= 128) {
      return DispatchQ4K<64, 64, 128, 2, 2, 3, 2, false, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
    return DispatchQ4K<128, 128, 256, 2, 4, 3, 1, false, kGlu>(
        args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
  } else {
    const int64_t cols = static_cast<int64_t>(args.J_best);
    if (cols > 64) {
      return DispatchQ4K<128, 128, 256, 2, 4, 3, 1, true, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
    if constexpr (kGlu) {
      if (q8_dst != nullptr && q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        return DispatchQ4K<128, 64, 256, 4, 2, 2, 1, true, true>(
            args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
      }
    }
    if (cols <= 32) {
      return DispatchQ4K<64, 32, 256, 4, 2, 3, 2, true, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
    return DispatchQ4K<64, 64, 256, 4, 2, 3, 2, true, kGlu>(
        args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
  }
}


template <bool kIds, bool kGlu>
cudaError_t LaunchQ80Mode(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                          float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                          int dst_used, cudaStream_t stream) {
  if constexpr (!kIds) {
    return DispatchQ80<128, 128, 256, 4, 2, 2, 1, false, kGlu>(
        args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
  } else {
    const int64_t cols = static_cast<int64_t>(args.J_best);
    if (cols > 64) {
      return DispatchQ80<128, 128, 256, 4, 2, 2, 1, true, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
    if constexpr (kGlu) {
      if (cols > 32 || (q8_dst != nullptr && q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_D2S6)) {
        return DispatchQ80<128, 64, 256, 4, 2, 2, 1, true, true>(
            args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
      }
    }
    if (cols <= 32) {
      return DispatchQ80<64, 32, 256, 4, 2, 3, 2, true, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
    return DispatchQ80<64, 64, 256, 4, 2, 2, 2, true, kGlu>(
        args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
  }
}



#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t UnpackQ5Lo(uint32_t q, uint32_t qh, int l) {
  const uint32_t vh = qh >> (4 * l);
  return (q & 0x0F0F0F0FU) | ((vh << 4) & 0x00000010U) | ((vh << 11) & 0x00001000U) |
         ((vh << 18) & 0x00100000U) | ((vh << 25) & 0x10000000U);
}

__device__ __forceinline__ uint32_t UnpackQ5Hi(uint32_t q, uint32_t qh, int l) {
  const uint32_t vh = qh >> (4 * l);
  return ((q >> 4) & 0x0F0F0F0FU) | ((vh >> 12) & 0x00000010U) | ((vh >> 5) & 0x00001000U) |
         ((vh << 2) & 0x00100000U) | ((vh << 9) & 0x10000000U);
}
#endif

// ---------------------------------------------------------------------------
// Q4_0 / Q4_1 / Q5_0 / Q5_1 kernel: BK_X=256 (8 contiguous 32-element blocks:
// 144 / 160 / 176 / 192 B/row = 9 / 10 / 11 / 12 x CpAsyncCg16), BK_Y=128.
// ---------------------------------------------------------------------------
template <ggml_type kType, int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN,
          int kStagesY, int kMinBlocks, bool kIds, bool kGlu>
__launch_bounds__(kNumThreads, kMinBlocks) __global__
    void Q40Q51Int8MmaKernel(const char* __restrict__ x, const char* __restrict__ x_gate,
                             const int* __restrict__ y, const int32_t* __restrict__ ids_dst,
                             const ggml_cuda_mm_id_tile_spec* __restrict__ tile_spec,
                             float* __restrict__ dst, const float* __restrict__ add,
                             const float* __restrict__ gate_f32, void* __restrict__ q8_dst,
                             int q8_dst_layout, ggml_glu_op glu_op, float glu_limit, bool dst_bf16,
                             int nrows_x, int ncols_dst, int x_stages_per_row, int64_t stride_row_x,
                             int64_t stride_channel_x, int64_t stride_sample_x, int64_t ncols_y,
                             int64_t stride_channel_y, int64_t stride_sample_y,
                             int64_t stride_col_dst, int64_t stride_channel_dst,
                             int64_t stride_sample_dst, int64_t stride_col_add,
                             int64_t stride_channel_add, int64_t stride_sample_add,
                             int nchannels_y, int channel_ratio, int sample_ratio, int m_tiles,
                             int n_tiles, int dst_used, int dst_slots) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(kType == GGML_TYPE_Q4_0 || kType == GGML_TYPE_Q4_1 || kType == GGML_TYPE_Q5_0 ||
                kType == GGML_TYPE_Q5_1);
  constexpr int kBlockBytes = kType == GGML_TYPE_Q4_0   ? kQ40BlockBytes
                              : kType == GGML_TYPE_Q4_1 ? kQ41BlockBytes
                              : kType == GGML_TYPE_Q5_0 ? kQ50BlockBytes
                                                        : kQ51BlockBytes;
  constexpr int kRowXBytes = 8 * kBlockBytes;  // 144, 160, 176, or 192 B
  constexpr int kRowXU4 = kRowXBytes / 16;     // 9, 10, 11, or 12
  constexpr int kRowXU32 = kRowXBytes / 4;     // 36, 40, 44, or 48
  constexpr bool kHasMinTerm = (kType == GGML_TYPE_Q4_1 || kType == GGML_TYPE_Q5_1);
  constexpr bool kIsDs4Layout = (kType != GGML_TYPE_Q5_0);
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr int kStagesX = 2;
  static_assert(kWarpsM * kWarpsN == kNumThreads / 32);
  constexpr int kWarpM = kBM / kWarpsM;
  constexpr int kWarpN = kBN / kWarpsN;
  constexpr int kMTiles = kWarpM / 16;
  constexpr int kNTiles = kWarpN / 8;

  extern __shared__ uint8_t smem_raw[];
  constexpr size_t kStageXBytes = static_cast<size_t>(kBM) * kRowXBytes;
  constexpr size_t kStageYBytes = static_cast<size_t>(kBN) * kColYBytes;
  constexpr size_t kIdsOff =
      IdsOffsetOf<kBM, kBN, kIds, kGlu>(kStagesX * kStageXBytes + kStagesY * kStageYBytes);
  uint8_t* const smem_x_base = smem_raw;
  uint8_t* const smem_y_base = smem_x_base + kStagesX * kStageXBytes;
  int32_t* const ids_dst_s = kIds ? reinterpret_cast<int32_t*>(smem_raw + kIdsOff) : nullptr;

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
    if (col_diff <= 0) return;
    if (tid < kBN) {
      ids_dst_s[tid] = tid < col_diff ? MapIdsDstCol(ids_dst[col_low + tid], dst_used, dst_slots)
                                      : 0;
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
    if (col_diff <= 0) return;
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

  constexpr int kTotalXU4 = kBM * kRowXU4;
  auto issue_x = [&](int x_stage, int x_buf) {
    uint4* const sx_u4 =
        reinterpret_cast<uint4*>(smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes);
#pragma unroll
    for (int idx = tid; idx < kTotalXU4; idx += kNumThreads) {
      const int r = idx / kRowXU4;
      const int v = idx % kRowXU4;
      const int local_r = kGlu ? (r & (kOutRows - 1)) : r;
      if (local_r < valid_rows) {
        const char* src_ptr = (kGlu && r >= kOutRows) ? x_gate : x;
        const int64_t blk = base_block_x + static_cast<int64_t>(local_r) * stride_row_x +
                            static_cast<int64_t>(x_stage) * 8;
        const uint4* gx_u4 = reinterpret_cast<const uint4*>(src_ptr + blk * kBlockBytes);
        CpAsyncCg16(&sx_u4[idx], &gx_u4[v]);
      } else {
        CpAsyncCg16Partial(&sx_u4[idx], x, 0);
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

  auto compute_half = [&](const uint32_t* sx_u32, const uint32_t* sy_u32, int half_idx) {
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int b = half_idx * 4 + kb;
      uint32_t a0[kMTiles], a1[kMTiles], a2[kMTiles], a3[kMTiles];
      float2 dm0_f[kMTiles], dm8_f[kMTiles];
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const int r0 = warp_row0 + m * 16 + g;
        const int r8 = r0 + 8;
        const uint32_t* row0 = sx_u32 + static_cast<size_t>(r0) * kRowXU32;
        const uint32_t* row8 = sx_u32 + static_cast<size_t>(r8) * kRowXU32;

        if constexpr (kType == GGML_TYPE_Q4_0) {
          const uint32_t off = static_cast<uint32_t>(b * kQ40BlockBytes);
          const uint8_t* row0_b = reinterpret_cast<const uint8_t*>(row0);
          const uint8_t* row8_b = reinterpret_cast<const uint8_t*>(row8);
          const float d0 = __half2float(*reinterpret_cast<const half*>(row0_b + off));
          const float d8 = __half2float(*reinterpret_cast<const half*>(row8_b + off));
          dm0_f[m] = make_float2(d0, 0.0f);
          dm8_f[m] = make_float2(d8, 0.0f);
          const uint32_t qs_off = off + 2U + static_cast<uint32_t>(l * 4);
          uint32_t q0, q8;
          if ((kb & 1) == 0) {
            const uint32_t w = qs_off >> 2;
            q0 = __funnelshift_r(row0[w], row0[w + 1], 16U);
            q8 = __funnelshift_r(row8[w], row8[w + 1], 16U);
          } else {
            const uint32_t w = qs_off >> 2;
            q0 = row0[w];
            q8 = row8[w];
          }
          a0[m] = __vsub4(q0 & 0x0F0F0F0FU, 0x08080808U);
          a1[m] = __vsub4(q8 & 0x0F0F0F0FU, 0x08080808U);
          a2[m] = __vsub4((q0 >> 4) & 0x0F0F0F0FU, 0x08080808U);
          a3[m] = __vsub4((q8 >> 4) & 0x0F0F0F0FU, 0x08080808U);
        } else if constexpr (kType == GGML_TYPE_Q4_1) {
          const uint32_t u = static_cast<uint32_t>(b * 5);
          dm0_f[m] = __half22float2(*reinterpret_cast<const half2*>(&row0[u]));
          dm8_f[m] = __half22float2(*reinterpret_cast<const half2*>(&row8[u]));
          const uint32_t q0 = row0[u + 1U + static_cast<uint32_t>(l)];
          const uint32_t q8 = row8[u + 1U + static_cast<uint32_t>(l)];
          a0[m] = q0 & 0x0F0F0F0FU;
          a1[m] = q8 & 0x0F0F0F0FU;
          a2[m] = (q0 >> 4) & 0x0F0F0F0FU;
          a3[m] = (q8 >> 4) & 0x0F0F0F0FU;
        } else if constexpr (kType == GGML_TYPE_Q5_0) {
          const uint32_t off = static_cast<uint32_t>(b * kQ50BlockBytes);
          const uint8_t* row0_b = reinterpret_cast<const uint8_t*>(row0);
          const uint8_t* row8_b = reinterpret_cast<const uint8_t*>(row8);
          dm0_f[m] = make_float2(__half2float(*reinterpret_cast<const half*>(row0_b + off)), 0.0f);
          dm8_f[m] = make_float2(__half2float(*reinterpret_cast<const half*>(row8_b + off)), 0.0f);
          const uint32_t qh_off = off + 2U;
          const uint32_t qs_off = off + 6U + static_cast<uint32_t>(l * 4);
          uint32_t qh0, qh8, q0, q8;
          if ((kb & 1) == 0) {
            const uint32_t wh = qh_off >> 2;
            qh0 = __funnelshift_r(row0[wh], row0[wh + 1], 16U);
            qh8 = __funnelshift_r(row8[wh], row8[wh + 1], 16U);
            const uint32_t w = qs_off >> 2;
            q0 = __funnelshift_r(row0[w], row0[w + 1], 16U);
            q8 = __funnelshift_r(row8[w], row8[w + 1], 16U);
          } else {
            const uint32_t wh = qh_off >> 2;
            qh0 = row0[wh];
            qh8 = row8[wh];
            const uint32_t w = qs_off >> 2;
            q0 = row0[w];
            q8 = row8[w];
          }
          a0[m] = __vsub4(UnpackQ5Lo(q0, qh0, l), 0x10101010U);
          a1[m] = __vsub4(UnpackQ5Lo(q8, qh8, l), 0x10101010U);
          a2[m] = __vsub4(UnpackQ5Hi(q0, qh0, l), 0x10101010U);
          a3[m] = __vsub4(UnpackQ5Hi(q8, qh8, l), 0x10101010U);
        } else {
          // GGML_TYPE_Q5_1: 24 B/block = 6 u32 (half2 dm, u32 qh, 4 x u32 qs).
          const uint32_t u = static_cast<uint32_t>(b * 6);
          dm0_f[m] = __half22float2(*reinterpret_cast<const half2*>(&row0[u]));
          dm8_f[m] = __half22float2(*reinterpret_cast<const half2*>(&row8[u]));
          const uint32_t qh0 = row0[u + 1U];
          const uint32_t qh8 = row8[u + 1U];
          const uint32_t q0 = row0[u + 2U + static_cast<uint32_t>(l)];
          const uint32_t q8 = row8[u + 2U + static_cast<uint32_t>(l)];
          a0[m] = UnpackQ5Lo(q0, qh0, l);
          a1[m] = UnpackQ5Lo(q8, qh8, l);
          a2[m] = UnpackQ5Hi(q0, qh0, l);
          a3[m] = UnpackQ5Hi(q8, qh8, l);
        }
      }

      const uint32_t y_qs_off = 4U + static_cast<uint32_t>(kb * 8 + l);
#pragma unroll
      for (int n = 0; n < kNTiles; ++n) {
        const int col_b = warp_col0 + n * 8 + g;
        const uint32_t* col_b_u32 = sy_u32 + static_cast<size_t>(col_b) * kColYU32;
        const uint32_t b0 = col_b_u32[y_qs_off];
        const uint32_t b1 = col_b_u32[y_qs_off + 4U];

        const int c0 = warp_col0 + n * 8 + l * 2;
        int32_t c[kMTiles][4];
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
          MmaS8S8S32Zero(c[m], a0[m], a1[m], a2[m], a3[m], b0, b1);
        }
        if constexpr (kHasMinTerm) {
          const float2 y_ds0 =
              __half22float2(*reinterpret_cast<const half2*>(&sy_u32[c0 * kColYU32 + kb]));
          const float2 y_ds1 =
              __half22float2(*reinterpret_cast<const half2*>(&sy_u32[(c0 + 1) * kColYU32 + kb]));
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
        } else {
          const float dB0 = kIsDs4Layout
                                ? __half2float(
                                      *reinterpret_cast<const __half*>(&sy_u32[c0 * kColYU32 + kb]))
                                : *reinterpret_cast<const float*>(&sy_u32[c0 * kColYU32 + kb]);
          const float dB1 = kIsDs4Layout
                                ? __half2float(*reinterpret_cast<const __half*>(
                                      &sy_u32[(c0 + 1) * kColYU32 + kb]))
                                : *reinterpret_cast<const float*>(
                                      &sy_u32[(c0 + 1) * kColYU32 + kb]);
#pragma unroll
          for (int m = 0; m < kMTiles; ++m) {
            acc[m][n][0] = fmaf(static_cast<float>(c[m][0]), dm0_f[m].x * dB0, acc[m][n][0]);
            acc[m][n][1] = fmaf(static_cast<float>(c[m][1]), dm0_f[m].x * dB1, acc[m][n][1]);
            acc[m][n][2] = fmaf(static_cast<float>(c[m][2]), dm8_f[m].x * dB0, acc[m][n][2]);
            acc[m][n][3] = fmaf(static_cast<float>(c[m][3]), dm8_f[m].x * dB1, acc[m][n][3]);
          }
        }
      }
    }
  };

  if constexpr (kStagesY == 3) {
    issue_x(0, 0);
    issue_y(0, 0);
    CpAsyncCommit();
    issue_y(1, 1);
    CpAsyncCommit();

    int y_buf0 = 0;
    int y_buf1 = 1;
    int y_buf2 = 2;
    for (int x_stage = 0; x_stage < x_stages_per_row; ++x_stage) {
      const int x_buf = x_stage & 1;
      const bool has_next_x = (x_stage + 1) < x_stages_per_row;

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

      const int old0 = y_buf0;
      y_buf0 = y_buf2;
      y_buf2 = y_buf1;
      y_buf1 = old0;
    }
  } else {
    issue_x(0, 0);
    issue_y(0, 0);
    CpAsyncCommit();

    for (int x_stage = 0; x_stage < x_stages_per_row; ++x_stage) {
      const int x_buf = x_stage & 1;
      const bool has_next_x = (x_stage + 1) < x_stages_per_row;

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
      acc, smem_raw, ids_dst_s, dst_plane, add_plane, gate_f32, q8_dst, q8_dst_layout, glu_op,
      glu_limit, dst_bf16, row_base_global, valid_rows, col_low, col_diff, ncols_dst,
      stride_col_dst, stride_col_add, tid, warp_id, lane, warp_m, warp_n);
#else
  GGML_UNUSED_VARS(x, x_gate, y, ids_dst, tile_spec, dst, add, gate_f32, q8_dst, q8_dst_layout,
                   glu_op, glu_limit, dst_bf16, nrows_x, ncols_dst, x_stages_per_row, stride_row_x,
                   stride_channel_x, stride_sample_x, ncols_y, stride_channel_y, stride_sample_y,
                   stride_col_dst, stride_channel_dst, stride_sample_dst, stride_col_add,
                   stride_channel_add, stride_sample_add, nchannels_y, channel_ratio, sample_ratio,
                   m_tiles, n_tiles, dst_used, dst_slots);
#endif
}

template <ggml_type kType, int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN,
          int kStagesY, int kMinBlocks, bool kIds, bool kGlu>
cudaError_t DispatchQ40Q51(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                           float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                           int dst_used, cudaStream_t stream) {
  constexpr int kBlockBytes = kType == GGML_TYPE_Q4_0   ? kQ40BlockBytes
                              : kType == GGML_TYPE_Q4_1 ? kQ41BlockBytes
                              : kType == GGML_TYPE_Q5_0 ? kQ50BlockBytes
                                                        : kQ51BlockBytes;
  constexpr int kRowXBytes = 8 * kBlockBytes;
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr size_t kMainNoIds = 2 * static_cast<size_t>(kBM) * kRowXBytes +
                                kStagesY * static_cast<size_t>(kBN) * kColYBytes;
  constexpr size_t kSmemBytes = TotalSmemOf<kBM, kBN, kIds, kGlu>(kMainNoIds);

  auto kernel = Q40Q51Int8MmaKernel<kType, kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kStagesY,
                                    kMinBlocks, kIds, kGlu>;
  if constexpr (kSmemBytes > 48 * 1024) {
    static device::PerDeviceMaxSmem smem_cache;
    cudaError_t err = smem_cache.EnsureCurrentDevice(kernel, static_cast<int>(kSmemBytes));
    if (err != cudaSuccess) return err;
  }

  const int x_stages_per_row = static_cast<int>(args.ncols_x / QK_K);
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
      args.dst, args.add, gate_f32, q8_dst, q8_dst_layout, glu_op, glu_limit, dst_bf16,
      static_cast<int>(args.nrows_x), static_cast<int>(args.ncols_dst), x_stages_per_row,
      args.stride_row_x, args.stride_channel_x, args.stride_sample_x, args.ncols_y,
      args.stride_channel_y, args.stride_sample_y, args.nrows_dst, args.stride_channel_dst,
      args.stride_sample_dst, args.stride_col_add, args.stride_channel_add, args.stride_sample_add,
      static_cast<int>(args.nchannels_y), channel_ratio, sample_ratio, m_tiles, n_tiles, dst_used,
      kIds ? IdsDstSlotsOf(args, dst_used) : 0);
  return cudaGetLastError();
}

template <ggml_type kType, bool kIds, bool kGlu>
cudaError_t LaunchQ40Q51Mode(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                             float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                             int dst_used, cudaStream_t stream) {
  // Q4_0 (144 B/row) and Q4_1 (160 B/row) fit 3 Y-stages within 96 KiB + 512 B;
  // Q5_0 (176 B/row) and Q5_1 (192 B/row) use 2 Y-stages for 128x128 / 64x64.
  constexpr int kStages128 = (kType == GGML_TYPE_Q4_0 || kType == GGML_TYPE_Q4_1) ? 3 : 2;
  constexpr int kStages64 = (kType == GGML_TYPE_Q4_0 || kType == GGML_TYPE_Q4_1) ? 3 : 2;
  if constexpr (!kIds) {
    const bool needs_out64 =
        kGlu && q8_dst != nullptr && q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_D2S6;
    if (!needs_out64 && args.ncols_dst <= 128) {
      return DispatchQ40Q51<kType, 64, 64, 128, 2, 2, kStages64, 2, false, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
    return DispatchQ40Q51<kType, 128, 128, 256, 2, 4, kStages128, 1, false, kGlu>(
        args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
  } else {
    const int64_t cols = static_cast<int64_t>(args.J_best);
    if (cols > 64) {
      return DispatchQ40Q51<kType, 128, 128, 256, 2, 4, kStages128, 1, true, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
    if constexpr (kGlu) {
      if (q8_dst != nullptr && q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        return DispatchQ40Q51<kType, 128, 64, 256, 4, 2, 2, 1, true, true>(
            args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
      }
    }
    if (cols <= 32) {
      return DispatchQ40Q51<kType, 64, 32, 256, 4, 2, 3, 2, true, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
    return DispatchQ40Q51<kType, 64, 64, 256, 4, 2, kStages64, 2, true, kGlu>(
        args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
  }
}

template <bool kIds, bool kGlu>
cudaError_t LaunchByType(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                         float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                         int dst_used, cudaStream_t stream) {
  switch (args.type_x) {
    case GGML_TYPE_Q4_0:
      return LaunchQ40Q51Mode<GGML_TYPE_Q4_0, kIds, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    case GGML_TYPE_Q4_1:
      return LaunchQ40Q51Mode<GGML_TYPE_Q4_1, kIds, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    case GGML_TYPE_Q5_0:
      return LaunchQ40Q51Mode<GGML_TYPE_Q5_0, kIds, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    case GGML_TYPE_Q5_1:
      return LaunchQ40Q51Mode<GGML_TYPE_Q5_1, kIds, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    case GGML_TYPE_Q2_K:
      return LaunchQ2KInt8Mma(args, kIds, kGlu, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout,
                              dst_bf16, dst_used, stream);
    case GGML_TYPE_Q3_K:
      return LaunchQ3KInt8Mma(args, kIds, kGlu, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout,
                              dst_bf16, dst_used, stream);
    case GGML_TYPE_Q4_K:
      return LaunchQ4KMode<kIds, kGlu>(args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout,
                                       dst_bf16, dst_used, stream);
    case GGML_TYPE_Q5_K:
      return LaunchQ5KInt8Mma(args, kIds, kGlu, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout,
                              dst_bf16, dst_used, stream);
    case GGML_TYPE_Q6_K:
      return LaunchQ6KInt8Mma(args, kIds, kGlu, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout,
                              dst_bf16, dst_used, stream);
    case GGML_TYPE_IQ4_XS:
      return LaunchIq4XsInt8Mma(args, kIds, kGlu, gate_f32, glu_op, glu_limit, q8_dst,
                                q8_dst_layout, dst_bf16, dst_used, stream);
    case GGML_TYPE_IQ4_NL:
      return LaunchIq4NlInt8Mma(args, kIds, kGlu, gate_f32, glu_op, glu_limit, q8_dst,
                                q8_dst_layout, dst_bf16, dst_used, stream);
    case GGML_TYPE_Q8_0:
      return LaunchQ80Mode<kIds, kGlu>(args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout,
                                       dst_bf16, dst_used, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace

bool CanUseQ4KQ80Int8Mma(int device_cc, const mmq_args& args, bool dst_bf16) {
  if (!ampere_mma_available(device_cc)) {
    return false;
  }
  // Largest 128x128 MoE instantiation (Q6_K) requires 98,816 B (96 KiB + 512 B).
  const size_t smpbo = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
  if (smpbo < 96 * 1024 + 512) {
    return false;
  }
  if (!IsSupportedInt8MmaType(args.type_x)) {
    return false;
  }
  const int blck = BlockElementsOf(args.type_x);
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
  if (args.type_x == GGML_TYPE_Q4_0 || args.type_x == GGML_TYPE_Q4_1 ||
      args.type_x == GGML_TYPE_Q5_0 || args.type_x == GGML_TYPE_Q5_1) {
    const int64_t bbytes =
        args.type_x == GGML_TYPE_Q4_0   ? kQ40BlockBytes
        : args.type_x == GGML_TYPE_Q4_1 ? kQ41BlockBytes
        : args.type_x == GGML_TYPE_Q5_0 ? kQ50BlockBytes
                                        : kQ51BlockBytes;
    if (((args.stride_row_x * bbytes) & 15LL) != 0 ||
        (args.nchannels_x > 1 && ((args.stride_channel_x * bbytes) & 15LL) != 0) ||
        (args.nsamples_x > 1 && ((args.stride_sample_x * bbytes) & 15LL) != 0)) {
      return false;
    }
  }
  const bool has_ids = args.ids_dst != nullptr;
  if (has_ids != (args.tile_spec != nullptr)) {
    return false;
  }
  const bool has_gate = args.fusion.gate != nullptr;
  if (has_gate) {
    if (args.add != nullptr || (reinterpret_cast<uintptr_t>(args.fusion.gate) & 15U) != 0) {
      return false;
    }
  }
  if (args.q8_dst != nullptr) {
    if (!has_gate || args.add != nullptr || args.nchannels_y != 1 || args.nsamples_x != 1 ||
        args.nsamples_y != 1 || (!has_ids && args.nchannels_x != 1) ||
        (args.nrows_x % QK8_1_MMQ) != 0 ||
        (args.q8_dst_layout != MMQ_Q8_1_DS_LAYOUT_D4 &&
         args.q8_dst_layout != MMQ_Q8_1_DS_LAYOUT_DS4 &&
         args.q8_dst_layout != MMQ_Q8_1_DS_LAYOUT_D2S6)) {
      return false;
    }
  }
  if (dst_bf16) {
    if (!has_ids || has_gate || args.q8_dst != nullptr || args.add != nullptr) {
      return false;
    }
  }
  if (has_ids) {
    // Routed MoE: gate on profitable tile widths (J_best in [32, 128]).
    if (args.ntj <= 0 || args.ntj > 65535 || args.J_best < 32 || args.J_best > 128 ||
        args.nchannels_x <= 0 || args.nchannels_y != 1 || args.nsamples_x != 1 ||
        args.nsamples_y != 1) {
      return false;
    }
  } else {
    // Dense / batched-head: gate on measured profitable column thresholds.
    // For types where upstream MMQ does not support fused gate+up+GLU
    // (Q4_0..Q5_1, Q2_K, Q3_K, IQ4_NL), this kernel is the only fused path so
    // any column count >= 1 is accepted when `has_gate` is set.
    if (!(has_gate && !ggml_cuda_mmq_fusion_supported(args.type_x))) {
      // Q4_0..Q5_1 / Q2_K >= 64; Q4_K/Q5_K/Q6_K >= 128; Q8_0 >= 256;
      // Q3_K/IQ4_XS >= 4096; IQ4_NL >= 6144.
      const int64_t min_cols =
          (args.type_x == GGML_TYPE_Q4_0 || args.type_x == GGML_TYPE_Q4_1 ||
           args.type_x == GGML_TYPE_Q5_0 || args.type_x == GGML_TYPE_Q5_1 ||
           args.type_x == GGML_TYPE_Q2_K)
              ? 64
          : (args.type_x == GGML_TYPE_Q8_0)                                   ? 256
          : (args.type_x == GGML_TYPE_Q3_K || args.type_x == GGML_TYPE_IQ4_XS) ? 4096
          : (args.type_x == GGML_TYPE_IQ4_NL)                                 ? 6144
                                                                              : 128;
      if (args.ncols_dst < min_cols) {
        return false;
      }
    }
    const int64_t planes = args.nchannels_y * args.nsamples_y;
    if (planes <= 0 || planes > 65535 || args.nchannels_x <= 0 || args.nsamples_x <= 0 ||
        args.nchannels_y % args.nchannels_x != 0 || args.nsamples_y % args.nsamples_x != 0) {
      return false;
    }
  }
  return true;
}

cudaError_t LaunchQ4KQ80Int8Mma(const mmq_args& args, cudaStream_t stream, bool dst_bf16,
                                int dst_used) {
  const bool has_ids = args.ids_dst != nullptr;
  const bool has_gate = args.fusion.gate != nullptr;
  if (has_ids) {
    return has_gate ? LaunchByType<true, true>(args, nullptr, args.fusion.glu_op,
                                               args.fusion.glu_limit, args.q8_dst,
                                               args.q8_dst_layout, dst_bf16, dst_used, stream)
                    : LaunchByType<true, false>(args, nullptr, args.fusion.glu_op,
                                                args.fusion.glu_limit, args.q8_dst,
                                                args.q8_dst_layout, dst_bf16, dst_used, stream);
  }
  return has_gate ? LaunchByType<false, true>(args, nullptr, args.fusion.glu_op,
                                              args.fusion.glu_limit, args.q8_dst,
                                              args.q8_dst_layout, dst_bf16, 0, stream)
                  : LaunchByType<false, false>(args, nullptr, args.fusion.glu_op,
                                               args.fusion.glu_limit, args.q8_dst,
                                               args.q8_dst_layout, dst_bf16, 0, stream);
}

cudaError_t LaunchQ4KQ80Int8MmaPairGluUp(const mmq_args& args, const float* gate,
                                         ggml_glu_op glu_op, float limit, void* q8_dst,
                                         int q8_dst_layout, cudaStream_t stream) {
  if (args.ids_dst == nullptr || gate == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (q8_dst != nullptr && ((args.nrows_x % QK8_1_MMQ) != 0 ||
                            (q8_dst_layout != MMQ_Q8_1_DS_LAYOUT_D4 &&
                             q8_dst_layout != MMQ_Q8_1_DS_LAYOUT_DS4 &&
                             q8_dst_layout != MMQ_Q8_1_DS_LAYOUT_D2S6))) {
    return cudaErrorInvalidValue;
  }
  return LaunchByType<true, false>(args, gate, glu_op, limit, q8_dst, q8_dst_layout, false, 0,
                                   stream);
}

}  // namespace llmp::kernels::ggml

