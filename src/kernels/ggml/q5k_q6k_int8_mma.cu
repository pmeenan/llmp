// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Blackwell sm_121a cp.async-pipelined INT8 MMA GEMM for GGUF Q5_K and Q6_K.

#include "kernels/ggml/q4k_q80_int8_mma_common.cuh"

namespace llmp::kernels::ggml::int8_mma_detail {
namespace {

static_assert(kInt8MmaMinCudaArch > 0);

// ---------------------------------------------------------------------------
// Q5_K kernel: BK_X=256 (1 block_q5_K = 176 B = 11 x 16 B, bank-conflict-free),
// BK_Y=128 (144 B/col). DS4 layout, same UnpackQ4KScales + 5th bit from qh[32].
// ---------------------------------------------------------------------------
template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStagesY,
          int kMinBlocks, bool kIds, bool kGlu>
__launch_bounds__(kNumThreads, kMinBlocks) __global__
    void Q5KInt8MmaKernel(const char* __restrict__ x, const char* __restrict__ x_gate,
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
  constexpr size_t kStageXBytes = static_cast<size_t>(kBM) * kQ5KBlockBytes;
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

  constexpr int kTotalXU4 = kBM * kQ5KU4;
  auto issue_x = [&](int x_stage, int x_buf) {
    uint4* const sx_u4 =
        reinterpret_cast<uint4*>(smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes);
#pragma unroll
    for (int idx = tid; idx < kTotalXU4; idx += kNumThreads) {
      const int r = idx / kQ5KU4;
      const int v = idx % kQ5KU4;
      const int local_r = kGlu ? (r & (kOutRows - 1)) : r;
      if (local_r < valid_rows) {
        const char* src_ptr = (kGlu && r >= kOutRows) ? x_gate : x;
        const int64_t blk = base_block_x + static_cast<int64_t>(local_r) * stride_row_x + x_stage;
        const uint4* gx_u4 = reinterpret_cast<const uint4*>(src_ptr + blk * kQ5KBlockBytes);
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
    uint32_t qh0_lo[kMTiles], qh0_hi[kMTiles], qh8_lo[kMTiles], qh8_hi[kMTiles];
#pragma unroll
    for (int m = 0; m < kMTiles; ++m) {
      const int r0 = warp_row0 + m * 16 + g;
      const int r8 = r0 + 8;
      const uint32_t* row0 = sx_u32 + static_cast<size_t>(r0) * kQ5KU32;
      const uint32_t* row8 = sx_u32 + static_cast<size_t>(r8) * kQ5KU32;
      dm0_h[m] = __hmul2(*reinterpret_cast<const half2*>(&row0[0]), make_half2(1.0f, -1.0f));
      dm8_h[m] = __hmul2(*reinterpret_cast<const half2*>(&row8[0]), make_half2(1.0f, -1.0f));
      sc0[m] = UnpackQ4KScales(row0[1], row0[2], row0[3], half);
      mn0[m] = UnpackQ4KScales(row0[1], row0[2], row0[3], half + 2);
      sc8[m] = UnpackQ4KScales(row8[1], row8[2], row8[3], half);
      mn8[m] = UnpackQ4KScales(row8[1], row8[2], row8[3], half + 2);
      qh0_lo[m] = row0[4U + static_cast<uint32_t>(l)];
      qh0_hi[m] = row0[8U + static_cast<uint32_t>(l)];
      qh8_lo[m] = row8[4U + static_cast<uint32_t>(l)];
      qh8_hi[m] = row8[8U + static_cast<uint32_t>(l)];
    }

#pragma unroll
    for (int p_local = 0; p_local < 2; ++p_local) {
      const int p = half * 2 + p_local;
      const uint32_t qs_off = 12U + static_cast<uint32_t>(p * 8 + l);
      uint32_t q0_lo[kMTiles], q0_hi[kMTiles], q8_lo[kMTiles], q8_hi[kMTiles];
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const int r0 = warp_row0 + m * 16 + g;
        const int r8 = r0 + 8;
        const uint32_t* row0 = sx_u32 + static_cast<size_t>(r0) * kQ5KU32;
        const uint32_t* row8 = sx_u32 + static_cast<size_t>(r8) * kQ5KU32;
        q0_lo[m] = row0[qs_off];
        q0_hi[m] = row0[qs_off + 4U];
        q8_lo[m] = row8[qs_off];
        q8_hi[m] = row8[qs_off + 4U];
      }

#pragma unroll
      for (int nib = 0; nib < 2; ++nib) {
        const int kb = p_local * 2 + nib;
        const int qh_shift = p * 2 + nib;
        uint32_t a0[kMTiles], a1[kMTiles], a2[kMTiles], a3[kMTiles];
        float2 dm0_f[kMTiles], dm8_f[kMTiles];
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
          const uint32_t h0_lo = ((qh0_lo[m] >> qh_shift) << 4) & 0x10101010U;
          const uint32_t h8_lo = ((qh8_lo[m] >> qh_shift) << 4) & 0x10101010U;
          const uint32_t h0_hi = ((qh0_hi[m] >> qh_shift) << 4) & 0x10101010U;
          const uint32_t h8_hi = ((qh8_hi[m] >> qh_shift) << 4) & 0x10101010U;
          if (nib == 0) {
            a0[m] = (q0_lo[m] & 0x0F0F0F0FU) | h0_lo;
            a1[m] = (q8_lo[m] & 0x0F0F0F0FU) | h8_lo;
            a2[m] = (q0_hi[m] & 0x0F0F0F0FU) | h0_hi;
            a3[m] = (q8_hi[m] & 0x0F0F0F0FU) | h8_hi;
          } else {
            a0[m] = ((q0_lo[m] >> 4) & 0x0F0F0F0FU) | h0_lo;
            a1[m] = ((q8_lo[m] >> 4) & 0x0F0F0F0FU) | h8_lo;
            a2[m] = ((q0_hi[m] >> 4) & 0x0F0F0F0FU) | h0_hi;
            a3[m] = ((q8_hi[m] >> 4) & 0x0F0F0F0FU) | h8_hi;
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
// Q6_K kernel: BK_X=256 (1 block_q6_K = 210 B, staged via 14 x 16 B cp.async),
// BK_Y=128 (144 B/col). Uses m16n8k16.s8.s8.s32 with int32 scale accumulation
// across each pair of 16-element sub-blocks (D4 layout, zero min-offset).
// ---------------------------------------------------------------------------
template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStagesY,
          int kRowXBytes, int kMinBlocks, bool kIds, bool kGlu>
__launch_bounds__(kNumThreads, kMinBlocks) __global__
    void Q6KInt8MmaKernel(const char* __restrict__ x, const char* __restrict__ x_gate,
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
  constexpr int kStagesX = 2;
  constexpr int kActiveXU4 = 14;  // shift (0..14) + 210 <= 224 = 14 x 16 B
  static_assert(kWarpsM * kWarpsN == kNumThreads / 32);
  static_assert(kRowXBytes >= 224 && (kRowXBytes & 15) == 0);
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

  constexpr int kTotalXU4 = kBM * kActiveXU4;
  auto issue_x = [&](int x_stage, int x_buf) {
    uint8_t* const sx = smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes;
#pragma unroll
    for (int idx = tid; idx < kTotalXU4; idx += kNumThreads) {
      const int r = idx / kActiveXU4;
      const int v = idx % kActiveXU4;
      const int local_r = kGlu ? (r & (kOutRows - 1)) : r;
      uint8_t* dst_s = sx + static_cast<size_t>(r) * kRowXBytes + static_cast<size_t>(v) * 16;
      if (local_r < valid_rows) {
        const char* src_ptr = (kGlu && r >= kOutRows) ? x_gate : x;
        const int64_t g_off =
            (base_block_x + static_cast<int64_t>(local_r) * stride_row_x + x_stage) *
            kQ6KBlockBytes;
        const int64_t g_addr = (g_off & ~15LL) + static_cast<int64_t>(v) * 16LL;
        if (g_addr + 16LL <= total_x_bytes) {
          CpAsyncCg16(dst_s, src_ptr + g_addr);
        } else if (g_addr < total_x_bytes) {
          CpAsyncCg16Partial(dst_s, src_ptr + g_addr, static_cast<int>(total_x_bytes - g_addr));
        } else {
          CpAsyncCg16Partial(dst_s, src_ptr, 0);
        }
      } else {
        CpAsyncCg16Partial(dst_s, x, 0);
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

  uint32_t row_off_mod16_0[kMTiles];
  uint32_t row_off_mod16_8[kMTiles];
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
    const int r0 = warp_row0 + m * 16 + g;
    const int r8 = r0 + 8;
    const int lr0 = kGlu ? (r0 & (kOutRows - 1)) : r0;
    const int lr8 = kGlu ? (r8 & (kOutRows - 1)) : r8;
    row_off_mod16_0[m] = static_cast<uint32_t>(
        ((base_block_x + static_cast<int64_t>(lr0) * stride_row_x) * kQ6KBlockBytes) & 15LL);
    row_off_mod16_8[m] = static_cast<uint32_t>(
        ((base_block_x + static_cast<int64_t>(lr8) * stride_row_x) * kQ6KBlockBytes) & 15LL);
  }

  auto compute_half = [&](const uint8_t* sx, const uint32_t* sy_u32, int half,
                          uint32_t stage_mod16) {
    float dA0[kMTiles], dA8[kMTiles];
    uint32_t sc0_lo4[kMTiles], sc0_hi4[kMTiles], sc8_lo4[kMTiles], sc8_hi4[kMTiles];
    uint32_t qh0_lo[kMTiles], qh0_hi[kMTiles], qh8_lo[kMTiles], qh8_hi[kMTiles];
    uint32_t sh0_arr[kMTiles], sh8_arr[kMTiles];
#pragma unroll
    for (int m = 0; m < kMTiles; ++m) {
      const int r0 = warp_row0 + m * 16 + g;
      const int r8 = r0 + 8;
      const uint32_t sh0 = (row_off_mod16_0[m] + stage_mod16) & 15U;
      const uint32_t sh8 = (row_off_mod16_8[m] + stage_mod16) & 15U;
      sh0_arr[m] = sh0;
      sh8_arr[m] = sh8;
      const uint8_t* row0_b = sx + static_cast<size_t>(r0) * kRowXBytes;
      const uint8_t* row8_b = sx + static_cast<size_t>(r8) * kRowXBytes;
      const uint32_t* row0_u32 = reinterpret_cast<const uint32_t*>(row0_b);
      const uint32_t* row8_u32 = reinterpret_cast<const uint32_t*>(row8_b);
      dA0[m] = __half2float(*reinterpret_cast<const __half*>(row0_b + sh0 + 208U));
      dA8[m] = __half2float(*reinterpret_cast<const __half*>(row8_b + sh8 + 208U));
      const uint32_t sc_base = 192U + static_cast<uint32_t>(half * 8);
      sc0_lo4[m] = LoadUnalignedU32(row0_u32, sh0 + sc_base);
      sc0_hi4[m] = LoadUnalignedU32(row0_u32, sh0 + sc_base + 4U);
      sc8_lo4[m] = LoadUnalignedU32(row8_u32, sh8 + sc_base);
      sc8_hi4[m] = LoadUnalignedU32(row8_u32, sh8 + sc_base + 4U);
      const uint32_t qh_base = 128U + static_cast<uint32_t>(half * 32 + l * 4);
      qh0_lo[m] = LoadUnalignedU32(row0_u32, sh0 + qh_base);
      qh0_hi[m] = LoadUnalignedU32(row0_u32, sh0 + qh_base + 16U);
      qh8_lo[m] = LoadUnalignedU32(row8_u32, sh8 + qh_base);
      qh8_hi[m] = LoadUnalignedU32(row8_u32, sh8 + qh_base + 16U);
    }

    // Two ql chunks per half: qchunk=0 serves kb=0 (lo nib) and kb=2 (hi nib);
    // qchunk=1 serves kb=1 (lo nib) and kb=3 (hi nib).
#pragma unroll
    for (int qchunk = 0; qchunk < 2; ++qchunk) {
      const uint32_t ql_base = static_cast<uint32_t>(half * 64 + qchunk * 32 + l * 4);
      uint32_t ql0_lo[kMTiles], ql0_hi[kMTiles], ql8_lo[kMTiles], ql8_hi[kMTiles];
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const int r0 = warp_row0 + m * 16 + g;
        const int r8 = r0 + 8;
        const uint32_t* row0_u32 =
            reinterpret_cast<const uint32_t*>(sx + static_cast<size_t>(r0) * kRowXBytes);
        const uint32_t* row8_u32 =
            reinterpret_cast<const uint32_t*>(sx + static_cast<size_t>(r8) * kRowXBytes);
        ql0_lo[m] = LoadUnalignedU32(row0_u32, sh0_arr[m] + ql_base);
        ql0_hi[m] = LoadUnalignedU32(row0_u32, sh0_arr[m] + ql_base + 16U);
        ql8_lo[m] = LoadUnalignedU32(row8_u32, sh8_arr[m] + ql_base);
        ql8_hi[m] = LoadUnalignedU32(row8_u32, sh8_arr[m] + ql_base + 16U);
      }

#pragma unroll
      for (int nib = 0; nib < 2; ++nib) {
        const int kb = nib * 2 + qchunk;  // 0, 2 for qchunk=0; 1, 3 for qchunk=1
        uint32_t a0_lo[kMTiles], a1_lo[kMTiles], a0_hi[kMTiles], a1_hi[kMTiles];
        int32_t s0_a[kMTiles], s0_b[kMTiles], s8_a[kMTiles], s8_b[kMTiles];
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
          uint32_t l0_lo, l8_lo, l0_hi, l8_hi;
          uint32_t h0_lo, h8_lo, h0_hi, h8_hi;
          if (nib == 0) {
            l0_lo = ql0_lo[m] & 0x0F0F0F0FU;
            l8_lo = ql8_lo[m] & 0x0F0F0F0FU;
            l0_hi = ql0_hi[m] & 0x0F0F0F0FU;
            l8_hi = ql8_hi[m] & 0x0F0F0F0FU;
            if (qchunk == 0) {
              h0_lo = (qh0_lo[m] << 4) & 0x30303030U;
              h8_lo = (qh8_lo[m] << 4) & 0x30303030U;
              h0_hi = (qh0_hi[m] << 4) & 0x30303030U;
              h8_hi = (qh8_hi[m] << 4) & 0x30303030U;
            } else {
              h0_lo = ((qh0_lo[m] >> 2) << 4) & 0x30303030U;
              h8_lo = ((qh8_lo[m] >> 2) << 4) & 0x30303030U;
              h0_hi = ((qh0_hi[m] >> 2) << 4) & 0x30303030U;
              h8_hi = ((qh8_hi[m] >> 2) << 4) & 0x30303030U;
            }
          } else {
            l0_lo = (ql0_lo[m] >> 4) & 0x0F0F0F0FU;
            l8_lo = (ql8_lo[m] >> 4) & 0x0F0F0F0FU;
            l0_hi = (ql0_hi[m] >> 4) & 0x0F0F0F0FU;
            l8_hi = (ql8_hi[m] >> 4) & 0x0F0F0F0FU;
            if (qchunk == 0) {
              h0_lo = qh0_lo[m] & 0x30303030U;
              h8_lo = qh8_lo[m] & 0x30303030U;
              h0_hi = qh0_hi[m] & 0x30303030U;
              h8_hi = qh8_hi[m] & 0x30303030U;
            } else {
              h0_lo = (qh0_lo[m] >> 2) & 0x30303030U;
              h8_lo = (qh8_lo[m] >> 2) & 0x30303030U;
              h0_hi = (qh0_hi[m] >> 2) & 0x30303030U;
              h8_hi = (qh8_hi[m] >> 2) & 0x30303030U;
            }
          }
          a0_lo[m] = __vsub4(l0_lo | h0_lo, 0x20202020U);
          a1_lo[m] = __vsub4(l8_lo | h8_lo, 0x20202020U);
          a0_hi[m] = __vsub4(l0_hi | h0_hi, 0x20202020U);
          a1_hi[m] = __vsub4(l8_hi | h8_hi, 0x20202020U);

          const uint32_t sw0 = (nib == 0) ? sc0_lo4[m] : sc0_hi4[m];
          const uint32_t sw8 = (nib == 0) ? sc8_lo4[m] : sc8_hi4[m];
          const int sh_sc = qchunk * 16;
          s0_a[m] = static_cast<int32_t>(static_cast<int8_t>((sw0 >> sh_sc) & 0xFFU));
          s0_b[m] = static_cast<int32_t>(static_cast<int8_t>((sw0 >> (sh_sc + 8)) & 0xFFU));
          s8_a[m] = static_cast<int32_t>(static_cast<int8_t>((sw8 >> sh_sc) & 0xFFU));
          s8_b[m] = static_cast<int32_t>(static_cast<int8_t>((sw8 >> (sh_sc + 8)) & 0xFFU));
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

          int32_t c_lo[kMTiles][4];
          int32_t c_hi[kMTiles][4];
#pragma unroll
          for (int m = 0; m < kMTiles; ++m) {
            MmaS8S8S32ZeroK16(c_lo[m], a0_lo[m], a1_lo[m], b0);
            MmaS8S8S32ZeroK16(c_hi[m], a0_hi[m], a1_hi[m], b1);
          }
#pragma unroll
          for (int m = 0; m < kMTiles; ++m) {
            const int32_t sum0 = s0_a[m] * c_lo[m][0] + s0_b[m] * c_hi[m][0];
            const int32_t sum1 = s0_a[m] * c_lo[m][1] + s0_b[m] * c_hi[m][1];
            const int32_t sum2 = s8_a[m] * c_lo[m][2] + s8_b[m] * c_hi[m][2];
            const int32_t sum3 = s8_a[m] * c_lo[m][3] + s8_b[m] * c_hi[m][3];
            acc[m][n][0] = fmaf(static_cast<float>(sum0), dA0[m] * dB0, acc[m][n][0]);
            acc[m][n][1] = fmaf(static_cast<float>(sum1), dA0[m] * dB1, acc[m][n][1]);
            acc[m][n][2] = fmaf(static_cast<float>(sum2), dA8[m] * dB0, acc[m][n][2]);
            acc[m][n][3] = fmaf(static_cast<float>(sum3), dA8[m] * dB1, acc[m][n][3]);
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
      const uint32_t stage_mod16 = static_cast<uint32_t>((x_stage * kQ6KBlockBytes) & 15);

      CpAsyncWait<1>();
      __syncthreads();

      const uint8_t* const sx = smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes;
      const uint32_t* const sy0 =
          reinterpret_cast<const uint32_t*>(smem_y_base + static_cast<size_t>(y_buf0) * kStageYBytes);
      compute_half(sx, sy0, 0, stage_mod16);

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
      compute_half(sx, sy1, 1, stage_mod16);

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
      const uint32_t stage_mod16 = static_cast<uint32_t>((x_stage * kQ6KBlockBytes) & 15);

      issue_y(x_stage * 2 + 1, 1);
      CpAsyncCommit();
      CpAsyncWait<1>();
      __syncthreads();

      const uint8_t* const sx = smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes;
      const uint32_t* const sy0 = reinterpret_cast<const uint32_t*>(smem_y_base);
      compute_half(sx, sy0, 0, stage_mod16);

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
      compute_half(sx, sy1, 1, stage_mod16);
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
                   stride_channel_x, stride_sample_x, total_x_bytes, ncols_y, stride_channel_y,
                   stride_sample_y, stride_col_dst, stride_channel_dst, stride_sample_dst,
                   stride_col_add, stride_channel_add, stride_sample_add, nchannels_y,
                   channel_ratio, sample_ratio, m_tiles, n_tiles);
#endif
}


template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStagesY,
          int kMinBlocks, bool kIds, bool kGlu>
cudaError_t DispatchQ5K(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                        float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                        int dst_used, cudaStream_t stream) {
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr size_t kMainNoIds = 2 * static_cast<size_t>(kBM) * kQ5KBlockBytes +
                                kStagesY * static_cast<size_t>(kBN) * kColYBytes;
  constexpr size_t kSmemBytes = TotalSmemOf<kBM, kBN, kIds, kGlu>(kMainNoIds);

  auto kernel = Q5KInt8MmaKernel<kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kStagesY, kMinBlocks,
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

template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStagesY,
          int kRowXBytes, int kMinBlocks, bool kIds, bool kGlu>
cudaError_t DispatchQ6K(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                        float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                        int dst_used, cudaStream_t stream) {
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr size_t kMainNoIds = 2 * static_cast<size_t>(kBM) * kRowXBytes +
                                kStagesY * static_cast<size_t>(kBN) * kColYBytes;
  constexpr size_t kSmemBytes = TotalSmemOf<kBM, kBN, kIds, kGlu>(kMainNoIds);

  auto kernel = Q6KInt8MmaKernel<kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kStagesY, kRowXBytes,
                                 kMinBlocks, kIds, kGlu>;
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
  const int64_t total_x_bytes = TotalXBytes(args, blocks_per_row, kQ6KBlockBytes);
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
cudaError_t LaunchQ5KMode(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                          float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                          int dst_used, cudaStream_t stream) {
  if constexpr (!kIds) {
    return DispatchQ5K<128, 128, 256, 2, 4, 2, 1, false, kGlu>(
        args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
  } else {
    const int64_t cols = static_cast<int64_t>(args.J_best);
    if (cols > 64) {
      return DispatchQ5K<128, 128, 256, 2, 4, 2, 1, true, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
    if constexpr (kGlu) {
      if (q8_dst != nullptr && q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        return DispatchQ5K<128, 64, 256, 4, 2, 2, 1, true, true>(
            args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
      }
    }
    if (cols <= 32) {
      return DispatchQ5K<64, 32, 256, 4, 2, 3, 2, true, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
    return DispatchQ5K<64, 64, 256, 4, 2, 2, 2, true, kGlu>(
        args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
  }
}

template <bool kIds, bool kGlu>
cudaError_t LaunchQ6KMode(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                          float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                          int dst_used, cudaStream_t stream) {
  if constexpr (!kIds) {
    return DispatchQ6K<128, 128, 256, 2, 4, 2, 240, 1, false, kGlu>(
        args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
  } else {
    const int64_t cols = static_cast<int64_t>(args.J_best);
    if (cols > 64) {
      return DispatchQ6K<128, 128, 256, 2, 4, 2, 240, 1, true, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
    if constexpr (kGlu) {
      if (q8_dst != nullptr && q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        return DispatchQ6K<128, 64, 256, 4, 2, 2, 240, 1, true, true>(
            args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
      }
    }
    if (cols <= 32) {
      return DispatchQ6K<64, 32, 256, 4, 2, 3, 240, 2, true, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
    return DispatchQ6K<64, 64, 256, 4, 2, 2, 224, 2, true, kGlu>(
        args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
  }
}


}  // namespace

cudaError_t LaunchQ5KInt8Mma(const mmq_args& args, bool has_ids, bool has_gate,
                             const float* gate_f32, ggml_glu_op glu_op, float glu_limit,
                             void* q8_dst, int q8_dst_layout, bool dst_bf16, int dst_used,
                             cudaStream_t stream) {
  if (has_ids) {
    return has_gate ? LaunchQ5KMode<true, true>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                q8_dst_layout, dst_bf16, dst_used, stream)
                    : LaunchQ5KMode<true, false>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                 q8_dst_layout, dst_bf16, dst_used, stream);
  }
  return has_gate ? LaunchQ5KMode<false, true>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                               q8_dst_layout, dst_bf16, 0, stream)
                  : LaunchQ5KMode<false, false>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                q8_dst_layout, dst_bf16, 0, stream);
}

cudaError_t LaunchQ6KInt8Mma(const mmq_args& args, bool has_ids, bool has_gate,
                             const float* gate_f32, ggml_glu_op glu_op, float glu_limit,
                             void* q8_dst, int q8_dst_layout, bool dst_bf16, int dst_used,
                             cudaStream_t stream) {
  if (has_ids) {
    return has_gate ? LaunchQ6KMode<true, true>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                q8_dst_layout, dst_bf16, dst_used, stream)
                    : LaunchQ6KMode<true, false>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                 q8_dst_layout, dst_bf16, dst_used, stream);
  }
  return has_gate ? LaunchQ6KMode<false, true>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                               q8_dst_layout, dst_bf16, 0, stream)
                  : LaunchQ6KMode<false, false>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                q8_dst_layout, dst_bf16, 0, stream);
}

}  // namespace llmp::kernels::ggml::int8_mma_detail
