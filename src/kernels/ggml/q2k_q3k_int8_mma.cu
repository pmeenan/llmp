// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Blackwell sm_121a cp.async-pipelined INT8 MMA GEMM for GGUF Q2_K and Q3_K.

#include "kernels/ggml/q4k_q80_int8_mma_common.cuh"

namespace llmp::kernels::ggml::int8_mma_detail {
namespace {

static_assert(kInt8MmaMinCudaArch > 0);

// ---------------------------------------------------------------------------
// Q2_K kernel: BK_X=256 (1 block_q2_K = 84 B, 4-byte aligned with shift in
// {0, 4, 8, 12} -> 6 x 16 B cp.async into 112 B bank-conflict-free SMEM row),
// BK_Y=128 (144 B/col, D2S6 layout). Uses m16n8k16.s8.s8.s32 with int32 scale
// accumulation across each pair of 16-element sub-blocks.
// ---------------------------------------------------------------------------
template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStagesY,
          int kMinBlocks, bool kIds, bool kGlu>
__launch_bounds__(kNumThreads, kMinBlocks) __global__
    void Q2KInt8MmaKernel(const char* __restrict__ x, const char* __restrict__ x_gate,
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
  constexpr int kActiveXU4 = 6;       // shift (0,4,8,12) + 84 <= 96 = 6 x 16 B
  constexpr int kRowXBytes = 112;     // 7 x 16 B = 28 u32 (0 bank conflicts for g=0..7, l=0..3)
  constexpr int kRowXU32 = kRowXBytes / 4;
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
    col_low = tile.col_low + static_cast<int>(blockIdx.z) * kBN;
    col_diff = min(kBN, tile.col_high - col_low);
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
            kQ2KBlockBytes;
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

  // Since sizeof(block_q2_K) == 84 is a multiple of 4, every block is 4-byte aligned in SMEM.
  uint32_t row_off_u32_0[kMTiles];
  uint32_t row_off_u32_8[kMTiles];
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
    const int r0 = warp_row0 + m * 16 + g;
    const int r8 = r0 + 8;
    const int lr0 = kGlu ? (r0 & (kOutRows - 1)) : r0;
    const int lr8 = kGlu ? (r8 & (kOutRows - 1)) : r8;
    row_off_u32_0[m] = static_cast<uint32_t>(
                           ((base_block_x + static_cast<int64_t>(lr0) * stride_row_x) *
                            kQ2KBlockBytes) &
                           15LL) >>
                       2;
    row_off_u32_8[m] = static_cast<uint32_t>(
                           ((base_block_x + static_cast<int64_t>(lr8) * stride_row_x) *
                            kQ2KBlockBytes) &
                           15LL) >>
                       2;
  }

  auto compute_half = [&]<int kHalf>(const uint32_t* sx_u32, const uint32_t* sy_u32,
                                     uint32_t stage_mod16_u32) {
    float dA0[kMTiles], mA0[kMTiles], dA8[kMTiles], mA8[kMTiles];
    uint32_t sc0_w0[kMTiles], sc0_w1[kMTiles], sc8_w0[kMTiles], sc8_w1[kMTiles];
    uint32_t q0_lo[kMTiles], q0_hi[kMTiles], q8_lo[kMTiles], q8_hi[kMTiles];
    constexpr uint32_t sc_base = static_cast<uint32_t>(kHalf * 2);
    const uint32_t qs_base = 4U + static_cast<uint32_t>(kHalf * 8 + l);
#pragma unroll
    for (int m = 0; m < kMTiles; ++m) {
      const int r0 = warp_row0 + m * 16 + g;
      const int r8 = r0 + 8;
      const uint32_t sh0 = (row_off_u32_0[m] + stage_mod16_u32) & 3U;
      const uint32_t sh8 = (row_off_u32_8[m] + stage_mod16_u32) & 3U;
      const uint32_t* row0 = sx_u32 + static_cast<size_t>(r0) * kRowXU32 + sh0;
      const uint32_t* row8 = sx_u32 + static_cast<size_t>(r8) * kRowXU32 + sh8;
      const float2 dm0 = __half22float2(*reinterpret_cast<const half2*>(&row0[20]));
      const float2 dm8 = __half22float2(*reinterpret_cast<const half2*>(&row8[20]));
      dA0[m] = dm0.x;
      mA0[m] = -dm0.y;
      dA8[m] = dm8.x;
      mA8[m] = -dm8.y;
      sc0_w0[m] = row0[sc_base];
      sc0_w1[m] = row0[sc_base + 1U];
      sc8_w0[m] = row8[sc_base];
      sc8_w1[m] = row8[sc_base + 1U];
      q0_lo[m] = row0[qs_base];
      q0_hi[m] = row0[qs_base + 4U];
      q8_lo[m] = row8[qs_base];
      q8_hi[m] = row8[qs_base + 4U];
    }

    // Two 64-element quarters per half: q64=0 shares dB.x (kb=0,1); q64=1 shares dB.y (kb=2,3).
    // Accumulating scaled int32 dots across both kb pairs halves I2F and FMA work.
#pragma unroll
    for (int q64 = 0; q64 < 2; ++q64) {
      int32_t sum_d[kMTiles][kNTiles][4];
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
#pragma unroll
        for (int n = 0; n < kNTiles; ++n) {
          sum_d[m][n][0] = 0;
          sum_d[m][n][1] = 0;
          sum_d[m][n][2] = 0;
          sum_d[m][n][3] = 0;
        }
      }

#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int kb = q64 * 2 + sub;
        const int q_shift = kb * 2;
        const int sc_shift = sub * 16;
        uint32_t a0_lo[kMTiles], a1_lo[kMTiles], a0_hi[kMTiles], a1_hi[kMTiles];
        int32_t s0_a[kMTiles], s0_b[kMTiles], s8_a[kMTiles], s8_b[kMTiles];
        float ma0_a[kMTiles], ma0_b[kMTiles], ma8_a[kMTiles], ma8_b[kMTiles];
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
          a0_lo[m] = (q0_lo[m] >> q_shift) & 0x03030303U;
          a1_lo[m] = (q8_lo[m] >> q_shift) & 0x03030303U;
          a0_hi[m] = (q0_hi[m] >> q_shift) & 0x03030303U;
          a1_hi[m] = (q8_hi[m] >> q_shift) & 0x03030303U;

          const uint32_t sw0 = (q64 == 0) ? sc0_w0[m] : sc0_w1[m];
          const uint32_t sw8 = (q64 == 0) ? sc8_w0[m] : sc8_w1[m];
          const uint32_t b0_a = (sw0 >> sc_shift) & 0xFFU;
          const uint32_t b0_b = (sw0 >> (sc_shift + 8)) & 0xFFU;
          const uint32_t b8_a = (sw8 >> sc_shift) & 0xFFU;
          const uint32_t b8_b = (sw8 >> (sc_shift + 8)) & 0xFFU;
          s0_a[m] = static_cast<int32_t>(b0_a & 0x0FU);
          s0_b[m] = static_cast<int32_t>(b0_b & 0x0FU);
          s8_a[m] = static_cast<int32_t>(b8_a & 0x0FU);
          s8_b[m] = static_cast<int32_t>(b8_b & 0x0FU);
          if (kb < 3) {
            ma0_a[m] = mA0[m] * static_cast<float>(b0_a >> 4);
            ma0_b[m] = mA0[m] * static_cast<float>(b0_b >> 4);
            ma8_a[m] = mA8[m] * static_cast<float>(b8_a >> 4);
            ma8_b[m] = mA8[m] * static_cast<float>(b8_b >> 4);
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
          if (kb < 3) {
            const float2 sB0 = __half22float2(
                *reinterpret_cast<const half2*>(&sy_u32[c0 * kColYU32 + 1 + kb]));
            const float2 sB1 = __half22float2(
                *reinterpret_cast<const half2*>(&sy_u32[(c0 + 1) * kColYU32 + 1 + kb]));
#pragma unroll
            for (int m = 0; m < kMTiles; ++m) {
              int32_t c_lo[4];
              int32_t c_hi[4];
              MmaS8S8S32ZeroK16(c_lo, a0_lo[m], a1_lo[m], b0);
              MmaS8S8S32ZeroK16(c_hi, a0_hi[m], a1_hi[m], b1);
              sum_d[m][n][0] += s0_a[m] * c_lo[0] + s0_b[m] * c_hi[0];
              sum_d[m][n][1] += s0_a[m] * c_lo[1] + s0_b[m] * c_hi[1];
              sum_d[m][n][2] += s8_a[m] * c_lo[2] + s8_b[m] * c_hi[2];
              sum_d[m][n][3] += s8_a[m] * c_lo[3] + s8_b[m] * c_hi[3];
              acc[m][n][0] = fmaf(ma0_a[m], sB0.x, fmaf(ma0_b[m], sB0.y, acc[m][n][0]));
              acc[m][n][1] = fmaf(ma0_a[m], sB1.x, fmaf(ma0_b[m], sB1.y, acc[m][n][1]));
              acc[m][n][2] = fmaf(ma8_a[m], sB0.x, fmaf(ma8_b[m], sB0.y, acc[m][n][2]));
              acc[m][n][3] = fmaf(ma8_a[m], sB1.x, fmaf(ma8_b[m], sB1.y, acc[m][n][3]));
            }
          } else {
            const float2 dB0_pair =
                __half22float2(*reinterpret_cast<const half2*>(&sy_u32[c0 * kColYU32]));
            const float2 dB1_pair =
                __half22float2(*reinterpret_cast<const half2*>(&sy_u32[(c0 + 1) * kColYU32]));
            const float dB0 = dB0_pair.y;
            const float dB1 = dB1_pair.y;
            int32_t cm_lo[4];
            int32_t cm_hi[4];
            MmaS8S8S32ZeroK16(cm_lo, 0x01010101U, 0x01010101U, b0);
            MmaS8S8S32ZeroK16(cm_hi, 0x01010101U, 0x01010101U, b1);
#pragma unroll
            for (int m = 0; m < kMTiles; ++m) {
              int32_t c_lo[4];
              int32_t c_hi[4];
              MmaS8S8S32ZeroK16(c_lo, a0_lo[m], a1_lo[m], b0);
              MmaS8S8S32ZeroK16(c_hi, a0_hi[m], a1_hi[m], b1);
              sum_d[m][n][0] += s0_a[m] * c_lo[0] + s0_b[m] * c_hi[0];
              sum_d[m][n][1] += s0_a[m] * c_lo[1] + s0_b[m] * c_hi[1];
              sum_d[m][n][2] += s8_a[m] * c_lo[2] + s8_b[m] * c_hi[2];
              sum_d[m][n][3] += s8_a[m] * c_lo[3] + s8_b[m] * c_hi[3];
              const uint32_t sw0 = sc0_w1[m];
              const uint32_t sw8 = sc8_w1[m];
              const int32_t m0a = static_cast<int32_t>((sw0 >> 20) & 0x0FU);
              const int32_t m0b = static_cast<int32_t>(sw0 >> 28);
              const int32_t m8a = static_cast<int32_t>((sw8 >> 20) & 0x0FU);
              const int32_t m8b = static_cast<int32_t>(sw8 >> 28);
              const int32_t msum0 = m0a * cm_lo[0] + m0b * cm_hi[0];
              const int32_t msum1 = m0a * cm_lo[1] + m0b * cm_hi[1];
              const int32_t msum2 = m8a * cm_lo[2] + m8b * cm_hi[2];
              const int32_t msum3 = m8a * cm_lo[3] + m8b * cm_hi[3];
              acc[m][n][0] = fmaf(static_cast<float>(sum_d[m][n][0]), dA0[m] * dB0,
                                  fmaf(static_cast<float>(msum0), mA0[m] * dB0, acc[m][n][0]));
              acc[m][n][1] = fmaf(static_cast<float>(sum_d[m][n][1]), dA0[m] * dB1,
                                  fmaf(static_cast<float>(msum1), mA0[m] * dB1, acc[m][n][1]));
              acc[m][n][2] = fmaf(static_cast<float>(sum_d[m][n][2]), dA8[m] * dB0,
                                  fmaf(static_cast<float>(msum2), mA8[m] * dB0, acc[m][n][2]));
              acc[m][n][3] = fmaf(static_cast<float>(sum_d[m][n][3]), dA8[m] * dB1,
                                  fmaf(static_cast<float>(msum3), mA8[m] * dB1, acc[m][n][3]));
            }
          }
        }
      }

      if (q64 == 0) {
#pragma unroll
        for (int n = 0; n < kNTiles; ++n) {
          const int c0 = warp_col0 + n * 8 + l * 2;
          const float2 dB0_pair =
              __half22float2(*reinterpret_cast<const half2*>(&sy_u32[c0 * kColYU32]));
          const float2 dB1_pair =
              __half22float2(*reinterpret_cast<const half2*>(&sy_u32[(c0 + 1) * kColYU32]));
          const float dB0 = dB0_pair.x;
          const float dB1 = dB1_pair.x;
#pragma unroll
          for (int m = 0; m < kMTiles; ++m) {
            acc[m][n][0] = fmaf(static_cast<float>(sum_d[m][n][0]), dA0[m] * dB0, acc[m][n][0]);
            acc[m][n][1] = fmaf(static_cast<float>(sum_d[m][n][1]), dA0[m] * dB1, acc[m][n][1]);
            acc[m][n][2] = fmaf(static_cast<float>(sum_d[m][n][2]), dA8[m] * dB0, acc[m][n][2]);
            acc[m][n][3] = fmaf(static_cast<float>(sum_d[m][n][3]), dA8[m] * dB1, acc[m][n][3]);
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
      const uint32_t stage_mod16_u32 = static_cast<uint32_t>((x_stage * kQ2KBlockBytes) & 15) >> 2;

      CpAsyncWait<1>();
      __syncthreads();

      const uint32_t* const sx =
          reinterpret_cast<const uint32_t*>(smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes);
      const uint32_t* const sy0 =
          reinterpret_cast<const uint32_t*>(smem_y_base + static_cast<size_t>(y_buf0) * kStageYBytes);
      compute_half.template operator()<0>(sx, sy0, stage_mod16_u32);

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
      compute_half.template operator()<1>(sx, sy1, stage_mod16_u32);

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
      const uint32_t stage_mod16_u32 = static_cast<uint32_t>((x_stage * kQ2KBlockBytes) & 15) >> 2;

      issue_y(x_stage * 2 + 1, 1);
      CpAsyncCommit();
      CpAsyncWait<1>();
      __syncthreads();

      const uint32_t* const sx =
          reinterpret_cast<const uint32_t*>(smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes);
      const uint32_t* const sy0 = reinterpret_cast<const uint32_t*>(smem_y_base);
      compute_half.template operator()<0>(sx, sy0, stage_mod16_u32);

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
      compute_half.template operator()<1>(sx, sy1, stage_mod16_u32);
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

// ---------------------------------------------------------------------------
// Q3_K kernel: BK_X=256 (1 block_q3_K = 110 B, staged via 8 x 16 B cp.async
// into 144 B bank-conflict-free SMEM row), BK_Y=128 (144 B/col, D4 layout).
// Uses m16n8k16.s8.s8.s32 with int32 scale accumulation across each pair of
// 16-element sub-blocks.
// ---------------------------------------------------------------------------
template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStagesY,
          int kMinBlocks, bool kIds, bool kGlu>
__launch_bounds__(kNumThreads, kMinBlocks) __global__
    void Q3KInt8MmaKernel(const char* __restrict__ x, const char* __restrict__ x_gate,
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
  constexpr int kActiveXU4 = 8;    // shift (0..14) + 110 <= 124 <= 128 = 8 x 16 B
  constexpr int kRowXBytes = 144;  // 9 x 16 B = 36 u32 (0 bank conflicts)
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
    col_low = tile.col_low + static_cast<int>(blockIdx.z) * kBN;
    col_diff = min(kBN, tile.col_high - col_low);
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
            kQ3KBlockBytes;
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
        ((base_block_x + static_cast<int64_t>(lr0) * stride_row_x) * kQ3KBlockBytes) & 15LL);
    row_off_mod16_8[m] = static_cast<uint32_t>(
        ((base_block_x + static_cast<int64_t>(lr8) * stride_row_x) * kQ3KBlockBytes) & 15LL);
  }

  auto compute_half = [&]<int kHalf>(const uint8_t* sx, const uint32_t* sy_u32,
                                     uint32_t stage_mod16) {
    float dA0[kMTiles], dA8[kMTiles];
    uint32_t sc0_lo4[kMTiles], sc0_hi4[kMTiles], sc8_lo4[kMTiles], sc8_hi4[kMTiles];
    uint32_t qh0_lo[kMTiles], qh0_hi[kMTiles], qh8_lo[kMTiles], qh8_hi[kMTiles];
    uint32_t ql0_lo[kMTiles], ql0_hi[kMTiles], ql8_lo[kMTiles], ql8_hi[kMTiles];
    const uint32_t hm_base = static_cast<uint32_t>(l * 4);
    const uint32_t qs_base = 32U + static_cast<uint32_t>(kHalf * 32 + l * 4);
#pragma unroll
    for (int m = 0; m < kMTiles; ++m) {
      const int r0 = warp_row0 + m * 16 + g;
      const int r8 = r0 + 8;
      const uint32_t sh0 = (row_off_mod16_0[m] + stage_mod16) & 15U;
      const uint32_t sh8 = (row_off_mod16_8[m] + stage_mod16) & 15U;
      const uint8_t* row0_b = sx + static_cast<size_t>(r0) * kRowXBytes;
      const uint8_t* row8_b = sx + static_cast<size_t>(r8) * kRowXBytes;
      const uint32_t* row0_u32 = reinterpret_cast<const uint32_t*>(row0_b);
      const uint32_t* row8_u32 = reinterpret_cast<const uint32_t*>(row8_b);
      dA0[m] = __half2float(*reinterpret_cast<const __half*>(row0_b + sh0 + 108U));
      dA8[m] = __half2float(*reinterpret_cast<const __half*>(row8_b + sh8 + 108U));

      const uint32_t r0_s0 = LoadUnalignedU32(row0_u32, sh0 + 96U);
      const uint32_t r0_s1 = LoadUnalignedU32(row0_u32, sh0 + 100U);
      const uint32_t r0_s2 = LoadUnalignedU32(row0_u32, sh0 + 104U);
      const uint32_t r8_s0 = LoadUnalignedU32(row8_u32, sh8 + 96U);
      const uint32_t r8_s1 = LoadUnalignedU32(row8_u32, sh8 + 100U);
      const uint32_t r8_s2 = LoadUnalignedU32(row8_u32, sh8 + 104U);
      if constexpr (kHalf == 0) {
        sc0_lo4[m] = __vsub4((r0_s0 & 0x0F0F0F0FU) | ((r0_s2 << 4) & 0x30303030U), 0x20202020U);
        sc0_hi4[m] = __vsub4((r0_s1 & 0x0F0F0F0FU) | ((r0_s2 << 2) & 0x30303030U), 0x20202020U);
        sc8_lo4[m] = __vsub4((r8_s0 & 0x0F0F0F0FU) | ((r8_s2 << 4) & 0x30303030U), 0x20202020U);
        sc8_hi4[m] = __vsub4((r8_s1 & 0x0F0F0F0FU) | ((r8_s2 << 2) & 0x30303030U), 0x20202020U);
      } else {
        sc0_lo4[m] = __vsub4(((r0_s0 >> 4) & 0x0F0F0F0FU) | (r0_s2 & 0x30303030U), 0x20202020U);
        sc0_hi4[m] =
            __vsub4(((r0_s1 >> 4) & 0x0F0F0F0FU) | ((r0_s2 >> 2) & 0x30303030U), 0x20202020U);
        sc8_lo4[m] = __vsub4(((r8_s0 >> 4) & 0x0F0F0F0FU) | (r8_s2 & 0x30303030U), 0x20202020U);
        sc8_hi4[m] =
            __vsub4(((r8_s1 >> 4) & 0x0F0F0F0FU) | ((r8_s2 >> 2) & 0x30303030U), 0x20202020U);
      }

      qh0_lo[m] = LoadUnalignedU32(row0_u32, sh0 + hm_base);
      qh0_hi[m] = LoadUnalignedU32(row0_u32, sh0 + hm_base + 16U);
      qh8_lo[m] = LoadUnalignedU32(row8_u32, sh8 + hm_base);
      qh8_hi[m] = LoadUnalignedU32(row8_u32, sh8 + hm_base + 16U);
      ql0_lo[m] = LoadUnalignedU32(row0_u32, sh0 + qs_base);
      ql0_hi[m] = LoadUnalignedU32(row0_u32, sh0 + qs_base + 16U);
      ql8_lo[m] = LoadUnalignedU32(row8_u32, sh8 + qs_base);
      ql8_hi[m] = LoadUnalignedU32(row8_u32, sh8 + qs_base + 16U);
    }

#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int ql_shift = kb * 2;
      const int qh_shift = kHalf * 4 + kb;
      const int sh_sc = (kb & 1) * 16;
      uint32_t a0_lo[kMTiles], a1_lo[kMTiles], a0_hi[kMTiles], a1_hi[kMTiles];
      int32_t s0_a[kMTiles], s0_b[kMTiles], s8_a[kMTiles], s8_b[kMTiles];
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const uint32_t l0_lo = (ql0_lo[m] >> ql_shift) & 0x03030303U;
        const uint32_t l8_lo = (ql8_lo[m] >> ql_shift) & 0x03030303U;
        const uint32_t l0_hi = (ql0_hi[m] >> ql_shift) & 0x03030303U;
        const uint32_t l8_hi = (ql8_hi[m] >> ql_shift) & 0x03030303U;
        const uint32_t h0_lo = ((qh0_lo[m] >> qh_shift) << 2) & 0x04040404U;
        const uint32_t h8_lo = ((qh8_lo[m] >> qh_shift) << 2) & 0x04040404U;
        const uint32_t h0_hi = ((qh0_hi[m] >> qh_shift) << 2) & 0x04040404U;
        const uint32_t h8_hi = ((qh8_hi[m] >> qh_shift) << 2) & 0x04040404U;
        a0_lo[m] = __vsub4(l0_lo | h0_lo, 0x04040404U);
        a1_lo[m] = __vsub4(l8_lo | h8_lo, 0x04040404U);
        a0_hi[m] = __vsub4(l0_hi | h0_hi, 0x04040404U);
        a1_hi[m] = __vsub4(l8_hi | h8_hi, 0x04040404U);

        const uint32_t sw0 = (kb < 2) ? sc0_lo4[m] : sc0_hi4[m];
        const uint32_t sw8 = (kb < 2) ? sc8_lo4[m] : sc8_hi4[m];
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

#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
          int32_t c_lo[4];
          int32_t c_hi[4];
          MmaS8S8S32ZeroK16(c_lo, a0_lo[m], a1_lo[m], b0);
          MmaS8S8S32ZeroK16(c_hi, a0_hi[m], a1_hi[m], b1);
          const int32_t sum0 = s0_a[m] * c_lo[0] + s0_b[m] * c_hi[0];
          const int32_t sum1 = s0_a[m] * c_lo[1] + s0_b[m] * c_hi[1];
          const int32_t sum2 = s8_a[m] * c_lo[2] + s8_b[m] * c_hi[2];
          const int32_t sum3 = s8_a[m] * c_lo[3] + s8_b[m] * c_hi[3];
          acc[m][n][0] = fmaf(static_cast<float>(sum0), dA0[m] * dB0, acc[m][n][0]);
          acc[m][n][1] = fmaf(static_cast<float>(sum1), dA0[m] * dB1, acc[m][n][1]);
          acc[m][n][2] = fmaf(static_cast<float>(sum2), dA8[m] * dB0, acc[m][n][2]);
          acc[m][n][3] = fmaf(static_cast<float>(sum3), dA8[m] * dB1, acc[m][n][3]);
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
      const uint32_t stage_mod16 = static_cast<uint32_t>((x_stage * kQ3KBlockBytes) & 15);

      CpAsyncWait<1>();
      __syncthreads();

      const uint8_t* const sx = smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes;
      const uint32_t* const sy0 =
          reinterpret_cast<const uint32_t*>(smem_y_base + static_cast<size_t>(y_buf0) * kStageYBytes);
      compute_half.template operator()<0>(sx, sy0, stage_mod16);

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
      compute_half.template operator()<1>(sx, sy1, stage_mod16);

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
      const uint32_t stage_mod16 = static_cast<uint32_t>((x_stage * kQ3KBlockBytes) & 15);

      issue_y(x_stage * 2 + 1, 1);
      CpAsyncCommit();
      CpAsyncWait<1>();
      __syncthreads();

      const uint8_t* const sx = smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes;
      const uint32_t* const sy0 = reinterpret_cast<const uint32_t*>(smem_y_base);
      compute_half.template operator()<0>(sx, sy0, stage_mod16);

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
      compute_half.template operator()<1>(sx, sy1, stage_mod16);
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
cudaError_t DispatchQ2K(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                        float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                        int dst_used, cudaStream_t stream) {
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr int kRowXBytes = 112;
  constexpr size_t kMainNoIds = 2 * static_cast<size_t>(kBM) * kRowXBytes +
                                kStagesY * static_cast<size_t>(kBN) * kColYBytes;
  constexpr size_t kSmemBytes = TotalSmemOf<kBM, kBN, kIds, kGlu>(kMainNoIds);

  auto kernel = Q2KInt8MmaKernel<kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kStagesY, kMinBlocks,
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
  const int64_t total_x_bytes = TotalXBytes(args, blocks_per_row, kQ2KBlockBytes);
  const unsigned grid_z = kIds ? static_cast<unsigned>((args.J_best + kBN - 1) / kBN) : 1U;
  const dim3 grid =
      kIds ? dim3(static_cast<unsigned>(m_tiles), static_cast<unsigned>(args.ntj), grid_z)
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

template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStagesY,
          int kMinBlocks, bool kIds, bool kGlu>
cudaError_t DispatchQ3K(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                        float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                        int dst_used, cudaStream_t stream) {
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr int kRowXBytes = 144;
  constexpr size_t kMainNoIds = 2 * static_cast<size_t>(kBM) * kRowXBytes +
                                kStagesY * static_cast<size_t>(kBN) * kColYBytes;
  constexpr size_t kSmemBytes = TotalSmemOf<kBM, kBN, kIds, kGlu>(kMainNoIds);

  auto kernel = Q3KInt8MmaKernel<kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kStagesY, kMinBlocks,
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
  const int64_t total_x_bytes = TotalXBytes(args, blocks_per_row, kQ3KBlockBytes);
  const unsigned grid_z = kIds ? static_cast<unsigned>((args.J_best + kBN - 1) / kBN) : 1U;
  const dim3 grid =
      kIds ? dim3(static_cast<unsigned>(m_tiles), static_cast<unsigned>(args.ntj), grid_z)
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
cudaError_t LaunchQ2KMode(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                          float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                          int dst_used, cudaStream_t stream) {
  if constexpr (!kIds) {
    if constexpr (kGlu) {
      return DispatchQ2K<128, 64, 256, 4, 2, 2, 1, false, true>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    } else {
      return DispatchQ2K<64, 64, 256, 4, 2, 3, 2, false, false>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
  } else {
    const int64_t cols = static_cast<int64_t>(args.J_best);
    if constexpr (kGlu) {
      if (q8_dst != nullptr && q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        return DispatchQ2K<128, 64, 256, 4, 2, 2, 1, true, true>(
            args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
      }
    }
    if (cols <= 32) {
      return DispatchQ2K<64, 32, 256, 4, 2, 3, 2, true, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
    return DispatchQ2K<64, 64, 256, 4, 2, 3, 2, true, kGlu>(
        args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
  }
}

template <bool kIds, bool kGlu>
cudaError_t LaunchQ3KMode(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                          float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                          int dst_used, cudaStream_t stream) {
  if constexpr (!kIds) {
    if constexpr (kGlu) {
      return DispatchQ3K<128, 64, 256, 4, 2, 2, 1, false, true>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    } else {
      return DispatchQ3K<64, 64, 256, 4, 2, 2, 2, false, false>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
  } else {
    const int64_t cols = static_cast<int64_t>(args.J_best);
    if constexpr (kGlu) {
      if (q8_dst != nullptr && q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        return DispatchQ3K<128, 64, 256, 4, 2, 2, 1, true, true>(
            args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
      }
    }
    if (cols <= 32) {
      return DispatchQ3K<64, 32, 256, 4, 2, 3, 2, true, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
    return DispatchQ3K<64, 64, 256, 4, 2, 2, 2, true, kGlu>(
        args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
  }
}

}  // namespace

cudaError_t LaunchQ2KInt8Mma(const mmq_args& args, bool has_ids, bool has_gate,
                             const float* gate_f32, ggml_glu_op glu_op, float glu_limit,
                             void* q8_dst, int q8_dst_layout, bool dst_bf16, int dst_used,
                             cudaStream_t stream) {
  if (has_ids) {
    return has_gate ? LaunchQ2KMode<true, true>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                q8_dst_layout, dst_bf16, dst_used, stream)
                    : LaunchQ2KMode<true, false>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                 q8_dst_layout, dst_bf16, dst_used, stream);
  }
  return has_gate ? LaunchQ2KMode<false, true>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                               q8_dst_layout, dst_bf16, 0, stream)
                  : LaunchQ2KMode<false, false>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                q8_dst_layout, dst_bf16, 0, stream);
}

cudaError_t LaunchQ3KInt8Mma(const mmq_args& args, bool has_ids, bool has_gate,
                             const float* gate_f32, ggml_glu_op glu_op, float glu_limit,
                             void* q8_dst, int q8_dst_layout, bool dst_bf16, int dst_used,
                             cudaStream_t stream) {
  if (has_ids) {
    return has_gate ? LaunchQ3KMode<true, true>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                q8_dst_layout, dst_bf16, dst_used, stream)
                    : LaunchQ3KMode<true, false>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                 q8_dst_layout, dst_bf16, dst_used, stream);
  }
  return has_gate ? LaunchQ3KMode<false, true>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                               q8_dst_layout, dst_bf16, 0, stream)
                  : LaunchQ3KMode<false, false>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                q8_dst_layout, dst_bf16, 0, stream);
}

}  // namespace llmp::kernels::ggml::int8_mma_detail
