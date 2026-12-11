// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Blackwell sm_121a cp.async-pipelined INT8 MMA GEMM for GGUF IQ4_XS and IQ4_NL.

#include "kernels/ggml/q4k_q80_int8_mma_common.cuh"

namespace llmp::kernels::ggml::int8_mma_detail {
namespace {

static_assert(kInt8MmaMinCudaArch > 0);

// ---------------------------------------------------------------------------
// IQ4_XS kernel: BK_X=256 (1 block_iq4_xs = 136 B, shift in {0, 8} -> 144 B
// bank-conflict-free SMEM row, 4-byte aligned!), BK_Y=128 (144 B/col).
// ---------------------------------------------------------------------------
template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStagesY,
          int kMinBlocks, bool kIds, bool kGlu>
__launch_bounds__(kNumThreads, kMinBlocks) __global__
    void Iq4XsInt8MmaKernel(const char* __restrict__ x, const char* __restrict__ x_gate,
                            const int* __restrict__ y, const int32_t* __restrict__ ids_dst,
                            const ggml_cuda_mm_id_tile_spec* __restrict__ tile_spec,
                            float* __restrict__ dst, const float* __restrict__ add,
                            const float* __restrict__ gate_f32, void* __restrict__ q8_dst,
                            int q8_dst_layout, ggml_glu_op glu_op, float glu_limit, bool dst_bf16,
                            int nrows_x, int ncols_dst, int blocks_per_row, int64_t stride_row_x,
                            int64_t stride_channel_x, int64_t stride_sample_x,
                            int64_t total_x_bytes, int64_t ncols_y, int64_t stride_channel_y,
                            int64_t stride_sample_y, int64_t stride_col_dst,
                            int64_t stride_channel_dst, int64_t stride_sample_dst,
                            int64_t stride_col_add, int64_t stride_channel_add,
                            int64_t stride_sample_add, int nchannels_y, int channel_ratio,
                            int sample_ratio, int m_tiles, int n_tiles, int dst_used,
                            int dst_slots) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr int kStagesX = 2;
  constexpr int kRowXBytes = 144;  // 9 x 16 B = 36 u32 (bank-conflict-free); shift(0|8)+136 <= 144
  constexpr int kRowXU4 = kRowXBytes / 16;  // 9
  constexpr int kRowXU32 = kRowXBytes / 4;  // 36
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
    uint8_t* const sx = smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes;
#pragma unroll
    for (int idx = tid; idx < kTotalXU4; idx += kNumThreads) {
      const int r = idx / kRowXU4;
      const int v = idx % kRowXU4;
      const int local_r = kGlu ? (r & (kOutRows - 1)) : r;
      uint8_t* dst_s = sx + static_cast<size_t>(r) * kRowXBytes + static_cast<size_t>(v) * 16;
      if (local_r < valid_rows) {
        const char* src_ptr = (kGlu && r >= kOutRows) ? x_gate : x;
        const int64_t g_off =
            (base_block_x + static_cast<int64_t>(local_r) * stride_row_x + x_stage) *
            kIq4XsBlockBytes;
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

  // Each block_iq4_xs is 136 B (8-byte aligned), so offset mod 16 is 0 or 8 -> u32 shift is 0 or 2.
  uint32_t row_off_u32_0[kMTiles];
  uint32_t row_off_u32_8[kMTiles];
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
    const int r0 = warp_row0 + m * 16 + g;
    const int r8 = r0 + 8;
    const int lr0 = kGlu ? (r0 & (kOutRows - 1)) : r0;
    const int lr8 = kGlu ? (r8 & (kOutRows - 1)) : r8;
    row_off_u32_0[m] = static_cast<uint32_t>(
        (((base_block_x + static_cast<int64_t>(lr0) * stride_row_x) * kIq4XsBlockBytes) & 15LL) >>
        2);
    row_off_u32_8[m] = static_cast<uint32_t>(
        (((base_block_x + static_cast<int64_t>(lr8) * stride_row_x) * kIq4XsBlockBytes) & 15LL) >>
        2);
  }

  auto compute_half = [&](const uint32_t* sx_u32, const uint32_t* sy_u32, int half,
                          uint32_t stage_u32_off) {
    float d0[kMTiles], d8[kMTiles];
    uint32_t sc_h0[kMTiles], sc_l0[kMTiles], sc_h8[kMTiles], sc_l8[kMTiles];
    uint32_t w0_arr[kMTiles], w8_arr[kMTiles];
#pragma unroll
    for (int m = 0; m < kMTiles; ++m) {
      const int r0 = warp_row0 + m * 16 + g;
      const int r8 = r0 + 8;
      const uint32_t w0 = (row_off_u32_0[m] ^ stage_u32_off);
      const uint32_t w8 = (row_off_u32_8[m] ^ stage_u32_off);
      w0_arr[m] = w0;
      w8_arr[m] = w8;
      const uint32_t* row0 = sx_u32 + static_cast<size_t>(r0) * kRowXU32 + w0;
      const uint32_t* row8 = sx_u32 + static_cast<size_t>(r8) * kRowXU32 + w8;
      const uint32_t hdr0 = row0[0];
      const uint32_t hdr8 = row8[0];
      d0[m] = __half2float(*reinterpret_cast<const __half*>(&hdr0));
      d8[m] = __half2float(*reinterpret_cast<const __half*>(&hdr8));
      sc_h0[m] = hdr0 >> 16;
      sc_h8[m] = hdr8 >> 16;
      sc_l0[m] = row0[1];
      sc_l8[m] = row8[1];
    }

#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int sb = half * 4 + kb;
      uint32_t a0[kMTiles], a1[kMTiles], a2[kMTiles], a3[kMTiles];
      float dA0[kMTiles], dA8[kMTiles];
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const int r0 = warp_row0 + m * 16 + g;
        const int r8 = r0 + 8;
        const uint32_t* row0 = sx_u32 + static_cast<size_t>(r0) * kRowXU32 + w0_arr[m];
        const uint32_t* row8 = sx_u32 + static_cast<size_t>(r8) * kRowXU32 + w8_arr[m];
        const uint32_t q0 = row0[2U + static_cast<uint32_t>(sb * 4 + l)];
        const uint32_t q8 = row8[2U + static_cast<uint32_t>(sb * 4 + l)];
        a0[m] = DecodeIq4Nl4(q0 & 0x0F0F0F0FU);
        a1[m] = DecodeIq4Nl4(q8 & 0x0F0F0F0FU);
        a2[m] = DecodeIq4Nl4((q0 >> 4) & 0x0F0F0F0FU);
        a3[m] = DecodeIq4Nl4((q8 >> 4) & 0x0F0F0F0FU);

        const uint32_t ls0 = ((sc_l0[m] >> (4 * sb)) & 0xFU) |
                             (((sc_h0[m] >> (2 * sb)) & 0x3U) << 4);
        const uint32_t ls8 = ((sc_l8[m] >> (4 * sb)) & 0xFU) |
                             (((sc_h8[m] >> (2 * sb)) & 0x3U) << 4);
        dA0[m] = d0[m] * (FastU8ToF32(ls0) - 32.0f);
        dA8[m] = d8[m] * (FastU8ToF32(ls8) - 32.0f);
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
      const uint32_t stage_u32_off = static_cast<uint32_t>((x_stage & 1) << 1);  // 0 or 2

      CpAsyncWait<1>();
      __syncthreads();

      const uint32_t* const sx =
          reinterpret_cast<const uint32_t*>(smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes);
      const uint32_t* const sy0 =
          reinterpret_cast<const uint32_t*>(smem_y_base + static_cast<size_t>(y_buf0) * kStageYBytes);
      compute_half(sx, sy0, 0, stage_u32_off);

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
      compute_half(sx, sy1, 1, stage_u32_off);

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
      const uint32_t stage_u32_off = static_cast<uint32_t>((x_stage & 1) << 1);

      issue_y(x_stage * 2 + 1, 1);
      CpAsyncCommit();
      CpAsyncWait<1>();
      __syncthreads();

      const uint32_t* const sx =
          reinterpret_cast<const uint32_t*>(smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes);
      const uint32_t* const sy0 = reinterpret_cast<const uint32_t*>(smem_y_base);
      compute_half(sx, sy0, 0, stage_u32_off);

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
      compute_half(sx, sy1, 1, stage_u32_off);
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
// IQ4_NL kernel: BK=128 (4 blocks = 72 B/row in 112 B bank-conflict-free SMEM).
// ---------------------------------------------------------------------------
template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStages, int kMinBlocks,
          bool kIds, bool kGlu>
__launch_bounds__(kNumThreads, kMinBlocks) __global__
    void Iq4NlInt8MmaKernel(const char* __restrict__ x, const char* __restrict__ x_gate,
                            const int* __restrict__ y, const int32_t* __restrict__ ids_dst,
                            const ggml_cuda_mm_id_tile_spec* __restrict__ tile_spec,
                            float* __restrict__ dst, const float* __restrict__ add,
                            const float* __restrict__ gate_f32, void* __restrict__ q8_dst,
                            int q8_dst_layout, ggml_glu_op glu_op, float glu_limit, bool dst_bf16,
                            int nrows_x, int ncols_dst, int blocks_per_row, int64_t stride_row_x,
                            int64_t stride_channel_x, int64_t stride_sample_x,
                            int64_t total_x_bytes, int64_t ncols_y, int64_t stride_channel_y,
                            int64_t stride_sample_y, int64_t stride_col_dst,
                            int64_t stride_channel_dst, int64_t stride_sample_dst,
                            int64_t stride_col_add, int64_t stride_channel_add,
                            int64_t stride_sample_add, int nchannels_y, int channel_ratio,
                            int sample_ratio, int m_tiles, int n_tiles, int dst_used,
                            int dst_slots) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr int kBlocksPerBK = 4;  // 128 K-elements
  constexpr int kRowXBytes = 112;  // 7 x 16 B (28 u32 -> 0 SMEM bank conflicts); shift+72 <= 86
  constexpr int kActiveXU4 = 6;    // 6 x 16 B = 96 B >= 86 B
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
        const int64_t g_off = (row_blk + kb0) * kIq4NlBlockBytes;
        const uint32_t shift = static_cast<uint32_t>(g_off & 15LL);
        if (v < 5 || shift > 8U) {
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
        ((base_block_x + static_cast<int64_t>(lr0) * stride_row_x) * kIq4NlBlockBytes) & 15LL);
    row_off_mod16_8[m] = static_cast<uint32_t>(
        ((base_block_x + static_cast<int64_t>(lr8) * stride_row_x) * kIq4NlBlockBytes) & 15LL);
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
    const uint32_t kb0_off_mod16 = static_cast<uint32_t>((kb0 * kIq4NlBlockBytes) & 15);

    auto run_kb = [&](int kb) {
      const uint32_t kb_bytes = static_cast<uint32_t>(kb * kIq4NlBlockBytes);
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
        const uint32_t q0 = LoadUnalignedU32(row0_u32, off0 + qs_l);
        const uint32_t q8 = LoadUnalignedU32(row8_u32, off8 + qs_l);
        a0[m] = DecodeIq4Nl4(q0 & 0x0F0F0F0FU);
        a1[m] = DecodeIq4Nl4(q8 & 0x0F0F0F0FU);
        a2[m] = DecodeIq4Nl4((q0 >> 4) & 0x0F0F0F0FU);
        a3[m] = DecodeIq4Nl4((q8 >> 4) & 0x0F0F0F0FU);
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
cudaError_t DispatchIq4Xs(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                          float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                          int dst_used, cudaStream_t stream) {
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr size_t kMainNoIds = 2 * static_cast<size_t>(kBM) * 144 +
                                kStagesY * static_cast<size_t>(kBN) * kColYBytes;
  constexpr size_t kSmemBytes = TotalSmemOf<kBM, kBN, kIds, kGlu>(kMainNoIds);

  auto kernel = Iq4XsInt8MmaKernel<kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kStagesY, kMinBlocks,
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
  const int64_t total_x_bytes = TotalXBytes(args, blocks_per_row, kIq4XsBlockBytes);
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

template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStages, int kMinBlocks,
          bool kIds, bool kGlu>
cudaError_t DispatchIq4Nl(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                          float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                          int dst_used, cudaStream_t stream) {
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr size_t kMainNoIds =
      kStages * (static_cast<size_t>(kBM) * 112 + static_cast<size_t>(kBN) * kColYBytes);
  constexpr size_t kSmemBytes = TotalSmemOf<kBM, kBN, kIds, kGlu>(kMainNoIds);

  auto kernel = Iq4NlInt8MmaKernel<kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kStages, kMinBlocks,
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
  const int64_t total_x_bytes = TotalXBytes(args, blocks_per_row, kIq4NlBlockBytes);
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
cudaError_t LaunchIq4XsMode(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                            float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                            int dst_used, cudaStream_t stream) {
  if constexpr (!kIds) {
    return DispatchIq4Xs<128, 128, 256, 2, 4, 3, 1, false, kGlu>(
        args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
  } else {
    const int64_t cols = static_cast<int64_t>(args.J_best);
    if (cols > 64) {
      return DispatchIq4Xs<128, 128, 256, 2, 4, 3, 1, true, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
    if constexpr (kGlu) {
      if (q8_dst != nullptr && q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        return DispatchIq4Xs<128, 64, 256, 4, 2, 2, 1, true, true>(
            args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
      }
    }
    if (cols <= 32) {
      return DispatchIq4Xs<64, 32, 256, 4, 2, 3, 2, true, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
    return DispatchIq4Xs<64, 64, 256, 4, 2, 3, 2, true, kGlu>(
        args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
  }
}

template <bool kIds, bool kGlu>
cudaError_t LaunchIq4NlMode(const mmq_args& args, const float* gate_f32, ggml_glu_op glu_op,
                            float glu_limit, void* q8_dst, int q8_dst_layout, bool dst_bf16,
                            int dst_used, cudaStream_t stream) {
  if constexpr (!kIds) {
    return DispatchIq4Nl<128, 128, 256, 2, 4, 2, 1, false, kGlu>(
        args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
  } else {
    const int64_t cols = static_cast<int64_t>(args.J_best);
    if (cols > 64) {
      return DispatchIq4Nl<128, 128, 256, 2, 4, 2, 1, true, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
    if constexpr (kGlu) {
      if (q8_dst != nullptr && q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        return DispatchIq4Nl<128, 64, 256, 4, 2, 2, 1, true, true>(
            args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
      }
    }
    if (cols <= 32) {
      return DispatchIq4Nl<64, 32, 256, 4, 2, 3, 2, true, kGlu>(
          args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
    }
    return DispatchIq4Nl<64, 64, 256, 4, 2, 2, 2, true, kGlu>(
        args, gate_f32, glu_op, glu_limit, q8_dst, q8_dst_layout, dst_bf16, dst_used, stream);
  }
}


}  // namespace

cudaError_t LaunchIq4XsInt8Mma(const mmq_args& args, bool has_ids, bool has_gate,
                               const float* gate_f32, ggml_glu_op glu_op, float glu_limit,
                               void* q8_dst, int q8_dst_layout, bool dst_bf16, int dst_used,
                               cudaStream_t stream) {
  if (has_ids) {
    return has_gate ? LaunchIq4XsMode<true, true>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                  q8_dst_layout, dst_bf16, dst_used, stream)
                    : LaunchIq4XsMode<true, false>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                   q8_dst_layout, dst_bf16, dst_used, stream);
  }
  return has_gate ? LaunchIq4XsMode<false, true>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                 q8_dst_layout, dst_bf16, 0, stream)
                  : LaunchIq4XsMode<false, false>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                  q8_dst_layout, dst_bf16, 0, stream);
}

cudaError_t LaunchIq4NlInt8Mma(const mmq_args& args, bool has_ids, bool has_gate,
                               const float* gate_f32, ggml_glu_op glu_op, float glu_limit,
                               void* q8_dst, int q8_dst_layout, bool dst_bf16, int dst_used,
                               cudaStream_t stream) {
  if (has_ids) {
    return has_gate ? LaunchIq4NlMode<true, true>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                  q8_dst_layout, dst_bf16, dst_used, stream)
                    : LaunchIq4NlMode<true, false>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                   q8_dst_layout, dst_bf16, dst_used, stream);
  }
  return has_gate ? LaunchIq4NlMode<false, true>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                 q8_dst_layout, dst_bf16, 0, stream)
                  : LaunchIq4NlMode<false, false>(args, gate_f32, glu_op, glu_limit, q8_dst,
                                                  q8_dst_layout, dst_bf16, 0, stream);
}

}  // namespace llmp::kernels::ggml::int8_mma_detail
