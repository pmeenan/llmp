// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Coalesced branchless LUT-free FITQ 1.0 & 2.0 GEMV kernels (M = 1..16) for A8
// (__dp4a) and A16 (FP32 dot), including:
//   - 1-warp-per-row uint4 vectorized plain8 (eliminates 4x DRAM sector waste)
//   - Double-buffered warp-cooperative tile staging via __ldg for trellis GEMV
//   - Single-row (rows == 1) fast specialization for C1 decode occupancy
//   - Register-only Hadamard-128 / Hadamard-64 warp epilogue (zero SMEM barriers)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <expected>
#include <string>

#include "execution/registry.h"
#include "format/fitq.h"
#include "kernels/decode/decode_fitq.h"
#include "kernels/decode/decode_fitq_math.cuh"

namespace llmp::kernels::decode {
namespace {

constexpr std::uint32_t kMaxMTile = 8;

__device__ __forceinline__ int LoadInt32Aligned(const std::int8_t* ptr) {
  return *reinterpret_cast<const int*>(ptr);
}

__device__ __forceinline__ float WarpReduceSumF32(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, mask);
  }
  return v;
}

__device__ __forceinline__ std::int32_t WarpReduceSumI32(std::int32_t v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, mask);
  }
  return v;
}

// One CTA computes `bn` output rows (16 * nwarps) and up to `kMaxMTile` input rows.
// Double-buffers per-warp tile stream words in SMEM (`s_tw[2][8][48]`, 3 KiB) so DRAM
// latency for `kt_i + 1` (especially on FITQ 2.0 input-major 3 MB strides) overlaps
// with SWAR decode + __dp4a of `kt_i`.
template <std::uint8_t kCodeId, bool kInputMajor, bool kSingleRow>
__global__ void FitqGemvA8TrellisKernel(
    const std::uint32_t* __restrict__ streams, const void* __restrict__ s_row, bool scale_is_f32,
    float unit, std::uint64_t n, std::uint64_t k, std::uint32_t rot_out,
    const std::uint32_t* __restrict__ out_signs, std::uint32_t a8_block_size,
    const std::int8_t* __restrict__ a_s8, const float* __restrict__ a_scale,
    const std::int32_t* __restrict__ a_sum, std::uint64_t rows, float* __restrict__ y,
    std::uint64_t y_stride) {
  extern __shared__ float smem[];  // [m_count][bn] when rot_out > 1
  __shared__ std::uint32_t s_tw[2][8][48];
  constexpr fitq_dev::CodeMeta m_info = fitq_dev::kCodes[kCodeId];
  constexpr std::uint32_t kW = m_info.words_per_tile;
  constexpr float bias_c = fitq_dev::BiasC<kCodeId>();
  constexpr std::uint32_t kMT = kSingleRow ? 1U : kMaxMTile;

  const std::uint32_t bn = blockDim.x >> 1U;  // 16 * nwarps (128 or 64)
  const std::uint64_t n_base = static_cast<std::uint64_t>(blockIdx.x) * bn;
  const std::uint64_t m_base = kSingleRow ? 0ULL : static_cast<std::uint64_t>(blockIdx.y) * kMT;
  if (n_base >= n || m_base >= rows) return;
  const std::uint32_t m_count =
      kSingleRow ? 1U
                 : static_cast<std::uint32_t>(min(static_cast<std::uint64_t>(kMT), rows - m_base));

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t r_in_tile = lane >> 1U;
  const std::uint32_t c_half = lane & 1U;
  const std::uint64_t n_tile = (n_base >> 4U) + warp;
  const std::uint64_t n_idx = n_base + (warp << 4U) + r_in_tile;
  const bool tile_valid = (n_base + (warp << 4U)) < n;
  const bool row_valid = n_idx < n;

  const std::uint64_t nt = n >> 4U;
  const std::uint64_t kt = k >> 4U;
  const std::uint64_t n_blocks = a8_block_size > 0U ? (k / a8_block_size) : 1ULL;
  const std::uint64_t kt_per_blk = a8_block_size > 0U ? (a8_block_size >> 4U) : kt;
  const std::uint64_t tile_step = kInputMajor ? (nt * kW) : kW;

  float y_acc[kMT];
  std::int32_t acc_i32[kMT];
#pragma unroll
  for (std::uint32_t mi = 0; mi < kMT; ++mi) {
    y_acc[mi] = 0.0F;
    acc_i32[mi] = 0;
  }

  if (tile_valid) {
    const std::uint32_t t0 = (r_in_tile << 2U) | (c_half << 1U);
    const std::uint32_t t1 = t0 | 1U;
    const std::uint64_t start_idx = kInputMajor ? n_tile : (n_tile * kt);
    const std::uint32_t* tw = streams + start_idx * kW;

    // Prologue: load tile 0 into s_tw[0][warp].
    if (lane < kW) s_tw[0][warp][lane] = __ldg(tw + lane);
    if constexpr (kW > 32U) {
      if (lane + 32U < kW) s_tw[0][warp][lane + 32U] = __ldg(tw + lane + 32U);
    }
    __syncwarp();

    std::uint32_t cur = 0U;
    std::uint64_t blk = 0;
    std::uint64_t kt_in_blk = 0;
    for (std::uint64_t kt_i = 0; kt_i < kt; ++kt_i) {
      // Prefetch tile kt_i + 1 into registers to overlap DRAM latency with ALU decode.
      std::uint32_t p0 = 0U;
      std::uint32_t p1 = 0U;
      if (kt_i + 1ULL < kt) {
        const std::uint32_t* tw_next = tw + tile_step;
        if (lane < kW) p0 = __ldg(tw_next + lane);
        if constexpr (kW > 32U) {
          if (lane + 32U < kW) p1 = __ldg(tw_next + lane + 32U);
        }
      }

      const std::uint32_t* stw = s_tw[cur][warp];
      const std::int32_t w0 = fitq_dev::U8x4ToS8x4(fitq_dev::DecodeTileStepU8x4<kCodeId>(stw, t0));
      const std::int32_t w1 = fitq_dev::U8x4ToS8x4(fitq_dev::DecodeTileStepU8x4<kCodeId>(stw, t1));
      const std::uint64_t k_off = (kt_i << 4U) + (c_half << 3U);

#pragma unroll
      for (std::uint32_t mi = 0; mi < kMT; ++mi) {
        if (kSingleRow || mi < m_count) {
          const std::int8_t* xrow = a_s8 + (m_base + mi) * k + k_off;
          acc_i32[mi] = __dp4a(w0, LoadInt32Aligned(xrow), acc_i32[mi]);
          acc_i32[mi] = __dp4a(w1, LoadInt32Aligned(xrow + 4), acc_i32[mi]);
        }
      }

      ++kt_in_blk;
      if (kt_in_blk == kt_per_blk) {
#pragma unroll
        for (std::uint32_t mi = 0; mi < kMT; ++mi) {
          if (kSingleRow || mi < m_count) {
            const std::int32_t total = acc_i32[mi] + __shfl_xor_sync(0xFFFFFFFFU, acc_i32[mi], 1);
            if (c_half == 0U && row_valid) {
              const float sx = a_scale[(m_base + mi) * n_blocks + blk];
              const std::int32_t sa = a_sum[(m_base + mi) * n_blocks + blk];
              y_acc[mi] =
                  __fadd_rn(y_acc[mi], __fmul_rn(sx, __fmaf_rn(bias_c, static_cast<float>(sa),
                                                               static_cast<float>(total))));
            }
            acc_i32[mi] = 0;
          }
        }
        kt_in_blk = 0;
        ++blk;
      }

      if (kt_i + 1ULL < kt) {
        cur ^= 1U;
        if (lane < kW) s_tw[cur][warp][lane] = p0;
        if constexpr (kW > 32U) {
          if (lane + 32U < kW) s_tw[cur][warp][lane + 32U] = p1;
        }
        __syncwarp();
        tw += tile_step;
      }
    }
  }

  const float w_scale =
      row_valid ? __fmul_rn(unit, fitq_dev::LoadRowScale(s_row, static_cast<std::uint32_t>(n_idx),
                                                         scale_is_f32))
                : 0.0F;
  const std::uint32_t local_n = (warp << 4U) + r_in_tile;

  if (rot_out <= 1U) {
    if (row_valid && c_half == 0U) {
#pragma unroll
      for (std::uint32_t mi = 0; mi < kMT; ++mi) {
        if (kSingleRow || mi < m_count)
          y[(m_base + mi) * y_stride + n_idx] = __fmul_rn(y_acc[mi], w_scale);
      }
    }
    return;
  }

  if (c_half == 0U) {
#pragma unroll
    for (std::uint32_t mi = 0; mi < kMT; ++mi) {
      if (kSingleRow || mi < m_count) smem[mi * bn + local_n] = __fmul_rn(y_acc[mi], w_scale);
    }
  }
  __syncthreads();

  if (rot_out == 128U && bn == 128U) {
    const std::uint32_t nwarps = blockDim.x >> 5U;
    for (std::uint32_t mi = warp; mi < m_count; mi += nwarps) {
      fitq_dev::ApplyRotOutWarp128(smem + mi * bn, n_base, out_signs, y + (m_base + mi) * y_stride);
    }
    return;
  }
  if (rot_out == 64U && bn == 64U) {
    const std::uint32_t nwarps = blockDim.x >> 5U;
    for (std::uint32_t mi = warp; mi < m_count; mi += nwarps) {
      fitq_dev::ApplyRotOutWarp64(smem + mi * bn, n_base, out_signs, y + (m_base + mi) * y_stride);
    }
    return;
  }
  for (std::uint32_t mi = 0; mi < m_count; ++mi) {
    fitq_dev::ApplyRotOutEpilogueRow(smem + mi * bn, bn, n_base, n, rot_out, out_signs,
                                     y + (m_base + mi) * y_stride);
    if (mi + 1U < m_count) __syncthreads();
  }
}

// Fast 1-warp-per-row coalesced uint4 streaming kernel for plain8 A8 (rot_out <= 1, e.g.
// Qwen4 FITQ 1.0 508 MB lm_head). Every warp reads 512 contiguous bytes per step (4 full
// 128B cache lines, 100% sector utilization vs 25% in the 2-lane/row strided kernel).
template <bool kSingleRow>
__global__ void FitqGemvA8Plain8WarpRowKernel(const std::uint8_t* __restrict__ u8,
                                              const void* __restrict__ s_row, bool scale_is_f32,
                                              float unit, std::uint64_t n, std::uint64_t k,
                                              std::uint32_t a8_block_size,
                                              const std::int8_t* __restrict__ a_s8,
                                              const float* __restrict__ a_scale, std::uint64_t rows,
                                              float* __restrict__ y, std::uint64_t y_stride) {
  constexpr std::uint32_t kMT = kSingleRow ? 1U : kMaxMTile;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t nwarps = blockDim.x >> 5U;
  const std::uint64_t n_idx = static_cast<std::uint64_t>(blockIdx.x) * nwarps + warp;
  const std::uint64_t m_base = kSingleRow ? 0ULL : static_cast<std::uint64_t>(blockIdx.y) * kMT;
  if (n_idx >= n || m_base >= rows) return;
  const std::uint32_t m_count =
      kSingleRow ? 1U
                 : static_cast<std::uint32_t>(min(static_cast<std::uint64_t>(kMT), rows - m_base));

  const std::uint64_t n_blocks = a8_block_size > 0U ? (k / a8_block_size) : 1ULL;
  const std::uint64_t blk_k = a8_block_size > 0U ? a8_block_size : k;
  const std::uint8_t* wrow_base = u8 + n_idx * k;

  float y_acc[kMT];
#pragma unroll
  for (std::uint32_t mi = 0; mi < kMT; ++mi) y_acc[mi] = 0.0F;

  for (std::uint64_t b = 0; b < n_blocks; ++b) {
    const std::uint64_t k0 = b * blk_k;
    std::int32_t acc[kMT];
#pragma unroll
    for (std::uint32_t mi = 0; mi < kMT; ++mi) acc[mi] = 0;
    const std::uint8_t* wrow = wrow_base + k0;
    for (std::uint64_t j = static_cast<std::uint64_t>(lane) * 16ULL; j + 16ULL <= blk_k;
         j += 512ULL) {
      const uint4 w4 = *reinterpret_cast<const uint4*>(wrow + j);
      const std::int32_t ws0 = fitq_dev::U8x4ToS8x4(w4.x);
      const std::int32_t ws1 = fitq_dev::U8x4ToS8x4(w4.y);
      const std::int32_t ws2 = fitq_dev::U8x4ToS8x4(w4.z);
      const std::int32_t ws3 = fitq_dev::U8x4ToS8x4(w4.w);
#pragma unroll
      for (std::uint32_t mi = 0; mi < kMT; ++mi) {
        if (kSingleRow || mi < m_count) {
          const int4 x4 = *reinterpret_cast<const int4*>(a_s8 + (m_base + mi) * k + k0 + j);
          acc[mi] = __dp4a(ws0, x4.x, acc[mi]);
          acc[mi] = __dp4a(ws1, x4.y, acc[mi]);
          acc[mi] = __dp4a(ws2, x4.z, acc[mi]);
          acc[mi] = __dp4a(ws3, x4.w, acc[mi]);
        }
      }
    }
#pragma unroll
    for (std::uint32_t mi = 0; mi < kMT; ++mi) {
      if (kSingleRow || mi < m_count) {
        const std::int32_t total = WarpReduceSumI32(acc[mi]);
        if (lane == 0U) {
          y_acc[mi] = __fadd_rn(y_acc[mi], __fmul_rn(a_scale[(m_base + mi) * n_blocks + b],
                                                     static_cast<float>(total)));
        }
      }
    }
  }

  if (lane == 0U) {
    const float w_scale = __fmul_rn(
        unit, fitq_dev::LoadRowScale(s_row, static_cast<std::uint32_t>(n_idx), scale_is_f32));
#pragma unroll
    for (std::uint32_t mi = 0; mi < kMT; ++mi) {
      if (kSingleRow || mi < m_count)
        y[(m_base + mi) * y_stride + n_idx] = __fmul_rn(y_acc[mi], w_scale);
    }
  }
}

// Coalesced 1-warp-per-row plain8 A8 with rot_out > 1 (e.g. Qwen4 FITQ 1.0 ssm_out).
__global__ void FitqGemvA8Plain8Kernel(
    const std::uint8_t* __restrict__ u8, const void* __restrict__ s_row, bool scale_is_f32,
    float unit, std::uint64_t n, std::uint64_t k, std::uint32_t bn, std::uint32_t rot_out,
    const std::uint32_t* __restrict__ out_signs, std::uint32_t a8_block_size,
    const std::int8_t* __restrict__ a_s8, const float* __restrict__ a_scale,
    const std::int32_t* __restrict__ a_sum, std::uint64_t rows, float* __restrict__ y,
    std::uint64_t y_stride) {
  (void)a_sum;
  extern __shared__ float smem[];
  const std::uint64_t n_base = static_cast<std::uint64_t>(blockIdx.x) * bn;
  const std::uint64_t m_base = static_cast<std::uint64_t>(blockIdx.y) * kMaxMTile;
  if (n_base >= n || m_base >= rows) return;
  const std::uint32_t m_count =
      static_cast<std::uint32_t>(min(static_cast<std::uint64_t>(kMaxMTile), rows - m_base));

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t nwarps = blockDim.x >> 5U;
  const std::uint64_t n_blocks = a8_block_size > 0U ? (k / a8_block_size) : 1ULL;
  const std::uint64_t blk_k = a8_block_size > 0U ? a8_block_size : k;
  const bool vec16 =
      (blk_k % 16ULL == 0ULL) && ((reinterpret_cast<std::uintptr_t>(u8) & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(a_s8) & 15U) == 0U) && ((k & 15ULL) == 0ULL);

  for (std::uint32_t ln = warp; ln < bn; ln += nwarps) {
    const std::uint64_t n_idx = n_base + ln;
    if (n_idx >= n) continue;
    float y_acc[kMaxMTile];
#pragma unroll
    for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) y_acc[mi] = 0.0F;
    const std::uint8_t* wrow_base = u8 + n_idx * k;

    for (std::uint64_t b = 0; b < n_blocks; ++b) {
      const std::uint64_t k0 = b * blk_k;
      std::int32_t acc[kMaxMTile];
#pragma unroll
      for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) acc[mi] = 0;
      const std::uint8_t* wrow = wrow_base + k0;
      if (vec16) {
        for (std::uint64_t j = static_cast<std::uint64_t>(lane) * 16ULL; j < blk_k; j += 512ULL) {
          const uint4 w4 = *reinterpret_cast<const uint4*>(wrow + j);
          const std::int32_t ws0 = fitq_dev::U8x4ToS8x4(w4.x);
          const std::int32_t ws1 = fitq_dev::U8x4ToS8x4(w4.y);
          const std::int32_t ws2 = fitq_dev::U8x4ToS8x4(w4.z);
          const std::int32_t ws3 = fitq_dev::U8x4ToS8x4(w4.w);
#pragma unroll
          for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
            if (mi < m_count) {
              const int4 x4 = *reinterpret_cast<const int4*>(a_s8 + (m_base + mi) * k + k0 + j);
              acc[mi] = __dp4a(ws0, x4.x, acc[mi]);
              acc[mi] = __dp4a(ws1, x4.y, acc[mi]);
              acc[mi] = __dp4a(ws2, x4.z, acc[mi]);
              acc[mi] = __dp4a(ws3, x4.w, acc[mi]);
            }
          }
        }
      } else {
        for (std::uint64_t j = static_cast<std::uint64_t>(lane) * 4ULL; j < blk_k; j += 128ULL) {
          const std::int32_t ws =
              fitq_dev::U8x4ToS8x4(*reinterpret_cast<const std::uint32_t*>(wrow + j));
#pragma unroll
          for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
            if (mi < m_count) {
              acc[mi] = __dp4a(ws, LoadInt32Aligned(a_s8 + (m_base + mi) * k + k0 + j), acc[mi]);
            }
          }
        }
      }
#pragma unroll
      for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
        if (mi < m_count) {
          const std::int32_t total = WarpReduceSumI32(acc[mi]);
          if (lane == 0U) {
            y_acc[mi] = __fadd_rn(y_acc[mi], __fmul_rn(a_scale[(m_base + mi) * n_blocks + b],
                                                       static_cast<float>(total)));
          }
        }
      }
    }
    if (lane == 0U) {
      const float w_scale = __fmul_rn(
          unit, fitq_dev::LoadRowScale(s_row, static_cast<std::uint32_t>(n_idx), scale_is_f32));
#pragma unroll
      for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
        if (mi < m_count) {
          const float val = __fmul_rn(y_acc[mi], w_scale);
          if (rot_out <= 1U) {
            y[(m_base + mi) * y_stride + n_idx] = val;
          } else {
            smem[mi * bn + ln] = val;
          }
        }
      }
    }
  }
  if (rot_out <= 1U) return;
  __syncthreads();
  if (rot_out == 128U && bn == 128U) {
    for (std::uint32_t mi = warp; mi < m_count; mi += nwarps) {
      fitq_dev::ApplyRotOutWarp128(smem + mi * bn, n_base, out_signs, y + (m_base + mi) * y_stride);
    }
    return;
  }
  if (rot_out == 64U && bn == 64U) {
    for (std::uint32_t mi = warp; mi < m_count; mi += nwarps) {
      fitq_dev::ApplyRotOutWarp64(smem + mi * bn, n_base, out_signs, y + (m_base + mi) * y_stride);
    }
    return;
  }
  for (std::uint32_t mi = 0; mi < m_count; ++mi) {
    fitq_dev::ApplyRotOutEpilogueRow(smem + mi * bn, bn, n_base, n, rot_out, out_signs,
                                     y + (m_base + mi) * y_stride);
    if (mi + 1U < m_count) __syncthreads();
  }
}

template <std::uint8_t kCodeId, bool kInputMajor>
__global__ void FitqGemvA16TrellisKernel(const std::uint32_t* __restrict__ streams,
                                         const void* __restrict__ s_row, bool scale_is_f32,
                                         float unit, std::uint64_t n, std::uint64_t k,
                                         std::uint32_t rot_out,
                                         const std::uint32_t* __restrict__ out_signs,
                                         const float* __restrict__ x_rot, std::uint64_t rows,
                                         float* __restrict__ y, std::uint64_t y_stride) {
  extern __shared__ float smem[];
  __shared__ std::uint32_t s_tw[8][48];
  constexpr fitq_dev::CodeMeta m_info = fitq_dev::kCodes[kCodeId];
  constexpr float centre = static_cast<float>(m_info.centre_256) * (1.0F / 256.0F);

  const std::uint32_t bn = blockDim.x >> 1U;
  const std::uint64_t n_base = static_cast<std::uint64_t>(blockIdx.x) * bn;
  const std::uint64_t m_base = static_cast<std::uint64_t>(blockIdx.y) * kMaxMTile;
  if (n_base >= n || m_base >= rows) return;
  const std::uint32_t m_count =
      static_cast<std::uint32_t>(min(static_cast<std::uint64_t>(kMaxMTile), rows - m_base));

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t r_in_tile = lane >> 1U;
  const std::uint32_t c_half = lane & 1U;
  const std::uint64_t n_tile = (n_base >> 4U) + warp;
  const std::uint64_t n_idx = n_base + (warp << 4U) + r_in_tile;
  const bool tile_valid = (n_base + (warp << 4U)) < n;
  const bool row_valid = n_idx < n;

  const std::uint64_t nt = n >> 4U;
  const std::uint64_t kt = k >> 4U;
  const float w_scale =
      row_valid
          ? (unit * fitq_dev::LoadRowScale(s_row, static_cast<std::uint32_t>(n_idx), scale_is_f32))
          : 0.0F;

  float acc[kMaxMTile];
#pragma unroll
  for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) acc[mi] = 0.0F;

  if (tile_valid) {
    const std::uint32_t t0 = (r_in_tile << 2U) | (c_half << 1U);
    const std::uint32_t t1 = t0 | 1U;
    for (std::uint64_t kt_i = 0; kt_i < kt; ++kt_i) {
      const std::uint64_t tile_idx = kInputMajor ? (kt_i * nt + n_tile) : (n_tile * kt + kt_i);
      const std::uint32_t* tw = streams + tile_idx * m_info.words_per_tile;
      fitq_dev::LoadTileWarp<kCodeId>(tw, s_tw[warp]);
      const std::uint32_t u0 = fitq_dev::DecodeTileStepU8x4<kCodeId>(s_tw[warp], t0);
      const std::uint32_t u1 = fitq_dev::DecodeTileStepU8x4<kCodeId>(s_tw[warp], t1);
      __syncwarp();
      const std::uint64_t k_off = (kt_i << 4U) + (c_half << 3U);

      float wv[8];
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        wv[v] = ((static_cast<float>((u0 >> (8 * v)) & 0xFFU) - centre) * w_scale);
        wv[v + 4] = ((static_cast<float>((u1 >> (8 * v)) & 0xFFU) - centre) * w_scale);
      }
#pragma unroll
      for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
        if (mi < m_count) {
          const float* xr = x_rot + (m_base + mi) * k + k_off;
#pragma unroll
          for (int v = 0; v < 8; ++v) acc[mi] = fmaf(wv[v], xr[v], acc[mi]);
        }
      }
    }
  }
#pragma unroll
  for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
    if (mi < m_count) acc[mi] += __shfl_xor_sync(0xFFFFFFFFU, acc[mi], 1);
  }
  const std::uint32_t local_n = (warp << 4U) + r_in_tile;
  if (rot_out <= 1U) {
    if (row_valid && c_half == 0U) {
#pragma unroll
      for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
        if (mi < m_count) y[(m_base + mi) * y_stride + n_idx] = acc[mi];
      }
    }
    return;
  }
  if (c_half == 0U) {
#pragma unroll
    for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
      if (mi < m_count) smem[mi * bn + local_n] = acc[mi];
    }
  }
  __syncthreads();
  if (rot_out == 128U && bn == 128U) {
    const std::uint32_t nwarps = blockDim.x >> 5U;
    for (std::uint32_t mi = warp; mi < m_count; mi += nwarps) {
      fitq_dev::ApplyRotOutWarp128(smem + mi * bn, n_base, out_signs, y + (m_base + mi) * y_stride);
    }
    return;
  }
  if (rot_out == 64U && bn == 64U) {
    const std::uint32_t nwarps = blockDim.x >> 5U;
    for (std::uint32_t mi = warp; mi < m_count; mi += nwarps) {
      fitq_dev::ApplyRotOutWarp64(smem + mi * bn, n_base, out_signs, y + (m_base + mi) * y_stride);
    }
    return;
  }
  for (std::uint32_t mi = 0; mi < m_count; ++mi) {
    fitq_dev::ApplyRotOutEpilogueRow(smem + mi * bn, bn, n_base, n, rot_out, out_signs,
                                     y + (m_base + mi) * y_stride);
    if (mi + 1U < m_count) __syncthreads();
  }
}

__global__ void FitqGemvA16Plain8Kernel(const std::uint8_t* __restrict__ u8,
                                        const void* __restrict__ s_row, bool scale_is_f32,
                                        float unit, std::uint64_t n, std::uint64_t k,
                                        std::uint32_t bn, std::uint32_t rot_out,
                                        const std::uint32_t* __restrict__ out_signs,
                                        const float* __restrict__ x_rot, std::uint64_t rows,
                                        float* __restrict__ y, std::uint64_t y_stride) {
  extern __shared__ float smem[];
  const std::uint64_t n_base = static_cast<std::uint64_t>(blockIdx.x) * bn;
  const std::uint64_t m_base = static_cast<std::uint64_t>(blockIdx.y) * kMaxMTile;
  if (n_base >= n || m_base >= rows) return;
  const std::uint32_t m_count =
      static_cast<std::uint32_t>(min(static_cast<std::uint64_t>(kMaxMTile), rows - m_base));

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t nwarps = blockDim.x >> 5U;

  for (std::uint32_t ln = warp; ln < bn; ln += nwarps) {
    const std::uint64_t n_idx = n_base + ln;
    if (n_idx >= n) continue;
    const float w_scale =
        unit * fitq_dev::LoadRowScale(s_row, static_cast<std::uint32_t>(n_idx), scale_is_f32);
    float acc[kMaxMTile];
#pragma unroll
    for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) acc[mi] = 0.0F;
    const std::uint8_t* wrow = u8 + n_idx * k;
    for (std::uint64_t j = static_cast<std::uint64_t>(lane) * 4ULL; j < k; j += 128ULL) {
      float wv[4];
#pragma unroll
      for (int v = 0; v < 4; ++v) wv[v] = (static_cast<float>(wrow[j + v]) - 128.0F) * w_scale;
#pragma unroll
      for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
        if (mi < m_count) {
          const float* xr = x_rot + (m_base + mi) * k + j;
#pragma unroll
          for (int v = 0; v < 4; ++v) acc[mi] = fmaf(wv[v], xr[v], acc[mi]);
        }
      }
    }
#pragma unroll
    for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
      if (mi < m_count) {
        const float total = WarpReduceSumF32(acc[mi]);
        if (lane == 0U) {
          if (rot_out <= 1U) {
            y[(m_base + mi) * y_stride + n_idx] = total;
          } else {
            smem[mi * bn + ln] = total;
          }
        }
      }
    }
  }
  if (rot_out <= 1U) return;
  __syncthreads();
  if (rot_out == 128U && bn == 128U) {
    for (std::uint32_t mi = warp; mi < m_count; mi += nwarps) {
      fitq_dev::ApplyRotOutWarp128(smem + mi * bn, n_base, out_signs, y + (m_base + mi) * y_stride);
    }
    return;
  }
  if (rot_out == 64U && bn == 64U) {
    for (std::uint32_t mi = warp; mi < m_count; mi += nwarps) {
      fitq_dev::ApplyRotOutWarp64(smem + mi * bn, n_base, out_signs, y + (m_base + mi) * y_stride);
    }
    return;
  }
  for (std::uint32_t mi = 0; mi < m_count; ++mi) {
    fitq_dev::ApplyRotOutEpilogueRow(smem + mi * bn, bn, n_base, n, rot_out, out_signs,
                                     y + (m_base + mi) * y_stride);
    if (mi + 1U < m_count) __syncthreads();
  }
}

// Single-row (rows == 1) Split-K trellis GEMV: fills all SMs when N is small (e.g.
// N=512..8192) by partitioning K across gridDim.y. Writes partial[split, n] without
// rot_out; FitqReduceRotOutKernel reduces + applies R_out^{-1} in registers (~1.5 us).
template <std::uint8_t kCodeId, bool kInputMajor>
__global__ void FitqGemvA8TrellisSplitKKernel(const std::uint32_t* __restrict__ streams,
                                              std::uint64_t n, std::uint64_t k,
                                              std::uint32_t a8_block_size,
                                              const std::int8_t* __restrict__ a_s8,
                                              const float* __restrict__ a_scale,
                                              const std::int32_t* __restrict__ a_sum,
                                              std::uint32_t split_k, float* __restrict__ partials) {
  __shared__ std::uint32_t s_tw[2][8][48];
  constexpr fitq_dev::CodeMeta m_info = fitq_dev::kCodes[kCodeId];
  constexpr std::uint32_t kW = m_info.words_per_tile;
  constexpr float bias_c = fitq_dev::BiasC<kCodeId>();

  const std::uint32_t bn = blockDim.x >> 1U;
  const std::uint64_t n_base = static_cast<std::uint64_t>(blockIdx.x) * bn;
  const std::uint32_t split = blockIdx.y;
  if (n_base >= n || split >= split_k) return;

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t r_in_tile = lane >> 1U;
  const std::uint32_t c_half = lane & 1U;
  const std::uint64_t n_tile = (n_base >> 4U) + warp;
  const std::uint64_t n_idx = n_base + (warp << 4U) + r_in_tile;
  if ((n_base + (warp << 4U)) >= n) return;
  const bool row_valid = n_idx < n;

  const std::uint64_t nt = n >> 4U;
  const std::uint64_t kt = k >> 4U;
  const std::uint64_t tile_step = kInputMajor ? (nt * kW) : kW;
  const bool per_block = a8_block_size > 0U;
  const std::uint64_t n_blocks = per_block ? (k / a8_block_size) : 1ULL;
  const std::uint64_t kt_per_blk = per_block ? (a8_block_size >> 4U) : kt;
  const std::uint64_t b_begin =
      per_block ? ((static_cast<std::uint64_t>(split) * n_blocks) / split_k) : 0ULL;
  const std::uint64_t b_end =
      per_block ? ((static_cast<std::uint64_t>(split + 1U) * n_blocks) / split_k) : 1ULL;
  const std::uint64_t kt_begin =
      per_block ? (b_begin * kt_per_blk) : ((static_cast<std::uint64_t>(split) * kt) / split_k);
  const std::uint64_t kt_end =
      per_block ? (b_end * kt_per_blk) : ((static_cast<std::uint64_t>(split + 1U) * kt) / split_k);

  std::int32_t final_i32 = 0;
  if (kt_begin < kt_end) {
    const std::uint32_t t0 = (r_in_tile << 2U) | (c_half << 1U);
    const std::uint32_t t1 = t0 | 1U;
    const std::uint64_t start_idx =
        kInputMajor ? (kt_begin * nt + n_tile) : (n_tile * kt + kt_begin);
    const std::uint32_t* tw = streams + start_idx * kW;

    if (lane < kW) s_tw[0][warp][lane] = __ldg(tw + lane);
    if constexpr (kW > 32U) {
      if (lane + 32U < kW) s_tw[0][warp][lane + 32U] = __ldg(tw + lane + 32U);
    }
    __syncwarp();

    std::uint32_t cur = 0U;
    std::int32_t acc_i32 = 0;
    std::uint64_t blk = b_begin;
    std::uint64_t kt_in_blk = 0;
    for (std::uint64_t kt_i = kt_begin; kt_i < kt_end; ++kt_i) {
      std::uint32_t p0 = 0U, p1 = 0U;
      if (kt_i + 1ULL < kt_end) {
        const std::uint32_t* tw_next = tw + tile_step;
        if (lane < kW) p0 = __ldg(tw_next + lane);
        if constexpr (kW > 32U) {
          if (lane + 32U < kW) p1 = __ldg(tw_next + lane + 32U);
        }
      }
      const std::uint32_t* stw = s_tw[cur][warp];
      const std::int32_t w0 = fitq_dev::U8x4ToS8x4(fitq_dev::DecodeTileStepU8x4<kCodeId>(stw, t0));
      const std::int32_t w1 = fitq_dev::U8x4ToS8x4(fitq_dev::DecodeTileStepU8x4<kCodeId>(stw, t1));
      const std::int8_t* xrow = a_s8 + (kt_i << 4U) + (c_half << 3U);
      acc_i32 = __dp4a(w0, LoadInt32Aligned(xrow), acc_i32);
      acc_i32 = __dp4a(w1, LoadInt32Aligned(xrow + 4), acc_i32);

      if (per_block) {
        ++kt_in_blk;
        if (kt_in_blk == kt_per_blk) {
          const std::int32_t total = acc_i32 + __shfl_xor_sync(0xFFFFFFFFU, acc_i32, 1);
          if (c_half == 0U && row_valid) {
            partials[blk * n + n_idx] = __fmul_rn(
                a_scale[blk],
                __fmaf_rn(bias_c, static_cast<float>(a_sum[blk]), static_cast<float>(total)));
          }
          acc_i32 = 0;
          kt_in_blk = 0;
          ++blk;
        }
      }
      if (kt_i + 1ULL < kt_end) {
        cur ^= 1U;
        if (lane < kW) s_tw[cur][warp][lane] = p0;
        if constexpr (kW > 32U) {
          if (lane + 32U < kW) s_tw[cur][warp][lane + 32U] = p1;
        }
        __syncwarp();
        tw += tile_step;
      }
    }
    if (!per_block) {
      final_i32 = acc_i32 + __shfl_xor_sync(0xFFFFFFFFU, acc_i32, 1);
    }
  }
  if (!per_block && c_half == 0U && row_valid) {
    // Store exact int32 partial sum so reduction matches sequential order bit-for-bit.
    reinterpret_cast<std::int32_t*>(partials)[static_cast<std::uint64_t>(split) * n + n_idx] =
        final_i32;
  }
}

// Single-row (rows == 1) coalesced uint4 Split-K plain8 GEMV (for rot_out > 1, e.g. FITQ 1.0
// dense ssm_out where bn=128 launched only 16 CTAs). Writes exact int32 partials (when
// a8_block_size == 0) or per-block float partials (when > 0) for bit-exact row invariance.
__global__ void FitqGemvA8Plain8SplitKKernel(const std::uint8_t* __restrict__ u8, std::uint64_t n,
                                             std::uint64_t k, std::uint32_t a8_block_size,
                                             const std::int8_t* __restrict__ a_s8,
                                             const float* __restrict__ a_scale,
                                             std::uint32_t split_k, float* __restrict__ partials) {
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t nwarps = blockDim.x >> 5U;
  const std::uint64_t n_idx = static_cast<std::uint64_t>(blockIdx.x) * nwarps + warp;
  const std::uint32_t split = blockIdx.y;
  if (n_idx >= n || split >= split_k) return;

  const bool per_block = a8_block_size > 0U;
  const std::uint64_t n_blocks = per_block ? (k / a8_block_size) : 1ULL;
  const std::uint64_t blk_k = per_block ? a8_block_size : k;
  const std::uint8_t* wrow_base = u8 + n_idx * k;

  if (per_block) {
    const std::uint64_t b_begin = (static_cast<std::uint64_t>(split) * n_blocks) / split_k;
    const std::uint64_t b_end = (static_cast<std::uint64_t>(split + 1U) * n_blocks) / split_k;
    for (std::uint64_t b = b_begin; b < b_end; ++b) {
      const std::uint64_t k0 = b * blk_k;
      std::int32_t acc = 0;
      for (std::uint64_t j = static_cast<std::uint64_t>(lane) * 16ULL; j + 16ULL <= blk_k;
           j += 512ULL) {
        const uint4 w4 = *reinterpret_cast<const uint4*>(wrow_base + k0 + j);
        const int4 x4 = *reinterpret_cast<const int4*>(a_s8 + k0 + j);
        acc = __dp4a(fitq_dev::U8x4ToS8x4(w4.x), x4.x, acc);
        acc = __dp4a(fitq_dev::U8x4ToS8x4(w4.y), x4.y, acc);
        acc = __dp4a(fitq_dev::U8x4ToS8x4(w4.z), x4.z, acc);
        acc = __dp4a(fitq_dev::U8x4ToS8x4(w4.w), x4.w, acc);
      }
      const std::int32_t total = WarpReduceSumI32(acc);
      if (lane == 0U) partials[b * n + n_idx] = __fmul_rn(a_scale[b], static_cast<float>(total));
    }
  } else {
    const std::uint64_t vecs = k >> 4U;
    const std::uint64_t v_begin = (static_cast<std::uint64_t>(split) * vecs) / split_k;
    const std::uint64_t v_end = (static_cast<std::uint64_t>(split + 1U) * vecs) / split_k;
    std::int32_t acc = 0;
    for (std::uint64_t vi = v_begin + lane; vi < v_end; vi += 32ULL) {
      const std::uint64_t j = vi << 4U;
      const uint4 w4 = *reinterpret_cast<const uint4*>(wrow_base + j);
      const int4 x4 = *reinterpret_cast<const int4*>(a_s8 + j);
      acc = __dp4a(fitq_dev::U8x4ToS8x4(w4.x), x4.x, acc);
      acc = __dp4a(fitq_dev::U8x4ToS8x4(w4.y), x4.y, acc);
      acc = __dp4a(fitq_dev::U8x4ToS8x4(w4.z), x4.z, acc);
      acc = __dp4a(fitq_dev::U8x4ToS8x4(w4.w), x4.w, acc);
    }
    const std::int32_t total = WarpReduceSumI32(acc);
    if (lane == 0U) {
      reinterpret_cast<std::int32_t*>(partials)[static_cast<std::uint64_t>(split) * n + n_idx] =
          total;
    }
  }
}

// Zero-SMEM Split-K reduction + register Hadamard-128/64 + output signs (single-row decode).
// Bit-for-bit identical to sequential FitqGemvA8TrellisKernel:
//   - When int32_mode (a8_block_size == 0): sums exact int32 partials, adds bias_c * a_sum[0],
//     then multiplies by a_scale[0] * w_scale.
//   - When !int32_mode (a8_block_size > 0): sums per-block float partials in exact sequential
//     order b = 0..n_partials-1, then multiplies by w_scale.
__global__ void FitqReduceRotOutKernel(const float* __restrict__ partials, std::uint32_t n_partials,
                                       std::uint64_t n, std::uint32_t rot_out,
                                       const std::uint32_t* __restrict__ out_signs, bool int32_mode,
                                       float bias_c, const float* __restrict__ a_scale,
                                       const std::int32_t* __restrict__ a_sum,
                                       const void* __restrict__ s_row, bool scale_is_f32,
                                       float unit, float* __restrict__ y) {
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t nwarps = blockDim.x >> 5U;

  const auto reduce_one = [&](std::uint64_t idx) -> float {
    const float ws = __fmul_rn(
        unit, fitq_dev::LoadRowScale(s_row, static_cast<std::uint32_t>(idx), scale_is_f32));
    if (int32_mode) {
      const auto* pi = reinterpret_cast<const std::int32_t*>(partials);
      std::int32_t sum_i = 0;
      for (std::uint32_t s = 0; s < n_partials; ++s) {
        sum_i += pi[static_cast<std::uint64_t>(s) * n + idx];
      }
      const float y_acc = __fmul_rn(
          a_scale[0], __fmaf_rn(bias_c, static_cast<float>(a_sum[0]), static_cast<float>(sum_i)));
      return __fmul_rn(y_acc, ws);
    }
    float sum = 0.0F;
    for (std::uint32_t s = 0; s < n_partials; ++s) {
      sum = __fadd_rn(sum, partials[static_cast<std::uint64_t>(s) * n + idx]);
    }
    return __fmul_rn(sum, ws);
  };

  if (rot_out <= 1U) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    y[idx] = reduce_one(idx);
    return;
  }

  if (rot_out == 128U) {
    const std::uint64_t n_base = (static_cast<std::uint64_t>(blockIdx.x) * nwarps + warp) << 7U;
    if (n_base >= n) return;
    const std::uint32_t c = lane << 2U;
    float v[4];
    if (int32_mode) {
      const auto* pi = reinterpret_cast<const std::int32_t*>(partials);
      std::int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (std::uint32_t s = 0; s < n_partials; ++s) {
        const int4 p =
            *reinterpret_cast<const int4*>(pi + static_cast<std::uint64_t>(s) * n + n_base + c);
        s0 += p.x;
        s1 += p.y;
        s2 += p.z;
        s3 += p.w;
      }
      const float sx = a_scale[0];
      const float sa_f = static_cast<float>(a_sum[0]);
      const std::int32_t sv[4] = {s0, s1, s2, s3};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float ws =
            __fmul_rn(unit, fitq_dev::LoadRowScale(
                                s_row, static_cast<std::uint32_t>(n_base + c + i), scale_is_f32));
        const float y_acc = __fmul_rn(sx, __fmaf_rn(bias_c, sa_f, static_cast<float>(sv[i])));
        v[i] = __fmul_rn(y_acc, ws);
      }
    } else {
      v[0] = v[1] = v[2] = v[3] = 0.0F;
      for (std::uint32_t s = 0; s < n_partials; ++s) {
        const float4 p = *reinterpret_cast<const float4*>(
            partials + static_cast<std::uint64_t>(s) * n + n_base + c);
        v[0] = __fadd_rn(v[0], p.x);
        v[1] = __fadd_rn(v[1], p.y);
        v[2] = __fadd_rn(v[2], p.z);
        v[3] = __fadd_rn(v[3], p.w);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float ws =
            __fmul_rn(unit, fitq_dev::LoadRowScale(
                                s_row, static_cast<std::uint32_t>(n_base + c + i), scale_is_f32));
        v[i] = __fmul_rn(v[i], ws);
      }
    }
    fitq_dev::Hadamard128Warp(v);
    if (out_signs != nullptr) {
      const auto gn = static_cast<std::uint32_t>(n_base + c);
      const std::uint32_t word = out_signs[gn >> 5U] >> (gn & 31U);
      v[0] = (word & 1U) ? -v[0] : v[0];
      v[1] = (word & 2U) ? -v[1] : v[1];
      v[2] = (word & 4U) ? -v[2] : v[2];
      v[3] = (word & 8U) ? -v[3] : v[3];
    }
    float* dst = y + n_base + c;
    if ((reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U) {
      *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
    } else {
      dst[0] = v[0];
      dst[1] = v[1];
      dst[2] = v[2];
      dst[3] = v[3];
    }
    return;
  }

  if (rot_out == 64U) {
    const std::uint64_t n_base = (static_cast<std::uint64_t>(blockIdx.x) * nwarps + warp) << 6U;
    if (n_base >= n) return;
    const std::uint32_t c = lane << 1U;
    float v[2] = {reduce_one(n_base + c), reduce_one(n_base + c + 1U)};
    fitq_dev::Hadamard64Warp(v);
    if (out_signs != nullptr) {
      const auto gn = static_cast<std::uint32_t>(n_base + c);
      const std::uint32_t word = out_signs[gn >> 5U] >> (gn & 31U);
      v[0] = (word & 1U) ? -v[0] : v[0];
      v[1] = (word & 2U) ? -v[1] : v[1];
    }
    y[n_base + c] = v[0];
    y[n_base + c + 1U] = v[1];
    return;
  }

  // General rot_out in [2, 32] (one CTA per rot_out sub-block).
  extern __shared__ float smem[];
  const std::uint64_t n_base = static_cast<std::uint64_t>(blockIdx.x) * rot_out;
  if (n_base >= n) return;
  for (std::uint32_t i = threadIdx.x; i < rot_out; i += blockDim.x) {
    smem[i] = reduce_one(n_base + i);
  }
  __syncthreads();
  fitq_dev::HadamardBlockSmem(smem, rot_out, threadIdx.x, blockDim.x);
  for (std::uint32_t i = threadIdx.x; i < rot_out; i += blockDim.x) {
    const std::uint64_t gn = n_base + i;
    if (gn < n) y[gn] = smem[i] * fitq_dev::LoadSign(out_signs, static_cast<std::uint32_t>(gn));
  }
}

std::uint32_t ChooseBn(std::uint16_t rot_out) {
  if (rot_out == 64U) return 64U;
  return 128U;
}

float BiasCHost(std::uint8_t code) {
  const auto* info = format::FitqCodeInfoOf(static_cast<format::FitqCode>(code));
  if (info == nullptr) return 0.0F;
  return static_cast<float>(32768 - static_cast<std::int32_t>(info->centre_256)) * (1.0F / 256.0F);
}

void LaunchReduceRotOut(const float* partials, std::uint32_t split_k, const FitqLinearOperands& op,
                        bool scale_f32, float bias_c, const float* a_scale,
                        const std::int32_t* a_sum, float* y, cudaStream_t stream) {
  const bool int32_mode = op.a8_block_size == 0U;
  const std::uint32_t n_partials =
      int32_mode ? split_k : static_cast<std::uint32_t>(op.k / op.a8_block_size);
  const auto* out_signs = reinterpret_cast<const std::uint32_t*>(op.out_signs);
  if (op.rot_out <= 1U) {
    const std::uint32_t threads = 128U;
    const std::uint32_t gx = static_cast<std::uint32_t>((op.n + threads - 1ULL) / threads);
    FitqReduceRotOutKernel<<<gx, threads, 0, stream>>>(partials, n_partials, op.n, op.rot_out,
                                                       out_signs, int32_mode, bias_c, a_scale,
                                                       a_sum, op.s_row, scale_f32, op.unit, y);
  } else if (op.rot_out == 128U) {
    constexpr std::uint32_t kWarps = 4U;
    const std::uint64_t n_blks = op.n >> 7U;
    const std::uint32_t gx = static_cast<std::uint32_t>((n_blks + kWarps - 1ULL) / kWarps);
    FitqReduceRotOutKernel<<<gx, kWarps * 32U, 0, stream>>>(partials, n_partials, op.n, op.rot_out,
                                                            out_signs, int32_mode, bias_c, a_scale,
                                                            a_sum, op.s_row, scale_f32, op.unit, y);
  } else if (op.rot_out == 64U) {
    constexpr std::uint32_t kWarps = 4U;
    const std::uint64_t n_blks = op.n >> 6U;
    const std::uint32_t gx = static_cast<std::uint32_t>((n_blks + kWarps - 1ULL) / kWarps);
    FitqReduceRotOutKernel<<<gx, kWarps * 32U, 0, stream>>>(partials, n_partials, op.n, op.rot_out,
                                                            out_signs, int32_mode, bias_c, a_scale,
                                                            a_sum, op.s_row, scale_f32, op.unit, y);
  } else {
    const std::uint32_t gx = static_cast<std::uint32_t>(op.n / op.rot_out);
    const std::uint32_t threads = std::max<std::uint32_t>(32U, op.rot_out);
    FitqReduceRotOutKernel<<<gx, threads, static_cast<std::size_t>(op.rot_out) * sizeof(float),
                             stream>>>(partials, n_partials, op.n, op.rot_out, out_signs,
                                       int32_mode, bias_c, a_scale, a_sum, op.s_row, scale_f32,
                                       op.unit, y);
  }
}

}  // namespace

Status RunFitqGemvA8(const FitqLinearOperands& op, const std::int8_t* a_s8, const float* a_scale,
                     const std::int32_t* a_sum, std::uint64_t rows, float* y,
                     std::uint64_t y_stride, std::uint32_t /*device_features*/, Stream stream,
                     float* splitk_scratch, std::uint64_t splitk_scratch_bytes) {
  if (rows == 0 || op.n == 0 || op.k == 0) return {};
  if (!op.streams || !op.s_row || !a_s8 || !a_scale || !a_sum || !y || y_stride < op.n) {
    return std::unexpected("FITQ GEMV A8 invalid arguments");
  }
  if (!fitq_dev::IsValidFitqRotOut(op.rot_out) || (op.rot_out > 1U && op.n % op.rot_out != 0U)) {
    return std::unexpected("FITQ rot_out must be 1 or a power of two in [2, 128] dividing N");
  }
  const bool is_plain8 = op.code == format::FitqCode::kPlain8;
  const std::uint64_t blk_align = is_plain8 ? 4ULL : 16ULL;
  if (is_plain8 && (op.k % 4U != 0U)) {
    return std::unexpected("FITQ plain8 K must be a multiple of 4");
  }
  if (op.a8_block_size > 0U &&
      (op.a8_block_size % blk_align != 0U || op.k % op.a8_block_size != 0U)) {
    return std::unexpected("FITQ a8_block_size must be aligned and divide K");
  }
  const bool scale_f32 = op.scale_dtype == format::AffineScale::kF32;

  if (op.code == format::FitqCode::kPlain8) {
    const std::uint64_t blk_k = op.a8_block_size > 0U ? op.a8_block_size : op.k;
    const bool vec16 = (blk_k % 16ULL == 0ULL) && (op.k % 16ULL == 0ULL) &&
                       ((reinterpret_cast<std::uintptr_t>(op.streams) & 15U) == 0U) &&
                       ((reinterpret_cast<std::uintptr_t>(a_s8) & 15U) == 0U);
    if (op.rot_out <= 1U && vec16) {
      constexpr std::uint32_t kWarps = 8U;
      constexpr std::uint32_t kThreads = kWarps * 32U;
      const std::uint32_t grid_x = static_cast<std::uint32_t>((op.n + kWarps - 1U) / kWarps);
      if (rows == 1ULL) {
        FitqGemvA8Plain8WarpRowKernel<true>
            <<<dim3(grid_x, 1U), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
                reinterpret_cast<const std::uint8_t*>(op.streams), op.s_row, scale_f32, op.unit,
                op.n, op.k, op.a8_block_size, a_s8, a_scale, rows, y, y_stride);
      } else {
        const std::uint32_t grid_y =
            static_cast<std::uint32_t>((rows + kMaxMTile - 1U) / kMaxMTile);
        FitqGemvA8Plain8WarpRowKernel<false>
            <<<dim3(grid_x, grid_y), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
                reinterpret_cast<const std::uint8_t*>(op.streams), op.s_row, scale_f32, op.unit,
                op.n, op.k, op.a8_block_size, a_s8, a_scale, rows, y, y_stride);
      }
    } else {
      const std::uint32_t bn = ChooseBn(op.rot_out);
      const std::uint32_t sk = (rows == 1ULL && vec16 && splitk_scratch != nullptr)
                                   ? FitqGemvSplitKFactor(op.n, op.k, op.a8_block_size, bn)
                                   : 1U;
      const std::uint64_t sk_slots =
          op.a8_block_size > 0U ? (op.k / op.a8_block_size) : static_cast<std::uint64_t>(sk);
      const std::uint64_t sk_need = sk_slots * op.n * sizeof(float);
      if (rows == 1ULL && sk > 1U && splitk_scratch_bytes >= sk_need &&
          (reinterpret_cast<std::uintptr_t>(splitk_scratch) & 15U) == 0U) {
        constexpr std::uint32_t kWarps = 8U;
        const std::uint32_t grid_x = static_cast<std::uint32_t>((op.n + kWarps - 1U) / kWarps);
        FitqGemvA8Plain8SplitKKernel<<<dim3(grid_x, sk), kWarps * 32U, 0,
                                       static_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const std::uint8_t*>(op.streams), op.n, op.k, op.a8_block_size, a_s8,
            a_scale, sk, splitk_scratch);
        LaunchReduceRotOut(splitk_scratch, sk, op, scale_f32, 0.0F, a_scale, a_sum, y,
                           static_cast<cudaStream_t>(stream));
      } else {
        constexpr std::uint32_t kThreads = 256U;
        const std::size_t smem =
            op.rot_out > 1U ? static_cast<std::size_t>(kMaxMTile) * bn * sizeof(float) : 0;
        dim3 grid(static_cast<unsigned>((op.n + bn - 1U) / bn),
                  static_cast<unsigned>((rows + kMaxMTile - 1U) / kMaxMTile));
        FitqGemvA8Plain8Kernel<<<grid, kThreads, smem, static_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const std::uint8_t*>(op.streams), op.s_row, scale_f32, op.unit, op.n,
            op.k, bn, op.rot_out, reinterpret_cast<const std::uint32_t*>(op.out_signs),
            op.a8_block_size, a_s8, a_scale, a_sum, rows, y, y_stride);
      }
    }
  } else if (format::IsFitqTrellisCode(op.code)) {
    if (op.n % 16U != 0U || op.k % 16U != 0U) {
      return std::unexpected("FITQ trellis matrix dimensions must be multiples of 16");
    }
    const std::uint32_t bn = ChooseBn(op.rot_out);
    const std::uint32_t threads = bn * 2U;  // 2 lanes per output row
    const std::uint32_t sk = (rows == 1ULL && splitk_scratch != nullptr)
                                 ? FitqGemvSplitKFactor(op.n, op.k, op.a8_block_size, bn)
                                 : 1U;
    const std::uint64_t sk_slots =
        op.a8_block_size > 0U ? (op.k / op.a8_block_size) : static_cast<std::uint64_t>(sk);
    const std::uint64_t sk_need = sk_slots * op.n * sizeof(float);
    const bool use_splitk = rows == 1ULL && sk > 1U && splitk_scratch_bytes >= sk_need &&
                            (reinterpret_cast<std::uintptr_t>(splitk_scratch) & 15U) == 0U;
    const std::uint64_t m_tile = rows == 1ULL ? 1ULL : kMaxMTile;
    const std::size_t smem = (!use_splitk && op.rot_out > 1U)
                                 ? static_cast<std::size_t>(m_tile) * bn * sizeof(float)
                                 : 0;
    dim3 grid(static_cast<unsigned>((op.n + bn - 1U) / bn),
              use_splitk ? sk : static_cast<unsigned>((rows + m_tile - 1U) / m_tile));
    const auto code_id = static_cast<std::uint8_t>(op.code);
    fitq_dev::DispatchFitqTrellisCodeHost(code_id, [&](auto code_tag) {
      constexpr std::uint8_t kC = decltype(code_tag)::value;
      if (use_splitk) {
        if (op.input_major) {
          FitqGemvA8TrellisSplitKKernel<kC, true>
              <<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
                  reinterpret_cast<const std::uint32_t*>(op.streams), op.n, op.k, op.a8_block_size,
                  a_s8, a_scale, a_sum, sk, splitk_scratch);
        } else {
          FitqGemvA8TrellisSplitKKernel<kC, false>
              <<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
                  reinterpret_cast<const std::uint32_t*>(op.streams), op.n, op.k, op.a8_block_size,
                  a_s8, a_scale, a_sum, sk, splitk_scratch);
        }
        LaunchReduceRotOut(splitk_scratch, sk, op, scale_f32, BiasCHost(kC), a_scale, a_sum, y,
                           static_cast<cudaStream_t>(stream));
      } else if (rows == 1ULL) {
        if (op.input_major) {
          FitqGemvA8TrellisKernel<kC, true, true>
              <<<grid, threads, smem, static_cast<cudaStream_t>(stream)>>>(
                  reinterpret_cast<const std::uint32_t*>(op.streams), op.s_row, scale_f32, op.unit,
                  op.n, op.k, op.rot_out, reinterpret_cast<const std::uint32_t*>(op.out_signs),
                  op.a8_block_size, a_s8, a_scale, a_sum, rows, y, y_stride);
        } else {
          FitqGemvA8TrellisKernel<kC, false, true>
              <<<grid, threads, smem, static_cast<cudaStream_t>(stream)>>>(
                  reinterpret_cast<const std::uint32_t*>(op.streams), op.s_row, scale_f32, op.unit,
                  op.n, op.k, op.rot_out, reinterpret_cast<const std::uint32_t*>(op.out_signs),
                  op.a8_block_size, a_s8, a_scale, a_sum, rows, y, y_stride);
        }
      } else {
        if (op.input_major) {
          FitqGemvA8TrellisKernel<kC, true, false>
              <<<grid, threads, smem, static_cast<cudaStream_t>(stream)>>>(
                  reinterpret_cast<const std::uint32_t*>(op.streams), op.s_row, scale_f32, op.unit,
                  op.n, op.k, op.rot_out, reinterpret_cast<const std::uint32_t*>(op.out_signs),
                  op.a8_block_size, a_s8, a_scale, a_sum, rows, y, y_stride);
        } else {
          FitqGemvA8TrellisKernel<kC, false, false>
              <<<grid, threads, smem, static_cast<cudaStream_t>(stream)>>>(
                  reinterpret_cast<const std::uint32_t*>(op.streams), op.s_row, scale_f32, op.unit,
                  op.n, op.k, op.rot_out, reinterpret_cast<const std::uint32_t*>(op.out_signs),
                  op.a8_block_size, a_s8, a_scale, a_sum, rows, y, y_stride);
        }
      }
    });
  } else {
    return std::unexpected("FITQ GEMV A8 unsupported code");
  }
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return std::unexpected(cudaGetErrorString(err));
  return {};
}

Status RunFitqGemvA16(const FitqLinearOperands& op, const float* x_rot, std::uint64_t rows,
                      float* y, std::uint64_t y_stride, std::uint32_t /*device_features*/,
                      Stream stream) {
  if (rows == 0 || op.n == 0 || op.k == 0) return {};
  if (!op.streams || !op.s_row || !x_rot || !y || y_stride < op.n) {
    return std::unexpected("FITQ GEMV A16 invalid arguments");
  }
  if (!fitq_dev::IsValidFitqRotOut(op.rot_out) || (op.rot_out > 1U && op.n % op.rot_out != 0U)) {
    return std::unexpected("FITQ rot_out must be 1 or a power of two in [2, 128] dividing N");
  }
  const bool is_plain8 = op.code == format::FitqCode::kPlain8;
  const std::uint64_t blk_align = is_plain8 ? 4ULL : 16ULL;
  if (is_plain8 && (op.k % 4U != 0U)) {
    return std::unexpected("FITQ plain8 K must be a multiple of 4");
  }
  if (op.a8_block_size > 0U &&
      (op.a8_block_size % blk_align != 0U || op.k % op.a8_block_size != 0U)) {
    return std::unexpected("FITQ a8_block_size must be aligned and divide K");
  }
  const std::uint32_t bn = ChooseBn(op.rot_out);
  const std::uint32_t threads = bn * 2U;
  const std::size_t smem =
      op.rot_out > 1U ? static_cast<std::size_t>(kMaxMTile) * bn * sizeof(float) : 0;
  dim3 grid(static_cast<unsigned>((op.n + bn - 1U) / bn),
            static_cast<unsigned>((rows + kMaxMTile - 1U) / kMaxMTile));
  const bool scale_f32 = op.scale_dtype == format::AffineScale::kF32;

  if (op.code == format::FitqCode::kPlain8) {
    FitqGemvA16Plain8Kernel<<<grid, 256U, smem, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const std::uint8_t*>(op.streams), op.s_row, scale_f32, op.unit, op.n, op.k,
        bn, op.rot_out, reinterpret_cast<const std::uint32_t*>(op.out_signs), x_rot, rows, y,
        y_stride);
  } else if (format::IsFitqTrellisCode(op.code)) {
    if (op.n % 16U != 0U || op.k % 16U != 0U) {
      return std::unexpected("FITQ trellis matrix dimensions must be multiples of 16");
    }
    const auto code_id = static_cast<std::uint8_t>(op.code);
    fitq_dev::DispatchFitqTrellisCodeHost(code_id, [&](auto code_tag) {
      constexpr std::uint8_t kC = decltype(code_tag)::value;
      if (op.input_major) {
        FitqGemvA16TrellisKernel<kC, true>
            <<<grid, threads, smem, static_cast<cudaStream_t>(stream)>>>(
                reinterpret_cast<const std::uint32_t*>(op.streams), op.s_row, scale_f32, op.unit,
                op.n, op.k, op.rot_out, reinterpret_cast<const std::uint32_t*>(op.out_signs), x_rot,
                rows, y, y_stride);
      } else {
        FitqGemvA16TrellisKernel<kC, false>
            <<<grid, threads, smem, static_cast<cudaStream_t>(stream)>>>(
                reinterpret_cast<const std::uint32_t*>(op.streams), op.s_row, scale_f32, op.unit,
                op.n, op.k, op.rot_out, reinterpret_cast<const std::uint32_t*>(op.out_signs), x_rot,
                rows, y, y_stride);
      }
    });
  } else {
    return std::unexpected("FITQ GEMV A16 unsupported code");
  }
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return std::unexpected(cudaGetErrorString(err));
  return {};
}

}  // namespace llmp::kernels::decode
