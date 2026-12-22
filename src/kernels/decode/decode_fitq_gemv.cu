// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Coalesced branchless LUT-free FITQ 1.0 & 2.0 GEMV kernels (M = 1..16) for A8
// (__dp4a) and A16 (FP32 dot), including plain8 and fused BN<=128 R_out^{-1}
// SMEM epilogue (zero intermediate global round-trip).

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

// One CTA computes `bn` output rows (16 * nwarps) and up to `kMaxMTile` input rows.
// One warp owns one 16-row tile (lane >> 1 = row in tile, lane & 1 = half of K-tile).
template <std::uint8_t kCodeId, bool kInputMajor>
__global__ void FitqGemvA8TrellisKernel(
    const std::uint32_t* __restrict__ streams, const void* __restrict__ s_row, bool scale_is_f32,
    float unit, std::uint64_t n, std::uint64_t k, std::uint32_t rot_out,
    const std::uint32_t* __restrict__ out_signs, std::uint32_t a8_block_size,
    const std::int8_t* __restrict__ a_s8, const float* __restrict__ a_scale,
    const std::int32_t* __restrict__ a_sum, std::uint64_t rows, float* __restrict__ y,
    std::uint64_t y_stride) {
  extern __shared__ float smem[];  // [m_count][bn] when rot_out > 1
  constexpr fitq_dev::CodeMeta m_info = fitq_dev::kCodes[kCodeId];
  constexpr float bias_c = fitq_dev::BiasC<kCodeId>();

  const std::uint32_t bn = blockDim.x >> 1U;  // 16 * nwarps (128 or 64)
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
  const bool row_valid = n_idx < n;

  const std::uint64_t nt = n >> 4U;
  const std::uint64_t kt = k >> 4U;
  const std::uint64_t n_blocks = a8_block_size > 0U ? (k / a8_block_size) : 1ULL;
  const std::uint64_t kt_per_blk = a8_block_size > 0U ? (a8_block_size >> 4U) : kt;

  float y_acc[kMaxMTile];
  std::int32_t acc_i32[kMaxMTile];
#pragma unroll
  for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
    y_acc[mi] = 0.0F;
    acc_i32[mi] = 0;
  }

  if (row_valid) {
    const std::uint32_t t0 = (r_in_tile << 2U) | (c_half << 1U);
    const std::uint32_t t1 = t0 | 1U;
    std::uint64_t blk = 0;
    std::uint64_t kt_in_blk = 0;
    for (std::uint64_t kt_i = 0; kt_i < kt; ++kt_i) {
      const std::uint64_t tile_idx = kInputMajor ? (kt_i * nt + n_tile) : (n_tile * kt + kt_i);
      const std::uint32_t* tw = streams + tile_idx * m_info.words_per_tile;
      const std::int32_t w0 = fitq_dev::U8x4ToS8x4(fitq_dev::DecodeTileStepU8x4<kCodeId>(tw, t0));
      const std::int32_t w1 = fitq_dev::U8x4ToS8x4(fitq_dev::DecodeTileStepU8x4<kCodeId>(tw, t1));
      const std::uint64_t k_off = (kt_i << 4U) + (c_half << 3U);

#pragma unroll
      for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
        if (mi < m_count) {
          const std::int8_t* xrow = a_s8 + (m_base + mi) * k + k_off;
          acc_i32[mi] = __dp4a(w0, LoadInt32Aligned(xrow), acc_i32[mi]);
          acc_i32[mi] = __dp4a(w1, LoadInt32Aligned(xrow + 4), acc_i32[mi]);
        }
      }

      ++kt_in_blk;
      if (kt_in_blk == kt_per_blk) {
#pragma unroll
        for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
          if (mi < m_count) {
            const std::int32_t total = acc_i32[mi] + __shfl_xor_sync(0xFFFFFFFFU, acc_i32[mi], 1);
            if (c_half == 0U) {
              const float sx = a_scale[(m_base + mi) * n_blocks + blk];
              const std::int32_t sa = a_sum[(m_base + mi) * n_blocks + blk];
              y_acc[mi] += sx * (static_cast<float>(total) + bias_c * static_cast<float>(sa));
            }
            acc_i32[mi] = 0;
          }
        }
        kt_in_blk = 0;
        ++blk;
      }
    }
  } else {
    // Keep shuffle participants synchronized if partial tail warp exists.
    for (std::uint64_t kt_i = 0; kt_i < kt; ++kt_i) {
      if ((kt_i + 1ULL) % kt_per_blk == 0ULL) {
#pragma unroll
        for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
          if (mi < m_count) (void)__shfl_xor_sync(0xFFFFFFFFU, 0, 1);
        }
      }
    }
  }

  const float w_scale =
      row_valid
          ? (unit * fitq_dev::LoadRowScale(s_row, static_cast<std::uint32_t>(n_idx), scale_is_f32))
          : 0.0F;
  const std::uint32_t local_n = (warp << 4U) + r_in_tile;

  if (rot_out <= 1U) {
    if (row_valid && c_half == 0U) {
#pragma unroll
      for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
        if (mi < m_count) y[(m_base + mi) * y_stride + n_idx] = y_acc[mi] * w_scale;
      }
    }
    return;
  }

  if (c_half == 0U) {
#pragma unroll
    for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
      if (mi < m_count) smem[mi * bn + local_n] = y_acc[mi] * w_scale;
    }
  }
  __syncthreads();

  for (std::uint32_t mi = 0; mi < m_count; ++mi) {
    fitq_dev::ApplyRotOutEpilogueRow(smem + mi * bn, bn, n_base, n, rot_out, out_signs,
                                     y + (m_base + mi) * y_stride);
    if (mi + 1U < m_count) __syncthreads();
  }
}

__global__ void FitqGemvA8Plain8Kernel(
    const std::uint8_t* __restrict__ u8, const void* __restrict__ s_row, bool scale_is_f32,
    float unit, std::uint64_t n, std::uint64_t k, std::uint32_t rot_out,
    const std::uint32_t* __restrict__ out_signs, std::uint32_t a8_block_size,
    const std::int8_t* __restrict__ a_s8, const float* __restrict__ a_scale,
    const std::int32_t* __restrict__ a_sum, std::uint64_t rows, float* __restrict__ y,
    std::uint64_t y_stride) {
  extern __shared__ float smem[];
  const std::uint32_t bn = blockDim.x >> 1U;
  const std::uint64_t n_base = static_cast<std::uint64_t>(blockIdx.x) * bn;
  const std::uint64_t m_base = static_cast<std::uint64_t>(blockIdx.y) * kMaxMTile;
  if (n_base >= n || m_base >= rows) return;
  const std::uint32_t m_count =
      static_cast<std::uint32_t>(min(static_cast<std::uint64_t>(kMaxMTile), rows - m_base));

  const std::uint32_t local_n = threadIdx.x >> 1U;
  const std::uint32_t half = threadIdx.x & 1U;
  const std::uint64_t n_idx = n_base + local_n;
  const bool row_valid = n_idx < n;

  const std::uint64_t n_blocks = a8_block_size > 0U ? (k / a8_block_size) : 1ULL;
  const std::uint64_t blk_k = a8_block_size > 0U ? a8_block_size : k;

  float y_acc[kMaxMTile];
#pragma unroll
  for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) y_acc[mi] = 0.0F;

  for (std::uint64_t b = 0; b < n_blocks; ++b) {
    const std::uint64_t k0 = b * blk_k;
    std::int32_t acc[kMaxMTile];
#pragma unroll
    for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) acc[mi] = 0;
    if (row_valid) {
      const std::uint8_t* wrow = u8 + n_idx * k + k0;
      for (std::uint64_t j = half * 4ULL; j < blk_k; j += 8ULL) {
        const std::uint32_t w_u8 = *reinterpret_cast<const std::uint32_t*>(wrow + j);
        const std::int32_t w_s8 = fitq_dev::U8x4ToS8x4(w_u8);
#pragma unroll
        for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
          if (mi < m_count) {
            acc[mi] = __dp4a(w_s8, LoadInt32Aligned(a_s8 + (m_base + mi) * k + k0 + j), acc[mi]);
          }
        }
      }
    }
#pragma unroll
    for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
      if (mi < m_count) {
        const std::int32_t total = acc[mi] + __shfl_xor_sync(0xFFFFFFFFU, acc[mi], 1);
        if (half == 0U && row_valid) {
          // plain8 has centre = 128.0, so bias_c == 0.
          y_acc[mi] += a_scale[(m_base + mi) * n_blocks + b] * static_cast<float>(total);
        }
      }
    }
  }

  const float w_scale =
      row_valid
          ? (unit * fitq_dev::LoadRowScale(s_row, static_cast<std::uint32_t>(n_idx), scale_is_f32))
          : 0.0F;
  if (rot_out <= 1U) {
    if (row_valid && half == 0U) {
#pragma unroll
      for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
        if (mi < m_count) y[(m_base + mi) * y_stride + n_idx] = y_acc[mi] * w_scale;
      }
    }
    return;
  }
  if (half == 0U) {
#pragma unroll
    for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
      if (mi < m_count) smem[mi * bn + local_n] = y_acc[mi] * w_scale;
    }
  }
  __syncthreads();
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

  if (row_valid) {
    const std::uint32_t t0 = (r_in_tile << 2U) | (c_half << 1U);
    const std::uint32_t t1 = t0 | 1U;
    for (std::uint64_t kt_i = 0; kt_i < kt; ++kt_i) {
      const std::uint64_t tile_idx = kInputMajor ? (kt_i * nt + n_tile) : (n_tile * kt + kt_i);
      const std::uint32_t* tw = streams + tile_idx * m_info.words_per_tile;
      const std::uint32_t u0 = fitq_dev::DecodeTileStepU8x4<kCodeId>(tw, t0);
      const std::uint32_t u1 = fitq_dev::DecodeTileStepU8x4<kCodeId>(tw, t1);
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
  for (std::uint32_t mi = 0; mi < m_count; ++mi) {
    fitq_dev::ApplyRotOutEpilogueRow(smem + mi * bn, bn, n_base, n, rot_out, out_signs,
                                     y + (m_base + mi) * y_stride);
    if (mi + 1U < m_count) __syncthreads();
  }
}

__global__ void FitqGemvA16Plain8Kernel(const std::uint8_t* __restrict__ u8,
                                        const void* __restrict__ s_row, bool scale_is_f32,
                                        float unit, std::uint64_t n, std::uint64_t k,
                                        std::uint32_t rot_out,
                                        const std::uint32_t* __restrict__ out_signs,
                                        const float* __restrict__ x_rot, std::uint64_t rows,
                                        float* __restrict__ y, std::uint64_t y_stride) {
  extern __shared__ float smem[];
  const std::uint32_t bn = blockDim.x >> 1U;
  const std::uint64_t n_base = static_cast<std::uint64_t>(blockIdx.x) * bn;
  const std::uint64_t m_base = static_cast<std::uint64_t>(blockIdx.y) * kMaxMTile;
  if (n_base >= n || m_base >= rows) return;
  const std::uint32_t m_count =
      static_cast<std::uint32_t>(min(static_cast<std::uint64_t>(kMaxMTile), rows - m_base));

  const std::uint32_t local_n = threadIdx.x >> 1U;
  const std::uint32_t half = threadIdx.x & 1U;
  const std::uint64_t n_idx = n_base + local_n;
  const bool row_valid = n_idx < n;
  const float w_scale =
      row_valid
          ? (unit * fitq_dev::LoadRowScale(s_row, static_cast<std::uint32_t>(n_idx), scale_is_f32))
          : 0.0F;

  float acc[kMaxMTile];
#pragma unroll
  for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) acc[mi] = 0.0F;
  if (row_valid) {
    const std::uint8_t* wrow = u8 + n_idx * k;
    for (std::uint64_t j = half * 4ULL; j < k; j += 8ULL) {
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
  }
#pragma unroll
  for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
    if (mi < m_count) acc[mi] += __shfl_xor_sync(0xFFFFFFFFU, acc[mi], 1);
  }
  if (rot_out <= 1U) {
    if (row_valid && half == 0U) {
#pragma unroll
      for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
        if (mi < m_count) y[(m_base + mi) * y_stride + n_idx] = acc[mi];
      }
    }
    return;
  }
  if (half == 0U) {
#pragma unroll
    for (std::uint32_t mi = 0; mi < kMaxMTile; ++mi) {
      if (mi < m_count) smem[mi * bn + local_n] = acc[mi];
    }
  }
  __syncthreads();
  for (std::uint32_t mi = 0; mi < m_count; ++mi) {
    fitq_dev::ApplyRotOutEpilogueRow(smem + mi * bn, bn, n_base, n, rot_out, out_signs,
                                     y + (m_base + mi) * y_stride);
    if (mi + 1U < m_count) __syncthreads();
  }
}

std::uint32_t ChooseBn(std::uint16_t rot_out) {
  if (rot_out == 64U) return 64U;
  return 128U;
}

}  // namespace

Status RunFitqGemvA8(const FitqLinearOperands& op, const std::int8_t* a_s8, const float* a_scale,
                     const std::int32_t* a_sum, std::uint64_t rows, float* y,
                     std::uint64_t y_stride, std::uint32_t /*device_features*/, Stream stream) {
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
  const std::uint32_t bn = ChooseBn(op.rot_out);
  const std::uint32_t threads = bn * 2U;  // 2 lanes per output row
  const std::size_t smem =
      op.rot_out > 1U ? static_cast<std::size_t>(kMaxMTile) * bn * sizeof(float) : 0;
  dim3 grid(static_cast<unsigned>((op.n + bn - 1U) / bn),
            static_cast<unsigned>((rows + kMaxMTile - 1U) / kMaxMTile));
  const bool scale_f32 = op.scale_dtype == format::AffineScale::kF32;

  if (op.code == format::FitqCode::kPlain8) {
    FitqGemvA8Plain8Kernel<<<grid, threads, smem, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const std::uint8_t*>(op.streams), op.s_row, scale_f32, op.unit, op.n, op.k,
        op.rot_out, reinterpret_cast<const std::uint32_t*>(op.out_signs), op.a8_block_size, a_s8,
        a_scale, a_sum, rows, y, y_stride);
  } else if (format::IsFitqTrellisCode(op.code)) {
    if (op.n % 16U != 0U || op.k % 16U != 0U) {
      return std::unexpected("FITQ trellis matrix dimensions must be multiples of 16");
    }
    const auto code_id = static_cast<std::uint8_t>(op.code);
    fitq_dev::DispatchFitqTrellisCodeHost(code_id, [&](auto code_tag) {
      constexpr std::uint8_t kC = decltype(code_tag)::value;
      if (op.input_major) {
        FitqGemvA8TrellisKernel<kC, true>
            <<<grid, threads, smem, static_cast<cudaStream_t>(stream)>>>(
                reinterpret_cast<const std::uint32_t*>(op.streams), op.s_row, scale_f32, op.unit,
                op.n, op.k, op.rot_out, reinterpret_cast<const std::uint32_t*>(op.out_signs),
                op.a8_block_size, a_s8, a_scale, a_sum, rows, y, y_stride);
      } else {
        FitqGemvA8TrellisKernel<kC, false>
            <<<grid, threads, smem, static_cast<cudaStream_t>(stream)>>>(
                reinterpret_cast<const std::uint32_t*>(op.streams), op.s_row, scale_f32, op.unit,
                op.n, op.k, op.rot_out, reinterpret_cast<const std::uint32_t*>(op.out_signs),
                op.a8_block_size, a_s8, a_scale, a_sum, rows, y, y_stride);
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
    FitqGemvA16Plain8Kernel<<<grid, threads, smem, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const std::uint8_t*>(op.streams), op.s_row, scale_f32, op.unit, op.n, op.k,
        op.rot_out, reinterpret_cast<const std::uint32_t*>(op.out_signs), x_rot, rows, y, y_stride);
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