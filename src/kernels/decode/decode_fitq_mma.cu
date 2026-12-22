// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Prefill batched FITQ 1.0 & 2.0 GEMM kernels (M > 16), capability-gated on:
//   - execution::Feature::kInt8Mma -> mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (A8)
//   - execution::Feature::kBf16Mma -> mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (A16)
// Uses exact (q - floor(centre)) + (-frac(centre) * sum_x) centre split on BF16
// MMA so no fractional centre rounding occurs. Fused BN<=128 R_out^{-1} SMEM
// epilogue eliminates intermediate global write/read.

#include <cuda_bf16.h>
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

constexpr std::uint64_t Align16(std::uint64_t v) { return (v + 15ULL) & ~15ULL; }

__device__ __forceinline__ void MmaM16N8K32S8(std::int32_t d[4], const std::uint32_t a[4],
                                              const std::uint32_t b[2], const std::int32_t c[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c[0]), "r"(c[1]),
        "r"(c[2]), "r"(c[3]));
#else
  (void)d;
  (void)a;
  (void)b;
  (void)c;
  __trap();
#endif
}

__device__ __forceinline__ void MmaM16N8K16Bf16(float d[4], const std::uint32_t a[4],
                                                const std::uint32_t b[2], const float c[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]),
        "f"(c[2]), "f"(c[3]));
#else
  (void)d;
  (void)a;
  (void)b;
  (void)c;
  __trap();
#endif
}

// A8 INT8 MMA tile kernel: BM=16, BN=128 (or 64), BK=32 per step (16x16 x 2 k-tiles).
// 8 warps for BN=128 (4 for BN=64); each warp owns 2 m16n8 tiles = 16 output columns.
// Computes y[m_base..m_base+16, n_base..n_base+BN] with fused R_out^{-1} SMEM epilogue.
template <std::uint8_t kCodeId, bool kInputMajor, bool kPlain8>
__global__ void FitqMmaA8Kernel(const void* __restrict__ weight_ptr, const void* __restrict__ s_row,
                                bool scale_is_f32, float unit, std::uint64_t n, std::uint64_t k,
                                std::uint32_t rot_out, const std::uint32_t* __restrict__ out_signs,
                                std::uint32_t a8_block_size, const std::int8_t* __restrict__ a_s8,
                                const float* __restrict__ a_scale,
                                const std::int32_t* __restrict__ a_sum, std::uint64_t rows,
                                float* __restrict__ y, std::uint64_t y_stride) {
  constexpr fitq_dev::CodeMeta m_info = fitq_dev::kCodes[kCodeId];
  constexpr float bias_c = kPlain8 ? 0.0F : fitq_dev::BiasC<kCodeId>();

  // SMEM: A[16][32] int8 (512B), B[128][32] int8 (4KB), epilogue[16][128] float (8KB)
  __shared__ __align__(16) std::int8_t s_a[16][32];
  __shared__ __align__(16) std::int8_t s_b[128][32];
  extern __shared__ float s_epi[];  // [16][bn]

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t bn = (blockDim.x >> 5U) << 4U;  // 16 * nwarps (128 or 64)
  const std::uint64_t n_base = static_cast<std::uint64_t>(blockIdx.x) * bn;
  const std::uint64_t m_base = static_cast<std::uint64_t>(blockIdx.y) * 16ULL;
  if (n_base >= n || m_base >= rows) return;

  const std::uint64_t nt = n >> 4U;
  const std::uint64_t kt = k >> 4U;
  const std::uint64_t n_blocks = a8_block_size > 0U ? (k / a8_block_size) : 1ULL;
  const std::uint64_t blk_k = a8_block_size > 0U ? a8_block_size : k;

  // Fragment layout for m16n8k32:
  //   d[0]=(g, 2t), d[1]=(g, 2t+1), d[2]=(g+8, 2t), d[3]=(g+8, 2t+1)
  const std::uint32_t gid = lane >> 2U;
  const std::uint32_t tid_in_g = lane & 3U;

  float y_acc[2][4] = {};  // 2 n8-subtiles per warp (16 output cols)

  for (std::uint64_t b = 0; b < n_blocks; ++b) {
    const std::uint64_t k_blk_start = b * blk_k;
    std::int32_t acc[2][4] = {};

    for (std::uint64_t k_off = 0; k_off < blk_k; k_off += 32ULL) {
      const std::uint64_t gk = k_blk_start + k_off;
      const std::uint32_t k_valid = static_cast<std::uint32_t>(min(std::uint64_t{32}, k - gk));

      // Load A[16][32] int8 cooperatively.
      for (std::uint32_t idx = threadIdx.x; idx < 16U * 8U; idx += blockDim.x) {
        const std::uint32_t r = idx >> 3U;
        const std::uint32_t c4 = (idx & 7U) << 2U;
        std::uint32_t val = 0;
        if (m_base + r < rows && c4 + 4U <= k_valid) {
          val = *reinterpret_cast<const std::uint32_t*>(a_s8 + (m_base + r) * k + gk + c4);
        } else if (m_base + r < rows) {
          std::uint8_t bytes[4] = {};
          for (std::uint32_t j = 0; j < 4U && c4 + j < k_valid; ++j) {
            bytes[j] = static_cast<std::uint8_t>(a_s8[(m_base + r) * k + gk + c4 + j]);
          }
          val = bytes[0] | (bytes[1] << 8U) | (bytes[2] << 16U) | (bytes[3] << 24U);
        }
        *reinterpret_cast<std::uint32_t*>(&s_a[r][c4]) = val;
      }

      // Decode B[bn][32] int8 cooperatively (16 rows per warp, 2 k-tiles of 16).
      if constexpr (kPlain8) {
        const auto* u8 = reinterpret_cast<const std::uint8_t*>(weight_ptr);
        for (std::uint32_t idx = threadIdx.x; idx < bn * 8U; idx += blockDim.x) {
          const std::uint32_t ln = idx >> 3U;
          const std::uint32_t c4 = (idx & 7U) << 2U;
          std::uint32_t val = 0;
          if (n_base + ln < n && c4 + 4U <= k_valid) {
            val = static_cast<std::uint32_t>(fitq_dev::U8x4ToS8x4(
                *reinterpret_cast<const std::uint32_t*>(u8 + (n_base + ln) * k + gk + c4)));
          }
          *reinterpret_cast<std::uint32_t*>(&s_b[ln][c4]) = val;
        }
      } else {
        const auto* streams = reinterpret_cast<const std::uint32_t*>(weight_ptr);
        const std::uint64_t n_tile = (n_base >> 4U) + warp;
        const std::uint64_t kt0 = gk >> 4U;
        for (std::uint32_t half = 0; half < 2U; ++half) {
          const std::uint64_t kt_i = kt0 + half;
          if (n_base + (warp << 4U) < n && kt_i < kt) {
            const std::uint64_t tile_idx =
                kInputMajor ? (kt_i * nt + n_tile) : (n_tile * kt + kt_i);
            const std::uint32_t* tw = streams + tile_idx * m_info.words_per_tile;
#pragma unroll
            for (std::uint32_t s = 0; s < 2U; ++s) {
              const std::uint32_t step = lane + (s << 5U);  // 0..63
              const std::uint32_t r_in_tile = step >> 2U;
              const std::uint32_t c_in_tile = ((step & 3U) << 2U) + (half << 4U);
              const std::int32_t w =
                  fitq_dev::U8x4ToS8x4(fitq_dev::DecodeTileStepU8x4<kCodeId>(tw, step));
              *reinterpret_cast<std::int32_t*>(&s_b[(warp << 4U) + r_in_tile][c_in_tile]) = w;
            }
          } else {
#pragma unroll
            for (std::uint32_t s = 0; s < 2U; ++s) {
              const std::uint32_t step = lane + (s << 5U);
              const std::uint32_t r_in_tile = step >> 2U;
              const std::uint32_t c_in_tile = ((step & 3U) << 2U) + (half << 4U);
              *reinterpret_cast<std::int32_t*>(&s_b[(warp << 4U) + r_in_tile][c_in_tile]) = 0;
            }
          }
        }
      }
      __syncthreads();

      // Load A fragment (shared by both n8-subtiles).
      std::uint32_t a_frag[4];
      a_frag[0] = *reinterpret_cast<const std::uint32_t*>(&s_a[gid][tid_in_g * 4U]);
      a_frag[1] = *reinterpret_cast<const std::uint32_t*>(&s_a[gid + 8U][tid_in_g * 4U]);
      a_frag[2] = *reinterpret_cast<const std::uint32_t*>(&s_a[gid][tid_in_g * 4U + 16U]);
      a_frag[3] = *reinterpret_cast<const std::uint32_t*>(&s_a[gid + 8U][tid_in_g * 4U + 16U]);

#pragma unroll
      for (std::uint32_t nt8 = 0; nt8 < 2U; ++nt8) {
        const std::uint32_t b_row = (warp << 4U) + (nt8 << 3U) + gid;
        std::uint32_t b_frag[2];
        b_frag[0] = *reinterpret_cast<const std::uint32_t*>(&s_b[b_row][tid_in_g * 4U]);
        b_frag[1] = *reinterpret_cast<const std::uint32_t*>(&s_b[b_row][tid_in_g * 4U + 16U]);
        MmaM16N8K32S8(acc[nt8], a_frag, b_frag, acc[nt8]);
      }
      __syncthreads();
    }

    // Flush block `b` accumulator in FP32 to avoid INT32 overflow and apply per-block scale.
    const std::uint64_t r0 = m_base + gid;
    const std::uint64_t r1 = m_base + gid + 8ULL;
    const float sx0 = r0 < rows ? a_scale[r0 * n_blocks + b] : 0.0F;
    const float sx1 = r1 < rows ? a_scale[r1 * n_blocks + b] : 0.0F;
    const float sa0 = r0 < rows ? static_cast<float>(a_sum[r0 * n_blocks + b]) : 0.0F;
    const float sa1 = r1 < rows ? static_cast<float>(a_sum[r1 * n_blocks + b]) : 0.0F;

#pragma unroll
    for (std::uint32_t nt8 = 0; nt8 < 2U; ++nt8) {
      y_acc[nt8][0] += sx0 * (static_cast<float>(acc[nt8][0]) + bias_c * sa0);
      y_acc[nt8][1] += sx0 * (static_cast<float>(acc[nt8][1]) + bias_c * sa0);
      y_acc[nt8][2] += sx1 * (static_cast<float>(acc[nt8][2]) + bias_c * sa1);
      y_acc[nt8][3] += sx1 * (static_cast<float>(acc[nt8][3]) + bias_c * sa1);
    }
  }

  // Apply unit * s_row and write to SMEM (if rot_out > 1) or directly to global y.
#pragma unroll
  for (std::uint32_t nt8 = 0; nt8 < 2U; ++nt8) {
    const std::uint32_t ln0 = (warp << 4U) + (nt8 << 3U) + (tid_in_g << 1U);
    const std::uint32_t ln1 = ln0 + 1U;
    const float ws0 =
        n_base + ln0 < n ? unit * fitq_dev::LoadRowScale(
                                      s_row, static_cast<std::uint32_t>(n_base + ln0), scale_is_f32)
                         : 0.0F;
    const float ws1 =
        n_base + ln1 < n ? unit * fitq_dev::LoadRowScale(
                                      s_row, static_cast<std::uint32_t>(n_base + ln1), scale_is_f32)
                         : 0.0F;
    const std::uint32_t mr0 = gid;
    const std::uint32_t mr1 = gid + 8U;
    if (rot_out <= 1U) {
      if (m_base + mr0 < rows && n_base + ln0 < n)
        y[(m_base + mr0) * y_stride + n_base + ln0] = y_acc[nt8][0] * ws0;
      if (m_base + mr0 < rows && n_base + ln1 < n)
        y[(m_base + mr0) * y_stride + n_base + ln1] = y_acc[nt8][1] * ws1;
      if (m_base + mr1 < rows && n_base + ln0 < n)
        y[(m_base + mr1) * y_stride + n_base + ln0] = y_acc[nt8][2] * ws0;
      if (m_base + mr1 < rows && n_base + ln1 < n)
        y[(m_base + mr1) * y_stride + n_base + ln1] = y_acc[nt8][3] * ws1;
    } else {
      s_epi[mr0 * bn + ln0] = y_acc[nt8][0] * ws0;
      s_epi[mr0 * bn + ln1] = y_acc[nt8][1] * ws1;
      s_epi[mr1 * bn + ln0] = y_acc[nt8][2] * ws0;
      s_epi[mr1 * bn + ln1] = y_acc[nt8][3] * ws1;
    }
  }
  if (rot_out <= 1U) return;

  __syncthreads();
  const std::uint32_t m_count = static_cast<std::uint32_t>(min(std::uint64_t{16}, rows - m_base));
  for (std::uint32_t mr = 0; mr < m_count; ++mr) {
    fitq_dev::ApplyRotOutEpilogueRow(s_epi + mr * bn, bn, n_base, n, rot_out, out_signs,
                                     y + (m_base + mr) * y_stride);
    if (mr + 1U < m_count) __syncthreads();
  }
}

// A16 BF16 MMA tile kernel using exact centre split:
//   q - centre = (q - floor_centre) - frac_centre
//   y[m, n] = (sum_k (q - floor_centre) * x_bf16[m, k] - frac_centre * sum_x[m]) * unit * s_row[n]
template <std::uint8_t kCodeId, bool kInputMajor, bool kPlain8>
__global__ void FitqMmaA16Kernel(const void* __restrict__ weight_ptr,
                                 const void* __restrict__ s_row, bool scale_is_f32, float unit,
                                 std::uint64_t n, std::uint64_t k, std::uint32_t rot_out,
                                 const std::uint32_t* __restrict__ out_signs,
                                 const float* __restrict__ x_rot, std::uint64_t rows,
                                 float* __restrict__ y, std::uint64_t y_stride) {
  constexpr fitq_dev::CodeMeta m_info = fitq_dev::kCodes[kCodeId];
  constexpr float floor_centre = static_cast<float>(m_info.centre_256 >> 8U);
  constexpr float frac_centre = static_cast<float>(m_info.centre_256 & 0xFFU) * (1.0F / 256.0F);

  __shared__ __align__(16) __nv_bfloat16 s_a[16][16];
  __shared__ __align__(16) __nv_bfloat16 s_b[128][16];
  extern __shared__ float s_epi[];  // [16][bn]

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t bn = (blockDim.x >> 5U) << 4U;
  const std::uint64_t n_base = static_cast<std::uint64_t>(blockIdx.x) * bn;
  const std::uint64_t m_base = static_cast<std::uint64_t>(blockIdx.y) * 16ULL;
  if (n_base >= n || m_base >= rows) return;

  const std::uint64_t nt = n >> 4U;
  const std::uint64_t kt = k >> 4U;
  const std::uint32_t gid = lane >> 2U;
  const std::uint32_t tid_in_g = lane & 3U;

  float acc[2][4] = {};
  float sum_x0 = 0.0F;
  float sum_x1 = 0.0F;

  for (std::uint64_t k_off = 0; k_off < k; k_off += 16ULL) {
    // Load A[16][16] BF16 (sum_x is accumulated from s_a right after __syncthreads()).
    for (std::uint32_t idx = threadIdx.x; idx < 256U; idx += blockDim.x) {
      const std::uint32_t r = idx >> 4U;
      const std::uint32_t c = idx & 15U;
      float xv = 0.0F;
      if (m_base + r < rows && k_off + c < k) {
        xv = x_rot[(m_base + r) * k + k_off + c];
      }
      s_a[r][c] = __float2bfloat16(xv);
    }

    // Decode B[bn][16] as exact BF16 integers (q - floor_centre).
    if constexpr (kPlain8) {
      const auto* u8 = reinterpret_cast<const std::uint8_t*>(weight_ptr);
      for (std::uint32_t idx = threadIdx.x; idx < bn * 16U; idx += blockDim.x) {
        const std::uint32_t ln = idx >> 4U;
        const std::uint32_t c = idx & 15U;
        float wv = 0.0F;
        if (n_base + ln < n && k_off + c < k) {
          wv = static_cast<float>(u8[(n_base + ln) * k + k_off + c]) - 128.0F;
        }
        s_b[ln][c] = __float2bfloat16(wv);
      }
    } else {
      const auto* streams = reinterpret_cast<const std::uint32_t*>(weight_ptr);
      const std::uint64_t n_tile = (n_base >> 4U) + warp;
      const std::uint64_t kt_i = k_off >> 4U;
      if (n_base + (warp << 4U) < n && kt_i < kt) {
        const std::uint64_t tile_idx = kInputMajor ? (kt_i * nt + n_tile) : (n_tile * kt + kt_i);
        const std::uint32_t* tw = streams + tile_idx * m_info.words_per_tile;
#pragma unroll
        for (std::uint32_t s = 0; s < 2U; ++s) {
          const std::uint32_t step = lane + (s << 5U);
          const std::uint32_t r_in_tile = step >> 2U;
          const std::uint32_t c_in_tile = (step & 3U) << 2U;
          const std::uint32_t u = fitq_dev::DecodeTileStepU8x4<kCodeId>(tw, step);
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            const float qf = static_cast<float>((u >> (8 * v)) & 0xFFU) - floor_centre;
            s_b[(warp << 4U) + r_in_tile][c_in_tile + v] = __float2bfloat16(qf);
          }
        }
      } else {
#pragma unroll
        for (std::uint32_t s = 0; s < 2U; ++s) {
          const std::uint32_t step = lane + (s << 5U);
          const std::uint32_t r_in_tile = step >> 2U;
          const std::uint32_t c_in_tile = (step & 3U) << 2U;
          for (int v = 0; v < 4; ++v) {
            s_b[(warp << 4U) + r_in_tile][c_in_tile + v] = __float2bfloat16(0.0F);
          }
        }
      }
    }
    __syncthreads();
    if (!kPlain8 && tid_in_g == 0U && warp == 0U) {
      if (m_base + gid < rows) {
        for (std::uint32_t c = 0; c < 16U && k_off + c < k; ++c) {
          sum_x0 += __bfloat162float(s_a[gid][c]);
        }
      }
      if (m_base + gid + 8U < rows) {
        for (std::uint32_t c = 0; c < 16U && k_off + c < k; ++c) {
          sum_x1 += __bfloat162float(s_a[gid + 8U][c]);
        }
      }
    }

    // Load m16n8k16 BF16 fragments (2 BF16 packed per uint32).
    const auto pack2 = [](const __nv_bfloat16* p) -> std::uint32_t {
      return *reinterpret_cast<const std::uint32_t*>(p);
    };
    std::uint32_t a_frag[4];
    a_frag[0] = pack2(&s_a[gid][tid_in_g * 2U]);
    a_frag[1] = pack2(&s_a[gid + 8U][tid_in_g * 2U]);
    a_frag[2] = pack2(&s_a[gid][tid_in_g * 2U + 8U]);
    a_frag[3] = pack2(&s_a[gid + 8U][tid_in_g * 2U + 8U]);

#pragma unroll
    for (std::uint32_t nt8 = 0; nt8 < 2U; ++nt8) {
      const std::uint32_t b_row = (warp << 4U) + (nt8 << 3U) + gid;
      std::uint32_t b_frag[2];
      b_frag[0] = pack2(&s_b[b_row][tid_in_g * 2U]);
      b_frag[1] = pack2(&s_b[b_row][tid_in_g * 2U + 8U]);
      MmaM16N8K16Bf16(acc[nt8], a_frag, b_frag, acc[nt8]);
    }
    __syncthreads();
  }

  // Broadcast sum_x across CTA when frac_centre != 0.
  __shared__ float s_sum_x[16];
  if (warp == 0U && tid_in_g == 0U) {
    s_sum_x[gid] = sum_x0;
    s_sum_x[gid + 8U] = sum_x1;
  }
  __syncthreads();
  const float sx0 = kPlain8 ? 0.0F : s_sum_x[gid];
  const float sx1 = kPlain8 ? 0.0F : s_sum_x[gid + 8U];

#pragma unroll
  for (std::uint32_t nt8 = 0; nt8 < 2U; ++nt8) {
    const std::uint32_t ln0 = (warp << 4U) + (nt8 << 3U) + (tid_in_g << 1U);
    const std::uint32_t ln1 = ln0 + 1U;
    const float ws0 =
        n_base + ln0 < n ? unit * fitq_dev::LoadRowScale(
                                      s_row, static_cast<std::uint32_t>(n_base + ln0), scale_is_f32)
                         : 0.0F;
    const float ws1 =
        n_base + ln1 < n ? unit * fitq_dev::LoadRowScale(
                                      s_row, static_cast<std::uint32_t>(n_base + ln1), scale_is_f32)
                         : 0.0F;
    const std::uint32_t mr0 = gid;
    const std::uint32_t mr1 = gid + 8U;
    const float v00 = (acc[nt8][0] - frac_centre * sx0) * ws0;
    const float v01 = (acc[nt8][1] - frac_centre * sx0) * ws1;
    const float v10 = (acc[nt8][2] - frac_centre * sx1) * ws0;
    const float v11 = (acc[nt8][3] - frac_centre * sx1) * ws1;
    if (rot_out <= 1U) {
      if (m_base + mr0 < rows && n_base + ln0 < n)
        y[(m_base + mr0) * y_stride + n_base + ln0] = v00;
      if (m_base + mr0 < rows && n_base + ln1 < n)
        y[(m_base + mr0) * y_stride + n_base + ln1] = v01;
      if (m_base + mr1 < rows && n_base + ln0 < n)
        y[(m_base + mr1) * y_stride + n_base + ln0] = v10;
      if (m_base + mr1 < rows && n_base + ln1 < n)
        y[(m_base + mr1) * y_stride + n_base + ln1] = v11;
    } else {
      s_epi[mr0 * bn + ln0] = v00;
      s_epi[mr0 * bn + ln1] = v01;
      s_epi[mr1 * bn + ln0] = v10;
      s_epi[mr1 * bn + ln1] = v11;
    }
  }
  if (rot_out <= 1U) return;

  __syncthreads();
  const std::uint32_t m_count = static_cast<std::uint32_t>(min(std::uint64_t{16}, rows - m_base));
  for (std::uint32_t mr = 0; mr < m_count; ++mr) {
    fitq_dev::ApplyRotOutEpilogueRow(s_epi + mr * bn, bn, n_base, n, rot_out, out_signs,
                                     y + (m_base + mr) * y_stride);
    if (mr + 1U < m_count) __syncthreads();
  }
}

std::uint32_t ChooseBn(std::uint16_t rot_out) { return rot_out == 64U ? 64U : 128U; }

}  // namespace

Status RunFitqMmaA8(const FitqLinearOperands& op, const std::int8_t* a_s8, const float* a_scale,
                    const std::int32_t* a_sum, std::uint64_t rows, float* y, std::uint64_t y_stride,
                    std::uint32_t device_features, Stream stream) {
  constexpr std::uint32_t kInt8MmaSm80 = execution::kInt8Mma | execution::kBf16Mma;
  if ((device_features & kInt8MmaSm80) != kInt8MmaSm80 ||
      (op.a8_block_size > 0U && (op.a8_block_size & 31U) != 0U) ||
      (op.a8_block_size == 0U && (op.k & 31U) != 0U)) {
    return RunFitqGemvA8(op, a_s8, a_scale, a_sum, rows, y, y_stride, device_features, stream);
  }
  if (rows == 0 || op.n == 0 || op.k == 0) return {};
  if (!op.streams || !op.s_row || !a_s8 || !a_scale || !a_sum || !y || y_stride < op.n) {
    return std::unexpected("FITQ MMA A8 invalid arguments");
  }
  if (!fitq_dev::IsValidFitqRotOut(op.rot_out) || (op.rot_out > 1U && op.n % op.rot_out != 0U)) {
    return std::unexpected("FITQ rot_out must be 1 or a power of two in [2, 128] dividing N");
  }
  if (op.code == format::FitqCode::kPlain8 && (op.k % 4U != 0U)) {
    return std::unexpected("FITQ plain8 K must be a multiple of 4");
  }
  if (op.a8_block_size > 0U && (op.k % op.a8_block_size != 0U)) {
    return std::unexpected("FITQ a8_block_size must divide K");
  }
  const std::uint32_t bn = ChooseBn(op.rot_out);
  const std::uint32_t nwarps = bn >> 4U;
  const std::uint32_t threads = nwarps * 32U;
  const std::size_t smem = op.rot_out > 1U ? 16ULL * bn * sizeof(float) : 0;
  dim3 grid(static_cast<unsigned>((op.n + bn - 1U) / bn),
            static_cast<unsigned>((rows + 15ULL) / 16ULL));
  const bool scale_f32 = op.scale_dtype == format::AffineScale::kF32;

  if (op.code == format::FitqCode::kPlain8) {
    FitqMmaA8Kernel<17, false, true><<<grid, threads, smem, static_cast<cudaStream_t>(stream)>>>(
        op.streams, op.s_row, scale_f32, op.unit, op.n, op.k, op.rot_out,
        reinterpret_cast<const std::uint32_t*>(op.out_signs), op.a8_block_size, a_s8, a_scale,
        a_sum, rows, y, y_stride);
  } else if (format::IsFitqTrellisCode(op.code)) {
    if (op.n % 16U != 0U || op.k % 32U != 0U) {
      return RunFitqGemvA8(op, a_s8, a_scale, a_sum, rows, y, y_stride, device_features, stream);
    }
    fitq_dev::DispatchFitqTrellisCodeHost(static_cast<std::uint8_t>(op.code), [&](auto code_tag) {
      constexpr std::uint8_t kC = decltype(code_tag)::value;
      if (op.input_major) {
        FitqMmaA8Kernel<kC, true, false>
            <<<grid, threads, smem, static_cast<cudaStream_t>(stream)>>>(
                op.streams, op.s_row, scale_f32, op.unit, op.n, op.k, op.rot_out,
                reinterpret_cast<const std::uint32_t*>(op.out_signs), op.a8_block_size, a_s8,
                a_scale, a_sum, rows, y, y_stride);
      } else {
        FitqMmaA8Kernel<kC, false, false>
            <<<grid, threads, smem, static_cast<cudaStream_t>(stream)>>>(
                op.streams, op.s_row, scale_f32, op.unit, op.n, op.k, op.rot_out,
                reinterpret_cast<const std::uint32_t*>(op.out_signs), op.a8_block_size, a_s8,
                a_scale, a_sum, rows, y, y_stride);
      }
    });
  } else {
    return std::unexpected("FITQ MMA A8 unsupported code");
  }
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return std::unexpected(cudaGetErrorString(err));
  return {};
}

Status RunFitqMmaA16(const FitqLinearOperands& op, const float* x_rot, std::uint64_t rows, float* y,
                     std::uint64_t y_stride, std::uint32_t device_features, Stream stream) {
  if ((device_features & execution::kBf16Mma) == 0U) {
    return RunFitqGemvA16(op, x_rot, rows, y, y_stride, device_features, stream);
  }
  if (rows == 0 || op.n == 0 || op.k == 0) return {};
  if (!op.streams || !op.s_row || !x_rot || !y || y_stride < op.n) {
    return std::unexpected("FITQ MMA A16 invalid arguments");
  }
  if (!fitq_dev::IsValidFitqRotOut(op.rot_out) || (op.rot_out > 1U && op.n % op.rot_out != 0U)) {
    return std::unexpected("FITQ rot_out must be 1 or a power of two in [2, 128] dividing N");
  }
  if (op.code == format::FitqCode::kPlain8 && (op.k % 4U != 0U)) {
    return std::unexpected("FITQ plain8 K must be a multiple of 4");
  }
  if (op.a8_block_size > 0U && (op.k % op.a8_block_size != 0U)) {
    return std::unexpected("FITQ a8_block_size must divide K");
  }
  const std::uint32_t bn = ChooseBn(op.rot_out);
  const std::uint32_t nwarps = bn >> 4U;
  const std::uint32_t threads = nwarps * 32U;
  const std::size_t smem = op.rot_out > 1U ? 16ULL * bn * sizeof(float) : 0;
  dim3 grid(static_cast<unsigned>((op.n + bn - 1U) / bn),
            static_cast<unsigned>((rows + 15ULL) / 16ULL));
  const bool scale_f32 = op.scale_dtype == format::AffineScale::kF32;

  if (op.code == format::FitqCode::kPlain8) {
    FitqMmaA16Kernel<17, false, true><<<grid, threads, smem, static_cast<cudaStream_t>(stream)>>>(
        op.streams, op.s_row, scale_f32, op.unit, op.n, op.k, op.rot_out,
        reinterpret_cast<const std::uint32_t*>(op.out_signs), x_rot, rows, y, y_stride);
  } else if (format::IsFitqTrellisCode(op.code)) {
    if (op.n % 16U != 0U || op.k % 16U != 0U) {
      return std::unexpected("FITQ trellis matrix dimensions must be multiples of 16");
    }
    fitq_dev::DispatchFitqTrellisCodeHost(static_cast<std::uint8_t>(op.code), [&](auto code_tag) {
      constexpr std::uint8_t kC = decltype(code_tag)::value;
      if (op.input_major) {
        FitqMmaA16Kernel<kC, true, false>
            <<<grid, threads, smem, static_cast<cudaStream_t>(stream)>>>(
                op.streams, op.s_row, scale_f32, op.unit, op.n, op.k, op.rot_out,
                reinterpret_cast<const std::uint32_t*>(op.out_signs), x_rot, rows, y, y_stride);
      } else {
        FitqMmaA16Kernel<kC, false, false>
            <<<grid, threads, smem, static_cast<cudaStream_t>(stream)>>>(
                op.streams, op.s_row, scale_f32, op.unit, op.n, op.k, op.rot_out,
                reinterpret_cast<const std::uint32_t*>(op.out_signs), x_rot, rows, y, y_stride);
      }
    });
  } else {
    return std::unexpected("FITQ MMA A16 unsupported code");
  }
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return std::unexpected(cudaGetErrorString(err));
  return {};
}

Status RunFitqLinear(const FitqLinearOperands& op, const float* x, std::uint64_t rows,
                     std::uint64_t x_stride, float* y, std::uint64_t y_stride, void* scratch,
                     std::uint64_t scratch_bytes, std::uint32_t device_features, Stream stream,
                     bool force_gemv) {
  if (rows == 0 || op.n == 0 || op.k == 0) return {};
  if (op.a16_only || op.rot_in <= 1U) {
    return RunFitqLinearA16(op, x, rows, x_stride, y, y_stride, scratch, scratch_bytes,
                            device_features, stream, force_gemv);
  }
  const std::uint64_t need = FitqLinearScratchBytes(rows, op.k, op.a8_block_size, false);
  if (!scratch || scratch_bytes < need) {
    return std::unexpected("FITQ linear A8 scratch buffer too small");
  }
  auto* base = reinterpret_cast<std::byte*>(scratch);
  const std::uint64_t n_blocks = op.a8_block_size > 0U ? (op.k / op.a8_block_size) : 1ULL;
  const std::uint64_t s8_bytes = Align16(rows * op.k);
  const std::uint64_t scale_bytes = Align16(rows * n_blocks * sizeof(float));
  const std::uint64_t sum_bytes = Align16(rows * n_blocks * sizeof(std::int32_t));
  auto* a_s8 = reinterpret_cast<std::int8_t*>(base);
  auto* a_scale = reinterpret_cast<float*>(base + s8_bytes);
  auto* a_sum = reinterpret_cast<std::int32_t*>(base + s8_bytes + scale_bytes);
  auto* x_rot = op.a8_block_size == 0U
                    ? reinterpret_cast<float*>(base + s8_bytes + scale_bytes + sum_bytes)
                    : nullptr;
  auto st =
      RunFitqRotateAndQuantizeA8(x, rows, op.k, x_stride, op.rot_in, op.in_signs, op.a8_block_size,
                                 a_s8, a_scale, a_sum, x_rot, device_features, stream);
  if (!st) return st;
  if (force_gemv || rows <= 16ULL) {
    return RunFitqGemvA8(op, a_s8, a_scale, a_sum, rows, y, y_stride, device_features, stream);
  }
  return RunFitqMmaA8(op, a_s8, a_scale, a_sum, rows, y, y_stride, device_features, stream);
}

Status RunFitqLinearA16(const FitqLinearOperands& op, const float* x, std::uint64_t rows,
                        std::uint64_t x_stride, float* y, std::uint64_t y_stride, void* scratch,
                        std::uint64_t scratch_bytes, std::uint32_t device_features, Stream stream,
                        bool force_gemv) {
  if (rows == 0 || op.n == 0 || op.k == 0) return {};
  const std::uint64_t need = FitqLinearScratchBytes(rows, op.k, op.a8_block_size, true);
  if (!scratch || scratch_bytes < need) {
    return std::unexpected("FITQ linear A16 scratch buffer too small");
  }
  auto* x_rot = reinterpret_cast<float*>(scratch);
  auto st = RunFitqRotateF32(x, rows, op.k, x_stride, op.rot_in, op.in_signs, x_rot,
                             device_features, stream);
  if (!st) return st;
  if (force_gemv || rows <= 16ULL) {
    return RunFitqGemvA16(op, x_rot, rows, y, y_stride, device_features, stream);
  }
  return RunFitqMmaA16(op, x_rot, rows, y, y_stride, device_features, stream);
}

}  // namespace llmp::kernels::decode
