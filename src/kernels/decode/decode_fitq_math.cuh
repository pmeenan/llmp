// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Device-side branchless LUT-free SWAR decoder and Sylvester Hadamard helpers
// for FITQ 1.0 & 2.0. Mirrors format/fitq.h verbatim (verified by fitq_gpu_test).
//
// Zero lookup tables, zero shared-memory bank conflicts for trellis decode.
// Clean-room implementation from Morrowmake/fitq FORMAT.md v1.0 (Apache-2.0 /
// CC BY 4.0) and tpurtell/GPTQModel fitq.py / fitq2.py (Apache-2.0).

#ifndef LLMP_KERNELS_DECODE_DECODE_FITQ_MATH_CUH_
#define LLMP_KERNELS_DECODE_DECODE_FITQ_MATH_CUH_

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace llmp::kernels::decode::fitq_dev {

enum class Family : std::uint8_t {
  kNone = 0,
  kSyAv = 1,
  kQ2 = 2,
  kQ3 = 3,
  kQ4 = 4,
  kPlain8 = 5,
};

struct CodeMeta {
  Family family;
  std::uint8_t state_bits;        // L: 24 or 32
  std::uint8_t coarse_step_bits;  // kSc (or step_bits when fine_bits == 0)
  std::uint8_t fine_bits;         // f: 0..4
  std::uint8_t words_per_tile;    // W = 2*kSc + 8*f
  std::uint8_t sc;                // coarse multiplier
  std::uint8_t delta;             // fine multiplier
  std::uint16_t centre_256;       // exact 256 * centre
};

// Indexed by static_cast<std::uint8_t>(format::FitqCode).
__device__ __constant__ constexpr CodeMeta kCodes[18] = {
    // 0: kNone
    {Family::kNone, 0, 0, 0, 0, 0, 0, 0},
    // 1..7: FITQ 1.0 (t2, t2p5, t3, t3p5, t4, t5, t6)
    {Family::kSyAv, 32, 8, 0, 16, 1, 0, 32347},
    {Family::kSyAv, 32, 10, 0, 20, 1, 0, 32347},
    {Family::kSyAv, 32, 12, 0, 24, 1, 0, 32347},
    {Family::kQ2, 24, 6, 2, 28, 1, 4, 5376},
    {Family::kQ3, 32, 8, 2, 32, 1, 4, 7296},
    {Family::kQ3, 32, 8, 3, 40, 4, 7, 29312},
    {Family::kQ3, 32, 8, 4, 48, 4, 3, 28800},
    // 8..16: FITQ 2.0 (fq2, fq2p5, fq3, fq3p5, fq4, fq4p5, fq5, fq5p5, fq6)
    {Family::kQ3, 32, 8, 0, 16, 1, 0, 5760},
    {Family::kQ3, 32, 10, 0, 20, 1, 0, 5760},
    {Family::kQ2, 32, 8, 1, 24, 1, 8, 4864},
    {Family::kQ2, 24, 6, 2, 28, 1, 4, 5376},
    {Family::kQ3, 32, 8, 2, 32, 1, 4, 7296},
    {Family::kQ3, 32, 10, 2, 36, 1, 4, 7296},
    {Family::kQ3, 32, 8, 3, 40, 4, 7, 29312},
    {Family::kQ3, 24, 6, 4, 44, 3, 4, 24960},
    {Family::kQ4, 32, 8, 4, 48, 3, 4, 30720},
    // 17: kPlain8
    {Family::kPlain8, 0, 0, 0, 0, 1, 0, 32768},
};

// Normative SWAR multipliers (phase = step & 3).
__device__ __forceinline__ std::uint32_t SyAvK(std::uint32_t phase) {
  constexpr std::uint32_t k[4] = {0x229C08B7U, 0x1721C301U, 0x1CBE79B1U, 0xEF93FDEDU};
  return k[phase];
}
__device__ __forceinline__ std::uint32_t K0(std::uint32_t phase) {
  constexpr std::uint32_t k[4] = {0xA4B0A0D3U, 0x56A38BFBU, 0x67BC822DU, 0xED744423U};
  return k[phase];
}
__device__ __forceinline__ std::uint32_t K1(std::uint32_t phase) {
  constexpr std::uint32_t k[4] = {0xCA260199U, 0xE0A3BAE7U, 0x30541CA5U, 0x6764AA37U};
  return k[phase];
}

__device__ __forceinline__ std::uint32_t NibSum(std::uint32_t a) {
  return (a & 0x0F0F0F0FU) + ((a >> 4U) & 0x0F0F0F0FU);
}

// Fast branchless coarse state window extraction for full 64-step tiles
// (coarse_words = 2 * coarse_step_bits; total_bits is a multiple of 32).
template <std::uint32_t kH, std::uint32_t kL>
__device__ __forceinline__ std::uint32_t ExtractTileWindow(const std::uint32_t* wc,
                                                           std::uint32_t step) {
  constexpr std::uint32_t kWc = 2U * kH;
  const std::uint32_t end = (step + 1U) * kH;
  const std::uint32_t word = (end - 1U) >> 5U;
  const std::uint32_t prev = (word == 0U) ? (kWc - 1U) : (word - 1U);
  const std::uint64_t pair =
      (static_cast<std::uint64_t>(wc[prev]) << 32U) | static_cast<std::uint64_t>(wc[word]);
  const std::uint32_t shift = ((word + 1U) << 5U) - end;
  constexpr std::uint32_t kMask = (kL == 32U) ? 0xFFFFFFFFU : ((1U << kL) - 1U);
  return static_cast<std::uint32_t>(pair >> shift) & kMask;
}

// Circular coarse state extraction for short packedrow tail rings (n_steps < 64).
__device__ __forceinline__ std::uint32_t ExtractShortWindow(const std::uint32_t* wc,
                                                            std::uint32_t total_bits,
                                                            std::uint32_t end,
                                                            std::uint32_t state_bits) {
  std::uint32_t state = 0;
  for (std::uint32_t i = 0; i < state_bits; ++i) {
    const std::uint32_t raw_pos = end + i;
    const std::uint32_t shifted =
        (raw_pos >= state_bits) ? (raw_pos - state_bits) : (raw_pos + total_bits - state_bits);
    const std::uint32_t bit_pos = shifted % total_bits;
    const std::uint32_t bit = (wc[bit_pos >> 5U] >> (31U - (bit_pos & 31U))) & 1U;
    state = (state << 1U) | bit;
  }
  return state;
}

// Exact FORMAT.md §6.6 byte-lane planar fine word extraction (f in 0..4).
template <std::uint32_t kF>
__device__ __forceinline__ std::uint32_t ExtractFineWord(const std::uint32_t* wf,
                                                         std::uint32_t step) {
  if constexpr (kF == 0U) {
    return 0U;
  } else if constexpr (kF == 1U) {
    return (wf[step >> 3U] >> (step & 7U)) & 0x01010101U;
  } else if constexpr (kF == 2U) {
    return (wf[step >> 2U] >> (2U * (step & 3U))) & 0x03030303U;
  } else if constexpr (kF == 3U) {
    const std::uint32_t g = (step >> 3U) * 3U;
    const std::uint32_t s = step & 7U;
    const std::uint32_t u0 = wf[g + 0U];
    const std::uint32_t u1 = wf[g + 1U];
    const std::uint32_t u2 = wf[g + 2U];
    switch (s) {
      case 0:
        return u0 & 0x07070707U;
      case 1:
        return (u0 >> 3U) & 0x07070707U;
      case 2:
        return u1 & 0x07070707U;
      case 3:
        return (u1 >> 3U) & 0x07070707U;
      case 4:
        return u2 & 0x07070707U;
      case 5:
        return (u2 >> 3U) & 0x07070707U;
      case 6:
        return ((u0 >> 6U) & 0x03030303U) | ((u1 >> 4U) & 0x04040404U);
      default:
        return ((u1 >> 7U) & 0x01010101U) | ((u2 >> 5U) & 0x06060606U);
    }
  } else {
    return (wf[step >> 1U] >> (4U * (step & 1U))) & 0x0F0F0F0FU;
  }
}

__device__ __forceinline__ std::uint32_t ExtractFineWordRuntime(const std::uint32_t* wf,
                                                                std::uint32_t step,
                                                                std::uint32_t fine_bits) {
  switch (fine_bits) {
    case 0:
      return 0U;
    case 1:
      return ExtractFineWord<1U>(wf, step);
    case 2:
      return ExtractFineWord<2U>(wf, step);
    case 3:
      return ExtractFineWord<3U>(wf, step);
    case 4:
      return ExtractFineWord<4U>(wf, step);
    default:
      return 0U;
  }
}

// Compile-time specialized step decoder returning 4 unsigned bytes q_0..q_3.
template <std::uint8_t kCodeId>
__device__ __forceinline__ std::uint32_t DecodeTileStepU8x4(const std::uint32_t* tile_words,
                                                            std::uint32_t step) {
  constexpr CodeMeta m = kCodes[kCodeId];
  constexpr std::uint32_t kWc = 2U * m.coarse_step_bits;
  const std::uint32_t x = ExtractTileWindow<m.coarse_step_bits, m.state_bits>(tile_words, step);
  const std::uint32_t phase = step & 3U;
  if constexpr (m.family == Family::kSyAv) {
    const std::uint32_t r1 = x * SyAvK(phase);
    return ((r1 & 0x87878787U) * 0x11U) + r1;
  } else {
    const std::uint32_t fine = ExtractFineWord<m.fine_bits>(tile_words + kWc, step);
    const std::uint32_t q2 = NibSum(x * K0(phase));
    std::uint32_t c = q2;
    if constexpr (m.family == Family::kQ3) {
      c = q2 + ((x * K1(phase)) & 0x0F0F0F0FU);
    } else if constexpr (m.family == Family::kQ4) {
      c = q2 + NibSum(x * K1(phase));
    }
    return (static_cast<std::uint32_t>(m.sc) * c) + (static_cast<std::uint32_t>(m.delta) * fine);
  }
}

// Runtime step decoder for packedrow (supports both full and short rings).
__device__ __forceinline__ std::uint32_t DecodeRingStepU8x4(const CodeMeta& m,
                                                            const std::uint32_t* words,
                                                            std::uint32_t n_steps,
                                                            std::uint32_t step) {
  const std::uint32_t total_bits = n_steps * m.coarse_step_bits;
  const std::uint32_t wc = (total_bits + 31U) >> 5U;
  const std::uint32_t x =
      ExtractShortWindow(words, total_bits, (step + 1U) * m.coarse_step_bits, m.state_bits);
  const std::uint32_t phase = step & 3U;
  if (m.family == Family::kSyAv) {
    const std::uint32_t r1 = x * SyAvK(phase);
    return ((r1 & 0x87878787U) * 0x11U) + r1;
  }
  const std::uint32_t fine = ExtractFineWordRuntime(words + wc, step, m.fine_bits);
  const std::uint32_t q2 = NibSum(x * K0(phase));
  std::uint32_t c = q2;
  if (m.family == Family::kQ3) {
    c = q2 + ((x * K1(phase)) & 0x0F0F0F0FU);
  } else if (m.family == Family::kQ4) {
    c = q2 + NibSum(x * K1(phase));
  }
  return (static_cast<std::uint32_t>(m.sc) * c) + (static_cast<std::uint32_t>(m.delta) * fine);
}

// Convert 4 packed unsigned bytes q in [0, 255] to 4 packed signed int8 (q - 128).
__device__ __forceinline__ std::int32_t U8x4ToS8x4(std::uint32_t u8x4) {
  return static_cast<std::int32_t>(u8x4 ^ 0x80808080U);
}

// Exact A8 bias correction for q_s8 = q - 128: (32768 - c256) / 256.0f.
template <std::uint8_t kCodeId>
__device__ __forceinline__ constexpr float BiasC() {
  return static_cast<float>(32768 - static_cast<std::int32_t>(kCodes[kCodeId].centre_256)) *
         (1.0F / 256.0F);
}

__device__ __forceinline__ float BiasCRuntime(std::uint16_t centre_256) {
  return static_cast<float>(32768 - static_cast<std::int32_t>(centre_256)) * (1.0F / 256.0F);
}

__device__ __forceinline__ float LoadSign(const std::uint32_t* sign_words, std::uint32_t idx) {
  if (sign_words == nullptr) return 1.0F;
  const std::uint32_t bit = (sign_words[idx >> 5U] >> (idx & 31U)) & 1U;
  return bit ? -1.0F : 1.0F;
}

__device__ __forceinline__ float LoadRowScale(const void* s_row, std::uint32_t row, bool is_f32) {
  if (is_f32) {
    return reinterpret_cast<const float*>(s_row)[row];
  }
  return __half2float(reinterpret_cast<const __half*>(s_row)[row]);
}

// In-place normalized Sylvester Walsh-Hadamard transform over `block` floats in SMEM.
// Requires `block` to be a power of two and caller to own `smem[0..block-1]`.
__device__ __forceinline__ void HadamardBlockSmem(float* smem, std::uint32_t block,
                                                  std::uint32_t tid, std::uint32_t nthreads) {
  const std::uint32_t half_pairs = block >> 1U;
  for (std::uint32_t h = 1U; h < block; h <<= 1U) {
    for (std::uint32_t p = tid; p < half_pairs; p += nthreads) {
      const std::uint32_t i = ((p & ~(h - 1U)) << 1U) | (p & (h - 1U));
      const float a = smem[i];
      const float b = smem[i + h];
      smem[i] = a + b;
      smem[i + h] = a - b;
    }
    __syncthreads();
  }
  const float inv_sqrt = rsqrtf(static_cast<float>(block));
  for (std::uint32_t i = tid; i < block; i += nthreads) {
    smem[i] *= inv_sqrt;
  }
  __syncthreads();
}

// Register-only normalized Sylvester Walsh-Hadamard transform of 128 floats
// across one warp (lane 0..31 holds elements [4*lane + 0..3]). Zero SMEM!
__device__ __forceinline__ void Hadamard128Warp(float v[4]) {
  // h = 1
  float a0 = v[0] + v[1], b0 = v[0] - v[1];
  float a2 = v[2] + v[3], b2 = v[2] - v[3];
  // h = 2
  v[0] = a0 + a2;
  v[1] = b0 + b2;
  v[2] = a0 - a2;
  v[3] = b0 - b2;
  // h = 4, 8, 16, 32, 64 across lanes
  const unsigned lane = threadIdx.x & 31U;
#pragma unroll
  for (unsigned shift = 0; shift < 5U; ++shift) {
    const unsigned mask = 1U << shift;
    const bool upper = (lane & mask) != 0U;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float other = __shfl_xor_sync(0xFFFFFFFFU, v[i], static_cast<int>(mask));
      v[i] = upper ? (other - v[i]) : (v[i] + other);
    }
  }
  constexpr float kInvSqrt128 = 0.08838834764831845F;  // 1 / sqrt(128)
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= kInvSqrt128;
}

// Apply inverse output Hadamard rotation + signs across all `rot_out` sub-blocks
// covering `[n_base, min(n_base + bn, n))`. Supports any power of two in [2, 128].
__device__ __forceinline__ void ApplyRotOutEpilogueRow(float* smem_row, std::uint32_t bn,
                                                       std::uint64_t n_base, std::uint64_t n,
                                                       std::uint32_t rot_out,
                                                       const std::uint32_t* out_signs,
                                                       float* y_row) {
  for (std::uint32_t sub = 0; sub < bn && n_base + sub < n; sub += rot_out) {
    HadamardBlockSmem(smem_row + sub, rot_out, threadIdx.x, blockDim.x);
    for (std::uint32_t ln = threadIdx.x; ln < rot_out; ln += blockDim.x) {
      const std::uint64_t gn = n_base + sub + ln;
      if (gn < n) {
        y_row[gn] = smem_row[sub + ln] * LoadSign(out_signs, static_cast<std::uint32_t>(gn));
      }
    }
  }
}

// Host validation shared by GEMV/MMA/MoE launchers.
inline bool IsValidFitqRotOut(std::uint16_t rot_out) {
  return rot_out == 1U || (rot_out >= 2U && rot_out <= 128U && (rot_out & (rot_out - 1U)) == 0U);
}

// Dispatch helpers for all 16 concrete trellis codes (excluding kNone/kPlain8).
// Separate host and device entry points avoid nvcc #20013-D when calling
// host-only or device-only generic lambdas.
template <typename Fn>
inline auto DispatchFitqTrellisCodeHost(std::uint8_t code, Fn&& fn) {
  switch (code) {
    case 1:
      return fn(std::integral_constant<std::uint8_t, 1>{});
    case 2:
      return fn(std::integral_constant<std::uint8_t, 2>{});
    case 3:
      return fn(std::integral_constant<std::uint8_t, 3>{});
    case 4:
      return fn(std::integral_constant<std::uint8_t, 4>{});
    case 5:
      return fn(std::integral_constant<std::uint8_t, 5>{});
    case 6:
      return fn(std::integral_constant<std::uint8_t, 6>{});
    case 7:
      return fn(std::integral_constant<std::uint8_t, 7>{});
    case 8:
      return fn(std::integral_constant<std::uint8_t, 8>{});
    case 9:
      return fn(std::integral_constant<std::uint8_t, 9>{});
    case 10:
      return fn(std::integral_constant<std::uint8_t, 10>{});
    case 11:
      return fn(std::integral_constant<std::uint8_t, 11>{});
    case 12:
      return fn(std::integral_constant<std::uint8_t, 12>{});
    case 13:
      return fn(std::integral_constant<std::uint8_t, 13>{});
    case 14:
      return fn(std::integral_constant<std::uint8_t, 14>{});
    case 15:
      return fn(std::integral_constant<std::uint8_t, 15>{});
    case 16:
      return fn(std::integral_constant<std::uint8_t, 16>{});
    default:
      return fn(std::integral_constant<std::uint8_t, 1>{});
  }
}

template <typename Fn>
__device__ __forceinline__ auto DispatchFitqTrellisCodeDev(std::uint8_t code, Fn&& fn) {
  switch (code) {
    case 1:
      return fn(std::integral_constant<std::uint8_t, 1>{});
    case 2:
      return fn(std::integral_constant<std::uint8_t, 2>{});
    case 3:
      return fn(std::integral_constant<std::uint8_t, 3>{});
    case 4:
      return fn(std::integral_constant<std::uint8_t, 4>{});
    case 5:
      return fn(std::integral_constant<std::uint8_t, 5>{});
    case 6:
      return fn(std::integral_constant<std::uint8_t, 6>{});
    case 7:
      return fn(std::integral_constant<std::uint8_t, 7>{});
    case 8:
      return fn(std::integral_constant<std::uint8_t, 8>{});
    case 9:
      return fn(std::integral_constant<std::uint8_t, 9>{});
    case 10:
      return fn(std::integral_constant<std::uint8_t, 10>{});
    case 11:
      return fn(std::integral_constant<std::uint8_t, 11>{});
    case 12:
      return fn(std::integral_constant<std::uint8_t, 12>{});
    case 13:
      return fn(std::integral_constant<std::uint8_t, 13>{});
    case 14:
      return fn(std::integral_constant<std::uint8_t, 14>{});
    case 15:
      return fn(std::integral_constant<std::uint8_t, 15>{});
    case 16:
      return fn(std::integral_constant<std::uint8_t, 16>{});
    default:
      __trap();
      return fn(std::integral_constant<std::uint8_t, 1>{});
  }
}

}  // namespace llmp::kernels::decode::fitq_dev

#endif  // LLMP_KERNELS_DECODE_DECODE_FITQ_MATH_CUH_