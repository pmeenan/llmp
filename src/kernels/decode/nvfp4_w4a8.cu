// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// NVFP4 products over integer activations (nvfp4_w4a8.h, XM8c).
//
// Quantization: a thread a 16-value block of an input row (its four float4s),
// writing the block's 16 int8 values (one uint4) and its F32 scale, and a
// factor a row applied to the row's sums at the end (kInt8: 1/2, undoing
// the weight codes' 2 · value; kFp4: the row scale / 4, nvfp4_w4a8_fp4.h).
//
// Products: a warp takes four output rows and walks K in columns of 64 values
// (four blocks: a scale atom's column), lane l columns l, l + 32, .... For a
// column it loads each output row's 32 code bytes (two uint4) and its four
// UE4M3 scales (scale atoms: one uint4 holds the four rows' sixteen when the
// rows are 32 apart, r, r + 32, r + 64, r + 96 of one atom; split: a word a
// row), expands each code to 2 · value as int8 (__byte_perm over an eight-
// entry table and its negation), then for each input row loads its 64 int8
// values and four scales once for the four output rows: per block
// isum = four __dp4a, acc += ScaleDotF32(isum, x_scale · xf, w_scale, tensor_scale),
// using a fast FMA path when scales are in safe normal range and an exact
// exponent-preserving decomposition otherwise so neither intermediate scale
// products nor zero blocks overflow/NaN on extreme activation or tensor_scale
// ranges. A warp sum finishes each output.
// The column order, the block order and the dp4a order are fixed, so each
// row's sums are the same bits at any row count.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <format>
#include <string>

#include "kernels/decode/decoders.cuh"
#include "kernels/decode/nvfp4_w4a8.h"
#include "kernels/decode/nvfp4_w4a8_fp4.h"
#include "kernels/decode/templates.cuh"

namespace llmp::kernels::decode {
namespace {

constexpr int kWarps = 8;
constexpr int kOuts = 4;               // output rows a warp
constexpr std::uint32_t kColumn = 64;  // K values a lane step: four blocks
constexpr std::uint32_t kMaxCols = 8;  // input rows a launch (16: two launches)
constexpr std::uint64_t kAlign = 256;

constexpr std::uint64_t Align(std::uint64_t v) { return (v + kAlign - 1U) / kAlign * kAlign; }

struct Scratch {
  std::int8_t* xq;
  float* xs;
  float* xf;
};

Scratch ScratchOf(void* base, std::uint64_t k, std::uint64_t rows) {
  auto* b = static_cast<std::uint8_t*>(base);
  const std::uint64_t q = Align(rows * k);
  const std::uint64_t s = Align(rows * (k / kNvfp4Block) * 4U);
  return {.xq = reinterpret_cast<std::int8_t*>(b),
          .xs = reinterpret_cast<float*>(b + q),
          .xf = reinterpret_cast<float*>(b + q + s)};
}

// ---- Quantization --------------------------------------------------------

__global__ void QuantizeInt8(const float* x, std::uint64_t x_stride, std::uint32_t k,
                             std::uint32_t rows, Scratch s) {
  DecodePdlSync();
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t blocks = k / kNvfp4Block;
  const std::uint32_t b = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (t >= rows) {
    DecodePdlLc();
    return;
  }
  if (b == 0) s.xf[t] = 0.5f;  // the weight's integers are 2 · value
  if (b >= blocks) {
    DecodePdlLc();
    return;
  }
  const float* row = x + (static_cast<std::uint64_t>(t) * x_stride) + (b * kNvfp4Block);
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; i += 4) {
    const float4 f = *reinterpret_cast<const float4*>(row + i);
    v[i] = f.x;
    v[i + 1] = f.y;
    v[i + 2] = f.z;
    v[i + 3] = f.w;
  }
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
  const float d = amax / 127.0f;
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  std::uint32_t w[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    std::uint32_t word = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = max(-127, min(127, __float2int_rn(v[(4 * j) + i] * inv)));
      word |= (static_cast<std::uint32_t>(q) & 0xFFU) << (8 * i);
    }
    w[j] = word;
  }
  DecodePdlLc();
  *reinterpret_cast<uint4*>(s.xq + (static_cast<std::uint64_t>(t) * k) + (b * kNvfp4Block)) =
      make_uint4(w[0], w[1], w[2], w[3]);
  s.xs[(static_cast<std::uint64_t>(t) * blocks) + b] = d;
}

// ---- Products ------------------------------------------------------------

// Four E2M1 codes (the low 16 bits of q, code i in nibble i) as four int8
// lanes of 2 · value, code i in byte i: magnitudes {0, 1, 2, 3, 4, 6, 8, 12}
// and their negations by table, the sign bit choosing between them.
__device__ __forceinline__ int Fp4x4(std::uint32_t q) {
  const std::uint32_t idx = q & 0x7777U;
  const std::uint32_t pos = __byte_perm(0x03020100U, 0x0C080604U, idx);
  const std::uint32_t neg = __byte_perm(0xFDFEFF00U, 0xF4F8FAFCU, idx);
  return static_cast<int>(__byte_perm(pos, neg, 0x3210U | ((q & 0x8888U) >> 1U)));
}

struct KernelArgs {
  Operand w;
  Operand w2;  // a GLU's up
  std::uint32_t first = 0, first2 = 0, outputs = 0, rows = 0;
  const std::int8_t* xq = nullptr;
  const float* xs = nullptr;
  const float* xf = nullptr;
  float* y = nullptr;
  std::uint64_t y_stride = 0;
  const float* c = nullptr;
  std::uint64_t c_stride = 0;
  bool relu2 = false;
  std::uint8_t glu = 0;
  float limit = 0.0f;
};

// Output rows of warp `warp` of block `block`: atoms take rows r + 32 · o of
// one 128-row atom (r < 32: blocks 4 an atom, warps 8 a block), split takes
// four adjacent rows.
template <bool Atoms>
__device__ __forceinline__ std::uint32_t OutputOf(std::uint32_t block, std::uint32_t warp, int o) {
  if constexpr (Atoms) {
    return ((block / 4U) * kAtomRows) + ((block % 4U) * kWarps) + warp +
           (32U * static_cast<std::uint32_t>(o));
  } else {
    return (((block * kWarps) + warp) * kOuts) + static_cast<std::uint32_t>(o);
  }
}

constexpr int kF32ExpBias = 127;
constexpr int kF32MinNormalExp = -126;
constexpr int kF32SubnormalShift = 24;
constexpr std::uint32_t kF32ExpMask = 0xFFU << 23U;
constexpr std::uint32_t kF32SignMask = 1U << 31U;
constexpr std::uint32_t kW4A8SafeScaleExpMargin = 50U;
constexpr int kW4A8CancelShift = 24;
constexpr int kW4A8CancelExpMin = 120;
constexpr int kW4A8CancelExpMax = kF32ExpBias + kW4A8CancelShift - 1;

__device__ __forceinline__ bool W4A8IsSafeScale(float v) {
  const std::uint32_t ax = __float_as_uint(v) & 0x7FFFFFFFU;
  if (ax == 0U) return true;
  const std::uint32_t e = ax >> 23U;
  // Exact 0.0f or biased exponent in [127 - 50, 127 + 50] <=> |v| in [2^-50, 2^51).
  // With UE4M3 block scales in [-9, +8] and |sum| <= 24384 (< 2^15), sx * (sb * ts)
  // stays in {0} U [2^-109, 2^110) and sum * (sx * (sb * ts)) stays strictly normal
  // (or exact 0.0f) and finite with zero intermediate overflow, underflow, or 0*Inf.
  return e >= (static_cast<std::uint32_t>(kF32ExpBias) - kW4A8SafeScaleExpMargin) &&
         e <= (static_cast<std::uint32_t>(kF32ExpBias) + kW4A8SafeScaleExpMargin);
}

__device__ __forceinline__ void W4A8DecomposeF32(float v, float& mant, int& exp) {
  std::uint32_t bits = __float_as_uint(v);
  std::uint32_t biased = (bits >> 23U) & 0xFFU;
  int adjust = 0;
  if (biased == 0U) {
    v *= 16777216.0f;  // 2^24 normalizes all FP32 subnormals
    bits = __float_as_uint(v);
    biased = (bits >> 23U) & 0xFFU;
    adjust = -kF32SubnormalShift;
  }
  exp = static_cast<int>(biased) - kF32ExpBias + adjust;
  mant = __uint_as_float((bits & ~kF32ExpMask) |
                         (static_cast<std::uint32_t>(kF32ExpBias) << 23U));
}

__device__ __forceinline__ float W4A8Ldexp(float m, int delta_exp) {
  const std::uint32_t bits = __float_as_uint(m);
  const std::uint32_t sign = bits & kF32SignMask;
  const int e = static_cast<int>((bits >> 23U) & 0xFFU) - kF32ExpBias + delta_exp;
  if (e > kF32ExpBias) return __uint_as_float(sign | kF32ExpMask);
  const std::uint32_t mant = bits & ~kF32ExpMask;
  if (e >= kF32MinNormalExp) {
    return __uint_as_float(mant | (static_cast<std::uint32_t>(e + kF32ExpBias) << 23U));
  }
  if (e >= (kF32MinNormalExp - kF32SubnormalShift)) {
    return __uint_as_float(mant |
                           (static_cast<std::uint32_t>(e + kF32ExpBias + kF32SubnormalShift)
                            << 23U)) *
           5.9604644775390625e-8f;  // 2^-24
  }
  return __uint_as_float(sign);
}

// Exact exponent-preserving fallback for acc + sum * sx * sw * ts_eff.
// Precondition: sw is strictly normal or zero in [2^-59, 2^59) (either raw
// UE4M3 sb or sb * ts when ts is safe), so sum_f * sw is strictly normal in
// [2^-59, 2^74) whenever sum != 0 and sw != 0.
__device__ __noinline__ float W4A8AccumScaledDotSlow(int sum, float sx, float sw, float ts_eff,
                                                     float acc) {
  if (sum == 0) return acc;
  const float sum_f = static_cast<float>(sum);
  if (!isfinite(sx) || !isfinite(sw) || !isfinite(ts_eff)) {
    return acc + (((sum_f * sx) * sw) * ts_eff);
  }
  if (sx == 0.0f || sw == 0.0f || ts_eff == 0.0f) return acc;
  float mx = 0.0f;
  float mt = 0.0f;
  int ex = 0;
  int et = 0;
  W4A8DecomposeF32(sx, mx, ex);
  W4A8DecomposeF32(ts_eff, mt, et);
  const float prod = ((sum_f * sw) * mx) * mt;
  const int e_shift = ex + et;
  const int e_total =
      static_cast<int>((__float_as_uint(prod) >> 23U) & 0xFFU) - kF32ExpBias + e_shift;
  if (e_total >= kW4A8CancelExpMin && e_total <= kW4A8CancelExpMax) {
    const float acc_scaled = acc * 5.9604644775390625e-8f;  // 2^-24
    const float term_scaled = W4A8Ldexp(prod, e_shift - kW4A8CancelShift);
    const float sum_scaled = acc_scaled + term_scaled;
    if (sum_scaled == 0.0f || !isfinite(sum_scaled)) return sum_scaled;
    return W4A8Ldexp(sum_scaled, kW4A8CancelShift);
  }
  return acc + W4A8Ldexp(prod, e_shift);
}

// One region's (weight's) column c sums over the input rows into acc.
template <int Cols, bool Atoms, bool Staged>
__device__ __forceinline__ void Column(const Operand& p, const std::uint8_t* const code[kOuts],
                                       const std::uint8_t* const scale[kOuts], const uint4* staged,
                                       const float ts[kOuts], bool ts_safe, std::uint32_t c,
                                       bool cold, const KernelArgs& a, float acc[kOuts][Cols]) {
  (void)p;
  const std::uint32_t k = a.w.k;
  if constexpr (Cols <= 2) {
    // Load the 1-2 input rows once, then stream each output row's codes/scales
    // through 16 int registers instead of 64 (eliminates register spills on
    // Cols=2 Staged while keeping the exact same dp4a/fmaf order per (o, t)).
    uint4 xv[Cols][4];
    float sx[Cols][4];
    bool sx_safe[Cols];
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      sx_safe[t] = false;
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const auto* xr = reinterpret_cast<const uint4*>(a.xq + (static_cast<std::uint64_t>(t) * k) +
                                                        (static_cast<std::uint64_t>(c) * kColumn));
#pragma unroll
        for (int i = 0; i < 4; ++i) xv[t][i] = xr[i];
        const float4 xs = *reinterpret_cast<const float4*>(
            a.xs + (static_cast<std::uint64_t>(t) * (k / kNvfp4Block)) + (c * 4U));
        const float f = a.xf[t];
        sx[t][0] = xs.x * f;
        sx[t][1] = xs.y * f;
        sx[t][2] = xs.z * f;
        sx[t][3] = xs.w * f;
        sx_safe[t] = ts_safe && W4A8IsSafeScale(sx[t][0]) && W4A8IsSafeScale(sx[t][1]) &&
                     W4A8IsSafeScale(sx[t][2]) && W4A8IsSafeScale(sx[t][3]);
      }
    }
    std::uint32_t atom_words[4] = {};
    if constexpr (Atoms) {
      uint4 line;
      if constexpr (Staged) {
        line = staged[(c * kWarps) + (threadIdx.x >> 5U)];
      } else {
        const auto* sp = scale[0] + (static_cast<std::uint64_t>(c) * kAtomBytes);
        line = cold ? LoadStream128(sp) : __ldg(reinterpret_cast<const uint4*>(sp));
      }
      atom_words[0] = line.x;
      atom_words[1] = line.y;
      atom_words[2] = line.z;
      atom_words[3] = line.w;
    }
#pragma unroll
    for (int o = 0; o < kOuts; ++o) {
      const auto* q =
          reinterpret_cast<const uint4*>(code[o] + (static_cast<std::uint64_t>(c) * 32U));
      const uint4 r0 = cold ? LoadStream128(q) : __ldg(q);
      const uint4 r1 = cold ? LoadStream128(q + 1) : __ldg(q + 1);
      const std::uint32_t sword =
          Atoms ? atom_words[o] : __ldg(reinterpret_cast<const std::uint32_t*>(scale[o]) + c);
      float sw[4];
      const float ts_eff = ts_safe ? 1.0f : ts[o];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float sb = Ue4m3((sword >> (8 * b)) & 0xFFU);
        sw[b] = ts_safe ? (sb * ts[o]) : sb;
      }
      const std::uint32_t words[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
      int w[16];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        w[2 * i] = Fp4x4(words[i]);
        w[(2 * i) + 1] = Fp4x4(words[i] >> 16U);
      }
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          if (sx_safe[t]) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              int sum = __dp4a(w[4 * b], static_cast<int>(xv[t][b].x), 0);
              sum = __dp4a(w[(4 * b) + 1], static_cast<int>(xv[t][b].y), sum);
              sum = __dp4a(w[(4 * b) + 2], static_cast<int>(xv[t][b].z), sum);
              sum = __dp4a(w[(4 * b) + 3], static_cast<int>(xv[t][b].w), sum);
              acc[o][t] = (sum != 0) ? fmaf(static_cast<float>(sum), sx[t][b] * sw[b], acc[o][t])
                                     : acc[o][t];
            }
          } else {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              int sum = __dp4a(w[4 * b], static_cast<int>(xv[t][b].x), 0);
              sum = __dp4a(w[(4 * b) + 1], static_cast<int>(xv[t][b].y), sum);
              sum = __dp4a(w[(4 * b) + 2], static_cast<int>(xv[t][b].z), sum);
              sum = __dp4a(w[(4 * b) + 3], static_cast<int>(xv[t][b].w), sum);
              acc[o][t] = W4A8AccumScaledDotSlow(sum, sx[t][b], sw[b], ts_eff, acc[o][t]);
            }
          }
        }
      }
    }
  } else {
    // Stream each output row's codes/scales through 16 int registers instead of
    // 64 so Cols=4 stays <= 128 registers (2 blocks/SM) with STACK:0 while
    // keeping the exact same dp4a/fmaf order per (o, t). Quantized activations
    // are small and L1-hot across the four output rows.
    std::uint32_t atom_words[4] = {};
    if constexpr (Atoms) {
      // Byte 4 · o + b of the 16 at the warp's row slot: row r + 32 · o, block b.
      uint4 line;
      if constexpr (Staged) {
        line = staged[(c * kWarps) + (threadIdx.x >> 5U)];
      } else {
        const auto* sp = scale[0] + (static_cast<std::uint64_t>(c) * kAtomBytes);
        line = cold ? LoadStream128(sp) : __ldg(reinterpret_cast<const uint4*>(sp));
      }
      atom_words[0] = line.x;
      atom_words[1] = line.y;
      atom_words[2] = line.z;
      atom_words[3] = line.w;
    }
#pragma unroll
    for (int o = 0; o < kOuts; ++o) {
      const auto* q =
          reinterpret_cast<const uint4*>(code[o] + (static_cast<std::uint64_t>(c) * 32U));
      const uint4 r0 = cold ? LoadStream128(q) : __ldg(q);
      const uint4 r1 = cold ? LoadStream128(q + 1) : __ldg(q + 1);
      const std::uint32_t sword =
          Atoms ? atom_words[o] : __ldg(reinterpret_cast<const std::uint32_t*>(scale[o]) + c);
      float sw[4];
      const float ts_eff = ts_safe ? 1.0f : ts[o];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float sb = Ue4m3((sword >> (8 * b)) & 0xFFU);
        sw[b] = ts_safe ? (sb * ts[o]) : sb;
      }
      const std::uint32_t words[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
      int w[16];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        w[2 * i] = Fp4x4(words[i]);
        w[(2 * i) + 1] = Fp4x4(words[i] >> 16U);
      }
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          // Coherent loads (no __ldg) so PDL never hoists producer-written
          // quantized activations ahead of DecodePdlSync() (RE-069).
          const auto* xr = reinterpret_cast<const uint4*>(
              a.xq + (static_cast<std::uint64_t>(t) * k) + (static_cast<std::uint64_t>(c) * kColumn));
          uint4 xv[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) xv[i] = xr[i];
          const float4 xs = *reinterpret_cast<const float4*>(
              a.xs + (static_cast<std::uint64_t>(t) * (k / kNvfp4Block)) + (c * 4U));
          const float f = a.xf[t];
          const float sxf[4] = {xs.x * f, xs.y * f, xs.z * f, xs.w * f};
          int sums[4];
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            int sum = __dp4a(w[4 * b], static_cast<int>(xv[b].x), 0);
            sum = __dp4a(w[(4 * b) + 1], static_cast<int>(xv[b].y), sum);
            sum = __dp4a(w[(4 * b) + 2], static_cast<int>(xv[b].z), sum);
            sums[b] = __dp4a(w[(4 * b) + 3], static_cast<int>(xv[b].w), sum);
          }
          if (ts_safe && W4A8IsSafeScale(sxf[0]) && W4A8IsSafeScale(sxf[1]) &&
              W4A8IsSafeScale(sxf[2]) && W4A8IsSafeScale(sxf[3])) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              acc[o][t] = (sums[b] != 0)
                              ? fmaf(static_cast<float>(sums[b]), sxf[b] * sw[b], acc[o][t])
                              : acc[o][t];
            }
          } else {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              acc[o][t] = W4A8AccumScaledDotSlow(sums[b], sxf[b], sw[b], ts_eff, acc[o][t]);
            }
          }
        }
      }
    }
  }
}

template <bool Atoms>
__device__ __forceinline__ void Pointers(const Operand& p, std::uint32_t first,
                                         const std::uint32_t n[kOuts],
                                         const std::uint8_t* code[kOuts],
                                         const std::uint8_t* scale[kOuts]) {
#pragma unroll
  for (int o = 0; o < kOuts; ++o) {
    const std::uint64_t row = first + n[o];
    code[o] = p.data + (row * p.row_bytes);
    if constexpr (Atoms) {
      // The atom column 0 line of row r (r % 128 < 32): rows r + 32 · o follow
      // in its words.
      scale[o] = p.scales + ((row / kAtomRows) * (p.k / (kNvfp4Block * kAtomBlocks)) * kAtomBytes) +
                 ((row % 32U) * 16U);
    } else {
      scale[o] = p.scales + (row * (p.k / kNvfp4Block));
    }
  }
}

// Staged (atoms only): the block's scale lines (its 8 rows' 16 bytes of
// every atom column, a 128-byte line an atom, Regions of them) are first
// copied to shared memory, coalesced, as F7f's staged atoms read them
// (cold scales are read in whole lines).
template <int Cols, bool Atoms, int Regions, bool Staged>
__global__ void __launch_bounds__(kWarps * 32) W4A8Kernel(const KernelArgs a) {
  static_assert(Atoms || !Staged);
  DecodePdlSync();
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  std::uint32_t n[kOuts];
  bool live[kOuts];
#pragma unroll
  for (int o = 0; o < kOuts; ++o) {
    const std::uint32_t v = OutputOf<Atoms>(blockIdx.x, warp, o);
    live[o] = v < a.outputs;
    n[o] = min(v, a.outputs - 1U);
  }
  if (!Staged && !live[0]) {
    DecodePdlLc();
    return;  // staged: whole atoms, every warp live
  }
  const bool cold = (static_cast<std::uint64_t>(a.outputs) * a.w.row_bytes) > kColdWeightBytes;
  const std::uint8_t* code[Regions][kOuts];
  const std::uint8_t* scale[Regions][kOuts];
  Pointers<Atoms>(a.w, a.first, n, code[0], scale[0]);
  if constexpr (Regions == 2) Pointers<Atoms>(a.w2, a.first2, n, code[1], scale[1]);
  float ts[Regions][kOuts];
  bool ts_safe[Regions];
#pragma unroll
  for (int r = 0; r < Regions; ++r) ts_safe[r] = true;
#pragma unroll
  for (int o = 0; o < kOuts; ++o) {
    ts[0][o] = RowScale(a.w, a.first + n[o]);
    ts_safe[0] = ts_safe[0] && W4A8IsSafeScale(ts[0][o]);
    if constexpr (Regions == 2) {
      ts[1][o] = RowScale(a.w2, a.first2 + n[o]);
      ts_safe[1] = ts_safe[1] && W4A8IsSafeScale(ts[1][o]);
    }
  }
  float acc[Regions][kOuts][Cols];
#pragma unroll
  for (int r = 0; r < Regions; ++r)
#pragma unroll
    for (int o = 0; o < kOuts; ++o)
#pragma unroll
      for (int t = 0; t < Cols; ++t) acc[r][o][t] = 0.0f;
  const std::uint32_t columns = a.w.k / kColumn;
  const uint4* staged[Regions] = {};
  if constexpr (Staged) {
    extern __shared__ uint4 lines[];
    // Warp 0's slot-0 pointer is the block's first line (rows rr0 + 32 · j).
    const std::uint32_t lines_per_region = columns * kWarps;
#pragma unroll
    for (int r = 0; r < Regions; ++r) {
      const Operand& p = r == 0 ? a.w : a.w2;
      const std::uint64_t row0 = (r == 0 ? a.first : a.first2) + OutputOf<true>(blockIdx.x, 0, 0);
      const std::uint8_t* base =
          p.scales + ((row0 / kAtomRows) * (p.k / (kNvfp4Block * kAtomBlocks)) * kAtomBytes) +
          ((row0 % 32U) * 16U);
      uint4* to = lines + (r * lines_per_region);
      for (std::uint32_t i = threadIdx.x; i < lines_per_region; i += blockDim.x) {
        const auto* ptr =
            base + (static_cast<std::uint64_t>(i / kWarps) * kAtomBytes) + ((i % kWarps) * 16U);
        to[i] = cold ? LoadStream128(ptr) : __ldg(reinterpret_cast<const uint4*>(ptr));
      }
      staged[r] = to;
    }
    __syncthreads();
  }
  for (std::uint32_t c = lane; c < columns; c += 32U) {
    Column<Cols, Atoms, Staged>(a.w, code[0], scale[0], staged[0], ts[0], ts_safe[0], c, cold, a,
                                acc[0]);
    if constexpr (Regions == 2)
      Column<Cols, Atoms, Staged>(a.w2, code[1], scale[1], staged[Regions - 1], ts[Regions - 1],
                                  ts_safe[Regions - 1], c, cold, a, acc[1]);
  }
  DecodePdlLc();
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    if (static_cast<std::uint32_t>(t) >= a.rows) continue;
#pragma unroll
    for (int o = 0; o < kOuts; ++o) {
      const float g = WarpSum(acc[0][o][t]);
      float out = g;
      if constexpr (Regions == 2) {
        const float u = WarpSum(acc[1][o][t]);
        out = Glu(a.glu, g, u, a.limit);
      }
      if (lane == 0 && live[o]) {
        if constexpr (Regions == 1) {
          if (a.c != nullptr) {
            out = __fadd_rn(out, a.c[(static_cast<std::uint64_t>(t) * a.c_stride) + n[o]]);
          }
          if (a.relu2) {
            out = out > 0.0f ? __fmul_rn(out, out) : 0.0f;
          }
        }
        a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n[o]] = out;
      }
    }
  }
}

// The shared bytes a staged block takes: Regions · K / 64 lines of 16 bytes
// a warp.
constexpr std::uint64_t StagedBytes(std::uint64_t k, int regions) {
  return static_cast<std::uint64_t>(regions) * (k / kColumn) * kWarps * 16U;
}
// The most a block may opt into (the device's per-block maximum).
std::uint64_t OptInBytes() {
  static const std::uint64_t bytes = [] {
    int device = 0, v = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess)
      return std::uint64_t{48U << 10U};
    return static_cast<std::uint64_t>(v);
  }();
  return bytes;
}

template <int Cols, bool Atoms, int Regions, bool Staged>
Status LaunchOne(const KernelArgs& a, cudaStream_t s) {
  const std::uint32_t per_block = kWarps * kOuts;
  const unsigned blocks = (a.outputs + per_block - 1U) / per_block;
  std::size_t shared = 0;
  if constexpr (Staged) {
    shared = StagedBytes(a.w.k, Regions);
    if (shared > (48U << 10U)) {
      const cudaError_t e = cudaFuncSetAttribute(W4A8Kernel<Cols, Atoms, Regions, Staged>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 static_cast<int>(shared));
      if (e != cudaSuccess)
        return std::unexpected(std::format("nvfp4 w4a8: shared bytes: {}", cudaGetErrorString(e)));
    }
  }
  return LaunchWithPdl(W4A8Kernel<Cols, Atoms, Regions, Staged>, dim3(blocks), dim3(kWarps * 32),
                       shared, s, "nvfp4 w4a8 product", a);
}

template <bool Atoms, int Regions, bool Staged>
Status LaunchCols(const KernelArgs& a, cudaStream_t s) {
  switch (a.rows) {
    case 1:
      return LaunchOne<1, Atoms, Regions, Staged>(a, s);
    case 2:
      return LaunchOne<2, Atoms, Regions, Staged>(a, s);
    case 3:
    case 4:
      return LaunchOne<4, Atoms, Regions, Staged>(a, s);
    default:
      return LaunchOne<8, Atoms, Regions, Staged>(a, s);
  }
}

template <int Regions>
Status LaunchAll(KernelArgs a, bool atoms, std::uint64_t k, cudaStream_t s) {
  // Up to eight input rows a launch; the rows past eight read their own
  // quantized rows, scales and factors and write their own outputs.
  const std::uint32_t rows = a.rows;
  for (std::uint32_t t0 = 0; t0 < rows; t0 += kMaxCols) {
    KernelArgs part = a;
    part.rows = std::min(kMaxCols, rows - t0);
    part.xq = a.xq + (static_cast<std::uint64_t>(t0) * k);
    part.xs = a.xs + (static_cast<std::uint64_t>(t0) * (k / kNvfp4Block));
    part.xf = a.xf + t0;
    part.y = a.y + (static_cast<std::uint64_t>(t0) * a.y_stride);
    if (a.c != nullptr) part.c = a.c + (static_cast<std::uint64_t>(t0) * a.c_stride);
    const bool staged = atoms && StagedBytes(k, Regions) <= OptInBytes();
    const Status ok = !atoms   ? LaunchCols<false, Regions, false>(part, s)
                      : staged ? LaunchCols<true, Regions, true>(part, s)
                               : LaunchCols<true, Regions, false>(part, s);
    if (!ok) return ok;
  }
  return {};
}

std::unexpected<std::string> Refused(std::string message) {
  return std::unexpected(std::move(message));
}

bool LayoutFits(format::Layout layout, std::uint64_t k, std::uint64_t first,
                std::uint64_t outputs) {
  if (k == 0 || k % kColumn != 0) return false;
  if (layout == format::Layout::kSplit) return true;
  return layout == format::Layout::kScaleAtoms && first % kAtomRows == 0 &&
         outputs % kAtomRows == 0;
}

Status Quantize(const float* x, std::uint64_t x_stride, std::uint64_t k, std::uint64_t rows,
                W4A8Input input, const Scratch& s, cudaStream_t stream) {
  if (input == W4A8Input::kFp4)
    return QuantizeNvfp4W4A8Fp4(x, x_stride, k, rows, s.xq, s.xs, s.xf, stream);
  const auto blocks = static_cast<std::uint32_t>(k / kNvfp4Block);
  const dim3 grid((blocks + 255U) / 256U, static_cast<unsigned>(rows));
  return LaunchWithPdl(QuantizeInt8, grid, dim3(256), 0, stream, "nvfp4 w4a8 quantization", x,
                       x_stride, static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(rows),
                       s);
}

Status CheckInput(const float* x, std::uint64_t rows, std::uint64_t x_stride, std::uint64_t k,
                  const float* y, std::uint64_t y_stride, std::uint64_t outputs,
                  const void* scratch, std::uint64_t scratch_bytes) {
  if (x == nullptr || y == nullptr) return Refused("nvfp4 w4a8: a product needs x and y");
  if (reinterpret_cast<std::uintptr_t>(x) % 16U != 0 || x_stride % 4U != 0)
    return Refused("nvfp4 w4a8: x must be 16-byte aligned with whole float4 strides");
  if (rows == 0 || rows > kMaxVectorRows) return Refused("nvfp4 w4a8: rows 1 to 16");
  if (rows > 1 && (x_stride < k || y_stride < outputs))
    return Refused("nvfp4 w4a8: row strides shorter than a row");
  if (scratch == nullptr || reinterpret_cast<std::uintptr_t>(scratch) % kAlign != 0 ||
      scratch_bytes < Nvfp4W4A8Scratch(k, rows))
    return Refused(std::format("nvfp4 w4a8: scratch of {} bytes (256-byte aligned) needed",
                               Nvfp4W4A8Scratch(k, rows)));
  return {};
}

}  // namespace

std::uint64_t Nvfp4W4A8Scratch(std::uint64_t k, std::uint64_t rows) {
  return Align(rows * k) + Align(rows * (k / kNvfp4Block) * 4U) + Align(rows * 4U);
}

bool Nvfp4W4A8Fits(const format::TensorFormat& f, std::uint64_t first, std::uint64_t outputs) {
  if (f.encoding != format::Encoding::kNvfp4) return false;
  if (f.shape.rank < 2) return false;
  return LayoutFits(f.layout, f.shape.ne[0], first, outputs);
}

Status RunNvfp4W4A8(const Product& p, W4A8Input input, Stream stream, bool quantized) {
  const auto op = OperandOf(p.weight);
  if (!op) return std::unexpected(op.error());
  const format::Layout layout = p.weight.format.layout;
  if (p.weight.format.encoding != format::Encoding::kNvfp4 ||
      !LayoutFits(layout, op->k, p.first, p.outputs))
    return Refused("nvfp4 w4a8: an NVFP4 split or whole-atom weight with K a multiple of 64");
  if (p.outputs == 0 || p.first > op->rows || p.outputs > op->rows - p.first)
    return Refused("nvfp4 w4a8: outputs outside the weight");
  if (auto ok = CheckInput(p.x, p.rows, p.x_stride, op->k, p.y, p.y_stride, p.outputs, p.scratch,
                           p.scratch_bytes);
      !ok)
    return ok;
  if (p.c != nullptr && p.rows > 1 && p.c_stride < p.outputs) {
    return Refused("nvfp4 w4a8: residual row stride shorter than outputs");
  }
  auto* s = static_cast<cudaStream_t>(stream);
  const Scratch scratch = ScratchOf(p.scratch, op->k, p.rows);
  if (!quantized) {
    if (auto ok = Quantize(p.x, p.x_stride, op->k, p.rows, input, scratch, s); !ok) return ok;
  }
  KernelArgs a;
  a.w = *op;
  a.first = static_cast<std::uint32_t>(p.first);
  a.outputs = static_cast<std::uint32_t>(p.outputs);
  a.rows = static_cast<std::uint32_t>(p.rows);
  a.xq = scratch.xq;
  a.xs = scratch.xs;
  a.xf = scratch.xf;
  a.y = p.y;
  a.y_stride = p.y_stride;
  a.c = p.c;
  a.c_stride = p.c_stride;
  a.relu2 = p.relu2;
  return LaunchAll<1>(a, layout == format::Layout::kScaleAtoms, op->k, s);
}

Status RunNvfp4W4A8Glu(const GluProduct& p, W4A8Input input, void* scratch_base,
                       std::uint64_t scratch_bytes, Stream stream) {
  const auto gate = OperandOf(p.gate);
  if (!gate) return std::unexpected("gate: " + gate.error());
  const auto up = OperandOf(p.up);
  if (!up) return std::unexpected("up: " + up.error());
  const format::Layout layout = p.gate.format.layout;
  if (p.gate.format.encoding != format::Encoding::kNvfp4 ||
      p.up.format.encoding != format::Encoding::kNvfp4 || p.up.format.layout != layout ||
      gate->k != up->k || !LayoutFits(layout, gate->k, p.gate_first, p.outputs) ||
      !LayoutFits(layout, up->k, p.up_first, p.outputs))
    return Refused("nvfp4 w4a8 glu: NVFP4 gate and up of one layout and K");
  if (p.outputs == 0 || p.gate_first > gate->rows || p.outputs > gate->rows - p.gate_first ||
      p.up_first > up->rows || p.outputs > up->rows - p.up_first)
    return Refused("nvfp4 w4a8 glu: outputs outside the weights");
  if (static_cast<std::uint8_t>(p.glu.kind) >
          static_cast<std::uint8_t>(ir::GluKind::kSwiGluClamp) ||
      p.glu.swapped)
    return Refused("nvfp4 w4a8 glu: an unknown or swapped GLU");
  if (auto ok = CheckInput(p.x, p.rows, p.x_stride, gate->k, p.y, p.y_stride, p.outputs,
                           scratch_base, scratch_bytes);
      !ok)
    return ok;
  auto* s = static_cast<cudaStream_t>(stream);
  const Scratch scratch = ScratchOf(scratch_base, gate->k, p.rows);
  if (auto ok = Quantize(p.x, p.x_stride, gate->k, p.rows, input, scratch, s); !ok) return ok;
  KernelArgs a;
  a.w = *gate;
  a.w2 = *up;
  a.first = static_cast<std::uint32_t>(p.gate_first);
  a.first2 = static_cast<std::uint32_t>(p.up_first);
  a.outputs = static_cast<std::uint32_t>(p.outputs);
  a.rows = static_cast<std::uint32_t>(p.rows);
  a.xq = scratch.xq;
  a.xs = scratch.xs;
  a.xf = scratch.xf;
  a.y = p.y;
  a.y_stride = p.y_stride;
  a.glu = static_cast<std::uint8_t>(p.glu.kind);
  a.limit = p.glu.limit;
  return LaunchAll<2>(a, layout == format::Layout::kScaleAtoms, gate->k, s);
}

}  // namespace llmp::kernels::decode
