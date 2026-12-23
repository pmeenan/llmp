// SPDX-FileCopyrightText: 2026 TensorFold contributors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// TFQ6 (TFP6 v6: zero-LUT pure-ALU IH-4 SWAR, 0.5..6.0 bpw mixed, A8 Hadamard)
// shared CUDA device primitives.
// Matches TensorFold `c1b50a18c` `zig/kernels/cuda/tfq6_common.cuh` (Apache-2.0).
//
// Capability guards align strictly with `execution::FeaturesForArch`:
//   - `__dp4a`: `__CUDA_ARCH__ >= 700` (`execution::kDp4a`)
//   - `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`:
//       `__CUDA_ARCH__ >= 800` (`execution::kInt8Mma | execution::kBf16Mma`)
// Never check specific architectures or SKUs directly.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace llmp::kernels::decode::tfq6_dev {

inline constexpr std::uint32_t kPackedOnes = 0x01010101U;
inline constexpr std::uint32_t kNibbleMask = 0x0F0F0F0FU;
inline constexpr std::uint32_t kSeed = 0x9E375A5AU;
inline constexpr std::uint32_t kMask = 0x3FFFFU;

template <std::uint32_t RATE_X2>
struct RateTraits;

#define LLMP_TFQ6_DEF_RATE(R, KS, FB, AM, BM, BI, WC, WT, UNIT_HEX) \
  template <>                                                       \
  struct RateTraits<R> {                                            \
    static constexpr std::uint32_t kS_c = KS;                       \
    static constexpr std::uint32_t kFBits = FB;                     \
    static constexpr std::uint32_t kAMul = AM;                      \
    static constexpr std::uint32_t kBMul = BM;                      \
    static constexpr std::uint32_t kBiasByte = BI;                  \
    static constexpr std::uint32_t kWC = WC;                        \
    static constexpr std::uint32_t kWTot = WT;                      \
    static constexpr std::uint32_t kUnitU32 = UNIT_HEX;             \
  };

LLMP_TFQ6_DEF_RATE(1U, 2U, 0U, 1U, 0U, 98U, 4U, 4U, 0x3D99999AU)
LLMP_TFQ6_DEF_RATE(2U, 4U, 0U, 1U, 0U, 98U, 8U, 8U, 0x3DC28F5CU)
LLMP_TFQ6_DEF_RATE(3U, 6U, 0U, 1U, 0U, 98U, 12U, 12U, 0x3DD1EB85U)
LLMP_TFQ6_DEF_RATE(4U, 8U, 0U, 1U, 0U, 98U, 16U, 16U, 0x3DE56042U)
LLMP_TFQ6_DEF_RATE(5U, 6U, 1U, 1U, 6U, 92U, 12U, 20U, 0x3DC7AE14U)
LLMP_TFQ6_DEF_RATE(6U, 8U, 1U, 1U, 5U, 93U, 16U, 24U, 0x3DD91687U)
LLMP_TFQ6_DEF_RATE(7U, 6U, 2U, 1U, 3U, 89U, 12U, 28U, 0x3DCCCCCDU)
LLMP_TFQ6_DEF_RATE(8U, 8U, 2U, 2U, 5U, 53U, 16U, 32U, 0x3D54FDF4U)
LLMP_TFQ6_DEF_RATE(9U, 6U, 3U, 3U, 5U, 3U, 12U, 36U, 0x3CFDF3B6U)
LLMP_TFQ6_DEF_RATE(10U, 8U, 3U, 3U, 5U, 3U, 16U, 40U, 0x3CFDF3B6U)
LLMP_TFQ6_DEF_RATE(11U, 6U, 4U, 3U, 2U, 8U, 12U, 44U, 0x3D1374BCU)
LLMP_TFQ6_DEF_RATE(12U, 8U, 4U, 3U, 2U, 8U, 16U, 48U, 0x3D16BB99U)
#undef LLMP_TFQ6_DEF_RATE

inline constexpr std::uint32_t kSignBits = 0x80808080U;

struct LaneDesc {
  std::uint32_t p0;
  std::uint32_t p1;
  std::uint32_t b2;
  std::uint32_t bias_swar;
  std::uint32_t f_mask;
  float unit;
  __device__ __forceinline__ std::uint32_t tw() const { return p0 >> 24U; }
};

__device__ __forceinline__ std::uint32_t M0Ph(std::uint32_t ph) {
  return (ph & 2U) ? ((ph & 1U) ? 0xA54FF53BU : 0x3C6EF373U)
                   : ((ph & 1U) ? 0xBB67AE85U : 0x6A09E667U);
}

__device__ __forceinline__ std::uint32_t M1Ph(std::uint32_t ph) {
  return (ph & 2U) ? ((ph & 1U) ? 0x5BE0CD19U : 0x1F83D9ABU)
                   : ((ph & 1U) ? 0x9B05688DU : 0x510E527FU);
}

__device__ __forceinline__ std::uint32_t Ror18_7(std::uint32_t x) {
  return ((x >> 7U) | (x << 11U)) & kMask;
}

__device__ __forceinline__ std::uint32_t ShflW(std::uint32_t w0, std::uint32_t w1,
                                               std::uint32_t idx) {
  const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w0, idx);
  const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1, idx);
  return (idx < 32U) ? v0 : v1;
}

__device__ __forceinline__ LaneDesc MakeLaneDesc(std::uint32_t r2, std::uint32_t lane) {
  static constexpr std::uint8_t kA[13] = {0, 1, 1, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3};
  static constexpr std::uint8_t kB[13] = {0, 0, 0, 0, 0, 6, 5, 3, 5, 5, 5, 2, 2};
  static constexpr std::uint8_t kBias[13] = {0, 98, 98, 98, 98, 92, 93, 89, 53, 3, 3, 8, 8};
  static constexpr std::uint32_t kUnit[13] = {
      0U,          0x3D99999AU, 0x3DC28F5CU, 0x3DD1EB85U, 0x3DE56042U, 0x3DC7AE14U, 0x3DD91687U,
      0x3DCCCCCDU, 0x3D54FDF4U, 0x3CFDF3B6U, 0x3CFDF3B6U, 0x3D1374BCU, 0x3D16BB99U};
  const std::uint32_t ks = (r2 <= 2U) ? (r2 << 1U) : ((r2 & 1U) ? 6U : 8U);
  const std::uint32_t fb = (r2 <= 2U) ? 0U : ((r2 - 3U) >> 1U);
  const std::uint32_t wc = ks << 1U;
  const std::uint32_t b_lo = 14U + ((lane + 1U) * ks);
  std::uint32_t fi_lo = wc;
  std::uint32_t fi_hi = wc;
  std::uint32_t f_sh = 0U;
  std::uint32_t f_mask = 0U;
  if (fb == 1U) {
    fi_lo = wc + (lane >> 3U);
    fi_hi = fi_lo + 4U;
    f_sh = lane & 7U;
    f_mask = kPackedOnes;
  } else if (fb == 2U) {
    fi_lo = wc + (lane >> 2U);
    fi_hi = fi_lo + 8U;
    f_sh = (lane & 3U) * 2U;
    f_mask = 0x03030303U;
  } else if (fb == 3U) {
    fi_lo = wc + (lane >> 3U);
    fi_hi = fi_lo + 4U;
    f_sh = lane & 7U;
    f_mask = kPackedOnes;
  } else if (fb == 4U) {
    fi_lo = wc + (lane >> 1U);
    fi_hi = fi_lo + 16U;
    f_sh = (lane & 1U) * 4U;
    f_mask = kNibbleMask;
  }
  const std::uint32_t widx_lo = b_lo >> 5U;
  const std::uint32_t p0 =
      widx_lo | ((widx_lo + ks) << 8U) | ((b_lo & 31U) << 16U) | ((4U * r2) << 24U);
  const std::uint32_t p1 =
      fi_lo | (fi_hi << 8U) | (f_sh << 16U) | (static_cast<std::uint32_t>(kA[r2]) << 24U);
  return {p0,
          p1,
          2U * static_cast<std::uint32_t>(kB[r2]),
          static_cast<std::uint32_t>(kBias[r2]) * kPackedOnes,
          f_mask,
          __uint_as_float(kUnit[r2])};
}

// Warp-cooperative compile-time-rate 1..2-LDG zero-LUT IH-4 SWAR decode.
template <std::uint32_t RATE_X2>
__device__ __forceinline__ void DecodeStepsI8(const std::uint32_t* __restrict__ tw,
                                              std::uint32_t lane, std::uint32_t& pk_lo,
                                              std::uint32_t& pk_hi) {
  using R = RateTraits<RATE_X2>;
  const std::uint32_t w0 = (R::kWTot >= 32U || lane < R::kWTot) ? __ldg(tw + lane) : 0U;
  std::uint32_t w1 = 0U;
  if constexpr (R::kWTot > 32U) {
    if (lane < (R::kWTot - 32U)) w1 = __ldg(tw + 32U + lane);
  }

  const std::uint32_t b_lo = 14U + ((lane + 1U) * R::kS_c);
  const std::uint32_t widx_lo = b_lo >> 5U;
  const std::uint32_t off = b_lo & 31U;
  const std::uint32_t widx_hi = widx_lo + R::kS_c;

  std::uint32_t t0_lo = __shfl_sync(0xFFFFFFFFU, w0, widx_lo - 1U);
  if (widx_lo == 0U) t0_lo = kSeed;
  const std::uint32_t t1_lo = __shfl_sync(0xFFFFFFFFU, w0, widx_lo);
  const std::uint32_t t0_hi = __shfl_sync(0xFFFFFFFFU, w0, widx_hi - 1U);
  const std::uint32_t t1_hi = __shfl_sync(0xFFFFFFFFU, w0, widx_hi);
  const std::uint32_t x_lo = __funnelshift_l(t1_lo, t0_lo, off) >> 14U;
  const std::uint32_t x_hi = __funnelshift_l(t1_hi, t0_hi, off) >> 14U;

  const std::uint32_t ph = lane & 3U;
  const std::uint32_t m0 = M0Ph(ph);
  const std::uint32_t m1 = M1Ph(ph);
  const std::uint32_t a_lo = x_lo * m0;
  const std::uint32_t b_lo_w = Ror18_7(x_lo) * m1;
  const std::uint32_t s4_lo = (a_lo & kNibbleMask) + ((a_lo >> 4U) & kNibbleMask) +
                              (b_lo_w & kNibbleMask) + ((b_lo_w >> 4U) & kNibbleMask);
  const std::uint32_t a_hi = x_hi * m0;
  const std::uint32_t b_hi_w = Ror18_7(x_hi) * m1;
  const std::uint32_t s4_hi = (a_hi & kNibbleMask) + ((a_hi >> 4U) & kNibbleMask) +
                              (b_hi_w & kNibbleMask) + ((b_hi_w >> 4U) & kNibbleMask);

  std::uint32_t u_lo = s4_lo * R::kAMul;
  std::uint32_t u_hi = s4_hi * R::kAMul;
  constexpr std::uint32_t kB2 = 2U * R::kBMul;
  if constexpr (R::kFBits == 1U) {
    const std::uint32_t wi = R::kWC + (lane >> 3U);
    const std::uint32_t sh = lane & 7U;
    u_lo += ((__shfl_sync(0xFFFFFFFFU, w0, wi) >> sh) & kPackedOnes) * kB2;
    u_hi += ((__shfl_sync(0xFFFFFFFFU, w0, wi + 4U) >> sh) & kPackedOnes) * kB2;
  } else if constexpr (R::kFBits == 2U) {
    const std::uint32_t wi = R::kWC + (lane >> 2U);
    const std::uint32_t sh = (lane & 3U) * 2U;
    u_lo += ((__shfl_sync(0xFFFFFFFFU, w0, wi) >> sh) & 0x03030303U) * kB2;
    u_hi += ((__shfl_sync(0xFFFFFFFFU, w0, wi + 8U) >> sh) & 0x03030303U) * kB2;
  } else if constexpr (R::kFBits == 3U) {
    const std::uint32_t wi = R::kWC + (lane >> 3U);
    const std::uint32_t sh = lane & 7U;
    const std::uint32_t f_lo =
        ((__shfl_sync(0xFFFFFFFFU, w0, wi) >> sh) & kPackedOnes) |
        (((__shfl_sync(0xFFFFFFFFU, w0, wi + 8U) >> sh) & kPackedOnes) << 1U) |
        (((ShflW(w0, w1, wi + 16U) >> sh) & kPackedOnes) << 2U);
    const std::uint32_t f_hi =
        ((__shfl_sync(0xFFFFFFFFU, w0, wi + 4U) >> sh) & kPackedOnes) |
        (((__shfl_sync(0xFFFFFFFFU, w0, wi + 12U) >> sh) & kPackedOnes) << 1U) |
        (((ShflW(w0, w1, wi + 20U) >> sh) & kPackedOnes) << 2U);
    u_lo += f_lo * kB2;
    u_hi += f_hi * kB2;
  } else if constexpr (R::kFBits == 4U) {
    const std::uint32_t wi = R::kWC + (lane >> 1U);
    const std::uint32_t sh = (lane & 1U) * 4U;
    u_lo += ((__shfl_sync(0xFFFFFFFFU, w0, wi) >> sh) & kNibbleMask) * kB2;
    u_hi += ((ShflW(w0, w1, wi + 16U) >> sh) & kNibbleMask) * kB2;
  }
  constexpr std::uint32_t kBiasSwar = R::kBiasByte * kPackedOnes;
  pk_lo = (u_lo + kBiasSwar) ^ kSignBits;
  pk_hi = (u_hi + kBiasSwar) ^ kSignBits;
}

// Warp-cooperative runtime-rate 1..2-LDG zero-LUT IH-4 SWAR decode.
template <bool HIGH_RATE>
__device__ __forceinline__ void DecodeStepsI8Dyn(const std::uint32_t* __restrict__ tw,
                                                 const LaneDesc& d, std::uint32_t lane,
                                                 std::uint32_t& pk_lo, std::uint32_t& pk_hi) {
  const std::uint32_t tw_n = d.p0 >> 24U;
  const std::uint32_t widx_lo = d.p0 & 0xFFU;
  const std::uint32_t widx_hi = (d.p0 >> 8U) & 0xFFU;
  const std::uint32_t off = (d.p0 >> 16U) & 0xFFU;
  const std::uint32_t w0 = (HIGH_RATE || lane < tw_n) ? __ldg(tw + lane) : 0U;
  std::uint32_t w1 = 0U;
  if constexpr (HIGH_RATE) {
    if ((lane + 32U) < tw_n) w1 = __ldg(tw + 32U + lane);
  }

  std::uint32_t t0_lo = __shfl_sync(0xFFFFFFFFU, w0, widx_lo - 1U);
  if (widx_lo == 0U) t0_lo = kSeed;
  const std::uint32_t t1_lo = __shfl_sync(0xFFFFFFFFU, w0, widx_lo);
  const std::uint32_t t0_hi = __shfl_sync(0xFFFFFFFFU, w0, widx_hi - 1U);
  const std::uint32_t t1_hi = __shfl_sync(0xFFFFFFFFU, w0, widx_hi);
  const std::uint32_t x_lo = __funnelshift_l(t1_lo, t0_lo, off) >> 14U;
  const std::uint32_t x_hi = __funnelshift_l(t1_hi, t0_hi, off) >> 14U;

  const std::uint32_t ph = lane & 3U;
  const std::uint32_t m0 = M0Ph(ph);
  const std::uint32_t m1 = M1Ph(ph);
  const std::uint32_t a_lo = x_lo * m0;
  const std::uint32_t b_lo_w = Ror18_7(x_lo) * m1;
  const std::uint32_t s4_lo = (a_lo & kNibbleMask) + ((a_lo >> 4U) & kNibbleMask) +
                              (b_lo_w & kNibbleMask) + ((b_lo_w >> 4U) & kNibbleMask);
  const std::uint32_t a_hi = x_hi * m0;
  const std::uint32_t b_hi_w = Ror18_7(x_hi) * m1;
  const std::uint32_t s4_hi = (a_hi & kNibbleMask) + ((a_hi >> 4U) & kNibbleMask) +
                              (b_hi_w & kNibbleMask) + ((b_hi_w >> 4U) & kNibbleMask);

  const std::uint32_t fi_lo = d.p1 & 0xFFU;
  const std::uint32_t fi_hi = (d.p1 >> 8U) & 0xFFU;
  const std::uint32_t f_sh = (d.p1 >> 16U) & 0xFFU;
  const std::uint32_t a_mul = d.p1 >> 24U;
  std::uint32_t f_lo = (__shfl_sync(0xFFFFFFFFU, w0, fi_lo) >> f_sh) & d.f_mask;
  std::uint32_t f_hi = 0U;
  if constexpr (!HIGH_RATE) {
    f_hi = (__shfl_sync(0xFFFFFFFFU, w0, fi_hi) >> f_sh) & d.f_mask;
  } else {
    f_hi = (ShflW(w0, w1, fi_hi) >> f_sh) & d.f_mask;
    if (tw_n <= 40U) {
      f_lo |= (((__shfl_sync(0xFFFFFFFFU, w0, fi_lo + 8U) >> f_sh) & kPackedOnes) << 1U) |
              (((ShflW(w0, w1, fi_lo + 16U) >> f_sh) & kPackedOnes) << 2U);
      f_hi |= (((__shfl_sync(0xFFFFFFFFU, w0, fi_hi + 8U) >> f_sh) & kPackedOnes) << 1U) |
              (((ShflW(w0, w1, fi_hi + 16U) >> f_sh) & kPackedOnes) << 2U);
    }
  }
  const std::uint32_t u_lo = (s4_lo * a_mul) + (f_lo * d.b2);
  const std::uint32_t u_hi = (s4_hi * a_mul) + (f_hi * d.b2);
  pk_lo = (u_lo + d.bias_swar) ^ kSignBits;
  pk_hi = (u_hi + d.bias_swar) ^ kSignBits;
}

__device__ __forceinline__ float4 UnpackI8F4(std::uint32_t pk) {
  const auto p = static_cast<std::int32_t>(pk);
  return make_float4(static_cast<float>((p << 24) >> 24), static_cast<float>((p << 16) >> 24),
                     static_cast<float>((p << 8) >> 24), static_cast<float>(p >> 24));
}

// Capability-aligned packed signed INT8 4-element dot product.
__device__ __forceinline__ std::int32_t Dp4aS8(std::uint32_t a, std::uint32_t b, std::int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
#else
  const auto sa = static_cast<std::int32_t>(a);
  const auto sb = static_cast<std::int32_t>(b);
  c += ((sa << 24) >> 24) * ((sb << 24) >> 24);
  c += ((sa << 16) >> 24) * ((sb << 16) >> 24);
  c += ((sa << 8) >> 24) * ((sb << 8) >> 24);
  c += (sa >> 24) * (sb >> 24);
  return c;
#endif
}

// Capability-aligned m16n8k32.s8.s8.s32 MMA (requires __CUDA_ARCH__ >= 800,
// matching `execution::kInt8Mma | execution::kBf16Mma`).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void MmaS8M16N8K32(std::int32_t (&d)[4], const std::uint32_t (&a)[4],
                                              const std::uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

// Orthonormal 1D Sylvester FWHT-128 across a warp (lane holds float4[lane*4..+3]).
__device__ __forceinline__ void Fwht128Simd4(float4& v, std::uint32_t lane) {
#pragma unroll
  for (std::uint32_t d = 1U; d <= 16U; d <<= 1U) {
    const float ox = __shfl_xor_sync(0xFFFFFFFFU, v.x, d);
    const float oy = __shfl_xor_sync(0xFFFFFFFFU, v.y, d);
    const float oz = __shfl_xor_sync(0xFFFFFFFFU, v.z, d);
    const float ow = __shfl_xor_sync(0xFFFFFFFFU, v.w, d);
    const bool lo = (lane & d) == 0U;
    v.x = lo ? (v.x + ox) : (ox - v.x);
    v.y = lo ? (v.y + oy) : (oy - v.y);
    v.z = lo ? (v.z + oz) : (oz - v.z);
    v.w = lo ? (v.w + ow) : (ow - v.w);
  }
  const float a0 = v.x + v.y;
  const float b0 = v.x - v.y;
  const float a1 = v.z + v.w;
  const float b1 = v.z - v.w;
  constexpr float kInv = 0.08838834764831845F;
  v = make_float4((a0 + a1) * kInv, (b0 + b1) * kInv, (a0 - a1) * kInv, (b0 - b1) * kInv);
}

// Dynamic per-group-128 symmetric INT8 quantization (IEEE RTNE, zero, subnormal, & NaN safe).
__device__ __forceinline__ void QuantA8Warp(float4 v, std::uint32_t& out_pk, float& out_sc) {
  const bool lane_nonfinite = !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w);
  if (__any_sync(0xFFFFFFFFU, lane_nonfinite)) {
    out_sc = nanf("");
    out_pk = 0U;
    return;
  }
  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (std::uint32_t d = 16U; d >= 1U; d >>= 1U) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, d));
  }
  if (amax > 0.0F) {
    const bool tiny = amax < 1.0e-34F;
    const float lift = tiny ? 0x1p32F : 1.0F;
    const float sc = __fdiv_rn(amax * lift, 127.0F);
    const float inv_sc = __fdiv_rn(1.0F, sc);
    const int q0 = max(-127, min(127, __float2int_rn((v.x * lift) * inv_sc)));
    const int q1 = max(-127, min(127, __float2int_rn((v.y * lift) * inv_sc)));
    const int q2 = max(-127, min(127, __float2int_rn((v.z * lift) * inv_sc)));
    const int q3 = max(-127, min(127, __float2int_rn((v.w * lift) * inv_sc)));
    out_sc = tiny ? (sc * 0x1p-32F) : sc;
    out_pk = (static_cast<std::uint32_t>(q0) & 0xFFU) |
             ((static_cast<std::uint32_t>(q1) & 0xFFU) << 8U) |
             ((static_cast<std::uint32_t>(q2) & 0xFFU) << 16U) |
             ((static_cast<std::uint32_t>(q3) & 0xFFU) << 24U);
  } else {
    out_sc = 0.0F;
    out_pk = 0U;
  }
}

__device__ __forceinline__ float4 MulHalf4(float4 v, const std::uint16_t* vec, std::uint32_t off) {
  if (!vec) return v;
  const uint2 raw = *reinterpret_cast<const uint2*>(vec + off);
  const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  return make_float4(v.x * fa.x, v.y * fa.y, v.z * fb.x, v.w * fb.y);
}

__device__ __forceinline__ float Activate(float g, float u, std::uint32_t mode, float p0,
                                          float p1) {
  if (mode == 3U) {
    const float r = (g > 0.0F) ? g : 0.0F;
    return __bfloat162float(__float2bfloat16_rn(r * r));
  }
  if (mode == 2U) {
    const float raw = __bfloat162float(__float2bfloat16_rn(g));
    const float up = __bfloat162float(__float2bfloat16_rn(u));
    const float gc = p0 * tanhf(raw / p0);
    const float uc = p1 * tanhf(up / p1);
    const float sig = 1.0F / (1.0F + expf(-raw));
    return (gc * sig) * uc;
  }
  float gv = g;
  float uv = u;
  if (mode == 0U && p0 > 0.0F) {
    if (!isnan(gv)) gv = fminf(gv, p0);
    if (!isnan(uv)) uv = fminf(fmaxf(uv, -p0), p0);
  }
  return (gv / (1.0F + expf(-gv))) * uv;
}

}  // namespace llmp::kernels::decode::tfq6_dev
