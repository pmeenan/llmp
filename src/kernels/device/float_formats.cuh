// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_KERNELS_DEVICE_FLOAT_FORMATS_CUH_
#define LLMP_KERNELS_DEVICE_FLOAT_FORMATS_CUH_
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
namespace llmp::kernels::precision {
__device__ __forceinline__ float Nan() { return __uint_as_float(0x7FC00000U); }

// E2M1's magnitudes times two, a nibble each: 0, 1, 2, 3, 4, 6, 8, 12.
__device__ __forceinline__ float E2m1(std::uint32_t code) {
  const float m = static_cast<float>((0xC8643210U >> ((code & 7U) * 4U)) & 15U) * 0.5f;
  return (code & 8U) != 0 ? -m : m;
}

// Where the device converts an E2M1 pair in one instruction
// (cvt.rn.f16x2.e2m1x2: the Blackwell arch-specific targets), E2m1x2 gives
// byte `pair`'s two codes (low nibble first) as an exact F16 pair (every
// E2M1 value is one). decoders.cuh's Fp4Pairs takes it (F7f round 5): the
// arithmetic decode above spent 10 instructions an element, the SASS
// showed, and the vector kernels' issue slots, not only their bytes, set
// their time.
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM101_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define LLMP_PRECISION_E2M1_CVT 1
__device__ __forceinline__ __half2 E2m1x2(std::uint32_t pair) {
  unsigned int packed = 0;
  asm("{ .reg .b8 lo, hi; mov.b16 {lo, hi}, %1; cvt.rn.f16x2.e2m1x2 %0, lo; }"
      : "=r"(packed)
      : "h"(static_cast<unsigned short>(pair & 0xFFU)));
  __half2_raw raw{};
  raw.x = static_cast<unsigned short>(packed & 0xFFFFU);
  raw.y = static_cast<unsigned short>(packed >> 16U);
  return __half2(raw);
}
#endif

__device__ __forceinline__ float E4m3(std::uint32_t bits) {
  const std::uint32_t mag = bits & 0x7FU;
  if (mag == 0x7FU) {
    return Nan();
  }
  const std::uint32_t e = mag >> 3U;
  const std::uint32_t m = mag & 7U;
  // Normal: 2^(e - 7) (1 + m / 8), F32 exponent e + 120; subnormal m · 2^-9.
  const float v = e != 0 ? __uint_as_float(((e + 120U) << 23U) | (m << 20U))
                         : static_cast<float>(m) * 0.001953125f;
  return (bits & 0x80U) != 0 ? -v : v;
}

// NVFP4's block scale, UE4M3 (format::ScaleCode::kUe4m3): E4M3's value for
// 0x00-0x7E, NaN for 0x7F and every byte with bit 7 set (no sign), as the
// CPU reference (kernels/reference/decode.h Ue4m3ToF32).
// Branch-free (the decode templates decode a scale a segment): the NaN
// codes multiply the decoded magnitude by NaN, the others by one (exact).
// E4m3 above keeps its branching form for the FP8 element decodes (F7f
// round 8: a branch-free E4m3 cost Qwen3.8 27B FP8 decode at C4).
__device__ __forceinline__ float Ue4m3(std::uint32_t bits) {
  const std::uint32_t u = bits & 0xFFU;
  const std::uint32_t e = (u >> 3U) & 15U;
  const std::uint32_t m = u & 7U;
  const std::uint32_t normal = ((e + 120U) << 23U) | (m << 20U);
  const std::uint32_t subnormal = __float_as_uint(static_cast<float>(m) * 0.001953125f);
  return __uint_as_float(e != 0 ? normal : subnormal) * (u >= 0x7FU ? Nan() : 1.0f);
}

__device__ __forceinline__ float E8m0(std::uint32_t bits) {
  if (bits == 0xFFU) {
    return Nan();
  }
  return bits != 0 ? __uint_as_float(bits << 23U) : __uint_as_float(0x00400000U);  // 2^-127
}

// Preserve the packed hardware conversion used by the tuned GEMV.
__device__ __forceinline__ float2 E4m3x2(std::uint16_t pair) {
  const __half2_raw raw = __nv_cvt_fp8x2_to_halfraw2(pair, __NV_E4M3);
  return __half22float2(__half2(raw));
}
}  // namespace llmp::kernels::precision
#endif
