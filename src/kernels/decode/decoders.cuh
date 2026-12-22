// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The block decoders (D-108; docs/engine-components.md#weight-and-state-formats):
// one small struct per encoding and layout, which decodes a 16-value
// segment of one row of a matrix into registers. Nothing is written to
// global memory; the product templates (templates.cuh) stage what they
// decode in registers or shared memory only.
//
// Each decoder has:
//   kId                    its DecoderId (operand.h);
//   Mma                    the element the matrix templates decode it to
//                          for mma.sync: BF16 where every decoded value is
//                          exactly a BF16 (BF16 itself, NVFP4's code times
//                          its UE4M3 scale, MXFP8's E4M3 code times a power
//                          of two), which also keeps the activations'
//                          range; F16 where the weights need F16's
//                          precision (F16 itself, Q8_0's F16 d times an
//                          I8, as GGML's dequantization to F16 rounds it);
//   Load(p, row, seg, v)   values [16 seg, 16 seg + 16) of row `row` of
//                          the matrix `p`, each exactly as the CPU
//                          reference (kernels/reference/decode.h) decodes
//                          it before a tensor scale: code times block scale,
//                          one F32 rounding, which for these encodings is
//                          exact.
// The tensor scale is the templates' (RowScale), applied once per output.
//
// Element formats as the reference's: E2M1 ±{0, 0.5, 1, 1.5, 2, 3, 4, 6};
// OCP E4M3 (bias 7, subnormals, 0x7F and 0xFF NaN); NVFP4's UE4M3 scale
// (E4M3's value for 0x00-0x7E, NaN from 0x7F up: format::ScaleCode); E8M0
// 2^(x - 127), 0xFF NaN. Every Load reads only its segment's bytes: the host launch code
// (products.cc) checks each part's extent and alignment before a launch.

#ifndef LLMP_KERNELS_DECODE_DECODERS_CUH_
#define LLMP_KERNELS_DECODE_DECODERS_CUH_

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

#include "kernels/decode/operand.h"
#include "kernels/device/float_formats.cuh"

namespace llmp::kernels::decode {

using Values = float[kSegment];

using precision::E2m1;
using precision::E4m3;
using precision::E8m0;
using precision::Nan;
using precision::Ue4m3;

__device__ __forceinline__ std::uint32_t Byte(const std::uint8_t* p) { return __ldg(p); }

// Blackwell (sm_120+) cold-weight streaming loads (L1::no_allocate.L2::evict_first.L2::256B)
// to prevent large (> 4 MiB) weight matrices from evicting hot activations / KV / GDN
// state from GB10's 24 MiB L2. Falls back to __ldg on older architectures.
struct alignas(32) StreamVec256 {
  std::uint32_t v0, v1, v2, v3, v4, v5, v6, v7;
};

__device__ __forceinline__ StreamVec256 LoadStream256(const void* ptr) {
  StreamVec256 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  asm volatile(
      "ld.global.L1::no_allocate.L2::evict_first.L2::256B.v8.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(out.v0), "=r"(out.v1), "=r"(out.v2), "=r"(out.v3), "=r"(out.v4), "=r"(out.v5),
        "=r"(out.v6), "=r"(out.v7)
      : "l"(ptr));
#else
  const auto* p = reinterpret_cast<const uint4*>(ptr);
  const uint4 a = __ldg(p);
  const uint4 b = __ldg(p + 1);
  out.v0 = a.x;
  out.v1 = a.y;
  out.v2 = a.z;
  out.v3 = a.w;
  out.v4 = b.x;
  out.v5 = b.y;
  out.v6 = b.z;
  out.v7 = b.w;
#endif
  return out;
}

__device__ __forceinline__ uint4 LoadStream128(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint4 out;
  asm volatile("ld.global.cs.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
               : "l"(ptr));
  return out;
#else
  return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ uint2 LoadStream64(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint2 out;
  asm volatile("ld.global.cs.L2::256B.v2.b32 {%0, %1}, [%2];"
               : "=r"(out.x), "=r"(out.y)
               : "l"(ptr));
  return out;
#else
  return __ldg(reinterpret_cast<const uint2*>(ptr));
#endif
}

__device__ __forceinline__ std::uint32_t LoadStream8(const std::uint8_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint32_t out;
  asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(out) : "l"(ptr));
  return out;
#else
  return __ldg(ptr);
#endif
}

// Eight E2M1 codes, two a byte (value 2i in byte i's low nibble), times s.
// F16Scale=true is exact for UE4M3 (NVFP4) block scales; E8M0 (MXFP4) scales
// span 2^-127..2^+127 and must multiply in F32 (F16Scale=false) to avoid F16
// overflow (>= 2^14 -> Inf) and underflow (< 2^-22 -> 0).
template <bool F16Scale = true>
__device__ __forceinline__ void Fp4Pairs(std::uint32_t lo, std::uint32_t hi, float s, Values& v) {
#if defined(LLMP_PRECISION_E2M1_CVT)
  if constexpr (F16Scale) {
    // s is a UE4M3 block scale: exact in F16, and its product with an E2M1
    // value has at most 6 significant bits between 2^-10 and 2,880, so the
    // F16 products are exact and widen to the same F32 bits as E2m1(code) * s
    // (a NaN scale stays NaN). Three instructions an element with the FMA.
    const __half2 s2 = __float2half2_rn(s);
    const auto two = [&](std::uint32_t word, int i, float& first, float& second) {
      const float2 f = __half22float2(__hmul2(precision::E2m1x2((word >> (8 * i)) & 0xFFU), s2));
      first = f.x;
      second = f.y;
    };
#pragma unroll
    for (int i = 0; i < 4; ++i) two(lo, i, v[2 * i], v[(2 * i) + 1]);
#pragma unroll
    for (int i = 0; i < 4; ++i) two(hi, i, v[8 + (2 * i)], v[8 + (2 * i) + 1]);
  } else {
    const auto two = [&](std::uint32_t word, int i, float& first, float& second) {
      const float2 f = __half22float2(precision::E2m1x2((word >> (8 * i)) & 0xFFU));
      first = f.x * s;
      second = f.y * s;
    };
#pragma unroll
    for (int i = 0; i < 4; ++i) two(lo, i, v[2 * i], v[(2 * i) + 1]);
#pragma unroll
    for (int i = 0; i < 4; ++i) two(hi, i, v[8 + (2 * i)], v[8 + (2 * i) + 1]);
  }
#else
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t b = (lo >> (8 * i)) & 0xFFU;
    v[2 * i] = E2m1(b & 15U) * s;
    v[(2 * i) + 1] = E2m1(b >> 4U) * s;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t b = (hi >> (8 * i)) & 0xFFU;
    v[8 + (2 * i)] = E2m1(b & 15U) * s;
    v[8 + (2 * i) + 1] = E2m1(b >> 4U) * s;
  }
#endif
}

struct Bf16Dense {
  static constexpr DecoderId kId = DecoderId::kBf16Dense;
  using Mma = __nv_bfloat16;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const std::uint8_t* ptr = p.data + (row * p.row_bytes) + (seg * 32U);
    std::uint32_t w[8];
    if (((reinterpret_cast<std::uintptr_t>(p.data) | p.row_bytes) & 31U) == 0U &&
        (static_cast<std::uint64_t>(p.rows) * p.row_bytes) > (4ULL << 20)) {
      const StreamVec256 u = LoadStream256(ptr);
      w[0] = u.v0;
      w[1] = u.v1;
      w[2] = u.v2;
      w[3] = u.v3;
      w[4] = u.v4;
      w[5] = u.v5;
      w[6] = u.v6;
      w[7] = u.v7;
    } else {
      const auto* src = reinterpret_cast<const uint4*>(ptr);
      const uint4 a = __ldg(src);
      const uint4 b = __ldg(src + 1);
      w[0] = a.x;
      w[1] = a.y;
      w[2] = a.z;
      w[3] = a.w;
      w[4] = b.x;
      w[5] = b.y;
      w[6] = b.z;
      w[7] = b.w;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[2 * i] = __uint_as_float(w[i] << 16U);
      v[(2 * i) + 1] = __uint_as_float(w[i] & 0xFFFF0000U);
    }
  }
};

struct F16Dense {
  static constexpr DecoderId kId = DecoderId::kF16Dense;
  using Mma = __half;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const std::uint8_t* ptr = p.data + (row * p.row_bytes) + (seg * 32U);
    std::uint32_t w[8];
    if (((reinterpret_cast<std::uintptr_t>(p.data) | p.row_bytes) & 31U) == 0U &&
        (static_cast<std::uint64_t>(p.rows) * p.row_bytes) > (4ULL << 20)) {
      const StreamVec256 u = LoadStream256(ptr);
      w[0] = u.v0;
      w[1] = u.v1;
      w[2] = u.v2;
      w[3] = u.v3;
      w[4] = u.v4;
      w[5] = u.v5;
      w[6] = u.v6;
      w[7] = u.v7;
    } else {
      const auto* src = reinterpret_cast<const uint4*>(ptr);
      const uint4 a = __ldg(src);
      const uint4 b = __ldg(src + 1);
      w[0] = a.x;
      w[1] = a.y;
      w[2] = a.z;
      w[3] = a.w;
      w[4] = b.x;
      w[5] = b.y;
      w[6] = b.z;
      w[7] = b.w;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[2 * i] = __half2float(__ushort_as_half(static_cast<unsigned short>(w[i] & 0xFFFFU)));
      v[(2 * i) + 1] = __half2float(__ushort_as_half(static_cast<unsigned short>(w[i] >> 16U)));
    }
  }
};

// block_q8_0: d (F16), then 32 I8; a segment is half a block. Blocks are
// 34 bytes, so only two-byte loads are aligned.
struct Q8_0Blocks {
  static constexpr DecoderId kId = DecoderId::kQ8_0Blocks;
  using Mma = __half;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const std::uint8_t* block =
        p.data + (row * p.row_bytes) + (static_cast<std::uint64_t>(seg / 2U) * kQ8_0BlockBytes);
    const auto* half = reinterpret_cast<const unsigned short*>(block);
    const float d = __half2float(__ushort_as_half(__ldg(half)));
    const auto* q = reinterpret_cast<const unsigned short*>(block + 2 + ((seg & 1U) * 16U));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint32_t pair = __ldg(q + i);
      v[2 * i] = d * static_cast<float>(static_cast<std::int8_t>(pair & 0xFFU));
      v[(2 * i) + 1] = d * static_cast<float>(static_cast<std::int8_t>(pair >> 8U));
    }
  }
};

// block_q8_1: d (F16), s (F16 sum), then 32 I8; a segment is half a block.
// Blocks are 36 bytes, so four-byte loads are aligned.
struct Q8_1Blocks {
  static constexpr DecoderId kId = DecoderId::kQ8_1Blocks;
  using Mma = __half;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const std::uint8_t* block =
        p.data + (row * p.row_bytes) + (static_cast<std::uint64_t>(seg / 2U) * kQ8_1BlockBytes);
    const auto* half = reinterpret_cast<const unsigned short*>(block);
    const float d = __half2float(__ushort_as_half(__ldg(half)));
    const auto* q = reinterpret_cast<const unsigned short*>(block + 4 + ((seg & 1U) * 16U));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint32_t pair = __ldg(q + i);
      v[2 * i] = d * static_cast<float>(static_cast<std::int8_t>(pair & 0xFFU));
      v[(2 * i) + 1] = d * static_cast<float>(static_cast<std::int8_t>(pair >> 8U));
    }
  }
};

// block_q8_K: d (F32), 256 I8 quants, 16 I16 bsums (292 bytes); a segment is
// 1/16 of a block. F32 arithmetic trait omits MMA.
struct Q8_KBlocks {
  static constexpr DecoderId kId = DecoderId::kQ8_KBlocks;
  using Mma = float;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const std::uint8_t* block =
        p.data + (row * p.row_bytes) + (static_cast<std::uint64_t>(seg / 16U) * kQ8_KBlockBytes);
    const float d = __ldg(reinterpret_cast<const float*>(block));
    const auto* q = reinterpret_cast<const unsigned short*>(block + 4 + ((seg % 16U) * 16U));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint32_t pair = __ldg(q + i);
      v[2 * i] = d * static_cast<float>(static_cast<std::int8_t>(pair & 0xFFU));
      v[(2 * i) + 1] = d * static_cast<float>(static_cast<std::int8_t>(pair >> 8U));
    }
  }
};

// NVFP4 codes as rows of K / 2 bytes (kSplit's and the atoms' codes part):
// segment `seg` is 8 bytes, its scale block `seg`.
template <bool F16Scale = true>
__device__ __forceinline__ void Nvfp4Codes(const Operand& p, std::uint32_t row, std::uint32_t seg,
                                           float s, Values& v) {
  const uint2 c = __ldg(reinterpret_cast<const uint2*>(p.data + (row * p.row_bytes) + (seg * 8U)));
  Fp4Pairs<F16Scale>(c.x, c.y, s, v);
}

__device__ __forceinline__ float DecoderRowScale(const Operand& p, std::uint32_t row) {
  if (p.tensor_scale == nullptr) return 1.0f;
  return p.rows_per_scale > 0U ? __ldg(p.tensor_scale + (row / p.rows_per_scale))
                               : __ldg(p.tensor_scale);
}

__device__ __forceinline__ void ApplyRowScale(const Operand& p, std::uint32_t row, Values& v) {
  if (p.tensor_scale == nullptr) return;
  const float ts = DecoderRowScale(p, row);
#pragma unroll
  for (int i = 0; i < static_cast<int>(kSegment); ++i) {
    v[i] = __fmul_rn(v[i], ts);
  }
}

struct Nvfp4Split {
  static constexpr DecoderId kId = DecoderId::kNvfp4Split;
  static constexpr bool kPreScaledRowScale = true;
  using Mma = __nv_bfloat16;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const float s =
        Ue4m3(Byte(p.scales + (row * static_cast<std::uint64_t>(p.k / kNvfp4Block)) + seg));
    Nvfp4Codes(p, row, seg, s, v);
    ApplyRowScale(p, row, v);
  }
};

struct Nvfp4Atoms {
  static constexpr DecoderId kId = DecoderId::kNvfp4Atoms;
  static constexpr bool kPreScaledRowScale = true;
  using Mma = __nv_bfloat16;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const float s = Ue4m3(Byte(p.scales + AtomOffset(row, seg, p.k / kNvfp4Block)));
    Nvfp4Codes(p, row, seg, s, v);
    ApplyRowScale(p, row, v);
  }
};

// Each row: its K / 2 code bytes, then its K / 16 scales. A row's bytes
// (9K / 16) need not be aligned beyond one byte.
struct Nvfp4Interleaved {
  static constexpr DecoderId kId = DecoderId::kNvfp4Interleaved;
  static constexpr bool kPreScaledRowScale = true;
  using Mma = __nv_bfloat16;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const std::uint8_t* base = p.data + (row * p.row_bytes);
    const float s = Ue4m3(Byte(base + (p.k / 2U) + seg));
    const std::uint8_t* c = base + (seg * 8U);
    const std::uint32_t lo =
        Byte(c) | (Byte(c + 1) << 8U) | (Byte(c + 2) << 16U) | (Byte(c + 3) << 24U);
    const std::uint32_t hi =
        Byte(c + 4) | (Byte(c + 5) << 8U) | (Byte(c + 6) << 16U) | (Byte(c + 7) << 24U);
    Fp4Pairs(lo, hi, s, v);
    ApplyRowScale(p, row, v);
  }
};

// block_nvfp4: 64 values, four UE4M3 scales, then 32 bytes, byte j of a
// 16-value sub-block holding values j (low nibble) and j + 8 (high). A
// segment is a sub-block; blocks are 36 bytes, so four-byte loads align.
struct Nvfp4GgmlBlocks {
  static constexpr DecoderId kId = DecoderId::kNvfp4GgmlBlocks;
  static constexpr bool kPreScaledRowScale = true;
  using Mma = __nv_bfloat16;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const std::uint8_t* block = p.data + (row * p.row_bytes) +
                                (static_cast<std::uint64_t>(seg / 4U) * kGgmlNvfp4BlockBytes);
    const std::uint32_t sub = seg & 3U;
    const std::uint32_t sb = Byte(block + sub);
    const auto* c = reinterpret_cast<const std::uint32_t*>(block + 4 + (sub * 8U));
    const std::uint32_t w[2] = {__ldg(c), __ldg(c + 1)};
#if defined(LLMP_PRECISION_E2M1_CVT)
    // Fp4Pairs' exact F16 products (the same F32 bits as E2m1(code) * s),
    // byte j's pair landing at j and j + 8 (Q35-C9). Hardware FP8->F16 for
    // valid UE4M3 scales (bit 7 == 0) avoids 10+ bit-manipulation ops per seg.
    __half2 s2;
    if ((sb & 0x80U) == 0U) {
      const __half_raw sh = __nv_cvt_fp8_to_halfraw(static_cast<unsigned char>(sb), __NV_E4M3);
      s2 = __half2(__half2_raw{sh.x, sh.x});
    } else {
      s2 = __float2half2_rn(Ue4m3(sb));
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 f =
          __half22float2(__hmul2(precision::E2m1x2((w[j / 4] >> (8 * (j % 4))) & 0xFFU), s2));
      v[j] = f.x;
      v[j + 8] = f.y;
    }
#else
    const float s = Ue4m3(sb);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const std::uint32_t b = (w[j / 4] >> (8 * (j % 4))) & 0xFFU;
      v[j] = E2m1(b & 15U) * s;
      v[j + 8] = E2m1(b >> 4U) * s;
    }
#endif
    ApplyRowScale(p, row, v);
  }
};

__device__ __forceinline__ uint4 Load16(const void* ptr) {
  return __ldg(reinterpret_cast<const uint4*>(ptr));
}

__device__ __forceinline__ void UnpackE4m3x4Raw(std::uint32_t w, float* out) {
  const float2 lo = precision::E4m3x2(static_cast<std::uint16_t>(w & 0xFFFFU));
  const float2 hi = precision::E4m3x2(static_cast<std::uint16_t>(w >> 16U));
  out[0] = lo.x;
  out[1] = lo.y;
  out[2] = hi.x;
  out[3] = hi.y;
}

__device__ __forceinline__ void UnpackE4m3x4(std::uint32_t w, float s, float* out) {
  const float2 lo = precision::E4m3x2(static_cast<std::uint16_t>(w & 0xFFFFU));
  const float2 hi = precision::E4m3x2(static_cast<std::uint16_t>(w >> 16U));
  out[0] = lo.x * s;
  out[1] = lo.y * s;
  out[2] = hi.x * s;
  out[3] = hi.y * s;
}

// MXFP8 codes as rows of K bytes: segment `seg` is 16 bytes, half of scale
// block seg / 2.
__device__ __forceinline__ void Mxfp8Codes(const Operand& p, std::uint32_t row, std::uint32_t seg,
                                           float s, Values& v) {
  const uint4 c = __ldg(reinterpret_cast<const uint4*>(p.data + (row * p.row_bytes) + (seg * 16U)));
  UnpackE4m3x4(c.x, s, &v[0]);
  UnpackE4m3x4(c.y, s, &v[4]);
  UnpackE4m3x4(c.z, s, &v[8]);
  UnpackE4m3x4(c.w, s, &v[12]);
}

struct Mxfp8Split {
  static constexpr DecoderId kId = DecoderId::kMxfp8Split;
  using Mma = __nv_bfloat16;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const float s =
        E8m0(Byte(p.scales + (row * static_cast<std::uint64_t>(p.k / kMxfp8Block)) + (seg / 2U)));
    Mxfp8Codes(p, row, seg, s, v);
  }
};

struct Mxfp8Atoms {
  static constexpr DecoderId kId = DecoderId::kMxfp8Atoms;
  using Mma = __nv_bfloat16;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const float s = E8m0(Byte(p.scales + AtomOffset(row, seg / 2U, p.k / kMxfp8Block)));
    Mxfp8Codes(p, row, seg, s, v);
  }
};

// E4M3 codes [k, n] and F32 block scales [grid_cols, grid_rows, stacked]
// (Layout::kSplit, Encoding::kFp8Scaled).
struct Fp8ScaledSplit {
  static constexpr DecoderId kId = DecoderId::kFp8ScaledSplit;
  using Mma = __nv_bfloat16;

  __device__ __forceinline__ static void Load(const Operand& p, std::uint32_t row,
                                              std::uint32_t seg, Values& v) {
    const uint4 raw = Load16(p.data + static_cast<std::uint64_t>(row) * p.k +
                             static_cast<std::uint64_t>(seg) * kSegment);
    const std::uint32_t per_projection = p.rows_per_scale;
    const std::uint32_t block_rows = p.scale_row_bytes;
    const std::uint32_t block_cols = p.pad;
    if (per_projection == block_rows && block_cols >= p.k) {
      const std::uint32_t projection = row < per_projection ? 0U : (row / per_projection);
      const float s = __ldg(reinterpret_cast<const float*>(p.scales) + projection);
      UnpackE4m3x4(raw.x, s, &v[0]);
      UnpackE4m3x4(raw.y, s, &v[4]);
      UnpackE4m3x4(raw.z, s, &v[8]);
      UnpackE4m3x4(raw.w, s, &v[12]);
      return;
    }
    if (block_rows == 128U && block_cols == 128U && (per_projection & 127U) == 0U &&
        (p.k & 127U) == 0U) {
      const std::uint32_t grid_cols = p.k >> 7U;
      const std::uint32_t grid_row = row >> 7U;
      const float s =
          __ldg(reinterpret_cast<const float*>(p.scales) +
                (static_cast<std::uint64_t>(grid_row) * grid_cols) + ((seg * kSegment) >> 7U));
      UnpackE4m3x4(raw.x, s, &v[0]);
      UnpackE4m3x4(raw.y, s, &v[4]);
      UnpackE4m3x4(raw.z, s, &v[8]);
      UnpackE4m3x4(raw.w, s, &v[12]);
      return;
    }
    const std::uint32_t projection = row < per_projection ? 0U : (row / per_projection);
    const std::uint32_t local_row = row - (projection * per_projection);
    const std::uint32_t grid_rows =
        (per_projection / block_rows) + (per_projection % block_rows != 0U);
    const std::uint32_t grid_cols = (p.k / block_cols) + (p.k % block_cols != 0U);
    const std::uint32_t grid_row = projection * grid_rows + (local_row / block_rows);
    const float* row_scales =
        reinterpret_cast<const float*>(p.scales) + static_cast<std::uint64_t>(grid_row) * grid_cols;
    const std::uint32_t col0 = seg * kSegment;
    if ((block_cols & (kSegment - 1U)) == 0U) {
      const float s = __ldg(row_scales + (col0 / block_cols));
      UnpackE4m3x4(raw.x, s, &v[0]);
      UnpackE4m3x4(raw.y, s, &v[4]);
      UnpackE4m3x4(raw.z, s, &v[8]);
      UnpackE4m3x4(raw.w, s, &v[12]);
    } else {
      UnpackE4m3x4(raw.x, 1.0f, &v[0]);
      UnpackE4m3x4(raw.y, 1.0f, &v[4]);
      UnpackE4m3x4(raw.z, 1.0f, &v[8]);
      UnpackE4m3x4(raw.w, 1.0f, &v[12]);
#pragma unroll
      for (std::uint32_t i = 0; i < kSegment; ++i) {
        v[i] *= __ldg(row_scales + ((col0 + i) / block_cols));
      }
    }
  }
};

// MXFP4 uses the same adjacent E2M1 nibbles as NVFP4 and one E8M0
// scale per 32 values; each 16-value segment uses half of that block.
struct Mxfp4Split {
  static constexpr DecoderId kId = DecoderId::kMxfp4Split;
  using Mma = __nv_bfloat16;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const float s = E8m0(Byte(p.scales + row * static_cast<std::uint64_t>(p.k / 32U) + seg / 2U));
    Nvfp4Codes<false>(p, row, seg, s, v);
  }
};
struct Mxfp4Atoms {
  static constexpr DecoderId kId = DecoderId::kMxfp4Atoms;
  using Mma = __nv_bfloat16;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const float s = E8m0(Byte(p.scales + AtomOffset(row, seg / 2U, p.k / 32U)));
    Nvfp4Codes<false>(p, row, seg, s, v);
  }
};

// Affine integer quantization: unsigned codes q (2, 3, 4, 5, 6, or 8 bits) per
// row, scale s and bias b (or zero point z) per group of `group` values along a
// row. Each 16-value segment lies entirely within one group g = (seg * 16) /
// group. Arithmetic matches kernels/reference/decode.h:
// s * q + b (std::fma) or s * (q - z).
struct AffineSplit {
  static constexpr DecoderId kId = DecoderId::kAffineSplit;
  using Mma = __nv_bfloat16;

  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const std::uint32_t g = (seg * kSegment) / p.group;
    const std::uint64_t scale_row_offset = row * static_cast<std::uint64_t>(p.scale_row_bytes);

    float s = 0.0f;
    const std::uint8_t scale_elem = p.scale_type & kAffineScaleElement;
    if (scale_elem == 3U) {
      s = __ldg(reinterpret_cast<const float*>(p.scales + scale_row_offset + (g * 4U)));
    } else if (scale_elem == 2U) {
      const auto u =
          __ldg(reinterpret_cast<const unsigned short*>(p.scales + scale_row_offset + (g * 2U)));
      s = __uint_as_float(static_cast<std::uint32_t>(u) << 16U);
    } else {
      const auto u =
          __ldg(reinterpret_cast<const unsigned short*>(p.scales + scale_row_offset + (g * 2U)));
      s = __half2float(__ushort_as_half(u));
    }

    const bool zero_point = (p.scale_type & kAffineZeroPoint) != 0;
    const bool fractional_offset = (p.scale_type & kAffineFractionalOffset) != 0;
    const bool signed_codes = (p.scale_type & kAffineSignedCodes) != 0;
    std::int32_t z = 0;
    float b = 0.0f;
    if (zero_point) {
      if (p.biases == nullptr) {
        z = static_cast<std::int32_t>(1U << (p.bits - 1U));
      } else {
        const std::uint64_t groups = p.k / p.group;
        const std::uint64_t zero_row = ((groups * p.bits) + 7) / 8;
        const std::uint8_t* z_base = p.biases + (row * zero_row);
        if (p.bits == 4) {
          const std::uint32_t zb = Byte(z_base + (g / 2U));
          z = static_cast<std::int32_t>((g & 1U) != 0 ? (zb >> 4U) & 15U : (zb & 15U));
        } else if (p.bits == 8) {
          z = static_cast<std::int32_t>(Byte(z_base + g));
        } else {
          const std::uint64_t bit = static_cast<std::uint64_t>(g) * p.bits;
          const std::uint64_t byte_at = bit >> 3U;
          const std::uint32_t sh = static_cast<std::uint32_t>(bit & 7U);
          std::uint32_t raw = Byte(z_base + byte_at) >> sh;
          if (sh + p.bits > 8U) {
            raw |= Byte(z_base + byte_at + 1U) << (8U - sh);
          }
          z = static_cast<std::int32_t>(raw & ((1U << p.bits) - 1U));
        }
      }
    } else if (p.biases != nullptr) {
      if (scale_elem == 3U) {
        b = __ldg(reinterpret_cast<const float*>(p.biases + scale_row_offset + (g * 4U)));
      } else if (scale_elem == 2U) {
        const auto u =
            __ldg(reinterpret_cast<const unsigned short*>(p.biases + scale_row_offset + (g * 2U)));
        b = __uint_as_float(static_cast<std::uint32_t>(u) << 16U);
      } else {
        const auto u =
            __ldg(reinterpret_cast<const unsigned short*>(p.biases + scale_row_offset + (g * 2U)));
        b = __half2float(__ushort_as_half(u));
      }
    }

    if (p.bits == 4) {
      const auto* src = p.data + (row * p.row_bytes) + (seg * 8U);
      const uint2 c = __ldg(reinterpret_cast<const uint2*>(src));
      if (zero_point) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::uint32_t pair = (c.x >> (8 * i)) & 0xFFU;
          v[2 * i] = s * static_cast<float>(static_cast<std::int32_t>(pair & 15U) - z);
          v[(2 * i) + 1] = s * static_cast<float>(static_cast<std::int32_t>(pair >> 4U) - z);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::uint32_t pair = (c.y >> (8 * i)) & 0xFFU;
          v[8 + (2 * i)] = s * static_cast<float>(static_cast<std::int32_t>(pair & 15U) - z);
          v[8 + (2 * i) + 1] = s * static_cast<float>(static_cast<std::int32_t>(pair >> 4U) - z);
        }
      } else if (fractional_offset) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::uint32_t pair = (c.x >> (8 * i)) & 0xFFU;
          v[2 * i] = (static_cast<float>(pair & 15U) + b) * s;
          v[(2 * i) + 1] = (static_cast<float>(pair >> 4U) + b) * s;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::uint32_t pair = (c.y >> (8 * i)) & 0xFFU;
          v[8 + (2 * i)] = (static_cast<float>(pair & 15U) + b) * s;
          v[8 + (2 * i) + 1] = (static_cast<float>(pair >> 4U) + b) * s;
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::uint32_t pair = (c.x >> (8 * i)) & 0xFFU;
          v[2 * i] = fmaf(s, static_cast<float>(pair & 15U), b);
          v[(2 * i) + 1] = fmaf(s, static_cast<float>(pair >> 4U), b);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::uint32_t pair = (c.y >> (8 * i)) & 0xFFU;
          v[8 + (2 * i)] = fmaf(s, static_cast<float>(pair & 15U), b);
          v[8 + (2 * i) + 1] = fmaf(s, static_cast<float>(pair >> 4U), b);
        }
      }
    } else if (p.bits == 8) {
      const auto* src = p.data + (row * p.row_bytes) + (seg * 16U);
      const uint4 c = __ldg(reinterpret_cast<const uint4*>(src));
      const std::uint32_t w[4] = {c.x, c.y, c.z, c.w};
      if (signed_codes) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const auto code = static_cast<std::int8_t>((w[i / 4] >> (8 * (i % 4))) & 0xFFU);
          v[i] = s * static_cast<float>(code);
        }
      } else if (zero_point) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const std::uint32_t code = (w[i / 4] >> (8 * (i % 4))) & 0xFFU;
          v[i] = s * static_cast<float>(static_cast<std::int32_t>(code) - z);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const std::uint32_t code = (w[i / 4] >> (8 * (i % 4))) & 0xFFU;
          v[i] = fmaf(s, static_cast<float>(code), b);
        }
      }
    } else {
      // General packed little-endian bit stream (2, 3, 5, 6 bits): 16 codes
      // occupy 2 * bits bytes (always 2-byte aligned, at most 12 bytes).
      const std::uint32_t bits = p.bits;
      const auto* src = reinterpret_cast<const unsigned short*>(
          p.data + (row * p.row_bytes) + (static_cast<std::uint64_t>(seg) * 2U * bits));
      std::uint32_t w[4] = {0U, 0U, 0U, 0U};
      for (std::uint32_t i = 0; i < bits; ++i) {
        const std::uint32_t h = __ldg(src + i);
        w[i >> 1U] |= h << ((i & 1U) * 16U);
      }
      const std::uint32_t mask = (1U << bits) - 1U;
      if (zero_point) {
#pragma unroll
        for (std::uint32_t i = 0; i < 16U; ++i) {
          const std::uint32_t bit = i * bits;
          const std::uint32_t wi = bit >> 5U;
          const std::uint32_t sh = bit & 31U;
          std::uint32_t raw = w[wi] >> sh;
          if (sh + bits > 32U) {
            raw |= w[wi + 1U] << (32U - sh);
          }
          const std::uint32_t code = raw & mask;
          v[i] = s * static_cast<float>(static_cast<std::int32_t>(code) - z);
        }
      } else {
#pragma unroll
        for (std::uint32_t i = 0; i < 16U; ++i) {
          const std::uint32_t bit = i * bits;
          const std::uint32_t wi = bit >> 5U;
          const std::uint32_t sh = bit & 31U;
          std::uint32_t raw = w[wi] >> sh;
          if (sh + bits > 32U) {
            raw |= w[wi + 1U] << (32U - sh);
          }
          const std::uint32_t code = raw & mask;
          v[i] = fmaf(s, static_cast<float>(code), b);
        }
      }
    }
  }
};

// The same values for a model that computes in F16 (AWQ's checkpoints,
// any `torch_dtype` float16 model: Operand::scale_type's kAffineF16Tiles):
// the tile products round inputs and decoded weights to F16, as the model's
// own arithmetic does, rather than to BF16. Its range is the model's.
struct AffineSplitF16 : AffineSplit {
  using Mma = __half;
};

// AffineSplit's values over format::Layout::kPermutedSplit (act-order GPTQ and
// compressed-tensors, D-133): the stored codes are AffineSplit's, column i
// multiplying input input_order[i], which the templates read through
// PermutedInput (templates.cuh).
struct AffinePermuted : AffineSplit {
  static constexpr DecoderId kId = DecoderId::kAffinePermuted;
  static constexpr bool kPermutedInput = true;
};

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_DECODERS_CUH_
