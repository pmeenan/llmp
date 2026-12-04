// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// One block of 32 F32 values quantized exactly as GGML's reference
// quantizers do it (quantize_row_q8_0_ref and quantize_row_q4_0_ref,
// ggml-quants.c at the pin; kernels/reference EncodeRows): the same
// comparisons in the same order, and each arithmetic step an IEEE
// operation rounded to nearest, written as an intrinsic so that no unit
// flag (-use_fast_math's approximate division, -fmad's contraction) changes
// it. Only a unit built with -ftz flushes subnormal operands and results
// (kv_quant.h). The callers own the block's placement.

#ifndef LLMP_KERNELS_GGML_KV_QUANT_CUH_
#define LLMP_KERNELS_GGML_KV_QUANT_CUH_

#include <cstdint>

#include "common.cuh"

namespace llmp::kernels::ggml::kv {

inline constexpr int kBlockValues = 32;
static_assert(QK8_0 == kBlockValues && QK4_0 == kBlockValues);

// quantize_row_q8_0_ref: d = amax / 127, codes round(x / d), half-away.
__device__ __forceinline__ block_q8_0 QuantizeQ8_0(const float (&x)[kBlockValues]) {
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < kBlockValues; ++j) {
    const float v = fabsf(x[j]);
    amax = amax > v ? amax : v;  // MAX(amax, fabsf(v))
  }
  const float d = __fdiv_rn(amax, 127.0f);
  const float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
  block_q8_0 y;
  y.d = __float2half_rn(d);
#pragma unroll
  for (int j = 0; j < kBlockValues; ++j) {
    y.qs[j] = static_cast<int8_t>(roundf(__fmul_rn(x[j], id)));
  }
  return y;
}

// quantize_row_q4_0_ref: the value of largest magnitude (the first among
// equals) over -8 as the scale, codes min(15, trunc(x / d + 8.5)), value j
// in byte j's low nibble and value j + 16 in its high one.
__device__ __forceinline__ block_q4_0 QuantizeQ4_0(const float (&x)[kBlockValues]) {
  float amax = 0.0f;
  float vmax = 0.0f;
#pragma unroll
  for (int j = 0; j < kBlockValues; ++j) {
    const float v = x[j];
    if (amax < fabsf(v)) {
      amax = fabsf(v);
      vmax = v;
    }
  }
  const float d = __fdiv_rn(vmax, -8.0f);
  const float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
  block_q4_0 y;
  y.d = __float2half_rn(d);
#pragma unroll
  for (int j = 0; j < kBlockValues / 2; ++j) {
    const float x0 = __fmul_rn(x[j], id);
    const float x1 = __fmul_rn(x[(kBlockValues / 2) + j], id);
    const int xi0 = min(15, static_cast<int>(static_cast<int8_t>(__fadd_rn(x0, 8.5f))));
    const int xi1 = min(15, static_cast<int>(static_cast<int8_t>(__fadd_rn(x1, 8.5f))));
    y.qs[j] = static_cast<uint8_t>(xi0 | (xi1 << 4));
  }
  return y;
}

// The encoding's block bytes at `destination` (2-byte aligned, the blocks'
// alignment).
__device__ __forceinline__ void StoreBlock(ggml_type type, const float (&x)[kBlockValues],
                                           char* destination) {
  if (type == GGML_TYPE_Q8_0) {
    *reinterpret_cast<block_q8_0*>(destination) = QuantizeQ8_0(x);
  } else {
    *reinterpret_cast<block_q4_0*>(destination) = QuantizeQ4_0(x);
  }
}

// Warp-level (32 lanes = 1 block of 32 values) exact IEEE quantization into
// Q8_0: coalesced 128-byte load by caller, butterfly max-abs reduction, exact
// __fdiv_rn/__fmul_rn/roundf arithmetic, and coalesced 2-byte-aligned writes.
__device__ __forceinline__ void StoreQ8_0Warp(float x_val, char* destination, int lane) {
  float amax = fabsf(x_val);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_xor_sync(0xFFFFFFFFU, amax, offset);
    amax = amax > other ? amax : other;
  }
  const float d = __fdiv_rn(amax, 127.0f);
  const float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
  const uint32_t q = static_cast<uint8_t>(static_cast<int8_t>(roundf(__fmul_rn(x_val, id))));
  const uint32_t q_even = __shfl_sync(0xFFFFFFFFU, q, lane * 2);
  const uint32_t q_odd = __shfl_sync(0xFFFFFFFFU, q, lane * 2 + 1);
  if (lane == 0) {
    *reinterpret_cast<__half*>(destination) = __float2half_rn(d);
  }
  if (lane < 16) {
    reinterpret_cast<uint16_t*>(destination + 2)[lane] =
        static_cast<uint16_t>(q_even | (q_odd << 8));
  }
}

// Warp-level (32 lanes = 1 block of 32 values) exact IEEE quantization into
// Q4_0: preserves exact first-index tie-breaking on equal magnitudes and
// positive-zero scale on all-zero blocks, matching QuantizeQ4_0 byte for byte.
__device__ __forceinline__ void StoreQ4_0Warp(float x_val, char* destination, int lane) {
  float amax = fabsf(x_val);
  float vmax = x_val;
  int best = lane;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other_a = __shfl_xor_sync(0xFFFFFFFFU, amax, offset);
    const float other_v = __shfl_xor_sync(0xFFFFFFFFU, vmax, offset);
    const int other_b = __shfl_xor_sync(0xFFFFFFFFU, best, offset);
    if (other_a > amax || (other_a == amax && other_b < best)) {
      amax = other_a;
      vmax = other_v;
      best = other_b;
    }
  }
  if (amax == 0.0f) {
    vmax = 0.0f;
  }
  const float d = __fdiv_rn(vmax, -8.0f);
  const float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
  const float scaled = __fmul_rn(x_val, id);
  const int xi = min(15, static_cast<int>(static_cast<int8_t>(__fadd_rn(scaled, 8.5f))));
  const int xi_hi = __shfl_down_sync(0xFFFFFFFFU, xi, 16);
  const uint32_t byte_val = static_cast<uint8_t>(xi | (xi_hi << 4));
  const uint32_t b_even = __shfl_sync(0xFFFFFFFFU, byte_val, lane * 2);
  const uint32_t b_odd = __shfl_sync(0xFFFFFFFFU, byte_val, lane * 2 + 1);
  if (lane == 0) {
    *reinterpret_cast<__half*>(destination) = __float2half_rn(d);
  }
  if (lane < 8) {
    reinterpret_cast<uint16_t*>(destination + 2)[lane] =
        static_cast<uint16_t>(b_even | (b_odd << 8));
  }
}

__device__ __forceinline__ void StoreBlockWarp(ggml_type type, float x_val, char* destination,
                                               int lane) {
  if (type == GGML_TYPE_Q8_0) {
    StoreQ8_0Warp(x_val, destination, lane);
  } else {
    StoreQ4_0Warp(x_val, destination, lane);
  }
}

}  // namespace llmp::kernels::ggml::kv

#endif  // LLMP_KERNELS_GGML_KV_QUANT_CUH_
