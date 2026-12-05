// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// The locked GGML rms_norm's per-thread sums of squares (norm.cu,
// rms_norm_f32 and rms_norm_f32_dispatch at llama.cpp v0.9.0), for the
// fused kernels that reproduce its arithmetic bit for bit (llmp_fused.cu,
// hc_norm.cu, qhead.cu). Since v0.8.0 (623c16393) a row whose length is a
// multiple of 4, with 16-byte aligned operands, takes the float4 variant:
// a block of 32 to 1,024 threads sized to the row's float4 count, each
// thread summing its float4s (tid, tid + block, ...; at most four) as
// x·x + y·y + z·z + w·w added to its running sum. Any other row takes the
// scalar variant: 256 threads below 1,024 columns, 1,024 otherwise, each
// summing columns tid, tid + block, ... in order.
//
// A thread of a block with at least `block` threads computes the virtual
// thread's partial; threads past `block` contribute 0. GGML's block_reduce
// (each warp's sum through shared memory, then a warp sum of the first
// block / 32 of them, the rest 0) is then reproduced exactly by any wider
// block's two-stage warp sum: adding the zero partials changes no bit.
// Built with GGML's device flags (-use_fast_math), so the same expressions
// contract the same way.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace llmp::kernels::ggml {

struct RmsNormOrder {
  int block = 0;     // the virtual block's threads
  int vpt = 0;       // float4s a thread sums (vector variant)
  bool vec = false;  // the float4 variant
};

// rms_norm_f32_dispatch's choice for a row of n floats; `aligned` is its
// operand check (x, dst and any multiplier rows 16-byte aligned, the
// multiplier as wide as the row).
__host__ __device__ constexpr RmsNormOrder RmsNormOrderOf(std::int64_t n, bool aligned) {
  if (aligned && n > 0 && n % 4 == 0) {
    const std::int64_t n4 = n / 4;
    if (n4 <= 32) return {32, 1, true};
    if (n4 <= 128) return {128, 1, true};
    if (n4 <= 256) return {256, 1, true};
    if (n4 <= 512) return {512, 1, true};
    if (n4 <= 1024) return {1024, 1, true};
    if (n4 <= 4096) return {1024, 4, true};
    return {1024, 1, false};
  }
  return n < 1024 ? RmsNormOrder{256, 1, false} : RmsNormOrder{1024, 1, false};
}

// The float4 variant's contribution of one float4 to a thread's sum, as
// rms_norm_f32 compiles it (FMUL(y, y) -> FFMA(x, x, _) -> FFMA(z, z, _) ->
// FFMA(w, w, _) -> FADD(tmp, _)). Explicit intrinsics prevent ptxas from
// swapping x and y across fused kernels (1-ULP scale drift).
__device__ __forceinline__ float RmsNormAdd4(float tmp, const float4 v) {
  float s = __fmul_rn(v.y, v.y);
  s = __fmaf_rn(v.x, v.x, s);
  s = __fmaf_rn(v.z, v.z, s);
  s = __fmaf_rn(v.w, v.w, s);
  return __fadd_rn(tmp, s);
}

// Virtual thread `tid`'s sum of squares of the row x[0, n) under `order`.
__device__ __forceinline__ float RmsNormPartial(const float* __restrict__ x, std::int64_t n,
                                                RmsNormOrder order, int tid) {
  float tmp = 0.0f;
  if (tid >= order.block) {
    return tmp;
  }
  if (order.vec) {
    const auto* x4 = reinterpret_cast<const float4*>(x);
    const std::int64_t n4 = n / 4;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const std::int64_t i = tid + (static_cast<std::int64_t>(k) * order.block);
      if (k < order.vpt && i < n4) {
        tmp = RmsNormAdd4(tmp, x4[i]);
      }
    }
    return tmp;
  }
  for (std::int64_t col = tid; col < n; col += order.block) {
    const float xi = x[col];
    tmp += xi * xi;
  }
  return tmp;
}

// rsqrtf(sum / n + eps) as the variant compiles it (fast math): sum times the
// approximate reciprocal of n, then eps added. Whether the add is its own
// instruction or contracted into one multiply-add is ptxas's choice per
// target, so it is an architecture's property, measured per target: the
// SASS of every rms_norm_f32 instantiation at v0.9.0 on sm_121a adds eps as
// its own instruction in the float4 variant with one float4 a thread, and
// contracts it in the scalar variant and the four-float4 one; on sm_86 the
// one-float4 variant contracts too (the first differing bit at 2,560-column
// streams, the Qwen3.8 fused norm and mix tests, RE-082). Other targets are
// unmeasured and follow sm_86's contraction.
__device__ __forceinline__ float RmsNormScale(float sum, std::int64_t n, float eps,
                                              RmsNormOrder order) {
  const float inverse = 1.0f / static_cast<float>(n);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr bool kSeparateAddOneFloat4 = true;
#else
  constexpr bool kSeparateAddOneFloat4 = false;
#endif
  return rsqrtf(kSeparateAddOneFloat4 && order.vec && order.vpt == 1
                    ? __fadd_rn(__fmul_rn(sum, inverse), eps)
                    : __fmaf_rn(sum, inverse, eps));
}

}  // namespace llmp::kernels::ggml
