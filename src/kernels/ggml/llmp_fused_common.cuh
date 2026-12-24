// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Shared device/host helpers and internal launcher declarations for the split
// llmp_fused*.cu translation units.

#ifndef LLMP_KERNELS_GGML_LLMP_FUSED_COMMON_CUH_
#define LLMP_KERNELS_GGML_LLMP_FUSED_COMMON_CUH_

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <string>
#include <utility>

#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/rms_norm_order.cuh"
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {

constexpr int kThreads = 256;
constexpr int kGdnColumns = 4;        // value columns a warp of the recurrence keeps
constexpr int kNormThreads = 1024;    // rms_norm_f32's block for rows of 1,024 or more
constexpr int kMaxStreams = 8;        // scales resident per block in the small-stream schedule
constexpr int kGemvHcFoldThreads = 128;

inline std::unexpected<KernelFailure> Refused(std::string detail) {
  return std::unexpected(
      KernelFailure{.error = KernelError::kRejected, .detail = std::move(detail)});
}

inline unsigned Blocks(std::int64_t items, int threads) {
  return static_cast<unsigned>((items + threads - 1) / threads);
}

// ggml_cuda_op_rms_norm's epsilon, its node's first parameter.
inline float NormEps(const ggml_tensor* norm) {
  float eps = 0.0f;
  std::memcpy(&eps, norm->op_params, sizeof(float));
  return eps;
}

// GGML's rms_norm order for the rows of x (rms_norm_order.cuh): its float4
// variant needs x, and the multiplier the norm is fused with, 16-byte
// aligned at every stride (ggml_cuda_is_aligned).
inline RmsNormOrder NormOrder(const ggml_tensor* x, const ggml_tensor* weight) {
  return RmsNormOrderOf(x->ne[0], detail::AlignedEverywhere(x, 16) &&
                                      (weight == nullptr || detail::AlignedEverywhere(weight, 16)));
}

// GGML's op_sigmoid and ggml_cuda_op_silu_single.
static __device__ __forceinline__ float Sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static __device__ __forceinline__ float Silu(float x) { return x / (1.0f + expf(-x)); }
// scale_f32: scale · x + bias, the bias a kernel argument as there (ggml_scale's
// 0), so that it is not folded away.
static __device__ __forceinline__ float Scale(float x, float scale, float bias) {
  return scale * x + bias;
}

// GGML's warp_reduce_sum over 32 lanes.
static __device__ __forceinline__ float WarpSum(float x) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, offset, 32);
  }
  return x;
}

// rms_norm_f32's scale of a row of n floats, from a block of 1,024 threads.
static __device__ float RowScale(const float* __restrict__ x, int n, float eps, float* shared,
                                 RmsNormOrder order) {
  const int tid = static_cast<int>(threadIdx.x);
  float tmp = RmsNormPartial(x, n, order, tid);
  tmp = WarpSum(tmp);
  if (tid % 32 == 0) {
    shared[tid / 32] = tmp;
  }
  __syncthreads();
  tmp = WarpSum(shared[tid % 32]);
  __syncthreads();
  return RmsNormScale(tmp, n, eps, order);
}

static __device__ __forceinline__ float4 F16x4(uint2 raw) {
  const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

static __device__ __forceinline__ uint2 ToBf16x4(float4 v) {
  const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
  return make_uint2(*reinterpret_cast<const std::uint32_t*>(&lo),
                    *reinterpret_cast<const std::uint32_t*>(&hi));
}

static __device__ __forceinline__ uint2 ToF16x4(float4 v) {
  const __half2 lo = __floats2half2_rn(v.x, v.y);
  const __half2 hi = __floats2half2_rn(v.z, v.w);
  return make_uint2(*reinterpret_cast<const std::uint32_t*>(&lo),
                    *reinterpret_cast<const std::uint32_t*>(&hi));
}

template <typename T>
__device__ __forceinline__ T Store(float v);
template <>
__device__ __forceinline__ float Store<float>(float v) {
  return v;
}
template <>
__device__ __forceinline__ nv_bfloat16 Store<nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}
template <>
__device__ __forceinline__ __half Store<__half>(float v) {
  return __float2half_rn(v);
}

// Single-definition internal host helpers shared between llmp_fused.cu and
// llmp_fused_elem.cu (no duplicate kernel instantiations).
void LaunchBf16GemmWave(ggml_backend_cuda_context& context, std::uint64_t lt_base,
                        std::uint64_t lt_size, const void* weights_data, const void* x_data,
                        void* out_data, int n, int t, int k, bool is_f16, bool out_half);
void DequantAffineWeightToHalf(const ggml_tensor* marker, const HcAffineWeightMeta& meta, void* dst,
                               bool is_f16, cudaStream_t s);
void DequantGgmlWeightToHalf(const ggml_tensor* w, void* dst, bool is_f16, cudaStream_t s);
void LaunchHcFoldRoundWave(const float* src, void* dst, std::int64_t n, bool is_f16,
                           unsigned blocks, cudaStream_t s);
bool TryLaunchGemvBf16HcFold(const void* w_up, const void* lob, const void* xn, void* y, int t,
                              int width, int k, bool is_f16, bool rounded, cudaStream_t s);
void LaunchBf16GemmHcFoldDispatch(const void* w_up, const void* lob, const void* xn, void* y, int t,
                                  int width, int k, bool is_f16, bool rounded, bool l2_resident,
                                  bool allow_gemv, cudaStream_t s);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_LLMP_FUSED_COMMON_CUH_
