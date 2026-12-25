// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <expected>
#include <string>
#include <type_traits>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/device/mxfp8_cutlass.h"
#include "kernels/device/mxfp8_quant.cuh"
#include "kernels/ggml/hc_sinkhorn.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/sinkhorn_corridor.h"

namespace llmp::kernels::ggml {
namespace {

constexpr int kCorridorMixes = static_cast<int>(kSinkhornCorridorMixes);
constexpr int kPartialsStride = kCorridorMixes + 1;  // [0..23]=mixes, [24]=ss_h
constexpr int kPrefillThreads = 256;
constexpr int kDecodeMixThreads = 256;
constexpr int kDecodePreThreads = 256;
constexpr int kDecodeMaxBatch = 8;
constexpr int kDecodeTileW = 128;

const ggml_cuda_device_info::cuda_device_info& Device(const LaunchContext& launch) {
  return ggml_cuda_info().devices[launch.device()];
}

int QueryL2CacheBytes(int device) {
  static std::atomic<int> cache[64]{};
  if (device >= 0 && device < 64) {
    const int cached = cache[device].load(std::memory_order_relaxed);
    if (cached > 0) return cached;
  }
  int l2_bytes = 0;
  if (cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device) != cudaSuccess ||
      l2_bytes <= 0) {
    l2_bytes = 0;
  }
  if (device >= 0 && device < 64 && l2_bytes > 0) {
    cache[device].store(l2_bytes, std::memory_order_relaxed);
  }
  return l2_bytes;
}

__device__ __forceinline__ void PrefetchL2(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("prefetch.global.L2 [%0];" : : "l"(ptr));
#else
  (void)ptr;
#endif
}

template <typename T>
__device__ __forceinline__ float4 LoadY4(const T* ptr);

template <>
__device__ __forceinline__ float4 LoadY4<float>(const float* ptr) {
  return *reinterpret_cast<const float4*>(ptr);
}

template <>
__device__ __forceinline__ float4 LoadY4<__half>(const __half* ptr) {
  const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
  const __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
  const __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
  const float2 f0 = __half22float2(h0);
  const float2 f1 = __half22float2(h1);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <typename T>
__device__ __forceinline__ float4 LoadY4Stream(const T* ptr);

template <>
__device__ __forceinline__ float4 LoadY4Stream<float>(const float* ptr) {
  return __ldcs(reinterpret_cast<const float4*>(ptr));
}

template <>
__device__ __forceinline__ float4 LoadY4Stream<__half>(const __half* ptr) {
  const uint2 raw = __ldcs(reinterpret_cast<const uint2*>(ptr));
  const __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
  const __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
  const float2 f0 = __half22float2(h0);
  const float2 f1 = __half22float2(h1);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <typename HT>
__device__ __forceinline__ float4 LoadH4(const HT* ptr);

template <>
__device__ __forceinline__ float4 LoadH4<float>(const float* ptr) {
  return *reinterpret_cast<const float4*>(ptr);
}

template <>
__device__ __forceinline__ float4 LoadH4<__nv_bfloat16>(const __nv_bfloat16* ptr) {
  const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
  const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
  const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
  const float2 f0 = __bfloat1622float2(b0);
  const float2 f1 = __bfloat1622float2(b1);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <typename HT>
__device__ __forceinline__ float4 LoadH4Stream(const HT* ptr);

template <>
__device__ __forceinline__ float4 LoadH4Stream<float>(const float* ptr) {
  return __ldcs(reinterpret_cast<const float4*>(ptr));
}

template <>
__device__ __forceinline__ float4 LoadH4Stream<__nv_bfloat16>(const __nv_bfloat16* ptr) {
  const uint2 raw = __ldcs(reinterpret_cast<const uint2*>(ptr));
  const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
  const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
  const float2 f0 = __bfloat1622float2(b0);
  const float2 f1 = __bfloat1622float2(b1);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <typename HT>
__device__ __forceinline__ void StoreH4(HT* dst, float4 v);

template <>
__device__ __forceinline__ void StoreH4<float>(float* dst, float4 v) {
  *reinterpret_cast<float4*>(dst) = v;
}

template <>
__device__ __forceinline__ void StoreH4<__nv_bfloat16>(__nv_bfloat16* dst, float4 v) {
  const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x, v.y));
  const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z, v.w));
  uint2 raw;
  raw.x = *reinterpret_cast<const unsigned int*>(&b0);
  raw.y = *reinterpret_cast<const unsigned int*>(&b1);
  *reinterpret_cast<uint2*>(dst) = raw;
}

template <typename HT>
__device__ __forceinline__ void StoreHScalar(HT* dst, float v);

template <>
__device__ __forceinline__ void StoreHScalar<float>(float* dst, float v) {
  *dst = v;
}

template <>
__device__ __forceinline__ void StoreHScalar<__nv_bfloat16>(__nv_bfloat16* dst, float v) {
  *dst = __float2bfloat16_rn(v);
}

template <typename OutT>
__device__ __forceinline__ void StoreOut4(OutT* dst, float4 v, bool streaming);

template <>
__device__ __forceinline__ void StoreOut4<float>(float* dst, float4 v, bool streaming) {
  auto* dst4 = reinterpret_cast<float4*>(dst);
  if (streaming) {
    __stcs(dst4, v);
  } else {
    *dst4 = v;
  }
}

template <>
__device__ __forceinline__ void StoreOut4<__half>(__half* dst, float4 v, bool streaming) {
  const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
  const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
  uint2 raw;
  raw.x = *reinterpret_cast<const unsigned int*>(&h0);
  raw.y = *reinterpret_cast<const unsigned int*>(&h1);
  auto* dst2 = reinterpret_cast<uint2*>(dst);
  if (streaming) {
    __stcs(dst2, raw);
  } else {
    *dst2 = raw;
  }
}

template <typename OutT>
__device__ __forceinline__ void StoreOutScalar(OutT* dst, float v);

template <>
__device__ __forceinline__ void StoreOutScalar<float>(float* dst, float v) {
  *dst = v;
}

template <>
__device__ __forceinline__ void StoreOutScalar<__half>(__half* dst, float v) {
  *dst = __float2half_rn(v);
}

template <int kNormMode>
__device__ __forceinline__ void StoreNormOut4(float* f32_dst, __half* f16_dst, float4 v,
                                              bool streaming) {
  if constexpr (kNormMode == 0 || kNormMode == 2 || kNormMode == 4 || kNormMode == 6) {
    StoreOut4<float>(f32_dst, v, streaming);
  }
  if constexpr (kNormMode == 1 || kNormMode == 2 || kNormMode == 5 || kNormMode == 6) {
    StoreOut4<__half>(f16_dst, v, streaming);
  }
}

template <int kNormMode>
__device__ __forceinline__ void StoreNormMxfp8(std::uint8_t* mxfp8_codes,
                                               std::uint8_t* mxfp8_scales, std::int64_t tok, int d4,
                                               int width, float4 v, bool streaming,
                                               bool mxfp8_from_f16) {
  if constexpr (kNormMode >= 3) {
    if (mxfp8_from_f16) {
      const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
      const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
      const float2 f0 = __half22float2(h0);
      const float2 f1 = __half22float2(h1);
      v = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
    const std::uint32_t e = device::mxfp8::ScaleCode(amax);
    const float inverse = device::mxfp8::InverseScale(e);
    const std::uint32_t packed = device::mxfp8::Pack4(v.x, v.y, v.z, v.w, inverse);
    const std::int64_t elem_off =
        (tok * static_cast<std::int64_t>(width)) + (static_cast<std::int64_t>(d4) * 4);
    auto* code_dst = reinterpret_cast<std::uint32_t*>(mxfp8_codes + elem_off);
    if (streaming) {
      __stcs(code_dst, packed);
    } else {
      *code_dst = packed;
    }
    const std::uint32_t e1 = __shfl_down_sync(0xFFFFFFFFU, e, 8);
    const std::uint32_t e2 = __shfl_down_sync(0xFFFFFFFFU, e, 16);
    const std::uint32_t e3 = __shfl_down_sync(0xFFFFFFFFU, e, 24);
    if ((threadIdx.x & 31U) == 0U) {
      const std::uint32_t packed_scales = e | (e1 << 8U) | (e2 << 16U) | (e3 << 24U);
      const std::uint64_t b_idx = static_cast<std::uint64_t>(d4) >> 3U;
      const std::uint64_t at = device::mxfp8::SfOffset(static_cast<std::uint64_t>(tok), b_idx,
                                                       static_cast<std::uint64_t>(width >> 5));
      *reinterpret_cast<std::uint32_t*>(mxfp8_scales + at) = packed_scales;
    }
  }
}

template <int kNormMode>
__device__ __forceinline__ void StoreNormOutScalar(float* f32_dst, __half* f16_dst, float v) {
  if constexpr (kNormMode != 1) {
    StoreOutScalar<float>(f32_dst, v);
  }
  if constexpr (kNormMode != 0) {
    StoreOutScalar<__half>(f16_dst, v);
  }
}

bool AlignedPtr(const void* ptr, std::uintptr_t alignment) {
  return (reinterpret_cast<std::uintptr_t>(ptr) % alignment) == 0;
}

__device__ __forceinline__ float ToFloat(float v) { return v; }
__device__ __forceinline__ float ToFloat(__half v) { return __half2float(v); }
__device__ __forceinline__ float ToFloat(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename WeightT>
__device__ __forceinline__ float4 LoadWeight4(const WeightT* ptr);

template <>
__device__ __forceinline__ float4 LoadWeight4<float>(const float* ptr) {
  return *reinterpret_cast<const float4*>(ptr);
}

template <>
__device__ __forceinline__ float4 LoadWeight4<__half>(const __half* ptr) {
  const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
  const __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
  const __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
  const float2 f0 = __half22float2(h0);
  const float2 f1 = __half22float2(h1);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <>
__device__ __forceinline__ float4 LoadWeight4<__nv_bfloat16>(const __nv_bfloat16* ptr) {
  const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
  const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
  const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
  const float2 f0 = __bfloat1622float2(b0);
  const float2 f1 = __bfloat1622float2(b1);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float Dot4(float4 a, float x0, float x1, float x2, float x3) {
  return fmaf(a.x, x0, fmaf(a.y, x1, fmaf(a.z, x2, a.w * x3)));
}

__device__ __forceinline__ float SumSq4(float4 v) {
  return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
}

__device__ __forceinline__ float WarpReduceSum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xFFFFFFFFU, val, offset);
  }
  return val;
}

template <int kThreads>
__device__ __forceinline__ float BlockReduceSum(float val, float* warp_smem) {
  constexpr int kWarps = kThreads / 32;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  val = WarpReduceSum(val);
  if (lane == 0) {
    warp_smem[warp_id] = val;
  }
  __syncthreads();
  if (warp_id == 0) {
    float s = (lane < kWarps) ? warp_smem[lane] : 0.0F;
    s = WarpReduceSum(s);
    if (lane == 0) {
      warp_smem[0] = s;
    }
  }
  __syncthreads();
  return warp_smem[0];
}

__device__ __forceinline__ void SinkhornWarp(const float* mixes, float inv_rms, const float* scale,
                                             const float* base, float hc_eps, int iterations,
                                             float* pre_out, float* post_out, float* comb_out) {
  const int lane = threadIdx.x & 31;
  const float scale_pre = scale[0];
  const float scale_post = scale[1];
  const float scale_comb = scale[2];

  if (lane < 4) {
    const float z = mixes[lane] * inv_rms * scale_pre + base[lane];
    pre_out[lane] = (1.0F / (1.0F + expf(-z))) + hc_eps;
  } else if (lane < 8) {
    const int s = lane - 4;
    const float z = mixes[4 + s] * inv_rms * scale_post + base[4 + s];
    post_out[s] = 2.0F / (1.0F + expf(-z));
  }

  const float v = (lane < 16) ? (mixes[8 + lane] * inv_rms * scale_comb + base[8 + lane]) : 0.0F;
  float mx = v;
  mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFU, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFU, mx, 2));
  const float e = (lane < 16) ? expf(v - mx) : 0.0F;
  float sum = e;
  sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 1);
  sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 2);
  float c = (lane < 16) ? ((isfinite(mx) && sum > 0.0F ? (e / sum) : 0.0F) + hc_eps) : 0.0F;

  auto norm_cols = [&]() {
    float cs = c;
    cs += __shfl_xor_sync(0xFFFFFFFFU, cs, 4);
    cs += __shfl_xor_sync(0xFFFFFFFFU, cs, 8);
    c = (lane < 16) ? (c / (cs + hc_eps)) : 0.0F;
  };
  auto norm_rows = [&]() {
    float rs = c;
    rs += __shfl_xor_sync(0xFFFFFFFFU, rs, 1);
    rs += __shfl_xor_sync(0xFFFFFFFFU, rs, 2);
    c = (lane < 16) ? (c / (rs + hc_eps)) : 0.0F;
  };

  norm_cols();
  for (int iter = 1; iter < iterations; ++iter) {
    norm_rows();
    norm_cols();
  }
  if (lane < 16) {
    comb_out[lane] = c;
  }
}

__device__ __forceinline__ void LoadScaleAndBase(const float* scale, const float* base,
                                                 float* scale_smem, float* base_smem) {
  if (threadIdx.x < 3) scale_smem[threadIdx.x] = scale[threadIdx.x];
  if (threadIdx.x < kCorridorMixes) base_smem[threadIdx.x] = base[threadIdx.x];
}

// ---------------------------------------------------------------- Vectorized float4 Prefill Kernel

// One CTA processes a strip of kStrip tokens across tiles of 128 or 256 features.
// Shared staging ho[4][kStrip][4][kTileW4] keeps SMEM banks conflict-free.
template <typename WeightT, typename YT, typename HInT, typename HOutT, int kNormMode,
          bool kHasPost, int kStrip>
__global__ __launch_bounds__(kPrefillThreads) void CorridorPrefillVec4Kernel(
    const YT* y_ptr, const void* y_add_ptr, bool y_add_f16, const HInT* residual_ptr,
    const float* post_in_ptr, const float* comb_in_ptr, const WeightT* fn_ptr,
    const float* scale_ptr, const float* base_ptr, const float* norm_ptr, HOutT* h_out_ptr,
    float* stream_normed_f32_ptr, __half* stream_normed_f16_ptr, std::uint8_t* mxfp8_codes_ptr,
    std::uint8_t* mxfp8_scales_ptr, float* post_out_ptr, float* comb_out_ptr, int width, int tokens,
    std::int64_t post_nb1, std::int64_t comb_nb1, std::int64_t comb_nb2, float rms_eps,
    float hc_eps, int iterations, bool stream_norm_st, bool mxfp8_from_f16) {
  ggml_cuda_pdl_sync();
  const YT* GGML_CUDA_RESTRICT y = y_ptr;
  const void* GGML_CUDA_RESTRICT y_add = y_add_ptr;
  const HInT* GGML_CUDA_RESTRICT residual = residual_ptr;
  const float* GGML_CUDA_RESTRICT post_in = post_in_ptr;
  const float* GGML_CUDA_RESTRICT comb_in = comb_in_ptr;
  const WeightT* GGML_CUDA_RESTRICT fn = fn_ptr;
  const float* GGML_CUDA_RESTRICT scale = scale_ptr;
  const float* GGML_CUDA_RESTRICT base = base_ptr;
  const float* GGML_CUDA_RESTRICT norm = norm_ptr;
  HOutT* GGML_CUDA_RESTRICT h_out = h_out_ptr;
  float* GGML_CUDA_RESTRICT stream_normed_f32 = stream_normed_f32_ptr;
  __half* GGML_CUDA_RESTRICT stream_normed_f16 = stream_normed_f16_ptr;
  std::uint8_t* GGML_CUDA_RESTRICT mxfp8_codes = mxfp8_codes_ptr;
  std::uint8_t* GGML_CUDA_RESTRICT mxfp8_scales = mxfp8_scales_ptr;
  float* GGML_CUDA_RESTRICT post_out = post_out_ptr;
  float* GGML_CUDA_RESTRICT comb_out = comb_out_ptr;
  constexpr int kTileW4 = (kStrip == 4) ? 64 : 32;  // 16 KiB (kStrip=4,8) or 32 KiB (kStrip=16)
  constexpr int kSubTiles = kTileW4 / 32;
  static_assert(kStrip == 4 || kStrip == 8 || kStrip == 16);
  static_assert(kPrefillThreads == 256);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int width4 = width >> 2;
  const std::int64_t w64 = width;

  __shared__ float ho[4][kStrip][4][kTileW4];
  __shared__ float mixes[kStrip][kCorridorMixes];
  __shared__ float ss_h[kStrip];
  __shared__ float tok_ss_half[kStrip][2];
  __shared__ float pre_s[kStrip][4];
  __shared__ float post_in_s[kStrip][4];
  __shared__ float comb_in_s[kStrip][16];
  __shared__ float scale_s[3];
  __shared__ float base_s[kCorridorMixes];
  __shared__ float warp_ss_multi[kStrip][8];
  __shared__ float inv_rms_s[kStrip];

  LoadScaleAndBase(scale, base, scale_s, base_s);
  using HSrcT = std::conditional_t<kHasPost, HOutT, HInT>;
  const HSrcT* h_src = nullptr;
  if constexpr (kHasPost) {
    h_src = h_out;
  } else {
    h_src = residual;
  }
  const auto* norm4 = reinterpret_cast<const float4*>(norm);
  __syncthreads();

  const int t_stride = static_cast<int>(gridDim.x) * kStrip;
  for (int t_base = static_cast<int>(blockIdx.x) * kStrip; t_base < tokens; t_base += t_stride) {
    const int m = min(kStrip, tokens - t_base);
    if constexpr (kHasPost) {
      if (tid < m * 4) {
        const int b = tid >> 2;
        const int s = tid & 3;
        post_in_s[b][s] = post_in[static_cast<std::int64_t>(t_base + b) * post_nb1 + s];
      }
      if (tid < m * 16) {
        const int b = tid >> 4;
        const int idx = tid & 15;
        comb_in_s[b][idx] = comb_in[static_cast<std::int64_t>(t_base + b) * comb_nb2 +
                                    (idx >> 2) * comb_nb1 + (idx & 3)];
      }
    }
    if (tid < kStrip) {
      ss_h[tid] = 0.0F;
      tok_ss_half[tid][0] = 0.0F;
      tok_ss_half[tid][1] = 0.0F;
    }
    __syncthreads();

    float acc[3][kStrip];
#pragma unroll
    for (int fi = 0; fi < 3; ++fi) {
#pragma unroll
      for (int b = 0; b < kStrip; ++b) acc[fi][b] = 0.0F;
    }
    float tok_ss0 = 0.0F;
    float tok_ss1 = 0.0F;

    const int j0 = warp_id * 3;

    for (int d4_base = 0; d4_base < width4; d4_base += kTileW4) {
      // Step A: warps load/compute H_out (for kStrip==4, 2 warps per token across 64 float4s).
      const auto load_stage = [&](int b, int col4, int d4, float& ss_acc) {
        if (d4 >= width4) return;
        const std::int64_t h_off =
            static_cast<std::int64_t>(t_base + b) * (4 * w64) + static_cast<std::int64_t>(d4) * 4;
        const HInT* r_tok = residual + h_off;
        if constexpr (kHasPost) {
          const std::int64_t y_off =
              static_cast<std::int64_t>(t_base + b) * w64 + static_cast<std::int64_t>(d4) * 4;
          float4 yv = LoadY4Stream(y + y_off);
          if (y_add != nullptr) {
            const float4 y2 = y_add_f16 ? LoadY4Stream(static_cast<const __half*>(y_add) + y_off)
                                        : LoadY4Stream(static_cast<const float*>(y_add) + y_off);
            yv.x += y2.x;
            yv.y += y2.y;
            yv.z += y2.z;
            yv.w += y2.w;
          }
          const float4 h0 = LoadH4Stream(r_tok);
          const float4 h1 = LoadH4Stream(r_tok + w64);
          const float4 h2 = LoadH4Stream(r_tok + 2 * w64);
          const float4 h3 = LoadH4Stream(r_tok + 3 * w64);
          HOutT* o_tok = h_out + h_off;
          auto mix4 = [&](int dst) {
            const float p = post_in_s[b][dst];
            const float c0 = comb_in_s[b][dst];
            const float c1 = comb_in_s[b][dst + 4];
            const float c2 = comb_in_s[b][dst + 8];
            const float c3 = comb_in_s[b][dst + 12];
            return make_float4(
                fmaf(yv.x, p, fmaf(h0.x, c0, fmaf(h1.x, c1, fmaf(h2.x, c2, h3.x * c3)))),
                fmaf(yv.y, p, fmaf(h0.y, c0, fmaf(h1.y, c1, fmaf(h2.y, c2, h3.y * c3)))),
                fmaf(yv.z, p, fmaf(h0.z, c0, fmaf(h1.z, c1, fmaf(h2.z, c2, h3.z * c3)))),
                fmaf(yv.w, p, fmaf(h0.w, c0, fmaf(h1.w, c1, fmaf(h2.w, c2, h3.w * c3)))));
          };
          const float4 o0 = mix4(0);
          const float4 o1 = mix4(1);
          const float4 o2 = mix4(2);
          const float4 o3 = mix4(3);
          StoreH4(o_tok, o0);
          StoreH4(o_tok + w64, o1);
          StoreH4(o_tok + 2 * w64, o2);
          StoreH4(o_tok + 3 * w64, o3);
          ho[0][b][0][col4] = o0.x;
          ho[0][b][1][col4] = o0.y;
          ho[0][b][2][col4] = o0.z;
          ho[0][b][3][col4] = o0.w;
          ho[1][b][0][col4] = o1.x;
          ho[1][b][1][col4] = o1.y;
          ho[1][b][2][col4] = o1.z;
          ho[1][b][3][col4] = o1.w;
          ho[2][b][0][col4] = o2.x;
          ho[2][b][1][col4] = o2.y;
          ho[2][b][2][col4] = o2.z;
          ho[2][b][3][col4] = o2.w;
          ho[3][b][0][col4] = o3.x;
          ho[3][b][1][col4] = o3.y;
          ho[3][b][2][col4] = o3.z;
          ho[3][b][3][col4] = o3.w;
          ss_acc += SumSq4(o0) + SumSq4(o1) + SumSq4(o2) + SumSq4(o3);
        } else {
          const float4 h0 = LoadH4(r_tok);
          const float4 h1 = LoadH4(r_tok + w64);
          const float4 h2 = LoadH4(r_tok + 2 * w64);
          const float4 h3 = LoadH4(r_tok + 3 * w64);
          ho[0][b][0][col4] = h0.x;
          ho[0][b][1][col4] = h0.y;
          ho[0][b][2][col4] = h0.z;
          ho[0][b][3][col4] = h0.w;
          ho[1][b][0][col4] = h1.x;
          ho[1][b][1][col4] = h1.y;
          ho[1][b][2][col4] = h1.z;
          ho[1][b][3][col4] = h1.w;
          ho[2][b][0][col4] = h2.x;
          ho[2][b][1][col4] = h2.y;
          ho[2][b][2][col4] = h2.z;
          ho[2][b][3][col4] = h2.w;
          ho[3][b][0][col4] = h3.x;
          ho[3][b][1][col4] = h3.y;
          ho[3][b][2][col4] = h3.z;
          ho[3][b][3][col4] = h3.w;
          ss_acc += SumSq4(h0) + SumSq4(h1) + SumSq4(h2) + SumSq4(h3);
        }
      };

      if constexpr (kStrip == 4) {
        const int tok = warp_id >> 1;
        const int col4 = ((warp_id & 1) * 32) + lane;
        if (tok < m) load_stage(tok, col4, d4_base + col4, tok_ss0);
      } else {
        const int d4 = d4_base + lane;
        if (warp_id < m) load_stage(warp_id, lane, d4, tok_ss0);
        if constexpr (kStrip == 16) {
          if (warp_id + 8 < m) load_stage(warp_id + 8, lane, d4, tok_ss1);
        }
      }
      __syncthreads();

      // Step B: 8 warps x 3 filters each, single 128-bit weight load per stream across kStrip
      // tokens.
      for (int sub = 0; sub < kSubTiles; ++sub) {
        const int col4 = sub * 32 + lane;
        const int d4 = d4_base + col4;
        if (d4 < width4) {
          const std::int64_t col = static_cast<std::int64_t>(d4) * 4;
          const WeightT* fn0 = fn + static_cast<std::int64_t>(j0) * (4 * w64) + col;
          const WeightT* fn1 = fn0 + 4 * w64;
          const WeightT* fn2 = fn1 + 4 * w64;
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float4 w0 = LoadWeight4<WeightT>(fn0 + s * w64);
            const float4 w1 = LoadWeight4<WeightT>(fn1 + s * w64);
            const float4 w2 = LoadWeight4<WeightT>(fn2 + s * w64);
            if (m == kStrip) {
#pragma unroll
              for (int b = 0; b < kStrip; ++b) {
                const float x0 = ho[s][b][0][col4];
                const float x1 = ho[s][b][1][col4];
                const float x2 = ho[s][b][2][col4];
                const float x3 = ho[s][b][3][col4];
                acc[0][b] += Dot4(w0, x0, x1, x2, x3);
                acc[1][b] += Dot4(w1, x0, x1, x2, x3);
                acc[2][b] += Dot4(w2, x0, x1, x2, x3);
              }
            } else {
              for (int b = 0; b < m; ++b) {
                const float x0 = ho[s][b][0][col4];
                const float x1 = ho[s][b][1][col4];
                const float x2 = ho[s][b][2][col4];
                const float x3 = ho[s][b][3][col4];
                acc[0][b] += Dot4(w0, x0, x1, x2, x3);
                acc[1][b] += Dot4(w1, x0, x1, x2, x3);
                acc[2][b] += Dot4(w2, x0, x1, x2, x3);
              }
            }
          }
        }
      }
      __syncthreads();
    }

    tok_ss0 = WarpReduceSum(tok_ss0);
    if constexpr (kStrip == 4) {
      if (lane == 0 && (warp_id >> 1) < m) tok_ss_half[warp_id >> 1][warp_id & 1] = tok_ss0;
    } else {
      if (lane == 0 && warp_id < m) ss_h[warp_id] = tok_ss0;
      if constexpr (kStrip == 16) {
        tok_ss1 = WarpReduceSum(tok_ss1);
        if (lane == 0 && warp_id + 8 < m) ss_h[warp_id + 8] = tok_ss1;
      }
    }

#pragma unroll
    for (int fi = 0; fi < 3; ++fi) {
#pragma unroll
      for (int b = 0; b < kStrip; ++b) {
        const float red = WarpReduceSum(acc[fi][b]);
        if (lane == 0 && b < m) {
          mixes[b][j0 + fi] = red;
        }
      }
    }
    __syncthreads();

    // Step C: Sinkhorn (up to 8 warps in parallel; 2 rounds for kStrip==16).
    if (warp_id < m) {
      const int b = warp_id;
      const float ss_tok = (kStrip == 4) ? (tok_ss_half[b][0] + tok_ss_half[b][1]) : ss_h[b];
      const float inv_rms = rsqrtf(ss_tok / static_cast<float>(4 * w64) + rms_eps);
      SinkhornWarp(mixes[b], inv_rms, scale_s, base_s, hc_eps, iterations, pre_s[b],
                   post_out + static_cast<std::int64_t>(t_base + b) * 4,
                   comb_out + static_cast<std::int64_t>(t_base + b) * 16);
    }
    if constexpr (kStrip == 16) {
      if (warp_id + 8 < m) {
        const int b = warp_id + 8;
        const float inv_rms = rsqrtf(ss_h[b] / static_cast<float>(4 * w64) + rms_eps);
        SinkhornWarp(mixes[b], inv_rms, scale_s, base_s, hc_eps, iterations, pre_s[b],
                     post_out + static_cast<std::int64_t>(t_base + b) * 4,
                     comb_out + static_cast<std::int64_t>(t_base + b) * 16);
      }
    }
    __syncthreads();

    // Step D: float4 vectorized HcPre + RmsNorm(W) * norm with single multi-token BlockReduce.
    constexpr bool kHasF32Norm =
        (kNormMode == 0 || kNormMode == 2 || kNormMode == 4 || kNormMode == 6);
    constexpr bool kHasF16Norm =
        (kNormMode == 1 || kNormMode == 2 || kNormMode == 5 || kNormMode == 6);
    auto store_out4 = [&](std::int64_t tok, int d4, float4 v) {
      const std::int64_t elem_off = tok * w64 + static_cast<std::int64_t>(d4) * 4;
      float* f32_dst = kHasF32Norm ? (stream_normed_f32 + elem_off) : nullptr;
      __half* f16_dst = kHasF16Norm ? (stream_normed_f16 + elem_off) : nullptr;
      StoreNormOut4<kNormMode>(f32_dst, f16_dst, v, stream_norm_st);
      StoreNormMxfp8<kNormMode>(mxfp8_codes, mxfp8_scales, tok, d4, width, v, stream_norm_st,
                                mxfp8_from_f16);
    };
    auto reduce_multi_ss = [&](float* ss_f) {
      for (int b = 0; b < m; ++b) {
        const float ws = WarpReduceSum(ss_f[b]);
        if (lane == 0) warp_ss_multi[b][warp_id] = ws;
      }
      __syncthreads();
      if (warp_id < m) {
        float s = (lane < 8) ? warp_ss_multi[warp_id][lane] : 0.0F;
        s = WarpReduceSum(s);
        if (lane == 0) inv_rms_s[warp_id] = rsqrtf(s / static_cast<float>(width) + rms_eps);
      }
      if constexpr (kStrip == 16) {
        if (warp_id + 8 < m) {
          float s = (lane < 8) ? warp_ss_multi[warp_id + 8][lane] : 0.0F;
          s = WarpReduceSum(s);
          if (lane == 0) inv_rms_s[warp_id + 8] = rsqrtf(s / static_cast<float>(width) + rms_eps);
        }
      }
      __syncthreads();
    };

    auto run_two_pass_d = [&]() {
      float ss_f[kStrip]{};
      for (int b = 0; b < m; ++b) {
        const float p0 = pre_s[b][0];
        const float p1 = pre_s[b][1];
        const float p2 = pre_s[b][2];
        const float p3 = pre_s[b][3];
        const HSrcT* h_tok = h_src + static_cast<std::int64_t>(t_base + b) * (4 * w64);
        float* out_f32 = kHasF32Norm
                             ? (stream_normed_f32 + static_cast<std::int64_t>(t_base + b) * w64)
                             : nullptr;
        for (int d4 = tid; d4 < width4; d4 += kPrefillThreads) {
          const std::int64_t off = static_cast<std::int64_t>(d4) * 4;
          const float4 h0 = LoadH4Stream(h_tok + off);
          const float4 h1 = LoadH4Stream(h_tok + off + w64);
          const float4 h2 = LoadH4Stream(h_tok + off + 2 * w64);
          const float4 h3 = LoadH4Stream(h_tok + off + 3 * w64);
          const float4 v = make_float4(fmaf(p0, h0.x, fmaf(p1, h1.x, fmaf(p2, h2.x, p3 * h3.x))),
                                       fmaf(p0, h0.y, fmaf(p1, h1.y, fmaf(p2, h2.y, p3 * h3.y))),
                                       fmaf(p0, h0.z, fmaf(p1, h1.z, fmaf(p2, h2.z, p3 * h3.z))),
                                       fmaf(p0, h0.w, fmaf(p1, h1.w, fmaf(p2, h2.w, p3 * h3.w))));
          if constexpr (kHasF32Norm) {
            reinterpret_cast<float4*>(out_f32)[d4] = v;
          }
          ss_f[b] += SumSq4(v);
        }
      }
      reduce_multi_ss(ss_f);
      for (int b = 0; b < m; ++b) {
        const float inv_rms_f = inv_rms_s[b];
        const HSrcT* h_tok = h_src + static_cast<std::int64_t>(t_base + b) * (4 * w64);
        float* out_f32 = kHasF32Norm
                             ? (stream_normed_f32 + static_cast<std::int64_t>(t_base + b) * w64)
                             : nullptr;
        const float p0 = pre_s[b][0];
        const float p1 = pre_s[b][1];
        const float p2 = pre_s[b][2];
        const float p3 = pre_s[b][3];
        for (int d4 = tid; d4 < width4; d4 += kPrefillThreads) {
          float4 fv{};
          if constexpr (kHasF32Norm) {
            fv = reinterpret_cast<float4*>(out_f32)[d4];
          } else {
            const std::int64_t off = static_cast<std::int64_t>(d4) * 4;
            const float4 h0 = LoadH4(h_tok + off);
            const float4 h1 = LoadH4(h_tok + off + w64);
            const float4 h2 = LoadH4(h_tok + off + 2 * w64);
            const float4 h3 = LoadH4(h_tok + off + 3 * w64);
            fv = make_float4(fmaf(p0, h0.x, fmaf(p1, h1.x, fmaf(p2, h2.x, p3 * h3.x))),
                             fmaf(p0, h0.y, fmaf(p1, h1.y, fmaf(p2, h2.y, p3 * h3.y))),
                             fmaf(p0, h0.z, fmaf(p1, h1.z, fmaf(p2, h2.z, p3 * h3.z))),
                             fmaf(p0, h0.w, fmaf(p1, h1.w, fmaf(p2, h2.w, p3 * h3.w))));
          }
          const float4 nv = norm4[d4];
          store_out4(static_cast<std::int64_t>(t_base + b), d4,
                     make_float4(fv.x * inv_rms_f * nv.x, fv.y * inv_rms_f * nv.y,
                                 fv.z * inv_rms_f * nv.z, fv.w * inv_rms_f * nv.w));
        }
      }
    };

    constexpr int kFRegCols = 4;
    if (width4 <= kPrefillThreads * kFRegCols) {
      float4 f_reg[kFRegCols];
      for (int b = 0; b < m; ++b) {
        const float p0 = pre_s[b][0];
        const float p1 = pre_s[b][1];
        const float p2 = pre_s[b][2];
        const float p3 = pre_s[b][3];
        const HSrcT* h_tok = h_src + static_cast<std::int64_t>(t_base + b) * (4 * w64);
        float ss_f = 0.0F;
#pragma unroll
        for (int it = 0; it < kFRegCols; ++it) {
          const int d4 = tid + it * kPrefillThreads;
          if (d4 < width4) {
            const std::int64_t off = static_cast<std::int64_t>(d4) * 4;
            const float4 h0 = LoadH4Stream(h_tok + off);
            const float4 h1 = LoadH4Stream(h_tok + off + w64);
            const float4 h2 = LoadH4Stream(h_tok + off + 2 * w64);
            const float4 h3 = LoadH4Stream(h_tok + off + 3 * w64);
            const float4 v = make_float4(fmaf(p0, h0.x, fmaf(p1, h1.x, fmaf(p2, h2.x, p3 * h3.x))),
                                         fmaf(p0, h0.y, fmaf(p1, h1.y, fmaf(p2, h2.y, p3 * h3.y))),
                                         fmaf(p0, h0.z, fmaf(p1, h1.z, fmaf(p2, h2.z, p3 * h3.z))),
                                         fmaf(p0, h0.w, fmaf(p1, h1.w, fmaf(p2, h2.w, p3 * h3.w))));
            f_reg[it] = v;
            ss_f += SumSq4(v);
          }
        }
        const float total_ss = BlockReduceSum<kPrefillThreads>(ss_f, warp_ss_multi[b]);
        const float inv_rms_f = rsqrtf(total_ss / static_cast<float>(width) + rms_eps);
#pragma unroll
        for (int it = 0; it < kFRegCols; ++it) {
          const int d4 = tid + it * kPrefillThreads;
          if (d4 < width4) {
            const float4 fv = f_reg[it];
            const float4 nv = __ldg(&norm4[d4]);
            store_out4(static_cast<std::int64_t>(t_base + b), d4,
                       make_float4(fv.x * inv_rms_f * nv.x, fv.y * inv_rms_f * nv.y,
                                   fv.z * inv_rms_f * nv.z, fv.w * inv_rms_f * nv.w));
          }
        }
      }
    } else {
      run_two_pass_d();
    }
    __syncthreads();
  }
  if constexpr (kNormMode >= 3) {
    if (blockIdx.x == 0U) {
      const auto padded_rows =
          static_cast<int>(device::mxfp8::PaddedRows(static_cast<std::uint64_t>(tokens)));
      const int pad_rows = padded_rows - tokens;
      if (pad_rows > 0) {
        const int blocks_per_row = width >> 5;
        const int scale_words_per_row = blocks_per_row >> 2;
        const int total_words = pad_rows * scale_words_per_row;
        for (int idx = tid; idx < total_words; idx += kPrefillThreads) {
          const int r = tokens + (idx / scale_words_per_row);
          const int b4 = idx % scale_words_per_row;
          const std::uint64_t at = device::mxfp8::SfOffset(
              static_cast<std::uint64_t>(r), static_cast<std::uint64_t>(b4) * 4ULL,
              static_cast<std::uint64_t>(blocks_per_row));
          *reinterpret_cast<std::uint32_t*>(mxfp8_scales + at) = 0U;
        }
      }
    }
  }
  ggml_cuda_pdl_lc();
}

// ---------------------------------------------------------------- Scalar Fallback Prefill Kernel

template <typename WeightT, typename YT, typename HInT, typename HOutT, int kNormMode,
          bool kHasPost, int kStrip>
__global__ __launch_bounds__(kPrefillThreads) void CorridorPrefillScalarKernel(
    const YT* y_ptr, const void* y_add_ptr, bool y_add_f16, const HInT* residual_ptr,
    const float* post_in_ptr, const float* comb_in_ptr, const WeightT* fn_ptr,
    const float* scale_ptr, const float* base_ptr, const float* norm_ptr, HOutT* h_out_ptr,
    float* stream_normed_f32_ptr, __half* stream_normed_f16_ptr, float* post_out_ptr,
    float* comb_out_ptr, int width, int tokens, std::int64_t post_nb1, std::int64_t comb_nb1,
    std::int64_t comb_nb2, float rms_eps, float hc_eps, int iterations) {
  ggml_cuda_pdl_sync();
  const YT* GGML_CUDA_RESTRICT y = y_ptr;
  const void* GGML_CUDA_RESTRICT y_add = y_add_ptr;
  const HInT* GGML_CUDA_RESTRICT residual = residual_ptr;
  const float* GGML_CUDA_RESTRICT post_in = post_in_ptr;
  const float* GGML_CUDA_RESTRICT comb_in = comb_in_ptr;
  const WeightT* GGML_CUDA_RESTRICT fn = fn_ptr;
  const float* GGML_CUDA_RESTRICT scale = scale_ptr;
  const float* GGML_CUDA_RESTRICT base = base_ptr;
  const float* GGML_CUDA_RESTRICT norm = norm_ptr;
  HOutT* GGML_CUDA_RESTRICT h_out = h_out_ptr;
  float* GGML_CUDA_RESTRICT stream_normed_f32 = stream_normed_f32_ptr;
  __half* GGML_CUDA_RESTRICT stream_normed_f16 = stream_normed_f16_ptr;
  float* GGML_CUDA_RESTRICT post_out = post_out_ptr;
  float* GGML_CUDA_RESTRICT comb_out = comb_out_ptr;
  constexpr int kTileW = 128;
  static_assert(kStrip == 4 || kStrip == 8 || kStrip == 16);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  __shared__ float ho[4][kStrip][kTileW];
  __shared__ float mixes[kStrip][kCorridorMixes];
  __shared__ float ss_h[kStrip];
  __shared__ float pre_s[kStrip][4];
  __shared__ float post_in_s[kStrip][4];
  __shared__ float comb_in_s[kStrip][16];
  __shared__ float scale_s[3];
  __shared__ float base_s[kCorridorMixes];
  __shared__ float warp_scratch[8];

  LoadScaleAndBase(scale, base, scale_s, base_s);
  __syncthreads();

  const int t_stride = static_cast<int>(gridDim.x) * kStrip;
  for (int t_base = static_cast<int>(blockIdx.x) * kStrip; t_base < tokens; t_base += t_stride) {
    const int m = min(kStrip, tokens - t_base);
    if constexpr (kHasPost) {
      if (tid < m * 4) {
        const int b = tid >> 2;
        const int s = tid & 3;
        post_in_s[b][s] = post_in[static_cast<std::int64_t>(t_base + b) * post_nb1 + s];
      }
      if (tid < m * 16) {
        const int b = tid >> 4;
        const int idx = tid & 15;
        comb_in_s[b][idx] = comb_in[static_cast<std::int64_t>(t_base + b) * comb_nb2 +
                                    (idx >> 2) * comb_nb1 + (idx & 3)];
      }
    }
    if (tid < kStrip) ss_h[tid] = 0.0F;
    __syncthreads();

    float acc[3][kStrip];
#pragma unroll
    for (int fi = 0; fi < 3; ++fi) {
#pragma unroll
      for (int b = 0; b < kStrip; ++b) acc[fi][b] = 0.0F;
    }
    float tok_ss0 = 0.0F;
    float tok_ss1 = 0.0F;
    const std::int64_t w64 = width;
    const int j0 = warp_id * 3;

    for (int d_base = 0; d_base < width; d_base += kTileW) {
      const int tile_len = min(kTileW, width - d_base);
      auto load_tok = [&](int b, float& tok_ss) {
        const YT* y_tok =
            kHasPost ? (y + static_cast<std::int64_t>(t_base + b) * w64 + d_base) : nullptr;
        const HInT* r_tok = residual + static_cast<std::int64_t>(t_base + b) * (4 * w64) + d_base;
        HOutT* o_tok = kHasPost
                           ? (h_out + static_cast<std::int64_t>(t_base + b) * (4 * w64) + d_base)
                           : nullptr;
        for (int u = 0; u < 4; ++u) {
          const int d = lane + u * 32;
          if (d < tile_len) {
            if constexpr (kHasPost) {
              float yv = ToFloat(y_tok[d]);
              if (y_add != nullptr) {
                const std::int64_t y_off = static_cast<std::int64_t>(t_base + b) * w64 + d_base + d;
                yv += y_add_f16 ? __half2float(static_cast<const __half*>(y_add)[y_off])
                                : static_cast<const float*>(y_add)[y_off];
              }
              const float h0 = ToFloat(r_tok[d]);
              const float h1 = ToFloat(r_tok[d + w64]);
              const float h2 = ToFloat(r_tok[d + 2 * w64]);
              const float h3 = ToFloat(r_tok[d + 3 * w64]);
              const float o0 = yv * post_in_s[b][0] + h0 * comb_in_s[b][0] + h1 * comb_in_s[b][4] +
                               h2 * comb_in_s[b][8] + h3 * comb_in_s[b][12];
              const float o1 = yv * post_in_s[b][1] + h0 * comb_in_s[b][1] + h1 * comb_in_s[b][5] +
                               h2 * comb_in_s[b][9] + h3 * comb_in_s[b][13];
              const float o2 = yv * post_in_s[b][2] + h0 * comb_in_s[b][2] + h1 * comb_in_s[b][6] +
                               h2 * comb_in_s[b][10] + h3 * comb_in_s[b][14];
              const float o3 = yv * post_in_s[b][3] + h0 * comb_in_s[b][3] + h1 * comb_in_s[b][7] +
                               h2 * comb_in_s[b][11] + h3 * comb_in_s[b][15];
              StoreHScalar(&o_tok[d], o0);
              StoreHScalar(&o_tok[d + w64], o1);
              StoreHScalar(&o_tok[d + 2 * w64], o2);
              StoreHScalar(&o_tok[d + 3 * w64], o3);
              ho[0][b][d] = o0;
              ho[1][b][d] = o1;
              ho[2][b][d] = o2;
              ho[3][b][d] = o3;
              tok_ss += o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
            } else {
              const float h0 = ToFloat(r_tok[d]);
              const float h1 = ToFloat(r_tok[d + w64]);
              const float h2 = ToFloat(r_tok[d + 2 * w64]);
              const float h3 = ToFloat(r_tok[d + 3 * w64]);
              ho[0][b][d] = h0;
              ho[1][b][d] = h1;
              ho[2][b][d] = h2;
              ho[3][b][d] = h3;
              tok_ss += h0 * h0 + h1 * h1 + h2 * h2 + h3 * h3;
            }
          }
        }
      };
      if (warp_id < m) load_tok(warp_id, tok_ss0);
      if constexpr (kStrip == 16) {
        if (warp_id + 8 < m) load_tok(warp_id + 8, tok_ss1);
      }
      __syncthreads();

      const WeightT* fn0 = fn + static_cast<std::int64_t>(j0) * (4 * w64) + d_base;
      const WeightT* fn1 = fn0 + 4 * w64;
      const WeightT* fn2 = fn1 + 4 * w64;
      for (int u = 0; u < 4; ++u) {
        const int d = lane + u * 32;
        if (d < tile_len) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float w0 = ToFloat(fn0[s * w64 + d]);
            const float w1 = ToFloat(fn1[s * w64 + d]);
            const float w2 = ToFloat(fn2[s * w64 + d]);
            for (int b = 0; b < m; ++b) {
              const float hv = ho[s][b][d];
              acc[0][b] = fmaf(w0, hv, acc[0][b]);
              acc[1][b] = fmaf(w1, hv, acc[1][b]);
              acc[2][b] = fmaf(w2, hv, acc[2][b]);
            }
          }
        }
      }
      __syncthreads();
    }

    tok_ss0 = WarpReduceSum(tok_ss0);
    if (lane == 0 && warp_id < m) ss_h[warp_id] = tok_ss0;
    if constexpr (kStrip == 16) {
      tok_ss1 = WarpReduceSum(tok_ss1);
      if (lane == 0 && warp_id + 8 < m) ss_h[warp_id + 8] = tok_ss1;
    }
#pragma unroll
    for (int fi = 0; fi < 3; ++fi) {
#pragma unroll
      for (int b = 0; b < kStrip; ++b) {
        const float red = WarpReduceSum(acc[fi][b]);
        if (lane == 0 && b < m) mixes[b][j0 + fi] = red;
      }
    }
    __syncthreads();

    if (warp_id < m) {
      const float inv_rms = rsqrtf(ss_h[warp_id] / static_cast<float>(4 * w64) + rms_eps);
      SinkhornWarp(mixes[warp_id], inv_rms, scale_s, base_s, hc_eps, iterations, pre_s[warp_id],
                   post_out + static_cast<std::int64_t>(t_base + warp_id) * 4,
                   comb_out + static_cast<std::int64_t>(t_base + warp_id) * 16);
    }
    if constexpr (kStrip == 16) {
      if (warp_id + 8 < m) {
        const int b = warp_id + 8;
        const float inv_rms = rsqrtf(ss_h[b] / static_cast<float>(4 * w64) + rms_eps);
        SinkhornWarp(mixes[b], inv_rms, scale_s, base_s, hc_eps, iterations, pre_s[b],
                     post_out + static_cast<std::int64_t>(t_base + b) * 4,
                     comb_out + static_cast<std::int64_t>(t_base + b) * 16);
      }
    }
    __syncthreads();

    using HSrcT = std::conditional_t<kHasPost, HOutT, HInT>;
    const HSrcT* h_src = nullptr;
    if constexpr (kHasPost) {
      h_src = h_out;
    } else {
      h_src = residual;
    }
    for (int b = 0; b < m; ++b) {
      const float p0 = pre_s[b][0];
      const float p1 = pre_s[b][1];
      const float p2 = pre_s[b][2];
      const float p3 = pre_s[b][3];
      const HSrcT* h_tok = h_src + static_cast<std::int64_t>(t_base + b) * (4 * w64);
      float* out_f32 = (kNormMode != 1)
                           ? (stream_normed_f32 + static_cast<std::int64_t>(t_base + b) * w64)
                           : nullptr;
      __half* out_f16 = (kNormMode != 0)
                            ? (stream_normed_f16 + static_cast<std::int64_t>(t_base + b) * w64)
                            : nullptr;
      float ss_f = 0.0F;
      for (int d = tid; d < width; d += kPrefillThreads) {
        const float v = p0 * ToFloat(h_tok[d]) + p1 * ToFloat(h_tok[d + w64]) +
                        p2 * ToFloat(h_tok[d + 2 * w64]) + p3 * ToFloat(h_tok[d + 3 * w64]);
        if constexpr (kNormMode != 1) {
          out_f32[d] = v;
        }
        ss_f += v * v;
      }
      const float total_ss = BlockReduceSum<kPrefillThreads>(ss_f, warp_scratch);
      const float inv_rms_f = rsqrtf(total_ss / static_cast<float>(width) + rms_eps);
      for (int d = tid; d < width; d += kPrefillThreads) {
        float v = 0.0F;
        if constexpr (kNormMode != 1) {
          v = out_f32[d];
        } else {
          v = p0 * ToFloat(h_tok[d]) + p1 * ToFloat(h_tok[d + w64]) +
              p2 * ToFloat(h_tok[d + 2 * w64]) + p3 * ToFloat(h_tok[d + 3 * w64]);
        }
        StoreNormOutScalar<kNormMode>(out_f32 ? &out_f32[d] : nullptr,
                                      out_f16 ? &out_f16[d] : nullptr, v * inv_rms_f * norm[d]);
      }
    }
    __syncthreads();
  }
  ggml_cuda_pdl_lc();
}

// ---------------------------------------------------------------- Vectorized float4 Decode Split-K

template <typename WeightT, typename YT, typename HInT, typename HOutT, bool kHasPost,
          bool kSingleToken>
__global__ __launch_bounds__(kDecodeMixThreads, 2) void CorridorDecodeMixVec4Kernel(
    const YT* y_ptr, const void* y_add_ptr, bool y_add_f16, const HInT* residual_ptr,
    const float* post_in_ptr, const float* comb_in_ptr, const WeightT* fn_ptr, HOutT* h_out_ptr,
    float* partials_ptr, int width, int tokens, int chunk_w, int chunks, std::int64_t post_nb1,
    std::int64_t comb_nb1, std::int64_t comb_nb2) {
  const int c = static_cast<int>(blockIdx.x);
  const int d_begin = c * chunk_w;
  const int d_end = min(d_begin + chunk_w, width);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  if (d_begin < d_end) {
    const int d4_begin = d_begin >> 2;
    const int d4_end = d_end >> 2;
    const std::int64_t w64 = width;
    const int j0 = warp_id * 3;
    constexpr int kLineMask = (sizeof(WeightT) == 4) ? 7 : 15;
    for (int d4_base = d4_begin; d4_base < d4_end; d4_base += 32) {
      const int tile_len4 = min(32, d4_end - d4_base);
      if (lane < tile_len4 && (lane & kLineMask) == 0) {
        const std::int64_t col = static_cast<std::int64_t>(d4_base + lane) * 4;
        const WeightT* fn0 = fn_ptr + static_cast<std::int64_t>(j0) * (4 * w64) + col;
#pragma unroll
        for (int fi = 0; fi < 3; ++fi) {
          const WeightT* fn_f = fn0 + static_cast<std::int64_t>(fi) * (4 * w64);
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            PrefetchL2(fn_f + s * w64);
          }
        }
      }
    }
  }
  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");
  const YT* GGML_CUDA_RESTRICT y = y_ptr;
  const void* GGML_CUDA_RESTRICT y_add = y_add_ptr;
  const HInT* GGML_CUDA_RESTRICT residual = residual_ptr;
  const float* GGML_CUDA_RESTRICT post_in = post_in_ptr;
  const float* GGML_CUDA_RESTRICT comb_in = comb_in_ptr;
  const WeightT* GGML_CUDA_RESTRICT fn = fn_ptr;
  HOutT* GGML_CUDA_RESTRICT h_out = h_out_ptr;
  float* GGML_CUDA_RESTRICT partials = partials_ptr;

  constexpr int kBatchSlots = kSingleToken ? 1 : kDecodeMaxBatch;
  __shared__ float ho[4][kBatchSlots][4][32];
  __shared__ float h_in_s[kSingleToken && kHasPost ? 4 : 1][4][32];
  __shared__ float y_s[kSingleToken && kHasPost ? 4 : 1][32];
  __shared__ float post_in_s[kBatchSlots][4];
  __shared__ float comb_in_s[kBatchSlots][16];

  if (d_begin < d_end) {
    const int d4_begin = d_begin >> 2;
    const int d4_end = d_end >> 2;
    const std::int64_t w64 = width;
    const int j0 = warp_id * 3;
    constexpr int kTileW4 = 32;  // 128 floats
    const bool single_tile = (d4_end - d4_begin) <= kTileW4;

    // Preload fn weights into registers once across all t0 batches when single_tile == true
    // for multi-token decode. Single-token decode reads fn once per stream, so streaming loads
    // save 48 registers and enable 2 CTAs/SM occupancy.
    float4 w0_reg[kSingleToken ? 1 : 4];
    float4 w1_reg[kSingleToken ? 1 : 4];
    float4 w2_reg[kSingleToken ? 1 : 4];
    if constexpr (!kSingleToken) {
      if (single_tile && lane < (d4_end - d4_begin)) {
        const int d4 = d4_begin + lane;
        const std::int64_t col = static_cast<std::int64_t>(d4) * 4;
        const WeightT* fn0 = fn + static_cast<std::int64_t>(j0) * (4 * w64) + col;
        const WeightT* fn1 = fn0 + 4 * w64;
        const WeightT* fn2 = fn1 + 4 * w64;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          w0_reg[s] = LoadWeight4<WeightT>(fn0 + s * w64);
          w1_reg[s] = LoadWeight4<WeightT>(fn1 + s * w64);
          w2_reg[s] = LoadWeight4<WeightT>(fn2 + s * w64);
        }
      }
    }

    for (int t0 = 0; t0 < tokens; t0 += kBatchSlots) {
      const int m = kSingleToken ? 1 : min(kBatchSlots, tokens - t0);
      if constexpr (kHasPost) {
        if (tid < m * 4) {
          const int b = tid >> 2;
          const int s = tid & 3;
          post_in_s[b][s] = post_in[static_cast<std::int64_t>(t0 + b) * post_nb1 + s];
        }
        if (tid < m * 16) {
          const int b = tid >> 4;
          const int idx = tid & 15;
          comb_in_s[b][idx] = comb_in[static_cast<std::int64_t>(t0 + b) * comb_nb2 +
                                      (idx >> 2) * comb_nb1 + (idx & 3)];
        }
      }
      __syncthreads();

      float acc[3][kBatchSlots];
#pragma unroll
      for (int fi = 0; fi < 3; ++fi) {
#pragma unroll
        for (int b = 0; b < kBatchSlots; ++b) acc[fi][b] = 0.0F;
      }
      float tok_ss = 0.0F;

      for (int d4_base = d4_begin; d4_base < d4_end; d4_base += kTileW4) {
        const int tile_len4 = min(kTileW4, d4_end - d4_base);
        const bool active_col = (lane < tile_len4);
        const int d4 = d4_base + lane;

        if constexpr (kSingleToken) {
          const std::int64_t col = static_cast<std::int64_t>(d4) * 4;
          if constexpr (kHasPost) {
            if (warp_id < 4 && active_col) {
              const float4 hs = LoadH4(residual + col + warp_id * w64);
              h_in_s[warp_id][0][lane] = hs.x;
              h_in_s[warp_id][1][lane] = hs.y;
              h_in_s[warp_id][2][lane] = hs.z;
              h_in_s[warp_id][3][lane] = hs.w;
            } else if (warp_id == 4 && active_col) {
              const std::int64_t y_off = col;
              float4 yv = LoadY4(y + y_off);
              if (y_add != nullptr) {
                const float4 y2 = y_add_f16 ? LoadY4(static_cast<const __half*>(y_add) + y_off)
                                            : LoadY4(static_cast<const float*>(y_add) + y_off);
                yv.x += y2.x;
                yv.y += y2.y;
                yv.z += y2.z;
                yv.w += y2.w;
              }
              y_s[0][lane] = yv.x;
              y_s[1][lane] = yv.y;
              y_s[2][lane] = yv.z;
              y_s[3][lane] = yv.w;
            }
            __syncthreads();
            if (warp_id < 4 && active_col) {
              const int dst = warp_id;
              const float p = post_in_s[0][dst];
              const float c0 = comb_in_s[0][dst];
              const float c1 = comb_in_s[0][dst + 4];
              const float c2 = comb_in_s[0][dst + 8];
              const float c3 = comb_in_s[0][dst + 12];
              const float4 od = make_float4(
                  fmaf(y_s[0][lane], p,
                       fmaf(h_in_s[0][0][lane], c0,
                            fmaf(h_in_s[1][0][lane], c1,
                                 fmaf(h_in_s[2][0][lane], c2, h_in_s[3][0][lane] * c3)))),
                  fmaf(y_s[1][lane], p,
                       fmaf(h_in_s[0][1][lane], c0,
                            fmaf(h_in_s[1][1][lane], c1,
                                 fmaf(h_in_s[2][1][lane], c2, h_in_s[3][1][lane] * c3)))),
                  fmaf(y_s[2][lane], p,
                       fmaf(h_in_s[0][2][lane], c0,
                            fmaf(h_in_s[1][2][lane], c1,
                                 fmaf(h_in_s[2][2][lane], c2, h_in_s[3][2][lane] * c3)))),
                  fmaf(y_s[3][lane], p,
                       fmaf(h_in_s[0][3][lane], c0,
                            fmaf(h_in_s[1][3][lane], c1,
                                 fmaf(h_in_s[2][3][lane], c2, h_in_s[3][3][lane] * c3)))));
              StoreH4(h_out + col + dst * w64, od);
              ho[dst][0][0][lane] = od.x;
              ho[dst][0][1][lane] = od.y;
              ho[dst][0][2][lane] = od.z;
              ho[dst][0][3][lane] = od.w;
            }
          } else {
            if (warp_id < 4 && active_col) {
              const float4 hs = LoadH4(residual + col + warp_id * w64);
              ho[warp_id][0][0][lane] = hs.x;
              ho[warp_id][0][1][lane] = hs.y;
              ho[warp_id][0][2][lane] = hs.z;
              ho[warp_id][0][3][lane] = hs.w;
            }
          }
          __syncthreads();
          if (warp_id == 0 && active_col) {
            const float4 s0 = make_float4(ho[0][0][0][lane], ho[0][0][1][lane], ho[0][0][2][lane],
                                          ho[0][0][3][lane]);
            const float4 s1 = make_float4(ho[1][0][0][lane], ho[1][0][1][lane], ho[1][0][2][lane],
                                          ho[1][0][3][lane]);
            const float4 s2 = make_float4(ho[2][0][0][lane], ho[2][0][1][lane], ho[2][0][2][lane],
                                          ho[2][0][3][lane]);
            const float4 s3 = make_float4(ho[3][0][0][lane], ho[3][0][1][lane], ho[3][0][2][lane],
                                          ho[3][0][3][lane]);
            tok_ss += SumSq4(s0) + SumSq4(s1) + SumSq4(s2) + SumSq4(s3);
          }
        } else {
          const int b = warp_id;
          if (b < m && active_col) {
            const std::int64_t h_off =
                static_cast<std::int64_t>(t0 + b) * (4 * w64) + static_cast<std::int64_t>(d4) * 4;
            const HInT* r_tok = residual + h_off;
            if constexpr (kHasPost) {
              const std::int64_t y_off =
                  static_cast<std::int64_t>(t0 + b) * w64 + static_cast<std::int64_t>(d4) * 4;
              float4 yv = LoadY4(y + y_off);
              if (y_add != nullptr) {
                const float4 y2 = y_add_f16 ? LoadY4(static_cast<const __half*>(y_add) + y_off)
                                            : LoadY4(static_cast<const float*>(y_add) + y_off);
                yv.x += y2.x;
                yv.y += y2.y;
                yv.z += y2.z;
                yv.w += y2.w;
              }
              const float4 h0 = LoadH4(r_tok);
              const float4 h1 = LoadH4(r_tok + w64);
              const float4 h2 = LoadH4(r_tok + 2 * w64);
              const float4 h3 = LoadH4(r_tok + 3 * w64);
              HOutT* o_tok = h_out + h_off;
              auto mix4 = [&](int dst) {
                const float p = post_in_s[b][dst];
                const float c0 = comb_in_s[b][dst];
                const float c1 = comb_in_s[b][dst + 4];
                const float c2 = comb_in_s[b][dst + 8];
                const float c3 = comb_in_s[b][dst + 12];
                return make_float4(
                    fmaf(yv.x, p, fmaf(h0.x, c0, fmaf(h1.x, c1, fmaf(h2.x, c2, h3.x * c3)))),
                    fmaf(yv.y, p, fmaf(h0.y, c0, fmaf(h1.y, c1, fmaf(h2.y, c2, h3.y * c3)))),
                    fmaf(yv.z, p, fmaf(h0.z, c0, fmaf(h1.z, c1, fmaf(h2.z, c2, h3.z * c3)))),
                    fmaf(yv.w, p, fmaf(h0.w, c0, fmaf(h1.w, c1, fmaf(h2.w, c2, h3.w * c3)))));
              };
              const float4 o0 = mix4(0);
              const float4 o1 = mix4(1);
              const float4 o2 = mix4(2);
              const float4 o3 = mix4(3);
              StoreH4(o_tok, o0);
              StoreH4(o_tok + w64, o1);
              StoreH4(o_tok + 2 * w64, o2);
              StoreH4(o_tok + 3 * w64, o3);
              ho[0][b][0][lane] = o0.x;
              ho[0][b][1][lane] = o0.y;
              ho[0][b][2][lane] = o0.z;
              ho[0][b][3][lane] = o0.w;
              ho[1][b][0][lane] = o1.x;
              ho[1][b][1][lane] = o1.y;
              ho[1][b][2][lane] = o1.z;
              ho[1][b][3][lane] = o1.w;
              ho[2][b][0][lane] = o2.x;
              ho[2][b][1][lane] = o2.y;
              ho[2][b][2][lane] = o2.z;
              ho[2][b][3][lane] = o2.w;
              ho[3][b][0][lane] = o3.x;
              ho[3][b][1][lane] = o3.y;
              ho[3][b][2][lane] = o3.z;
              ho[3][b][3][lane] = o3.w;
              tok_ss += SumSq4(o0) + SumSq4(o1) + SumSq4(o2) + SumSq4(o3);
            } else {
              const float4 h0 = LoadH4(r_tok);
              const float4 h1 = LoadH4(r_tok + w64);
              const float4 h2 = LoadH4(r_tok + 2 * w64);
              const float4 h3 = LoadH4(r_tok + 3 * w64);
              ho[0][b][0][lane] = h0.x;
              ho[0][b][1][lane] = h0.y;
              ho[0][b][2][lane] = h0.z;
              ho[0][b][3][lane] = h0.w;
              ho[1][b][0][lane] = h1.x;
              ho[1][b][1][lane] = h1.y;
              ho[1][b][2][lane] = h1.z;
              ho[1][b][3][lane] = h1.w;
              ho[2][b][0][lane] = h2.x;
              ho[2][b][1][lane] = h2.y;
              ho[2][b][2][lane] = h2.z;
              ho[2][b][3][lane] = h2.w;
              ho[3][b][0][lane] = h3.x;
              ho[3][b][1][lane] = h3.y;
              ho[3][b][2][lane] = h3.z;
              ho[3][b][3][lane] = h3.w;
              tok_ss += SumSq4(h0) + SumSq4(h1) + SumSq4(h2) + SumSq4(h3);
            }
          }
          __syncthreads();
        }

        if (active_col) {
          const std::int64_t col = static_cast<std::int64_t>(d4) * 4;
          const WeightT* fn0 = fn + static_cast<std::int64_t>(j0) * (4 * w64) + col;
          const WeightT* fn1 = fn0 + 4 * w64;
          const WeightT* fn2 = fn1 + 4 * w64;
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            float4 w0, w1, w2;
            if constexpr (!kSingleToken) {
              w0 = single_tile ? w0_reg[s] : LoadWeight4<WeightT>(fn0 + s * w64);
              w1 = single_tile ? w1_reg[s] : LoadWeight4<WeightT>(fn1 + s * w64);
              w2 = single_tile ? w2_reg[s] : LoadWeight4<WeightT>(fn2 + s * w64);
            } else {
              w0 = LoadWeight4<WeightT>(fn0 + s * w64);
              w1 = LoadWeight4<WeightT>(fn1 + s * w64);
              w2 = LoadWeight4<WeightT>(fn2 + s * w64);
            }
            if constexpr (kSingleToken) {
              const float x0 = ho[s][0][0][lane];
              const float x1 = ho[s][0][1][lane];
              const float x2 = ho[s][0][2][lane];
              const float x3 = ho[s][0][3][lane];
              acc[0][0] += Dot4(w0, x0, x1, x2, x3);
              acc[1][0] += Dot4(w1, x0, x1, x2, x3);
              acc[2][0] += Dot4(w2, x0, x1, x2, x3);
            } else {
              for (int b_tok = 0; b_tok < m; ++b_tok) {
                const float x0 = ho[s][b_tok][0][lane];
                const float x1 = ho[s][b_tok][1][lane];
                const float x2 = ho[s][b_tok][2][lane];
                const float x3 = ho[s][b_tok][3][lane];
                acc[0][b_tok] += Dot4(w0, x0, x1, x2, x3);
                acc[1][b_tok] += Dot4(w1, x0, x1, x2, x3);
                acc[2][b_tok] += Dot4(w2, x0, x1, x2, x3);
              }
            }
          }
        }
        if (!single_tile) {
          __syncthreads();
        }
      }

      tok_ss = WarpReduceSum(tok_ss);
      if (lane == 0 && warp_id < m) {
        partials[(static_cast<std::int64_t>(t0 + warp_id) * chunks + c) * kPartialsStride +
                 kCorridorMixes] = tok_ss;
      }
#pragma unroll
      for (int fi = 0; fi < 3; ++fi) {
        if constexpr (kSingleToken) {
          const float red = WarpReduceSum(acc[fi][0]);
          if (lane == 0) {
            partials[(static_cast<std::int64_t>(t0) * chunks + c) * kPartialsStride + j0 + fi] =
                red;
          }
        } else {
          for (int b = 0; b < m; ++b) {
            const float red = WarpReduceSum(acc[fi][b]);
            if (lane == 0) {
              partials[(static_cast<std::int64_t>(t0 + b) * chunks + c) * kPartialsStride + j0 +
                       fi] = red;
            }
          }
        }
      }
    }
  }
  ggml_cuda_pdl_lc();
}

template <typename WeightT, typename YT, typename HInT, typename HOutT, bool kHasPost>
__global__ __launch_bounds__(kDecodeMixThreads) void CorridorDecodeMixScalarKernel(
    const YT* y_ptr, const void* y_add_ptr, bool y_add_f16, const HInT* residual_ptr,
    const float* post_in_ptr, const float* comb_in_ptr, const WeightT* fn_ptr, HOutT* h_out_ptr,
    float* partials_ptr, int width, int tokens, int chunk_w, int chunks, std::int64_t post_nb1,
    std::int64_t comb_nb1, std::int64_t comb_nb2) {
  ggml_cuda_pdl_sync();
  const YT* GGML_CUDA_RESTRICT y = y_ptr;
  const void* GGML_CUDA_RESTRICT y_add = y_add_ptr;
  const HInT* GGML_CUDA_RESTRICT residual = residual_ptr;
  const float* GGML_CUDA_RESTRICT post_in = post_in_ptr;
  const float* GGML_CUDA_RESTRICT comb_in = comb_in_ptr;
  const WeightT* GGML_CUDA_RESTRICT fn = fn_ptr;
  HOutT* GGML_CUDA_RESTRICT h_out = h_out_ptr;
  float* GGML_CUDA_RESTRICT partials = partials_ptr;
  const int c = static_cast<int>(blockIdx.x);
  const int d_begin = c * chunk_w;
  const int d_end = min(d_begin + chunk_w, width);
  if (d_begin < d_end) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const std::int64_t w64 = width;
    const int j0 = warp_id * 3;

    __shared__ float ho[4][kDecodeMaxBatch][kDecodeTileW];
    __shared__ float post_in_s[kDecodeMaxBatch][4];
    __shared__ float comb_in_s[kDecodeMaxBatch][16];
    __shared__ float ss_tok_s[kDecodeMaxBatch];

    for (int t0 = 0; t0 < tokens; t0 += kDecodeMaxBatch) {
      const int m = min(kDecodeMaxBatch, tokens - t0);
      if constexpr (kHasPost) {
        if (tid < m * 4) {
          const int b = tid >> 2;
          const int s = tid & 3;
          post_in_s[b][s] = post_in[static_cast<std::int64_t>(t0 + b) * post_nb1 + s];
        }
        if (tid < m * 16) {
          const int b = tid >> 4;
          const int idx = tid & 15;
          comb_in_s[b][idx] = comb_in[static_cast<std::int64_t>(t0 + b) * comb_nb2 +
                                      (idx >> 2) * comb_nb1 + (idx & 3)];
        }
      }
      if (tid < kDecodeMaxBatch) ss_tok_s[tid] = 0.0F;
      __syncthreads();

      float acc[3][kDecodeMaxBatch];
#pragma unroll
      for (int fi = 0; fi < 3; ++fi) {
#pragma unroll
        for (int b = 0; b < kDecodeMaxBatch; ++b) acc[fi][b] = 0.0F;
      }
      float tok_ss = 0.0F;

      for (int d_base = d_begin; d_base < d_end; d_base += kDecodeTileW) {
        const int tile_len = min(kDecodeTileW, d_end - d_base);
        const int b = warp_id;
        if (b < m) {
          const YT* y_tok =
              kHasPost ? (y + static_cast<std::int64_t>(t0 + b) * w64 + d_base) : nullptr;
          const HInT* r_tok = residual + static_cast<std::int64_t>(t0 + b) * (4 * w64) + d_base;
          HOutT* o_tok =
              kHasPost ? (h_out + static_cast<std::int64_t>(t0 + b) * (4 * w64) + d_base) : nullptr;
          for (int u = 0; u < 4; ++u) {
            const int d = lane + u * 32;
            if (d < tile_len) {
              if constexpr (kHasPost) {
                float yv = ToFloat(y_tok[d]);
                if (y_add != nullptr) {
                  const std::int64_t y_off = static_cast<std::int64_t>(t0 + b) * w64 + d_base + d;
                  yv += y_add_f16 ? __half2float(static_cast<const __half*>(y_add)[y_off])
                                  : static_cast<const float*>(y_add)[y_off];
                }
                const float h0 = ToFloat(r_tok[d]);
                const float h1 = ToFloat(r_tok[d + w64]);
                const float h2 = ToFloat(r_tok[d + 2 * w64]);
                const float h3 = ToFloat(r_tok[d + 3 * w64]);
                const float o0 = yv * post_in_s[b][0] + h0 * comb_in_s[b][0] +
                                 h1 * comb_in_s[b][4] + h2 * comb_in_s[b][8] +
                                 h3 * comb_in_s[b][12];
                const float o1 = yv * post_in_s[b][1] + h0 * comb_in_s[b][1] +
                                 h1 * comb_in_s[b][5] + h2 * comb_in_s[b][9] +
                                 h3 * comb_in_s[b][13];
                const float o2 = yv * post_in_s[b][2] + h0 * comb_in_s[b][2] +
                                 h1 * comb_in_s[b][6] + h2 * comb_in_s[b][10] +
                                 h3 * comb_in_s[b][14];
                const float o3 = yv * post_in_s[b][3] + h0 * comb_in_s[b][3] +
                                 h1 * comb_in_s[b][7] + h2 * comb_in_s[b][11] +
                                 h3 * comb_in_s[b][15];
                StoreHScalar(&o_tok[d], o0);
                StoreHScalar(&o_tok[d + w64], o1);
                StoreHScalar(&o_tok[d + 2 * w64], o2);
                StoreHScalar(&o_tok[d + 3 * w64], o3);
                ho[0][b][d] = o0;
                ho[1][b][d] = o1;
                ho[2][b][d] = o2;
                ho[3][b][d] = o3;
                tok_ss += o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
              } else {
                const float h0 = ToFloat(r_tok[d]);
                const float h1 = ToFloat(r_tok[d + w64]);
                const float h2 = ToFloat(r_tok[d + 2 * w64]);
                const float h3 = ToFloat(r_tok[d + 3 * w64]);
                ho[0][b][d] = h0;
                ho[1][b][d] = h1;
                ho[2][b][d] = h2;
                ho[3][b][d] = h3;
                tok_ss += h0 * h0 + h1 * h1 + h2 * h2 + h3 * h3;
              }
            }
          }
        }
        __syncthreads();

        const WeightT* fn0 = fn + static_cast<std::int64_t>(j0) * (4 * w64) + d_base;
        const WeightT* fn1 = fn0 + 4 * w64;
        const WeightT* fn2 = fn1 + 4 * w64;
        for (int u = 0; u < 4; ++u) {
          const int d = lane + u * 32;
          if (d < tile_len) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              const float w0 = ToFloat(fn0[s * w64 + d]);
              const float w1 = ToFloat(fn1[s * w64 + d]);
              const float w2 = ToFloat(fn2[s * w64 + d]);
              for (int b_tok = 0; b_tok < m; ++b_tok) {
                const float hv = ho[s][b_tok][d];
                acc[0][b_tok] = fmaf(w0, hv, acc[0][b_tok]);
                acc[1][b_tok] = fmaf(w1, hv, acc[1][b_tok]);
                acc[2][b_tok] = fmaf(w2, hv, acc[2][b_tok]);
              }
            }
          }
        }
        __syncthreads();
      }

      tok_ss = WarpReduceSum(tok_ss);
      if (lane == 0 && warp_id < m) ss_tok_s[warp_id] = tok_ss;
      __syncthreads();
      if (warp_id == 0 && lane < m) {
        partials[(static_cast<std::int64_t>(t0 + lane) * chunks + c) * kPartialsStride +
                 kCorridorMixes] = ss_tok_s[lane];
      }
#pragma unroll
      for (int fi = 0; fi < 3; ++fi) {
        for (int b = 0; b < m; ++b) {
          const float red = WarpReduceSum(acc[fi][b]);
          if (lane == 0) {
            partials[(static_cast<std::int64_t>(t0 + b) * chunks + c) * kPartialsStride + j0 + fi] =
                red;
          }
        }
      }
    }
  }
  ggml_cuda_pdl_lc();
}

template <typename HSrcT, int kFinishThreads, bool kVec4, int kNormMode>
__global__ __launch_bounds__(kFinishThreads) void CorridorDecodeFinishSingleKernel(
    const float* partials_ptr, const HSrcT* h_src_ptr, const float* scale_ptr,
    const float* base_ptr, const float* norm_ptr, float* stream_normed_f32_ptr,
    __half* stream_normed_f16_ptr, float* post_out_ptr, float* comb_out_ptr, int width, int chunks,
    float rms_eps, float hc_eps, int iterations) {
  ggml_cuda_pdl_sync();
  const float* GGML_CUDA_RESTRICT partials = partials_ptr;
  const HSrcT* GGML_CUDA_RESTRICT h_src = h_src_ptr;
  const float* GGML_CUDA_RESTRICT scale = scale_ptr;
  const float* GGML_CUDA_RESTRICT base = base_ptr;
  const float* GGML_CUDA_RESTRICT norm = norm_ptr;
  float* GGML_CUDA_RESTRICT stream_normed_f32 = stream_normed_f32_ptr;
  __half* GGML_CUDA_RESTRICT stream_normed_f16 = stream_normed_f16_ptr;
  float* GGML_CUDA_RESTRICT post_out = post_out_ptr;
  float* GGML_CUDA_RESTRICT comb_out = comb_out_ptr;
  const int t = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;

  __shared__ float mixes[kCorridorMixes];
  __shared__ float ss_h;
  __shared__ float pre_s[4];
  __shared__ float warp_scratch[32];

  // Warp 0 reduces partials + runs SinkhornWarp without an intermediate block barrier while
  // warps 1..N-1 concurrently preload h_src and norm into registers when they fit (1-4 float4s).
  if (warp_id == 0) {
    if (tid < kPartialsStride) {
      float s = 0.0F;
      const float* base_p =
          partials + static_cast<std::int64_t>(t) * chunks * kPartialsStride + tid;
      for (int c = 0; c < chunks; ++c) {
        s += base_p[c * kPartialsStride];
      }
      if (tid < kCorridorMixes) {
        mixes[tid] = s;
      } else {
        ss_h = s;
      }
    }
    __syncwarp();
    const float inv_rms = rsqrtf(ss_h / (4.0F * static_cast<float>(width)) + rms_eps);
    SinkhornWarp(mixes, inv_rms, scale, base, hc_eps, iterations, pre_s,
                 post_out + static_cast<std::int64_t>(t) * 4,
                 comb_out + static_cast<std::int64_t>(t) * 16);
  }

  if constexpr (kVec4) {
    const int width4 = width >> 2;
    const std::int64_t w64 = width;
    const HSrcT* h_tok = h_src + static_cast<std::int64_t>(t) * (4 * w64);
    const auto* norm4 = reinterpret_cast<const float4*>(norm);
    float* out_f32 =
        (kNormMode != 1) ? (stream_normed_f32 + static_cast<std::int64_t>(t) * width) : nullptr;
    __half* out_f16 =
        (kNormMode != 0) ? (stream_normed_f16 + static_cast<std::int64_t>(t) * width) : nullptr;
    if (width4 <= kFinishThreads) {
      float4 h0_r{}, h1_r{}, h2_r{}, h3_r{}, nv_r{};
      if (warp_id > 0 && tid < width4) {
        const std::int64_t off = static_cast<std::int64_t>(tid) * 4;
        h0_r = LoadH4(h_tok + off);
        h1_r = LoadH4(h_tok + off + w64);
        h2_r = LoadH4(h_tok + off + 2 * w64);
        h3_r = LoadH4(h_tok + off + 3 * w64);
        nv_r = norm4[tid];
      }
      __syncthreads();
      const float p0 = pre_s[0];
      const float p1 = pre_s[1];
      const float p2 = pre_s[2];
      const float p3 = pre_s[3];
      if (warp_id == 0 && tid < width4) {
        const std::int64_t off = static_cast<std::int64_t>(tid) * 4;
        h0_r = LoadH4(h_tok + off);
        h1_r = LoadH4(h_tok + off + w64);
        h2_r = LoadH4(h_tok + off + 2 * w64);
        h3_r = LoadH4(h_tok + off + 3 * w64);
        nv_r = norm4[tid];
      }
      float4 fv{};
      float ss_f = 0.0F;
      if (tid < width4) {
        fv = make_float4(fmaf(p0, h0_r.x, fmaf(p1, h1_r.x, fmaf(p2, h2_r.x, p3 * h3_r.x))),
                         fmaf(p0, h0_r.y, fmaf(p1, h1_r.y, fmaf(p2, h2_r.y, p3 * h3_r.y))),
                         fmaf(p0, h0_r.z, fmaf(p1, h1_r.z, fmaf(p2, h2_r.z, p3 * h3_r.z))),
                         fmaf(p0, h0_r.w, fmaf(p1, h1_r.w, fmaf(p2, h2_r.w, p3 * h3_r.w))));
        ss_f = SumSq4(fv);
      }
      const float total_ss = BlockReduceSum<kFinishThreads>(ss_f, warp_scratch);
      const float inv_rms_f = rsqrtf(total_ss / static_cast<float>(width) + rms_eps);
      if (tid < width4) {
        const std::int64_t off = static_cast<std::int64_t>(tid) * 4;
        StoreNormOut4<kNormMode>(out_f32 ? (out_f32 + off) : nullptr,
                                 out_f16 ? (out_f16 + off) : nullptr,
                                 make_float4(fv.x * inv_rms_f * nv_r.x, fv.y * inv_rms_f * nv_r.y,
                                             fv.z * inv_rms_f * nv_r.z, fv.w * inv_rms_f * nv_r.w),
                                 false);
      }
    } else if (width4 <= kFinishThreads * 4) {
      float4 f_reg[4];
      __syncthreads();
      const float p0 = pre_s[0];
      const float p1 = pre_s[1];
      const float p2 = pre_s[2];
      const float p3 = pre_s[3];
      float ss_f = 0.0F;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int d4 = tid + it * kFinishThreads;
        if (d4 < width4) {
          const std::int64_t off = static_cast<std::int64_t>(d4) * 4;
          const float4 h0 = LoadH4(h_tok + off);
          const float4 h1 = LoadH4(h_tok + off + w64);
          const float4 h2 = LoadH4(h_tok + off + 2 * w64);
          const float4 h3 = LoadH4(h_tok + off + 3 * w64);
          const float4 v = make_float4(fmaf(p0, h0.x, fmaf(p1, h1.x, fmaf(p2, h2.x, p3 * h3.x))),
                                       fmaf(p0, h0.y, fmaf(p1, h1.y, fmaf(p2, h2.y, p3 * h3.y))),
                                       fmaf(p0, h0.z, fmaf(p1, h1.z, fmaf(p2, h2.z, p3 * h3.z))),
                                       fmaf(p0, h0.w, fmaf(p1, h1.w, fmaf(p2, h2.w, p3 * h3.w))));
          f_reg[it] = v;
          ss_f += SumSq4(v);
        }
      }
      const float total_ss = BlockReduceSum<kFinishThreads>(ss_f, warp_scratch);
      const float inv_rms_f = rsqrtf(total_ss / static_cast<float>(width) + rms_eps);
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int d4 = tid + it * kFinishThreads;
        if (d4 < width4) {
          const float4 fv = f_reg[it];
          const float4 nv = norm4[d4];
          const std::int64_t off = static_cast<std::int64_t>(d4) * 4;
          StoreNormOut4<kNormMode>(out_f32 ? (out_f32 + off) : nullptr,
                                   out_f16 ? (out_f16 + off) : nullptr,
                                   make_float4(fv.x * inv_rms_f * nv.x, fv.y * inv_rms_f * nv.y,
                                               fv.z * inv_rms_f * nv.z, fv.w * inv_rms_f * nv.w),
                                   false);
        }
      }
    } else {
      __syncthreads();
      const float p0 = pre_s[0];
      const float p1 = pre_s[1];
      const float p2 = pre_s[2];
      const float p3 = pre_s[3];
      float ss_f = 0.0F;
      for (int d4 = tid; d4 < width4; d4 += kFinishThreads) {
        const std::int64_t off = static_cast<std::int64_t>(d4) * 4;
        const float4 h0 = LoadH4(h_tok + off);
        const float4 h1 = LoadH4(h_tok + off + w64);
        const float4 h2 = LoadH4(h_tok + off + 2 * w64);
        const float4 h3 = LoadH4(h_tok + off + 3 * w64);
        const float4 v = make_float4(fmaf(p0, h0.x, fmaf(p1, h1.x, fmaf(p2, h2.x, p3 * h3.x))),
                                     fmaf(p0, h0.y, fmaf(p1, h1.y, fmaf(p2, h2.y, p3 * h3.y))),
                                     fmaf(p0, h0.z, fmaf(p1, h1.z, fmaf(p2, h2.z, p3 * h3.z))),
                                     fmaf(p0, h0.w, fmaf(p1, h1.w, fmaf(p2, h2.w, p3 * h3.w))));
        if constexpr (kNormMode != 1) {
          reinterpret_cast<float4*>(out_f32)[d4] = v;
        }
        ss_f += SumSq4(v);
      }
      const float total_ss = BlockReduceSum<kFinishThreads>(ss_f, warp_scratch);
      const float inv_rms_f = rsqrtf(total_ss / static_cast<float>(width) + rms_eps);
      for (int d4 = tid; d4 < width4; d4 += kFinishThreads) {
        float4 fv{};
        if constexpr (kNormMode != 1) {
          fv = reinterpret_cast<float4*>(out_f32)[d4];
        } else {
          const std::int64_t off = static_cast<std::int64_t>(d4) * 4;
          const float4 h0 = LoadH4(h_tok + off);
          const float4 h1 = LoadH4(h_tok + off + w64);
          const float4 h2 = LoadH4(h_tok + off + 2 * w64);
          const float4 h3 = LoadH4(h_tok + off + 3 * w64);
          fv = make_float4(fmaf(p0, h0.x, fmaf(p1, h1.x, fmaf(p2, h2.x, p3 * h3.x))),
                           fmaf(p0, h0.y, fmaf(p1, h1.y, fmaf(p2, h2.y, p3 * h3.y))),
                           fmaf(p0, h0.z, fmaf(p1, h1.z, fmaf(p2, h2.z, p3 * h3.z))),
                           fmaf(p0, h0.w, fmaf(p1, h1.w, fmaf(p2, h2.w, p3 * h3.w))));
        }
        const float4 nv = norm4[d4];
        const std::int64_t off = static_cast<std::int64_t>(d4) * 4;
        StoreNormOut4<kNormMode>(out_f32 ? (out_f32 + off) : nullptr,
                                 out_f16 ? (out_f16 + off) : nullptr,
                                 make_float4(fv.x * inv_rms_f * nv.x, fv.y * inv_rms_f * nv.y,
                                             fv.z * inv_rms_f * nv.z, fv.w * inv_rms_f * nv.w),
                                 false);
      }
    }
  } else {
    __syncthreads();
    const float p0 = pre_s[0];
    const float p1 = pre_s[1];
    const float p2 = pre_s[2];
    const float p3 = pre_s[3];
    const std::int64_t w64 = width;
    const HSrcT* h_tok = h_src + static_cast<std::int64_t>(t) * (4 * w64);
    float* out_f32 =
        (kNormMode != 1) ? (stream_normed_f32 + static_cast<std::int64_t>(t) * w64) : nullptr;
    __half* out_f16 =
        (kNormMode != 0) ? (stream_normed_f16 + static_cast<std::int64_t>(t) * w64) : nullptr;
    float ss_f = 0.0F;
    for (int d = tid; d < width; d += kFinishThreads) {
      const float v = p0 * ToFloat(h_tok[d]) + p1 * ToFloat(h_tok[d + w64]) +
                      p2 * ToFloat(h_tok[d + 2 * w64]) + p3 * ToFloat(h_tok[d + 3 * w64]);
      if constexpr (kNormMode != 1) {
        out_f32[d] = v;
      }
      ss_f += v * v;
    }
    const float total_ss = BlockReduceSum<kFinishThreads>(ss_f, warp_scratch);
    const float inv_rms_f = rsqrtf(total_ss / static_cast<float>(width) + rms_eps);
    for (int d = tid; d < width; d += kFinishThreads) {
      float v = 0.0F;
      if constexpr (kNormMode != 1) {
        v = out_f32[d];
      } else {
        v = p0 * ToFloat(h_tok[d]) + p1 * ToFloat(h_tok[d + w64]) +
            p2 * ToFloat(h_tok[d + 2 * w64]) + p3 * ToFloat(h_tok[d + 3 * w64]);
      }
      StoreNormOutScalar<kNormMode>(out_f32 ? &out_f32[d] : nullptr,
                                    out_f16 ? &out_f16[d] : nullptr, v * inv_rms_f * norm[d]);
    }
  }
  ggml_cuda_pdl_lc();
}

__global__ __launch_bounds__(128) void CorridorDecodeSinkhornKernel(
    const float* partials_ptr, const float* scale_ptr, const float* base_ptr,
    float* pre_scratch_ptr, float* post_out_ptr, float* comb_out_ptr, int width, int chunks,
    float rms_eps, float hc_eps, int iterations) {
  ggml_cuda_pdl_sync();
  const float* GGML_CUDA_RESTRICT partials = partials_ptr;
  const float* GGML_CUDA_RESTRICT scale = scale_ptr;
  const float* GGML_CUDA_RESTRICT base = base_ptr;
  float* GGML_CUDA_RESTRICT pre_scratch = pre_scratch_ptr;
  float* GGML_CUDA_RESTRICT post_out = post_out_ptr;
  float* GGML_CUDA_RESTRICT comb_out = comb_out_ptr;
  const int t = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;

  __shared__ float mixes[kCorridorMixes];
  __shared__ float ss_h;

  if (tid < kPartialsStride) {
    float s = 0.0F;
    const float* base_p = partials + static_cast<std::int64_t>(t) * chunks * kPartialsStride + tid;
    for (int c = 0; c < chunks; ++c) {
      s += base_p[c * kPartialsStride];
    }
    if (tid < kCorridorMixes) {
      mixes[tid] = s;
    } else {
      ss_h = s;
    }
  }
  __syncthreads();

  if (warp_id == 0) {
    const float inv_rms = rsqrtf(ss_h / (4.0F * static_cast<float>(width)) + rms_eps);
    SinkhornWarp(mixes, inv_rms, scale, base, hc_eps, iterations,
                 pre_scratch + static_cast<std::int64_t>(t) * 4,
                 post_out + static_cast<std::int64_t>(t) * 4,
                 comb_out + static_cast<std::int64_t>(t) * 16);
  }
  ggml_cuda_pdl_lc();
}

template <typename HSrcT, bool kVec4, int kNormMode>
__global__ __launch_bounds__(kDecodePreThreads) void CorridorDecodeFoldKernel(
    const HSrcT* h_src_ptr, const float* pre_scratch_ptr, float* stream_normed_f32_ptr,
    float* ss_partial_ptr, int width, int chunk_pre_w, int chunks_pre) {
  ggml_cuda_pdl_sync();
  const HSrcT* GGML_CUDA_RESTRICT h_src = h_src_ptr;
  const float* GGML_CUDA_RESTRICT pre_scratch = pre_scratch_ptr;
  float* GGML_CUDA_RESTRICT stream_normed_f32 = stream_normed_f32_ptr;
  float* GGML_CUDA_RESTRICT ss_partial = ss_partial_ptr;
  const int c = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int d_begin = c * chunk_pre_w;
  const int d_end = min(d_begin + chunk_pre_w, width);
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ float warp_scratch[8];

  const float* p = pre_scratch + static_cast<std::int64_t>(t) * 4;
  const float p0 = p[0];
  const float p1 = p[1];
  const float p2 = p[2];
  const float p3 = p[3];

  float ss_f = 0.0F;
  if constexpr (kVec4) {
    const int width4 = width >> 2;
    const std::int64_t w64 = width;
    const std::int64_t w4_64 = width4;
    const HSrcT* h_tok = h_src + static_cast<std::int64_t>(t) * (4 * w64);
    float4* out_tok4 =
        (kNormMode != 1)
            ? (reinterpret_cast<float4*>(stream_normed_f32) + static_cast<std::int64_t>(t) * w4_64)
            : nullptr;
    for (int d4 = (d_begin >> 2) + tid; d4 < (d_end >> 2); d4 += kDecodePreThreads) {
      const std::int64_t off = static_cast<std::int64_t>(d4) * 4;
      const float4 h0 = LoadH4(h_tok + off);
      const float4 h1 = LoadH4(h_tok + off + w64);
      const float4 h2 = LoadH4(h_tok + off + 2 * w64);
      const float4 h3 = LoadH4(h_tok + off + 3 * w64);
      const float4 v = make_float4(fmaf(p0, h0.x, fmaf(p1, h1.x, fmaf(p2, h2.x, p3 * h3.x))),
                                   fmaf(p0, h0.y, fmaf(p1, h1.y, fmaf(p2, h2.y, p3 * h3.y))),
                                   fmaf(p0, h0.z, fmaf(p1, h1.z, fmaf(p2, h2.z, p3 * h3.z))),
                                   fmaf(p0, h0.w, fmaf(p1, h1.w, fmaf(p2, h2.w, p3 * h3.w))));
      if constexpr (kNormMode != 1) {
        out_tok4[d4] = v;
      }
      ss_f += SumSq4(v);
    }
  } else {
    const std::int64_t w64 = width;
    const HSrcT* h_tok = h_src + static_cast<std::int64_t>(t) * (4 * w64);
    float* out_tok =
        (kNormMode != 1) ? (stream_normed_f32 + static_cast<std::int64_t>(t) * w64) : nullptr;
    for (int d = d_begin + tid; d < d_end; d += kDecodePreThreads) {
      const float v = p0 * ToFloat(h_tok[d]) + p1 * ToFloat(h_tok[d + w64]) +
                      p2 * ToFloat(h_tok[d + 2 * w64]) + p3 * ToFloat(h_tok[d + 3 * w64]);
      if constexpr (kNormMode != 1) {
        out_tok[d] = v;
      }
      ss_f += v * v;
    }
  }
  const float total = BlockReduceSum<kDecodePreThreads>(ss_f, warp_scratch);
  if (tid == 0) ss_partial[static_cast<std::int64_t>(t) * chunks_pre + c] = total;
  ggml_cuda_pdl_lc();
}

template <typename HSrcT, bool kVec4, int kNormMode>
__global__ __launch_bounds__(kDecodePreThreads) void CorridorDecodeNormKernel(
    const HSrcT* h_src_ptr, const float* pre_scratch_ptr, const float* ss_partial_ptr,
    const float* norm_ptr, float* stream_normed_f32_ptr, __half* stream_normed_f16_ptr, int width,
    int chunk_pre_w, int chunks_pre, float rms_eps) {
  ggml_cuda_pdl_sync();
  const HSrcT* GGML_CUDA_RESTRICT h_src = h_src_ptr;
  const float* GGML_CUDA_RESTRICT pre_scratch = pre_scratch_ptr;
  const float* GGML_CUDA_RESTRICT ss_partial = ss_partial_ptr;
  const float* GGML_CUDA_RESTRICT norm = norm_ptr;
  float* GGML_CUDA_RESTRICT stream_normed_f32 = stream_normed_f32_ptr;
  __half* GGML_CUDA_RESTRICT stream_normed_f16 = stream_normed_f16_ptr;
  const int c = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int d_begin = c * chunk_pre_w;
  const int d_end = min(d_begin + chunk_pre_w, width);
  const int tid = static_cast<int>(threadIdx.x);

  float ss_tot = 0.0F;
  const float* sp = ss_partial + static_cast<std::int64_t>(t) * chunks_pre;
  for (int i = 0; i < chunks_pre; ++i) ss_tot += sp[i];
  const float inv_rms = rsqrtf(ss_tot / static_cast<float>(width) + rms_eps);

  if constexpr (kVec4) {
    const std::int64_t w64 = width;
    const auto* norm4 = reinterpret_cast<const float4*>(norm);
    float* out_f32 =
        (kNormMode != 1) ? (stream_normed_f32 + static_cast<std::int64_t>(t) * width) : nullptr;
    __half* out_f16 =
        (kNormMode != 0) ? (stream_normed_f16 + static_cast<std::int64_t>(t) * width) : nullptr;
    if constexpr (kNormMode != 1) {
      for (int d4 = (d_begin >> 2) + tid; d4 < (d_end >> 2); d4 += kDecodePreThreads) {
        const float4 fv = reinterpret_cast<float4*>(out_f32)[d4];
        const float4 nv = norm4[d4];
        const std::int64_t off = static_cast<std::int64_t>(d4) * 4;
        StoreNormOut4<kNormMode>(out_f32 + off, out_f16 ? (out_f16 + off) : nullptr,
                                 make_float4(fv.x * inv_rms * nv.x, fv.y * inv_rms * nv.y,
                                             fv.z * inv_rms * nv.z, fv.w * inv_rms * nv.w),
                                 false);
      }
    } else {
      const float* p = pre_scratch + static_cast<std::int64_t>(t) * 4;
      const float p0 = p[0];
      const float p1 = p[1];
      const float p2 = p[2];
      const float p3 = p[3];
      const HSrcT* h_tok = h_src + static_cast<std::int64_t>(t) * (4 * w64);
      for (int d4 = (d_begin >> 2) + tid; d4 < (d_end >> 2); d4 += kDecodePreThreads) {
        const std::int64_t off = static_cast<std::int64_t>(d4) * 4;
        const float4 h0 = LoadH4(h_tok + off);
        const float4 h1 = LoadH4(h_tok + off + w64);
        const float4 h2 = LoadH4(h_tok + off + 2 * w64);
        const float4 h3 = LoadH4(h_tok + off + 3 * w64);
        const float4 fv = make_float4(fmaf(p0, h0.x, fmaf(p1, h1.x, fmaf(p2, h2.x, p3 * h3.x))),
                                      fmaf(p0, h0.y, fmaf(p1, h1.y, fmaf(p2, h2.y, p3 * h3.y))),
                                      fmaf(p0, h0.z, fmaf(p1, h1.z, fmaf(p2, h2.z, p3 * h3.z))),
                                      fmaf(p0, h0.w, fmaf(p1, h1.w, fmaf(p2, h2.w, p3 * h3.w))));
        const float4 nv = norm4[d4];
        StoreNormOut4<kNormMode>(nullptr, out_f16 + off,
                                 make_float4(fv.x * inv_rms * nv.x, fv.y * inv_rms * nv.y,
                                             fv.z * inv_rms * nv.z, fv.w * inv_rms * nv.w),
                                 false);
      }
    }
  } else {
    const std::int64_t w64 = width;
    float* out_f32 =
        (kNormMode != 1) ? (stream_normed_f32 + static_cast<std::int64_t>(t) * w64) : nullptr;
    __half* out_f16 =
        (kNormMode != 0) ? (stream_normed_f16 + static_cast<std::int64_t>(t) * w64) : nullptr;
    if constexpr (kNormMode != 1) {
      for (int d = d_begin + tid; d < d_end; d += kDecodePreThreads) {
        StoreNormOutScalar<kNormMode>(&out_f32[d], out_f16 ? &out_f16[d] : nullptr,
                                      out_f32[d] * inv_rms * norm[d]);
      }
    } else {
      const float* p = pre_scratch + static_cast<std::int64_t>(t) * 4;
      const float p0 = p[0];
      const float p1 = p[1];
      const float p2 = p[2];
      const float p3 = p[3];
      const HSrcT* h_tok = h_src + static_cast<std::int64_t>(t) * (4 * w64);
      for (int d = d_begin + tid; d < d_end; d += kDecodePreThreads) {
        const float fv = p0 * ToFloat(h_tok[d]) + p1 * ToFloat(h_tok[d + w64]) +
                         p2 * ToFloat(h_tok[d + 2 * w64]) + p3 * ToFloat(h_tok[d + 3 * w64]);
        StoreNormOutScalar<kNormMode>(nullptr, &out_f16[d], fv * inv_rms * norm[d]);
      }
    }
  }
  ggml_cuda_pdl_lc();
}

// ---------------------------------------------------------------- Launch Helpers

struct SplitKGeometry {
  int chunk_w = 0;
  int chunks = 0;
  int chunk_pre_w = 0;
  int chunks_pre = 0;
  std::uint64_t partials_off = 0;
  std::uint64_t pre_off = 0;
  std::uint64_t ss_partial_off = 0;
  std::uint64_t total_bytes = 0;
};

SplitKGeometry ComputeSplitKGeometry(int nsm, int width, int tokens) {
  SplitKGeometry g{};
  const int safe_nsm = std::max(1, nsm);
  int chunk_w = std::max(32, (width + safe_nsm - 1) / safe_nsm);
  const int align_w = width >= 512 ? 32 : 8;
  chunk_w = ((chunk_w + align_w - 1) / align_w) * align_w;
  g.chunk_w = chunk_w;
  g.chunks = (width + chunk_w - 1) / chunk_w;

  const int target_pre = std::max(1, (safe_nsm + tokens - 1) / tokens);
  int chunk_pre_w = std::max(kDecodePreThreads, (width + target_pre - 1) / target_pre);
  chunk_pre_w = ((chunk_pre_w + 31) / 32) * 32;
  g.chunk_pre_w = chunk_pre_w;
  g.chunks_pre = (width + chunk_pre_w - 1) / chunk_pre_w;

  auto round256 = [](std::uint64_t b) { return ((b + 255ULL) / 256ULL) * 256ULL; };
  const std::uint64_t p_bytes = static_cast<std::uint64_t>(tokens) *
                                static_cast<std::uint64_t>(g.chunks) *
                                static_cast<std::uint64_t>(kPartialsStride) * sizeof(float);
  const std::uint64_t pre_bytes = static_cast<std::uint64_t>(tokens) * 4ULL * sizeof(float);
  const std::uint64_t ss_bytes =
      static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(g.chunks_pre) * sizeof(float);

  g.partials_off = 0;
  g.pre_off = round256(p_bytes);
  g.ss_partial_off = g.pre_off + round256(pre_bytes);
  g.total_bytes = g.ss_partial_off + round256(ss_bytes);
  return g;
}

template <typename WeightT, typename YT, typename HInT, typename HOutT, int kNormMode,
          bool kHasPost>
void DispatchTyped(const SinkhornCorridorLayout& layout, const SinkhornCorridorParams& params,
                   SinkhornCorridorSchedule sched, int nsm, int l2_bytes, const ggml_tensor* node,
                   std::byte* scratch_base, cudaStream_t stream) {
  const YT* y = kHasPost ? static_cast<const YT*>(node->src[0]->data) : nullptr;
  const ggml_tensor* y_add_t = kHasPost ? node->src[8] : nullptr;
  const void* y_add_ptr = y_add_t != nullptr ? y_add_t->data : nullptr;
  const bool y_add_f16 = y_add_t != nullptr && y_add_t->type == GGML_TYPE_F16;
  const HInT* residual = static_cast<const HInT*>((kHasPost ? node->src[1] : node->src[0])->data);
  const float* post_in = kHasPost ? static_cast<const float*>(node->src[2]->data) : nullptr;
  const float* comb_in = kHasPost ? static_cast<const float*>(node->src[3]->data) : nullptr;
  const WeightT* fn = static_cast<const WeightT*>((kHasPost ? node->src[4] : node->src[1])->data);
  const float* scale = static_cast<const float*>((kHasPost ? node->src[5] : node->src[2])->data);
  const float* base = static_cast<const float*>((kHasPost ? node->src[6] : node->src[3])->data);
  const float* norm = static_cast<const float*>((kHasPost ? node->src[7] : node->src[4])->data);

  const std::int64_t post_nb1 =
      kHasPost ? static_cast<std::int64_t>(node->src[2]->nb[1] / sizeof(float)) : 0;
  const std::int64_t comb_nb1 =
      kHasPost ? static_cast<std::int64_t>(node->src[3]->nb[1] / sizeof(float)) : 0;
  const std::int64_t comb_nb2 =
      kHasPost ? static_cast<std::int64_t>(node->src[3]->nb[2] / sizeof(float)) : 0;

  auto* out_bytes = static_cast<std::byte*>(node->data);
  HOutT* h_out = kHasPost ? reinterpret_cast<HOutT*>(out_bytes + layout.h_off) : nullptr;
  constexpr bool kHasF32Norm =
      (kNormMode == 0 || kNormMode == 2 || kNormMode == 4 || kNormMode == 6);
  constexpr bool kHasF16Norm =
      (kNormMode == 1 || kNormMode == 2 || kNormMode == 5 || kNormMode == 6);
  constexpr bool kHasMxfp8Norm = (kNormMode >= 3);
  const bool mxfp8_from_f16 =
      layout.f16_normed || (layout.dual_normed && params.mxfp8_normed >= 3U);
  float* stream_normed_f32 =
      kHasF32Norm ? reinterpret_cast<float*>(out_bytes + layout.normed_off) : nullptr;
  __half* stream_normed_f16 =
      kHasF16Norm
          ? reinterpret_cast<__half*>(
                out_bytes + (layout.dual_normed ? layout.normed_f16_off : layout.normed_off))
          : nullptr;
  std::uint8_t* mxfp8_codes =
      kHasMxfp8Norm ? reinterpret_cast<std::uint8_t*>(out_bytes + layout.normed_mxfp8_off)
                    : nullptr;
  std::uint8_t* mxfp8_scales =
      kHasMxfp8Norm ? reinterpret_cast<std::uint8_t*>(out_bytes + layout.normed_mxfp8_scales_off)
                    : nullptr;
  float* post_out = reinterpret_cast<float*>(out_bytes + layout.post_off);
  float* comb_out = reinterpret_cast<float*>(out_bytes + layout.comb_off);

  const int width = static_cast<int>(layout.width);
  const int tokens = static_cast<int>(layout.rows);
  const int iters = static_cast<int>(params.iterations);

  const std::uintptr_t fn_align = sizeof(WeightT) * 4;
  const std::uintptr_t y_align = sizeof(YT) * 4;
  const std::uintptr_t h_in_align = sizeof(HInT) * 4;
  const std::uintptr_t h_out_align = sizeof(HOutT) * 4;
  const std::uintptr_t y_add_align = y_add_f16 ? 8 : 16;
  const bool norm_f32_aligned = !kHasF32Norm || AlignedPtr(stream_normed_f32, 16);
  const bool norm_f16_aligned = !kHasF16Norm || AlignedPtr(stream_normed_f16, 8);
  const bool y_add_aligned =
      !kHasPost || y_add_ptr == nullptr || AlignedPtr(y_add_ptr, y_add_align);
  const bool vec4 = ((width & 3) == 0) && AlignedPtr(residual, h_in_align) &&
                    AlignedPtr(fn, fn_align) && AlignedPtr(norm, 16) && norm_f32_aligned &&
                    norm_f16_aligned && y_add_aligned &&
                    (!kHasPost || (AlignedPtr(y, y_align) && AlignedPtr(h_out, h_out_align)));

  if (kHasMxfp8Norm || sched == SinkhornCorridorSchedule::kPrefillStrip4 ||
      sched == SinkhornCorridorSchedule::kPrefillStrip8 ||
      sched == SinkhornCorridorSchedule::kPrefillStrip16) {
    constexpr std::int64_t norm_bytes_per_elem =
        (kHasF32Norm ? 4LL : 0LL) + (kHasF16Norm ? 2LL : 0LL) + (kHasMxfp8Norm ? 1LL : 0LL);
    const bool stream_norm_st =
        l2_bytes > 0 && static_cast<std::int64_t>(tokens) * width * norm_bytes_per_elem >
                            (static_cast<std::int64_t>(l2_bytes) / 2);
    auto launch_prefill = [&](auto strip_tag) {
      constexpr int kStrip = decltype(strip_tag)::value;
      const int total_strips = std::max(1, (tokens + kStrip - 1) / kStrip);
      const std::int64_t strip_h_bytes =
          static_cast<std::int64_t>(kStrip) * width * 4 * static_cast<std::int64_t>(sizeof(HOutT));
      const int safe_nsm = std::max(1, nsm);
      int grid_strips = total_strips;
      if (kHasPost && l2_bytes > 0 && strip_h_bytes > 0) {
        const int l2_cta_cap = static_cast<int>(
            std::max<std::int64_t>(1, static_cast<std::int64_t>(l2_bytes) / (2 * strip_h_bytes)));
        grid_strips = std::min(grid_strips, std::min(safe_nsm * 2, l2_cta_cap));
      } else {
        grid_strips = std::min(grid_strips, safe_nsm * 2);
      }
      const ggml_cuda_kernel_launch_params lp(dim3(static_cast<unsigned>(grid_strips)),
                                              dim3(kPrefillThreads), 0, stream);
      if constexpr (kHasMxfp8Norm) {
        ggml_cuda_kernel_launch(
            CorridorPrefillVec4Kernel<WeightT, YT, HInT, HOutT, kNormMode, kHasPost, kStrip>, lp, y,
            y_add_ptr, y_add_f16, residual, post_in, comb_in, fn, scale, base, norm, h_out,
            stream_normed_f32, stream_normed_f16, mxfp8_codes, mxfp8_scales, post_out, comb_out,
            width, tokens, post_nb1, comb_nb1, comb_nb2, params.rms_eps, params.hc_eps, iters,
            stream_norm_st, mxfp8_from_f16);
      } else if (vec4) {
        ggml_cuda_kernel_launch(
            CorridorPrefillVec4Kernel<WeightT, YT, HInT, HOutT, kNormMode, kHasPost, kStrip>, lp, y,
            y_add_ptr, y_add_f16, residual, post_in, comb_in, fn, scale, base, norm, h_out,
            stream_normed_f32, stream_normed_f16, nullptr, nullptr, post_out, comb_out, width,
            tokens, post_nb1, comb_nb1, comb_nb2, params.rms_eps, params.hc_eps, iters,
            stream_norm_st, false);
      } else {
        ggml_cuda_kernel_launch(
            CorridorPrefillScalarKernel<WeightT, YT, HInT, HOutT, kNormMode, kHasPost, kStrip>, lp,
            y, y_add_ptr, y_add_f16, residual, post_in, comb_in, fn, scale, base, norm, h_out,
            stream_normed_f32, stream_normed_f16, post_out, comb_out, width, tokens, post_nb1,
            comb_nb1, comb_nb2, params.rms_eps, params.hc_eps, iters);
      }
    };
    if (sched == SinkhornCorridorSchedule::kPrefillStrip16) {
      launch_prefill(std::integral_constant<int, 16>{});
    } else if (sched == SinkhornCorridorSchedule::kPrefillStrip8) {
      launch_prefill(std::integral_constant<int, 8>{});
    } else {
      launch_prefill(std::integral_constant<int, 4>{});
    }
    return;
  }

  if constexpr (!kHasMxfp8Norm) {
    const SplitKGeometry geom = ComputeSplitKGeometry(nsm, width, tokens);
    float* partials = reinterpret_cast<float*>(scratch_base + geom.partials_off);
    float* pre_scratch = reinterpret_cast<float*>(scratch_base + geom.pre_off);
    float* ss_partial = reinterpret_cast<float*>(scratch_base + geom.ss_partial_off);
    using HSrcT = std::conditional_t<kHasPost, HOutT, HInT>;
    const HSrcT* h_src = nullptr;
    if constexpr (kHasPost) {
      h_src = h_out;
    } else {
      h_src = residual;
    }

    const ggml_cuda_kernel_launch_params mix_lp(dim3(static_cast<unsigned>(geom.chunks)),
                                                dim3(kDecodeMixThreads), 0, stream);
    if (vec4) {
      if (tokens == 1) {
        ggml_cuda_kernel_launch(
            CorridorDecodeMixVec4Kernel<WeightT, YT, HInT, HOutT, kHasPost, true>, mix_lp, y,
            y_add_ptr, y_add_f16, residual, post_in, comb_in, fn, h_out, partials, width, tokens,
            geom.chunk_w, geom.chunks, post_nb1, comb_nb1, comb_nb2);
      } else {
        ggml_cuda_kernel_launch(
            CorridorDecodeMixVec4Kernel<WeightT, YT, HInT, HOutT, kHasPost, false>, mix_lp, y,
            y_add_ptr, y_add_f16, residual, post_in, comb_in, fn, h_out, partials, width, tokens,
            geom.chunk_w, geom.chunks, post_nb1, comb_nb1, comb_nb2);
      }
    } else {
      ggml_cuda_kernel_launch(CorridorDecodeMixScalarKernel<WeightT, YT, HInT, HOutT, kHasPost>,
                              mix_lp, y, y_add_ptr, y_add_f16, residual, post_in, comb_in, fn,
                              h_out, partials, width, tokens, geom.chunk_w, geom.chunks, post_nb1,
                              comb_nb1, comb_nb2);
    }

    if (sched == SinkhornCorridorSchedule::kSplitKSingleFinish) {
      if (vec4) {
        if (width <= 1024) {
          const ggml_cuda_kernel_launch_params lp(dim3(static_cast<unsigned>(tokens)), dim3(256), 0,
                                                  stream);
          ggml_cuda_kernel_launch(CorridorDecodeFinishSingleKernel<HSrcT, 256, true, kNormMode>, lp,
                                  partials, h_src, scale, base, norm, stream_normed_f32,
                                  stream_normed_f16, post_out, comb_out, width, geom.chunks,
                                  params.rms_eps, params.hc_eps, iters);
        } else {
          const ggml_cuda_kernel_launch_params lp(dim3(static_cast<unsigned>(tokens)), dim3(1024),
                                                  0, stream);
          ggml_cuda_kernel_launch(CorridorDecodeFinishSingleKernel<HSrcT, 1024, true, kNormMode>,
                                  lp, partials, h_src, scale, base, norm, stream_normed_f32,
                                  stream_normed_f16, post_out, comb_out, width, geom.chunks,
                                  params.rms_eps, params.hc_eps, iters);
        }
      } else {
        const ggml_cuda_kernel_launch_params lp(dim3(static_cast<unsigned>(tokens)), dim3(1024), 0,
                                                stream);
        ggml_cuda_kernel_launch(CorridorDecodeFinishSingleKernel<HSrcT, 1024, false, kNormMode>, lp,
                                partials, h_src, scale, base, norm, stream_normed_f32,
                                stream_normed_f16, post_out, comb_out, width, geom.chunks,
                                params.rms_eps, params.hc_eps, iters);
      }
      return;
    }

    ggml_cuda_kernel_launch(
        CorridorDecodeSinkhornKernel,
        ggml_cuda_kernel_launch_params(dim3(static_cast<unsigned>(tokens)), dim3(128), 0, stream),
        partials, scale, base, pre_scratch, post_out, comb_out, width, geom.chunks, params.rms_eps,
        params.hc_eps, iters);
    const ggml_cuda_kernel_launch_params pre_lp(
        dim3(static_cast<unsigned>(geom.chunks_pre), static_cast<unsigned>(tokens)),
        dim3(kDecodePreThreads), 0, stream);
    if (vec4) {
      ggml_cuda_kernel_launch(CorridorDecodeFoldKernel<HSrcT, true, kNormMode>, pre_lp, h_src,
                              pre_scratch, stream_normed_f32, ss_partial, width, geom.chunk_pre_w,
                              geom.chunks_pre);
      ggml_cuda_kernel_launch(CorridorDecodeNormKernel<HSrcT, true, kNormMode>, pre_lp, h_src,
                              pre_scratch, ss_partial, norm, stream_normed_f32, stream_normed_f16,
                              width, geom.chunk_pre_w, geom.chunks_pre, params.rms_eps);
    } else {
      ggml_cuda_kernel_launch(CorridorDecodeFoldKernel<HSrcT, false, kNormMode>, pre_lp, h_src,
                              pre_scratch, stream_normed_f32, ss_partial, width, geom.chunk_pre_w,
                              geom.chunks_pre);
      ggml_cuda_kernel_launch(CorridorDecodeNormKernel<HSrcT, false, kNormMode>, pre_lp, h_src,
                              pre_scratch, ss_partial, norm, stream_normed_f32, stream_normed_f16,
                              width, geom.chunk_pre_w, geom.chunks_pre, params.rms_eps);
    }
  }
}

SinkhornCorridorSchedule ResolveAutoSchedule(int nsm, int tokens) {
  const int safe_nsm = std::max(1, nsm);
  if (tokens <= std::max(32, safe_nsm)) return SinkhornCorridorSchedule::kSplitKSingleFinish;
  if (tokens <= 2 * safe_nsm) return SinkhornCorridorSchedule::kSplitKMultiSmFinish;
  return SinkhornCorridorSchedule::kPrefillStrip4;
}

}  // namespace

std::expected<std::uint64_t, KernelFailure> PlanSinkhornCorridor(const LaunchContext& launch,
                                                                 const ggml_tensor* node) {
  if (auto checked = CheckSinkhornCorridor(node); !checked) {
    return std::unexpected(checked.error());
  }
  const auto params = SinkhornCorridorParamsOf(node);
  if (params.mxfp8_normed != 0U) {
    return std::uint64_t{0};
  }
  const bool has_post = params.has_post != 0U;
  const ggml_tensor* x = has_post ? node->src[1] : node->src[0];
  const int width = static_cast<int>(x->ne[0]);
  const int tokens = static_cast<int>(x->ne[2]);
  const int nsm = Device(launch).nsm;
  const auto sched = ResolveAutoSchedule(nsm, tokens);
  if (sched == SinkhornCorridorSchedule::kPrefillStrip4 ||
      sched == SinkhornCorridorSchedule::kPrefillStrip8 ||
      sched == SinkhornCorridorSchedule::kPrefillStrip16) {
    return std::uint64_t{0};
  }
  return ComputeSplitKGeometry(nsm, width, tokens).total_bytes;
}

std::expected<void, KernelFailure> RunSinkhornCorridorWithSchedule(
    LaunchContext& launch, ggml_tensor* node, SinkhornCorridorSchedule schedule) {
  if (auto checked = CheckSinkhornCorridor(node); !checked) {
    return checked;
  }
  const auto params = SinkhornCorridorParamsOf(node);
  const bool has_post = params.has_post != 0U;
  const bool f16_normed = params.f16_normed == 1U;
  const bool dual_normed = params.f16_normed == 2U;
  const bool bf16_h_out = params.bf16_h_out == 1U;
  const std::uint32_t mxfp8_normed = params.mxfp8_normed;
  const bool y_f16 = has_post && node->src[0]->type == GGML_TYPE_F16;
  const ggml_tensor* x = has_post ? node->src[1] : node->src[0];
  const bool bf16_h_in = has_post && x->type == GGML_TYPE_BF16;
  const ggml_tensor* fn = has_post ? node->src[4] : node->src[1];
  const bool shifted = !has_post && node->src[5] != nullptr;
  const auto layout = *SinkhornCorridorShape(
      static_cast<std::uint64_t>(x->ne[0]), params.streams, static_cast<std::uint64_t>(x->ne[2]),
      has_post, f16_normed, dual_normed, bf16_h_out, mxfp8_normed, shifted);
  if (shifted) {
    const HcShiftSinkhornParams shift{.width = static_cast<std::uint32_t>(layout.width),
                                      .streams = params.streams,
                                      .iterations = params.iterations,
                                      .norm_eps = params.rms_eps,
                                      .hc_eps = params.hc_eps,
                                      .shifted = true};
    const auto input = [&](int i) { return static_cast<const float*>(node->src[i]->data); };
    const auto output = [&](std::uint64_t off) {
      return static_cast<float*>(node->data) + off / sizeof(float);
    };
    return launch.Run(base::Bytes(0), [&](ggml_backend_cuda_context& context) {
      CUDA_CHECK(static_cast<cudaError_t>(LaunchHcShiftSinkhorn(
          input(0), input(1), input(2), input(3), input(5), input(4), output(layout.normed_off),
          output(layout.next_pre_off), output(layout.post_off), output(layout.comb_off),
          static_cast<std::uint32_t>(layout.rows), shift, context.stream())));
    });
  }
  const int width = static_cast<int>(layout.width);
  const int tokens = static_cast<int>(layout.rows);
  const int device = launch.device();
  const int nsm = Device(launch).nsm;
  const int l2_bytes = QueryL2CacheBytes(device);

  SinkhornCorridorSchedule resolved =
      schedule == SinkhornCorridorSchedule::kAuto ? ResolveAutoSchedule(nsm, tokens) : schedule;
  if (mxfp8_normed != 0U && resolved != SinkhornCorridorSchedule::kPrefillStrip4 &&
      resolved != SinkhornCorridorSchedule::kPrefillStrip8 &&
      resolved != SinkhornCorridorSchedule::kPrefillStrip16) {
    resolved = SinkhornCorridorSchedule::kPrefillStrip4;
  }

  const std::uint64_t scratch_bytes = (resolved == SinkhornCorridorSchedule::kSplitKSingleFinish ||
                                       resolved == SinkhornCorridorSchedule::kSplitKMultiSmFinish)
                                          ? ComputeSplitKGeometry(nsm, width, tokens).total_bytes
                                          : 0ULL;

  return launch.Run(base::Bytes(scratch_bytes), [&](ggml_backend_cuda_context& context) {
    std::size_t alloc_size = 0;
    std::byte* scratch_ptr =
        scratch_bytes > 0
            ? static_cast<std::byte*>(context.pool().alloc(scratch_bytes, &alloc_size))
            : nullptr;
    const cudaStream_t stream = context.stream();
    auto dispatch_norm = [&](auto weight_tag, auto y_tag, auto hin_tag, auto hout_tag,
                             auto has_post_tag) {
      using WeightT = decltype(weight_tag);
      using YT = decltype(y_tag);
      using HInT = decltype(hin_tag);
      using HOutT = decltype(hout_tag);
      constexpr bool kPost = decltype(has_post_tag)::value;
      if (mxfp8_normed != 0U) {
        const bool has_f32 = (!f16_normed && !dual_normed && mxfp8_normed == 2U) ||
                             (dual_normed && mxfp8_normed != 1U);
        const bool has_f16 =
            (f16_normed && mxfp8_normed == 2U) || (dual_normed && mxfp8_normed != 3U);
        if (!has_f32 && !has_f16) {
          DispatchTyped<WeightT, YT, HInT, HOutT, 3, kPost>(layout, params, resolved, nsm, l2_bytes,
                                                            node, scratch_ptr, stream);
        } else if (has_f32 && !has_f16) {
          DispatchTyped<WeightT, YT, HInT, HOutT, 4, kPost>(layout, params, resolved, nsm, l2_bytes,
                                                            node, scratch_ptr, stream);
        } else if (!has_f32 && has_f16) {
          DispatchTyped<WeightT, YT, HInT, HOutT, 5, kPost>(layout, params, resolved, nsm, l2_bytes,
                                                            node, scratch_ptr, stream);
        } else {
          DispatchTyped<WeightT, YT, HInT, HOutT, 6, kPost>(layout, params, resolved, nsm, l2_bytes,
                                                            node, scratch_ptr, stream);
        }
      } else if (dual_normed) {
        DispatchTyped<WeightT, YT, HInT, HOutT, 2, kPost>(layout, params, resolved, nsm, l2_bytes,
                                                          node, scratch_ptr, stream);
      } else if (f16_normed) {
        DispatchTyped<WeightT, YT, HInT, HOutT, 1, kPost>(layout, params, resolved, nsm, l2_bytes,
                                                          node, scratch_ptr, stream);
      } else {
        DispatchTyped<WeightT, YT, HInT, HOutT, 0, kPost>(layout, params, resolved, nsm, l2_bytes,
                                                          node, scratch_ptr, stream);
      }
    };
    auto dispatch_h = [&](auto weight_tag, auto y_tag) {
      if (bf16_h_in) {
        if (bf16_h_out) {
          dispatch_norm(weight_tag, y_tag, __nv_bfloat16{}, __nv_bfloat16{}, std::true_type{});
        } else {
          dispatch_norm(weight_tag, y_tag, __nv_bfloat16{}, float{}, std::true_type{});
        }
      } else {
        if (bf16_h_out) {
          dispatch_norm(weight_tag, y_tag, float{}, __nv_bfloat16{}, std::true_type{});
        } else {
          dispatch_norm(weight_tag, y_tag, float{}, float{}, std::true_type{});
        }
      }
    };
    auto launch_fn = [&](auto weight_tag) {
      if (has_post) {
        if (y_f16) {
          dispatch_h(weight_tag, __half{});
        } else {
          dispatch_h(weight_tag, float{});
        }
      } else {
        dispatch_norm(weight_tag, float{}, float{}, float{}, std::false_type{});
      }
    };
    switch (fn->type) {
      case GGML_TYPE_F16:
        launch_fn(__half{});
        break;
      case GGML_TYPE_BF16:
        launch_fn(__nv_bfloat16{});
        break;
      default:
        launch_fn(float{});
        break;
    }
    if (scratch_ptr != nullptr) {
      context.pool().free(scratch_ptr, alloc_size);
    }
  });
}

std::expected<void, KernelFailure> RunSinkhornCorridor(LaunchContext& launch, ggml_tensor* node) {
  return RunSinkhornCorridorWithSchedule(launch, node, SinkhornCorridorSchedule::kAuto);
}

}  // namespace llmp::kernels::ggml
