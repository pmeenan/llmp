// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// fp4_gemm.h Quantize, GluQuantize and Alpha (slice NV4P): a declared-W4A4
// product's input rows quantized to NVFP4 as llmp.nvfp4.gemm.cutlass
// quantizes them (kernels/ggml/llmp_moe.cu QuantizeDenseRows, BlockAmax and
// QuantizeBlock, whose block step is GGML's quantize_mmq_nvfp4 and
// nvfp4_native_scale_error, ggml/src/ggml-cuda/quantize.cu, MIT,
// LICENSES/MIT.txt), compiled as that unit is (-use_fast_math,
// CMakeLists.txt) so that every code and scale is the same. GluQuantize
// computes each value as GGML's CUDA GLU does (fp8_glu.cu's formulas, the
// same flags) and quantizes it without storing it: it reads the GLU's
// sources twice (the row's max, then its blocks), as the separate GLU and
// quantization would read the GLU's output.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <type_traits>

#include "kernels/decode/fp4_gemm.h"
#include "kernels/device/device_features.cuh"

namespace llmp::kernels::decode::fp4 {

namespace {

constexpr int kSub = static_cast<int>(kBlock);
constexpr unsigned kThreads = 128;  // QuantizeDenseRows' block
// Maximum K for single-pass shared-memory staging in RmsNormQuantizeFp4Kernel:
// 8192 * 4 = 32 KiB <= 48 KiB default SMEM per block (covers all hidden_size <= 8192).
constexpr std::uint32_t kNormSmemMaxK = 8192;

__device__ __forceinline__ void PdlSync() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  asm volatile("" : : : "memory");
}

__device__ __forceinline__ void PdlLc() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename KernelFn, typename... Args>
int LaunchPdl(KernelFn fn, dim3 grid, dim3 block, std::size_t smem, cudaStream_t stream,
              Args... args) {
  int device = -1;
  bool pdl = false;
  if (cudaGetDevice(&device) == cudaSuccess && device >= 0 && device < 64) {
    static std::array<std::atomic<int>, 64> cache{};
    const auto idx = static_cast<std::size_t>(device);
    const int cached = cache[idx].load(std::memory_order_relaxed);
    if (cached != 0) {
      pdl = cached == 2;
    } else {
      cudaFuncAttributes attr{};
      pdl = ::llmp::kernels::device::SupportsPdl(device) &&
            cudaFuncGetAttributes(&attr, fn) == cudaSuccess && attr.binaryVersion >= 90 &&
            attr.ptxVersion >= 90;
      cache[idx].store(pdl ? 2 : 1, std::memory_order_relaxed);
    }
  }
  if (pdl) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = smem;
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;
    const cudaError_t err = cudaLaunchKernelEx(&config, fn, args...);
    return static_cast<int>(err);
  }
  fn<<<grid, block, smem, stream>>>(args...);
  return static_cast<int>(cudaPeekAtLastError());
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define LLMP_FP4_DEVICE 1
#endif

#if defined(LLMP_FP4_DEVICE)
// common.cuh's ggml_cuda_ue4m3_to_fp32 and ggml_cuda_fp32_to_ue4m3 (the
// FP8_AVAILABLE and BLACKWELL_MMA_AVAILABLE branches).
__device__ __forceinline__ float Ue4m3ToF32(std::uint8_t x) {
  const std::uint32_t bits = x * (x != 0x7F && x != 0xFF);
  const __nv_fp8_e4m3 xf = *reinterpret_cast<const __nv_fp8_e4m3*>(&bits);
  return static_cast<float>(xf) / 2;
}
__device__ __forceinline__ std::uint8_t F32ToUe4m3(float x) {
  if (!(x > 0.0f)) return 0;
  const __nv_fp8_e4m3 xf(x);
  return xf.__x;
}

// quantize.cu's nvfp4_native_scale_error: the squared error of a block
// quantized at `scale` over pre-scaled magnitudes `av[k] = fabsf(vals[k] *
// inv_col_scale)` (hoisted out of the 5-point loop; bit-identical because
// E2M1 quantization is symmetric: |q(x)| == q(|x|) and dq(q(|x|)) >= 0).
__device__ __forceinline__ float ScaleError(const float av[kSub], const float inv_scale,
                                            const float scale) {
  const float scale_dequant = 2.0f * scale;
  float err = 0.0f;
#pragma unroll
  for (int k = 0; k < kSub; k += 4) {
    const __nv_fp4x4_e2m1 q(make_float4(av[k + 0] * inv_scale, av[k + 1] * inv_scale,
                                        av[k + 2] * inv_scale, av[k + 3] * inv_scale));
    const __nv_fp4x4_storage_t q_storage = q.__x;
    const auto q_lo = static_cast<__nv_fp4x2_storage_t>(q_storage);
    const auto q_hi = static_cast<__nv_fp4x2_storage_t>(q_storage >> 8U);
    const __half2_raw hraw2_lo = __nv_cvt_fp4x2_to_halfraw2(q_lo, __NV_E2M1);
    const __half2_raw hraw2_hi = __nv_cvt_fp4x2_to_halfraw2(q_hi, __NV_E2M1);
    const float2 dq_lo = __half22float2(static_cast<__half2>(hraw2_lo));
    const float2 dq_hi = __half22float2(static_cast<__half2>(hraw2_hi));
    const float err0 = fmaf(-dq_lo.x, scale_dequant, av[k + 0]);
    const float err1 = fmaf(-dq_lo.y, scale_dequant, av[k + 1]);
    const float err2 = fmaf(-dq_hi.x, scale_dequant, av[k + 2]);
    const float err3 = fmaf(-dq_hi.y, scale_dequant, av[k + 3]);
    err = fmaf(err0, err0, err);
    err = fmaf(err1, err1, err);
    err = fmaf(err2, err2, err);
    err = fmaf(err3, err3, err);
  }
  return err;
}

// quantize_mmq_nvfp4's block step: the E4M3 scale code and the 16 E2M1
// codes (element 2i in the low nibble of byte i) of `vals` under the row's
// inverse scale.
__device__ __forceinline__ std::uint8_t QuantizeBlock(const float vals[kSub], float inv_col_scale,
                                                      uint2& codes) {
  float av[kSub];
  float amax_sub = 0.0f;
#pragma unroll
  for (int k = 0; k < kSub; ++k) {
    av[k] = fabsf(vals[k] * inv_col_scale);
    amax_sub = fmaxf(amax_sub, av[k]);
  }
  if (amax_sub == 0.0f) {
    codes = make_uint2(0U, 0U);
    return 0;
  }
  constexpr int kOffsets[5] = {0, -1, 1, -2, 2};
  const int first = static_cast<int>(F32ToUe4m3(amax_sub / 6.0f));
  auto code = static_cast<std::uint8_t>(first);
  float scale = Ue4m3ToF32(code);
  float best = ScaleError(av, scale > 0.0f ? 0.5f / scale : 0.0f, scale);
#pragma unroll
  for (int i = 1; i < 5; ++i) {
    const int test = first + kOffsets[i];
    if (test < 0 || test > 0x7e) {
      continue;
    }
    const float test_scale = Ue4m3ToF32(static_cast<std::uint8_t>(test));
    const float err = ScaleError(av, test_scale > 0.0f ? 0.5f / test_scale : 0.0f, test_scale);
    if (err < best) {
      best = err;
      code = static_cast<std::uint8_t>(test);
      scale = test_scale;
    }
  }
  const float inv_scale = scale > 0.0f ? 0.5f / scale : 0.0f;
  const float s = inv_col_scale * inv_scale;
  std::uint32_t words[2];
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    const __nv_fp4x4_e2m1 lo(make_float4(vals[(8 * w) + 0] * s, vals[(8 * w) + 1] * s,
                                         vals[(8 * w) + 2] * s, vals[(8 * w) + 3] * s));
    const __nv_fp4x4_e2m1 hi(make_float4(vals[(8 * w) + 4] * s, vals[(8 * w) + 5] * s,
                                         vals[(8 * w) + 6] * s, vals[(8 * w) + 7] * s));
    words[w] = static_cast<std::uint32_t>(lo.__x) | (static_cast<std::uint32_t>(hi.__x) << 16U);
  }
  codes = make_uint2(words[0], words[1]);
  return code;
}

// BlockAmax's block reduction of a thread's partial max, then the row
// scale amax / (6 · 448).
__device__ float RowScale(float amax, float* warp_amax) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));
  }
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int warp = static_cast<int>(threadIdx.x) / 32;
  if (lane == 0) {
    warp_amax[warp] = amax;
  }
  __syncthreads();
  if (warp == 0) {
    amax = lane < static_cast<int>(blockDim.x / 32) ? warp_amax[lane] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));
    }
    if (lane == 0) {
      warp_amax[0] = amax / (6.0f * 448.0f);
    }
  }
  __syncthreads();
  return warp_amax[0];
}

// fp8_glu.cu's GGML formulas (unary.cuh, unary.cu), verbatim.
__device__ __forceinline__ float SiluSingle(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float GeluSingle(float x) {
  const float GELU_COEF_A = 0.044715f;                               // NOLINT
  const float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;  // NOLINT
  return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x)));
}
__device__ __forceinline__ float GeluErf(float x) {
  const float SQRT_2_INV = 0.70710678118654752440084436210484f;  // NOLINT
  return 0.5f * x * (1.0f + erff(x * SQRT_2_INV));
}
__device__ __forceinline__ float SwigluOaiSingle(float x, float g, float alpha, float limit) {
  x = fminf(x, limit);
  g = fmaxf(fminf(g, limit), -limit);
  float out_glu = x / (1.0f + expf(-x * alpha));
  out_glu = out_glu * (1.0f + g);
  return out_glu;
}
__device__ __forceinline__ float SwigluClampSingle(float gate, float up, float limit) {
  gate = fminf(gate, limit);
  up = fmaxf(fminf(up, limit), -limit);
  return SiluSingle(gate) * up;
}
__device__ __forceinline__ float SwigluSoftcapSingle(float gate, float up, float gate_cap,
                                                     float up_cap) {
  const float sig = 1.0f / (1.0f + expf(-gate));
  const float gc = gate_cap * tanhf(gate * __fdiv_rn(1.0f, gate_cap));
  const float uc = up_cap * tanhf(up * __fdiv_rn(1.0f, up_cap));
  return (gc * sig) * uc;
}
#endif  // defined(LLMP_FP4_DEVICE)

// The quantization's source: x's values, or a GLU's of (gate, up).
// Coherent loads (no __ldg) so PDL kernels never hoist producer-written reads
// ahead of cudaGridDependencySynchronize() (RE-069).
struct Plain {
  const float* x;
  std::uint64_t stride;
  __device__ __forceinline__ float Value(int t, int i) const {
    return x[(static_cast<std::int64_t>(t) * stride) + i];
  }
  __device__ __forceinline__ float4 Load(int t, int i) const {
    return *reinterpret_cast<const float4*>(x + (static_cast<std::int64_t>(t) * stride) + i);
  }
  __device__ __forceinline__ float LoadBlock(int t, int col, float vals[kSub]) const {
    const auto* xp =
        reinterpret_cast<const float4*>(x + (static_cast<std::int64_t>(t) * stride) + col);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 v = xp[i];
      vals[(4 * i) + 0] = v.x;
      vals[(4 * i) + 1] = v.y;
      vals[(4 * i) + 2] = v.z;
      vals[(4 * i) + 3] = v.w;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    return amax;
  }
};
template <fp8::GluForm F>
struct Gated {
  const float* gate;
  std::uint64_t gate_stride;
  const float* up;
  std::uint64_t up_stride;
  float limit;
  float alpha;
#if defined(LLMP_FP4_DEVICE)
  __device__ __forceinline__ float One(float g, float u) const {
    if constexpr (F == fp8::GluForm::kSwiGlu) {
      return SiluSingle(g) * u;
    } else if constexpr (F == fp8::GluForm::kGeGluTanh) {
      return GeluSingle(g) * u;
    } else if constexpr (F == fp8::GluForm::kGeGluErf) {
      return GeluErf(g) * u;
    } else if constexpr (F == fp8::GluForm::kSwiGluClamp) {
      return SwigluClampSingle(g, u, limit);
    } else if constexpr (F == fp8::GluForm::kSwiGluSoftcap) {
      return SwigluSoftcapSingle(g, u, limit, alpha);
    } else {
      return SwigluOaiSingle(g, u, alpha, limit);
    }
  }
#endif
  __device__ __forceinline__ float Value(int t, int i) const {
#if defined(LLMP_FP4_DEVICE)
    return One(gate[(static_cast<std::int64_t>(t) * gate_stride) + i],
               up[(static_cast<std::int64_t>(t) * up_stride) + i]);
#else
    return 0.0f;
#endif
  }
  __device__ __forceinline__ float4 Load(int t, int i) const {
#if defined(LLMP_FP4_DEVICE)
    const float4 g =
        *reinterpret_cast<const float4*>(gate + (static_cast<std::int64_t>(t) * gate_stride) + i);
    const float4 u =
        *reinterpret_cast<const float4*>(up + (static_cast<std::int64_t>(t) * up_stride) + i);
    return make_float4(One(g.x, u.x), One(g.y, u.y), One(g.z, u.z), One(g.w, u.w));
#else
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#endif
  }
  __device__ __forceinline__ float LoadBlock(int t, int col, float vals[kSub]) const {
#if defined(LLMP_FP4_DEVICE)
    const auto* gp =
        reinterpret_cast<const float4*>(gate + (static_cast<std::int64_t>(t) * gate_stride) + col);
    const auto* up_p =
        reinterpret_cast<const float4*>(up + (static_cast<std::int64_t>(t) * up_stride) + col);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 g = gp[i];
      const float4 u = up_p[i];
      const float v0 = One(g.x, u.x);
      const float v1 = One(g.y, u.y);
      const float v2 = One(g.z, u.z);
      const float v3 = One(g.w, u.w);
      vals[(4 * i) + 0] = v0;
      vals[(4 * i) + 1] = v1;
      vals[(4 * i) + 2] = v2;
      vals[(4 * i) + 3] = v3;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    return amax;
#else
    return 0.0f;
#endif
  }
};

template <fp8::GluForm F>
struct GatedBf16 {
  const __nv_bfloat16* gate;
  std::uint64_t gate_stride;
  const __nv_bfloat16* up;
  std::uint64_t up_stride;
  float limit;
  float alpha;
#if defined(LLMP_FP4_DEVICE)
  __device__ __forceinline__ float One(float g, float u) const {
    if constexpr (F == fp8::GluForm::kSwiGlu) {
      return SiluSingle(g) * u;
    } else if constexpr (F == fp8::GluForm::kGeGluTanh) {
      return GeluSingle(g) * u;
    } else if constexpr (F == fp8::GluForm::kGeGluErf) {
      return GeluErf(g) * u;
    } else if constexpr (F == fp8::GluForm::kSwiGluClamp) {
      return SwigluClampSingle(g, u, limit);
    } else if constexpr (F == fp8::GluForm::kSwiGluSoftcap) {
      return SwigluSoftcapSingle(g, u, limit, alpha);
    } else {
      return SwigluOaiSingle(g, u, alpha, limit);
    }
  }
  __device__ __forceinline__ static float2 UnpackBf16x2(std::uint32_t w) {
    __nv_bfloat162 b2;
    static_assert(sizeof(b2) == sizeof(w));
    memcpy(&b2, &w, sizeof(w));
    return __bfloat1622float2(b2);
  }
#endif
  __device__ __forceinline__ float Value(int t, int i) const {
#if defined(LLMP_FP4_DEVICE)
    return One(__bfloat162float(gate[(static_cast<std::int64_t>(t) * gate_stride) + i]),
               __bfloat162float(up[(static_cast<std::int64_t>(t) * up_stride) + i]));
#else
    return 0.0f;
#endif
  }
  __device__ __forceinline__ float4 Load(int t, int i) const {
#if defined(LLMP_FP4_DEVICE)
    const __nv_bfloat16* gp = gate + (static_cast<std::int64_t>(t) * gate_stride) + i;
    const __nv_bfloat16* up_p = up + (static_cast<std::int64_t>(t) * up_stride) + i;
    if (((reinterpret_cast<std::uintptr_t>(gp) & 3U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(up_p) & 3U) == 0U)) {
      const auto* g2 = reinterpret_cast<const __nv_bfloat162*>(gp);
      const auto* u2 = reinterpret_cast<const __nv_bfloat162*>(up_p);
      const float2 g0 = __bfloat1622float2(g2[0]);
      const float2 g1 = __bfloat1622float2(g2[1]);
      const float2 u0 = __bfloat1622float2(u2[0]);
      const float2 u1 = __bfloat1622float2(u2[1]);
      return make_float4(One(g0.x, u0.x), One(g0.y, u0.y), One(g1.x, u1.x), One(g1.y, u1.y));
    }
    return make_float4(One(__bfloat162float(gp[0]), __bfloat162float(up_p[0])),
                       One(__bfloat162float(gp[1]), __bfloat162float(up_p[1])),
                       One(__bfloat162float(gp[2]), __bfloat162float(up_p[2])),
                       One(__bfloat162float(gp[3]), __bfloat162float(up_p[3])));
#else
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#endif
  }
  // 16 BF16 values = 32 bytes = 2x uint4 (128-bit coalesced vector loads).
  __device__ __forceinline__ float LoadBlock(int t, int col, float vals[kSub]) const {
#if defined(LLMP_FP4_DEVICE)
    const __nv_bfloat16* gp = gate + (static_cast<std::int64_t>(t) * gate_stride) + col;
    const __nv_bfloat16* up_p = up + (static_cast<std::int64_t>(t) * up_stride) + col;
    const auto g_addr = reinterpret_cast<std::uintptr_t>(gp);
    const auto u_addr = reinterpret_cast<std::uintptr_t>(up_p);
    const bool aligned16 = ((g_addr & 15U) == 0U) && ((u_addr & 15U) == 0U);
    const bool aligned4 = ((g_addr & 3U) == 0U) && ((u_addr & 3U) == 0U);
    float amax = 0.0f;
    auto step2 = [&](std::uint32_t gw, std::uint32_t uw, int out_idx) {
      const float2 gf = UnpackBf16x2(gw);
      const float2 uf = UnpackBf16x2(uw);
      const float v0 = One(gf.x, uf.x);
      const float v1 = One(gf.y, uf.y);
      vals[out_idx + 0] = v0;
      vals[out_idx + 1] = v1;
      amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
    };
    if (aligned16 || aligned4) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint4 gv{};
        uint4 uv{};
        if (aligned16) {
          gv = reinterpret_cast<const uint4*>(gp)[h];
          uv = reinterpret_cast<const uint4*>(up_p)[h];
        } else {
          const auto* g2 = reinterpret_cast<const std::uint32_t*>(gp + (8 * h));
          const auto* u2 = reinterpret_cast<const std::uint32_t*>(up_p + (8 * h));
          gv = make_uint4(g2[0], g2[1], g2[2], g2[3]);
          uv = make_uint4(u2[0], u2[1], u2[2], u2[3]);
        }
        step2(gv.x, uv.x, (8 * h) + 0);
        step2(gv.y, uv.y, (8 * h) + 2);
        step2(gv.z, uv.z, (8 * h) + 4);
        step2(gv.w, uv.w, (8 * h) + 6);
      }
    } else {
#pragma unroll
      for (int j = 0; j < kSub; ++j) {
        const float v = One(__bfloat162float(gp[j]), __bfloat162float(up_p[j]));
        vals[j] = v;
        amax = fmaxf(amax, fabsf(v));
      }
    }
    return amax;
#else
    return 0.0f;
#endif
  }
};

// GGML's rms_norm_f32 reduction order (identical to fp8_glu.cu NormOrderOf).
constexpr int kNormThreads = 1024;
struct NormOrder {
  int block = 0;
  int vpt = 0;
  bool vec = false;
};
__host__ __device__ constexpr NormOrder NormOrderOf(std::uint32_t n) {
  const std::uint32_t n4 = n / 4U;
  if (n4 <= 32U) return {32, 1, true};
  if (n4 <= 128U) return {128, 1, true};
  if (n4 <= 256U) return {256, 1, true};
  if (n4 <= 512U) return {512, 1, true};
  if (n4 <= 1024U) return {1024, 1, true};
  if (n4 <= 4096U) return {1024, 4, true};
  return {1024, 1, false};
}
#if defined(LLMP_FP4_DEVICE)
__device__ __forceinline__ float NormWarpSum(float x) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xFFFFFFFFU, x, o);
  return x;
}
__device__ float NormRowScale(const float* x, std::uint32_t n, float eps, float* shared,
                              NormOrder order, float4* s_x4) {
  const int tid = static_cast<int>(threadIdx.x);
  float tmp = 0.0f;
  if (tid < order.block) {
    if (order.vec) {
      const auto* x4 = reinterpret_cast<const float4*>(x);
      const std::uint32_t n4 = n / 4U;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const std::uint32_t i = static_cast<std::uint32_t>(tid + k * order.block);
        if (k < order.vpt && i < n4) {
          const float4 v = x4[i];
          if (s_x4 != nullptr) s_x4[i] = v;
          tmp += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
      }
    } else {
      for (std::uint32_t col = static_cast<std::uint32_t>(tid); col < n;
           col += static_cast<std::uint32_t>(order.block)) {
        const float xi = x[col];
        tmp += xi * xi;
      }
    }
  }
  tmp = NormWarpSum(tmp);
  if (tid % 32 == 0) shared[tid / 32] = tmp;
  __syncthreads();
  tmp = NormWarpSum(shared[tid % 32]);
  __syncthreads();
  const float inverse = 1.0f / static_cast<float>(n);
  return rsqrtf(order.vec && order.vpt == 1 ? __fadd_rn(__fmul_rn(tmp, inverse), eps)
                                            : __fmaf_rn(tmp, inverse, eps));
}
#endif

// Fused rms_norm(x, eps) * weight + NVFP4 quantization for k <= 16384
// (nblocks <= 1024, so each active thread holds its single 16-value block in
// registers across the row-amax reduction). For k <= kNormSmemMaxK (8192),
// NormRowScale stages x4 into dynamic SMEM during pass 1 so pass 2 reads from
// SMEM with zero second global read of x, zero extra barriers, and exact
// GGML rms_norm_f32 reduction order. Bit-identical to GGML rms_norm_f32 +
// QuantizeRowsKernel (+ ToBf16).
template <int kEmitMode>
__global__ void __launch_bounds__(kNormThreads)
    RmsNormQuantizeFp4Kernel(const float* x, std::uint64_t x_stride,
                             const float* __restrict__ weight, float eps, int rows,
                             std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales,
                             float* __restrict__ out, void* __restrict__ normed, int k,
                             NormOrder order, bool use_smem) {
#if defined(LLMP_FP4_DEVICE)
  extern __shared__ float4 s_x4[];
  __shared__ float shared[32];
  PdlSync();
  const int t = static_cast<int>(blockIdx.x);
  const int nblocks = k / kSub;
  const auto blocks = static_cast<std::uint64_t>(nblocks);
  if (t >= rows) {
    PdlLc();
    if (threadIdx.x == 0) out[t] = 0.0f;
    for (int b = static_cast<int>(threadIdx.x); b < nblocks; b += blockDim.x) {
      scales[AtomOffset(static_cast<std::uint64_t>(t), static_cast<std::uint64_t>(b), blocks)] = 0;
    }
    return;
  }
  const float* xr = x + (static_cast<std::int64_t>(t) * x_stride);
  const float norm_scale = NormRowScale(xr, static_cast<std::uint32_t>(k), eps, shared, order,
                                        use_smem ? s_x4 : nullptr);
  const int b = static_cast<int>(threadIdx.x);
  float vals[kSub];
  float amax = 0.0f;
  if (b < nblocks) {
    const std::uint64_t row_off = static_cast<std::uint64_t>(t) * k;
#pragma unroll
    for (int i = 0; i < kSub; i += 4) {
      const int col = (b * kSub) + i;
      const float4 vx =
          use_smem ? s_x4[(b * 4) + (i / 4)] : *reinterpret_cast<const float4*>(xr + col);
      const float4 vw = *reinterpret_cast<const float4*>(weight + col);
      const float4 v = make_float4(norm_scale * vx.x * vw.x, norm_scale * vx.y * vw.y,
                                   norm_scale * vx.z * vw.z, norm_scale * vx.w * vw.w);
      vals[i] = v.x;
      vals[i + 1] = v.y;
      vals[i + 2] = v.z;
      vals[i + 3] = v.w;
      if constexpr (kEmitMode == 1) {
        *reinterpret_cast<float4*>(static_cast<float*>(normed) + row_off + col) = v;
      } else if constexpr (kEmitMode == 2) {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        auto* dst =
            reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(normed) + row_off + col);
        dst[0] = b0;
        dst[1] = b1;
      }
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
  }
  const float row_scale = RowScale(amax, shared);
  const float inv = row_scale > 0.0f ? 1.0f / row_scale : 0.0f;
  PdlLc();
  if (threadIdx.x == 0) out[t] = row_scale;
  if (b < nblocks) {
    uint2 c;
    const std::uint8_t scale = QuantizeBlock(vals, inv, c);
    *reinterpret_cast<uint2*>(codes + (static_cast<std::int64_t>(t) * (k / 2)) + (b * 8)) = c;
    scales[AtomOffset(static_cast<std::uint64_t>(t), static_cast<std::uint64_t>(b), blocks)] =
        scale;
  }
#endif
}

// QuantizeDenseRows: one row a block (PaddedRows(rows) blocks), the row's
// scale, then each 16 values quantized once into codes and atoms; out[t]
// the row scale times the tensor scale (or the row scale alone); a padded
// row's out and scales 0.
template <class Src>
__global__ void __launch_bounds__(kThreads)
    QuantizeRowsKernel(Src src, int rows, const float* __restrict__ tensor_scale,
                       std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales,
                       float* __restrict__ out, int k) {
#if defined(LLMP_FP4_DEVICE)
  __shared__ float warp_amax[32];
  PdlSync();
  const int t = static_cast<int>(blockIdx.x);
  const auto blocks = static_cast<std::uint64_t>(k / kSub);
  if (t >= rows) {
    PdlLc();
    if (threadIdx.x == 0) {
      out[t] = 0.0f;
    }
    for (int b = static_cast<int>(threadIdx.x); b < k / kSub; b += blockDim.x) {
      scales[AtomOffset(static_cast<std::uint64_t>(t), static_cast<std::uint64_t>(b), blocks)] = 0;
    }
    return;
  }
  // BlockAmax's per-thread max over i = threadIdx.x + j · blockDim.x, one
  // value a load as it reads them.
  float amax = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < k; i += static_cast<int>(blockDim.x)) {
    amax = fmaxf(amax, fabsf(src.Value(t, i)));
  }
  const float row_scale = RowScale(amax, warp_amax);
  const float inv = row_scale > 0.0f ? 1.0f / row_scale : 0.0f;
  if (threadIdx.x == 0) {
    out[t] = tensor_scale != nullptr ? row_scale * *tensor_scale : row_scale;
  }
  for (int b = static_cast<int>(threadIdx.x); b < k / kSub; b += blockDim.x) {
    float vals[kSub];
#pragma unroll
    for (int i = 0; i < kSub; i += 4) {
      const float4 v = src.Load(t, (b * kSub) + i);
      vals[i] = v.x;
      vals[i + 1] = v.y;
      vals[i + 2] = v.z;
      vals[i + 3] = v.w;
    }
    uint2 c;
    const std::uint8_t scale = QuantizeBlock(vals, inv, c);
    *reinterpret_cast<uint2*>(codes + (static_cast<std::int64_t>(t) * (k / 2)) + (b * 8)) = c;
    scales[AtomOffset(static_cast<std::uint64_t>(t), static_cast<std::uint64_t>(b), blocks)] =
        scale;
  }
  PdlLc();
#endif
}

// QuantizeRowsKernel in one read of the source (nv4bias, refined t2bk): each
// thread holds kPer of the row's 16-value blocks (block b = threadIdx.x + j ·
// blockDim.x) in registers, so the row max and the blocks' codes come from one
// vectorized load of each block (a GLU source computes each value once).
// Specializing kPer = 1 (K <= 16,384) and kPer = 2 (16,384 < K <= 32,768) with
// up to 1,024 threads halves per-thread register usage and doubles SM occupancy
// over the previous kPer = 4 / 512-thread instantiation while producing the
// exact same bits as QuantizeRowsKernel (Fp4GemmTest).
constexpr unsigned kOnePassThreads = 1024;
template <class Src, int kPer>
__global__ void __launch_bounds__(kOnePassThreads)
    QuantizeRowsOnePass(Src src, int rows, const float* __restrict__ tensor_scale,
                        std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales,
                        float* __restrict__ out, int k) {
#if defined(LLMP_FP4_DEVICE)
  __shared__ float warp_amax[32];
  PdlSync();
  const int t = static_cast<int>(blockIdx.x);
  const int nblocks = k / kSub;
  const auto blocks = static_cast<std::uint64_t>(nblocks);
  if (t >= rows) {
    PdlLc();
    if (threadIdx.x == 0) {
      out[t] = 0.0f;
    }
    const int nquads = nblocks / 4;
    for (int q = static_cast<int>(threadIdx.x); q < nquads; q += static_cast<int>(blockDim.x)) {
      const std::uint64_t off =
          AtomOffset(static_cast<std::uint64_t>(t), static_cast<std::uint64_t>(q * 4), blocks);
      *reinterpret_cast<std::uint32_t*>(scales + off) = 0U;
    }
    return;
  }
  float vals[kPer][kSub];
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int b = static_cast<int>(threadIdx.x) + (j * static_cast<int>(blockDim.x));
    if (b < nblocks) {
      amax = fmaxf(amax, src.LoadBlock(t, b * kSub, vals[j]));
    }
  }
  const float row_scale = RowScale(amax, warp_amax);
  const float inv = row_scale > 0.0f ? 1.0f / row_scale : 0.0f;
  PdlLc();
  if (threadIdx.x == 0) {
    out[t] = tensor_scale != nullptr ? row_scale * *tensor_scale : row_scale;
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int b = static_cast<int>(threadIdx.x) + (j * static_cast<int>(blockDim.x));
    std::uint32_t sbyte = 0U;
    if (b < nblocks) {
      uint2 c;
      sbyte = QuantizeBlock(vals[j], inv, c);
      *reinterpret_cast<uint2*>(codes + (static_cast<std::int64_t>(t) * (k / 2)) + (b * 8)) = c;
    }
    // blockDim.x is a multiple of 32 and nblocks is a multiple of 4 (k % 64 == 0),
    // so every 4-lane group owns consecutive blocks [b0..b0+3] with b0 % 4 == 0,
    // whose AtomOffsets are 4 consecutive bytes at a 4-byte-aligned address.
    const std::uint32_t s1 = __shfl_down_sync(0xffffffffu, sbyte, 1, 4);
    const std::uint32_t s2 = __shfl_down_sync(0xffffffffu, sbyte, 2, 4);
    const std::uint32_t s3 = __shfl_down_sync(0xffffffffu, sbyte, 3, 4);
    if ((lane & 3) == 0 && b < nblocks) {
      const std::uint32_t packed = sbyte | (s1 << 8U) | (s2 << 16U) | (s3 << 24U);
      const std::uint64_t off =
          AtomOffset(static_cast<std::uint64_t>(t), static_cast<std::uint64_t>(b), blocks);
      *reinterpret_cast<std::uint32_t*>(scales + off) = packed;
    }
  }
#endif
}

// Multi-CTA-per-row decode quantization for Plain inputs at small row counts
// (rows <= kDecodeMaxRows, k >= kDecodeMinK): splits each active row's K / 16
// blocks across ceil((K / 16) / kDecodeThreads) 1-warp CTAs so every SM
// quantizes disjoint blocks in parallel (1 block/thread) instead of
// serializing K / 16 scale searches on a single SM. Each active CTA reduces
// the same order-free row amax from L2 (no __shared__, no __syncthreads) and
// runs the exact same QuantizeBlock, producing bit-identical codes, scales and
// row scales to QuantizeRowsOnePass / QuantizeRowsKernel. Padded rows
// [rows, PaddedRows(rows)) are zeroed concurrently in the same launch.
constexpr unsigned kDecodeThreads = 32;
constexpr std::uint32_t kDecodeMaxRows = 16;
constexpr std::uint32_t kDecodeMinK = 2048;

__global__ void __launch_bounds__(kDecodeThreads)
    QuantizeRowsDecode(Plain src, int rows, int ctas_per_row,
                       const float* __restrict__ tensor_scale, std::uint8_t* __restrict__ codes,
                       std::uint8_t* __restrict__ scales, float* __restrict__ out, int k) {
#if defined(LLMP_FP4_DEVICE)
  PdlSync();
  const int nblocks = k / kSub;
  const auto blocks = static_cast<std::uint64_t>(nblocks);
  const int active_ctas = rows * ctas_per_row;
  const int bid = static_cast<int>(blockIdx.x);
  if (bid >= active_ctas) {
    const int t = rows + (bid - active_ctas);
    PdlLc();
    if (threadIdx.x == 0) {
      out[t] = 0.0f;
    }
    const int nquads = nblocks / 4;
    for (int q = static_cast<int>(threadIdx.x); q < nquads; q += static_cast<int>(kDecodeThreads)) {
      const std::uint64_t off =
          AtomOffset(static_cast<std::uint64_t>(t), static_cast<std::uint64_t>(q * 4), blocks);
      *reinterpret_cast<std::uint32_t*>(scales + off) = 0U;
    }
    return;
  }
  const int t = bid / ctas_per_row;
  const int chunk = bid - (t * ctas_per_row);
  const int tid = static_cast<int>(threadIdx.x);
  const int n4 = k / 4;
  float amax = 0.0f;
  for (int i4 = tid; i4 < n4; i4 += static_cast<int>(kDecodeThreads)) {
    const float4 v = src.Load(t, i4 * 4);
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));
  }
  const float row_scale = amax / (6.0f * 448.0f);
  const float inv = row_scale > 0.0f ? 1.0f / row_scale : 0.0f;
  const int b = (chunk * static_cast<int>(kDecodeThreads)) + tid;
  float vals[kSub];
  if (b < nblocks) {
#pragma unroll
    for (int i = 0; i < kSub; i += 4) {
      const float4 v = src.Load(t, (b * kSub) + i);
      vals[i] = v.x;
      vals[i + 1] = v.y;
      vals[i + 2] = v.z;
      vals[i + 3] = v.w;
    }
  }
  PdlLc();
  if (chunk == 0 && tid == 0) {
    out[t] = tensor_scale != nullptr ? row_scale * *tensor_scale : row_scale;
  }
  if (b < nblocks) {
    uint2 c;
    const std::uint8_t scale = QuantizeBlock(vals, inv, c);
    *reinterpret_cast<uint2*>(codes + (static_cast<std::int64_t>(t) * (k / 2)) + (b * 8)) = c;
    scales[AtomOffset(static_cast<std::uint64_t>(t), static_cast<std::uint64_t>(b), blocks)] =
        scale;
  }
#endif
}

__global__ void AlphaKernel(const float* row_scales, const float* __restrict__ tensor_scale,
                            std::uint32_t padded, float* __restrict__ alpha) {
  PdlSync();
  const std::uint32_t t = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (t < padded) alpha[t] = row_scales[t] * *tensor_scale;
  PdlLc();
}

bool Fits(std::uint32_t rows, std::uint64_t k) {
  return rows != 0 && k != 0 && k % kKMultiple == 0 && k <= (std::uint64_t{1} << 20) &&
         PaddedRows(rows) <= 0x7FFFFFFFULL;
}

template <class Src, int kPer>
int LaunchOnePass(const Src& src, std::uint32_t rows, std::uint32_t k, const float* tensor_scale,
                  void* codes, void* scales, float* out, void* stream) {
  const std::uint32_t nblocks = k / kBlock;
  const std::uint32_t threads = ((((nblocks + kPer - 1) / kPer) + 31U) / 32U) * 32U;
  return LaunchPdl(QuantizeRowsOnePass<Src, kPer>, dim3(static_cast<unsigned>(PaddedRows(rows))),
                   dim3(threads), 0, static_cast<cudaStream_t>(stream), src, static_cast<int>(rows),
                   tensor_scale, static_cast<std::uint8_t*>(codes),
                   static_cast<std::uint8_t*>(scales), out, static_cast<int>(k));
}

// kOnePassMaxPer blocks a thread at most (k up to 1024 · 2 · 16 = 32,768,
// leaving <= 64 registers/thread for high occupancy): past it the two-pass
// kernel.
constexpr std::uint32_t kOnePassMaxPer = 2;
static_assert(kOnePassThreads * kOnePassMaxPer * kBlock == kOnePassMaxK);

int LaunchDecode(const Plain& src, std::uint32_t rows, std::uint32_t k, const float* tensor_scale,
                 void* codes, void* scales, float* out, void* stream) {
  const std::uint32_t nblocks = k / kBlock;
  const std::uint32_t ctas_per_row = (nblocks + kDecodeThreads - 1U) / kDecodeThreads;
  const auto total_ctas = static_cast<unsigned>((rows * ctas_per_row) + (PaddedRows(rows) - rows));
  return LaunchPdl(QuantizeRowsDecode, dim3(total_ctas), dim3(kDecodeThreads), 0,
                   static_cast<cudaStream_t>(stream), src, static_cast<int>(rows),
                   static_cast<int>(ctas_per_row), tensor_scale, static_cast<std::uint8_t*>(codes),
                   static_cast<std::uint8_t*>(scales), out, static_cast<int>(k));
}

template <class Src>
int Launch(const Src& src, std::uint32_t rows, std::uint32_t k, const float* tensor_scale,
           void* codes, void* scales, float* out, void* stream) {
  if constexpr (std::is_same_v<Src, Plain>) {
    if (rows <= kDecodeMaxRows && k >= kDecodeMinK) {
      return LaunchDecode(src, rows, k, tensor_scale, codes, scales, out, stream);
    }
  }
  const std::uint32_t nblocks = k / kBlock;
  // One pass for Plain over the measured long rows (fp4_gemm.h kOnePassMinK),
  // and for GLU sources from kGluOnePassMinK so each GLU value is computed once.
  const std::uint32_t min_k = std::is_same_v<Src, Plain> ? kOnePassMinK : kGluOnePassMinK;
  if (k >= min_k && nblocks <= kOnePassThreads * kOnePassMaxPer) {
    if (nblocks <= kOnePassThreads)
      return LaunchOnePass<Src, 1>(src, rows, k, tensor_scale, codes, scales, out, stream);
    return LaunchOnePass<Src, kOnePassMaxPer>(src, rows, k, tensor_scale, codes, scales, out,
                                              stream);
  }
  return LaunchPdl(QuantizeRowsKernel<Src>, dim3(static_cast<unsigned>(PaddedRows(rows))),
                   dim3(kThreads), 0, static_cast<cudaStream_t>(stream), src,
                   static_cast<int>(rows), tensor_scale, static_cast<std::uint8_t*>(codes),
                   static_cast<std::uint8_t*>(scales), out, static_cast<int>(k));
}

template <fp8::GluForm F>
int LaunchGlu(float limit, float alpha, const float* gate, std::uint64_t gate_stride,
              const float* up, std::uint64_t up_stride, std::uint32_t rows, std::uint32_t k,
              const float* tensor_scale, void* codes, void* scales, float* out, void* stream) {
  return Launch(Gated<F>{gate, gate_stride, up, up_stride, limit, alpha}, rows, k, tensor_scale,
                codes, scales, out, stream);
}

template <fp8::GluForm F>
int LaunchGluBf16(float limit, float alpha, const void* gate, std::uint64_t gate_stride,
                  const void* up, std::uint64_t up_stride, std::uint32_t rows, std::uint32_t k,
                  const float* tensor_scale, void* codes, void* scales, float* out, void* stream) {
  return Launch(GatedBf16<F>{static_cast<const __nv_bfloat16*>(gate), gate_stride,
                             static_cast<const __nv_bfloat16*>(up), up_stride, limit, alpha},
                rows, k, tensor_scale, codes, scales, out, stream);
}

}  // namespace

int Quantize(const float* x, std::uint32_t rows, std::uint64_t x_stride, std::uint32_t k,
             const float* tensor_scale, void* codes, void* scales, float* out, void* stream) {
  if (!Fits(rows, k)) return static_cast<int>(cudaErrorInvalidValue);
  return Launch(Plain{x, x_stride}, rows, k, tensor_scale, codes, scales, out, stream);
}

int GluQuantize(fp8::GluForm form, float limit, float alpha, const float* gate,
                std::uint64_t gate_stride, const float* up, std::uint64_t up_stride,
                std::uint32_t rows, std::uint32_t k, const float* tensor_scale, void* codes,
                void* scales, float* out, void* stream) {
  if (!Fits(rows, k)) return static_cast<int>(cudaErrorInvalidValue);
  switch (form) {
    case fp8::GluForm::kSwiGlu:
      return LaunchGlu<fp8::GluForm::kSwiGlu>(limit, alpha, gate, gate_stride, up, up_stride, rows,
                                              k, tensor_scale, codes, scales, out, stream);
    case fp8::GluForm::kGeGluErf:
      return LaunchGlu<fp8::GluForm::kGeGluErf>(limit, alpha, gate, gate_stride, up, up_stride,
                                                rows, k, tensor_scale, codes, scales, out, stream);
    case fp8::GluForm::kGeGluTanh:
      return LaunchGlu<fp8::GluForm::kGeGluTanh>(limit, alpha, gate, gate_stride, up, up_stride,
                                                 rows, k, tensor_scale, codes, scales, out, stream);
    case fp8::GluForm::kSwiGluClamp:
      return LaunchGlu<fp8::GluForm::kSwiGluClamp>(limit, alpha, gate, gate_stride, up, up_stride,
                                                   rows, k, tensor_scale, codes, scales, out,
                                                   stream);
    case fp8::GluForm::kSwiGluOai:
      return LaunchGlu<fp8::GluForm::kSwiGluOai>(limit, alpha, gate, gate_stride, up, up_stride,
                                                 rows, k, tensor_scale, codes, scales, out, stream);
    case fp8::GluForm::kSwiGluSoftcap:
      return LaunchGlu<fp8::GluForm::kSwiGluSoftcap>(limit, alpha, gate, gate_stride, up, up_stride,
                                                     rows, k, tensor_scale, codes, scales, out,
                                                     stream);
    default:
      break;
  }
  return static_cast<int>(cudaErrorInvalidValue);
}

int GluQuantizeBf16(fp8::GluForm form, float limit, float alpha, const void* gate,
                    std::uint64_t gate_stride, const void* up, std::uint64_t up_stride,
                    std::uint32_t rows, std::uint32_t k, const float* tensor_scale, void* codes,
                    void* scales, float* out, void* stream) {
  if (!Fits(rows, k)) return static_cast<int>(cudaErrorInvalidValue);
  switch (form) {
    case fp8::GluForm::kSwiGlu:
      return LaunchGluBf16<fp8::GluForm::kSwiGlu>(limit, alpha, gate, gate_stride, up, up_stride,
                                                  rows, k, tensor_scale, codes, scales, out,
                                                  stream);
    case fp8::GluForm::kGeGluErf:
      return LaunchGluBf16<fp8::GluForm::kGeGluErf>(limit, alpha, gate, gate_stride, up, up_stride,
                                                    rows, k, tensor_scale, codes, scales, out,
                                                    stream);
    case fp8::GluForm::kGeGluTanh:
      return LaunchGluBf16<fp8::GluForm::kGeGluTanh>(limit, alpha, gate, gate_stride, up, up_stride,
                                                     rows, k, tensor_scale, codes, scales, out,
                                                     stream);
    case fp8::GluForm::kSwiGluClamp:
      return LaunchGluBf16<fp8::GluForm::kSwiGluClamp>(limit, alpha, gate, gate_stride, up,
                                                       up_stride, rows, k, tensor_scale, codes,
                                                       scales, out, stream);
    case fp8::GluForm::kSwiGluOai:
      return LaunchGluBf16<fp8::GluForm::kSwiGluOai>(limit, alpha, gate, gate_stride, up, up_stride,
                                                     rows, k, tensor_scale, codes, scales, out,
                                                     stream);
    case fp8::GluForm::kSwiGluSoftcap:
      return LaunchGluBf16<fp8::GluForm::kSwiGluSoftcap>(limit, alpha, gate, gate_stride, up,
                                                         up_stride, rows, k, tensor_scale, codes,
                                                         scales, out, stream);
    default:
      break;
  }
  return static_cast<int>(cudaErrorInvalidValue);
}

int RmsNormQuantize(const float* x, std::uint64_t x_stride, const float* weight, float eps,
                    std::uint32_t rows, std::uint32_t k, void* codes, void* scales, float* out,
                    void* normed, bool norm_bf16, void* stream) {
  if (!Fits(rows, k) || k > kRmsNormMaxK) return static_cast<int>(cudaErrorInvalidValue);
  const NormOrder order = NormOrderOf(k);
  const auto grid = static_cast<unsigned>(PaddedRows(rows));
  const bool use_smem = order.vec && k <= kNormSmemMaxK;
  const std::size_t smem = use_smem ? static_cast<std::size_t>(k) * sizeof(float) : 0U;
  auto* s = static_cast<cudaStream_t>(stream);
  if (normed == nullptr) {
    return LaunchPdl(RmsNormQuantizeFp4Kernel<0>, dim3(grid), dim3(kNormThreads), smem, s, x,
                     x_stride, weight, eps, static_cast<int>(rows),
                     static_cast<std::uint8_t*>(codes), static_cast<std::uint8_t*>(scales), out,
                     static_cast<void*>(nullptr), static_cast<int>(k), order, use_smem);
  }
  if (norm_bf16) {
    return LaunchPdl(RmsNormQuantizeFp4Kernel<2>, dim3(grid), dim3(kNormThreads), smem, s, x,
                     x_stride, weight, eps, static_cast<int>(rows),
                     static_cast<std::uint8_t*>(codes), static_cast<std::uint8_t*>(scales), out,
                     normed, static_cast<int>(k), order, use_smem);
  }
  return LaunchPdl(RmsNormQuantizeFp4Kernel<1>, dim3(grid), dim3(kNormThreads), smem, s, x,
                   x_stride, weight, eps, static_cast<int>(rows), static_cast<std::uint8_t*>(codes),
                   static_cast<std::uint8_t*>(scales), out, normed, static_cast<int>(k), order,
                   use_smem);
}

int Alpha(const float* row_scales, const float* tensor_scale, std::uint32_t padded, float* alpha,
          void* stream) {
  if (padded == 0) return static_cast<int>(cudaErrorInvalidValue);
  return LaunchPdl(AlphaKernel, dim3((padded + 255U) / 256U), dim3(256), 0,
                   static_cast<cudaStream_t>(stream), row_scales, tensor_scale, padded, alpha);
}

}  // namespace llmp::kernels::decode::fp4
