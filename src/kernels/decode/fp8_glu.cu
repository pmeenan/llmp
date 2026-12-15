// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// fp8_gemm.h GluQuantize (slice XM4): a GLU's output quantized for the
// block-FP8 GEMM as it is computed, never stored. Each value is GGML's CUDA
// GLU's (ggml/src/ggml-cuda/unary.cuh and unary.cu: ggml_cuda_op_silu_single,
// ggml_cuda_op_gelu_single, op_gelu_erf, ggml_cuda_op_swiglu_clamp_single
// and ggml_cuda_op_swiglu_oai_single, MIT, LICENSES/MIT.txt), compiled as
// GGML compiles them (-use_fast_math, CMakeLists.txt), so a value is the
// one GGML's GLU stores. The quantization is fp8_gemm.cu's QuantizeKernel,
// its IEEE divisions written as __fdiv_rn so that fast math keeps them.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "kernels/decode/fp8_gemm.h"

namespace llmp::kernels::decode::fp8 {

namespace {

constexpr float kE4m3Max = 448.0F;
constexpr float kEps = 1e-10F;

// GGML's formulas (unary.cuh, unary.cu), verbatim.
__device__ __forceinline__ float SiluSingle(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float SigmoidSingle(float x) { return 1.0f / (1.0f + expf(-x)); }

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

// unary_gated_op_kernel's op(x) · g, swiglu_clamp_kernel's,
// swiglu_oai_kernel's, and swiglu_softcap_kernel's values.
template <GluForm F>
__device__ __forceinline__ float Glu(float gate, float up, float limit, float alpha) {
  if constexpr (F == GluForm::kSwiGlu) {
    return SiluSingle(gate) * up;
  } else if constexpr (F == GluForm::kGeGluTanh) {
    return GeluSingle(gate) * up;
  } else if constexpr (F == GluForm::kGeGluErf) {
    return GeluErf(gate) * up;
  } else if constexpr (F == GluForm::kSwiGluClamp) {
    return SwigluClampSingle(gate, up, limit);
  } else if constexpr (F == GluForm::kSwiGluOai) {
    return SwigluOaiSingle(gate, up, alpha, limit);
  } else if constexpr (F == GluForm::kSwiGluSoftcap) {
    return SwigluSoftcapSingle(gate, up, limit, alpha);
  } else {
    return SigmoidSingle(gate) * up;
  }
}

// QuantizeKernel's warp per (row, group) over the GLU's values.
// When kStridedHead is true, gate is a 3D interleaved view [head_dim, heads, rows]
// with head pitch gate_head_stride (floats) and row pitch gate_stride (floats),
// where head_dim is a positive multiple of kGroup (128).
template <GluForm F, bool kStridedHead = false>
__global__ void GluQuantizeKernel(const float* __restrict__ gate, std::uint64_t gate_stride,
                                  const float* __restrict__ up, std::uint64_t up_stride,
                                  std::uint32_t rows, std::uint32_t groups, float limit,
                                  float alpha, std::uint8_t* __restrict__ codes,
                                  float* __restrict__ scales, std::uint32_t gate_gph = 0,
                                  std::uint64_t gate_head_stride = 0) {
  const std::uint64_t warp =
      (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32U;
  const std::uint32_t lane = threadIdx.x % 32U;
  if (warp >= static_cast<std::uint64_t>(rows) * groups) return;
  const auto row = static_cast<std::uint32_t>(warp / groups);
  const auto group = static_cast<std::uint32_t>(warp % groups);
  const std::uint64_t col = static_cast<std::uint64_t>(group) * kGroup + lane * 4U;
  std::uint64_t gate_col = col;
  if constexpr (kStridedHead) {
    const std::uint32_t head = group / gate_gph;
    const std::uint32_t in_head_group = group % gate_gph;
    gate_col = static_cast<std::uint64_t>(head) * gate_head_stride +
               static_cast<std::uint64_t>(in_head_group) * kGroup + lane * 4U;
  }
  const float4 g = *reinterpret_cast<const float4*>(
      gate + static_cast<std::uint64_t>(row) * gate_stride + gate_col);
  const float4 u =
      *reinterpret_cast<const float4*>(up + static_cast<std::uint64_t>(row) * up_stride + col);
  const float4 v = make_float4(Glu<F>(g.x, u.x, limit, alpha), Glu<F>(g.y, u.y, limit, alpha),
                               Glu<F>(g.z, u.z, limit, alpha), Glu<F>(g.w, u.w, limit, alpha));
  float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, o));
  const float s = __fdiv_rn(fmaxf(m, kEps), kE4m3Max);
  const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
      make_float2(__fdiv_rn(v.x, s), __fdiv_rn(v.y, s)), __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
      make_float2(__fdiv_rn(v.z, s), __fdiv_rn(v.w, s)), __NV_SATFINITE, __NV_E4M3);
  const std::uint32_t word =
      static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16U);
  const std::uint64_t k = static_cast<std::uint64_t>(groups) * kGroup;
  *reinterpret_cast<std::uint32_t*>(codes + static_cast<std::uint64_t>(row) * k + col) = word;
  if (lane == 0) scales[static_cast<std::uint64_t>(group) * rows + row] = s;
}

template <GluForm F>
void Launch(unsigned blocks, unsigned block, cudaStream_t stream, const float* gate,
            std::uint64_t gate_stride, const float* up, std::uint64_t up_stride, std::uint32_t rows,
            std::uint32_t groups, float limit, float alpha, void* codes, float* scales,
            std::uint32_t gate_gph, std::uint64_t gate_head_stride) {
  if (gate_head_stride != 0) {
    GluQuantizeKernel<F, true><<<blocks, block, 0, stream>>>(
        gate, gate_stride, up, up_stride, rows, groups, limit, alpha,
        static_cast<std::uint8_t*>(codes), scales, gate_gph, gate_head_stride);
  } else {
    GluQuantizeKernel<F, false>
        <<<blocks, block, 0, stream>>>(gate, gate_stride, up, up_stride, rows, groups, limit, alpha,
                                       static_cast<std::uint8_t*>(codes), scales);
  }
}

template <GluForm F>
__global__ void GluQuantizeBf16Kernel(const __nv_bfloat16* __restrict__ gate,
                                      std::uint64_t gate_stride,
                                      const __nv_bfloat16* __restrict__ up, std::uint64_t up_stride,
                                      std::uint32_t rows, std::uint32_t groups, float limit,
                                      float alpha, std::uint8_t* __restrict__ codes,
                                      float* __restrict__ scales) {
  const std::uint64_t warp =
      (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32U;
  const std::uint32_t lane = threadIdx.x % 32U;
  if (warp >= static_cast<std::uint64_t>(rows) * groups) return;
  const auto row = static_cast<std::uint32_t>(warp / groups);
  const auto group = static_cast<std::uint32_t>(warp % groups);
  const std::uint64_t col = static_cast<std::uint64_t>(group) * kGroup + lane * 4U;
  const uint2 gr =
      *reinterpret_cast<const uint2*>(gate + static_cast<std::uint64_t>(row) * gate_stride + col);
  const uint2 ur =
      *reinterpret_cast<const uint2*>(up + static_cast<std::uint64_t>(row) * up_stride + col);
  const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.x));
  const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.y));
  const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur.x));
  const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur.y));
  const float4 v = make_float4(Glu<F>(g0.x, u0.x, limit, alpha), Glu<F>(g0.y, u0.y, limit, alpha),
                               Glu<F>(g1.x, u1.x, limit, alpha), Glu<F>(g1.y, u1.y, limit, alpha));
  float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, o));
  const float s = __fdiv_rn(fmaxf(m, kEps), kE4m3Max);
  const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
      make_float2(__fdiv_rn(v.x, s), __fdiv_rn(v.y, s)), __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
      make_float2(__fdiv_rn(v.z, s), __fdiv_rn(v.w, s)), __NV_SATFINITE, __NV_E4M3);
  const std::uint32_t word =
      static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16U);
  const std::uint64_t k = static_cast<std::uint64_t>(groups) * kGroup;
  *reinterpret_cast<std::uint32_t*>(codes + static_cast<std::uint64_t>(row) * k + col) = word;
  if (lane == 0) scales[static_cast<std::uint64_t>(group) * rows + row] = s;
}

template <GluForm F>
void LaunchBf16(unsigned blocks, unsigned block, cudaStream_t stream, const void* gate,
                std::uint64_t gate_stride, const void* up, std::uint64_t up_stride,
                std::uint32_t rows, std::uint32_t groups, float limit, float alpha, void* codes,
                float* scales) {
  GluQuantizeBf16Kernel<F><<<blocks, block, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(gate), gate_stride, static_cast<const __nv_bfloat16*>(up),
      up_stride, rows, groups, limit, alpha, static_cast<std::uint8_t*>(codes), scales);
}

}  // namespace

int GluQuantize(GluForm form, float limit, float alpha, const float* gate,
                std::uint64_t gate_stride, const float* up, std::uint64_t up_stride,
                std::uint32_t rows, std::uint32_t k, void* codes, float* scales, void* stream,
                std::uint32_t gate_head_dim, std::uint64_t gate_head_stride) {
  if (rows == 0 || k == 0 || k % kGroup != 0) return static_cast<int>(cudaErrorInvalidValue);
  std::uint32_t gate_gph = 0;
  if (gate_head_stride != 0) {
    if (gate_head_dim == 0 || gate_head_dim % kGroup != 0 || k % gate_head_dim != 0 ||
        gate_head_stride < gate_head_dim || gate_head_stride % 4U != 0)
      return static_cast<int>(cudaErrorInvalidValue);
    gate_gph = gate_head_dim / kGroup;
  }
  const std::uint32_t groups = k / kGroup;
  const std::uint64_t threads = static_cast<std::uint64_t>(rows) * groups * 32U;
  constexpr std::uint32_t kBlock = 256;
  const std::uint64_t blocks = (threads + kBlock - 1) / kBlock;
  if (blocks > 0x7FFFFFFFULL) return static_cast<int>(cudaErrorInvalidValue);
  const auto b = static_cast<unsigned>(blocks);
  auto* s = static_cast<cudaStream_t>(stream);
  switch (form) {
    case GluForm::kSwiGlu:
      Launch<GluForm::kSwiGlu>(b, kBlock, s, gate, gate_stride, up, up_stride, rows, groups, limit,
                               alpha, codes, scales, gate_gph, gate_head_stride);
      break;
    case GluForm::kGeGluErf:
      Launch<GluForm::kGeGluErf>(b, kBlock, s, gate, gate_stride, up, up_stride, rows, groups,
                                 limit, alpha, codes, scales, gate_gph, gate_head_stride);
      break;
    case GluForm::kGeGluTanh:
      Launch<GluForm::kGeGluTanh>(b, kBlock, s, gate, gate_stride, up, up_stride, rows, groups,
                                  limit, alpha, codes, scales, gate_gph, gate_head_stride);
      break;
    case GluForm::kSwiGluClamp:
      Launch<GluForm::kSwiGluClamp>(b, kBlock, s, gate, gate_stride, up, up_stride, rows, groups,
                                    limit, alpha, codes, scales, gate_gph, gate_head_stride);
      break;
    case GluForm::kSwiGluOai:
      Launch<GluForm::kSwiGluOai>(b, kBlock, s, gate, gate_stride, up, up_stride, rows, groups,
                                  limit, alpha, codes, scales, gate_gph, gate_head_stride);
      break;
    case GluForm::kSwiGluSoftcap:
      Launch<GluForm::kSwiGluSoftcap>(b, kBlock, s, gate, gate_stride, up, up_stride, rows, groups,
                                      limit, alpha, codes, scales, gate_gph, gate_head_stride);
      break;
    case GluForm::kSigmoidMul:
      Launch<GluForm::kSigmoidMul>(b, kBlock, s, gate, gate_stride, up, up_stride, rows, groups,
                                   limit, alpha, codes, scales, gate_gph, gate_head_stride);
      break;
    default:
      return static_cast<int>(cudaErrorInvalidValue);
  }
  return static_cast<int>(cudaPeekAtLastError());
}

int GluQuantizeBf16(GluForm form, float limit, float alpha, const void* gate,
                    std::uint64_t gate_stride, const void* up, std::uint64_t up_stride,
                    std::uint32_t rows, std::uint32_t k, void* codes, float* scales, void* stream) {
  if (rows == 0 || k == 0 || k % kGroup != 0) return static_cast<int>(cudaErrorInvalidValue);
  const std::uint32_t groups = k / kGroup;
  const std::uint64_t threads = static_cast<std::uint64_t>(rows) * groups * 32U;
  constexpr std::uint32_t kBlock = 256;
  const std::uint64_t blocks = (threads + kBlock - 1) / kBlock;
  if (blocks > 0x7FFFFFFFULL) return static_cast<int>(cudaErrorInvalidValue);
  const auto b = static_cast<unsigned>(blocks);
  auto* s = static_cast<cudaStream_t>(stream);
  switch (form) {
    case GluForm::kSwiGlu:
      LaunchBf16<GluForm::kSwiGlu>(b, kBlock, s, gate, gate_stride, up, up_stride, rows, groups,
                                   limit, alpha, codes, scales);
      break;
    case GluForm::kGeGluErf:
      LaunchBf16<GluForm::kGeGluErf>(b, kBlock, s, gate, gate_stride, up, up_stride, rows, groups,
                                     limit, alpha, codes, scales);
      break;
    case GluForm::kGeGluTanh:
      LaunchBf16<GluForm::kGeGluTanh>(b, kBlock, s, gate, gate_stride, up, up_stride, rows, groups,
                                      limit, alpha, codes, scales);
      break;
    case GluForm::kSwiGluClamp:
      LaunchBf16<GluForm::kSwiGluClamp>(b, kBlock, s, gate, gate_stride, up, up_stride, rows,
                                        groups, limit, alpha, codes, scales);
      break;
    case GluForm::kSwiGluOai:
      LaunchBf16<GluForm::kSwiGluOai>(b, kBlock, s, gate, gate_stride, up, up_stride, rows, groups,
                                      limit, alpha, codes, scales);
      break;
    case GluForm::kSwiGluSoftcap:
      LaunchBf16<GluForm::kSwiGluSoftcap>(b, kBlock, s, gate, gate_stride, up, up_stride, rows,
                                          groups, limit, alpha, codes, scales);
      break;
    case GluForm::kSigmoidMul:
      LaunchBf16<GluForm::kSigmoidMul>(b, kBlock, s, gate, gate_stride, up, up_stride, rows, groups,
                                       limit, alpha, codes, scales);
      break;
    default:
      return static_cast<int>(cudaErrorInvalidValue);
  }
  return static_cast<int>(cudaPeekAtLastError());
}

namespace {

constexpr int kNormThreads = 1024;

// GGML's rms_norm_f32 reduction order (norm.cu at llama.cpp v0.9.0; same
// rules as kernels/ggml/rms_norm_order.cuh, duplicated locally to keep
// kernels/decode independent of kernels/ggml).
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

__device__ __forceinline__ float WarpSum(float x) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xFFFFFFFFU, x, o);
  return x;
}

__device__ float RowScale(const float* __restrict__ x, std::uint32_t n, float eps, float* shared,
                          NormOrder order, float4 (&cached)[4]) {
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
          cached[k] = v;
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
  tmp = WarpSum(tmp);
  if (tid % 32 == 0) shared[tid / 32] = tmp;
  __syncthreads();
  tmp = WarpSum(shared[tid % 32]);
  __syncthreads();
  const float inverse = 1.0f / static_cast<float>(n);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr bool kSeparateAddOneFloat4 = true;
#else
  constexpr bool kSeparateAddOneFloat4 = false;
#endif
  return rsqrtf(kSeparateAddOneFloat4 && order.vec && order.vpt == 1
                    ? __fadd_rn(__fmul_rn(tmp, inverse), eps)
                    : __fmaf_rn(tmp, inverse, eps));
}

template <int kEmitMode>
__global__ void __launch_bounds__(kNormThreads)
    RmsNormQuantizeKernel(const float* __restrict__ x, std::uint64_t x_stride,
                          const float* __restrict__ weight, float eps, std::uint32_t rows,
                          std::uint32_t groups, std::uint8_t* __restrict__ codes,
                          float* __restrict__ scales, void* __restrict__ normed, NormOrder order) {
  __shared__ float shared[32];
  const std::uint64_t row = blockIdx.x;
  if (row >= rows) return;
  const std::uint32_t k = groups * kGroup;
  const float* xr = x + row * x_stride;
  float4 cached[4];
  const float scale = RowScale(xr, k, eps, shared, order, cached);
  const std::uint32_t warp = threadIdx.x / 32U;
  const std::uint32_t lane = threadIdx.x % 32U;
  const std::uint64_t row_off = row * k;
  const bool use_cache =
      order.vec && (order.vpt == 1 || order.block == static_cast<int>(blockDim.x));
  for (std::uint32_t group = warp, iter = 0; group < groups; group += 32U, ++iter) {
    const std::uint64_t col = static_cast<std::uint64_t>(group) * kGroup + lane * 4U;
    const float4 vx = use_cache ? cached[iter] : *reinterpret_cast<const float4*>(xr + col);
    const float4 vw = *reinterpret_cast<const float4*>(weight + col);
    const float4 v = make_float4(scale * vx.x * vw.x, scale * vx.y * vw.y, scale * vx.z * vw.z,
                                 scale * vx.w * vw.w);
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
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, o));
    const float s = __fdiv_rn(fmaxf(m, kEps), kE4m3Max);
    const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
        make_float2(__fdiv_rn(v.x, s), __fdiv_rn(v.y, s)), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
        make_float2(__fdiv_rn(v.z, s), __fdiv_rn(v.w, s)), __NV_SATFINITE, __NV_E4M3);
    const std::uint32_t word =
        static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16U);
    *reinterpret_cast<std::uint32_t*>(codes + row_off + col) = word;
    if (lane == 0) scales[static_cast<std::uint64_t>(group) * rows + row] = s;
  }
}

}  // namespace

int RmsNormQuantize(const float* x, std::uint64_t x_stride, const float* weight, float eps,
                    std::uint32_t rows, std::uint32_t k, void* codes, float* scales, void* normed,
                    bool norm_bf16, void* stream) {
  if (rows == 0 || k == 0 || k % kGroup != 0 || rows > 0x7FFFFFFFU)
    return static_cast<int>(cudaErrorInvalidValue);
  const std::uint32_t groups = k / kGroup;
  const NormOrder order = NormOrderOf(k);
  auto* s = static_cast<cudaStream_t>(stream);
  if (normed == nullptr) {
    RmsNormQuantizeKernel<0><<<rows, kNormThreads, 0, s>>>(x, x_stride, weight, eps, rows, groups,
                                                           static_cast<std::uint8_t*>(codes),
                                                           scales, nullptr, order);
  } else if (norm_bf16) {
    RmsNormQuantizeKernel<2><<<rows, kNormThreads, 0, s>>>(x, x_stride, weight, eps, rows, groups,
                                                           static_cast<std::uint8_t*>(codes),
                                                           scales, normed, order);
  } else {
    RmsNormQuantizeKernel<1><<<rows, kNormThreads, 0, s>>>(x, x_stride, weight, eps, rows, groups,
                                                           static_cast<std::uint8_t*>(codes),
                                                           scales, normed, order);
  }
  return static_cast<int>(cudaPeekAtLastError());
}

namespace {

constexpr int kFusedProjsThreads = 128;  // 4 warps
constexpr int kFusedProjsBm = 16;
constexpr int kFusedProjsMaxTilesPerWarp = 4;  // 4 warps * 4 tiles * 8 cols = 128 max N0+N1
constexpr int kFusedProjsSmemStride = (kGroup / 2) + 4;

__device__ __forceinline__ void MmaBf16M16N8K16(float (&d)[4], const std::uint32_t (&a)[4],
                                                std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d;
  (void)a;
  (void)b0;
  (void)b1;
#endif
}

__global__ void __launch_bounds__(kFusedProjsThreads)
    RmsNormQuantizeBf16ProjsKernel(const float* __restrict__ x, std::uint64_t x_stride,
                                   const float* __restrict__ weight, float eps, std::uint32_t rows,
                                   std::uint32_t groups, std::uint8_t* __restrict__ codes,
                                   float* __restrict__ scales, const std::uint32_t* __restrict__ w0,
                                   std::uint32_t n0, const std::uint32_t* __restrict__ w1,
                                   std::uint32_t n1, float* __restrict__ y0,
                                   float* __restrict__ y1) {
  __shared__ float s_scale[kFusedProjsBm];
  // 16 rows x 64 uint32_t (= 128 BF16) with +4 uint32_t stride padding.
  __shared__ std::uint32_t s_a[kFusedProjsBm][kFusedProjsSmemStride];

  const std::uint32_t row0 = static_cast<std::uint32_t>(blockIdx.x) * kFusedProjsBm;
  if (row0 >= rows) return;
  const std::uint32_t rows_in_cta =
      (rows - row0) < kFusedProjsBm ? (rows - row0) : static_cast<std::uint32_t>(kFusedProjsBm);
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t group_id = lane >> 2U;
  const std::uint32_t tid_in_group = lane & 3U;
  const std::uint32_t k = groups * kGroup;
  const std::uint64_t k_u32 = static_cast<std::uint64_t>(k) >> 1U;
  const float inv_k = 1.0f / static_cast<float>(k);

  // Pass 1: RMS scale for each row in this CTA (4 warps x up to 4 rows each).
  for (std::uint32_t r = warp; r < rows_in_cta; r += 4U) {
    const float* xr = x + static_cast<std::uint64_t>(row0 + r) * x_stride;
    float sum = 0.0f;
    for (std::uint32_t g = 0; g < groups; ++g) {
      const float4 v =
          *reinterpret_cast<const float4*>(xr + static_cast<std::uint64_t>(g) * kGroup + lane * 4U);
      sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    sum = WarpSum(sum);
    if (lane == 0) s_scale[r] = rsqrtf(__fmaf_rn(sum, inv_k, eps));
  }
  if (rows_in_cta < kFusedProjsBm) {
    for (std::uint32_t r = rows_in_cta + warp; r < kFusedProjsBm; r += 4U) {
      s_a[r][lane * 2U] = 0U;
      s_a[r][lane * 2U + 1U] = 0U;
    }
  }
  __syncthreads();

  const std::uint32_t total_n_tiles = (n0 + n1) >> 3U;
  float acc[kFusedProjsMaxTilesPerWarp][4];
#pragma unroll
  for (int t = 0; t < kFusedProjsMaxTilesPerWarp; ++t) {
    acc[t][0] = 0.0f;
    acc[t][1] = 0.0f;
    acc[t][2] = 0.0f;
    acc[t][3] = 0.0f;
  }

  // Pass 2: tile over K in groups of 128 (matches FP8 group size).
  for (std::uint32_t g = 0; g < groups; ++g) {
    const std::uint64_t col = static_cast<std::uint64_t>(g) * kGroup + lane * 4U;
    const float4 vw = *reinterpret_cast<const float4*>(weight + col);
    for (std::uint32_t r = warp; r < rows_in_cta; r += 4U) {
      const std::uint64_t row = static_cast<std::uint64_t>(row0 + r);
      const float4 vx = *reinterpret_cast<const float4*>(x + row * x_stride + col);
      const float sc = s_scale[r];
      const float4 v =
          make_float4(sc * vx.x * vw.x, sc * vx.y * vw.y, sc * vx.z * vw.z, sc * vx.w * vw.w);
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
      s_a[r][lane * 2U] = *reinterpret_cast<const std::uint32_t*>(&b0);
      s_a[r][lane * 2U + 1U] = *reinterpret_cast<const std::uint32_t*>(&b1);

      float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, o));
      const float s = __fdiv_rn(fmaxf(m, kEps), kE4m3Max);
      const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
          make_float2(__fdiv_rn(v.x, s), __fdiv_rn(v.y, s)), __NV_SATFINITE, __NV_E4M3);
      const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
          make_float2(__fdiv_rn(v.z, s), __fdiv_rn(v.w, s)), __NV_SATFINITE, __NV_E4M3);
      const std::uint32_t word =
          static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16U);
      *reinterpret_cast<std::uint32_t*>(codes + row * k + col) = word;
      if (lane == 0) scales[static_cast<std::uint64_t>(g) * rows + row] = s;
    }
    __syncthreads();

    const std::uint64_t group_k_u32 = static_cast<std::uint64_t>(g) * (kGroup >> 1U);
#pragma unroll
    for (std::uint32_t kk = 0; kk < 64U; kk += 8U) {
      const std::uint32_t a[4] = {
          s_a[group_id][kk + tid_in_group],
          s_a[group_id + 8U][kk + tid_in_group],
          s_a[group_id][kk + tid_in_group + 4U],
          s_a[group_id + 8U][kk + tid_in_group + 4U],
      };
#pragma unroll
      for (int t = 0; t < kFusedProjsMaxTilesPerWarp; ++t) {
        const std::uint32_t n_tile = warp + static_cast<std::uint32_t>(t) * 4U;
        if (n_tile >= total_n_tiles) break;
        const std::uint32_t col_base = n_tile << 3U;
        const bool is_w1 = col_base >= n0;
        const std::uint32_t w_row = (is_w1 ? (col_base - n0) : col_base) + group_id;
        const std::uint32_t* w_ptr =
            (is_w1 ? w1 : w0) + static_cast<std::uint64_t>(w_row) * k_u32 + group_k_u32 + kk;
        const std::uint32_t b0 = w_ptr[tid_in_group];
        const std::uint32_t b1 = w_ptr[tid_in_group + 4U];
        MmaBf16M16N8K16(acc[t], a, b0, b1);
      }
    }
    __syncthreads();
  }

  // Epilogue: store FP32 outputs directly to y0 / y1.
#pragma unroll
  for (int t = 0; t < kFusedProjsMaxTilesPerWarp; ++t) {
    const std::uint32_t n_tile = warp + static_cast<std::uint32_t>(t) * 4U;
    if (n_tile >= total_n_tiles) break;
    const std::uint32_t col_base = n_tile << 3U;
    const bool is_y1 = col_base >= n0;
    float* y_out = is_y1 ? y1 : y0;
    const std::uint64_t y_n = is_y1 ? n1 : n0;
    const std::uint64_t col_off = (is_y1 ? (col_base - n0) : col_base) + tid_in_group * 2U;
    const std::uint32_t r0 = row0 + group_id;
    if (r0 < rows) {
      y_out[static_cast<std::uint64_t>(r0) * y_n + col_off] = acc[t][0];
      y_out[static_cast<std::uint64_t>(r0) * y_n + col_off + 1U] = acc[t][1];
    }
    const std::uint32_t r1 = r0 + 8U;
    if (r1 < rows) {
      y_out[static_cast<std::uint64_t>(r1) * y_n + col_off] = acc[t][2];
      y_out[static_cast<std::uint64_t>(r1) * y_n + col_off + 1U] = acc[t][3];
    }
  }
}

}  // namespace

int RmsNormQuantizeBf16Projs(const float* x, std::uint64_t x_stride, const float* weight, float eps,
                             std::uint32_t rows, std::uint32_t k, void* codes, float* scales,
                             const void* w0, std::uint32_t n0, const void* w1, std::uint32_t n1,
                             float* y0, float* y1, void* stream) {
  if (rows == 0 || k == 0 || k % kGroup != 0 || n0 == 0 || n1 == 0 || n0 % 8U != 0 ||
      n1 % 8U != 0 || n0 + n1 > 128U)
    return static_cast<int>(cudaErrorInvalidValue);
  const std::uint32_t blocks = (rows + kFusedProjsBm - 1U) / kFusedProjsBm;
  if (blocks > 0x7FFFFFFFU) return static_cast<int>(cudaErrorInvalidValue);
  const std::uint32_t groups = k / kGroup;
  auto* s = static_cast<cudaStream_t>(stream);
  RmsNormQuantizeBf16ProjsKernel<<<blocks, kFusedProjsThreads, 0, s>>>(
      x, x_stride, weight, eps, rows, groups, static_cast<std::uint8_t*>(codes), scales,
      static_cast<const std::uint32_t*>(w0), n0, static_cast<const std::uint32_t*>(w1), n1, y0, y1);
  return static_cast<int>(cudaPeekAtLastError());
}

}  // namespace llmp::kernels::decode::fp8
