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

// unary_gated_op_kernel's op(x) · g, swiglu_clamp_kernel's and
// swiglu_oai_kernel's values.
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
  } else {
    return SigmoidSingle(gate) * up;
  }
}

// QuantizeKernel's warp per (row, group) over the GLU's values.
template <GluForm F>
__global__ void GluQuantizeKernel(const float* __restrict__ gate, std::uint64_t gate_stride,
                                  const float* __restrict__ up, std::uint64_t up_stride,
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
  const float4 g =
      *reinterpret_cast<const float4*>(gate + static_cast<std::uint64_t>(row) * gate_stride + col);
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
            std::uint32_t groups, float limit, float alpha, void* codes, float* scales) {
  GluQuantizeKernel<F><<<blocks, block, 0, stream>>>(gate, gate_stride, up, up_stride, rows, groups,
                                                     limit, alpha,
                                                     static_cast<std::uint8_t*>(codes), scales);
}

}  // namespace

int GluQuantize(GluForm form, float limit, float alpha, const float* gate,
                std::uint64_t gate_stride, const float* up, std::uint64_t up_stride,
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
      Launch<GluForm::kSwiGlu>(b, kBlock, s, gate, gate_stride, up, up_stride, rows, groups, limit,
                               alpha, codes, scales);
      break;
    case GluForm::kGeGluErf:
      Launch<GluForm::kGeGluErf>(b, kBlock, s, gate, gate_stride, up, up_stride, rows, groups,
                                 limit, alpha, codes, scales);
      break;
    case GluForm::kGeGluTanh:
      Launch<GluForm::kGeGluTanh>(b, kBlock, s, gate, gate_stride, up, up_stride, rows, groups,
                                  limit, alpha, codes, scales);
      break;
    case GluForm::kSwiGluClamp:
      Launch<GluForm::kSwiGluClamp>(b, kBlock, s, gate, gate_stride, up, up_stride, rows, groups,
                                    limit, alpha, codes, scales);
      break;
    case GluForm::kSwiGluOai:
      Launch<GluForm::kSwiGluOai>(b, kBlock, s, gate, gate_stride, up, up_stride, rows, groups,
                                  limit, alpha, codes, scales);
      break;
    case GluForm::kSigmoidMul:
      Launch<GluForm::kSigmoidMul>(b, kBlock, s, gate, gate_stride, up, up_stride, rows, groups,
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
                          NormOrder order) {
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
  const float scale = RowScale(xr, k, eps, shared, order);
  const std::uint32_t warp = threadIdx.x / 32U;
  const std::uint32_t lane = threadIdx.x % 32U;
  const std::uint64_t row_off = row * k;
  for (std::uint32_t group = warp; group < groups; group += 32U) {
    const std::uint64_t col = static_cast<std::uint64_t>(group) * kGroup + lane * 4U;
    const float4 vx = *reinterpret_cast<const float4*>(xr + col);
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

}  // namespace llmp::kernels::decode::fp8
