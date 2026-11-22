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

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "kernels/decode/fp4_gemm.h"

namespace llmp::kernels::decode::fp4 {

namespace {

constexpr int kSub = static_cast<int>(kBlock);
constexpr unsigned kThreads = 128;  // QuantizeDenseRows' block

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
// quantized at `scale`.
__device__ __forceinline__ float ScaleError(const float vals[kSub], const float inv_col_scale,
                                            const float inv_scale, const float scale) {
  const float scale_dequant = 2.0f * scale;
  float err = 0.0f;
#pragma unroll
  for (int k = 0; k < kSub; k += 4) {
    const float v0 = vals[k + 0] * inv_col_scale;
    const float v1 = vals[k + 1] * inv_col_scale;
    const float v2 = vals[k + 2] * inv_col_scale;
    const float v3 = vals[k + 3] * inv_col_scale;
    const __nv_fp4x4_e2m1 q(
        make_float4(v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale));
    const __nv_fp4x4_storage_t q_storage = q.__x;
    const auto q_lo = static_cast<__nv_fp4x2_storage_t>(q_storage);
    const auto q_hi = static_cast<__nv_fp4x2_storage_t>(q_storage >> 8U);
    const __half2_raw hraw2_lo = __nv_cvt_fp4x2_to_halfraw2(q_lo, __NV_E2M1);
    const __half2_raw hraw2_hi = __nv_cvt_fp4x2_to_halfraw2(q_hi, __NV_E2M1);
    const float2 dq_lo = __half22float2(static_cast<__half2>(hraw2_lo));
    const float2 dq_hi = __half22float2(static_cast<__half2>(hraw2_hi));
    const float err0 = fabsf(v0) - fabsf(dq_lo.x) * scale_dequant;
    const float err1 = fabsf(v1) - fabsf(dq_lo.y) * scale_dequant;
    const float err2 = fabsf(v2) - fabsf(dq_hi.x) * scale_dequant;
    const float err3 = fabsf(v3) - fabsf(dq_hi.y) * scale_dequant;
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
  float amax_sub = 0.0f;
#pragma unroll
  for (int k = 0; k < kSub; ++k) {
    amax_sub = fmaxf(amax_sub, fabsf(vals[k] * inv_col_scale));
  }
  constexpr int kOffsets[5] = {0, -1, 1, -2, 2};
  const int first = static_cast<int>(F32ToUe4m3(amax_sub / 6.0f));
  auto code = static_cast<std::uint8_t>(first);
  float scale = Ue4m3ToF32(code);
  float best = ScaleError(vals, inv_col_scale, scale > 0.0f ? 0.5f / scale : 0.0f, scale);
#pragma unroll
  for (int i = 1; i < 5; ++i) {
    const int test = first + kOffsets[i];
    if (test < 0 || test > 0x7e) {
      continue;
    }
    const float test_scale = Ue4m3ToF32(static_cast<std::uint8_t>(test));
    const float err =
        ScaleError(vals, inv_col_scale, test_scale > 0.0f ? 0.5f / test_scale : 0.0f, test_scale);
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
#endif  // defined(LLMP_FP4_DEVICE)

// The quantization's source: x's values, or a GLU's of (gate, up).
struct Plain {
  const float* x;
  std::uint64_t stride;
  // One value through the read-only path (BlockAmax's scalar loads).
  __device__ __forceinline__ float Value(int t, int i) const {
    return __ldg(x + (static_cast<std::int64_t>(t) * stride) + i);
  }
  __device__ __forceinline__ float4 Load(int t, int i) const {
    return __ldg(reinterpret_cast<const float4*>(x + (static_cast<std::int64_t>(t) * stride) + i));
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
};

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
  const int t = static_cast<int>(blockIdx.x);
  const auto blocks = static_cast<std::uint64_t>(k / kSub);
  if (t >= rows) {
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
#endif
}

// QuantizeRowsKernel in one read of the source (nv4bias): each thread holds
// kPer of the row's 16-value blocks (block b = threadIdx.x + j · blockDim.x)
// in registers, so the row max and the blocks' codes come from one load of
// each value (a GLU source computes each value once). The same values, the
// same order-free max and the same QuantizeBlock: the same bits as
// QuantizeRowsKernel (Fp4GemmTest). blockDim.x · kPer >= k / 16, a whole
// number of warps, at most kOnePassThreads.
constexpr unsigned kOnePassThreads = 512;
template <class Src, int kPer>
__global__ void __launch_bounds__(kOnePassThreads)
    QuantizeRowsOnePass(Src src, int rows, const float* __restrict__ tensor_scale,
                        std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales,
                        float* __restrict__ out, int k) {
#if defined(LLMP_FP4_DEVICE)
  __shared__ float warp_amax[32];
  const int t = static_cast<int>(blockIdx.x);
  const int nblocks = k / kSub;
  const auto blocks = static_cast<std::uint64_t>(nblocks);
  if (t >= rows) {
    if (threadIdx.x == 0) {
      out[t] = 0.0f;
    }
    for (int b = static_cast<int>(threadIdx.x); b < nblocks; b += blockDim.x) {
      scales[AtomOffset(static_cast<std::uint64_t>(t), static_cast<std::uint64_t>(b), blocks)] = 0;
    }
    return;
  }
  float vals[kPer][kSub];
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int b = static_cast<int>(threadIdx.x) + (j * static_cast<int>(blockDim.x));
    if (b < nblocks) {
#pragma unroll
      for (int i = 0; i < kSub; i += 4) {
        const float4 v = src.Load(t, (b * kSub) + i);
        vals[j][i] = v.x;
        vals[j][i + 1] = v.y;
        vals[j][i + 2] = v.z;
        vals[j][i + 3] = v.w;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
      }
    }
  }
  const float row_scale = RowScale(amax, warp_amax);
  const float inv = row_scale > 0.0f ? 1.0f / row_scale : 0.0f;
  if (threadIdx.x == 0) {
    out[t] = tensor_scale != nullptr ? row_scale * *tensor_scale : row_scale;
  }
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int b = static_cast<int>(threadIdx.x) + (j * static_cast<int>(blockDim.x));
    if (b < nblocks) {
      uint2 c;
      const std::uint8_t scale = QuantizeBlock(vals[j], inv, c);
      *reinterpret_cast<uint2*>(codes + (static_cast<std::int64_t>(t) * (k / 2)) + (b * 8)) = c;
      scales[AtomOffset(static_cast<std::uint64_t>(t), static_cast<std::uint64_t>(b), blocks)] =
          scale;
    }
  }
#endif
}

__global__ void AlphaKernel(const float* __restrict__ row_scales,
                            const float* __restrict__ tensor_scale, std::uint32_t padded,
                            float* __restrict__ alpha) {
  const std::uint32_t t = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (t < padded) alpha[t] = row_scales[t] * *tensor_scale;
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
  QuantizeRowsOnePass<Src, kPer>
      <<<static_cast<unsigned>(PaddedRows(rows)), threads, 0, static_cast<cudaStream_t>(stream)>>>(
          src, static_cast<int>(rows), tensor_scale, static_cast<std::uint8_t*>(codes),
          static_cast<std::uint8_t*>(scales), out, static_cast<int>(k));
  return static_cast<int>(cudaPeekAtLastError());
}

// kOnePassMaxPer blocks a thread at most (k up to 512 · 4 · 16 = 32,768, the
// values within the 128 registers kOnePassThreads leaves a thread): past it
// the two-pass kernel.
constexpr std::uint32_t kOnePassMaxPer = 4;
static_assert(kOnePassThreads * kOnePassMaxPer * kBlock == kOnePassMaxK);

template <class Src>
int Launch(const Src& src, std::uint32_t rows, std::uint32_t k, const float* tensor_scale,
           void* codes, void* scales, float* out, void* stream) {
  const std::uint32_t nblocks = k / kBlock;
  // One pass only over the measured long rows (fp4_gemm.h kOnePassMinK):
  // at shorter k a row's second read hits the cache and the two-pass
  // kernel's 128-thread rows ran faster.
  if (k >= kOnePassMinK && nblocks <= kOnePassThreads * kOnePassMaxPer)
    return LaunchOnePass<Src, kOnePassMaxPer>(src, rows, k, tensor_scale, codes, scales, out,
                                              stream);
  QuantizeRowsKernel<Src>
      <<<static_cast<unsigned>(PaddedRows(rows)), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
          src, static_cast<int>(rows), tensor_scale, static_cast<std::uint8_t*>(codes),
          static_cast<std::uint8_t*>(scales), out, static_cast<int>(k));
  return static_cast<int>(cudaPeekAtLastError());
}

template <fp8::GluForm F>
int LaunchGlu(float limit, float alpha, const float* gate, std::uint64_t gate_stride,
              const float* up, std::uint64_t up_stride, std::uint32_t rows, std::uint32_t k,
              const float* tensor_scale, void* codes, void* scales, float* out, void* stream) {
  return Launch(Gated<F>{gate, gate_stride, up, up_stride, limit, alpha}, rows, k, tensor_scale,
                codes, scales, out, stream);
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
    default:
      break;
  }
  return static_cast<int>(cudaErrorInvalidValue);
}

int Alpha(const float* row_scales, const float* tensor_scale, std::uint32_t padded, float* alpha,
          void* stream) {
  if (padded == 0) return static_cast<int>(cudaErrorInvalidValue);
  AlphaKernel<<<(padded + 255U) / 256U, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      row_scales, tensor_scale, padded, alpha);
  return static_cast<int>(cudaPeekAtLastError());
}

}  // namespace llmp::kernels::decode::fp4
