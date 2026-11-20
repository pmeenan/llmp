// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// NVFP4 activation quantization as GGML's quantize_mmq_nvfp4 quantizes a row
// (ggml-cuda/quantize.cu at llama.cpp b29c606e2, MIT) and as
// llmp.nvfp4.gemm.cutlass's QuantizeDenseRows (kernels/ggml/llmp_moe.cu)
// repeats it: a row scale of amax / (6 · 448), each 16-value block's UE4M3
// scale searched over five codes around the block's amax / 6 for the least
// squared error (nvfp4_native_scale_error), E2M1 codes by CUDA's
// conversion. A port for kernel sources that cannot include the GGML
// source's headers (XM8c's declared-W4A4 decode products, nvfp4_w4a8.h).
//
// The bits are the GEMM's only under the same device flags: GGML builds
// these functions with -use_fast_math (approximate division, flush to
// zero), so a translation unit that must reproduce the GEMM's codes builds
// with it too (decode_gpu_test and qwen38_fast_test check the bits).
#ifndef LLMP_KERNELS_DEVICE_NVFP4_QUANTIZE_CUH_
#define LLMP_KERNELS_DEVICE_NVFP4_QUANTIZE_CUH_

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace llmp::kernels::nvfp4q {

inline constexpr int kBlockValues = 16;  // values a UE4M3 block scale covers

// common.cuh's ggml_cuda_fp32_to_ue4m3: a positive value to E4M3
// (saturating), anything else 0.
__device__ __forceinline__ std::uint8_t Fp32ToUe4m3(float x) {
  if (!(x > 0.0f)) return 0;
  const __nv_fp8_e4m3 xf(x);
  return xf.__x;
}

// common.cuh's ggml_cuda_ue4m3_to_fp32: half the E4M3 value (GGML's scale
// convention), NaN codes 0.
__device__ __forceinline__ float Ue4m3ToFp32(std::uint8_t x) {
  __nv_fp8_e4m3 xf;
  xf.__x = static_cast<__nv_fp8_storage_t>((x != 0x7F && x != 0xFF) ? x : 0);
  return static_cast<float>(xf) / 2;
}

// quantize.cu's nvfp4_native_scale_error: the squared error of a block
// quantized at `scale`.
__device__ __forceinline__ float ScaleError(const float vals[kBlockValues],
                                            const float inv_col_scale, const float inv_scale,
                                            const float scale) {
  const float scale_dequant = 2.0f * scale;
  float err = 0.0f;
#pragma unroll
  for (int k = 0; k < kBlockValues; k += 4) {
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

// quantize_mmq_nvfp4's block step: the UE4M3 scale code and the 16 E2M1
// codes (element 2i in the low nibble of byte i) of `vals` under the row's
// inverse scale.
__device__ __forceinline__ std::uint8_t QuantizeBlock(const float vals[kBlockValues],
                                                      float inv_col_scale, uint2& codes) {
  float amax_sub = 0.0f;
#pragma unroll
  for (int k = 0; k < kBlockValues; ++k) {
    amax_sub = fmaxf(amax_sub, fabsf(vals[k] * inv_col_scale));
  }
  constexpr int kOffsets[5] = {0, -1, 1, -2, 2};
  const int first = static_cast<int>(Fp32ToUe4m3(amax_sub / 6.0f));
  auto code = static_cast<std::uint8_t>(first);
  float scale = Ue4m3ToFp32(code);
  float best = ScaleError(vals, inv_col_scale, scale > 0.0f ? 0.5f / scale : 0.0f, scale);
#pragma unroll
  for (int i = 1; i < 5; ++i) {
    const int test = first + kOffsets[i];
    if (test < 0 || test > 0x7e) {
      continue;
    }
    const float test_scale = Ue4m3ToFp32(static_cast<std::uint8_t>(test));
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

// A row's scale, amax / (6 · 448), over its k values in `row` (shared or
// global), reduced over the block (a whole number of warps, at most 1,024
// threads) as quantize_mmq_nvfp4 reduces it (a max is order-free).
__device__ __forceinline__ float RowScale(const float* row, int k, float* warp_amax) {
  // Four float4 loads in flight a thread (a row is 16-byte aligned and k a
  // multiple of 16): a scalar load an iteration serialised K / blockDim L2
  // round trips (XM8c: about 25 us at K 17,408 for a one-row decode input).
  float amax = 0.0f;
  const auto* row4 = reinterpret_cast<const float4*>(row);
  const int k4 = k / 4;
  const int step = static_cast<int>(blockDim.x);
#pragma unroll 4
  for (int i = static_cast<int>(threadIdx.x); i < k4; i += step) {
    const float4 v = row4[i];
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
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

}  // namespace llmp::kernels::nvfp4q

#endif  // LLMP_KERNELS_DEVICE_NVFP4_QUANTIZE_CUH_
