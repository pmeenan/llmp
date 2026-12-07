// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The declared-W4A4 activation quantization of the NVFP4 integer products
// (nvfp4_w4a8_fp4.h): llmp.nvfp4.gemm.cutlass's QuantizeDenseRows
// arithmetic through the shared port (kernels/device/nvfp4_quantize.cuh),
// one thread a 16-value block. A row spans ceil(blocks / 256) blocks of 256
// threads (grid y the row); each reduces the whole row's amax itself (an
// order-free max, so every block's row scale is the same bits), which keeps a
// one-row decode input from serialising K / 16 scale searches on one SM
// (68 a thread at K 17,408 took 70 us with one 128-thread block a row). Built with
// -use_fast_math, as that kernel is (CMakeLists.txt).

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <format>
#include <string>

#include "kernels/decode/nvfp4_w4a8_fp4.h"
#include "kernels/device/nvfp4_quantize.cuh"

namespace llmp::kernels::decode {
namespace {

namespace q = nvfp4q;

__device__ __forceinline__ void Fp4QuantPdlSync() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  asm volatile("" : : : "memory");
}

__device__ __forceinline__ void Fp4QuantPdlLc() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// An E2M1 code (low nibble) as int8 2 · value.
__device__ __forceinline__ std::uint32_t Twice(std::uint32_t code) {
  const std::uint32_t m = (0xC8643210U >> ((code & 7U) * 4U)) & 15U;
  return ((code & 8U) != 0 ? (0U - m) : m) & 0xFFU;
}

// Same [2^-26, 2^27) safe factor check as nvfp4_w4a8.cu's W4A8IsSafeFactor.
__device__ __forceinline__ bool Fp4IsSafeFactor(float v) {
  const std::uint32_t ax = __float_as_uint(v) & 0x7FFFFFFFU;
  if (ax == 0U) return true;
  const std::uint32_t e = ax >> 23U;
  return (e - (127U - 26U)) <= (2U * 26U);
}

__global__ void QuantizeFp4(const float* x, std::uint64_t x_stride, int k,
                            std::int8_t* __restrict__ xq, float* __restrict__ xs,
                            float* __restrict__ xf, uint4* __restrict__ row_unsafe) {
  Fp4QuantPdlSync();
  __shared__ float warp_amax[32];
  const auto t = static_cast<std::uint64_t>(blockIdx.y);
  const float* row = x + (t * x_stride);
  const float row_scale = q::RowScale(row, k, warp_amax);
  const float inv = row_scale > 0.0f ? 1.0f / row_scale : 0.0f;
  const int blocks = k / q::kBlockValues;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const float f = row_scale * 0.25f;
    xf[t] = f;
    // Block scales xs are UE4M3 values in {0} U [2^-9, 448], always inside the
    // safe FMA range [2^-60, 2^36); extreme row scales are caught here via xf.
    if (row_unsafe != nullptr) {
      row_unsafe[t] = make_uint4(Fp4IsSafeFactor(f) ? 0U : 1U, 0U, 0U, 0U);
    }
  }
  if (blockIdx.x == 0 && blockIdx.y == 0 && row_unsafe != nullptr && threadIdx.x >= gridDim.y &&
      threadIdx.x < 16U) {
    row_unsafe[threadIdx.x] = make_uint4(0U, 0U, 0U, 0U);
  }
  const int b = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  if (b < blocks) {
    float vals[q::kBlockValues];
#pragma unroll
    for (int i = 0; i < q::kBlockValues; i += 4) {
      const float4 v = *reinterpret_cast<const float4*>(row + (b * q::kBlockValues) + i);
      vals[i] = v.x;
      vals[i + 1] = v.y;
      vals[i + 2] = v.z;
      vals[i + 3] = v.w;
    }
    uint2 c;
    const std::uint8_t scale = q::QuantizeBlock(vals, inv, c);
    std::uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const std::uint32_t half = (j < 2 ? c.x : c.y) >> (16U * static_cast<std::uint32_t>(j % 2));
      w[j] = Twice(half) | (Twice(half >> 4U) << 8U) | (Twice(half >> 8U) << 16U) |
             (Twice(half >> 12U) << 24U);
    }
    *reinterpret_cast<uint4*>(xq + (t * static_cast<std::uint64_t>(k)) +
                              (static_cast<std::uint64_t>(b) * q::kBlockValues)) =
        make_uint4(w[0], w[1], w[2], w[3]);
    // The GEMM's MMA multiplies the code's E4M3 value; GGML's convention
    // holds half of it.
    xs[(t * static_cast<std::uint64_t>(blocks)) + static_cast<std::uint64_t>(b)] =
        2.0f * q::Ue4m3ToFp32(scale);
  }
  Fp4QuantPdlLc();
}

}  // namespace

Status QuantizeNvfp4W4A8Fp4(const float* x, std::uint64_t x_stride, std::uint64_t k,
                            std::uint64_t rows, std::int8_t* xq, float* xs, float* xf,
                            std::uint32_t* row_unsafe, Stream stream) {
  if (k == 0 || k % 16U != 0 || k > (1U << 30U) || rows == 0)
    return std::unexpected(std::string("nvfp4 w4a8 fp4 quantization: K a multiple of 16, rows"));
  if (rows > 65535U) return std::unexpected(std::string("nvfp4 w4a8 fp4 quantization: rows"));
  constexpr unsigned kThreads = 256;
  const dim3 grid(static_cast<unsigned>((k / 16U + kThreads - 1U) / kThreads),
                  static_cast<unsigned>(rows));
  auto* s = static_cast<cudaStream_t>(stream);
  int device = -1;
  bool pdl = false;
  if (cudaGetDevice(&device) == cudaSuccess && device >= 0 && device < 64) {
    static std::atomic<int> cache[64] = {};
    const int cached = cache[device].load(std::memory_order_relaxed);
    if (cached != 0) {
      pdl = cached == 2;
    } else {
      cudaFuncAttributes attr{};
      int major = 0;
      pdl = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) ==
                cudaSuccess &&
            major >= 9 && cudaFuncGetAttributes(&attr, QuantizeFp4) == cudaSuccess &&
            attr.binaryVersion >= 90 && attr.ptxVersion >= 90;
      cache[device].store(pdl ? 2 : 1, std::memory_order_relaxed);
    }
  }
  auto* const row_unsafe_v = reinterpret_cast<uint4*>(row_unsafe);
  const int ki = static_cast<int>(k);
  if (pdl) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = dim3(kThreads);
    config.dynamicSmemBytes = 0;
    config.stream = s;
    config.attrs = &attr;
    config.numAttrs = 1;
    const cudaError_t launched = cudaLaunchKernelEx(&config, QuantizeFp4, x, x_stride, ki, xq, xs,
                                                    xf, row_unsafe_v);
    if (launched != cudaSuccess) {
      return std::unexpected(
          std::format("nvfp4 w4a8 fp4 quantization launch: {}", cudaGetErrorString(launched)));
    }
  } else {
    QuantizeFp4<<<grid, kThreads, 0, s>>>(x, x_stride, ki, xq, xs, xf, row_unsafe_v);
  }
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    return std::unexpected(std::format("nvfp4 w4a8 fp4 quantization: {}", cudaGetErrorString(e)));
  return {};
}

}  // namespace llmp::kernels::decode
