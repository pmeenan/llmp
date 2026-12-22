// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Fused FITQ input sign-flip + normalized Sylvester Walsh-Hadamard rotation +
// A8 quantization (whole-vector for FITQ 1.0, per-block 64/128 for FITQ 2.0)
// and FP32 rotation kernels. Capability-gated on execution::Feature::kPdl.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <expected>
#include <string>

#include "kernels/decode/decode_fitq.h"
#include "kernels/decode/decode_fitq_math.cuh"

namespace llmp::kernels::decode {
namespace {

constexpr std::uint64_t Align16(std::uint64_t v) { return (v + 15ULL) & ~15ULL; }

__device__ __forceinline__ float WarpReduceMax(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, mask));
  }
  return v;
}

__device__ __forceinline__ std::int32_t WarpReduceSum(std::int32_t v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, mask);
  }
  return v;
}

// Rotate one row of length `k` into `x_rot` (grid-stride over rows so rows > 65535 work).
__global__ void FitqRotateF32Kernel(const float* __restrict__ x, std::uint64_t rows,
                                    std::uint64_t x_stride, std::uint64_t k, std::uint32_t rot_in,
                                    const std::uint32_t* __restrict__ in_signs,
                                    float* __restrict__ x_rot) {
  extern __shared__ float smem[];
  const std::uint32_t blk = blockIdx.x;
  const std::uint64_t base = static_cast<std::uint64_t>(blk) * rot_in;

  for (std::uint64_t row = blockIdx.y; row < rows; row += gridDim.y) {
    const float* src = x + row * x_stride + base;
    float* dst = x_rot + row * k + base;

    if (rot_in <= 1U) {
      for (std::uint64_t i = threadIdx.x; i < k; i += blockDim.x) {
        dst[i] = x[row * x_stride + i];
      }
      continue;
    }
    for (std::uint32_t i = threadIdx.x; i < rot_in; i += blockDim.x) {
      smem[i] = src[i] * fitq_dev::LoadSign(in_signs, static_cast<std::uint32_t>(base + i));
    }
    __syncthreads();
    fitq_dev::HadamardBlockSmem(smem, rot_in, threadIdx.x, blockDim.x);
    for (std::uint32_t i = threadIdx.x; i < rot_in; i += blockDim.x) {
      dst[i] = smem[i];
    }
    if (row + gridDim.y < rows) __syncthreads();
  }
}

// Fused rotate + per-block A8 quantize (when rot_in % a8_block_size == 0 and a8_block_size > 0).
// Grid-stride over rows so rows > 65535 do not exceed CUDA's gridDim.y limit. Zero scratch memory!
__global__ void FitqRotateQuantA8BlockKernel(
    const float* __restrict__ x, std::uint64_t rows, std::uint64_t x_stride, std::uint64_t k,
    std::uint32_t rot_in, const std::uint32_t* __restrict__ in_signs, std::uint32_t a8_block_size,
    std::int8_t* __restrict__ a_s8, float* __restrict__ a_scale, std::int32_t* __restrict__ a_sum) {
  extern __shared__ float smem[];
  const std::uint32_t rot_blk = blockIdx.x;
  const std::uint32_t span = rot_in > 1U ? rot_in : a8_block_size;
  const std::uint64_t base = static_cast<std::uint64_t>(rot_blk) * span;
  const std::uint64_t n_blocks = k / a8_block_size;
  const std::uint32_t sub_blocks = span / a8_block_size;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t nwarps = blockDim.x >> 5U;

  for (std::uint64_t row = blockIdx.y; row < rows; row += gridDim.y) {
    const float* src = x + row * x_stride + base;
    if (rot_in > 1U) {
      for (std::uint32_t i = threadIdx.x; i < rot_in; i += blockDim.x) {
        smem[i] = src[i] * fitq_dev::LoadSign(in_signs, static_cast<std::uint32_t>(base + i));
      }
      __syncthreads();
      fitq_dev::HadamardBlockSmem(smem, rot_in, threadIdx.x, blockDim.x);
    } else {
      for (std::uint32_t i = threadIdx.x; i < a8_block_size; i += blockDim.x) {
        smem[i] = src[i];
      }
      __syncthreads();
    }

    // Each warp processes one or more a8_blocks independently.
    for (std::uint32_t sb = warp; sb < sub_blocks; sb += nwarps) {
      const std::uint32_t off = sb * a8_block_size;
      float mx = 0.0F;
      for (std::uint32_t i = lane; i < a8_block_size; i += 32U) {
        mx = fmaxf(mx, fabsf(smem[off + i]));
      }
      mx = WarpReduceMax(mx);
      const float m_b = fmaxf(1e-8F, mx);
      const float s_x = m_b * (1.0F / 127.0F);
      const float inv_s = 1.0F / s_x;

      std::int32_t local_sum = 0;
      const std::uint64_t g_base = base + off;
      for (std::uint32_t i = lane; i < a8_block_size; i += 32U) {
        const float r = rintf(smem[off + i] * inv_s);
        std::int32_t q = static_cast<std::int32_t>(r);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        a_s8[row * k + g_base + i] = static_cast<std::int8_t>(q);
        local_sum += q;
      }
      local_sum = WarpReduceSum(local_sum);
      if (lane == 0U) {
        const std::uint64_t b_idx = g_base / a8_block_size;
        a_scale[row * n_blocks + b_idx] = s_x;
        a_sum[row * n_blocks + b_idx] = local_sum;
      }
    }
    if (row + gridDim.y < rows) __syncthreads();
  }
}

// Whole-vector A8 quantize from already-rotated `x_rot[rows, k]` (FITQ 1.0 §9.3).
__global__ void FitqQuantA8WholeRowKernel(const float* __restrict__ x_rot, std::uint64_t rows,
                                          std::uint64_t k, std::int8_t* __restrict__ a_s8,
                                          float* __restrict__ a_scale,
                                          std::int32_t* __restrict__ a_sum) {
  __shared__ float smax[32];
  __shared__ std::int32_t ssum[32];
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t nwarps = blockDim.x >> 5U;

  for (std::uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const float* src = x_rot + row * k;

    float mx = 0.0F;
    for (std::uint64_t i = threadIdx.x; i < k; i += blockDim.x) {
      mx = fmaxf(mx, fabsf(src[i]));
    }
    mx = WarpReduceMax(mx);
    if (lane == 0U) smax[warp] = mx;
    __syncthreads();

    if (warp == 0U) {
      float v = lane < nwarps ? smax[lane] : 0.0F;
      v = WarpReduceMax(v);
      if (lane == 0U) {
        smax[0] = fmaxf(1e-8F, v) * (1.0F / 127.0F);
      }
    }
    __syncthreads();

    const float s_x = smax[0];
    const float inv_s = 1.0F / s_x;
    std::int32_t local_sum = 0;
    for (std::uint64_t i = threadIdx.x; i < k; i += blockDim.x) {
      const float r = rintf(src[i] * inv_s);
      std::int32_t q = static_cast<std::int32_t>(r);
      q = q < -127 ? -127 : (q > 127 ? 127 : q);
      a_s8[row * k + i] = static_cast<std::int8_t>(q);
      local_sum += q;
    }
    local_sum = WarpReduceSum(local_sum);
    if (lane == 0U) ssum[warp] = local_sum;
    __syncthreads();

    if (warp == 0U) {
      std::int32_t v = lane < nwarps ? ssum[lane] : 0;
      v = WarpReduceSum(v);
      if (lane == 0U) {
        a_scale[row] = s_x;
        a_sum[row] = v;
      }
    }
    if (row + gridDim.x < rows) __syncthreads();
  }
}

bool ValidRot(std::uint16_t r) {
  return r == 1U || (r >= 64U && r <= 4096U && (r & (r - 1U)) == 0U);
}

}  // namespace

std::uint64_t FitqLinearScratchBytes(std::uint64_t rows, std::uint64_t k,
                                     std::uint16_t a8_block_size, bool a16_only) {
  if (rows == 0 || k == 0) return 0;
  const std::uint64_t a16_bytes = Align16(rows * k * sizeof(float));
  if (a16_only) return a16_bytes;
  const std::uint64_t n_blocks = a8_block_size > 0 ? (k / a8_block_size) : 1ULL;
  const std::uint64_t s8_bytes = Align16(rows * k);
  const std::uint64_t scale_bytes = Align16(rows * n_blocks * sizeof(float));
  const std::uint64_t sum_bytes = Align16(rows * n_blocks * sizeof(std::int32_t));
  const std::uint64_t xrot_bytes = a8_block_size == 0 ? a16_bytes : 0ULL;
  return std::max(a16_bytes, s8_bytes + scale_bytes + sum_bytes + xrot_bytes);
}

std::uint64_t FitqMoeScratchBytes(std::uint64_t x_rows, std::uint64_t k,
                                  std::uint16_t a8_block_size, bool a16_only, std::uint64_t pairs,
                                  bool per_expert_in_signs, bool mixed_a16) {
  const std::uint64_t active_rows = (per_expert_in_signs || mixed_a16) ? pairs : x_rows;
  if (active_rows == 0 || k == 0) return 0;
  const std::uint64_t a16_bytes = Align16(active_rows * k * sizeof(float));
  if (a16_only) return a16_bytes;
  const std::uint64_t n_blocks = a8_block_size > 0 ? (k / a8_block_size) : 1ULL;
  const std::uint64_t s8_bytes = Align16(active_rows * k);
  const std::uint64_t scale_bytes = Align16(active_rows * n_blocks * sizeof(float));
  const std::uint64_t sum_bytes = Align16(active_rows * n_blocks * sizeof(std::int32_t));
  const std::uint64_t xrot_bytes = (a8_block_size == 0 || mixed_a16) ? a16_bytes : 0ULL;
  return std::max(a16_bytes, s8_bytes + scale_bytes + sum_bytes + xrot_bytes);
}

Status RunFitqRotateF32(const float* x, std::uint64_t rows, std::uint64_t k, std::uint64_t x_stride,
                        std::uint16_t rot_in, const void* in_signs, float* x_rot,
                        std::uint32_t /*device_features*/, Stream stream) {
  if (rows == 0 || k == 0) return {};
  if (!x || !x_rot || !ValidRot(rot_in) || (rot_in > 1U && k % rot_in != 0U) || x_stride < k) {
    return std::unexpected("FITQ rotate F32 invalid arguments");
  }
  const std::uint32_t blocks_x = rot_in > 1U ? static_cast<std::uint32_t>(k / rot_in) : 1U;
  const std::uint32_t threads =
      rot_in > 1U ? std::min<std::uint32_t>(256U, std::max<std::uint32_t>(64U, rot_in / 2U)) : 256U;
  const std::size_t smem_bytes = rot_in > 1U ? static_cast<std::size_t>(rot_in) * sizeof(float) : 0;
  const std::uint32_t grid_y = static_cast<std::uint32_t>(std::min<std::uint64_t>(rows, 65535ULL));
  dim3 grid(blocks_x, grid_y);
  FitqRotateF32Kernel<<<grid, threads, smem_bytes, static_cast<cudaStream_t>(stream)>>>(
      x, rows, x_stride, k, rot_in, reinterpret_cast<const std::uint32_t*>(in_signs), x_rot);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return std::unexpected(cudaGetErrorString(err));
  return {};
}

Status RunFitqRotateAndQuantizeA8(const float* x, std::uint64_t rows, std::uint64_t k,
                                  std::uint64_t x_stride, std::uint16_t rot_in,
                                  const void* in_signs, std::uint16_t a8_block_size,
                                  std::int8_t* a_s8, float* a_scale, std::int32_t* a_sum,
                                  float* x_rot_scratch, std::uint32_t device_features,
                                  Stream stream) {
  if (rows == 0 || k == 0) return {};
  if (!x || !a_s8 || !a_scale || !a_sum || !ValidRot(rot_in) || x_stride < k) {
    return std::unexpected("FITQ rotate+quantize A8 invalid arguments");
  }
  if (rot_in > 1U && k % rot_in != 0U) {
    return std::unexpected("FITQ K is not a multiple of rot_in");
  }
  if (a8_block_size > 0) {
    if (k % a8_block_size != 0U || (rot_in > 1U && rot_in % a8_block_size != 0U)) {
      return std::unexpected("FITQ a8_block_size must divide K and rot_in");
    }
    const std::uint32_t span = rot_in > 1U ? rot_in : a8_block_size;
    const std::uint32_t blocks_x = static_cast<std::uint32_t>(k / span);
    const std::uint32_t threads =
        std::min<std::uint32_t>(256U, std::max<std::uint32_t>(64U, (span / a8_block_size) * 32U));
    const std::size_t smem_bytes = static_cast<std::size_t>(span) * sizeof(float);
    const std::uint32_t grid_y =
        static_cast<std::uint32_t>(std::min<std::uint64_t>(rows, 65535ULL));
    dim3 grid(blocks_x, grid_y);
    FitqRotateQuantA8BlockKernel<<<grid, threads, smem_bytes, static_cast<cudaStream_t>(stream)>>>(
        x, rows, x_stride, k, rot_in, reinterpret_cast<const std::uint32_t*>(in_signs),
        a8_block_size, a_s8, a_scale, a_sum);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return std::unexpected(cudaGetErrorString(err));
    return {};
  }
  // Whole-vector scaling (FITQ 1.0 §9.3).
  if (!x_rot_scratch) {
    return std::unexpected("FITQ whole-vector A8 requires x_rot_scratch");
  }
  auto st = RunFitqRotateF32(x, rows, k, x_stride, rot_in, in_signs, x_rot_scratch, device_features,
                             stream);
  if (!st) return st;
  const std::uint32_t raw_threads = std::min<std::uint32_t>(
      256U, std::max<std::uint32_t>(64U, static_cast<std::uint32_t>(k / 4)));
  const std::uint32_t threads = (raw_threads + 31U) & ~31U;
  const std::uint32_t grid_x = static_cast<std::uint32_t>(std::min<std::uint64_t>(rows, 65535ULL));
  FitqQuantA8WholeRowKernel<<<grid_x, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      x_rot_scratch, rows, k, a_s8, a_scale, a_sum);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return std::unexpected(cudaGetErrorString(err));
  return {};
}

}  // namespace llmp::kernels::decode
