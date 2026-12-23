// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/dsa_ops.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"

namespace llmp::kernels::ggml {
namespace {

constexpr int kDsaThreads = 256;
constexpr std::uint32_t kDsaKvScaleBlock = 128;
constexpr std::uint32_t kDsaMaxGridY = 65535U;

void RecordDsaError(const char* stmt, const char* func, int line, cudaError_t err) {
  ggml_cuda_error(stmt, func, __FILE__, line, cudaGetErrorString(err));
}

constexpr std::uint64_t kDsaMaxScoreBytes = 64ULL << 20U;

struct DsaIndexerWorkspace {
  std::uint64_t codes_bytes = 0;
  std::uint64_t scales_bytes = 0;
  std::uint64_t scores_bytes = 0;
  std::uint64_t total_bytes = 0;
  std::uint32_t tile_rows = 1;
};

std::expected<DsaIndexerWorkspace, KernelFailure> DsaIndexerWorkspaceOf(const ggml_tensor* node) {
  const ggml_tensor* iq = node->src[0];
  const auto idim = static_cast<std::uint64_t>(LlmpOpInt(node, 0));
  const auto ih = static_cast<std::uint64_t>(LlmpOpInt(node, 1));
  const auto read_cells = static_cast<std::uint64_t>(LlmpOpInt(node, 3));
  const auto rows = static_cast<std::uint64_t>(iq->ne[2]);
  const auto reject = []() -> std::expected<DsaIndexerWorkspace, KernelFailure> {
    return std::unexpected(
        KernelFailure{.error = KernelError::kRejected,
                      .detail = "dsa_indexer_select_fp8 workspace byte count overflows"});
  };
  auto align_up = [](std::uint64_t v, std::uint64_t a, std::uint64_t& out) -> bool {
    if (v > UINT64_MAX - (a - 1ULL)) return false;
    out = (v + (a - 1ULL)) & ~(a - 1ULL);
    return true;
  };
  std::uint64_t ih_rows = 0;
  std::uint64_t codes_raw = 0;
  std::uint64_t scales_raw = 0;
  std::uint64_t row_score_bytes = 0;
  std::uint64_t scores_raw = 0;
  DsaIndexerWorkspace ws{};
  if (__builtin_mul_overflow(ih, rows, &ih_rows) ||
      __builtin_mul_overflow(idim, ih_rows, &codes_raw) ||
      __builtin_mul_overflow(ih_rows, sizeof(float), &scales_raw) ||
      __builtin_mul_overflow(read_cells, sizeof(float), &row_score_bytes)) {
    return reject();
  }
  const std::uint64_t max_tile_rows =
      row_score_bytes == 0 ? 1ULL
                           : std::max<std::uint64_t>(1ULL, kDsaMaxScoreBytes / row_score_bytes);
  const std::uint64_t tile_rows = std::min(rows, max_tile_rows);
  if (tile_rows > UINT32_MAX || __builtin_mul_overflow(row_score_bytes, tile_rows, &scores_raw) ||
      !align_up(codes_raw, 16ULL, ws.codes_bytes) ||
      !align_up(scales_raw, 16ULL, ws.scales_bytes) ||
      !align_up(scores_raw, 16ULL, ws.scores_bytes)) {
    return reject();
  }
  ws.tile_rows = static_cast<std::uint32_t>(tile_rows);
  std::uint64_t sum = 0;
  if (__builtin_add_overflow(ws.codes_bytes, ws.scales_bytes, &sum) ||
      __builtin_add_overflow(sum, ws.scores_bytes, &sum) ||
      !align_up(sum, 256ULL, ws.total_bytes)) {
    return reject();
  }
  return ws;
}

__device__ __forceinline__ float WarpSumF(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
  }
  return v;
}

__device__ __forceinline__ float WarpMaxF(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, offset));
  }
  return v;
}

__device__ __forceinline__ float BlockSumF(float v, float* smem) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int nwarps = static_cast<int>(blockDim.x) >> 5;
  v = WarpSumF(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  float total = (lane < nwarps) ? smem[lane] : 0.0F;
  if (warp == 0) {
    total = WarpSumF(total);
    if (lane == 0) smem[0] = total;
  }
  __syncthreads();
  const float result = smem[0];
  __syncthreads();
  return result;
}

__device__ __forceinline__ float BlockMaxF(float v, float* smem) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int nwarps = static_cast<int>(blockDim.x) >> 5;
  v = WarpMaxF(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  float total = (lane < nwarps) ? smem[lane] : 0.0F;
  if (warp == 0) {
    total = WarpMaxF(total);
    if (lane == 0) smem[0] = total;
  }
  __syncthreads();
  const float result = smem[0];
  __syncthreads();
  return result;
}

// UE8M0 upward power-of-two scale: 2^ceil(log2(max(amax, 1e-10) / 448.0)).
// Computed in double precision so boundary powers of two never overshoot.
__device__ __forceinline__ float Ue8m0CeilingScaleF(float amax) {
  const double a = fmax(static_cast<double>(amax), 1e-10);
  const int exp = static_cast<int>(ceil(log2(a / 448.0)));
  return static_cast<float>(ldexp(1.0, exp));
}

__device__ __forceinline__ std::uint8_t FloatToE4m3fn(float x) {
  return static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float E4m3fnToFloat(std::uint8_t code) {
  const __half_raw h = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
  return __half2float(*reinterpret_cast<const __half*>(&h));
}

__global__ void AffineLayerNormKernel(const float* __restrict__ x, const float* __restrict__ gamma,
                                      const float* __restrict__ beta, float* __restrict__ out,
                                      std::uint32_t width, float eps) {
  __shared__ float smem[kDsaThreads / 32];
  const std::uint32_t row = blockIdx.x;
  const std::uint64_t base = static_cast<std::uint64_t>(row) * width;

  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
    sum += x[base + i];
  }
  const float mean = BlockSumF(sum, smem) / static_cast<float>(width);

  float sq = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
    const float d = x[base + i] - mean;
    sq += d * d;
  }
  const float inv = rsqrtf((BlockSumF(sq, smem) / static_cast<float>(width)) + eps);

  for (std::uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
    float y = (x[base + i] - mean) * inv;
    if (gamma != nullptr) y *= gamma[i];
    if (beta != nullptr) y += beta[i];
    out[base + i] = y;
  }
}

__global__ void Ue8m0QuantE4m3Kernel(const float* __restrict__ x,
                                     std::uint8_t* __restrict__ out_codes,
                                     float* __restrict__ out_scales, std::uint32_t block_size) {
  __shared__ float smem[kDsaThreads / 32];
  const std::uint32_t blk = blockIdx.x;
  const std::uint64_t base = static_cast<std::uint64_t>(blk) * block_size;
  float amax = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < block_size; i += blockDim.x) {
    amax = fmaxf(amax, fabsf(x[base + i]));
  }
  const float scale = Ue8m0CeilingScaleF(BlockMaxF(amax, smem));
  if (threadIdx.x == 0) out_scales[blk] = scale;
  const float inv = 1.0F / scale;
  for (std::uint32_t i = threadIdx.x; i < block_size; i += blockDim.x) {
    const float v = fminf(fmaxf(x[base + i] * inv, -448.0F), 448.0F);
    out_codes[base + i] = FloatToE4m3fn(v);
  }
}

__global__ void DsaKvStoreFp8DsKernel(const float* __restrict__ k, const float* __restrict__ v,
                                      std::uint8_t* __restrict__ kv_cache, std::uint32_t head_dim,
                                      std::uint32_t first_cell,
                                      const std::int64_t* __restrict__ cells,
                                      std::uint64_t num_cells) {
  __shared__ float smem[4];  // 128 threads / 32
  const std::uint32_t t = blockIdx.x;
  const std::int64_t cell = cells != nullptr ? cells[t] : static_cast<std::int64_t>(first_cell + t);
  if (cell < 0 || (num_cells > 0ULL && static_cast<std::uint64_t>(cell) >= num_cells)) return;
  const std::uint32_t n_blocks_per_vec = head_dim / kDsaKvScaleBlock;
  const std::uint64_t cell_bytes = (2ULL * head_dim) + (4ULL * 2ULL * n_blocks_per_vec);
  std::uint8_t* dst = kv_cache + (static_cast<std::uint64_t>(cell) * cell_bytes);
  float* dst_scales = reinterpret_cast<float*>(dst + (2ULL * head_dim));
  const std::uint64_t src_base = static_cast<std::uint64_t>(t) * head_dim;

  for (std::uint32_t blk = 0; blk < n_blocks_per_vec; ++blk) {
    const std::uint32_t off = blk * kDsaKvScaleBlock;
    // K block
    float amax_k = 0.0F;
    for (std::uint32_t i = threadIdx.x; i < kDsaKvScaleBlock; i += blockDim.x) {
      amax_k = fmaxf(amax_k, fabsf(k[src_base + off + i]));
    }
    const float sk = Ue8m0CeilingScaleF(BlockMaxF(amax_k, smem));
    if (threadIdx.x == 0) dst_scales[blk] = sk;
    const float inv_k = 1.0F / sk;
    for (std::uint32_t i = threadIdx.x; i < kDsaKvScaleBlock; i += blockDim.x) {
      const float val = fminf(fmaxf(k[src_base + off + i] * inv_k, -448.0F), 448.0F);
      dst[off + i] = FloatToE4m3fn(val);
    }

    // V block
    float amax_v = 0.0F;
    for (std::uint32_t i = threadIdx.x; i < kDsaKvScaleBlock; i += blockDim.x) {
      amax_v = fmaxf(amax_v, fabsf(v[src_base + off + i]));
    }
    const float sv = Ue8m0CeilingScaleF(BlockMaxF(amax_v, smem));
    if (threadIdx.x == 0) dst_scales[n_blocks_per_vec + blk] = sv;
    const float inv_v = 1.0F / sv;
    for (std::uint32_t i = threadIdx.x; i < kDsaKvScaleBlock; i += blockDim.x) {
      const float val = fminf(fmaxf(v[src_base + off + i] * inv_v, -448.0F), 448.0F);
      dst[head_dim + off + i] = FloatToE4m3fn(val);
    }
  }
}

__global__ void DsaIndexerStoreFp8Kernel(const float* __restrict__ idx_k,
                                         std::uint8_t* __restrict__ idx_cache, std::uint32_t idim,
                                         std::uint32_t first_cell,
                                         const std::int64_t* __restrict__ cells,
                                         std::uint64_t num_cells) {
  __shared__ float smem[4];
  const std::uint32_t t = blockIdx.x;
  const std::int64_t cell = cells != nullptr ? cells[t] : static_cast<std::int64_t>(first_cell + t);
  if (cell < 0 || (num_cells > 0ULL && static_cast<std::uint64_t>(cell) >= num_cells)) return;
  const std::uint64_t cell_bytes = static_cast<std::uint64_t>(idim) + 4ULL;
  std::uint8_t* dst = idx_cache + (static_cast<std::uint64_t>(cell) * cell_bytes);
  const float* src = idx_k + (static_cast<std::uint64_t>(t) * idim);

  float amax = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < idim; i += blockDim.x) {
    amax = fmaxf(amax, fabsf(src[i]));
  }
  const float s = Ue8m0CeilingScaleF(BlockMaxF(amax, smem));
  if (threadIdx.x == 0) {
    *reinterpret_cast<float*>(dst + idim) = s;
  }
  const float inv = 1.0F / s;
  for (std::uint32_t i = threadIdx.x; i < idim; i += blockDim.x) {
    const float val = fminf(fmaxf(src[i] * inv, -448.0F), 448.0F);
    dst[i] = FloatToE4m3fn(val);
  }
}

__device__ __forceinline__ void E4m3x2ToFloat2(std::uint16_t packed, float& a, float& b) {
  const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3);
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  a = f2.x;
  b = f2.y;
}

// SMEM-staged 4-query-row tiled FP8 indexer scorer (idim <= 128, idim % 4 == 0,
// ih <= 16): all 256 threads in the CTA unpack up to 4 query rows' E4M3 codes
// into exact FP16 `__half2` shared memory once per CTA (16 KiB SMEM) and share
// each 132-byte `idx_cache` cell across all 4 query rows, with early causal
// tile-skipping when an entire 4-row query tile precedes cell `c`.
__global__ void DsaIndexerScoreTiled4Kernel(const std::uint8_t* __restrict__ q_codes,
                                            const float* __restrict__ q_scales,
                                            const std::uint8_t* __restrict__ idx_cache,
                                            const float* __restrict__ weights,
                                            float* __restrict__ scores, std::uint32_t idim,
                                            std::uint32_t ih, std::uint32_t num_cells,
                                            std::uint32_t first_cell, std::uint32_t total_rows,
                                            const std::int32_t* __restrict__ positions) {
  constexpr std::uint32_t kRowTile = 4U;
  __shared__ __half2 sh_q_h2[kRowTile][16U * 64U];
  __shared__ float sh_w_eff[kRowTile][16U];
  __shared__ std::int32_t sh_max_pos[kRowTile];

  const std::uint32_t t0 = blockIdx.y * kRowTile;
  if (t0 >= total_rows) return;
  const std::uint32_t rows_tile = (total_rows - t0) < kRowTile ? (total_rows - t0) : kRowTile;
  const std::uint32_t n4 = idim / 4U;
  const std::uint32_t q_words_per_row = ih * n4;
  const float inv_sqrt = rsqrtf(static_cast<float>(idim * ih));

  if (threadIdx.x < (kRowTile * 16U)) {
    const std::uint32_t r = threadIdx.x >> 4U;
    const std::uint32_t h = threadIdx.x & 15U;
    if (r < rows_tile) {
      if (h < ih) {
        const std::uint64_t idx = (static_cast<std::uint64_t>(t0 + r) * ih) + h;
        sh_w_eff[r][h] = weights[idx] * q_scales[idx] * inv_sqrt;
      }
      if (h == 0U) {
        sh_max_pos[r] = positions != nullptr ? positions[t0 + r]
                                             : static_cast<std::int32_t>(first_cell + t0 + r);
      }
    }
  }

  const std::uint32_t total_q_words = rows_tile * q_words_per_row;
  const auto* q_base_u32 = reinterpret_cast<const std::uint32_t*>(
      q_codes + (static_cast<std::uint64_t>(t0) * ih * idim));
  for (std::uint32_t idx = threadIdx.x; idx < total_q_words; idx += blockDim.x) {
    const std::uint32_t r = idx / q_words_per_row;
    const std::uint32_t rem_w = idx % q_words_per_row;
    const std::uint32_t qw = __ldg(&q_base_u32[idx]);
    const __half2_raw lo =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(qw & 0xFFFFU), __NV_E4M3);
    const __half2_raw hi =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(qw >> 16U), __NV_E4M3);
    sh_q_h2[r][(rem_w * 2U) + 0U] = *reinterpret_cast<const __half2*>(&lo);
    sh_q_h2[r][(rem_w * 2U) + 1U] = *reinterpret_cast<const __half2*>(&hi);
  }
  __syncthreads();

  const std::uint32_t c = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (c >= num_cells) return;

  bool any_visible = false;
  for (std::uint32_t r = 0; r < rows_tile; ++r) {
    if (static_cast<std::int64_t>(c) <= static_cast<std::int64_t>(sh_max_pos[r])) {
      any_visible = true;
    }
  }
  if (!any_visible) {
    for (std::uint32_t r = 0; r < rows_tile; ++r) {
      scores[(static_cast<std::uint64_t>(t0 + r) * num_cells) + c] = -INFINITY;
    }
    return;
  }

  const std::uint64_t cell_bytes = static_cast<std::uint64_t>(idim) + 4ULL;
  const std::uint8_t* k_ptr = idx_cache + (static_cast<std::uint64_t>(c) * cell_bytes);
  const float sk = *reinterpret_cast<const float*>(k_ptr + idim);
  const auto* k_u32 = reinterpret_cast<const std::uint32_t*>(k_ptr);

  float dots[kRowTile][16U];
  for (std::uint32_t r = 0; r < rows_tile; ++r) {
    for (std::uint32_t h = 0; h < ih; ++h) dots[r][h] = 0.0F;
  }

  for (std::uint32_t i4 = 0; i4 < n4; ++i4) {
    const std::uint32_t kw = __ldg(&k_u32[i4]);
    float k0, k1, k2, k3;
    E4m3x2ToFloat2(static_cast<std::uint16_t>(kw & 0xFFFFU), k0, k1);
    E4m3x2ToFloat2(static_cast<std::uint16_t>(kw >> 16U), k2, k3);
    for (std::uint32_t h = 0; h < ih; ++h) {
      const std::uint32_t h_off = (h * n4 + i4) * 2U;
      for (std::uint32_t r = 0; r < rows_tile; ++r) {
        const float2 q01 = __half22float2(sh_q_h2[r][h_off + 0U]);
        const float2 q23 = __half22float2(sh_q_h2[r][h_off + 1U]);
        dots[r][h] = fmaf(q01.x, k0, dots[r][h]);
        dots[r][h] = fmaf(q01.y, k1, dots[r][h]);
        dots[r][h] = fmaf(q23.x, k2, dots[r][h]);
        dots[r][h] = fmaf(q23.y, k3, dots[r][h]);
      }
    }
  }

  for (std::uint32_t r = 0; r < rows_tile; ++r) {
    const std::uint64_t out_idx = (static_cast<std::uint64_t>(t0 + r) * num_cells) + c;
    if (static_cast<std::int64_t>(c) > static_cast<std::int64_t>(sh_max_pos[r])) {
      scores[out_idx] = -INFINITY;
    } else {
      float total = 0.0F;
      for (std::uint32_t h = 0; h < ih; ++h) {
        total += sh_w_eff[r][h] * fmaxf(0.0F, dots[r][h] * sk);
      }
      scores[out_idx] = total;
    }
  }
}

__global__ void DsaIndexerScoreKernel(const std::uint8_t* __restrict__ q_codes,
                                      const float* __restrict__ q_scales,
                                      const std::uint8_t* __restrict__ idx_cache,
                                      const float* __restrict__ weights, float* __restrict__ scores,
                                      std::uint32_t idim, std::uint32_t ih, std::uint32_t num_cells,
                                      std::uint32_t first_cell,
                                      const std::int32_t* __restrict__ positions) {
  const std::uint32_t c = (blockIdx.x * blockDim.x) + threadIdx.x;
  const std::uint32_t t = blockIdx.y;
  if (c >= num_cells) return;
  const std::uint64_t out_idx = (static_cast<std::uint64_t>(t) * num_cells) + c;
  const std::int32_t max_pos =
      positions != nullptr ? positions[t] : static_cast<std::int32_t>(first_cell + t);
  if (static_cast<std::int64_t>(c) > static_cast<std::int64_t>(max_pos)) {
    scores[out_idx] = -INFINITY;
    return;
  }
  const std::uint64_t cell_bytes = static_cast<std::uint64_t>(idim) + 4ULL;
  const std::uint8_t* k_ptr = idx_cache + (static_cast<std::uint64_t>(c) * cell_bytes);
  const float sk = *reinterpret_cast<const float*>(k_ptr + idim);
  const float inv_sqrt = rsqrtf(static_cast<float>(idim * ih));

  // Fast path: vectorized fp8x2 loads and single K-pass reuse across all ih heads
  // when idim == 128 (or even multiple with 4-byte aligned pointers).
  if ((idim % 4U) == 0U && (reinterpret_cast<std::uintptr_t>(k_ptr) % 4U) == 0U &&
      (reinterpret_cast<std::uintptr_t>(q_codes) % 4U) == 0U && ih <= 16U) {
    float dots[16];
    for (std::uint32_t h = 0; h < ih; ++h) dots[h] = 0.0F;
    const std::uint32_t n4 = idim / 4U;
    const auto* k_u32 = reinterpret_cast<const std::uint32_t*>(k_ptr);
    const std::uint64_t q_row_base = static_cast<std::uint64_t>(t) * ih * idim;
    for (std::uint32_t i4 = 0; i4 < n4; ++i4) {
      const std::uint32_t kw = __ldg(&k_u32[i4]);
      float k0, k1, k2, k3;
      E4m3x2ToFloat2(static_cast<std::uint16_t>(kw & 0xFFFFU), k0, k1);
      E4m3x2ToFloat2(static_cast<std::uint16_t>(kw >> 16U), k2, k3);
      for (std::uint32_t h = 0; h < ih; ++h) {
        const auto* q_u32 = reinterpret_cast<const std::uint32_t*>(
            q_codes + q_row_base + (static_cast<std::uint64_t>(h) * idim));
        const std::uint32_t qw = __ldg(&q_u32[i4]);
        float q0, q1, q2, q3;
        E4m3x2ToFloat2(static_cast<std::uint16_t>(qw & 0xFFFFU), q0, q1);
        E4m3x2ToFloat2(static_cast<std::uint16_t>(qw >> 16U), q2, q3);
        dots[h] = fmaf(q0, k0, dots[h]);
        dots[h] = fmaf(q1, k1, dots[h]);
        dots[h] = fmaf(q2, k2, dots[h]);
        dots[h] = fmaf(q3, k3, dots[h]);
      }
    }
    float total = 0.0F;
    for (std::uint32_t h = 0; h < ih; ++h) {
      const float w_eff = weights[(static_cast<std::uint64_t>(t) * ih) + h] *
                          q_scales[(static_cast<std::uint64_t>(t) * ih) + h] * inv_sqrt;
      total += w_eff * fmaxf(0.0F, dots[h] * sk);
    }
    scores[out_idx] = total;
    return;
  }

  float total = 0.0F;
  for (std::uint32_t h = 0; h < ih; ++h) {
    const std::uint8_t* q_ptr = q_codes + (((static_cast<std::uint64_t>(t) * ih) + h) * idim);
    float dot = 0.0F;
    for (std::uint32_t i = 0; i < idim; ++i) {
      dot += E4m3fnToFloat(q_ptr[i]) * E4m3fnToFloat(k_ptr[i]);
    }
    const float w_eff = weights[(static_cast<std::uint64_t>(t) * ih) + h] *
                        q_scales[(static_cast<std::uint64_t>(t) * ih) + h] * inv_sqrt;
    const float relu_dot = fmaxf(0.0F, dot * sk);
    total += w_eff * relu_dot;
  }
  scores[out_idx] = total;
}

__device__ __forceinline__ std::uint32_t OrderedBits(float x) {
  if (isnan(x)) return 0U;
  if (x == 0.0F) x = 0.0F;
  constexpr std::uint32_t kSignBit = 1U << 31U;
  const std::uint32_t u = __float_as_uint(x);
  return (u & kSignBit) != 0U ? ~u : (u | kSignBit);
}

// Deterministic radix-threshold top-K selector (one block per query row):
// finds exact k-th order-preserving bit pattern via 4 x 8-bit histogram passes,
// then emits every cell strictly above threshold and the lowest-indexed ties
// up to `top_k`, in ascending cell order.
__global__ void DsaTopKSelectKernel(const float* __restrict__ scores,
                                    std::int32_t* __restrict__ out_indices, std::uint32_t num_cells,
                                    std::uint32_t top_k) {
  __shared__ std::uint32_t hist[256];
  __shared__ std::uint32_t sh_prefix;
  __shared__ std::uint32_t sh_rem;
  __shared__ std::uint32_t sh_count;
  __shared__ std::uint32_t sh_eq_keep;

  const std::uint32_t t = blockIdx.x;
  const float* row = scores + (static_cast<std::uint64_t>(t) * num_cells);
  std::int32_t* dst = out_indices + (static_cast<std::uint64_t>(t) * top_k);

  if (num_cells <= top_k) {
    for (std::uint32_t i = threadIdx.x; i < top_k; i += blockDim.x) {
      dst[i] =
          (i < num_cells && !(isinf(row[i]) && row[i] < 0.0F)) ? static_cast<std::int32_t>(i) : -1;
    }
    return;
  }

  // Count visible (non--inf) candidates; if <= top_k, emit all visible cells in ascending order
  // using 256-thread warp-ballot compaction (bit-exact ascending order, zero serial threadIdx==0
  // scan).
  constexpr std::uint32_t kWarps = kDsaThreads / 32U;
  __shared__ std::uint32_t sh_visible;
  __shared__ std::uint32_t sh_w_gt[kWarps];
  __shared__ std::uint32_t sh_w_eq[kWarps];
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane_lt_mask = (1U << lane) - 1U;

  if (threadIdx.x == 0) sh_visible = 0U;
  __syncthreads();
  std::uint32_t local_vis = 0U;
  for (std::uint32_t c = threadIdx.x; c < num_cells; c += blockDim.x) {
    if (!(isinf(row[c]) && row[c] < 0.0F)) ++local_vis;
  }
  atomicAdd(&sh_visible, local_vis);
  __syncthreads();
  if (sh_visible <= top_k) {
    if (threadIdx.x == 0U) sh_count = 0U;
    __syncthreads();
    for (std::uint32_t c0 = 0; c0 < num_cells; c0 += kDsaThreads) {
      const std::uint32_t c = c0 + threadIdx.x;
      const bool keep = (c < num_cells) && !(isinf(row[c]) && row[c] < 0.0F);
      const std::uint32_t m_keep = __ballot_sync(0xFFFFFFFFU, keep);
      if (lane == 0U) sh_w_gt[warp] = static_cast<std::uint32_t>(__popc(m_keep));
      __syncthreads();
      std::uint32_t w_off = 0U;
#pragma unroll
      for (std::uint32_t w = 0; w < kWarps; ++w) {
        if (w < warp) w_off += sh_w_gt[w];
      }
      const std::uint32_t base_out = sh_count;
      if (keep) {
        dst[base_out + w_off + static_cast<std::uint32_t>(__popc(m_keep & lane_lt_mask))] =
            static_cast<std::int32_t>(c);
      }
      std::uint32_t tile_tot = 0U;
      if (threadIdx.x == 0U) {
#pragma unroll
        for (std::uint32_t w = 0; w < kWarps; ++w) tile_tot += sh_w_gt[w];
      }
      __syncthreads();
      if (threadIdx.x == 0U) sh_count = base_out + tile_tot;
      __syncthreads();
    }
    for (std::uint32_t i = sh_count + threadIdx.x; i < top_k; i += kDsaThreads) {
      dst[i] = -1;
    }
    return;
  }

  std::uint32_t prefix = 0U;
  std::uint32_t mask = 0U;
  std::uint32_t rem = top_k;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (std::uint32_t b = threadIdx.x; b < 256U; b += blockDim.x) hist[b] = 0U;
    __syncthreads();
    for (std::uint32_t c = threadIdx.x; c < num_cells; c += blockDim.x) {
      if (isinf(row[c]) && row[c] < 0.0F) continue;
      const std::uint32_t key = OrderedBits(row[c]);
      if ((key & mask) == prefix) {
        atomicAdd(&hist[(key >> shift) & 0xFFU], 1U);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      std::uint32_t above = 0U;
      for (int b = 255; b >= 0; --b) {
        const std::uint32_t cnt = hist[b];
        if (above + cnt >= rem) {
          sh_prefix = prefix | (static_cast<std::uint32_t>(b) << shift);
          sh_rem = rem - above;
          break;
        }
        above += cnt;
      }
    }
    __syncthreads();
    prefix = sh_prefix;
    rem = sh_rem;
    mask |= (0xFFU << shift);
  }

  // `prefix` is now the exact ordered bit key of the k-th largest score;
  // `rem` is how many cells equal to `prefix` must be kept (lowest indices).
  // 256-thread warp-ballot ascending compaction produces bit-exact ascending
  // indices and lowest-index tie-breaking without a single-thread scan.
  if (threadIdx.x == 0U) {
    sh_count = 0U;
    sh_eq_keep = rem;
  }
  __syncthreads();
  for (std::uint32_t c0 = 0; c0 < num_cells; c0 += kDsaThreads) {
    const std::uint32_t c = c0 + threadIdx.x;
    const bool vis = (c < num_cells) && !(isinf(row[c]) && row[c] < 0.0F);
    const std::uint32_t key = vis ? OrderedBits(row[c]) : 0U;
    const bool gt = vis && (key > prefix);
    const bool eq = vis && (key == prefix);
    const std::uint32_t m_gt = __ballot_sync(0xFFFFFFFFU, gt);
    const std::uint32_t m_eq = __ballot_sync(0xFFFFFFFFU, eq);
    if (lane == 0U) {
      sh_w_gt[warp] = static_cast<std::uint32_t>(__popc(m_gt));
      sh_w_eq[warp] = static_cast<std::uint32_t>(__popc(m_eq));
    }
    __syncthreads();
    std::uint32_t eq_before_warp = 0U;
#pragma unroll
    for (std::uint32_t w = 0; w < kWarps; ++w) {
      if (w < warp) eq_before_warp += sh_w_eq[w];
    }
    const std::uint32_t eq_rank =
        eq_before_warp + static_cast<std::uint32_t>(__popc(m_eq & lane_lt_mask));
    const std::uint32_t eq_rem = sh_eq_keep;
    const bool keep = gt || (eq && (eq_rank < eq_rem));
    const std::uint32_t m_keep = __ballot_sync(0xFFFFFFFFU, keep);
    __syncthreads();
    if (lane == 0U) sh_w_gt[warp] = static_cast<std::uint32_t>(__popc(m_keep));
    __syncthreads();
    std::uint32_t keep_before_warp = 0U;
#pragma unroll
    for (std::uint32_t w = 0; w < kWarps; ++w) {
      if (w < warp) keep_before_warp += sh_w_gt[w];
    }
    const std::uint32_t base_out = sh_count;
    if (keep) {
      dst[base_out + keep_before_warp + static_cast<std::uint32_t>(__popc(m_keep & lane_lt_mask))] =
          static_cast<std::int32_t>(c);
    }
    std::uint32_t tile_keep = 0U;
    std::uint32_t tile_eq = 0U;
    if (threadIdx.x == 0U) {
#pragma unroll
      for (std::uint32_t w = 0; w < kWarps; ++w) {
        tile_keep += sh_w_gt[w];
        tile_eq += sh_w_eq[w];
      }
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
      sh_count = base_out + tile_keep;
      sh_eq_keep = tile_eq >= eq_rem ? 0U : (eq_rem - tile_eq);
    }
    __syncthreads();
  }
  for (std::uint32_t i = sh_count + threadIdx.x; i < top_k; i += kDsaThreads) {
    dst[i] = -1;
  }
}

// 8 warps (256 threads) per `(head, query_row)`: each warp sweeps strided KV
// cells (`idx = warp; idx < count; idx += 8`) with register-resident `q`/`acc`
// and vectorized 8-byte FP8 loads, then ONE final online-softmax merge across
// the 8 warps (single __syncthreads() total instead of per-cell barriers).
__global__ void DsaSparseMqaFp8DsWarp256Kernel(const float* __restrict__ q,
                                               const std::uint8_t* __restrict__ kv_cache,
                                               const std::int32_t* __restrict__ selected_indices,
                                               float* __restrict__ out, std::uint32_t heads,
                                               std::uint32_t num_cells, std::uint32_t top_k,
                                               std::uint32_t first_cell,
                                               const std::int32_t* __restrict__ positions) {
  constexpr std::uint32_t kHeadDim = 256U;
  constexpr std::uint32_t kBlocks = kHeadDim / kDsaKvScaleBlock;  // 2
  constexpr std::uint64_t kCellBytes = (2ULL * kHeadDim) + (4ULL * 2ULL * kBlocks);
  constexpr std::uint32_t kWarps = kDsaThreads / 32U;  // 8

  __shared__ float sh_m[kWarps];
  __shared__ float sh_d[kWarps];
  __shared__ float sh_acc[kWarps][kHeadDim];

  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t off = lane * 8U;
  const std::uint32_t blk = off / kDsaKvScaleBlock;  // 0 (lanes 0..15) or 1 (lanes 16..31)
  const float scale = rsqrtf(static_cast<float>(kHeadDim));

  const float* q_ptr = q + (((static_cast<std::uint64_t>(t) * heads) + h) * kHeadDim) + off;
  float* out_ptr = out + (((static_cast<std::uint64_t>(t) * heads) + h) * kHeadDim) + off;
  float q_reg[8];
  float acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    q_reg[j] = __ldg(&q_ptr[j]);
    acc[j] = 0.0F;
  }

  const std::int32_t max_pos_i =
      positions != nullptr ? positions[t] : static_cast<std::int32_t>(first_cell + t);
  const std::uint32_t max_pos = max_pos_i < 0 ? 0U : static_cast<std::uint32_t>(max_pos_i);
  const std::uint32_t dense_count = (max_pos + 1U) < num_cells ? (max_pos + 1U) : num_cells;
  const std::uint32_t count = (selected_indices != nullptr) ? top_k : dense_count;
  const std::int32_t* sel_row = (selected_indices != nullptr)
                                    ? (selected_indices + (static_cast<std::uint64_t>(t) * top_k))
                                    : nullptr;

  float m = -INFINITY;
  float denom = 0.0F;
  for (std::uint32_t idx = warp; idx < count; idx += kWarps) {
    const std::int32_t cell =
        (sel_row != nullptr) ? __ldg(&sel_row[idx]) : static_cast<std::int32_t>(idx);
    if (cell < 0 || static_cast<std::uint32_t>(cell) >= num_cells ||
        static_cast<std::uint32_t>(cell) > max_pos || max_pos_i < 0) {
      continue;
    }
    const std::uint8_t* ptr = kv_cache + (static_cast<std::uint64_t>(cell) * kCellBytes);
    const float* scales = reinterpret_cast<const float*>(ptr + (2ULL * kHeadDim));
    const float sk = __ldg(&scales[blk]);
    const uint2 k_u2 = __ldg(reinterpret_cast<const uint2*>(ptr + off));
    float kf[8];
    E4m3x2ToFloat2(static_cast<std::uint16_t>(k_u2.x & 0xFFFFU), kf[0], kf[1]);
    E4m3x2ToFloat2(static_cast<std::uint16_t>(k_u2.x >> 16U), kf[2], kf[3]);
    E4m3x2ToFloat2(static_cast<std::uint16_t>(k_u2.y & 0xFFFFU), kf[4], kf[5]);
    E4m3x2ToFloat2(static_cast<std::uint16_t>(k_u2.y >> 16U), kf[6], kf[7]);
    float partial = 0.0F;
#pragma unroll
    for (int j = 0; j < 8; ++j) partial = fmaf(q_reg[j], kf[j] * sk, partial);
    const float logit = WarpSumF(partial) * scale;
    const float new_m = fmaxf(m, logit);
    const float alpha = (m == -INFINITY) ? 0.0F : expf(m - new_m);
    const float p = expf(logit - new_m);
    denom = (denom * alpha) + p;
    m = new_m;

    const float sv = __ldg(&scales[kBlocks + blk]);
    const float p_sv = p * sv;
    const uint2 v_u2 = __ldg(reinterpret_cast<const uint2*>(ptr + kHeadDim + off));
    float vf[8];
    E4m3x2ToFloat2(static_cast<std::uint16_t>(v_u2.x & 0xFFFFU), vf[0], vf[1]);
    E4m3x2ToFloat2(static_cast<std::uint16_t>(v_u2.x >> 16U), vf[2], vf[3]);
    E4m3x2ToFloat2(static_cast<std::uint16_t>(v_u2.y & 0xFFFFU), vf[4], vf[5]);
    E4m3x2ToFloat2(static_cast<std::uint16_t>(v_u2.y >> 16U), vf[6], vf[7]);
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = fmaf(p_sv, vf[j], acc[j] * alpha);
  }

  if (lane == 0U) {
    sh_m[warp] = m;
    sh_d[warp] = denom;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) sh_acc[warp][off + j] = acc[j];
  __syncthreads();

  if (warp == 0U) {
    float g_m = -INFINITY;
#pragma unroll
    for (std::uint32_t w = 0; w < kWarps; ++w) g_m = fmaxf(g_m, sh_m[w]);
    float g_d = 0.0F;
    float g_acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) g_acc[j] = 0.0F;
#pragma unroll
    for (std::uint32_t w = 0; w < kWarps; ++w) {
      const float dw = sh_d[w];
      if (dw > 0.0F) {
        const float wt = expf(sh_m[w] - g_m);
        g_d += dw * wt;
#pragma unroll
        for (int j = 0; j < 8; ++j) g_acc[j] = fmaf(sh_acc[w][off + j], wt, g_acc[j]);
      }
    }
    const float inv_d = g_d > 0.0F ? (1.0F / g_d) : 0.0F;
#pragma unroll
    for (int j = 0; j < 8; ++j) out_ptr[j] = g_acc[j] * inv_d;
  }
}

// One block per `(head, query_row)`: causal MQA over packed `fp8_ds` KV cache.
__global__ void DsaSparseMqaFp8DsKernel(const float* __restrict__ q,
                                        const std::uint8_t* __restrict__ kv_cache,
                                        const std::int32_t* __restrict__ selected_indices,
                                        float* __restrict__ out, std::uint32_t heads,
                                        std::uint32_t head_dim, std::uint32_t num_cells,
                                        std::uint32_t top_k, std::uint32_t first_cell,
                                        const std::int32_t* __restrict__ positions) {
  __shared__ float sh_q[512];  // supports head_dim <= 512
  __shared__ float sh_acc[512];
  __shared__ float sh_red[kDsaThreads / 32];

  const std::uint32_t h = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t n_blocks = head_dim / kDsaKvScaleBlock;
  const std::uint64_t cell_bytes = (2ULL * head_dim) + (4ULL * 2ULL * n_blocks);
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const float* q_ptr = q + (((static_cast<std::uint64_t>(t) * heads) + h) * head_dim);
  float* out_ptr = out + (((static_cast<std::uint64_t>(t) * heads) + h) * head_dim);

  for (std::uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
    sh_q[i] = q_ptr[i];
    sh_acc[i] = 0.0F;
  }
  __syncthreads();

  const std::int32_t max_pos_i =
      positions != nullptr ? positions[t] : static_cast<std::int32_t>(first_cell + t);
  const std::uint32_t max_pos = max_pos_i < 0 ? 0U : static_cast<std::uint32_t>(max_pos_i);
  const std::uint32_t dense_count = (max_pos + 1U) < num_cells ? (max_pos + 1U) : num_cells;
  const std::uint32_t count = (selected_indices != nullptr) ? top_k : dense_count;
  const std::int32_t* sel_row = (selected_indices != nullptr)
                                    ? (selected_indices + (static_cast<std::uint64_t>(t) * top_k))
                                    : nullptr;

  float m = -INFINITY;
  float denom = 0.0F;
  for (std::uint32_t idx = 0; idx < count; ++idx) {
    const std::int32_t cell = (sel_row != nullptr) ? sel_row[idx] : static_cast<std::int32_t>(idx);
    if (cell < 0 || static_cast<std::uint32_t>(cell) >= num_cells ||
        static_cast<std::uint32_t>(cell) > max_pos || max_pos_i < 0) {
      continue;
    }
    const std::uint8_t* ptr = kv_cache + (static_cast<std::uint64_t>(cell) * cell_bytes);
    const float* scales = reinterpret_cast<const float*>(ptr + (2ULL * head_dim));

    float partial = 0.0F;
    for (std::uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
      const float sk = scales[i / kDsaKvScaleBlock];
      partial += sh_q[i] * (E4m3fnToFloat(ptr[i]) * sk);
    }
    const float logit = BlockSumF(partial, sh_red) * scale;
    const float new_m = fmaxf(m, logit);
    const float alpha = (m == -INFINITY) ? 0.0F : expf(m - new_m);
    const float p = expf(logit - new_m);
    denom = (denom * alpha) + p;
    m = new_m;

    for (std::uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
      const float sv = scales[n_blocks + (i / kDsaKvScaleBlock)];
      const float vv = E4m3fnToFloat(ptr[head_dim + i]) * sv;
      sh_acc[i] = (sh_acc[i] * alpha) + (p * vv);
    }
    __syncthreads();
  }

  const float inv_d = denom > 0.0F ? (1.0F / denom) : 0.0F;
  for (std::uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
    out_ptr[i] = sh_acc[i] * inv_d;
  }
}

}  // namespace

cudaError_t LaunchAffineLayerNorm(const float* x, const float* gamma, const float* beta, float* out,
                                  std::uint32_t width, std::uint32_t rows, float eps,
                                  cudaStream_t stream) {
  if (rows == 0 || width == 0) return cudaSuccess;
  if (x == nullptr || out == nullptr) return cudaErrorInvalidValue;
  AffineLayerNormKernel<<<rows, kDsaThreads, 0, stream>>>(x, gamma, beta, out, width, eps);
  return cudaGetLastError();
}

cudaError_t LaunchUe8m0QuantE4m3(const float* x, std::uint8_t* out_codes, float* out_scales,
                                 std::uint32_t block_size, std::uint32_t num_blocks,
                                 cudaStream_t stream) {
  if (num_blocks == 0 || block_size == 0) return cudaSuccess;
  if (x == nullptr || out_codes == nullptr || out_scales == nullptr) return cudaErrorInvalidValue;
  Ue8m0QuantE4m3Kernel<<<num_blocks, kDsaThreads, 0, stream>>>(x, out_codes, out_scales,
                                                               block_size);
  return cudaGetLastError();
}

cudaError_t LaunchDsaKvStoreFp8Ds(const float* k, const float* v, std::uint8_t* kv_cache,
                                  std::uint32_t head_dim, std::uint32_t first_cell,
                                  std::uint32_t rows, cudaStream_t stream,
                                  const std::int64_t* cells, std::uint64_t num_cells) {
  if (rows == 0) return cudaSuccess;
  if (k == nullptr || v == nullptr || kv_cache == nullptr || head_dim == 0 ||
      (head_dim % kDsaKvScaleBlock) != 0) {
    return cudaErrorInvalidValue;
  }
  DsaKvStoreFp8DsKernel<<<rows, 128, 0, stream>>>(k, v, kv_cache, head_dim, first_cell, cells,
                                                  num_cells);
  return cudaGetLastError();
}

cudaError_t LaunchDsaIndexerStoreFp8(const float* idx_k, std::uint8_t* idx_cache,
                                     std::uint32_t idim, std::uint32_t first_cell,
                                     std::uint32_t rows, cudaStream_t stream,
                                     const std::int64_t* cells, std::uint64_t num_cells) {
  if (rows == 0) return cudaSuccess;
  if (idx_k == nullptr || idx_cache == nullptr || idim == 0 || (idim % kDsaKvScaleBlock) != 0) {
    return cudaErrorInvalidValue;
  }
  DsaIndexerStoreFp8Kernel<<<rows, 128, 0, stream>>>(idx_k, idx_cache, idim, first_cell, cells,
                                                     num_cells);
  return cudaGetLastError();
}

cudaError_t LaunchDsaIndexerScore(const std::uint8_t* q_codes, const float* q_scales,
                                  const std::uint8_t* idx_cache, const float* weights,
                                  float* scores, std::uint32_t idim, std::uint32_t ih,
                                  std::uint32_t num_cells, std::uint32_t first_cell,
                                  std::uint32_t rows, cudaStream_t stream,
                                  const std::int32_t* positions) {
  if (rows == 0 || num_cells == 0) return cudaSuccess;
  if (q_codes == nullptr || q_scales == nullptr || idx_cache == nullptr || weights == nullptr ||
      scores == nullptr || idim == 0 || ih == 0) {
    return cudaErrorInvalidValue;
  }
  const std::uint32_t gx = (num_cells + kDsaThreads - 1U) / kDsaThreads;
  const bool can_tile4 = (idim % 4U) == 0U && idim <= 128U && ih <= 16U &&
                         (reinterpret_cast<std::uintptr_t>(idx_cache) % 4U) == 0U &&
                         (reinterpret_cast<std::uintptr_t>(q_codes) % 4U) == 0U;
  if (can_tile4) {
    for (std::uint32_t row0 = 0; row0 < rows; row0 += kDsaMaxGridY) {
      const std::uint32_t chunk = (rows - row0) < kDsaMaxGridY ? (rows - row0) : kDsaMaxGridY;
      const dim3 grid(gx, (chunk + 3U) / 4U);
      DsaIndexerScoreTiled4Kernel<<<grid, kDsaThreads, 0, stream>>>(
          q_codes + (static_cast<std::uint64_t>(row0) * ih * idim),
          q_scales + (static_cast<std::uint64_t>(row0) * ih), idx_cache,
          weights + (static_cast<std::uint64_t>(row0) * ih),
          scores + (static_cast<std::uint64_t>(row0) * num_cells), idim, ih, num_cells,
          first_cell + row0, chunk, positions != nullptr ? (positions + row0) : nullptr);
      const cudaError_t err = cudaGetLastError();
      if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
  }
  for (std::uint32_t row0 = 0; row0 < rows; row0 += kDsaMaxGridY) {
    const std::uint32_t chunk = (rows - row0) < kDsaMaxGridY ? (rows - row0) : kDsaMaxGridY;
    const dim3 grid(gx, chunk);
    DsaIndexerScoreKernel<<<grid, kDsaThreads, 0, stream>>>(
        q_codes + (static_cast<std::uint64_t>(row0) * ih * idim),
        q_scales + (static_cast<std::uint64_t>(row0) * ih), idx_cache,
        weights + (static_cast<std::uint64_t>(row0) * ih),
        scores + (static_cast<std::uint64_t>(row0) * num_cells), idim, ih, num_cells,
        first_cell + row0, positions != nullptr ? (positions + row0) : nullptr);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }
  return cudaSuccess;
}

cudaError_t LaunchDsaTopKSelect(const float* scores, std::int32_t* out_indices,
                                std::uint32_t num_cells, std::uint32_t top_k, std::uint32_t rows,
                                cudaStream_t stream) {
  if (rows == 0 || top_k == 0) return cudaSuccess;
  if (scores == nullptr || out_indices == nullptr) return cudaErrorInvalidValue;
  DsaTopKSelectKernel<<<rows, kDsaThreads, 0, stream>>>(scores, out_indices, num_cells, top_k);
  return cudaGetLastError();
}

cudaError_t LaunchDsaSparseMqaFp8Ds(const float* q, const std::uint8_t* kv_cache,
                                    const std::int32_t* selected_indices, float* out,
                                    std::uint32_t heads, std::uint32_t head_dim,
                                    std::uint32_t num_cells, std::uint32_t top_k,
                                    std::uint32_t first_cell, std::uint32_t rows,
                                    cudaStream_t stream, const std::int32_t* positions) {
  if (rows == 0 || heads == 0 || head_dim == 0) return cudaSuccess;
  if (q == nullptr || kv_cache == nullptr || out == nullptr || num_cells == 0 || head_dim > 512 ||
      (head_dim % kDsaKvScaleBlock) != 0) {
    return cudaErrorInvalidValue;
  }
  if (selected_indices == nullptr && positions == nullptr && (first_cell + rows) > num_cells) {
    return cudaErrorInvalidValue;
  }
  const bool aligned8 = (reinterpret_cast<std::uintptr_t>(kv_cache) % 8U) == 0U;
  for (std::uint32_t row0 = 0; row0 < rows; row0 += kDsaMaxGridY) {
    const std::uint32_t chunk = (rows - row0) < kDsaMaxGridY ? (rows - row0) : kDsaMaxGridY;
    const dim3 grid(heads, chunk);
    if (aligned8 && head_dim == 256U) {
      DsaSparseMqaFp8DsWarp256Kernel<<<grid, kDsaThreads, 0, stream>>>(
          q + (static_cast<std::uint64_t>(row0) * heads * head_dim), kv_cache,
          selected_indices != nullptr
              ? (selected_indices + (static_cast<std::uint64_t>(row0) * top_k))
              : nullptr,
          out + (static_cast<std::uint64_t>(row0) * heads * head_dim), heads, num_cells, top_k,
          first_cell + row0, positions != nullptr ? (positions + row0) : nullptr);
    } else {
      DsaSparseMqaFp8DsKernel<<<grid, kDsaThreads, 0, stream>>>(
          q + (static_cast<std::uint64_t>(row0) * heads * head_dim), kv_cache,
          selected_indices != nullptr
              ? (selected_indices + (static_cast<std::uint64_t>(row0) * top_k))
              : nullptr,
          out + (static_cast<std::uint64_t>(row0) * heads * head_dim), heads, head_dim, num_cells,
          top_k, first_cell + row0, positions != nullptr ? (positions + row0) : nullptr);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }
  return cudaSuccess;
}

std::expected<std::uint64_t, KernelFailure> PlanDsaIndexerSelectFp8(const LaunchContext& /*launch*/,
                                                                    const ggml_tensor* node) {
  if (auto checked = CheckDsaIndexerSelectFp8(node); !checked) {
    return std::unexpected(checked.error());
  }
  auto ws = DsaIndexerWorkspaceOf(node);
  if (!ws) return std::unexpected(ws.error());
  return ws->total_bytes;
}

std::expected<void, KernelFailure> RunDsaKvStoreFp8Ds(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckDsaKvStoreFp8Ds(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& ctx) {
    const ggml_tensor* cache = node->src[0];
    const ggml_tensor* k = node->src[1];
    const ggml_tensor* v = node->src[2];
    const ggml_tensor* cells = node->src[3];
    const auto hd = static_cast<std::uint32_t>(LlmpOpInt(node, 0));
    const auto rows = static_cast<std::uint32_t>(k->ne[1]);
    const auto num_cells = static_cast<std::uint64_t>(cache->ne[1]);
    const cudaError_t err = LaunchDsaKvStoreFp8Ds(
        static_cast<const float*>(k->data), static_cast<const float*>(v->data),
        static_cast<std::uint8_t*>(cache->data), hd, 0, rows, ctx.stream(),
        static_cast<const std::int64_t*>(cells->data), num_cells);
    if (err != cudaSuccess) RecordDsaError("LaunchDsaKvStoreFp8Ds", __func__, __LINE__, err);
  });
}

std::expected<void, KernelFailure> RunDsaIndexerStoreFp8(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckDsaIndexerStoreFp8(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& ctx) {
    const ggml_tensor* cache = node->src[0];
    const ggml_tensor* idx_k = node->src[1];
    const ggml_tensor* cells = node->src[2];
    const auto idim = static_cast<std::uint32_t>(LlmpOpInt(node, 0));
    const auto rows = static_cast<std::uint32_t>(idx_k->ne[1]);
    const auto num_cells = static_cast<std::uint64_t>(cache->ne[1]);
    const cudaError_t err = LaunchDsaIndexerStoreFp8(
        static_cast<const float*>(idx_k->data), static_cast<std::uint8_t*>(cache->data), idim, 0,
        rows, ctx.stream(), static_cast<const std::int64_t*>(cells->data), num_cells);
    if (err != cudaSuccess) RecordDsaError("LaunchDsaIndexerStoreFp8", __func__, __LINE__, err);
  });
}

std::expected<void, KernelFailure> RunDsaIndexerSelectFp8(LaunchContext& launch,
                                                          ggml_tensor* node) {
  if (auto checked = CheckDsaIndexerSelectFp8(node); !checked) return checked;
  auto ws_res = DsaIndexerWorkspaceOf(node);
  if (!ws_res) return std::unexpected(ws_res.error());
  const DsaIndexerWorkspace ws = *ws_res;
  return launch.Run(base::Bytes(ws.total_bytes), [node, ws](ggml_backend_cuda_context& ctx) {
    ggml_cuda_pool_alloc<std::uint8_t> tmp(ctx.pool());
    std::uint8_t* base_ptr = tmp.alloc(ws.total_bytes);
    if (base_ptr == nullptr) {
      RecordDsaError("tmp.alloc", __func__, __LINE__, cudaErrorMemoryAllocation);
      return;
    }
    std::uint8_t* q_codes = base_ptr;
    auto* q_scales = reinterpret_cast<float*>(base_ptr + ws.codes_bytes);
    auto* scores = reinterpret_cast<float*>(base_ptr + ws.codes_bytes + ws.scales_bytes);
    const ggml_tensor* q_in = node->src[0];
    const ggml_tensor* w_in = node->src[1];
    const ggml_tensor* c_in = node->src[2];
    const ggml_tensor* p_in = node->src[3];
    const auto d = static_cast<std::uint32_t>(LlmpOpInt(node, 0));
    const auto h = static_cast<std::uint32_t>(LlmpOpInt(node, 1));
    const auto k = static_cast<std::uint32_t>(LlmpOpInt(node, 2));
    const auto read_cells = static_cast<std::uint32_t>(LlmpOpInt(node, 3));
    const auto r = static_cast<std::uint32_t>(q_in->ne[2]);
    if (const cudaError_t err = LaunchUe8m0QuantE4m3(static_cast<const float*>(q_in->data), q_codes,
                                                     q_scales, d, h * r, ctx.stream());
        err != cudaSuccess) {
      RecordDsaError("LaunchUe8m0QuantE4m3", __func__, __LINE__, err);
      return;
    }
    for (std::uint32_t row0 = 0; row0 < r; row0 += ws.tile_rows) {
      const std::uint32_t chunk = (r - row0) < ws.tile_rows ? (r - row0) : ws.tile_rows;
      if (const cudaError_t err = LaunchDsaIndexerScore(
              q_codes + (static_cast<std::uint64_t>(row0) * h * d),
              q_scales + (static_cast<std::uint64_t>(row0) * h),
              static_cast<const std::uint8_t*>(c_in->data),
              static_cast<const float*>(w_in->data) + (static_cast<std::uint64_t>(row0) * h),
              scores, d, h, read_cells, 0, chunk, ctx.stream(),
              static_cast<const std::int32_t*>(p_in->data) + row0);
          err != cudaSuccess) {
        RecordDsaError("LaunchDsaIndexerScore", __func__, __LINE__, err);
        return;
      }
      if (const cudaError_t err = LaunchDsaTopKSelect(
              scores,
              static_cast<std::int32_t*>(node->data) + (static_cast<std::uint64_t>(row0) * k),
              read_cells, k, chunk, ctx.stream());
          err != cudaSuccess) {
        RecordDsaError("LaunchDsaTopKSelect", __func__, __LINE__, err);
        return;
      }
    }
  });
}

std::expected<void, KernelFailure> RunDsaSparseMqaFp8Ds(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckDsaSparseMqaFp8Ds(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& ctx) {
    const ggml_tensor* q = node->src[0];
    const ggml_tensor* cache = node->src[1];
    const ggml_tensor* pos = node->src[2];
    const ggml_tensor* sel = node->src[3];
    const auto heads = static_cast<std::uint32_t>(LlmpOpInt(node, 0));
    const auto hd = static_cast<std::uint32_t>(LlmpOpInt(node, 1));
    const auto top_k = static_cast<std::uint32_t>(LlmpOpInt(node, 2));
    const auto read_cells = static_cast<std::uint32_t>(LlmpOpInt(node, 3));
    const auto rows = static_cast<std::uint32_t>(q->ne[2]);
    const cudaError_t err = LaunchDsaSparseMqaFp8Ds(
        static_cast<const float*>(q->data), static_cast<const std::uint8_t*>(cache->data),
        sel != nullptr ? static_cast<const std::int32_t*>(sel->data) : nullptr,
        static_cast<float*>(node->data), heads, hd, read_cells, top_k, 0, rows, ctx.stream(),
        static_cast<const std::int32_t*>(pos->data));
    if (err != cudaSuccess) RecordDsaError("LaunchDsaSparseMqaFp8Ds", __func__, __LINE__, err);
  });
}

}  // namespace llmp::kernels::ggml
