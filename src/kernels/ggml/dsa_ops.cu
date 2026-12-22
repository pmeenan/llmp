// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#include "kernels/ggml/dsa_ops.h"

namespace llmp::kernels::ggml {
namespace {

constexpr int kDsaThreads = 256;
constexpr std::uint32_t kDsaKvScaleBlock = 128;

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
                                      std::uint32_t first_cell) {
  __shared__ float smem[4];  // 128 threads / 32
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t cell = first_cell + t;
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
                                         std::uint32_t first_cell) {
  __shared__ float smem[4];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t cell = first_cell + t;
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

__global__ void DsaIndexerScoreKernel(const std::uint8_t* __restrict__ q_codes,
                                      const float* __restrict__ q_scales,
                                      const std::uint8_t* __restrict__ idx_cache,
                                      const float* __restrict__ weights, float* __restrict__ scores,
                                      std::uint32_t idim, std::uint32_t ih, std::uint32_t num_cells,
                                      std::uint32_t first_cell) {
  const std::uint32_t c = (blockIdx.x * blockDim.x) + threadIdx.x;
  const std::uint32_t t = blockIdx.y;
  if (c >= num_cells) return;
  const std::uint64_t out_idx = (static_cast<std::uint64_t>(t) * num_cells) + c;
  if (c > first_cell + t) {
    scores[out_idx] = -INFINITY;
    return;
  }
  const std::uint64_t cell_bytes = static_cast<std::uint64_t>(idim) + 4ULL;
  const std::uint8_t* k_ptr = idx_cache + (static_cast<std::uint64_t>(c) * cell_bytes);
  const float sk = *reinterpret_cast<const float*>(k_ptr + idim);
  const float inv_sqrt = rsqrtf(static_cast<float>(idim * ih));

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

  // Count visible (non--inf) candidates; if <= top_k, emit all visible cells in ascending order.
  __shared__ std::uint32_t sh_visible;
  if (threadIdx.x == 0) sh_visible = 0U;
  __syncthreads();
  std::uint32_t local_vis = 0U;
  for (std::uint32_t c = threadIdx.x; c < num_cells; c += blockDim.x) {
    if (!(isinf(row[c]) && row[c] < 0.0F)) ++local_vis;
  }
  atomicAdd(&sh_visible, local_vis);
  __syncthreads();
  if (sh_visible <= top_k) {
    if (threadIdx.x == 0) {
      sh_count = 0U;
      for (std::uint32_t c = 0; c < num_cells; ++c) {
        if (!(isinf(row[c]) && row[c] < 0.0F)) dst[sh_count++] = static_cast<std::int32_t>(c);
      }
      while (sh_count < top_k) dst[sh_count++] = -1;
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
  // Single-thread ordered scan guarantees strictly ascending output order.
  if (threadIdx.x == 0) {
    sh_count = 0U;
    sh_eq_keep = rem;
    for (std::uint32_t c = 0; c < num_cells; ++c) {
      if (isinf(row[c]) && row[c] < 0.0F) continue;
      const std::uint32_t key = OrderedBits(row[c]);
      if (key > prefix) {
        dst[sh_count++] = static_cast<std::int32_t>(c);
      } else if (key == prefix && sh_eq_keep > 0U) {
        dst[sh_count++] = static_cast<std::int32_t>(c);
        --sh_eq_keep;
      }
    }
    while (sh_count < top_k) dst[sh_count++] = -1;
  }
}

// One block per `(head, query_row)`: causal MQA over packed `fp8_ds` KV cache.
__global__ void DsaSparseMqaFp8DsKernel(const float* __restrict__ q,
                                        const std::uint8_t* __restrict__ kv_cache,
                                        const std::int32_t* __restrict__ selected_indices,
                                        float* __restrict__ out, std::uint32_t heads,
                                        std::uint32_t head_dim, std::uint32_t num_cells,
                                        std::uint32_t top_k, std::uint32_t first_cell) {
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

  const std::uint32_t count = (selected_indices != nullptr) ? top_k : (first_cell + t + 1U);
  const std::int32_t* sel_row = (selected_indices != nullptr)
                                    ? (selected_indices + (static_cast<std::uint64_t>(t) * top_k))
                                    : nullptr;

  float m = -INFINITY;
  float denom = 0.0F;
  for (std::uint32_t idx = 0; idx < count; ++idx) {
    const std::int32_t cell = (sel_row != nullptr) ? sel_row[idx] : static_cast<std::int32_t>(idx);
    if (cell < 0 || static_cast<std::uint32_t>(cell) >= num_cells ||
        static_cast<std::uint32_t>(cell) > first_cell + t) {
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
                                  std::uint32_t rows, cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  if (k == nullptr || v == nullptr || kv_cache == nullptr || head_dim == 0 ||
      (head_dim % kDsaKvScaleBlock) != 0) {
    return cudaErrorInvalidValue;
  }
  DsaKvStoreFp8DsKernel<<<rows, 128, 0, stream>>>(k, v, kv_cache, head_dim, first_cell);
  return cudaGetLastError();
}

cudaError_t LaunchDsaIndexerStoreFp8(const float* idx_k, std::uint8_t* idx_cache,
                                     std::uint32_t idim, std::uint32_t first_cell,
                                     std::uint32_t rows, cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  if (idx_k == nullptr || idx_cache == nullptr || idim == 0 || (idim % kDsaKvScaleBlock) != 0) {
    return cudaErrorInvalidValue;
  }
  DsaIndexerStoreFp8Kernel<<<rows, 128, 0, stream>>>(idx_k, idx_cache, idim, first_cell);
  return cudaGetLastError();
}

cudaError_t LaunchDsaIndexerScore(const std::uint8_t* q_codes, const float* q_scales,
                                  const std::uint8_t* idx_cache, const float* weights,
                                  float* scores, std::uint32_t idim, std::uint32_t ih,
                                  std::uint32_t num_cells, std::uint32_t first_cell,
                                  std::uint32_t rows, cudaStream_t stream) {
  if (rows == 0 || num_cells == 0) return cudaSuccess;
  if (q_codes == nullptr || q_scales == nullptr || idx_cache == nullptr || weights == nullptr ||
      scores == nullptr || idim == 0 || ih == 0) {
    return cudaErrorInvalidValue;
  }
  const dim3 grid((num_cells + kDsaThreads - 1U) / kDsaThreads, rows);
  DsaIndexerScoreKernel<<<grid, kDsaThreads, 0, stream>>>(q_codes, q_scales, idx_cache, weights,
                                                          scores, idim, ih, num_cells, first_cell);
  return cudaGetLastError();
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
                                    cudaStream_t stream) {
  if (rows == 0 || heads == 0 || head_dim == 0) return cudaSuccess;
  if (q == nullptr || kv_cache == nullptr || out == nullptr || num_cells == 0 || head_dim > 512 ||
      (head_dim % kDsaKvScaleBlock) != 0) {
    return cudaErrorInvalidValue;
  }
  if (selected_indices == nullptr && (first_cell + rows) > num_cells) {
    return cudaErrorInvalidValue;
  }
  const dim3 grid(heads, rows);
  DsaSparseMqaFp8DsKernel<<<grid, kDsaThreads, 0, stream>>>(
      q, kv_cache, selected_indices, out, heads, head_dim, num_cells, top_k, first_cell);
  return cudaGetLastError();
}

}  // namespace llmp::kernels::ggml
