// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/gdp_householder.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"

namespace llmp::kernels::ggml {
namespace {

constexpr int kGdpThreads = 256;

__device__ __forceinline__ float SiluF(float x) { return x / (1.0F + expf(-x)); }
__device__ __forceinline__ float SigmoidF(float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ __forceinline__ float WarpSumF(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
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
  return smem[0];
}

// One thread per channel computes causal depthwise conv + SiLU over `rows`
// tokens and writes strictly FP32 `conv_out [ch, rows]`.
// `conv_hist` layout: `[hist, ch]` (time fastest, matching gdn.cc).
// `conv_w` layout:    `[K, ch]` (tap j of channel c at `c * K + j`).
__global__ void GdpConvSiluKernel(const float* conv_hist, const float* __restrict__ qkv,
                                  const float* __restrict__ conv_w, float* __restrict__ conv_out,
                                  float* out_hist, std::uint32_t channels, std::uint32_t kernel,
                                  std::uint32_t rows, bool read_only) {
  const std::uint32_t c = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (c >= channels) return;
  const std::uint32_t hist = kernel - 1U;
  const float* hist_c = conv_hist + (static_cast<std::uint64_t>(c) * hist);
  const float* w_c = conv_w + (static_cast<std::uint64_t>(c) * kernel);

  for (std::uint32_t t = 0; t < rows; ++t) {
    float acc = 0.0F;
    for (std::uint32_t j = 0; j < kernel; ++j) {
      const std::uint32_t pos = t + j;
      const float x =
          (pos < hist) ? hist_c[pos] : qkv[(static_cast<std::uint64_t>(pos - hist) * channels) + c];
      acc += x * w_c[j];
    }
    conv_out[(static_cast<std::uint64_t>(t) * channels) + c] = SiluF(acc);
  }

  if (!read_only && out_hist != nullptr) {
    // Save into registers first so `out_hist == conv_hist` is safe in-place.
    float next_hist[64];
    for (std::uint32_t j = 0; j < hist; ++j) {
      const std::uint32_t pos = rows + j;
      next_hist[j] =
          (pos < hist) ? hist_c[pos] : qkv[(static_cast<std::uint64_t>(pos - hist) * channels) + c];
    }
    float* dst_c = out_hist + (static_cast<std::uint64_t>(c) * hist);
    for (std::uint32_t j = 0; j < hist; ++j) {
      dst_c[j] = next_hist[j];
    }
  }
}

// One block per `(token, head_vec)` where head_vec covers all `hk` q heads
// followed by all `hk * hh` k heads (`(1 + hh) * hk` total vectors of `dk`).
__global__ void GdpL2NormQkKernel(float* __restrict__ conv_out, std::uint32_t channels,
                                  std::uint32_t qk_vecs, std::uint32_t dk, float eps) {
  __shared__ float smem[kGdpThreads / 32];
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t vec = blockIdx.x;
  float* ptr = conv_out + (static_cast<std::uint64_t>(t) * channels) +
               (static_cast<std::uint64_t>(vec) * dk);
  float ss = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < dk; i += blockDim.x) {
    const float v = ptr[i];
    ss += v * v;
  }
  const float inv = rsqrtf(BlockSumF(ss, smem) + eps);
  for (std::uint32_t i = threadIdx.x; i < dk; i += blockDim.x) {
    ptr[i] *= inv;
  }
  (void)qk_vecs;
}

__global__ void GdpCommitConvHistKernel(float* __restrict__ conv_hist,
                                        const float* __restrict__ saved_qkv, std::uint32_t channels,
                                        std::uint32_t hist, std::uint32_t keep) {
  const std::uint32_t c = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (c >= channels) return;
  float* hist_c = conv_hist + (static_cast<std::uint64_t>(c) * hist);
  float next_hist[64];
  for (std::uint32_t j = 0; j < hist; ++j) {
    const std::uint32_t pos = keep + j;
    next_hist[j] = (pos < hist)
                       ? hist_c[pos]
                       : saved_qkv[(static_cast<std::uint64_t>(pos - hist) * channels) + c];
  }
  for (std::uint32_t j = 0; j < hist; ++j) {
    hist_c[j] = next_hist[j];
  }
}

// Register-resident warp-parallel FP32 GDP recurrence:
// `kLanesPerCol` consecutive lanes cooperate on one value column `c`, holding
// `dk / kLanesPerCol` FP32 state elements strictly in registers across the
// entire `keep_rows` token loop. Zero shared memory, zero `__syncthreads()`,
// and identical warp-shuffle reduction order for M=1 decode, Verify(K), and
// Commit(k) so ReplaySSM remains bit-exact.
template <std::uint32_t kDk, std::uint32_t kLanesPerCol, std::uint32_t kColsPerBlock,
          bool kAligned16>
__global__ void GdpRecurrenceF32RegKernel(const float* __restrict__ conv_in,
                                          const float* __restrict__ gate,
                                          const float* __restrict__ beta, const float* state,
                                          float* __restrict__ attn_out, float* out_state,
                                          std::uint32_t hk, std::uint32_t hv, std::uint32_t dv,
                                          std::uint32_t hh, std::uint32_t channels,
                                          std::uint32_t keep_rows, bool grouped, bool read_only) {
  static_assert((kDk % kLanesPerCol) == 0);
  constexpr std::uint32_t kElems = kDk / kLanesPerCol;
  static_assert((kElems % 4U) == 0);
  constexpr std::uint32_t kVecs = kElems / 4U;

  const std::uint32_t h = blockIdx.x;
  const std::uint32_t col_base = blockIdx.y * kColsPerBlock;
  if (h >= hv) return;
  const std::uint32_t sub_k = threadIdx.x & (kLanesPerCol - 1U);
  const std::uint32_t col_local = threadIdx.x / kLanesPerCol;
  const std::uint32_t c = col_base + col_local;
  if (c >= dv) return;
  const std::uint32_t group_in_warp = (threadIdx.x & 31U) / kLanesPerCol;
  const unsigned shfl_mask = ((1U << kLanesPerCol) - 1U) << (group_in_warp * kLanesPerCol);

  const std::uint32_t kh = grouped ? (h / (hv / hk)) : (h % hk);
  const std::uint64_t s_stride = static_cast<std::uint64_t>(kDk) * dv;
  const float* src_s = state + (static_cast<std::uint64_t>(h) * s_stride) +
                       (static_cast<std::uint64_t>(c) * kDk) + (sub_k * kElems);
  float* dst_s = (!read_only && out_state != nullptr)
                     ? (out_state + (static_cast<std::uint64_t>(h) * s_stride) +
                        (static_cast<std::uint64_t>(c) * kDk) + (sub_k * kElems))
                     : nullptr;

  float s[kElems];
  if constexpr (kAligned16) {
    const float4* src_v = reinterpret_cast<const float4*>(src_s);
#pragma unroll
    for (std::uint32_t v = 0; v < kVecs; ++v) {
      const float4 fv = src_v[v];
      s[(v * 4U) + 0U] = fv.x;
      s[(v * 4U) + 1U] = fv.y;
      s[(v * 4U) + 2U] = fv.z;
      s[(v * 4U) + 3U] = fv.w;
    }
  } else {
#pragma unroll
    for (std::uint32_t j = 0; j < kElems; ++j) {
      s[j] = src_s[j];
    }
  }

  const std::uint64_t qk_off = static_cast<std::uint64_t>(hk) * kDk;
  const std::uint64_t v_off = qk_off + (static_cast<std::uint64_t>(hk) * hh * kDk);
  const float out_scale = rsqrtf(static_cast<float>(kDk));

  for (std::uint32_t t = 0; t < keep_rows; ++t) {
    const float* tok = conv_in + (static_cast<std::uint64_t>(t) * channels);
    const float decay = expf(__ldg(&gate[(static_cast<std::uint64_t>(t) * hv) + h]));

#pragma unroll
    for (std::uint32_t j = 0; j < kElems; ++j) {
      s[j] *= decay;
    }

    for (std::uint32_t u = 0; u < hh; ++u) {
      const float* k_ptr =
          tok + qk_off + (static_cast<std::uint64_t>((kh * hh) + u) * kDk) + (sub_k * kElems);
      const float v_c = __ldg(&tok[v_off + (static_cast<std::uint64_t>((h * hh) + u) * dv) + c]);
      const float b_u = __ldg(&beta[(static_cast<std::uint64_t>(t) * hv * hh) +
                                    (static_cast<std::uint64_t>(h) * hh) + u]);
      float k_reg[kElems];
      float kv = 0.0F;
#pragma unroll
      for (std::uint32_t j = 0; j < kElems; ++j) {
        const float kj = __ldg(&k_ptr[j]);
        k_reg[j] = kj;
        kv += s[j] * kj;
      }
#pragma unroll
      for (std::uint32_t off = kLanesPerCol >> 1U; off > 0U; off >>= 1U) {
        kv += __shfl_xor_sync(shfl_mask, kv, static_cast<int>(off));
      }
      const float delta = b_u * (v_c - kv);
#pragma unroll
      for (std::uint32_t j = 0; j < kElems; ++j) {
        s[j] += k_reg[j] * delta;
      }
    }

    if (attn_out != nullptr) {
      const float* q_ptr = tok + (static_cast<std::uint64_t>(kh) * kDk) + (sub_k * kElems);
      float a = 0.0F;
#pragma unroll
      for (std::uint32_t j = 0; j < kElems; ++j) {
        a += s[j] * __ldg(&q_ptr[j]);
      }
#pragma unroll
      for (std::uint32_t off = kLanesPerCol >> 1U; off > 0U; off >>= 1U) {
        a += __shfl_xor_sync(shfl_mask, a, static_cast<int>(off));
      }
      if (sub_k == 0U) {
        attn_out[(static_cast<std::uint64_t>(t) * hv * dv) + (static_cast<std::uint64_t>(h) * dv) +
                 c] = a * out_scale;
      }
    }
  }

  if (dst_s != nullptr) {
    if constexpr (kAligned16) {
      float4* dst_v = reinterpret_cast<float4*>(dst_s);
#pragma unroll
      for (std::uint32_t v = 0; v < kVecs; ++v) {
        dst_v[v] =
            make_float4(s[(v * 4U) + 0U], s[(v * 4U) + 1U], s[(v * 4U) + 2U], s[(v * 4U) + 3U]);
      }
    } else {
#pragma unroll
      for (std::uint32_t j = 0; j < kElems; ++j) {
        dst_s[j] = s[j];
      }
    }
  }
}

// One block per value head `h`, one warp (or group of threads) cooperatively
// updates `S[dk, dv]` in strictly FP32 using the EXACT same sequential
// per-token recurrence loop for M=1 decode, Verify(K), and Commit(k).
// State layout matches gdn.cc: `S[i + dk * c]` for key `i`, value `c`.
__global__ void GdpRecurrenceF32Kernel(const float* __restrict__ conv_in,
                                       const float* __restrict__ gate,
                                       const float* __restrict__ beta, const float* state,
                                       float* __restrict__ attn_out, float* out_state,
                                       std::uint32_t hk, std::uint32_t hv, std::uint32_t dk,
                                       std::uint32_t dv, std::uint32_t hh, std::uint32_t channels,
                                       std::uint32_t keep_rows, bool grouped, bool read_only) {
  const std::uint32_t h = blockIdx.x;
  if (h >= hv) return;
  const std::uint32_t kh = grouped ? (h / (hv / hk)) : (h % hk);
  const std::uint64_t s_stride = static_cast<std::uint64_t>(dk) * dv;
  const float* src_s = state + (static_cast<std::uint64_t>(h) * s_stride);
  float* dst_s = (!read_only && out_state != nullptr)
                     ? (out_state + (static_cast<std::uint64_t>(h) * s_stride))
                     : nullptr;
  // Stage `S` transposed in shared memory as `sh_s[i * dv + c]` so threads
  // covering adjacent value columns `c` hit distinct banks (zero 32-way bank
  // conflicts vs `sh_s[c * dk + i]` when `dk` is a multiple of 32), while
  // keeping the exact same sequential `i = 0..dk-1` FP32 summation order.
  extern __shared__ float sh_mem[];
  float* sh_s = sh_mem;
  const std::uint64_t qk_off = static_cast<std::uint64_t>(hk) * dk;
  const std::uint64_t v_off = qk_off + (static_cast<std::uint64_t>(hk) * hh * dk);
  const float out_scale = rsqrtf(static_cast<float>(dk));

  for (std::uint64_t idx = threadIdx.x; idx < s_stride; idx += blockDim.x) {
    const std::uint32_t i = static_cast<std::uint32_t>(idx % dk);
    const std::uint32_t c = static_cast<std::uint32_t>(idx / dk);
    sh_s[(static_cast<std::uint64_t>(i) * dv) + c] = src_s[idx];
  }
  __syncthreads();

  for (std::uint32_t t = 0; t < keep_rows; ++t) {
    const float* tok = conv_in + (static_cast<std::uint64_t>(t) * channels);
    const float* q = tok + (static_cast<std::uint64_t>(kh) * dk);
    const float decay = expf(__ldg(&gate[(static_cast<std::uint64_t>(t) * hv) + h]));

    // 1. Decay ONCE per token.
    for (std::uint64_t idx = threadIdx.x; idx < s_stride; idx += blockDim.x) {
      sh_s[idx] *= decay;
    }
    __syncthreads();

    // 2. Apply `hh` sequential rank-1 delta updates for this token.
    for (std::uint32_t u = 0; u < hh; ++u) {
      const float* k = tok + qk_off + (static_cast<std::uint64_t>((kh * hh) + u) * dk);
      const float* v = tok + v_off + (static_cast<std::uint64_t>((h * hh) + u) * dv);
      const float b_u = __ldg(&beta[(static_cast<std::uint64_t>(t) * hv * hh) +
                                    (static_cast<std::uint64_t>(h) * hh) + u]);
      // Each thread handles value columns `c = threadIdx.x, threadIdx.x + blockDim.x, ...`
      // with sequential key dot `i = 0..dk-1` matching Reference() bit-for-bit!
      for (std::uint32_t c = threadIdx.x; c < dv; c += blockDim.x) {
        float kv = 0.0F;
        for (std::uint32_t i = 0; i < dk; ++i) {
          kv += sh_s[(static_cast<std::uint64_t>(i) * dv) + c] * __ldg(&k[i]);
        }
        const float delta = b_u * (__ldg(&v[c]) - kv);
        for (std::uint32_t i = 0; i < dk; ++i) {
          sh_s[(static_cast<std::uint64_t>(i) * dv) + c] += __ldg(&k[i]) * delta;
        }
      }
      __syncthreads();
    }

    // 3. Readout `o = (S^T q) / sqrt(dk)`.
    if (attn_out != nullptr) {
      float* o = attn_out + (static_cast<std::uint64_t>(t) * hv * dv) +
                 (static_cast<std::uint64_t>(h) * dv);
      for (std::uint32_t c = threadIdx.x; c < dv; c += blockDim.x) {
        float a = 0.0F;
        for (std::uint32_t i = 0; i < dk; ++i) {
          a += sh_s[(static_cast<std::uint64_t>(i) * dv) + c] * __ldg(&q[i]);
        }
        o[c] = a * out_scale;
      }
      __syncthreads();
    }
  }

  if (dst_s != nullptr) {
    for (std::uint64_t idx = threadIdx.x; idx < s_stride; idx += blockDim.x) {
      const std::uint32_t i = static_cast<std::uint32_t>(idx % dk);
      const std::uint32_t c = static_cast<std::uint32_t>(idx / dk);
      dst_s[idx] = sh_s[(static_cast<std::uint64_t>(i) * dv) + c];
    }
  }
}

__global__ void GdpGatedNormKernel(const float* __restrict__ o, const float* __restrict__ z,
                                   const float* __restrict__ norm_w, float* __restrict__ out,
                                   std::uint32_t dv, std::uint32_t hv, float eps,
                                   bool norm_before_gate, bool silu_gate, bool per_head_norm_w) {
  __shared__ float smem[kGdpThreads / 32];
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint64_t base =
      (static_cast<std::uint64_t>(t) * hv * dv) + (static_cast<std::uint64_t>(h) * dv);
  const float* nw_ptr = per_head_norm_w ? (norm_w + (static_cast<std::uint64_t>(h) * dv)) : norm_w;
  float ss = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < dv; i += blockDim.x) {
    const float ov = o[base + i];
    const float gv = silu_gate ? SiluF(z[base + i]) : SigmoidF(z[base + i]);
    const float val = norm_before_gate ? ov : (ov * gv);
    ss += val * val;
  }
  const float inv = rsqrtf((BlockSumF(ss, smem) / static_cast<float>(dv)) + eps);
  for (std::uint32_t i = threadIdx.x; i < dv; i += blockDim.x) {
    const float ov = o[base + i];
    const float gv = silu_gate ? SiluF(z[base + i]) : SigmoidF(z[base + i]);
    const float nw = nw_ptr[i];
    out[base + i] = norm_before_gate ? (ov * inv * nw * gv) : ((ov * gv) * inv * nw);
  }
}

}  // namespace

cudaError_t LaunchGdpConvL2Norm(const float* conv_hist, const float* qkv, const float* conv_w,
                                float* conv_out, float* out_hist, const GdpGeometry& geom,
                                std::uint32_t rows, bool read_only, cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  if (conv_hist == nullptr || qkv == nullptr || conv_w == nullptr || conv_out == nullptr ||
      geom.k_heads == 0 || geom.v_heads == 0 || geom.k_head_dim == 0 || geom.v_head_dim == 0 ||
      geom.householder == 0 || geom.conv_kernel < 2 || geom.conv_kernel > 64 ||
      (geom.v_heads % geom.k_heads) != 0) {
    return cudaErrorInvalidValue;
  }
  const std::uint32_t ch = geom.channels();
  const std::uint32_t blocks = (ch + kGdpThreads - 1U) / kGdpThreads;
  GdpConvSiluKernel<<<blocks, kGdpThreads, 0, stream>>>(conv_hist, qkv, conv_w, conv_out, out_hist,
                                                        ch, geom.conv_kernel, rows, read_only);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  const std::uint32_t qk_vecs = geom.k_heads * (1U + geom.householder);
  const dim3 norm_grid(qk_vecs, rows);
  const float l2_eps = geom.l2_norm_eps > 0.0F ? geom.l2_norm_eps : geom.eps;
  GdpL2NormQkKernel<<<norm_grid, 64, 0, stream>>>(conv_out, ch, qk_vecs, geom.k_head_dim, l2_eps);
  return cudaGetLastError();
}

cudaError_t LaunchGdpCommitConvHist(float* conv_hist, const float* saved_qkv,
                                    const GdpGeometry& geom, std::uint32_t keep,
                                    std::uint32_t max_rows, cudaStream_t stream) {
  if (keep == 0) return cudaSuccess;
  if (conv_hist == nullptr || saved_qkv == nullptr || keep > max_rows || geom.conv_kernel < 2 ||
      geom.conv_kernel > 64) {
    return cudaErrorInvalidValue;
  }
  const std::uint32_t ch = geom.channels();
  const std::uint32_t hist = geom.conv_kernel - 1U;
  const std::uint32_t blocks = (ch + kGdpThreads - 1U) / kGdpThreads;
  GdpCommitConvHistKernel<<<blocks, kGdpThreads, 0, stream>>>(conv_hist, saved_qkv, ch, hist, keep);
  return cudaGetLastError();
}

cudaError_t LaunchGdpRecurrenceF32(const float* conv_in, const float* gate, const float* beta,
                                   const float* state, float* attn_out, float* out_state,
                                   const GdpGeometry& geom, std::uint32_t rows,
                                   std::uint32_t keep_rows, bool read_only, cudaStream_t stream) {
  if (keep_rows == 0) return cudaSuccess;
  if (conv_in == nullptr || gate == nullptr || beta == nullptr || state == nullptr ||
      keep_rows > rows || geom.k_heads == 0 || geom.v_heads == 0 || geom.k_head_dim == 0 ||
      geom.v_head_dim == 0 || geom.householder == 0 || (geom.v_heads % geom.k_heads) != 0) {
    return cudaErrorInvalidValue;
  }
  if (!read_only && out_state == nullptr) return cudaErrorInvalidValue;
  const std::uint64_t smem_bytes =
      static_cast<std::uint64_t>(geom.k_head_dim) * geom.v_head_dim * sizeof(float);
  // Register-resident warp-parallel fast path (zero SMEM, zero __syncthreads()):
  // 16 lanes/col, 8 cols/block = 128 threads/block, grid = (v_heads, ceil(dv/8)).
  // Bit-exact ReplaySSM across M=1, Verify(K), and Commit(k).
  // Keep arithmetic dispatch independent of row-dependent pointer alignment
  // so Verify(K), M=1, and Commit(k) always execute the exact same warp-shuffle
  // reduction order even for odd `dv * hv`; alignment only selects float4 vs
  // scalar loads/stores inside the same register kernel.
  const bool aligned16 = (reinterpret_cast<std::uintptr_t>(state) % 16U) == 0U &&
                         (read_only || (reinterpret_cast<std::uintptr_t>(out_state) % 16U) == 0U);
  if (geom.k_head_dim == 128U) {
    constexpr std::uint32_t kColsPerBlock = 8U;
    const dim3 grid(geom.v_heads, (geom.v_head_dim + kColsPerBlock - 1U) / kColsPerBlock);
    if (aligned16) {
      GdpRecurrenceF32RegKernel<128U, 16U, kColsPerBlock, true><<<grid, 128U, 0, stream>>>(
          conv_in, gate, beta, state, attn_out, out_state, geom.k_heads, geom.v_heads,
          geom.v_head_dim, geom.householder, geom.channels(), keep_rows, geom.grouped, read_only);
    } else {
      GdpRecurrenceF32RegKernel<128U, 16U, kColsPerBlock, false><<<grid, 128U, 0, stream>>>(
          conv_in, gate, beta, state, attn_out, out_state, geom.k_heads, geom.v_heads,
          geom.v_head_dim, geom.householder, geom.channels(), keep_rows, geom.grouped, read_only);
    }
    return cudaGetLastError();
  }
  if (geom.k_head_dim == 64U) {
    constexpr std::uint32_t kColsPerBlock = 8U;
    const dim3 grid(geom.v_heads, (geom.v_head_dim + kColsPerBlock - 1U) / kColsPerBlock);
    if (aligned16) {
      GdpRecurrenceF32RegKernel<64U, 16U, kColsPerBlock, true><<<grid, 128U, 0, stream>>>(
          conv_in, gate, beta, state, attn_out, out_state, geom.k_heads, geom.v_heads,
          geom.v_head_dim, geom.householder, geom.channels(), keep_rows, geom.grouped, read_only);
    } else {
      GdpRecurrenceF32RegKernel<64U, 16U, kColsPerBlock, false><<<grid, 128U, 0, stream>>>(
          conv_in, gate, beta, state, attn_out, out_state, geom.k_heads, geom.v_heads,
          geom.v_head_dim, geom.householder, geom.channels(), keep_rows, geom.grouped, read_only);
    }
    return cudaGetLastError();
  }
  // Default dynamic shared memory limit is 48 KiB on all CUDA GPUs; 128x64 FP32 = 32 KiB.
  if (smem_bytes > 48ULL * 1024ULL) return cudaErrorInvalidValue;
  const std::uint32_t threads =
      geom.v_head_dim <= 64U ? 64U : (geom.v_head_dim <= 128U ? 128U : 256U);
  GdpRecurrenceF32Kernel<<<geom.v_heads, threads, static_cast<std::size_t>(smem_bytes), stream>>>(
      conv_in, gate, beta, state, attn_out, out_state, geom.k_heads, geom.v_heads, geom.k_head_dim,
      geom.v_head_dim, geom.householder, geom.channels(), keep_rows, geom.grouped, read_only);
  return cudaGetLastError();
}

cudaError_t LaunchGdpGatedNorm(const float* o, const float* z, const float* norm_w, float* out,
                               std::uint32_t v_head_dim, std::uint32_t v_heads, std::uint32_t rows,
                               float eps, bool norm_before_gate, bool silu_gate,
                               cudaStream_t stream, bool per_head_norm_w) {
  if (rows == 0 || v_heads == 0 || v_head_dim == 0) return cudaSuccess;
  if (o == nullptr || z == nullptr || norm_w == nullptr || out == nullptr) {
    return cudaErrorInvalidValue;
  }
  const dim3 grid(v_heads, rows);
  const std::uint32_t threads = v_head_dim <= 64U ? 64U : (v_head_dim <= 128U ? 128U : 256U);
  GdpGatedNormKernel<<<grid, threads, 0, stream>>>(o, z, norm_w, out, v_head_dim, v_heads, eps,
                                                   norm_before_gate, silu_gate, per_head_norm_w);
  return cudaGetLastError();
}

std::expected<void, KernelFailure> RunGdpRecurrenceF32(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGdpRecurrenceF32(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& ctx) {
    const ggml_tensor* conv = node->src[0];
    const ggml_tensor* gate = node->src[1];
    const ggml_tensor* beta = node->src[2];
    const ggml_tensor* state = node->src[3];
    const GdpGeometry geom{
        .k_heads = static_cast<std::uint32_t>(LlmpOpInt(node, 0)),
        .v_heads = static_cast<std::uint32_t>(LlmpOpInt(node, 1)),
        .k_head_dim = static_cast<std::uint32_t>(LlmpOpInt(node, 2)),
        .v_head_dim = static_cast<std::uint32_t>(LlmpOpInt(node, 3)),
        .householder = static_cast<std::uint32_t>(LlmpOpInt(node, 4)),
        .grouped = LlmpOpInt(node, 5) != 0,
    };
    const auto rows = static_cast<std::uint32_t>(conv->ne[1]);
    float* out_attn = static_cast<float*>(node->data);
    float* out_state =
        out_attn + (static_cast<std::uint64_t>(geom.v_head_dim) * geom.v_heads * rows);
    const cudaError_t err = LaunchGdpRecurrenceF32(
        static_cast<const float*>(conv->data), static_cast<const float*>(gate->data),
        static_cast<const float*>(beta->data), static_cast<const float*>(state->data), out_attn,
        out_state, geom, rows, rows, /*read_only=*/false, ctx.stream());
    if (err != cudaSuccess) {
      ggml_cuda_error("LaunchGdpRecurrenceF32", __func__, __FILE__, __LINE__,
                      cudaGetErrorString(err));
    }
  });
}

}  // namespace llmp::kernels::ggml
