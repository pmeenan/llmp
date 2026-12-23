// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "kernels/ggml/gdp_householder.h"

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
  // Shared memory staging of `S` for this head (when `dk * dv * 4 <= 32 KiB`,
  // which holds for 128x64 = 32 KiB and smaller) avoids DRAM round-trips across
  // Householder updates and tokens while preserving bit-exact FP32 arithmetic.
  extern __shared__ float sh_mem[];
  float* sh_s = sh_mem;
  const std::uint64_t qk_off = static_cast<std::uint64_t>(hk) * dk;
  const std::uint64_t v_off = qk_off + (static_cast<std::uint64_t>(hk) * hh * dk);
  const float out_scale = rsqrtf(static_cast<float>(dk));

  for (std::uint64_t idx = threadIdx.x; idx < s_stride; idx += blockDim.x) {
    sh_s[idx] = src_s[idx];
  }
  __syncthreads();

  for (std::uint32_t t = 0; t < keep_rows; ++t) {
    const float* tok = conv_in + (static_cast<std::uint64_t>(t) * channels);
    const float* q = tok + (static_cast<std::uint64_t>(kh) * dk);
    const float decay = expf(gate[(static_cast<std::uint64_t>(t) * hv) + h]);

    // 1. Decay ONCE per token.
    for (std::uint64_t idx = threadIdx.x; idx < s_stride; idx += blockDim.x) {
      sh_s[idx] *= decay;
    }
    __syncthreads();

    // 2. Apply `hh` sequential rank-1 delta updates for this token.
    for (std::uint32_t u = 0; u < hh; ++u) {
      const float* k = tok + qk_off + (static_cast<std::uint64_t>((kh * hh) + u) * dk);
      const float* v = tok + v_off + (static_cast<std::uint64_t>((h * hh) + u) * dv);
      const float b_u = beta[(static_cast<std::uint64_t>(t) * hv * hh) +
                             (static_cast<std::uint64_t>(h) * hh) + u];
      // Each thread handles value columns `c = threadIdx.x, threadIdx.x + blockDim.x, ...`
      // with sequential key dot `i = 0..dk-1` matching Reference() exactly!
      for (std::uint32_t c = threadIdx.x; c < dv; c += blockDim.x) {
        float* col = sh_s + (static_cast<std::uint64_t>(c) * dk);
        float kv = 0.0F;
        for (std::uint32_t i = 0; i < dk; ++i) {
          kv += col[i] * k[i];
        }
        const float delta = b_u * (v[c] - kv);
        for (std::uint32_t i = 0; i < dk; ++i) {
          col[i] += k[i] * delta;
        }
      }
      __syncthreads();
    }

    // 3. Readout `o = (S^T q) / sqrt(dk)`.
    if (attn_out != nullptr) {
      float* o = attn_out + (static_cast<std::uint64_t>(t) * hv * dv) +
                 (static_cast<std::uint64_t>(h) * dv);
      for (std::uint32_t c = threadIdx.x; c < dv; c += blockDim.x) {
        const float* col = sh_s + (static_cast<std::uint64_t>(c) * dk);
        float a = 0.0F;
        for (std::uint32_t i = 0; i < dk; ++i) {
          a += col[i] * q[i];
        }
        o[c] = a * out_scale;
      }
      __syncthreads();
    }
  }

  if (dst_s != nullptr) {
    for (std::uint64_t idx = threadIdx.x; idx < s_stride; idx += blockDim.x) {
      dst_s[idx] = sh_s[idx];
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

}  // namespace llmp::kernels::ggml
