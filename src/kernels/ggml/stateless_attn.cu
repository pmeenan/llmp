// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Fused packed variable-length stateless self-attention (llmp.attn.stateless,
// ir::FusedKind::kStatelessAttention):
//   Q F32[Kd, H, R], K F32[Kd, Hkv, R], V F32[Vd, Hkv, R], bounds I32[2, R]
//   -> packed F32[Vd, H, R]
//
// Each query row r attends only to keys c within its owning sequence's
// [seg_start, seg_end) range from bounds[:, r], intersected with causal or
// bidirectional visibility and optional sliding window. No per-segment host
// masks, no per-segment kernel launches, and no O(B^2) Concat chains.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {
namespace {

constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;

bool PtrAligned(const ggml_tensor* t, std::size_t align) {
  return (reinterpret_cast<std::uintptr_t>(t->data) & (align - 1)) == 0;
}

__device__ __forceinline__ float WarpSum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffU, v, offset);
  }
  return v;
}

__device__ __forceinline__ void VisibleKeyRange(int r, int total_rows, const int32_t* bounds,
                                                int window, int bidirectional, int& k_lo,
                                                int& k_hi) {
  const std::size_t row_idx = static_cast<std::size_t>(r);
  std::int64_t seg_start = bounds[row_idx * 2];
  std::int64_t seg_end = bounds[(row_idx * 2) + 1];
  const std::int64_t rows64 = total_rows;
  if (seg_start < 0) seg_start = 0;
  if (seg_start > rows64) seg_start = rows64;
  if (seg_end < seg_start) seg_end = seg_start;
  if (seg_end > rows64) seg_end = rows64;

  const std::int64_t qr = r;
  std::int64_t lo = seg_start;
  std::int64_t hi = bidirectional != 0 ? seg_end : (seg_end < qr + 1 ? seg_end : qr + 1);
  if (window > 0) {
    const std::int64_t win = window;
    const std::int64_t wlo = qr - (win - 1);
    if (wlo > lo) lo = wlo;
    if (bidirectional != 0) {
      const std::int64_t whi = qr + win;
      if (whi < hi) hi = whi;
    }
  }
  k_lo = static_cast<int>(lo);
  k_hi = static_cast<int>(hi);
}

// Fast register-resident warp-per-(row, head) online-softmax kernel for
// 16-byte-aligned F32 Q/K/V with kd == vd, kd % 4 == 0, kd <= 512.
template <int kVecs>
__global__ void StatelessAttnFastKernel(const float* __restrict__ q, const float* __restrict__ k,
                                        const float* __restrict__ v,
                                        const int32_t* __restrict__ bounds, float* __restrict__ out,
                                        int d_vec, int heads, int kv_heads, int total_rows,
                                        std::size_t q_s1_vec, std::size_t q_s2_vec,
                                        std::size_t k_s1_vec, std::size_t k_s2_vec,
                                        std::size_t v_s1_vec, std::size_t v_s2_vec, float scale,
                                        float softcap, int window, int bidirectional) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int pair = (blockIdx.x * kWarpsPerBlock) + warp_id;
  const int total_pairs = total_rows * heads;
  if (pair >= total_pairs) return;

  const int r = pair / heads;
  const int h = pair - (r * heads);
  const int kvh = h / (heads / kv_heads);

  int k_lo = 0;
  int k_hi = 0;
  VisibleKeyRange(r, total_rows, bounds, window, bidirectional, k_lo, k_hi);

  const float4* __restrict__ q_ptr =
      reinterpret_cast<const float4*>(q) + (static_cast<std::size_t>(r) * q_s2_vec) +
      (static_cast<std::size_t>(h) * q_s1_vec);
  float4* __restrict__ o_ptr =
      reinterpret_cast<float4*>(out) +
      ((static_cast<std::size_t>(r) * heads + static_cast<std::size_t>(h)) * d_vec);

  if (k_lo >= k_hi) {
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int idx = lane + (j * 32);
      if (idx < d_vec) o_ptr[idx] = zero;
    }
    return;
  }

  float4 q_reg[kVecs];
  float4 acc[kVecs];
#pragma unroll
  for (int j = 0; j < kVecs; ++j) {
    const int idx = lane + (j * 32);
    q_reg[j] = idx < d_vec ? q_ptr[idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    acc[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  const float4* __restrict__ k_base =
      reinterpret_cast<const float4*>(k) + (static_cast<std::size_t>(kvh) * k_s1_vec);
  const float4* __restrict__ v_base =
      reinterpret_cast<const float4*>(v) + (static_cast<std::size_t>(kvh) * v_s1_vec);

  float m = -INFINITY;
  float l = 0.0f;

  for (int c = k_lo; c < k_hi; ++c) {
    const float4* __restrict__ kc = k_base + (static_cast<std::size_t>(c) * k_s2_vec);
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int idx = lane + (j * 32);
      if (idx < d_vec) {
        const float4 kv = kc[idx];
        dot += (q_reg[j].x * kv.x) + (q_reg[j].y * kv.y) + (q_reg[j].z * kv.z) +
               (q_reg[j].w * kv.w);
      }
    }
    float score = WarpSum(dot) * scale;
    if (softcap > 0.0f) {
      score = softcap * tanhf(score / softcap);
    }

    const float m_new = fmaxf(m, score);
    const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
    const float p = expf(score - m_new);
    l = (l * alpha) + p;
    m = m_new;

    const float4* __restrict__ vc = v_base + (static_cast<std::size_t>(c) * v_s2_vec);
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      const int idx = lane + (j * 32);
      if (idx < d_vec) {
        const float4 vv = vc[idx];
        acc[j].x = (acc[j].x * alpha) + (p * vv.x);
        acc[j].y = (acc[j].y * alpha) + (p * vv.y);
        acc[j].z = (acc[j].z * alpha) + (p * vv.z);
        acc[j].w = (acc[j].w * alpha) + (p * vv.w);
      }
    }
  }

  const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
#pragma unroll
  for (int j = 0; j < kVecs; ++j) {
    const int idx = lane + (j * 32);
    if (idx < d_vec) {
      o_ptr[idx] = make_float4(acc[j].x * inv_l, acc[j].y * inv_l, acc[j].z * inv_l,
                               acc[j].w * inv_l);
    }
  }
}

// Generic warp-per-(row, head) fallback supporting arbitrary kd, vd, and
// arbitrary element-aligned strides.
__global__ void StatelessAttnGenericKernel(const float* __restrict__ q, const float* __restrict__ k,
                                           const float* __restrict__ v,
                                           const int32_t* __restrict__ bounds,
                                           float* __restrict__ out, int kd, int vd, int heads,
                                           int kv_heads, int total_rows, std::size_t q_s0,
                                           std::size_t q_s1, std::size_t q_s2, std::size_t k_s0,
                                           std::size_t k_s1, std::size_t k_s2, std::size_t v_s0,
                                           std::size_t v_s1, std::size_t v_s2, float scale,
                                           float softcap, int window, int bidirectional) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int pair = (blockIdx.x * kWarpsPerBlock) + warp_id;
  const int total_pairs = total_rows * heads;
  if (pair >= total_pairs) return;

  const int r = pair / heads;
  const int h = pair - (r * heads);
  const int kvh = h / (heads / kv_heads);

  int k_lo = 0;
  int k_hi = 0;
  VisibleKeyRange(r, total_rows, bounds, window, bidirectional, k_lo, k_hi);

  float* __restrict__ o_ptr =
      out + ((static_cast<std::size_t>(r) * heads + static_cast<std::size_t>(h)) * vd);
  for (int i = lane; i < vd; i += 32) o_ptr[i] = 0.0f;
  if (k_lo >= k_hi) return;

  const float* __restrict__ q_ptr =
      q + (static_cast<std::size_t>(r) * q_s2) + (static_cast<std::size_t>(h) * q_s1);
  const float* __restrict__ k_base = k + (static_cast<std::size_t>(kvh) * k_s1);
  const float* __restrict__ v_base = v + (static_cast<std::size_t>(kvh) * v_s1);

  float m = -INFINITY;
  float l = 0.0f;
  for (int c = k_lo; c < k_hi; ++c) {
    const float* __restrict__ kc = k_base + (static_cast<std::size_t>(c) * k_s2);
    float dot = 0.0f;
    for (int i = lane; i < kd; i += 32) {
      dot += q_ptr[static_cast<std::size_t>(i) * q_s0] * kc[static_cast<std::size_t>(i) * k_s0];
    }
    float score = WarpSum(dot) * scale;
    if (softcap > 0.0f) {
      score = softcap * tanhf(score / softcap);
    }
    const float m_new = fmaxf(m, score);
    const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
    const float p = expf(score - m_new);
    l = (l * alpha) + p;
    m = m_new;

    const float* __restrict__ vc = v_base + (static_cast<std::size_t>(c) * v_s2);
    for (int i = lane; i < vd; i += 32) {
      o_ptr[i] = (o_ptr[i] * alpha) + (p * vc[static_cast<std::size_t>(i) * v_s0]);
    }
  }
  const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
  for (int i = lane; i < vd; i += 32) o_ptr[i] *= inv_l;
}

}  // namespace

std::expected<void, KernelFailure> RunStatelessAttn(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckStatelessAttn(node); !checked) return checked;
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* bounds = node->src[3];

  const int kd = static_cast<int>(q->ne[0]);
  const int heads = static_cast<int>(q->ne[1]);
  const int total_rows = static_cast<int>(q->ne[2]);
  const int kv_heads = static_cast<int>(k->ne[1]);
  const int vd = static_cast<int>(v->ne[0]);

  const float scale = LlmpOpFloat(node, 0);
  const float softcap = LlmpOpFloat(node, 1);
  const int window = LlmpOpInt(node, 2);
  const int bidirectional = LlmpOpInt(node, 3);

  const std::uint64_t total_pairs =
      static_cast<std::uint64_t>(total_rows) * static_cast<std::uint64_t>(heads);
  const unsigned int blocks = static_cast<unsigned int>(
      (total_pairs + static_cast<std::uint64_t>(kWarpsPerBlock) - 1U) /
      static_cast<std::uint64_t>(kWarpsPerBlock));
  const unsigned int threads = static_cast<unsigned int>(kThreadsPerBlock);

  const bool vec_ok =
      kd == vd && (kd % 4) == 0 && kd <= 512 && q->nb[0] == sizeof(float) &&
      k->nb[0] == sizeof(float) && v->nb[0] == sizeof(float) && (q->nb[1] % 16) == 0 &&
      (q->nb[2] % 16) == 0 && (k->nb[1] % 16) == 0 && (k->nb[2] % 16) == 0 &&
      (v->nb[1] % 16) == 0 && (v->nb[2] % 16) == 0 && PtrAligned(q, 16) && PtrAligned(k, 16) &&
      PtrAligned(v, 16) && PtrAligned(node, 16);

  return launch.Run(base::Bytes{0}, [&](ggml_backend_cuda_context& context) {
    cudaStream_t stream = context.stream();
    if (vec_ok) {
      const int d_vec = kd / 4;
      const auto q_s1 = static_cast<std::size_t>(q->nb[1]) / 16;
      const auto q_s2 = static_cast<std::size_t>(q->nb[2]) / 16;
      const auto k_s1 = static_cast<std::size_t>(k->nb[1]) / 16;
      const auto k_s2 = static_cast<std::size_t>(k->nb[2]) / 16;
      const auto v_s1 = static_cast<std::size_t>(v->nb[1]) / 16;
      const auto v_s2 = static_cast<std::size_t>(v->nb[2]) / 16;
      const auto* qp = static_cast<const float*>(q->data);
      const auto* kp = static_cast<const float*>(k->data);
      const auto* vp = static_cast<const float*>(v->data);
      const auto* bp = static_cast<const int32_t*>(bounds->data);
      auto* op = static_cast<float*>(node->data);
      if (d_vec <= 32) {
        StatelessAttnFastKernel<1><<<blocks, threads, 0, stream>>>(
            qp, kp, vp, bp, op, d_vec, heads, kv_heads, total_rows, q_s1, q_s2, k_s1, k_s2, v_s1,
            v_s2, scale, softcap, window, bidirectional);
      } else if (d_vec <= 64) {
        StatelessAttnFastKernel<2><<<blocks, threads, 0, stream>>>(
            qp, kp, vp, bp, op, d_vec, heads, kv_heads, total_rows, q_s1, q_s2, k_s1, k_s2, v_s1,
            v_s2, scale, softcap, window, bidirectional);
      } else {
        StatelessAttnFastKernel<4><<<blocks, threads, 0, stream>>>(
            qp, kp, vp, bp, op, d_vec, heads, kv_heads, total_rows, q_s1, q_s2, k_s1, k_s2, v_s1,
            v_s2, scale, softcap, window, bidirectional);
      }
    } else {
      StatelessAttnGenericKernel<<<blocks, threads, 0, stream>>>(
          static_cast<const float*>(q->data), static_cast<const float*>(k->data),
          static_cast<const float*>(v->data), static_cast<const int32_t*>(bounds->data),
          static_cast<float*>(node->data), kd, vd, heads, kv_heads, total_rows,
          static_cast<std::size_t>(q->nb[0]) / sizeof(float),
          static_cast<std::size_t>(q->nb[1]) / sizeof(float),
          static_cast<std::size_t>(q->nb[2]) / sizeof(float),
          static_cast<std::size_t>(k->nb[0]) / sizeof(float),
          static_cast<std::size_t>(k->nb[1]) / sizeof(float),
          static_cast<std::size_t>(k->nb[2]) / sizeof(float),
          static_cast<std::size_t>(v->nb[0]) / sizeof(float),
          static_cast<std::size_t>(v->nb[1]) / sizeof(float),
          static_cast<std::size_t>(v->nb[2]) / sizeof(float), scale, softcap, window,
          bidirectional);
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

}  // namespace llmp::kernels::ggml
