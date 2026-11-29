// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Fused biased attention (llmp.attn.biased, ir::FusedKind::kBiasedAttention):
// segment attention with optional learned relative-position bias (rel_table,
// q_pos, cell_pos) and optional per-row sinks (row_sinks), without
// materializing the explicit [cells, rows, heads] score matrix or transposing
// the value cache.
//
// Dispatch:
// - Prefill (R >= 32, F16 K/V/mask, D == Dv in {64, 96, 128, 256}, aligned,
//   C a multiple of tile.block_n, sm_80+): FA2 CuTe MMA forward kernel
//   (fa2::LaunchBiased) with step-scoped mask tile classification.
// - Decode / small-R D == Dv == 128 (aligned F16 or F32 K/V, F16 or F32 mask):
//   GQA-grouped 8-warp/CTA online-softmax kernel (sharing K/V/mask/cell_pos
//   loads across up to 4 query heads per KV head) with 32-cell ballot mask
//   skipping and split-KV when groups * R < 2 * SMs.
// - Generic fallback (any other D, Dv <= 512 or unaligned strides): 1-warp/head
//   online-softmax kernel supporting arbitrary element strides.

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <string>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/fa2_prefill.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {
namespace {

constexpr std::uint64_t kBlock = 256;
constexpr int kFa2BiasedMinRows = 32;
constexpr int kDecodeWarps = 8;
constexpr int kMaxSplits = 32;
constexpr int kDecodeDim = 128;
constexpr int kPartialMaxOffset = kDecodeDim;
constexpr int kPartialSumOffset = kDecodeDim + 1;
constexpr int kPartialStride = kDecodeDim + 4;  // 16-byte aligned for float4 partials

int Capability(int device) { return ggml_cuda_info().devices[device].cc / 10; }

bool PtrAligned(const ggml_tensor* t, std::size_t align) {
  return (reinterpret_cast<std::uintptr_t>(t->data) & (align - 1)) == 0;
}

std::uint64_t Align256(std::uint64_t bytes) { return (bytes + kBlock - 1) / kBlock * kBlock; }

struct BiasedTensors {
  const ggml_tensor* q = nullptr;
  const ggml_tensor* k = nullptr;
  const ggml_tensor* v = nullptr;
  const ggml_tensor* mask = nullptr;
  const ggml_tensor* rel_table = nullptr;
  const ggml_tensor* q_pos = nullptr;
  const ggml_tensor* cell_pos = nullptr;
  const ggml_tensor* row_sinks = nullptr;
  const ggml_tensor* rel_proj = nullptr;
  float scale = 1.0f;
};

BiasedTensors Unpack(const ggml_tensor* node) {
  BiasedTensors b;
  b.q = node->src[0];
  b.k = node->src[1];
  b.v = node->src[2];
  b.mask = node->src[3];
  b.scale = LlmpOpFloat(node, 0);
  const int flags = LlmpOpInt(node, 1);
  int idx = 4;
  if ((flags & 1) != 0) {
    b.rel_table = node->src[idx++];
    b.q_pos = node->src[idx++];
    b.cell_pos = node->src[idx++];
  }
  if ((flags & 2) != 0) {
    b.row_sinks = node->src[idx++];
  }
  if ((flags & 4) != 0) {
    b.rel_proj = node->src[idx++];
  }
  return b;
}

std::optional<fa2::Tile> Fa2BiasedTile(int device, const ggml_tensor* node) {
  const int raw_cc = ggml_cuda_info().devices[device].cc;
  const int cc = raw_cc / 10;
  if (!GGML_CUDA_CC_IS_NVIDIA(raw_cc) || cc < 80) return std::nullopt;
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  const std::int64_t d = q->ne[0];
  const std::int64_t rows = q->ne[1];
  const std::int64_t heads = q->ne[2];
  const std::int64_t cells = k->ne[1];
  if (rows < kFa2BiasedMinRows || v->ne[0] != d) return std::nullopt;
  if (d != 64 && d != 96 && d != 128 && d != 256) return std::nullopt;
  if (k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || mask->type != GGML_TYPE_F16) {
    return std::nullopt;
  }
  if (q->nb[0] != sizeof(float) || q->nb[1] % 16 != 0 || q->nb[2] % 16 != 0 || !PtrAligned(q, 16)) {
    return std::nullopt;
  }
  if (k->nb[0] != sizeof(half) || k->nb[1] % 16 != 0 || k->nb[2] % 16 != 0 || !PtrAligned(k, 16)) {
    return std::nullopt;
  }
  if (v->nb[0] != sizeof(half) || v->nb[1] % 16 != 0 || v->nb[2] % 16 != 0 || !PtrAligned(v, 16)) {
    return std::nullopt;
  }
  if (mask->nb[0] != sizeof(half) || mask->nb[1] % 16 != 0 || !PtrAligned(mask, 16)) {
    return std::nullopt;
  }
  if (node->nb[0] != sizeof(float) || node->nb[1] % 8 != 0 || node->nb[2] % 8 != 0 ||
      !PtrAligned(node, 8)) {
    return std::nullopt;
  }
  const fa2::Tile tile = fa2::TileFor(static_cast<int>(d), cc, ggml_cuda_info().devices[device].nsm,
                                      static_cast<int>(rows), static_cast<int>(heads), true);
  if (tile.block_m == 0 || cells % tile.block_n != 0) return std::nullopt;
  return tile;
}

bool FastDecode128(const ggml_tensor* node) {
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  if (q->ne[0] != kDecodeDim || v->ne[0] != kDecodeDim) return false;
  const std::size_t kv_sz = k->type == GGML_TYPE_F16 ? sizeof(half) : sizeof(float);
  const std::size_t m_sz = mask->type == GGML_TYPE_F16 ? sizeof(half) : sizeof(float);
  const std::size_t kv_vec_align = k->type == GGML_TYPE_F16 ? 8 : 16;
  return q->nb[0] == sizeof(float) && q->nb[1] % 16 == 0 && q->nb[2] % 16 == 0 &&
         PtrAligned(q, 16) && k->nb[0] == kv_sz && k->nb[1] % kv_vec_align == 0 &&
         k->nb[2] % kv_vec_align == 0 && PtrAligned(k, kv_vec_align) && v->nb[0] == kv_sz &&
         v->nb[1] % kv_vec_align == 0 && v->nb[2] % kv_vec_align == 0 &&
         PtrAligned(v, kv_vec_align) && mask->nb[0] == m_sz && node->nb[0] == sizeof(float) &&
         node->nb[1] % 16 == 0 && node->nb[2] % 16 == 0 && PtrAligned(node, 16);
}

int DecodeGqaGroup(const ggml_tensor* node) {
  const std::int64_t ratio = node->src[0]->ne[2] / node->src[1]->ne[2];
  if (ratio % 4 == 0) return 4;
  if (ratio % 3 == 0) return 3;
  if (ratio % 2 == 0) return 2;
  return 1;
}

int DecodeSplits(int device, const ggml_tensor* node) {
  if (!FastDecode128(node)) return 1;
  const std::int64_t rows = node->src[0]->ne[1];
  const std::int64_t heads = node->src[0]->ne[2];
  const std::int64_t cells = node->src[1]->ne[1];
  const int gqa = DecodeGqaGroup(node);
  if (cells < 512) return 1;
  const int nsm = ggml_cuda_info().devices[device].nsm;
  const std::int64_t total_groups = rows * (heads / gqa);
  const std::int64_t target_blocks = std::int64_t{2} * nsm;
  if (total_groups >= target_blocks) return 1;
  const int want = static_cast<int>((target_blocks + total_groups - 1) / total_groups);
  const int max_by_c = static_cast<int>(cells / (kDecodeWarps * 32));
  return std::max(1, std::min({want, max_by_c, kMaxSplits}));
}

struct KernelArgs {
  const float* q = nullptr;
  const void* k = nullptr;
  const void* v = nullptr;
  const void* mask = nullptr;
  const float* rel_table = nullptr;
  const float* rel_proj = nullptr;
  const std::int32_t* q_pos = nullptr;
  const std::int32_t* cell_pos = nullptr;
  const float* row_sinks = nullptr;
  float* out = nullptr;
  float* partials = nullptr;
  std::int64_t q_d = 0, q_row = 0, q_head = 0;
  std::int64_t k_d = 0, k_cell = 0, k_head = 0;
  std::int64_t v_d = 0, v_cell = 0, v_head = 0;
  std::int64_t mask_c = 0, mask_row = 0;
  std::int64_t rel_dist = 0, rel_head = 0, rel_row = 0;
  std::int64_t rel_proj_dim = 0, rel_proj_extent = 0;
  std::int64_t q_pos_stride = 0, cell_pos_stride = 0;
  std::int64_t sink_head = 0, sink_row = 0;
  std::int64_t out_head = 0, out_row = 0;
  int d = 0, dv = 0, rows = 0, cells = 0, heads = 0, kv_heads = 0, rel_extent = 0, rel_dim = 0;
  int splits = 1;
  float scale = 1.0f;
};

__device__ __forceinline__ float WarpSum(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, mask);
  }
  return v;
}

template <typename T>
__device__ __forceinline__ float LoadScalar(const T* p) {
  if constexpr (std::is_same_v<T, half>) {
    return __half2float(*p);
  } else {
    return *p;
  }
}

template <typename T>
__device__ __forceinline__ float4 LoadVec4(const T* base, int lane) {
  if constexpr (std::is_same_v<T, half>) {
    const uint2 raw = reinterpret_cast<const uint2*>(base)[lane];
    const half2 lo = *reinterpret_cast<const half2*>(&raw.x);
    const half2 hi = *reinterpret_cast<const half2*>(&raw.y);
    const float2 f0 = __half22float2(lo);
    const float2 f1 = __half22float2(hi);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
  } else {
    return reinterpret_cast<const float4*>(base)[lane];
  }
}

// Fast GQA-grouped 128-dim online-softmax kernel: 8 warps (256 threads) per
// (split, head_group, row). Reads K, V, mask and cell_pos once for all kGqa
// query heads sharing the same KV head, hoists 32-cell mask and cell_pos loads
// via warp ballot/shuffle, software-pipelines K/V loads on full-active chunks
// (with a zero-rel fast path when no cell in the 32-cell chunk falls within
// rel_extent), and uses PDL + split-KV.
template <typename KvT, typename MaskT, int kGqa>
__global__ void __launch_bounds__(kDecodeWarps * 32)
    BiasedAttnDecode128Kernel(const __grid_constant__ KernelArgs p) {
  ggml_cuda_pdl_sync();
  const int split = static_cast<int>(blockIdx.x);
  const int group_idx = static_cast<int>(blockIdx.y);
  const int head0 = group_idx * kGqa;
  const int row = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int kv_head = head0 / (p.heads / p.kv_heads);

  float4 q4[kGqa];
#pragma unroll
  for (int g = 0; g < kGqa; ++g) {
    const float* q_ptr = p.q + static_cast<std::int64_t>(row) * p.q_row +
                         static_cast<std::int64_t>(head0 + g) * p.q_head;
    float4 v = reinterpret_cast<const float4*>(q_ptr)[lane];
    v.x *= p.scale;
    v.y *= p.scale;
    v.z *= p.scale;
    v.w *= p.scale;
    q4[g] = v;
  }

  const auto* k_head_ptr =
      static_cast<const KvT*>(p.k) + static_cast<std::int64_t>(kv_head) * p.k_head;
  const auto* v_head_ptr =
      static_cast<const KvT*>(p.v) + static_cast<std::int64_t>(kv_head) * p.v_head;
  const auto* mask_row_ptr =
      static_cast<const MaskT*>(p.mask) + static_cast<std::int64_t>(row) * p.mask_row;

  const bool has_rel = p.rel_table != nullptr;
  const bool has_rel_proj = p.rel_proj != nullptr;
  const int qpos = has_rel ? p.q_pos[static_cast<std::int64_t>(row) * p.q_pos_stride] : 0;
  const float* rel_base[kGqa];
  float rel_s[kGqa];
#pragma unroll
  for (int g = 0; g < kGqa; ++g) {
    rel_base[g] = has_rel ? p.rel_table + static_cast<std::int64_t>(head0 + g) * p.rel_head +
                                static_cast<std::int64_t>(row) * p.rel_row
                          : nullptr;
    rel_s[g] = (has_rel && has_rel_proj && p.rel_dim <= 32 && lane < p.rel_dim)
                   ? rel_base[g][static_cast<std::int64_t>(lane) * p.rel_dist]
                   : 0.0f;
  }

  const int c_start = static_cast<int>((static_cast<std::int64_t>(p.cells) * split) / p.splits);
  const int c_end = static_cast<int>((static_cast<std::int64_t>(p.cells) * (split + 1)) / p.splits);

  float row_max[kGqa];
  float row_sum[kGqa];
  float4 acc[kGqa];
#pragma unroll
  for (int g = 0; g < kGqa; ++g) {
    row_max[g] = -INFINITY;
    row_sum[g] = 0.0f;
    acc[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  auto accum_no_rel = [&](const float4 k4, const float4 v4, const float m_val) {
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
      float dot = q4[g].x * k4.x + q4[g].y * k4.y + q4[g].z * k4.z + q4[g].w * k4.w;
      dot = WarpSum(dot);
      const float score = dot + m_val;
      if (isfinite(score)) {
        if (score > row_max[g]) {
          const float rescale = row_max[g] == -INFINITY ? 0.0f : __expf(row_max[g] - score);
          row_max[g] = score;
          row_sum[g] = row_sum[g] * rescale + 1.0f;
          acc[g].x = acc[g].x * rescale + v4.x;
          acc[g].y = acc[g].y * rescale + v4.y;
          acc[g].z = acc[g].z * rescale + v4.z;
          acc[g].w = acc[g].w * rescale + v4.w;
        } else {
          const float prob = __expf(score - row_max[g]);
          row_sum[g] += prob;
          acc[g].x += prob * v4.x;
          acc[g].y += prob * v4.y;
          acc[g].z += prob * v4.z;
          acc[g].w += prob * v4.w;
        }
      }
    }
  };

  auto accum_with_rel = [&](const float4 k4, const float4 v4, const float m_val, const bool in_rel,
                            const std::int64_t dist) {
    float rp_lane = 0.0f;
    if (in_rel && has_rel_proj && p.rel_dim <= 32 && lane < p.rel_dim) {
      rp_lane = __ldg(p.rel_proj + dist * p.rel_proj_extent +
                      static_cast<std::int64_t>(lane) * p.rel_proj_dim);
    }
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
      float dot = q4[g].x * k4.x + q4[g].y * k4.y + q4[g].z * k4.z + q4[g].w * k4.w;
      if (in_rel && has_rel_proj) {
        if (p.rel_dim <= 32) {
          dot += rel_s[g] * rp_lane;
        } else {
          for (int k = lane; k < p.rel_dim; k += 32) {
            dot += rel_base[g][static_cast<std::int64_t>(k) * p.rel_dist] *
                   __ldg(p.rel_proj + dist * p.rel_proj_extent +
                         static_cast<std::int64_t>(k) * p.rel_proj_dim);
          }
        }
      }
      dot = WarpSum(dot);
      float score = dot + m_val;
      if (in_rel && !has_rel_proj) score += rel_base[g][dist * p.rel_dist];
      if (isfinite(score)) {
        if (score > row_max[g]) {
          const float rescale = row_max[g] == -INFINITY ? 0.0f : __expf(row_max[g] - score);
          row_max[g] = score;
          row_sum[g] = row_sum[g] * rescale + 1.0f;
          acc[g].x = acc[g].x * rescale + v4.x;
          acc[g].y = acc[g].y * rescale + v4.y;
          acc[g].z = acc[g].z * rescale + v4.z;
          acc[g].w = acc[g].w * rescale + v4.w;
        } else {
          const float prob = __expf(score - row_max[g]);
          row_sum[g] += prob;
          acc[g].x += prob * v4.x;
          acc[g].y += prob * v4.y;
          acc[g].z += prob * v4.z;
          acc[g].w += prob * v4.w;
        }
      }
    }
  };

  for (int c0 = c_start + warp * 32; c0 < c_end; c0 += kDecodeWarps * 32) {
    const int c_lane = c0 + lane;
    const float m_lane = c_lane < c_end ? LoadScalar(mask_row_ptr + c_lane) : -INFINITY;
    unsigned active = __ballot_sync(0xffffffffu, isfinite(m_lane));
    if (active == 0U) continue;

    int cp_lane = -1;
    unsigned rel_mask = 0U;
    if (has_rel) {
      cp_lane =
          c_lane < c_end ? p.cell_pos[static_cast<std::int64_t>(c_lane) * p.cell_pos_stride] : -1;
      const std::int64_t d_lane =
          static_cast<std::int64_t>(qpos) - static_cast<std::int64_t>(cp_lane);
      rel_mask = __ballot_sync(0xffffffffu, cp_lane >= 0 && d_lane >= 0 && d_lane < p.rel_extent);
    }

    if (~active == 0U && rel_mask == 0U) {
      float4 k4_cur = LoadVec4(k_head_ptr + static_cast<std::int64_t>(c0) * p.k_cell, lane);
      float4 v4_cur = LoadVec4(v_head_ptr + static_cast<std::int64_t>(c0) * p.v_cell, lane);
      for (int bit = 0; bit < 32; ++bit) {
        const float m_val = __shfl_sync(0xffffffffu, m_lane, bit);
        float4 k4_nxt;
        float4 v4_nxt;
        if (bit + 1 < 32) {
          k4_nxt = LoadVec4(k_head_ptr + static_cast<std::int64_t>(c0 + bit + 1) * p.k_cell, lane);
          v4_nxt = LoadVec4(v_head_ptr + static_cast<std::int64_t>(c0 + bit + 1) * p.v_cell, lane);
        }
        accum_no_rel(k4_cur, v4_cur, m_val);
        if (bit + 1 < 32) {
          k4_cur = k4_nxt;
          v4_cur = v4_nxt;
        }
      }
    } else if (~active == 0U) {
      float4 k4_cur = LoadVec4(k_head_ptr + static_cast<std::int64_t>(c0) * p.k_cell, lane);
      float4 v4_cur = LoadVec4(v_head_ptr + static_cast<std::int64_t>(c0) * p.v_cell, lane);
      for (int bit = 0; bit < 32; ++bit) {
        const float m_val = __shfl_sync(0xffffffffu, m_lane, bit);
        const bool in_rel = ((rel_mask >> bit) & 1U) != 0U;
        const std::int64_t dist =
            in_rel ? (static_cast<std::int64_t>(qpos) -
                      static_cast<std::int64_t>(__shfl_sync(0xffffffffu, cp_lane, bit)))
                   : -1;
        float4 k4_nxt;
        float4 v4_nxt;
        if (bit + 1 < 32) {
          k4_nxt = LoadVec4(k_head_ptr + static_cast<std::int64_t>(c0 + bit + 1) * p.k_cell, lane);
          v4_nxt = LoadVec4(v_head_ptr + static_cast<std::int64_t>(c0 + bit + 1) * p.v_cell, lane);
        }
        accum_with_rel(k4_cur, v4_cur, m_val, in_rel, dist);
        if (bit + 1 < 32) {
          k4_cur = k4_nxt;
          v4_cur = v4_nxt;
        }
      }
    } else {
      while (active != 0U) {
        const int bit = __ffs(static_cast<int>(active)) - 1;
        active &= (active - 1U);
        const int c = c0 + bit;
        const float m_val = __shfl_sync(0xffffffffu, m_lane, bit);
        const float4 k4 = LoadVec4(k_head_ptr + static_cast<std::int64_t>(c) * p.k_cell, lane);
        const float4 v4 = LoadVec4(v_head_ptr + static_cast<std::int64_t>(c) * p.v_cell, lane);
        const bool in_rel = ((rel_mask >> bit) & 1U) != 0U;
        const std::int64_t dist =
            in_rel ? (static_cast<std::int64_t>(qpos) -
                      static_cast<std::int64_t>(__shfl_sync(0xffffffffu, cp_lane, bit)))
                   : -1;
        if (in_rel) {
          accum_with_rel(k4, v4, m_val, true, dist);
        } else {
          accum_no_rel(k4, v4, m_val);
        }
      }
    }
  }

  __shared__ float s_max[kDecodeWarps][kGqa];
  __shared__ float s_sum[kDecodeWarps][kGqa];
  __shared__ float4 s_acc[kDecodeWarps][kGqa][32];

#pragma unroll
  for (int g = 0; g < kGqa; ++g) {
    if (lane == 0) {
      s_max[warp][g] = row_max[g];
      s_sum[warp][g] = row_sum[g];
    }
    s_acc[warp][g][lane] = acc[g];
  }
  __syncthreads();

  if (warp != 0) return;

#pragma unroll
  for (int g = 0; g < kGqa; ++g) {
    const int head = head0 + g;
    float gmax = -INFINITY;
#pragma unroll
    for (int w = 0; w < kDecodeWarps; ++w) gmax = fmaxf(gmax, s_max[w][g]);

    float gsum = 0.0f;
    float4 gacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int w = 0; w < kDecodeWarps; ++w) {
      if (s_max[w][g] > -INFINITY) {
        const float f = __expf(s_max[w][g] - gmax);
        gsum += s_sum[w][g] * f;
        const float4 a = s_acc[w][g][lane];
        gacc.x += a.x * f;
        gacc.y += a.y * f;
        gacc.z += a.z * f;
        gacc.w += a.w * f;
      }
    }

    if (p.splits == 1) {
      if (p.row_sinks != nullptr) {
        const float sink = p.row_sinks[static_cast<std::int64_t>(head) * p.sink_head +
                                       static_cast<std::int64_t>(row) * p.sink_row];
        const float joined = gmax == -INFINITY ? sink : fmaxf(gmax, sink);
        const float f_acc = gmax == -INFINITY ? 0.0f : __expf(gmax - joined);
        gsum = gsum * f_acc + __expf(sink - joined);
        gacc.x *= f_acc;
        gacc.y *= f_acc;
        gacc.z *= f_acc;
        gacc.w *= f_acc;
      }
      if (g == kGqa - 1) ggml_cuda_pdl_lc();
      const float inv = (gsum > 0.0f && isfinite(gsum)) ? (1.0f / gsum) : 0.0f;
      float* out_ptr = p.out + static_cast<std::int64_t>(row) * p.out_row +
                       static_cast<std::int64_t>(head) * p.out_head;
      reinterpret_cast<float4*>(out_ptr)[lane] =
          make_float4(gacc.x * inv, gacc.y * inv, gacc.z * inv, gacc.w * inv);
    } else {
      if (g == kGqa - 1) ggml_cuda_pdl_lc();
      const std::int64_t slot =
          (static_cast<std::int64_t>(row) * p.heads + head) * p.splits + split;
      float* dst = p.partials + slot * kPartialStride;
      reinterpret_cast<float4*>(dst)[lane] = gacc;
      if (lane == 0) {
        dst[kPartialMaxOffset] = gmax;
        dst[kPartialSumOffset] = gsum;
      }
    }
  }
}

__global__ void __launch_bounds__(32)
    BiasedAttnCombine128Kernel(const __grid_constant__ KernelArgs p) {
  ggml_cuda_pdl_sync();
  const int head = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const std::int64_t base_slot = (static_cast<std::int64_t>(row) * p.heads + head) * p.splits;

  float gmax = -INFINITY;
  for (int s = 0; s < p.splits; ++s) {
    gmax = fmaxf(gmax, p.partials[(base_slot + s) * kPartialStride + kPartialMaxOffset]);
  }
  float gsum = 0.0f;
  float4 gacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int s = 0; s < p.splits; ++s) {
    const float* src = p.partials + (base_slot + s) * kPartialStride;
    const float smax = src[kPartialMaxOffset];
    if (smax > -INFINITY) {
      const float f = __expf(smax - gmax);
      gsum += src[kPartialSumOffset] * f;
      const float4 a = reinterpret_cast<const float4*>(src)[lane];
      gacc.x += a.x * f;
      gacc.y += a.y * f;
      gacc.z += a.z * f;
      gacc.w += a.w * f;
    }
  }
  if (p.row_sinks != nullptr) {
    const float sink = p.row_sinks[static_cast<std::int64_t>(head) * p.sink_head +
                                   static_cast<std::int64_t>(row) * p.sink_row];
    const float joined = gmax == -INFINITY ? sink : fmaxf(gmax, sink);
    const float f_acc = gmax == -INFINITY ? 0.0f : __expf(gmax - joined);
    gsum = gsum * f_acc + __expf(sink - joined);
    gacc.x *= f_acc;
    gacc.y *= f_acc;
    gacc.z *= f_acc;
    gacc.w *= f_acc;
  }
  ggml_cuda_pdl_lc();
  const float inv = (gsum > 0.0f && isfinite(gsum)) ? (1.0f / gsum) : 0.0f;
  float* out_ptr = p.out + static_cast<std::int64_t>(row) * p.out_row +
                   static_cast<std::int64_t>(head) * p.out_head;
  reinterpret_cast<float4*>(out_ptr)[lane] =
      make_float4(gacc.x * inv, gacc.y * inv, gacc.z * inv, gacc.w * inv);
}

// Generic warp-per-(head, row) online-softmax kernel for arbitrary D, Dv <= 512
// and arbitrary element strides.
template <typename KvT, typename MaskT>
__global__ void __launch_bounds__(32)
    BiasedAttnGenericKernel(const __grid_constant__ KernelArgs p) {
  const int head = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int kv_head = head / (p.heads / p.kv_heads);

  const float* q_ptr =
      p.q + static_cast<std::int64_t>(row) * p.q_row + static_cast<std::int64_t>(head) * p.q_head;
  const auto* k_head_ptr =
      static_cast<const KvT*>(p.k) + static_cast<std::int64_t>(kv_head) * p.k_head;
  const auto* v_head_ptr =
      static_cast<const KvT*>(p.v) + static_cast<std::int64_t>(kv_head) * p.v_head;
  const auto* mask_row_ptr =
      static_cast<const MaskT*>(p.mask) + static_cast<std::int64_t>(row) * p.mask_row;

  const bool has_rel = p.rel_table != nullptr;
  const int qpos = has_rel ? p.q_pos[static_cast<std::int64_t>(row) * p.q_pos_stride] : 0;
  const float* rel_base = has_rel ? p.rel_table + static_cast<std::int64_t>(head) * p.rel_head +
                                        static_cast<std::int64_t>(row) * p.rel_row
                                  : nullptr;

  float q_reg[16];
  for (int i = 0; i < 16; ++i) {
    const int d = i * 32 + lane;
    q_reg[i] = d < p.d ? q_ptr[static_cast<std::int64_t>(d) * p.q_d] * p.scale : 0.0f;
  }

  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
  float row_max = -INFINITY;
  float row_sum = 0.0f;

  for (int c0 = 0; c0 < p.cells; c0 += 32) {
    const int c_lane = c0 + lane;
    const float m_lane =
        c_lane < p.cells ? LoadScalar(mask_row_ptr + static_cast<std::int64_t>(c_lane) * p.mask_c)
                         : -INFINITY;
    unsigned active = __ballot_sync(0xffffffffu, isfinite(m_lane));
    while (active != 0U) {
      const int bit = __ffs(static_cast<int>(active)) - 1;
      active &= (active - 1U);
      const int c = c0 + bit;
      const float m_val = __shfl_sync(0xffffffffu, m_lane, bit);

      const KvT* kc = k_head_ptr + static_cast<std::int64_t>(c) * p.k_cell;
      float dot = 0.0f;
      for (int i = 0; i * 32 + lane < p.d; ++i) {
        const int d = i * 32 + lane;
        dot += q_reg[i] * LoadScalar(kc + static_cast<std::int64_t>(d) * p.k_d);
      }
      dot = WarpSum(dot);
      float score = dot + m_val;
      if (has_rel) {
        const int cp = p.cell_pos[static_cast<std::int64_t>(c) * p.cell_pos_stride];
        const std::int64_t dist = static_cast<std::int64_t>(qpos) - static_cast<std::int64_t>(cp);
        if (cp >= 0 && dist >= 0 && dist < p.rel_extent) {
          if (p.rel_proj != nullptr) {
            float rb = 0.0f;
            for (int k = lane; k < p.rel_dim; k += 32) {
              rb += rel_base[static_cast<std::int64_t>(k) * p.rel_dist] *
                    p.rel_proj[dist * p.rel_proj_extent +
                               static_cast<std::int64_t>(k) * p.rel_proj_dim];
            }
            score += WarpSum(rb);
          } else {
            score += rel_base[dist * p.rel_dist];
          }
        }
      }
      if (isfinite(score)) {
        const float new_max = fmaxf(row_max, score);
        const float rescale = row_max == -INFINITY ? 0.0f : expf(row_max - new_max);
        const float prob = expf(score - new_max);
        row_sum = row_sum * rescale + prob;
        row_max = new_max;
        const KvT* vc = v_head_ptr + static_cast<std::int64_t>(c) * p.v_cell;
        for (int i = 0; i * 32 + lane < p.dv; ++i) {
          const int d = i * 32 + lane;
          acc[i] = acc[i] * rescale + prob * LoadScalar(vc + static_cast<std::int64_t>(d) * p.v_d);
        }
      }
    }
  }

  if (p.row_sinks != nullptr) {
    const float sink = p.row_sinks[static_cast<std::int64_t>(head) * p.sink_head +
                                   static_cast<std::int64_t>(row) * p.sink_row];
    const float joined = row_max == -INFINITY ? sink : fmaxf(row_max, sink);
    const float f_acc = row_max == -INFINITY ? 0.0f : expf(row_max - joined);
    row_sum = row_sum * f_acc + expf(sink - joined);
    for (int i = 0; i * 32 + lane < p.dv; ++i) acc[i] *= f_acc;
  }
  const float inv = (row_sum > 0.0f && isfinite(row_sum)) ? (1.0f / row_sum) : 0.0f;
  float* out_ptr = p.out + static_cast<std::int64_t>(row) * p.out_row +
                   static_cast<std::int64_t>(head) * p.out_head;
  for (int i = 0; i * 32 + lane < p.dv; ++i) {
    out_ptr[i * 32 + lane] = acc[i] * inv;
  }
}

template <typename KvT, typename MaskT>
void LaunchDecodeOrGeneric(const KernelArgs& args, bool fast_128, int gqa, cudaStream_t stream) {
  if (fast_128) {
    const dim3 grid(static_cast<unsigned>(args.splits), static_cast<unsigned>(args.heads / gqa),
                    static_cast<unsigned>(args.rows));
    const ggml_cuda_kernel_launch_params lp(grid, dim3(kDecodeWarps * 32), 0, stream);
    switch (gqa) {
      case 4:
        ggml_cuda_kernel_launch(BiasedAttnDecode128Kernel<KvT, MaskT, 4>, lp, args);
        break;
      case 3:
        ggml_cuda_kernel_launch(BiasedAttnDecode128Kernel<KvT, MaskT, 3>, lp, args);
        break;
      case 2:
        ggml_cuda_kernel_launch(BiasedAttnDecode128Kernel<KvT, MaskT, 2>, lp, args);
        break;
      default:
        ggml_cuda_kernel_launch(BiasedAttnDecode128Kernel<KvT, MaskT, 1>, lp, args);
        break;
    }
    if (args.splits > 1) {
      const dim3 cgrid(static_cast<unsigned>(args.heads), static_cast<unsigned>(args.rows), 1);
      const ggml_cuda_kernel_launch_params cp(cgrid, dim3(32), 0, stream);
      ggml_cuda_kernel_launch(BiasedAttnCombine128Kernel, cp, args);
    }
  } else {
    const dim3 grid(static_cast<unsigned>(args.heads), static_cast<unsigned>(args.rows), 1);
    BiasedAttnGenericKernel<KvT, MaskT><<<grid, 32, 0, stream>>>(args);
  }
}

constexpr int kMaxBiasedOwners = 4;

struct OwnerKernelArgs {
  const float* q[kMaxBiasedOwners] = {};
  const void* k[kMaxBiasedOwners] = {};
  const void* v[kMaxBiasedOwners] = {};
  const void* mask[kMaxBiasedOwners] = {};
  const float* rel_table[kMaxBiasedOwners] = {};
  const std::int32_t* q_pos[kMaxBiasedOwners] = {};
  const std::int32_t* cell_pos[kMaxBiasedOwners] = {};
  const float* row_sinks[kMaxBiasedOwners] = {};
  const float* rel_proj = nullptr;
  float* out = nullptr;
  float* partials = nullptr;
  std::int64_t q_row[kMaxBiasedOwners] = {};
  std::int64_t q_head[kMaxBiasedOwners] = {};
  std::int64_t k_cell[kMaxBiasedOwners] = {};
  std::int64_t k_head[kMaxBiasedOwners] = {};
  std::int64_t v_cell[kMaxBiasedOwners] = {};
  std::int64_t v_head[kMaxBiasedOwners] = {};
  std::int64_t mask_row[kMaxBiasedOwners] = {};
  std::int64_t rel_dist[kMaxBiasedOwners] = {};
  std::int64_t rel_head[kMaxBiasedOwners] = {};
  std::int64_t rel_row[kMaxBiasedOwners] = {};
  std::int64_t q_pos_stride[kMaxBiasedOwners] = {};
  std::int64_t cell_pos_stride[kMaxBiasedOwners] = {};
  std::int64_t sink_head[kMaxBiasedOwners] = {};
  std::int64_t sink_row[kMaxBiasedOwners] = {};
  std::int64_t partial_slot_base[kMaxBiasedOwners] = {};
  std::int64_t rel_proj_dim = 0;
  std::int64_t rel_proj_extent = 0;
  std::int64_t out_head = 0;
  std::int64_t out_row = 0;
  int cells[kMaxBiasedOwners] = {};
  int splits[kMaxBiasedOwners] = {};
  int owners = 0;
  int seg_rows = 0;
  int heads = 0;
  int kv_heads = 0;
  int rel_extent = 0;
  int rel_dim = 0;
  float scale = 1.0f;
};

template <typename KvT, typename MaskT, int kGqa>
__global__ void __launch_bounds__(kDecodeWarps * 32)
    BiasedAttnOwnerDecode128Kernel(const __grid_constant__ OwnerKernelArgs p) {
  ggml_cuda_pdl_sync();
  const int split = static_cast<int>(blockIdx.x);
  const int group_idx = static_cast<int>(blockIdx.y);
  const int head0 = group_idx * kGqa;
  const int global_row = static_cast<int>(blockIdx.z);
  const int o = global_row / p.seg_rows;
  const int row = global_row - o * p.seg_rows;
  const int o_splits = p.splits[o];
  if (split >= o_splits) {
    ggml_cuda_pdl_lc();
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int kv_head = head0 / (p.heads / p.kv_heads);

  const float* q_base = p.q[o];
  const std::int64_t q_row_s = p.q_row[o];
  const std::int64_t q_head_s = p.q_head[o];
  float4 q4[kGqa];
#pragma unroll
  for (int g = 0; g < kGqa; ++g) {
    const float* q_ptr = q_base + static_cast<std::int64_t>(row) * q_row_s +
                         static_cast<std::int64_t>(head0 + g) * q_head_s;
    float4 v = reinterpret_cast<const float4*>(q_ptr)[lane];
    v.x *= p.scale;
    v.y *= p.scale;
    v.z *= p.scale;
    v.w *= p.scale;
    q4[g] = v;
  }

  const std::int64_t k_cell_s = p.k_cell[o];
  const std::int64_t v_cell_s = p.v_cell[o];
  const auto* k_head_ptr =
      static_cast<const KvT*>(p.k[o]) + static_cast<std::int64_t>(kv_head) * p.k_head[o];
  const auto* v_head_ptr =
      static_cast<const KvT*>(p.v[o]) + static_cast<std::int64_t>(kv_head) * p.v_head[o];
  const auto* mask_row_ptr =
      static_cast<const MaskT*>(p.mask[o]) + static_cast<std::int64_t>(row) * p.mask_row[o];

  const float* rel_table_o = p.rel_table[o];
  const bool has_rel = rel_table_o != nullptr;
  const bool has_rel_proj = p.rel_proj != nullptr;
  const std::int64_t rel_dist_s = p.rel_dist[o];
  const std::int64_t rel_head_s = p.rel_head[o];
  const std::int64_t rel_row_s = p.rel_row[o];
  const std::int32_t* cell_pos_o = p.cell_pos[o];
  const std::int64_t cell_pos_stride_s = p.cell_pos_stride[o];
  const int qpos = has_rel ? p.q_pos[o][static_cast<std::int64_t>(row) * p.q_pos_stride[o]] : 0;
  const float* rel_base[kGqa];
  float rel_s[kGqa];
#pragma unroll
  for (int g = 0; g < kGqa; ++g) {
    rel_base[g] = has_rel ? rel_table_o + static_cast<std::int64_t>(head0 + g) * rel_head_s +
                                static_cast<std::int64_t>(row) * rel_row_s
                          : nullptr;
    rel_s[g] = (has_rel && has_rel_proj && p.rel_dim <= 32 && lane < p.rel_dim)
                   ? rel_base[g][static_cast<std::int64_t>(lane) * rel_dist_s]
                   : 0.0f;
  }

  const int o_cells = p.cells[o];
  const int c_start = static_cast<int>((static_cast<std::int64_t>(o_cells) * split) / o_splits);
  const int c_end = static_cast<int>((static_cast<std::int64_t>(o_cells) * (split + 1)) / o_splits);

  float row_max[kGqa];
  float row_sum[kGqa];
  float4 acc[kGqa];
#pragma unroll
  for (int g = 0; g < kGqa; ++g) {
    row_max[g] = -INFINITY;
    row_sum[g] = 0.0f;
    acc[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  auto accum_no_rel = [&](const float4 k4, const float4 v4, const float m_val) {
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
      float dot = q4[g].x * k4.x + q4[g].y * k4.y + q4[g].z * k4.z + q4[g].w * k4.w;
      dot = WarpSum(dot);
      const float score = dot + m_val;
      if (isfinite(score)) {
        if (score > row_max[g]) {
          const float rescale = row_max[g] == -INFINITY ? 0.0f : __expf(row_max[g] - score);
          row_max[g] = score;
          row_sum[g] = row_sum[g] * rescale + 1.0f;
          acc[g].x = acc[g].x * rescale + v4.x;
          acc[g].y = acc[g].y * rescale + v4.y;
          acc[g].z = acc[g].z * rescale + v4.z;
          acc[g].w = acc[g].w * rescale + v4.w;
        } else {
          const float prob = __expf(score - row_max[g]);
          row_sum[g] += prob;
          acc[g].x += prob * v4.x;
          acc[g].y += prob * v4.y;
          acc[g].z += prob * v4.z;
          acc[g].w += prob * v4.w;
        }
      }
    }
  };

  auto accum_with_rel = [&](const float4 k4, const float4 v4, const float m_val, const bool in_rel,
                            const std::int64_t dist) {
    float rp_lane = 0.0f;
    if (in_rel && has_rel_proj && p.rel_dim <= 32 && lane < p.rel_dim) {
      rp_lane = __ldg(p.rel_proj + dist * p.rel_proj_extent +
                      static_cast<std::int64_t>(lane) * p.rel_proj_dim);
    }
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
      float dot = q4[g].x * k4.x + q4[g].y * k4.y + q4[g].z * k4.z + q4[g].w * k4.w;
      if (in_rel && has_rel_proj) {
        if (p.rel_dim <= 32) {
          dot += rel_s[g] * rp_lane;
        } else {
          for (int k = lane; k < p.rel_dim; k += 32) {
            dot += rel_base[g][static_cast<std::int64_t>(k) * rel_dist_s] *
                   __ldg(p.rel_proj + dist * p.rel_proj_extent +
                         static_cast<std::int64_t>(k) * p.rel_proj_dim);
          }
        }
      }
      dot = WarpSum(dot);
      float score = dot + m_val;
      if (in_rel && !has_rel_proj) score += rel_base[g][dist * rel_dist_s];
      if (isfinite(score)) {
        if (score > row_max[g]) {
          const float rescale = row_max[g] == -INFINITY ? 0.0f : __expf(row_max[g] - score);
          row_max[g] = score;
          row_sum[g] = row_sum[g] * rescale + 1.0f;
          acc[g].x = acc[g].x * rescale + v4.x;
          acc[g].y = acc[g].y * rescale + v4.y;
          acc[g].z = acc[g].z * rescale + v4.z;
          acc[g].w = acc[g].w * rescale + v4.w;
        } else {
          const float prob = __expf(score - row_max[g]);
          row_sum[g] += prob;
          acc[g].x += prob * v4.x;
          acc[g].y += prob * v4.y;
          acc[g].z += prob * v4.z;
          acc[g].w += prob * v4.w;
        }
      }
    }
  };

  for (int c0 = c_start + warp * 32; c0 < c_end; c0 += kDecodeWarps * 32) {
    const int c_lane = c0 + lane;
    const float m_lane = c_lane < c_end ? LoadScalar(mask_row_ptr + c_lane) : -INFINITY;
    unsigned active = __ballot_sync(0xffffffffu, isfinite(m_lane));
    if (active == 0U) continue;

    int cp_lane = -1;
    unsigned rel_mask = 0U;
    if (has_rel) {
      cp_lane =
          c_lane < c_end ? cell_pos_o[static_cast<std::int64_t>(c_lane) * cell_pos_stride_s] : -1;
      const std::int64_t d_lane =
          static_cast<std::int64_t>(qpos) - static_cast<std::int64_t>(cp_lane);
      rel_mask = __ballot_sync(0xffffffffu, cp_lane >= 0 && d_lane >= 0 && d_lane < p.rel_extent);
    }

    if (~active == 0U && rel_mask == 0U) {
      float4 k4_cur = LoadVec4(k_head_ptr + static_cast<std::int64_t>(c0) * k_cell_s, lane);
      float4 v4_cur = LoadVec4(v_head_ptr + static_cast<std::int64_t>(c0) * v_cell_s, lane);
      for (int bit = 0; bit < 32; ++bit) {
        const float m_val = __shfl_sync(0xffffffffu, m_lane, bit);
        float4 k4_nxt;
        float4 v4_nxt;
        if (bit + 1 < 32) {
          k4_nxt = LoadVec4(k_head_ptr + static_cast<std::int64_t>(c0 + bit + 1) * k_cell_s, lane);
          v4_nxt = LoadVec4(v_head_ptr + static_cast<std::int64_t>(c0 + bit + 1) * v_cell_s, lane);
        }
        accum_no_rel(k4_cur, v4_cur, m_val);
        if (bit + 1 < 32) {
          k4_cur = k4_nxt;
          v4_cur = v4_nxt;
        }
      }
    } else if (~active == 0U) {
      float4 k4_cur = LoadVec4(k_head_ptr + static_cast<std::int64_t>(c0) * k_cell_s, lane);
      float4 v4_cur = LoadVec4(v_head_ptr + static_cast<std::int64_t>(c0) * v_cell_s, lane);
      for (int bit = 0; bit < 32; ++bit) {
        const float m_val = __shfl_sync(0xffffffffu, m_lane, bit);
        const bool in_rel = ((rel_mask >> bit) & 1U) != 0U;
        const std::int64_t dist =
            in_rel ? (static_cast<std::int64_t>(qpos) -
                      static_cast<std::int64_t>(__shfl_sync(0xffffffffu, cp_lane, bit)))
                   : -1;
        float4 k4_nxt;
        float4 v4_nxt;
        if (bit + 1 < 32) {
          k4_nxt = LoadVec4(k_head_ptr + static_cast<std::int64_t>(c0 + bit + 1) * k_cell_s, lane);
          v4_nxt = LoadVec4(v_head_ptr + static_cast<std::int64_t>(c0 + bit + 1) * v_cell_s, lane);
        }
        accum_with_rel(k4_cur, v4_cur, m_val, in_rel, dist);
        if (bit + 1 < 32) {
          k4_cur = k4_nxt;
          v4_cur = v4_nxt;
        }
      }
    } else {
      while (active != 0U) {
        const int bit = __ffs(static_cast<int>(active)) - 1;
        active &= (active - 1U);
        const int c = c0 + bit;
        const float m_val = __shfl_sync(0xffffffffu, m_lane, bit);
        const float4 k4 = LoadVec4(k_head_ptr + static_cast<std::int64_t>(c) * k_cell_s, lane);
        const float4 v4 = LoadVec4(v_head_ptr + static_cast<std::int64_t>(c) * v_cell_s, lane);
        const bool in_rel = ((rel_mask >> bit) & 1U) != 0U;
        const std::int64_t dist =
            in_rel ? (static_cast<std::int64_t>(qpos) -
                      static_cast<std::int64_t>(__shfl_sync(0xffffffffu, cp_lane, bit)))
                   : -1;
        if (in_rel) {
          accum_with_rel(k4, v4, m_val, true, dist);
        } else {
          accum_no_rel(k4, v4, m_val);
        }
      }
    }
  }

  __shared__ float s_max[kDecodeWarps][kGqa];
  __shared__ float s_sum[kDecodeWarps][kGqa];
  __shared__ float4 s_acc[kDecodeWarps][kGqa][32];

#pragma unroll
  for (int g = 0; g < kGqa; ++g) {
    if (lane == 0) {
      s_max[warp][g] = row_max[g];
      s_sum[warp][g] = row_sum[g];
    }
    s_acc[warp][g][lane] = acc[g];
  }
  __syncthreads();

  if (warp != 0) return;

  const float* row_sinks_o = p.row_sinks[o];
  const std::int64_t sink_head_s = p.sink_head[o];
  const std::int64_t sink_row_s = p.sink_row[o];
  const std::int64_t partial_base = p.partial_slot_base[o];

#pragma unroll
  for (int g = 0; g < kGqa; ++g) {
    const int head = head0 + g;
    float gmax = -INFINITY;
#pragma unroll
    for (int w = 0; w < kDecodeWarps; ++w) gmax = fmaxf(gmax, s_max[w][g]);

    float gsum = 0.0f;
    float4 gacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int w = 0; w < kDecodeWarps; ++w) {
      if (s_max[w][g] > -INFINITY) {
        const float f = __expf(s_max[w][g] - gmax);
        gsum += s_sum[w][g] * f;
        const float4 a = s_acc[w][g][lane];
        gacc.x += a.x * f;
        gacc.y += a.y * f;
        gacc.z += a.z * f;
        gacc.w += a.w * f;
      }
    }

    if (o_splits == 1) {
      if (row_sinks_o != nullptr) {
        const float sink = row_sinks_o[static_cast<std::int64_t>(head) * sink_head_s +
                                       static_cast<std::int64_t>(row) * sink_row_s];
        const float joined = gmax == -INFINITY ? sink : fmaxf(gmax, sink);
        const float f_acc = gmax == -INFINITY ? 0.0f : __expf(gmax - joined);
        gsum = gsum * f_acc + __expf(sink - joined);
        gacc.x *= f_acc;
        gacc.y *= f_acc;
        gacc.z *= f_acc;
        gacc.w *= f_acc;
      }
      if (g == kGqa - 1) ggml_cuda_pdl_lc();
      const float inv = (gsum > 0.0f && isfinite(gsum)) ? (1.0f / gsum) : 0.0f;
      float* out_ptr = p.out + static_cast<std::int64_t>(global_row) * p.out_row +
                       static_cast<std::int64_t>(head) * p.out_head;
      reinterpret_cast<float4*>(out_ptr)[lane] =
          make_float4(gacc.x * inv, gacc.y * inv, gacc.z * inv, gacc.w * inv);
    } else {
      if (g == kGqa - 1) ggml_cuda_pdl_lc();
      const std::int64_t slot =
          partial_base + (static_cast<std::int64_t>(row) * p.heads + head) * o_splits + split;
      float* dst = p.partials + slot * kPartialStride;
      reinterpret_cast<float4*>(dst)[lane] = gacc;
      if (lane == 0) {
        dst[kPartialMaxOffset] = gmax;
        dst[kPartialSumOffset] = gsum;
      }
    }
  }
}

__global__ void __launch_bounds__(32)
    BiasedAttnOwnerCombine128Kernel(const __grid_constant__ OwnerKernelArgs p) {
  ggml_cuda_pdl_sync();
  const int head = static_cast<int>(blockIdx.x);
  const int global_row = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int o = global_row / p.seg_rows;
  const int row = global_row - o * p.seg_rows;
  const int o_splits = p.splits[o];
  if (o_splits <= 1) {
    ggml_cuda_pdl_lc();
    return;
  }
  const std::int64_t base_slot =
      p.partial_slot_base[o] + (static_cast<std::int64_t>(row) * p.heads + head) * o_splits;

  float gmax = -INFINITY;
  for (int s = 0; s < o_splits; ++s) {
    gmax = fmaxf(gmax, p.partials[(base_slot + s) * kPartialStride + kPartialMaxOffset]);
  }
  float gsum = 0.0f;
  float4 gacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int s = 0; s < o_splits; ++s) {
    const float* src = p.partials + (base_slot + s) * kPartialStride;
    const float smax = src[kPartialMaxOffset];
    if (smax > -INFINITY) {
      const float f = __expf(smax - gmax);
      gsum += src[kPartialSumOffset] * f;
      const float4 a = reinterpret_cast<const float4*>(src)[lane];
      gacc.x += a.x * f;
      gacc.y += a.y * f;
      gacc.z += a.z * f;
      gacc.w += a.w * f;
    }
  }
  if (p.row_sinks[o] != nullptr) {
    const float sink = p.row_sinks[o][static_cast<std::int64_t>(head) * p.sink_head[o] +
                                      static_cast<std::int64_t>(row) * p.sink_row[o]];
    const float joined = gmax == -INFINITY ? sink : fmaxf(gmax, sink);
    const float f_acc = gmax == -INFINITY ? 0.0f : __expf(gmax - joined);
    gsum = gsum * f_acc + __expf(sink - joined);
    gacc.x *= f_acc;
    gacc.y *= f_acc;
    gacc.z *= f_acc;
    gacc.w *= f_acc;
  }
  ggml_cuda_pdl_lc();
  const float inv = (gsum > 0.0f && isfinite(gsum)) ? (1.0f / gsum) : 0.0f;
  float* out_ptr = p.out + static_cast<std::int64_t>(global_row) * p.out_row +
                   static_cast<std::int64_t>(head) * p.out_head;
  reinterpret_cast<float4*>(out_ptr)[lane] =
      make_float4(gacc.x * inv, gacc.y * inv, gacc.z * inv, gacc.w * inv);
}

template <typename KvT, typename MaskT>
void LaunchOwnerDecode(const OwnerKernelArgs& args, int max_splits, int gqa, cudaStream_t stream) {
  const int total_rows = args.owners * args.seg_rows;
  const dim3 grid(static_cast<unsigned>(max_splits), static_cast<unsigned>(args.heads / gqa),
                  static_cast<unsigned>(total_rows));
  const ggml_cuda_kernel_launch_params lp(grid, dim3(kDecodeWarps * 32), 0, stream);
  switch (gqa) {
    case 4:
      ggml_cuda_kernel_launch(BiasedAttnOwnerDecode128Kernel<KvT, MaskT, 4>, lp, args);
      break;
    case 3:
      ggml_cuda_kernel_launch(BiasedAttnOwnerDecode128Kernel<KvT, MaskT, 3>, lp, args);
      break;
    case 2:
      ggml_cuda_kernel_launch(BiasedAttnOwnerDecode128Kernel<KvT, MaskT, 2>, lp, args);
      break;
    default:
      ggml_cuda_kernel_launch(BiasedAttnOwnerDecode128Kernel<KvT, MaskT, 1>, lp, args);
      break;
  }
  if (max_splits > 1) {
    const dim3 cgrid(static_cast<unsigned>(args.heads), static_cast<unsigned>(total_rows), 1);
    const ggml_cuda_kernel_launch_params cp(cgrid, dim3(32), 0, stream);
    ggml_cuda_kernel_launch(BiasedAttnOwnerCombine128Kernel, cp, args);
  }
}

struct OwnerBiasedChain {
  int owners = 0;
  const ggml_tensor* want[kMaxBiasedOwners] = {};
  const ggml_tensor* out = nullptr;
};

OwnerBiasedChain ExtractOwnerBiasedChain(std::span<const ggml_tensor* const> nodes) {
  OwnerBiasedChain chain;
  chain.owners = static_cast<int>((nodes.size() + 1) / 2);
  chain.out = nodes.back();
  const ggml_tensor* cur = chain.out;
  for (int o = chain.owners - 1; o >= 1; --o) {
    chain.want[o] = cur->src[1]->src[0];
    cur = cur->src[0];
  }
  chain.want[0] = cur->src[0];
  return chain;
}

}  // namespace

std::expected<std::uint64_t, KernelFailure> PlanBiasedAttn(const LaunchContext& launch,
                                                           const ggml_tensor* node) {
  if (auto checked = CheckBiasedAttn(node); !checked) return std::unexpected(checked.error());
  if (auto tile = Fa2BiasedTile(launch.device(), node)) {
    static PerDeviceOnce raised[4];
    const int head = static_cast<int>(node->src[0]->ne[0]);
    const int cc = Capability(launch.device());
    const int slot = head == 64 ? 0 : head == 96 ? 1 : head == 128 ? 2 : 3;
    if (!raised[slot].Ensure(launch.device(), [&] { return fa2::PrepareBiased(head, cc); })) {
      return detail::Rejected("FA2 biased prefill shared memory limit");
    }
    return Align256(static_cast<std::uint64_t>(fa2::TileClassBytes(
        *tile, static_cast<int>(node->src[0]->ne[1]), static_cast<int>(node->src[1]->ne[1]), 1)));
  }
  const int splits = DecodeSplits(launch.device(), node);
  if (splits <= 1) return 0;
  const std::uint64_t rows = static_cast<std::uint64_t>(node->src[0]->ne[1]);
  const std::uint64_t heads = static_cast<std::uint64_t>(node->src[0]->ne[2]);
  return Align256(static_cast<std::uint64_t>(splits) * rows * heads *
                  static_cast<std::uint64_t>(kPartialStride) * sizeof(float));
}

std::optional<ScopedKey> BiasedAttnScoped(const LaunchContext& launch, const ggml_tensor* node) {
  if (!CheckBiasedAttn(node)) return std::nullopt;
  auto tile = Fa2BiasedTile(launch.device(), node);
  if (!tile) return std::nullopt;
  const ggml_tensor* mask = node->src[3];
  const int rows = static_cast<int>(node->src[0]->ne[1]);
  const int cells = static_cast<int>(node->src[1]->ne[1]);
  return ScopedKey{
      .source = mask->view_src != nullptr ? mask->view_src : mask,
      .shape = {static_cast<std::int64_t>(mask->view_src != nullptr ? mask->view_offs : 0),
                static_cast<std::int64_t>(mask->nb[1]), rows, cells, tile->block_m, tile->block_n,
                1, 0},
      .bytes = fa2::TileClassBytes(*tile, rows, cells, 1)};
}

std::expected<void, KernelFailure> RunBiasedAttn(LaunchContext& launch, ggml_tensor* node) {
  auto scratch = PlanBiasedAttn(launch, node);
  if (!scratch) return std::unexpected(scratch.error());
  const auto tile = Fa2BiasedTile(launch.device(), node);
  const LaunchContext::Scoped scoped = tile ? launch.scoped() : LaunchContext::Scoped{};
  if (scoped.bytes != 0) {
    auto key = BiasedAttnScoped(launch, node);
    if (!key || key->bytes != scoped.bytes) {
      return detail::Rejected("the step-scoped mask classification is not this biased node's");
    }
  }
  const std::uint64_t pool = scoped.bytes != 0 ? 0 : *scratch;
  const bool use_fa2 = tile.has_value();
  const bool fast_128 = !use_fa2 && FastDecode128(node);
  const int gqa = fast_128 ? DecodeGqaGroup(node) : 1;
  const int splits = use_fa2 ? 1 : DecodeSplits(launch.device(), node);

  return launch.Run(base::Bytes(pool), [node, bytes = pool, scoped, use_fa2, fast_128, gqa,
                                        splits](ggml_backend_cuda_context& context) {
    const BiasedTensors b = Unpack(node);
    if (use_fa2) {
      ggml_cuda_pool_alloc<std::uint8_t> classes(context.pool());
      if (scoped.bytes == 0) classes.alloc(bytes);
      fa2::Args args;
      args.q = static_cast<const float*>(b.q->data);
      args.k = b.k->data;
      args.v = b.v->data;
      args.mask = b.mask->data;
      args.o = static_cast<float*>(node->data);
      args.classes =
          scoped.bytes != 0
              ? reinterpret_cast<std::uint32_t*>(static_cast<std::uintptr_t>(scoped.address))
              : reinterpret_cast<std::uint32_t*>(classes.get());
      args.classes_ready = scoped.bytes != 0 && scoped.ready;
      args.q_row = static_cast<std::int64_t>(b.q->nb[1] / sizeof(float));
      args.q_head = static_cast<std::int64_t>(b.q->nb[2] / sizeof(float));
      args.k_row = static_cast<std::int64_t>(b.k->nb[1] / sizeof(half));
      args.k_head = static_cast<std::int64_t>(b.k->nb[2] / sizeof(half));
      args.v_row = static_cast<std::int64_t>(b.v->nb[1] / sizeof(half));
      args.v_head = static_cast<std::int64_t>(b.v->nb[2] / sizeof(half));
      args.mask_row = static_cast<std::int64_t>(b.mask->nb[1] / sizeof(half));
      args.o_head = static_cast<std::int64_t>(node->nb[1] / sizeof(float));
      args.o_row = static_cast<std::int64_t>(node->nb[2] / sizeof(float));
      args.images = 1;
      args.rows = static_cast<int>(b.q->ne[1]);
      args.cells = static_cast<int>(b.k->ne[1]);
      args.heads = static_cast<int>(b.q->ne[2]);
      args.kv_heads = static_cast<int>(b.k->ne[2]);
      args.scale = b.scale;
      if (b.rel_table != nullptr) {
        args.rel_table = static_cast<const float*>(b.rel_table->data);
        args.q_pos = static_cast<const std::int32_t*>(b.q_pos->data);
        args.cell_pos = static_cast<const std::int32_t*>(b.cell_pos->data);
        args.rel_dist = static_cast<std::int64_t>(b.rel_table->nb[0] / sizeof(float));
        args.rel_head = static_cast<std::int64_t>(b.rel_table->nb[1] / sizeof(float));
        args.rel_row = static_cast<std::int64_t>(b.rel_table->nb[2] / sizeof(float));
        args.q_pos_stride = static_cast<std::int64_t>(b.q_pos->nb[0] / sizeof(std::int32_t));
        args.cell_pos_stride = static_cast<std::int64_t>(b.cell_pos->nb[0] / sizeof(std::int32_t));
        if (b.rel_proj != nullptr) {
          args.rel_proj = static_cast<const float*>(b.rel_proj->data);
          args.rel_dim = static_cast<int>(b.rel_proj->ne[0]);
          args.rel_extent = static_cast<int>(b.rel_proj->ne[1]);
          args.rel_proj_dim = static_cast<std::int64_t>(b.rel_proj->nb[0] / sizeof(float));
          args.rel_proj_extent = static_cast<std::int64_t>(b.rel_proj->nb[1] / sizeof(float));
        } else {
          args.rel_extent = static_cast<int>(b.rel_table->ne[0]);
        }
      }
      if (b.row_sinks != nullptr) {
        args.row_sinks = static_cast<const float*>(b.row_sinks->data);
        args.row_sinks_head = static_cast<std::int64_t>(b.row_sinks->nb[0] / sizeof(float));
        args.row_sinks_row = static_cast<std::int64_t>(b.row_sinks->nb[1] / sizeof(float));
      }
      const bool queued =
          fa2::LaunchBiased(args, static_cast<int>(b.q->ne[0]), Capability(context.device),
                            ggml_cuda_info().devices[context.device].nsm, context.stream());
      GGML_ASSERT(queued);
      CUDA_CHECK(cudaGetLastError());
      return;
    }

    ggml_cuda_pool_alloc<std::uint8_t> partials(context.pool());
    if (splits > 1) partials.alloc(bytes);

    const std::size_t kv_sz = b.k->type == GGML_TYPE_F16 ? sizeof(half) : sizeof(float);
    const std::size_t m_sz = b.mask->type == GGML_TYPE_F16 ? sizeof(half) : sizeof(float);
    KernelArgs args;
    args.q = static_cast<const float*>(b.q->data);
    args.k = b.k->data;
    args.v = b.v->data;
    args.mask = b.mask->data;
    args.out = static_cast<float*>(node->data);
    args.partials = splits > 1 ? reinterpret_cast<float*>(partials.get()) : nullptr;
    args.q_d = static_cast<std::int64_t>(b.q->nb[0] / sizeof(float));
    args.q_row = static_cast<std::int64_t>(b.q->nb[1] / sizeof(float));
    args.q_head = static_cast<std::int64_t>(b.q->nb[2] / sizeof(float));
    args.k_d = static_cast<std::int64_t>(b.k->nb[0] / kv_sz);
    args.k_cell = static_cast<std::int64_t>(b.k->nb[1] / kv_sz);
    args.k_head = static_cast<std::int64_t>(b.k->nb[2] / kv_sz);
    args.v_d = static_cast<std::int64_t>(b.v->nb[0] / kv_sz);
    args.v_cell = static_cast<std::int64_t>(b.v->nb[1] / kv_sz);
    args.v_head = static_cast<std::int64_t>(b.v->nb[2] / kv_sz);
    args.mask_c = static_cast<std::int64_t>(b.mask->nb[0] / m_sz);
    args.mask_row = static_cast<std::int64_t>(b.mask->nb[1] / m_sz);
    args.out_head = static_cast<std::int64_t>(node->nb[1] / sizeof(float));
    args.out_row = static_cast<std::int64_t>(node->nb[2] / sizeof(float));
    args.d = static_cast<int>(b.q->ne[0]);
    args.dv = static_cast<int>(b.v->ne[0]);
    args.rows = static_cast<int>(b.q->ne[1]);
    args.cells = static_cast<int>(b.k->ne[1]);
    args.heads = static_cast<int>(b.q->ne[2]);
    args.kv_heads = static_cast<int>(b.k->ne[2]);
    args.splits = splits;
    args.scale = b.scale;
    if (b.rel_table != nullptr) {
      args.rel_table = static_cast<const float*>(b.rel_table->data);
      args.q_pos = static_cast<const std::int32_t*>(b.q_pos->data);
      args.cell_pos = static_cast<const std::int32_t*>(b.cell_pos->data);
      args.rel_dist = static_cast<std::int64_t>(b.rel_table->nb[0] / sizeof(float));
      args.rel_head = static_cast<std::int64_t>(b.rel_table->nb[1] / sizeof(float));
      args.rel_row = static_cast<std::int64_t>(b.rel_table->nb[2] / sizeof(float));
      args.q_pos_stride = static_cast<std::int64_t>(b.q_pos->nb[0] / sizeof(std::int32_t));
      args.cell_pos_stride = static_cast<std::int64_t>(b.cell_pos->nb[0] / sizeof(std::int32_t));
      if (b.rel_proj != nullptr) {
        args.rel_proj = static_cast<const float*>(b.rel_proj->data);
        args.rel_dim = static_cast<int>(b.rel_proj->ne[0]);
        args.rel_extent = static_cast<int>(b.rel_proj->ne[1]);
        args.rel_proj_dim = static_cast<std::int64_t>(b.rel_proj->nb[0] / sizeof(float));
        args.rel_proj_extent = static_cast<std::int64_t>(b.rel_proj->nb[1] / sizeof(float));
      } else {
        args.rel_extent = static_cast<int>(b.rel_table->ne[0]);
      }
    }
    if (b.row_sinks != nullptr) {
      args.row_sinks = static_cast<const float*>(b.row_sinks->data);
      args.sink_head = static_cast<std::int64_t>(b.row_sinks->nb[0] / sizeof(float));
      args.sink_row = static_cast<std::int64_t>(b.row_sinks->nb[1] / sizeof(float));
    }

    const bool kv_f16 = b.k->type == GGML_TYPE_F16;
    const bool m_f16 = b.mask->type == GGML_TYPE_F16;
    if (kv_f16 && m_f16) {
      LaunchDecodeOrGeneric<half, half>(args, fast_128, gqa, context.stream());
    } else if (kv_f16 && !m_f16) {
      LaunchDecodeOrGeneric<half, float>(args, fast_128, gqa, context.stream());
    } else if (!kv_f16 && m_f16) {
      LaunchDecodeOrGeneric<float, half>(args, fast_128, gqa, context.stream());
    } else {
      LaunchDecodeOrGeneric<float, float>(args, fast_128, gqa, context.stream());
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<std::uint64_t, KernelFailure> PlanOwnerBiasedAttn(
    const LaunchContext& launch, std::span<const ggml_tensor* const> nodes) {
  if (auto checked = CheckOwnerBiasedAttn(nodes); !checked) {
    return std::unexpected(checked.error());
  }
  const OwnerBiasedChain chain = ExtractOwnerBiasedChain(nodes);
  std::uint64_t total_slots = 0;
  for (int o = 0; o < chain.owners; ++o) {
    const int s = DecodeSplits(launch.device(), chain.want[o]);
    if (s > 1) {
      total_slots += static_cast<std::uint64_t>(s) *
                     static_cast<std::uint64_t>(chain.want[o]->src[0]->ne[1]) *
                     static_cast<std::uint64_t>(chain.want[o]->src[0]->ne[2]);
    }
  }
  if (total_slots == 0) return 0;
  return Align256(total_slots * static_cast<std::uint64_t>(kPartialStride) * sizeof(float));
}

std::expected<void, KernelFailure> RunOwnerBiasedAttn(LaunchContext& launch,
                                                      std::span<ggml_tensor* const> nodes) {
  const std::span<const ggml_tensor* const> const_nodes(nodes.data(), nodes.size());
  auto scratch = PlanOwnerBiasedAttn(launch, const_nodes);
  if (!scratch) return std::unexpected(scratch.error());
  const OwnerBiasedChain chain = ExtractOwnerBiasedChain(const_nodes);
  const int gqa = DecodeGqaGroup(chain.want[0]);

  std::array<int, kMaxBiasedOwners> splits{};
  std::array<std::int64_t, kMaxBiasedOwners> slot_base{};
  int max_splits = 1;
  std::int64_t cursor = 0;
  for (int o = 0; o < chain.owners; ++o) {
    const int s = DecodeSplits(launch.device(), chain.want[o]);
    const auto oi = static_cast<std::size_t>(o);
    splits[oi] = s;
    max_splits = std::max(max_splits, s);
    slot_base[oi] = cursor;
    if (s > 1) {
      cursor += static_cast<std::int64_t>(s) * chain.want[o]->src[0]->ne[1] *
                chain.want[o]->src[0]->ne[2];
    }
  }

  ggml_tensor* out = nodes.back();
  const std::uint64_t bytes = *scratch;
  return launch.Run(base::Bytes(bytes), [chain, out, bytes, gqa, max_splits, splits,
                                         slot_base](ggml_backend_cuda_context& context) {
    ggml_cuda_pool_alloc<std::uint8_t> partials(context.pool());
    if (max_splits > 1) partials.alloc(bytes);

    const BiasedTensors b0 = Unpack(chain.want[0]);
    const std::size_t kv_sz = b0.k->type == GGML_TYPE_F16 ? sizeof(half) : sizeof(float);
    const std::size_t m_sz = b0.mask->type == GGML_TYPE_F16 ? sizeof(half) : sizeof(float);

    OwnerKernelArgs args;
    args.out = static_cast<float*>(out->data);
    args.partials = max_splits > 1 ? reinterpret_cast<float*>(partials.get()) : nullptr;
    args.out_head = kDecodeDim;
    args.out_row = static_cast<std::int64_t>(out->nb[1] / sizeof(float));
    args.owners = chain.owners;
    args.seg_rows = static_cast<int>(b0.q->ne[1]);
    args.heads = static_cast<int>(b0.q->ne[2]);
    args.kv_heads = static_cast<int>(b0.k->ne[2]);
    args.scale = b0.scale;
    if (b0.rel_proj != nullptr) {
      args.rel_proj = static_cast<const float*>(b0.rel_proj->data);
      args.rel_dim = static_cast<int>(b0.rel_proj->ne[0]);
      args.rel_extent = static_cast<int>(b0.rel_proj->ne[1]);
      args.rel_proj_dim = static_cast<std::int64_t>(b0.rel_proj->nb[0] / sizeof(float));
      args.rel_proj_extent = static_cast<std::int64_t>(b0.rel_proj->nb[1] / sizeof(float));
    } else if (b0.rel_table != nullptr) {
      args.rel_extent = static_cast<int>(b0.rel_table->ne[0]);
    }

    for (int o = 0; o < chain.owners; ++o) {
      const BiasedTensors b = Unpack(chain.want[o]);
      args.q[o] = static_cast<const float*>(b.q->data);
      args.k[o] = b.k->data;
      args.v[o] = b.v->data;
      args.mask[o] = b.mask->data;
      args.q_row[o] = static_cast<std::int64_t>(b.q->nb[1] / sizeof(float));
      args.q_head[o] = static_cast<std::int64_t>(b.q->nb[2] / sizeof(float));
      args.k_cell[o] = static_cast<std::int64_t>(b.k->nb[1] / kv_sz);
      args.k_head[o] = static_cast<std::int64_t>(b.k->nb[2] / kv_sz);
      args.v_cell[o] = static_cast<std::int64_t>(b.v->nb[1] / kv_sz);
      args.v_head[o] = static_cast<std::int64_t>(b.v->nb[2] / kv_sz);
      args.mask_row[o] = static_cast<std::int64_t>(b.mask->nb[1] / m_sz);
      const auto oi = static_cast<std::size_t>(o);
      args.cells[o] = static_cast<int>(b.k->ne[1]);
      args.splits[o] = splits[oi];
      args.partial_slot_base[o] = slot_base[oi];
      if (b.rel_table != nullptr) {
        args.rel_table[o] = static_cast<const float*>(b.rel_table->data);
        args.q_pos[o] = static_cast<const std::int32_t*>(b.q_pos->data);
        args.cell_pos[o] = static_cast<const std::int32_t*>(b.cell_pos->data);
        args.rel_dist[o] = static_cast<std::int64_t>(b.rel_table->nb[0] / sizeof(float));
        args.rel_head[o] = static_cast<std::int64_t>(b.rel_table->nb[1] / sizeof(float));
        args.rel_row[o] = static_cast<std::int64_t>(b.rel_table->nb[2] / sizeof(float));
        args.q_pos_stride[o] = static_cast<std::int64_t>(b.q_pos->nb[0] / sizeof(std::int32_t));
        args.cell_pos_stride[o] =
            static_cast<std::int64_t>(b.cell_pos->nb[0] / sizeof(std::int32_t));
      }
      if (b.row_sinks != nullptr) {
        args.row_sinks[o] = static_cast<const float*>(b.row_sinks->data);
        args.sink_head[o] = static_cast<std::int64_t>(b.row_sinks->nb[0] / sizeof(float));
        args.sink_row[o] = static_cast<std::int64_t>(b.row_sinks->nb[1] / sizeof(float));
      }
    }

    const bool kv_f16 = b0.k->type == GGML_TYPE_F16;
    const bool m_f16 = b0.mask->type == GGML_TYPE_F16;
    if (kv_f16 && m_f16) {
      LaunchOwnerDecode<half, half>(args, max_splits, gqa, context.stream());
    } else if (kv_f16 && !m_f16) {
      LaunchOwnerDecode<half, float>(args, max_splits, gqa, context.stream());
    } else if (!kv_f16 && m_f16) {
      LaunchOwnerDecode<float, half>(args, max_splits, gqa, context.stream());
    } else {
      LaunchOwnerDecode<float, float>(args, max_splits, gqa, context.stream());
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

}  // namespace llmp::kernels::ggml
