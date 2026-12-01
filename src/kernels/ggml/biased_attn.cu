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
//   GQA-grouped 4-warp/CTA online-softmax kernel (sharing K/V/mask/cell_pos/
//   rel_proj loads across up to 9 query heads per KV head) with 32-cell ballot
//   mask skipping (8 cells/warp), log2 exp2f softmax, and split-KV when
//   groups * R < 2 * SMs.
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
constexpr int kDecodeWarps = 4;
constexpr int kCombineWarps = 4;
constexpr int kMaxSplits = 64;
constexpr int kDecodeDim = 128;
constexpr int kActiveScanMaxCells = 16384;
constexpr int kActiveScanMaxChunks = kActiveScanMaxCells / 32;
constexpr float kLog2E = 1.4426950408889634f;

int Capability(int device) { return ggml_cuda_info().devices[device].cc / 10; }

bool PtrAligned(const ggml_tensor* t, std::size_t align) {
  return (reinterpret_cast<std::uintptr_t>(t->data) & (align - 1)) == 0;
}

std::uint64_t Align256(std::uint64_t bytes) { return (bytes + kBlock - 1) / kBlock * kBlock; }

std::uint64_t PartialAccBytes(std::uint64_t total_slots) {
  return Align256(total_slots * static_cast<std::uint64_t>(kDecodeDim) * sizeof(float));
}

std::uint64_t PartialTotalBytes(std::uint64_t total_slots) {
  if (total_slots == 0) return 0;
  return Align256(PartialAccBytes(total_slots) + total_slots * sizeof(float2));
}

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
  if (ratio % 9 == 0) return 9;
  if (ratio % 8 == 0) return 8;
  if (ratio % 6 == 0) return 6;
  if (ratio % 4 == 0) return 4;
  if (ratio % 3 == 0) return 3;
  if (ratio % 2 == 0) return 2;
  return 1;
}

int DecodeSplits(int device, const ggml_tensor* node, int owner_count = 1) {
  if (!FastDecode128(node)) return 1;
  const std::int64_t rows = node->src[0]->ne[1];
  const std::int64_t heads = node->src[0]->ne[2];
  const std::int64_t cells = node->src[1]->ne[1];
  const int gqa = DecodeGqaGroup(node);
  if (cells < 512) return 1;
  const int nsm = ggml_cuda_info().devices[device].nsm;
  const std::int64_t total_groups = rows * (heads / gqa) * owner_count;
  // Long contexts (cells >= 4096) with low-register F16 GQA <= 3 fit 5 CTAs/SM
  // on sm_121a for both solo and multi-owner decode; targeting 5 * nsm puts
  // 20 warps/SM in flight in one full wave.
  const bool fit_5x = cells >= 4096 && gqa <= 3 && node->src[1]->type == GGML_TYPE_F16;
  const std::int64_t target_hi = std::int64_t{fit_5x ? 5 : 4} * nsm;
  if (total_groups >= target_hi) return 1;
  const int want_hi = static_cast<int>((target_hi + total_groups - 1) / total_groups);
  const int want_2x = static_cast<int>((std::int64_t{2} * nsm + total_groups - 1) / total_groups);
  const int want_1x =
      static_cast<int>((static_cast<std::int64_t>(nsm) + total_groups - 1) / total_groups);
  const int max_by_c = static_cast<int>(cells / 32);
  int chosen = max_by_c;
  if (max_by_c >= want_hi) {
    chosen = want_hi;
  } else if (max_by_c >= want_2x) {
    chosen = want_2x;
  } else if (max_by_c >= want_1x) {
    chosen = want_1x;
  }
  return std::max(1, std::min(chosen, kMaxSplits));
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
  float2* partial_ms = nullptr;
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

__device__ __forceinline__ float WarpMax(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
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
struct RawVec4 {
  using type = float4;
};

template <>
struct RawVec4<half> {
  using type = uint2;
};

__device__ __forceinline__ std::uint64_t MakeL2EvictFirstPolicy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  std::uint64_t policy = 0;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
  return policy;
#else
  return 0;
#endif
}

template <typename T>
__device__ __forceinline__ typename RawVec4<T>::type LoadRaw4Stream(const T* base, int lane,
                                                                    std::uint64_t l2_policy) {
  if constexpr (std::is_same_v<T, half>) {
    const uint2* ptr = reinterpret_cast<const uint2*>(base) + lane;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 out;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.b32 {%0, %1}, [%2], %3;"
                 : "=r"(out.x), "=r"(out.y)
                 : "l"(ptr), "l"(l2_policy));
    return out;
#else
    (void)l2_policy;
    return __ldg(ptr);
#endif
  } else {
    const float4* ptr = reinterpret_cast<const float4*>(base) + lane;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float4 out;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4], %5;"
        : "=f"(out.x), "=f"(out.y), "=f"(out.z), "=f"(out.w)
        : "l"(ptr), "l"(l2_policy));
    return out;
#else
    (void)l2_policy;
    return __ldg(ptr);
#endif
  }
}

template <typename T>
__device__ __forceinline__ float4 UnpackVec4(typename RawVec4<T>::type raw) {
  if constexpr (std::is_same_v<T, half>) {
    const half2 lo = *reinterpret_cast<const half2*>(&raw.x);
    const half2 hi = *reinterpret_cast<const half2*>(&raw.y);
    const float2 f0 = __half22float2(lo);
    const float2 f1 = __half22float2(hi);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
  } else {
    return raw;
  }
}

template <int kGqa>
struct DecodeReduceSmem {
  float max_val[kDecodeWarps][kGqa];
  float sum_val[kDecodeWarps][kGqa];
  float4 acc[kDecodeWarps][kGqa][32];
};

template <int kGqa>
union DecodeSmem {
  struct {
    std::uint8_t chunk_active[kActiveScanMaxChunks];
    std::uint8_t warp_all[kDecodeWarps];
    std::uint32_t active_words[kActiveScanMaxChunks / 32];
    int bounds[4];
  } scan;
  struct {
    float4 q[kGqa][32];
    float rel[kGqa][32];
  } qr;
  DecodeReduceSmem<kGqa> red;
};

// Fast GQA-grouped 128-dim online-softmax loop: 4 warps (128 threads) per
// (split, head_group, row). Template-specialized on kRelMode (0 = no relative
// bias, 1 = fast factored rel_proj with rel_dim <= 32, 2 = general rel_table /
// rel_dim > 32) to eliminate dead register pressure. For split-KV, scans the
// mask at 32-cell chunk granularity to exclude leading/trailing and largest
// interior -inf gaps (e.g. wrapped SWA ring slack) so all splits share active
// cells evenly. Each warp processes a contiguous quarter of its split's active
// interval(s) in 32-cell pipelined chunks, prefetching K/V (and rel_proj in
// kRelMode == 1) across cells.
template <typename KvT, typename MaskT, int kGqa, int kRelMode>
__device__ __forceinline__ void Decode128Loop(
    DecodeSmem<kGqa>& smem, const float* q_base, std::int64_t q_row_s, std::int64_t q_head_s,
    const KvT* k_head_ptr, std::int64_t k_cell_s, const KvT* v_head_ptr, std::int64_t v_cell_s,
    const MaskT* mask_row_ptr, const float* rel_table, std::int64_t rel_dist_s,
    std::int64_t rel_head_s, std::int64_t rel_row_s, const float* rel_proj,
    std::int64_t rel_proj_dim, std::int64_t rel_proj_extent, int rel_dim, int rel_extent,
    const std::int32_t* q_pos, std::int64_t q_pos_stride, const std::int32_t* cell_pos,
    std::int64_t cell_pos_stride, int row, int head0, int cells, int split, int splits,
    float scale) {
  using RawT = typename RawVec4<KvT>::type;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float q_scale = scale * kLog2E;
  const std::uint64_t l2_policy = MakeL2EvictFirstPolicy();

  int p0_start = 0;
  int p0_end = 0;
  int p1_start = 0;
  int p1_end = 0;
  if (splits <= 1 || cells > kActiveScanMaxCells) {
    p0_start = static_cast<int>((static_cast<std::int64_t>(cells) * split) / splits);
    p0_end = static_cast<int>((static_cast<std::int64_t>(cells) * (split + 1)) / splits);
  } else {
    const int n_chunks = (cells + 31) >> 5;
    bool warp_all = true;
    for (int ch = warp; ch < n_chunks; ch += kDecodeWarps) {
      const int c = (ch << 5) + lane;
      const bool fin = c < cells && isfinite(LoadScalar(mask_row_ptr + c));
      const unsigned any = __any_sync(0xffffffffu, fin);
      warp_all = warp_all && (any != 0U);
      if (lane == 0) smem.scan.chunk_active[ch] = any ? 1U : 0U;
    }
    if (lane == 0) smem.scan.warp_all[warp] = warp_all ? 1U : 0U;
    __syncthreads();
    if (smem.scan.warp_all[0] && smem.scan.warp_all[1] && smem.scan.warp_all[2] &&
        smem.scan.warp_all[3]) {
      p0_start = static_cast<int>((static_cast<std::int64_t>(cells) * split) / splits);
      p0_end = static_cast<int>((static_cast<std::int64_t>(cells) * (split + 1)) / splits);
    } else {
      if (warp == 0) {
        const int n_words = (n_chunks + 31) >> 5;
        for (int w = 0; w < n_words; ++w) {
          const int ch = (w << 5) + lane;
          const unsigned bits =
              __ballot_sync(0xffffffffu, ch < n_chunks && smem.scan.chunk_active[ch] != 0U);
          if (lane == 0) smem.scan.active_words[w] = bits;
        }
        if (lane == 0) {
          int first_ch = -1;
          int last_ch = -1;
          int best_gap_len = 0;
          int best_gap_s = 0;
          int best_gap_e = 0;
          int cur_gap_s = -1;
          for (int w = 0; w < n_words; ++w) {
            const unsigned bits = smem.scan.active_words[w];
            const int base = w << 5;
            const int wlen = min(32, n_chunks - base);
            const unsigned full_word = wlen == 32 ? 0xFFFFFFFFu : ((1U << wlen) - 1U);
            if (bits == full_word) {
              if (first_ch < 0) first_ch = base;
              if (cur_gap_s >= 0) {
                const int gap_len = base - cur_gap_s;
                if (gap_len > best_gap_len) {
                  best_gap_len = gap_len;
                  best_gap_s = cur_gap_s;
                  best_gap_e = base;
                }
                cur_gap_s = -1;
              }
              last_ch = base + wlen - 1;
            } else if (bits == 0U) {
              if (first_ch >= 0 && cur_gap_s < 0) cur_gap_s = base;
            } else {
              for (int b = 0; b < wlen; ++b) {
                const int ch = base + b;
                if (((bits >> b) & 1U) != 0U) {
                  if (first_ch < 0) first_ch = ch;
                  if (cur_gap_s >= 0) {
                    const int gap_len = ch - cur_gap_s;
                    if (gap_len > best_gap_len) {
                      best_gap_len = gap_len;
                      best_gap_s = cur_gap_s;
                      best_gap_e = ch;
                    }
                    cur_gap_s = -1;
                  }
                  last_ch = ch;
                } else if (first_ch >= 0 && cur_gap_s < 0) {
                  cur_gap_s = ch;
                }
              }
            }
          }
          if (first_ch < 0) {
            smem.scan.bounds[0] = 0;
            smem.scan.bounds[1] = 0;
            smem.scan.bounds[2] = 0;
            smem.scan.bounds[3] = 0;
          } else {
            const int lo = first_ch << 5;
            const int hi = min((last_ch + 1) << 5, cells);
            if (best_gap_len > 0) {
              smem.scan.bounds[0] = lo;
              smem.scan.bounds[1] = best_gap_s << 5;
              smem.scan.bounds[2] = best_gap_e << 5;
              smem.scan.bounds[3] = hi;
            } else {
              smem.scan.bounds[0] = lo;
              smem.scan.bounds[1] = hi;
              smem.scan.bounds[2] = hi;
              smem.scan.bounds[3] = hi;
            }
          }
        }
      }
      __syncthreads();
      const int lo = smem.scan.bounds[0];
      const int b0 = smem.scan.bounds[1];
      const int a1 = smem.scan.bounds[2];
      const int hi = smem.scan.bounds[3];
      const int len0 = b0 - lo;
      const int len1 = hi - a1;
      const int total = len0 + len1;
      const int u_start = static_cast<int>((static_cast<std::int64_t>(total) * split) / splits);
      const int u_end = static_cast<int>((static_cast<std::int64_t>(total) * (split + 1)) / splits);
      p0_start = lo + min(u_start, len0);
      p0_end = lo + min(u_end, len0);
      p1_start = a1 + max(0, u_start - len0);
      p1_end = a1 + max(0, u_end - len0);
    }
    __syncthreads();
  }

  const int qpos = kRelMode != 0 ? q_pos[static_cast<std::int64_t>(row) * q_pos_stride] : 0;

  constexpr bool kStageQInSmem = kGqa > 4;

  float4 q4_reg[kStageQInSmem ? 1 : kGqa];
  float rel_s_reg[(kStageQInSmem || kRelMode != 1) ? 1 : kGqa];
  if constexpr (kStageQInSmem) {
    for (int g = warp; g < kGqa; g += kDecodeWarps) {
      const float* q_ptr = q_base + static_cast<std::int64_t>(row) * q_row_s +
                           static_cast<std::int64_t>(head0 + g) * q_head_s;
      float4 v = reinterpret_cast<const float4*>(q_ptr)[lane];
      v.x *= q_scale;
      v.y *= q_scale;
      v.z *= q_scale;
      v.w *= q_scale;
      smem.qr.q[g][lane] = v;
      if constexpr (kRelMode == 1) {
        if (lane < rel_dim) {
          const float* rb = rel_table + static_cast<std::int64_t>(head0 + g) * rel_head_s +
                            static_cast<std::int64_t>(row) * rel_row_s;
          smem.qr.rel[g][lane] = rb[static_cast<std::int64_t>(lane) * rel_dist_s] * kLog2E;
        } else {
          smem.qr.rel[g][lane] = 0.0f;
        }
      }
    }
    __syncthreads();
  } else {
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
      const float* q_ptr = q_base + static_cast<std::int64_t>(row) * q_row_s +
                           static_cast<std::int64_t>(head0 + g) * q_head_s;
      float4 v = reinterpret_cast<const float4*>(q_ptr)[lane];
      v.x *= q_scale;
      v.y *= q_scale;
      v.z *= q_scale;
      v.w *= q_scale;
      q4_reg[g] = v;
      if constexpr (kRelMode == 1) {
        if (lane < rel_dim) {
          const float* rb = rel_table + static_cast<std::int64_t>(head0 + g) * rel_head_s +
                            static_cast<std::int64_t>(row) * rel_row_s;
          rel_s_reg[g] = rb[static_cast<std::int64_t>(lane) * rel_dist_s] * kLog2E;
        } else {
          rel_s_reg[g] = 0.0f;
        }
      }
    }
  }

  auto load_q = [&](int g) -> float4 {
    if constexpr (kStageQInSmem) {
      return smem.qr.q[g][lane];
    } else {
      return q4_reg[g];
    }
  };
  auto load_rel_s = [&](int g) -> float {
    if constexpr (kRelMode != 1) {
      return 0.0f;
    } else if constexpr (kStageQInSmem) {
      return smem.qr.rel[g][lane];
    } else {
      return rel_s_reg[g];
    }
  };

  float row_max[kGqa];
  float row_sum[kGqa];
  float4 acc[kGqa];
#pragma unroll
  for (int g = 0; g < kGqa; ++g) {
    row_max[g] = -INFINITY;
    row_sum[g] = 0.0f;
    acc[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  auto update_softmax = [&](int g, float score, const float4 v4) {
    if (isfinite(score)) {
      if (score > row_max[g]) {
        const float rescale = row_max[g] == -INFINITY ? 0.0f : exp2f(row_max[g] - score);
        row_max[g] = score;
        row_sum[g] = row_sum[g] * rescale + 1.0f;
        acc[g].x = acc[g].x * rescale + v4.x;
        acc[g].y = acc[g].y * rescale + v4.y;
        acc[g].z = acc[g].z * rescale + v4.z;
        acc[g].w = acc[g].w * rescale + v4.w;
      } else {
        const float prob = exp2f(score - row_max[g]);
        row_sum[g] += prob;
        acc[g].x += prob * v4.x;
        acc[g].y += prob * v4.y;
        acc[g].z += prob * v4.z;
        acc[g].w += prob * v4.w;
      }
    }
  };

  auto accum_no_rel = [&](const RawT k_raw, const RawT v_raw, const float m_val) {
    const float4 k4 = UnpackVec4<KvT>(k_raw);
    const float4 v4 = UnpackVec4<KvT>(v_raw);
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
      const float4 qv = load_q(g);
      float dot = qv.x * k4.x + qv.y * k4.y + qv.z * k4.z + qv.w * k4.w;
      dot = WarpSum(dot);
      update_softmax(g, dot + m_val, v4);
    }
  };

  auto accum_fast_rel = [&](const RawT k_raw, const RawT v_raw, const float m_val,
                            const float rp_lane) {
    const float4 k4 = UnpackVec4<KvT>(k_raw);
    const float4 v4 = UnpackVec4<KvT>(v_raw);
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
      const float4 qv = load_q(g);
      float dot = qv.x * k4.x + qv.y * k4.y + qv.z * k4.z + qv.w * k4.w;
      dot = fmaf(load_rel_s(g), rp_lane, dot);
      dot = WarpSum(dot);
      update_softmax(g, dot + m_val, v4);
    }
  };

  auto accum_slow_rel = [&](const RawT k_raw, const RawT v_raw, const float m_val,
                            const std::int64_t dist) {
    const float4 k4 = UnpackVec4<KvT>(k_raw);
    const float4 v4 = UnpackVec4<KvT>(v_raw);
    const bool has_rel_proj = rel_proj != nullptr;
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
      const float4 qv = load_q(g);
      float dot = qv.x * k4.x + qv.y * k4.y + qv.z * k4.z + qv.w * k4.w;
      const float* rb = rel_table + static_cast<std::int64_t>(head0 + g) * rel_head_s +
                        static_cast<std::int64_t>(row) * rel_row_s;
      if (has_rel_proj) {
        float rb_sum = 0.0f;
        for (int k = lane; k < rel_dim; k += 32) {
          rb_sum += rb[static_cast<std::int64_t>(k) * rel_dist_s] *
                    __ldg(rel_proj + dist * rel_proj_extent +
                          static_cast<std::int64_t>(k) * rel_proj_dim);
        }
        dot += rb_sum * kLog2E;
      }
      dot = WarpSum(dot);
      float score = dot + m_val;
      if (!has_rel_proj) score += rb[dist * rel_dist_s] * kLog2E;
      update_softmax(g, score, v4);
    }
  };

  const float* rp_lane_ptr = (kRelMode == 1 && lane < rel_dim)
                                 ? (rel_proj + static_cast<std::int64_t>(lane) * rel_proj_dim)
                                 : nullptr;

  auto run_full_no_rel = [&](int c0, int n, float m_lane) {
    const KvT* k_ptr = k_head_ptr + static_cast<std::int64_t>(c0) * k_cell_s;
    const KvT* v_ptr = v_head_ptr + static_cast<std::int64_t>(c0) * v_cell_s;
    if constexpr (kGqa <= 3) {
      const bool zero_mask = __all_sync(0xffffffffu, lane >= n || m_lane == 0.0f);
      int j = 0;
#pragma unroll 1
      for (; j + 3 < n; j += 4) {
        const RawT k0 = LoadRaw4Stream(k_ptr, lane, l2_policy);
        const RawT k1 = LoadRaw4Stream(k_ptr + k_cell_s, lane, l2_policy);
        const RawT k2 = LoadRaw4Stream(k_ptr + 2 * k_cell_s, lane, l2_policy);
        const RawT k3 = LoadRaw4Stream(k_ptr + 3 * k_cell_s, lane, l2_policy);
        const RawT v0 = LoadRaw4Stream(v_ptr, lane, l2_policy);
        const RawT v1 = LoadRaw4Stream(v_ptr + v_cell_s, lane, l2_policy);
        const RawT v2 = LoadRaw4Stream(v_ptr + 2 * v_cell_s, lane, l2_policy);
        const RawT v3 = LoadRaw4Stream(v_ptr + 3 * v_cell_s, lane, l2_policy);
        k_ptr += 4 * k_cell_s;
        v_ptr += 4 * v_cell_s;

        float s[kGqa][4];
        auto dot_k = [&](const RawT k_raw, int u) {
          const float mv = zero_mask ? 0.0f : __shfl_sync(0xffffffffu, m_lane, j + u);
          const float4 k4 = UnpackVec4<KvT>(k_raw);
#pragma unroll
          for (int g = 0; g < kGqa; ++g) {
            const float4 qv = load_q(g);
            const float d = fmaf(qv.x, k4.x, fmaf(qv.y, k4.y, fmaf(qv.z, k4.z, qv.w * k4.w)));
            s[g][u] = WarpSum(d) + mv;
          }
        };
        dot_k(k0, 0);
        dot_k(k1, 1);
        dot_k(k2, 2);
        dot_k(k3, 3);

#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
          const float m4 = fmaxf(fmaxf(s[g][0], s[g][1]), fmaxf(s[g][2], s[g][3]));
          if (m4 > row_max[g]) {
            const float alpha = row_max[g] == -INFINITY ? 0.0f : exp2f(row_max[g] - m4);
            row_max[g] = m4;
            row_sum[g] *= alpha;
            acc[g].x *= alpha;
            acc[g].y *= alpha;
            acc[g].z *= alpha;
            acc[g].w *= alpha;
          }
          const float rm = row_max[g];
          const float p0 = exp2f(s[g][0] - rm);
          const float p1 = exp2f(s[g][1] - rm);
          const float p2 = exp2f(s[g][2] - rm);
          const float p3 = exp2f(s[g][3] - rm);
          s[g][0] = p0;
          s[g][1] = p1;
          s[g][2] = p2;
          s[g][3] = p3;
          row_sum[g] += (p0 + p1) + (p2 + p3);
        }

        auto acc_v = [&](const RawT v_raw, int u) {
          const float4 v4 = UnpackVec4<KvT>(v_raw);
#pragma unroll
          for (int g = 0; g < kGqa; ++g) {
            const float pg = s[g][u];
            acc[g].x = fmaf(pg, v4.x, acc[g].x);
            acc[g].y = fmaf(pg, v4.y, acc[g].y);
            acc[g].z = fmaf(pg, v4.z, acc[g].z);
            acc[g].w = fmaf(pg, v4.w, acc[g].w);
          }
        };
        acc_v(v0, 0);
        acc_v(v1, 1);
        acc_v(v2, 2);
        acc_v(v3, 3);
      }
      for (; j < n; ++j) {
        const float m_val = __shfl_sync(0xffffffffu, m_lane, j);
        const RawT k_raw = LoadRaw4Stream(k_ptr, lane, l2_policy);
        const RawT v_raw = LoadRaw4Stream(v_ptr, lane, l2_policy);
        k_ptr += k_cell_s;
        v_ptr += v_cell_s;
        accum_no_rel(k_raw, v_raw, m_val);
      }
    } else {
      RawT k_cur = LoadRaw4Stream(k_ptr, lane, l2_policy);
      RawT v_cur = LoadRaw4Stream(v_ptr, lane, l2_policy);
#pragma unroll 1
      for (int j = 0; j < n; ++j) {
        const float m_val = __shfl_sync(0xffffffffu, m_lane, j);
        RawT k_nxt;
        RawT v_nxt;
        if (j + 1 < n) {
          k_ptr += k_cell_s;
          v_ptr += v_cell_s;
          k_nxt = LoadRaw4Stream(k_ptr, lane, l2_policy);
          v_nxt = LoadRaw4Stream(v_ptr, lane, l2_policy);
        }
        accum_no_rel(k_cur, v_cur, m_val);
        if (j + 1 < n) {
          k_cur = k_nxt;
          v_cur = v_nxt;
        }
      }
    }
  };

#pragma unroll 1
  for (int seg = 0; seg < 2; ++seg) {
    const int seg_start = seg == 0 ? p0_start : p1_start;
    const int seg_end = seg == 0 ? p0_end : p1_end;
    const int seg_len = seg_end - seg_start;
    if (seg_len <= 0) continue;
    const int w_start = seg_start + (seg_len * warp) / kDecodeWarps;
    const int w_end = seg_start + (seg_len * (warp + 1)) / kDecodeWarps;

    for (int c0 = w_start; c0 < w_end; c0 += 32) {
      const int n = min(32, w_end - c0);
      const int c_lane = c0 + lane;
      const float m_lane = lane < n ? LoadScalar(mask_row_ptr + c_lane) * kLog2E : -INFINITY;
      unsigned warp_active = __ballot_sync(0xffffffffu, isfinite(m_lane));
      if (warp_active == 0U) continue;
      const unsigned full_mask = n == 32 ? 0xFFFFFFFFu : ((1U << n) - 1U);

      if constexpr (kRelMode == 0) {
        if (warp_active == full_mask) {
          run_full_no_rel(c0, n, m_lane);
        } else {
          while (warp_active != 0U) {
            const int j = __ffs(static_cast<int>(warp_active)) - 1;
            warp_active &= (warp_active - 1U);
            const int c = c0 + j;
            const float m_val = __shfl_sync(0xffffffffu, m_lane, j);
            const RawT k_raw = LoadRaw4Stream(k_head_ptr + static_cast<std::int64_t>(c) * k_cell_s,
                                              lane, l2_policy);
            const RawT v_raw = LoadRaw4Stream(v_head_ptr + static_cast<std::int64_t>(c) * v_cell_s,
                                              lane, l2_policy);
            accum_no_rel(k_raw, v_raw, m_val);
          }
        }
      } else {
        const int cp_lane =
            lane < n ? cell_pos[static_cast<std::int64_t>(c_lane) * cell_pos_stride] : -1;
        const std::int64_t d_lane =
            static_cast<std::int64_t>(qpos) - static_cast<std::int64_t>(cp_lane);
        const unsigned warp_rel =
            __ballot_sync(0xffffffffu, cp_lane >= 0 && d_lane >= 0 && d_lane < rel_extent);

        if (warp_active == full_mask && warp_rel == 0U) {
          run_full_no_rel(c0, n, m_lane);
        } else if constexpr (kRelMode == 1) {
          if (warp_active == full_mask && warp_rel == full_mask) {
            const KvT* k_ptr = k_head_ptr + static_cast<std::int64_t>(c0) * k_cell_s;
            const KvT* v_ptr = v_head_ptr + static_cast<std::int64_t>(c0) * v_cell_s;
            if constexpr (kGqa <= 3) {
              const bool zero_mask = __all_sync(0xffffffffu, lane >= n || m_lane == 0.0f);
              int j = 0;
#pragma unroll 1
              for (; j + 3 < n; j += 4) {
                const RawT k0 = LoadRaw4Stream(k_ptr, lane, l2_policy);
                const RawT k1 = LoadRaw4Stream(k_ptr + k_cell_s, lane, l2_policy);
                const RawT k2 = LoadRaw4Stream(k_ptr + 2 * k_cell_s, lane, l2_policy);
                const RawT k3 = LoadRaw4Stream(k_ptr + 3 * k_cell_s, lane, l2_policy);
                const RawT v0 = LoadRaw4Stream(v_ptr, lane, l2_policy);
                const RawT v1 = LoadRaw4Stream(v_ptr + v_cell_s, lane, l2_policy);
                const RawT v2 = LoadRaw4Stream(v_ptr + 2 * v_cell_s, lane, l2_policy);
                const RawT v3 = LoadRaw4Stream(v_ptr + 3 * v_cell_s, lane, l2_policy);
                k_ptr += 4 * k_cell_s;
                v_ptr += 4 * v_cell_s;

                float s[kGqa][4];
                auto dot_k = [&](const RawT k_raw, int u) {
                  const float mv = zero_mask ? 0.0f : __shfl_sync(0xffffffffu, m_lane, j + u);
                  const int du = qpos - __shfl_sync(0xffffffffu, cp_lane, j + u);
                  const float rp_u =
                      rp_lane_ptr != nullptr
                          ? __ldg(rp_lane_ptr + static_cast<std::int64_t>(du) * rel_proj_extent)
                          : 0.0f;
                  const float4 k4 = UnpackVec4<KvT>(k_raw);
#pragma unroll
                  for (int g = 0; g < kGqa; ++g) {
                    const float4 qv = load_q(g);
                    float d = fmaf(qv.x, k4.x, fmaf(qv.y, k4.y, fmaf(qv.z, k4.z, qv.w * k4.w)));
                    d = fmaf(load_rel_s(g), rp_u, d);
                    s[g][u] = WarpSum(d) + mv;
                  }
                };
                dot_k(k0, 0);
                dot_k(k1, 1);
                dot_k(k2, 2);
                dot_k(k3, 3);

#pragma unroll
                for (int g = 0; g < kGqa; ++g) {
                  const float m4 = fmaxf(fmaxf(s[g][0], s[g][1]), fmaxf(s[g][2], s[g][3]));
                  if (m4 > row_max[g]) {
                    const float alpha = row_max[g] == -INFINITY ? 0.0f : exp2f(row_max[g] - m4);
                    row_max[g] = m4;
                    row_sum[g] *= alpha;
                    acc[g].x *= alpha;
                    acc[g].y *= alpha;
                    acc[g].z *= alpha;
                    acc[g].w *= alpha;
                  }
                  const float rm = row_max[g];
                  const float p0 = exp2f(s[g][0] - rm);
                  const float p1 = exp2f(s[g][1] - rm);
                  const float p2 = exp2f(s[g][2] - rm);
                  const float p3 = exp2f(s[g][3] - rm);
                  s[g][0] = p0;
                  s[g][1] = p1;
                  s[g][2] = p2;
                  s[g][3] = p3;
                  row_sum[g] += (p0 + p1) + (p2 + p3);
                }

                auto acc_v = [&](const RawT v_raw, int u) {
                  const float4 v4 = UnpackVec4<KvT>(v_raw);
#pragma unroll
                  for (int g = 0; g < kGqa; ++g) {
                    const float pg = s[g][u];
                    acc[g].x = fmaf(pg, v4.x, acc[g].x);
                    acc[g].y = fmaf(pg, v4.y, acc[g].y);
                    acc[g].z = fmaf(pg, v4.z, acc[g].z);
                    acc[g].w = fmaf(pg, v4.w, acc[g].w);
                  }
                };
                acc_v(v0, 0);
                acc_v(v1, 1);
                acc_v(v2, 2);
                acc_v(v3, 3);
              }
              for (; j < n; ++j) {
                const float m_val = __shfl_sync(0xffffffffu, m_lane, j);
                const RawT k_raw = LoadRaw4Stream(k_ptr, lane, l2_policy);
                const RawT v_raw = LoadRaw4Stream(v_ptr, lane, l2_policy);
                k_ptr += k_cell_s;
                v_ptr += v_cell_s;
                const int dist = qpos - __shfl_sync(0xffffffffu, cp_lane, j);
                const float rp_lane =
                    rp_lane_ptr != nullptr
                        ? __ldg(rp_lane_ptr + static_cast<std::int64_t>(dist) * rel_proj_extent)
                        : 0.0f;
                accum_fast_rel(k_raw, v_raw, m_val, rp_lane);
              }
            } else {
              RawT k_cur = LoadRaw4Stream(k_ptr, lane, l2_policy);
              RawT v_cur = LoadRaw4Stream(v_ptr, lane, l2_policy);
              const int dist0 = qpos - __shfl_sync(0xffffffffu, cp_lane, 0);
              float rp_cur =
                  rp_lane_ptr != nullptr
                      ? __ldg(rp_lane_ptr + static_cast<std::int64_t>(dist0) * rel_proj_extent)
                      : 0.0f;
#pragma unroll 1
              for (int j = 0; j < n; ++j) {
                const float m_val = __shfl_sync(0xffffffffu, m_lane, j);
                RawT k_nxt;
                RawT v_nxt;
                float rp_nxt = 0.0f;
                if (j + 1 < n) {
                  k_ptr += k_cell_s;
                  v_ptr += v_cell_s;
                  k_nxt = LoadRaw4Stream(k_ptr, lane, l2_policy);
                  v_nxt = LoadRaw4Stream(v_ptr, lane, l2_policy);
                  const int dist_nxt = qpos - __shfl_sync(0xffffffffu, cp_lane, j + 1);
                  if (rp_lane_ptr != nullptr) {
                    rp_nxt =
                        __ldg(rp_lane_ptr + static_cast<std::int64_t>(dist_nxt) * rel_proj_extent);
                  }
                }
                accum_fast_rel(k_cur, v_cur, m_val, rp_cur);
                if (j + 1 < n) {
                  k_cur = k_nxt;
                  v_cur = v_nxt;
                  rp_cur = rp_nxt;
                }
              }
            }
          } else {
            while (warp_active != 0U) {
              const int j = __ffs(static_cast<int>(warp_active)) - 1;
              warp_active &= (warp_active - 1U);
              const int c = c0 + j;
              const float m_val = __shfl_sync(0xffffffffu, m_lane, j);
              const RawT k_raw = LoadRaw4Stream(
                  k_head_ptr + static_cast<std::int64_t>(c) * k_cell_s, lane, l2_policy);
              const RawT v_raw = LoadRaw4Stream(
                  v_head_ptr + static_cast<std::int64_t>(c) * v_cell_s, lane, l2_policy);
              if (((warp_rel >> j) & 1U) == 0U) {
                accum_no_rel(k_raw, v_raw, m_val);
              } else {
                const int dist = qpos - __shfl_sync(0xffffffffu, cp_lane, j);
                const float rp_lane =
                    rp_lane_ptr != nullptr
                        ? __ldg(rp_lane_ptr + static_cast<std::int64_t>(dist) * rel_proj_extent)
                        : 0.0f;
                accum_fast_rel(k_raw, v_raw, m_val, rp_lane);
              }
            }
          }
        } else {
          while (warp_active != 0U) {
            const int j = __ffs(static_cast<int>(warp_active)) - 1;
            warp_active &= (warp_active - 1U);
            const int c = c0 + j;
            const float m_val = __shfl_sync(0xffffffffu, m_lane, j);
            const RawT k_raw = LoadRaw4Stream(k_head_ptr + static_cast<std::int64_t>(c) * k_cell_s,
                                              lane, l2_policy);
            const RawT v_raw = LoadRaw4Stream(v_head_ptr + static_cast<std::int64_t>(c) * v_cell_s,
                                              lane, l2_policy);
            if (((warp_rel >> j) & 1U) == 0U) {
              accum_no_rel(k_raw, v_raw, m_val);
            } else {
              const int dist = qpos - __shfl_sync(0xffffffffu, cp_lane, j);
              accum_slow_rel(k_raw, v_raw, m_val, static_cast<std::int64_t>(dist));
            }
          }
        }
      }
    }
  }

  if constexpr (kStageQInSmem) __syncthreads();

#pragma unroll
  for (int g = 0; g < kGqa; ++g) {
    if (lane == 0) {
      smem.red.max_val[warp][g] = row_max[g];
      smem.red.sum_val[warp][g] = row_sum[g];
    }
    smem.red.acc[warp][g][lane] = acc[g];
  }
  __syncthreads();
}

template <int kGqa>
__device__ __forceinline__ void Decode128Epilogue(
    const DecodeReduceSmem<kGqa>& red, const float* row_sinks, std::int64_t sink_head_s,
    std::int64_t sink_row_s, float* out_base, std::int64_t out_row_s, std::int64_t out_head_s,
    float* partials, float2* partial_ms, std::int64_t partial_slot_base, int row, int out_row,
    int head0, int heads, int split, int splits) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  for (int g = warp; g < kGqa; g += kDecodeWarps) {
    const int head = head0 + g;
    float gmax = -INFINITY;
#pragma unroll
    for (int w = 0; w < kDecodeWarps; ++w) gmax = fmaxf(gmax, red.max_val[w][g]);

    float gsum = 0.0f;
    float4 gacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int w = 0; w < kDecodeWarps; ++w) {
      if (red.max_val[w][g] > -INFINITY) {
        const float f = exp2f(red.max_val[w][g] - gmax);
        gsum += red.sum_val[w][g] * f;
        const float4 a = red.acc[w][g][lane];
        gacc.x += a.x * f;
        gacc.y += a.y * f;
        gacc.z += a.z * f;
        gacc.w += a.w * f;
      }
    }

    if (splits == 1) {
      if (row_sinks != nullptr) {
        const float sink = row_sinks[static_cast<std::int64_t>(head) * sink_head_s +
                                     static_cast<std::int64_t>(row) * sink_row_s] *
                           kLog2E;
        const float joined = gmax == -INFINITY ? sink : fmaxf(gmax, sink);
        const float f_acc = gmax == -INFINITY ? 0.0f : exp2f(gmax - joined);
        gsum = gsum * f_acc + exp2f(sink - joined);
        gacc.x *= f_acc;
        gacc.y *= f_acc;
        gacc.z *= f_acc;
        gacc.w *= f_acc;
      }
      if (g == kGqa - 1) ggml_cuda_pdl_lc();
      const float inv = (gsum > 0.0f && isfinite(gsum)) ? (1.0f / gsum) : 0.0f;
      float* out_ptr = out_base + static_cast<std::int64_t>(out_row) * out_row_s +
                       static_cast<std::int64_t>(head) * out_head_s;
      reinterpret_cast<float4*>(out_ptr)[lane] =
          make_float4(gacc.x * inv, gacc.y * inv, gacc.z * inv, gacc.w * inv);
    } else {
      if (g == kGqa - 1) ggml_cuda_pdl_lc();
      const std::int64_t slot =
          partial_slot_base + (static_cast<std::int64_t>(row) * heads + head) * splits + split;
      float* dst = partials + slot * kDecodeDim;
      reinterpret_cast<float4*>(dst)[lane] = gacc;
      if (lane == 0) {
        partial_ms[slot] = make_float2(gmax, gsum);
      }
    }
  }
}

__device__ __forceinline__ void Combine128Core(const float* partials, const float2* partial_ms,
                                               std::int64_t base_slot, int splits,
                                               const float* row_sinks, std::int64_t sink_head_s,
                                               std::int64_t sink_row_s, float* out_base,
                                               std::int64_t out_row_s, std::int64_t out_head_s,
                                               int head, int row, int out_row) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  __shared__ float s_wsum[kCombineWarps];
  __shared__ float4 s_wacc[kCombineWarps][32];

  // Every warp finds gmax in parallel across lanes over contiguous float2
  // (max, sum) entries without needing a block barrier.
  float lmax = -INFINITY;
  for (int s = lane; s < splits; s += 32) {
    lmax = fmaxf(lmax, partial_ms[base_slot + s].x);
  }
  const float gmax = WarpMax(lmax);

  float wsum = 0.0f;
  float4 wacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int s = warp; s < splits; s += kCombineWarps) {
    const float2 ms = partial_ms[base_slot + s];
    if (ms.x > -INFINITY) {
      const float f = exp2f(ms.x - gmax);
      wsum += ms.y * f;
      const float* src = partials + (base_slot + s) * kDecodeDim;
      const float4 a = reinterpret_cast<const float4*>(src)[lane];
      wacc.x = fmaf(a.x, f, wacc.x);
      wacc.y = fmaf(a.y, f, wacc.y);
      wacc.z = fmaf(a.z, f, wacc.z);
      wacc.w = fmaf(a.w, f, wacc.w);
    }
  }
  if (lane == 0) s_wsum[warp] = wsum;
  s_wacc[warp][lane] = wacc;
  __syncthreads();

  if (warp != 0) return;

  float gsum = 0.0f;
  float4 gacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int w = 0; w < kCombineWarps; ++w) {
    gsum += s_wsum[w];
    const float4 a = s_wacc[w][lane];
    gacc.x += a.x;
    gacc.y += a.y;
    gacc.z += a.z;
    gacc.w += a.w;
  }

  if (row_sinks != nullptr) {
    const float sink = row_sinks[static_cast<std::int64_t>(head) * sink_head_s +
                                 static_cast<std::int64_t>(row) * sink_row_s] *
                       kLog2E;
    const float joined = gmax == -INFINITY ? sink : fmaxf(gmax, sink);
    const float f_acc = gmax == -INFINITY ? 0.0f : exp2f(gmax - joined);
    gsum = gsum * f_acc + exp2f(sink - joined);
    gacc.x *= f_acc;
    gacc.y *= f_acc;
    gacc.z *= f_acc;
    gacc.w *= f_acc;
  }
  ggml_cuda_pdl_lc();
  const float inv = (gsum > 0.0f && isfinite(gsum)) ? (1.0f / gsum) : 0.0f;
  float* out_ptr = out_base + static_cast<std::int64_t>(out_row) * out_row_s +
                   static_cast<std::int64_t>(head) * out_head_s;
  reinterpret_cast<float4*>(out_ptr)[lane] =
      make_float4(gacc.x * inv, gacc.y * inv, gacc.z * inv, gacc.w * inv);
}

template <typename KvT, int kGqa, int kRelMode>
constexpr int kSoloDecodeMinBlocks =
    (kRelMode == 2 || std::is_same_v<KvT, float>) ? 2 : (kGqa <= 3 ? 5 : 4);

template <typename KvT, typename MaskT, int kGqa, int kRelMode>
__global__ void __launch_bounds__(kDecodeWarps * 32, kSoloDecodeMinBlocks<KvT, kGqa, kRelMode>)
    BiasedAttnDecode128Kernel(const __grid_constant__ KernelArgs p) {
  ggml_cuda_pdl_sync();
  const int split = static_cast<int>(blockIdx.x);
  const int group_idx = static_cast<int>(blockIdx.y);
  const int head0 = group_idx * kGqa;
  const int row = static_cast<int>(blockIdx.z);
  const int kv_head = head0 / (p.heads / p.kv_heads);

  __shared__ DecodeSmem<kGqa> smem;
  Decode128Loop<KvT, MaskT, kGqa, kRelMode>(
      smem, p.q, p.q_row, p.q_head,
      static_cast<const KvT*>(p.k) + static_cast<std::int64_t>(kv_head) * p.k_head, p.k_cell,
      static_cast<const KvT*>(p.v) + static_cast<std::int64_t>(kv_head) * p.v_head, p.v_cell,
      static_cast<const MaskT*>(p.mask) + static_cast<std::int64_t>(row) * p.mask_row, p.rel_table,
      p.rel_dist, p.rel_head, p.rel_row, p.rel_proj, p.rel_proj_dim, p.rel_proj_extent, p.rel_dim,
      p.rel_extent, p.q_pos, p.q_pos_stride, p.cell_pos, p.cell_pos_stride, row, head0, p.cells,
      split, p.splits, p.scale);
  Decode128Epilogue<kGqa>(smem.red, p.row_sinks, p.sink_head, p.sink_row, p.out, p.out_row,
                          p.out_head, p.partials, p.partial_ms, 0, row, row, head0, p.heads, split,
                          p.splits);
}

__global__ void __launch_bounds__(kCombineWarps * 32)
    BiasedAttnCombine128Kernel(const __grid_constant__ KernelArgs p) {
  ggml_cuda_pdl_sync();
  const int head = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const std::int64_t base_slot = (static_cast<std::int64_t>(row) * p.heads + head) * p.splits;
  Combine128Core(p.partials, p.partial_ms, base_slot, p.splits, p.row_sinks, p.sink_head,
                 p.sink_row, p.out, p.out_row, p.out_head, head, row, row);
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

template <typename KvT, typename MaskT, int kRelMode>
void LaunchDecode128Rel(const KernelArgs& args, const ggml_cuda_kernel_launch_params& lp, int gqa) {
  switch (gqa) {
    case 9:
      ggml_cuda_kernel_launch(BiasedAttnDecode128Kernel<KvT, MaskT, 9, kRelMode>, lp, args);
      break;
    case 8:
      ggml_cuda_kernel_launch(BiasedAttnDecode128Kernel<KvT, MaskT, 8, kRelMode>, lp, args);
      break;
    case 6:
      ggml_cuda_kernel_launch(BiasedAttnDecode128Kernel<KvT, MaskT, 6, kRelMode>, lp, args);
      break;
    case 4:
      ggml_cuda_kernel_launch(BiasedAttnDecode128Kernel<KvT, MaskT, 4, kRelMode>, lp, args);
      break;
    case 3:
      ggml_cuda_kernel_launch(BiasedAttnDecode128Kernel<KvT, MaskT, 3, kRelMode>, lp, args);
      break;
    case 2:
      ggml_cuda_kernel_launch(BiasedAttnDecode128Kernel<KvT, MaskT, 2, kRelMode>, lp, args);
      break;
    default:
      ggml_cuda_kernel_launch(BiasedAttnDecode128Kernel<KvT, MaskT, 1, kRelMode>, lp, args);
      break;
  }
}

template <typename KvT, typename MaskT>
void LaunchDecodeOrGeneric(const KernelArgs& args, bool fast_128, int gqa, cudaStream_t stream) {
  if (fast_128) {
    const dim3 grid(static_cast<unsigned>(args.splits), static_cast<unsigned>(args.heads / gqa),
                    static_cast<unsigned>(args.rows));
    const ggml_cuda_kernel_launch_params lp(grid, dim3(kDecodeWarps * 32), 0, stream);
    if (args.rel_table == nullptr) {
      LaunchDecode128Rel<KvT, MaskT, 0>(args, lp, gqa);
    } else if (args.rel_proj != nullptr && args.rel_dim <= 32) {
      LaunchDecode128Rel<KvT, MaskT, 1>(args, lp, gqa);
    } else {
      LaunchDecode128Rel<KvT, MaskT, 2>(args, lp, gqa);
    }
    if (args.splits > 1) {
      const dim3 cgrid(static_cast<unsigned>(args.heads), static_cast<unsigned>(args.rows), 1);
      const ggml_cuda_kernel_launch_params cp(cgrid, dim3(kCombineWarps * 32), 0, stream);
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
  float2* partial_ms = nullptr;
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

template <typename KvT, int kGqa, int kRelMode>
constexpr int kOwnerDecodeMinBlocks =
    (kRelMode == 2 || std::is_same_v<KvT, float>) ? 2 : (kGqa <= 3 ? 5 : 4);

template <typename KvT, typename MaskT, int kGqa, int kRelMode>
__global__ void __launch_bounds__(kDecodeWarps * 32, kOwnerDecodeMinBlocks<KvT, kGqa, kRelMode>)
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

  const int kv_head = head0 / (p.heads / p.kv_heads);
  __shared__ DecodeSmem<kGqa> smem;
  Decode128Loop<KvT, MaskT, kGqa, kRelMode>(
      smem, p.q[o], p.q_row[o], p.q_head[o],
      static_cast<const KvT*>(p.k[o]) + static_cast<std::int64_t>(kv_head) * p.k_head[o],
      p.k_cell[o],
      static_cast<const KvT*>(p.v[o]) + static_cast<std::int64_t>(kv_head) * p.v_head[o],
      p.v_cell[o],
      static_cast<const MaskT*>(p.mask[o]) + static_cast<std::int64_t>(row) * p.mask_row[o],
      p.rel_table[o], p.rel_dist[o], p.rel_head[o], p.rel_row[o], p.rel_proj, p.rel_proj_dim,
      p.rel_proj_extent, p.rel_dim, p.rel_extent, p.q_pos[o], p.q_pos_stride[o], p.cell_pos[o],
      p.cell_pos_stride[o], row, head0, p.cells[o], split, o_splits, p.scale);
  Decode128Epilogue<kGqa>(smem.red, p.row_sinks[o], p.sink_head[o], p.sink_row[o], p.out, p.out_row,
                          p.out_head, p.partials, p.partial_ms, p.partial_slot_base[o], row,
                          global_row, head0, p.heads, split, o_splits);
}

__global__ void __launch_bounds__(kCombineWarps * 32)
    BiasedAttnOwnerCombine128Kernel(const __grid_constant__ OwnerKernelArgs p) {
  ggml_cuda_pdl_sync();
  const int head = static_cast<int>(blockIdx.x);
  const int global_row = static_cast<int>(blockIdx.y);
  const int o = global_row / p.seg_rows;
  const int row = global_row - o * p.seg_rows;
  const int o_splits = p.splits[o];
  if (o_splits <= 1) {
    ggml_cuda_pdl_lc();
    return;
  }
  const std::int64_t base_slot =
      p.partial_slot_base[o] + (static_cast<std::int64_t>(row) * p.heads + head) * o_splits;
  Combine128Core(p.partials, p.partial_ms, base_slot, o_splits, p.row_sinks[o], p.sink_head[o],
                 p.sink_row[o], p.out, p.out_row, p.out_head, head, row, global_row);
}

template <typename KvT, typename MaskT, int kRelMode>
void LaunchOwnerDecodeRel(const OwnerKernelArgs& args, const ggml_cuda_kernel_launch_params& lp,
                          int gqa) {
  switch (gqa) {
    case 9:
      ggml_cuda_kernel_launch(BiasedAttnOwnerDecode128Kernel<KvT, MaskT, 9, kRelMode>, lp, args);
      break;
    case 8:
      ggml_cuda_kernel_launch(BiasedAttnOwnerDecode128Kernel<KvT, MaskT, 8, kRelMode>, lp, args);
      break;
    case 6:
      ggml_cuda_kernel_launch(BiasedAttnOwnerDecode128Kernel<KvT, MaskT, 6, kRelMode>, lp, args);
      break;
    case 4:
      ggml_cuda_kernel_launch(BiasedAttnOwnerDecode128Kernel<KvT, MaskT, 4, kRelMode>, lp, args);
      break;
    case 3:
      ggml_cuda_kernel_launch(BiasedAttnOwnerDecode128Kernel<KvT, MaskT, 3, kRelMode>, lp, args);
      break;
    case 2:
      ggml_cuda_kernel_launch(BiasedAttnOwnerDecode128Kernel<KvT, MaskT, 2, kRelMode>, lp, args);
      break;
    default:
      ggml_cuda_kernel_launch(BiasedAttnOwnerDecode128Kernel<KvT, MaskT, 1, kRelMode>, lp, args);
      break;
  }
}

template <typename KvT, typename MaskT>
void LaunchOwnerDecode(const OwnerKernelArgs& args, int max_splits, int gqa, cudaStream_t stream) {
  const int total_rows = args.owners * args.seg_rows;
  const dim3 grid(static_cast<unsigned>(max_splits), static_cast<unsigned>(args.heads / gqa),
                  static_cast<unsigned>(total_rows));
  const ggml_cuda_kernel_launch_params lp(grid, dim3(kDecodeWarps * 32), 0, stream);
  if (args.rel_table[0] == nullptr) {
    LaunchOwnerDecodeRel<KvT, MaskT, 0>(args, lp, gqa);
  } else if (args.rel_proj != nullptr && args.rel_dim <= 32) {
    LaunchOwnerDecodeRel<KvT, MaskT, 1>(args, lp, gqa);
  } else {
    LaunchOwnerDecodeRel<KvT, MaskT, 2>(args, lp, gqa);
  }
  if (max_splits > 1) {
    const dim3 cgrid(static_cast<unsigned>(args.heads), static_cast<unsigned>(total_rows), 1);
    const ggml_cuda_kernel_launch_params cp(cgrid, dim3(kCombineWarps * 32), 0, stream);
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
  return PartialTotalBytes(static_cast<std::uint64_t>(splits) * rows * heads);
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
    if (splits > 1) {
      const std::uint64_t total_slots = static_cast<std::uint64_t>(splits) *
                                        static_cast<std::uint64_t>(b.q->ne[1]) *
                                        static_cast<std::uint64_t>(b.q->ne[2]);
      args.partials = reinterpret_cast<float*>(partials.get());
      args.partial_ms = reinterpret_cast<float2*>(partials.get() + PartialAccBytes(total_slots));
    }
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
    const int s = DecodeSplits(launch.device(), chain.want[o], chain.owners);
    if (s > 1) {
      total_slots += static_cast<std::uint64_t>(s) *
                     static_cast<std::uint64_t>(chain.want[o]->src[0]->ne[1]) *
                     static_cast<std::uint64_t>(chain.want[o]->src[0]->ne[2]);
    }
  }
  return PartialTotalBytes(total_slots);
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
    const int s = DecodeSplits(launch.device(), chain.want[o], chain.owners);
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
  const std::uint64_t total_slots = static_cast<std::uint64_t>(cursor);
  return launch.Run(base::Bytes(bytes), [chain, out, bytes, total_slots, gqa, max_splits, splits,
                                         slot_base](ggml_backend_cuda_context& context) {
    ggml_cuda_pool_alloc<std::uint8_t> partials(context.pool());
    if (max_splits > 1) partials.alloc(bytes);

    const BiasedTensors b0 = Unpack(chain.want[0]);
    const std::size_t kv_sz = b0.k->type == GGML_TYPE_F16 ? sizeof(half) : sizeof(float);
    const std::size_t m_sz = b0.mask->type == GGML_TYPE_F16 ? sizeof(half) : sizeof(float);

    OwnerKernelArgs args;
    args.out = static_cast<float*>(out->data);
    if (max_splits > 1) {
      args.partials = reinterpret_cast<float*>(partials.get());
      args.partial_ms = reinterpret_cast<float2*>(partials.get() + PartialAccBytes(total_slots));
    }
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
