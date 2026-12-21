// SPDX-FileCopyrightText: 2023-2024 Tri Dao
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0

// XM2's prefill attention (fa2_prefill.h): FlashAttention-2's forward kernel,
// compute_attn_1rowblock of vllm-project/flash-attention
// 9cd61de38763d712bb6ce56e2a02cc2bf718c89f csrc/flash_attn/src/flash_fwd_kernel.h
// (fa2_source.json), with its traits, CuTe GEMMs and online softmax
// (fa2_kernel_traits.h, fa2_utils.h, fa2_softmax.h) unchanged. Adapted to
// llmpalooza's attention node, which is the port's own part:
// - Q is F32 at any row and head stride: the prologue rounds it to F16 into
//   the swizzled Q tile (FA2 copies an F16 Q with cp.async);
// - masking reads the node's F16 additive mask instead of FA2's causal and
//   window arithmetic: ClassifyTiles marks each (query tile, key tile) hidden,
//   open or mixed, the main loop skips hidden tiles (FA2 skips the blocks its
//   causal and local bounds exclude), adds the mask over mixed ones (as
//   scale * QK + mask, the node's arithmetic: mask / scale before FA2's
//   exp2 scaling) and reads none for open ones;
// - per-head sinks join each row's normalizer at the end (llama.cpp's
//   arithmetic: the sink a logit of no value);
// - output is F32 at any row and head stride, written from the accumulators;
// - no dropout, ALiBi, split-KV, paging or LSE; K/V cells a whole
//   number of key tiles (the caller checks); query tiles run heaviest first.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>

#define FLASH_NAMESPACE llmp_fa2
#include "kernels/ggml/fa2_kernel_traits.h"
#include "kernels/ggml/fa2_mask.h"
#include "kernels/ggml/fa2_prefill.h"
#include "kernels/ggml/fa2_softmax.h"
#include "kernels/ggml/fa2_utils.h"

namespace llmp_fa2 {
namespace {

using Args = llmp::kernels::ggml::fa2::Args;
using AnalyticalMask = llmp::kernels::ggml::fa2::AnalyticalMask;
using AnalyticalMaskKind = llmp::kernels::ggml::fa2::AnalyticalMaskKind;
using PositionMaskMode = llmp::kernels::ggml::fa2::PositionMaskMode;
using OutputType = llmp::kernels::ggml::fa2::OutputType;

__device__ __forceinline__ bool AnalyticalMaskVisibleFromVals(AnalyticalMask am, int row, int cell,
                                                              int q_pos_val, int q_end_val,
                                                              int c_pos_val,
                                                              std::int64_t start_pos) {
  if (am.kind == AnalyticalMaskKind::kCausalRing) {
    const int orig_row = row + am.row_offset;
    if (orig_row >= am.rows) return false;
    if (am.policy == 1) {  // MaskPolicy::kBlock (kAhead)
      const std::int64_t end = start_pos + am.rows;
      if (start_pos >= 0 && end <= am.limit && q_pos_val == start_pos + orig_row && cell < end) {
        const std::int64_t held = cell + ((end - 1 - cell) / am.capacity) * am.capacity;
        return held > q_pos_val || am.window == 0 || std::int64_t{q_pos_val} - held < am.window;
      }
      return false;
    }
    if (am.policy == 2) {  // MaskPolicy::kFrozen
      if (start_pos >= 0 && start_pos <= am.limit && q_pos_val >= start_pos &&
          q_pos_val < am.limit && cell < start_pos) {
        const std::int64_t held = cell + ((start_pos - 1 - cell) / am.capacity) * am.capacity;
        return am.window == 0 || std::int64_t{q_pos_val} - held < am.window;
      }
      return false;
    }
    if (q_pos_val >= 0 && q_pos_val < am.limit) {
      if (am.window == 0) return cell <= q_pos_val && cell < am.limit;
      const std::int64_t distance =
          (std::int64_t{q_pos_val % am.capacity} + am.capacity - cell) % am.capacity;
      return distance < am.window && distance <= q_pos_val;
    }
    return false;
  }
  if (am.kind == AnalyticalMaskKind::kPositions) {
    if (row >= am.rows) return false;
    const std::int64_t pos = q_pos_val;
    const std::int64_t end = q_end_val;
    const std::int64_t cp = c_pos_val;
    if (cp < 0) return false;
    switch (am.mode) {
      case PositionMaskMode::kCausal:
        return cp <= end;
      case PositionMaskMode::kWindow:
        if (cp > end) return false;
        if (am.chunked) {
          return pos >= 0 &&
                 (static_cast<std::uint64_t>(pos) / static_cast<std::uint64_t>(am.window)) ==
                     (static_cast<std::uint64_t>(cp) / static_cast<std::uint64_t>(am.window));
        }
        return pos - cp < am.window;
      case PositionMaskMode::kAhead:
        return cp > pos || am.window == 0 || pos - cp < am.window;
      case PositionMaskMode::kBidirectional:
        return am.window == 0 || llabs(pos - cp) < am.window;
      case PositionMaskMode::kBlock:
        return pos >= 0 && cp < ((pos / am.block) + 1) * am.block;
    }
  }
  return false;
}

__device__ __forceinline__ bool AnalyticalMaskVisibleInline(AnalyticalMask am, int row, int cell) {
  if (am.kind == AnalyticalMaskKind::kDecision) {
    if (row >= am.rows) return false;
    const int owner_r = am.q_tags[(2 * row) + 0];
    if (owner_r < 0) return false;
    const int owner_c = am.cell_tags[(2 * cell) + 0];
    if (owner_r != owner_c) return false;
    const int q_r = am.q_tags[(2 * row) + 1];
    const int q_c = am.cell_tags[(2 * cell) + 1];
    return q_r == -2 || q_c < 0 || q_r == q_c;
  }
  int q_pos_val = -1;
  int q_end_val = -1;
  int c_pos_val = cell;
  std::int64_t start_pos = -1;
  if (am.kind == AnalyticalMaskKind::kCausalRing) {
    const int orig_row = row + am.row_offset;
    if (orig_row >= am.rows) return false;
    q_pos_val = am.q_pos[am.first + orig_row];
    if (am.policy == 1 || am.policy == 2) start_pos = am.q_pos[am.first];
  } else if (am.kind == AnalyticalMaskKind::kPositions) {
    if (row >= am.rows) return false;
    q_pos_val = am.q_pos[row];
    q_end_val = am.q_end != nullptr ? am.q_end[row] : q_pos_val;
    c_pos_val = am.cell_pos[cell];
  }
  return AnalyticalMaskVisibleFromVals(am, row, cell, q_pos_val, q_end_val, c_pos_val, start_pos);
}

__device__ __forceinline__ void StoreOutputZero(void* o, OutputType o_type, std::int64_t idx) {
  if (o_type == OutputType::kBf16) {
    static_cast<__nv_bfloat16*>(o)[idx] = __float2bfloat16(0.0f);
  } else if (o_type == OutputType::kF16) {
    static_cast<half*>(o)[idx] = __float2half(0.0f);
  } else {
    static_cast<float*>(o)[idx] = 0.0f;
  }
}

__device__ __forceinline__ void StoreOutputPair(void* o, OutputType o_type, std::int64_t idx,
                                                float a, float b) {
  if (o_type == OutputType::kBf16) {
    *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(o) + idx) =
        __floats2bfloat162_rn(a, b);
  } else if (o_type == OutputType::kF16) {
    *reinterpret_cast<half2*>(static_cast<half*>(o) + idx) = __floats2half2_rn(a, b);
  } else {
    *reinterpret_cast<float2*>(static_cast<float*>(o) + idx) = make_float2(a, b);
  }
}

// A (query tile, key tile)'s class, one word a pair: the class in the low
// byte; a band's lowest and highest visible diagonal (column - row within the
// tile, -127..127) as signed bytes above it.
enum : std::uint8_t { kHidden = 0, kOpen = 1, kMixed = 2, kBand = 3 };

constexpr std::uint32_t BandEntry(int lo, int hi) {
  return kBand | (static_cast<std::uint32_t>(static_cast<std::uint8_t>(lo)) << 8U) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(hi)) << 16U);
}

// Classifies each tile pair of the mask: hidden (every value -inf), open
// (every value 0), a band (every value 0 or -inf, the zeros exactly the cells
// whose diagonal c - r lies in [lo, hi]: a causal or sliding-window edge,
// which the attention applies by arithmetic, as FA2's own masking does), or
// mixed (anything else: its values are read and added).
template <int kBlockM, int kBlockN>
__global__ void __launch_bounds__(256)
    ClassifyTiles(const half* __restrict__ mask, std::int64_t mask_row, std::int64_t mask_image,
                  int rows, int cells, int n_blocks, std::uint32_t* __restrict__ classes) {
  static_assert(kBlockM <= 128 && kBlockN <= 128, "diagonals fit a signed byte");
  const int nb = blockIdx.x;
  const int mb = blockIdx.y;
  // An image's mask plane and its own classes (grid z: the images).
  mask += static_cast<std::int64_t>(blockIdx.z) * mask_image;
  classes += static_cast<std::int64_t>(blockIdx.z) * gridDim.y * n_blocks;
  const int r_end = min(kBlockM, rows - mb * kBlockM);
  const int col0 = nb * kBlockN;
  constexpr int kVectors = kBlockN / 8;
  int finite = 0;
  int zero = 1;
  int general = 0;  // a value neither 0 nor -inf
  int lo = kBlockN;
  int hi = -kBlockM;
  const half* base = mask + static_cast<std::int64_t>(mb) * kBlockM * mask_row + col0;
  const auto values = [&](int i, float (&f)[8]) {
    const int r = i / kVectors;
    const int c = (i % kVectors) * 8;
    if (col0 + c + 8 <= cells) {
      const uint4 raw = *reinterpret_cast<const uint4*>(base + r * mask_row + c);
      const half2* h = reinterpret_cast<const half2*>(&raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 v = __half22float2(h[j]);
        f[2 * j] = v.x;
        f[2 * j + 1] = v.y;
      }
    } else {
      const half* row_ptr = base + r * mask_row + c;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        f[j] = (col0 + c + j < cells) ? __half2float(row_ptr[j]) : -INFINITY;
      }
    }
    return c - r;  // the first value's diagonal
  };
  for (int i = threadIdx.x; i < r_end * kVectors; i += blockDim.x) {
    float f[8];
    const int d = values(i, f);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const bool is_zero = f[j] == 0.0f;
      finite |= static_cast<int>(isfinite(f[j]));
      zero &= static_cast<int>(is_zero);
      general |= static_cast<int>(!is_zero && f[j] != -INFINITY);
      if (is_zero) {
        lo = min(lo, d + j);
        hi = max(hi, d + j);
      }
    }
  }
  __shared__ int s_lo;
  __shared__ int s_hi;
  if (threadIdx.x == 0) {
    s_lo = kBlockN;
    s_hi = -kBlockM;
  }
  finite = __syncthreads_or(finite);
  zero = __syncthreads_and(zero);
  general = __syncthreads_or(general);
  if (finite == 0 || zero != 0 || general != 0) {
    if (threadIdx.x == 0) {
      classes[static_cast<std::int64_t>(mb) * n_blocks + nb] =
          finite == 0 ? kHidden : (zero != 0 ? kOpen : kMixed);
    }
    return;
  }
  atomicMin(&s_lo, lo);
  atomicMax(&s_hi, hi);
  __syncthreads();
  lo = s_lo;
  hi = s_hi;
  // Zeros and -inf only: a band if no -inf lies on a diagonal inside [lo, hi]
  // (the tile is in cache from the pass above).
  int hole = 0;
  for (int i = threadIdx.x; i < r_end * kVectors; i += blockDim.x) {
    float f[8];
    const int d = values(i, f);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      hole |= static_cast<int>(f[j] != 0.0f && d + j >= lo && d + j <= hi);
  }
  hole = __syncthreads_or(hole);
  if (threadIdx.x == 0) {
    classes[static_cast<std::int64_t>(mb) * n_blocks + nb] = hole != 0 ? kMixed : BandEntry(lo, hi);
  }
}

// Analytical tile classification directly from 1D position arrays (reading
// tens of KB instead of a 134-1070 MB 2D F16 mask). Produces the exact same
// kHidden / kOpen / BandEntry(lo, hi) / kMixed words as ClassifyTiles.
template <int kBlockM, int kBlockN>
__global__ void __launch_bounds__(256)
    ClassifyMaskFromPositions(const __grid_constant__ AnalyticalMask am, int rows, int cells,
                              int n_blocks, std::uint32_t* __restrict__ classes) {
  static_assert(kBlockM <= 128 && kBlockN <= 128, "diagonals fit a signed byte");
  const int nb = blockIdx.x;
  const int mb = blockIdx.y;
  const int row0 = mb * kBlockM;
  const int col0 = nb * kBlockN;
  const int r_end = min(kBlockM, rows - row0);

  __shared__ int s_qpos[kBlockM];
  __shared__ int s_qend[kBlockM];
  __shared__ int s_cpos[kBlockN];
  __shared__ std::int64_t s_start;
  __shared__ int s_lo;
  __shared__ int s_hi;

  if (threadIdx.x == 0) {
    s_lo = kBlockN;
    s_hi = -kBlockM;
    s_start = (am.kind == AnalyticalMaskKind::kCausalRing && (am.policy == 1 || am.policy == 2))
                  ? static_cast<std::int64_t>(am.q_pos[am.first])
                  : -1;
  }
  for (int r = threadIdx.x; r < r_end; r += blockDim.x) {
    const int row = row0 + r;
    if (am.kind == AnalyticalMaskKind::kCausalRing) {
      const int orig_row = row + am.row_offset;
      s_qpos[r] = orig_row < am.rows ? am.q_pos[am.first + orig_row] : -1;
    } else {
      const int qp = row < am.rows ? am.q_pos[row] : -1;
      s_qpos[r] = qp;
      s_qend[r] = (row < am.rows && am.q_end != nullptr) ? am.q_end[row] : qp;
    }
  }
  if (am.kind == AnalyticalMaskKind::kPositions) {
    for (int c = threadIdx.x; c < kBlockN; c += blockDim.x) {
      s_cpos[c] = (col0 + c < cells) ? am.cell_pos[col0 + c] : -1;
    }
  }
  __syncthreads();

  const std::int64_t start_pos = s_start;
  int finite = 0;
  int zero = 1;
  int lo = kBlockN;
  int hi = -kBlockM;
  const int total = r_end * kBlockN;
  for (int i = threadIdx.x; i < total; i += blockDim.x) {
    const int r = i / kBlockN;
    const int c = i % kBlockN;
    const int qp = s_qpos[r];
    const int qe = am.kind == AnalyticalMaskKind::kPositions ? s_qend[r] : qp;
    const int cp = am.kind == AnalyticalMaskKind::kPositions ? s_cpos[c] : (col0 + c);
    const bool vis = (col0 + c < cells) &&
                     AnalyticalMaskVisibleFromVals(am, row0 + r, col0 + c, qp, qe, cp, start_pos);
    finite |= static_cast<int>(vis);
    zero &= static_cast<int>(vis);
    if (vis) {
      const int d = c - r;
      lo = min(lo, d);
      hi = max(hi, d);
    }
  }
  finite = __syncthreads_or(finite);
  zero = __syncthreads_and(zero);
  if (finite == 0 || zero != 0) {
    if (threadIdx.x == 0) {
      classes[static_cast<std::int64_t>(mb) * n_blocks + nb] = finite == 0 ? kHidden : kOpen;
    }
    return;
  }
  atomicMin(&s_lo, lo);
  atomicMax(&s_hi, hi);
  __syncthreads();
  lo = s_lo;
  hi = s_hi;

  int hole = 0;
  for (int i = threadIdx.x; i < total; i += blockDim.x) {
    const int r = i / kBlockN;
    const int c = i % kBlockN;
    const int d = c - r;
    if (d >= lo && d <= hi) {
      const int qp = s_qpos[r];
      const int qe = am.kind == AnalyticalMaskKind::kPositions ? s_qend[r] : qp;
      const int cp = am.kind == AnalyticalMaskKind::kPositions ? s_cpos[c] : (col0 + c);
      const bool vis = (col0 + c < cells) &&
                       AnalyticalMaskVisibleFromVals(am, row0 + r, col0 + c, qp, qe, cp, start_pos);
      hole |= static_cast<int>(!vis);
    }
  }
  hole = __syncthreads_or(hole);
  if (threadIdx.x == 0) {
    classes[static_cast<std::int64_t>(mb) * n_blocks + nb] = hole != 0 ? kMixed : BandEntry(lo, hi);
  }
}

// Analytical tile classification for structured decision attention
// (AnalyticalMaskKind::kDecision) directly from 1D (owner_id, q_id) tag pairs.
// Marks each (query tile, key tile) as kHidden (skipped O(1)), kOpen (unmasked
// Tensor Core MMA), or kMixed (register-level 3-instruction predicate).
template <int kBlockM, int kBlockN>
__global__ void __launch_bounds__(256)
    ClassifyDecisionTiles(const __grid_constant__ AnalyticalMask am, int rows, int cells,
                          int n_blocks, std::uint32_t* __restrict__ classes) {
  const int nb = blockIdx.x;
  const int mb = blockIdx.y;
  const int row0 = mb * kBlockM;
  const int col0 = nb * kBlockN;
  const int r_end = min(kBlockM, rows - row0);
  const int c_end = min(kBlockN, cells - col0);

  __shared__ int s_owner_r[kBlockM];
  __shared__ int s_q_r[kBlockM];
  __shared__ int s_owner_c[kBlockN];
  __shared__ int s_q_c[kBlockN];

  for (int r = threadIdx.x; r < r_end; r += blockDim.x) {
    const int row = row0 + r;
    s_owner_r[r] = row < am.rows ? am.q_tags[(2 * row) + 0] : -1;
    s_q_r[r] = row < am.rows ? am.q_tags[(2 * row) + 1] : -1;
  }
  for (int c = threadIdx.x; c < kBlockN; c += blockDim.x) {
    const int col = col0 + c;
    s_owner_c[c] = col < cells ? am.cell_tags[(2 * col) + 0] : -1;
    s_q_c[c] = col < cells ? am.cell_tags[(2 * col) + 1] : -1;
  }
  __syncthreads();

  int any_vis = 0;
  int all_vis = 1;
  const int total = r_end * kBlockN;
  for (int i = threadIdx.x; i < total; i += blockDim.x) {
    const int r = i / kBlockN;
    const int c = i % kBlockN;
    const int owner_r = s_owner_r[r];
    const int owner_c = s_owner_c[c];
    const int q_r = s_q_r[r];
    const int q_c = s_q_c[c];
    const bool vis = (c < c_end) && (owner_r >= 0) && (owner_r == owner_c) &&
                     (q_r == -2 || q_c < 0 || q_r == q_c);
    any_vis |= static_cast<int>(vis);
    all_vis &= static_cast<int>(vis);
  }
  any_vis = __syncthreads_or(any_vis);
  all_vis = __syncthreads_and(all_vis);
  if (threadIdx.x == 0) {
    classes[static_cast<std::int64_t>(mb) * n_blocks + nb] =
        any_vis == 0 ? kHidden : (all_vis != 0 ? kOpen : kMixed);
  }
}

// The visible key tiles of one query tile's row of classes lie in
// [x, y] (y -1: none). A warp reads 32 classes a load and a ballot takes the
// highest (then the lowest) visible one, so a run of hidden tiles above a
// causal diagonal or below a window costs one load per 32 tiles rather than
// one dependent load each. Out of line: inlined, it tipped ptxas into
// spilling the D256 kernel's accumulators. Every thread of a warp calls it.
__device__ __noinline__ int2 VisibleRange(const std::uint32_t* __restrict__ cls, int n_blocks) {
  const int lane = static_cast<int>(threadIdx.x % 32);
  const auto visible = [&](int i) { return (cls[i] & 0xFFU) != kHidden; };
  int hi = -1;
  for (int base = n_blocks - 1; base >= 0; base -= 32) {
    const unsigned seen = __ballot_sync(0xFFFFFFFFU, base - lane >= 0 && visible(base - lane));
    if (seen != 0U) {
      hi = base - (__ffs(static_cast<int>(seen)) - 1);
      break;
    }
  }
  int lo = 0;
  for (int base = 0; base <= hi; base += 32) {
    const unsigned seen = __ballot_sync(0xFFFFFFFFU, base + lane <= hi && visible(base + lane));
    if (seen != 0U) {
      lo = base + __ffs(static_cast<int>(seen)) - 1;
      break;
    }
  }
  return make_int2(lo, hi);
}

// Shared memory a multiprocessor holds on the devices the bands cover (sm_86
// and GB10's sm_121: 100 KiB, 1 KiB of it reserved a resident block). Another
// device entering the bands should query cudaDevAttrMaxSharedMemoryPerMultiprocessor.
constexpr int kSmemPerSm = 100 * 1024;
constexpr int kSmemReservedPerBlock = 1024;
constexpr int BlocksPerSm(int bytes) { return kSmemPerSm / (bytes + kSmemReservedPerBlock); }

// The staged mask tile's bytes beyond FA2's own shared memory: 128-row tiles
// whose blocks a multiprocessor holds stay as many with it (D128: one either
// way); elsewhere (D64's and D96's two blocks) the mask is read from global
// memory, into registers before the product on 64-row tiles.
template <typename KT>
constexpr int MaskSmemBytes() {
  constexpr int bytes = KT::kBlockM * (KT::kBlockN + 8) * static_cast<int>(sizeof(half));
  return KT::kBlockM == 128 && BlocksPerSm(KT::kSmemSize + bytes) == BlocksPerSm(KT::kSmemSize)
             ? bytes
             : 0;
}

constexpr int kRelSmemMaxDim = 16;

template <typename KT, bool kBiased = false>
constexpr int SmemBytes() {
  return KT::kSmemSize + MaskSmemBytes<KT>() +
         (kBiased ? (KT::kBlockM + KT::kBlockN) * static_cast<int>(sizeof(int)) : 0);
}

template <typename KT>
constexpr int RelSmemBytes() {
  constexpr int bytes = KT::kBlockM * kRelSmemMaxDim * static_cast<int>(sizeof(float));
  return (SmemBytes<KT, true>() + bytes) <= (kSmemPerSm - kSmemReservedPerBlock) ? bytes : 0;
}

// kMasked false: a node without a mask (every cell visible), its instance
// free of the mask paths' code and live values.
// kBiased true: applies optional per-distance relative-position bias
// (rel_table or factored rel_states @ rel_proj, q_pos, cell_pos) and optional
// per-row sinks (row_sinks). kRelMode: 0 = precomputed rel_table, 1 = factored
// rel_dim==16 aligned smem fast path (zero inner loops -> zero ptxas spill),
// 2 = factored generic rel_dim.
template <typename KT, bool kMasked, bool kBiased = false, int kRelMode = 0>
__global__ void __launch_bounds__(KT::kNThreads, KT::Is_Q_in_regs ? 2 : 1)
    Forward(const __grid_constant__ Args p) {
  using Element = typename KT::Element;
  constexpr int kBlockM = KT::kBlockM;
  constexpr int kBlockN = KT::kBlockN;
  constexpr int kHeadDim = KT::kHeadDim;
  constexpr int kNThreads = KT::kNThreads;
  constexpr bool kMaskSmem = MaskSmemBytes<KT>() != 0;
  constexpr int kMaskStride = kBlockN + 8;

  extern __shared__ char smem_[];
  const int tidx = threadIdx.x;
  // Heaviest query tiles first: under a causal mask the last tiles read the most keys.
  const int m_block = gridDim.x - 1 - blockIdx.x;
  const int bidh = blockIdx.y;
  const int n_blocks = (p.cells + kBlockN - 1) / kBlockN;
  // Grid z: the images, each its own queries, keys, values, mask plane,
  // classes and output at the images' strides.
  const auto image = static_cast<std::int64_t>(blockIdx.z);
  const std::uint32_t* cls =
      kMasked && p.classes != nullptr
          ? p.classes + ((p.mask_image != 0 ? image : 0) * gridDim.x + m_block) *
                            static_cast<std::int64_t>(n_blocks)
          : nullptr;
  const auto klass = [&](int n) { return cls != nullptr ? cls[n] & 0xFFU : kOpen; };
  const auto hidden = [&](int n) { return klass(n) == kHidden; };
  // The key tiles any row of this query tile sees lie in [n_min, n]; the
  // loop's own search (for hidden tiles between) stops at n_min. Only the
  // two-block D256 tile searches so: on the others the ballot measured
  // 0.98-0.995x of the serial search (D64 and D128 on GB10, D256's 64 x 64 on
  // sm_86; docs/experiments/m35-xm2d), so they keep main's code unchanged.
  // (A runtime zero bound, even a constant one, moved ptxas's D128 register
  // allocation: the others compare against a literal.)
  constexpr bool kRange = KT::Is_Q_in_regs;
  int n = n_blocks - 1;
  int n_min = 0;
  const auto lowest = [&] {
    if constexpr (kRange) {
      return n_min;
    } else {
      return 0;
    }
  };
  if constexpr (kRange) {
    if (cls != nullptr) {
      const int2 range = VisibleRange(cls, n_blocks);
      n = range.y;
      n_min = range.x;
    }
  }

  const std::int64_t o_base = image * p.o_image + bidh * p.o_head;
  const int row0 = m_block * kBlockM;

  typename KT::TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_thread_slice(tidx);
  Tensor acc_o = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kHeadDim>>{});
  Tensor caccO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
  Tensor taccOcO = thr_mma.partition_C(caccO);
  clear(acc_o);

  if constexpr (!kRange) {
    while (n >= 0 && hidden(n)) --n;
  }
  if (n < 0) {  // every cell hidden from every row of the tile: zeros (patch 0007's convention)
#pragma unroll
    for (int i = 0; i < size(acc_o); ++i) {
      const int row = row0 + get<0>(taccOcO(i));
      if (row < p.rows) {
        StoreOutputZero(p.o, p.o_type, o_base + row * p.o_row + get<1>(taccOcO(i)));
      }
    }
    return;
  }

  Tensor sQ =
      make_tensor(make_smem_ptr(reinterpret_cast<Element*>(smem_)), typename KT::SmemLayoutQ{});
  // Share_Q_K_smem: Q moves to registers before the first K copy overwrites it.
  Tensor sK =
      make_tensor(sQ.data() + (KT::Share_Q_K_smem ? 0 : size(sQ)), typename KT::SmemLayoutKV{});
  Tensor sV = make_tensor(sK.data() + size(sK), typename KT::SmemLayoutKV{});
  Tensor sVt = make_tensor(sV.data(), typename KT::SmemLayoutVtransposed{});
  Tensor sVtNoSwizzle = make_tensor(sV.data().get(), typename KT::SmemLayoutVtransposedNoSwizzle{});

  const int kv_head = bidh / (p.heads / p.kv_heads);
  Tensor mK = make_tensor(make_gmem_ptr(const_cast<Element*>(static_cast<const Element*>(p.k)) +
                                        image * p.k_image + kv_head * p.k_head),
                          make_shape(p.cells, Int<kHeadDim>{}), make_stride(p.k_row, _1{}));
  Tensor gK = local_tile(mK, Shape<Int<kBlockN>, Int<kHeadDim>>{}, make_coord(_, 0));
  Tensor mV = make_tensor(make_gmem_ptr(const_cast<Element*>(static_cast<const Element*>(p.v)) +
                                        image * p.v_image + kv_head * p.v_head),
                          make_shape(p.cells, Int<kHeadDim>{}), make_stride(p.v_row, _1{}));
  Tensor gV = local_tile(mV, Shape<Int<kBlockN>, Int<kHeadDim>>{}, make_coord(_, 0));

  typename KT::GmemTiledCopyQKV gmem_tiled_copy_QKV;
  auto gmem_thr_copy_QKV = gmem_tiled_copy_QKV.get_thread_slice(tidx);
  Tensor tKgK = gmem_thr_copy_QKV.partition_S(gK);
  Tensor tKsK = gmem_thr_copy_QKV.partition_D(sK);
  Tensor tVgV = gmem_thr_copy_QKV.partition_S(gV);
  Tensor tVsV = gmem_thr_copy_QKV.partition_D(sV);

  Tensor tSrQ = thr_mma.partition_fragment_A(sQ);
  Tensor tSrK = thr_mma.partition_fragment_B(sK);
  Tensor tOrVt = thr_mma.partition_fragment_B(sVtNoSwizzle);

  auto smem_tiled_copy_Q = make_tiled_copy_A(typename KT::SmemCopyAtom{}, tiled_mma);
  auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tidx);
  Tensor tSsQ = smem_thr_copy_Q.partition_S(sQ);
  auto smem_tiled_copy_K = make_tiled_copy_B(typename KT::SmemCopyAtom{}, tiled_mma);
  auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx);
  Tensor tSsK = smem_thr_copy_K.partition_S(sK);
  auto smem_tiled_copy_V = make_tiled_copy_B(typename KT::SmemCopyAtomTransposed{}, tiled_mma);
  auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
  Tensor tOsVt = smem_thr_copy_V.partition_S(sVt);

  Tensor cKV = make_identity_tensor(make_shape(size<0>(sK), size<1>(sK)));
  Tensor tKVcKV = gmem_thr_copy_QKV.partition_S(cKV);
  Tensor tKVpKV = make_tensor<bool>(make_shape(size<2>(tKsK)));

  Tensor caccS = make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
  Tensor taccScS = thr_mma.partition_C(caccS);

  // 128-row tiles stage a mixed tile's mask in shared memory, copied with
  // its K tile (one cp.async group) and read conflict-free (rows padded by 8
  // halves); 64-row tiles read it into registers (below).
  const half* mask =
      static_cast<const half*>(p.mask) + (p.mask != nullptr ? image * p.mask_image : 0);
  half* s_mask = reinterpret_cast<half*>(smem_ + KT::kSmemSize);
  [[maybe_unused]] int* s_qpos =
      reinterpret_cast<int*>(smem_ + KT::kSmemSize + MaskSmemBytes<KT>());
  [[maybe_unused]] int* s_cpos = s_qpos + kBlockM;
  [[maybe_unused]] float* s_rel = reinterpret_cast<float*>(s_cpos + kBlockN);
  __shared__ int s_cpos_wmax[KT::kNWarps];
  constexpr bool kHasRelSmem = (kRelMode != 0) && (RelSmemBytes<KT>() != 0);
  const bool use_rel_smem = kHasRelSmem && p.rel_dim > 0 && p.rel_dim <= kRelSmemMaxDim;
  if constexpr (kBiased) {
    if (p.rel_table != nullptr) {
      for (int i = tidx; i < kBlockM; i += kNThreads) {
        const int row = row0 + i;
        s_qpos[i] = row < p.rows ? p.q_pos[static_cast<std::int64_t>(row) * p.q_pos_stride] : -1;
      }
      if constexpr (kHasRelSmem) {
        if (use_rel_smem) {
          const int total = kBlockM * p.rel_dim;
          const float* rel_head_ptr = p.rel_table + static_cast<std::int64_t>(bidh) * p.rel_head;
          for (int i = tidx; i < total; i += kNThreads) {
            const int m = i / p.rel_dim;
            const int d = i % p.rel_dim;
            const int row = row0 + m;
            s_rel[i] = row < p.rows ? rel_head_ptr[static_cast<std::int64_t>(row) * p.rel_row +
                                                   static_cast<std::int64_t>(d) * p.rel_dist]
                                    : 0.0f;
          }
        }
      }
    }
  }
  const auto stage_mask = [&](int tile_n) {
    if constexpr (kMaskSmem) {
      if (p.mask == nullptr || klass(tile_n) != kMixed) return;
      constexpr int kChunks = kBlockN / 8;  // 16-byte copies a row
      const int col0 = tile_n * kBlockN;
      const half* src = mask + col0;
#pragma unroll
      for (int i = tidx; i < kBlockM * kChunks; i += kNThreads) {
        const int r = i / kChunks;
        const int c = (i % kChunks) * 8;
        if (row0 + r < p.rows) {
          if (col0 + c + 8 <= p.cells) {
            const auto dst =
                static_cast<unsigned>(__cvta_generic_to_shared(s_mask + r * kMaskStride + c));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst),
                         "l"(src + static_cast<std::int64_t>(row0 + r) * p.mask_row + c));
          } else {
            const half* row_src = src + static_cast<std::int64_t>(row0 + r) * p.mask_row + c;
            half* row_dst = s_mask + r * kMaskStride + c;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              row_dst[j] = (col0 + c + j < p.cells) ? row_src[j] : __float2half(-INFINITY);
            }
          }
        }
      }
    }
  };
  const int tail_n = p.cells - n * kBlockN;
  const bool partial_first = (tail_n < kBlockN);
  const auto copy_first_k = [&] {
    if (partial_first) {
      FLASH_NAMESPACE::copy</*Is_even_MN=*/false, /*Is_even_K=*/true, /*Clear_OOB_MN=*/true>(
          gmem_tiled_copy_QKV, tKgK(_, _, _, n), tKsK, tKVcKV, tKVpKV, tail_n);
    } else {
      FLASH_NAMESPACE::copy</*Is_even_MN=*/true, /*Is_even_K=*/true>(
          gmem_tiled_copy_QKV, tKgK(_, _, _, n), tKsK, tKVcKV, tKVpKV);
    }
    stage_mask(n);
    cute::cp_async_fence();
  };
  if constexpr (!KT::Share_Q_K_smem) copy_first_k();

  // Q: F16 rows copied directly or F32 rows rounded to F16 into the swizzled tile;
  // rows past the end are zero. Loaded while the first K tile (and its mask) copies in.
  // Eight values a thread a step: FA2's swizzle keeps each aligned run of 8
  // columns contiguous (one 16-byte store), as its own 128-bit Q copies need.
  {
    static_assert(kHeadDim % 8 == 0);
    if (p.q_is_f16) {
      const half* q = static_cast<const half*>(p.q) + image * p.q_image + bidh * p.q_head;
#pragma unroll 4
      for (int i = tidx; i < kBlockM * (kHeadDim / 8); i += kNThreads) {
        const int m = i / (kHeadDim / 8);
        const int d = 8 * (i % (kHeadDim / 8));
        const int row = row0 + m;
        uint4 raw = make_uint4(0U, 0U, 0U, 0U);
        if (row < p.rows) {
          raw = *reinterpret_cast<const uint4*>(q + row * p.q_row + d);
        }
        *reinterpret_cast<uint4*>(&sQ(m, d)) = raw;
      }
    } else {
      const float* q = static_cast<const float*>(p.q) + image * p.q_image + bidh * p.q_head;
#pragma unroll 4
      for (int i = tidx; i < kBlockM * (kHeadDim / 8); i += kNThreads) {
        const int m = i / (kHeadDim / 8);
        const int d = 8 * (i % (kHeadDim / 8));
        const int row = row0 + m;
        float4 lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 hi = lo;
        if (row < p.rows) {
          const auto* src = reinterpret_cast<const float4*>(q + row * p.q_row + d);
          lo = src[0];
          hi = src[1];
        }
        const half2 packed[4] = {__floats2half2_rn(lo.x, lo.y), __floats2half2_rn(lo.z, lo.w),
                                 __floats2half2_rn(hi.x, hi.y), __floats2half2_rn(hi.z, hi.w)};
        *reinterpret_cast<uint4*>(&sQ(m, d)) = *reinterpret_cast<const uint4*>(packed);
      }
    }
  }
  if constexpr (KT::Is_Q_in_regs) {
    __syncthreads();
    Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
    cute::copy(smem_tiled_copy_Q, tSsQ, tSrQ_copy_view);
    __syncthreads();
  }
  if constexpr (KT::Share_Q_K_smem) copy_first_k();

  FLASH_NAMESPACE::Softmax<2 * size<1>(acc_o)> softmax;
  const bool has_softcap = p.softcap > 0.0f;
  const float softcap_inv = has_softcap ? (p.scale / p.softcap) : 0.0f;
  const float post_scale = has_softcap ? p.softcap : p.scale;
  const float inv_scale = 1.0f / post_scale;
  const float scale_log2 = post_scale * static_cast<float>(M_LOG2E);

  // One key tile. kEdge: the first tile, or a band or mixed one (the mask
  // applied, Check_inf); otherwise an open tile after the first, FA2's
  // unmasked steps (no mask code, no -inf check: every score is finite).
  bool first = true;
  const auto step = [&](auto edge) __attribute__((always_inline)) -> int {
    constexpr bool kEdge = decltype(edge)::value;
    Tensor acc_s = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});
    clear(acc_s);
    if constexpr (kBiased) {
      if (p.rel_table != nullptr) {
        const int col0 = n * kBlockN;
        int wmax = -1;
        for (int i = tidx; i < kBlockN; i += kNThreads) {
          const int col = col0 + i;
          const int cp =
              (col < p.cells) ? p.cell_pos[static_cast<std::int64_t>(col) * p.cell_pos_stride] : -1;
          s_cpos[i] = cp;
          wmax = max(wmax, cp);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          wmax = max(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
        }
        if ((tidx & 31) == 0) s_cpos_wmax[tidx >> 5] = wmax;
      }
    }
    FLASH_NAMESPACE::cp_async_wait<0>();
    __syncthreads();
    if (kEdge && partial_first && first) {
      FLASH_NAMESPACE::copy</*Is_even_MN=*/false, /*Is_even_K=*/true, /*Clear_OOB_MN=*/true>(
          gmem_tiled_copy_QKV, tVgV(_, _, _, n), tVsV, tKVcKV, tKVpKV, tail_n);
    } else {
      FLASH_NAMESPACE::copy</*Is_even_MN=*/true, /*Is_even_K=*/true>(
          gmem_tiled_copy_QKV, tVgV(_, _, _, n), tVsV, tKVcKV, tKVpKV);
    }
    cute::cp_async_fence();
    // The next visible tile and this one's class, read before the product so the
    // loads' latency hides behind it rather than stalling the next K copy.
    int next = n - 1;
    while (next >= lowest() && hidden(next)) --next;
    const std::uint32_t entry = kEdge && cls != nullptr ? cls[n] : kOpen;
    const bool mixed = kEdge && (entry & 0xFFU) == kMixed;
    const bool band = kEdge && (entry & 0xFFU) == kBand;
    // A mixed tile's mask values, two adjacent columns a load (the C
    // fragment's pairs): from the staged shared copy where there is one;
    // otherwise from global memory, into registers before the product on
    // 64-row tiles (16 a thread) so their latency hides behind it, after it
    // on 128-row ones (whose 32 or 64 would spill).
    constexpr bool kPrefetch =
        !kMaskSmem && !KT::Is_Q_in_regs && decltype(size(acc_s))::value <= 32;
    [[maybe_unused]] const half* tile = mask + n * kBlockN;
    const auto bias_at = [&](int i) {
      const int r = get<0>(taccScS(i));
      const int c = get<1>(taccScS(i));
      if (row0 + r >= p.rows) return __float2half2_rn(0.0f);
      if constexpr (kMaskSmem) {
        return *reinterpret_cast<const half2*>(s_mask + r * kMaskStride + c);
      } else {
        const int col = n * kBlockN + c;
        if (col + 2 <= p.cells) {
          return *reinterpret_cast<const half2*>(tile + (row0 + r) * p.mask_row + c);
        }
        const half* row_src = tile + (row0 + r) * p.mask_row + c;
        const half lo = (col < p.cells) ? row_src[0] : __float2half(-INFINITY);
        const half hi = (col + 1 < p.cells) ? row_src[1] : __float2half(-INFINITY);
        return __halves2half2(lo, hi);
      }
    };
    [[maybe_unused]] half2 bias[kPrefetch ? decltype(size(acc_s))::value / 2 : 1];
    if constexpr (kPrefetch) {
      if (mixed && p.mask != nullptr) {
#pragma unroll
        for (int i = 0; i < size(acc_s); i += 2) bias[i / 2] = bias_at(i);
      }
    }

    FLASH_NAMESPACE::gemm</*A_in_regs=*/KT::Is_Q_in_regs>(acc_s, tSrQ, tSrK, tSsQ, tSsK, tiled_mma,
                                                          smem_tiled_copy_Q, smem_tiled_copy_K,
                                                          smem_thr_copy_Q, smem_thr_copy_K);
    if (has_softcap) {
      FLASH_NAMESPACE::apply_softcap(acc_s, softcap_inv);
    }
    if constexpr (kEdge && !kMasked) {
      if (partial_first && first) {
#pragma unroll
        for (int i = 0; i < size(acc_s); ++i) {
          if (get<1>(taccScS(i)) >= tail_n) acc_s(i) = -INFINITY;
        }
      }
    }
    if (band) {  // visible exactly where lo <= column - row <= hi (the mask's zeros)
      // FA2's local mask over the tile's own coordinates: as many key as query
      // positions (no offset), the window lo below and hi above the diagonal.
      Tensor scores =
          make_tensor(acc_s.data(), FLASH_NAMESPACE::convert_layout_acc_rowcol(acc_s.layout()));
      FLASH_NAMESPACE::apply_mask_local</*HasWSLeft=*/true>(
          scores, 0, kBlockN, (tidx / 32) * 16 + (tidx % 32) / 4, kBlockN, KT::kNWarps * 16,
          -static_cast<int>(static_cast<std::int8_t>((entry >> 8U) & 0xFFU)),
          static_cast<int>(static_cast<std::int8_t>((entry >> 16U) & 0xFFU)));
    }
    if constexpr (kMasked) {
      if (mixed) {
        if (p.mask != nullptr) {
#pragma unroll
          for (int i = 0; i < size(acc_s); i += 2) {
            half2 b;
            if constexpr (kPrefetch) {
              b = bias[i / 2];
            } else {
              b = bias_at(i);
            }
            const float2 m = __half22float2(b);
            acc_s(i) = (m.x == -INFINITY) ? -INFINITY : (acc_s(i) + m.x * inv_scale);
            acc_s(i + 1) = (m.y == -INFINITY) ? -INFINITY : (acc_s(i + 1) + m.y * inv_scale);
          }
        } else {
          const int col0 = n * kBlockN;
#pragma unroll
          for (int i = 0; i < size(acc_s); ++i) {
            const int row = row0 + get<0>(taccScS(i));
            const int col = col0 + get<1>(taccScS(i));
            if (row < p.rows &&
                (col >= p.cells || !AnalyticalMaskVisibleInline(p.analytical_mask, row, col))) {
              acc_s(i) = -INFINITY;
            }
          }
        }
      }
    }
    if constexpr (kBiased) {
      if (p.rel_table != nullptr) {
        int tile_max_cp = -1;
#pragma unroll
        for (int w = 0; w < KT::kNWarps; ++w) tile_max_cp = max(tile_max_cp, s_cpos_wmax[w]);
        if (tile_max_cp >= 0) {
          Tensor scores =
              make_tensor(acc_s.data(), FLASH_NAMESPACE::convert_layout_acc_rowcol(acc_s.layout()));
          const int lane_id = tidx & 31;
          const int row_idx_offset = (tidx / 32) * 16 + lane_id / 4;
          const int col_idx_offset = (lane_id % 4) * 2;
          constexpr int warp_row_stride = KT::kNWarps * 16;
          if constexpr (kRelMode == 1) {
#pragma unroll
            for (int m_rep = 0; m_rep < size<0, 1>(scores); ++m_rep) {
#pragma unroll
              for (int ii = 0; ii < size<0, 0>(scores); ++ii) {
                const int r = row_idx_offset + m_rep * warp_row_stride + ii * 8;
                const int row = row0 + r;
                if (row < p.rows) {
                  const int qp = s_qpos[r];
                  if (static_cast<std::int64_t>(qp) - tile_max_cp < p.rel_extent) {
                    const auto* rs4 = reinterpret_cast<const float4*>(s_rel + r * 16);
#pragma unroll
                    for (int nj = 0; nj < size<1, 1>(scores); ++nj) {
#pragma unroll
                      for (int jj = 0; jj < size<1, 0>(scores); ++jj) {
                        float& sc = scores(make_coord(ii, m_rep), make_coord(jj, nj));
                        if (sc > -INFINITY) {
                          const int c = col_idx_offset + nj * 8 + jj;
                          const int cp = s_cpos[c];
                          const std::int64_t dist =
                              static_cast<std::int64_t>(qp) - static_cast<std::int64_t>(cp);
                          if (cp >= 0 && dist >= 0 && dist < p.rel_extent) {
                            const auto* rp4 = reinterpret_cast<const float4*>(
                                p.rel_proj + dist * p.rel_proj_extent);
                            float rb = 0.0f;
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                              const float4 a = rs4[k];
                              const float4 b = rp4[k];
                              rb = fmaf(a.x, b.x, rb);
                              rb = fmaf(a.y, b.y, rb);
                              rb = fmaf(a.z, b.z, rb);
                              rb = fmaf(a.w, b.w, rb);
                            }
                            sc += rb * inv_scale;
                          }
                        }
                      }
                    }
                  }
                }
              }
            }
          } else if constexpr (kRelMode == 2) {
#pragma unroll
            for (int m_rep = 0; m_rep < size<0, 1>(scores); ++m_rep) {
#pragma unroll
              for (int ii = 0; ii < size<0, 0>(scores); ++ii) {
                const int r = row_idx_offset + m_rep * warp_row_stride + ii * 8;
                const int row = row0 + r;
                if (row < p.rows) {
                  const int qp = s_qpos[r];
                  if (static_cast<std::int64_t>(qp) - tile_max_cp < p.rel_extent) {
                    const float* rs_ptr =
                        use_rel_smem ? (s_rel + r * p.rel_dim)
                                     : (p.rel_table + static_cast<std::int64_t>(bidh) * p.rel_head +
                                        static_cast<std::int64_t>(row) * p.rel_row);
                    const std::int64_t rs_step = use_rel_smem ? 1 : p.rel_dist;
#pragma unroll
                    for (int nj = 0; nj < size<1, 1>(scores); ++nj) {
#pragma unroll
                      for (int jj = 0; jj < size<1, 0>(scores); ++jj) {
                        float& sc = scores(make_coord(ii, m_rep), make_coord(jj, nj));
                        if (sc > -INFINITY) {
                          const int c = col_idx_offset + nj * 8 + jj;
                          const int cp = s_cpos[c];
                          const std::int64_t dist =
                              static_cast<std::int64_t>(qp) - static_cast<std::int64_t>(cp);
                          if (cp >= 0 && dist >= 0 && dist < p.rel_extent) {
                            const float* rp = p.rel_proj + dist * p.rel_proj_extent;
                            float rb = 0.0f;
#pragma unroll 1
                            for (int k = 0; k < p.rel_dim; ++k) {
                              rb = fmaf(rs_ptr[static_cast<std::int64_t>(k) * rs_step],
                                        rp[static_cast<std::int64_t>(k) * p.rel_proj_dim], rb);
                            }
                            sc += rb * inv_scale;
                          }
                        }
                      }
                    }
                  }
                }
              }
            }
          } else {
#pragma unroll
            for (int m_rep = 0; m_rep < size<0, 1>(scores); ++m_rep) {
#pragma unroll
              for (int ii = 0; ii < size<0, 0>(scores); ++ii) {
                const int r = row_idx_offset + m_rep * warp_row_stride + ii * 8;
                const int row = row0 + r;
                if (row < p.rows) {
                  const int qp = s_qpos[r];
                  if (static_cast<std::int64_t>(qp) - tile_max_cp < p.rel_extent) {
                    const float* rel_base = p.rel_table +
                                            static_cast<std::int64_t>(bidh) * p.rel_head +
                                            static_cast<std::int64_t>(row) * p.rel_row;
#pragma unroll
                    for (int nj = 0; nj < size<1, 1>(scores); ++nj) {
#pragma unroll
                      for (int jj = 0; jj < size<1, 0>(scores); ++jj) {
                        float& sc = scores(make_coord(ii, m_rep), make_coord(jj, nj));
                        if (sc > -INFINITY) {
                          const int c = col_idx_offset + nj * 8 + jj;
                          const int cp = s_cpos[c];
                          const std::int64_t dist =
                              static_cast<std::int64_t>(qp) - static_cast<std::int64_t>(cp);
                          if (cp >= 0 && dist >= 0 && dist < p.rel_extent) {
                            sc += rel_base[dist * p.rel_dist] * inv_scale;
                          }
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }

    FLASH_NAMESPACE::cp_async_wait<0>();
    __syncthreads();
    if (next >= lowest()) {
      FLASH_NAMESPACE::copy</*Is_even_MN=*/true, /*Is_even_K=*/true>(
          gmem_tiled_copy_QKV, tKgK(_, _, _, next), tKsK, tKVcKV, tKVpKV);
      stage_mask(next);
      cute::cp_async_fence();
    }

    if constexpr (kEdge) {
      if (first) {
        softmax.template softmax_rescale_o</*Is_first=*/true, /*Check_inf=*/true>(acc_s, acc_o,
                                                                                  scale_log2);
      } else {
        softmax.template softmax_rescale_o</*Is_first=*/false, /*Check_inf=*/true>(acc_s, acc_o,
                                                                                   scale_log2);
      }
      first = false;
    } else {
      softmax.template softmax_rescale_o</*Is_first=*/false, /*Check_inf=*/kBiased>(acc_s, acc_o,
                                                                                    scale_log2);
    }

    Tensor rP = FLASH_NAMESPACE::convert_type<Element>(acc_s);
    Tensor tOrP = make_tensor(
        rP.data(), FLASH_NAMESPACE::convert_layout_acc_Aregs<typename KT::TiledMma>(rP.layout()));
    FLASH_NAMESPACE::gemm_rs(acc_o, tOrP, tOrVt, tOsVt, tiled_mma, smem_tiled_copy_V,
                             smem_thr_copy_V);
    return next;
  };
  n = step(cute::true_type{});
  while (n >= lowest()) {
    n = klass(n) == kOpen ? step(cute::false_type{}) : step(cute::true_type{});
  }

  // Normalize, the sink joining each row's sum; rows with nothing visible and no sink are zero.
  FLASH_NAMESPACE::SumOp<float> sum_op;
  FLASH_NAMESPACE::quad_allreduce_(softmax.row_sum, softmax.row_sum, sum_op);
  Tensor acc_o_rowcol =
      make_tensor(acc_o.data(), FLASH_NAMESPACE::convert_layout_acc_rowcol(acc_o.layout()));
  const float head_sink = p.sinks != nullptr ? p.sinks[bidh] * inv_scale : -INFINITY;
  const int lane_id = tidx & 31;
  const int row_idx_offset = (tidx / 32) * 16 + lane_id / 4;
  constexpr int warp_row_stride = KT::kNWarps * 16;
#pragma unroll
  for (int mi = 0; mi < size<0>(acc_o_rowcol); ++mi) {
    const float max = softmax.row_max(mi);
    float sum = softmax.row_sum(mi);
    float factor = 1.0f;
    float sink = head_sink;
    bool has_sink = p.sinks != nullptr;
    if constexpr (kBiased) {
      if (p.row_sinks != nullptr) {
        const int r = row_idx_offset + (mi / 2) * warp_row_stride + (mi % 2) * 8;
        const int row = row0 + r;
        has_sink = row < p.rows;
        sink = has_sink ? p.row_sinks[static_cast<std::int64_t>(bidh) * p.row_sinks_head +
                                      static_cast<std::int64_t>(row) * p.row_sinks_row] *
                              inv_scale
                        : -INFINITY;
      }
    }
    if (has_sink) {
      const float joined = max == -INFINITY ? sink : fmaxf(max, sink);
      factor = max == -INFINITY ? 0.0f : exp2f((max - joined) * scale_log2);
      sum = sum * factor + exp2f((sink - joined) * scale_log2);
    }
    const float scale = (sum == 0.0f || sum != sum) ? factor : factor / sum;
#pragma unroll
    for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) acc_o_rowcol(mi, ni) *= scale;
  }
  static_assert(decltype(size<0>(taccOcO))::value == 4);
#pragma unroll
  for (int i = 0; i < size(acc_o); i += 2) {
    const int row = row0 + get<0>(taccOcO(i));
    if (row < p.rows) {
      StoreOutputPair(p.o, p.o_type, o_base + row * p.o_row + get<1>(taccOcO(i)), acc_o(i),
                      acc_o(i + 1));
    }
  }
}

// FA2's forward tiles (flash_fwd_launch_template.h run_mha_fwd_hdim*): sm8x
// (8.6, 8.9) takes its square 64 x 64 causal tile at 96 and 128; elsewhere 128 x 64.
// At 256 the 128-row tile needs 128 KiB of shared memory, more than these
// devices' 99 KiB: 64 x 64 (its own fallback), one block a multiprocessor.
// XM2d: a masked grid of more 64-row tiles than multiprocessors (Wide) takes 64 x 32 with Q
// in registers and K over Q's shared memory (FA2's Share_Q_K_smem traits):
// 32 KiB a block, two a multiprocessor, so one block's F32 Q reads and output
// writes overlap the other's products; it alone also finds its visible key
// tiles by ballot (VisibleRange). 1.03-1.37x on GB10, 1.04-1.21x on sm_86
// (docs/experiments/m35-xm2d); with fewer tiles than multiprocessors the extra
// steps of the narrower tile cost more (0.95x on sm_86), so 64 x 64 stays.
using K64 = Flash_fwd_kernel_traits<64, 128, 128, 4, false, false, cutlass::half_t>;
using K96 = Flash_fwd_kernel_traits<96, 128, 64, 4, false, false, cutlass::half_t>;
using K96s = Flash_fwd_kernel_traits<96, 64, 64, 4, false, false, cutlass::half_t>;
using K128 = Flash_fwd_kernel_traits<128, 128, 64, 4, false, false, cutlass::half_t>;
using K128s = Flash_fwd_kernel_traits<128, 64, 64, 4, false, false, cutlass::half_t>;
using K128w = Flash_fwd_kernel_traits<128, 64, 64, 4, true, true, cutlass::half_t>;
using K256 = Flash_fwd_kernel_traits<256, 64, 64, 4, false, false, cutlass::half_t>;
using K256w = Flash_fwd_kernel_traits<256, 64, 32, 4, true, true, cutlass::half_t>;

// Warp-split-D traits for D=512 (8 warps = 4 M-warps x 2 D-warps, 64x32 tile):
// Q stays in registers after loading through a shared staging buffer
// (Share_Q_K_smem), leaving 72 KiB smem <= 99 KiB per SM: sK (32 KiB) +
// sV (32 KiB) + sS (8 KiB). Each D-half holds 256 columns of acc_o (128 F32
// regs/thread, 255 regs total, 0 spills), computes its D-half of QK^T, and
// reduces the two halves through sS with two barriers while double-buffered
// cp.async overlaps K and V loads with MMA and softmax.
struct SplitD512Traits : public Flash_kernel_traits<512, 64, 32, 8, cutlass::half_t> {
  using Base = Flash_kernel_traits<512, 64, 32, 8, cutlass::half_t>;
  using Element = typename Base::Element;
  using ElementAccum = typename Base::ElementAccum;
  static constexpr bool Has_cp_async = Base::Has_cp_async;
  using MMA_Atom_Arch = typename Base::MMA_Atom_Arch;
  using SmemCopyAtom = typename Base::SmemCopyAtom;
  using SmemCopyAtomTransposed = typename Base::SmemCopyAtomTransposed;
  static constexpr int kHeadDim = 512;
  static constexpr int kHalfDim = 256;
  static constexpr int kBlockM = 64;
  static constexpr int kBlockN = 32;
  static constexpr int kNWarpsM = 4;
  static constexpr int kNWarps = 8;
  static constexpr int kNThreads = kNWarps * 32;
  static constexpr int kBlockKSmem = 64;
  static constexpr int kSwizzle = 3;

  using TiledMma = TiledMMA<MMA_Atom_Arch, Layout<Shape<_4, _1, _1>>, Tile<_64, _16, _16>>;
  using SmemLayoutAtomQ =
      decltype(composition(Swizzle<kSwizzle, 3, 3>{},
                           Layout<Shape<_8, Int<kBlockKSmem>>, Stride<Int<kBlockKSmem>, _1>>{}));
  using SmemLayoutQ =
      decltype(tile_to_shape(SmemLayoutAtomQ{}, Shape<Int<kBlockM>, Int<kHeadDim>>{}));
  using SmemLayoutQHalf =
      decltype(tile_to_shape(SmemLayoutAtomQ{}, Shape<Int<kBlockM>, Int<kHalfDim>>{}));
  using SmemLayoutKV =
      decltype(tile_to_shape(SmemLayoutAtomQ{}, Shape<Int<kBlockN>, Int<kHeadDim>>{}));
  using SmemLayoutKVHalf =
      decltype(tile_to_shape(SmemLayoutAtomQ{}, Shape<Int<kBlockN>, Int<kHalfDim>>{}));
  using SmemLayoutVHalfTransposed = decltype(composition(
      SmemLayoutKVHalf{}, make_layout(Shape<Int<kHalfDim>, Int<kBlockN>>{}, GenRowMajor{})));
  using SmemLayoutVHalfTransposedNoSwizzle =
      decltype(get_nonswizzle_portion(SmemLayoutVHalfTransposed{}));

  static constexpr int kSmemQSize = size(SmemLayoutQ{}) * static_cast<int>(sizeof(Element));
  static constexpr int kSmemKSize = size(SmemLayoutKV{}) * static_cast<int>(sizeof(Element));
  static constexpr int kSmemSSize = kBlockM * kBlockN * static_cast<int>(sizeof(float));
  // Share_Q_K_smem: Q moves to registers in prologue (64 regs/thread), then sK
  // (32 KiB) + sV (32 KiB) + sS (8 KiB) = 72 KiB <= 99 KiB for full double-buffering.
  static constexpr int kSmemSize = kSmemQSize > (2 * kSmemKSize + kSmemSSize)
                                       ? kSmemQSize
                                       : (2 * kSmemKSize + kSmemSSize);

  static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
  static constexpr int kGmemThreadsPerRow = kBlockKSmem / kGmemElemsPerLoad;  // 8
  using GmemLayoutAtom = Layout<Shape<Int<kNThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
                                Stride<Int<kGmemThreadsPerRow>, _1>>;
  using Gmem_copy_struct =
      std::conditional_t<Has_cp_async, SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>,
                         AutoVectorizingCopyWithAssumedAlignment<128>>;
  using GmemTiledCopyQKV = decltype(make_tiled_copy(Copy_Atom<Gmem_copy_struct, Element>{},
                                                    GmemLayoutAtom{}, Layout<Shape<_1, _8>>{}));
};

template <typename KT, bool kMasked>
__global__ void __launch_bounds__(KT::kNThreads, 1) ForwardSplitD(const __grid_constant__ Args p) {
  using Element = typename KT::Element;
  constexpr int kBlockM = KT::kBlockM;
  constexpr int kBlockN = KT::kBlockN;
  constexpr int kHeadDim = KT::kHeadDim;
  constexpr int kHalfDim = KT::kHalfDim;
  constexpr int kNThreads = KT::kNThreads;

  extern __shared__ char smem_[];
  const int tidx = threadIdx.x;
  const int warp_d = tidx >> 7;  // 0 for warps 0..3 (cols 0..255), 1 for warps 4..7 (cols 256..511)
  const int tidx_m = tidx & 127;  // 0..127 within each 4-warp M-group
  const int m_block = gridDim.x - 1 - blockIdx.x;
  const int bidh = blockIdx.y;
  const int n_blocks = (p.cells + kBlockN - 1) / kBlockN;
  const auto image = static_cast<std::int64_t>(blockIdx.z);
  const std::uint32_t* cls =
      kMasked && p.classes != nullptr
          ? p.classes + ((p.mask_image != 0 ? image : 0) * gridDim.x + m_block) *
                            static_cast<std::int64_t>(n_blocks)
          : nullptr;
  const auto klass = [&](int n) { return cls != nullptr ? cls[n] & 0xFFU : kOpen; };
  const auto hidden = [&](int n) { return klass(n) == kHidden; };

  int n = n_blocks - 1;
  int n_min = 0;
  if (cls != nullptr) {
    const int2 range = VisibleRange(cls, n_blocks);
    n = range.y;
    n_min = range.x;
  }

  const std::int64_t o_base = image * p.o_image + bidh * p.o_head;
  const int row0 = m_block * kBlockM;
  const int col_off = warp_d * kHalfDim;

  typename KT::TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_thread_slice(tidx_m);
  Tensor acc_o = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kHalfDim>>{});
  Tensor caccO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHalfDim>>{});
  Tensor taccOcO = thr_mma.partition_C(caccO);
  clear(acc_o);

  if (n < 0) {
#pragma unroll
    for (int i = 0; i < size(acc_o); ++i) {
      const int row = row0 + get<0>(taccOcO(i));
      if (row < p.rows) {
        StoreOutputZero(p.o, p.o_type, o_base + row * p.o_row + col_off + get<1>(taccOcO(i)));
      }
    }
    return;
  }

  auto* smem_elems = reinterpret_cast<Element*>(smem_);
  Tensor sQ = make_tensor(make_smem_ptr(smem_elems), typename KT::SmemLayoutQ{});
  Tensor sQ_half = make_tensor(make_smem_ptr(smem_elems + warp_d * (kBlockM * kHalfDim)),
                               typename KT::SmemLayoutQHalf{});
  // After Q moves to registers, sK (32 KiB), sV (32 KiB), and sS (8 KiB) share smem_.
  auto* sK_ptr = smem_elems;
  auto* sV_ptr = sK_ptr + size(typename KT::SmemLayoutKV{});
  auto* sS = reinterpret_cast<float4*>(sV_ptr + size(typename KT::SmemLayoutKV{}));
  Tensor sK = make_tensor(make_smem_ptr(sK_ptr), typename KT::SmemLayoutKV{});
  Tensor sK_half = make_tensor(make_smem_ptr(sK_ptr + warp_d * (kBlockN * kHalfDim)),
                               typename KT::SmemLayoutKVHalf{});
  Tensor sV = make_tensor(make_smem_ptr(sV_ptr), typename KT::SmemLayoutKV{});
  Tensor sV_half = make_tensor(make_smem_ptr(sV_ptr + warp_d * (kBlockN * kHalfDim)),
                               typename KT::SmemLayoutKVHalf{});
  Tensor sVt = make_tensor(sV_half.data(), typename KT::SmemLayoutVHalfTransposed{});
  Tensor sVtNoSwizzle =
      make_tensor(sV_half.data().get(), typename KT::SmemLayoutVHalfTransposedNoSwizzle{});

  const int kv_head = bidh / (p.heads / p.kv_heads);
  Tensor mK = make_tensor(make_gmem_ptr(const_cast<Element*>(static_cast<const Element*>(p.k)) +
                                        image * p.k_image + kv_head * p.k_head),
                          make_shape(p.cells, Int<kHeadDim>{}), make_stride(p.k_row, _1{}));
  Tensor gK = local_tile(mK, Shape<Int<kBlockN>, Int<kHeadDim>>{}, make_coord(_, 0));
  Tensor mV = make_tensor(make_gmem_ptr(const_cast<Element*>(static_cast<const Element*>(p.v)) +
                                        image * p.v_image + kv_head * p.v_head),
                          make_shape(p.cells, Int<kHeadDim>{}), make_stride(p.v_row, _1{}));
  Tensor gV = local_tile(mV, Shape<Int<kBlockN>, Int<kHeadDim>>{}, make_coord(_, 0));

  typename KT::GmemTiledCopyQKV gmem_tiled_copy_QKV;
  auto gmem_thr_copy_QKV = gmem_tiled_copy_QKV.get_thread_slice(tidx);
  Tensor tKgK = gmem_thr_copy_QKV.partition_S(gK);
  Tensor tKsK = gmem_thr_copy_QKV.partition_D(sK);
  Tensor tVgV = gmem_thr_copy_QKV.partition_S(gV);
  Tensor tVsV = gmem_thr_copy_QKV.partition_D(sV);

  Tensor tSrQ = thr_mma.partition_fragment_A(sQ_half);
  Tensor tSrK = thr_mma.partition_fragment_B(sK_half);
  Tensor tOrVt = thr_mma.partition_fragment_B(sVtNoSwizzle);

  auto smem_tiled_copy_Q = make_tiled_copy_A(typename KT::SmemCopyAtom{}, tiled_mma);
  auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tidx_m);
  Tensor tSsQ = smem_thr_copy_Q.partition_S(sQ_half);
  auto smem_tiled_copy_K = make_tiled_copy_B(typename KT::SmemCopyAtom{}, tiled_mma);
  auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx_m);
  Tensor tSsK = smem_thr_copy_K.partition_S(sK_half);
  auto smem_tiled_copy_V = make_tiled_copy_B(typename KT::SmemCopyAtomTransposed{}, tiled_mma);
  auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx_m);
  Tensor tOsVt = smem_thr_copy_V.partition_S(sVt);

  Tensor cKV = make_identity_tensor(make_shape(size<0>(sK), size<1>(sK)));
  Tensor tKVcKV = gmem_thr_copy_QKV.partition_S(cKV);
  Tensor tKVpKV = make_tensor<bool>(make_shape(size<2>(tKsK)));

  Tensor caccS = make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
  Tensor taccScS = thr_mma.partition_C(caccS);

  const half* mask =
      static_cast<const half*>(p.mask) + (p.mask != nullptr ? image * p.mask_image : 0);

  // Load F16 Q directly or convert F32 Q -> F16 sQ, move each D-half into registers tSrQ,
  // then start first sK copy.
  {
    if (p.q_is_f16) {
      const half* q = static_cast<const half*>(p.q) + image * p.q_image + bidh * p.q_head;
#pragma unroll 4
      for (int i = tidx; i < kBlockM * (kHeadDim / 8); i += kNThreads) {
        const int m = i / (kHeadDim / 8);
        const int d = 8 * (i % (kHeadDim / 8));
        const int row = row0 + m;
        uint4 raw = make_uint4(0U, 0U, 0U, 0U);
        if (row < p.rows) {
          raw = *reinterpret_cast<const uint4*>(q + row * p.q_row + d);
        }
        *reinterpret_cast<uint4*>(&sQ(m, d)) = raw;
      }
    } else {
      const float* q = static_cast<const float*>(p.q) + image * p.q_image + bidh * p.q_head;
#pragma unroll 4
      for (int i = tidx; i < kBlockM * (kHeadDim / 8); i += kNThreads) {
        const int m = i / (kHeadDim / 8);
        const int d = 8 * (i % (kHeadDim / 8));
        const int row = row0 + m;
        float4 lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 hi = lo;
        if (row < p.rows) {
          const auto* src = reinterpret_cast<const float4*>(q + row * p.q_row + d);
          lo = src[0];
          hi = src[1];
        }
        const half2 packed[4] = {__floats2half2_rn(lo.x, lo.y), __floats2half2_rn(lo.z, lo.w),
                                 __floats2half2_rn(hi.x, hi.y), __floats2half2_rn(hi.z, hi.w)};
        *reinterpret_cast<uint4*>(&sQ(m, d)) = *reinterpret_cast<const uint4*>(packed);
      }
    }
  }
  __syncthreads();
  {
    Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
    cute::copy(smem_tiled_copy_Q, tSsQ, tSrQ_copy_view);
  }
  __syncthreads();
  const int tail_n = p.cells - n * kBlockN;
  const bool partial_first = (tail_n < kBlockN);
  if (partial_first) {
    FLASH_NAMESPACE::copy</*Is_even_MN=*/false, /*Is_even_K=*/true, /*Clear_OOB_MN=*/true>(
        gmem_tiled_copy_QKV, tKgK(_, _, _, n), tKsK, tKVcKV, tKVpKV, tail_n);
  } else {
    FLASH_NAMESPACE::copy</*Is_even_MN=*/true, /*Is_even_K=*/true>(
        gmem_tiled_copy_QKV, tKgK(_, _, _, n), tKsK, tKVcKV, tKVpKV);
  }
  cute::cp_async_fence();

  FLASH_NAMESPACE::Softmax<2 * size<1>(acc_o)> softmax;
  const bool has_softcap = p.softcap > 0.0f;
  const float softcap_inv = has_softcap ? (p.scale / p.softcap) : 0.0f;
  const float post_scale = has_softcap ? p.softcap : p.scale;
  const float inv_scale = 1.0f / post_scale;
  const float scale_log2 = post_scale * static_cast<float>(M_LOG2E);

  bool first = true;
  const auto step = [&](auto edge) __attribute__((always_inline)) -> int {
    constexpr bool kEdge = decltype(edge)::value;
    Tensor acc_s = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});
    clear(acc_s);
    FLASH_NAMESPACE::cp_async_wait<0>();
    __syncthreads();
    // Overlap sV(n) cp.async with QK^T(n) + Split-K reduction + masking.
    if (kEdge && partial_first && first) {
      FLASH_NAMESPACE::copy</*Is_even_MN=*/false, /*Is_even_K=*/true, /*Clear_OOB_MN=*/true>(
          gmem_tiled_copy_QKV, tVgV(_, _, _, n), tVsV, tKVcKV, tKVpKV, tail_n);
    } else {
      FLASH_NAMESPACE::copy</*Is_even_MN=*/true, /*Is_even_K=*/true>(
          gmem_tiled_copy_QKV, tVgV(_, _, _, n), tVsV, tKVcKV, tKVpKV);
    }
    cute::cp_async_fence();

    int next = n - 1;
    while (next >= n_min && hidden(next)) --next;
    const std::uint32_t entry = kEdge && cls != nullptr ? cls[n] : kOpen;
    const bool mixed = kEdge && (entry & 0xFFU) == kMixed;
    const bool band = kEdge && (entry & 0xFFU) == kBand;

    half2 bias[decltype(size(acc_s))::value / 2];
    if constexpr (kEdge) {
      if (mixed && p.mask != nullptr) {
        const int col0 = n * kBlockN;
        const half* tile = mask + col0;
#pragma unroll
        for (int i = 0; i < size(acc_s); i += 2) {
          const int r = get<0>(taccScS(i));
          const int c = get<1>(taccScS(i));
          if (row0 + r >= p.rows) {
            bias[i / 2] = __float2half2_rn(0.0f);
          } else if (col0 + c + 2 <= p.cells) {
            bias[i / 2] = *reinterpret_cast<const half2*>(tile + (row0 + r) * p.mask_row + c);
          } else {
            const half* row_src = tile + (row0 + r) * p.mask_row + c;
            const half lo = (col0 + c < p.cells) ? row_src[0] : __float2half(-INFINITY);
            const half hi = (col0 + c + 1 < p.cells) ? row_src[1] : __float2half(-INFINITY);
            bias[i / 2] = __halves2half2(lo, hi);
          }
        }
      }
    }

    FLASH_NAMESPACE::gemm</*A_in_regs=*/true>(acc_s, tSrQ, tSrK, tSsQ, tSsK, tiled_mma,
                                              smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q,
                                              smem_thr_copy_K);
    // Split-K reduction across the two D-halves via dedicated sS (8 KiB).
    constexpr int kAccS4 = decltype(size(acc_s))::value / 4;  // 4 float4s per thread
    auto* acc_s4 = reinterpret_cast<float4*>(acc_s.data());
    if (warp_d == 1) {
#pragma unroll
      for (int i = 0; i < kAccS4; ++i) sS[tidx_m * kAccS4 + i] = acc_s4[i];
    }
    __syncthreads();
    if (warp_d == 0) {
#pragma unroll
      for (int i = 0; i < kAccS4; ++i) {
        const float4 other = sS[tidx_m * kAccS4 + i];
        acc_s4[i] = make_float4(acc_s4[i].x + other.x, acc_s4[i].y + other.y, acc_s4[i].z + other.z,
                                acc_s4[i].w + other.w);
        sS[tidx_m * kAccS4 + i] = acc_s4[i];
      }
    }
    __syncthreads();
    if (warp_d == 1) {
#pragma unroll
      for (int i = 0; i < kAccS4; ++i) acc_s4[i] = sS[tidx_m * kAccS4 + i];
    }

    if (has_softcap) {
      FLASH_NAMESPACE::apply_softcap(acc_s, softcap_inv);
    }
    if constexpr (kEdge && !kMasked) {
      if (partial_first && first) {
#pragma unroll
        for (int i = 0; i < size(acc_s); ++i) {
          if (get<1>(taccScS(i)) >= tail_n) acc_s(i) = -INFINITY;
        }
      }
    }
    if (band) {
      Tensor scores =
          make_tensor(acc_s.data(), FLASH_NAMESPACE::convert_layout_acc_rowcol(acc_s.layout()));
      FLASH_NAMESPACE::apply_mask_local</*HasWSLeft=*/true>(
          scores, 0, kBlockN, (tidx_m / 32) * 16 + (tidx_m % 32) / 4, kBlockN, KT::kNWarpsM * 16,
          -static_cast<int>(static_cast<std::int8_t>((entry >> 8U) & 0xFFU)),
          static_cast<int>(static_cast<std::int8_t>((entry >> 16U) & 0xFFU)));
    }
    if constexpr (kEdge && kMasked) {
      if (mixed) {
        if (p.mask != nullptr) {
#pragma unroll
          for (int i = 0; i < size(acc_s); i += 2) {
            const float2 m = __half22float2(bias[i / 2]);
            acc_s(i) = (m.x == -INFINITY) ? -INFINITY : (acc_s(i) + m.x * inv_scale);
            acc_s(i + 1) = (m.y == -INFINITY) ? -INFINITY : (acc_s(i + 1) + m.y * inv_scale);
          }
        } else {
          const int col0 = n * kBlockN;
#pragma unroll
          for (int i = 0; i < size(acc_s); ++i) {
            const int row = row0 + get<0>(taccScS(i));
            const int col = col0 + get<1>(taccScS(i));
            if (row < p.rows &&
                (col >= p.cells || !AnalyticalMaskVisibleInline(p.analytical_mask, row, col))) {
              acc_s(i) = -INFINITY;
            }
          }
        }
      }
    }

    // sV(n) is ready and sK(n) is no longer needed: overlap sK(next) with softmax + PV.
    FLASH_NAMESPACE::cp_async_wait<0>();
    __syncthreads();
    if (next >= n_min) {
      FLASH_NAMESPACE::copy</*Is_even_MN=*/true, /*Is_even_K=*/true>(
          gmem_tiled_copy_QKV, tKgK(_, _, _, next), tKsK, tKVcKV, tKVpKV);
      cute::cp_async_fence();
    }

    if constexpr (kEdge) {
      if (first) {
        softmax.template softmax_rescale_o</*Is_first=*/true, /*Check_inf=*/true>(acc_s, acc_o,
                                                                                  scale_log2);
      } else {
        softmax.template softmax_rescale_o</*Is_first=*/false, /*Check_inf=*/true>(acc_s, acc_o,
                                                                                   scale_log2);
      }
      first = false;
    } else {
      softmax.template softmax_rescale_o</*Is_first=*/false, /*Check_inf=*/false>(acc_s, acc_o,
                                                                                  scale_log2);
    }

    Tensor rP = FLASH_NAMESPACE::convert_type<Element>(acc_s);
    Tensor tOrP = make_tensor(
        rP.data(), FLASH_NAMESPACE::convert_layout_acc_Aregs<typename KT::TiledMma>(rP.layout()));
    FLASH_NAMESPACE::gemm_rs(acc_o, tOrP, tOrVt, tOsVt, tiled_mma, smem_tiled_copy_V,
                             smem_thr_copy_V);
    return next;
  };
  n = step(cute::true_type{});
  while (n >= n_min) {
    n = klass(n) == kOpen ? step(cute::false_type{}) : step(cute::true_type{});
  }

  FLASH_NAMESPACE::SumOp<float> sum_op;
  FLASH_NAMESPACE::quad_allreduce_(softmax.row_sum, softmax.row_sum, sum_op);
  Tensor acc_o_rowcol =
      make_tensor(acc_o.data(), FLASH_NAMESPACE::convert_layout_acc_rowcol(acc_o.layout()));
  const float head_sink = p.sinks != nullptr ? p.sinks[bidh] * inv_scale : -INFINITY;
#pragma unroll
  for (int mi = 0; mi < size<0>(acc_o_rowcol); ++mi) {
    const float max = softmax.row_max(mi);
    float sum = softmax.row_sum(mi);
    float factor = 1.0f;
    if (p.sinks != nullptr) {
      const float joined = max == -INFINITY ? head_sink : fmaxf(max, head_sink);
      factor = max == -INFINITY ? 0.0f : exp2f((max - joined) * scale_log2);
      sum = sum * factor + exp2f((head_sink - joined) * scale_log2);
    }
    const float scale = (sum == 0.0f || sum != sum) ? factor : factor / sum;
#pragma unroll
    for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) acc_o_rowcol(mi, ni) *= scale;
  }
  static_assert(decltype(size<0>(taccOcO))::value == 4);
#pragma unroll
  for (int i = 0; i < size(acc_o); i += 2) {
    const int row = row0 + get<0>(taccOcO(i));
    if (row < p.rows) {
      StoreOutputPair(p.o, p.o_type, o_base + row * p.o_row + col_off + get<1>(taccOcO(i)),
                      acc_o(i), acc_o(i + 1));
    }
  }
}

bool RaiseSplitD512() {
  constexpr int kSmem = SplitD512Traits::kSmemSize;
  const bool ok =
      cudaFuncSetAttribute(ForwardSplitD<SplitD512Traits, true>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) == cudaSuccess &&
      cudaFuncSetAttribute(ForwardSplitD<SplitD512Traits, false>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) == cudaSuccess;
  if (ok) return true;
  (void)cudaGetLastError();
  return false;
}

void QueueSplitD512(const Args& args, cudaStream_t stream) {
  const int m_blocks = (args.rows + SplitD512Traits::kBlockM - 1) / SplitD512Traits::kBlockM;
  if (args.classes != nullptr && !args.classes_ready) {
    const int n_blocks = (args.cells + SplitD512Traits::kBlockN - 1) / SplitD512Traits::kBlockN;
    if (args.analytical_mask.kind == AnalyticalMaskKind::kDecision) {
      ClassifyDecisionTiles<SplitD512Traits::kBlockM, SplitD512Traits::kBlockN>
          <<<dim3(static_cast<unsigned>(n_blocks), static_cast<unsigned>(m_blocks), 1U), 256, 0,
             stream>>>(args.analytical_mask, args.rows, args.cells, n_blocks, args.classes);
    } else if (args.analytical_mask.kind != AnalyticalMaskKind::kNone) {
      ClassifyMaskFromPositions<SplitD512Traits::kBlockM, SplitD512Traits::kBlockN>
          <<<dim3(static_cast<unsigned>(n_blocks), static_cast<unsigned>(m_blocks), 1U), 256, 0,
             stream>>>(args.analytical_mask, args.rows, args.cells, n_blocks, args.classes);
    } else {
      ClassifyTiles<SplitD512Traits::kBlockM, SplitD512Traits::kBlockN>
          <<<dim3(static_cast<unsigned>(n_blocks), static_cast<unsigned>(m_blocks),
                  static_cast<unsigned>(args.mask_image != 0 ? args.images : 1)),
             256, 0, stream>>>(static_cast<const half*>(args.mask), args.mask_row, args.mask_image,
                               args.rows, args.cells, n_blocks, args.classes);
    }
  }
  const dim3 grid(static_cast<unsigned>(m_blocks), static_cast<unsigned>(args.heads),
                  static_cast<unsigned>(args.images));
  if (args.classes != nullptr) {
    ForwardSplitD<SplitD512Traits, true>
        <<<grid, SplitD512Traits::kNThreads, SplitD512Traits::kSmemSize, stream>>>(args);
  } else {
    ForwardSplitD<SplitD512Traits, false>
        <<<grid, SplitD512Traits::kNThreads, SplitD512Traits::kSmemSize, stream>>>(args);
  }
}

bool Sm8x(int cc) { return cc > 80 && cc < 90; }

template <typename KT>
llmp::kernels::ggml::fa2::Tile TileOf() {
  return {.block_m = KT::kBlockM,
          .block_n = KT::kBlockN,
          .threads = KT::kNThreads,
          .shared_bytes = static_cast<std::size_t>(SmemBytes<KT>())};
}

template <typename KT, bool kBiased = false>
bool Raise() {
  constexpr int kBaseSmem = SmemBytes<KT, kBiased>();
  bool ok =
      cudaFuncSetAttribute(Forward<KT, true, kBiased, 0>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, kBaseSmem) == cudaSuccess &&
      cudaFuncSetAttribute(Forward<KT, false, kBiased, 0>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, kBaseSmem) == cudaSuccess;
  if constexpr (kBiased) {
    constexpr int kProjSmem = kBaseSmem + RelSmemBytes<KT>();
    ok =
        ok &&
        cudaFuncSetAttribute(Forward<KT, true, true, 1>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             kProjSmem) == cudaSuccess &&
        cudaFuncSetAttribute(Forward<KT, false, true, 1>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             kProjSmem) == cudaSuccess &&
        cudaFuncSetAttribute(Forward<KT, true, true, 2>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             kProjSmem) == cudaSuccess &&
        cudaFuncSetAttribute(Forward<KT, false, true, 2>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kProjSmem) == cudaSuccess;
  }
  if (ok) return true;
  (void)cudaGetLastError();
  return false;
}

template <typename KT, bool kBiased = false>
void Queue(const Args& args, cudaStream_t stream) {
  const int m_blocks = (args.rows + KT::kBlockM - 1) / KT::kBlockM;
  if (args.classes != nullptr && !args.classes_ready) {
    const int n_blocks = (args.cells + KT::kBlockN - 1) / KT::kBlockN;
    if (args.analytical_mask.kind == AnalyticalMaskKind::kDecision) {
      ClassifyDecisionTiles<KT::kBlockM, KT::kBlockN>
          <<<dim3(static_cast<unsigned>(n_blocks), static_cast<unsigned>(m_blocks), 1U), 256, 0,
             stream>>>(args.analytical_mask, args.rows, args.cells, n_blocks, args.classes);
    } else if (args.analytical_mask.kind != AnalyticalMaskKind::kNone) {
      ClassifyMaskFromPositions<KT::kBlockM, KT::kBlockN>
          <<<dim3(static_cast<unsigned>(n_blocks), static_cast<unsigned>(m_blocks), 1U), 256, 0,
             stream>>>(args.analytical_mask, args.rows, args.cells, n_blocks, args.classes);
    } else {
      ClassifyTiles<KT::kBlockM, KT::kBlockN>
          <<<dim3(static_cast<unsigned>(n_blocks), static_cast<unsigned>(m_blocks),
                  static_cast<unsigned>(args.mask_image != 0 ? args.images : 1)),
             256, 0, stream>>>(static_cast<const half*>(args.mask), args.mask_row, args.mask_image,
                               args.rows, args.cells, n_blocks, args.classes);
    }
  }
  const dim3 grid(static_cast<unsigned>(m_blocks), static_cast<unsigned>(args.heads),
                  static_cast<unsigned>(args.images));
  if constexpr (kBiased) {
    if (args.rel_proj != nullptr) {
      const bool has_smem =
          RelSmemBytes<KT>() != 0 && args.rel_dim > 0 && args.rel_dim <= kRelSmemMaxDim;
      const int smem = SmemBytes<KT, true>() + (has_smem ? RelSmemBytes<KT>() : 0);
      const bool fast16 = has_smem && args.rel_dim == 16 && args.rel_proj_dim == 1 &&
                          (args.rel_proj_extent & 3) == 0 &&
                          ((reinterpret_cast<std::uintptr_t>(args.rel_proj) & 15U) == 0);
      if (fast16) {
        if (args.classes != nullptr) {
          Forward<KT, true, true, 1><<<grid, KT::kNThreads, smem, stream>>>(args);
        } else {
          Forward<KT, false, true, 1><<<grid, KT::kNThreads, smem, stream>>>(args);
        }
      } else {
        if (args.classes != nullptr) {
          Forward<KT, true, true, 2><<<grid, KT::kNThreads, smem, stream>>>(args);
        } else {
          Forward<KT, false, true, 2><<<grid, KT::kNThreads, smem, stream>>>(args);
        }
      }
      return;
    }
  }
  if (args.classes != nullptr) {
    Forward<KT, true, kBiased, 0><<<grid, KT::kNThreads, SmemBytes<KT, kBiased>(), stream>>>(args);
  } else {
    Forward<KT, false, kBiased, 0><<<grid, KT::kNThreads, SmemBytes<KT, kBiased>(), stream>>>(args);
  }
}

// D256's two-block tile: a masked node (prompt attention) whose grid holds
// more 64-row tiles than the device has multiprocessors. Unmasked it measured
// 1.01x at 1,024 rows on GB10 (overlapping), so those keep 64 x 64.
// LLMP_DIAGNOSTIC_FA2_TILE (runtime/commands.cc checks it at start): `wide64x64`
// keeps D256's 64 x 64 tile everywhere (the arm before XM2d, equally accurate: slice
// DSF-3's implementation-spread arm), `measured` (the default) the rule above.
bool NarrowOnly() {
  static const bool narrow = [] {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): once, before this process's first plan
    const char* text = std::getenv("LLMP_DIAGNOSTIC_FA2_TILE");
    return text != nullptr && std::string_view(text) == "64x64";
  }();
  return narrow;
}

bool Wide(int d, int sms, int rows, int heads, bool masked) {
  return (d == 128 || d == 256) && masked && !NarrowOnly() &&
         static_cast<std::int64_t>((rows + 63) / 64) * heads > sms;
}

template <typename F>
bool Dispatch(int d, int cc, bool wide, F&& f) {
  switch (d) {
    case 64:
      f.template operator()<K64>();
      return true;
    case 96:
      Sm8x(cc) ? f.template operator()<K96s>() : f.template operator()<K96>();
      return true;
    case 128:
      wide ? f.template operator()<K128w>()
           : (Sm8x(cc) ? f.template operator()<K128s>() : f.template operator()<K128>());
      return true;
    case 256:
      wide ? f.template operator()<K256w>() : f.template operator()<K256>();
      return true;
    default:
      return false;
  }
}

}  // namespace
}  // namespace llmp_fa2

namespace llmp::kernels::ggml::fa2 {

Tile TileFor(int d, int cc, int sms, int rows, int heads, bool masked) {
  Tile tile;
  if (cc < 80) return tile;
  if (d == 512) {
    tile.block_m = llmp_fa2::SplitD512Traits::kBlockM;
    tile.block_n = llmp_fa2::SplitD512Traits::kBlockN;
    tile.threads = llmp_fa2::SplitD512Traits::kNThreads;
    tile.shared_bytes = static_cast<std::size_t>(llmp_fa2::SplitD512Traits::kSmemSize);
    return tile;
  }
  llmp_fa2::Dispatch(d, cc, llmp_fa2::Wide(d, sms, rows, heads, masked),
                     [&]<typename KT>() { tile = llmp_fa2::TileOf<KT>(); });
  return tile;
}

std::size_t TileClassBytes(const Tile& tile, int rows, int cells, int images) {
  if (tile.block_m == 0) return 0;
  return static_cast<std::size_t>((rows + tile.block_m - 1) / tile.block_m) *
         static_cast<std::size_t>((cells + tile.block_n - 1) / tile.block_n) *
         static_cast<std::size_t>(images) * sizeof(std::uint32_t);
}

bool Prepare(int d, int cc) {
  bool ok = false;
  if (cc < 80) return false;
  if (d == 512) return llmp_fa2::RaiseSplitD512();
  ok = true;  // both of D256's tiles (the others dispatch one tile twice)
  for (const bool wide : {false, true}) {
    bool raised = false;
    llmp_fa2::Dispatch(d, cc, wide, [&]<typename KT>() { raised = llmp_fa2::Raise<KT, false>(); });
    ok = ok && raised;
  }
  return ok;
}

bool PrepareBiased(int d, int cc) {
  bool ok = false;
  if (cc < 80) return false;
  ok = true;
  for (const bool wide : {false, true}) {
    bool raised = false;
    llmp_fa2::Dispatch(d, cc, wide, [&]<typename KT>() { raised = llmp_fa2::Raise<KT, true>(); });
    ok = ok && raised;
  }
  return ok;
}

bool Launch(const Args& args, int d, int cc, int sms, cudaStream_t stream) {
  if (cc < 80) return false;
  if (d == 512) {
    llmp_fa2::QueueSplitD512(args, stream);
    return true;
  }
  const bool masked =
      args.mask != nullptr || args.analytical_mask.kind != AnalyticalMaskKind::kNone;
  return llmp_fa2::Dispatch(d, cc, llmp_fa2::Wide(d, sms, args.rows, args.heads, masked),
                            [&]<typename KT>() { llmp_fa2::Queue<KT, false>(args, stream); });
}

bool LaunchBiased(const Args& args, int d, int cc, int sms, cudaStream_t stream) {
  if (cc < 80) return false;
  const bool masked =
      args.mask != nullptr || args.analytical_mask.kind != AnalyticalMaskKind::kNone;
  return llmp_fa2::Dispatch(d, cc, llmp_fa2::Wide(d, sms, args.rows, args.heads, masked),
                            [&]<typename KT>() { llmp_fa2::Queue<KT, true>(args, stream); });
}

}  // namespace llmp::kernels::ggml::fa2
