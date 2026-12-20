// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Shared device sampling and speculative rejection-verification kernels
// (execution/sampling.h's SampleRow, VerifyDraft, and VerifySampledDraft).
// Used by both GGML's llmp.sample (src/kernels/ggml/llmp_ops.cu) and the
// paging-layer parallel speculative verifier
// (src/kernels/paging/verify_sampled_draft.cu) without cross-module coupling.

#pragma once

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#endif
#include <cooperative_groups.h>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "execution/sampling.h"
#include "kernels/device/device_features.cuh"
#include "kernels/paging/paging.h"

namespace llmp::kernels::device {

// llmp.sample (T6a): a block (or cluster) a row of execution/sampling.h's
// SampleRow, for the same distribution. Each warp owns a contiguous segment of
// the row and reads it 32 logits at a time, so every walk that needs ID order
// (ties at a top-k or top-p boundary, the draw) ranks a warp's lanes by ballot
// after one prefix over the warps.
//   1. The row's maximum (its first occurrence: the greedy token), finite
//      count and whether a NaN or +infinity refuses it.
//   2. The natural logsumexp (float exponentials and lane sums, double
//      across lanes).
//   3. Top-k (1 < k < finite): a radix select of the k-th highest logit by
//      its ordered bits, counts a digit; ties to the lower ID.
//   4. min-p a threshold on the weight exp((x - max) / T), and each kept
//      weight in 2^-S fixed point (S = 63 - bit_width(row): no sum
//      overflows, and integer sums are exact in any order).
//   5. Top-p (p < 1): a radix select over the weights' bits by mass, for
//      the shortest highest-weight prefix whose mass reaches p of the kept
//      mass; ties to the lower ID.
//   6. One uniform number (Philox4x32-10, as UniformAt) times the kept mass
//      picks the token by inverse CDF in ID order.
// Every reduction runs in a fixed order, so a row's record is a function of
// the row, its parameters and the launch's blocks a row (XM6: a cluster of
// 8, 4 or 2, or one block; SampleClusterOf).
constexpr int kSampleThreads = 1024;
constexpr int kSampleWarps = kSampleThreads / 32;
constexpr int kSampleUnroll = 4;      // loads in flight a lane
constexpr int kSampleMassCopies = 8;  // per-lane copies against contention
constexpr unsigned kFullMask = 0xffffffffU;
constexpr std::int64_t kSampleRowWords = static_cast<std::int64_t>(execution::kSampleRowWords);
constexpr std::int64_t kSampleTopMost = static_cast<std::int64_t>(execution::kSampleTopMost);
constexpr std::int64_t kSampleRecordWords =
    static_cast<std::int64_t>(execution::kSampleRecordWords);

struct SampleBlockSummary {
  double sum;
  float best;
  int best_index;
  float second;
  int second_index;
  unsigned finite;
  unsigned bad;
};

struct SampleShared {
  union {
    unsigned long long mass[kSampleMassCopies][256];
    struct {
      float val[kSampleWarps][execution::kSampleTopMost];
      int id[kSampleWarps][execution::kSampleTopMost];
    } warp_top;
  } scratch;
  unsigned int count[256];
  unsigned long long scan[kSampleWarps];
  double sums[kSampleWarps];
  float best[kSampleWarps];
  int best_index[kSampleWarps];
  float second[kSampleWarps];
  int second_index[kSampleWarps];
  unsigned warp_finite[kSampleWarps];
  unsigned warp_bad[kSampleWarps];
  SampleBlockSummary summary;
  SampleBlockSummary global_summary;
  double lse;
  unsigned long long select[2];
  // The token, and the top pairs gathered (T6a-3).
  int token;
  unsigned rank_out;
  int pair_id[execution::kSampleTopMost];
  float pair_logit[execution::kSampleTopMost];
  // A cluster's exchange (XM6): each block's value of a reduction, in one
  // of two slots by turn (a block writes a slot again only two cluster
  // barriers later, after every block has read it), the digit totals of a
  // radix pass, and the token a block's draw found (-1: none).
  unsigned long long exchange[2][2];
  unsigned long long digits[256];
  int found;
};

// A row's blocks (XM6): one block, or a thread-block cluster of kCluster
// blocks (sm_90 and later) that splits the row, each block a contiguous
// part in ID order, and exchanges its reductions through distributed
// shared memory at cluster barriers. A row's answer is the same at either:
// every combination runs in rank order, then in warp order.
template <int kCluster>
struct SampleBlocks {
  __device__ static unsigned Rank() {
    if constexpr (kCluster == 1) {
      return 0;
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      return cooperative_groups::this_cluster().block_rank();
#else
      __trap();
      return 0;
#endif
    }
  }
  __device__ static void Sync() {
    if constexpr (kCluster == 1) {
      __syncthreads();
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      cooperative_groups::this_cluster().sync();
#else
      __trap();
#endif
    }
  }
  template <typename T>
  __device__ static T* At(T* p, unsigned rank) {
    if constexpr (kCluster == 1) {
      return p;
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      return cooperative_groups::this_cluster().map_shared_rank(p, rank);
#else
      __trap();
      return p;
#endif
    }
  }
};

// Philox4x32-10 (Salmon et al., SC11; the same generator as
// execution::UniformAt): the two round multipliers and the two key-schedule
// increments (the golden ratio and sqrt(3) - 1, as 32-bit fractions).
constexpr unsigned long long kPhiloxMultiplier0 = 0xD2511F53ULL;
constexpr unsigned long long kPhiloxMultiplier1 = 0xCD9E8D57ULL;
constexpr std::uint32_t kPhiloxKeyIncrement0 = 0x9E3779B9U;
constexpr std::uint32_t kPhiloxKeyIncrement1 = 0xBB67AE85U;
// The F32 sign bit, for the order-preserving key flip.
constexpr std::uint32_t kSignBit = 0x80000000U;

__device__ __forceinline__ float NegativeInfinity() { return __int_as_float(0xff800000); }

// A float's bits, ordered as its value (for finite values); -0 is +0 (the
// host ranks them equal, ties to the lower ID). No fast-math folds the add.
__device__ __forceinline__ std::uint32_t OrderedBits(float v) {
  const std::uint32_t b = __float_as_uint(v + 0.0F);
  return (b & kSignBit) != 0 ? ~b : b | kSignBit;
}

__device__ __forceinline__ double SampleUniformKey(std::uint64_t seed, std::uint64_t stream,
                                                   std::uint64_t position) {
  // Counter (position, stream), key the seed: execution::UniformAt.
  std::uint32_t c0 = static_cast<std::uint32_t>(position);
  std::uint32_t c1 = static_cast<std::uint32_t>(position >> 32U);
  std::uint32_t c2 = static_cast<std::uint32_t>(stream);
  std::uint32_t c3 = static_cast<std::uint32_t>(stream >> 32U);
  std::uint32_t k0 = static_cast<std::uint32_t>(seed);
  std::uint32_t k1 = static_cast<std::uint32_t>(seed >> 32U);
  for (int round = 0; round < 10; ++round) {
    const unsigned long long p0 = kPhiloxMultiplier0 * c0;
    const unsigned long long p1 = kPhiloxMultiplier1 * c2;
    const auto hi0 = static_cast<std::uint32_t>(p0 >> 32U);
    const auto lo0 = static_cast<std::uint32_t>(p0);
    const auto hi1 = static_cast<std::uint32_t>(p1 >> 32U);
    const auto lo1 = static_cast<std::uint32_t>(p1);
    const std::uint32_t n0 = hi1 ^ c1 ^ k0;
    const std::uint32_t n2 = hi0 ^ c3 ^ k1;
    c0 = n0;
    c1 = lo1;
    c2 = n2;
    c3 = lo0;
    k0 += kPhiloxKeyIncrement0;
    k1 += kPhiloxKeyIncrement1;
  }
  const unsigned long long bits = (static_cast<unsigned long long>(c0 >> 5U) << 26U) | (c1 >> 6U);
  return static_cast<double>(bits) * 0x1.0p-53;
}

__device__ __forceinline__ double SampleUniform(const std::int32_t* p) {
  const auto w = [p](int i) { return static_cast<std::uint32_t>(p[i]); };
  const std::uint64_t seed = std::uint64_t{w(4)} | (std::uint64_t{w(5)} << 32U);
  const std::uint64_t stream = std::uint64_t{w(6)} | (std::uint64_t{w(7)} << 32U);
  const std::uint64_t position = std::uint64_t{w(8)} | (std::uint64_t{w(9)} << 32U);
  return SampleUniformKey(seed, stream, position);
}

// Block sums in a fixed order (thread 0 sums the warps' totals in order and
// broadcasts via scratch[0]).
template <typename T>
__device__ T SampleBlockSum(T v, T* scratch) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kFullMask, v, o);
  __syncthreads();
  if ((threadIdx.x & 31U) == 0) scratch[threadIdx.x >> 5U] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    T total = 0;
    for (int i = 0; i < kSampleWarps; ++i) total += scratch[i];
    scratch[0] = total;
  }
  __syncthreads();
  return scratch[0];
}

__device__ __forceinline__ void MergeTop2(float& b0, int& i0, float& b1, int& i1, float ov0,
                                          int oi0, float ov1, int oi1) {
  if (ov0 > b0 || (ov0 == b0 && oi0 < i0)) {
    if (b0 > ov1 || (b0 == ov1 && i0 < oi1)) {
      b1 = b0;
      i1 = i0;
    } else {
      b1 = ov1;
      i1 = oi1;
    }
    b0 = ov0;
    i0 = oi0;
  } else if (oi0 != i0 && (ov0 > b1 || (ov0 == b1 && oi0 < i1))) {
    b1 = ov0;
    i1 = oi0;
  }
}

__device__ __forceinline__ void InsertSortedPair(float* vals, int* ids, unsigned count, float cv,
                                                 int ci) {
  unsigned pos = count - 1U;
  while (pos > 0U && (vals[pos - 1U] < cv || (vals[pos - 1U] == cv && ids[pos - 1U] > ci))) {
    vals[pos] = vals[pos - 1U];
    ids[pos] = ids[pos - 1U];
    --pos;
  }
  vals[pos] = cv;
  ids[pos] = ci;
}

struct SampleBoundary {
  std::uint32_t tau = 0;
  std::uint32_t need = 0;
  unsigned long long before = 0;
};

struct SamplePrefix {
  unsigned long long before = 0;
  unsigned long long total = 0;
};

// State for one filtered logit row (top-k, min-p, top-p fixed-point weights).
// All scalar fields are uniform across all threads in the row's cluster.
struct FilteredRow {
  float best = 0.0F;
  float ninf = 0.0F;
  float scale = 0.0F;
  float inverse = 0.0F;
  float min_p = 0.0F;
  bool topk = false;
  bool nucleus = false;
  SampleBoundary kb{};
  std::uint32_t omega = 0;
  unsigned long long need_eq2 = 0;
  unsigned long long eq2_before = 0;
  unsigned long long total = 0;
  unsigned long long weight_at_draft = 0;

  __device__ __forceinline__ bool Within(float v, unsigned long long& seen, unsigned lane,
                                         unsigned below) const {
    const std::uint32_t key = OrderedBits(v);
    const bool tie = v > ninf && key == kb.tau;
    const unsigned ties = __ballot_sync(kFullMask, tie);
    const unsigned long long rank_of = seen + static_cast<unsigned>(__popc(ties & below));
    seen += static_cast<unsigned>(__popc(ties));
    (void)lane;
    return v > ninf && (key > kb.tau || (tie && rank_of < kb.need));
  }

  __device__ __forceinline__ unsigned long long KeptWeight(float v, unsigned long long& seen,
                                                           float& weight, unsigned lane,
                                                           unsigned below) const {
    weight = 0.0F;
    bool keep = v > ninf;
    if (topk) keep = Within(v, seen, lane, below);
    if (!keep) return 0ULL;
    const float d = v - best;
    weight = d == 0.0F ? 1.0F : expf(d * inverse);
    if (weight < min_p) return 0ULL;
    return __float2ull_rz(weight * scale);
  }

  __device__ __forceinline__ unsigned long long FinalWeight(float v, unsigned long long& seen,
                                                            unsigned long long& seen2,
                                                            unsigned lane, unsigned below) const {
    float w = 0.0F;
    const unsigned long long f = KeptWeight(v, seen, w, lane, below);
    if (!nucleus) return f;
    const std::uint32_t bits = __float_as_uint(w);
    const bool tie = f != 0 && bits == omega;
    const unsigned ties = __ballot_sync(kFullMask, tie);
    const unsigned long long rank_of = seen2 + static_cast<unsigned>(__popc(ties & below));
    seen2 += static_cast<unsigned>(__popc(ties));
    return f != 0 && (bits > omega || (tie && rank_of < need_eq2)) ? f : 0ULL;
  }
};

template <int kCluster>
__device__ __forceinline__ void ClusterExchange(SampleShared& s, unsigned tid, unsigned& turn,
                                                unsigned long long w0, unsigned long long w1,
                                                auto&& fn) {
  using Blocks = SampleBlocks<kCluster>;
  const unsigned slot = turn++ & 1U;
  if constexpr (kCluster > 1) {
    if (tid == 0) {
      s.exchange[slot][0] = w0;
      s.exchange[slot][1] = w1;
    }
    Blocks::Sync();
    for (unsigned r = 0; r < static_cast<unsigned>(kCluster); ++r) {
      const unsigned long long* e = Blocks::At(&s.exchange[slot][0], r);
      fn(r, e[0], e[1]);
    }
  } else {
    (void)s;
    (void)tid;
    fn(0U, w0, w1);
  }
}

template <int kCluster, typename T>
__device__ __forceinline__ T ClusterRowSum(SampleShared& s, unsigned tid, unsigned& turn,
                                           T block_total) {
  T total = 0;
  unsigned long long bits = 0;
  if constexpr (sizeof(T) == 8) {
    memcpy(&bits, &block_total, 8);
  } else {
    bits = static_cast<unsigned long long>(block_total);
  }
  ClusterExchange<kCluster>(s, tid, turn, bits, 0,
                            [&](unsigned /*r*/, unsigned long long w, unsigned long long /*w1*/) {
                              T v;
                              if constexpr (sizeof(T) == 8) {
                                memcpy(&v, &w, 8);
                              } else {
                                v = static_cast<T>(w);
                              }
                              total += v;
                            });
  return total;
}

template <int kCluster>
__device__ __forceinline__ SamplePrefix ClusterWarpPrefix(SampleShared& s, unsigned tid,
                                                          unsigned lane, unsigned warp,
                                                          unsigned rank, unsigned& turn,
                                                          unsigned long long count) {
  __syncthreads();
  if (lane == 0) s.scan[warp] = count;
  __syncthreads();
  unsigned long long before = 0;
  unsigned long long block = 0;
  for (unsigned i = 0; i < static_cast<unsigned>(kSampleWarps); ++i) {
    if (i < warp) before += s.scan[i];
    block += s.scan[i];
  }
  unsigned long long total = block;
  if constexpr (kCluster > 1) {
    total = 0;
    ClusterExchange<kCluster>(s, tid, turn, block, 0,
                              [&](unsigned r, unsigned long long w, unsigned long long /*w1*/) {
                                if (r < rank) before += w;
                                total += w;
                              });
  } else {
    (void)tid;
    (void)rank;
    (void)turn;
  }
  return SamplePrefix{.before = before, .total = total};
}

template <int kCluster, typename Counter>
__device__ __forceinline__ void ClusterRowDigits(SampleShared& s, unsigned tid, Counter* local) {
  using Blocks = SampleBlocks<kCluster>;
  __syncthreads();
  if constexpr (kCluster > 1) {
    Blocks::Sync();
    if (tid < 256) {
      unsigned long long total = 0;
      for (unsigned r = 0; r < static_cast<unsigned>(kCluster); ++r) {
        total += Blocks::At(local, r)[tid];
      }
      s.digits[tid] = total;
    }
    Blocks::Sync();
  } else if (tid < 256) {
    s.digits[tid] = local[tid];
  }
  __syncthreads();
}

template <int kCluster>
__device__ void ComputeRowSummary(SampleShared& s, const float* row, int wbegin, int wend,
                                  unsigned tid, unsigned lane, unsigned warp, unsigned rank,
                                  bool track_second, bool need_lse, SampleBlockSummary& out_summary,
                                  double& out_lse) {
  using Blocks = SampleBlocks<kCluster>;
  const float ninf = NegativeInfinity();
  const bool aligned = (reinterpret_cast<std::uintptr_t>(row) & 15U) == 0;
  float best = ninf;
  int best_index = 0x7fffffff;
  float second = ninf;
  int second_index = 0x7fffffff;
  float lane_sum = 0.0F;
  unsigned finite = 0;
  unsigned bad = 0;

  const auto visit = [&](float v, int idx) {
    bad |= static_cast<unsigned>(isnan(v)) | static_cast<unsigned>(v == -ninf);
    if (v > ninf) {
      ++finite;
      if (v > best) {
        if (track_second) {
          second = best;
          second_index = best_index;
        }
        if (need_lse) lane_sum = (best > ninf ? lane_sum * __expf(best - v) : 0.0F) + 1.0F;
        best = v;
        best_index = idx;
      } else {
        if (v == best && idx < best_index) {
          if (track_second) {
            second = best;
            second_index = best_index;
          }
          best_index = idx;
        } else if (track_second && (v > second || (v == second && idx < second_index))) {
          second = v;
          second_index = idx;
        }
        if (need_lse) lane_sum += __expf(v - best);
      }
    }
  };

  int scalar_from = wbegin;
  if (aligned) {
    const int quads = (wend - wbegin) / 4;
    const auto* q = reinterpret_cast<const float4*>(row + wbegin);
    constexpr int kVecUnroll = 2;
    constexpr int kVecStep = 32 * kVecUnroll;
    int base = 0;
    for (; base + kVecStep <= quads; base += kVecStep) {
      float4 f[kVecUnroll];
#pragma unroll
      for (int u = 0; u < kVecUnroll; ++u) f[u] = q[base + (u * 32) + static_cast<int>(lane)];
#pragma unroll
      for (int u = 0; u < kVecUnroll; ++u) {
        const int idx = wbegin + (4 * (base + (u * 32) + static_cast<int>(lane)));
        visit(f[u].x, idx);
        visit(f[u].y, idx + 1);
        visit(f[u].z, idx + 2);
        visit(f[u].w, idx + 3);
      }
    }
    for (int j = base + static_cast<int>(lane); j < quads; j += 32) {
      const float4 f = q[j];
      const int idx = wbegin + (4 * j);
      visit(f.x, idx);
      visit(f.y, idx + 1);
      visit(f.z, idx + 2);
      visit(f.w, idx + 3);
    }
    scalar_from = wbegin + (4 * quads);
  }
  for (int i = scalar_from + static_cast<int>(lane); i < wend; i += 32) {
    visit(row[i], i);
  }

  float w_best = best;
  int w_best_idx = best_index;
  float w_second = second;
  int w_second_idx = second_index;
  for (int o = 16; o > 0; o >>= 1) {
    const float ov0 = __shfl_xor_sync(kFullMask, w_best, o);
    const int oi0 = __shfl_xor_sync(kFullMask, w_best_idx, o);
    if (track_second) {
      const float ov1 = __shfl_xor_sync(kFullMask, w_second, o);
      const int oi1 = __shfl_xor_sync(kFullMask, w_second_idx, o);
      MergeTop2(w_best, w_best_idx, w_second, w_second_idx, ov0, oi0, ov1, oi1);
    } else if (ov0 > w_best || (ov0 == w_best && oi0 < w_best_idx)) {
      w_best = ov0;
      w_best_idx = oi0;
    }
  }
  float scaled_sum = (need_lse && best > ninf) ? lane_sum * __expf(best - w_best) : 0.0F;
  for (int o = 16; o > 0; o >>= 1) {
    if (need_lse) scaled_sum += __shfl_xor_sync(kFullMask, scaled_sum, o);
    finite += __shfl_xor_sync(kFullMask, finite, o);
  }
  const unsigned w_bad = static_cast<unsigned>(__any_sync(kFullMask, bad != 0U));
  if (lane == 0) {
    s.best[warp] = w_best;
    s.best_index[warp] = w_best_idx;
    if (track_second) {
      s.second[warp] = w_second;
      s.second_index[warp] = w_second_idx;
    }
    s.sums[warp] = static_cast<double>(scaled_sum);
    s.warp_finite[warp] = finite;
    s.warp_bad[warp] = w_bad;
  }
  __syncthreads();
  if (tid < static_cast<unsigned>(kSampleWarps)) {
    float b_best = s.best[tid];
    int b_best_idx = s.best_index[tid];
    float b_second = track_second ? s.second[tid] : ninf;
    int b_second_idx = track_second ? s.second_index[tid] : 0x7fffffff;
    unsigned b_finite = s.warp_finite[tid];
    const unsigned b_bad = static_cast<unsigned>(__any_sync(kFullMask, s.warp_bad[tid] != 0U));
    for (int o = 16; o > 0; o >>= 1) {
      const float ov0 = __shfl_xor_sync(kFullMask, b_best, o);
      const int oi0 = __shfl_xor_sync(kFullMask, b_best_idx, o);
      if (track_second) {
        const float ov1 = __shfl_xor_sync(kFullMask, b_second, o);
        const int oi1 = __shfl_xor_sync(kFullMask, b_second_idx, o);
        MergeTop2(b_best, b_best_idx, b_second, b_second_idx, ov0, oi0, ov1, oi1);
      } else if (ov0 > b_best || (ov0 == b_best && oi0 < b_best_idx)) {
        b_best = ov0;
        b_best_idx = oi0;
      }
      b_finite += __shfl_xor_sync(kFullMask, b_finite, o);
    }
    if (tid == 0) {
      double b_sum = 0.0;
      if (need_lse) {
        for (int i = 0; i < kSampleWarps; ++i) {
          if (s.best[i] > ninf) {
            b_sum += s.sums[i] * static_cast<double>(expf(s.best[i] - b_best));
          }
        }
      }
      s.summary = SampleBlockSummary{.sum = b_sum,
                                     .best = b_best,
                                     .best_index = b_best_idx,
                                     .second = b_second,
                                     .second_index = b_second_idx,
                                     .finite = b_finite,
                                     .bad = b_bad};
    }
  }
  if constexpr (kCluster > 1) {
    Blocks::Sync();
    if (tid == 0) {
      const SampleBlockSummary* m0 = Blocks::At(&s.summary, 0U);
      float g_best = m0->best;
      int g_best_index = m0->best_index;
      float g_second = m0->second;
      int g_second_index = m0->second_index;
      unsigned g_finite = m0->finite;
      unsigned g_bad = m0->bad;
      for (unsigned r = 1; r < static_cast<unsigned>(kCluster); ++r) {
        const SampleBlockSummary* m = Blocks::At(&s.summary, r);
        if (track_second) {
          MergeTop2(g_best, g_best_index, g_second, g_second_index, m->best, m->best_index,
                    m->second, m->second_index);
        } else if (m->best > g_best || (m->best == g_best && m->best_index < g_best_index)) {
          g_best = m->best;
          g_best_index = m->best_index;
        }
        g_finite += m->finite;
        g_bad |= m->bad;
      }
      if (rank == 0 && need_lse) {
        double total_sum = 0.0;
        for (unsigned r = 0; r < static_cast<unsigned>(kCluster); ++r) {
          const SampleBlockSummary* m = Blocks::At(&s.summary, r);
          if (m->best > ninf) {
            total_sum += m->sum * static_cast<double>(expf(m->best - g_best));
          }
        }
        s.lse = static_cast<double>(g_best) + log(total_sum);
      }
      s.global_summary = SampleBlockSummary{.sum = 0.0,
                                            .best = g_best,
                                            .best_index = g_best_index,
                                            .second = g_second,
                                            .second_index = g_second_index,
                                            .finite = g_finite,
                                            .bad = g_bad};
    }
    __syncthreads();
  } else {
    __syncthreads();
    if (tid == 0) {
      if (need_lse) s.lse = static_cast<double>(s.summary.best) + log(s.summary.sum);
      s.global_summary = s.summary;
    }
    __syncthreads();
  }
  out_summary = s.global_summary;
  out_lse = need_lse ? s.lse : 0.0;
}

template <int kCluster>
__device__ FilteredRow ComputeFilteredRow(SampleShared& s, const float* row, int n, int wbegin,
                                          int wend, unsigned tid, unsigned lane, unsigned warp,
                                          unsigned rank, unsigned below, unsigned& turn,
                                          float temperature, std::uint32_t top_k, float top_p,
                                          float min_p, float best, unsigned finite,
                                          int query_token) {
  const float ninf = NegativeInfinity();
  FilteredRow fr{};
  fr.best = best;
  fr.ninf = ninf;
  fr.min_p = min_p;
  fr.topk = (top_k != 0 && top_k < finite);
  const int scale_bits = 63 - (32 - __clz(n));
  fr.scale = ldexpf(1.0F, scale_bits);
  fr.inverse = 1.0F / temperature;
  fr.nucleus = (top_p < 1.0F);

  const auto at = [&](int base) {
    return base + static_cast<int>(lane) < wend ? row[base + static_cast<int>(lane)] : ninf;
  };
  const auto walk = [&](auto&& fn) {
    for (int base = wbegin; base < wend; base += 32 * kSampleUnroll) {
      float v[kSampleUnroll];
#pragma unroll
      for (int u = 0; u < kSampleUnroll; ++u) v[u] = at(base + (u * 32));
#pragma unroll
      for (int u = 0; u < kSampleUnroll; ++u) fn(v[u], base + (u * 32));
    }
  };

  if (fr.topk) {
    std::uint32_t prefix = 0;
    std::uint32_t mask = 0;
    std::uint32_t remaining = top_k;
    for (int shift = 24; shift >= 0; shift -= 8) {
      if (tid < 256) s.count[tid] = 0;
      __syncthreads();
      walk([&](float v, int /*base*/) {
        const std::uint32_t key = OrderedBits(v);
        const bool take = v > ninf && (key & mask) == prefix;
        const unsigned bin = take ? (key >> static_cast<unsigned>(shift)) & 255U : 256U;
        const unsigned peers = __match_any_sync(kFullMask, bin);
        if (take && lane == static_cast<unsigned>(__ffs(peers) - 1)) {
          atomicAdd(&s.count[bin], static_cast<unsigned>(__popc(peers)));
        }
      });
      ClusterRowDigits<kCluster>(s, tid, s.count);
      if (tid == 0) {
        std::uint32_t cumulative = 0;
        int d = 255;
        for (; d > 0; --d) {
          if (cumulative + s.digits[d] >= remaining) break;
          cumulative += static_cast<std::uint32_t>(s.digits[d]);
        }
        s.select[0] = static_cast<unsigned long long>(d);
        s.select[1] = cumulative;
      }
      __syncthreads();
      remaining -= static_cast<std::uint32_t>(s.select[1]);
      prefix |= static_cast<std::uint32_t>(s.select[0]) << static_cast<unsigned>(shift);
      mask |= 255U << static_cast<unsigned>(shift);
      __syncthreads();
    }
    fr.kb = SampleBoundary{.tau = prefix, .need = remaining, .before = 0};
    unsigned long long equal = 0;
    walk([&](float v, int /*base*/) {
      equal += static_cast<unsigned long long>(
          __popc(__ballot_sync(kFullMask, v > ninf && OrderedBits(v) == fr.kb.tau)));
    });
    fr.kb.before = ClusterWarpPrefix<kCluster>(s, tid, lane, warp, rank, turn, equal).before;
  }

  if (fr.nucleus) {
    unsigned long long own = 0;
    {
      unsigned long long seen = fr.kb.before;
      walk([&](float v, int /*base*/) {
        float w = 0.0F;
        own += fr.KeptWeight(v, seen, w, lane, below);
      });
    }
    unsigned long long total = SampleBlockSum(own, s.scan);
    if constexpr (kCluster > 1) total = ClusterRowSum<kCluster>(s, tid, turn, total);
    const double target = static_cast<double>(top_p) * static_cast<double>(total);
    unsigned long long remaining = static_cast<unsigned long long>(ceil(target));
    remaining = remaining < 1 ? 1 : remaining > total ? total : remaining;
    std::uint32_t prefix = 0;
    std::uint32_t mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
      for (unsigned i = tid; i < kSampleMassCopies * 256; i += kSampleThreads) {
        (&s.scratch.mass[0][0])[i] = 0;
      }
      __syncthreads();
      unsigned long long seen = fr.kb.before;
      walk([&](float v, int /*base*/) {
        float w = 0.0F;
        const unsigned long long f = fr.KeptWeight(v, seen, w, lane, below);
        const std::uint32_t bits = __float_as_uint(w);
        if (f != 0 && (bits & mask) == prefix) {
          atomicAdd(&s.scratch.mass[lane % kSampleMassCopies]
                                   [(bits >> static_cast<unsigned>(shift)) & 255U],
                    f);
        }
      });
      __syncthreads();
      if (tid < 256) {
        unsigned long long m = s.scratch.mass[0][tid];
        for (int c = 1; c < kSampleMassCopies; ++c) m += s.scratch.mass[c][tid];
        s.scratch.mass[0][tid] = m;
      }
      ClusterRowDigits<kCluster>(s, tid, &s.scratch.mass[0][0]);
      if (tid == 0) {
        unsigned long long cumulative = 0;
        int d = 255;
        for (; d > 0; --d) {
          if (cumulative + s.digits[d] >= remaining) break;
          cumulative += s.digits[d];
        }
        s.select[0] = static_cast<unsigned long long>(d);
        s.select[1] = cumulative;
      }
      __syncthreads();
      remaining -= s.select[1];
      prefix |= static_cast<std::uint32_t>(s.select[0]) << static_cast<unsigned>(shift);
      mask |= 255U << static_cast<unsigned>(shift);
      __syncthreads();
    }
    fr.omega = prefix;
    const unsigned long long each = __float2ull_rz(__uint_as_float(fr.omega) * fr.scale);
    fr.need_eq2 = each == 0 ? 0 : (remaining + each - 1) / each;
    unsigned long long equal = 0;
    unsigned long long seen = fr.kb.before;
    walk([&](float v, int /*base*/) {
      float w = 0.0F;
      const unsigned long long f = fr.KeptWeight(v, seen, w, lane, below);
      equal += static_cast<unsigned long long>(
          __popc(__ballot_sync(kFullMask, f != 0 && __float_as_uint(w) == fr.omega)));
    });
    fr.eq2_before = ClusterWarpPrefix<kCluster>(s, tid, lane, warp, rank, turn, equal).before;
  }

  unsigned long long own = 0;
  unsigned long long my_query = 0;
  {
    unsigned long long seen = fr.kb.before;
    unsigned long long seen2 = fr.eq2_before;
    walk([&](float v, int base) {
      const unsigned long long f = fr.FinalWeight(v, seen, seen2, lane, below);
      own += f;
      const int idx = base + static_cast<int>(lane);
      if (query_token >= 0 && idx == query_token && idx < wend) my_query = f;
    });
  }
  for (int o = 16; o > 0; o >>= 1) own += __shfl_xor_sync(kFullMask, own, o);
  const SamplePrefix mass = ClusterWarpPrefix<kCluster>(s, tid, lane, warp, rank, turn, own);
  fr.total = mass.total;
  if (query_token >= 0) {
    unsigned long long q_total = SampleBlockSum(my_query, s.scan);
    if constexpr (kCluster > 1) q_total = ClusterRowSum<kCluster>(s, tid, turn, q_total);
    fr.weight_at_draft = q_total;
  }
  return fr;
}

template <int kCluster>
__device__ void ComputeTopScores(SampleShared& s, const float* row, int wbegin, int wend,
                                 unsigned tid, unsigned lane, unsigned warp, unsigned rank,
                                 unsigned& turn, std::uint32_t top,
                                 const SampleBlockSummary& p_summary, float logit,
                                 unsigned& rank_out, unsigned& count_out) {
  using Blocks = SampleBlocks<kCluster>;
  const float ninf = NegativeInfinity();
  const bool aligned = (reinterpret_cast<std::uintptr_t>(row) & 15U) == 0;
  const bool track_second = (top == 2U);
  const float best = p_summary.best;
  const int best_index = p_summary.best_index;
  const unsigned finite = p_summary.finite;
  const unsigned count = top < finite ? top : finite;
  count_out = count;
  rank_out = 0U;

  if (top == 0) {
    if (tid == 0U && rank == 0U) s.rank_out = 0U;
    return;
  }

  const auto walk_vec = [&](auto&& fn) {
    int scalar_from = wbegin;
    if (aligned) {
      const int quads = (wend - wbegin) / 4;
      const auto* q = reinterpret_cast<const float4*>(row + wbegin);
      constexpr int kVecUnroll = 2;
      constexpr int kVecStep = 32 * kVecUnroll;
      int base = 0;
      for (; base + kVecStep <= quads; base += kVecStep) {
        float4 f[kVecUnroll];
#pragma unroll
        for (int u = 0; u < kVecUnroll; ++u) f[u] = q[base + (u * 32) + static_cast<int>(lane)];
#pragma unroll
        for (int u = 0; u < kVecUnroll; ++u) {
          const int idx = wbegin + (4 * (base + (u * 32) + static_cast<int>(lane)));
          fn(f[u].x, idx);
          fn(f[u].y, idx + 1);
          fn(f[u].z, idx + 2);
          fn(f[u].w, idx + 3);
        }
      }
      for (int j = base + static_cast<int>(lane); j < quads; j += 32) {
        const float4 f = q[j];
        const int idx = wbegin + (4 * j);
        fn(f.x, idx);
        fn(f.y, idx + 1);
        fn(f.z, idx + 2);
        fn(f.w, idx + 3);
      }
      scalar_from = wbegin + (4 * quads);
    }
    for (int i = scalar_from + static_cast<int>(lane); i < wend; i += 32) {
      fn(row[i], i);
    }
  };

  const bool need_above = (logit < best);
  if (count == 1U || (count == 2U && track_second)) {
    if (need_above) {
      unsigned above = 0;
      walk_vec([&](float v, int /*idx*/) { above += static_cast<unsigned>(v > logit); });
      above = SampleBlockSum(above, s.warp_finite);
      if constexpr (kCluster > 1) above = ClusterRowSum<kCluster>(s, tid, turn, above);
      rank_out = 1U + above;
    } else {
      rank_out = 1U;
    }
    if (tid == 0 && rank == 0) {
      s.pair_id[0] = best_index;
      s.pair_logit[0] = best;
      if (count == 2U) {
        s.pair_id[1] = p_summary.second_index;
        s.pair_logit[1] = p_summary.second;
      }
      s.rank_out = rank_out;
    }
    return;
  }

  __syncthreads();
  if (lane < count) {
    s.scratch.warp_top.val[warp][lane] = ninf;
    s.scratch.warp_top.id[warp][lane] = 0x7fffffff;
  }
  __syncwarp(kFullMask);
  float cutoff = ninf;
  int cutoff_id = 0x7fffffff;
  unsigned above = 0;
  const auto push_warp_top = [&](float v, int idx) {
    const bool cand = (v > ninf) && (v > cutoff || (v == cutoff && idx < cutoff_id));
    unsigned mask = __ballot_sync(kFullMask, cand);
    while (mask != 0U) {
      const int src = __ffs(static_cast<int>(mask)) - 1;
      mask &= mask - 1U;
      const float cv = __shfl_sync(kFullMask, v, src);
      const int ci = __shfl_sync(kFullMask, idx, src);
      if (cv > cutoff || (cv == cutoff && ci < cutoff_id)) {
        float new_cutoff = cutoff;
        int new_cutoff_id = cutoff_id;
        if (lane == 0U) {
          InsertSortedPair(s.scratch.warp_top.val[warp], s.scratch.warp_top.id[warp], count, cv,
                           ci);
          new_cutoff = s.scratch.warp_top.val[warp][count - 1U];
          new_cutoff_id = s.scratch.warp_top.id[warp][count - 1U];
        }
        cutoff = __shfl_sync(kFullMask, new_cutoff, 0);
        cutoff_id = __shfl_sync(kFullMask, new_cutoff_id, 0);
      }
    }
  };
  int scalar_from = wbegin;
  if (aligned) {
    const int quads = (wend - wbegin) / 4;
    const auto* q = reinterpret_cast<const float4*>(row + wbegin);
    for (int base = 0; base < quads; base += 32) {
      const int j = base + static_cast<int>(lane);
      const bool ok = j < quads;
      const float4 f = ok ? q[j] : make_float4(ninf, ninf, ninf, ninf);
      const int idx = wbegin + (4 * j);
      if (need_above && ok) {
        above += static_cast<unsigned>(f.x > logit) + static_cast<unsigned>(f.y > logit) +
                 static_cast<unsigned>(f.z > logit) + static_cast<unsigned>(f.w > logit);
      }
      push_warp_top(f.x, idx);
      push_warp_top(f.y, idx + 1);
      push_warp_top(f.z, idx + 2);
      push_warp_top(f.w, idx + 3);
    }
    scalar_from = wbegin + (4 * quads);
  }
  for (int base = scalar_from; base < wend; base += 32) {
    const int idx = base + static_cast<int>(lane);
    const float v = idx < wend ? row[idx] : ninf;
    if (need_above) above += static_cast<unsigned>(v > logit);
    push_warp_top(v, idx);
  }
  if (need_above) {
    for (int o = 16; o > 0; o >>= 1) above += __shfl_xor_sync(kFullMask, above, o);
    if (lane == 0U) s.warp_finite[warp] = above;
  }
  __syncthreads();
  if (tid == 0U) {
    for (unsigned k = 0; k < count; ++k) {
      s.pair_logit[k] = s.scratch.warp_top.val[0][k];
      s.pair_id[k] = s.scratch.warp_top.id[0][k];
    }
    for (unsigned w = 1; w < static_cast<unsigned>(kSampleWarps); ++w) {
      for (unsigned k = 0; k < count; ++k) {
        const float cv = s.scratch.warp_top.val[w][k];
        const int ci = s.scratch.warp_top.id[w][k];
        if (!(cv > ninf)) break;
        const float tv = s.pair_logit[count - 1U];
        const int ti = s.pair_id[count - 1U];
        if (!(cv > tv || (cv == tv && ci < ti))) break;
        InsertSortedPair(s.pair_logit, s.pair_id, count, cv, ci);
      }
    }
    unsigned block_above = 0;
    if (need_above) {
      for (int i = 0; i < kSampleWarps; ++i) block_above += s.warp_finite[i];
    }
    s.rank_out = block_above;
  }
  if constexpr (kCluster > 1) {
    Blocks::Sync();
    if (rank == 0U && tid == 0U) {
      unsigned total_above = s.rank_out;
      for (unsigned r = 1; r < static_cast<unsigned>(kCluster); ++r) {
        total_above += *Blocks::At(&s.rank_out, r);
        const float* vals = Blocks::At(&s.pair_logit[0], r);
        const int* ids = Blocks::At(&s.pair_id[0], r);
        for (unsigned k = 0; k < count; ++k) {
          const float cv = vals[k];
          const int ci = ids[k];
          if (!(cv > ninf)) break;
          const float tv = s.pair_logit[count - 1U];
          const int ti = s.pair_id[count - 1U];
          if (!(cv > tv || (cv == tv && ci < ti))) break;
          InsertSortedPair(s.pair_logit, s.pair_id, count, cv, ci);
        }
      }
      s.rank_out = 1U + total_above;
    }
  } else if (tid == 0U) {
    s.rank_out = 1U + s.rank_out;
  }
}

template <int kCluster>
__device__ void WriteSampleRecord(SampleShared& s, std::int32_t* record, unsigned tid,
                                  unsigned rank, int token, float logit, double lse,
                                  std::uint32_t top, unsigned count) {
  __syncthreads();
  if (rank == 0) {
    const unsigned final_rank = s.rank_out;
    const auto bits = static_cast<unsigned long long>(__double_as_longlong(lse));
    for (unsigned i = tid; i < static_cast<unsigned>(kSampleRecordWords); i += kSampleThreads) {
      std::int32_t word = 0;
      if (i == 0) word = token;
      if (i == 2) word = __float_as_int(static_cast<float>(static_cast<double>(logit) - lse));
      if (i == 3) word = __float_as_int(static_cast<float>(lse));
      if (i == 4) word = __float_as_int(logit);
      if (i == 5) word = static_cast<std::int32_t>(final_rank);
      if (i == 6) word = static_cast<std::int32_t>(top != 0 ? count : 0U);
      if (i == 8) word = static_cast<std::int32_t>(static_cast<std::uint32_t>(bits));
      if (i == 9) word = static_cast<std::int32_t>(static_cast<std::uint32_t>(bits >> 32U));
      if (i >= 10 && top != 0 && (i - 10) / 2 < count) {
        const unsigned j = (i - 10) / 2;
        word = (i % 2 == 0) ? s.pair_id[j] : __float_as_int(s.pair_logit[j]);
      }
      record[i] = word;
    }
  }
}

template <int kCluster>
__device__ int DrawFromWeight(SampleShared& s, int wbegin, int wend, unsigned tid, unsigned lane,
                              unsigned warp, unsigned rank, unsigned& turn, double u,
                              int fallback_token, auto&& weight_fn) {
  if (tid == 0) s.found = -1;
  unsigned long long own = 0;
  weight_fn([&](int /*idx*/, unsigned long long w) { own += w; });
  for (int o = 16; o > 0; o >>= 1) own += __shfl_xor_sync(kFullMask, own, o);
  const SamplePrefix mass = ClusterWarpPrefix<kCluster>(s, tid, lane, warp, rank, turn, own);
  const unsigned long long before = mass.before;
  const unsigned long long total = mass.total;
  if (total == 0ULL) return fallback_token;
  unsigned long long target = static_cast<unsigned long long>(u * static_cast<double>(total));
  if (target >= total) target = total - 1ULL;
  __syncthreads();
  if (own != 0 && target >= before && target - before < own) {
    unsigned long long cumulative = before;
    bool done = false;
    weight_fn([&](int idx, unsigned long long f) {
      if (done) return;
      unsigned long long inclusive = f;
      for (int o = 1; o < 32; o <<= 1) {
        const unsigned long long m = __shfl_up_sync(kFullMask, inclusive, o);
        if (lane >= static_cast<unsigned>(o)) inclusive += m;
      }
      const unsigned hit = __ballot_sync(kFullMask, f != 0 && target < cumulative + inclusive);
      if (hit != 0) {
        if (lane == static_cast<unsigned>(__ffs(hit) - 1)) s.found = idx;
        done = true;
      } else {
        cumulative += __shfl_sync(kFullMask, inclusive, 31);
      }
    });
  }
  __syncthreads();
  int token = fallback_token;
  const int mine = s.found;
  ClusterExchange<kCluster>(s, tid, turn, static_cast<std::uint32_t>(mine), 0,
                            [&](unsigned /*r*/, unsigned long long w, unsigned long long /*w1*/) {
                              const auto f = static_cast<int>(static_cast<std::uint32_t>(w));
                              if (f >= 0) token = f;
                            });
  return token;
}

template <int kCluster>
__global__ void __launch_bounds__(kSampleThreads)
    SampleRowsKernel(const float* __restrict__ x, int n, std::int64_t row_stride,
                     const std::int32_t* __restrict__ params, std::int32_t* __restrict__ out) {
  using Blocks = SampleBlocks<kCluster>;
  __shared__ SampleShared s;
  const unsigned row_index = blockIdx.x / static_cast<unsigned>(kCluster);
  const unsigned rank = Blocks::Rank();
  const float* row = x + static_cast<std::int64_t>(row_index) * row_stride;
  const std::int32_t* p = params + static_cast<std::int64_t>(row_index) * kSampleRowWords;
  std::int32_t* record = out + static_cast<std::int64_t>(row_index) * kSampleRecordWords;
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31U;
  const unsigned warp = tid >> 5U;
  const unsigned below = (1U << lane) - 1U;
  constexpr int kRowWarps = kSampleWarps * kCluster;
  const int seg = (((n + kRowWarps - 1) / kRowWarps) + 127) / 128 * 128;
  const int wbegin = min(n, static_cast<int>((rank * kSampleWarps) + warp) * seg);
  const int wend = min(n, wbegin + seg);
  const float ninf = NegativeInfinity();
  unsigned turn = 0;

  const auto top = static_cast<std::uint32_t>(p[11]);
  SampleBlockSummary summary{};
  double lse = 0.0;
  ComputeRowSummary<kCluster>(s, row, wbegin, wend, tid, lane, warp, rank,
                              /*track_second=*/top == 2U,
                              /*need_lse=*/true, summary, lse);

  const float temperature = __int_as_float(p[0]);
  const auto top_k = static_cast<std::uint32_t>(p[1]);
  const float top_p = __int_as_float(p[2]);
  const float min_p = __int_as_float(p[3]);
  const int forced = p[10] < 0 ? -1 : p[10];
  const bool valid = isfinite(temperature) && temperature >= 0.0F && !isnan(top_p) &&
                     top_p > 0.0F && top_p <= 1.0F && !isnan(min_p) && min_p >= 0.0F &&
                     min_p <= 1.0F && top <= static_cast<std::uint32_t>(kSampleTopMost) &&
                     forced < n;
  int status = !valid ? 3 : summary.bad != 0 ? 2 : summary.finite == 0 ? 1 : 0;
  if (status == 0 && forced >= 0 && !(row[forced] > ninf)) status = 2;
  if (status != 0) {
    if (rank == 0) {
      for (unsigned i = tid; i < static_cast<unsigned>(kSampleRecordWords); i += kSampleThreads) {
        record[i] = i == 1 ? status : 0;
      }
    }
    if constexpr (kCluster > 1) Blocks::Sync();
    return;
  }

  int token = forced >= 0 ? forced : summary.best_index;
  if (forced < 0 && temperature != 0.0F && top_k != 1) {
    const FilteredRow fr = ComputeFilteredRow<kCluster>(
        s, row, n, wbegin, wend, tid, lane, warp, rank, below, turn, temperature, top_k, top_p,
        min_p, summary.best, summary.finite, /*query_token=*/-1);
    const double u = SampleUniform(p);
    const auto at = [&](int base) {
      return base + static_cast<int>(lane) < wend ? row[base + static_cast<int>(lane)] : ninf;
    };
    token = DrawFromWeight<kCluster>(
        s, wbegin, wend, tid, lane, warp, rank, turn, u, summary.best_index, [&](auto&& emit) {
          unsigned long long seen = fr.kb.before;
          unsigned long long seen2 = fr.eq2_before;
          for (int base = wbegin; base < wend; base += 32) {
            const unsigned long long f = fr.FinalWeight(at(base), seen, seen2, lane, below);
            emit(base + static_cast<int>(lane), f);
          }
        });
  }
  const float logit = row[token];
  unsigned rank_out = 0U;
  unsigned count = 0U;
  ComputeTopScores<kCluster>(s, row, wbegin, wend, tid, lane, warp, rank, turn, top, summary, logit,
                             rank_out, count);
  WriteSampleRecord<kCluster>(s, record, tid, rank, token, logit, lse, top, count);
  if constexpr (kCluster > 1) Blocks::Sync();
}

// One cluster/block per verify row across all segments in parallel.
// Handles:
//   - bonus row (draft_token < 0): draw y_D ~ P with u_res
//   - point-mass draft (draft_token >= 0 && q_logits == 0): Leviathan point-mass
//   - sampled MTP draft (draft_token >= 0 && q_logits != 0): exact residual
//     rejection with 62-bit fixed-point ResidualWeight (0 at draft_token, so
//     every rejection strictly emits y_r != draft_token).
template <int kCluster>
__global__ void __launch_bounds__(kSampleThreads)
    VerifySampledDraftRowsKernel(const paging::SampledVerifyRowDesc* __restrict__ descs) {
  using Blocks = SampleBlocks<kCluster>;
  __shared__ SampleShared s;
  const unsigned row_index = blockIdx.x / static_cast<unsigned>(kCluster);
  const unsigned rank = Blocks::Rank();
  const paging::SampledVerifyRowDesc desc = descs[row_index];
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31U;
  const unsigned warp = tid >> 5U;
  const unsigned below = (1U << lane) - 1U;
  const float ninf = NegativeInfinity();
  unsigned turn = 0;

  const auto* p_row = reinterpret_cast<const float*>(desc.p_logits);
  const auto* q_row = reinterpret_cast<const float*>(desc.q_logits);
  auto* record = reinterpret_cast<std::int32_t*>(desc.out_record);
  const int n = desc.n;
  const float temperature = desc.temperature;
  const std::uint32_t top_k = desc.top_k;
  const float top_p = desc.top_p;
  const float min_p = desc.min_p;
  const std::uint32_t top = desc.score_top;
  const int d = desc.draft_token;

  const auto write_error = [&](int status) {
    if (rank == 0 && record != nullptr) {
      for (unsigned i = tid; i < static_cast<unsigned>(kSampleRecordWords); i += kSampleThreads) {
        record[i] = i == 1 ? status : 0;
      }
    }
    if constexpr (kCluster > 1) Blocks::Sync();
  };

  const bool valid = p_row != nullptr && record != nullptr && n > 0 && isfinite(temperature) &&
                     temperature >= 0.0F && !isnan(top_p) && top_p > 0.0F && top_p <= 1.0F &&
                     !isnan(min_p) && min_p >= 0.0F && min_p <= 1.0F &&
                     top <= static_cast<std::uint32_t>(kSampleTopMost);
  if (!valid) {
    write_error(3);
    return;
  }

  constexpr int kRowWarps = kSampleWarps * kCluster;
  const int seg = (((n + kRowWarps - 1) / kRowWarps) + 127) / 128 * 128;
  const int wbegin = min(n, static_cast<int>((rank * kSampleWarps) + warp) * seg);
  const int wend = min(n, wbegin + seg);
  const auto at_p = [&](int base) {
    return base + static_cast<int>(lane) < wend ? p_row[base + static_cast<int>(lane)] : ninf;
  };
  const auto at_q = [&](int base) {
    return base + static_cast<int>(lane) < wend ? q_row[base + static_cast<int>(lane)] : ninf;
  };

  SampleBlockSummary p_summary{};
  double p_lse = 0.0;
  ComputeRowSummary<kCluster>(s, p_row, wbegin, wend, tid, lane, warp, rank,
                              /*track_second=*/top == 2U, /*need_lse=*/true, p_summary, p_lse);
  if (p_summary.bad != 0 || p_summary.finite == 0) {
    write_error(p_summary.bad != 0 ? 2 : 1);
    return;
  }

  int token = p_summary.best_index;
  if (temperature != 0.0F && top_k != 1U) {
    const int query_d = (d >= 0 && d < n) ? d : -1;
    const bool has_draft = (d >= 0);
    const FilteredRow pf = ComputeFilteredRow<kCluster>(
        s, p_row, n, wbegin, wend, tid, lane, warp, rank, below, turn, temperature, top_k, top_p,
        min_p, p_summary.best, p_summary.finite, has_draft ? query_d : -1);
    const unsigned long long Tp = pf.total;
    const unsigned long long fp_d = (query_d >= 0) ? pf.weight_at_draft : 0ULL;
    const double u_res = SampleUniformKey(desc.seed, desc.stream, desc.position);

    if (!has_draft) {
      // Bonus row: draw y_D ~ P.
      token = DrawFromWeight<kCluster>(s, wbegin, wend, tid, lane, warp, rank, turn, u_res,
                                       p_summary.best_index, [&](auto&& emit) {
                                         unsigned long long seen = pf.kb.before;
                                         unsigned long long seen2 = pf.eq2_before;
                                         for (int base = wbegin; base < wend; base += 32) {
                                           const unsigned long long f =
                                               pf.FinalWeight(at_p(base), seen, seen2, lane, below);
                                           emit(base + static_cast<int>(lane), f);
                                         }
                                       });
    } else if (q_row == nullptr) {
      // Point-mass draft: accept iff fp(d) == Tp || (fp(d) > 0 && u_acc < fp(d) / Tp).
      const double u_acc =
          SampleUniformKey(desc.seed, desc.stream ^ execution::kAcceptStream, desc.position);
      const bool accepted =
          Tp > 0 &&
          (fp_d == Tp || (fp_d > 0 && u_acc * static_cast<double>(Tp) < static_cast<double>(fp_d)));
      if (accepted) {
        token = d;
      } else {
        token = DrawFromWeight<kCluster>(s, wbegin, wend, tid, lane, warp, rank, turn, u_res,
                                         p_summary.best_index, [&](auto&& emit) {
                                           unsigned long long seen = pf.kb.before;
                                           unsigned long long seen2 = pf.eq2_before;
                                           for (int base = wbegin; base < wend; base += 32) {
                                             const int idx = base + static_cast<int>(lane);
                                             const unsigned long long f = pf.FinalWeight(
                                                 at_p(base), seen, seen2, lane, below);
                                             emit(idx, idx == d ? 0ULL : f);
                                           }
                                         });
      }
    } else {
      // Sampled MTP draft: reuse SampleShared for Q after a cluster barrier.
      if constexpr (kCluster > 1) Blocks::Sync();
      SampleBlockSummary q_summary{};
      double q_lse = 0.0;
      ComputeRowSummary<kCluster>(s, q_row, wbegin, wend, tid, lane, warp, rank,
                                  /*track_second=*/false, /*need_lse=*/false, q_summary, q_lse);
      if (q_summary.bad != 0 || q_summary.finite == 0) {
        write_error(q_summary.bad != 0 ? 2 : 1);
        return;
      }
      const FilteredRow qf = ComputeFilteredRow<kCluster>(
          s, q_row, n, wbegin, wend, tid, lane, warp, rank, below, turn, temperature, top_k, top_p,
          min_p, q_summary.best, q_summary.finite, query_d);
      const unsigned long long Tq = qf.total;
      const unsigned long long fq_d = (query_d >= 0) ? qf.weight_at_draft : 0ULL;
      const double p_d = Tp > 0 ? static_cast<double>(fp_d) / static_cast<double>(Tp) : 0.0;
      const double q_d = Tq > 0 ? static_cast<double>(fq_d) / static_cast<double>(Tq) : 0.0;
      const double u_acc =
          SampleUniformKey(desc.seed, desc.stream ^ execution::kAcceptStream, desc.position);
      const bool accepted = fp_d > 0 && (fq_d == 0 || p_d >= q_d || u_acc * q_d < p_d);
      if (accepted) {
        token = d;
      } else {
        // 62-bit fixed-point residual max(0, P(x) - Q(x)), 0 at x == d.
        // total_res <= ~2^62 << UINT64_MAX (overflow-free, cluster-associative).
        const double inv_Tp = Tp > 0 ? 1.0 / static_cast<double>(Tp) : 0.0;
        const double inv_Tq = Tq > 0 ? 1.0 / static_cast<double>(Tq) : 0.0;
        unsigned long long my_res = 0;
        {
          unsigned long long seen_p = pf.kb.before;
          unsigned long long seen2_p = pf.eq2_before;
          unsigned long long seen_q = qf.kb.before;
          unsigned long long seen2_q = qf.eq2_before;
          for (int base = wbegin; base < wend; base += 32) {
            const int idx = base + static_cast<int>(lane);
            const unsigned long long fp_x =
                pf.FinalWeight(at_p(base), seen_p, seen2_p, lane, below);
            const unsigned long long fq_x =
                qf.FinalWeight(at_q(base), seen_q, seen2_q, lane, below);
            if (idx != d && idx < wend && fp_x != 0) {
              const double diff =
                  (static_cast<double>(fp_x) * inv_Tp) - (static_cast<double>(fq_x) * inv_Tq);
              if (diff > 0.0) my_res += __double2ull_rz(diff * 0x1.0p62);
            }
          }
        }
        unsigned long long total_res = SampleBlockSum(my_res, s.scan);
        if constexpr (kCluster > 1) total_res = ClusterRowSum<kCluster>(s, tid, turn, total_res);
        if (total_res > 0) {
          token = DrawFromWeight<kCluster>(
              s, wbegin, wend, tid, lane, warp, rank, turn, u_res, p_summary.best_index,
              [&](auto&& emit) {
                unsigned long long seen_p = pf.kb.before;
                unsigned long long seen2_p = pf.eq2_before;
                unsigned long long seen_q = qf.kb.before;
                unsigned long long seen2_q = qf.eq2_before;
                for (int base = wbegin; base < wend; base += 32) {
                  const int idx = base + static_cast<int>(lane);
                  const unsigned long long fp_x =
                      pf.FinalWeight(at_p(base), seen_p, seen2_p, lane, below);
                  const unsigned long long fq_x =
                      qf.FinalWeight(at_q(base), seen_q, seen2_q, lane, below);
                  unsigned long long rw = 0ULL;
                  if (idx != d && idx < wend && fp_x != 0) {
                    const double diff =
                        (static_cast<double>(fp_x) * inv_Tp) - (static_cast<double>(fq_x) * inv_Tq);
                    if (diff > 0.0) rw = __double2ull_rz(diff * 0x1.0p62);
                  }
                  emit(idx, rw);
                }
              });
        } else {
          // Microscopic rounding fallback: draw from P without draft_token.
          token = DrawFromWeight<kCluster>(s, wbegin, wend, tid, lane, warp, rank, turn, u_res,
                                           p_summary.best_index, [&](auto&& emit) {
                                             unsigned long long seen = pf.kb.before;
                                             unsigned long long seen2 = pf.eq2_before;
                                             for (int base = wbegin; base < wend; base += 32) {
                                               const int idx = base + static_cast<int>(lane);
                                               const unsigned long long f = pf.FinalWeight(
                                                   at_p(base), seen, seen2, lane, below);
                                               emit(idx, idx == d ? 0ULL : f);
                                             }
                                           });
        }
      }
    }
  } else if (q_row != nullptr) {
    // Parity with execution::VerifySampledDraft: still validate Q at greedy settings.
    if constexpr (kCluster > 1) Blocks::Sync();
    SampleBlockSummary q_summary{};
    double q_lse = 0.0;
    ComputeRowSummary<kCluster>(s, q_row, wbegin, wend, tid, lane, warp, rank,
                                /*track_second=*/false, /*need_lse=*/false, q_summary, q_lse);
    if (q_summary.bad != 0 || q_summary.finite == 0) {
      write_error(q_summary.bad != 0 ? 2 : 1);
      return;
    }
  }

  const float logit = p_row[token];
  unsigned rank_out = 0U;
  unsigned count = 0U;
  ComputeTopScores<kCluster>(s, p_row, wbegin, wend, tid, lane, warp, rank, turn, top, p_summary,
                             logit, rank_out, count);
  WriteSampleRecord<kCluster>(s, record, tid, rank, token, logit, p_lse, top, count);
  if constexpr (kCluster > 1) Blocks::Sync();
}

// A row a cluster of blocks (XM6) where the device runs clusters and an
// 8-block one fits: the widest of 8, 4 or 2 blocks that keeps every block of
// the launch resident at once.
constexpr unsigned kSampleClusterMost = 8;
constexpr int kSampleDevices = 16;

struct SampleDevice {
  bool clusters = false;
  unsigned sms = 0;
};

template <typename KernelFn>
inline SampleDevice FindSampleDeviceFor(int device, KernelFn kernel) {
  SampleDevice out{};
  int sms = 0;
  if (!HasFeatures(device, execution::kClusters) ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
    (void)cudaGetLastError();
    return out;
  }
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(kSampleClusterMost);
  config.blockDim = dim3(kSampleThreads);
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeClusterDimension;
  attribute.val.clusterDim.x = kSampleClusterMost;
  attribute.val.clusterDim.y = 1;
  attribute.val.clusterDim.z = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  int active = 0;
  const cudaError_t queried = cudaOccupancyMaxActiveClusters(&active, kernel, &config);
  if (queried != cudaSuccess) (void)cudaGetLastError();
  out.clusters = queried == cudaSuccess && active > 0;
  out.sms = static_cast<unsigned>(sms);
  return out;
}

inline SampleDevice SampleDeviceInfo() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kSampleDevices) return {};
  static std::array<std::once_flag, kSampleDevices> once;
  static std::array<SampleDevice, kSampleDevices> info;
  std::call_once(once[static_cast<std::size_t>(device)], [device] {
    info[static_cast<std::size_t>(device)] =
        FindSampleDeviceFor(device, SampleRowsKernel<kSampleClusterMost>);
  });
  return info[static_cast<std::size_t>(device)];
}

inline SampleDevice VerifySampleDeviceInfo() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kSampleDevices) return {};
  static std::array<std::once_flag, kSampleDevices> once;
  static std::array<SampleDevice, kSampleDevices> info;
  std::call_once(once[static_cast<std::size_t>(device)], [device] {
    info[static_cast<std::size_t>(device)] =
        FindSampleDeviceFor(device, VerifySampledDraftRowsKernel<kSampleClusterMost>);
  });
  return info[static_cast<std::size_t>(device)];
}

inline unsigned ClusterForDevice(const SampleDevice& d, unsigned rows) {
  if (!d.clusters) return 1;
  for (unsigned c = kSampleClusterMost; c > 1; c /= 2) {
    if (static_cast<unsigned long long>(rows) * c <= d.sms) return c;
  }
  return 1;
}

inline unsigned SampleClusterOf(unsigned rows) {
  return ClusterForDevice(SampleDeviceInfo(), rows);
}

template <int kCluster>
inline cudaError_t LaunchSampleCluster(cudaStream_t stream, unsigned rows, const float* logits,
                                       int n, std::int64_t stride, const std::int32_t* params,
                                       std::int32_t* records) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(rows * kCluster);
  config.blockDim = dim3(kSampleThreads);
  config.stream = stream;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeClusterDimension;
  attribute.val.clusterDim.x = kCluster;
  attribute.val.clusterDim.y = 1;
  attribute.val.clusterDim.z = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, SampleRowsKernel<kCluster>, logits, n, stride, params,
                            records);
}

inline cudaError_t LaunchSampleRows(cudaStream_t stream, unsigned count, const float* logits, int n,
                                    std::int64_t stride, const std::int32_t* params,
                                    std::int32_t* records) {
  switch (SampleClusterOf(count)) {
    case 8:
      return LaunchSampleCluster<8>(stream, count, logits, n, stride, params, records);
    case 4:
      return LaunchSampleCluster<4>(stream, count, logits, n, stride, params, records);
    case 2:
      return LaunchSampleCluster<2>(stream, count, logits, n, stride, params, records);
    default:
      SampleRowsKernel<1><<<count, kSampleThreads, 0, stream>>>(logits, n, stride, params, records);
      return cudaGetLastError();
  }
}

template <int kCluster>
inline cudaError_t LaunchVerifySampleCluster(cudaStream_t stream, unsigned rows,
                                             const paging::SampledVerifyRowDesc* descs) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(rows * kCluster);
  config.blockDim = dim3(kSampleThreads);
  config.stream = stream;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeClusterDimension;
  attribute.val.clusterDim.x = kCluster;
  attribute.val.clusterDim.y = 1;
  attribute.val.clusterDim.z = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, VerifySampledDraftRowsKernel<kCluster>, descs);
}

inline cudaError_t LaunchVerifySampledDraftRows(cudaStream_t stream, unsigned count,
                                                const paging::SampledVerifyRowDesc* descs) {
  switch (ClusterForDevice(VerifySampleDeviceInfo(), count)) {
    case 8:
      return LaunchVerifySampleCluster<8>(stream, count, descs);
    case 4:
      return LaunchVerifySampleCluster<4>(stream, count, descs);
    case 2:
      return LaunchVerifySampleCluster<2>(stream, count, descs);
    default:
      VerifySampledDraftRowsKernel<1><<<count, kSampleThreads, 0, stream>>>(descs);
      return cudaGetLastError();
  }
}

}  // namespace llmp::kernels::device
