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
// - no dropout, ALiBi, softcap, split-KV, paging or LSE; K/V cells a whole
//   number of key tiles (the caller checks); query tiles run heaviest first.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#define FLASH_NAMESPACE llmp_fa2
#include "kernels/ggml/fa2_kernel_traits.h"
#include "kernels/ggml/fa2_prefill.h"
#include "kernels/ggml/fa2_softmax.h"
#include "kernels/ggml/fa2_utils.h"

namespace llmp_fa2 {
namespace {

using Args = llmp::kernels::ggml::fa2::Args;

enum : std::uint8_t { kHidden = 0, kOpen = 1, kMixed = 2 };

template <int kBlockM, int kBlockN>
__global__ void __launch_bounds__(256)
    ClassifyTiles(const half* __restrict__ mask, std::int64_t mask_row, int rows, int n_blocks,
                  std::uint8_t* __restrict__ classes) {
  const int nb = blockIdx.x;
  const int mb = blockIdx.y;
  const int r_end = min(kBlockM, rows - mb * kBlockM);
  constexpr int kVectors = kBlockN / 8;
  int finite = 0;
  int zero = 1;
  const half* base = mask + static_cast<std::int64_t>(mb) * kBlockM * mask_row + nb * kBlockN;
  for (int i = threadIdx.x; i < r_end * kVectors; i += blockDim.x) {
    const int r = i / kVectors;
    const int c = (i % kVectors) * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(base + r * mask_row + c);
    const half2* h = reinterpret_cast<const half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __half22float2(h[j]);
      finite |= static_cast<int>(isfinite(f.x)) | static_cast<int>(isfinite(f.y));
      zero &= static_cast<int>(f.x == 0.0f && f.y == 0.0f);
    }
  }
  finite = __syncthreads_or(finite);
  zero = __syncthreads_and(zero);
  if (threadIdx.x == 0) {
    classes[static_cast<std::int64_t>(mb) * n_blocks + nb] =
        finite == 0 ? kHidden : (zero != 0 ? kOpen : kMixed);
  }
}

template <typename KT>
__global__ void __launch_bounds__(KT::kNThreads) Forward(const __grid_constant__ Args p) {
  using Element = typename KT::Element;
  constexpr int kBlockM = KT::kBlockM;
  constexpr int kBlockN = KT::kBlockN;
  constexpr int kHeadDim = KT::kHeadDim;
  constexpr int kNThreads = KT::kNThreads;

  extern __shared__ char smem_[];
  const int tidx = threadIdx.x;
  // Heaviest query tiles first: under a causal mask the last tiles read the most keys.
  const int m_block = gridDim.x - 1 - blockIdx.x;
  const int bidh = blockIdx.y;
  const int n_blocks = p.cells / kBlockN;
  const std::uint8_t* cls =
      p.classes != nullptr ? p.classes + static_cast<std::int64_t>(m_block) * n_blocks : nullptr;
  const auto hidden = [&](int n) { return cls != nullptr && cls[n] == kHidden; };

  float* o = p.o + bidh * p.o_head;
  const int row0 = m_block * kBlockM;

  typename KT::TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_thread_slice(tidx);
  Tensor acc_o = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kHeadDim>>{});
  Tensor caccO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
  Tensor taccOcO = thr_mma.partition_C(caccO);
  clear(acc_o);

  int n = n_blocks - 1;
  while (n >= 0 && hidden(n)) --n;
  if (n < 0) {  // every cell hidden from every row of the tile: zeros (patch 0007's convention)
#pragma unroll
    for (int i = 0; i < size(acc_o); ++i) {
      const int row = row0 + get<0>(taccOcO(i));
      if (row < p.rows) o[row * p.o_row + get<1>(taccOcO(i))] = 0.0f;
    }
    return;
  }

  Tensor sQ =
      make_tensor(make_smem_ptr(reinterpret_cast<Element*>(smem_)), typename KT::SmemLayoutQ{});
  Tensor sK = make_tensor(sQ.data() + size(sQ), typename KT::SmemLayoutKV{});
  Tensor sV = make_tensor(sK.data() + size(sK), typename KT::SmemLayoutKV{});
  Tensor sVt = make_tensor(sV.data(), typename KT::SmemLayoutVtransposed{});
  Tensor sVtNoSwizzle = make_tensor(sV.data().get(), typename KT::SmemLayoutVtransposedNoSwizzle{});

  // Q: F32 rows rounded to F16 into the swizzled tile; rows past the end are zero.
  {
    const float* q = p.q + bidh * p.q_head;
    for (int i = tidx; i < kBlockM * (kHeadDim / 2); i += kNThreads) {
      const int m = i / (kHeadDim / 2);
      const int d = 2 * (i % (kHeadDim / 2));
      const int row = row0 + m;
      const float2 value = row < p.rows ? *reinterpret_cast<const float2*>(q + row * p.q_row + d)
                                        : make_float2(0.0f, 0.0f);
      sQ(m, d) = Element(value.x);
      sQ(m, d + 1) = Element(value.y);
    }
  }

  const int kv_head = bidh / (p.heads / p.kv_heads);
  Tensor mK = make_tensor(
      make_gmem_ptr(const_cast<Element*>(static_cast<const Element*>(p.k)) + kv_head * p.k_head),
      make_shape(p.cells, Int<kHeadDim>{}), make_stride(p.k_row, _1{}));
  Tensor gK = local_tile(mK, Shape<Int<kBlockN>, Int<kHeadDim>>{}, make_coord(_, 0));
  Tensor mV = make_tensor(
      make_gmem_ptr(const_cast<Element*>(static_cast<const Element*>(p.v)) + kv_head * p.v_head),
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

  FLASH_NAMESPACE::copy</*Is_even_MN=*/true, /*Is_even_K=*/true>(
      gmem_tiled_copy_QKV, tKgK(_, _, _, n), tKsK, tKVcKV, tKVpKV);
  cute::cp_async_fence();

  FLASH_NAMESPACE::Softmax<2 * size<1>(acc_o)> softmax;
  const float inv_scale = 1.0f / p.scale;
  const float scale_log2 = p.scale * static_cast<float>(M_LOG2E);
  const half* mask = static_cast<const half*>(p.mask);

  bool first = true;
  while (true) {
    Tensor acc_s = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});
    clear(acc_s);
    FLASH_NAMESPACE::cp_async_wait<0>();
    __syncthreads();
    FLASH_NAMESPACE::copy</*Is_even_MN=*/true, /*Is_even_K=*/true>(
        gmem_tiled_copy_QKV, tVgV(_, _, _, n), tVsV, tKVcKV, tKVpKV);
    cute::cp_async_fence();
    // The next visible tile and this one's class, read before the product so the
    // loads' latency hides behind it rather than stalling the next K copy.
    int next = n - 1;
    while (next >= 0 && hidden(next)) --next;
    const bool mixed = cls != nullptr && cls[n] == kMixed;

    FLASH_NAMESPACE::gemm</*A_in_regs=*/false>(acc_s, tSrQ, tSrK, tSsQ, tSsK, tiled_mma,
                                               smem_tiled_copy_Q, smem_tiled_copy_K,
                                               smem_thr_copy_Q, smem_thr_copy_K);
    if (mixed) {
      const half* tile = mask + n * kBlockN;
#pragma unroll
      for (int i = 0; i < size(acc_s); ++i) {
        const int row = row0 + get<0>(taccScS(i));
        const float m =
            row < p.rows ? __half2float(tile[row * p.mask_row + get<1>(taccScS(i))]) : 0.0f;
        acc_s(i) += m * inv_scale;
      }
    }

    FLASH_NAMESPACE::cp_async_wait<0>();
    __syncthreads();
    if (next >= 0) {
      FLASH_NAMESPACE::copy</*Is_even_MN=*/true, /*Is_even_K=*/true>(
          gmem_tiled_copy_QKV, tKgK(_, _, _, next), tKsK, tKVcKV, tKVpKV);
      cute::cp_async_fence();
    }

    if (first) {
      softmax.template softmax_rescale_o</*Is_first=*/true, /*Check_inf=*/true>(acc_s, acc_o,
                                                                                scale_log2);
    } else {
      softmax.template softmax_rescale_o</*Is_first=*/false, /*Check_inf=*/true>(acc_s, acc_o,
                                                                                 scale_log2);
    }
    first = false;

    Tensor rP = FLASH_NAMESPACE::convert_type<Element>(acc_s);
    Tensor tOrP = make_tensor(
        rP.data(), FLASH_NAMESPACE::convert_layout_acc_Aregs<typename KT::TiledMma>(rP.layout()));
    FLASH_NAMESPACE::gemm_rs(acc_o, tOrP, tOrVt, tOsVt, tiled_mma, smem_tiled_copy_V,
                             smem_thr_copy_V);
    if (next < 0) break;
    n = next;
  }

  // Normalize, the sink joining each row's sum; rows with nothing visible and no sink are zero.
  FLASH_NAMESPACE::SumOp<float> sum_op;
  FLASH_NAMESPACE::quad_allreduce_(softmax.row_sum, softmax.row_sum, sum_op);
  Tensor acc_o_rowcol =
      make_tensor(acc_o.data(), FLASH_NAMESPACE::convert_layout_acc_rowcol(acc_o.layout()));
  const float sink = p.sinks != nullptr ? p.sinks[bidh] * inv_scale : -INFINITY;
#pragma unroll
  for (int mi = 0; mi < size<0>(acc_o_rowcol); ++mi) {
    const float max = softmax.row_max(mi);
    float sum = softmax.row_sum(mi);
    float factor = 1.0f;
    if (p.sinks != nullptr) {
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
      *reinterpret_cast<float2*>(o + row * p.o_row + get<1>(taccOcO(i))) =
          make_float2(acc_o(i), acc_o(i + 1));
    }
  }
}

// FA2's forward tiles (flash_fwd_launch_template.h run_mha_fwd_hdim*): sm8x
// (8.6, 8.9) takes its square 64 x 64 causal tile at 96 and 128; elsewhere 128 x 64.
// At 256 the 128-row tile needs 128 KiB of shared memory, more than these
// devices' 99 KiB: 64 x 64 (its own fallback).
using K64 = Flash_fwd_kernel_traits<64, 128, 128, 4, false, false, cutlass::half_t>;
using K96 = Flash_fwd_kernel_traits<96, 128, 64, 4, false, false, cutlass::half_t>;
using K96s = Flash_fwd_kernel_traits<96, 64, 64, 4, false, false, cutlass::half_t>;
using K128 = Flash_fwd_kernel_traits<128, 128, 64, 4, false, false, cutlass::half_t>;
using K128s = Flash_fwd_kernel_traits<128, 64, 64, 4, false, false, cutlass::half_t>;
using K256 = Flash_fwd_kernel_traits<256, 64, 64, 4, false, false, cutlass::half_t>;

bool Sm8x(int cc) { return cc > 80 && cc < 90; }

template <typename KT>
llmp::kernels::ggml::fa2::Tile TileOf() {
  return {.block_m = KT::kBlockM,
          .block_n = KT::kBlockN,
          .threads = KT::kNThreads,
          .shared_bytes = static_cast<std::size_t>(KT::kSmemSize)};
}

template <typename KT>
bool Raise() {
  if (cudaFuncSetAttribute(Forward<KT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           KT::kSmemSize) == cudaSuccess)
    return true;
  (void)cudaGetLastError();
  return false;
}

template <typename KT>
void Queue(const Args& args, cudaStream_t stream) {
  const int m_blocks = (args.rows + KT::kBlockM - 1) / KT::kBlockM;
  if (args.classes != nullptr) {
    ClassifyTiles<KT::kBlockM, KT::kBlockN>
        <<<dim3(static_cast<unsigned>(args.cells / KT::kBlockN), static_cast<unsigned>(m_blocks)),
           256, 0, stream>>>(static_cast<const half*>(args.mask), args.mask_row, args.rows,
                             args.cells / KT::kBlockN, args.classes);
  }
  Forward<KT><<<dim3(static_cast<unsigned>(m_blocks), static_cast<unsigned>(args.heads)),
                KT::kNThreads, KT::kSmemSize, stream>>>(args);
}

template <typename F>
bool Dispatch(int d, int cc, F&& f) {
  switch (d) {
    case 64:
      f.template operator()<K64>();
      return true;
    case 96:
      Sm8x(cc) ? f.template operator()<K96s>() : f.template operator()<K96>();
      return true;
    case 128:
      Sm8x(cc) ? f.template operator()<K128s>() : f.template operator()<K128>();
      return true;
    case 256:
      f.template operator()<K256>();
      return true;
    default:
      return false;
  }
}

}  // namespace
}  // namespace llmp_fa2

namespace llmp::kernels::ggml::fa2 {

Tile TileFor(int d, int cc) {
  Tile tile;
  if (cc < 80) return tile;
  llmp_fa2::Dispatch(d, cc, [&]<typename KT>() { tile = llmp_fa2::TileOf<KT>(); });
  return tile;
}

std::size_t TileClassBytes(const Tile& tile, int rows, int cells) {
  if (tile.block_m == 0) return 0;
  return static_cast<std::size_t>((rows + tile.block_m - 1) / tile.block_m) *
         static_cast<std::size_t>(cells / tile.block_n);
}

bool Prepare(int d, int cc) {
  bool ok = false;
  if (cc < 80) return false;
  llmp_fa2::Dispatch(d, cc, [&]<typename KT>() { ok = llmp_fa2::Raise<KT>(); });
  return ok;
}

bool Launch(const Args& args, int d, int cc, cudaStream_t stream) {
  if (cc < 80) return false;
  return llmp_fa2::Dispatch(d, cc, [&]<typename KT>() { llmp_fa2::Queue<KT>(args, stream); });
}

}  // namespace llmp::kernels::ggml::fa2
