// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// GGML's tensor-core flash attention for head dimensions 256 and 512 under
// llmpalooza's dispatch (ops_ext.h FlashAttnMma), and at 128 without head
// grouping (FlashAttnMma128), plus common F16-KV head sizes with arbitrary
// GQA and masks (FlashAttnMmaCommon). Llmpalooza does not compile
// GGML's fattn.cu, whose dispatcher names every head size's and K/V type's
// instance; this unit has, from fattn.cu at llama.cpp b29c606e2, with
// the query-tile sparse union backported from dc9879cf (PR 29298):
//
// - flash_attn_mask_to_sparse_indices, ggml_cuda_flash_attn_ext_compact_mask
//   and ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse (fattn.cu:8-128),
//   with formatting and one llmpalooza condition (a node its graph
//   marks, llmp_ops.h SetFlashAttnSparseAny, gathers below 4,096 cells
//   too): a sparse gather shared by up to eight queries at D=256/512;
// - the column choice of ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1 for
//   groups of 8 query heads (fattn.cu:131-164).
//
// PlanFlashAttnMma is a recorded copy of launch_fattn's host arithmetic with
// stream-k on (fattn-common.cuh:1085-1180), so the pool scratch the launch
// draws is known before it is queued.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <expected>
#include <string>
#include <utility>

#include "base/bytes.h"
#include "common.cuh"
#include "fattn-common.cuh"
#include "kernels/ggml/fattn_mma.h"
#include "kernels/ggml/fattn_owner_common.h"
#include "kernels/ggml/ggml_support.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/validate_ext.h"
#include "kernels/ggml/validate_util.h"

// ---- From GGML's fattn.cu (MIT) ----

// Mask-to-KV_max and combine_results launchers moved from fattn-common.cuh into
// fattn.cu in llama.cpp b13581; instantiated here because llmpalooza does not
// compile upstream fattn.cu.
template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE / 2, 1) static __global__
    void flash_attn_mask_to_KV_max(const half2* mask_ptr, int* KV_max_ptr, const int ne30,
                                   const int64_t s31, const uint3 ne33, const int64_t s33) {
  const half2* GGML_CUDA_RESTRICT mask = mask_ptr;
  int* GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

  const int ne31 = gridDim.x;
  const int tid = threadIdx.x;
  const int sequence = blockIdx.y;
  const int jt = blockIdx.x;

  mask += fastmodulo(sequence, ne33) * s33 + jt * ncols1 * s31;

  __shared__ int buf_iw[WARP_SIZE];
  if (tid < WARP_SIZE) {
    buf_iw[tid] = 1;
  }
  ggml_cuda_pdl_sync();
  __syncthreads();

  int KV_max_sj = (ne30 - 1) * FATTN_KQ_STRIDE;
  for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
    int all_inf = 1;

#pragma unroll
    for (int j = 0; j < ncols1; ++j) {
      const float2 tmp = __half22float2(mask[j * s31 + KV_max_sj / 2 + tid]);
      all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
    }

    all_inf = warp_reduce_all(all_inf);
    if (tid % WARP_SIZE == 0) {
      buf_iw[tid / WARP_SIZE] = all_inf;
    }
    __syncthreads();
    all_inf = buf_iw[tid % WARP_SIZE];
    __syncthreads();
    all_inf = warp_reduce_all(all_inf);

    if (!all_inf) {
      break;
    }
  }

  KV_max_sj += FATTN_KQ_STRIDE;

  if (threadIdx.x != 0) {
    return;
  }

  KV_max[sequence * ne31 + jt] = KV_max_sj;
}

template <int ncols1>
void launch_fattn_mask_to_KV_max(const ggml_cuda_kernel_launch_params& params, const half2* mask,
                                 int* KV_max, int iter_k, int64_t s31, uint3 ne33, int64_t s33) {
  ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1>, params, mask, KV_max, iter_k, s31,
                          ne33, s33);
}

#define LLMP_DECL_FATTN_MASK(ncols1)                                                       \
  template void launch_fattn_mask_to_KV_max<ncols1>(const ggml_cuda_kernel_launch_params&, \
                                                    const half2*, int*, int, int64_t, uint3, \
                                                    int64_t)
LLMP_DECL_FATTN_MASK(1);
LLMP_DECL_FATTN_MASK(2);
LLMP_DECL_FATTN_MASK(4);
LLMP_DECL_FATTN_MASK(8);
LLMP_DECL_FATTN_MASK(16);
LLMP_DECL_FATTN_MASK(32);
LLMP_DECL_FATTN_MASK(64);
#undef LLMP_DECL_FATTN_MASK

template <int D>
__launch_bounds__(D, 1) static __global__
    void flash_attn_combine_results(const float* VKQ_parts_ptr, const float2* VKQ_meta_ptr,
                                    float* dst_ptr, const int parallel_blocks) {
  ggml_cuda_pdl_lc();
  const float* GGML_CUDA_RESTRICT VKQ_parts = VKQ_parts_ptr;
  const float2* GGML_CUDA_RESTRICT VKQ_meta = VKQ_meta_ptr;
  float* GGML_CUDA_RESTRICT dst = dst_ptr;

  const int ne01 = gridDim.x;
  const int ne02 = gridDim.y;

  const int col = blockIdx.x;
  const int head = blockIdx.y;
  const int sequence = blockIdx.z;

  const int j_dst_unrolled = (sequence * ne01 + col) * ne02 + head;

  VKQ_parts += j_dst_unrolled * parallel_blocks * D;
  VKQ_meta += j_dst_unrolled * parallel_blocks;
  dst += j_dst_unrolled * D;

  const int tid = threadIdx.x;
  __builtin_assume(tid < D);

  extern __shared__ float2 meta[];
  ggml_cuda_pdl_sync();
  for (int i = tid; i < 2 * parallel_blocks; i += D) {
    ((float*)meta)[i] = ((const float*)VKQ_meta)[i];
  }

  __syncthreads();

  float kqmax = meta[0].x;
  for (int l = 1; l < parallel_blocks; ++l) {
    kqmax = max(kqmax, meta[l].x);
  }

  float VKQ_numerator = 0.0f;
  float VKQ_denominator = 0.0f;
  for (int l = 0; l < parallel_blocks; ++l) {
    const float KQ_max_scale = expf(meta[l].x - kqmax);

    VKQ_numerator += KQ_max_scale * VKQ_parts[l * D + tid];
    VKQ_denominator += KQ_max_scale * meta[l].y;
  }

  dst[tid] = fattn_normalize(VKQ_numerator, VKQ_denominator);
}

template <int DV>
void launch_fattn_combine_results(const ggml_cuda_kernel_launch_params& params, const float* parts,
                                  const float2* meta, float* dst, int parallel_blocks) {
  ggml_cuda_kernel_launch(flash_attn_combine_results<DV>, params, parts, meta, dst,
                          parallel_blocks);
}

#define LLMP_DECL_FATTN_COMBINE(DV)                                                           \
  template void launch_fattn_combine_results<DV>(const ggml_cuda_kernel_launch_params&,       \
                                                 const float*, const float2*, float*, int)
LLMP_DECL_FATTN_COMBINE(40);
LLMP_DECL_FATTN_COMBINE(64);
LLMP_DECL_FATTN_COMBINE(72);
LLMP_DECL_FATTN_COMBINE(80);
LLMP_DECL_FATTN_COMBINE(96);
LLMP_DECL_FATTN_COMBINE(112);
LLMP_DECL_FATTN_COMBINE(128);
LLMP_DECL_FATTN_COMBINE(192);
LLMP_DECL_FATTN_COMBINE(256);
LLMP_DECL_FATTN_COMBINE(512);
#undef LLMP_DECL_FATTN_COMBINE

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
template <int ncols1, bool oob>
__launch_bounds__(256, 1) static __global__
    void flash_attn_mask_to_sparse_indices(const half* mask_ptr, int32_t* indices_ptr,
                                           int32_t* counts_ptr, const int ne30, const int n_queries,
                                           const int n_kv_max, const int64_t s31,
                                           const int64_t s33) {
  ggml_cuda_pdl_sync();

  constexpr int values_per_lane = 8;
  const int tid = threadIdx.x;
  const int warp = tid / WARP_SIZE;
  const int lane = tid % WARP_SIZE;
  const int sequence = blockIdx.y;
  const int group = blockIdx.x;

  const int q0 = group * ncols1;
  const int q1 = min(q0 + ncols1, n_queries);

  const half* mask = mask_ptr + sequence * s33 + q0 * s31;
  int32_t* indices = indices_ptr + (int64_t(sequence) * gridDim.x + group) * n_kv_max;

  __shared__ int warp_offsets[256 / WARP_SIZE];
  __shared__ int row_count;
  __shared__ int chunk_count;

  if (tid == 0) {
    row_count = 0;
  }
  __syncthreads();

  for (int i0 = 0; i0 < ne30; i0 += blockDim.x * values_per_lane) {
    uint32_t selected_warp[values_per_lane];
    int warp_count = 0;
#pragma unroll
    for (int item = 0; item < values_per_lane; ++item) {
      const int i = i0 + (warp * values_per_lane + item) * WARP_SIZE + lane;
      bool selected = false;
      if (i < ne30) {
#pragma unroll
        for (int q = 0; q < ncols1; ++q) {
          selected |= (!oob || q < q1 - q0) && isfinite(__half2float(mask[q * s31 + i]));
        }
      }
      selected_warp[item] = __ballot_sync(0xFFFFFFFF, selected);
      warp_count += __popc(selected_warp[item]);
    }

    if (lane == 0) {
      warp_offsets[warp] = warp_count;
    }
    __syncthreads();

    if (tid == 0) {
      int offset = 0;
#pragma unroll
      for (int iw = 0; iw < 256 / WARP_SIZE; ++iw) {
        const int count = warp_offsets[iw];
        warp_offsets[iw] = offset;
        offset += count;
      }
      chunk_count = offset;
    }
    __syncthreads();

    const uint32_t lane_mask = lane == 0 ? 0 : (1u << lane) - 1;
    int warp_item_offset = 0;
#pragma unroll
    for (int item = 0; item < values_per_lane; ++item) {
      const int i = i0 + (warp * values_per_lane + item) * WARP_SIZE + lane;
      const int dst = row_count + warp_offsets[warp] + warp_item_offset +
                      __popc(selected_warp[item] & lane_mask);
      if ((selected_warp[item] & (uint32_t(1) << lane)) && dst < n_kv_max) {
        indices[dst] = i;
      }
      warp_item_offset += __popc(selected_warp[item]);
    }
    __syncthreads();

    if (tid == 0) {
      row_count += chunk_count;
    }
    __syncthreads();
  }

  const int count = min(row_count, n_kv_max);
  for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
    indices[i] = -1;
  }
  if (tid == 0) {
    // One column retains the original fixed loop bound, including its
    // trailing -1 cells. Live-count elision is only a wide-tile choice.
    counts_ptr[int64_t(sequence) * gridDim.x + group] = ncols1 == 1 ? n_kv_max : count;
  }
  __syncthreads();

  // the dependent grid reads indices, signal once the row is complete
  ggml_cuda_pdl_lc();
}

void ggml_cuda_flash_attn_ext_compact_mask(const ggml_tensor* mask, int32_t* indices,
                                           int32_t* counts, int32_t n_queries, int32_t ncols1,
                                           int32_t n_kv_max, cudaStream_t stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
  GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
  GGML_ABORT("sparse flash attention is only supported on NVIDIA CUDA");
#else
  const auto s31 = static_cast<int64_t>(mask->nb[1] / sizeof(half));
  const auto s33 = static_cast<int64_t>(mask->nb[3] / sizeof(half));
  const dim3 blocks_num(static_cast<unsigned>((n_queries + ncols1 - 1) / ncols1),
                        static_cast<unsigned>(mask->ne[3]), 1);
  const dim3 block_dim(256, 1, 1);
  const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, stream);
  // the last group of queries is partial only if ncols1 does not divide n_queries
  GGML_ASSERT(ncols1 == 1 || ncols1 == 8);
  const auto kernel = ncols1 == 1          ? flash_attn_mask_to_sparse_indices<1, false>
                      : n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true>
                                           : flash_attn_mask_to_sparse_indices<8, false>;
  ggml_cuda_kernel_launch(kernel, launch_params, (const half*)mask->data, indices, counts,
                          int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
  CUDA_CHECK(cudaGetLastError());
#endif  // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor* dst,
                                                       const int ncols1, const int ncols2) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
  GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
  return false;
#else
  const ggml_tensor* Q = dst->src[0];
  const ggml_tensor* K = dst->src[1];
  const ggml_tensor* mask = dst->src[3];

  float max_bias = 0.0f;
  float logit_softcap = 0.0f;
  memcpy(&max_bias, (const float*)dst->op_params + 1, sizeof(float));
  memcpy(&logit_softcap, (const float*)dst->op_params + 2, sizeof(float));

  const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

  GGML_UNUSED_VARS(ncols2);
  const bool any = ggml_get_op_params_i32(dst, llmp::kernels::ggml::kFlashAttnSparseParam) == 1;
  const bool wide =
      ggml_get_op_params_i32(dst, llmp::kernels::ggml::kFlashAttnWideSparseParam) == 1;

  return GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask != nullptr &&
         (wide || (Q->ne[0] == 512 && ncols1 == 1)) && n_kv_max > 0 && max_bias == 0.0f &&
         logit_softcap == 0.0f && mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] &&
         mask->ne[2] == 1 && K->ne[1] >= std::max<int64_t>(any ? 0 : 4096, 2LL * n_kv_max);
#endif  // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

// ---- llmpalooza ----

namespace llmp::kernels::ggml {
namespace {

std::unexpected<KernelFailure> Rejected(std::string detail) {
  return std::unexpected(
      KernelFailure{.error = KernelError::kRejected, .detail = std::move(detail)});
}

constexpr int kKqStride = 256;         // FATTN_KQ_STRIDE
constexpr std::uint64_t kBlock = 256;  // the pool's block boundary (launch.h)

std::uint64_t Round(std::uint64_t bytes) { return (bytes + kBlock - 1) / kBlock * kBlock; }

bool MmaCommonD96DecodeEligible(const ggml_tensor* node) {
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  return q->ne[0] == 96 && v->ne[0] == 96 && q->ne[1] == 1 && q->ne[3] == 1 &&
         node->src[4] == nullptr && ggml_get_op_params_f32(node, 1) == 0.0f &&
         ggml_get_op_params_f32(node, 2) == 0.0f && k->ne[1] > 0 && k->ne[2] > 0 &&
         q->ne[2] % k->ne[2] == 0;
}

int D96DecodeSplits(int nsm, int q_heads, int cells) {
  if (nsm <= 0 || q_heads <= 0 || cells <= 0) return 1;
  const int max_splits = std::max(1, cells / 128);
  const int target = std::max(1, (nsm * 4 + q_heads - 1) / q_heads);
  return std::clamp(std::min(target, max_splits), 1, 32);
}

// Single-query F16-KV Split-K FlashDecoding kernel for D=96 (no MMA 8-column
// padding). 4 warps/block cooperate on [split_begin, split_end) with 24 active
// lanes x uint2 (192 B/row, 100% coalesced) and an in-block shared-memory
// warp reduction.
__launch_bounds__(128, 4) __global__
    void flash_attn_d96_decode_f16(const char* __restrict__ q_ptr, const char* __restrict__ k_ptr,
                                   const char* __restrict__ v_ptr,
                                   const char* __restrict__ mask_ptr, float* __restrict__ dst_ptr,
                                   float* __restrict__ partial_o, float2* __restrict__ partial_ml,
                                   float scale, int gqa, int splits, int cells, std::int32_t q_nb2,
                                   std::int32_t k_nb1, std::int32_t k_nb2, std::int32_t v_nb1,
                                   std::int32_t v_nb2, std::int32_t dst_nb1) {
  constexpr int kActiveLanes = 24;
  constexpr int kHalf2PerRow = 48;
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int split_id = static_cast<int>(blockIdx.x);
  const int q_head = static_cast<int>(blockIdx.y);
  const int kv_head = q_head / gqa;

  __shared__ int s_bounds[2];
  __shared__ float2 s_o[4][kHalf2PerRow];
  __shared__ float2 s_ml[4];

  const half* mask_row = mask_ptr != nullptr ? reinterpret_cast<const half*>(mask_ptr) : nullptr;
  if (mask_row != nullptr) {
    if (warp == 0) {
      int c_begin = cells;
      for (int g0 = 0; g0 < cells; g0 += 32) {
        const int idx = g0 + lane;
        const int live = (idx < cells) && (__half2float(__ldg(mask_row + idx)) != -INFINITY);
        if (const unsigned bm = __ballot_sync(0xFFFFFFFFU, live)) {
          c_begin = g0 + __ffs(bm) - 1;
          break;
        }
      }
      int c_end = 0;
      if (c_begin < cells) {
        const int first_g0 = (c_begin / 32) * 32;
        for (int g0 = ((cells - 1) / 32) * 32; g0 >= first_g0; g0 -= 32) {
          const int idx = g0 + lane;
          const int live = (idx < cells) && (__half2float(__ldg(mask_row + idx)) != -INFINITY);
          if (const unsigned bm = __ballot_sync(0xFFFFFFFFU, live)) {
            c_end = g0 + 32 - __clz(bm);
            break;
          }
        }
      }
      if (lane == 0) {
        s_bounds[0] = c_begin;
        s_bounds[1] = c_end;
      }
    }
    __syncthreads();
  }
  const int c_begin = mask_row != nullptr ? s_bounds[0] : 0;
  const int c_end = mask_row != nullptr ? s_bounds[1] : cells;

  const int total_vis = max(0, c_end - c_begin);
  const int split_begin = c_begin + ((total_vis * split_id) / splits);
  const int split_end = c_begin + ((total_vis * (split_id + 1)) / splits);
  const int split_len = split_end - split_begin;
  const int w_begin = split_begin + ((split_len * warp) / 4);
  const int w_end = split_begin + ((split_len * (warp + 1)) / 4);

  const float2* q_row =
      reinterpret_cast<const float2*>(q_ptr + (static_cast<std::int64_t>(q_head) * q_nb2));
  float2 q_reg[2] = {make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)};
  if (lane < kActiveLanes) {
    const float2 q0 = __ldg(q_row + (lane * 2));
    const float2 q1 = __ldg(q_row + (lane * 2) + 1);
    q_reg[0] = make_float2(q0.x * scale, q0.y * scale);
    q_reg[1] = make_float2(q1.x * scale, q1.y * scale);
  }

  float2 o_reg[2] = {make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)};
  float m = -INFINITY;
  float l = 0.0f;

  const char* k_head = k_ptr + (static_cast<std::int64_t>(kv_head) * k_nb2);
  const char* v_head = v_ptr + (static_cast<std::int64_t>(kv_head) * v_nb2);

  auto dot_uint2 = [&](uint2 kv) -> float {
    float dot = 0.0f;
    if (lane < kActiveLanes) {
      half2 h2[2];
      memcpy(h2, &kv, 8);
      const float2 f0 = __half22float2(h2[0]);
      const float2 f1 = __half22float2(h2[1]);
      dot = fmaf(q_reg[0].x, f0.x, 0.0f);
      dot = fmaf(q_reg[0].y, f0.y, dot);
      dot = fmaf(q_reg[1].x, f1.x, dot);
      dot = fmaf(q_reg[1].y, f1.y, dot);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset);
    }
    return dot;
  };

  auto acc_v = [&](uint2 vv, float p, float alpha) {
    if (lane < kActiveLanes) {
      half2 h2[2];
      memcpy(h2, &vv, 8);
      const float2 f0 = __half22float2(h2[0]);
      const float2 f1 = __half22float2(h2[1]);
      o_reg[0].x = fmaf(p, f0.x, o_reg[0].x * alpha);
      o_reg[0].y = fmaf(p, f0.y, o_reg[0].y * alpha);
      o_reg[1].x = fmaf(p, f1.x, o_reg[1].x * alpha);
      o_reg[1].y = fmaf(p, f1.y, o_reg[1].y * alpha);
    }
  };

  int c = w_begin;
  for (; c + 3 < w_end; c += 4) {
    float mv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool any = mask_row == nullptr;
    if (mask_row != nullptr) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        mv[u] = __half2float(__ldg(mask_row + c + u));
        any = any || (mv[u] != -INFINITY);
      }
      if (!any) continue;
    }

    uint2 k_buf[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (mv[u] != -INFINITY && lane < kActiveLanes) {
        const auto* k_src =
            reinterpret_cast<const uint2*>(k_head + (static_cast<std::int64_t>(c + u) * k_nb1));
        k_buf[u] = __ldg(k_src + lane);
      }
    }
    float scores[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      scores[u] = (mv[u] != -INFINITY) ? (dot_uint2(k_buf[u]) + mv[u]) : -INFINITY;
    }
    uint2 v_buf[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (mv[u] != -INFINITY && lane < kActiveLanes) {
        const auto* v_src =
            reinterpret_cast<const uint2*>(v_head + (static_cast<std::int64_t>(c + u) * v_nb1));
        v_buf[u] = __ldg(v_src + lane);
      }
    }
    float m4 = -INFINITY;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (mv[u] != -INFINITY) {
        m4 = (isnan(m4) || isnan(scores[u])) ? NAN : fmaxf(m4, scores[u]);
      }
    }
    const float m_new = (isnan(m) || isnan(m4)) ? NAN : fmaxf(m, m4);
    const float alpha = (m == -INFINITY && m_new == -INFINITY) ? 0.0f : expf(m - m_new);
    l *= alpha;
    if (lane < kActiveLanes) {
      o_reg[0].x *= alpha;
      o_reg[0].y *= alpha;
      o_reg[1].x *= alpha;
      o_reg[1].y *= alpha;
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (mv[u] != -INFINITY) {
        const float p =
            (scores[u] == -INFINITY && m_new == -INFINITY) ? 0.0f : expf(scores[u] - m_new);
        l += p;
        acc_v(v_buf[u], p, 1.0f);
      }
    }
    m = m_new;
  }

  for (; c < w_end; ++c) {
    const float mv = mask_row != nullptr ? __half2float(__ldg(mask_row + c)) : 0.0f;
    if (mv == -INFINITY) continue;
    uint2 kv{};
    if (lane < kActiveLanes) {
      const auto* k_src =
          reinterpret_cast<const uint2*>(k_head + (static_cast<std::int64_t>(c) * k_nb1));
      kv = __ldg(k_src + lane);
    }
    const float score = dot_uint2(kv) + mv;
    uint2 vv{};
    if (lane < kActiveLanes) {
      const auto* v_src =
          reinterpret_cast<const uint2*>(v_head + (static_cast<std::int64_t>(c) * v_nb1));
      vv = __ldg(v_src + lane);
    }
    const float m_new = (isnan(m) || isnan(score)) ? NAN : fmaxf(m, score);
    const float alpha = (m == -INFINITY && m_new == -INFINITY) ? 0.0f : expf(m - m_new);
    const float p = (score == -INFINITY && m_new == -INFINITY) ? 0.0f : expf(score - m_new);
    l = fmaf(l, alpha, p);
    acc_v(vv, p, alpha);
    m = m_new;
  }

  if (lane < kActiveLanes) {
    s_o[warp][lane * 2] = o_reg[0];
    s_o[warp][(lane * 2) + 1] = o_reg[1];
  }
  if (lane == 0) {
    s_ml[warp] = make_float2(m, l);
  }
  __syncthreads();

  if (warp != 0 || lane >= kActiveLanes) return;

  float m_max = -INFINITY;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    if (s_ml[w].y > 0.0f || isnan(s_ml[w].x) || isnan(s_ml[w].y)) {
      m_max =
          (isnan(m_max) || isnan(s_ml[w].x) || isnan(s_ml[w].y)) ? NAN : fmaxf(m_max, s_ml[w].x);
    }
  }
  float l_sum = 0.0f;
  float2 o0 = make_float2(0.0f, 0.0f);
  float2 o1 = make_float2(0.0f, 0.0f);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    if (s_ml[w].y > 0.0f) {
      const float wt = expf(s_ml[w].x - m_max);
      l_sum = fmaf(s_ml[w].y, wt, l_sum);
      const float2 v0 = s_o[w][lane * 2];
      const float2 v1 = s_o[w][(lane * 2) + 1];
      o0.x = fmaf(v0.x, wt, o0.x);
      o0.y = fmaf(v0.y, wt, o0.y);
      o1.x = fmaf(v1.x, wt, o1.x);
      o1.y = fmaf(v1.y, wt, o1.y);
    }
  }

  if (splits == 1) {
    const bool bad = isnan(m_max) || isnan(l_sum);
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float2* out = reinterpret_cast<float2*>(reinterpret_cast<char*>(dst_ptr) +
                                            (static_cast<std::int64_t>(q_head) * dst_nb1));
    out[lane * 2] = bad ? make_float2(NAN, NAN) : make_float2(o0.x * inv_l, o0.y * inv_l);
    out[(lane * 2) + 1] = bad ? make_float2(NAN, NAN) : make_float2(o1.x * inv_l, o1.y * inv_l);
    return;
  }

  const std::size_t slot = (static_cast<std::size_t>(q_head) * static_cast<std::size_t>(splits)) +
                           static_cast<std::size_t>(split_id);
  float2* o_dst = reinterpret_cast<float2*>(partial_o) + (slot * kHalf2PerRow);
  o_dst[lane * 2] = o0;
  o_dst[(lane * 2) + 1] = o1;
  if (lane == 0) {
    partial_ml[slot] = make_float2(m_max, l_sum);
  }
}

__launch_bounds__(64, 4) __global__
    void flash_attn_d96_reduce_f16(const float* __restrict__ partial_o,
                                   const float2* __restrict__ partial_ml,
                                   float* __restrict__ dst_ptr, int splits, std::int32_t dst_nb1) {
  constexpr int kHalf2PerRow = 48;
  const int d2 = static_cast<int>(threadIdx.x);
  if (d2 >= kHalf2PerRow) return;
  const int q_head = static_cast<int>(blockIdx.x);
  const std::size_t base_slot = static_cast<std::size_t>(q_head) * static_cast<std::size_t>(splits);
  const float2* o_base = reinterpret_cast<const float2*>(partial_o) + (base_slot * kHalf2PerRow);

  float m_max = -INFINITY;
  for (int s = 0; s < splits; ++s) {
    const float2 ml = partial_ml[base_slot + static_cast<std::size_t>(s)];
    if (ml.y > 0.0f || isnan(ml.x) || isnan(ml.y)) {
      m_max = (isnan(m_max) || isnan(ml.x) || isnan(ml.y)) ? NAN : fmaxf(m_max, ml.x);
    }
  }
  float l_sum = 0.0f;
  float2 o_sum = make_float2(0.0f, 0.0f);
  for (int s = 0; s < splits; ++s) {
    const float2 ml = partial_ml[base_slot + static_cast<std::size_t>(s)];
    if (ml.y > 0.0f) {
      const float wt = expf(ml.x - m_max);
      l_sum = fmaf(ml.y, wt, l_sum);
      const float2 ov = o_base[(static_cast<std::size_t>(s) * kHalf2PerRow) + d2];
      o_sum.x = fmaf(ov.x, wt, o_sum.x);
      o_sum.y = fmaf(ov.y, wt, o_sum.y);
    }
  }
  const bool bad = isnan(m_max) || isnan(l_sum);
  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  float2* out = reinterpret_cast<float2*>(reinterpret_cast<char*>(dst_ptr) +
                                          (static_cast<std::int64_t>(q_head) * dst_nb1));
  out[d2] = bad ? make_float2(NAN, NAN) : make_float2(o_sum.x * inv_l, o_sum.y * inv_l);
}

void QueueD96Decode(ggml_backend_cuda_context& ctx, ggml_tensor* node) {
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  const int q_heads = static_cast<int>(q->ne[2]);
  const int kv_heads = static_cast<int>(k->ne[2]);
  const int gqa = q_heads / kv_heads;
  const int cells = static_cast<int>(k->ne[1]);
  const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
  const int splits = D96DecodeSplits(nsm, q_heads, cells);
  const float scale = ggml_get_op_params_f32(node, 0);
  auto stream = ctx.stream();

  ggml_cuda_pool_alloc<float> partial_o(ctx.pool());
  ggml_cuda_pool_alloc<float2> partial_ml(ctx.pool());
  if (splits > 1) {
    const std::size_t slots = static_cast<std::size_t>(q_heads) * static_cast<std::size_t>(splits);
    partial_o.alloc(slots * 96U);
    partial_ml.alloc(slots);
  }

  flash_attn_d96_decode_f16<<<dim3(static_cast<unsigned>(splits), static_cast<unsigned>(q_heads),
                                   1U),
                              dim3(32U, 4U, 1U), 0, stream>>>(
      static_cast<const char*>(q->data), static_cast<const char*>(k->data),
      static_cast<const char*>(v->data),
      mask != nullptr ? static_cast<const char*>(mask->data) : nullptr,
      static_cast<float*>(node->data), partial_o.ptr, partial_ml.ptr, scale, gqa, splits, cells,
      static_cast<std::int32_t>(q->nb[2]), static_cast<std::int32_t>(k->nb[1]),
      static_cast<std::int32_t>(k->nb[2]), static_cast<std::int32_t>(v->nb[1]),
      static_cast<std::int32_t>(v->nb[2]), static_cast<std::int32_t>(node->nb[1]));
  CUDA_CHECK(cudaGetLastError());

  if (splits > 1) {
    flash_attn_d96_reduce_f16<<<dim3(static_cast<unsigned>(q_heads), 1U, 1U), dim3(48U, 1U, 1U), 0,
                                stream>>>(partial_o.ptr, partial_ml.ptr,
                                          static_cast<float*>(node->data), splits,
                                          static_cast<std::int32_t>(node->nb[1]));
    CUDA_CHECK(cudaGetLastError());
  }
}

}  // namespace

static std::expected<FlashAttnMmaPlan, KernelFailure> PlanFlashAttnMmaGroup(
    const LaunchContext& launch, const ggml_tensor* node, bool wide_sparse, bool group2) {
  if (auto checked = group2 ? CheckFlashAttnMmaGqa2(node) : CheckFlashAttnMma(node); !checked) {
    return std::unexpected(checked.error());
  }
  if (!wide_sparse && SupportsSingleOwnerCommonVerify(node)) {
    if (auto op = PlanFlashAttnSingleOwnerCommonVerify(launch, node); op) {
      FlashAttnMmaPlan plan;
      plan.head = static_cast<int>(node->src[0]->ne[0]);
      plan.group = op->group;
      plan.columns = op->columns;
      plan.blocks = op->blocks;
      plan.scratch = op->scratch;
      return plan;
    }
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* mask = node->src[3];
  const auto& device = ggml_cuda_info().devices[launch.device()];
  const int cc = device.cc;
  if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !turing_mma_available(cc)) {
    return Rejected("the MMA flash-attention kernels need Turing or later");
  }
  // Query heads a tile: switch_ncols2's 2, then 4 for a query-head group of
  // 3 or 4 (K2: 8 would waste half of each tile), then 8.
  const std::int64_t ratio = q->ne[2] / k->ne[2];
  const int kGroup = group2 ? 2 : ratio > 4 ? 8 : 4;
  if (kGroup == 4 && wide_sparse) {
    return Rejected("the wide sparse gather is compiled for 8 query heads a tile");
  }
  FlashAttnMmaPlan plan;
  plan.group = kGroup;
  plan.head = static_cast<int>(q->ne[0]);
  // The optional sparse kernel shares a query tile's union. The original
  // path uses one sparse column at D512 and dense attention at D256.
  const std::int32_t n_kv_max = node->op_params[4];
  const bool any = node->op_params[kFlashAttnSparseParam] == 1;
  const bool sparse_eligible = n_kv_max > 0 && mask->ne[0] == k->ne[1] && mask->ne[1] >= q->ne[1] &&
                               k->ne[1] >= std::max<std::int64_t>(any ? 0 : 4096, 2LL * n_kv_max);
  if (kGroup == 4) {
    // Dense only: the sparse cases are compiled for 8 query heads a tile.
    plan.columns = detail::FlashAttnMmaColumnsGroup4(
        plan.head, q->ne[1], ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING);
  } else if (group2) {
    plan.columns = q->ne[1] <= 4   ? 4
                   : q->ne[1] <= 8 ? 8
                   : (q->ne[1] <= 16 || ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING)
                       ? 16
                       : 32;
  } else if (sparse_eligible && (plan.head == 512 || wide_sparse)) {
    plan.columns = wide_sparse && q->ne[1] > 4 ? 8 : 1;
    plan.sparse = true;
  } else if (q->ne[1] <= 1) {
    plan.columns = 1;
  } else if (q->ne[1] <= 2) {
    plan.columns = 2;
  } else if (q->ne[1] <= 4 || ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) {
    plan.columns = 4;
  } else {
    plan.columns = 8;
  }
  auto shape =
      kGroup == 4 ? detail::FlashAttnMmaShapeGroup4(plan.head, plan.columns, launch.device())
      : group2    ? detail::FlashAttnMmaShapeGqa2(plan.columns, launch.device(),
                                                  detail::ParamF32(node, 2) != 0.0f)
      : plan.head == 512
          ? (q->type == GGML_TYPE_F16
                 // The F16-Q copy's kernel, which its case launches.
                 ? detail::FlashAttnMmaShape512Q16(plan.columns, plan.sparse, launch.device())
                 : detail::FlashAttnMmaShape512(plan.columns, plan.sparse, launch.device()))
          : detail::FlashAttnMmaShape256(plan.columns, plan.sparse, launch.device());
  if (!shape) {
    return std::unexpected(KernelFailure{.error = KernelError::kUnknown, .detail = shape.error()});
  }
  // launch_fattn<DV, columns, group> with stream-k (fattn-common.cuh:1085-1180).
  const std::int64_t ncols = static_cast<std::int64_t>(plan.columns) * kGroup;
  const std::int64_t ntiles_x = (q->ne[1] + plan.columns - 1) / plan.columns;
  const std::int64_t ntiles_z = (ratio + kGroup - 1) / kGroup;
  const std::int64_t ntiles_dst = ntiles_x * ntiles_z * k->ne[2] * q->ne[3];
  if (ntiles_dst > INT32_MAX) {
    return Rejected("flash attention beyond the launcher's tile count");
  }
  const auto gathered =
      plan.sparse ? std::min<std::int64_t>(k->ne[1], std::int64_t{plan.columns} * n_kv_max)
                  : k->ne[1];
  if (plan.sparse) {
    // One bounded union and one live count per query tile and mask sequence.
    const auto lists = static_cast<std::uint64_t>(ntiles_x * mask->ne[3]);
    plan.scratch = (static_cast<std::uint64_t>(gathered) + 1) * lists * sizeof(std::int32_t);
    if (q->ne[1] > 2147483647 || mask->ne[3] > 65535) {
      return Rejected("the sparse gather's grid beyond its limits");
    }
  } else if (k->ne[1] % kKqStride == 0 && (q->ne[1] >= 1024 || q->ne[3] > 1)) {
    // The mask pre-pass reads `columns` mask rows per tile, the last tile's
    // included, and one mask per sequence without broadcasting
    // (fattn-common.cuh:664-718), so the mask's rows and sequences must
    // reach them.
    plan.mask_prepass = true;
    if (mask->ne[1] < ntiles_x * plan.columns || mask->ne[3] != q->ne[3] || q->ne[3] > 65535 ||
        ntiles_x > INT32_MAX) {
      return Rejected("the mask pre-pass reads whole column tiles past the mask's rows");
    }
    plan.scratch = static_cast<std::uint64_t>(ntiles_x * q->ne[3]) * sizeof(int);
  }
  const std::int64_t kv = gathered;
  if (kv > INT32_MAX - (shape->kv_batch - 1)) {
    return Rejected("flash attention beyond the pinned KV ceil-division arithmetic");
  }
  const std::int64_t ntiles_kv = (kv + shape->kv_batch - 1) / shape->kv_batch;
  // The pinned int loop advances kbc by iter_k before rounding, and forms
  // kb0_start + kbc_stop before subtracting kbc. Fund both intermediate
  // sums, not just the final total iteration count.
  if (ntiles_dst > INT32_MAX / 100 ||
      ntiles_kv > (static_cast<std::int64_t>(INT32_MAX) + 1) / (ntiles_dst + 1)) {
    return Rejected(
        "flash attention beyond the pinned 32-bit iteration/advance/efficiency arithmetic");
  }
  // The pinned launch_fattn's whole-tile preference on GB10 for its two-stage
  // nonsparse kernel and mask scan. Patch 0026 also takes whole tiles for
  // MLA's one-stage D576/512 at ncols2 4 on a causal chunk (4 rows >= cells);
  // this plan keeps the two-stage rule, so it may reserve stream-K blocks and
  // fixup scratch the launch then leaves unused (never fewer than it uses).
  const std::int64_t max_blocks = static_cast<std::int64_t>(shape->blocks_per_sm) * device.nsm;
  const std::int64_t waves = (ntiles_dst + max_blocks - 1) / max_blocks;
  const auto efficiency = 100 * ntiles_dst / (max_blocks * waves);
  const bool prefer_whole_tiles = internal::IntegratedBlockScaledDevice(launch.device()) &&
                                  shape->async_kv_preload && plan.mask_prepass;
  const bool stream_k =
      !(prefer_whole_tiles && efficiency >= 75) &&
      ((GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_ADA_LOVELACE) || efficiency < 75);
  std::int64_t blocks = ntiles_dst;
  if (stream_k) {
    const std::int64_t raw = std::min(max_blocks, ntiles_kv * ntiles_dst);
    const std::int64_t rounded = raw / ntiles_dst * ntiles_dst;
    const std::int64_t loss = rounded > 0 ? 100 * (raw - rounded) / raw : 100;
    blocks = loss <= 5 ? rounded : raw;
  }
  if (blocks <= 0 || blocks > INT32_MAX) {
    return Rejected("flash attention beyond the launcher's grid");
  }
  plan.blocks = static_cast<int>(blocks);
  if (ntiles_dst % blocks != 0) {
    // The stream-k fixup's partial results (fattn-common.cuh:1134-1136).
    const std::uint64_t meta = static_cast<std::uint64_t>(blocks) *
                               static_cast<std::uint64_t>(ncols) *
                               static_cast<std::uint64_t>(2 + (plan.head / 2)) * sizeof(float2);
    plan.scratch = (plan.scratch > 0 ? Round(plan.scratch) : 0) + meta;
  }
  return plan;
}

std::expected<FlashAttnMmaPlan, KernelFailure> PlanFlashAttnMma(const LaunchContext& launch,
                                                                const ggml_tensor* node,
                                                                bool wide_sparse) {
  if (!wide_sparse && SupportsSingleD512Gqa8SplitK(node)) {
    if (auto checked = CheckFlashAttnMma(node); !checked) {
      return std::unexpected(checked.error());
    }
    auto sp = PlanFlashAttnSingleD512Gqa8SplitK(launch, node);
    if (!sp) return std::unexpected(sp.error());
    FlashAttnMmaPlan plan{};
    plan.head = 512;
    plan.group = 8;
    plan.columns = 1;
    plan.blocks = sp->parallel_blocks * static_cast<int>(node->src[1]->ne[2]);
    plan.scratch = sp->scratch;
    return plan;
  }
  if (SupportsSingleMqaSplitK(node)) {
    if (auto checked = CheckFlashAttnMma(node); !checked) {
      return std::unexpected(checked.error());
    }
    auto sp = PlanFlashAttnSingleMqaSplitK(launch, node);
    if (!sp) return std::unexpected(sp.error());
    const int rows = static_cast<int>(node->src[0]->ne[1]);
    FlashAttnMmaPlan plan{};
    plan.head = static_cast<int>(node->src[0]->ne[0]);
    plan.group = rows > 1 ? 8 : 16;
    plan.columns = rows;
    plan.blocks = sp->parallel_blocks * (rows > 1 ? 8 : 4);
    plan.scratch = sp->scratch;
    return plan;
  }
  return PlanFlashAttnMmaGroup(launch, node, wide_sparse, false);
}
std::expected<FlashAttnMmaPlan, KernelFailure> PlanFlashAttnMmaGqa2(const LaunchContext& launch,
                                                                    const ggml_tensor* node) {
  return PlanFlashAttnMmaGroup(launch, node, false, true);
}
std::expected<void, KernelFailure> FlashAttnMmaGqa2(LaunchContext& launch, ggml_tensor* node) {
  if (SupportsSingleOwnerCommonVerify(node)) {
    return FlashAttnSingleOwnerCommonVerify(launch, node);
  }
  auto plan = PlanFlashAttnMmaGqa2(launch, node);
  if (!plan) return std::unexpected(plan.error());
  const auto run = detail::FlashAttnMmaCaseGqa2(plan->columns);
  if (run == nullptr) return Rejected("no group2 MMA query tile");
  return launch.Run(base::Bytes(plan->scratch),
                    [node, run](ggml_backend_cuda_context& context) { run(context, node); });
}

std::expected<FlashAttnMmaPlan, KernelFailure> PlanFlashAttnMmaCommon(const LaunchContext& launch,
                                                                      const ggml_tensor* node) {
  if (auto checked = CheckFlashAttnMmaCommon(node); !checked) {
    return std::unexpected(checked.error());
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const auto& device = ggml_cuda_info().devices[launch.device()];
  const int cc = device.cc;
  if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !turing_mma_available(cc)) {
    return Rejected("the MMA flash-attention kernels need Turing or later");
  }
  FlashAttnMmaPlan plan;
  plan.head = static_cast<int>(q->ne[0]);
  plan.group = 1;
  if (MmaCommonD96DecodeEligible(node)) {
    plan.columns = 1;
    const int q_heads = static_cast<int>(q->ne[2]);
    const int cells = static_cast<int>(k->ne[1]);
    const int splits = D96DecodeSplits(device.nsm, q_heads, cells);
    plan.blocks = splits * q_heads;
    if (splits > 1) {
      const std::uint64_t slots =
          static_cast<std::uint64_t>(q_heads) * static_cast<std::uint64_t>(splits);
      plan.scratch = Round(slots * 96ULL * sizeof(float)) + Round(slots * sizeof(float2));
    } else {
      plan.scratch = 0;
    }
    return plan;
  }
  // switch_ncols2's GQA tile (fattn.cu:194-286): upstream groups 8 query
  // heads of one KV head when the ratio is above 4, the cells are padded to
  // 256 and every operand's strides are 16-byte multiples. Built here for
  // D64 at a ratio that is a multiple of 8 and more than 4 query rows
  // (ncols1 8; below that the vector kernel decodes), with one mask plane for
  // every head (the grouped tile reads it once) and no ALiBi slope.
  const ggml_tensor* v_tensor = node->src[2];
  const ggml_tensor* m_tensor = node->src[3];
  // D128 groups the same way at every row count (the vector kernel decodes
  // where capabilities.cc leaves it the node: one row, short cells), with one,
  // two, four or eight rows a head group (switch_ncols1<128, 128, 8>).
  // D192/V128 follows upstream fattn.cu `case 192`: group 16 when ratio % 16 == 0,
  // else group 8 when ratio % 8 == 0, avoiding 8x/16x redundant KV reads at decode.
  const bool d64 = plan.head == 64 && v_tensor->ne[0] == 64 && q->ne[1] > 4;
  const bool d128 = plan.head == 128 && v_tensor->ne[0] == 128;
  const bool d192_128 = plan.head == 192 && v_tensor->ne[0] == 128;
  // A ratio of 3 or 4 takes upstream's 4-head tiles (K2: Llama 3.2 1B's 32
  // over 8; a ratio of 3 leaves a partial head tile, whose Q loads and
  // writes the kernel bounds). Sinks never reach a ratio that is not a
  // multiple of 8 (CheckFlashAttnMmaCommon).
  const std::int64_t ratio = k->ne[2] > 0 ? q->ne[2] / k->ne[2] : 0;
  const int tile_group = (d192_128 && ratio % 16 == 0)               ? 16
                         : ratio % 8 == 0                            ? 8
                         : (!d192_128 && (ratio == 3 || ratio == 4)) ? 4
                                                                     : 0;
  bool gqa_opt = m_tensor != nullptr && k->ne[1] % 256 == 0 && (d64 || d128 || d192_128) &&
                 ratio > 0 && tile_group > 0 && m_tensor->ne[2] == 1 &&
                 ggml_get_op_params_f32(node, 1) == 0.0f;
  for (const ggml_tensor* t : {q, k, v_tensor, m_tensor}) {
    for (int i = 1; gqa_opt && i < GGML_MAX_DIMS; ++i) gqa_opt = t->nb[i] % 16 == 0;
  }
  const bool turing = ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING;
  if (gqa_opt && tile_group == 16) {
    plan.group = 16;
    plan.columns = q->ne[1] <= 1 ? 1 : (q->ne[1] <= 2 || turing) ? 2 : 4;
  } else if (gqa_opt && tile_group == 4) {
    plan.group = 4;
    plan.columns = detail::FlashAttnMmaColumnsGroup4(plan.head, q->ne[1], turing);
  } else if (gqa_opt) {
    plan.group = 8;
    plan.columns = (d128 || d192_128) ? (q->ne[1] <= 1               ? 1
                                         : q->ne[1] <= 2             ? 2
                                         : (q->ne[1] <= 4 || turing) ? 4
                                                                     : 8)
                                      : 8;
  } else if (plan.head == 192) {  // the 8 and 32 tiles only (a two-tile unit)
    plan.columns = q->ne[1] <= 8 ? 8 : 32;
  } else if (plan.head == 256) {  // the 32 and 64 tiles only (switch_ncols1's prompt widths)
    plan.columns =
        q->ne[1] <= 32 || ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING ? 32 : 64;
  } else if (q->ne[1] <= 8) {
    plan.columns = 8;
  } else if (q->ne[1] <= 16) {
    plan.columns = 16;
  } else if (q->ne[1] <= 32 || ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) {
    plan.columns = 32;
  } else {
    plan.columns = 64;
  }
  // From 1,024 rows the mask pre-pass reads whole query tiles, the tail
  // tile's included, and the framework pads a mask's rows to 32
  // (components/step.h kMaskRowAlign): where the 64-row tiles' tail would
  // read past the mask's rows, the 32-row tile (the same kernel's other
  // prompt width) runs instead of no fused kernel at all (MLA-MHA2).
  if (const auto* mask = node->src[3]; plan.columns == 64 && mask && k->ne[1] % 256 == 0 &&
                                       q->ne[1] >= 1024 &&
                                       mask->ne[1] < (q->ne[1] + 63) / 64 * 64) {
    plan.columns = 32;
  }
  const bool softcap = ggml_get_op_params_f32(node, 2) != 0.0f;
  auto shape = detail::FlashAttnMmaShapeCommon(plan.head, static_cast<int>(node->src[2]->ne[0]),
                                               plan.columns, launch.device(), plan.group, softcap);
  if (!shape) {
    return std::unexpected(KernelFailure{.error = KernelError::kUnknown, .detail = shape.error()});
  }
  // launch_fattn<V, columns, 1> with stream-k (fattn-common.cuh:1085-1180);
  // The optional mask scan reads full query tiles, including the tail.
  const std::int64_t ncols = static_cast<std::int64_t>(plan.columns) * plan.group;
  const std::int64_t ntiles_x = (q->ne[1] + plan.columns - 1) / plan.columns;
  // launch_fattn's ntiles_z: a partial head tile (a ratio of 3 in 4-head
  // tiles) still takes a whole tile per KV head.
  const std::int64_t ntiles_z = (q->ne[2] / k->ne[2] + plan.group - 1) / plan.group;
  const std::int64_t ntiles_dst = ntiles_x * ntiles_z * k->ne[2] * q->ne[3];
  if (const auto* mask = node->src[3]; mask && k->ne[1] % 256 == 0 && q->ne[1] >= 1024) {
    if (mask->ne[1] < ntiles_x * plan.columns)
      return Rejected("common-head mask scan needs complete padded query tiles");
    plan.mask_prepass = true;
    plan.scratch = static_cast<std::uint64_t>(ntiles_x) * sizeof(int);
  }
  if (ntiles_dst > INT32_MAX) {
    return Rejected("flash attention beyond the launcher's tile count");
  }
  if (k->ne[1] > INT32_MAX - (shape->kv_batch - 1)) {
    return Rejected("flash attention beyond the pinned KV ceil-division arithmetic");
  }
  const std::int64_t ntiles_kv = (k->ne[1] + shape->kv_batch - 1) / shape->kv_batch;
  // The pinned int loop advances kbc by iter_k before rounding, and forms
  // kb0_start + kbc_stop before subtracting kbc. Fund both intermediate
  // sums, not just the final total iteration count.
  if (ntiles_dst > INT32_MAX / 100 ||
      ntiles_kv > (static_cast<std::int64_t>(INT32_MAX) + 1) / (ntiles_dst + 1)) {
    return Rejected(
        "flash attention beyond the pinned 32-bit iteration/advance/efficiency arithmetic");
  }
  const std::int64_t max_blocks = static_cast<std::int64_t>(shape->blocks_per_sm) * device.nsm;
  const std::int64_t waves = (ntiles_dst + max_blocks - 1) / max_blocks;
  const auto efficiency = 100 * ntiles_dst / (max_blocks * waves);
  // Patch 0026's whole tiles (MLA's one-stage D576/512 at ncols2 4 on a
  // causal chunk) are not mirrored: this plan may reserve stream-K blocks and
  // fixup scratch the launch leaves unused (never fewer than it uses).
  const bool prefer_whole_tiles = internal::IntegratedBlockScaledDevice(launch.device()) &&
                                  shape->async_kv_preload && plan.mask_prepass;
  const bool stream_k =
      !(prefer_whole_tiles && efficiency >= 75) &&
      ((GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_ADA_LOVELACE) || efficiency < 75);
  std::int64_t blocks = ntiles_dst;
  if (stream_k) {
    const std::int64_t raw = std::min(max_blocks, ntiles_kv * ntiles_dst);
    const std::int64_t rounded = raw / ntiles_dst * ntiles_dst;
    const std::int64_t loss = rounded > 0 ? 100 * (raw - rounded) / raw : 100;
    blocks = loss <= 5 ? rounded : raw;
  }
  if (blocks <= 0 || blocks > INT32_MAX) {
    return Rejected("flash attention beyond the launcher's grid");
  }
  plan.blocks = static_cast<int>(blocks);
  if (ntiles_dst % blocks != 0) {
    plan.scratch = (plan.scratch > 0 ? Round(plan.scratch) : 0) +
                   static_cast<std::uint64_t>(blocks) * static_cast<std::uint64_t>(ncols) *
                       static_cast<std::uint64_t>(2 + (node->src[2]->ne[0] / 2)) * sizeof(float2);
  }
  return plan;
}

std::expected<FlashAttnMmaPlan, KernelFailure> PlanFlashAttnMma128(const LaunchContext& launch,
                                                                   const ggml_tensor* node) {
  if (auto checked = CheckFlashAttnMma128(node); !checked) return std::unexpected(checked.error());
  return PlanFlashAttnMmaCommon(launch, node);
}
std::expected<void, KernelFailure> FlashAttnMmaCommon(LaunchContext& launch, ggml_tensor* node) {
  auto plan = PlanFlashAttnMmaCommon(launch, node);
  if (!plan) return std::unexpected(plan.error());
  if (MmaCommonD96DecodeEligible(node)) {
    return launch.Run(base::Bytes(plan->scratch), [node](ggml_backend_cuda_context& context) {
      QueueD96Decode(context, node);
    });
  }
  const auto run = detail::FlashAttnMmaCaseCommon(plan->head, static_cast<int>(node->src[2]->ne[0]),
                                                  plan->columns, plan->group);
  if (run == nullptr) return Rejected("no common-head MMA query tile");
  return launch.Run(base::Bytes(plan->scratch),
                    [node, run](ggml_backend_cuda_context& context) { run(context, node); });
}

std::expected<void, KernelFailure> FlashAttnMma128(LaunchContext& launch, ggml_tensor* node) {
  auto plan = PlanFlashAttnMma128(launch, node);
  if (!plan) {
    return std::unexpected(plan.error());
  }
  const detail::MmaCase run = detail::FlashAttnMmaCase128(plan->columns);
  if (run == nullptr) {
    return Rejected("no MMA case for this column count");
  }
  return launch.Run(base::Bytes(plan->scratch),
                    [node, run](ggml_backend_cuda_context& context) { run(context, node); });
}

std::expected<void, KernelFailure> FlashAttnMma(LaunchContext& launch, ggml_tensor* node,
                                                bool wide_sparse) {
  if (!wide_sparse && SupportsSingleD512Gqa8SplitK(node)) {
    if (auto checked = CheckFlashAttnMma(node); !checked) {
      return std::unexpected(checked.error());
    }
    return FlashAttnSingleD512Gqa8SplitK(launch, node);
  }
  if (SupportsSingleMqaSplitK(node)) {
    if (auto checked = CheckFlashAttnMma(node); !checked) {
      return std::unexpected(checked.error());
    }
    return FlashAttnSingleMqaSplitK(launch, node);
  }
  if (!wide_sparse && SupportsSingleOwnerCommonVerify(node)) {
    return FlashAttnSingleOwnerCommonVerify(launch, node);
  }
  auto plan = PlanFlashAttnMma(launch, node, wide_sparse);
  if (!plan) {
    return std::unexpected(plan.error());
  }
  const bool q16 = node->src[0]->type == GGML_TYPE_F16;
  const detail::MmaCase run =
      plan->group == 4    ? detail::FlashAttnMmaCaseGroup4(plan->head, plan->columns)
      : plan->head == 512 ? (q16 ? detail::FlashAttnMmaCase512Q16(plan->columns)
                                 : detail::FlashAttnMmaCase512(plan->columns))
                          : detail::FlashAttnMmaCase256(plan->columns);
  if (run == nullptr) {
    return Rejected("no MMA case for this head size and column count");
  }
  ggml_tensor dispatch = *node;
  dispatch.op_params[kFlashAttnWideSparseParam] = wide_sparse ? 1 : 0;
  // Run consumes this descriptor synchronously while queueing/capturing;
  // device parameters contain tensor addresses, never this host pointer.
  return launch.Run(
      base::Bytes(plan->scratch),
      [&dispatch, run](ggml_backend_cuda_context& context) { run(context, &dispatch); });
}

}  // namespace llmp::kernels::ggml
