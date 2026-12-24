// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// Independent owner roots with the pinned shared group-one MMA tile algorithm.
// Stream-K geometry uses physical KV heads and actual GQA, not a model shape.
#include <algorithm>
#include <climits>
#include <cstdint>
#include <numeric>

#include "fattn-mma-f16.cuh"
#include "kernels/device/cuda_smem_cache.cuh"
#include "kernels/ggml/fattn_owner_common.h"
#include "kernels/ggml/fattn_owner_kernel.cuh"
#include "kernels/ggml/fattn_owner_range.cuh"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {
namespace {
using detail::Rejected;
using llmp_fattn_owner::flash_attn_owner_f16;

bool AllKvCellsAligned(const FlashAttnOwners& in) {
  for (std::size_t o = 0; o < in.owner_count; ++o) {
    if (in.k[o]->ne[1] <= 0 || in.k[o]->ne[1] % 256 != 0 || in.k[o]->ne[1] > in.mask->ne[0]) {
      return false;
    }
  }
  return true;
}

// Upstream's query head grouping (switch_ncols2, fattn.cu:194-286), built for head sizes
// 128 and 64 and one row an owner (decode), and head size 256 at a ratio above 4
// (OwnerCommonGroupedDecode; a partial last group): a GQA ratio that is a multiple of 8 takes 8
// query heads of a KV head a tile, which reads each K/V cell once for the eight where the
// group-one tile reads it eight times over (Muse Glimmer's 32 heads over 2 at D128, in a
// twelve-owner decode; gpt-oss's 64 over 8 at D64 with sinks, F4a). A tile's sinks are
// read from its first head, so sinks need whole groups (OwnerCommonGroupedWhole); a partial last
// group masks its missing heads.
constexpr int kOwnerGroup = 8;
bool OwnerGrouped16(const FlashAttnOwners& in) {
  return OwnerCommonGrouped16Decode(in.q->ne[0], in.v[0]->ne[0], in.q->ne[1], in.q->ne[2],
                                    in.k[0]->ne[2], in.logit_softcap);
}
bool OwnerGrouped(const FlashAttnOwners& in) {
  static_assert(kOwnerGroup == 8);  // OwnerCommonGroupedDecode's ratio
  return OwnerCommonGroupedDecode(in.q->ne[0], in.v[0]->ne[0], in.q->ne[1], in.q->ne[2],
                                  in.k[0]->ne[2], in.logit_softcap);
}
bool OwnerGrouped4(const FlashAttnOwners& in) {
  return OwnerCommonGrouped4Decode(in.q->ne[0], in.v[0]->ne[0], in.q->ne[1], in.q->ne[2],
                                   in.k[0]->ne[2], in.logit_softcap);
}
bool OwnerGrouped2(const FlashAttnOwners& in) {
  return OwnerCommonGrouped2Decode(in.q->ne[0], in.v[0]->ne[0], in.q->ne[1], in.q->ne[2],
                                   in.k[0]->ne[2], in.logit_softcap);
}

template <int DKQ, int DV, int Columns, int Group, bool Softcap, bool Bounded = false>
std::expected<void, KernelFailure> Resources(int device, OwnerCommonPlan& plan) {
  constexpr int cols = Columns * Group;
  const int cc = ggml_cuda_info().devices[device].cc;
  const int threads = ggml_cuda_fattn_mma_get_nthreads(DKQ, DV, cols, cc);
  const int batch = ggml_cuda_fattn_mma_get_nbatch_fa(DKQ, DV, cols, cc);
  const int k2 = ggml_cuda_fattn_mma_get_nbatch_K2(DKQ, DV, cols, cc);
  const int v2 = ggml_cuda_fattn_mma_get_nbatch_V2(DKQ, DV, cols, cc);
  const int combine = ggml_cuda_fattn_mma_get_nbatch_combine(DKQ, DV, cols, cc);
  const bool q_in_reg = ggml_cuda_fattn_mma_get_Q_in_reg(DKQ, DV, cols, cc);
  const int stages = ggml_cuda_fattn_mma_get_nstages(DKQ, DV, Columns, Group, cc);
  const int warp = ggml_cuda_info().devices[device].warp_size;
  if (warp != 32 || threads % warp != 0) return Rejected("owner MMA requires a 32-lane warp");
  const int warps = threads / warp;
  const bool swizzled = ggml_cuda_fattn_mma_get_swizzled(DKQ, DV, cols, cc);
  const int tile_k = swizzled ? k2 : k2 + 4;
  const int tile_v = swizzled ? v2 : v2 + 4;
  const auto size = [](int value) { return static_cast<std::size_t>(value); };
  const std::size_t kv1 = size(batch) * size(std::max(tile_k, tile_v)) * sizeof(half2);
  const std::size_t kv2 = size(batch) * size(tile_k + tile_v) * sizeof(half2);
  const std::size_t q = std::size_t(cols) * (DKQ / 2 + 4) * sizeof(half2);
  const std::size_t mask = size(Columns) * size(batch / 2 + 4) * sizeof(half2);
  // The combine buffer, sized by GGML patch 0022's helper (F32 partials, thin tiles).
  const std::size_t join = llmp_fattn_mma_combine_bytes(
      warps, std::min(cols, llmp_fattn_thin_f32(DKQ) ? 8 : get_cols_per_warp(cc)), combine, cc);
  const auto kv = stages <= 1 ? kv1 : kv2;
  plan.shared_bytes = std::max(join, q_in_reg ? std::max(q, kv + mask) : q + kv + mask);
  plan.threads = threads;
  const auto kernel =
      flash_attn_owner_f16<DKQ, DV, Columns, Group, Softcap, false, false, Bounded, true>;
  static device::PerDeviceMaxSmem smem_cache;
  auto status = smem_cache.Ensure(device, kernel, static_cast<int>(plan.shared_bytes));
  if (status == cudaSuccess)
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&plan.blocks_per_sm, kernel, threads,
                                                           plan.shared_bytes);
  if (status != cudaSuccess || plan.blocks_per_sm <= 0)
    return std::unexpected(
        KernelFailure{.error = KernelError::kUnknown, .detail = "owner MMA resource query failed"});
  return {};
}

template <int DKQ, int DV, int Columns, int Group, bool Softcap, bool Bounded = false>
void Queue(ggml_backend_cuda_context& ctx, const FlashAttnOwners& in, const OwnerCommonPlan& plan,
           LaunchContext::Scoped scoped) {
  auto stream = ctx.stream();
  ggml_cuda_pool_alloc<int> maximum(ctx.pool());
  ggml_cuda_pool_alloc<float2> metadata(ctx.pool());
  const int heads = static_cast<int>(in.q->ne[2]);
  const int kvheads = static_cast<int>(in.k[0]->ne[2]);
  const int gqa = heads / kvheads;
  const int gqa_tiles = (gqa + Group - 1) / Group;  // Group query heads per compiled tile
  const int owners = static_cast<int>(in.owner_count);
  const int query_rows = static_cast<int>(in.q->ne[1]);
  const int query_tiles = (query_rows + Columns - 1) / Columns;
  const int cells = static_cast<int>(in.mask->ne[0]);
  const int tiles = query_tiles * gqa_tiles * kvheads * owners;
  const int batch = ggml_cuda_fattn_mma_get_nbatch_fa(DKQ, DV, Columns * Group,
                                                      ggml_cuda_info().devices[ctx.device].cc);
  const int kvtiles = (cells + batch - 1) / batch;
  const auto blocks = static_cast<unsigned>(plan.blocks);
  // The visible range of each (owner, query tile) in KV batches, packed in
  // the original case's one int a tile (fattn_owner_range.cuh). When a
  // step-scoped buffer is attached, only the first step on this mask runs the
  // pre-pass; subsequent layers read the precomputed range directly.
  int* range_ptr = nullptr;
  if (scoped.bytes != 0) {
    range_ptr = reinterpret_cast<int*>(static_cast<std::uintptr_t>(scoped.address));
  } else {
    maximum.alloc(static_cast<std::size_t>(query_tiles * owners));
    range_ptr = maximum.ptr;
  }
  if (scoped.bytes == 0 || !scoped.ready) {
    const ggml_cuda_kernel_launch_params mask_launch(
        dim3(static_cast<unsigned>(query_tiles), static_cast<unsigned>(owners), 1), dim3(32, 1, 1),
        0, stream);
    ggml_cuda_kernel_launch(llmp_fattn_owner::owner_mask_range<Columns>, mask_launch,
                            static_cast<const half2*>(in.mask->data), range_ptr, cells, batch,
                            static_cast<std::int64_t>(in.mask->nb[1] / sizeof(half2)),
                            static_cast<std::int64_t>(in.mask->nb[3] / sizeof(half2)));
    CUDA_CHECK(cudaGetLastError());
  }
  if (tiles % plan.blocks != 0)
    metadata.alloc(std::size_t(blocks) * Columns * Group * (2 + DV / 2));
  llmp_fattn_owner::OwnerRootBases<Bounded> bases{};
  for (std::size_t owner = 0; owner < in.owner_count; ++owner) {
    bases.k[owner] = static_cast<const char*>(in.k[owner]->data);
    bases.v[owner] = static_cast<const char*>(in.v[owner]->data);
    if constexpr (Bounded) {
      bases.cells[owner] = static_cast<int>(in.k[owner]->ne[1]);
    }
  }
  const auto* k = in.k[0];
  const auto* v = in.v[0];
  const ggml_cuda_kernel_launch_params main_launch(
      dim3(blocks, 1, 1), dim3(32, static_cast<unsigned>(plan.threads / 32), 1), plan.shared_bytes,
      stream);
  // Match the original case's constants and dimensions exactly. ne13 is a
  // logical stream count only; no contiguous K/V sequence span is accessed.
  ggml_cuda_kernel_launch(
      flash_attn_owner_f16<DKQ, DV, Columns, Group, Softcap, false, false, Bounded, true>,
      main_launch, static_cast<const char*>(in.q->data), bases,
      static_cast<const char*>(in.mask->data),
      in.sinks != nullptr ? static_cast<const char*>(in.sinks->data) : nullptr, range_ptr,
      static_cast<float*>(in.output->data), metadata.ptr, in.scale, 0.0f, 1.0f, 1.0f,
      static_cast<std::uint32_t>(heads), static_cast<float>(in.logit_softcap), DKQ,
      init_fastdiv_values(static_cast<std::uint64_t>(query_rows)), heads, owners,
      static_cast<std::int32_t>(in.q->nb[1]), static_cast<std::int32_t>(in.q->nb[2]),
      static_cast<std::int32_t>(in.q->nb[3]), DKQ, cells, kvheads, owners,
      static_cast<std::int32_t>(k->nb[1]), static_cast<std::int32_t>(k->nb[2]),
      static_cast<std::int64_t>(k->nb[3]), static_cast<std::int32_t>(v->nb[1]),
      static_cast<std::int32_t>(v->nb[2]), static_cast<std::int64_t>(v->nb[3]),
      static_cast<std::int32_t>(in.mask->ne[1]), 1, owners,
      static_cast<std::int32_t>(in.mask->nb[1]), static_cast<std::int32_t>(in.mask->nb[2]),
      static_cast<std::int64_t>(in.mask->nb[3]));
  CUDA_CHECK(cudaGetLastError());
  if (plan.blocks % tiles == 0 && plan.blocks > tiles) {
    const ggml_cuda_kernel_launch_params fixup(dim3(static_cast<unsigned>(tiles), Columns, Group),
                                               dim3(DV, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(
        flash_attn_stream_k_fixup_uniform<DV, Columns, Group>, fixup,
        static_cast<float*>(in.output->data), metadata.ptr, query_rows, heads, kvheads, plan.blocks,
        gqa, plan.blocks / tiles,
        init_fastdiv_values(static_cast<std::uint64_t>(query_tiles * gqa_tiles * kvheads)),
        init_fastdiv_values(static_cast<std::uint64_t>(query_tiles * gqa_tiles)),
        init_fastdiv_values(static_cast<std::uint64_t>(query_tiles)));
  } else if (tiles % plan.blocks != 0) {
    const ggml_cuda_kernel_launch_params fixup(dim3(blocks, Columns, Group), dim3(DV, 1, 1), 0,
                                               stream);
    ggml_cuda_kernel_launch(
        flash_attn_stream_k_fixup_general<DV, Columns, Group>, fixup,
        static_cast<float*>(in.output->data), metadata.ptr, query_rows, heads, gqa, kvtiles * tiles,
        init_fastdiv_values(
            static_cast<std::uint64_t>(kvtiles * query_tiles * gqa_tiles * kvheads)),
        init_fastdiv_values(static_cast<std::uint64_t>(kvtiles * query_tiles * gqa_tiles)),
        init_fastdiv_values(static_cast<std::uint64_t>(kvtiles * query_tiles)),
        init_fastdiv_values(static_cast<std::uint64_t>(kvtiles)));
  }
  CUDA_CHECK(cudaGetLastError());
}

template <int D, bool Bounded, class Call>
std::expected<void, KernelFailure> DispatchColumns(const FlashAttnOwners& in, Call&& call) {
  const auto column = [&]<int Columns>() -> std::expected<void, KernelFailure> {
    if constexpr (D == 128 || D == 256 || D == 512) {
      if (in.logit_softcap != 0) return call.template operator()<D, D, Columns, 1, true, Bounded>();
    }
    return call.template operator()<D, D, Columns, 1, false, Bounded>();
  };
  if constexpr (D == 128 || D == 64 || D == 256 || D == 512) {
    if (OwnerGrouped(in)) {
      if constexpr (D == 128 || D == 256 || D == 512) {
        const int cols = OwnerCommonGrouped8Columns(in.q->ne[1]);
        if (cols == 1) return call.template operator()<D, D, 1, kOwnerGroup, false, Bounded>();
        if (cols == 2) return call.template operator()<D, D, 2, kOwnerGroup, false, Bounded>();
        if (cols == 4) return call.template operator()<D, D, 4, kOwnerGroup, false, Bounded>();
        return call.template operator()<D, D, 8, kOwnerGroup, false, Bounded>();
      }
      return call.template operator()<D, D, 1, kOwnerGroup, false, Bounded>();
    }
  }
  if constexpr (D == 256 || D == 512) {
    if (OwnerGrouped4(in)) {
      const int cols = OwnerCommonGrouped4Columns(in.q->ne[1]);
      if (cols == 2) return call.template operator()<D, D, 2, 4, false, Bounded>();
      if (cols == 4) return call.template operator()<D, D, 4, 4, false, Bounded>();
      return call.template operator()<D, D, 8, 4, false, Bounded>();
    }
    if (OwnerGrouped2(in)) {
      const int cols = OwnerCommonGrouped2Columns(in.q->ne[1]);
      if (cols == 4) return call.template operator()<D, D, 4, 2, false, Bounded>();
      return call.template operator()<D, D, 8, 2, false, Bounded>();
    }
  }
  return in.q->ne[1] <= 8 ? column.template operator()<8>() : column.template operator()<32>();
}

template <bool Bounded, class Call>
std::expected<void, KernelFailure> Dispatch(const FlashAttnOwners& in, Call&& call) {
  if (in.q->ne[0] == 192 && in.v[0]->ne[0] == 128) {
    if (OwnerGrouped16(in)) return call.template operator()<192, 128, 1, 16, false, Bounded>();
    if (OwnerGrouped(in)) return call.template operator()<192, 128, 1, 8, false, Bounded>();
    return in.q->ne[1] <= 8 ? call.template operator()<192, 128, 8, 1, false, Bounded>()
                            : call.template operator()<192, 128, 32, 1, false, Bounded>();
  }
  switch (in.q->ne[0]) {
    case 64:
      return DispatchColumns<64, Bounded>(in, call);
    case 80:
      return DispatchColumns<80, Bounded>(in, call);
    case 96:
      return DispatchColumns<96, Bounded>(in, call);
    case 112:
      return DispatchColumns<112, Bounded>(in, call);
    case 128:
      return DispatchColumns<128, Bounded>(in, call);
    case 192:
      return DispatchColumns<192, Bounded>(in, call);
    case 256:
      return DispatchColumns<256, Bounded>(in, call);
    case 512:
      return DispatchColumns<512, Bounded>(in, call);
  }
  return Rejected("owner common MMA has no compiled head");
}

template <bool Bounded>
__global__ void flash_attn_owner_runtime_f16(
    const char* q_ptr, llmp_fattn_owner::OwnerRootBases<Bounded> bases, const char* mask_ptr,
    float* dst_ptr, float scale, float softcap, std::uint32_t kd, std::uint32_t vd,
    std::uint32_t q_heads, std::uint32_t kv_heads, std::uint32_t rows, std::uint32_t owners,
    std::uint32_t cells, std::int32_t q_nb1, std::int32_t q_nb2, std::int32_t q_nb3,
    std::int32_t k_nb1, std::int32_t k_nb2, std::int32_t v_nb1, std::int32_t v_nb2,
    std::int32_t mask_nb1, std::int32_t mask_nb3, std::int32_t dst_nb1, std::int32_t dst_nb2,
    std::int32_t dst_nb3) {
  const std::uint64_t warp_id = static_cast<std::uint64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
  const std::uint64_t total_warps = static_cast<std::uint64_t>(owners) * rows * q_heads;
  if (warp_id >= total_warps) return;

  const std::uint32_t lane_id = threadIdx.x;
  const std::uint32_t owner = warp_id / (rows * q_heads);
  const std::uint64_t rem = warp_id % (rows * q_heads);
  const std::uint32_t row = rem / q_heads;
  const std::uint32_t q_head = rem % q_heads;

  const std::uint32_t gqa_ratio = q_heads / kv_heads;
  const std::uint32_t kv_head = q_head / gqa_ratio;

  const std::uint32_t owner_cells = [&]() {
    if constexpr (Bounded) {
      return static_cast<std::uint32_t>(bases.cells[owner]);
    } else {
      return cells;
    }
  }();

  const char* q_row_ptr = q_ptr + static_cast<std::int64_t>(owner) * q_nb3 +
                          static_cast<std::int64_t>(q_head) * q_nb2 +
                          static_cast<std::int64_t>(row) * q_nb1;
  const float* q_row = reinterpret_cast<const float*>(q_row_ptr);

  float q_reg[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const std::uint32_t d = lane_id + i * 32;
    q_reg[i] = (d < kd) ? q_row[d] : 0.0f;
  }

  float o_reg[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    o_reg[i] = 0.0f;
  }

  float m = -INFINITY;
  float l = 0.0f;

  const float effective_scale = (softcap > 0.0f) ? (scale / softcap) : scale;

  const char* mask_row_ptr = mask_ptr ? (mask_ptr + static_cast<std::int64_t>(owner) * mask_nb3 +
                                         static_cast<std::int64_t>(row) * mask_nb1)
                                      : nullptr;
  const half* mask_row = reinterpret_cast<const half*>(mask_row_ptr);

  const char* k_head_ptr = bases.k[owner] + static_cast<std::int64_t>(kv_head) * k_nb2;
  const char* v_head_ptr = bases.v[owner] + static_cast<std::int64_t>(kv_head) * v_nb2;

  for (std::uint32_t c = 0; c < owner_cells; ++c) {
    float m_val = 0.0f;
    if (mask_row) {
      if (lane_id == 0) {
        m_val = __half2float(mask_row[c]);
      }
      m_val = __shfl_sync(0xffffffff, m_val, 0);
      if (m_val == -INFINITY) {
        continue;
      }
    }

    const half* k_row =
        reinterpret_cast<const half*>(k_head_ptr + static_cast<std::int64_t>(c) * k_nb1);

    float lane_dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const std::uint32_t d = lane_id + i * 32;
      if (d < kd) {
        lane_dot += q_reg[i] * __half2float(k_row[d]);
      }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
      lane_dot += __shfl_down_sync(0xffffffff, lane_dot, offset);
    }
    float score = __shfl_sync(0xffffffff, lane_dot, 0);

    if (softcap > 0.0f) {
      score = softcap * tanhf(score * effective_scale);
    } else {
      score = score * effective_scale;
    }
    score += m_val;

    const float m_new = (isnan(m) || isnan(score)) ? NAN : fmaxf(m, score);
    const float alpha = (m == -INFINITY && m_new == -INFINITY) ? 0.0f : expf(m - m_new);
    const float p = (score == -INFINITY && m_new == -INFINITY) ? 0.0f : expf(score - m_new);
    m = m_new;
    l = l * alpha + p;

    const half* v_row =
        reinterpret_cast<const half*>(v_head_ptr + static_cast<std::int64_t>(c) * v_nb1);

#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const std::uint32_t d = lane_id + i * 32;
      o_reg[i] *= alpha;
      if (d < vd) {
        o_reg[i] += p * __half2float(v_row[d]);
      }
    }
  }

  const float inv_l = isnan(l) ? NAN : ((l > 0.0f) ? (1.0f / l) : 0.0f);
  char* out_row_ptr =
      reinterpret_cast<char*>(dst_ptr) + static_cast<std::int64_t>(owner) * dst_nb3 +
      static_cast<std::int64_t>(row) * dst_nb2 + static_cast<std::int64_t>(q_head) * dst_nb1;
  float* out_row = reinterpret_cast<float*>(out_row_ptr);

#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const std::uint32_t d = lane_id + i * 32;
    if (d < vd) {
      out_row[d] = o_reg[i] * inv_l;
    }
  }
}

template <bool Bounded>
void QueueRuntime(ggml_backend_cuda_context& ctx, const FlashAttnOwners& in) {
  auto stream = ctx.stream();
  const std::uint32_t kd = static_cast<std::uint32_t>(in.q->ne[0]);
  const std::uint32_t vd = static_cast<std::uint32_t>(in.v[0]->ne[0]);
  const std::uint32_t rows = static_cast<std::uint32_t>(in.q->ne[1]);
  const std::uint32_t q_heads = static_cast<std::uint32_t>(in.q->ne[2]);
  const std::uint32_t kv_heads = static_cast<std::uint32_t>(in.k[0]->ne[2]);
  const std::uint32_t owners = in.owner_count;
  const std::uint32_t cells = static_cast<std::uint32_t>(in.mask->ne[0]);

  llmp_fattn_owner::OwnerRootBases<Bounded> bases{};
  for (std::size_t owner = 0; owner < in.owner_count; ++owner) {
    bases.k[owner] = static_cast<const char*>(in.k[owner]->data);
    bases.v[owner] = static_cast<const char*>(in.v[owner]->data);
    if constexpr (Bounded) {
      bases.cells[owner] = static_cast<int>(in.k[owner]->ne[1]);
    }
  }

  const std::uint64_t total_warps = static_cast<std::uint64_t>(owners) * rows * q_heads;
  constexpr std::uint32_t warps_per_block = 4;
  const std::uint32_t blocks =
      static_cast<std::uint32_t>((total_warps + warps_per_block - 1) / warps_per_block);
  const dim3 block_dim(32, warps_per_block, 1);
  const dim3 grid_dim(blocks, 1, 1);

  const auto* mask_data = in.mask ? static_cast<const char*>(in.mask->data) : nullptr;
  const std::int32_t mask_nb1 = in.mask ? static_cast<std::int32_t>(in.mask->nb[1]) : 0;
  const std::int32_t mask_nb3 = in.mask ? static_cast<std::int32_t>(in.mask->nb[3]) : 0;

  flash_attn_owner_runtime_f16<Bounded><<<grid_dim, block_dim, 0, stream>>>(
      static_cast<const char*>(in.q->data), bases, mask_data, static_cast<float*>(in.output->data),
      in.scale, in.logit_softcap, kd, vd, q_heads, kv_heads, rows, owners, cells,
      static_cast<std::int32_t>(in.q->nb[1]), static_cast<std::int32_t>(in.q->nb[2]),
      static_cast<std::int32_t>(in.q->nb[3]), static_cast<std::int32_t>(in.k[0]->nb[1]),
      static_cast<std::int32_t>(in.k[0]->nb[2]), static_cast<std::int32_t>(in.v[0]->nb[1]),
      static_cast<std::int32_t>(in.v[0]->nb[2]), mask_nb1, mask_nb3,
      static_cast<std::int32_t>(in.output->nb[1]), static_cast<std::int32_t>(in.output->nb[2]),
      static_cast<std::int32_t>(in.output->nb[3]));
  CUDA_CHECK(cudaGetLastError());
}
// High-bandwidth split-K FlashDecoding kernel for grouped D=256 and D=512
// decode (rows=1, GQA=2 or 4, optional logit softcap, no sinks). Partitions
// ONLY the visible mask range [c_begin, c_end) across splits so sliding-window
// layers spend zero blocks on masked-out KV cells, loads K and V via coalesced
// 16-byte uint4 __ldg loads (zero smem, zero __syncthreads()), and accumulates
// all Group query heads in Group warps in F32.
inline constexpr int kGroup4SplitBatch = 32;
inline constexpr int kGroup4MaxSplits = 32;

inline int OwnerD256SplitKGroup(const FlashAttnOwners& in) {
  const std::int64_t d = in.q->ne[0];
  if ((d != 256 && d != 512) || in.v[0]->ne[0] != d || in.q->ne[1] != 1 || in.sinks != nullptr ||
      in.mask == nullptr) {
    return 0;
  }
  if (in.logit_softcap != 0.0F && (in.logit_softcap < 1.0F || in.logit_softcap > 1e6F)) {
    return 0;
  }
  const std::int64_t kv_heads = in.k[0]->ne[2];
  if (kv_heads <= 0 || in.q->ne[2] % kv_heads != 0) return 0;
  if ((in.k[0]->nb[1] & 15) != 0 || (in.k[0]->nb[2] & 15) != 0 || (in.v[0]->nb[1] & 15) != 0 ||
      (in.v[0]->nb[2] & 15) != 0 || (in.q->nb[2] & 7) != 0 || (in.q->nb[3] & 7) != 0 ||
      (in.owner_count > 1 && (in.mask->nb[3] & 7) != 0) || (in.output->nb[1] & 15) != 0 ||
      (in.output->nb[3] & 15) != 0) {
    return 0;
  }
  if ((reinterpret_cast<std::uintptr_t>(in.q->data) & 7U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(in.mask->data) & 7U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(in.output->data) & 15U) != 0) {
    return 0;
  }
  for (std::size_t o = 0; o < in.owner_count; ++o) {
    if ((reinterpret_cast<std::uintptr_t>(in.k[o]->data) & 15U) != 0 ||
        (reinterpret_cast<std::uintptr_t>(in.v[o]->data) & 15U) != 0) {
      return 0;
    }
  }
  const std::int64_t ratio = in.q->ne[2] / kv_heads;
  if (d == 512 && ratio == 8) return 8;
  if (d == 256 && ratio == 12) return 12;
  if (d == 256 && ratio == 6) return 6;
  if (ratio == 4) return 4;
  if (ratio == 2) return 2;
  return 0;
}

inline int GroupSplitKCount(int nsm, int kvheads, int owners, int cells, int head_dim, int group) {
  // For D=256 GQA=2 decode cohorts up to 4 owners (C1..C4), keep the per-owner
  // split count owner-invariant so C1, C2, C3, and C4 execute the exact same
  // Split-K reduction boundaries and match bit-for-bit.
  const int owners_eff = (head_dim == 256 && group == 2 && owners <= 4) ? 2 : owners;
  const int tiles = std::max(1, kvheads * owners_eff);
  // Target ~1 block/SM (8 warps/SM, 24 KiB 3-stage 4-token SMEM) for D=512
  // Group=8, ~2 blocks/SM (24 warps/SM, 0 SMEM) for D=256 Group=12,
  // ~10 warps/SM across the 2-owner canonical cohort (5 warps/SM at
  // C1, 10 at C2, 20 at C4) for the 1-warp-both-heads D=256 Group=2 kernel,
  // and ~4 blocks/SM otherwise; snap splits to a multiple of
  // nsm / gcd(nsm, tiles) for zero wave tail.
  const int target = (head_dim == 512 && group == 8)    ? nsm
                     : (head_dim == 256 && group == 12) ? (nsm * 2)
                     : (head_dim == 256 && group == 2)  ? (nsm * 10)
                                                        : (nsm * 4);
  const int max_splits = (head_dim == 512 && group == 8) ? 48 : kGroup4MaxSplits;
  const int by_cells = std::max(1, cells / kGroup4SplitBatch);
  const int limit = std::min(max_splits, by_cells);
  const int raw = std::max(1, target / tiles);
  const int s_unit = nsm / std::gcd(nsm, tiles);
  if (s_unit <= limit) {
    const int rounded = ((raw + s_unit - 1) / s_unit) * s_unit;
    if (rounded <= limit) return rounded;
    const int floored = (limit / s_unit) * s_unit;
    if (floored >= 1) return floored;
  }
  return std::clamp(raw, 1, limit);
}

// Cooperative 3-stage 4-token cp.async.cg SMEM Split-K FlashDecoding kernel
// for D=512, Group=8 (8 warps = 256 threads/block, 1 query head per warp).
// All 256 threads cooperatively issue two 16-byte cp.async.cg loads per thread
// (with L2::evict_first) to prefetch K[c..c+3] and V[c..c+3] (8 KiB/stage,
// 24 KiB total SMEM) overlapped with computing the previous 4-token stage.
// Three-stage buffering requires only one __syncthreads() per 4 tokens (4x
// fewer barriers than 2-stage 2-token), batches online-softmax rescales across
// 4 tokens, and skips o_reg rescaling when the running max is unchanged.
template <bool Softcap, bool Bounded>
__global__ void __launch_bounds__(256, 2) flash_attn_owner_d512_g8_splitk_f16(
    const char* q_ptr, llmp_fattn_owner::OwnerRootBases<Bounded> bases, const char* mask_ptr,
    const int* range_ptr, float* dst_ptr, float* partial_o, float2* partial_ml, float scale,
    float softcap, int kvheads, int splits, int cells, std::int32_t q_nb2, std::int32_t q_nb3,
    std::int32_t k_nb1, std::int32_t k_nb2, std::int32_t v_nb1, std::int32_t v_nb2,
    std::int32_t mask_nb3, std::int32_t dst_nb1, std::int32_t dst_nb3) {
  constexpr int kD = 512;
  constexpr int kGroup = 8;
  constexpr int kHalf2PerRow = kD / 2;
  constexpr int kStages = 3;
  constexpr int kToks = 4;

  ggml_cuda_pdl_sync();

  const int split_id = static_cast<int>(blockIdx.x);
  const int kv_head = static_cast<int>(blockIdx.y);
  const int owner = static_cast<int>(blockIdx.z);
  const int lane = static_cast<int>(threadIdx.x);
  const int h = static_cast<int>(threadIdx.y);  // 0..7
  const int tid = (h * 32) + lane;              // 0..255

  const int actual_cells = [&]() {
    if constexpr (Bounded) {
      const int bc = (owner == 0)   ? bases.cells[0]
                     : (owner == 1) ? bases.cells[1]
                     : (owner == 2) ? bases.cells[2]
                                    : bases.cells[3];
      return min(cells, bc);
    } else {
      return cells;
    }
  }();

  const half* mask_row =
      reinterpret_cast<const half*>(mask_ptr + (static_cast<std::int64_t>(owner) * mask_nb3));
  const half2* mask_h2 = reinterpret_cast<const half2*>(mask_row);

  int c_begin = 0;
  int c_end = actual_cells;
  if (range_ptr != nullptr) {
    const int packed = range_ptr[owner];
    c_begin = llmp_fattn_owner::OwnerRangeStart(packed) * kGroup4SplitBatch;
    c_end = min(llmp_fattn_owner::OwnerRangeEnd(packed) * kGroup4SplitBatch, actual_cells);
    if (c_begin > c_end) c_begin = c_end;
  } else {
    const int granules = (actual_cells + kGroup4SplitBatch - 1) / kGroup4SplitBatch;
    const auto granule_live = [&](int g0) -> unsigned {
      const int g = g0 + lane;
      int any = 0;
      if (g < granules) {
        const int c0 = g * kGroup4SplitBatch;
        const int lim = min(actual_cells - c0, kGroup4SplitBatch);
        const int h2_count = lim >> 1;
        for (int j = 0; j < h2_count && !any; ++j) {
          const float2 mv = __half22float2(mask_h2[(c0 >> 1) + j]);
          any |= !(isinf(mv.x) && isinf(mv.y));
        }
        if (!any && (lim & 1) != 0) {
          any = !isinf(__half2float(mask_row[c0 + lim - 1]));
        }
      }
      return __ballot_sync(0xFFFFFFFFU, any);
    };
    int g_start = granules;
    for (int g0 = 0; g0 < granules; g0 += 32) {
      if (const unsigned bm = granule_live(g0)) {
        g_start = g0 + __ffs(bm) - 1;
        break;
      }
    }
    int g_end = 0;
    if (g_start < granules) {
      for (int g0 = ((granules - 1) / 32) * 32; g0 >= 0; g0 -= 32) {
        if (const unsigned bm = granule_live(g0)) {
          g_end = g0 + 32 - __clz(bm);
          break;
        }
      }
    }
    c_begin = g_start * kGroup4SplitBatch;
    c_end = min(g_end * kGroup4SplitBatch, actual_cells);
  }
  const int total_vis = max(0, c_end - c_begin);
  const int vis_tiles = (total_vis + 15) / 16;
  const int my_begin = min(c_end, c_begin + (((vis_tiles * split_id) / splits) * 16));
  const int my_end = min(c_end, c_begin + (((vis_tiles * (split_id + 1)) / splits) * 16));

  constexpr float kLog2E = 1.44269504088896340736f;
  const int q_head = (kv_head * kGroup) + h;
  const float2* q_row =
      reinterpret_cast<const float2*>(q_ptr + (static_cast<std::int64_t>(owner) * q_nb3) +
                                      (static_cast<std::int64_t>(q_head) * q_nb2));
  const float effective_scale = Softcap ? (scale / softcap) : (scale * kLog2E);
  const float cap_log2e = Softcap ? (softcap * kLog2E) : 0.0f;

  float2 q_reg[8];
#pragma unroll
  for (int v = 0; v < 2; ++v) {
    const int base_h2 = (v * 128) + (lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 qv = q_row[base_h2 + i];
      q_reg[(v * 4) + i] = make_float2(qv.x * effective_scale, qv.y * effective_scale);
    }
  }

  float2 o_reg[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o_reg[i] = make_float2(0.0f, 0.0f);
  float m = -INFINITY;
  float l = 0.0f;

  const char* k_base = (owner == 0)   ? bases.k[0]
                       : (owner == 1) ? bases.k[1]
                       : (owner == 2) ? bases.k[2]
                                      : bases.k[3];
  const char* v_base = (owner == 0)   ? bases.v[0]
                       : (owner == 1) ? bases.v[1]
                       : (owner == 2) ? bases.v[2]
                                      : bases.v[3];
  const char* k_head = k_base + (static_cast<std::int64_t>(kv_head) * k_nb2);
  const char* v_head = v_base + (static_cast<std::int64_t>(kv_head) * v_nb2);

  std::uint64_t l2_evict_policy = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(l2_evict_policy));
#endif

  // 24 KiB: 3 stages x {K0..K3, V0..V3} x 64 uint4 (1024 B/row).
  __shared__ uint4 smem[kStages][kToks * 2][64];
  const int load_row = tid >> 6;  // 0..3
  const int load_vec = tid & 63;  // 0..63
  const bool load_is_v = (load_row >= 2);
  const int load_tok_off = load_row & 1;
  const char* load_base = (load_is_v ? v_head : k_head) + (load_vec * 16);
  const std::int64_t load_stride = load_is_v ? v_nb1 : k_nb1;
  const int smem_base_row = load_is_v ? (kToks + load_tok_off) : load_tok_off;

  auto prefetch_quad = [&](int stage, int c0) {
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int c_tok = c0 + (sub * 2) + load_tok_off;
      const bool valid = c_tok < my_end && (__half2float(mask_row[c_tok]) != -INFINITY);
      if (valid) {
        const char* gptr = load_base + (static_cast<std::int64_t>(c_tok) * load_stride);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const std::uint32_t sptr = static_cast<std::uint32_t>(
            __cvta_generic_to_shared(&smem[stage][smem_base_row + (sub * 2)][load_vec]));
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(sptr),
                     "l"(gptr), "l"(l2_evict_policy));
#else
        smem[stage][smem_base_row + (sub * 2)][load_vec] = *reinterpret_cast<const uint4*>(gptr);
#endif
      }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
  };

  auto dot_smem = [&](const uint4* row) -> float {
    float dot = 0.0f;
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const uint4 kv = row[(v * 32) + lane];
      half2 h2[4];
      memcpy(h2, &kv, 16);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h2[i]);
        dot = fmaf(q_reg[(v * 4) + i].x, f.x, dot);
        dot = fmaf(q_reg[(v * 4) + i].y, f.y, dot);
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset);
    }
    if constexpr (Softcap) {
      dot = cap_log2e * tanhf(dot);
    }
    return dot;
  };

  auto acc_v_smem = [&](const uint4* row, float p) {
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const uint4 vv = row[(v * 32) + lane];
      half2 h2[4];
      memcpy(h2, &vv, 16);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h2[i]);
        o_reg[(v * 4) + i].x = fmaf(p, f.x, o_reg[(v * 4) + i].x);
        o_reg[(v * 4) + i].y = fmaf(p, f.y, o_reg[(v * 4) + i].y);
      }
    }
  };

  const int n_iters = (max(0, my_end - my_begin) + kToks - 1) / kToks;
  if (n_iters > 0) {
    prefetch_quad(0, my_begin);
    for (int it = 0; it < n_iters; ++it) {
      const int cur = it % kStages;
      const int c0 = my_begin + (it * kToks);
      if (it + 1 < n_iters) {
        prefetch_quad((it + 1) % kStages, c0 + kToks);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 1;\n");
#endif
      } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;\n");
#endif
      }
      // Single barrier per 4 tokens: ensures `cur` is visible and guarantees
      // all warps finished reading `(it + 2) % 3` in iteration `it - 1`.
      __syncthreads();

      if ((c0 & 3) == 0 && c0 + 3 < my_end &&
          (*reinterpret_cast<const std::uint64_t*>(mask_row + c0)) == 0ULL) {
        float s[kToks];
        float m4 = -INFINITY;
#pragma unroll
        for (int t = 0; t < kToks; ++t) {
          s[t] = dot_smem(smem[cur][t]);
          m4 = (isnan(m4) || isnan(s[t])) ? NAN : fmaxf(m4, s[t]);
        }
        const float m_new = (isnan(m) || isnan(m4)) ? NAN : fmaxf(m, m4);
        if (m_new != m || isnan(m_new)) {
          const float alpha = (m == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(m - m_new);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            o_reg[i].x *= alpha;
            o_reg[i].y *= alpha;
          }
          l *= alpha;
          m = m_new;
        }
#pragma unroll
        for (int t = 0; t < kToks; ++t) {
          const float w = (s[t] == -INFINITY && m == -INFINITY) ? 0.0f : exp2f(s[t] - m);
          l += w;
          acc_v_smem(smem[cur][kToks + t], w);
        }
      } else {
        float mv[kToks];
        bool any = false;
#pragma unroll
        for (int t = 0; t < kToks; ++t) {
          mv[t] = (c0 + t < my_end) ? __half2float(mask_row[c0 + t]) : -INFINITY;
          any = any || (mv[t] != -INFINITY);
        }
        if (any) {
          float s[kToks];
          float m4 = -INFINITY;
#pragma unroll
          for (int t = 0; t < kToks; ++t) {
            if (mv[t] != -INFINITY) {
              s[t] = dot_smem(smem[cur][t]) + (mv[t] * kLog2E);
              m4 = (isnan(m4) || isnan(s[t])) ? NAN : fmaxf(m4, s[t]);
            } else {
              s[t] = -INFINITY;
            }
          }
          const float m_new = (isnan(m) || isnan(m4)) ? NAN : fmaxf(m, m4);
          if (m_new != m || isnan(m_new)) {
            const float alpha = (m == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(m - m_new);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              o_reg[i].x *= alpha;
              o_reg[i].y *= alpha;
            }
            l *= alpha;
            m = m_new;
          }
#pragma unroll
          for (int t = 0; t < kToks; ++t) {
            if (mv[t] != -INFINITY) {
              const float w = (s[t] == -INFINITY && m == -INFINITY) ? 0.0f : exp2f(s[t] - m);
              l += w;
              acc_v_smem(smem[cur][kToks + t], w);
            }
          }
        }
      }
    }
  }

  if (splits == 1) {
    ggml_cuda_pdl_lc();
    const bool bad = isnan(m) || isnan(l);
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float2* out = reinterpret_cast<float2*>(reinterpret_cast<char*>(dst_ptr) +
                                            (static_cast<std::int64_t>(owner) * dst_nb3) +
                                            (static_cast<std::int64_t>(q_head) * dst_nb1));
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const int base_h2 = (v * 128) + (lane * 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 ov = o_reg[(v * 4) + i];
        out[base_h2 + i] = bad ? make_float2(NAN, NAN) : make_float2(ov.x * inv_l, ov.y * inv_l);
      }
    }
    return;
  }

  ggml_cuda_pdl_lc();
  const std::size_t slot = ((static_cast<std::size_t>(owner) * static_cast<std::size_t>(kvheads) +
                             static_cast<std::size_t>(kv_head)) *
                                static_cast<std::size_t>(kGroup) +
                            static_cast<std::size_t>(h)) *
                               static_cast<std::size_t>(splits) +
                           static_cast<std::size_t>(split_id);
  if (lane == 0) partial_ml[slot] = make_float2(m, l);
  float2* o_dst = reinterpret_cast<float2*>(partial_o) + (slot * kHalf2PerRow);
#pragma unroll
  for (int v = 0; v < 2; ++v) {
    const int base_h2 = (v * 128) + (lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      o_dst[base_h2 + i] = o_reg[(v * 4) + i];
    }
  }
}

__device__ __forceinline__ uint4 LoadUint4L2Stream(const uint4* ptr, std::uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint4 out;
  asm volatile("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
               : "l"(ptr), "l"(policy));
  return out;
#else
  (void)policy;
  return *ptr;
#endif
}

template <int D, int Group, bool Softcap, bool Bounded>
__global__ void __launch_bounds__(Group * 32, (Group >= 8) ? 2 : (Group <= 4 ? 6 : 4))
    flash_attn_owner_group_splitk_f16(
        const char* q_ptr, llmp_fattn_owner::OwnerRootBases<Bounded> bases, const char* mask_ptr,
        const int* range_ptr, float* dst_ptr, float* partial_o, float2* partial_ml, float scale,
        float softcap, int kvheads, int splits, int cells, std::int32_t q_nb2, std::int32_t q_nb3,
        std::int32_t k_nb1, std::int32_t k_nb2, std::int32_t v_nb1, std::int32_t v_nb2,
        std::int32_t mask_nb3, std::int32_t dst_nb1, std::int32_t dst_nb3) {
  // Zero shared memory, zero __syncthreads(): each of the Group warps owns one
  // query head of the GQA group and issues 100%-coalesced 16-byte uint4
  // __ldg loads of K[c] and V[c] (32 lanes x 16 B = 512 B for D=256, 2x512 B
  // for D=512). All Group warps in the block hit L1 cache on the same K/V rows.
  // Processing 4 tokens per outer iteration pipelines all K loads ahead of
  // softmax and V loads to hide DRAM latency, with a single online-softmax
  // rescale per 4 tokens.
  constexpr int kVec4PerLane = D / 256;            // 1 for D=256, 2 for D=512
  constexpr int kHalf2PerLane = kVec4PerLane * 4;  // 4 for D=256, 8 for D=512
  constexpr int kHalf2PerRow = D / 2;

  ggml_cuda_pdl_sync();

  const int split_id = static_cast<int>(blockIdx.x);
  const int kv_head = static_cast<int>(blockIdx.y);
  const int owner = static_cast<int>(blockIdx.z);
  const int lane = static_cast<int>(threadIdx.x);
  const int h = static_cast<int>(threadIdx.y);  // 0..Group-1

  const int actual_cells = [&]() {
    if constexpr (Bounded) {
      const int bc = (owner == 0)   ? bases.cells[0]
                     : (owner == 1) ? bases.cells[1]
                     : (owner == 2) ? bases.cells[2]
                                    : bases.cells[3];
      return min(cells, bc);
    } else {
      return cells;
    }
  }();

  const half* mask_row =
      reinterpret_cast<const half*>(mask_ptr + (static_cast<std::int64_t>(owner) * mask_nb3));
  const half2* mask_h2 = reinterpret_cast<const half2*>(mask_row);

  // Use the step-scoped precomputed range when available; otherwise scan in
  // 32-cell granules directly per warp.
  int c_begin = 0;
  int c_end = actual_cells;
  if (range_ptr != nullptr) {
    // Plain load (not __ldg) so NVCC never hoists LDG.E.CONSTANT ahead of
    // ggml_cuda_pdl_sync() (RE-069, tools/pdl_audit.py).
    const int packed = range_ptr[owner];
    c_begin = llmp_fattn_owner::OwnerRangeStart(packed) * kGroup4SplitBatch;
    c_end = min(llmp_fattn_owner::OwnerRangeEnd(packed) * kGroup4SplitBatch, actual_cells);
    if (c_begin > c_end) c_begin = c_end;
  } else {
    const int granules = (actual_cells + kGroup4SplitBatch - 1) / kGroup4SplitBatch;
    const auto granule_live = [&](int g0) -> unsigned {
      const int g = g0 + lane;
      int any = 0;
      if (g < granules) {
        const int c0 = g * kGroup4SplitBatch;
        const int lim = min(actual_cells - c0, kGroup4SplitBatch);
        const int h2_count = lim >> 1;
        for (int j = 0; j < h2_count && !any; ++j) {
          const float2 mv = __half22float2(mask_h2[(c0 >> 1) + j]);
          any |= !(isinf(mv.x) && isinf(mv.y));
        }
        if (!any && (lim & 1) != 0) {
          any = !isinf(__half2float(mask_row[c0 + lim - 1]));
        }
      }
      return __ballot_sync(0xFFFFFFFFU, any);
    };
    int g_start = granules;
    for (int g0 = 0; g0 < granules; g0 += 32) {
      if (const unsigned bm = granule_live(g0)) {
        g_start = g0 + __ffs(bm) - 1;
        break;
      }
    }
    int g_end = 0;
    if (g_start < granules) {
      for (int g0 = ((granules - 1) / 32) * 32; g0 >= 0; g0 -= 32) {
        if (const unsigned bm = granule_live(g0)) {
          g_end = g0 + 32 - __clz(bm);
          break;
        }
      }
    }
    c_begin = g_start * kGroup4SplitBatch;
    c_end = min(g_end * kGroup4SplitBatch, actual_cells);
  }
  const int total_vis = max(0, c_end - c_begin);
  const int vis_tiles = (total_vis + 15) / 16;
  const int my_begin = min(c_end, c_begin + (((vis_tiles * split_id) / splits) * 16));
  const int my_end = min(c_end, c_begin + (((vis_tiles * (split_id + 1)) / splits) * 16));

  constexpr float kLog2E = 1.44269504088896340736f;
  const int q_head = (kv_head * Group) + h;
  const float2* q_row =
      reinterpret_cast<const float2*>(q_ptr + (static_cast<std::int64_t>(owner) * q_nb3) +
                                      (static_cast<std::int64_t>(q_head) * q_nb2));
  const float effective_scale = Softcap ? (scale / softcap) : (scale * kLog2E);
  const float cap_log2e = Softcap ? (softcap * kLog2E) : 0.0f;
  // Contiguous 8-element (4 half2) layout per lane matches uint4 K/V loads.
  float2 q_reg[kHalf2PerLane];
#pragma unroll
  for (int v = 0; v < kVec4PerLane; ++v) {
    const int base_h2 = (v * 128) + (lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 qv = q_row[base_h2 + i];
      q_reg[(v * 4) + i] = make_float2(qv.x * effective_scale, qv.y * effective_scale);
    }
  }

  float2 o_reg[kHalf2PerLane];
#pragma unroll
  for (int i = 0; i < kHalf2PerLane; ++i) o_reg[i] = make_float2(0.0f, 0.0f);
  float m = -INFINITY;
  float l = 0.0f;

  const char* k_base = (owner == 0)   ? bases.k[0]
                       : (owner == 1) ? bases.k[1]
                       : (owner == 2) ? bases.k[2]
                                      : bases.k[3];
  const char* v_base = (owner == 0)   ? bases.v[0]
                       : (owner == 1) ? bases.v[1]
                       : (owner == 2) ? bases.v[2]
                                      : bases.v[3];
  const char* k_head = k_base + (static_cast<std::int64_t>(kv_head) * k_nb2);
  const char* v_head = v_base + (static_cast<std::int64_t>(kv_head) * v_nb2);

  std::uint64_t l2_evict_policy = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(l2_evict_policy));
#endif

  auto dot_uint4 = [&](const uint4(&kv)[kVec4PerLane]) -> float {
    float dot = 0.0f;
#pragma unroll
    for (int v = 0; v < kVec4PerLane; ++v) {
      half2 h2[4];
      memcpy(h2, &kv[v], 16);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h2[i]);
        dot = fmaf(q_reg[(v * 4) + i].x, f.x, dot);
        dot = fmaf(q_reg[(v * 4) + i].y, f.y, dot);
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset);
    }
    if constexpr (Softcap) {
      dot = cap_log2e * tanhf(dot);
    }
    return dot;
  };

  auto acc_v = [&](const uint4(&vv)[kVec4PerLane], float p, float alpha) {
#pragma unroll
    for (int v = 0; v < kVec4PerLane; ++v) {
      half2 h2[4];
      memcpy(h2, &vv[v], 16);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h2[i]);
        o_reg[(v * 4) + i].x = fmaf(p, f.x, o_reg[(v * 4) + i].x * alpha);
        o_reg[(v * 4) + i].y = fmaf(p, f.y, o_reg[(v * 4) + i].y * alpha);
      }
    }
  };

  auto step_one = [&](int idx) {
    const float m_val = __half2float(mask_row[idx]);
    if (m_val == -INFINITY) return;
    uint4 k_cur[kVec4PerLane];
    uint4 v_cur[kVec4PerLane];
    const auto* k_src =
        reinterpret_cast<const uint4*>(k_head + (static_cast<std::int64_t>(idx) * k_nb1));
    const auto* v_src =
        reinterpret_cast<const uint4*>(v_head + (static_cast<std::int64_t>(idx) * v_nb1));
#pragma unroll
    for (int v = 0; v < kVec4PerLane; ++v) {
      k_cur[v] = k_src[(v * 32) + lane];
      v_cur[v] = v_src[(v * 32) + lane];
    }
    const float score = dot_uint4(k_cur) + (m_val * kLog2E);
    const float m_new = (isnan(m) || isnan(score)) ? NAN : fmaxf(m, score);
    const float alpha = (m == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(m - m_new);
    const float p = (score == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(score - m_new);
    m = m_new;
    l = fmaf(l, alpha, p);
    acc_v(v_cur, p, alpha);
  };

  int c = my_begin;
  while (c < my_end && (c & 3) != 0) {
    step_one(c);
    ++c;
  }
  for (; c + 3 < my_end; c += 4) {
    const std::uint64_t m_bits = *reinterpret_cast<const std::uint64_t*>(mask_row + c);
    if (m_bits == 0ULL) {
      // Branchless all-zero mask fast path: for D=256 (kVec4PerLane == 1),
      // overlap all 4 K and all 4 V uint4 __ldg loads together before
      // dot_uint4 so K and V DRAM latencies hide behind a single round-trip;
      // for D=512 (kVec4PerLane == 2), keep K-then-V to avoid register spills.
      uint4 k_buf[4][kVec4PerLane];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const auto* k_src =
            reinterpret_cast<const uint4*>(k_head + (static_cast<std::int64_t>(c + u) * k_nb1));
#pragma unroll
        for (int v = 0; v < kVec4PerLane; ++v)
          k_buf[u][v] = LoadUint4L2Stream(k_src + (v * 32) + lane, l2_evict_policy);
      }
      uint4 v_buf[4][kVec4PerLane];
      if constexpr (kVec4PerLane == 1) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const auto* v_src =
              reinterpret_cast<const uint4*>(v_head + (static_cast<std::int64_t>(c + u) * v_nb1));
          v_buf[u][0] = LoadUint4L2Stream(v_src + lane, l2_evict_policy);
        }
      }
      float scores[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        scores[u] = dot_uint4(k_buf[u]);
      }
      if constexpr (kVec4PerLane != 1) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const auto* v_src =
              reinterpret_cast<const uint4*>(v_head + (static_cast<std::int64_t>(c + u) * v_nb1));
#pragma unroll
          for (int v = 0; v < kVec4PerLane; ++v)
            v_buf[u][v] = LoadUint4L2Stream(v_src + (v * 32) + lane, l2_evict_policy);
        }
      }
      float m4 = -INFINITY;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        m4 = (isnan(m4) || isnan(scores[u])) ? NAN : fmaxf(m4, scores[u]);
      }
      const float m_new = (isnan(m) || isnan(m4)) ? NAN : fmaxf(m, m4);
      const float alpha = (m == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(m - m_new);
#pragma unroll
      for (int i = 0; i < kHalf2PerLane; ++i) {
        o_reg[i].x *= alpha;
        o_reg[i].y *= alpha;
      }
      l *= alpha;
      m = m_new;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float score = scores[u];
        const float p = (score == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(score - m_new);
        l += p;
        acc_v(v_buf[u], p, 1.0f);
      }
      continue;
    }

    float mv[4];
    bool any = false;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      mv[u] = __half2float(mask_row[c + u]);
      any = any || (mv[u] != -INFINITY);
    }
    if (!any) continue;

    // Issue all 4 K loads together, then all 4 V loads together to hide latency.
    uint4 k_buf[4][kVec4PerLane];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (mv[u] != -INFINITY) {
        const auto* k_src =
            reinterpret_cast<const uint4*>(k_head + (static_cast<std::int64_t>(c + u) * k_nb1));
#pragma unroll
        for (int v = 0; v < kVec4PerLane; ++v) k_buf[u][v] = k_src[(v * 32) + lane];
      }
    }
    float scores[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      scores[u] = (mv[u] != -INFINITY) ? (dot_uint4(k_buf[u]) + (mv[u] * kLog2E)) : -INFINITY;
    }
    uint4 v_buf[4][kVec4PerLane];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (mv[u] != -INFINITY) {
        const auto* v_src =
            reinterpret_cast<const uint4*>(v_head + (static_cast<std::int64_t>(c + u) * v_nb1));
#pragma unroll
        for (int v = 0; v < kVec4PerLane; ++v) v_buf[u][v] = v_src[(v * 32) + lane];
      }
    }
    // Batch the 4-token online softmax update: 1 rescale of o_reg instead of 4.
    float m4 = -INFINITY;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (mv[u] != -INFINITY) {
        m4 = (isnan(m4) || isnan(scores[u])) ? NAN : fmaxf(m4, scores[u]);
      }
    }
    const float m_new = (isnan(m) || isnan(m4)) ? NAN : fmaxf(m, m4);
    const float alpha = (m == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(m - m_new);
#pragma unroll
    for (int i = 0; i < kHalf2PerLane; ++i) {
      o_reg[i].x *= alpha;
      o_reg[i].y *= alpha;
    }
    l *= alpha;
    m = m_new;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (mv[u] == -INFINITY) continue;
      const float score = scores[u];
      const float p = (score == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(score - m_new);
      l += p;
      acc_v(v_buf[u], p, 1.0f);
    }
  }
  for (; c < my_end; ++c) {
    step_one(c);
  }

  if (splits == 1) {
    ggml_cuda_pdl_lc();
    const bool bad = isnan(m) || isnan(l);
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float2* out = reinterpret_cast<float2*>(reinterpret_cast<char*>(dst_ptr) +
                                            (static_cast<std::int64_t>(owner) * dst_nb3) +
                                            (static_cast<std::int64_t>(q_head) * dst_nb1));
#pragma unroll
    for (int v = 0; v < kVec4PerLane; ++v) {
      const int base_h2 = (v * 128) + (lane * 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 ov = o_reg[(v * 4) + i];
        out[base_h2 + i] = bad ? make_float2(NAN, NAN) : make_float2(ov.x * inv_l, ov.y * inv_l);
      }
    }
    return;
  }

  ggml_cuda_pdl_lc();
  const std::size_t slot = ((static_cast<std::size_t>(owner) * static_cast<std::size_t>(kvheads) +
                             static_cast<std::size_t>(kv_head)) *
                                static_cast<std::size_t>(Group) +
                            static_cast<std::size_t>(h)) *
                               static_cast<std::size_t>(splits) +
                           static_cast<std::size_t>(split_id);
  if (lane == 0) partial_ml[slot] = make_float2(m, l);
  float2* o_dst = reinterpret_cast<float2*>(partial_o) + (slot * kHalf2PerRow);
#pragma unroll
  for (int v = 0; v < kVec4PerLane; ++v) {
    const int base_h2 = (v * 128) + (lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      o_dst[base_h2 + i] = o_reg[(v * 4) + i];
    }
  }
}

template <int D, int Group>
__global__ void __launch_bounds__(128)
    flash_attn_owner_group_reduce_f16(const float* partial_o, const float2* partial_ml,
                                      float* dst_ptr, int kvheads, int splits, std::int32_t dst_nb1,
                                      std::int32_t dst_nb3) {
  constexpr int kFloat4PerRow = D / 4;
  ggml_cuda_pdl_sync();
  const int h = static_cast<int>(blockIdx.x);
  const int kv_head = static_cast<int>(blockIdx.y);
  const int owner = static_cast<int>(blockIdx.z);
  const int d4 = static_cast<int>(threadIdx.x);

  const std::size_t base_slot =
      ((static_cast<std::size_t>(owner) * static_cast<std::size_t>(kvheads) +
        static_cast<std::size_t>(kv_head)) *
           static_cast<std::size_t>(Group) +
       static_cast<std::size_t>(h)) *
      static_cast<std::size_t>(splits);

  float m_max = -INFINITY;
  for (int s = 0; s < splits; ++s) {
    const float2 ml = partial_ml[base_slot + static_cast<std::size_t>(s)];
    if (ml.y > 0.0f || isnan(ml.x) || isnan(ml.y)) {
      m_max = (isnan(m_max) || isnan(ml.x) || isnan(ml.y)) ? NAN : fmaxf(m_max, ml.x);
    }
  }

  float l_sum = 0.0f;
  float4 o_sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float4* o_base = reinterpret_cast<const float4*>(partial_o) + (base_slot * kFloat4PerRow);
  for (int s = 0; s < splits; ++s) {
    const float2 ml = partial_ml[base_slot + static_cast<std::size_t>(s)];
    if (ml.y > 0.0f) {
      const float w = (ml.x == -INFINITY && m_max == -INFINITY) ? 0.0f : exp2f(ml.x - m_max);
      l_sum = fmaf(ml.y, w, l_sum);
      const float4 ov = o_base[(static_cast<std::size_t>(s) * kFloat4PerRow) + d4];
      o_sum.x = fmaf(ov.x, w, o_sum.x);
      o_sum.y = fmaf(ov.y, w, o_sum.y);
      o_sum.z = fmaf(ov.z, w, o_sum.z);
      o_sum.w = fmaf(ov.w, w, o_sum.w);
    }
  }
  const bool bad = isnan(m_max) || isnan(l_sum);
  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  const int q_head = (kv_head * Group) + h;
  float4* out = reinterpret_cast<float4*>(reinterpret_cast<char*>(dst_ptr) +
                                          (static_cast<std::int64_t>(owner) * dst_nb3) +
                                          (static_cast<std::int64_t>(q_head) * dst_nb1));
  out[d4] = bad ? make_float4(NAN, NAN, NAN, NAN)
                : make_float4(o_sum.x * inv_l, o_sum.y * inv_l, o_sum.z * inv_l, o_sum.w * inv_l);
  ggml_cuda_pdl_lc();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __syncthreads();
  if (((d4 & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(partial_o) & 127U) == 0U)) {
    for (int s = 0; s < splits; ++s) {
      const void* line = o_base + (static_cast<std::size_t>(s) * kFloat4PerRow) + d4;
      asm volatile("discard.global.L2 [%0], 128;" : : "l"(line) : "memory");
    }
  }
  if (d4 == 0 && ((reinterpret_cast<std::uintptr_t>(partial_ml) & 127U) == 0U)) {
    const auto ml_start =
        reinterpret_cast<std::uintptr_t>(partial_ml + base_slot) & ~std::uintptr_t{127};
    const auto ml_end =
        reinterpret_cast<std::uintptr_t>(partial_ml + base_slot + static_cast<std::size_t>(splits));
    if (ml_start == reinterpret_cast<std::uintptr_t>(partial_ml + base_slot)) {
      for (std::uintptr_t p = ml_start; p + 128U <= ml_end; p += 128U) {
        asm volatile("discard.global.L2 [%0], 128;"
                     :
                     : "l"(reinterpret_cast<const void*>(p))
                     : "memory");
      }
    }
  }
#endif
}

// Single-warp both-heads Split-K FlashDecoding kernel for D=256, Group=2
// (32 threads/block). Each warp loads K[c..c+3] and V[c..c+3] ONCE via
// coalesced 16-byte uint4 L2-streaming loads and scores/accumulates BOTH query
// heads of the GQA=2 group from the same registers — zero SMEM, zero
// __syncthreads(), and guaranteed 1x DRAM K/V reads (eliminating warp-drift
// duplicate fetches between the two heads).
template <bool Softcap, bool Bounded>
__global__ void __launch_bounds__(32, 12) flash_attn_owner_d256_g2_splitk_f16(
    const char* q_ptr, llmp_fattn_owner::OwnerRootBases<Bounded> bases, const char* mask_ptr,
    const int* range_ptr, float* dst_ptr, float* partial_o, float2* partial_ml, float scale,
    float softcap, int kvheads, int splits, int cells, std::int32_t q_nb2, std::int32_t q_nb3,
    std::int32_t k_nb1, std::int32_t k_nb2, std::int32_t v_nb1, std::int32_t v_nb2,
    std::int32_t mask_nb3, std::int32_t dst_nb1, std::int32_t dst_nb3) {
  constexpr int kD = 256;
  constexpr int kGroup = 2;
  constexpr int kHalf2PerRow = kD / 2;

  ggml_cuda_pdl_sync();

  const int split_id = static_cast<int>(blockIdx.x);
  const int kv_head = static_cast<int>(blockIdx.y);
  const int owner = static_cast<int>(blockIdx.z);
  const int lane = static_cast<int>(threadIdx.x);

  const int actual_cells = [&]() {
    if constexpr (Bounded) {
      const int bc = (owner == 0)   ? bases.cells[0]
                     : (owner == 1) ? bases.cells[1]
                     : (owner == 2) ? bases.cells[2]
                                    : bases.cells[3];
      return min(cells, bc);
    } else {
      return cells;
    }
  }();

  const half* mask_row =
      reinterpret_cast<const half*>(mask_ptr + (static_cast<std::int64_t>(owner) * mask_nb3));
  const half2* mask_h2 = reinterpret_cast<const half2*>(mask_row);

  int c_begin = 0;
  int c_end = actual_cells;
  if (range_ptr != nullptr) {
    const int packed = range_ptr[owner];
    c_begin = llmp_fattn_owner::OwnerRangeStart(packed) * kGroup4SplitBatch;
    c_end = min(llmp_fattn_owner::OwnerRangeEnd(packed) * kGroup4SplitBatch, actual_cells);
    if (c_begin > c_end) c_begin = c_end;
  } else {
    const int granules = (actual_cells + kGroup4SplitBatch - 1) / kGroup4SplitBatch;
    const auto granule_live = [&](int g0) -> unsigned {
      const int g = g0 + lane;
      int any = 0;
      if (g < granules) {
        const int c0 = g * kGroup4SplitBatch;
        const int lim = min(actual_cells - c0, kGroup4SplitBatch);
        const int h2_count = lim >> 1;
        for (int j = 0; j < h2_count && !any; ++j) {
          const float2 mv = __half22float2(mask_h2[(c0 >> 1) + j]);
          any |= !(isinf(mv.x) && isinf(mv.y));
        }
        if (!any && (lim & 1) != 0) {
          any = !isinf(__half2float(mask_row[c0 + lim - 1]));
        }
      }
      return __ballot_sync(0xFFFFFFFFU, any);
    };
    int g_start = granules;
    for (int g0 = 0; g0 < granules; g0 += 32) {
      if (const unsigned bm = granule_live(g0)) {
        g_start = g0 + __ffs(bm) - 1;
        break;
      }
    }
    int g_end = 0;
    if (g_start < granules) {
      for (int g0 = ((granules - 1) / 32) * 32; g0 >= 0; g0 -= 32) {
        if (const unsigned bm = granule_live(g0)) {
          g_end = g0 + 32 - __clz(bm);
          break;
        }
      }
    }
    c_begin = g_start * kGroup4SplitBatch;
    c_end = min(g_end * kGroup4SplitBatch, actual_cells);
  }
  const int total_vis = max(0, c_end - c_begin);
  const int vis_tiles = (total_vis + 15) / 16;
  const int my_begin = min(c_end, c_begin + (((vis_tiles * split_id) / splits) * 16));
  const int my_end = min(c_end, c_begin + (((vis_tiles * (split_id + 1)) / splits) * 16));

  constexpr float kLog2E = 1.44269504088896340736f;
  const int q_head0 = kv_head * kGroup;
  const float2* q_row0 =
      reinterpret_cast<const float2*>(q_ptr + (static_cast<std::int64_t>(owner) * q_nb3) +
                                      (static_cast<std::int64_t>(q_head0) * q_nb2));
  const float2* q_row1 =
      reinterpret_cast<const float2*>(q_ptr + (static_cast<std::int64_t>(owner) * q_nb3) +
                                      (static_cast<std::int64_t>(q_head0 + 1) * q_nb2));
  const float effective_scale = Softcap ? (scale / softcap) : (scale * kLog2E);
  const float cap_log2e = Softcap ? (softcap * kLog2E) : 0.0f;

  float2 q0[4];
  float2 q1[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 a = q_row0[(lane * 4) + i];
    const float2 b = q_row1[(lane * 4) + i];
    q0[i] = make_float2(a.x * effective_scale, a.y * effective_scale);
    q1[i] = make_float2(b.x * effective_scale, b.y * effective_scale);
  }

  float2 o0[4];
  float2 o1[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    o0[i] = make_float2(0.0f, 0.0f);
    o1[i] = make_float2(0.0f, 0.0f);
  }
  float m0 = -INFINITY;
  float l0 = 0.0f;
  float m1 = -INFINITY;
  float l1 = 0.0f;

  const char* k_base = (owner == 0)   ? bases.k[0]
                       : (owner == 1) ? bases.k[1]
                       : (owner == 2) ? bases.k[2]
                                      : bases.k[3];
  const char* v_base = (owner == 0)   ? bases.v[0]
                       : (owner == 1) ? bases.v[1]
                       : (owner == 2) ? bases.v[2]
                                      : bases.v[3];
  const char* k_head = k_base + (static_cast<std::int64_t>(kv_head) * k_nb2);
  const char* v_head = v_base + (static_cast<std::int64_t>(kv_head) * v_nb2);

  std::uint64_t l2_evict_policy = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(l2_evict_policy));
#endif

  auto dot_both = [&](uint4 kv, float& d0_out, float& d1_out) {
    half2 h2[4];
    memcpy(h2, &kv, 16);
    float d0 = 0.0f;
    float d1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h2[i]);
      d0 = fmaf(q0[i].x, f.x, d0);
      d0 = fmaf(q0[i].y, f.y, d0);
      d1 = fmaf(q1[i].x, f.x, d1);
      d1 = fmaf(q1[i].y, f.y, d1);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      d0 += __shfl_xor_sync(0xFFFFFFFFU, d0, offset);
      d1 += __shfl_xor_sync(0xFFFFFFFFU, d1, offset);
    }
    if constexpr (Softcap) {
      d0 = cap_log2e * tanhf(d0);
      d1 = cap_log2e * tanhf(d1);
    }
    d0_out = d0;
    d1_out = d1;
  };

  auto acc_v_both = [&](uint4 vv, float p0, float p1) {
    half2 h2[4];
    memcpy(h2, &vv, 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h2[i]);
      o0[i].x = fmaf(p0, f.x, o0[i].x);
      o0[i].y = fmaf(p0, f.y, o0[i].y);
      o1[i].x = fmaf(p1, f.x, o1[i].x);
      o1[i].y = fmaf(p1, f.y, o1[i].y);
    }
  };

  auto step_one = [&](int idx) {
    const float m_val = __half2float(mask_row[idx]);
    if (m_val == -INFINITY) return;
    const auto* k_src =
        reinterpret_cast<const uint4*>(k_head + (static_cast<std::int64_t>(idx) * k_nb1));
    const auto* v_src =
        reinterpret_cast<const uint4*>(v_head + (static_cast<std::int64_t>(idx) * v_nb1));
    const uint4 k_cur = k_src[lane];
    const uint4 v_cur = v_src[lane];
    float s0 = 0.0f;
    float s1 = 0.0f;
    dot_both(k_cur, s0, s1);
    s0 += m_val * kLog2E;
    s1 += m_val * kLog2E;

    const float m0_new = (isnan(m0) || isnan(s0)) ? NAN : fmaxf(m0, s0);
    if (m0_new != m0 || isnan(m0_new)) {
      const float a0 = (m0 == -INFINITY && m0_new == -INFINITY) ? 0.0f : exp2f(m0 - m0_new);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        o0[i].x *= a0;
        o0[i].y *= a0;
      }
      l0 *= a0;
      m0 = m0_new;
    }
    const float m1_new = (isnan(m1) || isnan(s1)) ? NAN : fmaxf(m1, s1);
    if (m1_new != m1 || isnan(m1_new)) {
      const float a1 = (m1 == -INFINITY && m1_new == -INFINITY) ? 0.0f : exp2f(m1 - m1_new);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        o1[i].x *= a1;
        o1[i].y *= a1;
      }
      l1 *= a1;
      m1 = m1_new;
    }
    const float p0 = (s0 == -INFINITY && m0 == -INFINITY) ? 0.0f : exp2f(s0 - m0);
    const float p1 = (s1 == -INFINITY && m1 == -INFINITY) ? 0.0f : exp2f(s1 - m1);
    l0 += p0;
    l1 += p1;
    acc_v_both(v_cur, p0, p1);
  };

  int c = my_begin;
  while (c < my_end && (c & 3) != 0) {
    step_one(c);
    ++c;
  }
  for (; c + 3 < my_end; c += 4) {
    const std::uint64_t m_bits = *reinterpret_cast<const std::uint64_t*>(mask_row + c);
    if (m_bits == 0ULL) {
      uint4 k_buf[4];
      uint4 v_buf[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const auto* k_src =
            reinterpret_cast<const uint4*>(k_head + (static_cast<std::int64_t>(c + u) * k_nb1));
        k_buf[u] = LoadUint4L2Stream(k_src + lane, l2_evict_policy);
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const auto* v_src =
            reinterpret_cast<const uint4*>(v_head + (static_cast<std::int64_t>(c + u) * v_nb1));
        v_buf[u] = LoadUint4L2Stream(v_src + lane, l2_evict_policy);
      }
      float s0[4];
      float s1[4];
      float m0_4 = -INFINITY;
      float m1_4 = -INFINITY;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        dot_both(k_buf[u], s0[u], s1[u]);
        m0_4 = (isnan(m0_4) || isnan(s0[u])) ? NAN : fmaxf(m0_4, s0[u]);
        m1_4 = (isnan(m1_4) || isnan(s1[u])) ? NAN : fmaxf(m1_4, s1[u]);
      }
      const float m0_new = (isnan(m0) || isnan(m0_4)) ? NAN : fmaxf(m0, m0_4);
      if (m0_new != m0 || isnan(m0_new)) {
        const float a0 = (m0 == -INFINITY && m0_new == -INFINITY) ? 0.0f : exp2f(m0 - m0_new);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          o0[i].x *= a0;
          o0[i].y *= a0;
        }
        l0 *= a0;
        m0 = m0_new;
      }
      const float m1_new = (isnan(m1) || isnan(m1_4)) ? NAN : fmaxf(m1, m1_4);
      if (m1_new != m1 || isnan(m1_new)) {
        const float a1 = (m1 == -INFINITY && m1_new == -INFINITY) ? 0.0f : exp2f(m1 - m1_new);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          o1[i].x *= a1;
          o1[i].y *= a1;
        }
        l1 *= a1;
        m1 = m1_new;
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float p0 = (s0[u] == -INFINITY && m0 == -INFINITY) ? 0.0f : exp2f(s0[u] - m0);
        const float p1 = (s1[u] == -INFINITY && m1 == -INFINITY) ? 0.0f : exp2f(s1[u] - m1);
        l0 += p0;
        l1 += p1;
        acc_v_both(v_buf[u], p0, p1);
      }
      continue;
    }

    float mv[4];
    bool any = false;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      mv[u] = __half2float(mask_row[c + u]);
      any = any || (mv[u] != -INFINITY);
    }
    if (!any) continue;

    uint4 k_buf[4];
    uint4 v_buf[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (mv[u] != -INFINITY) {
        const auto* k_src =
            reinterpret_cast<const uint4*>(k_head + (static_cast<std::int64_t>(c + u) * k_nb1));
        k_buf[u] = k_src[lane];
      }
    }
    float s0[4];
    float s1[4];
    float m0_4 = -INFINITY;
    float m1_4 = -INFINITY;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (mv[u] != -INFINITY) {
        dot_both(k_buf[u], s0[u], s1[u]);
        s0[u] += mv[u] * kLog2E;
        s1[u] += mv[u] * kLog2E;
        m0_4 = (isnan(m0_4) || isnan(s0[u])) ? NAN : fmaxf(m0_4, s0[u]);
        m1_4 = (isnan(m1_4) || isnan(s1[u])) ? NAN : fmaxf(m1_4, s1[u]);
      } else {
        s0[u] = -INFINITY;
        s1[u] = -INFINITY;
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (mv[u] != -INFINITY) {
        const auto* v_src =
            reinterpret_cast<const uint4*>(v_head + (static_cast<std::int64_t>(c + u) * v_nb1));
        v_buf[u] = v_src[lane];
      }
    }
    const float m0_new = (isnan(m0) || isnan(m0_4)) ? NAN : fmaxf(m0, m0_4);
    if (m0_new != m0 || isnan(m0_new)) {
      const float a0 = (m0 == -INFINITY && m0_new == -INFINITY) ? 0.0f : exp2f(m0 - m0_new);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        o0[i].x *= a0;
        o0[i].y *= a0;
      }
      l0 *= a0;
      m0 = m0_new;
    }
    const float m1_new = (isnan(m1) || isnan(m1_4)) ? NAN : fmaxf(m1, m1_4);
    if (m1_new != m1 || isnan(m1_new)) {
      const float a1 = (m1 == -INFINITY && m1_new == -INFINITY) ? 0.0f : exp2f(m1 - m1_new);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        o1[i].x *= a1;
        o1[i].y *= a1;
      }
      l1 *= a1;
      m1 = m1_new;
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (mv[u] == -INFINITY) continue;
      const float p0 = (s0[u] == -INFINITY && m0 == -INFINITY) ? 0.0f : exp2f(s0[u] - m0);
      const float p1 = (s1[u] == -INFINITY && m1 == -INFINITY) ? 0.0f : exp2f(s1[u] - m1);
      l0 += p0;
      l1 += p1;
      acc_v_both(v_buf[u], p0, p1);
    }
  }
  for (; c < my_end; ++c) {
    step_one(c);
  }

  if (splits == 1) {
    ggml_cuda_pdl_lc();
    const bool bad0 = isnan(m0) || isnan(l0);
    const bool bad1 = isnan(m1) || isnan(l1);
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    float2* out0 = reinterpret_cast<float2*>(reinterpret_cast<char*>(dst_ptr) +
                                             (static_cast<std::int64_t>(owner) * dst_nb3) +
                                             (static_cast<std::int64_t>(q_head0) * dst_nb1));
    float2* out1 = reinterpret_cast<float2*>(reinterpret_cast<char*>(dst_ptr) +
                                             (static_cast<std::int64_t>(owner) * dst_nb3) +
                                             (static_cast<std::int64_t>(q_head0 + 1) * dst_nb1));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out0[(lane * 4) + i] =
          bad0 ? make_float2(NAN, NAN) : make_float2(o0[i].x * inv0, o0[i].y * inv0);
      out1[(lane * 4) + i] =
          bad1 ? make_float2(NAN, NAN) : make_float2(o1[i].x * inv1, o1[i].y * inv1);
    }
    return;
  }

  ggml_cuda_pdl_lc();
  const std::size_t slot0 = ((static_cast<std::size_t>(owner) * static_cast<std::size_t>(kvheads) +
                              static_cast<std::size_t>(kv_head)) *
                                 static_cast<std::size_t>(kGroup) +
                             0U) *
                                static_cast<std::size_t>(splits) +
                            static_cast<std::size_t>(split_id);
  const std::size_t slot1 = slot0 + static_cast<std::size_t>(splits);
  if (lane == 0) {
    partial_ml[slot0] = make_float2(m0, l0);
    partial_ml[slot1] = make_float2(m1, l1);
  }
  float2* o_dst0 = reinterpret_cast<float2*>(partial_o) + (slot0 * kHalf2PerRow);
  float2* o_dst1 = reinterpret_cast<float2*>(partial_o) + (slot1 * kHalf2PerRow);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    o_dst0[(lane * 4) + i] = o0[i];
    o_dst1[(lane * 4) + i] = o1[i];
  }
}

template <int D, int Group, bool Softcap, bool Bounded>
void QueueGroupSplitK(ggml_backend_cuda_context& ctx, const FlashAttnOwners& in,
                      LaunchContext::Scoped scoped) {
  auto stream = ctx.stream();
  const int kvheads = static_cast<int>(in.k[0]->ne[2]);
  const int owners = static_cast<int>(in.owner_count);
  const int cells = static_cast<int>(in.mask->ne[0]);
  const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
  const int splits = GroupSplitKCount(nsm, kvheads, owners, cells, D, Group);

  const int* range_ptr = nullptr;
  if (scoped.bytes != 0) {
    auto* scoped_range = reinterpret_cast<int*>(static_cast<std::uintptr_t>(scoped.address));
    if (!scoped.ready) {
      const ggml_cuda_kernel_launch_params mask_launch(dim3(1U, static_cast<unsigned>(owners), 1U),
                                                       dim3(32U, 1U, 1U), 0, stream);
      ggml_cuda_kernel_launch(llmp_fattn_owner::owner_mask_range<1>, mask_launch,
                              static_cast<const half2*>(in.mask->data), scoped_range, cells,
                              kGroup4SplitBatch,
                              static_cast<std::int64_t>(in.mask->nb[1] / sizeof(half2)),
                              static_cast<std::int64_t>(in.mask->nb[3] / sizeof(half2)));
      CUDA_CHECK(cudaGetLastError());
    }
    range_ptr = scoped_range;
  }

  ggml_cuda_pool_alloc<float> partial_o(ctx.pool());
  ggml_cuda_pool_alloc<float2> partial_ml(ctx.pool());
  if (splits > 1) {
    const std::size_t slots = static_cast<std::size_t>(owners) * static_cast<std::size_t>(kvheads) *
                              static_cast<std::size_t>(Group) * static_cast<std::size_t>(splits);
    partial_o.alloc(slots * static_cast<std::size_t>(D));
    partial_ml.alloc(slots);
  }

  llmp_fattn_owner::OwnerRootBases<Bounded> bases{};
  for (std::size_t owner = 0; owner < in.owner_count; ++owner) {
    bases.k[owner] = static_cast<const char*>(in.k[owner]->data);
    bases.v[owner] = static_cast<const char*>(in.v[owner]->data);
    if constexpr (Bounded) bases.cells[owner] = static_cast<int>(in.k[owner]->ne[1]);
  }
  const auto* k = in.k[0];
  const auto* v = in.v[0];
  if constexpr (D == 512 && Group == 8) {
    const ggml_cuda_kernel_launch_params splitk_params(
        dim3(static_cast<unsigned>(splits), static_cast<unsigned>(kvheads),
             static_cast<unsigned>(owners)),
        dim3(32U, 8U, 1U), 0, stream);
    ggml_cuda_kernel_launch(
        flash_attn_owner_d512_g8_splitk_f16<Softcap, Bounded>, splitk_params,
        static_cast<const char*>(in.q->data), bases, static_cast<const char*>(in.mask->data),
        range_ptr, static_cast<float*>(in.output->data), partial_o.ptr, partial_ml.ptr, in.scale,
        in.logit_softcap, kvheads, splits, cells, static_cast<std::int32_t>(in.q->nb[2]),
        static_cast<std::int32_t>(in.q->nb[3]), static_cast<std::int32_t>(k->nb[1]),
        static_cast<std::int32_t>(k->nb[2]), static_cast<std::int32_t>(v->nb[1]),
        static_cast<std::int32_t>(v->nb[2]), static_cast<std::int32_t>(in.mask->nb[3]),
        static_cast<std::int32_t>(in.output->nb[1]), static_cast<std::int32_t>(in.output->nb[3]));
  } else if constexpr (D == 256 && Group == 2) {
    const ggml_cuda_kernel_launch_params splitk_params(
        dim3(static_cast<unsigned>(splits), static_cast<unsigned>(kvheads),
             static_cast<unsigned>(owners)),
        dim3(32U, 1U, 1U), 0, stream);
    ggml_cuda_kernel_launch(
        flash_attn_owner_d256_g2_splitk_f16<Softcap, Bounded>, splitk_params,
        static_cast<const char*>(in.q->data), bases, static_cast<const char*>(in.mask->data),
        range_ptr, static_cast<float*>(in.output->data), partial_o.ptr, partial_ml.ptr, in.scale,
        in.logit_softcap, kvheads, splits, cells, static_cast<std::int32_t>(in.q->nb[2]),
        static_cast<std::int32_t>(in.q->nb[3]), static_cast<std::int32_t>(k->nb[1]),
        static_cast<std::int32_t>(k->nb[2]), static_cast<std::int32_t>(v->nb[1]),
        static_cast<std::int32_t>(v->nb[2]), static_cast<std::int32_t>(in.mask->nb[3]),
        static_cast<std::int32_t>(in.output->nb[1]), static_cast<std::int32_t>(in.output->nb[3]));
  } else {
    const ggml_cuda_kernel_launch_params splitk_params(
        dim3(static_cast<unsigned>(splits), static_cast<unsigned>(kvheads),
             static_cast<unsigned>(owners)),
        dim3(32U, static_cast<unsigned>(Group), 1U), 0, stream);
    ggml_cuda_kernel_launch(
        flash_attn_owner_group_splitk_f16<D, Group, Softcap, Bounded>, splitk_params,
        static_cast<const char*>(in.q->data), bases, static_cast<const char*>(in.mask->data),
        range_ptr, static_cast<float*>(in.output->data), partial_o.ptr, partial_ml.ptr, in.scale,
        in.logit_softcap, kvheads, splits, cells, static_cast<std::int32_t>(in.q->nb[2]),
        static_cast<std::int32_t>(in.q->nb[3]), static_cast<std::int32_t>(k->nb[1]),
        static_cast<std::int32_t>(k->nb[2]), static_cast<std::int32_t>(v->nb[1]),
        static_cast<std::int32_t>(v->nb[2]), static_cast<std::int32_t>(in.mask->nb[3]),
        static_cast<std::int32_t>(in.output->nb[1]), static_cast<std::int32_t>(in.output->nb[3]));
  }
  CUDA_CHECK(cudaGetLastError());

  if (splits > 1) {
    const ggml_cuda_kernel_launch_params reduce_params(
        dim3(static_cast<unsigned>(Group), static_cast<unsigned>(kvheads),
             static_cast<unsigned>(owners)),
        dim3(static_cast<unsigned>(D / 4), 1U, 1U), 0, stream);
    ggml_cuda_kernel_launch(flash_attn_owner_group_reduce_f16<D, Group>, reduce_params,
                            partial_o.ptr, partial_ml.ptr, static_cast<float*>(in.output->data),
                            kvheads, splits, static_cast<std::int32_t>(in.output->nb[1]),
                            static_cast<std::int32_t>(in.output->nb[3]));
    CUDA_CHECK(cudaGetLastError());
  }
}

// High-bandwidth MQA Split-K FlashDecoding kernel for DeepSeek V4
// (kv_heads == 1, ratio == 64, D = 256 or 512, rows == 1, optional sinks,
// optional K == V single-stage SMEM reuse). Each CTA tiles 16 query heads
// across 8 warps (2 heads/warp, 4 head-tiles total) and streams KV via 3-stage
// 4-token cp.async.cg with L2::evict_first. When K == V (DeepSeek V4's aliased
// KV buffer), each KV cell is staged into SMEM once and reused for both Q*K^T
// and P*V, cutting DRAM KV reads by 4x-16x and filling all 48 GB10 SMs at C1/C4.
inline constexpr int kMqaHeadTile = 16;
inline constexpr int kMqaHeadTiles = 4;    // 64 / 16 (rows == 1)
inline constexpr int kMqaMrHeadTile = 8;   // 8 warps * 1 head/warp (rows == 2..4, D == 512)
inline constexpr int kMqaMrHeadTiles = 8;  // 64 / 8

inline bool OwnerMqaSplitKEligible(const FlashAttnOwners& in) {
  const std::int64_t d = in.q->ne[0];
  const std::int64_t rows = in.q->ne[1];
  const bool row_ok = (d == 512) ? (rows >= 1 && rows <= 4) : (rows == 1);
  if ((d != 256 && d != 512) || in.v[0]->ne[0] != d || !row_ok || in.logit_softcap != 0.0F ||
      in.mask == nullptr || in.mask->ne[1] < rows) {
    return false;
  }
  if (in.k[0]->ne[2] != 1 || in.q->ne[2] != 64) {
    return false;
  }
  if ((in.k[0]->nb[1] & 15) != 0 || (in.k[0]->nb[2] & 15) != 0 || (in.v[0]->nb[1] & 15) != 0 ||
      (in.v[0]->nb[2] & 15) != 0 || (in.q->nb[2] & 7) != 0 || (in.q->nb[3] & 7) != 0 ||
      (rows > 1 &&
       ((in.q->nb[1] & 7) != 0 || (in.mask->nb[1] & 7) != 0 || (in.output->nb[2] & 15) != 0)) ||
      (in.owner_count > 1 && (in.mask->nb[3] & 7) != 0) || (in.output->nb[1] & 15) != 0 ||
      (in.output->nb[3] & 15) != 0) {
    return false;
  }
  if ((reinterpret_cast<std::uintptr_t>(in.q->data) & 7U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(in.mask->data) & 7U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(in.output->data) & 15U) != 0) {
    return false;
  }
  if (in.sinks != nullptr && (reinterpret_cast<std::uintptr_t>(in.sinks->data) & 3U) != 0) {
    return false;
  }
  for (std::size_t o = 0; o < in.owner_count; ++o) {
    if ((reinterpret_cast<std::uintptr_t>(in.k[o]->data) & 15U) != 0 ||
        (reinterpret_cast<std::uintptr_t>(in.v[o]->data) & 15U) != 0) {
      return false;
    }
  }
  return true;
}

inline int MqaSplitKCount(int nsm, int owners, int cells, int head_dim,
                          int head_tiles = kMqaHeadTiles) {
  // Keep per-owner split count owner-invariant across C1..C4 so every owner
  // executes the exact same Split-K reduction boundaries.
  const int owners_eff = (owners <= 4) ? 1 : owners;
  const int tiles = std::max(1, head_tiles * owners_eff);
  const int target = (head_dim == 512) ? nsm : (nsm * 2);
  const int max_splits = (head_dim == 512) ? 24 : 32;
  const int by_cells = std::max(1, cells / kGroup4SplitBatch);
  const int limit = std::min(max_splits, by_cells);
  const int raw = std::max(1, target / tiles);
  const int s_unit = nsm / std::gcd(nsm, tiles);
  if (s_unit <= limit) {
    const int rounded = ((raw + s_unit - 1) / s_unit) * s_unit;
    if (rounded <= limit) return rounded;
    const int floored = (limit / s_unit) * s_unit;
    if (floored >= 1) return floored;
  }
  return std::clamp(raw, 1, limit);
}

template <int D, bool KEqV, bool Bounded>
__global__ void __launch_bounds__(256, 2)
    flash_attn_owner_mqa_splitk_f16(const char* q_ptr,
                                    llmp_fattn_owner::OwnerRootBases<Bounded> bases,
                                    const char* mask_ptr, const float* sinks_ptr,
                                    const int* range_ptr, float* dst_ptr, float* partial_o,
                                    float2* partial_ml, float scale, int splits, int cells,
                                    std::int32_t q_nb2, std::int32_t q_nb3, std::int32_t k_nb1,
                                    std::int32_t v_nb1, std::int32_t mask_nb3, std::int32_t dst_nb1,
                                    std::int32_t dst_nb3) {
  constexpr int kVec4PerLane = D / 256;            // 1 (D=256) or 2 (D=512)
  constexpr int kHalf2PerLane = kVec4PerLane * 4;  // 4 or 8
  constexpr int kHalf2PerRow = D / 2;
  constexpr int kUint4PerRow = D / 8;  // 32 (D=256) or 64 (D=512)
  constexpr int kStages = 3;
  constexpr int kToks = 4;
  constexpr int kRowsPerStage = KEqV ? kToks : (kToks * 2);
  constexpr float kLog2E = 1.44269504088896340736f;

  ggml_cuda_pdl_sync();

  const int split_id = static_cast<int>(blockIdx.x);
  const int head_tile = static_cast<int>(blockIdx.y);  // 0..3
  const int owner = static_cast<int>(blockIdx.z);
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);  // 0..7
  const int tid = (warp * 32) + lane;              // 0..255

  const int actual_cells = [&]() {
    if constexpr (Bounded) {
      const int bc = (owner == 0)   ? bases.cells[0]
                     : (owner == 1) ? bases.cells[1]
                     : (owner == 2) ? bases.cells[2]
                                    : bases.cells[3];
      return min(cells, bc);
    } else {
      return cells;
    }
  }();

  const half* mask_row =
      reinterpret_cast<const half*>(mask_ptr + (static_cast<std::int64_t>(owner) * mask_nb3));
  const half2* mask_h2 = reinterpret_cast<const half2*>(mask_row);

  int c_begin = 0;
  int c_end = actual_cells;
  if (range_ptr != nullptr) {
    const int packed = range_ptr[owner];
    c_begin = llmp_fattn_owner::OwnerRangeStart(packed) * kGroup4SplitBatch;
    c_end = min(llmp_fattn_owner::OwnerRangeEnd(packed) * kGroup4SplitBatch, actual_cells);
    if (c_begin > c_end) c_begin = c_end;
  } else {
    const int granules = (actual_cells + kGroup4SplitBatch - 1) / kGroup4SplitBatch;
    const auto granule_live = [&](int g0) -> unsigned {
      const int g = g0 + lane;
      int any = 0;
      if (g < granules) {
        const int c0 = g * kGroup4SplitBatch;
        const int lim = min(actual_cells - c0, kGroup4SplitBatch);
        const int h2_count = lim >> 1;
        for (int j = 0; j < h2_count && !any; ++j) {
          const float2 mv = __half22float2(mask_h2[(c0 >> 1) + j]);
          any |= !(isinf(mv.x) && isinf(mv.y));
        }
        if (!any && (lim & 1) != 0) {
          any = !isinf(__half2float(mask_row[c0 + lim - 1]));
        }
      }
      return __ballot_sync(0xFFFFFFFFU, any);
    };
    int g_start = granules;
    for (int g0 = 0; g0 < granules; g0 += 32) {
      if (const unsigned bm = granule_live(g0)) {
        g_start = g0 + __ffs(bm) - 1;
        break;
      }
    }
    int g_end = 0;
    if (g_start < granules) {
      for (int g0 = ((granules - 1) / 32) * 32; g0 >= 0; g0 -= 32) {
        if (const unsigned bm = granule_live(g0)) {
          g_end = g0 + 32 - __clz(bm);
          break;
        }
      }
    }
    c_begin = g_start * kGroup4SplitBatch;
    c_end = min(g_end * kGroup4SplitBatch, actual_cells);
  }
  const int total_vis = max(0, c_end - c_begin);
  const int vis_tiles = (total_vis + 15) / 16;
  const int my_begin = min(c_end, c_begin + (((vis_tiles * split_id) / splits) * 16));
  const int my_end = min(c_end, c_begin + (((vis_tiles * (split_id + 1)) / splits) * 16));

  const int q_head0 = (head_tile * kMqaHeadTile) + (warp * 2);
  const int q_head1 = q_head0 + 1;
  const float2* q_row0 =
      reinterpret_cast<const float2*>(q_ptr + (static_cast<std::int64_t>(owner) * q_nb3) +
                                      (static_cast<std::int64_t>(q_head0) * q_nb2));
  const float2* q_row1 =
      reinterpret_cast<const float2*>(q_ptr + (static_cast<std::int64_t>(owner) * q_nb3) +
                                      (static_cast<std::int64_t>(q_head1) * q_nb2));
  const float effective_scale = scale * kLog2E;

  float2 q0[kHalf2PerLane];
  float2 q1[kHalf2PerLane];
#pragma unroll
  for (int v = 0; v < kVec4PerLane; ++v) {
    const int base_h2 = (v * 128) + (lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 a = q_row0[base_h2 + i];
      const float2 b = q_row1[base_h2 + i];
      q0[(v * 4) + i] = make_float2(a.x * effective_scale, a.y * effective_scale);
      q1[(v * 4) + i] = make_float2(b.x * effective_scale, b.y * effective_scale);
    }
  }

  float2 o0[kHalf2PerLane];
  float2 o1[kHalf2PerLane];
#pragma unroll
  for (int i = 0; i < kHalf2PerLane; ++i) {
    o0[i] = make_float2(0.0f, 0.0f);
    o1[i] = make_float2(0.0f, 0.0f);
  }
  float m0 = -INFINITY;
  float l0 = 0.0f;
  float m1 = -INFINITY;
  float l1 = 0.0f;

  const char* k_head = (owner == 0)   ? bases.k[0]
                       : (owner == 1) ? bases.k[1]
                       : (owner == 2) ? bases.k[2]
                                      : bases.k[3];
  const char* v_head = (owner == 0)   ? bases.v[0]
                       : (owner == 1) ? bases.v[1]
                       : (owner == 2) ? bases.v[2]
                                      : bases.v[3];

  std::uint64_t l2_evict_policy = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(l2_evict_policy));
#endif

  __shared__ uint4 smem[kStages][kRowsPerStage][kUint4PerRow];

  auto prefetch_quad = [&](int stage, int c0) {
    if constexpr (D == 512) {
      const int load_row = tid >> 6;  // 0..3
      const int load_vec = tid & 63;  // 0..63
      if constexpr (KEqV) {
        const int c_tok = c0 + load_row;
        const bool valid = c_tok < my_end && (__half2float(mask_row[c_tok]) != -INFINITY);
        if (valid) {
          const char* gptr = k_head + (static_cast<std::int64_t>(c_tok) * k_nb1) + (load_vec * 16);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          const std::uint32_t sptr = static_cast<std::uint32_t>(
              __cvta_generic_to_shared(&smem[stage][load_row][load_vec]));
          asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(sptr),
                       "l"(gptr), "l"(l2_evict_policy));
#else
          smem[stage][load_row][load_vec] = *reinterpret_cast<const uint4*>(gptr);
#endif
        }
      } else {
        const bool load_is_v = (load_row >= 2);
        const int load_tok_off = load_row & 1;
        const char* load_base = (load_is_v ? v_head : k_head) + (load_vec * 16);
        const std::int64_t load_stride = load_is_v ? v_nb1 : k_nb1;
        const int smem_base_row = load_is_v ? (kToks + load_tok_off) : load_tok_off;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int c_tok = c0 + (sub * 2) + load_tok_off;
          const bool valid = c_tok < my_end && (__half2float(mask_row[c_tok]) != -INFINITY);
          if (valid) {
            const char* gptr = load_base + (static_cast<std::int64_t>(c_tok) * load_stride);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const std::uint32_t sptr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(&smem[stage][smem_base_row + (sub * 2)][load_vec]));
            asm volatile(
                "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(sptr),
                "l"(gptr), "l"(l2_evict_policy));
#else
            smem[stage][smem_base_row + (sub * 2)][load_vec] =
                *reinterpret_cast<const uint4*>(gptr);
#endif
          }
        }
      }
    } else {
      const int load_row = tid >> 5;  // 0..7
      const int load_vec = tid & 31;  // 0..31
      if constexpr (KEqV) {
        if (load_row < kToks) {
          const int c_tok = c0 + load_row;
          const bool valid = c_tok < my_end && (__half2float(mask_row[c_tok]) != -INFINITY);
          if (valid) {
            const char* gptr =
                k_head + (static_cast<std::int64_t>(c_tok) * k_nb1) + (load_vec * 16);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const std::uint32_t sptr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(&smem[stage][load_row][load_vec]));
            asm volatile(
                "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(sptr),
                "l"(gptr), "l"(l2_evict_policy));
#else
            smem[stage][load_row][load_vec] = *reinterpret_cast<const uint4*>(gptr);
#endif
          }
        }
      } else {
        const bool load_is_v = (load_row >= kToks);
        const int c_tok = c0 + (load_row & 3);
        const bool valid = c_tok < my_end && (__half2float(mask_row[c_tok]) != -INFINITY);
        if (valid) {
          const char* gptr = (load_is_v ? v_head : k_head) +
                             (static_cast<std::int64_t>(c_tok) * (load_is_v ? v_nb1 : k_nb1)) +
                             (load_vec * 16);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          const std::uint32_t sptr = static_cast<std::uint32_t>(
              __cvta_generic_to_shared(&smem[stage][load_row][load_vec]));
          asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(sptr),
                       "l"(gptr), "l"(l2_evict_policy));
#else
          smem[stage][load_row][load_vec] = *reinterpret_cast<const uint4*>(gptr);
#endif
        }
      }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
  };

  auto dot_both_smem = [&](const uint4* row, float& d0_out, float& d1_out) {
    float d0 = 0.0f;
    float d1 = 0.0f;
#pragma unroll
    for (int v = 0; v < kVec4PerLane; ++v) {
      const uint4 kv = row[(v * 32) + lane];
      half2 h2[4];
      memcpy(h2, &kv, 16);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h2[i]);
        d0 = fmaf(q0[(v * 4) + i].x, f.x, d0);
        d0 = fmaf(q0[(v * 4) + i].y, f.y, d0);
        d1 = fmaf(q1[(v * 4) + i].x, f.x, d1);
        d1 = fmaf(q1[(v * 4) + i].y, f.y, d1);
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      d0 += __shfl_xor_sync(0xFFFFFFFFU, d0, offset);
      d1 += __shfl_xor_sync(0xFFFFFFFFU, d1, offset);
    }
    d0_out = d0;
    d1_out = d1;
  };

  auto acc_v_both_smem = [&](const uint4* row, float p0, float p1) {
#pragma unroll
    for (int v = 0; v < kVec4PerLane; ++v) {
      const uint4 vv = row[(v * 32) + lane];
      half2 h2[4];
      memcpy(h2, &vv, 16);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h2[i]);
        o0[(v * 4) + i].x = fmaf(p0, f.x, o0[(v * 4) + i].x);
        o0[(v * 4) + i].y = fmaf(p0, f.y, o0[(v * 4) + i].y);
        o1[(v * 4) + i].x = fmaf(p1, f.x, o1[(v * 4) + i].x);
        o1[(v * 4) + i].y = fmaf(p1, f.y, o1[(v * 4) + i].y);
      }
    }
  };

  const int n_iters = (max(0, my_end - my_begin) + kToks - 1) / kToks;
  if (n_iters > 0) {
    prefetch_quad(0, my_begin);
    for (int it = 0; it < n_iters; ++it) {
      const int cur = it % kStages;
      const int c0 = my_begin + (it * kToks);
      if (it + 1 < n_iters) {
        prefetch_quad((it + 1) % kStages, c0 + kToks);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 1;\n" : : : "memory");
#endif
      } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;\n" : : : "memory");
#endif
      }
      __syncthreads();

      if ((c0 & 3) == 0 && c0 + 3 < my_end &&
          (*reinterpret_cast<const std::uint64_t*>(mask_row + c0)) == 0ULL) {
        float s0[kToks];
        float s1[kToks];
        float m0_4 = -INFINITY;
        float m1_4 = -INFINITY;
#pragma unroll
        for (int t = 0; t < kToks; ++t) {
          dot_both_smem(smem[cur][t], s0[t], s1[t]);
          m0_4 = (isnan(m0_4) || isnan(s0[t])) ? NAN : fmaxf(m0_4, s0[t]);
          m1_4 = (isnan(m1_4) || isnan(s1[t])) ? NAN : fmaxf(m1_4, s1[t]);
        }
        const float m0_new = (isnan(m0) || isnan(m0_4)) ? NAN : fmaxf(m0, m0_4);
        if (m0_new != m0 || isnan(m0_new)) {
          const float a0 = (m0 == -INFINITY && m0_new == -INFINITY) ? 0.0f : exp2f(m0 - m0_new);
#pragma unroll
          for (int i = 0; i < kHalf2PerLane; ++i) {
            o0[i].x *= a0;
            o0[i].y *= a0;
          }
          l0 *= a0;
          m0 = m0_new;
        }
        const float m1_new = (isnan(m1) || isnan(m1_4)) ? NAN : fmaxf(m1, m1_4);
        if (m1_new != m1 || isnan(m1_new)) {
          const float a1 = (m1 == -INFINITY && m1_new == -INFINITY) ? 0.0f : exp2f(m1 - m1_new);
#pragma unroll
          for (int i = 0; i < kHalf2PerLane; ++i) {
            o1[i].x *= a1;
            o1[i].y *= a1;
          }
          l1 *= a1;
          m1 = m1_new;
        }
#pragma unroll
        for (int t = 0; t < kToks; ++t) {
          const float w0 = (s0[t] == -INFINITY && m0 == -INFINITY) ? 0.0f : exp2f(s0[t] - m0);
          const float w1 = (s1[t] == -INFINITY && m1 == -INFINITY) ? 0.0f : exp2f(s1[t] - m1);
          l0 += w0;
          l1 += w1;
          acc_v_both_smem(smem[cur][KEqV ? t : (kToks + t)], w0, w1);
        }
      } else {
        float mv[kToks];
        bool any = false;
#pragma unroll
        for (int t = 0; t < kToks; ++t) {
          mv[t] = (c0 + t < my_end) ? __half2float(mask_row[c0 + t]) : -INFINITY;
          any = any || (mv[t] != -INFINITY);
        }
        if (any) {
          float s0[kToks];
          float s1[kToks];
          float m0_4 = -INFINITY;
          float m1_4 = -INFINITY;
#pragma unroll
          for (int t = 0; t < kToks; ++t) {
            if (mv[t] != -INFINITY) {
              dot_both_smem(smem[cur][t], s0[t], s1[t]);
              s0[t] += mv[t] * kLog2E;
              s1[t] += mv[t] * kLog2E;
              m0_4 = (isnan(m0_4) || isnan(s0[t])) ? NAN : fmaxf(m0_4, s0[t]);
              m1_4 = (isnan(m1_4) || isnan(s1[t])) ? NAN : fmaxf(m1_4, s1[t]);
            } else {
              s0[t] = -INFINITY;
              s1[t] = -INFINITY;
            }
          }
          const float m0_new = (isnan(m0) || isnan(m0_4)) ? NAN : fmaxf(m0, m0_4);
          if (m0_new != m0 || isnan(m0_new)) {
            const float a0 = (m0 == -INFINITY && m0_new == -INFINITY) ? 0.0f : exp2f(m0 - m0_new);
#pragma unroll
            for (int i = 0; i < kHalf2PerLane; ++i) {
              o0[i].x *= a0;
              o0[i].y *= a0;
            }
            l0 *= a0;
            m0 = m0_new;
          }
          const float m1_new = (isnan(m1) || isnan(m1_4)) ? NAN : fmaxf(m1, m1_4);
          if (m1_new != m1 || isnan(m1_new)) {
            const float a1 = (m1 == -INFINITY && m1_new == -INFINITY) ? 0.0f : exp2f(m1 - m1_new);
#pragma unroll
            for (int i = 0; i < kHalf2PerLane; ++i) {
              o1[i].x *= a1;
              o1[i].y *= a1;
            }
            l1 *= a1;
            m1 = m1_new;
          }
#pragma unroll
          for (int t = 0; t < kToks; ++t) {
            if (mv[t] != -INFINITY) {
              const float w0 = (s0[t] == -INFINITY && m0 == -INFINITY) ? 0.0f : exp2f(s0[t] - m0);
              const float w1 = (s1[t] == -INFINITY && m1 == -INFINITY) ? 0.0f : exp2f(s1[t] - m1);
              l0 += w0;
              l1 += w1;
              acc_v_both_smem(smem[cur][KEqV ? t : (kToks + t)], w0, w1);
            }
          }
        }
      }
    }
  }

  if (splits == 1) {
    auto finalize_head = [&](int qh, float m_val, float l_val, const float2(&oreg)[kHalf2PerLane]) {
      float final_scale = 0.0f;
      bool bad = isnan(m_val) || isnan(l_val);
      if (sinks_ptr != nullptr) {
        const float sink_e = sinks_ptr[qh];
        const float sink_l2 = (sink_e == -INFINITY) ? -INFINITY : (sink_e * kLog2E);
        const float m_new = (isnan(m_val) || isnan(sink_l2)) ? NAN : fmaxf(m_val, sink_l2);
        const float old_scale =
            (m_val == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(m_val - m_new);
        const float sink_scale =
            (sink_l2 == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(sink_l2 - m_new);
        const float den = fmaf(l_val, old_scale, sink_scale);
        bad = bad || isnan(m_new) || isnan(den);
        final_scale = (den > 0.0f) ? (old_scale / den) : 0.0f;
      } else {
        final_scale = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
      }
      float2* out = reinterpret_cast<float2*>(reinterpret_cast<char*>(dst_ptr) +
                                              (static_cast<std::int64_t>(owner) * dst_nb3) +
                                              (static_cast<std::int64_t>(qh) * dst_nb1));
#pragma unroll
      for (int v = 0; v < kVec4PerLane; ++v) {
        const int base_h2 = (v * 128) + (lane * 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 ov = oreg[(v * 4) + i];
          out[base_h2 + i] =
              bad ? make_float2(NAN, NAN) : make_float2(ov.x * final_scale, ov.y * final_scale);
        }
      }
    };
    ggml_cuda_pdl_lc();
    finalize_head(q_head0, m0, l0, o0);
    finalize_head(q_head1, m1, l1, o1);
    return;
  }

  ggml_cuda_pdl_lc();
  const std::size_t slot0 =
      ((static_cast<std::size_t>(owner) * 64U) + static_cast<std::size_t>(q_head0)) *
          static_cast<std::size_t>(splits) +
      static_cast<std::size_t>(split_id);
  const std::size_t slot1 = slot0 + static_cast<std::size_t>(splits);
  if (lane == 0) {
    partial_ml[slot0] = make_float2(m0, l0);
    partial_ml[slot1] = make_float2(m1, l1);
  }
  float2* o_dst0 = reinterpret_cast<float2*>(partial_o) + (slot0 * kHalf2PerRow);
  float2* o_dst1 = reinterpret_cast<float2*>(partial_o) + (slot1 * kHalf2PerRow);
#pragma unroll
  for (int v = 0; v < kVec4PerLane; ++v) {
    const int base_h2 = (v * 128) + (lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      o_dst0[base_h2 + i] = o0[(v * 4) + i];
      o_dst1[base_h2 + i] = o1[(v * 4) + i];
    }
  }
}

// Tensor Core MMA (m16n8k16 F16xF16->F32) Split-K FlashDecoding kernel for
// D=512 MQA (kv_heads=1, q_heads=64, rows=1..4, optional sinks, optional K==V
// double-buffered SMEM reuse). Each warp-group of 4 warps splits D=512 into
// 4x128-dim slices and tiles 16 query vectors against 16 KV tokens per step:
//   - WarpGroups=1 (rows==1, 128 threads, 4 head-tiles): 16 heads x 1 row/CTA
//   - WarpGroups=2 (rows==2..4, 256 threads, 8 head-tiles): 2x(4 heads x 4 rows)/CTA
// XOR-swizzled SMEM feeds bank-conflict-free ldmatrix.x4 (K^T) and
// ldmatrix.x4.trans (V) into mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32.
template <int WarpGroups, bool KEqV, bool Bounded>
__global__ void __launch_bounds__(WarpGroups * 128, 2) flash_attn_owner_mqa_splitk_mma_d512_f16(
    const char* q_ptr, llmp_fattn_owner::OwnerRootBases<Bounded> bases, const char* mask_ptr,
    const float* sinks_ptr, const int* range_ptr, float* dst_ptr, float* partial_o,
    float2* partial_ml, float scale, int splits, int cells, int rows, std::int32_t q_nb1,
    std::int32_t q_nb2, std::int32_t q_nb3, std::int32_t k_nb1, std::int32_t v_nb1,
    std::int32_t mask_nb1, std::int32_t mask_nb3, std::int32_t dst_nb1, std::int32_t dst_nb2,
    std::int32_t dst_nb3) {
  constexpr int kD = 512;
  constexpr int kHalf2PerRow = kD / 2;  // 256
  constexpr int kUint4PerRow = kD / 8;  // 64
  constexpr int kTileToks = 16;
  constexpr int kThreads = WarpGroups * 128;
  constexpr int kRowsPerStep = kThreads / 64;          // 2 (WG=1) or 4 (WG=2)
  constexpr int kSubSteps = kTileToks / kRowsPerStep;  // 8 (WG=1) or 4 (WG=2)
  constexpr int kMaxRows = (WarpGroups == 1) ? 1 : 4;
  constexpr float kLog2E = 1.44269504088896340736f;

  ggml_cuda_pdl_sync();

  const int split_id = static_cast<int>(blockIdx.x);
  const int head_tile = static_cast<int>(blockIdx.y);
  const int owner = static_cast<int>(blockIdx.z);
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = (warp * 32) + lane;

  const int wg = (WarpGroups == 1) ? 0 : (warp >> 2);
  const int dw = warp & 3;
  const int d_warp_base = dw * 128;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  const int actual_cells = [&]() {
    if constexpr (Bounded) {
      const int bc = (owner == 0)   ? bases.cells[0]
                     : (owner == 1) ? bases.cells[1]
                     : (owner == 2) ? bases.cells[2]
                                    : bases.cells[3];
      return min(cells, bc);
    } else {
      return cells;
    }
  }();

  const char* mask_owner = mask_ptr + (static_cast<std::int64_t>(owner) * mask_nb3);
  const auto mask_row_at = [&](int row_idx) -> const half* {
    if constexpr (WarpGroups == 1) {
      return reinterpret_cast<const half*>(mask_owner);
    } else {
      return reinterpret_cast<const half*>(mask_owner +
                                           (static_cast<std::int64_t>(row_idx) * mask_nb1));
    }
  };

  int c_begin = 0;
  int c_end = actual_cells;
  if (range_ptr != nullptr) {
    const int packed = range_ptr[owner];
    c_begin = llmp_fattn_owner::OwnerRangeStart(packed) * kGroup4SplitBatch;
    c_end = min(llmp_fattn_owner::OwnerRangeEnd(packed) * kGroup4SplitBatch, actual_cells);
    if (c_begin > c_end) c_begin = c_end;
  } else {
    const int granules = (actual_cells + kGroup4SplitBatch - 1) / kGroup4SplitBatch;
    const auto granule_live = [&](int g0) -> unsigned {
      const int gr = g0 + lane;
      int any = 0;
      if (gr < granules) {
        const int c0 = gr * kGroup4SplitBatch;
        const int lim = min(actual_cells - c0, kGroup4SplitBatch);
        const int h2_count = lim >> 1;
        for (int row_i = 0; row_i < rows && !any; ++row_i) {
          const half* mrow = mask_row_at(row_i);
          const half2* mh2 = reinterpret_cast<const half2*>(mrow);
          for (int j = 0; j < h2_count && !any; ++j) {
            const float2 mv = __half22float2(mh2[(c0 >> 1) + j]);
            any |= !(isinf(mv.x) && isinf(mv.y));
          }
          if (!any && (lim & 1) != 0) {
            any = !isinf(__half2float(mrow[c0 + lim - 1]));
          }
        }
      }
      return __ballot_sync(0xFFFFFFFFU, any);
    };
    int g_start = granules;
    for (int g0 = 0; g0 < granules; g0 += 32) {
      if (const unsigned bm = granule_live(g0)) {
        g_start = g0 + __ffs(bm) - 1;
        break;
      }
    }
    int g_end = 0;
    if (g_start < granules) {
      for (int g0 = ((granules - 1) / 32) * 32; g0 >= 0; g0 -= 32) {
        if (const unsigned bm = granule_live(g0)) {
          g_end = g0 + 32 - __clz(bm);
          break;
        }
      }
    }
    c_begin = g_start * kGroup4SplitBatch;
    c_end = min(g_end * kGroup4SplitBatch, actual_cells);
  }
  const int total_vis = max(0, c_end - c_begin);
  const int vis_tiles = (total_vis + 15) / 16;
  const int my_begin = min(c_end, c_begin + (((vis_tiles * split_id) / splits) * 16));
  const int my_end = min(c_end, c_begin + (((vis_tiles * (split_id + 1)) / splits) * 16));

  const int h0 = (WarpGroups == 1) ? ((head_tile * kMqaHeadTile) + g)
                                   : ((head_tile * kMqaMrHeadTile) + (wg * 4) + (g >> 2));
  const int h1 = (WarpGroups == 1) ? (h0 + 8) : (h0 + 2);
  const int r = (WarpGroups == 1) ? 0 : (g & 3);
  const bool row_valid = (WarpGroups == 1) ? true : (r < rows);

  const char* q_owner = q_ptr + (static_cast<std::int64_t>(owner) * q_nb3) +
                        ((WarpGroups == 1) ? 0LL : (static_cast<std::int64_t>(r) * q_nb1));
  const float2* q_row0 =
      reinterpret_cast<const float2*>(q_owner + (static_cast<std::int64_t>(h0) * q_nb2));
  const float2* q_row1 =
      reinterpret_cast<const float2*>(q_owner + (static_cast<std::int64_t>(h1) * q_nb2));

  std::uint32_t q_frag[8][4];
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    if (row_valid) {
      const int idx0 = (d_warp_base + (kt * 16) + (t * 2)) >> 1;
      const int idx8 = idx0 + 4;
      const half2 a0 = __float22half2_rn(q_row0[idx0]);
      const half2 a1 = __float22half2_rn(q_row1[idx0]);
      const half2 a2 = __float22half2_rn(q_row0[idx8]);
      const half2 a3 = __float22half2_rn(q_row1[idx8]);
      memcpy(&q_frag[kt][0], &a0, 4);
      memcpy(&q_frag[kt][1], &a1, 4);
      memcpy(&q_frag[kt][2], &a2, 4);
      memcpy(&q_frag[kt][3], &a3, 4);
    } else {
      q_frag[kt][0] = 0U;
      q_frag[kt][1] = 0U;
      q_frag[kt][2] = 0U;
      q_frag[kt][3] = 0U;
    }
  }

  float o[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    o[j][0] = 0.0f;
    o[j][1] = 0.0f;
    o[j][2] = 0.0f;
    o[j][3] = 0.0f;
  }
  float m0 = -INFINITY;
  float l0 = 0.0f;
  float m1 = -INFINITY;
  float l1 = 0.0f;

  const char* k_head = (owner == 0)   ? bases.k[0]
                       : (owner == 1) ? bases.k[1]
                       : (owner == 2) ? bases.k[2]
                                      : bases.k[3];
  const char* v_head = (owner == 0)   ? bases.v[0]
                       : (owner == 1) ? bases.v[1]
                       : (owner == 2) ? bases.v[2]
                                      : bases.v[3];

  std::uint64_t l2_evict_policy = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(l2_evict_policy));
#endif

  __shared__ uint4 smem[2][kTileToks][kUint4PerRow];
  __shared__ float4 s_red[WarpGroups][4][64];

  auto tok_any_visible = [&](int c_tok) -> bool {
    if (c_tok >= my_end) return false;
#pragma unroll
    for (int ri = 0; ri < kMaxRows; ++ri) {
      if ((WarpGroups == 1 || ri < rows) && __half2float(mask_row_at(ri)[c_tok]) != -INFINITY) {
        return true;
      }
    }
    return false;
  };

  auto prefetch_tile = [&](int stage, int c0, bool is_v) {
    const int load_tok_base = tid >> 6;
    const int load_vec = tid & 63;
    const char* base_ptr = (is_v ? v_head : k_head) + (load_vec * 16);
    const std::int64_t row_stride = is_v ? v_nb1 : k_nb1;
#pragma unroll
    for (int sub = 0; sub < kSubSteps; ++sub) {
      const int tok = (sub * kRowsPerStep) + load_tok_base;
      const int c_tok = c0 + tok;
      const int swizzled_col = load_vec ^ (tok & 7);
      if (tok_any_visible(c_tok)) {
        const char* gptr = base_ptr + (static_cast<std::int64_t>(c_tok) * row_stride);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const std::uint32_t sptr =
            static_cast<std::uint32_t>(__cvta_generic_to_shared(&smem[stage][tok][swizzled_col]));
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(sptr),
                     "l"(gptr), "l"(l2_evict_policy));
#else
        smem[stage][tok][swizzled_col] = *reinterpret_cast<const uint4*>(gptr);
#endif
      } else {
        smem[stage][tok][swizzled_col] = make_uint4(0U, 0U, 0U, 0U);
      }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
  };

  auto fmax_nan = [](float a, float b) -> float {
    return (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
  };
  auto safe_exp2 = [](float a, float b) -> float {
    return (a == -INFINITY && b == -INFINITY) ? 0.0f : exp2f(a - b);
  };

  const float effective_scale = scale * kLog2E;
  const half* my_mrow = mask_row_at(r);

  const int n_iters = (max(0, my_end - my_begin) + kTileToks - 1) / kTileToks;
  if (n_iters > 0) {
    if constexpr (KEqV) {
      prefetch_tile(0, my_begin, false);
    }
    for (int it = 0; it < n_iters; ++it) {
      const int c0 = my_begin + (it * kTileToks);
      const int k_stage = KEqV ? (it & 1) : 0;
      const int v_stage = KEqV ? k_stage : 1;

      if constexpr (KEqV) {
        if (it + 1 < n_iters) {
          prefetch_tile(k_stage ^ 1, c0 + kTileToks, false);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          asm volatile("cp.async.wait_group 1;\n" : : : "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          asm volatile("cp.async.wait_group 0;\n" : : : "memory");
#endif
        }
        __syncthreads();
      } else {
        prefetch_tile(0, c0, false);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;\n" : : : "memory");
#endif
        __syncthreads();
        prefetch_tile(1, c0, true);
      }

      // GEMM 1: S_part = Q_slice (16x128) * K_slice^T (128x16) -> 16x16 FP32.
      float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      {
        const int k_ldm_tok = ((lane & 16) >> 1) | (lane & 7);
        const int k_ldm_col_off = (lane >> 3) & 1;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
          const int col_base = (dw * 16) + (kt * 2);
          const int sw_col = (col_base + k_ldm_col_off) ^ (k_ldm_tok & 7);
          const std::uint32_t sptr = static_cast<std::uint32_t>(
              __cvta_generic_to_shared(&smem[k_stage][k_ldm_tok][sw_col]));
          std::uint32_t b0_0, b0_1, b1_0, b1_1;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(b0_0), "=r"(b0_1), "=r"(b1_0), "=r"(b1_1)
                       : "r"(sptr));
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
              : "+f"(s0[0]), "+f"(s0[1]), "+f"(s0[2]), "+f"(s0[3])
              : "r"(q_frag[kt][0]), "r"(q_frag[kt][1]), "r"(q_frag[kt][2]), "r"(q_frag[kt][3]),
                "r"(b0_0), "r"(b0_1));
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
              : "+f"(s1[0]), "+f"(s1[1]), "+f"(s1[2]), "+f"(s1[3])
              : "r"(q_frag[kt][0]), "r"(q_frag[kt][1]), "r"(q_frag[kt][2]), "r"(q_frag[kt][3]),
                "r"(b1_0), "r"(b1_1));
        }
      }
#endif

      s_red[wg][dw][lane * 2] = make_float4(s0[0], s0[1], s0[2], s0[3]);
      s_red[wg][dw][(lane * 2) + 1] = make_float4(s1[0], s1[1], s1[2], s1[3]);
      if constexpr (!KEqV) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;\n" : : : "memory");
#endif
      }
      __syncthreads();

      float4 acc0 = s_red[wg][0][lane * 2];
      float4 acc1 = s_red[wg][0][(lane * 2) + 1];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        const float4 a0 = s_red[wg][w][lane * 2];
        const float4 a1 = s_red[wg][w][(lane * 2) + 1];
        acc0.x += a0.x;
        acc0.y += a0.y;
        acc0.z += a0.z;
        acc0.w += a0.w;
        acc1.x += a1.x;
        acc1.y += a1.y;
        acc1.z += a1.z;
        acc1.w += a1.w;
      }

      float mv0 = -INFINITY;
      float mv1 = -INFINITY;
      float mv2 = -INFINITY;
      float mv3 = -INFINITY;
      if (row_valid) {
        const int tok0 = c0 + (t * 2);
        const int tok2 = tok0 + 8;
        if (c0 + (kTileToks - 1) < my_end) {
          const float2 m01 = __half22float2(*reinterpret_cast<const half2*>(my_mrow + tok0));
          const float2 m23 = __half22float2(*reinterpret_cast<const half2*>(my_mrow + tok2));
          mv0 = m01.x;
          mv1 = m01.y;
          mv2 = m23.x;
          mv3 = m23.y;
        } else {
          if (tok0 < my_end) mv0 = __half2float(my_mrow[tok0]);
          if (tok0 + 1 < my_end) mv1 = __half2float(my_mrow[tok0 + 1]);
          if (tok2 < my_end) mv2 = __half2float(my_mrow[tok2]);
          if (tok2 + 1 < my_end) mv3 = __half2float(my_mrow[tok2 + 1]);
        }
      }

      s0[0] = (mv0 != -INFINITY) ? fmaf(mv0, kLog2E, acc0.x * effective_scale) : -INFINITY;
      s0[1] = (mv1 != -INFINITY) ? fmaf(mv1, kLog2E, acc0.y * effective_scale) : -INFINITY;
      s0[2] = (mv0 != -INFINITY) ? fmaf(mv0, kLog2E, acc0.z * effective_scale) : -INFINITY;
      s0[3] = (mv1 != -INFINITY) ? fmaf(mv1, kLog2E, acc0.w * effective_scale) : -INFINITY;
      s1[0] = (mv2 != -INFINITY) ? fmaf(mv2, kLog2E, acc1.x * effective_scale) : -INFINITY;
      s1[1] = (mv3 != -INFINITY) ? fmaf(mv3, kLog2E, acc1.y * effective_scale) : -INFINITY;
      s1[2] = (mv2 != -INFINITY) ? fmaf(mv2, kLog2E, acc1.z * effective_scale) : -INFINITY;
      s1[3] = (mv3 != -INFINITY) ? fmaf(mv3, kLog2E, acc1.w * effective_scale) : -INFINITY;

      float m0_tile = fmax_nan(fmax_nan(s0[0], s0[1]), fmax_nan(s1[0], s1[1]));
      float m1_tile = fmax_nan(fmax_nan(s0[2], s0[3]), fmax_nan(s1[2], s1[3]));
      m0_tile = fmax_nan(m0_tile, __shfl_xor_sync(0xFFFFFFFFU, m0_tile, 1));
      m0_tile = fmax_nan(m0_tile, __shfl_xor_sync(0xFFFFFFFFU, m0_tile, 2));
      m1_tile = fmax_nan(m1_tile, __shfl_xor_sync(0xFFFFFFFFU, m1_tile, 1));
      m1_tile = fmax_nan(m1_tile, __shfl_xor_sync(0xFFFFFFFFU, m1_tile, 2));

      const float m0_new = fmax_nan(m0, m0_tile);
      if (m0_new != m0 || isnan(m0_new)) {
        const float a0 = safe_exp2(m0, m0_new);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          o[j][0] *= a0;
          o[j][1] *= a0;
        }
        l0 *= a0;
        m0 = m0_new;
      }
      const float m1_new = fmax_nan(m1, m1_tile);
      if (m1_new != m1 || isnan(m1_new)) {
        const float a1 = safe_exp2(m1, m1_new);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          o[j][2] *= a1;
          o[j][3] *= a1;
        }
        l1 *= a1;
        m1 = m1_new;
      }

      const float p0_0 = safe_exp2(s0[0], m0);
      const float p0_1 = safe_exp2(s0[1], m0);
      const float p0_2 = safe_exp2(s0[2], m1);
      const float p0_3 = safe_exp2(s0[3], m1);
      const float p1_0 = safe_exp2(s1[0], m0);
      const float p1_1 = safe_exp2(s1[1], m0);
      const float p1_2 = safe_exp2(s1[2], m1);
      const float p1_3 = safe_exp2(s1[3], m1);

      float dl0 = (p0_0 + p0_1) + (p1_0 + p1_1);
      float dl1 = (p0_2 + p0_3) + (p1_2 + p1_3);
      dl0 += __shfl_xor_sync(0xFFFFFFFFU, dl0, 1);
      dl0 += __shfl_xor_sync(0xFFFFFFFFU, dl0, 2);
      dl1 += __shfl_xor_sync(0xFFFFFFFFU, dl1, 1);
      dl1 += __shfl_xor_sync(0xFFFFFFFFU, dl1, 2);
      l0 += dl0;
      l1 += dl1;

      const half2 ph0 = __float22half2_rn(make_float2(p0_0, p0_1));
      const half2 ph1 = __float22half2_rn(make_float2(p0_2, p0_3));
      const half2 ph2 = __float22half2_rn(make_float2(p1_0, p1_1));
      const half2 ph3 = __float22half2_rn(make_float2(p1_2, p1_3));
      std::uint32_t p_frag[4];
      memcpy(&p_frag[0], &ph0, 4);
      memcpy(&p_frag[1], &ph1, 4);
      memcpy(&p_frag[2], &ph2, 4);
      memcpy(&p_frag[3], &ph3, 4);

      // GEMM 2: O_slice (16x128) += P (16x16) * V_slice (16x128).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      {
        const int v_ldm_tok = lane & 15;
        const int v_ldm_col_off = lane >> 4;
#pragma unroll
        for (int j2 = 0; j2 < 8; ++j2) {
          const int col_base = (dw * 16) + (j2 * 2);
          const int sw_col = (col_base + v_ldm_col_off) ^ (v_ldm_tok & 7);
          const std::uint32_t sptr = static_cast<std::uint32_t>(
              __cvta_generic_to_shared(&smem[v_stage][v_ldm_tok][sw_col]));
          std::uint32_t v0_0, v0_1, v1_0, v1_1;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(v0_0), "=r"(v0_1), "=r"(v1_0), "=r"(v1_1)
                       : "r"(sptr));
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
              : "+f"(o[j2 * 2][0]), "+f"(o[j2 * 2][1]), "+f"(o[j2 * 2][2]), "+f"(o[j2 * 2][3])
              : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v0_0),
                "r"(v0_1));
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
              : "+f"(o[(j2 * 2) + 1][0]), "+f"(o[(j2 * 2) + 1][1]), "+f"(o[(j2 * 2) + 1][2]),
                "+f"(o[(j2 * 2) + 1][3])
              : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v1_0),
                "r"(v1_1));
        }
      }
#endif

      if (it + 1 < n_iters) {
        __syncthreads();
      }
    }
  }

  ggml_cuda_pdl_lc();
  if (!row_valid) return;

  if (splits == 1) {
    auto finalize_head = [&]<int HalfIdx>(int qh, float m_val, float l_val) {
      float final_scale = 0.0f;
      bool bad = isnan(m_val) || isnan(l_val);
      if (sinks_ptr != nullptr) {
        const float sink_e = sinks_ptr[qh];
        const float sink_l2 = (sink_e == -INFINITY) ? -INFINITY : (sink_e * kLog2E);
        const float m_new = fmax_nan(m_val, sink_l2);
        const float old_scale = safe_exp2(m_val, m_new);
        const float sink_scale = safe_exp2(sink_l2, m_new);
        const float den = fmaf(l_val, old_scale, sink_scale);
        bad = bad || isnan(m_new) || isnan(den);
        final_scale = (den > 0.0f) ? (old_scale / den) : 0.0f;
      } else {
        final_scale = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
      }
      float2* out = reinterpret_cast<float2*>(
          reinterpret_cast<char*>(dst_ptr) + (static_cast<std::int64_t>(owner) * dst_nb3) +
          ((WarpGroups == 1) ? 0LL : (static_cast<std::int64_t>(r) * dst_nb2)) +
          (static_cast<std::int64_t>(qh) * dst_nb1));
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int idx = (d_warp_base + (j * 8) + (t * 2)) >> 1;
        out[idx] = bad ? make_float2(NAN, NAN)
                       : make_float2(o[j][HalfIdx * 2] * final_scale,
                                     o[j][(HalfIdx * 2) + 1] * final_scale);
      }
    };
    finalize_head.template operator()<0>(h0, m0, l0);
    finalize_head.template operator()<1>(h1, m1, l1);
    return;
  }

  auto write_partial = [&]<int HalfIdx>(int qh, float m_val, float l_val) {
    const std::size_t slot = ((((static_cast<std::size_t>(owner) * static_cast<std::size_t>(rows)) +
                                static_cast<std::size_t>(r)) *
                               64U) +
                              static_cast<std::size_t>(qh)) *
                                 static_cast<std::size_t>(splits) +
                             static_cast<std::size_t>(split_id);
    if (dw == 0 && t == 0) {
      partial_ml[slot] = make_float2(m_val, l_val);
    }
    float2* o_dst = reinterpret_cast<float2*>(partial_o) + (slot * kHalf2PerRow);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int idx = (d_warp_base + (j * 8) + (t * 2)) >> 1;
      o_dst[idx] = make_float2(o[j][HalfIdx * 2], o[j][(HalfIdx * 2) + 1]);
    }
  };
  write_partial.template operator()<0>(h0, m0, l0);
  write_partial.template operator()<1>(h1, m1, l1);
}

template <int D>
__global__ void __launch_bounds__(D / 4)
    flash_attn_owner_mqa_reduce_f16(const float* partial_o, const float2* partial_ml,
                                    const float* sinks_ptr, float* dst_ptr, int splits, int rows,
                                    std::int32_t dst_nb1, std::int32_t dst_nb2,
                                    std::int32_t dst_nb3) {
  constexpr int kFloat4PerRow = D / 4;
  constexpr float kLog2E = 1.44269504088896340736f;

  ggml_cuda_pdl_sync();

  const int q_head = static_cast<int>(blockIdx.x);  // 0..63
  const int row = static_cast<int>(blockIdx.y);     // 0..rows-1
  const int owner = static_cast<int>(blockIdx.z);
  const int d4 = static_cast<int>(threadIdx.x);

  const std::size_t base_slot =
      ((((static_cast<std::size_t>(owner) * static_cast<std::size_t>(rows)) +
         static_cast<std::size_t>(row)) *
        64U) +
       static_cast<std::size_t>(q_head)) *
      static_cast<std::size_t>(splits);

  float m_max = -INFINITY;
  for (int s = 0; s < splits; ++s) {
    const float2 ml = partial_ml[base_slot + static_cast<std::size_t>(s)];
    if (ml.y > 0.0f || isnan(ml.x) || isnan(ml.y)) {
      m_max = (isnan(m_max) || isnan(ml.x) || isnan(ml.y)) ? NAN : fmaxf(m_max, ml.x);
    }
  }
  float sink_l2 = -INFINITY;
  if (sinks_ptr != nullptr) {
    const float sink_e = sinks_ptr[q_head];
    sink_l2 = (sink_e == -INFINITY) ? -INFINITY : (sink_e * kLog2E);
    m_max = (isnan(m_max) || isnan(sink_l2)) ? NAN : fmaxf(m_max, sink_l2);
  }

  float l_sum = 0.0f;
  float4 o_sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float4* o_base = reinterpret_cast<const float4*>(partial_o) + (base_slot * kFloat4PerRow);
  for (int s = 0; s < splits; ++s) {
    const float2 ml = partial_ml[base_slot + static_cast<std::size_t>(s)];
    if (ml.y > 0.0f) {
      const float w = (ml.x == -INFINITY && m_max == -INFINITY) ? 0.0f : exp2f(ml.x - m_max);
      l_sum = fmaf(ml.y, w, l_sum);
      const float4 ov = o_base[(static_cast<std::size_t>(s) * kFloat4PerRow) + d4];
      o_sum.x = fmaf(ov.x, w, o_sum.x);
      o_sum.y = fmaf(ov.y, w, o_sum.y);
      o_sum.z = fmaf(ov.z, w, o_sum.z);
      o_sum.w = fmaf(ov.w, w, o_sum.w);
    }
  }
  if (sinks_ptr != nullptr) {
    const float sink_w =
        (sink_l2 == -INFINITY && m_max == -INFINITY) ? 0.0f : exp2f(sink_l2 - m_max);
    l_sum += sink_w;
  }

  const bool bad = isnan(m_max) || isnan(l_sum);
  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  float4* out = reinterpret_cast<float4*>(
      reinterpret_cast<char*>(dst_ptr) + (static_cast<std::int64_t>(owner) * dst_nb3) +
      (static_cast<std::int64_t>(row) * dst_nb2) + (static_cast<std::int64_t>(q_head) * dst_nb1));
  out[d4] = bad ? make_float4(NAN, NAN, NAN, NAN)
                : make_float4(o_sum.x * inv_l, o_sum.y * inv_l, o_sum.z * inv_l, o_sum.w * inv_l);
  ggml_cuda_pdl_lc();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __syncthreads();
  if (((d4 & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(partial_o) & 127U) == 0U)) {
    for (int s = 0; s < splits; ++s) {
      const void* line = o_base + (static_cast<std::size_t>(s) * kFloat4PerRow) + d4;
      asm volatile("discard.global.L2 [%0], 128;" : : "l"(line) : "memory");
    }
  }
  if (d4 == 0 && ((reinterpret_cast<std::uintptr_t>(partial_ml) & 127U) == 0U)) {
    const auto ml_start =
        reinterpret_cast<std::uintptr_t>(partial_ml + base_slot) & ~std::uintptr_t{127};
    const auto ml_end =
        reinterpret_cast<std::uintptr_t>(partial_ml + base_slot + static_cast<std::size_t>(splits));
    if (ml_start == reinterpret_cast<std::uintptr_t>(partial_ml + base_slot)) {
      for (std::uintptr_t p = ml_start; p + 128U <= ml_end; p += 128U) {
        asm volatile("discard.global.L2 [%0], 128;"
                     :
                     : "l"(reinterpret_cast<const void*>(p))
                     : "memory");
      }
    }
  }
#endif
}

template <int D, bool Bounded>
void QueueMqaSplitK(ggml_backend_cuda_context& ctx, const FlashAttnOwners& in,
                    LaunchContext::Scoped scoped) {
  auto stream = ctx.stream();
  const int owners = static_cast<int>(in.owner_count);
  const int rows = static_cast<int>(in.q->ne[1]);
  const int cells = static_cast<int>(in.mask->ne[0]);
  const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
  const int head_tiles = (rows > 1) ? kMqaMrHeadTiles : kMqaHeadTiles;
  const int splits = MqaSplitKCount(nsm, owners, cells, D, head_tiles);

  const int* range_ptr = nullptr;
  if (scoped.bytes != 0) {
    auto* scoped_range = reinterpret_cast<int*>(static_cast<std::uintptr_t>(scoped.address));
    if (!scoped.ready) {
      const ggml_cuda_kernel_launch_params mask_launch(dim3(1U, static_cast<unsigned>(owners), 1U),
                                                       dim3(32U, 1U, 1U), 0, stream);
      const auto launch_range = [&]<int Columns>() {
        ggml_cuda_kernel_launch(llmp_fattn_owner::owner_mask_range<Columns>, mask_launch,
                                static_cast<const half2*>(in.mask->data), scoped_range, cells,
                                kGroup4SplitBatch,
                                static_cast<std::int64_t>(in.mask->nb[1] / sizeof(half2)),
                                static_cast<std::int64_t>(in.mask->nb[3] / sizeof(half2)));
      };
      if (rows == 1) {
        launch_range.template operator()<1>();
      } else if (rows == 2) {
        launch_range.template operator()<2>();
      } else if (rows == 3) {
        launch_range.template operator()<3>();
      } else {
        launch_range.template operator()<4>();
      }
      CUDA_CHECK(cudaGetLastError());
    }
    range_ptr = scoped_range;
  }

  ggml_cuda_pool_alloc<float> partial_o(ctx.pool());
  ggml_cuda_pool_alloc<float2> partial_ml(ctx.pool());
  if (splits > 1) {
    const std::size_t slots = static_cast<std::size_t>(owners) * static_cast<std::size_t>(rows) *
                              64U * static_cast<std::size_t>(splits);
    partial_o.alloc(slots * static_cast<std::size_t>(D));
    partial_ml.alloc(slots);
  }

  llmp_fattn_owner::OwnerRootBases<Bounded> bases{};
  bool k_eq_v = (in.k[0]->nb[1] == in.v[0]->nb[1]) && (in.k[0]->nb[2] == in.v[0]->nb[2]);
  for (std::size_t owner = 0; owner < in.owner_count; ++owner) {
    bases.k[owner] = static_cast<const char*>(in.k[owner]->data);
    bases.v[owner] = static_cast<const char*>(in.v[owner]->data);
    if (bases.k[owner] != bases.v[owner]) k_eq_v = false;
    if constexpr (Bounded) bases.cells[owner] = static_cast<int>(in.k[owner]->ne[1]);
  }
  const auto* k = in.k[0];
  const auto* v = in.v[0];
  const float* sinks_ptr =
      in.sinks != nullptr ? static_cast<const float*>(in.sinks->data) : nullptr;
  if constexpr (D == 512) {
    const auto launch_mma = [&]<int WarpGroups>() {
      const ggml_cuda_kernel_launch_params mma_params(
          dim3(static_cast<unsigned>(splits), static_cast<unsigned>(head_tiles),
               static_cast<unsigned>(owners)),
          dim3(32U, static_cast<unsigned>(WarpGroups * 4), 1U), 0, stream);
      if (k_eq_v) {
        ggml_cuda_kernel_launch(
            flash_attn_owner_mqa_splitk_mma_d512_f16<WarpGroups, true, Bounded>, mma_params,
            static_cast<const char*>(in.q->data), bases, static_cast<const char*>(in.mask->data),
            sinks_ptr, range_ptr, static_cast<float*>(in.output->data), partial_o.ptr,
            partial_ml.ptr, in.scale, splits, cells, rows, static_cast<std::int32_t>(in.q->nb[1]),
            static_cast<std::int32_t>(in.q->nb[2]), static_cast<std::int32_t>(in.q->nb[3]),
            static_cast<std::int32_t>(k->nb[1]), static_cast<std::int32_t>(v->nb[1]),
            static_cast<std::int32_t>(in.mask->nb[1]), static_cast<std::int32_t>(in.mask->nb[3]),
            static_cast<std::int32_t>(in.output->nb[1]),
            static_cast<std::int32_t>(in.output->nb[2]),
            static_cast<std::int32_t>(in.output->nb[3]));
      } else {
        ggml_cuda_kernel_launch(
            flash_attn_owner_mqa_splitk_mma_d512_f16<WarpGroups, false, Bounded>, mma_params,
            static_cast<const char*>(in.q->data), bases, static_cast<const char*>(in.mask->data),
            sinks_ptr, range_ptr, static_cast<float*>(in.output->data), partial_o.ptr,
            partial_ml.ptr, in.scale, splits, cells, rows, static_cast<std::int32_t>(in.q->nb[1]),
            static_cast<std::int32_t>(in.q->nb[2]), static_cast<std::int32_t>(in.q->nb[3]),
            static_cast<std::int32_t>(k->nb[1]), static_cast<std::int32_t>(v->nb[1]),
            static_cast<std::int32_t>(in.mask->nb[1]), static_cast<std::int32_t>(in.mask->nb[3]),
            static_cast<std::int32_t>(in.output->nb[1]),
            static_cast<std::int32_t>(in.output->nb[2]),
            static_cast<std::int32_t>(in.output->nb[3]));
      }
    };
    if (rows == 1) {
      launch_mma.template operator()<1>();
    } else {
      launch_mma.template operator()<2>();
    }
  } else {
    const ggml_cuda_kernel_launch_params splitk_params(
        dim3(static_cast<unsigned>(splits), static_cast<unsigned>(head_tiles),
             static_cast<unsigned>(owners)),
        dim3(32U, 8U, 1U), 0, stream);
    if (k_eq_v) {
      ggml_cuda_kernel_launch(
          flash_attn_owner_mqa_splitk_f16<D, true, Bounded>, splitk_params,
          static_cast<const char*>(in.q->data), bases, static_cast<const char*>(in.mask->data),
          sinks_ptr, range_ptr, static_cast<float*>(in.output->data), partial_o.ptr, partial_ml.ptr,
          in.scale, splits, cells, static_cast<std::int32_t>(in.q->nb[2]),
          static_cast<std::int32_t>(in.q->nb[3]), static_cast<std::int32_t>(k->nb[1]),
          static_cast<std::int32_t>(v->nb[1]), static_cast<std::int32_t>(in.mask->nb[3]),
          static_cast<std::int32_t>(in.output->nb[1]), static_cast<std::int32_t>(in.output->nb[3]));
    } else {
      ggml_cuda_kernel_launch(
          flash_attn_owner_mqa_splitk_f16<D, false, Bounded>, splitk_params,
          static_cast<const char*>(in.q->data), bases, static_cast<const char*>(in.mask->data),
          sinks_ptr, range_ptr, static_cast<float*>(in.output->data), partial_o.ptr, partial_ml.ptr,
          in.scale, splits, cells, static_cast<std::int32_t>(in.q->nb[2]),
          static_cast<std::int32_t>(in.q->nb[3]), static_cast<std::int32_t>(k->nb[1]),
          static_cast<std::int32_t>(v->nb[1]), static_cast<std::int32_t>(in.mask->nb[3]),
          static_cast<std::int32_t>(in.output->nb[1]), static_cast<std::int32_t>(in.output->nb[3]));
    }
  }
  CUDA_CHECK(cudaGetLastError());

  if (splits > 1) {
    const ggml_cuda_kernel_launch_params reduce_params(
        dim3(64U, static_cast<unsigned>(rows), static_cast<unsigned>(owners)),
        dim3(static_cast<unsigned>(D / 4), 1U, 1U), 0, stream);
    ggml_cuda_kernel_launch(flash_attn_owner_mqa_reduce_f16<D>, reduce_params, partial_o.ptr,
                            partial_ml.ptr, sinks_ptr, static_cast<float*>(in.output->data), splits,
                            rows, static_cast<std::int32_t>(in.output->nb[1]),
                            static_cast<std::int32_t>(in.output->nb[2]),
                            static_cast<std::int32_t>(in.output->nb[3]));
    CUDA_CHECK(cudaGetLastError());
  }
}

// High-bandwidth split-K FlashDecoding kernel for D=128 grouped decode
// (rows=1, softcap=0, no sinks, GQA divisible by 8, 4, or 2). Each warp owns
// one query head of the group. On SM80+ with 16-byte aligned K/V, Group == 8
// uses a 16 KiB double-buffered cp.async.cg SMEM tile cooperatively loaded
// across all 8 warps; other groups / fallback paths use zero shared memory and
// 100%-coalesced 8-byte uint2 __ldg loads (32 lanes x 8 B = 256 B = one full
// D=128 F16 K/V row).
inline constexpr int kD128SplitBatch = 32;
inline constexpr int kD128MaxSplits = 32;

inline int OwnerD128SplitKGroup(const FlashAttnOwners& in) {
  if (in.q->ne[0] != 128 || in.v[0]->ne[0] != 128 || in.q->ne[1] != 1 || in.logit_softcap != 0.0F ||
      in.sinks != nullptr) {
    return 0;
  }
  const std::int64_t kv_heads = in.k[0]->ne[2];
  if (kv_heads <= 0 || in.q->ne[2] % kv_heads != 0) return 0;
  if ((in.q->nb[2] & 7) != 0 || (in.q->nb[3] & 7) != 0 || (in.k[0]->nb[1] & 7) != 0 ||
      (in.k[0]->nb[2] & 7) != 0 || (in.v[0]->nb[1] & 7) != 0 || (in.v[0]->nb[2] & 7) != 0 ||
      (in.output->nb[1] & 7) != 0 || (in.output->nb[3] & 7) != 0) {
    return 0;
  }
  if ((reinterpret_cast<std::uintptr_t>(in.q->data) & 7U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(in.output->data) & 7U) != 0) {
    return 0;
  }
  for (std::size_t o = 0; o < in.owner_count; ++o) {
    if ((reinterpret_cast<std::uintptr_t>(in.k[o]->data) & 7U) != 0 ||
        (reinterpret_cast<std::uintptr_t>(in.v[o]->data) & 7U) != 0) {
      return 0;
    }
  }
  const std::int64_t ratio = in.q->ne[2] / kv_heads;
  if (ratio % 8 == 0) return 8;
  if (ratio % 4 == 0) return 4;
  if (ratio % 2 == 0) return 2;
  return 0;
}

inline int D128SplitKCount(int nsm, int kvheads, int gqa_tiles, int owners, int cells, int group) {
  const int tiles = kvheads * gqa_tiles * owners;
  const int blocks_per_sm = group == 2 ? 6 : 4;
  const int target = nsm * blocks_per_sm;
  const int by_cells = std::max(1, cells / kD128SplitBatch);
  return std::clamp(target / std::max(1, tiles), 1, std::min(kD128MaxSplits, by_cells));
}

template <int Group, bool Bounded>
__global__ void __launch_bounds__(32 * Group) flash_attn_owner_d128_splitk_f16(
    const char* q_ptr, llmp_fattn_owner::OwnerRootBases<Bounded> bases, const char* mask_ptr,
    const int* range_ptr, float* dst_ptr, float* partial_o, float2* partial_ml, float scale,
    int gqa, int gqa_tiles, int kvheads, int splits, int cells, std::int32_t q_nb2,
    std::int32_t q_nb3, std::int32_t k_nb1, std::int32_t k_nb2, std::int32_t v_nb1,
    std::int32_t v_nb2, std::int32_t mask_nb3, std::int32_t dst_nb1, std::int32_t dst_nb3) {
  constexpr int kHalf2PerRow = 64;  // D / 2 = 128 / 2
  ggml_cuda_pdl_sync();
  const int split_id = static_cast<int>(blockIdx.x);
  const int tile_y = static_cast<int>(blockIdx.y);
  const int kv_head = tile_y / gqa_tiles;
  const int gqa_tile = tile_y % gqa_tiles;
  const int owner = static_cast<int>(blockIdx.z);
  const int lane = static_cast<int>(threadIdx.x);
  const int h = static_cast<int>(threadIdx.y);  // 0..Group-1

  const int actual_cells = [&]() {
    if constexpr (Bounded) {
      const int bc = (owner == 0)   ? bases.cells[0]
                     : (owner == 1) ? bases.cells[1]
                     : (owner == 2) ? bases.cells[2]
                                    : bases.cells[3];
      return min(cells, bc);
    } else {
      return cells;
    }
  }();

  const half* mask_row =
      reinterpret_cast<const half*>(mask_ptr + (static_cast<std::int64_t>(owner) * mask_nb3));
  const half2* mask_h2 = reinterpret_cast<const half2*>(mask_row);

  int c_begin = 0;
  int c_end = actual_cells;
  if (range_ptr != nullptr) {
    // Plain load (not __ldg) so NVCC never hoists LDG.E.CONSTANT ahead of
    // ggml_cuda_pdl_sync() (RE-069, tools/pdl_audit.py).
    const int packed = range_ptr[owner];
    c_begin = llmp_fattn_owner::OwnerRangeStart(packed) * kD128SplitBatch;
    c_end = min(llmp_fattn_owner::OwnerRangeEnd(packed) * kD128SplitBatch, actual_cells);
    if (c_begin > c_end) c_begin = c_end;
  } else {
    const int granules = (actual_cells + kD128SplitBatch - 1) / kD128SplitBatch;
    const auto granule_live = [&](int g0) -> unsigned {
      const int g = g0 + lane;
      int any = 0;
      if (g < granules) {
        const int c0 = g * kD128SplitBatch;
        const int lim = min(actual_cells - c0, kD128SplitBatch);
        const int h2_count = lim >> 1;
        for (int j = 0; j < h2_count && !any; ++j) {
          const float2 mv = __half22float2(mask_h2[(c0 >> 1) + j]);
          any |= !(isinf(mv.x) && isinf(mv.y));
        }
        if (!any && (lim & 1) != 0) {
          any = !isinf(__half2float(mask_row[c0 + lim - 1]));
        }
      }
      return __ballot_sync(0xFFFFFFFFU, any);
    };
    int g_start = granules;
    for (int g0 = 0; g0 < granules; g0 += 32) {
      if (const unsigned bm = granule_live(g0)) {
        g_start = g0 + __ffs(bm) - 1;
        break;
      }
    }
    int g_end = 0;
    if (g_start < granules) {
      for (int g0 = ((granules - 1) / 32) * 32; g0 >= 0; g0 -= 32) {
        if (const unsigned bm = granule_live(g0)) {
          g_end = g0 + 32 - __clz(bm);
          break;
        }
      }
    }
    c_begin = g_start * kD128SplitBatch;
    c_end = min(g_end * kD128SplitBatch, actual_cells);
  }

  const int total_vis = max(0, c_end - c_begin);
  const int vis_tiles = (total_vis + 15) / 16;
  const int my_begin = min(c_end, c_begin + (((vis_tiles * split_id) / splits) * 16));
  const int my_end = min(c_end, c_begin + (((vis_tiles * (split_id + 1)) / splits) * 16));

  constexpr float kLog2E = 1.44269504088896340736f;
  const float effective_scale = scale * kLog2E;
  const int q_head = (kv_head * gqa) + (gqa_tile * Group) + h;
  const float2* q_row =
      reinterpret_cast<const float2*>(q_ptr + (static_cast<std::int64_t>(owner) * q_nb3) +
                                      (static_cast<std::int64_t>(q_head) * q_nb2));
  float2 q_reg[2];
  {
    const float2 q0 = q_row[lane * 2];
    const float2 q1 = q_row[(lane * 2) + 1];
    q_reg[0] = make_float2(q0.x * effective_scale, q0.y * effective_scale);
    q_reg[1] = make_float2(q1.x * effective_scale, q1.y * effective_scale);
  }

  float2 o_reg[2] = {make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)};
  float m = -INFINITY;
  float l = 0.0f;

  const char* k_base = (owner == 0)   ? bases.k[0]
                       : (owner == 1) ? bases.k[1]
                       : (owner == 2) ? bases.k[2]
                                      : bases.k[3];
  const char* v_base = (owner == 0)   ? bases.v[0]
                       : (owner == 1) ? bases.v[1]
                       : (owner == 2) ? bases.v[2]
                                      : bases.v[3];
  const char* k_head = k_base + (static_cast<std::int64_t>(kv_head) * k_nb2);
  const char* v_head = v_base + (static_cast<std::int64_t>(kv_head) * v_nb2);

  auto dot_uint2 = [&](uint2 kv) -> float {
    half2 h2[2];
    memcpy(h2, &kv, 8);
    const float2 f0 = __half22float2(h2[0]);
    const float2 f1 = __half22float2(h2[1]);
    float dot = fmaf(q_reg[0].x, f0.x, 0.0f);
    dot = fmaf(q_reg[0].y, f0.y, dot);
    dot = fmaf(q_reg[1].x, f1.x, dot);
    dot = fmaf(q_reg[1].y, f1.y, dot);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset);
    }
    return dot;
  };

  auto acc_v = [&](uint2 vv, float p, float alpha) {
    half2 h2[2];
    memcpy(h2, &vv, 8);
    const float2 f0 = __half22float2(h2[0]);
    const float2 f1 = __half22float2(h2[1]);
    o_reg[0].x = fmaf(p, f0.x, o_reg[0].x * alpha);
    o_reg[0].y = fmaf(p, f0.y, o_reg[0].y * alpha);
    o_reg[1].x = fmaf(p, f1.x, o_reg[1].x * alpha);
    o_reg[1].y = fmaf(p, f1.y, o_reg[1].y * alpha);
  };

  auto step_one = [&](int idx) {
    const float m_val = __half2float(mask_row[idx]);
    if (m_val == -INFINITY) return;
    const auto* k_src =
        reinterpret_cast<const uint2*>(k_head + (static_cast<std::int64_t>(idx) * k_nb1));
    const auto* v_src =
        reinterpret_cast<const uint2*>(v_head + (static_cast<std::int64_t>(idx) * v_nb1));
    const uint2 k_cur = k_src[lane];
    const uint2 v_cur = v_src[lane];
    const float score = dot_uint2(k_cur) + (m_val * kLog2E);
    const float m_new = (isnan(m) || isnan(score)) ? NAN : fmaxf(m, score);
    const float alpha = (m == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(m - m_new);
    const float p = (score == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(score - m_new);
    m = m_new;
    l = fmaf(l, alpha, p);
    acc_v(v_cur, p, alpha);
  };

  const bool mask_aligned8 = (reinterpret_cast<std::uintptr_t>(mask_row) & 7U) == 0U;
  bool ran_smem = false;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (Group == 8) {
    const bool kv_aligned16 =
        ((reinterpret_cast<std::uintptr_t>(k_head) | reinterpret_cast<std::uintptr_t>(v_head) |
          static_cast<std::uintptr_t>(k_nb1) | static_cast<std::uintptr_t>(v_nb1)) &
         15U) == 0U;
    if (kv_aligned16) {
      ran_smem = true;
      // Double-buffered 16-token cp.async.cg SMEM tile: all 8 warps cooperatively
      // load K and V once (16 bytes/thread) instead of 8x redundant __ldg traffic,
      // overlapping global DRAM fetches for stage st^1 with compute on stage st.
      constexpr int kTile = 16;
      __shared__ __align__(16) std::uint8_t smem_kv[2][2][kTile][256];
      const int tid = (h << 5) | lane;
      const int copy_tok = tid >> 4;
      const int copy_byte = (tid & 15) << 4;
      const auto issue_stage = [&](int stage, int tok_base) {
        const int t_idx = tok_base + copy_tok;
        if (t_idx < my_end) {
          const std::uint32_t dst_k = static_cast<std::uint32_t>(
              __cvta_generic_to_shared(&smem_kv[stage][0][copy_tok][copy_byte]));
          const std::uint32_t dst_v = static_cast<std::uint32_t>(
              __cvta_generic_to_shared(&smem_kv[stage][1][copy_tok][copy_byte]));
          const char* src_k = k_head + (static_cast<std::int64_t>(t_idx) * k_nb1) + copy_byte;
          const char* src_v = v_head + (static_cast<std::int64_t>(t_idx) * v_nb1) + copy_byte;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                       :
                       : "r"(dst_k), "l"(src_k)
                       : "memory");
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                       :
                       : "r"(dst_v), "l"(src_v)
                       : "memory");
        }
        asm volatile("cp.async.commit_group;\n" : : : "memory");
      };
      if (my_begin < my_end) {
        issue_stage(0, my_begin);
      }
      int st = 0;
      for (int c = my_begin; c < my_end; c += kTile, st ^= 1) {
        const bool has_next = (c + kTile) < my_end;
        if (has_next) {
          issue_stage(st ^ 1, c + kTile);
          asm volatile("cp.async.wait_group 1;\n" : : : "memory");
        } else {
          asm volatile("cp.async.wait_group 0;\n" : : : "memory");
        }
        __syncthreads();
        const int n_tok = min(kTile, my_end - c);
        bool all_zero = false;
        if (n_tok == kTile && mask_aligned8 && (c & 3) == 0) {
          const auto* mp = reinterpret_cast<const std::uint64_t*>(mask_row + c);
          all_zero = (mp[0] | mp[1] | mp[2] | mp[3]) == 0ULL;
        }
        if (all_zero) {
#pragma unroll 1
          for (int g4 = 0; g4 < kTile; g4 += 4) {
            float scores[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              const uint2 kv = *reinterpret_cast<const uint2*>(smem_kv[st][0][g4 + u] + (lane * 8));
              scores[u] = dot_uint2(kv);
            }
            float m4 = -INFINITY;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              m4 = (isnan(m4) || isnan(scores[u])) ? NAN : fmaxf(m4, scores[u]);
            }
            const float m_new = (isnan(m) || isnan(m4)) ? NAN : fmaxf(m, m4);
            const float alpha = (m == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(m - m_new);
            o_reg[0].x *= alpha;
            o_reg[0].y *= alpha;
            o_reg[1].x *= alpha;
            o_reg[1].y *= alpha;
            l *= alpha;
            m = m_new;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              const float score = scores[u];
              const float p =
                  (score == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(score - m_new);
              l += p;
              const uint2 vv = *reinterpret_cast<const uint2*>(smem_kv[st][1][g4 + u] + (lane * 8));
              acc_v(vv, p, 1.0f);
            }
          }
        } else {
          for (int u = 0; u < n_tok; ++u) {
            const float m_val = __half2float(mask_row[c + u]);
            if (m_val == -INFINITY) continue;
            const uint2 kv = *reinterpret_cast<const uint2*>(smem_kv[st][0][u] + (lane * 8));
            const uint2 vv = *reinterpret_cast<const uint2*>(smem_kv[st][1][u] + (lane * 8));
            const float score = dot_uint2(kv) + (m_val * kLog2E);
            const float m_new = (isnan(m) || isnan(score)) ? NAN : fmaxf(m, score);
            const float alpha = (m == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(m - m_new);
            const float p =
                (score == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(score - m_new);
            m = m_new;
            l = fmaf(l, alpha, p);
            acc_v(vv, p, alpha);
          }
        }
        __syncthreads();
      }
    }
  }
#endif
  if (!ran_smem) {
    int c = my_begin;
    while (c < my_end && (c & 3) != 0) {
      step_one(c);
      ++c;
    }
    for (; c + 3 < my_end; c += 4) {
      if (mask_aligned8 && *reinterpret_cast<const std::uint64_t*>(mask_row + c) == 0ULL) {
        // Branchless all-zero mask fast path: overlap all 4 K and 4 V loads
        // before dot_uint2 so K and V DRAM latencies hide behind one round-trip.
        uint2 k_buf[4];
        uint2 v_buf[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const auto* k_src =
              reinterpret_cast<const uint2*>(k_head + (static_cast<std::int64_t>(c + u) * k_nb1));
          k_buf[u] = k_src[lane];
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const auto* v_src =
              reinterpret_cast<const uint2*>(v_head + (static_cast<std::int64_t>(c + u) * v_nb1));
          v_buf[u] = v_src[lane];
        }
        float scores[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          scores[u] = dot_uint2(k_buf[u]);
        }
        float m4 = -INFINITY;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          m4 = (isnan(m4) || isnan(scores[u])) ? NAN : fmaxf(m4, scores[u]);
        }
        const float m_new = (isnan(m) || isnan(m4)) ? NAN : fmaxf(m, m4);
        const float alpha = (m == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(m - m_new);
        o_reg[0].x *= alpha;
        o_reg[0].y *= alpha;
        o_reg[1].x *= alpha;
        o_reg[1].y *= alpha;
        l *= alpha;
        m = m_new;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const float score = scores[u];
          const float p = (score == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(score - m_new);
          l += p;
          acc_v(v_buf[u], p, 1.0f);
        }
        continue;
      }

      float mv[4];
      bool any = false;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        mv[u] = __half2float(mask_row[c + u]);
        any = any || (mv[u] != -INFINITY);
      }
      if (!any) continue;

      uint2 k_buf[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (mv[u] != -INFINITY) {
          const auto* k_src =
              reinterpret_cast<const uint2*>(k_head + (static_cast<std::int64_t>(c + u) * k_nb1));
          k_buf[u] = k_src[lane];
        }
      }
      float scores[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        scores[u] = (mv[u] != -INFINITY) ? (dot_uint2(k_buf[u]) + (mv[u] * kLog2E)) : -INFINITY;
      }
      uint2 v_buf[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (mv[u] != -INFINITY) {
          const auto* v_src =
              reinterpret_cast<const uint2*>(v_head + (static_cast<std::int64_t>(c + u) * v_nb1));
          v_buf[u] = v_src[lane];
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
      const float alpha = (m == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(m - m_new);
      o_reg[0].x *= alpha;
      o_reg[0].y *= alpha;
      o_reg[1].x *= alpha;
      o_reg[1].y *= alpha;
      l *= alpha;
      m = m_new;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (mv[u] == -INFINITY) continue;
        const float score = scores[u];
        const float p = (score == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(score - m_new);
        l += p;
        acc_v(v_buf[u], p, 1.0f);
      }
    }
    for (; c < my_end; ++c) {
      step_one(c);
    }
  }

  if (splits == 1) {
    ggml_cuda_pdl_lc();
    const bool bad = isnan(m) || isnan(l);
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float2* out = reinterpret_cast<float2*>(reinterpret_cast<char*>(dst_ptr) +
                                            (static_cast<std::int64_t>(owner) * dst_nb3) +
                                            (static_cast<std::int64_t>(q_head) * dst_nb1));
    out[lane * 2] =
        bad ? make_float2(NAN, NAN) : make_float2(o_reg[0].x * inv_l, o_reg[0].y * inv_l);
    out[(lane * 2) + 1] =
        bad ? make_float2(NAN, NAN) : make_float2(o_reg[1].x * inv_l, o_reg[1].y * inv_l);
    return;
  }

  ggml_cuda_pdl_lc();
  const std::size_t tiles_per_owner =
      static_cast<std::size_t>(kvheads) * static_cast<std::size_t>(gqa_tiles);
  const std::size_t slot =
      ((static_cast<std::size_t>(owner) * tiles_per_owner + static_cast<std::size_t>(tile_y)) *
           static_cast<std::size_t>(Group) +
       static_cast<std::size_t>(h)) *
          static_cast<std::size_t>(splits) +
      static_cast<std::size_t>(split_id);
  if (lane == 0) partial_ml[slot] = make_float2(m, l);
  float2* o_dst = reinterpret_cast<float2*>(partial_o) + (slot * kHalf2PerRow);
  o_dst[lane * 2] = o_reg[0];
  o_dst[(lane * 2) + 1] = o_reg[1];
}

template <int Group>
__global__ void __launch_bounds__(64)
    flash_attn_owner_d128_reduce_f16(const float* partial_o, const float2* partial_ml,
                                     float* dst_ptr, int gqa, int gqa_tiles, int kvheads,
                                     int splits, std::int32_t dst_nb1, std::int32_t dst_nb3) {
  constexpr int kHalf2PerRow = 64;
  ggml_cuda_pdl_sync();
  const int h = static_cast<int>(blockIdx.x);
  const int tile_y = static_cast<int>(blockIdx.y);
  const int kv_head = tile_y / gqa_tiles;
  const int gqa_tile = tile_y % gqa_tiles;
  const int owner = static_cast<int>(blockIdx.z);
  const int d2 = static_cast<int>(threadIdx.x);

  const std::size_t tiles_per_owner =
      static_cast<std::size_t>(kvheads) * static_cast<std::size_t>(gqa_tiles);
  const std::size_t base_slot =
      ((static_cast<std::size_t>(owner) * tiles_per_owner + static_cast<std::size_t>(tile_y)) *
           static_cast<std::size_t>(Group) +
       static_cast<std::size_t>(h)) *
      static_cast<std::size_t>(splits);

  float m_max = -INFINITY;
  for (int s = 0; s < splits; ++s) {
    const float2 ml = partial_ml[base_slot + static_cast<std::size_t>(s)];
    if (ml.y > 0.0f || isnan(ml.x) || isnan(ml.y)) {
      m_max = (isnan(m_max) || isnan(ml.x) || isnan(ml.y)) ? NAN : fmaxf(m_max, ml.x);
    }
  }

  float l_sum = 0.0f;
  float2 o_sum = make_float2(0.0f, 0.0f);
  const float2* o_base = reinterpret_cast<const float2*>(partial_o) + (base_slot * kHalf2PerRow);
  for (int s = 0; s < splits; ++s) {
    const float2 ml = partial_ml[base_slot + static_cast<std::size_t>(s)];
    if (ml.y > 0.0f) {
      const float w = (ml.x == -INFINITY && m_max == -INFINITY) ? 0.0f : exp2f(ml.x - m_max);
      l_sum = fmaf(ml.y, w, l_sum);
      const float2 ov = o_base[(static_cast<std::size_t>(s) * kHalf2PerRow) + d2];
      o_sum.x = fmaf(ov.x, w, o_sum.x);
      o_sum.y = fmaf(ov.y, w, o_sum.y);
    }
  }
  const bool bad = isnan(m_max) || isnan(l_sum);
  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  const int q_head = (kv_head * gqa) + (gqa_tile * Group) + h;
  float2* out = reinterpret_cast<float2*>(reinterpret_cast<char*>(dst_ptr) +
                                          (static_cast<std::int64_t>(owner) * dst_nb3) +
                                          (static_cast<std::int64_t>(q_head) * dst_nb1));
  out[d2] = bad ? make_float2(NAN, NAN) : make_float2(o_sum.x * inv_l, o_sum.y * inv_l);
  ggml_cuda_pdl_lc();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // Discard read-once split-K partial_o lines from L2 without DRAM writeback so
  // the following projection (e.g. o_proj) does not stall evicting dirty partials.
  __syncthreads();
  if (((d2 & 15) == 0) && ((reinterpret_cast<std::uintptr_t>(partial_o) & 127U) == 0U)) {
    for (int s = 0; s < splits; ++s) {
      const void* line = o_base + (static_cast<std::size_t>(s) * kHalf2PerRow) + d2;
      asm volatile("discard.global.L2 [%0], 128;" : : "l"(line) : "memory");
    }
  }
#endif
}

template <int Group, bool Bounded>
void QueueD128SplitK(ggml_backend_cuda_context& ctx, const FlashAttnOwners& in,
                     LaunchContext::Scoped scoped) {
  auto stream = ctx.stream();
  const int heads = static_cast<int>(in.q->ne[2]);
  const int kvheads = static_cast<int>(in.k[0]->ne[2]);
  const int gqa = heads / kvheads;
  const int gqa_tiles = gqa / Group;
  const int owners = static_cast<int>(in.owner_count);
  const int cells = static_cast<int>(in.mask->ne[0]);
  const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
  const int splits = D128SplitKCount(nsm, kvheads, gqa_tiles, owners, cells, Group);

  const int* range_ptr = nullptr;
  if (scoped.bytes != 0) {
    auto* scoped_range = reinterpret_cast<int*>(static_cast<std::uintptr_t>(scoped.address));
    if (!scoped.ready) {
      const ggml_cuda_kernel_launch_params mask_launch(dim3(1U, static_cast<unsigned>(owners), 1U),
                                                       dim3(32U, 1U, 1U), 0, stream);
      ggml_cuda_kernel_launch(llmp_fattn_owner::owner_mask_range<1>, mask_launch,
                              static_cast<const half2*>(in.mask->data), scoped_range, cells,
                              kD128SplitBatch,
                              static_cast<std::int64_t>(in.mask->nb[1] / sizeof(half2)),
                              static_cast<std::int64_t>(in.mask->nb[3] / sizeof(half2)));
      CUDA_CHECK(cudaGetLastError());
    }
    range_ptr = scoped_range;
  }

  ggml_cuda_pool_alloc<float> partial_o(ctx.pool());
  ggml_cuda_pool_alloc<float2> partial_ml(ctx.pool());
  if (splits > 1) {
    const std::size_t slots = static_cast<std::size_t>(owners) * static_cast<std::size_t>(kvheads) *
                              static_cast<std::size_t>(gqa_tiles) *
                              static_cast<std::size_t>(Group) * static_cast<std::size_t>(splits);
    partial_o.alloc(slots * 128U);
    partial_ml.alloc(slots);
  }

  llmp_fattn_owner::OwnerRootBases<Bounded> bases{};
  for (std::size_t owner = 0; owner < in.owner_count; ++owner) {
    bases.k[owner] = static_cast<const char*>(in.k[owner]->data);
    bases.v[owner] = static_cast<const char*>(in.v[owner]->data);
    if constexpr (Bounded) bases.cells[owner] = static_cast<int>(in.k[owner]->ne[1]);
  }
  const auto* k = in.k[0];
  const auto* v = in.v[0];
  const unsigned tiles_y = static_cast<unsigned>(kvheads * gqa_tiles);
  const ggml_cuda_kernel_launch_params splitk_params(
      dim3(static_cast<unsigned>(splits), tiles_y, static_cast<unsigned>(owners)),
      dim3(32U, static_cast<unsigned>(Group), 1U), 0, stream);
  ggml_cuda_kernel_launch(
      flash_attn_owner_d128_splitk_f16<Group, Bounded>, splitk_params,
      static_cast<const char*>(in.q->data), bases, static_cast<const char*>(in.mask->data),
      range_ptr, static_cast<float*>(in.output->data), partial_o.ptr, partial_ml.ptr, in.scale, gqa,
      gqa_tiles, kvheads, splits, cells, static_cast<std::int32_t>(in.q->nb[2]),
      static_cast<std::int32_t>(in.q->nb[3]), static_cast<std::int32_t>(k->nb[1]),
      static_cast<std::int32_t>(k->nb[2]), static_cast<std::int32_t>(v->nb[1]),
      static_cast<std::int32_t>(v->nb[2]), static_cast<std::int32_t>(in.mask->nb[3]),
      static_cast<std::int32_t>(in.output->nb[1]), static_cast<std::int32_t>(in.output->nb[3]));
  CUDA_CHECK(cudaGetLastError());

  if (splits > 1) {
    const ggml_cuda_kernel_launch_params reduce_params(
        dim3(static_cast<unsigned>(Group), tiles_y, static_cast<unsigned>(owners)),
        dim3(64U, 1U, 1U), 0, stream);
    ggml_cuda_kernel_launch(flash_attn_owner_d128_reduce_f16<Group>, reduce_params, partial_o.ptr,
                            partial_ml.ptr, static_cast<float*>(in.output->data), gqa, gqa_tiles,
                            kvheads, splits, static_cast<std::int32_t>(in.output->nb[1]),
                            static_cast<std::int32_t>(in.output->nb[3]));
    CUDA_CHECK(cudaGetLastError());
  }
}

// High-bandwidth split-K FlashDecoding kernel for D=64 grouped decode
// (rows=1, softcap=0, no sinks, GQA divisible by 8, 4, or 2). Each warp owns
// one query head of the group and issues 100%-coalesced 4-byte uint32_t
// (half2) loads (32 lanes x 4 B = 128 B = one full D=64 F16 K/V row = one
// cache line), with zero shared memory and zero register spills.
inline constexpr int kD64MaskGranule = 32;
inline constexpr int kD64MaxSplits = 32;

inline int OwnerD64SplitKGroup(const FlashAttnOwners& in) {
  if (in.q->ne[0] != 64 || in.v[0]->ne[0] != 64 || in.q->ne[1] != 1 || in.logit_softcap != 0.0F ||
      in.sinks != nullptr) {
    return 0;
  }
  const std::int64_t kv_heads = in.k[0]->ne[2];
  if (kv_heads <= 0 || in.q->ne[2] % kv_heads != 0) return 0;
  if ((in.q->nb[2] & 7) != 0 || (in.q->nb[3] & 7) != 0 || (in.k[0]->nb[1] & 3) != 0 ||
      (in.k[0]->nb[2] & 3) != 0 || (in.v[0]->nb[1] & 3) != 0 || (in.v[0]->nb[2] & 3) != 0 ||
      (in.output->nb[1] & 7) != 0 || (in.output->nb[3] & 7) != 0) {
    return 0;
  }
  if ((reinterpret_cast<std::uintptr_t>(in.q->data) & 7U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(in.output->data) & 7U) != 0) {
    return 0;
  }
  for (std::size_t o = 0; o < in.owner_count; ++o) {
    if ((reinterpret_cast<std::uintptr_t>(in.k[o]->data) & 3U) != 0 ||
        (reinterpret_cast<std::uintptr_t>(in.v[o]->data) & 3U) != 0) {
      return 0;
    }
  }
  const std::int64_t ratio = in.q->ne[2] / kv_heads;
  if (ratio % 8 == 0) return 8;
  if (ratio % 4 == 0) return 4;
  if (ratio % 2 == 0) return 2;
  return 0;
}

inline int D64SplitKCount(int nsm, int kvheads, int gqa_tiles, int owners, int cells, int group) {
  const int tiles = kvheads * gqa_tiles * owners;
  const int blocks_per_sm = group == 2 ? 6 : 4;
  const int target = nsm * blocks_per_sm;
  const int by_cells = std::max(1, cells / kD64MaskGranule);
  return std::clamp(target / std::max(1, tiles), 1, std::min(kD64MaxSplits, by_cells));
}

template <int Group, bool Bounded>
__global__ void __launch_bounds__(32 * Group, 2) flash_attn_owner_d64_splitk_f16(
    const char* q_ptr, llmp_fattn_owner::OwnerRootBases<Bounded> bases, const char* mask_ptr,
    const int* range_ptr, float* dst_ptr, float* partial_o, float2* partial_ml, float scale,
    int gqa, int gqa_tiles, int kvheads, int splits, int cells, std::int32_t q_nb2,
    std::int32_t q_nb3, std::int32_t k_nb1, std::int32_t k_nb2, std::int32_t v_nb1,
    std::int32_t v_nb2, std::int32_t mask_nb3, std::int32_t dst_nb1, std::int32_t dst_nb3) {
  constexpr int kHalf2PerRow = 32;  // D / 2 = 64 / 2
  ggml_cuda_pdl_sync();
  const int split_id = static_cast<int>(blockIdx.x);
  const int tile_y = static_cast<int>(blockIdx.y);
  const int kv_head = tile_y / gqa_tiles;
  const int gqa_tile = tile_y % gqa_tiles;
  const int owner = static_cast<int>(blockIdx.z);
  const int lane = static_cast<int>(threadIdx.x);
  const int h = static_cast<int>(threadIdx.y);  // 0..Group-1

  const int actual_cells = [&]() {
    if constexpr (Bounded) {
      const int bc = (owner == 0)   ? bases.cells[0]
                     : (owner == 1) ? bases.cells[1]
                     : (owner == 2) ? bases.cells[2]
                                    : bases.cells[3];
      return min(cells, bc);
    } else {
      return cells;
    }
  }();

  const half* mask_row =
      reinterpret_cast<const half*>(mask_ptr + (static_cast<std::int64_t>(owner) * mask_nb3));
  const half2* mask_h2 = reinterpret_cast<const half2*>(mask_row);

  int c_begin = 0;
  int c_end = actual_cells;
  if (range_ptr != nullptr) {
    // Plain load (not __ldg) so NVCC never hoists LDG.E.CONSTANT ahead of
    // ggml_cuda_pdl_sync() (RE-069, tools/pdl_audit.py).
    const int packed = range_ptr[owner];
    c_begin = llmp_fattn_owner::OwnerRangeStart(packed) * kD64MaskGranule;
    c_end = min(llmp_fattn_owner::OwnerRangeEnd(packed) * kD64MaskGranule, actual_cells);
    if (c_begin > c_end) c_begin = c_end;
  } else {
    const int granules = (actual_cells + kD64MaskGranule - 1) / kD64MaskGranule;
    const auto granule_live = [&](int g0) -> unsigned {
      const int g = g0 + lane;
      int any = 0;
      if (g < granules) {
        const int c0 = g * kD64MaskGranule;
        const int lim = min(actual_cells - c0, kD64MaskGranule);
        const int h2_count = lim >> 1;
        for (int j = 0; j < h2_count && !any; ++j) {
          const float2 mv = __half22float2(mask_h2[(c0 >> 1) + j]);
          any |= !(isinf(mv.x) && isinf(mv.y));
        }
        if (!any && (lim & 1) != 0) {
          any = !isinf(__half2float(mask_row[c0 + lim - 1]));
        }
      }
      return __ballot_sync(0xFFFFFFFFU, any);
    };
    int g_start = granules;
    for (int g0 = 0; g0 < granules; g0 += 32) {
      if (const unsigned bm = granule_live(g0)) {
        g_start = g0 + __ffs(bm) - 1;
        break;
      }
    }
    int g_end = 0;
    if (g_start < granules) {
      for (int g0 = ((granules - 1) / 32) * 32; g0 >= 0; g0 -= 32) {
        if (const unsigned bm = granule_live(g0)) {
          g_end = g0 + 32 - __clz(bm);
          break;
        }
      }
    }
    c_begin = g_start * kD64MaskGranule;
    c_end = min(g_end * kD64MaskGranule, actual_cells);
  }

  const int total_vis = max(0, c_end - c_begin);
  const int vis_tiles = (total_vis + 15) / 16;
  const int my_begin = min(c_end, c_begin + (((vis_tiles * split_id) / splits) * 16));
  const int my_end = min(c_end, c_begin + (((vis_tiles * (split_id + 1)) / splits) * 16));

  constexpr float kLog2E = 1.44269504088896340736f;
  const float effective_scale = scale * kLog2E;
  const int q_head = (kv_head * gqa) + (gqa_tile * Group) + h;
  const float2* q_row =
      reinterpret_cast<const float2*>(q_ptr + (static_cast<std::int64_t>(owner) * q_nb3) +
                                      (static_cast<std::int64_t>(q_head) * q_nb2));
  const float2 q0 = q_row[lane];
  const float2 q_reg = make_float2(q0.x * effective_scale, q0.y * effective_scale);

  float2 o_reg = make_float2(0.0f, 0.0f);
  float m = -INFINITY;
  float l = 0.0f;

  const char* k_base = (owner == 0)   ? bases.k[0]
                       : (owner == 1) ? bases.k[1]
                       : (owner == 2) ? bases.k[2]
                                      : bases.k[3];
  const char* v_base = (owner == 0)   ? bases.v[0]
                       : (owner == 1) ? bases.v[1]
                       : (owner == 2) ? bases.v[2]
                                      : bases.v[3];
  const char* k_head = k_base + (static_cast<std::int64_t>(kv_head) * k_nb2);
  const char* v_head = v_base + (static_cast<std::int64_t>(kv_head) * v_nb2);

  auto dot_u32 = [&](std::uint32_t kv) -> float {
    half2 h2;
    memcpy(&h2, &kv, 4);
    const float2 f0 = __half22float2(h2);
    float dot = fmaf(q_reg.x, f0.x, q_reg.y * f0.y);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset);
    }
    return dot;
  };

  auto acc_v = [&](std::uint32_t vv, float p, float alpha) {
    half2 h2;
    memcpy(&h2, &vv, 4);
    const float2 f0 = __half22float2(h2);
    o_reg.x = fmaf(p, f0.x, o_reg.x * alpha);
    o_reg.y = fmaf(p, f0.y, o_reg.y * alpha);
  };

  auto step_one = [&](int idx) {
    const float m_val = __half2float(mask_row[idx]);
    if (m_val == -INFINITY) return;
    const auto* k_src =
        reinterpret_cast<const std::uint32_t*>(k_head + (static_cast<std::int64_t>(idx) * k_nb1));
    const auto* v_src =
        reinterpret_cast<const std::uint32_t*>(v_head + (static_cast<std::int64_t>(idx) * v_nb1));
    const std::uint32_t k_cur = k_src[lane];
    const std::uint32_t v_cur = v_src[lane];
    const float score = dot_u32(k_cur) + (m_val * kLog2E);
    const float m_new = (isnan(m) || isnan(score)) ? NAN : fmaxf(m, score);
    const float alpha = (m == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(m - m_new);
    const float p = (score == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(score - m_new);
    m = m_new;
    l = fmaf(l, alpha, p);
    acc_v(v_cur, p, alpha);
  };

  const bool mask_aligned8 = (reinterpret_cast<std::uintptr_t>(mask_row) & 7U) == 0U;
  int c = my_begin;
  while (c < my_end && (c & 3) != 0) {
    step_one(c);
    ++c;
  }
  for (; c + 3 < my_end; c += 4) {
    if (mask_aligned8 && *reinterpret_cast<const std::uint64_t*>(mask_row + c) == 0ULL) {
      std::uint32_t k_buf[4];
      std::uint32_t v_buf[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const auto* k_src = reinterpret_cast<const std::uint32_t*>(
            k_head + (static_cast<std::int64_t>(c + u) * k_nb1));
        k_buf[u] = k_src[lane];
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const auto* v_src = reinterpret_cast<const std::uint32_t*>(
            v_head + (static_cast<std::int64_t>(c + u) * v_nb1));
        v_buf[u] = v_src[lane];
      }
      float scores[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        scores[u] = dot_u32(k_buf[u]);
      }
      float m4 = -INFINITY;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        m4 = (isnan(m4) || isnan(scores[u])) ? NAN : fmaxf(m4, scores[u]);
      }
      const float m_new = (isnan(m) || isnan(m4)) ? NAN : fmaxf(m, m4);
      const float alpha = (m == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(m - m_new);
      o_reg.x *= alpha;
      o_reg.y *= alpha;
      l *= alpha;
      m = m_new;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float score = scores[u];
        const float p = (score == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(score - m_new);
        l += p;
        acc_v(v_buf[u], p, 1.0f);
      }
      continue;
    }

    float mv[4];
    bool any = false;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      mv[u] = __half2float(mask_row[c + u]);
      any = any || (mv[u] != -INFINITY);
    }
    if (!any) continue;

    std::uint32_t k_buf[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (mv[u] != -INFINITY) {
        const auto* k_src = reinterpret_cast<const std::uint32_t*>(
            k_head + (static_cast<std::int64_t>(c + u) * k_nb1));
        k_buf[u] = k_src[lane];
      }
    }
    float scores[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      scores[u] = (mv[u] != -INFINITY) ? (dot_u32(k_buf[u]) + (mv[u] * kLog2E)) : -INFINITY;
    }
    std::uint32_t v_buf[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (mv[u] != -INFINITY) {
        const auto* v_src = reinterpret_cast<const std::uint32_t*>(
            v_head + (static_cast<std::int64_t>(c + u) * v_nb1));
        v_buf[u] = v_src[lane];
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
    const float alpha = (m == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(m - m_new);
    o_reg.x *= alpha;
    o_reg.y *= alpha;
    l *= alpha;
    m = m_new;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (mv[u] == -INFINITY) continue;
      const float score = scores[u];
      const float p = (score == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(score - m_new);
      l += p;
      acc_v(v_buf[u], p, 1.0f);
    }
  }
  for (; c < my_end; ++c) {
    step_one(c);
  }

  if (splits == 1) {
    ggml_cuda_pdl_lc();
    const bool bad = isnan(m) || isnan(l);
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float2* out = reinterpret_cast<float2*>(reinterpret_cast<char*>(dst_ptr) +
                                            (static_cast<std::int64_t>(owner) * dst_nb3) +
                                            (static_cast<std::int64_t>(q_head) * dst_nb1));
    out[lane] = bad ? make_float2(NAN, NAN) : make_float2(o_reg.x * inv_l, o_reg.y * inv_l);
    return;
  }

  ggml_cuda_pdl_lc();
  const std::size_t tiles_per_owner =
      static_cast<std::size_t>(kvheads) * static_cast<std::size_t>(gqa_tiles);
  const std::size_t slot =
      ((static_cast<std::size_t>(owner) * tiles_per_owner + static_cast<std::size_t>(tile_y)) *
           static_cast<std::size_t>(Group) +
       static_cast<std::size_t>(h)) *
          static_cast<std::size_t>(splits) +
      static_cast<std::size_t>(split_id);
  if (lane == 0) partial_ml[slot] = make_float2(m, l);
  float2* o_dst = reinterpret_cast<float2*>(partial_o) + (slot * kHalf2PerRow);
  o_dst[lane] = o_reg;
}

template <int Group>
__global__ void __launch_bounds__(32)
    flash_attn_owner_d64_reduce_f16(const float* partial_o, const float2* partial_ml,
                                    float* dst_ptr, int gqa, int gqa_tiles, int kvheads, int splits,
                                    std::int32_t dst_nb1, std::int32_t dst_nb3) {
  constexpr int kHalf2PerRow = 32;
  ggml_cuda_pdl_sync();
  const int h = static_cast<int>(blockIdx.x);
  const int tile_y = static_cast<int>(blockIdx.y);
  const int kv_head = tile_y / gqa_tiles;
  const int gqa_tile = tile_y % gqa_tiles;
  const int owner = static_cast<int>(blockIdx.z);
  const int d2 = static_cast<int>(threadIdx.x);

  const std::size_t tiles_per_owner =
      static_cast<std::size_t>(kvheads) * static_cast<std::size_t>(gqa_tiles);
  const std::size_t base_slot =
      ((static_cast<std::size_t>(owner) * tiles_per_owner + static_cast<std::size_t>(tile_y)) *
           static_cast<std::size_t>(Group) +
       static_cast<std::size_t>(h)) *
      static_cast<std::size_t>(splits);

  float m_max = -INFINITY;
  for (int s = 0; s < splits; ++s) {
    const float2 ml = partial_ml[base_slot + static_cast<std::size_t>(s)];
    if (ml.y > 0.0f || isnan(ml.x) || isnan(ml.y)) {
      m_max = (isnan(m_max) || isnan(ml.x) || isnan(ml.y)) ? NAN : fmaxf(m_max, ml.x);
    }
  }

  float l_sum = 0.0f;
  float2 o_sum = make_float2(0.0f, 0.0f);
  const float2* o_base = reinterpret_cast<const float2*>(partial_o) + (base_slot * kHalf2PerRow);
  for (int s = 0; s < splits; ++s) {
    const float2 ml = partial_ml[base_slot + static_cast<std::size_t>(s)];
    if (ml.y > 0.0f) {
      const float w = (ml.x == -INFINITY && m_max == -INFINITY) ? 0.0f : exp2f(ml.x - m_max);
      l_sum = fmaf(ml.y, w, l_sum);
      const float2 ov = o_base[(static_cast<std::size_t>(s) * kHalf2PerRow) + d2];
      o_sum.x = fmaf(ov.x, w, o_sum.x);
      o_sum.y = fmaf(ov.y, w, o_sum.y);
    }
  }
  const bool bad = isnan(m_max) || isnan(l_sum);
  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  const int q_head = (kv_head * gqa) + (gqa_tile * Group) + h;
  float2* out = reinterpret_cast<float2*>(reinterpret_cast<char*>(dst_ptr) +
                                          (static_cast<std::int64_t>(owner) * dst_nb3) +
                                          (static_cast<std::int64_t>(q_head) * dst_nb1));
  out[d2] = bad ? make_float2(NAN, NAN) : make_float2(o_sum.x * inv_l, o_sum.y * inv_l);
  ggml_cuda_pdl_lc();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __syncwarp();
  if (((d2 & 15) == 0) && ((reinterpret_cast<std::uintptr_t>(partial_o) & 127U) == 0U)) {
    for (int s = 0; s < splits; ++s) {
      const void* line = o_base + (static_cast<std::size_t>(s) * kHalf2PerRow) + d2;
      asm volatile("discard.global.L2 [%0], 128;" : : "l"(line) : "memory");
    }
  }
#endif
}

template <int Group, bool Bounded>
void QueueD64SplitK(ggml_backend_cuda_context& ctx, const FlashAttnOwners& in,
                    LaunchContext::Scoped scoped) {
  auto stream = ctx.stream();
  const int heads = static_cast<int>(in.q->ne[2]);
  const int kvheads = static_cast<int>(in.k[0]->ne[2]);
  const int gqa = heads / kvheads;
  const int gqa_tiles = gqa / Group;
  const int owners = static_cast<int>(in.owner_count);
  const int cells = static_cast<int>(in.mask->ne[0]);
  const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
  const int splits = D64SplitKCount(nsm, kvheads, gqa_tiles, owners, cells, Group);

  const int* range_ptr = nullptr;
  if (scoped.bytes != 0) {
    auto* scoped_range = reinterpret_cast<int*>(static_cast<std::uintptr_t>(scoped.address));
    if (!scoped.ready) {
      const ggml_cuda_kernel_launch_params mask_launch(dim3(1U, static_cast<unsigned>(owners), 1U),
                                                       dim3(32U, 1U, 1U), 0, stream);
      ggml_cuda_kernel_launch(llmp_fattn_owner::owner_mask_range<1>, mask_launch,
                              static_cast<const half2*>(in.mask->data), scoped_range, cells,
                              kD64MaskGranule,
                              static_cast<std::int64_t>(in.mask->nb[1] / sizeof(half2)),
                              static_cast<std::int64_t>(in.mask->nb[3] / sizeof(half2)));
      CUDA_CHECK(cudaGetLastError());
    }
    range_ptr = scoped_range;
  }

  ggml_cuda_pool_alloc<float> partial_o(ctx.pool());
  ggml_cuda_pool_alloc<float2> partial_ml(ctx.pool());
  if (splits > 1) {
    const std::size_t slots = static_cast<std::size_t>(owners) * static_cast<std::size_t>(kvheads) *
                              static_cast<std::size_t>(gqa_tiles) *
                              static_cast<std::size_t>(Group) * static_cast<std::size_t>(splits);
    partial_o.alloc(slots * 64U);
    partial_ml.alloc(slots);
  }

  llmp_fattn_owner::OwnerRootBases<Bounded> bases{};
  for (std::size_t owner = 0; owner < in.owner_count; ++owner) {
    bases.k[owner] = static_cast<const char*>(in.k[owner]->data);
    bases.v[owner] = static_cast<const char*>(in.v[owner]->data);
    if constexpr (Bounded) bases.cells[owner] = static_cast<int>(in.k[owner]->ne[1]);
  }
  const auto* k = in.k[0];
  const auto* v = in.v[0];
  const unsigned tiles_y = static_cast<unsigned>(kvheads * gqa_tiles);
  const ggml_cuda_kernel_launch_params splitk_params(
      dim3(static_cast<unsigned>(splits), tiles_y, static_cast<unsigned>(owners)),
      dim3(32U, static_cast<unsigned>(Group), 1U), 0, stream);
  ggml_cuda_kernel_launch(
      flash_attn_owner_d64_splitk_f16<Group, Bounded>, splitk_params,
      static_cast<const char*>(in.q->data), bases, static_cast<const char*>(in.mask->data),
      range_ptr, static_cast<float*>(in.output->data), partial_o.ptr, partial_ml.ptr, in.scale, gqa,
      gqa_tiles, kvheads, splits, cells, static_cast<std::int32_t>(in.q->nb[2]),
      static_cast<std::int32_t>(in.q->nb[3]), static_cast<std::int32_t>(k->nb[1]),
      static_cast<std::int32_t>(k->nb[2]), static_cast<std::int32_t>(v->nb[1]),
      static_cast<std::int32_t>(v->nb[2]), static_cast<std::int32_t>(in.mask->nb[3]),
      static_cast<std::int32_t>(in.output->nb[1]), static_cast<std::int32_t>(in.output->nb[3]));
  CUDA_CHECK(cudaGetLastError());

  if (splits > 1) {
    const ggml_cuda_kernel_launch_params reduce_params(
        dim3(static_cast<unsigned>(Group), tiles_y, static_cast<unsigned>(owners)),
        dim3(32U, 1U, 1U), 0, stream);
    ggml_cuda_kernel_launch(flash_attn_owner_d64_reduce_f16<Group>, reduce_params, partial_o.ptr,
                            partial_ml.ptr, static_cast<float*>(in.output->data), gqa, gqa_tiles,
                            kvheads, splits, static_cast<std::int32_t>(in.output->nb[1]),
                            static_cast<std::int32_t>(in.output->nb[3]));
    CUDA_CHECK(cudaGetLastError());
  }
}

}  // namespace

std::expected<OwnerCommonPlan, KernelFailure> PlanFlashAttnOwnersCommon(const LaunchContext& launch,
                                                                        const FlashAttnOwners& in) {
  if (auto checked = CheckFlashAttnOwnersCommon(in); !checked)
    return std::unexpected(checked.error());
  const bool mma =
      OwnerCommonMmaCompiled(in.q->ne[0], in.v[0]->ne[0], in.mask->ne[0], in.logit_softcap) &&
      (!in.bounded_roots || AllKvCellsAligned(in));
  if (!mma) {
    if (in.mask->ne[0] > 512) {
      return Rejected("owner common runtime fallback is bounded to at most 512 KV cells");
    }
    OwnerCommonPlan plan;
    plan.columns = 1;
    plan.query_tiles = static_cast<int>(in.q->ne[1]);
    plan.gqa = static_cast<int>(in.q->ne[2] / in.k[0]->ne[2]);
    plan.kv_tiles = static_cast<int>((in.mask->ne[0] + 255) / 256);
    plan.tiles = static_cast<int>(plan.query_tiles * plan.gqa * in.k[0]->ne[2] * in.owner_count);
    plan.blocks = plan.tiles;
    plan.scratch = 0;
    return plan;
  }

  const auto& device = ggml_cuda_info().devices[launch.device()];
  if (!GGML_CUDA_CC_IS_NVIDIA(device.cc) || !turing_mma_available(device.cc) || device.nsm <= 0)
    return Rejected("owner common MMA requires Turing+ tensor cores");
  const auto round = [](std::uint64_t n) { return (n + 255) / 256 * 256; };
  // Fast-path Split-K FlashDecoding plans do not use the MMA kernel; return
  // before Dispatch/Resources to avoid cudaFuncSetAttribute + occupancy queries
  // on an unused MMA kernel on every launch.
  if (const int d128_group = OwnerD128SplitKGroup(in); d128_group != 0) {
    OwnerCommonPlan plan;
    const int heads = static_cast<int>(in.q->ne[2]);
    const int kvheads = static_cast<int>(in.k[0]->ne[2]);
    const int gqa = heads / kvheads;
    const int gqa_tiles = gqa / d128_group;
    const int owners = static_cast<int>(in.owner_count);
    const int cells = static_cast<int>(in.mask->ne[0]);
    const int splits = D128SplitKCount(device.nsm, kvheads, gqa_tiles, owners, cells, d128_group);
    plan.gqa = gqa;
    plan.group = d128_group;
    plan.columns = 1;
    plan.query_tiles = 1;
    plan.kv_tiles = cells / kD128SplitBatch;
    plan.tiles = kvheads * gqa_tiles * owners;
    plan.blocks = splits * plan.tiles;
    if (splits > 1) {
      const std::uint64_t slots =
          static_cast<std::uint64_t>(owners) * static_cast<std::uint64_t>(kvheads) *
          static_cast<std::uint64_t>(gqa_tiles) * static_cast<std::uint64_t>(d128_group) *
          static_cast<std::uint64_t>(splits);
      plan.scratch = round(slots * 128ULL * sizeof(float)) + round(slots * sizeof(float2));
    } else {
      plan.scratch = 0;
    }
    return plan;
  }
  if (const int d64_group = OwnerD64SplitKGroup(in); d64_group != 0) {
    OwnerCommonPlan plan;
    const int heads = static_cast<int>(in.q->ne[2]);
    const int kvheads = static_cast<int>(in.k[0]->ne[2]);
    const int gqa = heads / kvheads;
    const int gqa_tiles = gqa / d64_group;
    const int owners = static_cast<int>(in.owner_count);
    const int cells = static_cast<int>(in.mask->ne[0]);
    const int splits = D64SplitKCount(device.nsm, kvheads, gqa_tiles, owners, cells, d64_group);
    plan.gqa = gqa;
    plan.group = d64_group;
    plan.columns = 1;
    plan.query_tiles = 1;
    plan.kv_tiles = cells / kD64MaskGranule;
    plan.tiles = kvheads * gqa_tiles * owners;
    plan.blocks = splits * plan.tiles;
    if (splits > 1) {
      const std::uint64_t slots =
          static_cast<std::uint64_t>(owners) * static_cast<std::uint64_t>(kvheads) *
          static_cast<std::uint64_t>(gqa_tiles) * static_cast<std::uint64_t>(d64_group) *
          static_cast<std::uint64_t>(splits);
      plan.scratch = round(slots * 64ULL * sizeof(float)) + round(slots * sizeof(float2));
    } else {
      plan.scratch = 0;
    }
    return plan;
  }
  if (OwnerMqaSplitKEligible(in)) {
    OwnerCommonPlan plan;
    const int owners = static_cast<int>(in.owner_count);
    const int rows = static_cast<int>(in.q->ne[1]);
    const int cells = static_cast<int>(in.mask->ne[0]);
    const int d = static_cast<int>(in.q->ne[0]);
    const int head_tiles = (rows > 1) ? kMqaMrHeadTiles : kMqaHeadTiles;
    const int splits = MqaSplitKCount(device.nsm, owners, cells, d, head_tiles);
    plan.gqa = 64;
    plan.group = (rows > 1) ? kMqaMrHeadTile : kMqaHeadTile;
    plan.columns = rows;
    plan.query_tiles = 1;
    plan.kv_tiles = (cells + kGroup4SplitBatch - 1) / kGroup4SplitBatch;
    plan.tiles = head_tiles * owners;
    plan.blocks = splits * plan.tiles;
    if (splits > 1) {
      const std::uint64_t slots = static_cast<std::uint64_t>(owners) *
                                  static_cast<std::uint64_t>(rows) * 64ULL *
                                  static_cast<std::uint64_t>(splits);
      plan.scratch = round(slots * static_cast<std::uint64_t>(d) * sizeof(float)) +
                     round(slots * sizeof(float2));
    } else {
      plan.scratch = 0;
    }
    return plan;
  }
  if (const int d256_group = OwnerD256SplitKGroup(in); d256_group != 0) {
    OwnerCommonPlan plan;
    const int heads = static_cast<int>(in.q->ne[2]);
    const int kvheads = static_cast<int>(in.k[0]->ne[2]);
    const int owners = static_cast<int>(in.owner_count);
    const int cells = static_cast<int>(in.mask->ne[0]);
    const int splits = GroupSplitKCount(device.nsm, kvheads, owners, cells,
                                        static_cast<int>(in.q->ne[0]), d256_group);
    plan.gqa = heads / kvheads;
    plan.group = d256_group;
    plan.columns = 1;
    plan.query_tiles = 1;
    plan.kv_tiles = cells / kGroup4SplitBatch;
    plan.tiles = kvheads * owners;
    plan.blocks = splits * plan.tiles;
    if (splits > 1) {
      const std::uint64_t slots =
          static_cast<std::uint64_t>(owners) * static_cast<std::uint64_t>(kvheads) *
          static_cast<std::uint64_t>(d256_group) * static_cast<std::uint64_t>(splits);
      plan.scratch = round(slots * static_cast<std::uint64_t>(in.q->ne[0]) * sizeof(float)) +
                     round(slots * sizeof(float2));
    } else {
      plan.scratch = 0;
    }
    return plan;
  }
  OwnerCommonPlan plan;
  if (OwnerGrouped16(in)) {
    plan.group = 16;
    plan.columns = 1;
  } else if (OwnerGrouped(in)) {
    plan.group = kOwnerGroup;
    plan.columns = (in.q->ne[0] == 128 || in.q->ne[0] == 256 || in.q->ne[0] == 512)
                       ? OwnerCommonGrouped8Columns(in.q->ne[1])
                       : 1;
  } else if (OwnerGrouped4(in)) {
    plan.group = 4;
    plan.columns = OwnerCommonGrouped4Columns(in.q->ne[1]);
  } else if (OwnerGrouped2(in)) {
    plan.group = 2;
    plan.columns = OwnerCommonGrouped2Columns(in.q->ne[1]);
  } else {
    plan.group = 1;
    plan.columns = in.q->ne[1] <= 8 ? 8 : 32;
  }
  plan.query_tiles = static_cast<int>((in.q->ne[1] + plan.columns - 1) / plan.columns);
  if (in.mask->ne[1] < plan.columns) {
    return Rejected("owner common MMA mask has fewer rows than its query tile");
  }
  plan.gqa = static_cast<int>(in.q->ne[2] / in.k[0]->ne[2]);
  // A tile reads its heads' sinks from its first head (RE-030): whole groups only.
  if (in.sinks != nullptr && plan.gqa % plan.group != 0)
    return Rejected("owner common MMA sinks need whole query-head groups");
  const auto dispatch_res =
      in.bounded_roots
          ? Dispatch<true>(
                in,
                [&]<int DKQ, int DV, int Columns, int Group, bool Softcap, bool Bounded>()
                    -> std::expected<void, KernelFailure> {
                  return Resources<DKQ, DV, Columns, Group, Softcap, Bounded>(launch.device(),
                                                                              plan);
                })
          : Dispatch<false>(
                in,
                [&]<int DKQ, int DV, int Columns, int Group, bool Softcap, bool Bounded>()
                    -> std::expected<void, KernelFailure> {
                  return Resources<DKQ, DV, Columns, Group, Softcap, Bounded>(launch.device(),
                                                                              plan);
                });
  if (!dispatch_res) return std::unexpected(dispatch_res.error());

  const auto batch = ggml_cuda_fattn_mma_get_nbatch_fa(static_cast<int>(in.q->ne[0]),
                                                       static_cast<int>(in.v[0]->ne[0]),
                                                       plan.columns * plan.group, device.cc);
  if (batch <= 0 || in.mask->ne[0] % batch != 0)
    return Rejected("owner common MMA needs complete compiled KV tiles");
  if (in.mask->ne[0] / batch > llmp_fattn_owner::kOwnerRangeMaxGranules)
    return Rejected("owner common MMA's visible-range pre-pass holds at most 65,535 KV tiles");
  plan.kv_tiles = static_cast<int>(in.mask->ne[0] / batch);

  const std::int64_t tiles = std::int64_t(plan.query_tiles) *
                             ((plan.gqa + plan.group - 1) / plan.group) * in.k[0]->ne[2] *
                             in.owner_count;
  if (tiles <= 0 || tiles > INT_MAX / 100 ||
      plan.kv_tiles > (std::int64_t(INT_MAX) + 1) / (tiles + 1))
    return Rejected("owner common MMA exceeds signed stream-K iteration arithmetic");
  plan.tiles = static_cast<int>(tiles);

  if (in.bounded_roots) {
    plan.blocks = plan.tiles;
    plan.scratch = round(std::uint64_t(plan.query_tiles) * in.owner_count * sizeof(int));
    return plan;
  }

  const auto max_blocks = std::int64_t(plan.blocks_per_sm) * device.nsm;
  if (max_blocks <= 0 || max_blocks > INT_MAX)
    return Rejected("owner common MMA exceeds occupancy grid arithmetic");
  const auto grid_for = [&](std::int64_t t) -> std::int64_t {
    const auto raw = std::min(max_blocks, std::int64_t(plan.kv_tiles) * t);
    const auto rounded = raw / t * t;
    const auto loss = rounded > 0 ? 100 * (raw - rounded) / raw : 100;
    return loss <= 5 ? rounded : raw;
  };
  std::int64_t blocks = 0;
  if (in.q->ne[1] <= 8 && in.owner_count <= 4) {
    // Match solo flash_attn_ext's Stream-K split count per owner so joined
    // decode and speculative-verify waves preserve bit-identical softmax
    // reduction order across C1..C4 (matching PlanOwnerPartition in fattn_owner.cc).
    const std::int64_t tiles_per_owner = tiles / static_cast<std::int64_t>(in.owner_count);
    const std::int64_t solo = grid_for(tiles_per_owner);
    blocks = solo * static_cast<std::int64_t>(in.owner_count);
  } else {
    blocks = grid_for(tiles);
  }
  if (blocks <= 0 || blocks > INT_MAX) return Rejected("owner common MMA has an invalid grid");
  plan.blocks = static_cast<int>(blocks);

  plan.scratch = round(std::uint64_t(plan.query_tiles) * in.owner_count * sizeof(int));
  if (tiles % blocks != 0) {
    const auto metadata = std::uint64_t(blocks) * static_cast<std::uint64_t>(plan.columns) *
                          static_cast<std::uint64_t>(plan.group) *
                          static_cast<std::uint64_t>(2 + in.v[0]->ne[0] / 2) * sizeof(float2);
    if (metadata / sizeof(float2) > INT_MAX)
      return Rejected("owner common MMA exceeds fixup metadata indexing");
    plan.scratch += round(metadata);
  }
  return plan;
}

namespace {

std::optional<ScopedKey> OwnerCommonScopedKey(const LaunchContext& launch,
                                              const FlashAttnOwners& in) {
  const bool mma =
      OwnerCommonMmaCompiled(in.q->ne[0], in.v[0]->ne[0], in.mask->ne[0], in.logit_softcap) &&
      (!in.bounded_roots || AllKvCellsAligned(in));
  if (!mma) return std::nullopt;
  auto plan = PlanFlashAttnOwnersCommon(launch, in);
  if (!plan) return std::nullopt;
  const int owners = static_cast<int>(in.owner_count);
  const int cells = static_cast<int>(in.mask->ne[0]);
  const bool splitk = (OwnerD128SplitKGroup(in) != 0) || (OwnerD64SplitKGroup(in) != 0) ||
                      (OwnerD256SplitKGroup(in) != 0) || OwnerMqaSplitKEligible(in);
  const int columns = splitk ? static_cast<int>(in.q->ne[1]) : plan->columns;
  const int query_tiles = splitk ? 1 : plan->query_tiles;
  const int granule =
      splitk ? kD128SplitBatch
             : ggml_cuda_fattn_mma_get_nbatch_fa(
                   static_cast<int>(in.q->ne[0]), static_cast<int>(in.v[0]->ne[0]),
                   plan->columns * plan->group, ggml_cuda_info().devices[launch.device()].cc);
  if (granule <= 0 || cells % granule != 0 ||
      cells / granule > llmp_fattn_owner::kOwnerRangeMaxGranules) {
    return std::nullopt;
  }
  const ggml_tensor* mask = in.mask;
  const std::uint64_t bytes =
      static_cast<std::uint64_t>(query_tiles) * static_cast<std::uint64_t>(owners) * sizeof(int);
  return ScopedKey{
      .source = mask->view_src != nullptr ? mask->view_src : mask,
      .shape = {static_cast<std::int64_t>(mask->view_src != nullptr ? mask->view_offs : 0),
                static_cast<std::int64_t>(mask->nb[1]), static_cast<std::int64_t>(mask->nb[3]),
                cells, query_tiles, owners, columns, static_cast<std::int64_t>(granule) << 1},
      .bytes = bytes};
}

}  // namespace

std::optional<ScopedKey> FlashAttnOwnersCommonScoped(const LaunchContext& launch,
                                                     const ggml_tensor* node) {
  auto in = FlashAttnOwnersCommonFromNode(const_cast<ggml_tensor*>(node));
  if (!in) return std::nullopt;
  return OwnerCommonScopedKey(launch, *in);
}

std::expected<void, KernelFailure> FlashAttnOwnerRootsCommon(LaunchContext& launch,
                                                             const FlashAttnOwners& in) {
  auto plan = PlanFlashAttnOwnersCommon(launch, in);
  if (!plan) return std::unexpected(plan.error());
  const bool mma =
      OwnerCommonMmaCompiled(in.q->ne[0], in.v[0]->ne[0], in.mask->ne[0], in.logit_softcap) &&
      (!in.bounded_roots || AllKvCellsAligned(in));
  const LaunchContext::Scoped scoped = mma ? launch.scoped() : LaunchContext::Scoped{};
  if (scoped.bytes != 0) {
    const bool splitk = (OwnerD128SplitKGroup(in) != 0) || (OwnerD64SplitKGroup(in) != 0) ||
                        (OwnerD256SplitKGroup(in) != 0) || OwnerMqaSplitKEligible(in);
    const int query_tiles = splitk ? 1 : plan->query_tiles;
    const std::uint64_t expected =
        static_cast<std::uint64_t>(query_tiles) * in.owner_count * sizeof(int);
    if (scoped.bytes != expected) {
      return Rejected("the step-scoped owner mask range is not this node's");
    }
  }
  return launch.Run(base::Bytes(plan->scratch), [&](ggml_backend_cuda_context& context) {
    if (!mma) {
      if (in.bounded_roots) {
        QueueRuntime<true>(context, in);
      } else {
        QueueRuntime<false>(context, in);
      }
      return;
    }
    if (const int d128_group = OwnerD128SplitKGroup(in); d128_group != 0) {
      const auto launch_d128 = [&]<int Group>() {
        if (in.bounded_roots) {
          QueueD128SplitK<Group, true>(context, in, scoped);
        } else {
          QueueD128SplitK<Group, false>(context, in, scoped);
        }
      };
      if (d128_group == 8) {
        launch_d128.template operator()<8>();
      } else if (d128_group == 4) {
        launch_d128.template operator()<4>();
      } else {
        launch_d128.template operator()<2>();
      }
      return;
    }
    if (const int d64_group = OwnerD64SplitKGroup(in); d64_group != 0) {
      const auto launch_d64 = [&]<int Group>() {
        if (in.bounded_roots) {
          QueueD64SplitK<Group, true>(context, in, scoped);
        } else {
          QueueD64SplitK<Group, false>(context, in, scoped);
        }
      };
      if (d64_group == 8) {
        launch_d64.template operator()<8>();
      } else if (d64_group == 4) {
        launch_d64.template operator()<4>();
      } else {
        launch_d64.template operator()<2>();
      }
      return;
    }
    if (OwnerMqaSplitKEligible(in)) {
      if (in.q->ne[0] == 256) {
        if (in.bounded_roots) {
          QueueMqaSplitK<256, true>(context, in, scoped);
        } else {
          QueueMqaSplitK<256, false>(context, in, scoped);
        }
      } else {
        if (in.bounded_roots) {
          QueueMqaSplitK<512, true>(context, in, scoped);
        } else {
          QueueMqaSplitK<512, false>(context, in, scoped);
        }
      }
      return;
    }
    if (const int d256_group = OwnerD256SplitKGroup(in); d256_group != 0) {
      const auto launch_d256 = [&]<int D, int Group>() {
        const bool softcap = in.logit_softcap > 0.0f;
        if (softcap) {
          if (in.bounded_roots) {
            QueueGroupSplitK<D, Group, true, true>(context, in, scoped);
          } else {
            QueueGroupSplitK<D, Group, true, false>(context, in, scoped);
          }
        } else {
          if (in.bounded_roots) {
            QueueGroupSplitK<D, Group, false, true>(context, in, scoped);
          } else {
            QueueGroupSplitK<D, Group, false, false>(context, in, scoped);
          }
        }
      };
      if (in.q->ne[0] == 256) {
        if (d256_group == 12) {
          launch_d256.template operator()<256, 12>();
        } else if (d256_group == 6) {
          launch_d256.template operator()<256, 6>();
        } else if (d256_group == 4) {
          launch_d256.template operator()<256, 4>();
        } else {
          launch_d256.template operator()<256, 2>();
        }
      } else {
        if (d256_group == 8) {
          launch_d256.template operator()<512, 8>();
        } else if (d256_group == 4) {
          launch_d256.template operator()<512, 4>();
        } else {
          launch_d256.template operator()<512, 2>();
        }
      }
      return;
    }
    if (in.bounded_roots) {
      (void)Dispatch<true>(
          in,
          [&]<int DKQ, int DV, int Columns, int Group, bool Softcap, bool Bounded>()
              -> std::expected<void, KernelFailure> {
            Queue<DKQ, DV, Columns, Group, Softcap, true>(context, in, *plan, scoped);
            return {};
          });
    } else {
      (void)Dispatch<false>(
          in,
          [&]<int DKQ, int DV, int Columns, int Group, bool Softcap, bool Bounded>()
              -> std::expected<void, KernelFailure> {
            Queue<DKQ, DV, Columns, Group, Softcap, false>(context, in, *plan, scoped);
            return {};
          });
    }
  });
}

namespace {

// Matches fattn_mma.cu's sparse_eligible gate: keep nodes that fattn_mma actually
// routes to its sparse gather kernel on fattn_mma, while letting dense sliding-window
// or small-cell nodes with an n_kv_max hint use Split-K.
bool IsSparseEligible(const ggml_tensor* node) {
  const std::int32_t n_kv_max = node->op_params[4];
  if (n_kv_max <= 0) return false;
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* mask = node->src[3];
  if (q == nullptr || k == nullptr || mask == nullptr) return false;
  const bool any = node->op_params[kFlashAttnSparseParam] == 1;
  return mask->ne[0] == k->ne[1] && mask->ne[1] >= q->ne[1] &&
         k->ne[1] >= std::max<std::int64_t>(any ? 0 : 4096, 2LL * n_kv_max);
}

std::optional<FlashAttnOwners> SingleD256Gqa2Inputs(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT) return std::nullopt;
  if (node->op_params[4] < 0 || IsSparseEligible(node)) return std::nullopt;
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  if (q == nullptr || k == nullptr || v == nullptr || mask == nullptr || node->src[4] != nullptr)
    return std::nullopt;
  constexpr std::int64_t kMaxSplitKCells =
      static_cast<std::int64_t>(llmp_fattn_owner::kOwnerRangeMaxGranules) * kGroup4SplitBatch;
  if (q->ne[0] != 256 || q->ne[1] != 1 || q->ne[3] != 1 || k->ne[0] != 256 || v->ne[0] != 256 ||
      k->ne[2] <= 0 || v->ne[2] != k->ne[2] || q->ne[2] != 2 * k->ne[2] || k->ne[3] != 1 ||
      v->ne[3] != 1 || mask->ne[2] != 1 || mask->ne[1] < 1 || mask->ne[3] != 1 ||
      k->ne[1] != mask->ne[0] || v->ne[1] != mask->ne[0] || mask->ne[0] < 256 ||
      mask->ne[0] > kMaxSplitKCells || (mask->ne[0] % 256) != 0)
    return std::nullopt;
  if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
      mask->type != GGML_TYPE_F16 || node->type != GGML_TYPE_F32)
    return std::nullopt;
  if (q->nb[0] != sizeof(float) || k->nb[0] != sizeof(ggml_fp16_t) ||
      v->nb[0] != sizeof(ggml_fp16_t) || mask->nb[0] != sizeof(ggml_fp16_t) ||
      node->nb[0] != sizeof(float))
    return std::nullopt;
  float scale = 1.0F, max_bias = 0.0F, logit_softcap = 0.0F;
  std::memcpy(&scale, node->op_params + 0, sizeof(scale));
  std::memcpy(&max_bias, node->op_params + 1, sizeof(max_bias));
  std::memcpy(&logit_softcap, node->op_params + 2, sizeof(logit_softcap));
  if (max_bias != 0.0F || !std::isfinite(scale) || scale <= 0.0F || !std::isfinite(logit_softcap) ||
      logit_softcap < 0.0F)
    return std::nullopt;
  FlashAttnOwners in{};
  in.q = q;
  in.mask = mask;
  in.k[0] = k;
  in.v[0] = v;
  in.output = const_cast<ggml_tensor*>(node);
  in.logical_cohort = 1;
  in.owner_count = 1;
  in.owner_offset = 0;
  in.logit_softcap = logit_softcap;
  in.bounded_roots = false;
  in.scale = scale;
  if (OwnerD256SplitKGroup(in) != 2) return std::nullopt;
  return in;
}

std::optional<ScopedKey> SingleGroupSplitKScopedKey(const FlashAttnOwners& in) {
  const int cells = static_cast<int>(in.mask->ne[0]);
  if (cells <= 0 || cells % kGroup4SplitBatch != 0 ||
      cells / kGroup4SplitBatch > llmp_fattn_owner::kOwnerRangeMaxGranules) {
    return std::nullopt;
  }
  const ggml_tensor* mask = in.mask;
  return ScopedKey{
      .source = mask->view_src != nullptr ? mask->view_src : mask,
      .shape = {static_cast<std::int64_t>(mask->view_src != nullptr ? mask->view_offs : 0),
                static_cast<std::int64_t>(mask->nb[1]), static_cast<std::int64_t>(mask->nb[3]),
                cells, 1, 1, static_cast<std::int64_t>(in.q->ne[1]),
                static_cast<std::int64_t>(kGroup4SplitBatch) << 1},
      .bytes = sizeof(int)};
}

std::optional<FlashAttnOwners> SingleD512Gqa8Inputs(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT) return std::nullopt;
  if (node->op_params[4] < 0 || IsSparseEligible(node)) return std::nullopt;
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  if (q == nullptr || k == nullptr || v == nullptr || mask == nullptr || node->src[4] != nullptr)
    return std::nullopt;
  constexpr std::int64_t kMaxSplitKCells =
      static_cast<std::int64_t>(llmp_fattn_owner::kOwnerRangeMaxGranules) * kGroup4SplitBatch;
  if (q->ne[0] != 512 || q->ne[1] != 1 || q->ne[3] != 1 || k->ne[0] != 512 || v->ne[0] != 512 ||
      k->ne[2] <= 0 || v->ne[2] != k->ne[2] || q->ne[2] != 8 * k->ne[2] || k->ne[3] != 1 ||
      v->ne[3] != 1 || mask->ne[2] != 1 || mask->ne[1] < 1 || mask->ne[3] != 1 ||
      k->ne[1] != mask->ne[0] || v->ne[1] != mask->ne[0] || mask->ne[0] < 256 ||
      mask->ne[0] > kMaxSplitKCells || (mask->ne[0] % 256) != 0)
    return std::nullopt;
  if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
      mask->type != GGML_TYPE_F16 || node->type != GGML_TYPE_F32)
    return std::nullopt;
  if (q->nb[0] != sizeof(float) || k->nb[0] != sizeof(ggml_fp16_t) ||
      v->nb[0] != sizeof(ggml_fp16_t) || mask->nb[0] != sizeof(ggml_fp16_t) ||
      node->nb[0] != sizeof(float))
    return std::nullopt;
  float scale = 1.0F, max_bias = 0.0F, logit_softcap = 0.0F;
  std::memcpy(&scale, node->op_params + 0, sizeof(scale));
  std::memcpy(&max_bias, node->op_params + 1, sizeof(max_bias));
  std::memcpy(&logit_softcap, node->op_params + 2, sizeof(logit_softcap));
  if (max_bias != 0.0F || !std::isfinite(scale) || scale <= 0.0F || !std::isfinite(logit_softcap) ||
      logit_softcap < 0.0F)
    return std::nullopt;
  FlashAttnOwners in{};
  in.q = q;
  in.mask = mask;
  in.k[0] = k;
  in.v[0] = v;
  in.output = const_cast<ggml_tensor*>(node);
  in.logical_cohort = 1;
  in.owner_count = 1;
  in.owner_offset = 0;
  in.logit_softcap = logit_softcap;
  in.bounded_roots = false;
  in.scale = scale;
  if (OwnerD256SplitKGroup(in) != 8) return std::nullopt;
  return in;
}

}  // namespace

bool SupportsSingleD256Gqa2SplitK(const ggml_tensor* node) {
  return SingleD256Gqa2Inputs(node).has_value();
}

std::expected<FlashAttnPlan, KernelFailure> PlanFlashAttnSingleD256Gqa2SplitK(
    const LaunchContext& launch, const ggml_tensor* node) {
  const auto in = SingleD256Gqa2Inputs(node);
  if (!in) return Rejected("node is not eligible for single-owner D=256 GQA=2 Split-K");
  const auto& device = ggml_cuda_info().devices[launch.device()];
  const int kvheads = static_cast<int>(in->k[0]->ne[2]);
  const int cells = static_cast<int>(in->mask->ne[0]);
  const int splits = GroupSplitKCount(device.nsm, kvheads, 1, cells, 256, 2);
  const auto round = [](std::uint64_t n) { return (n + 255) / 256 * 256; };
  FlashAttnPlan plan{};
  plan.columns_per_block = 1;
  plan.parallel_blocks = splits;
  if (splits > 1) {
    const std::uint64_t slots =
        static_cast<std::uint64_t>(kvheads) * 2ULL * static_cast<std::uint64_t>(splits);
    plan.scratch = round(slots * 256ULL * sizeof(float)) + round(slots * sizeof(float2));
  }
  return plan;
}

std::optional<ScopedKey> FlashAttnSingleD256Gqa2SplitKScoped(const LaunchContext&,
                                                             const ggml_tensor* node) {
  const auto in = SingleD256Gqa2Inputs(node);
  if (!in) return std::nullopt;
  return SingleGroupSplitKScopedKey(*in);
}

std::expected<void, KernelFailure> FlashAttnSingleD256Gqa2SplitK(LaunchContext& launch,
                                                                 ggml_tensor* node) {
  const auto in = SingleD256Gqa2Inputs(node);
  if (!in) return Rejected("node is not eligible for single-owner D=256 GQA=2 Split-K");
  auto plan = PlanFlashAttnSingleD256Gqa2SplitK(launch, node);
  if (!plan) return std::unexpected(plan.error());
  const LaunchContext::Scoped scoped = launch.scoped();
  if (scoped.bytes != 0 && scoped.bytes != sizeof(int)) {
    return Rejected("the step-scoped single-owner mask range is not this node's");
  }
  return launch.Run(base::Bytes(plan->scratch), [&](ggml_backend_cuda_context& context) {
    if (in->logit_softcap > 0.0F) {
      QueueGroupSplitK<256, 2, true, false>(context, *in, scoped);
    } else {
      QueueGroupSplitK<256, 2, false, false>(context, *in, scoped);
    }
  });
}

bool SupportsOwnerD512Gqa8SplitK(const FlashAttnOwners& in) {
  return OwnerD256SplitKGroup(in) == 8 && CheckFlashAttnOwnersCommon(in).has_value() &&
         OwnerCommonMmaCompiled(in.q->ne[0], in.v[0]->ne[0], in.mask->ne[0], in.logit_softcap) &&
         (!in.bounded_roots || AllKvCellsAligned(in));
}

bool SupportsSingleD512Gqa8SplitK(const ggml_tensor* node) {
  return SingleD512Gqa8Inputs(node).has_value();
}

std::expected<FlashAttnPlan, KernelFailure> PlanFlashAttnSingleD512Gqa8SplitK(
    const LaunchContext& launch, const ggml_tensor* node) {
  const auto in = SingleD512Gqa8Inputs(node);
  if (!in) return Rejected("node is not eligible for single-owner D=512 GQA=8 Split-K");
  const auto& device = ggml_cuda_info().devices[launch.device()];
  const int kvheads = static_cast<int>(in->k[0]->ne[2]);
  const int cells = static_cast<int>(in->mask->ne[0]);
  const int splits = GroupSplitKCount(device.nsm, kvheads, 1, cells, 512, 8);
  const auto round = [](std::uint64_t n) { return (n + 255) / 256 * 256; };
  FlashAttnPlan plan{};
  plan.columns_per_block = 1;
  plan.parallel_blocks = splits;
  if (splits > 1) {
    const std::uint64_t slots =
        static_cast<std::uint64_t>(kvheads) * 8ULL * static_cast<std::uint64_t>(splits);
    plan.scratch = round(slots * 512ULL * sizeof(float)) + round(slots * sizeof(float2));
  }
  return plan;
}

std::optional<ScopedKey> FlashAttnSingleD512Gqa8SplitKScoped(const LaunchContext&,
                                                             const ggml_tensor* node) {
  const auto in = SingleD512Gqa8Inputs(node);
  if (!in) return std::nullopt;
  return SingleGroupSplitKScopedKey(*in);
}

std::expected<void, KernelFailure> FlashAttnSingleD512Gqa8SplitK(LaunchContext& launch,
                                                                 ggml_tensor* node) {
  const auto in = SingleD512Gqa8Inputs(node);
  if (!in) return Rejected("node is not eligible for single-owner D=512 GQA=8 Split-K");
  auto plan = PlanFlashAttnSingleD512Gqa8SplitK(launch, node);
  if (!plan) return std::unexpected(plan.error());
  const LaunchContext::Scoped scoped = launch.scoped();
  if (scoped.bytes != 0 && scoped.bytes != sizeof(int)) {
    return Rejected("the step-scoped single-owner mask range is not this node's");
  }
  return launch.Run(base::Bytes(plan->scratch), [&](ggml_backend_cuda_context& context) {
    if (in->logit_softcap > 0.0F) {
      QueueGroupSplitK<512, 8, true, false>(context, *in, scoped);
    } else {
      QueueGroupSplitK<512, 8, false, false>(context, *in, scoped);
    }
  });
}

namespace {

std::optional<FlashAttnOwners> SingleMqaInputs(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT) return std::nullopt;
  if (node->op_params[4] < 0 || IsSparseEligible(node)) return std::nullopt;
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  const ggml_tensor* sinks = node->src[4];
  if (q == nullptr || k == nullptr || v == nullptr || mask == nullptr) return std::nullopt;
  constexpr std::int64_t kMaxSplitKCells =
      static_cast<std::int64_t>(llmp_fattn_owner::kOwnerRangeMaxGranules) * kGroup4SplitBatch;
  const std::int64_t d = q->ne[0];
  const std::int64_t rows = q->ne[1];
  const bool row_ok = (d == 512) ? (rows >= 1 && rows <= 4) : (rows == 1);
  if ((d != 256 && d != 512) || !row_ok || q->ne[2] != 64 || q->ne[3] != 1 || k->ne[0] != d ||
      v->ne[0] != d || k->ne[2] != 1 || v->ne[2] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
      mask->ne[2] != 1 || mask->ne[1] < rows || mask->ne[3] != 1 || k->ne[1] != mask->ne[0] ||
      v->ne[1] != mask->ne[0] || mask->ne[0] < 1 || mask->ne[0] > kMaxSplitKCells)
    return std::nullopt;
  if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
      mask->type != GGML_TYPE_F16 || node->type != GGML_TYPE_F32)
    return std::nullopt;
  if (q->nb[0] != sizeof(float) || k->nb[0] != sizeof(ggml_fp16_t) ||
      v->nb[0] != sizeof(ggml_fp16_t) || mask->nb[0] != sizeof(ggml_fp16_t) ||
      node->nb[0] != sizeof(float))
    return std::nullopt;
  if (sinks != nullptr &&
      (sinks->type != GGML_TYPE_F32 || sinks->ne[0] != 64 || sinks->nb[0] != sizeof(float)))
    return std::nullopt;
  float scale = 1.0F, max_bias = 0.0F, logit_softcap = 0.0F;
  std::memcpy(&scale, node->op_params + 0, sizeof(scale));
  std::memcpy(&max_bias, node->op_params + 1, sizeof(max_bias));
  std::memcpy(&logit_softcap, node->op_params + 2, sizeof(logit_softcap));
  if (max_bias != 0.0F || logit_softcap != 0.0F || !std::isfinite(scale) || scale <= 0.0F)
    return std::nullopt;
  FlashAttnOwners in{};
  in.q = q;
  in.mask = mask;
  in.sinks = sinks;
  in.k[0] = k;
  in.v[0] = v;
  in.output = const_cast<ggml_tensor*>(node);
  in.logical_cohort = 1;
  in.owner_count = 1;
  in.owner_offset = 0;
  in.logit_softcap = 0.0F;
  in.bounded_roots = false;
  in.scale = scale;
  if (!OwnerMqaSplitKEligible(in)) return std::nullopt;
  return in;
}

}  // namespace

bool SupportsSingleMqaSplitK(const ggml_tensor* node) { return SingleMqaInputs(node).has_value(); }

std::expected<FlashAttnPlan, KernelFailure> PlanFlashAttnSingleMqaSplitK(
    const LaunchContext& launch, const ggml_tensor* node) {
  const auto in = SingleMqaInputs(node);
  if (!in) return Rejected("node is not eligible for single-owner MQA Split-K");
  const auto& device = ggml_cuda_info().devices[launch.device()];
  const int cells = static_cast<int>(in->mask->ne[0]);
  const int d = static_cast<int>(in->q->ne[0]);
  const int rows = static_cast<int>(in->q->ne[1]);
  const int head_tiles = (rows > 1) ? kMqaMrHeadTiles : kMqaHeadTiles;
  const int splits = MqaSplitKCount(device.nsm, 1, cells, d, head_tiles);
  const auto round = [](std::uint64_t n) { return (n + 255) / 256 * 256; };
  FlashAttnPlan plan{};
  plan.columns_per_block = rows;
  plan.parallel_blocks = splits;
  if (splits > 1) {
    const std::uint64_t slots =
        static_cast<std::uint64_t>(rows) * 64ULL * static_cast<std::uint64_t>(splits);
    plan.scratch = round(slots * static_cast<std::uint64_t>(d) * sizeof(float)) +
                   round(slots * sizeof(float2));
  }
  return plan;
}

std::optional<ScopedKey> FlashAttnSingleMqaSplitKScoped(const LaunchContext&,
                                                        const ggml_tensor* node) {
  const auto in = SingleMqaInputs(node);
  if (!in) return std::nullopt;
  return SingleGroupSplitKScopedKey(*in);
}

std::expected<void, KernelFailure> FlashAttnSingleMqaSplitK(LaunchContext& launch,
                                                            ggml_tensor* node) {
  const auto in = SingleMqaInputs(node);
  if (!in) return Rejected("node is not eligible for single-owner MQA Split-K");
  auto plan = PlanFlashAttnSingleMqaSplitK(launch, node);
  if (!plan) return std::unexpected(plan.error());
  const LaunchContext::Scoped scoped = launch.scoped();
  if (scoped.bytes != 0 && scoped.bytes != sizeof(int)) {
    return Rejected("the step-scoped single-owner mask range is not this node's");
  }
  return launch.Run(base::Bytes(plan->scratch), [&](ggml_backend_cuda_context& context) {
    if (in->q->ne[0] == 256) {
      QueueMqaSplitK<256, false>(context, *in, scoped);
    } else {
      QueueMqaSplitK<512, false>(context, *in, scoped);
    }
  });
}

namespace {
std::optional<FlashAttnOwners> SingleOwnerCommonVerifyInputs(const ggml_tensor* node) {
  if (node == nullptr || node->src[0] == nullptr || node->src[1] == nullptr ||
      node->src[2] == nullptr || node->src[3] == nullptr || node->src[4] != nullptr)
    return std::nullopt;
  if (node->op_params[4] < 0 || IsSparseEligible(node)) return std::nullopt;
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  if (q->ne[1] < 2 || q->ne[1] > 8) return std::nullopt;
  if ((q->ne[0] != 256 && q->ne[0] != 512) || v->ne[0] != q->ne[0]) return std::nullopt;
  if (q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 || mask->ne[3] != 1 || node->ne[3] != 1)
    return std::nullopt;
  if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
      mask->type != GGML_TYPE_F16 || node->type != GGML_TYPE_F32)
    return std::nullopt;
  float scale = 1.0F, max_bias = 0.0F, logit_softcap = 0.0F;
  std::memcpy(&scale, node->op_params + 0, sizeof(scale));
  std::memcpy(&max_bias, node->op_params + 1, sizeof(max_bias));
  std::memcpy(&logit_softcap, node->op_params + 2, sizeof(logit_softcap));
  if (max_bias != 0.0F || !std::isfinite(scale) || scale <= 0.0F || !std::isfinite(logit_softcap) ||
      logit_softcap < 0.0F)
    return std::nullopt;
  FlashAttnOwners in{};
  in.q = q;
  in.mask = mask;
  in.k[0] = k;
  in.v[0] = v;
  in.output = const_cast<ggml_tensor*>(node);
  in.logical_cohort = 1;
  in.owner_count = 1;
  in.owner_offset = 0;
  in.logit_softcap = logit_softcap;
  in.bounded_roots = false;
  in.scale = scale;
  if (!OwnerCommonMmaCompiled(q->ne[0], v->ne[0], mask->ne[0], logit_softcap)) return std::nullopt;
  if (!CheckFlashAttnOwnersCommon(in)) return std::nullopt;
  return in;
}
}  // namespace

bool SupportsSingleOwnerCommonVerify(const ggml_tensor* node) {
  return SingleOwnerCommonVerifyInputs(node).has_value();
}

std::expected<OwnerCommonPlan, KernelFailure> PlanFlashAttnSingleOwnerCommonVerify(
    const LaunchContext& launch, const ggml_tensor* node) {
  const auto in = SingleOwnerCommonVerifyInputs(node);
  if (!in) return Rejected("node is not eligible for single-owner common verify attention");
  return PlanFlashAttnOwnersCommon(launch, *in);
}

std::expected<void, KernelFailure> FlashAttnSingleOwnerCommonVerify(LaunchContext& launch,
                                                                    ggml_tensor* node) {
  const auto in = SingleOwnerCommonVerifyInputs(node);
  if (!in) return Rejected("node is not eligible for single-owner common verify attention");
  return FlashAttnOwnerRootsCommon(launch, *in);
}

std::optional<ScopedKey> FlashAttnSingleOwnerCommonVerifyScoped(const LaunchContext& launch,
                                                                const ggml_tensor* node) {
  const auto in = SingleOwnerCommonVerifyInputs(node);
  if (!in) return std::nullopt;
  return OwnerCommonScopedKey(launch, *in);
}
}  // namespace llmp::kernels::ggml
