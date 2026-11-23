// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// Independent owner roots with the pinned shared group-one MMA tile algorithm.
// Stream-K geometry uses physical KV heads and actual GQA, not a model shape.
#include <algorithm>
#include <climits>
#include <cstdint>

#include "fattn-mma-f16.cuh"
#include "kernels/ggml/fattn_owner_common.h"
#include "kernels/ggml/fattn_owner_kernel.cuh"
#include "kernels/ggml/fattn_owner_range.cuh"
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
  auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(plan.shared_bytes));
  if (status == cudaSuccess)
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&plan.blocks_per_sm, kernel, threads,
                                                           plan.shared_bytes);
  if (status != cudaSuccess || plan.blocks_per_sm <= 0)
    return std::unexpected(
        KernelFailure{.error = KernelError::kUnknown, .detail = "owner MMA resource query failed"});
  return {};
}

template <int DKQ, int DV, int Columns, int Group, bool Softcap, bool Bounded = false>
void Queue(ggml_backend_cuda_context& ctx, const FlashAttnOwners& in, const OwnerCommonPlan& plan) {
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
  // the original case's one int a tile (fattn_owner_range.cuh).
  maximum.alloc(static_cast<std::size_t>(query_tiles * owners));
  const ggml_cuda_kernel_launch_params mask_launch(
      dim3(static_cast<unsigned>(query_tiles), static_cast<unsigned>(owners), 1), dim3(32, 1, 1), 0,
      stream);
  ggml_cuda_kernel_launch(llmp_fattn_owner::owner_mask_range<Columns>, mask_launch,
                          static_cast<const half2*>(in.mask->data), maximum.ptr, cells, batch,
                          static_cast<std::int64_t>(in.mask->nb[1] / sizeof(half2)),
                          static_cast<std::int64_t>(in.mask->nb[3] / sizeof(half2)));
  CUDA_CHECK(cudaGetLastError());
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
      in.sinks != nullptr ? static_cast<const char*>(in.sinks->data) : nullptr, maximum.ptr,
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
  if constexpr (D == 128 || D == 64 || D == 256) {
    if (OwnerGrouped(in)) return call.template operator()<D, D, 1, kOwnerGroup, false, Bounded>();
  }
  if constexpr (D == 256 || D == 512) {
    if (OwnerGrouped4(in)) return call.template operator()<D, D, 2, 4, false, Bounded>();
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
  OwnerCommonPlan plan;
  if (OwnerGrouped16(in)) {
    plan.group = 16;
    plan.columns = 1;
  } else if (OwnerGrouped(in)) {
    plan.group = kOwnerGroup;
    plan.columns = 1;
  } else if (OwnerGrouped4(in)) {
    plan.group = 4;
    plan.columns = 2;
  } else {
    plan.group = 1;
    plan.columns = in.q->ne[1] <= 8 ? 8 : 32;
  }
  plan.query_tiles = static_cast<int>((in.q->ne[1] + plan.columns - 1) / plan.columns);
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

  const auto round = [](std::uint64_t n) { return (n + 255) / 256 * 256; };
  if (in.bounded_roots) {
    plan.blocks = plan.tiles;
    plan.scratch = round(std::uint64_t(plan.query_tiles) * in.owner_count * sizeof(int));
    return plan;
  }

  const auto max_blocks = std::int64_t(plan.blocks_per_sm) * device.nsm;
  if (max_blocks <= 0 || max_blocks > INT_MAX)
    return Rejected("owner common MMA exceeds occupancy grid arithmetic");
  const auto raw = std::min(max_blocks, std::int64_t(plan.kv_tiles) * tiles);
  const auto rounded = raw / tiles * tiles;
  const auto loss = rounded > 0 ? 100 * (raw - rounded) / raw : 100;
  const auto blocks = loss <= 5 ? rounded : raw;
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

std::expected<void, KernelFailure> FlashAttnOwnerRootsCommon(LaunchContext& launch,
                                                             const FlashAttnOwners& in) {
  auto plan = PlanFlashAttnOwnersCommon(launch, in);
  if (!plan) return std::unexpected(plan.error());
  const bool mma =
      OwnerCommonMmaCompiled(in.q->ne[0], in.v[0]->ne[0], in.mask->ne[0], in.logit_softcap) &&
      (!in.bounded_roots || AllKvCellsAligned(in));
  return launch.Run(base::Bytes(plan->scratch), [&](ggml_backend_cuda_context& context) {
    if (!mma) {
      if (in.bounded_roots) {
        QueueRuntime<true>(context, in);
      } else {
        QueueRuntime<false>(context, in);
      }
      return;
    }
    if (in.bounded_roots) {
      (void)Dispatch<true>(
          in,
          [&]<int DKQ, int DV, int Columns, int Group, bool Softcap, bool Bounded>()
              -> std::expected<void, KernelFailure> {
            Queue<DKQ, DV, Columns, Group, Softcap, true>(context, in, *plan);
            return {};
          });
    } else {
      (void)Dispatch<false>(
          in,
          [&]<int DKQ, int DV, int Columns, int Group, bool Softcap, bool Bounded>()
              -> std::expected<void, KernelFailure> {
            Queue<DKQ, DV, Columns, Group, Softcap, false>(context, in, *plan);
            return {};
          });
    }
  });
}
}  // namespace llmp::kernels::ggml
