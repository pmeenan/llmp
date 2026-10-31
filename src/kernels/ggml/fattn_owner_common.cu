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
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {
namespace {
using detail::Rejected;
using llmp_fattn_owner::flash_attn_owner_f16;
template <int D, int Columns, bool Softcap>
std::expected<void, KernelFailure> Resources(int device, OwnerCommonPlan& plan) {
  constexpr int cols = Columns;
  const int cc = ggml_cuda_info().devices[device].cc;
  const int threads = ggml_cuda_fattn_mma_get_nthreads(D, D, cols, cc);
  const int batch = ggml_cuda_fattn_mma_get_nbatch_fa(D, D, cols, cc);
  const int k2 = ggml_cuda_fattn_mma_get_nbatch_K2(D, D, cols, cc);
  const int v2 = ggml_cuda_fattn_mma_get_nbatch_V2(D, D, cols, cc);
  const int combine = ggml_cuda_fattn_mma_get_nbatch_combine(D, D, cols, cc);
  const bool q_in_reg = ggml_cuda_fattn_mma_get_Q_in_reg(D, D, cols, cc);
  const int stages = ggml_cuda_fattn_mma_get_nstages(D, D, Columns, 1, cc);
  const int warp = ggml_cuda_info().devices[device].warp_size;
  if (warp != 32 || threads % warp != 0) return Rejected("owner MMA requires a 32-lane warp");
  const int warps = threads / warp;
  const bool swizzled = ggml_cuda_fattn_mma_get_swizzled(D, D, cols, cc);
  const int tile_k = swizzled ? k2 : k2 + 4;
  const int tile_v = swizzled ? v2 : v2 + 4;
  const auto size = [](int value) { return static_cast<std::size_t>(value); };
  const std::size_t kv1 = size(batch) * size(std::max(tile_k, tile_v)) * sizeof(half2);
  const std::size_t kv2 = size(batch) * size(tile_k + tile_v) * sizeof(half2);
  const std::size_t q = std::size_t(cols) * (D / 2 + 4) * sizeof(half2);
  const std::size_t mask = size(Columns) * size(batch / 2 + 4) * sizeof(half2);
  const std::size_t join =
      size(warps) * size(std::min(cols, get_cols_per_warp(cc))) * size(combine + 4) * sizeof(half2);
  const auto kv = stages <= 1 ? kv1 : kv2;
  plan.shared_bytes = std::max(join, q_in_reg ? std::max(q, kv + mask) : q + kv + mask);
  plan.threads = threads;
  const auto kernel = flash_attn_owner_f16<D, D, Columns, 1, Softcap, false, false, false, true>;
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

template <int D, int Columns, bool Softcap>
void Queue(ggml_backend_cuda_context& ctx, const FlashAttnOwners& in, const OwnerCommonPlan& plan) {
  auto stream = ctx.stream();
  ggml_cuda_pool_alloc<int> maximum(ctx.pool());
  ggml_cuda_pool_alloc<float2> metadata(ctx.pool());
  const int heads = static_cast<int>(in.q->ne[2]);
  const int kvheads = static_cast<int>(in.k[0]->ne[2]);
  const int gqa = heads / kvheads;
  const int gqa_tiles = gqa;  // one query head per compiled tile
  const int owners = static_cast<int>(in.owner_count);
  const int query_rows = static_cast<int>(in.q->ne[1]);
  const int query_tiles = (query_rows + Columns - 1) / Columns;
  const int cells = static_cast<int>(in.mask->ne[0]);
  const int tiles = query_tiles * gqa_tiles * kvheads * owners;
  const int batch =
      ggml_cuda_fattn_mma_get_nbatch_fa(D, D, Columns, ggml_cuda_info().devices[ctx.device].cc);
  const int kvtiles = (cells + batch - 1) / batch;
  const auto blocks = static_cast<unsigned>(plan.blocks);
  maximum.alloc(static_cast<std::size_t>(query_tiles * owners));
  const ggml_cuda_kernel_launch_params mask_launch(
      dim3(static_cast<unsigned>(query_tiles), static_cast<unsigned>(owners), 1),
      dim3(FATTN_KQ_STRIDE / 2, 1, 1), 0, stream);
  ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<Columns>, mask_launch,
                          static_cast<const half2*>(in.mask->data), maximum.ptr,
                          cells / FATTN_KQ_STRIDE, in.mask->nb[1] / sizeof(half2),
                          in.mask->nb[3] / sizeof(half2));
  CUDA_CHECK(cudaGetLastError());
  if (tiles % plan.blocks != 0) metadata.alloc(std::size_t(blocks) * Columns * (2 + D / 2));
  llmp_fattn_owner::OwnerBases bases{};
  for (std::size_t owner = 0; owner < in.owner_count; ++owner) {
    bases.k[owner] = static_cast<const char*>(in.k[owner]->data);
    bases.v[owner] = static_cast<const char*>(in.v[owner]->data);
  }
  const auto* k = in.k[0];
  const auto* v = in.v[0];
  const ggml_cuda_kernel_launch_params main_launch(
      dim3(blocks, 1, 1), dim3(32, static_cast<unsigned>(plan.threads / 32), 1), plan.shared_bytes,
      stream);
  // Match the original case's constants and dimensions exactly. ne13 is a
  // logical stream count only; no contiguous K/V sequence span is accessed.
  ggml_cuda_kernel_launch(
      flash_attn_owner_f16<D, D, Columns, 1, Softcap, false, false, false, true>, main_launch,
      static_cast<const char*>(in.q->data), bases, static_cast<const char*>(in.mask->data),
      static_cast<const char*>(nullptr), maximum.ptr, static_cast<float*>(in.output->data),
      metadata.ptr, 1.0f, 0.0f, 1.0f, 1.0f, static_cast<std::uint32_t>(heads),
      static_cast<float>(in.logit_softcap), D,
      init_fastdiv_values(static_cast<std::uint64_t>(query_rows)), heads, owners,
      static_cast<std::int32_t>(in.q->nb[1]), static_cast<std::int32_t>(in.q->nb[2]),
      static_cast<std::int32_t>(in.q->nb[3]), D, cells, kvheads, owners,
      static_cast<std::int32_t>(k->nb[1]), static_cast<std::int32_t>(k->nb[2]),
      static_cast<std::int64_t>(k->nb[3]), static_cast<std::int32_t>(v->nb[1]),
      static_cast<std::int32_t>(v->nb[2]), static_cast<std::int64_t>(v->nb[3]),
      static_cast<std::int32_t>(in.mask->ne[1]), 1, owners,
      static_cast<std::int32_t>(in.mask->nb[1]), static_cast<std::int32_t>(in.mask->nb[2]),
      static_cast<std::int64_t>(in.mask->nb[3]));
  CUDA_CHECK(cudaGetLastError());
  if (plan.blocks % tiles == 0 && plan.blocks > tiles) {
    const ggml_cuda_kernel_launch_params fixup(dim3(static_cast<unsigned>(tiles), Columns, 1),
                                               dim3(D, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(
        flash_attn_stream_k_fixup_uniform<D, Columns, 1>, fixup,
        static_cast<float*>(in.output->data), metadata.ptr, query_rows, heads, kvheads, plan.blocks,
        gqa, plan.blocks / tiles,
        init_fastdiv_values(static_cast<std::uint64_t>(query_tiles * gqa_tiles * kvheads)),
        init_fastdiv_values(static_cast<std::uint64_t>(query_tiles * gqa_tiles)),
        init_fastdiv_values(static_cast<std::uint64_t>(query_tiles)));
  } else if (tiles % plan.blocks != 0) {
    const ggml_cuda_kernel_launch_params fixup(dim3(blocks, Columns, 1), dim3(D, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(
        flash_attn_stream_k_fixup_general<D, Columns, 1>, fixup,
        static_cast<float*>(in.output->data), metadata.ptr, query_rows, heads, gqa, kvtiles * tiles,
        init_fastdiv_values(
            static_cast<std::uint64_t>(kvtiles * query_tiles * gqa_tiles * kvheads)),
        init_fastdiv_values(static_cast<std::uint64_t>(kvtiles * query_tiles * gqa_tiles)),
        init_fastdiv_values(static_cast<std::uint64_t>(kvtiles * query_tiles)),
        init_fastdiv_values(static_cast<std::uint64_t>(kvtiles)));
  }
  CUDA_CHECK(cudaGetLastError());
}
// This list describes built template instances. It neither chooses a GQA
// ratio nor identifies a family. Capability and runtime validation share the
// shape contract; dispatch rejects rather than inventing an uncompiled case.
// Explicit returns prevent NVCC 13.4.92 from instantiating generated kernel
// wrappers during host-side return deduction before their specializations (RE-065).
template <int D, class Call>
std::expected<void, KernelFailure> DispatchColumns(const FlashAttnOwners& in, Call&& call) {
  const auto column = [&]<int Columns>() -> std::expected<void, KernelFailure> {
    if constexpr (D == 128 || D == 256 || D == 512) {
      if (in.logit_softcap != 0) return call.template operator()<D, Columns, true>();
    }
    return call.template operator()<D, Columns, false>();
  };
  return in.q->ne[1] <= 8 ? column.template operator()<8>() : column.template operator()<32>();
}
template <class Call>
std::expected<void, KernelFailure> Dispatch(const FlashAttnOwners& in, Call&& call) {
  switch (in.q->ne[0]) {
    case 64:
      return DispatchColumns<64>(in, call);
    case 80:
      return DispatchColumns<80>(in, call);
    case 96:
      return DispatchColumns<96>(in, call);
    case 112:
      return DispatchColumns<112>(in, call);
    case 128:
      return DispatchColumns<128>(in, call);
    case 192:
      return DispatchColumns<192>(in, call);
    case 256:
      return DispatchColumns<256>(in, call);
    case 512:
      return DispatchColumns<512>(in, call);
  }
  return Rejected("owner common MMA has no compiled head");
}
}  // namespace

std::expected<OwnerCommonPlan, KernelFailure> PlanFlashAttnOwnersCommon(const LaunchContext& launch,
                                                                        const FlashAttnOwners& in) {
  if (auto checked = CheckFlashAttnOwnersCommon(in); !checked)
    return std::unexpected(checked.error());
  const auto& device = ggml_cuda_info().devices[launch.device()];
  if (!GGML_CUDA_CC_IS_NVIDIA(device.cc) || !turing_mma_available(device.cc) || device.nsm <= 0)
    return Rejected("owner common MMA requires Turing+ tensor cores");
  OwnerCommonPlan plan;
  plan.columns = in.q->ne[1] <= 8 ? 8 : 32;
  plan.query_tiles = static_cast<int>((in.q->ne[1] + plan.columns - 1) / plan.columns);
  plan.gqa = static_cast<int>(in.q->ne[2] / in.k[0]->ne[2]);
  if (auto result = Dispatch(in,
                             [&]<int D, int Columns, bool Softcap>() {
                               return Resources<D, Columns, Softcap>(launch.device(), plan);
                             });
      !result)
    return std::unexpected(result.error());
  const auto batch = ggml_cuda_fattn_mma_get_nbatch_fa(
      static_cast<int>(in.q->ne[0]), static_cast<int>(in.q->ne[0]), plan.columns, device.cc);
  if (batch <= 0 || in.mask->ne[0] % batch != 0)
    return Rejected("owner common MMA needs complete compiled KV tiles");
  plan.kv_tiles = static_cast<int>(in.mask->ne[0] / batch);
  // Pin the same integer-intermediate bounds as the common shared launcher:
  // efficiency multiplies tiles by 100; kbc advances one KV tile range and
  // forms kb0_start + kbc_stop before subtracting the current iterator.
  const std::int64_t tiles =
      std::int64_t(plan.query_tiles) * plan.gqa * in.k[0]->ne[2] * in.owner_count;
  if (tiles <= 0 || tiles > INT_MAX / 100 ||
      plan.kv_tiles > (std::int64_t(INT_MAX) + 1) / (tiles + 1))
    return Rejected("owner common MMA exceeds signed stream-K iteration arithmetic");
  plan.tiles = static_cast<int>(tiles);
  const auto max_blocks = std::int64_t(plan.blocks_per_sm) * device.nsm;
  if (max_blocks <= 0 || max_blocks > INT_MAX)
    return Rejected("owner common MMA exceeds occupancy grid arithmetic");
  const auto raw = std::min(max_blocks, std::int64_t(plan.kv_tiles) * tiles);
  const auto rounded = raw / tiles * tiles;
  const auto loss = rounded > 0 ? 100 * (raw - rounded) / raw : 100;
  const auto blocks = loss <= 5 ? rounded : raw;
  if (blocks <= 0 || blocks > INT_MAX) return Rejected("owner common MMA has an invalid grid");
  plan.blocks = static_cast<int>(blocks);
  const auto round = [](std::uint64_t n) { return (n + 255) / 256 * 256; };
  plan.scratch = round(std::uint64_t(plan.query_tiles) * in.owner_count * sizeof(int));
  if (tiles % blocks != 0) {
    const auto metadata = std::uint64_t(blocks) * static_cast<std::uint64_t>(plan.columns) *
                          static_cast<std::uint64_t>(2 + in.q->ne[0] / 2) * sizeof(float2);
    // Metadata is indexed by signed integers in both pinned fixup kernels.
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
  return launch.Run(base::Bytes(plan->scratch), [&](ggml_backend_cuda_context& context) {
    // The checked dispatcher cannot fail after its plan was selected.
    (void)Dispatch(in,
                   [&]<int D, int Columns, bool Softcap>() -> std::expected<void, KernelFailure> {
                     Queue<D, Columns, Softcap>(context, in, *plan);
                     return {};
                   });
  });
}
}  // namespace llmp::kernels::ggml
