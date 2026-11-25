// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// XM2: the FA2-class prefill attention (fa2_prefill.h) under llmpalooza's
// dispatch, as a flash_attn_ext node's kernel (ops_ext.h FlashAttnFa2).

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/fa2_prefill.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/validate_ext.h"
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {
namespace {

constexpr std::uint64_t kBlock = 256;  // the pool's block boundary (launch.h)

// GGML's compute capability (100 * major + 10 * minor) as major * 10 + minor.
int Capability(int device) { return ggml_cuda_info().devices[device].cc / 10; }

// The mask planes a node classifies: one an image of a batch whose mask has
// a plane an image (slice IMGB), else the one plane every image shares.
int MaskPlanes(const ggml_tensor* node) {
  return node->src[3] != nullptr && node->src[3]->ne[3] > 1 ? static_cast<int>(node->src[3]->ne[3])
                                                            : 1;
}

std::expected<fa2::Tile, KernelFailure> TileOf(int device, const ggml_tensor* node) {
  if (auto checked = CheckFlashAttnFa2(node); !checked) return std::unexpected(checked.error());
  const int cc = Capability(device);
  if (!GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[device].cc) || cc < 80) {
    return detail::Rejected("FA2 prefill needs an NVIDIA Ampere-or-later device");
  }
  const fa2::Tile tile =
      fa2::TileFor(static_cast<int>(node->src[0]->ne[0]), cc, ggml_cuda_info().devices[device].nsm,
                   static_cast<int>(node->src[0]->ne[1]), static_cast<int>(node->src[0]->ne[2]),
                   node->src[3] != nullptr);
  const bool need_even_cells = node->src[3] != nullptr || node->src[0]->ne[0] == 512;
  if (tile.block_m == 0 || (need_even_cells && node->src[1]->ne[1] % tile.block_n != 0)) {
    return detail::Rejected("no FA2 prefill tile for this head size and device");
  }
  return tile;
}

// Where the FA2 prefill measured faster than the GGML kernel lowering would
// otherwise take (docs/experiments/m35-xm2b/README.md, the band screen: two
// runs of 128, 256, 1,024 and 4,096 rows a (head, ratio) cell, causal over
// 2,048 cells of history), by device, head size, query heads a KV head and
// rows: the fewest rows from which every measured chunk was at least 1.05x in
// both runs. 0 keeps GGML's kernel: an unmeasured ratio or device, or a cell
// that never cleared 1.05x. Below 128 rows (unmeasured) GGML's kernels stay.
std::int64_t Fa2BandMinRows(int cc, std::int64_t head, std::int64_t ratio) {
  struct Cell {
    std::int64_t head, ratio, gb10, sm86;  // the first in-band rows, 0 never
  };
  static constexpr Cell kCells[] = {
      // D64: GB10 1.06-3.2x from 128 rows across GQA ratios 1..8 and 16; sm_86
      // ratio 1 from 1,024 (1.6x), 8 only at 4,096 (1.10x; 1.03-1.05x below),
      // 16 never (1.03-1.09x).
      {64, 1, 128, 1024},
      {64, 2, 128, 0},
      {64, 3, 128, 0},
      {64, 4, 128, 0},
      {64, 5, 128, 0},
      {64, 6, 128, 0},
      {64, 7, 128, 0},
      {64, 8, 128, 4096},
      {64, 16, 128, 0},
      // D96 (Phi-3.5): ratio 1 from 256 (GB10 1.26-3.3x) or 1,024 (sm_86 1.7-1.9x);
      // ratio 4 from 128 (1.4-4.3x).
      {96, 1, 256, 1024},
      {96, 4, 128, 128},
      // D128: ratios GGML runs group-one at (1, 2, 5-7) 1.16-4.0x on GB10 from
      // 128 rows; sm_86 from 1,024 (1), 256 (2) or 128 (5-7). Ratio 3 (GGML's
      // 4-column tile) 1.31-1.83x on GB10, from 1,024 on sm_86 (1.00x at 256).
      // Grouped by 4 or 8: 1.10-1.17x on GB10 at 4,096 rows, 1.02-1.06x at
      // 256-1,024; never on sm_86 (0.98-1.06x).
      {128, 1, 128, 1024},
      {128, 2, 128, 256},
      {128, 3, 128, 1024},
      {128, 4, 4096, 0},
      {128, 5, 128, 128},
      {128, 6, 128, 128},
      {128, 7, 128, 128},
      {128, 8, 4096, 0},
      // D256: ratio 1 (GLM's expanded MLA) from 128 on GB10 (1.24-5.8x), 1,024
      // on sm_86; ratios 2, 3, 4 and 6 from 256 (GB10 1.33-3.35x; sm_86 1.06-1.48x
      // but ratio 4 1.03-1.12x, never).
      {256, 1, 128, 1024},
      {256, 2, 256, 256},
      {256, 3, 256, 256},
      {256, 4, 256, 0},
      {256, 6, 256, 256},
      {256, 8, 256, 0},
      // D512: warp-split-D 64x32 tile (4 M-warps x 2 D-warps) on GB10.
      {512, 1, 128, 0},
      {512, 2, 128, 0},
      {512, 4, 128, 0},
      {512, 8, 128, 0},
  };
  const bool gb10 = cc == 121;
  if (!gb10 && cc != 86) return 0;  // unmeasured devices keep GGML's kernels
  for (const Cell& cell : kCells) {
    if (cell.head == head && cell.ratio == ratio) return gb10 ? cell.gb10 : cell.sm86;
  }
  return 0;
}

bool Fa2MeasuredBand(int cc, const ggml_tensor* node) {
  const std::int64_t first =
      Fa2BandMinRows(cc, node->src[0]->ne[0], node->src[0]->ne[2] / node->src[1]->ne[2]);
  return first != 0 && node->src[0]->ne[1] >= first;
}

enum class Fa2Policy { kMeasured, kOff, kOn };

// LLMP_DIAGNOSTIC_FA2_PREFILL (runtime/commands.cc checks it at start): `off`
// never selects the FA2 prefill, `on` wherever its check takes a prompt node,
// `measured` (the default) where the bands below put it.
Fa2Policy PolicyFromEnvironment() {
  static Fa2Policy policy = Fa2Policy::kMeasured;
  static std::once_flag once;
  std::call_once(once, [] {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): once, before this process's first plan
    const char* text = std::getenv("LLMP_DIAGNOSTIC_FA2_PREFILL");
    if (text == nullptr) return;
    const std::string_view value(text);
    if (value == "off") {
      policy = Fa2Policy::kOff;
    } else if (value == "on") {
      policy = Fa2Policy::kOn;
    } else if (value != "measured") {
      // A mistyped A/B arm must not silently run the default.
      std::fprintf(stderr, "LLMP_DIAGNOSTIC_FA2_PREFILL='%s' is off, measured or on\n", text);
      std::abort();
    }
  });
  return policy;
}

}  // namespace

bool FlashAttnFa2Selected(const LaunchContext& launch, const ggml_tensor* node) {
  const Fa2Policy policy = PolicyFromEnvironment();
  if (policy == Fa2Policy::kOff || node->src[0] == nullptr || node->src[1] == nullptr ||
      node->src[0]->ne[1] < kFlashAttnFa2MinRows || !TileOf(launch.device(), node))
    return false;
  if (policy == Fa2Policy::kOn) return true;
  return Fa2MeasuredBand(Capability(launch.device()), node);
}

std::expected<std::uint64_t, KernelFailure> PlanFlashAttnFa2(const LaunchContext& launch,
                                                             const ggml_tensor* node) {
  auto tile = TileOf(launch.device(), node);
  if (!tile) return std::unexpected(tile.error());
  // One opt-in per device and head size's kernel (64, 96, 128, 256, 512).
  static PerDeviceOnce raised[5];
  const int head = static_cast<int>(node->src[0]->ne[0]);
  const int cc = Capability(launch.device());
  const int slot = head == 64 ? 0 : head == 96 ? 1 : head == 128 ? 2 : head == 256 ? 3 : 4;
  if (!raised[slot].Ensure(launch.device(), [&] { return fa2::Prepare(head, cc); })) {
    return detail::Rejected("FA2 prefill shared memory limit");
  }
  if (node->src[3] == nullptr) return 0;
  const auto bytes = static_cast<std::uint64_t>(
      fa2::TileClassBytes(*tile, static_cast<int>(node->src[0]->ne[1]),
                          static_cast<int>(node->src[1]->ne[1]), MaskPlanes(node)));
  return (bytes + kBlock - 1) / kBlock * kBlock;
}

std::optional<ScopedKey> FlashAttnFa2Scoped(const LaunchContext& launch, const ggml_tensor* node) {
  const ggml_tensor* mask = node->src[3];
  if (mask == nullptr || node->src[0] == nullptr || node->src[1] == nullptr) return std::nullopt;
  auto tile = TileOf(launch.device(), node);
  if (!tile) return std::nullopt;
  const int rows = static_cast<int>(node->src[0]->ne[1]);
  const int cells = static_cast<int>(node->src[1]->ne[1]);
  const int planes = MaskPlanes(node);
  // ggml_view_* keeps the root as view_src and the offset from it; an image
  // batch's planes (their count and stride) are part of the classification.
  return ScopedKey{
      .source = mask->view_src != nullptr ? mask->view_src : mask,
      .shape = {static_cast<std::int64_t>(mask->view_src != nullptr ? mask->view_offs : 0),
                static_cast<std::int64_t>(mask->nb[1]), rows, cells, tile->block_m, tile->block_n,
                planes, planes > 1 ? static_cast<std::int64_t>(mask->nb[3]) : 0},
      .bytes = fa2::TileClassBytes(*tile, rows, cells, planes)};
}

std::expected<void, KernelFailure> FlashAttnFa2(LaunchContext& launch, ggml_tensor* node) {
  auto scratch = PlanFlashAttnFa2(launch, node);
  if (!scratch) return std::unexpected(scratch.error());
  // XM2c: the step-scoped classification the plan shares among the nodes on
  // this mask (executor.h PlanStepScoped): the first of a run writes it, the
  // others skip the pre-pass. Without one, the pool holds this node's own.
  const LaunchContext::Scoped scoped =
      node->src[3] != nullptr ? launch.scoped() : LaunchContext::Scoped{};
  if (scoped.bytes != 0) {
    auto key = FlashAttnFa2Scoped(launch, node);
    if (!key || key->bytes != scoped.bytes)
      return detail::Rejected("the step-scoped mask classification is not this node's");
  }
  const std::uint64_t pool = scoped.bytes != 0 ? 0 : *scratch;
  return launch.Run(base::Bytes(pool), [node, bytes = pool,
                                        scoped](ggml_backend_cuda_context& context) {
    const ggml_tensor* q = node->src[0];
    const ggml_tensor* k = node->src[1];
    const ggml_tensor* v = node->src[2];
    const ggml_tensor* mask = node->src[3];
    ggml_cuda_pool_alloc<std::uint8_t> classes(context.pool());
    if (mask != nullptr && scoped.bytes == 0) classes.alloc(bytes);
    fa2::Args args;
    args.q = static_cast<const float*>(q->data);
    args.k = k->data;
    args.v = v->data;
    args.mask = mask != nullptr ? mask->data : nullptr;
    args.sinks = node->src[4] != nullptr ? static_cast<const float*>(node->src[4]->data) : nullptr;
    args.o = static_cast<float*>(node->data);
    args.classes =
        mask == nullptr ? nullptr
        : scoped.bytes != 0
            ? reinterpret_cast<std::uint32_t*>(static_cast<std::uintptr_t>(scoped.address))
            : reinterpret_cast<std::uint32_t*>(classes.get());
    args.classes_ready = mask != nullptr && scoped.bytes != 0 && scoped.ready;
    args.q_row = static_cast<std::int64_t>(q->nb[1] / sizeof(float));
    args.q_head = static_cast<std::int64_t>(q->nb[2] / sizeof(float));
    args.k_row = static_cast<std::int64_t>(k->nb[1] / sizeof(half));
    args.k_head = static_cast<std::int64_t>(k->nb[2] / sizeof(half));
    args.v_row = static_cast<std::int64_t>(v->nb[1] / sizeof(half));
    args.v_head = static_cast<std::int64_t>(v->nb[2] / sizeof(half));
    args.mask_row = mask != nullptr ? static_cast<std::int64_t>(mask->nb[1] / sizeof(half)) : 0;
    args.o_head = static_cast<std::int64_t>(node->nb[1] / sizeof(float));
    args.o_row = static_cast<std::int64_t>(node->nb[2] / sizeof(float));
    // An image batch (q ne[3]): each image its own attention; a mask of one
    // plane serves every image (classified once, stride 0).
    args.images = static_cast<int>(q->ne[3]);
    args.q_image = static_cast<std::int64_t>(q->nb[3] / sizeof(float));
    args.k_image = static_cast<std::int64_t>(k->nb[3] / sizeof(half));
    args.v_image = static_cast<std::int64_t>(v->nb[3] / sizeof(half));
    args.o_image = static_cast<std::int64_t>(node->nb[3] / sizeof(float));
    args.mask_image = mask != nullptr && mask->ne[3] > 1
                          ? static_cast<std::int64_t>(mask->nb[3] / sizeof(half))
                          : 0;
    args.rows = static_cast<int>(q->ne[1]);
    args.cells = static_cast<int>(k->ne[1]);
    args.heads = static_cast<int>(q->ne[2]);
    args.kv_heads = static_cast<int>(k->ne[2]);
    args.scale = detail::ParamF32(node, 0);
    args.softcap = detail::ParamF32(node, 2);
    const bool queued = fa2::Launch(args, static_cast<int>(q->ne[0]), Capability(context.device),
                                    ggml_cuda_info().devices[context.device].nsm, context.stream());
    GGML_ASSERT(queued);
    CUDA_CHECK(cudaGetLastError());
  });
}

}  // namespace llmp::kernels::ggml
