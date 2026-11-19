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

std::expected<fa2::Tile, KernelFailure> TileOf(int device, const ggml_tensor* node) {
  if (auto checked = CheckFlashAttnFa2(node); !checked) return std::unexpected(checked.error());
  const int cc = Capability(device);
  if (!GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[device].cc) || cc < 80) {
    return detail::Rejected("FA2 prefill needs an NVIDIA Ampere-or-later device");
  }
  const fa2::Tile tile = fa2::TileFor(static_cast<int>(node->src[0]->ne[0]), cc);
  if (tile.block_m == 0 || node->src[1]->ne[1] % tile.block_n != 0) {
    return detail::Rejected("no FA2 prefill tile for this head size and device");
  }
  return tile;
}

// Where the FA2 prefill measured faster than the GGML kernel lowering would
// otherwise take (docs/experiments/m35-xm2/README.md section 2, the kernel
// tables), by device, head size, query heads a KV head and rows (from
// kFlashAttnFa2MinRows, the shortest measured chunk). Each band is at least
// 1.05x on every measured shape it covers; everything else keeps GGML's.
// Only measured (head, ratio, rows) cells enter; an unmeasured ratio or a
// shorter chunk keeps GGML's kernel even where the port likely wins.
bool Fa2MeasuredBand(int cc, const ggml_tensor* node) {
  const std::int64_t head = node->src[0]->ne[0];
  const std::int64_t ratio = node->src[0]->ne[2] / node->src[1]->ne[2];
  const std::int64_t rows = node->src[0]->ne[1];
  const bool gb10 = cc == 121;
  if (!gb10 && cc != 86) return false;  // unmeasured devices keep GGML's kernels
  switch (head) {
    case 64:
      // Ratio 1: 1.11-1.60x from 1,024 rows (sm_86, GB10); gpt-oss's 8 a KV head:
      // 1.10-1.24x on GB10 from 1,024 rows (0.93x at 256), 0.87-0.97x on sm_86.
      return rows >= 1024 && (ratio == 1 || (gb10 && ratio == 8));
    case 96:
      // Phi-3.5's ratio 1 from 256 rows (1.6-6.5x); ratio 4 at 2,048 (1.8x, 3.2x).
      return ratio == 1 || (ratio == 4 && rows >= 2048);
    case 128:
      // Ratio 1 (expanded MLA) from 256 rows (1.9-5.3x); ratio 2 at 2,048 (1.8x, 2.6x).
      // Grouped by 4 or 8, GGML's grouped tile holds (0.93-1.03x).
      return ratio == 1 || (ratio == 2 && rows >= 2048);
    case 256:
      // Ratio 1 (GLM's expanded MLA) from 256 rows (1.9-6.2x); 2 (Gemma's local
      // layers) and 6 (Qwen3.8-27B) from 256 rows on GB10 (1.45-4.5x), from
      // 1,024 on sm_86 (1.02-1.09x at 256).
      return ratio == 1 || ((ratio == 2 || ratio == 6) && (gb10 || rows >= 1024));
    default:
      return false;
  }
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
  // One opt-in per device and head size's kernel (64, 96, 128, 256).
  static PerDeviceOnce raised[4];
  const int head = static_cast<int>(node->src[0]->ne[0]);
  const int cc = Capability(launch.device());
  const int slot = head == 64 ? 0 : head == 96 ? 1 : head == 128 ? 2 : 3;
  if (!raised[slot].Ensure(launch.device(), [&] { return fa2::Prepare(head, cc); })) {
    return detail::Rejected("FA2 prefill shared memory limit");
  }
  if (node->src[3] == nullptr) return 0;
  const auto bytes = static_cast<std::uint64_t>(fa2::TileClassBytes(
      *tile, static_cast<int>(node->src[0]->ne[1]), static_cast<int>(node->src[1]->ne[1])));
  return (bytes + kBlock - 1) / kBlock * kBlock;
}

std::expected<void, KernelFailure> FlashAttnFa2(LaunchContext& launch, ggml_tensor* node) {
  auto scratch = PlanFlashAttnFa2(launch, node);
  if (!scratch) return std::unexpected(scratch.error());
  return launch.Run(base::Bytes(*scratch), [node,
                                            bytes = *scratch](ggml_backend_cuda_context& context) {
    const ggml_tensor* q = node->src[0];
    const ggml_tensor* k = node->src[1];
    const ggml_tensor* v = node->src[2];
    const ggml_tensor* mask = node->src[3];
    ggml_cuda_pool_alloc<std::uint8_t> classes(context.pool());
    if (mask != nullptr) classes.alloc(bytes);
    fa2::Args args;
    args.q = static_cast<const float*>(q->data);
    args.k = k->data;
    args.v = v->data;
    args.mask = mask != nullptr ? mask->data : nullptr;
    args.sinks = node->src[4] != nullptr ? static_cast<const float*>(node->src[4]->data) : nullptr;
    args.o = static_cast<float*>(node->data);
    args.classes = mask != nullptr ? classes.get() : nullptr;
    args.q_row = static_cast<std::int64_t>(q->nb[1] / sizeof(float));
    args.q_head = static_cast<std::int64_t>(q->nb[2] / sizeof(float));
    args.k_row = static_cast<std::int64_t>(k->nb[1] / sizeof(half));
    args.k_head = static_cast<std::int64_t>(k->nb[2] / sizeof(half));
    args.v_row = static_cast<std::int64_t>(v->nb[1] / sizeof(half));
    args.v_head = static_cast<std::int64_t>(v->nb[2] / sizeof(half));
    args.mask_row = mask != nullptr ? static_cast<std::int64_t>(mask->nb[1] / sizeof(half)) : 0;
    args.o_head = static_cast<std::int64_t>(node->nb[1] / sizeof(float));
    args.o_row = static_cast<std::int64_t>(node->nb[2] / sizeof(float));
    args.rows = static_cast<int>(q->ne[1]);
    args.cells = static_cast<int>(k->ne[1]);
    args.heads = static_cast<int>(q->ne[2]);
    args.kv_heads = static_cast<int>(k->ne[2]);
    args.scale = detail::ParamF32(node, 0);
    const bool queued =
        fa2::Launch(args, static_cast<int>(q->ne[0]), Capability(context.device), context.stream());
    GGML_ASSERT(queued);
    CUDA_CHECK(cudaGetLastError());
  });
}

}  // namespace llmp::kernels::ggml
