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
#include "execution/registry.h"
#include "kernels/ggml/fa2_prefill.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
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

bool ExtractCausalRingMask(const ggml_tensor* mask, fa2::AnalyticalMask* out) {
  if (mask == nullptr || mask->ne[3] != 1) return false;
  const ggml_tensor* root = mask;
  std::size_t byte_offs = 0;
  while (root->view_src != nullptr) {
    byte_offs += root->view_offs;
    root = root->view_src;
  }
  if (LlmpOpOf(root) != LlmpOp::kCausalMask || !CausalMaskFits(root)) return false;
  if (mask->type != root->type || mask->ne[0] != root->ne[0] || mask->nb[0] != root->nb[0] ||
      mask->nb[1] != root->nb[1] || mask->nb[1] == 0 || (byte_offs % mask->nb[1]) != 0) {
    return false;
  }
  const std::int64_t row_off = static_cast<std::int64_t>(byte_offs / mask->nb[1]);
  if (row_off < 0 || row_off > root->ne[1]) return false;
  if (out != nullptr) {
    if (root->src[0] == nullptr || root->src[0]->data == nullptr) return false;
    out->kind = fa2::AnalyticalMaskKind::kCausalRing;
    out->q_pos = static_cast<const std::int32_t*>(root->src[0]->data);
    out->first = LlmpOpInt(root, 0);
    out->row_offset = static_cast<int>(row_off);
    out->rows = LlmpOpInt(root, 1);
    out->capacity = LlmpOpInt(root, 2);
    out->window = LlmpOpInt(root, 3);
    out->limit = LlmpOpInt(root, 4);
    out->policy = LlmpOpInt(root, 6);
  }
  return true;
}

bool ExtractDecisionMask(const ggml_tensor* mask, fa2::AnalyticalMask* out) {
  if (mask == nullptr || mask->ne[3] != 1) return false;
  const ggml_tensor* root = mask;
  while (root->view_src != nullptr) {
    if (root->view_offs != 0) return false;
    root = root->view_src;
  }
  if (LlmpOpOf(root) != LlmpOp::kDecisionMask || !DecisionMaskFits(root)) return false;
  if (out != nullptr) {
    if (root->src[0] == nullptr || root->src[0]->data == nullptr || root->src[1] == nullptr ||
        root->src[1]->data == nullptr) {
      return false;
    }
    out->kind = fa2::AnalyticalMaskKind::kDecision;
    out->q_tags = static_cast<const std::int32_t*>(root->src[0]->data);
    out->cell_tags = static_cast<const std::int32_t*>(root->src[1]->data);
    out->rows = static_cast<int>(root->src[0]->ne[1]);
  }
  return true;
}

bool DecisionMaskUsesFa2(const ggml_tensor* node) {
  if (node == nullptr || node->src[0] == nullptr || node->src[1] == nullptr ||
      node->src[3] == nullptr) {
    return false;
  }
  if (!ExtractDecisionMask(node->src[3], nullptr)) return false;
  return node->src[0]->ne[1] >= kDecisionMaskFa2MinRows ||
         node->src[1]->ne[1] >= kDecisionMaskFa2MinCells;
}

std::expected<fa2::Tile, KernelFailure> TileOf(int device, const ggml_tensor* node) {
  if (auto checked = CheckFlashAttnFa2(node); !checked) return std::unexpected(checked.error());
  const int cc = Capability(device);
  const std::uint32_t features = execution::FeaturesForArch(static_cast<std::uint32_t>(cc));
  if (!GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[device].cc) ||
      (features & execution::kF16Mma) == 0U) {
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
// Table lives in fa2_prefill.h (fa2::BandMinRows) so capabilities and planning
// share one source of truth.
bool Fa2MeasuredBand(int cc, const ggml_tensor* node) {
  const std::uint32_t features = execution::FeaturesForArch(static_cast<std::uint32_t>(cc));
  const std::int64_t first =
      fa2::BandMinRows((features & execution::kF16Mma) != 0U, (features & execution::kTma) != 0U,
                       node->src[0]->ne[0], node->src[0]->ne[2] / node->src[1]->ne[2]);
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
      !TileOf(launch.device(), node))
    return false;
  if (DecisionMaskUsesFa2(node)) return true;
  if (node->src[0]->ne[1] < kFlashAttnFa2MinRows) return false;
  if (policy == Fa2Policy::kOn) return true;
  return Fa2MeasuredBand(Capability(launch.device()), node);
}

bool FlashAttnFa2DecisionSelected(const LaunchContext& launch, std::int64_t head_dim,
                                  std::int64_t q_rows, std::int64_t cells, std::int64_t heads) {
  if (PolicyFromEnvironment() == Fa2Policy::kOff) return false;
  if (head_dim != 64 && head_dim != 96 && head_dim != 128 && head_dim != 256 && head_dim != 512) {
    return false;
  }
  if (q_rows < kDecisionMaskFa2MinRows && cells < kDecisionMaskFa2MinCells) return false;
  if (cells <= 0 || (cells % 128) != 0 || heads <= 0 || heads > 65535 ||
      q_rows <= 0 || (q_rows + 63) / 64 > 65535) {
    return false;
  }
  const int device = launch.device();
  const int cc = Capability(device);
  const std::uint32_t features = execution::FeaturesForArch(static_cast<std::uint32_t>(cc));
  if (!GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[device].cc) ||
      (features & execution::kF16Mma) == 0U) {
    return false;
  }
  const fa2::Tile tile =
      fa2::TileFor(static_cast<int>(head_dim), cc, ggml_cuda_info().devices[device].nsm,
                   static_cast<int>(q_rows), static_cast<int>(heads), /*has_mask=*/true);
  return tile.block_m != 0 && (cells % tile.block_n == 0);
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

namespace {

std::expected<void, KernelFailure> FlashAttnFa2Impl(LaunchContext& launch, ggml_tensor* node,
                                                    ggml_tensor* out_conv, bool q_f16_packed) {
  if (out_conv != nullptr) {
    auto checked = q_f16_packed ? CheckFlashAttnFa2F16QOut(node, out_conv)
                                : CheckFlashAttnFa2Out(node, out_conv);
    if (!checked) return std::unexpected(checked.error());
  } else if (q_f16_packed) {
    if (auto checked = CheckFlashAttnFa2F16Q(node); !checked) {
      return std::unexpected(checked.error());
    }
  }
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
  return launch.Run(base::Bytes(pool), [node, out_conv, q_f16_packed, bytes = pool,
                                        scoped](ggml_backend_cuda_context& context) {
    const ggml_tensor* q = node->src[0];
    const ggml_tensor* k = node->src[1];
    const ggml_tensor* v = node->src[2];
    const ggml_tensor* mask = node->src[3];
    ggml_cuda_pool_alloc<std::uint8_t> classes(context.pool());
    if (mask != nullptr && scoped.bytes == 0) classes.alloc(bytes);
    fa2::Args args;
    if (q_f16_packed) {
      const ggml_tensor* q_root = q;
      std::size_t q_byte_offs = 0;
      while (q_root->view_src != nullptr) {
        q_byte_offs += q_root->view_offs;
        q_root = q_root->view_src;
      }
      args.q = static_cast<const char*>(q_root->data) + (q_byte_offs / 2U);
      args.q_is_f16 = true;
      args.q_row = static_cast<std::int64_t>(q->nb[1] / sizeof(float));
      args.q_head = static_cast<std::int64_t>(q->nb[2] / sizeof(float));
      args.q_image = static_cast<std::int64_t>(q->nb[3] / sizeof(float));
    } else {
      const std::size_t q_elem = q->type == GGML_TYPE_F16 ? sizeof(half) : sizeof(float);
      args.q = q->data;
      args.q_is_f16 = (q->type == GGML_TYPE_F16);
      args.q_row = static_cast<std::int64_t>(q->nb[1] / q_elem);
      args.q_head = static_cast<std::int64_t>(q->nb[2] / q_elem);
      args.q_image = static_cast<std::int64_t>(q->nb[3] / q_elem);
    }
    args.k = k->data;
    args.v = v->data;
    const bool analytical_mask = ExtractCausalRingMask(mask, &args.analytical_mask) ||
                                 ExtractDecisionMask(mask, &args.analytical_mask);
    args.mask = (mask != nullptr && !analytical_mask) ? mask->data : nullptr;
    args.sinks = node->src[4] != nullptr ? static_cast<const float*>(node->src[4]->data) : nullptr;
    const ggml_tensor* o_dst = out_conv != nullptr ? out_conv : node;
    args.o = o_dst->data;
    if (o_dst->type == GGML_TYPE_BF16) {
      args.o_type = fa2::OutputType::kBf16;
    } else if (o_dst->type == GGML_TYPE_F16) {
      args.o_type = fa2::OutputType::kF16;
    } else {
      args.o_type = fa2::OutputType::kF32;
    }
    args.classes =
        mask == nullptr ? nullptr
        : scoped.bytes != 0
            ? reinterpret_cast<std::uint32_t*>(static_cast<std::uintptr_t>(scoped.address))
            : reinterpret_cast<std::uint32_t*>(classes.get());
    args.classes_ready = mask != nullptr && scoped.bytes != 0 && scoped.ready;
    args.k_row = static_cast<std::int64_t>(k->nb[1] / sizeof(half));
    args.k_head = static_cast<std::int64_t>(k->nb[2] / sizeof(half));
    args.v_row = static_cast<std::int64_t>(v->nb[1] / sizeof(half));
    args.v_head = static_cast<std::int64_t>(v->nb[2] / sizeof(half));
    args.mask_row = (mask != nullptr && !analytical_mask)
                        ? static_cast<std::int64_t>(mask->nb[1] / sizeof(half))
                        : 0;
    if (out_conv != nullptr) {
      args.o_head = node->ne[0];
      args.o_row = node->ne[0] * node->ne[1];
      args.o_image = node->ne[0] * node->ne[1] * node->ne[2];
    } else {
      const std::size_t o_elem =
          node->type == GGML_TYPE_F32 ? sizeof(float) : sizeof(std::uint16_t);
      args.o_head = static_cast<std::int64_t>(node->nb[1] / o_elem);
      args.o_row = static_cast<std::int64_t>(node->nb[2] / o_elem);
      args.o_image = static_cast<std::int64_t>(node->nb[3] / o_elem);
    }
    // An image batch (q ne[3]): each image its own attention; a mask of one
    // plane serves every image (classified once, stride 0).
    args.images = static_cast<int>(q->ne[3]);
    args.k_image = static_cast<std::int64_t>(k->nb[3] / sizeof(half));
    args.v_image = static_cast<std::int64_t>(v->nb[3] / sizeof(half));
    args.mask_image = (mask != nullptr && !analytical_mask && mask->ne[3] > 1)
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

}  // namespace

std::expected<void, KernelFailure> FlashAttnFa2(LaunchContext& launch, ggml_tensor* node) {
  return FlashAttnFa2Impl(launch, node, nullptr, false);
}

std::expected<void, KernelFailure> FlashAttnFa2Out(LaunchContext& launch, ggml_tensor* node,
                                                   ggml_tensor* conv) {
  return FlashAttnFa2Impl(launch, node, conv, false);
}

std::expected<void, KernelFailure> FlashAttnFa2F16Q(LaunchContext& launch, ggml_tensor* node) {
  return FlashAttnFa2Impl(launch, node, nullptr, true);
}

std::expected<void, KernelFailure> FlashAttnFa2F16QOut(LaunchContext& launch, ggml_tensor* node,
                                                       ggml_tensor* conv) {
  return FlashAttnFa2Impl(launch, node, conv, true);
}

}  // namespace llmp::kernels::ggml
