// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/ggml/hc_norm.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <optional>
#include <span>
#include <utility>

#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/validate_ext.h"
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {
namespace {

constexpr std::int64_t kLegacyWidth = 4096;
constexpr std::int64_t kLegacyStreams = 4;
constexpr std::int64_t kLegacyMaxRows = 65535;

bool OnlySources(const ggml_tensor* tensor, std::size_t count) {
  for (std::size_t i = count; i < GGML_MAX_SRC; ++i) {
    if (tensor->src[i] != nullptr) {
      return false;
    }
  }
  return true;
}

bool Shaped(const ggml_tensor* t, ggml_type type, std::int64_t n0, std::int64_t n1,
            std::int64_t n2) {
  return t != nullptr && t->type == type && t->ne[0] == n0 && t->ne[1] == n1 && t->ne[2] == n2 &&
         t->ne[3] == 1 && detail::Packed(t);
}

bool PostShaped(const ggml_tensor* post) {
  if (post == nullptr || !OnlySources(post, 4)) {
    return false;
  }
  const std::int64_t width = post->ne[0];
  const std::int64_t streams = post->ne[1];
  const std::int64_t rows = post->ne[2];
  if (width < 1 || streams < 1 || rows < 1) {
    return false;
  }
  std::int64_t flat = 0;
  if (__builtin_mul_overflow(width, streams, &flat) || std::cmp_greater(flat, detail::kInt32Max)) {
    return false;
  }
  const auto threads = detail::Product({width, streams, rows});
  if (!threads || *threads / 256 >= detail::kInt32Max) {
    return false;
  }
  return Shaped(post, GGML_TYPE_F32, width, streams, rows) &&
         Shaped(post->src[0], GGML_TYPE_F32, width, rows, 1) &&
         Shaped(post->src[1], GGML_TYPE_F32, width, streams, rows) &&
         Shaped(post->src[2], GGML_TYPE_F32, streams, rows, 1) &&
         Shaped(post->src[3], GGML_TYPE_F32, streams, streams, rows) &&
         detail::AllSane({post, post->src[0], post->src[1], post->src[2], post->src[3]});
}

bool LegacyPostShaped(const ggml_tensor* post) {
  return PostShaped(post) && post->ne[0] == kLegacyWidth && post->ne[1] == kLegacyStreams &&
         post->ne[2] <= kLegacyMaxRows;
}

}  // namespace

bool Dsv4HcNormF16Fits(const ggml_tensor* flat, float eps) {
  return flat != nullptr && flat->ne[0] >= 1 &&
         std::cmp_less_equal(flat->ne[0], detail::kInt32Max) && flat->ne[1] >= 1 &&
         Shaped(flat, GGML_TYPE_F32, flat->ne[0], flat->ne[1], 1) && detail::AllSane({flat}) &&
         std::isfinite(eps) && eps > 0;
}

std::expected<void, KernelFailure> CheckDsv4HcNormF16(const ggml_tensor* norm) {
  if (LlmpOpOf(norm) != LlmpOp::kDsv4HcNormF16 || !detail::Bound(norm) ||
      !detail::Bound(norm->src[0]) || !OnlySources(norm, 1)) {
    return detail::Rejected("not a bound DeepSeek HC F16 norm node");
  }
  const ggml_tensor* flat = norm->src[0];
  const auto norm_align = norm->type == GGML_TYPE_F16 ? sizeof(ggml_fp16_t) : sizeof(float);
  if (!Dsv4HcNormF16Fits(flat, LlmpOpEps(norm)) ||
      (!Shaped(norm, GGML_TYPE_F16, flat->ne[0], flat->ne[1], 1) &&
       !Shaped(norm, GGML_TYPE_F32, flat->ne[0], flat->ne[1], 1)) ||
      !detail::AllSane({norm, flat}) || !detail::AllCurrent({norm, flat}) ||
      !detail::Aligned(norm, norm_align) || !detail::Aligned(flat, sizeof(float)) ||
      !detail::Disjoint(norm, flat, false)) {
    return detail::Rejected(
        "DeepSeek HC F16 norm requires canonical F32 [flat, rows] input and a disjoint F16 or "
        "F32 output");
  }
  return {};
}

std::optional<Dsv4HcPostNormF16Nodes> Dsv4HcPostNormF16At(std::span<ggml_tensor* const> graph,
                                                          std::size_t index) {
  if (index >= graph.size() || graph.size() - index < 3) {
    return std::nullopt;
  }
  ggml_tensor* post = graph[index];
  ggml_tensor* flat = graph[index + 1];
  ggml_tensor* norm = graph[index + 2];
  if (post->op != GGML_OP_DSV4_HC_POST || post->view_src != nullptr ||
      flat->op != GGML_OP_RESHAPE || flat->src[0] != post || flat->view_src != post ||
      flat->view_offs != 0 || LlmpOpOf(norm) != LlmpOp::kDsv4HcNormF16 || norm->src[0] != flat) {
    return std::nullopt;
  }
  if (!PostShaped(post) || !Dsv4HcNormF16Fits(flat, LlmpOpEps(norm)) ||
      flat->ne[0] != post->ne[0] * post->ne[1] || post->ne[2] != flat->ne[1]) {
    return std::nullopt;
  }
  return Dsv4HcPostNormF16Nodes{.post = post, .norm = norm};
}

std::expected<void, KernelFailure> CheckDsv4HcPostNormF16(const ggml_tensor* post,
                                                          const ggml_tensor* norm) {
  if (post == nullptr || norm == nullptr || norm->src[0] == nullptr ||
      norm->src[0]->src[0] != post) {
    return detail::Rejected("HC post/F16 norm requires the norm of the post's flat reshape");
  }
  if (auto checked = CheckHcPost(post); !checked) {
    return checked;
  }
  if (auto checked = CheckDsv4HcNormF16(norm); !checked) {
    return checked;
  }
  const ggml_tensor* flat = norm->src[0];
  if (!PostShaped(post) || flat->ne[0] != post->ne[0] * post->ne[1] || post->ne[2] != flat->ne[1]) {
    return detail::Rejected("HC post/F16 norm requires the packed post of the norm's rows");
  }
  if (flat->data != post->data || !detail::Disjoint(norm, post, false)) {
    return detail::Rejected("HC post/F16 norm requires separate outputs over the post");
  }
  for (std::size_t i = 0; i < 4; ++i) {
    // Both outputs are written while every HC input is still read.
    if (post->src[i] == nullptr || !detail::Disjoint(post, post->src[i], false) ||
        !detail::Disjoint(norm, post->src[i], false)) {
      return detail::Rejected("HC post/F16 norm outputs overlap an HC input");
    }
  }
  return {};
}

namespace {

// Whether any node other than `except` reads `tensor` directly or through a view.
bool ReadElsewhere(std::span<ggml_tensor* const> graph, const ggml_tensor* tensor,
                   const ggml_tensor* except) {
  for (const ggml_tensor* node : graph) {
    if (node == except || node == tensor) {
      continue;
    }
    if (node->view_src == tensor) {
      return true;
    }
    for (const ggml_tensor* src : node->src) {
      if (src == tensor) {
        return true;
      }
    }
  }
  return false;
}

bool ExpertsShape(const ggml_tensor* reduce, const ggml_tensor* add, std::int64_t rows) {
  const ggml_tensor* down = reduce->src[0];
  const ggml_tensor* weights = reduce->src[1];
  const ggml_tensor* shared = add->src[0] == reduce ? add->src[1] : add->src[0];
  return OnlySources(reduce, 2) && OnlySources(add, 2) &&
         Shaped(reduce, GGML_TYPE_F32, kLegacyWidth, rows, 1) &&
         Shaped(down, GGML_TYPE_F32, kLegacyWidth, 6, rows) && weights != nullptr &&
         weights->type == GGML_TYPE_F32 && ggml_nelements(weights) == 6 * rows &&
         detail::Packed(weights) && Shaped(add, GGML_TYPE_F32, kLegacyWidth, rows, 1) &&
         Shaped(shared, GGML_TYPE_F32, kLegacyWidth, rows, 1);
}

}  // namespace

std::optional<Dsv4HcPostExpertsNodes> Dsv4HcPostExpertsAt(std::span<ggml_tensor* const> graph,
                                                          std::size_t index,
                                                          std::size_t* add_index) {
  if (index >= graph.size()) {
    return std::nullopt;
  }
  ggml_tensor* reduce = graph[index];
  if (LlmpOpOf(reduce) != LlmpOp::kDsv4WeightedReduce || reduce->view_src != nullptr) {
    return std::nullopt;
  }
  for (std::size_t a = index + 1; a < graph.size(); ++a) {
    ggml_tensor* add = graph[a];
    if (add->op != GGML_OP_ADD || (add->src[0] != reduce && add->src[1] != reduce)) {
      continue;
    }
    const auto f = Dsv4HcPostNormF16At(graph, a + 1);
    if (!f || f->post->src[0] != add || add->view_src != nullptr || !LegacyPostShaped(f->post) ||
        !ExpertsShape(reduce, add, f->post->ne[2]) || !detail::Aligned(f->norm, 16) ||
        !detail::Aligned(f->post, 16) || ReadElsewhere(graph, reduce, add) ||
        ReadElsewhere(graph, add, f->post)) {
      return std::nullopt;
    }
    *add_index = a;
    return Dsv4HcPostExpertsNodes{.reduce = reduce, .add = add, .post = f->post, .norm = f->norm};
  }
  return std::nullopt;
}

bool Dsv4HcPostExpertsFits(std::uint64_t width, std::uint32_t used, std::uint32_t streams,
                           std::uint64_t tokens, bool norm_f16_or_f32) {
  return width == kLegacyWidth && used == 6 && streams == kLegacyStreams &&
         tokens <= kLegacyMaxRows && norm_f16_or_f32;
}

bool Dsv4HcPostExpertsFits(const ggml_tensor* reduce, const ggml_tensor* add,
                           const ggml_tensor* post, const ggml_tensor* norm) {
  return reduce != nullptr && add != nullptr && post != nullptr && norm != nullptr &&
         post->src[0] == add && (add->src[0] == reduce || add->src[1] == reduce) &&
         LlmpOpOf(reduce) == LlmpOp::kDsv4WeightedReduce && LegacyPostShaped(post) &&
         ExpertsShape(reduce, add, post->ne[2]) && detail::Aligned(norm, 16) &&
         detail::Aligned(post, 16);
}

std::expected<void, KernelFailure> CheckDsv4HcPostExpertsNormF16(const ggml_tensor* reduce,
                                                                 const ggml_tensor* add,
                                                                 const ggml_tensor* post,
                                                                 const ggml_tensor* norm) {
  if (!Dsv4HcPostExpertsFits(reduce, add, post, norm)) {
    return detail::Rejected("not the ordered expert reduction and shared add of an HC post");
  }
  if (auto checked = CheckDsv4HcPostNormF16(post, norm); !checked) {
    return checked;
  }
  const ggml_tensor* shared = add->src[0] == reduce ? add->src[1] : add->src[0];
  for (const ggml_tensor* input :
       std::initializer_list<const ggml_tensor*>{reduce->src[0], reduce->src[1], shared}) {
    if (!detail::Bound(input) || !detail::AllSane({input}) || !detail::AllCurrent({input}) ||
        !detail::Disjoint(post, input, false) || !detail::Disjoint(norm, input, false)) {
      return detail::Rejected("the expert sum's inputs overlap the post's outputs");
    }
  }
  return {};
}

bool Dsv4F16CopyFits(const ggml_tensor* x) {
  return x != nullptr && x->type == GGML_TYPE_F32 && x->ne[0] % 8 == 0 && x->ne[1] >= 1 &&
         x->ne[2] == 1 && x->ne[3] == 1 && detail::Packed(x) &&
         std::cmp_less_equal(x->ne[0] * x->ne[1], detail::kInt32Max);
}

std::expected<void, KernelFailure> CheckDsv4F16Copy(const ggml_tensor* copy) {
  if (LlmpOpOf(copy) != LlmpOp::kDsv4F16Copy || !detail::Bound(copy) ||
      !detail::Bound(copy->src[0]) || !OnlySources(copy, 1)) {
    return detail::Rejected("not a bound DeepSeek F16 copy node");
  }
  const ggml_tensor* x = copy->src[0];
  if (!Dsv4F16CopyFits(x) || !Shaped(copy, GGML_TYPE_F16, x->ne[0], x->ne[1], 1) ||
      !detail::AllSane({copy, x}) || !detail::AllCurrent({copy, x}) || !detail::Aligned(copy, 16) ||
      !detail::Aligned(x, 16) || !detail::Disjoint(copy, x, false)) {
    return detail::Rejected(
        "DeepSeek F16 copy requires packed F32 input and a disjoint F16 output");
  }
  return {};
}

namespace {

int HcPrepInjectArity(const ggml_tensor* prep) {
  if (prep == nullptr || LlmpOpInt(prep, 4) != 1) return 0;
  const auto raw_kind = static_cast<HcInjectKind>(LlmpOpInt(prep, 6));
  const HcInjectKind kind = raw_kind == HcInjectKind::kNone ? HcInjectKind::kBf16 : raw_kind;
  if (kind == HcInjectKind::kBf16 || kind == HcInjectKind::kF16 || kind == HcInjectKind::kQ8_0)
    return 1;
  if (kind == HcInjectKind::kAffine) {
    const auto flags = static_cast<std::int32_t>(LlmpOpInt(prep, 7));
    return (flags & (1 << 23)) != 0 ? 3 : 2;
  }
  if (kind == HcInjectKind::kMxfp8Split || kind == HcInjectKind::kMxfp8Atoms) return 2;
  return -1;
}

const ggml_tensor* RootStorageOf(const ggml_tensor* t) {
  while (t != nullptr && t->view_src != nullptr) {
    t = t->view_src;
  }
  return t;
}

std::size_t CumulativeViewOffset(const ggml_tensor* t) {
  std::size_t off = 0;
  while (t != nullptr && t->view_src != nullptr) {
    off += t->view_offs;
    t = t->view_src;
  }
  return off;
}

const ggml_tensor* MoeCombineSharedTensor(const ggml_tensor* combine) {
  if (combine == nullptr) return nullptr;
  const LlmpOp op = LlmpOpOf(combine);
  if (op == LlmpOp::kMoeCombine) {
    if (LlmpOpInt(combine, 3) == 1) return nullptr;
    int at = 2;
    if (LlmpOpInt(combine, 0) != 1) ++at;
    if (LlmpOpInt(combine, 1) != 1) ++at;
    return combine->src[at];
  }
  if (op == LlmpOp::kMoeCombineSorted) {
    if (LlmpOpInt(combine, 5) == 1) return nullptr;
    const int at = LlmpOpInt(combine, 3) == 1 ? 4 : 5;
    return combine->src[at];
  }
  if (op == LlmpOp::kMxfp8MoeCombineSorted) {
    if (LlmpOpInt(combine, 5) == 1) return nullptr;
    const int at = LlmpOpInt(combine, 3) == 1 ? 2 : 3;
    return combine->src[at];
  }
  return nullptr;
}

std::expected<void, KernelFailure> CheckHcPrepAligned8(const ggml_tensor* prep,
                                                       const ggml_tensor* combine) {
  if (!detail::Aligned(prep, 16) || !detail::Aligned(prep->src[0], 16) ||
      !detail::Aligned(prep->src[1], 16)) {
    return detail::Rejected("8-wide HC prep requires 16-byte aligned prep, x, and norm");
  }
  const auto raw_kind = static_cast<HcInjectKind>(LlmpOpInt(prep, 6));
  const HcInjectKind kind = raw_kind == HcInjectKind::kNone ? HcInjectKind::kBf16 : raw_kind;
  if ((kind == HcInjectKind::kBf16 || kind == HcInjectKind::kF16) &&
      !detail::Aligned(prep->src[2], 16)) {
    return detail::Rejected("8-wide HC prep requires 16-byte aligned BF16/F16 inject weights");
  }
  if (combine != nullptr) {
    if (!detail::Aligned(combine->src[0], 16)) {
      return detail::Rejected("8-wide MoE combine HC prep requires 16-byte aligned down buffer");
    }
    if (const ggml_tensor* shared = MoeCombineSharedTensor(combine);
        shared != nullptr && !detail::Aligned(shared, 16)) {
      return detail::Rejected("8-wide MoE combine HC prep requires 16-byte aligned shared buffer");
    }
  } else if (LlmpOpInt(prep, 3) == 1) {
    const ggml_tensor* out = HcPrepCombineOutTensor(prep);
    if (out == nullptr || !detail::Aligned(out, 16)) {
      return detail::Rejected("8-wide HC prep requires 16-byte aligned combine output");
    }
  }
  return {};
}

}  // namespace

bool HcPrepFastEligible(const ggml_tensor* prep) {
  if (prep == nullptr || LlmpOpOf(prep) != LlmpOp::kHcPrep || prep->src[0] == nullptr) {
    return false;
  }
  const std::int64_t width = prep->src[0]->ne[0];
  const std::int64_t hc = prep->src[0]->ne[1];
  const std::int64_t t = prep->src[0]->ne[2];
  const bool inject = LlmpOpInt(prep, 4) == 1;
  return inject && hc == 4 && width > 0 && width <= 4096 && (width % 4) == 0 &&
         HcPrepInjectArity(prep) > 0 &&
         HcPrepVectorExtents(static_cast<std::uint64_t>(width), static_cast<std::uint64_t>(hc),
                             static_cast<std::uint64_t>(t));
}

const ggml_tensor* HcPrepCombineOutTensor(const ggml_tensor* prep) {
  if (prep == nullptr || LlmpOpOf(prep) != LlmpOp::kHcPrep || LlmpOpInt(prep, 3) != 1) {
    return nullptr;
  }
  const int inject_arity = HcPrepInjectArity(prep);
  if (inject_arity < 0 || 2 + inject_arity >= GGML_MAX_SRC) return nullptr;
  return prep->src[2 + inject_arity];
}

std::expected<void, KernelFailure> CheckHcPrepBf16(const ggml_tensor* node, bool bf16_in,
                                                   bool bf16_out) {
  if (auto checked = CheckHcPrepSchedule(node, true); !checked) return checked;
  if (!bf16_in && !bf16_out) return {};
  if (!HcPrepFastEligible(node)) {
    return detail::Rejected("compact BF16 HC streams require fast 4-stream inject HcPrep");
  }
  if (bf16_out && LlmpOpInt(node, 3) != 1) {
    return detail::Rejected("compact BF16 HC stream output requires combine=true HcPrep");
  }
  return {};
}

std::expected<void, KernelFailure> CheckMoeCombineHcPrep(const ggml_tensor* combine,
                                                         const ggml_tensor* prep) {
  if (combine == nullptr) {
    return detail::Rejected(
        "llmp.moe.combine_hc_prep requires a kMoeCombine, kMoeCombineSorted, or "
        "kMxfp8MoeCombineSorted producer");
  }
  const LlmpOp op = LlmpOpOf(combine);
  std::int64_t used = 0;
  if (op == LlmpOp::kMoeCombine) {
    if (auto checked = CheckMoeCombine(combine); !checked) return checked;
    const ggml_tensor* down = combine->src[0];
    used = down != nullptr ? down->ne[1] : 0;
  } else if (op == LlmpOp::kMoeCombineSorted) {
    if (auto checked = CheckMoeCombineSorted(combine); !checked) return checked;
    used = LlmpOpInt(combine, 1);
  } else if (op == LlmpOp::kMxfp8MoeCombineSorted) {
    if (auto checked = CheckMxfp8MoeCombineSorted(combine); !checked) return checked;
    used = LlmpOpInt(combine, 1);
  } else {
    return detail::Rejected(
        "llmp.moe.combine_hc_prep requires a kMoeCombine, kMoeCombineSorted, or "
        "kMxfp8MoeCombineSorted producer");
  }
  if (auto checked = CheckHcPrep(prep); !checked) return checked;
  if (!HcPrepFastEligible(prep) || LlmpOpInt(prep, 3) != 1) {
    return detail::Rejected(
        "llmp.moe.combine_hc_prep requires fast 4-stream combine+inject HcPrep");
  }
  if (used <= 0 || used > 32) {
    return detail::Rejected("llmp.moe.combine_hc_prep requires 1..32 active experts");
  }
  if (op == LlmpOp::kMoeCombineSorted || op == LlmpOp::kMxfp8MoeCombineSorted) {
    if ((combine->ne[0] % 8) != 0) {
      return detail::Rejected(
          "llmp.moe.combine_hc_prep sorted combine requires width divisible by 8");
    }
    if (auto aligned = CheckHcPrepAligned8(prep, combine); !aligned) return aligned;
  }
  const ggml_tensor* prep_out = HcPrepCombineOutTensor(prep);
  if (prep_out == nullptr || RootStorageOf(prep_out) != combine ||
      CumulativeViewOffset(prep_out) != 0 || prep_out->data != combine->data ||
      prep_out->type != GGML_TYPE_F32 || !detail::Packed(prep_out) ||
      ggml_nelements(prep_out) != ggml_nelements(combine) ||
      prep->src[0]->ne[0] != combine->ne[0] || prep->src[0]->ne[2] != combine->ne[1]) {
    return detail::Rejected(
        "llmp.moe.combine_hc_prep requires HcPrep reading combine output directly");
  }
  for (const ggml_tensor* src : combine->src) {
    if (src != nullptr && !detail::Disjoint(prep, src, false)) {
      return detail::Rejected("llmp.moe.combine_hc_prep output overlaps a combine input");
    }
  }
  return {};
}

bool MoeCombineHcPrepPairs(const ggml_tensor* combine, const ggml_tensor* prep) {
  return CheckMoeCombineHcPrep(combine, prep).has_value();
}

std::int64_t HcCorridorTileRows(std::uint64_t l2_bytes, std::int64_t hw, std::uint64_t w_down_bytes,
                                std::uint64_t w_up_bytes, std::int64_t total_t, bool fused_fold) {
  if (l2_bytes == 0 || hw <= 0 || total_t <= 128) {
    return total_t;
  }
  const std::uint64_t budget = (l2_bytes * 2U) / 3U;
  const std::uint64_t weights = w_down_bytes + w_up_bytes;
  if (budget <= weights) {
    return total_t;
  }
  const std::uint64_t avail = budget - weights;
  const std::uint64_t per_row = static_cast<std::uint64_t>(hw) * (fused_fold ? 2U : 4U);
  if (per_row == 0) {
    return total_t;
  }
  const std::int64_t bt = (static_cast<std::int64_t>(avail / per_row) / 128) * 128;
  if (bt < 128 || bt >= total_t) {
    return total_t;
  }
  return bt;
}

std::expected<void, KernelFailure> CheckHcCorridorTiled(std::span<const ggml_tensor* const> nodes,
                                                        bool bf16_in, bool bf16_out) {
  if (nodes.size() < 4 || nodes.size() > 6) {
    return detail::Rejected("llmp.hc.corridor.tiled requires 4 to 6 nodes");
  }
  for (const ggml_tensor* n : nodes) {
    if (n == nullptr) {
      return detail::Rejected("llmp.hc.corridor.tiled has a null node");
    }
  }
  const bool has_combine = LlmpOpOf(nodes[0]) != LlmpOp::kHcPrep;
  const ggml_tensor* combine = has_combine ? nodes[0] : nullptr;
  const ggml_tensor* prep = has_combine ? nodes[1] : nodes[0];
  const std::size_t base = has_combine ? 2 : 1;
  const std::size_t tail = nodes.size() - base;
  if (tail != 3 && tail != 4) {
    return detail::Rejected("llmp.hc.corridor.tiled requires 3 or 4 corridor tail nodes");
  }
  if (combine != nullptr) {
    if (auto checked = CheckMoeCombineHcPrep(combine, prep); !checked) return checked;
  } else {
    if (auto checked = CheckHcPrepBf16(prep, bf16_in, bf16_out); !checked) return checked;
    if (!HcPrepFastEligible(prep)) {
      return detail::Rejected("llmp.hc.corridor.tiled requires fast 4-stream inject HcPrep");
    }
  }
  const std::int64_t width = prep->src[0]->ne[0];
  const std::int64_t hc = prep->src[0]->ne[1];
  const std::int64_t t = prep->src[0]->ne[2];
  if (hc != 4 || (width % 8) != 0 || t <= 16) {
    return detail::Rejected("llmp.hc.corridor.tiled requires hc==4, width%8==0, t>16");
  }
  if (auto aligned = CheckHcPrepAligned8(prep, combine); !aligned) return aligned;
  const std::int64_t hw = width * hc;
  const HcPrepLayout layout{.width = width,
                            .hc = hc,
                            .t = t,
                            .combine = LlmpOpInt(prep, 3) == 1,
                            .inject = LlmpOpInt(prep, 4) == 1};
  const bool xn_f16 = (static_cast<std::int32_t>(LlmpOpInt(prep, 7)) & (1 << 24)) != 0;
  const ggml_type half_type = xn_f16 ? GGML_TYPE_F16 : GGML_TYPE_BF16;
  const auto is_xn_view = [&](const ggml_tensor* v) {
    return v != nullptr && RootStorageOf(v) == prep && CumulativeViewOffset(v) == layout.normed() &&
           v->type == half_type && v->ne[0] == hw && v->ne[1] == t && v->ne[2] == 1 &&
           v->ne[3] == 1 && detail::Packed(v);
  };
  const ggml_tensor* mm_down = nodes[base];
  const ggml_tensor* hc_lo = nodes[base + 1];
  std::array<const ggml_tensor*, 8> weight_tensors{};
  std::size_t n_weights = 0;
  const auto add_weight = [&](const ggml_tensor* wt) {
    if (wt != nullptr && n_weights < weight_tensors.size()) {
      weight_tensors[n_weights++] = wt;
    }
  };
  std::int64_t rank = 0;
  if (const auto meta = TryReadHcAffineWeightMeta(mm_down)) {
    if (mm_down->type != GGML_TYPE_F32 || static_cast<std::int64_t>(meta->k) != hw ||
        mm_down->ne[0] != static_cast<std::int64_t>(meta->n) || mm_down->ne[1] != t ||
        mm_down->ne[2] != 1 || mm_down->ne[3] != 1 || !detail::Packed(mm_down) ||
        !detail::Aligned(mm_down, 16) || !is_xn_view(mm_down->src[meta->x_src]) ||
        mm_down->src[meta->codes_src] == nullptr || mm_down->src[meta->scales_src] == nullptr ||
        (meta->has_bias != 0 && mm_down->src[meta->bias_src] == nullptr)) {
      return detail::Rejected(
          "llmp.hc.corridor.tiled affine hc_down must read HcPrep normed into F32");
    }
    rank = static_cast<std::int64_t>(meta->n);
    add_weight(mm_down->src[meta->codes_src]);
    add_weight(mm_down->src[meta->scales_src]);
    if (meta->has_bias != 0) add_weight(mm_down->src[meta->bias_src]);
  } else if (LlmpOpOf(mm_down) == LlmpOp::kGemmBf16Quant) {
    if (auto checked = CheckGemmBf16Quant(mm_down); !checked) return checked;
    if (mm_down->type != GGML_TYPE_F32 || !is_xn_view(mm_down->src[1])) {
      return detail::Rejected(
          "llmp.hc.corridor.tiled quantized hc_down must read HcPrep normed into F32");
    }
    rank = mm_down->src[0]->ne[1];
    add_weight(mm_down->src[0]);
  } else {
    if (auto checked = CheckGemmBf16(mm_down); !checked) return checked;
    if (mm_down->type != GGML_TYPE_F32 || mm_down->src[0]->type != half_type ||
        !is_xn_view(mm_down->src[1])) {
      return detail::Rejected("llmp.hc.corridor.tiled hc_down must read HcPrep normed into F32");
    }
    rank = mm_down->src[0]->ne[1];
    add_weight(mm_down->src[0]);
  }
  if (auto checked = CheckHcLo(hc_lo); !checked) return checked;
  if (hc_lo->src[0] != mm_down || hc_lo->type != half_type) {
    return detail::Rejected("llmp.hc.corridor.tiled hc_lo must read hc_down into corridor half");
  }
  std::array<const ggml_tensor*, 5> outputs{};
  std::size_t n_outputs = 0;
  outputs[n_outputs++] = prep;
  outputs[n_outputs++] = mm_down;
  outputs[n_outputs++] = hc_lo;
  if (tail == 3) {
    const ggml_tensor* fold = nodes[base + 2];
    if (fold->src[0] != nullptr && IsGgmlHalfDequantType(fold->src[0]->type)) {
      if (auto checked = CheckGemmBf16QuantHcFold(fold); !checked) return checked;
      if (fold->src[1] != hc_lo || !is_xn_view(fold->src[2])) {
        return detail::Rejected(
            "llmp.hc.corridor.tiled quantized fold must read hc_lo and HcPrep normed");
      }
    } else {
      if (auto checked = CheckGemmBf16HcFold(fold); !checked) return checked;
      if (fold->src[0]->type != half_type || fold->src[1] != hc_lo || !is_xn_view(fold->src[2])) {
        return detail::Rejected(
            "llmp.hc.corridor.tiled fold must read hc_lo and HcPrep normed with matching half "
            "type");
      }
    }
    add_weight(fold->src[0]);
    outputs[n_outputs++] = fold;
  } else {
    const ggml_tensor* mm_up = nodes[base + 2];
    const ggml_tensor* mix = nodes[base + 3];
    if (const auto meta = TryReadHcAffineWeightMeta(mm_up)) {
      if (mm_up->type != half_type || static_cast<std::int64_t>(meta->k) != rank ||
          static_cast<std::int64_t>(meta->n) != hw || mm_up->ne[0] != hw || mm_up->ne[1] != t ||
          mm_up->ne[2] != 1 || mm_up->ne[3] != 1 || !detail::Packed(mm_up) ||
          !detail::Aligned(mm_up, 16) || mm_up->src[meta->x_src] != hc_lo ||
          mm_up->src[meta->codes_src] == nullptr || mm_up->src[meta->scales_src] == nullptr ||
          (meta->has_bias != 0 && mm_up->src[meta->bias_src] == nullptr)) {
        return detail::Rejected(
            "llmp.hc.corridor.tiled affine hc_up must read hc_lo into [hw, t] half");
      }
      add_weight(mm_up->src[meta->codes_src]);
      add_weight(mm_up->src[meta->scales_src]);
      if (meta->has_bias != 0) add_weight(mm_up->src[meta->bias_src]);
    } else if (LlmpOpOf(mm_up) == LlmpOp::kGemmBf16Quant) {
      if (auto checked = CheckGemmBf16Quant(mm_up); !checked) return checked;
      if (mm_up->type != half_type || mm_up->src[1] != hc_lo || mm_up->ne[0] != hw ||
          mm_up->ne[1] != t) {
        return detail::Rejected(
            "llmp.hc.corridor.tiled quantized hc_up must read hc_lo into [hw, t] half");
      }
      add_weight(mm_up->src[0]);
    } else {
      if (auto checked = CheckGemmBf16(mm_up); !checked) return checked;
      if (mm_up->src[0]->type != half_type || mm_up->type != half_type || mm_up->src[1] != hc_lo ||
          mm_up->ne[0] != hw || mm_up->ne[1] != t) {
        return detail::Rejected("llmp.hc.corridor.tiled hc_up must read hc_lo into [hw, t] half");
      }
      add_weight(mm_up->src[0]);
    }
    if (auto checked = CheckHcMixBf16(mix); !checked) return checked;
    if (LlmpOpInt(mix, 0) != 4 || LlmpOpInt(mix, 3) != 0 || !is_xn_view(mix->src[0]) ||
        mix->src[1] != mm_up) {
      return detail::Rejected(
          "llmp.hc.corridor.tiled hc_mix must be 4-stream non-MXFP8 reading HcPrep normed and "
          "hc_up");
    }
    outputs[n_outputs++] = mm_up;
    outputs[n_outputs++] = mix;
  }
  // Every corridor output must be pairwise disjoint and disjoint from every
  // input read across waves. Exception: in tail==4, mm_down (outputs[1]) is
  // dead before mm_up (outputs[3]) is written within every wave, and neither is
  // preserved across waves, so planner buffer reuse between mm_down and mm_up
  // is safe.
  for (std::size_t i = 0; i < n_outputs; ++i) {
    for (std::size_t j = i + 1; j < n_outputs; ++j) {
      if (tail == 4 && i == 1 && j == 3) continue;
      if (!detail::Disjoint(outputs[i], outputs[j], false)) {
        return detail::Rejected("llmp.hc.corridor.tiled outputs overlap each other");
      }
    }
    for (std::size_t wi = 0; wi < n_weights; ++wi) {
      if (!detail::Disjoint(outputs[i], weight_tensors[wi], false)) {
        return detail::Rejected("llmp.hc.corridor.tiled output overlaps HC projection weights");
      }
    }
    for (const ggml_tensor* s : prep->src) {
      if (s != nullptr && !detail::Disjoint(outputs[i], s, false)) {
        return detail::Rejected("llmp.hc.corridor.tiled output overlaps HcPrep input");
      }
    }
    if (combine != nullptr) {
      for (const ggml_tensor* s : combine->src) {
        if (s != nullptr && !detail::Disjoint(outputs[i], s, false)) {
          return detail::Rejected("llmp.hc.corridor.tiled output overlaps MoE combine input");
        }
      }
    }
  }
  return {};
}

std::expected<std::uint64_t, KernelFailure> PlanHcCorridorTiled(
    std::span<const ggml_tensor* const> nodes, bool bf16_in, bool bf16_out) {
  if (auto checked = CheckHcCorridorTiled(nodes, bf16_in, bf16_out); !checked) {
    return std::unexpected(checked.error());
  }
  const bool has_combine = LlmpOpOf(nodes[0]) != LlmpOp::kHcPrep;
  const ggml_tensor* prep = has_combine ? nodes[1] : nodes[0];
  const std::size_t base = has_combine ? 2 : 1;
  const std::size_t tail = nodes.size() - base;
  const ggml_tensor* mm_down = nodes[base];
  const ggml_tensor* up_node = nodes[base + 2];
  const auto align256 = [](std::uint64_t b) { return (b + 255U) & ~std::uint64_t{255}; };
  const std::uint64_t hw = static_cast<std::uint64_t>(prep->src[0]->ne[0]) *
                           static_cast<std::uint64_t>(prep->src[0]->ne[1]);
  std::uint64_t rank = 0;
  std::uint64_t scratch = 0;
  if (const auto meta = TryReadHcAffineWeightMeta(mm_down)) {
    rank = meta->n;
    scratch += align256(hw * rank * 2U);
  } else if (LlmpOpOf(mm_down) == LlmpOp::kGemmBf16Quant) {
    rank = static_cast<std::uint64_t>(mm_down->src[0]->ne[1]);
    scratch += align256(hw * rank * 2U);
  } else {
    rank = static_cast<std::uint64_t>(mm_down->src[0]->ne[1]);
  }
  if (tail == 3) {
    if (up_node->src[0] != nullptr && IsGgmlHalfDequantType(up_node->src[0]->type)) {
      scratch += align256(rank * hw * 2U);
    }
  } else {
    if (TryReadHcAffineWeightMeta(up_node).has_value() ||
        LlmpOpOf(up_node) == LlmpOp::kGemmBf16Quant) {
      scratch += align256(rank * hw * 2U);
    }
  }
  return scratch;
}

}  // namespace llmp::kernels::ggml
