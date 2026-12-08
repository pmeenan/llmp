// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/ggml/hc_norm.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <optional>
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
  if (kind == HcInjectKind::kBf16 || kind == HcInjectKind::kF16) return 1;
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
  if (combine == nullptr || LlmpOpOf(combine) != LlmpOp::kMoeCombine) {
    return detail::Rejected("llmp.moe.combine_hc_prep requires a kMoeCombine producer");
  }
  if (auto checked = CheckMoeCombine(combine); !checked) return checked;
  if (auto checked = CheckHcPrep(prep); !checked) return checked;
  if (!HcPrepFastEligible(prep) || LlmpOpInt(prep, 3) != 1) {
    return detail::Rejected(
        "llmp.moe.combine_hc_prep requires fast 4-stream combine+inject HcPrep");
  }
  const ggml_tensor* down = combine->src[0];
  if (down == nullptr || down->ne[1] <= 0 || down->ne[1] > 32) {
    return detail::Rejected("llmp.moe.combine_hc_prep requires 1..32 active experts");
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

}  // namespace llmp::kernels::ggml
