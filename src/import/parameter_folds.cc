// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/parameter_folds.h"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <string_view>
#include <utility>
#include <variant>

#include "components/component.h"
#include "format/encoding.h"
#include "format/layout.h"

namespace llmp::import {
namespace {

std::unexpected<Error> Bad(std::string_view why) {
  return std::unexpected(Error{.rule = Rule::kUnsupported, .reason = why});
}

// The scalar fold that computes a catalog fold, if this importer has one.
std::optional<ScalarFold> ScalarOf(std::string_view fold) {
  if (fold == "norm.plus_one") return ScalarFold::kNormPlusOne;
  if (fold == "ssm.a_neg_exp") return ScalarFold::kANegExp;
  if (fold == "attn.softplus_scale") return ScalarFold::kSoftplus;
  return std::nullopt;
}

bool FlagSet(const spec::ComponentRef& ref, std::string_view flag) {
  const spec::Param* p = ref.Find(flag);
  return p != nullptr && std::holds_alternative<bool>(p->value) && std::get<bool>(p->value);
}

bool FlagExplicitlyFalse(const spec::ComponentRef& ref, std::string_view flag) {
  const spec::Param* p = ref.Find(flag);
  return p != nullptr && std::holds_alternative<bool>(p->value) && !std::get<bool>(p->value);
}

// A folded tensor's F32 bytes at most: a per-channel vector, never a bulk
// weight (the header's "bulk weights never widen").
constexpr std::uint64_t kMaxFoldedBytes = std::uint64_t{1} << 20U;

// Whether the output is a whole dense BF16, F16 or F32 vector of one copied source,
// small enough to widen.
bool Foldable(const TensorAssembly& out) {
  return !out.fold && !out.relayout_from && !out.transpose && !out.trim_zero_tail &&
         (out.format.encoding == format::Encoding::kBF16 ||
          out.format.encoding == format::Encoding::kF16 ||
          out.format.encoding == format::Encoding::kF32) &&
         out.format.layout == format::Layout::kDense && out.format.stacked == 1 &&
         out.format.shape.rank == 1 && out.format.shape.ne[0] != 0 &&
         out.format.shape.ne[0] <= kMaxFoldedBytes / 4 && out.parts.size() == 1 &&
         out.parts[0].part == format::PartRole::kData &&
         out.parts[0].kind == PartAssemblyKind::kCopy && out.parts[0].sources.size() == 1;
}

// The most elements a permuted fold buffers whole (PartRoutePlan::PermuteFold).
constexpr std::uint64_t kMaxPermutedFoldElements = 8192;

// Whether an output may widen: a whole dense BF16 or F16 tensor of one
// copied source, not otherwise transformed except by a head permutation of
// at most kMaxPermutedFoldElements (the route reorders the BF16 source and
// widens it in one step; RE-088). Its roles' small_parameter marker, not
// its size, says it is a per-channel parameter. `reshaped`: a role's
// declared squeeze of its source (kDenseReshape, unpermuted) widens too,
// the same elements in the same order.
bool Widenable(const TensorAssembly& out, bool reshaped) {
  const bool squeezed = reshaped && !out.permutation && out.parts.size() == 1 &&
                        out.parts[0].kind == PartAssemblyKind::kDenseReshape;
  return !out.fold && !out.relayout_from && !out.transpose && !out.trim_zero_tail &&
         (!out.permutation ||
          (out.format.shape.rank == 1 && out.format.shape.ne[0] <= kMaxPermutedFoldElements)) &&
         (out.format.encoding == format::Encoding::kBF16 ||
          out.format.encoding == format::Encoding::kF16) &&
         out.format.layout == format::Layout::kDense && out.format.stacked == 1 &&
         out.format.shape.rank >= 1 && out.parts.size() == 1 &&
         out.parts[0].part == format::PartRole::kData &&
         (out.parts[0].kind == PartAssemblyKind::kCopy || squeezed) &&
         out.parts[0].sources.size() == 1;
}

// The same element count (a squeeze drops a unit axis, nothing else).
bool SameCount(const format::Shape& a, const format::Shape& b) {
  std::uint64_t x = 1;
  std::uint64_t y = 1;
  for (std::size_t d = 0; d < a.rank; ++d)
    if (__builtin_mul_overflow(x, a.ne[d], &x)) return false;
  for (std::size_t d = 0; d < b.rank; ++d)
    if (__builtin_mul_overflow(y, b.ne[d], &y)) return false;
  return x == y;
}

// Every component instance of a stage, in its order.
template <typename Visit>
std::expected<void, Error> EachComponent(const spec::Stage& stage, Visit&& visit) {
  const auto optional = [&](const std::optional<spec::ComponentRef>& ref) {
    return ref ? visit(*ref) : std::expected<void, Error>{};
  };
  if (auto ok = optional(stage.embedding); !ok) return ok;
  if (auto ok = optional(stage.stream.mixing); !ok) return ok;
  for (const auto& side : stage.side)
    if (auto ok = visit(side.source); !ok) return ok;
  for (const auto& layer : stage.layers)
    for (const auto& c : layer.components)
      if (auto ok = visit(c); !ok) return ok;
  if (auto ok = optional(stage.heads.final_norm); !ok) return ok;
  if (auto ok = optional(stage.heads.output); !ok) return ok;
  for (const auto& c : stage.heads.mtp)
    if (auto ok = visit(c); !ok) return ok;
  return {};
}

}  // namespace

std::expected<std::vector<std::uint32_t>, Error> WidenUndeclaredParameters(
    const spec::Stage& stage, std::span<const Tensor> sources,
    std::vector<TensorAssembly>& outputs) {
  std::map<std::string_view, std::uint32_t> by_name;
  for (std::uint32_t i = 0; i < outputs.size(); ++i) by_name.emplace(outputs[i].name, i);
  // Per output bound here: whether a role refuses its stored encoding, and
  // whether every role it binds takes F32 (a role declaring none takes any).
  struct Reading {
    bool undeclared = false;
    bool f32 = true;
    bool small = true;     // every role it binds is a marked small parameter
    bool f32_read = true;  // every role it binds reads it as F32 only (WeightRole::f32_read)
  };
  std::map<std::uint32_t, Reading> readings;
  auto visited =
      EachComponent(stage, [&](const spec::ComponentRef& ref) -> std::expected<void, Error> {
        const components::ComponentDef* def = components::Find(ref.kind, ref.version);
        if (def == nullptr)
          return Bad("a widened parameter's spec names a component the catalog lacks");
        for (const spec::WeightBinding& w : ref.weights) {
          const auto at = by_name.find(w.tensor);
          if (at == by_name.end()) continue;
          Reading& r = readings[at->second];
          const auto role = components::RoleIndex(*def, w.role);
          if (!role) return Bad("a widened parameter's spec binds a role its component lacks");
          const auto accepted = def->roles[*role].encodings;
          r.small = r.small && def->roles[*role].small_parameter;
          r.f32_read = r.f32_read && def->roles[*role].f32_read;
          if (!w.stage.empty() || w.part != format::PartRole::kData) {
            r.f32 = false;
            continue;
          }
          if (accepted.empty()) continue;
          r.undeclared =
              r.undeclared || !std::ranges::contains(accepted, outputs[at->second].format.encoding);
          r.f32 = r.f32 && std::ranges::contains(accepted, format::Encoding::kF32);
        }
        return {};
      });
  if (!visited) return std::unexpected(visited.error());
  std::vector<std::uint32_t> widened;
  for (const auto& [o, r] : readings) {
    // A small parameter stored in an encoding its roles do not declare, or
    // (NV4P-GLIM) one every role reads as F32 through a per-step convert,
    // small enough that the widening is a per-channel vector's.
    const auto& ne = outputs[o].format.shape.ne;
    std::uint64_t elements = 1;
    bool fits = true;
    for (const std::uint64_t n : ne) fits = fits && !__builtin_mul_overflow(elements, n, &elements);
    const bool read_f32 = r.f32_read && fits && elements <= kMaxFoldedBytes / 4;
    // A squeezed source widens only where its roles refuse its encoding (a
    // conv tap an F32-only role reads); the f32_read ones keep their
    // per-step convert (WeightRole::f32_read).
    const bool refused = r.small && r.undeclared;
    if (!(refused || read_f32) || !r.f32 || !Widenable(outputs[o], refused)) continue;
    const std::uint32_t si = outputs[o].parts[0].sources[0];
    const bool squeezed = outputs[o].parts[0].kind == PartAssemblyKind::kDenseReshape;
    if (si >= sources.size() || sources[si].affine_pack || sources[si].csf ||
        sources[si].scalar_storage || sources[si].format.encoding != outputs[o].format.encoding ||
        !(squeezed ? SameCount(sources[si].format.shape, outputs[o].format.shape)
                   : sources[si].format.shape == outputs[o].format.shape))
      continue;
    outputs[o].fold = ScalarFold::kIdentity;
    outputs[o].format.encoding = format::Encoding::kF32;
    widened.push_back(o);
  }
  return widened;
}

std::expected<std::vector<AppliedParameterFold>, Error> FoldDerivedParameters(
    const spec::Stage& stage, std::vector<TensorAssembly>& outputs,
    std::span<const std::string_view> allowed) {
  std::map<std::string_view, std::uint32_t> by_name;
  for (std::uint32_t i = 0; i < outputs.size(); ++i) by_name.emplace(outputs[i].name, i);
  // Per fold: the outputs it governs, and whether it can cover them all.
  struct Governed {
    std::set<std::uint32_t> outputs;
    bool whole = true;
  };
  std::map<std::string_view, Governed> folds;
  // Every binding's tensor and the fold its role derives under its
  // instance's flags (empty: none).
  std::vector<std::pair<std::string_view, std::string_view>> bound;
  const auto visit = [&](const spec::ComponentRef& ref) -> std::expected<void, Error> {
    const components::ComponentDef* def = components::Find(ref.kind, ref.version);
    if (def == nullptr) return Bad("a parameter fold's spec names a component the catalog lacks");
    for (const spec::WeightBinding& w : ref.weights) {
      const auto role = components::RoleIndex(*def, w.role);
      if (!role) return Bad("a parameter fold's spec binds a role its component lacks");
      const components::DerivedValue& derived = def->roles[*role].derived;
      const bool derives = !derived.fold.empty() && FlagSet(ref, derived.flag) &&
                           (allowed.empty() || std::ranges::contains(allowed, derived.fold));
      bound.emplace_back(w.tensor, derives ? derived.fold : std::string_view{});
      if (!derived.fold.empty() && !derives) {
        // A role that could derive the fold may stay unfolded when its component
        // explicitly opts out with flag == false (e.g. Muse Glimmer's final norm);
        // once the stage carries the fold, components::FoldTensors treats an
        // absent flag as folded (cleared by unless_fold), so an omitted flag
        // keeps the fold unapplied.
        if (!FlagExplicitlyFalse(ref, derived.flag)) folds[derived.fold].whole = false;
      }
      if (!derives) continue;
      if (!ScalarOf(derived.fold)) return Bad("a derived role's fold has no importer transform");
      Governed& g = folds[derived.fold];
      const auto at = by_name.find(w.tensor);
      if (!w.stage.empty() || w.part != format::PartRole::kData || w.experts ||
          at == by_name.end() || !Foldable(outputs[at->second])) {
        g.whole = false;
        continue;
      }
      g.outputs.insert(at->second);
    }
    return {};
  };
  const auto visit_optional =
      [&](const std::optional<spec::ComponentRef>& ref) -> std::expected<void, Error> {
    return ref ? visit(*ref) : std::expected<void, Error>{};
  };
  if (auto ok = visit_optional(stage.embedding); !ok) return std::unexpected(ok.error());
  if (auto ok = visit_optional(stage.stream.mixing); !ok) return std::unexpected(ok.error());
  for (const auto& side : stage.side)
    if (auto ok = visit(side.source); !ok) return std::unexpected(ok.error());
  for (const auto& layer : stage.layers)
    for (const auto& c : layer.components)
      if (auto ok = visit(c); !ok) return std::unexpected(ok.error());
  if (auto ok = visit_optional(stage.heads.final_norm); !ok) return std::unexpected(ok.error());
  if (auto ok = visit_optional(stage.heads.output); !ok) return std::unexpected(ok.error());
  for (const auto& c : stage.heads.mtp)
    if (auto ok = visit(c); !ok) return std::unexpected(ok.error());
  // A tensor bound to a role that derives another fold, or none, keeps its
  // folds unapplied: its bytes cannot serve both readings.
  for (const auto& [tensor, fold] : bound)
    for (auto& [name, g] : folds) {
      const auto at = by_name.find(tensor);
      if (name != fold && at != by_name.end() && g.outputs.contains(at->second)) g.whole = false;
    }
  // A fold the stage already carries cannot apply twice.
  std::vector<AppliedParameterFold> applied;
  for (auto& [name, g] : folds) {
    if (!g.whole || g.outputs.empty() || std::ranges::contains(stage.folds, name)) continue;
    AppliedParameterFold a{.fold = std::string(name), .outputs = {}};
    for (const std::uint32_t o : g.outputs) {
      outputs[o].fold = ScalarOf(name);
      outputs[o].format.encoding = format::Encoding::kF32;
      a.outputs.push_back(o);
    }
    applied.push_back(std::move(a));
  }
  return applied;
}

std::expected<std::vector<std::uint32_t>, Error> TrimPaddedExl3Parameters(
    const spec::Stage& stage, std::vector<TensorAssembly>& outputs) {
  std::map<std::string_view, std::uint32_t> by_name;
  for (std::uint32_t i = 0; i < outputs.size(); ++i) by_name.emplace(outputs[i].name, i);
  const components::StageFacts facts{.width = stage.stream.width,
                                     .context = stage.context,
                                     .softcap = stage.heads.softcap,
                                     .streams = stage.stream.streams,
                                     .folds = stage.folds};
  const auto pad128 = [](std::uint64_t n) { return ((n + 127U) / 128U) * 128U; };
  struct Target {
    std::uint64_t width = 0;
    bool valid = true;
  };
  std::map<std::uint32_t, Target> targets;
  const auto visit = [&](const spec::ComponentRef& ref, components::Site site,
                         std::uint32_t layer) -> std::expected<void, Error> {
    const components::ComponentDef* def = components::Find(ref.kind, ref.version);
    if (def == nullptr) return Bad("a padded EXL3 parameter's spec names a missing component");
    auto params = components::Params::Of(def->params, ref);
    if (!params) return Bad("a padded EXL3 parameter's component params are invalid");
    const components::Instance in{.def = def,
                                  .ref = &ref,
                                  .params = std::move(*params),
                                  .stage = facts,
                                  .site = site,
                                  .layer = layer};
    const auto shapes = def->shapes(in);
    if (!shapes) return Bad("a padded EXL3 parameter's component shapes are invalid");
    for (const spec::WeightBinding& w : ref.weights) {
      const auto at = by_name.find(w.tensor);
      if (at == by_name.end()) continue;
      const auto role = components::RoleIndex(*def, w.role);
      if (!role) continue;
      const auto rs = std::ranges::find(*shapes, *role, &components::RoleShape::role);
      if (rs == shapes->end()) continue;
      const TensorAssembly& out = outputs[at->second];
      auto& t = targets[at->second];
      const bool dense_fp = out.format.layout == format::Layout::kDense &&
                            (out.format.encoding == format::Encoding::kF16 ||
                             out.format.encoding == format::Encoding::kBF16 ||
                             out.format.encoding == format::Encoding::kF32);
      const bool part_ok =
          out.parts.size() == 1 && out.parts[0].part == format::PartRole::kData &&
          ((out.parts[0].kind == PartAssemblyKind::kCopy && out.format.shape.rank == 1 &&
            rs->rank == 1) ||
           (out.parts[0].kind == PartAssemblyKind::kMatrices && out.format.shape.rank == 2 &&
            rs->rank == 2 && out.format.shape.ne[1] == rs->ne[1]));
      const bool padded = w.stage.empty() && w.part == format::PartRole::kData &&
                          def->roles[*role].small_parameter && dense_fp && part_ok && !out.fold &&
                          !out.permutation && !out.relayout_from && !out.transpose &&
                          out.format.stacked == 1 && rs->ne[0] != 0 &&
                          rs->ne[0] < out.format.shape.ne[0] &&
                          pad128(rs->ne[0]) == out.format.shape.ne[0];
      if (!padded) {
        t.valid = false;
        continue;
      }
      if (t.width == 0) {
        t.width = rs->ne[0];
      } else if (t.width != rs->ne[0]) {
        t.valid = false;
      }
    }
    return {};
  };
  const auto visit_opt = [&](const std::optional<spec::ComponentRef>& ref,
                             components::Site site) -> std::expected<void, Error> {
    return ref ? visit(*ref, site, 0) : std::expected<void, Error>{};
  };
  if (auto ok = visit_opt(stage.embedding, components::Site::kEmbedding); !ok)
    return std::unexpected(ok.error());
  if (auto ok = visit_opt(stage.stream.mixing, components::Site::kMixing); !ok)
    return std::unexpected(ok.error());
  for (const auto& side : stage.side)
    if (auto ok = visit(side.source, components::Site::kSide, 0); !ok)
      return std::unexpected(ok.error());
  for (std::uint32_t l = 0; l < stage.layers.size(); ++l)
    for (const auto& c : stage.layers[l].components)
      if (auto ok = visit(c, components::Site::kLayer, l); !ok) return std::unexpected(ok.error());
  if (auto ok = visit_opt(stage.heads.final_norm, components::Site::kFinalNorm); !ok)
    return std::unexpected(ok.error());
  if (auto ok = visit_opt(stage.heads.output, components::Site::kOutput); !ok)
    return std::unexpected(ok.error());
  for (const auto& c : stage.heads.mtp)
    if (auto ok = visit(c, components::Site::kOutput, 0); !ok) return std::unexpected(ok.error());
  std::vector<std::uint32_t> trimmed;
  for (const auto& [oi, t] : targets) {
    if (!t.valid || t.width == 0) continue;
    outputs[oi].format.shape.ne[0] = t.width;
    outputs[oi].trim_zero_tail = true;
    trimmed.push_back(oi);
  }
  return trimmed;
}

std::expected<std::vector<std::uint32_t>, Error> TranscodeLinearWeights(
    const spec::Stage& stage, std::span<const Tensor> sources, format::Encoding target,
    std::vector<TensorAssembly>& outputs) {
  if (target != format::Encoding::kQ4_K && target != format::Encoding::kQ4_0 &&
      target != format::Encoding::kQ4_1) {
    return std::unexpected(Error{.rule = Rule::kUnsupported,
                                 .reason = "--transcode supports only q4_k, q4_0 or q4_1"});
  }
  for (const auto& out : outputs) {
    if (format::Info(out.format.encoding).quantized) {
      return std::unexpected(
          Error{.rule = Rule::kQuantization,
                .reason = "--transcode only applies to floating-point checkpoints; source "
                          "checkpoint is already quantized"});
    }
  }
  std::map<std::string_view, std::uint32_t> by_name;
  for (std::uint32_t i = 0; i < outputs.size(); ++i) by_name.emplace(outputs[i].name, i);
  std::vector<bool> bound(outputs.size(), false);
  std::vector<bool> ineligible(outputs.size(), false);
  auto visited =
      EachComponent(stage, [&](const spec::ComponentRef& ref) -> std::expected<void, Error> {
        const components::ComponentDef* def = components::Find(ref.kind, ref.version);
        if (def == nullptr) return Bad("a transcode's spec names a component the catalog lacks");
        const bool is_output_head =
            ref.kind == "head.linear" || ref.kind == "output_head" || ref.kind == "lm_head";
        for (const spec::WeightBinding& w : ref.weights) {
          const auto at = by_name.find(w.tensor);
          if (at == by_name.end()) continue;
          const std::uint32_t oi = at->second;
          bound[oi] = true;
          const auto role = components::RoleIndex(*def, w.role);
          if (!role) return Bad("a transcode's spec binds a role its component lacks");
          const components::WeightRole& wr = def->roles[*role];
          const bool sensitive_4bit_role =
              (target == format::Encoding::kQ4_K || target == format::Encoding::kQ4_0 ||
               target == format::Encoding::kQ4_1) &&
              (w.role == "fc" || w.role == "conv_proj" || w.role == "selector_hidden");
          if (!w.stage.empty() || w.part != format::PartRole::kData || w.experts ||
              wr.import_transform.row_table || wr.f32_read || wr.small_parameter ||
              (is_output_head && w.role == "weight") || sensitive_4bit_role) {
            ineligible[oi] = true;
            continue;
          }
          if (!wr.encodings.empty() && !std::ranges::contains(wr.encodings, target)) {
            ineligible[oi] = true;
          }
        }
        return {};
      });
  if (!visited) return std::unexpected(visited.error());
  const std::uint64_t block_elements = format::Info(target).block_elements;
  std::vector<std::uint32_t> transcoded;
  for (std::uint32_t oi = 0; oi < outputs.size(); ++oi) {
    if (!bound[oi] || ineligible[oi]) continue;
    auto& out = outputs[oi];
    if (out.name == "output.weight" || out.name == "lm_head.weight" ||
        out.name == "token_embd.weight" || out.name == "embed_tokens.weight")
      continue;
    if (out.fold || out.transpose || out.permutation || out.relayout_from || out.kv_split ||
        out.trim_zero_tail || out.separate_tensor_scale || out.transcode_from)
      continue;
    if (out.parts.size() != 1 || out.parts[0].kind != PartAssemblyKind::kCopy ||
        out.parts[0].part != format::PartRole::kData || out.parts[0].sources.size() != 1)
      continue;
    if (out.format.layout != format::Layout::kDense || out.format.shape.rank != 2 ||
        out.format.stacked != 1)
      continue;
    const format::Encoding src_enc = out.format.encoding;
    if (src_enc != format::Encoding::kBF16 && src_enc != format::Encoding::kF16 &&
        src_enc != format::Encoding::kF32)
      continue;
    if (out.format.shape.ne[0] == 0 || out.format.shape.ne[1] == 0 ||
        out.format.shape.ne[0] % block_elements != 0)
      continue;
    const std::uint32_t si = out.parts[0].sources[0];
    if (si >= sources.size() || sources[si].affine_pack || sources[si].csf ||
        sources[si].scalar_storage || sources[si].scalar_fold ||
        sources[si].format.encoding != src_enc || sources[si].format.shape != out.format.shape)
      continue;
    out.transcode_from = src_enc;
    out.format.encoding = target;
    out.format.layout = format::Layout::kGgmlBlocks;
    transcoded.push_back(oi);
  }
  return transcoded;
}

}  // namespace llmp::import
