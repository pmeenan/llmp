// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/expert_relayout.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>

#include "components/component.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "spec/mapping.h"
#include "spec/spec.h"

namespace llmp::import {
namespace {

using format::Encoding;
using format::Layout;
using format::PartRole;

// The encodings whose routed experts are relaid out: those whose grouped
// products read the scale atoms today (NVFP4's W4A4 grouped GEMM and the
// format ladder's atom decoders).
constexpr std::array kEncodings = {Encoding::kNvfp4, Encoding::kMxfp8, Encoding::kMxfp4};
// The encodings a row-gathered table is relaid out to row_interleaved for:
// those a device kernel reads in that layout (NVFP4's llmp.nvfp4.get_rows
// and the format ladder's nvfp4.row_interleaved decoder). Another joins
// with its readers; until then its table stays split, which its row
// lookups read.
constexpr std::array kRowTableEncodings = {Encoding::kNvfp4};

std::unexpected<Error> Bad(std::string_view why) {
  return std::unexpected(Error{.rule = Rule::kConfig, .reason = why});
}

const PartAssembly* PartOf(const TensorAssembly& a, PartRole role) {
  const auto found = std::ranges::find(a.parts, role, &PartAssembly::part);
  return found == a.parts.end() ? nullptr : &*found;
}

// The relaid-out table of `gate` (with `up` stacked after it, expert by
// expert, when given).
std::expected<TensorAssembly, Error> Relaid(const TensorAssembly& gate, const TensorAssembly* up,
                                            std::string name) {
  TensorAssembly out{.name = std::move(name), .format = gate.format};
  out.format.layout = Layout::kScaleAtoms;
  out.format.params.tensor_scale = false;
  out.relayout_from = Layout::kSplit;
  if (up != nullptr) {
    if (out.format.shape.ne[1] > std::numeric_limits<std::uint64_t>::max() / 2)
      return Bad("stacked expert table height overflows");
    out.format.stacked = 2;
    out.format.shape.ne[1] *= 2;
  }
  if (!format::PartsOf(out.format)) return Bad("relaid expert table format has invalid parts");
  for (const PartRole role : {PartRole::kCodes, PartRole::kBlockScales}) {
    const PartAssembly* g = PartOf(gate, role);
    PartAssembly part{
        .part = role, .kind = up == nullptr ? g->kind : PartAssemblyKind::kMatrices, .sources = {}};
    if (up == nullptr) {
      part.sources = g->sources;
    } else {
      const PartAssembly* u = PartOf(*up, role);
      part.sources.reserve(2 * g->sources.size());
      for (std::size_t e = 0; e < g->sources.size(); ++e) {
        part.sources.push_back(g->sources[e]);
        part.sources.push_back(u->sources[e]);
      }
    }
    out.parts.push_back(std::move(part));
  }
  return out;
}

std::string ExpandPattern(std::string_view pattern, std::uint32_t layer) {
  const auto at = pattern.find(spec::kLayerField);
  if (at == std::string_view::npos) return std::string(pattern);
  return std::format("{}{}{}", pattern.substr(0, at), layer,
                     pattern.substr(at + spec::kLayerField.size()));
}

// A mapping's tensor rule's role's import transform (the catalog's, by its
// slot's component), or null.
const components::ImportTransform* TransformOf(const spec::Mapping& m, const spec::TensorRule& r) {
  if (r.role.empty()) return nullptr;
  const auto slot = std::ranges::find(m.slots, r.slot, &spec::SlotRule::slot);
  return slot == m.slots.end() ? nullptr
                               : components::ImportTransformOf(slot->kind, slot->version, r.role);
}

// The stacked table's name for the gate rule `gate` at `layer`: the rule of
// the role its transform stacks into, in the same slot, holding codes or
// data (a ".weight" spelling first).
std::string StackedNameFromRules(std::span<const spec::TensorRule> tensors,
                                 const spec::TensorRule& gate, std::string_view stacked,
                                 std::uint32_t layer, bool require_weight_suffix) {
  for (const auto& s : tensors) {
    if (s.slot != gate.slot || s.role != stacked ||
        (s.part != PartRole::kCodes && s.part != PartRole::kData))
      continue;
    if (require_weight_suffix && !s.pattern.ends_with(".weight")) continue;
    return ExpandPattern(s.pattern, layer);
  }
  return {};
}

std::string StackedName(std::span<const spec::TensorRule> tensors, const spec::TensorRule& gate,
                        std::string_view stacked, std::uint32_t layer) {
  if (stacked.empty()) return {};
  for (const bool require_weight : {true, false})
    if (auto s = StackedNameFromRules(tensors, gate, stacked, layer, require_weight); !s.empty())
      return s;
  return {};
}

std::optional<std::uint32_t> MatchLayer(std::string_view pattern, std::string_view name) {
  const auto at = pattern.find(spec::kLayerField);
  if (at == std::string_view::npos) {
    return pattern == name ? std::optional<std::uint32_t>(0) : std::nullopt;
  }
  const auto before = pattern.substr(0, at);
  const auto after = pattern.substr(at + spec::kLayerField.size());
  if (name.size() <= before.size() + after.size() || !name.starts_with(before) ||
      !name.ends_with(after)) {
    return std::nullopt;
  }
  const auto digits = name.substr(before.size(), name.size() - before.size() - after.size());
  if (digits.empty() || digits.size() > 5 || (digits.size() > 1 && digits[0] == '0')) {
    return std::nullopt;
  }
  std::uint32_t layer = 0;
  const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), layer);
  if (parsed.ec != std::errc{} || parsed.ptr != digits.data() + digits.size() ||
      layer >= (1U << 16U)) {
    return std::nullopt;
  }
  return layer;
}

// A routed-expert table of `m`'s rules: the role its rule binds declares
// an expert projection (components::ImportTransform). Its MoE is its
// layer's, a drafter's apart from its target's.
std::optional<ExpertTable> MatchInRules(const spec::Mapping& m,
                                        std::span<const spec::TensorRule> tensors,
                                        std::string_view name, std::uint32_t output) {
  for (const auto& r : tensors) {
    if (r.part != PartRole::kData && r.part != PartRole::kCodes) continue;
    const components::ImportTransform* transform = TransformOf(m, r);
    if (transform == nullptr || transform->expert == components::ExpertProjection::kNone) continue;
    const auto layer = MatchLayer(r.pattern, name);
    if (!layer) continue;
    ExpertProjection proj = ExpertProjection::kDown;
    if (transform->expert == components::ExpertProjection::kGate)
      proj = ExpertProjection::kGate;
    else if (transform->expert == components::ExpertProjection::kUp)
      proj = ExpertProjection::kUp;
    else if (transform->expert == components::ExpertProjection::kGateUp)
      proj = ExpertProjection::kGateUp;
    const std::uint32_t moe_base = m.role == spec::StageRole::kDrafter ? (1U << 16U) : 0U;
    return ExpertTable{.output = output,
                       .projection = proj,
                       .moe = moe_base + *layer,
                       .name = std::string(name),
                       .stacked = proj == ExpertProjection::kGate
                                      ? StackedName(tensors, r, transform->stacked, *layer)
                                      : "",
                       .scales = std::string(name) + "_scale_2"};
  }
  return std::nullopt;
}

std::optional<ExpertTable> MatchInMapping(const spec::Mapping& m, std::string_view name,
                                          std::uint32_t output) {
  if (auto t = MatchInRules(m, m.tensors, name, output)) return t;
  for (const auto& d : m.dialects) {
    if (auto t = MatchInRules(m, d.tensors, name, output)) return t;
  }
  return std::nullopt;
}

}  // namespace

std::expected<std::optional<ExpertTable>, Error> ExpertTableOf(const TensorAssembly& tensor,
                                                               std::uint32_t output,
                                                               const spec::Mapping& mapping) {
  if (auto t = MatchInMapping(mapping, tensor.name, output)) return t;
  if (mapping.companion != nullptr) {
    if (auto t = MatchInMapping(*mapping.companion, tensor.name, output)) return t;
  }
  return std::optional<ExpertTable>{};
}

bool RelaysOut(const format::TensorFormat& t) {
  if (t.layout != Layout::kSplit || t.shape.rank != 3 || t.stacked != 1 ||
      !std::ranges::contains(kEncodings, t.encoding)) {
    return false;
  }
  const auto block = format::Info(t.encoding).block_elements;
  if (block == 0 || t.shape.ne[0] % block != 0) return false;
  const auto blocks = t.shape.ne[0] / block;
  const bool rows_ok =
      t.shape.ne[1] % format::kScaleAtomRows == 0 ||
      (t.encoding == Encoding::kNvfp4 && t.params.fp4_inputs && t.shape.ne[1] % 64 == 0);
  return t.shape.ne[1] != 0 && rows_ok && blocks % format::kScaleAtomBlocks == 0;
}

namespace {

// Whether a listed table relays out: a table stacked at its source in
// NVFP4 or MXFP8 (the grouped GEMM's and the scale-atom GEMV's operand; an
// MXFP4 one keeps its layout, as before the role was listed) and
// where each of its gate and up takes whole atoms (so its atoms are the
// two matrices' own, as a gate stacked with its up gives).
bool RelaysOutAs(const format::TensorFormat& t, ExpertProjection projection) {
  return RelaysOut(t) && (projection != ExpertProjection::kGateUp ||
                          ((t.encoding == Encoding::kNvfp4 || t.encoding == Encoding::kMxfp8) &&
                           t.shape.ne[1] % (2 * format::kScaleAtomRows) == 0));
}

// Whether a gate/up half can relay out once stacked with its partner: its
// rows are a multiple of 64 (so 2 * rows is whole 128-row scale atoms and
// each half splits any shared band on a 32-row sub-band boundary).
bool RelaysOutStackedHalf(const format::TensorFormat& t) {
  if (t.layout != Layout::kSplit || t.shape.rank != 3 || t.stacked != 1 ||
      !std::ranges::contains(kEncodings, t.encoding)) {
    return false;
  }
  const auto block = format::Info(t.encoding).block_elements;
  if (block == 0 || t.shape.ne[0] % block != 0) return false;
  const auto blocks = t.shape.ne[0] / block;
  return t.shape.ne[1] != 0 && t.shape.ne[1] % 64 == 0 &&
         (2 * t.shape.ne[1]) % format::kScaleAtomRows == 0 &&
         blocks % format::kScaleAtomBlocks == 0;
}

}  // namespace

std::expected<ExpertRelayoutSummary, Error> RelayoutExpertTables(
    std::vector<TensorAssembly>& outputs, std::span<const ExpertTable> tables) {
  std::vector<const ExpertTable*> listed(outputs.size(), nullptr);
  for (const ExpertTable& t : tables) {
    if (t.output >= outputs.size() || listed[t.output] != nullptr || t.name.empty())
      return Bad("an expert table outside the outputs, listed twice or unnamed");
    const TensorAssembly& a = outputs[t.output];
    listed[t.output] = &t;
    // A table of another encoding or layout is kept as it is assembled (an
    // MLX drafter's pre-stacked affine experts); only one relaid out must be
    // gathered expert by expert.
    const bool may_stack_half =
        (t.projection == ExpertProjection::kGate || t.projection == ExpertProjection::kUp) &&
        RelaysOutStackedHalf(a.format);
    if (!RelaysOutAs(a.format, t.projection) && !may_stack_half) continue;
    const bool gathered = std::ranges::all_of(a.parts, [&](const PartAssembly& p) {
      return p.kind == PartAssemblyKind::kMatrices && p.sources.size() == a.format.shape.ne[2];
    });
    // A table stored whole: one source a part, its tensor scale (NVFP4's
    // one scalar for every expert) broadcast to the per-expert vector.
    const bool prestacked =
        (a.format.encoding == Encoding::kNvfp4 || a.format.encoding == Encoding::kMxfp8) &&
        std::ranges::all_of(a.parts, [](const PartAssembly& p) {
          return p.kind == PartAssemblyKind::kCopy && p.sources.size() == 1;
        });
    if (a.permutation || a.relayout_from || a.format.shape.rank != 3 ||
        PartOf(a, PartRole::kCodes) == nullptr || PartOf(a, PartRole::kBlockScales) == nullptr ||
        (!gathered && !prestacked))
      return Bad("an expert table that is not a whole gathered table");
  }
  // Each relaid gate's up, by output.
  const auto is_gathered = [](const TensorAssembly& a) {
    return !a.parts.empty() && std::ranges::all_of(a.parts, [&](const PartAssembly& p) {
      return p.kind == PartAssemblyKind::kMatrices && p.sources.size() == a.format.shape.ne[2];
    });
  };
  std::vector<std::optional<std::uint32_t>> partner(outputs.size());
  std::vector<bool> absorbed(outputs.size(), false);
  for (const ExpertTable& g : tables) {
    if (g.projection != ExpertProjection::kGate ||
        (!RelaysOut(outputs[g.output].format) && !RelaysOutStackedHalf(outputs[g.output].format)) ||
        !is_gathered(outputs[g.output]))
      continue;
    for (const ExpertTable& u : tables) {
      if (u.projection == ExpertProjection::kUp && u.moe == g.moe &&
          outputs[u.output].format == outputs[g.output].format && is_gathered(outputs[u.output]) &&
          !absorbed[u.output]) {
        partner[g.output] = u.output;
        absorbed[u.output] = true;
        break;
      }
    }
  }
  ExpertRelayoutSummary summary;
  std::vector<TensorAssembly> rewritten;
  std::vector<TensorAssembly> scales;
  rewritten.reserve(outputs.size());
  const auto add_scales = [&](const TensorAssembly& a, const ExpertTable& t) {
    const PartAssembly* part = PartOf(a, PartRole::kTensorScale);
    if (part == nullptr) return !a.format.params.tensor_scale;
    const bool one_for_all = part->kind == PartAssemblyKind::kCopy && part->sources.size() == 1 &&
                             a.format.shape.ne[2] > 1;
    if (t.scales.empty() || (part->sources.size() != a.format.shape.ne[2] && !one_for_all))
      return false;
    TensorAssembly v{.name = t.scales,
                     .format = {.encoding = Encoding::kF32,
                                .layout = Layout::kDense,
                                .shape = {.ne = {a.format.shape.ne[2], 1, 1, 1}, .rank = 1}}};
    v.parts.push_back(
        {.part = PartRole::kData, .kind = PartAssemblyKind::kScalars, .sources = part->sources});
    scales.push_back(std::move(v));
    ++summary.scale_vectors;
    return true;
  };
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    const ExpertTable* t = listed[i];
    if (t == nullptr ||
        (!RelaysOutAs(outputs[i].format, t->projection) && !partner[i] && !absorbed[i])) {
      auto& out = outputs[i];
      if (t != nullptr && out.format.encoding == Encoding::kNvfp4 &&
          out.format.layout == Layout::kSplit && out.format.shape.rank == 3 &&
          out.format.params.tensor_scale) {
        if (!add_scales(out, *t)) return Bad("an expert table's tensor scales have no vector name");
        std::erase_if(out.parts,
                      [](const auto& part) { return part.part == PartRole::kTensorScale; });
        out.format.params.tensor_scale = false;
        out.separate_tensor_scale = true;
      }
      rewritten.push_back(std::move(out));
      continue;
    }
    if (absorbed[i]) continue;  // stacked with its gate
    const auto partner_idx = partner[i];
    const TensorAssembly* up = partner_idx ? &outputs[*partner_idx] : nullptr;
    if (!add_scales(outputs[i], *t) || (partner_idx && !add_scales(*up, *listed[*partner_idx])))
      return Bad("an expert table's tensor scales have no vector name");
    if (up != nullptr && t->stacked.empty()) return Bad("a stacked gate and up table has no name");
    auto relaid = Relaid(outputs[i], up, up != nullptr ? t->stacked : t->name);
    if (!relaid) return std::unexpected(relaid.error());
    // A table stacked at its source: its gate's rows, then its up's, each
    // whole atoms (RelaysOut), as Relaid stacks a gate with its up.
    if (t->projection == ExpertProjection::kGateUp) {
      relaid->format.stacked = 2;
      if (!format::PartsOf(relaid->format))
        return Bad("relaid expert table format has invalid parts");
      ++summary.stacked;
    }
    rewritten.push_back(std::move(*relaid));
    ++summary.tables;
    if (up != nullptr) ++summary.stacked;
  }
  for (auto& v : scales) rewritten.push_back(std::move(v));
  outputs = std::move(rewritten);
  return summary;
}

std::expected<ExpertRelayoutSummary, Error> RelayoutExpertTables(
    std::vector<TensorAssembly>& outputs, const spec::Mapping& mapping) {
  std::vector<ExpertTable> tables;
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    if (!outputs[i].parts.empty() &&
        std::ranges::all_of(outputs[i].parts,
                            [](const PartAssembly& p) {
                              return p.kind == PartAssemblyKind::kCopy && p.sources.size() == 1;
                            }) &&
        ((outputs[i].format.encoding != Encoding::kNvfp4 &&
          outputs[i].format.encoding != Encoding::kMxfp8) ||
         outputs[i].permutation ||
         (outputs[i].format.params.tensor_scale &&
          (outputs[i].format.shape.rank != 3 || !RelaysOut(outputs[i].format))))) {
      continue;
    }
    auto table = ExpertTableOf(outputs[i], static_cast<std::uint32_t>(i), mapping);
    if (!table) return std::unexpected(table.error());
    if (*table) tables.push_back(std::move(**table));
  }
  return RelayoutExpertTables(outputs, tables);
}

namespace {

// Whether `matrix` is a declared row-lookup table of the mapping (or its
// companion's): a copied table can still be gathered or row-paged by its
// component, so its row-addressable split scales are preserved even if
// another role uses it as a linear (for example, a tied embedding/output
// head).
bool RowTableOf(const TensorAssembly& matrix, const spec::Mapping& mapping) {
  const auto row_table = [&](const spec::Mapping& m) {
    const auto in_rules = [&](std::span<const spec::TensorRule> rules) {
      return std::ranges::any_of(rules, [&](const auto& rule) {
        const auto* transform = TransformOf(m, rule);
        return transform && transform->row_table &&
               (MatchLayer(rule.pattern, matrix.name) ||
                (!rule.fallback.empty() && MatchLayer(rule.fallback, matrix.name)));
      });
    };
    return in_rules(m.tensors) || std::ranges::any_of(m.dialects, [&](const auto& dialect) {
             return in_rules(dialect.tensors);
           });
  };
  return row_table(mapping) || (mapping.companion && row_table(*mapping.companion));
}

// Whether every part of `matrix` is one whole source copied, and it holds
// exactly `roles`.
bool CopiedParts(const TensorAssembly& matrix, std::span<const PartRole> roles) {
  return matrix.parts.size() == roles.size() &&
         std::ranges::all_of(roles,
                             [&](PartRole role) { return PartOf(matrix, role) != nullptr; }) &&
         std::ranges::all_of(matrix.parts, [](const auto& part) {
           return part.kind == PartAssemblyKind::kCopy && part.sources.size() == 1;
         });
}

}  // namespace

std::expected<bool, Error> RelayoutBlockScaledMatrix(TensorAssembly& matrix,
                                                     const spec::Mapping& mapping) {
  if (RowTableOf(matrix, mapping)) return false;
  const auto& f = matrix.format;
  const bool mxfp8 = f.encoding == Encoding::kMxfp8;
  // A declared W4A4 NVFP4 matrix (fp4_inputs; F7f): its block-scaled GEMM
  // reads the atoms, its few-row vector products read them too; its tensor
  // scale is copied as it is.
  const bool nvfp4 = f.encoding == Encoding::kNvfp4 && f.params.fp4_inputs && f.params.tensor_scale;
  const bool rows_ok = f.shape.ne[1] % format::kScaleAtomRows == 0 ||
                       (nvfp4 && f.shape.ne[1] != 0 && f.shape.ne[1] % 64 == 0);
  if ((!mxfp8 && !nvfp4) || f.layout != Layout::kSplit || f.shape.rank != 2 || f.stacked != 1 ||
      f.shape.ne[0] % (format::kScaleAtomBlocks * format::Info(f.encoding).block_elements) != 0 ||
      !rows_ok || matrix.fold || matrix.relayout_from)
    return false;
  constexpr std::array kMxfp8Roles{PartRole::kCodes, PartRole::kBlockScales};
  constexpr std::array kNvfp4Roles{PartRole::kCodes, PartRole::kBlockScales,
                                   PartRole::kTensorScale};
  if (!format::PartsOf(f) ||
      !(mxfp8 ? CopiedParts(matrix, kMxfp8Roles) : CopiedParts(matrix, kNvfp4Roles)))
    return false;
  matrix.format.layout = Layout::kScaleAtoms;
  matrix.relayout_from = Layout::kSplit;
  return true;
}

// The weights whose checkpoint declares FP4 activations (D-130's
// carve-out), a per-linear quantization fact: ModelOpt's W4A4 NVFP4 writes
// each such linear's static `<name>.input_scale` beside `<name>.weight`
// (also inside MIXED_PRECISION; its W4A16_NVFP4 writes none). Only the
// presence counts: the W4A4 products quantize activations with a dynamic
// per-row scale.
std::set<std::string, std::less<>> DeclaredFp4Weights(const Checkpoint& source) {
  std::set<std::string, std::less<>> declared;
  // Only ModelOpt's W4A4 algorithms declare (NVFP4, or a MIXED_PRECISION
  // checkpoint, whose NVFP4 layers write input_scale and whose W4A16 ones
  // do not); a W4A16_NVFP4 checkpoint's stray input_scale declares nothing.
  if (source.quantization != "modelopt NVFP4" &&
      source.quantization != "modelopt MIXED_PRECISION" &&
      source.quantization != "modelopt PARAMETER_GROUPS" &&
      source.quantization != "compressed-tensors nvfp4-pack-quantized" &&
      source.quantization != "compressed-tensors mixed-precision")
    return declared;
  // A linear's `<name>.input_scale` (or compressed-tensors'
  // `<name>.input_global_scale`) declares `<name>.weight`; a stacked
  // expert projection's `<m>.<p>_input_scale` (Llama 4's
  // `experts.gate_up_proj_input_scale`) declares `<m>.<p>` and
  // `<m>.<p>.weight`, the name the ModelOpt reader gives its codes
  // (hf_quant.cc binds a stacked table as `<m>.<p>.weight`). A parameter-group
  // tensor whose `required_activation_quantization` declared `nvfp4_e2m1`
  // already carries `format.params.fp4_inputs`.
  constexpr std::string_view kInputScale = ".input_scale";
  constexpr std::string_view kInputGlobalScale = ".input_global_scale";
  constexpr std::string_view kStackedInputScale = "_input_scale";
  for (const Tensor& t : source.tensors) {
    if (t.format.encoding == format::Encoding::kNvfp4 && t.format.params.fp4_inputs) {
      declared.insert(t.name);
    }
    if (t.name.size() > kInputScale.size() && t.name.ends_with(kInputScale)) {
      declared.insert(t.name.substr(0, t.name.size() - kInputScale.size()) + ".weight");
    } else if (t.name.size() > kInputGlobalScale.size() && t.name.ends_with(kInputGlobalScale)) {
      declared.insert(t.name.substr(0, t.name.size() - kInputGlobalScale.size()) + ".weight");
    } else if (t.name.size() > kStackedInputScale.size() && t.name.ends_with(kStackedInputScale)) {
      std::string stacked = t.name.substr(0, t.name.size() - kStackedInputScale.size());
      declared.insert(stacked + ".weight");
      declared.insert(std::move(stacked));
    }
  }
  return declared;
}

// Whether every source of a matrix's codes is a declared weight.
bool DeclaresFp4Inputs(const TensorAssembly& matrix, const Checkpoint& source,
                       const std::set<std::string, std::less<>>& declared) {
  const auto codes = std::ranges::find(matrix.parts, PartRole::kCodes, &PartAssembly::part);
  return codes != matrix.parts.end() && !codes->sources.empty() &&
         std::ranges::all_of(codes->sources, [&](std::uint32_t i) {
           return i < source.tensors.size() && declared.contains(source.tensors[i].name);
         });
}

std::expected<bool, Error> RelayoutRowTable(TensorAssembly& table) {
  const auto& f = table.format;
  const PartAssembly* codes = PartOf(table, PartRole::kCodes);
  const PartAssembly* scales = PartOf(table, PartRole::kBlockScales);
  const PartAssembly* tensor_scale = PartOf(table, PartRole::kTensorScale);
  if (f.layout != Layout::kSplit || f.shape.rank != 2 || f.stacked != 1 ||
      !std::ranges::contains(kRowTableEncodings, f.encoding) || table.permutation ||
      table.relayout_from || codes == nullptr || scales == nullptr ||
      codes->kind != PartAssemblyKind::kRows || scales->kind != PartAssemblyKind::kRows ||
      codes->sources.size() != scales->sources.size() ||
      table.parts.size() != (tensor_scale != nullptr ? 3U : 2U) ||
      (tensor_scale != nullptr && tensor_scale->kind != PartAssemblyKind::kSharedTensorScale))
    return false;
  PartAssembly data{.part = PartRole::kData, .kind = PartAssemblyKind::kInterleavedRows};
  data.sources.reserve(2 * codes->sources.size());
  for (std::size_t i = 0; i < codes->sources.size(); ++i) {
    data.sources.push_back(codes->sources[i]);
    data.sources.push_back(scales->sources[i]);
  }
  std::vector<PartAssembly> parts;
  parts.push_back(std::move(data));
  if (tensor_scale != nullptr) parts.push_back(*tensor_scale);
  table.parts = std::move(parts);
  table.format.layout = Layout::kRowInterleaved;
  table.relayout_from = Layout::kSplit;
  return true;
}

}  // namespace llmp::import
