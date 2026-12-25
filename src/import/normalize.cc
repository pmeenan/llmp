// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "import/normalize.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <type_traits>
#include <utility>
#include <vector>

#include "base/check.h"
#include "base/json.h"
#include "base/sha256.h"
#include "components/component.h"
#include "components/step.h"
#include "import/expert_relayout.h"
#include "import/files.h"
#include "import/image_pipeline.h"
#include "import/kv_b_split.h"
#include "import/mistral_quant.h"
#include "import/parameter_folds.h"
#include "import/readers/gguf.h"
#include "import/sampling_defaults.h"
#include "import/stage_recipe.h"
#include "import/transforms.h"
#include "spec/spec.h"
#include "spec/stored.h"

namespace llmp::import {
namespace nd = normalization_detail;
namespace json = base::json;
namespace {
using Failure = std::unexpected<Error>;
Failure Bad(std::string_view reason, ItemKind kind = ItemKind::kNone, std::uint64_t item = kNoItem,
            Rule rule = Rule::kContainer) {
  return Failure(Error{.rule = rule, .reason = reason, .kind = kind, .item = item});
}
Failure Bad(std::string_view reason, Rule rule) {
  return Failure(Error{.rule = rule, .reason = reason});
}
struct Arithmetic {
  bool ok = true;
  std::uint64_t Add(std::uint64_t a, std::uint64_t b) {
    std::uint64_t out = 0;
    if (__builtin_add_overflow(a, b, &out)) ok = false;
    return out;
  }
  std::uint64_t Mul(std::uint64_t a, std::uint64_t b) {
    std::uint64_t out = 0;
    if (__builtin_mul_overflow(a, b, &out)) ok = false;
    return out;
  }
};
// NOLINTBEGIN(readability-redundant-member-init)
struct Key {
  MetadataClass kind = MetadataClass::kAuxiliary;
  std::string_view canonical{};
  std::uint8_t types = 0;
  std::uint32_t auxiliary = 0;
};
// NOLINTEND(readability-redundant-member-init)
constexpr std::string_view kUnconsumedSemantics =
    "unconsumed semantic metadata changes unsupported mapping semantics";
constexpr std::string_view kUnclassifiedConfig =
    "a configuration key its mapping neither reads nor classifies, and not known provenance";
// A transformers-style config (safetensors, MLX, EXL3): its keys are refused
// unless classified (the mapping's, or spec::HfProvenanceKeys).
bool HfConfigSource(std::string_view container) {
  return container == "safetensors" || container == "mlx" || container == "exl3" ||
         container == "fitq" || container == "tfq6" || container == "pytorch_zip";
}
// A source value stated as JSON null: what the source states as "no value".
bool IsNull(const MetaValue* value) {
  return value != nullptr && std::holds_alternative<std::nullptr_t>(*value);
}
std::expected<Key, std::string_view> Classify(const spec::Mapping& t, std::string_view container,
                                              std::string_view key, bool is_null = false,
                                              const Checkpoint* source = nullptr) {
  const auto& m = t;
  if ((container == "gguf" &&
       (key == "general.architecture" || key == "general.alignment" || key == "split.no" ||
        key == "split.count" || key == "split.tensors.count")) ||
      ((container == "exl3" || container == "fitq" || container == "tfq6" ||
        container == "safetensors" || container == "mlx") &&
       key == "model_type"))
    return Key{.kind = MetadataClass::kStructural, .canonical = key};
  std::string_view nested = key;
  if (!m.source_key_prefix.empty() && nested.starts_with(m.source_key_prefix))
    nested.remove_prefix(m.source_key_prefix.size());
  std::string_view stripped = key;
  const bool has_key_prefix = !m.key_prefix.empty() && key.size() > m.key_prefix.size() &&
                              key.starts_with(m.key_prefix) && key[m.key_prefix.size()] == '.';
  if (has_key_prefix) stripped = key.substr(m.key_prefix.size() + 1);
  if (is_null && (std::ranges::contains(t.null_semantics, key) ||
                  (nested != key && std::ranges::contains(t.null_semantics, nested)) ||
                  (has_key_prefix && std::ranges::contains(t.null_semantics, stripped))))
    return Key{.auxiliary = static_cast<std::uint32_t>(t.auxiliary.size())};
  auto canonical = key;
  bool aliased = false;
  for (const auto& alias : t.key_aliases) {
    if (key == alias.source ||
        (m.key_prefix.empty() && nested != key && alias.unless_present.empty() &&
         nested == alias.source) ||
        (has_key_prefix && stripped == alias.source)) {
      if (!alias.unless_present.empty() && source) {
        const auto* present = source->FindValue(alias.unless_present);
        if (present && !IsNull(present)) continue;
      }
      canonical = alias.canonical;
      aliased = true;
      break;
    }
  }
  const auto match_key = [&](std::string_view rule_key) {
    return aliased ? spec::MatchesCanonicalKey(m, rule_key, canonical)
                   : spec::IsCanonicalKey(m, rule_key, canonical);
  };
  const auto unprefixed = spec::UnprefixedKey(m, canonical);
  for (const auto& requirement : t.tensor_presence)
    if (canonical == requirement.flag ||
        (m.key_prefix.empty() && nested != key && nested == requirement.flag))
      return Key{
          .kind = MetadataClass::kSelected, .canonical = requirement.flag, .types = nd::kFlag};
  for (const auto& requirement : t.requirements)
    if (match_key(requirement.key) &&
        (requirement.require_equal || !requirement.equals_key.empty() || requirement.positive ||
         requirement.boolean)) {
      const std::uint8_t kt = nd::KeyTypes(m, canonical, aliased);
      return Key{.kind = MetadataClass::kSelected,
                 .canonical = unprefixed,
                 .types = static_cast<std::uint8_t>(kt != 0 ? kt : nd::kInteger)};
    }
  if (const auto types = nd::KeyTypes(m, canonical, aliased); types != 0) {
    // Stated as null where its absence leaves what it sets unset: absent,
    // kept as unread source provenance (a dense Gemma 4 release's
    // `num_experts: null`). Any other null stays refused as mistyped.
    if (is_null && nd::NullMeansAbsent(m, canonical, aliased))
      return Key{.auxiliary = static_cast<std::uint32_t>(t.auxiliary.size())};
    return Key{.kind = MetadataClass::kSelected, .canonical = unprefixed, .types = types};
  }
  for (const auto& list : t.lists)
    if (match_key(list.key))
      return Key{.kind = MetadataClass::kSelected, .canonical = unprefixed, .types = nd::kIntegers};
  const auto auxiliary_match = [&](std::string_view candidate, std::string_view prefix) {
    return prefix.ends_with('.') ? candidate.starts_with(prefix) : candidate == prefix;
  };
  for (std::size_t i = 0; i < t.auxiliary.size(); ++i)
    if (auxiliary_match(key, t.auxiliary[i].prefix))
      return Key{.auxiliary = static_cast<std::uint32_t>(i)};
  for (std::size_t i = 0; nested != key && i < t.auxiliary.size(); ++i)
    if (auxiliary_match(nested, t.auxiliary[i].prefix))
      return Key{.auxiliary = static_cast<std::uint32_t>(i)};
  // A flattened array element is classified by its parent key (shared with
  // the image pipeline's component configs, FlattenedArrayParent).
  if (const auto parent_key = FlattenedArrayParent(key)) {
    if (const auto parent = Classify(t, container, *parent_key, false, source)) {
      if (parent->kind == MetadataClass::kSelected)
        return Key{.auxiliary = static_cast<std::uint32_t>(t.auxiliary.size())};
      if (parent->kind == MetadataClass::kAuxiliary) return *parent;
    }
  }
  const auto semantic_match = [&](std::string_view candidate, std::string_view semantic) {
    if (semantic.ends_with('*'))
      return candidate.starts_with(semantic.substr(0, semantic.size() - 1));
    if (semantic.ends_with('.')) return candidate.starts_with(semantic);
    return candidate == semantic ||
           (candidate.starts_with(semantic) && candidate.size() > semantic.size() &&
            candidate[semantic.size()] == '.');
  };
  for (const auto semantic : t.semantic)
    if (semantic_match(key, semantic) || semantic_match(nested, semantic))
      return std::unexpected(kUnconsumedSemantics);
  // The architecture's own namespace (a GGUF's "<general.architecture>.")
  // and llmpalooza's are math-bearing wherever a table maps them.
  const std::string_view own = m.architecture;
  if ((key.size() > own.size() && key.starts_with(own) && key[own.size()] == '.') ||
      key.starts_with("llmp."))
    return std::unexpected(kUnconsumedSemantics);
  // A transformers config's key no rule classifies: known provenance (its
  // entry after the mapping's own and the unread slot), else refused.
  if (HfConfigSource(container)) {
    const auto provenance = spec::ProvenanceIndex(spec::HfProvenanceKeys(), key);
    if (!provenance) return std::unexpected(kUnclassifiedConfig);
    return Key{.auxiliary = static_cast<std::uint32_t>(t.auxiliary.size() + 1 + *provenance)};
  }
  return Key{.auxiliary = static_cast<std::uint32_t>(t.auxiliary.size())};
}
bool SelectedValue(const MetaValue& value, std::uint8_t types) {
  if (std::holds_alternative<std::int64_t>(value)) return (types & nd::kInteger) != 0;
  if (const auto* real = std::get_if<double>(&value))
    return (types & nd::kReal) != 0 && std::isfinite(*real);
  if (std::holds_alternative<bool>(value)) return (types & nd::kFlag) != 0;
  if (const auto* text = std::get_if<std::string>(&value))
    return (types & nd::kText) != 0 && spec::IsSourceKey(*text);
  if (const auto* list = std::get_if<std::vector<std::int64_t>>(&value))
    return (types & nd::kIntegers) != 0 && !list->empty() && list->size() <= nd::kLayerLimit;
  if (const auto* list = std::get_if<std::vector<std::string>>(&value))
    return (types & nd::kText) != 0 && !list->empty() && list->size() <= nd::kLayerLimit;
  if (const auto* list = std::get_if<std::vector<double>>(&value))
    return (types & nd::kReals) != 0 && !list->empty() && list->size() <= nd::kLayerLimit &&
           std::ranges::all_of(*list, [](double x) { return std::isfinite(x); });
  return false;
}
// Reader accounting, with validation before scanning any array/string. No
// result allocation and no repeated vocabulary scans for parameter rules.
std::optional<std::uint64_t> MetaBytes(const MetaValue& value) {
  Arithmetic a;
  std::uint64_t bytes = 0;
  bool valid = true;
  const auto text = [&](const std::string& s) {
    if (s.size() > kMaxGgufString) {
      valid = false;
      return;
    }
    if (json::FirstInvalidUtf8(s)) valid = false;
    bytes = a.Add(bytes, a.Add(32, s.size()));
  };
  std::visit(
      [&](const auto& v) {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, std::string>) {
          text(v);
        } else if constexpr (std::is_same_v<T, std::vector<std::string>>) {
          if (v.size() > kMaxGgufArray) {
            valid = false;
            return;
          }
          for (const auto& s : v) {
            text(s);
            if (!valid || !a.ok || bytes > kMaxGgufMetadataBytes) {
              valid = false;
              return;
            }
          }
        } else if constexpr (std::is_same_v<T, std::vector<double>> ||
                             std::is_same_v<T, std::vector<std::int64_t>>) {
          if (v.size() > kMaxGgufArray) {
            valid = false;
            return;
          }
          bytes = a.Mul(v.size(), 8);
          if constexpr (std::is_same_v<T, std::vector<double>>)
            for (double d : v)
              if (!std::isfinite(d)) valid = false;
        } else if constexpr (std::is_same_v<T, double>) {
          valid = std::isfinite(v);
          bytes = 8;
        } else {
          bytes = 8;
        }
      },
      value);
  return valid && a.ok && bytes <= kMaxGgufMetadataBytes ? std::optional(bytes) : std::nullopt;
}

// The import transform the component catalog declares for the role a
// mapping's tensor rule binds (its slot's component's), or null.
const components::ImportTransform* RoleTransform(const spec::Mapping& mapping,
                                                 const spec::TensorRule& rule) {
  if (rule.role.empty()) return nullptr;
  const auto slot = std::ranges::find(mapping.slots, rule.slot, &spec::SlotRule::slot);
  return slot == mapping.slots.end()
             ? nullptr
             : components::ImportTransformOf(slot->kind, slot->version, rule.role);
}

// Applies a role's declared unit-axis squeeze to a tensor format (same bytes).
bool ApplyRoleSqueeze(format::TensorFormat& fmt, const components::ImportTransform& transform,
                      std::size_t part_count) {
  if (transform.flatten_1d && fmt.shape.rank == 2 && fmt.layout == format::Layout::kDense &&
      part_count == 1) {
    std::uint64_t flat = 0;
    if (!__builtin_mul_overflow(fmt.shape.ne[0], fmt.shape.ne[1], &flat) && flat > 0) {
      fmt.shape.ne[0] = flat;
      fmt.shape.ne[1] = 1;
      fmt.shape.rank = 1;
      return true;
    }
  }
  if (transform.squeeze_unit_axes && fmt.shape.rank > 2 && fmt.layout == format::Layout::kDense &&
      part_count == 1) {
    std::array<std::uint64_t, format::kMaxDims> kept = {fmt.shape.ne[0], 1, 1, 1};
    std::uint8_t out_rank = 1;
    for (std::uint8_t d = 1; d < fmt.shape.rank; ++d) {
      if (fmt.shape.ne[d] != 1) {
        kept[out_rank++] = fmt.shape.ne[d];
      }
    }
    if (out_rank < fmt.shape.rank) {
      fmt.shape.ne = kept;
      fmt.shape.rank = out_rank;
      return true;
    }
  }
  if (transform.squeeze_rank == 0 || fmt.shape.rank != transform.squeeze_rank) return false;
  auto& shape = fmt.shape;
  std::optional<std::size_t> axis;
  for (std::size_t d = 0; d < shape.rank && !axis; ++d)
    if (((transform.squeeze_axes >> d) & 1U) != 0 && shape.ne[d] == 1) axis = d;
  if (!axis || (*axis == 0 && (fmt.layout != format::Layout::kDense || part_count != 1)))
    return false;
  for (std::size_t d = *axis; d + 1 < format::kMaxDims; ++d) shape.ne[d] = shape.ne[d + 1];
  shape.ne[format::kMaxDims - 1] = 1;
  --shape.rank;
  return true;
}

// A layer_zero alias's layer digits: they point into no source name, so the
// part-suffix paths below must not rebase them onto the name they matched.
constexpr std::string_view kLayerZeroDigits = "0";
// NOLINTBEGIN(readability-redundant-member-init)
struct ResolvedName {
  std::string_view pattern{}, digits{};
  format::PartRole part = format::PartRole::kData;
  bool experts = false;
  std::optional<std::uint32_t> index{};
  bool is_expert = false, is_shard = false;
  // The source index of the stage's first layer (NormalizationCost::
  // layer_base): `digits` name source layer base + i, the canonical layer i.
  std::uint32_t base = 0;
};
// NOLINTEND(readability-redundant-member-init)
// A source layer's digits at or past `base` (none before it: a trunk layer
// of a drafter stored after its trunk); every layer when `base` is 0.
bool AtOrPastBase(std::string_view digits, std::uint32_t base) {
  if (base == 0 || digits.empty()) return true;
  std::uint32_t value = 0;
  const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), value);
  return parsed.ec == std::errc{} && parsed.ptr == digits.data() + digits.size() && value >= base;
}
// `layers` counts the stage's layers; a nonzero `layer_base` (spec::Mapping::
// source_layers_key) names them from layer_base in the source.
std::optional<ResolvedName> TensorName(const spec::Mapping& t, std::string_view container,
                                       std::string_view name, std::uint32_t layers,
                                       format::PartRole source_part = format::PartRole::kData,
                                       bool prefixed = true, std::uint32_t layer_base = 0) {
  const auto& m = t;
  const std::uint32_t bound = layers + layer_base;
  if (prefixed) {
    if (!m.tensor_prefix.empty()) {
      if (!name.starts_with(m.tensor_prefix)) return std::nullopt;
      name.remove_prefix(m.tensor_prefix.size());
    }
    name = spec::StripSourceTensorPrefix(m, name);
  }
  std::optional<ResolvedName> found;
  for (const auto& rule : m.tensors) {
    if (rule.target) continue;
    if (const auto match = nd::Match(rule.pattern, name, bound);
        match && AtOrPastBase(match->digits, layer_base)) {
      if (found && found->pattern != rule.pattern) return std::nullopt;
      found = ResolvedName{rule.pattern,
                           match->digits,
                           (rule.any_part || container == "safetensors" || container == "mlx" ||
                            container == "exl3" || container == "fitq" || container == "tfq6")
                               ? source_part
                               : rule.part,
                           rule.experts,
                           match->index,
                           match->is_expert,
                           match->is_shard,
                           match->digits.empty() ? 0U : layer_base};
    }
  }
  for (const auto& alias : t.tensor_aliases)
    if (const auto match = nd::Match(alias.source, name, bound);
        match && (alias.layer_zero || AtOrPastBase(match->digits, layer_base))) {
      // A stage-level tensor stored under the stage's one layer.
      if (alias.stage_layer && (layers != 1 || match->digits.empty())) continue;
      if (found) return std::nullopt;
      std::string_view resolved_digits = match->digits;
      if (alias.layer_zero)
        resolved_digits = kLayerZeroDigits;
      else if (alias.stage_layer)
        resolved_digits = {};
      for (const auto& rule : m.tensors)
        if (!rule.target && rule.pattern == alias.canonical)
          found = ResolvedName{
              alias.canonical,
              resolved_digits,
              (rule.any_part || container == "safetensors" || container == "mlx" ||
               container == "exl3" || container == "fitq" || container == "tfq6")
                  ? source_part
                  : rule.part,
              rule.experts,
              match->index,
              match->is_expert,
              match->is_shard,
              alias.layer_zero || alias.stage_layer || match->digits.empty() ? 0U : layer_base};
    }
  if (!found) {
    if (container == "exl3") {
      for (std::string_view suffix : {".trellis", ".suh", ".svh", ".mcg", ".mul1", ".signs"}) {
        if (!name.ends_with(suffix)) continue;
        const std::string base =
            std::string(name.substr(0, name.size() - suffix.size())) + ".weight";
        if (auto weight = TensorName(t, container, base, layers, source_part, false, layer_base)) {
          if (!weight->digits.empty() && weight->digits.data() != kLayerZeroDigits.data())
            weight->digits =
                name.substr(static_cast<std::size_t>(weight->digits.data() - base.data()),
                            weight->digits.size());
          weight->part = source_part;
          return weight;
        }
      }
    }
    if (container == "tfq6") {
      for (std::string_view suffix : {".tfq6", ".tfq6_scales", ".su", ".sv"}) {
        if (!name.ends_with(suffix)) continue;
        const std::string base = std::string(name.substr(0, name.size() - suffix.size()));
        if (auto weight = TensorName(t, container, base, layers, source_part, false, layer_base)) {
          if (!weight->digits.empty() && weight->digits.data() != kLayerZeroDigits.data())
            weight->digits =
                name.substr(static_cast<std::size_t>(weight->digits.data() - base.data()),
                            weight->digits.size());
          weight->part = source_part;
          return weight;
        }
        const std::string with_weight = base + ".weight";
        if (auto weight =
                TensorName(t, container, with_weight, layers, source_part, false, layer_base)) {
          if (!weight->digits.empty() && weight->digits.data() != kLayerZeroDigits.data())
            weight->digits =
                name.substr(static_cast<std::size_t>(weight->digits.data() - with_weight.data()),
                            weight->digits.size());
          weight->part = source_part;
          return weight;
        }
      }
    }
    if (container == "fitq") {
      for (std::string_view suffix : {".streams", ".s_row", ".in_signs", ".out_signs", ".scale"}) {
        if (!name.ends_with(suffix)) continue;
        const std::string base = std::string(name.substr(0, name.size() - suffix.size()));
        if (auto weight = TensorName(t, container, base, layers, source_part, false, layer_base)) {
          if (!weight->digits.empty() && weight->digits.data() != kLayerZeroDigits.data())
            weight->digits =
                name.substr(static_cast<std::size_t>(weight->digits.data() - base.data()),
                            weight->digits.size());
          weight->part = source_part;
          return weight;
        }
        const std::string with_weight = base + ".weight";
        if (auto weight =
                TensorName(t, container, with_weight, layers, source_part, false, layer_base)) {
          if (!weight->digits.empty() && weight->digits.data() != kLayerZeroDigits.data())
            weight->digits =
                name.substr(static_cast<std::size_t>(weight->digits.data() - with_weight.data()),
                            weight->digits.size());
          weight->part = source_part;
          return weight;
        }
      }
    }
    if (source_part != format::PartRole::kData && source_part != format::PartRole::kCodes) {
      std::string_view stripped_name = name;
      if (stripped_name.ends_with(".nvfp4_csf_fixed") ||
          stripped_name.ends_with(".mxfp4_csf_fixed")) {
        stripped_name.remove_suffix(16);
      }
      for (std::string_view suffix :
           {".weight_scale_2", ".weight_scale_inv", ".weight_scale", ".qscale_weight",
            ".weight_offset", ".weight_min", ".weight_bias", ".weight_zero", ".weight_input_order",
            ".scales", ".scale", ".biases", ".zeros"}) {
        if (!stripped_name.ends_with(suffix)) continue;
        const std::string base =
            std::string(stripped_name.substr(0, stripped_name.size() - suffix.size())) + ".weight";
        if (auto weight = TensorName(t, container, base, layers, format::PartRole::kCodes, false,
                                     layer_base)) {
          if (!weight->digits.empty() && weight->digits.data() != kLayerZeroDigits.data())
            weight->digits =
                name.substr(static_cast<std::size_t>(weight->digits.data() - base.data()),
                            weight->digits.size());
          weight->part = source_part;
          return weight;
        }
      }
    }
  }
  return found;
}
// A tensor a pattern of trailing_ignored_tensors names at one of the
// stage's last `tail` layers, its name's layer digits the stage's own
// 0-based layer (Bound refuses a tail with layer_base or trailing layers).
bool TailIgnored(const spec::Mapping& table, std::string_view name, std::uint32_t layers,
                 std::uint32_t tail) {
  if (tail == 0 || tail > layers) return false;
  const auto stripped = spec::StripSourceTensorPrefix(table, name);
  for (const auto pattern : table.trailing_ignored_tensors) {
    for (const std::string_view candidate : {name, stripped}) {
      const auto match = nd::Match(pattern, candidate, layers);
      if (!match || match->digits.empty()) continue;
      std::uint32_t layer = 0;
      // NOLINTBEGIN(bugprone-suspicious-stringview-data-usage)
      const auto* end = match->digits.data() + match->digits.size();
      if (std::from_chars(match->digits.data(), end, layer).ptr != end) continue;
      // NOLINTEND(bugprone-suspicious-stringview-data-usage)
      if (layer >= layers - tail && layer < layers) return true;
    }
  }
  return false;
}
// The one matcher (source_mapping.h IgnoredTensor), on the name and on its
// source-prefix-stripped spelling.
bool MatchesIgnoredName(const spec::Mapping& table, std::string_view name,
                        std::span<const std::string_view> prefixes, std::uint32_t layers) {
  const auto stripped = spec::StripSourceTensorPrefix(table, name);
  return import::IgnoredTensor(table.ignored_tensors, prefixes, name, layers) ||
         (stripped != name && import::IgnoredTensor(table.ignored_tensors, {}, stripped, layers));
}

bool IgnoredTensor(const spec::Mapping& table, std::string_view name, std::uint32_t layers,
                   std::uint32_t trailing = 0, std::uint32_t layer_base = 0) {
  // NextN layers are disjoint from their trunk. Accept only canonical
  // decimal layer numbers within the declared source range.
  if (trailing || layer_base) {
    auto local = spec::StripSourceTensorPrefix(table, name);
    const std::string_view prefix = table.containers.front() == "gguf" ? "blk." : "model.layers.";
    if (local.starts_with(prefix)) {
      local.remove_prefix(prefix.size());
      const auto dot = local.find('.');
      if (dot != std::string_view::npos && dot != 0 && dot + 1 < local.size() &&
          (dot == 1 || local.front() != '0')) {
        std::uint32_t n = 0;
        const auto digits = local.substr(0, dot);
        const auto result = std::from_chars(digits.data(), digits.data() + digits.size(), n);
        if (result.ec == std::errc{} && result.ptr == digits.data() + digits.size() &&
            (n < layer_base || (n >= layers && n - layers < trailing)))
          return true;
      }
    }
  }
  return MatchesIgnoredName(table, name, table.ignored_tensor_prefixes, layers);
}
std::string Expand(ResolvedName n) {
  const auto at = n.pattern.find(spec::kLayerField);
  if (at == std::string_view::npos) return std::string(n.pattern);
  // A layer past its stage's base, renumbered from 0. TensorName admitted
  // only digits at or past the base (AtOrPastBase), and the suffix paths
  // rebase digits onto the same source name, so the parse holds; checked
  // all the same.
  std::string rebased;
  if (n.base != 0 && !n.digits.empty()) {
    std::uint32_t value = 0;
    const auto parsed = std::from_chars(n.digits.data(), n.digits.data() + n.digits.size(), value);
    base::Check(parsed.ec == std::errc{} && parsed.ptr == n.digits.data() + n.digits.size() &&
                    value >= n.base,
                "a rebased layer's digits are a source layer at or past its stage's base");
    rebased = std::to_string(value - n.base);
    n.digits = rebased;
  }
  std::string out;
  out.reserve(n.pattern.size() - spec::kLayerField.size() + n.digits.size());
  out.append(n.pattern.substr(0, at));
  out.append(n.digits);
  out.append(n.pattern.substr(at + spec::kLayerField.size()));
  return out;
}

// Container part suffixes describe encoding geometry, independently of the
// architecture's tensor dialect. The weight's mapping authorizes its parts.
std::string_view PartSuffix(format::PartRole part, format::Encoding encoding) {
  using enum format::PartRole;
  if (encoding == format::Encoding::kExl3Trellis) {
    switch (part) {
      case kCodes:
        return ".trellis";
      case kInputSigns:
        return ".suh";
      case kOutputSigns:
        return ".svh";
      case kCodebookMarker:
        return ".mcg";
      default:
        break;
    }
  }
  if (encoding == format::Encoding::kFitqTrellis) {
    switch (part) {
      case kCodes:
        return ".streams";
      case kBlockScales:
        return ".s_row";
      case kInputSigns:
        return ".in_signs";
      case kOutputSigns:
        return ".out_signs";
      default:
        break;
    }
  }
  if (encoding == format::Encoding::kTfq6) {
    switch (part) {
      case kCodes:
        return ".tfq6";
      case kBlockScales:
        return ".tfq6_scales";
      case kInputSigns:
        return ".su";
      case kOutputSigns:
        return ".sv";
      default:
        break;
    }
  }
  switch (part) {
    case kBlockScales:
      return encoding == format::Encoding::kFp8Scaled ? ".weight_scale_inv" : ".weight_scale";
    case kTensorScale:
      return ".weight_scale_2";
    case kBiases:
      return ".weight_bias";
    case kZeros:
      return ".weight_zero";
    case kInputOrder:
      return ".weight_input_order";
    default:
      return ".weight";
  }
}
std::string PartName(std::string_view name, format::PartRole part, format::Encoding encoding) {
  if (part == format::PartRole::kData) return std::string(name);
  if (part == format::PartRole::kCodes) return std::string(name);
  if (name.ends_with(".weight"))
    return std::string(name.substr(0, name.size() - 7)) + std::string(PartSuffix(part, encoding));
  return std::string(name) + std::string(PartSuffix(part, encoding));
}
std::string WeightName(std::string_view name, format::PartRole part) {
  if (part == format::PartRole::kData) return std::string(name);
  if (part == format::PartRole::kCodes && !name.ends_with(".trellis") &&
      !name.ends_with(".streams"))
    return std::string(name);
  std::string_view stripped = name;
  if (stripped.ends_with(".nvfp4_csf_fixed") || stripped.ends_with(".mxfp4_csf_fixed")) {
    stripped.remove_suffix(16);
  }
  for (std::string_view suffix : {".weight_scale_2",
                                  ".weight_scale_inv",
                                  ".weight_scale",
                                  ".qscale_weight",
                                  ".weight_bias",
                                  ".weight_offset",
                                  ".weight_min",
                                  ".weight_zero",
                                  ".weight_input_order",
                                  ".scales",
                                  ".scale",
                                  ".biases",
                                  ".zeros",
                                  ".trellis",
                                  ".suh",
                                  ".svh",
                                  ".mcg",
                                  ".mul1",
                                  ".signs",
                                  ".streams",
                                  ".s_row",
                                  ".in_signs",
                                  ".out_signs",
                                  ".tfq6",
                                  ".tfq6_scales",
                                  ".su",
                                  ".sv"})
    if (stripped.ends_with(suffix)) {
      const auto stem = stripped.substr(0, stripped.size() - suffix.size());
      return stem.ends_with(".weight") ? std::string(stem) : std::string(stem) + ".weight";
    }
  return std::string(name);
}
bool IndexedSource(const Checkpoint& source, const spec::Mapping& table) {
  if (source.container == "safetensors" || source.container == "mlx" ||
      source.container == "fitq" || source.container == "tfq6" || source.container == "pytorch_zip")
    return true;
  if (source.container == "exl3") {
    return std::ranges::any_of(table.tensors, &spec::TensorRule::any_part);
  }
  if (source.container == "gguf") {
    return std::ranges::any_of(source.tensors,
                               [](const Tensor& t) { return t.part != format::PartRole::kData; });
  }
  return false;
}
bool SourceDescriptor(const Tensor& tensor, bool gguf_dims = false) {
  const auto bytes = SourcePartBytes(tensor);
  if (!bytes) return false;
  if (gguf_dims && tensor.part == format::PartRole::kData &&
      format::Info(tensor.format.encoding).quantized) {
    const auto& info = format::Info(tensor.format.encoding);
    return (info.ggml || tensor.format.encoding == format::Encoding::kPq2_0) &&
           tensor.dtype == info.name && tensor.dims.size() == tensor.format.shape.rank &&
           std::ranges::equal(tensor.dims,
                              std::span(tensor.format.shape.ne).first(tensor.dims.size())) &&
           tensor.extent.bytes == *bytes;
  }
  auto physical = format::EncodingOfDtype(tensor.dtype);
  if (!physical && gguf_dims) {
    if (const auto it = std::ranges::find_if(format::Encodings(),
                                             [&](const auto& e) { return e.name == tensor.dtype; });
        it != format::Encodings().end()) {
      physical = it->id;
    }
  }
  if (!physical || format::Info(*physical).quantized) return false;
  const auto element = format::BlockBytes(*physical);
  if (!element) return false;
  std::uint64_t elements = 1;
  for (const auto dim : tensor.dims)
    if (dim == 0 || __builtin_mul_overflow(elements, dim, &elements)) return false;
  std::uint64_t physical_bytes = 0;
  if (__builtin_mul_overflow(elements, static_cast<std::uint64_t>(*element), &physical_bytes))
    return false;
  if (tensor.csf || tensor.affine_pack) {
    const auto parts = format::PartsOf(tensor.format);
    const auto part = parts ? parts->Find(tensor.part) : std::nullopt;
    if (!part || physical_bytes != part->bytes || tensor.extent.bytes != *bytes) return false;
  } else {
    if (physical_bytes != *bytes) return false;
  }
  if (tensor.mistral_bf16_mxfp8) {
    if (tensor.format.encoding != format::Encoding::kMxfp8 ||
        tensor.format.layout != format::Layout::kSplit || tensor.format.shape.rank != 2 ||
        tensor.dims.size() != 2 || tensor.format.shape.ne[0] % 32U != 0) {
      return false;
    }
    if (tensor.part == format::PartRole::kCodes) {
      return *physical == format::Encoding::kBF16 && tensor.dims[0] == tensor.format.shape.ne[1] &&
             tensor.dims[1] == tensor.format.shape.ne[0];
    }
    if (tensor.part == format::PartRole::kBlockScales) {
      return *physical == format::Encoding::kF32 && tensor.dims[0] == tensor.format.shape.ne[1] &&
             tensor.dims[1] == tensor.format.shape.ne[0] / 32U;
    }
    return false;
  }
  if (tensor.scalar_storage && *physical != *tensor.scalar_storage) return false;
  if (tensor.part == format::PartRole::kTensorScale) {
    std::uint64_t expected_elements = 1;
    if (tensor.affine_pack)
      expected_elements = tensor.affine_pack->planes;
    else if (tensor.scalar_fold == ScalarFold::kDivide && tensor.format.shape.rank == 3)
      expected_elements = tensor.format.shape.ne[2];
    return (*physical == format::Encoding::kF32 || tensor.scalar_storage) &&
           elements == expected_elements && tensor.dims.size() <= 1;
  }
  // An act-order input order (format::Layout::kPermutedSplit): its K U32 as
  // bytes, one vector a matrix (the size check above holds the part's bytes).
  if (tensor.part == format::PartRole::kInputOrder)
    return *physical == format::Encoding::kU8 &&
           tensor.format.layout == format::Layout::kPermutedSplit && tensor.dims.size() == 1;
  auto expected = tensor.format.shape;
  if (tensor.part == format::PartRole::kData) {
    if (tensor.format.layout == format::Layout::kGgmlBlocks) {
      const auto& info = format::Info(tensor.format.encoding);
      return *physical == format::Encoding::kU8 && info.ggml && info.quantized &&
             info.block_elements != 0 && tensor.format.shape.rank == 2 && tensor.dims.size() == 3 &&
             tensor.dims[0] == tensor.format.shape.ne[1] &&
             tensor.format.shape.ne[0] % info.block_elements == 0 &&
             tensor.dims[1] == tensor.format.shape.ne[0] / info.block_elements &&
             tensor.dims[2] == info.block_bytes;
    }
    if (*physical != tensor.format.encoding || tensor.format.layout != format::Layout::kDense)
      return false;
  } else if (tensor.part == format::PartRole::kCodes) {
    const auto bits = std::uint64_t{tensor.format.encoding == format::Encoding::kAffine
                                        ? tensor.format.params.bits
                                        : format::Info(tensor.format.encoding).element_bits};
    const auto elem_bits = std::uint64_t{*element} * 8U;
    if (bits == 0 || expected.ne[0] > std::numeric_limits<std::uint64_t>::max() / bits ||
        (expected.ne[0] * bits) % elem_bits != 0)
      return false;
    expected.ne[0] = expected.ne[0] * bits / elem_bits;
  } else if (tensor.part == format::PartRole::kZeros &&
             tensor.format.encoding == format::Encoding::kAffine) {
    if (*physical != format::Encoding::kU8) return false;
    const auto group = tensor.format.params.group;
    if (group == 0 || expected.ne[0] % group != 0) return false;
    expected.ne[0] = (((expected.ne[0] / group) * tensor.format.params.bits) + 7U) / 8U;
  } else if (tensor.part == format::PartRole::kBlockScales ||
             tensor.part == format::PartRole::kBiases) {
    if (tensor.format.encoding == format::Encoding::kFp8Scaled &&
        tensor.part == format::PartRole::kBlockScales) {
      if (*physical != format::Encoding::kF32 && !tensor.scalar_storage) return false;
      const auto grid = format::Fp8ScaleShapeOf(tensor.format);
      if (!grid) return false;
      expected = *grid;
    } else {
      const auto group = tensor.format.encoding == format::Encoding::kAffine
                             ? tensor.format.params.group
                             : format::Info(tensor.format.encoding).block_elements;
      if (group == 0 || expected.ne[0] % group != 0) return false;
      expected.ne[0] /= group;
      if (tensor.format.encoding == format::Encoding::kAffine) {
        const auto scale = tensor.format.params.scale;
        auto encoding = format::Encoding::kF32;
        if (scale == format::AffineScale::kBF16)
          encoding = format::Encoding::kBF16;
        else if (scale == format::AffineScale::kF16)
          encoding = format::Encoding::kF16;
        if (*physical != encoding) return false;
      }
    }
  } else {
    return false;
  }
  if (tensor.dims.size() > 8 ||
      std::min<std::size_t>(tensor.dims.size(), format::kMaxDims) != expected.rank)
    return false;
  std::array<std::uint64_t, format::kMaxDims> folded_ne{1, 1, 1, 1};
  for (std::size_t d = 0; d < tensor.dims.size(); ++d) {
    std::uint64_t& ne = folded_ne.at(std::min(d, format::kMaxDims - 1));
    const std::uint64_t dim = gguf_dims ? tensor.dims[d] : tensor.dims[tensor.dims.size() - 1 - d];
    if (d < format::kMaxDims) {
      ne = dim;
    } else if (__builtin_mul_overflow(ne, dim, &ne)) {
      return false;
    }
  }
  for (std::size_t d = 0; d < expected.rank; ++d)
    if (folded_ne[d] != expected.ne[d]) return false;
  return true;
}

const spec::SemanticTensorRule* SemanticTensor(const spec::Mapping& m, std::string_view name) {
  const auto stripped = spec::StripSourceTensorPrefix(m, name);
  const auto found = std::ranges::find_if(m.semantic_tensors, [&](const auto& rule) {
    return nd::Match(rule.tensor, name, nd::kLayerLimit).has_value() ||
           (stripped != name && nd::Match(rule.tensor, stripped, nd::kLayerLimit).has_value());
  });
  return found == m.semantic_tensors.end() ? nullptr : &*found;
}
// The relayout its mapping rules declare for an assembled output's stored
// convention (spec::SourceRelayout), applied: one small dense rank-2 BF16,
// F16 or F32 source becomes its exact F32 widening transposed (fold
// kIdentity, TensorAssembly::transpose). Every rule naming the tensor
// declares the same relayout; anything the relayout cannot describe is
// refused, never copied as stored.
std::expected<void, Error> SourceRelayoutOf(const spec::Mapping& table, TensorAssembly& out,
                                            std::span<const Tensor> sources, std::uint32_t layers) {
  std::optional<spec::SourceRelayout> declared;
  bool special = false;
  for (const auto& r : table.tensors) {
    if (r.target || !nd::Match(r.pattern, out.name, layers)) continue;
    if (declared && *declared != r.relayout)
      return Bad("mapping rules disagree on a tensor's source relayout", Rule::kConfig);
    declared = r.relayout;
    special = special || r.experts || r.unbound;
  }
  if (!declared || *declared == spec::SourceRelayout::kNone) return {};
  if (special) return Bad("a source relayout on an expert or unbound rule", Rule::kConfig);
  constexpr std::uint64_t kMaxElements = std::uint64_t{1} << 18U;  // 1 MiB as F32
  auto& f = out.format;
  const Tensor* t = out.parts.size() == 1 && out.parts[0].sources.size() == 1 &&
                            out.parts[0].sources[0] < sources.size()
                        ? &sources[out.parts[0].sources[0]]
                        : nullptr;
  if (t == nullptr || out.parts[0].kind != PartAssemblyKind::kCopy ||
      out.parts[0].part != format::PartRole::kData || out.non_expert_3d || out.fold ||
      out.permutation || out.relayout_from || out.kv_split ||
      (f.encoding != format::Encoding::kBF16 && f.encoding != format::Encoding::kF16 &&
       f.encoding != format::Encoding::kF32) ||
      f.layout != format::Layout::kDense || f.stacked != 1 || f.shape.rank != 2 ||
      f.params != format::EncodingParams{} || f.shape.ne[0] == 0 || f.shape.ne[1] == 0 ||
      f.shape.ne[0] > kMaxElements / f.shape.ne[1] || t->scalar_storage || t->scalar_fold ||
      t->csf || t->affine_pack || t->experts)
    return Bad("a source relayout of a tensor that is not one small dense rank-2 table",
               Rule::kUnsupported);
  out.transpose = DenseTranspose{.rows = f.shape.ne[1],
                                 .cols = f.shape.ne[0],
                                 .reversed = *declared == spec::SourceRelayout::kTransposeReversed};
  std::swap(f.shape.ne[0], f.shape.ne[1]);
  f.encoding = format::Encoding::kF32;
  out.fold = ScalarFold::kIdentity;
  return {};
}
// NOLINTBEGIN(readability-redundant-member-init)
struct AssemblyInventory {
  std::vector<TensorAssembly> outputs{};
  std::vector<SourceDisposition> dispositions{};
};
// NOLINTEND(readability-redundant-member-init)
std::expected<AssemblyInventory, Error> Assemble(const Checkpoint& source,
                                                 const spec::Mapping& table, std::uint32_t layers,
                                                 std::uint32_t trailing, std::uint32_t ignored_tail,
                                                 std::uint32_t layer_base,
                                                 const TensorAssembly* selection = nullptr) {
  // NOLINTBEGIN(readability-redundant-member-init)
  struct Group {
    TensorAssembly output{};
    std::map<format::PartRole, std::map<std::uint32_t, std::uint32_t>> members{};
    bool experts = false, shards = false;
  };
  // NOLINTEND(readability-redundant-member-init)
  std::map<std::string, Group, std::less<>> groups;
  AssemblyInventory inventory;
  inventory.dispositions.resize(source.tensors.size());
  for (std::uint32_t ti = 0; ti < source.tensors.size(); ++ti) {
    const auto& tensor = source.tensors[ti];
    if (selection && std::ranges::any_of(selection->parts, [&](const auto& part) {
          return std::ranges::contains(part.sources, ti);
        }))
      continue;
    if (SemanticTensor(table, tensor.name) || tensor.divisor ||
        tensor.name.ends_with(".nvfp4_csf_exceptions") ||
        tensor.name.ends_with(".mxfp4_csf_exceptions") || tensor.name.ends_with(".g_idx") ||
        tensor.name == "g_idx" || tensor.name.ends_with(".weight_g_idx") ||
        tensor.name.ends_with(".weight_shape")) {
      inventory.dispositions[ti] = {SourceDispositionKind::kSemantic, 1};
      continue;
    }
    auto name =
        TensorName(table, source.container, tensor.name, layers, tensor.part, true, layer_base);
    if ((!name && IgnoredTensor(table, tensor.name, layers, trailing, layer_base)) ||
        TailIgnored(table, tensor.name, layers, ignored_tail)) {
      inventory.dispositions[ti] = {SourceDispositionKind::kAuxiliary, 1};
      continue;
    }
    if (!name) return Bad("tensor has no mapping role", ItemKind::kTensor, ti);
    const auto canonical = WeightName(Expand(*name), tensor.part);
    auto [it, inserted] = groups.try_emplace(canonical);
    auto& group = it->second;
    if (inserted) {
      group.output = {.name = canonical, .format = tensor.format};
      group.experts = name->index.has_value() && name->is_expert;
      group.shards = name->index.has_value() && name->is_shard;
    } else {
      const auto is_scalar_fp8 = [](const format::TensorFormat& f) {
        return f.encoding == format::Encoding::kFp8Scaled && f.layout == format::Layout::kSplit &&
               f.shape.rank == 2 && f.stacked == 1 && f.params.block_rows == f.shape.ne[1] &&
               f.params.block_cols == f.shape.ne[0];
      };
      const auto is_shared_part = [&](format::PartRole role, const format::TensorFormat& f) {
        return role == format::PartRole::kTensorScale ||
               (role == format::PartRole::kBlockScales && is_scalar_fp8(f));
      };
      auto basis = group.output.format;
      // Shards may have unequal row counts (the last one may be shorter).
      if (group.shards || name->is_shard) {
        basis.shape.ne[1] = tensor.format.shape.ne[1];
        if (is_scalar_fp8(group.output.format) && is_scalar_fp8(tensor.format))
          basis.params.block_rows = tensor.format.params.block_rows;
      }
      const auto compatible_heterogeneous_expert = [](const format::TensorFormat& a,
                                                      const format::TensorFormat& b) {
        if (a.shape != b.shape || a.stacked != b.stacked || a.encoding != b.encoding ||
            a.layout != b.layout)
          return false;
        if (a.encoding == format::Encoding::kFitqTrellis &&
            a.layout == format::Layout::kFitqTiles) {
          return a.params.fitq_scale == b.params.fitq_scale && a.params.rot_in == b.params.rot_in &&
                 a.params.rot_out == b.params.rot_out &&
                 a.params.fitq_input_major == b.params.fitq_input_major &&
                 a.params.fitq_a16_only == b.params.fitq_a16_only &&
                 a.params.fitq_a8_block_size == b.params.fitq_a8_block_size;
        }
        if (a.encoding == format::Encoding::kExl3Trellis &&
            a.layout == format::Layout::kExl3Tiles) {
          return a.params.ring_signs == b.params.ring_signs;
        }
        if (a.encoding == format::Encoding::kTfq6 && a.layout == format::Layout::kTfq6Tiles) {
          return a.params.tfq6_a8 == b.params.tfq6_a8;
        }
        return false;
      };
      const bool allow_het = (group.experts && name->is_expert) &&
                             compatible_heterogeneous_expert(basis, tensor.format);
      if (basis != tensor.format && !allow_het)
        return Bad("paired tensor parts disagree on logical format", ItemKind::kTensor, ti);
      if (name->index && !group.experts && !group.shards) {
        if (std::ranges::any_of(group.members, [&](const auto& part) {
              return !is_shared_part(part.first, group.output.format);
            }))
          return Bad("indexed tensor parts mix with an unindexed matrix", ItemKind::kTensor, ti);
        group.experts = name->is_expert;
        group.shards = name->is_shard;
      }
      if ((name->index && (group.experts != name->is_expert || group.shards != name->is_shard)) ||
          (!name->index && (group.experts || group.shards) &&
           !is_shared_part(tensor.part, tensor.format)))
        return Bad("paired tensor parts disagree on index kind", ItemKind::kTensor, ti);
    }
    auto& members = group.members[tensor.part];
    if (!members.emplace(name->index.value_or(0), ti).second)
      return Bad("two source tensors bind one canonical part member", ItemKind::kTensor, ti);
  }
  for (auto& [name, group] : groups) {
    auto& out = group.output;
    const auto source_parts = format::PartsOf(out.format);
    if (!source_parts) return Bad("invalid source logical format");
    std::size_t count = 0;
    if (group.experts || group.shards) {
      const auto codes = group.members.find(source_parts->parts().front().role);
      if (codes == group.members.end()) return Bad("gathered tensor has no data part");
      count = codes->second.size();
      const bool expert_vectors = group.experts && out.format.shape.rank == 1 &&
                                  out.format.layout == format::Layout::kDense;
      if ((out.format.shape.rank != 2 && !expert_vectors) || count == 0)
        return Bad("only matrices may be gathered");
      if (expert_vectors) {
        out.format.shape.rank = 2;
        out.format.shape.ne[1] = count;
      } else if (group.experts) {
        out.format.shape.rank = 3;
        out.format.shape.ne[2] = count;
      } else {
        const bool was_scalar_fp8 = out.format.encoding == format::Encoding::kFp8Scaled &&
                                    out.format.layout == format::Layout::kSplit &&
                                    out.format.shape.rank == 2 && out.format.stacked == 1 &&
                                    out.format.params.block_rows == out.format.shape.ne[1] &&
                                    out.format.params.block_cols == out.format.shape.ne[0];
        out.format.shape.ne[1] = 0;
        for (auto [index, ti] : codes->second) {
          (void)index;
          if (__builtin_add_overflow(out.format.shape.ne[1], source.tensors[ti].format.shape.ne[1],
                                     &out.format.shape.ne[1]))
            return Bad("gathered row count overflow", Rule::kBounds);
        }
        if (was_scalar_fp8) {
          if (out.format.shape.ne[1] > std::numeric_limits<std::uint32_t>::max())
            return Bad("gathered FP8 scalar table row count overflow", Rule::kBounds);
          out.format.params.block_rows = static_cast<std::uint32_t>(out.format.shape.ne[1]);
        }
      }
    }
    const bool scalar_fp8 = out.format.encoding == format::Encoding::kFp8Scaled &&
                            out.format.layout == format::Layout::kSplit &&
                            out.format.shape.rank == 2 && out.format.stacked == 1 &&
                            out.format.params.block_rows == out.format.shape.ne[1] &&
                            out.format.params.block_cols == out.format.shape.ne[0];
    for (const auto& part : source_parts->parts()) {
      auto found = group.members.find(part.role);
      if (found == group.members.end()) return Bad("logical tensor is missing an encoded part");
      const bool shared =
          group.shards && (part.role == format::PartRole::kTensorScale ||
                           (part.role == format::PartRole::kBlockScales && scalar_fp8));
      const std::uint64_t expected_count = shared ? 1U : std::max<std::uint64_t>(count, 1U);
      if (found->second.size() != expected_count)
        return Bad("gathered tensor part coverage differs");
      auto assembly_kind = PartAssemblyKind::kCopy;
      if (shared)
        assembly_kind = PartAssemblyKind::kSharedTensorScale;
      else if (group.shards)
        assembly_kind = PartAssemblyKind::kRows;
      else if (group.experts)
        assembly_kind = PartAssemblyKind::kMatrices;
      PartAssembly assembly{.part = part.role, .kind = assembly_kind};
      std::uint32_t ordinal = 0;
      bool heterogeneous_slices = false;
      std::vector<format::TensorFormat> slice_formats;
      if (group.experts && part.role == source_parts->parts().front().role) {
        slice_formats.reserve(found->second.size());
      }
      for (auto [index, ti] : found->second) {
        if (index != ordinal++) return Bad("gathered tensor indices are not contiguous from zero");
        assembly.sources.push_back(ti);
        if (group.experts && part.role == source_parts->parts().front().role) {
          const auto& sf = source.tensors[ti].format;
          if (!slice_formats.empty() && sf != slice_formats.front()) heterogeneous_slices = true;
          slice_formats.push_back(sf);
        }
      }
      if (heterogeneous_slices) {
        out.slice_formats = std::move(slice_formats);
      }
      out.parts.push_back(std::move(assembly));
    }
    if (group.members.size() != source_parts->size()) return Bad("unexpected logical tensor part");
    // Mistral 5 / NemoChonk packed MXFP4 experts: emit a single
    // Layout::kGgmlBlocks (`GGML_TYPE_MXFP4`) PartRole::kData output routed via
    // PackMxfp4Block. The companion kBlockScales sources are marked kAuxiliary
    // and loaded into `mistral_mxfp4_scales` during planning.
    if (out.format.encoding == format::Encoding::kMxfp4 &&
        out.format.layout == format::Layout::kSplit && out.parts.size() == 2) {
      auto codes_it = std::ranges::find(out.parts, format::PartRole::kCodes, &PartAssembly::part);
      auto scales_it =
          std::ranges::find(out.parts, format::PartRole::kBlockScales, &PartAssembly::part);
      if (codes_it != out.parts.end() && scales_it != out.parts.end() &&
          !codes_it->sources.empty() &&
          source.tensors[codes_it->sources.front()].mistral_mxfp4_packed) {
        const bool all_packed =
            std::ranges::all_of(
                codes_it->sources,
                [&](std::uint32_t si) { return source.tensors[si].mistral_mxfp4_packed; }) &&
            std::ranges::all_of(scales_it->sources, [&](std::uint32_t si) {
              return source.tensors[si].mistral_mxfp4_packed;
            });
        if (all_packed) {
          for (std::uint32_t si : scales_it->sources) {
            inventory.dispositions[si] = {SourceDispositionKind::kAuxiliary, 1};
          }
          PartAssembly data_part = std::move(*codes_it);
          data_part.part = format::PartRole::kData;
          out.parts.clear();
          out.parts.push_back(std::move(data_part));
          out.format.layout = format::Layout::kGgmlBlocks;
        }
      }
    }
    const spec::TensorRule* role = nullptr;
    for (const auto& r : table.tensors)
      if (nd::Match(r.pattern, out.name, layers)) {
        role = &r;
        break;
      }
    if (role && !role->experts && out.format.shape.rank == 3) {
      out.non_expert_3d = true;
    }
    // The role's declared squeeze (components::ImportTransform): a
    // converter's extra unit axis dropped, the same bytes.
    const components::ImportTransform* transform = role ? RoleTransform(table, *role) : nullptr;
    if (transform && ApplyRoleSqueeze(out.format, *transform, out.parts.size())) {
      for (auto& part : out.parts) part.kind = PartAssemblyKind::kDenseReshape;
    }
    if (auto relaid = SourceRelayoutOf(table, out, source.tensors, layers); !relaid)
      return std::unexpected(relaid.error());
    inventory.outputs.push_back(std::move(out));
  }
  // A divisor (Tensor::divisor) only a dividend the import keeps reads: one
  // whose every dividend is ignored (a target's experts beside a drafter's
  // own file) is ignored with them, never kept unread nor consumed as 1.
  std::vector<bool> read(source.tensors.size(), false);
  for (std::uint32_t ti = 0; ti < source.tensors.size(); ++ti) {
    const auto& tensor = source.tensors[ti];
    if (tensor.scalar_fold == ScalarFold::kDivide && tensor.scalar_divisor_tensor &&
        *tensor.scalar_divisor_tensor < read.size() &&
        inventory.dispositions[ti].kind != SourceDispositionKind::kAuxiliary)
      read[*tensor.scalar_divisor_tensor] = true;
  }
  for (std::uint32_t ti = 0; ti < source.tensors.size(); ++ti)
    if (source.tensors[ti].divisor && !read[ti])
      inventory.dispositions[ti] = {SourceDispositionKind::kAuxiliary, 1};
  return inventory;
}
// The head-ordering folds of a stage's components (components::
// HeadOrdering): a component's source convention groups value heads by key
// head and its contract orders them as its fold names. Plan one lossless
// permutation for every encoded part of each role whose declared transform
// realizes `fold`, then record the fold as a whole. Where a component runs
// the source order too (HeadOrdering::source_order_runs) and some part of
// its roles is in an encoding no head permutation moves (an EXL3 trellis, a
// block-scaled matrix), the whole stage keeps the source order: nothing is
// permuted and the fold is not recorded.
std::expected<std::vector<std::uint32_t>, Error> OrderHeads(const spec::Stage& stage,
                                                            std::string_view fold,
                                                            std::vector<TensorAssembly>& outputs) {
  std::vector<std::uint32_t> changed;
  for (const auto& layer : stage.layers)
    for (const auto& ref : layer.components) {
      const auto* def = components::Find(ref.kind, ref.version);
      if (def == nullptr || def->head_ordering.fold != fold ||
          !def->head_ordering.source_order_runs)
        continue;
      for (const auto& w : ref.weights) {
        const auto role = components::RoleIndex(*def, w.role);
        if (!role || def->roles[*role].ordering_fold != fold ||
            def->roles[*role].import_transform.head_axis == components::HeadAxis::kNone)
          continue;
        const auto at = std::ranges::find(outputs, w.tensor, &TensorAssembly::name);
        if (at == outputs.end()) continue;
        auto source_format = at->format;
        if (at->relayout_from) source_format.layout = *at->relayout_from;
        if (!HeadPermutationPlan::Permutable(source_format)) return changed;
      }
    }
  // An output once, though several stage layers bind it (a looped stored
  // layer's visits, D-141).
  std::set<std::uint32_t> selected;
  for (const auto& layer : stage.layers)
    for (const auto& ref : layer.components) {
      const auto* def = components::Find(ref.kind, ref.version);
      if (def == nullptr || def->head_ordering.fold.empty() || def->head_ordering.fold != fold)
        continue;
      const auto integer = [&](std::string_view name) -> std::uint64_t {
        const auto* p = ref.Find(name);
        const auto* n = p ? std::get_if<std::int64_t>(&p->value) : nullptr;
        return n && *n > 0 ? static_cast<std::uint64_t>(*n) : 0;
      };
      const auto& geometry = def->head_ordering;
      const auto keys = integer(geometry.keys);
      const auto values = integer(geometry.values);
      const auto dim = integer(geometry.width);
      if (keys == 0 || values == 0 || dim == 0) return Bad("head ordering geometry is absent");
      for (const auto& w : ref.weights) {
        const auto role = components::RoleIndex(*def, w.role);
        if (!role || def->roles[*role].ordering_fold != fold) continue;
        const auto& transform = def->roles[*role].import_transform;
        if (transform.head_axis == components::HeadAxis::kNone) continue;
        const auto at = std::ranges::find(outputs, w.tensor, &TensorAssembly::name);
        if (at == outputs.end()) continue;  // companion part: same output permutation
        const auto oi = static_cast<std::uint32_t>(at - outputs.begin());
        if (!selected.insert(oi).second) continue;
        const auto axis = transform.head_axis == components::HeadAxis::kRows ? HeadAxis::kRows
                                                                             : HeadAxis::kColumns;
        auto source_format = at->format;
        if (at->relayout_from) source_format.layout = *at->relayout_from;
        auto permutation = HeadPermutationPlan::Make(source_format, axis, keys, values,
                                                     transform.head_width ? dim : 1,
                                                     transform.leading_key_heads * keys * dim);
        if (!permutation) return std::unexpected(permutation.error());
        at->permutation = *permutation;
        changed.push_back(oi);
      }
    }
  return changed;
}

void CanonicalParts(const std::vector<TensorAssembly>& outputs, spec::Source& source,
                    std::vector<NormalizedPartBinding>& bindings) {
  source.tensors.clear();
  bindings.clear();
  for (std::uint32_t oi = 0; oi < outputs.size(); ++oi) {
    const auto& out = outputs[oi];
    const auto parts = format::PartsOf(out.format);
    if (!parts) continue;  // The indexed planner reports invalid output formats.
    for (const auto& part : parts->parts()) {
      bindings.push_back({oi, part.role});
      source.tensors.push_back({.name = PartName(out.name, part.role, out.format.encoding),
                                .format = out.format,
                                .part = part.role,
                                .experts = out.format.shape.rank == 3 && !out.non_expert_3d});
    }
  }
}

// An explicit bottom-up merge: at most N*ceil(log2(N)) comparisons,
// exactly two N-index arrays, with no hidden sort scratch allocation.
template <class Less>
void Sort(std::vector<std::uint32_t>& order, std::vector<std::uint32_t>& scratch, Less less) {
  for (std::size_t width = 1; width < order.size(); width *= 2) {
    for (std::size_t begin = 0; begin < order.size(); begin += 2 * width) {
      const auto middle = std::min(begin + width, order.size());
      const auto end = std::min(begin + (2 * width), order.size());
      auto left = begin;
      auto right = middle;
      for (auto dest = begin; dest < end; ++dest)
        scratch[dest] = right == end || (left < middle && !less(order[right], order[left]))
                            ? order[left++]
                            : order[right++];
    }
    order.swap(scratch);
  }
}

std::expected<NormalizationCost, Error> SpatialRecipeBound(const Checkpoint& source,
                                                           const spec::Mapping& mapping) {
  if (!mapping.stage_recipe || mapping.stage.empty() ||
      mapping.stage != mapping.stage_recipe->name || mapping.role != mapping.stage_recipe->role ||
      (mapping.role != spec::StageRole::kDenoiser && mapping.role != spec::StageRole::kVae &&
       mapping.role != spec::StageRole::kEncoder))
    return Bad("configured spatial mapping has no matching stage recipe", Rule::kUnsupported);
  if (!spec::SupportsSource(mapping, source.architecture, source.container))
    return Bad("configured spatial mapping does not accept this source", Rule::kUnsupported);
  if (!source.role.empty() && source.role != mapping.stage)
    return Bad("configured spatial source role differs from its mapping", Rule::kUnsupported);
  if (!source.components.empty() || source.files.empty() || source.files.size() > kMaxSourceFiles ||
      source.metadata.size() > kMaxMetadata || source.tensors.empty() ||
      source.tensors.size() > kMaxTensors || source.skipped_tensors.size() > kMaxTensors)
    return Bad("configured spatial source exceeds importer bounds", Rule::kBounds);
  {
    std::set<std::string_view> seen_names;
    for (const auto& skipped : source.skipped_tensors) {
      if (!seen_names.insert(skipped.name).second)
        return Bad("duplicate source tensor name", Rule::kContainer);
    }
    for (std::size_t i = 0; i < source.tensors.size(); ++i) {
      if (!seen_names.insert(source.tensors[i].name).second)
        return Bad("duplicate source tensor name", ItemKind::kTensor, i, Rule::kContainer);
    }
  }
  if (auto valid = ValidateImportMapping(mapping, source.container); !valid)
    return std::unexpected(valid.error());

  // The expansion counted over the actual source (stage_recipe.h): what it
  // holds and the comparisons it makes. What planning the component costs
  // over the source's tensors, files and metadata is charged here.
  auto recipe = PreflightStageRecipe(*mapping.stage_recipe, {}, UINT64_MAX, source.metadata,
                                     source.tensors, source.container);
  if (!recipe) return Bad("configured spatial recipe preflight failed", Rule::kConfig);
  Arithmetic arithmetic;
  if (mapping.paired_encoder) {
    const auto paired = PreflightStageRecipe(*mapping.paired_encoder, {}, UINT64_MAX,
                                             source.metadata, source.tensors, source.container);
    if (!paired) return Bad("paired encoder preflight failed", Rule::kConfig);
    recipe->metadata_bytes = arithmetic.Add(recipe->metadata_bytes, paired->metadata_bytes);
    recipe->tensor_bindings = arithmetic.Add(recipe->tensor_bindings, paired->tensor_bindings);
    recipe->expansion_work = arithmetic.Add(recipe->expansion_work, paired->expansion_work);
    recipe->raw_dimension_axes =
        arithmetic.Add(recipe->raw_dimension_axes, paired->raw_dimension_axes);
    recipe->raw_dimension_contracts =
        arithmetic.Add(recipe->raw_dimension_contracts, paired->raw_dimension_contracts);
    recipe->visited_steps = arithmetic.Add(recipe->visited_steps, paired->visited_steps);
    recipe->source_value_lookups =
        arithmetic.Add(recipe->source_value_lookups, paired->source_value_lookups);
    recipe->max_source_key_bytes =
        std::max(recipe->max_source_key_bytes, paired->max_source_key_bytes);
    recipe->max_tensor_name_bytes =
        std::max(recipe->max_tensor_name_bytes, paired->max_tensor_name_bytes);
  }
  std::uint64_t metadata = recipe->metadata_bytes;
  std::uint64_t payload = 0;
  std::uint64_t source_name_bytes = 0;
  std::uint64_t max_source_name_bytes = 0;
  std::uint64_t source_metadata_key_bytes = 0;
  std::uint64_t source_path_bytes = 0;
  for (const auto& tensor : source.tensors) {
    if (__builtin_add_overflow(payload, tensor.extent.bytes, &payload))
      return Bad("configured spatial payload exceeds 64-bit bounds", Rule::kBounds);
    const auto tensor_name_bytes = static_cast<std::uint64_t>(tensor.name.size());
    source_name_bytes = arithmetic.Add(source_name_bytes, tensor_name_bytes);
    max_source_name_bytes = std::max(max_source_name_bytes, tensor_name_bytes);
    const auto source_copy =
        arithmetic.Add(sizeof(Tensor), arithmetic.Mul(tensor.dims.size(), sizeof(std::uint64_t)));
    // Plus PlanComponent's widening pass (image_pipeline.cc kWidenWorkBytes):
    // an assembly with its part, source index, map nodes and a name copy.
    const auto descriptor =
        arithmetic.Add(sizeof(spec::SourceTensor) + sizeof(CopyRoute) + sizeof(ComponentGroup) +
                           128 + sizeof(TensorAssembly) + sizeof(PartAssembly) +
                           (std::uint64_t{3} * 64) + 256 + source_copy,
                       arithmetic.Mul(tensor.name.size() + 1, 12));
    metadata = arithmetic.Add(metadata, descriptor);
  }
  for (const auto& entry : source.metadata) {
    const auto bytes = MetaBytes(entry.value);
    if (!bytes) return Bad("configured spatial metadata has an invalid value", Rule::kConfig);
    metadata = arithmetic.Add(
        metadata, arithmetic.Add(sizeof(MetaEntry) + 64, arithmetic.Add(entry.key.size(), *bytes)));
    const auto key_bytes = static_cast<std::uint64_t>(entry.key.size());
    source_metadata_key_bytes = arithmetic.Add(source_metadata_key_bytes, key_bytes);
  }
  for (const auto& file : source.files) {
    source_path_bytes =
        arithmetic.Add(source_path_bytes, static_cast<std::uint64_t>(file.path.native().size()));
    metadata = arithmetic.Add(
        metadata, arithmetic.Add(sizeof(SourceFile) + 64,
                                 arithmetic.Add(file.name.size(), file.path.native().size())));
  }
  std::uint64_t ignored_pattern_bytes = 0;
  for (const auto pattern : mapping.ignored_tensors)
    ignored_pattern_bytes = arithmetic.Add(ignored_pattern_bytes, pattern.size());
  for (const auto prefix : mapping.ignored_tensor_prefixes)
    ignored_pattern_bytes = arithmetic.Add(ignored_pattern_bytes, prefix.size());
  metadata = arithmetic.Add(
      metadata,
      arithmetic.Add(
          arithmetic.Mul(recipe->tensor_bindings, sizeof(spec::SourceTensor) + sizeof(CopyRoute) +
                                                      sizeof(ComponentGroup) + 128),
          arithmetic.Add(
              arithmetic.Mul(recipe->tensor_bindings, 2 * sizeof(std::uint32_t)),
              arithmetic.Add(arithmetic.Mul(source.files.size(), sizeof(std::uint32_t)),
                             arithmetic.Mul(source.tensors.size(), (2 * sizeof(std::uint64_t)) +
                                                                       sizeof(std::uint32_t))))));
  for (const auto& skipped : source.skipped_tensors)
    metadata =
        arithmetic.Add(metadata, arithmetic.Add(sizeof(SkippedTensor) + 64, skipped.name.size()));
  metadata = arithmetic.Add(metadata, sizeof(Checkpoint) + sizeof(NormalizedPlan) +
                                          sizeof(spec::Source) + sizeof(spec::ModelSpec) +
                                          source.role.size() + source.container.size() +
                                          source.architecture.size() + source.quantization.size());
  if (!arithmetic.ok || metadata == 0 || payload == 0)
    return Bad("configured spatial plan bounds overflow", Rule::kBounds);
  const auto metadata_lookup_bytes =
      arithmetic.Add(source_metadata_key_bytes,
                     arithmetic.Mul(source.metadata.size(), recipe->max_source_key_bytes));
  const auto source_searches = arithmetic.Mul(metadata_lookup_bytes, recipe->source_value_lookups);
  const auto source_depth = static_cast<std::uint64_t>(std::bit_width(source.tensors.size())) + 1;
  const auto binding_depth =
      static_cast<std::uint64_t>(std::bit_width(recipe->tensor_bindings)) + 1;
  const auto tensor_searches =
      arithmetic.Mul(arithmetic.Mul(4 * source_depth, recipe->tensor_bindings),
                     arithmetic.Add(max_source_name_bytes, recipe->max_tensor_name_bytes));
  const auto omission_rules = static_cast<std::uint64_t>(mapping.ignored_tensors.size() +
                                                         mapping.ignored_tensor_prefixes.size());
  const auto omission_searches =
      arithmetic.Add(arithmetic.Mul(source_name_bytes, omission_rules),
                     arithmetic.Mul(ignored_pattern_bytes, source.tensors.size()));
  const auto shared_raw_dimension_checks =
      arithmetic.Mul(recipe->raw_dimension_axes, 2 * sizeof(std::uint64_t));
  const auto raw_contract_expected_scan =
      arithmetic.Mul(arithmetic.Mul(recipe->raw_dimension_contracts, 4 * binding_depth),
                     recipe->max_tensor_name_bytes);
  const auto raw_contract_source_scan =
      arithmetic.Mul(arithmetic.Mul(recipe->raw_dimension_contracts, 4 * source_depth),
                     std::max(recipe->max_tensor_name_bytes, max_source_name_bytes));
  const auto raw_contract_name_comparisons = arithmetic.Mul(
      arithmetic.Mul(std::uint64_t{4}, arithmetic.Add(static_cast<std::uint64_t>(std::bit_width(
                                                          recipe->raw_dimension_contracts)),
                                                      std::uint64_t{1})),
      recipe->raw_dimension_contracts);
  const auto raw_contract_name_set_work =
      arithmetic.Mul(raw_contract_name_comparisons, recipe->max_tensor_name_bytes);
  const auto file_alias_checks = arithmetic.Mul(source.files.size(), source.files.size());
  const auto file_alias_bytes =
      arithmetic.Add(arithmetic.Mul(source_path_bytes, source.files.size()),
                     arithmetic.Mul(file_alias_checks, 2 * sizeof(std::uint64_t)));
  const auto source_name_comparisons = arithmetic.Mul(
      std::uint64_t{4} * (static_cast<std::uint64_t>(
                              std::bit_width(static_cast<std::uint64_t>(source.tensors.size()))) +
                          1),
      source.tensors.size());
  const auto source_name_set_work = arithmetic.Mul(source_name_comparisons, max_source_name_bytes);
  std::uint64_t sort_work = 0;
  for (std::uint64_t remaining = recipe->tensor_bindings; remaining > 1; remaining >>= 1)
    sort_work = arithmetic.Add(sort_work, recipe->tensor_bindings);
  std::uint64_t source_sort_work = 0;
  for (std::uint64_t remaining = source.tensors.size(); remaining > 1; remaining >>= 1)
    source_sort_work = arithmetic.Add(source_sort_work, source.tensors.size());
  const auto numeric_sort_work = arithmetic.Add(
      arithmetic.Mul(sort_work, (2 * sizeof(std::uint64_t)) + sizeof(std::uint32_t)),
      arithmetic.Mul(source_sort_work, (2 * sizeof(std::uint64_t)) + sizeof(std::uint32_t)));
  const auto validation_name_work = arithmetic.Add(source_name_bytes, source_name_set_work);
  // A vector equality first compares ranks, then visits axes only when
  // ranks match. Sum the declared axes; there is no cross-product of ranks.
  const auto raw_dimension_work =
      arithmetic.Mul(recipe->raw_dimension_axes, 2 * sizeof(std::uint64_t));
  // Each raw-axis contract looks up its binding and source in their name
  // indexes, then inserts its name into the contract set. Expansion's own
  // source/shared-tensor index work is counted in expansion_work.
  const auto work = arithmetic.Add(
      arithmetic.Add(arithmetic.Add(source_searches, tensor_searches),
                     arithmetic.Add(omission_searches, recipe->expansion_work)),
      arithmetic.Add(
          arithmetic.Add(file_alias_bytes, validation_name_work),
          arithmetic.Add(
              arithmetic.Add(raw_dimension_work, shared_raw_dimension_checks),
              arithmetic.Add(
                  arithmetic.Add(raw_contract_expected_scan, raw_contract_source_scan),
                  arithmetic.Add(raw_contract_name_set_work,
                                 arithmetic.Add(numeric_sort_work,
                                                arithmetic.Add(recipe->visited_steps,
                                                               recipe->tensor_bindings)))))));
  if (!arithmetic.ok) return Bad("configured spatial work bound overflows", Rule::kBounds);
  return NormalizationCost{
      .metadata_bytes = metadata, .work_units = work, .payload_bytes = payload, .layers = 0};
}

// Every listed object is charged separately by the source-derived ledger.
static_assert(sizeof(spec::SourceTensor) <= 256 && sizeof(spec::SourceValue) <= 256);
static_assert(sizeof(spec::ParamRule) <= 256 && sizeof(spec::TensorRule) <= 256);
static_assert(sizeof(spec::SlotRule) <= 256 && sizeof(spec::DraftRecipe) <= 256);
static_assert(sizeof(spec::ComponentRef) <= 256 && sizeof(components::Instance) <= 256);
static_assert(sizeof(spec::Param) <= 128 && sizeof(spec::WeightBinding) <= 160);
static_assert(sizeof(model::StateTensorContract) <= 256);
static_assert(sizeof(CopyRoute) <= 256 && sizeof(MetadataUse) <= 256);
static_assert(sizeof(std::string) <= 32 && sizeof(std::vector<std::uint32_t>) <= 32);
static_assert(sizeof(void*) == 8);
}  // namespace

namespace normalization_detail {
std::expected<void, Error> CheckCompressorApe(const spec::Mapping& table, const Checkpoint& input,
                                              std::uint32_t ti) {
  const auto& tensor = input.tensors.at(ti);
  // Some no-APE checkpoints retain zero compressor position biases.
  // Never discard learned values under the placeholder exemption.
  if (tensor.name.ends_with(".compressor.ape") &&
      MatchesIgnoredName(table, tensor.name, {}, kLayerLimit)) {
    std::array<std::byte, 4096> buffer{};
    for (std::uint64_t offset = 0; offset < tensor.extent.bytes;) {
      auto bytes = std::span(buffer).first(
          std::min<std::uint64_t>(buffer.size(), tensor.extent.bytes - offset));
      if (auto read = input.Read(tensor.extent, offset, bytes); !read)
        return std::unexpected(read.error());
      if (std::ranges::any_of(bytes, [](auto v) { return v != std::byte{}; }))
        return Bad("nonzero compressor APE in a no-APE mapping", ItemKind::kTensor, ti);
      offset += bytes.size();
    }
  }
  return {};
}

// NOLINTNEXTLINE(readability-function-size)
std::expected<NormalizationCost, Error> Bound(const Checkpoint& s, const spec::Mapping& t,
                                              NormalizeBoundOptions options) {
  if (!t.dialects.empty()) {
    auto selected = spec::ResolveSourceMapping(t, s.architecture, s.container);
    if (!selected) return Bad("missing, ambiguous or invalid source dialect", Rule::kUnsupported);
    return Bound(s, selected->mapping, options);
  }
  if ((!options.component.empty() || options.draft_head_rows) &&
      t.role != spec::StageRole::kDrafter &&
      (t.stage_recipe == nullptr || options.draft_head_rows != 0 || options.component != t.stage))
    return Bad("draft options require a drafter mapping", Rule::kUnsupported);
  if (options.draft_head_rows > kMaxTensors / 2 || s.tensors.size() > kMaxTensors ||
      2 * options.draft_head_rows > kMaxTensors - s.tensors.size())
    return Bad("draft head row count exceeds tensor bounds", Rule::kBounds);
  if (auto table = ValidateImportMapping(t, s.container); !table)
    return std::unexpected(table.error());
  const auto& m = t;
  if (m.stage_recipe != nullptr) return SpatialRecipeBound(s, m);
  if ((s.architecture != m.architecture &&
       !std::ranges::contains(m.source_architectures, s.architecture)) ||
      !s.role.empty() ||
      (!IndexedSource(s, t) &&
       s.quantization != (s.container == "exl3" ? std::string_view("exl3") : std::string_view{})) ||
      !s.components.empty())
    return Bad("source is outside the normalization domain", ItemKind::kNone, kNoItem,
               Rule::kUnsupported);
  if (s.files.empty() || s.files.size() > kMaxSourceFiles || s.metadata.size() > kMaxMetadata ||
      s.skipped_tensors.size() > kMaxTensors ||
      s.tensors.size() > kMaxTensors - s.skipped_tensors.size())
    return Bad("normalization input count exceeds its bound", ItemKind::kNone, kNoItem,
               Rule::kBounds);
  // The output head can declare more alternative roles than a single
  // instance binds. Fund the widest catalog entry in this mapping.
  std::uint64_t role_budget = spec::kMaxParams;
  for (const auto& slot : m.slots) {
    const auto* def = components::Find(slot.kind, slot.version);
    // The compiled catalog's own definitions, not source content: a bound on
    // the work below (a spec gives at most spec::kMaxParams of the declared
    // parameters; attention.dense declares more since INK-3c).
    if (!def || def->params.size() > 2 * spec::kMaxParams || def->roles.size() > spec::kMaxWeights)
      return Bad("component catalog exceeds normalization budget", ItemKind::kNone, kNoItem,
                 Rule::kUnsupported);
    role_budget = std::max<std::uint64_t>(role_budget, def->roles.size());
    if ((def->state != nullptr) != (def->max_state_tensors != 0))
      return Bad("component state contract has no catalog bound");
    for (const auto& p : def->params) {
      // A list parameter's default is a list: only an extended mapping funds
      // one. An optional list with no default (absent unless a rule gives
      // it, as attention.dense's rope_sections) costs nothing here.
      if (p.type == components::ParamType::kReals ||
          (p.type == components::ParamType::kInts && p.required && !t.extended_components))
        return Bad("component list defaults are outside normalization budget");
      if (p.name.size() > spec::kMaxText || p.choices.size() > 64)
        return Bad("component parameter names exceed normalization budget");
      for (const auto choice : p.choices)
        if (choice.size() > spec::kMaxText)
          return Bad("component choices exceed normalization budget");
    }
  }
  // A null source value is absent here too (Classify).
  const auto raw_value_for = [&](std::string_view rule_key) -> const MetaValue* {
    if (const auto* v = s.FindValue(rule_key); v && !IsNull(v)) return v;
    for (const auto& entry : s.metadata)
      if (spec::IsCanonicalKey(m, rule_key, entry.key) && !IsNull(&entry.value))
        return &entry.value;
    return nullptr;
  };
  Arithmetic a;
  std::uint64_t metadata_bytes = 0;
  std::uint64_t layers = 0;
  std::uint64_t width = 0;
  std::uint64_t selected = 0;
  // The source's total layer count (spec::Mapping::source_layers_key), 0 without one.
  std::uint64_t source_layers = 0;
  // The trailing layers of the total that the stage does not hold
  // (spec::Mapping::trailing_layers_key), 0 when the source states none.
  std::uint64_t trailing_layers = 0;
  // The last layers whose trailing_ignored_tensors are not imported.
  std::uint64_t ignored_tail = 0;
  std::array<std::string_view, kRuleLimit> selected_keys{};
  std::array<const MetaValue*, kRuleLimit> selected_values{};
  bool architecture = false;
  std::optional<std::int64_t> split_no;
  std::optional<std::int64_t> split_count;
  std::optional<std::int64_t> split_tensors;
  for (std::size_t i = 0; i < s.metadata.size(); ++i) {
    const auto& e = s.metadata[i];
    if (e.key.empty() || e.key.size() > kMaxKeyBytes || json::FirstInvalidUtf8(e.key) ||
        !NoControlCharacters(e.key) || (i != 0 && s.metadata[i - 1].key >= e.key))
      return Bad("metadata keys are invalid, duplicated or unordered", ItemKind::kKey, i);
    const auto bytes = MetaBytes(e.value);
    if (!bytes || !a.ok)
      return Bad("metadata exceeds the reader accounting bound", ItemKind::kKey, i, Rule::kBounds);
    metadata_bytes = a.Add(metadata_bytes, a.Add(e.key.size() + 64, *bytes));
    if (metadata_bytes > kMaxGgufMetadataBytes)
      return Bad("metadata exceeds the reader accounting bound", ItemKind::kKey, i, Rule::kBounds);
    const auto key =
        Classify(t, s.container, e.key, std::holds_alternative<std::nullptr_t>(e.value), &s);
    if (!key) return Bad(key.error(), ItemKind::kKey, i);
    if (key->kind == MetadataClass::kSelected) {
      if (!SelectedValue(e.value, key->types))
        return Bad("selected metadata has the wrong type", ItemKind::kKey, i);
      if (selected == selected_keys.size())
        return Bad("too many selected metadata keys", ItemKind::kKey, i);
      bool duplicate = false;
      for (std::size_t j = 0; j < selected; ++j)
        if (selected_keys[j] == key->canonical) {
          if (!IndexedSource(s, t) || *selected_values[j] != e.value)
            return Bad("inconsistent metadata aliases", ItemKind::kKey, i);
          duplicate = true;
        }
      if (duplicate) continue;
      selected_keys[selected] = key->canonical;
      selected_values[selected++] = &e.value;
      const auto* integer = std::get_if<std::int64_t>(&e.value);
      if (spec::MatchesCanonicalKey(m, m.layer_count_key, key->canonical) && integer &&
          *integer > 0)
        layers = static_cast<std::uint64_t>(*integer);
      if (!m.source_layers_key.empty() &&
          spec::MatchesCanonicalKey(m, m.source_layers_key, key->canonical) && integer &&
          *integer > 0)
        source_layers = static_cast<std::uint64_t>(*integer);
      if (!m.trailing_layers_key.empty() &&
          spec::MatchesCanonicalKey(m, m.trailing_layers_key, key->canonical)) {
        if (!integer || *integer < 0) return Bad("invalid NextN layer count");
        trailing_layers = static_cast<std::uint64_t>(*integer);
      }
      if (!m.trailing_ignored_key.empty() &&
          spec::MatchesCanonicalKey(m, m.trailing_ignored_key, key->canonical) && integer &&
          *integer >= 0)
        ignored_tail = static_cast<std::uint64_t>(*integer);
      for (const auto& p : m.params)
        if (p.slot == spec::kStreamSlot && p.param == "width" &&
            spec::MatchesCanonicalKey(m, p.key, key->canonical) && integer && *integer > 0)
          width = static_cast<std::uint64_t>(*integer);
      for (const auto& r : t.requirements)
        if (spec::MatchesCanonicalKey(m, r.key, key->canonical) && integer &&
            r.equals_key.empty() && !r.positive &&
            ((*integer == r.reject_equal) != r.require_equal) &&
            (r.unless_present.empty() || !raw_value_for(r.unless_present)))
          return Bad("source scalar requires unsupported mapping semantics", ItemKind::kKey, i,
                     Rule::kUnsupported);
    } else if (key->kind == MetadataClass::kStructural) {
      const auto* integer = std::get_if<std::int64_t>(&e.value);
      if (e.key == "general.architecture" || e.key == "model_type") {
        const auto* name = std::get_if<std::string>(&e.value);
        if (!name || *name != s.architecture)
          return Bad("source architecture disagrees", ItemKind::kKey, i);
        architecture = true;
      } else if (!integer) {
        return Bad("structural metadata requires an integer", ItemKind::kKey, i);
      } else if (e.key == "general.alignment") {
        if (*integer <= 0 || *integer > kMaxGgufAlignment ||
            !std::has_single_bit(static_cast<std::uint64_t>(*integer)))
          return Bad("invalid GGUF alignment", ItemKind::kKey, i);
      } else if (e.key == "split.no") {
        split_no = *integer;
      } else if (e.key == "split.count") {
        split_count = *integer;
      } else {
        split_tensors = *integer;
      }
    }
  }
  // Borrow the already classified source values only during preflight. This
  // preserves the common table's source aliases without constructing a map.
  const auto value_for = [&](std::string_view key) -> const MetaValue* {
    for (std::size_t i = 0; i < selected; ++i)
      if (spec::MatchesCanonicalKey(m, key, selected_keys[i])) return selected_values[i];
    return nullptr;
  };
  // Transformers hybrid configs (e.g. NemotronH_Omni_Reasoning_V3's llm_config)
  // may omit `num_hidden_layers` when `layers_block_type` / `layer_type_key`
  // explicitly enumerates every layer.
  if (layers == 0 && !m.layer_type_key.empty()) {
    if (const auto* schedule = value_for(m.layer_type_key)) {
      std::size_t count = 0;
      if (const auto* codes = std::get_if<std::vector<std::int64_t>>(schedule)) {
        count = codes->size();
      } else if (const auto* labels = std::get_if<std::vector<std::string>>(schedule)) {
        count = labels->size();
      } else if (const auto* text = std::get_if<std::string>(schedule)) {
        count = text->size();
      }
      if (count > kLayerLimit) {
        return Bad("source layer count or width is outside component bounds", ItemKind::kNone,
                   kNoItem, Rule::kBounds);
      }
      layers = count;
    }
  }
  if (const auto* interval_value = value_for(m.layer_type_interval_key)) {
    const auto* interval = std::get_if<std::int64_t>(interval_value);
    if (!interval || *interval <= 0) return Bad("layer interval is not positive");
    if (const auto* flags_value = value_for(m.layer_flags_key)) {
      const auto* flags = std::get_if<std::vector<std::int64_t>>(flags_value);
      const std::uint64_t checked_layers =
          layers > trailing_layers ? layers - trailing_layers : layers;
      if (!flags || flags->size() < checked_layers)
        return Bad("layer flags do not cover their layers");
      for (std::uint64_t layer = 0; layer < checked_layers; ++layer) {
        const char type = (layer + 1) % static_cast<std::uint64_t>(*interval) == 0
                              ? m.layer_types.back()
                              : m.layer_types.front();
        if (((*flags)[layer] > 0) != (type == m.layer_flag_type))
          return Bad("layer interval disagrees with layer flags");
      }
    }
    if (const auto* schedule = value_for(m.layer_type_key)) {
      const auto* codes = std::get_if<std::vector<std::int64_t>>(schedule);
      const auto* labels = std::get_if<std::vector<std::string>>(schedule);
      const auto* text = std::get_if<std::string>(schedule);
      std::size_t count = 0;
      if (codes)
        count = codes->size();
      else if (labels)
        count = labels->size();
      else if (text)
        count = text->size();
      if (count < layers) return Bad("explicit layer schedule does not cover its layers");
      for (std::uint64_t layer = 0; layer < layers; ++layer) {
        char actual = text ? (*text)[layer] : '\0';
        if (text) {
          const auto found = std::ranges::find_if(m.layer_type_codes, [&](const auto& code) {
            return code.symbol != 0 && code.symbol == actual;
          });
          if (found != m.layer_type_codes.end()) actual = found->type;
        } else {
          const auto found = std::ranges::find_if(m.layer_type_codes, [&](const auto& code) {
            return codes ? code.value == (*codes)[layer] : code.label == (*labels)[layer];
          });
          if (found != m.layer_type_codes.end()) actual = found->type;
        }
        const char expected = (layer + 1) % static_cast<std::uint64_t>(*interval) == 0
                                  ? m.layer_types.back()
                                  : m.layer_types.front();
        if (actual != expected) return Bad("layer interval disagrees with explicit layer schedule");
      }
    }
  }
  const auto tensor_for = [&](std::string_view canonical) -> const Tensor* {
    const auto find_with_prefix = [&](std::string_view suffix) -> const Tensor* {
      if (m.tensor_prefix.empty()) {
        if (const auto* found = s.FindTensor(suffix)) return found;
        if (!m.source_key_prefix.empty()) {
          for (const auto& tensor : s.tensors)
            if (spec::StripSourceTensorPrefix(m, tensor.name) == suffix) return &tensor;
        }
        return nullptr;
      }
      for (const auto& tensor : s.tensors)
        if (tensor.name.size() == m.tensor_prefix.size() + suffix.size() &&
            tensor.name.starts_with(m.tensor_prefix) &&
            tensor.name.substr(m.tensor_prefix.size()) == suffix)
          return &tensor;
      return nullptr;
    };
    if (const auto* found = find_with_prefix(canonical)) return found;
    for (const auto& alias : t.tensor_aliases)
      if (alias.canonical == canonical)
        if (const auto* found = find_with_prefix(alias.source)) return found;
    return nullptr;
  };
  for (const auto& rule : t.tensor_presence) {
    const MetaValue* value = nullptr;
    for (std::size_t i = 0; i < selected; ++i)
      if (selected_keys[i] == rule.flag) {
        value = selected_values[i];
        break;
      }
    if (!value) continue;
    const auto* flag = std::get_if<bool>(value);
    if (rule.exact) {
      if (!flag || *flag != (tensor_for(rule.tensor) != nullptr))
        return Bad("source flag disagrees with its tensor's presence");
      continue;
    }
    if (!flag || (*flag == rule.when && !tensor_for(rule.tensor)))
      return Bad("source tying flag requires an explicit output tensor");
  }
  for (const auto& rule : t.requirements) {
    const auto* value = value_for(rule.key);
    if (!value && rule.optional) continue;
    if ((rule.require_equal || !rule.equals_key.empty() || rule.positive || rule.boolean) && !value)
      return Bad("required source scalar is absent");
    if (rule.boolean && value && !std::holds_alternative<bool>(*value))
      return Bad("required source flag has wrong type");
    if (!rule.flag_of_positive.empty()) {
      const auto* related = value_for(rule.flag_of_positive);
      const auto* count = related ? std::get_if<std::int64_t>(related) : nullptr;
      const auto* flag = value ? std::get_if<bool>(value) : nullptr;
      if (!flag || (related && !count) || *flag != (count && *count > 0))
        return Bad("source flag disagrees with its related structural parameter");
    }
    const auto* integer = value ? std::get_if<std::int64_t>(value) : nullptr;
    const auto* real = value ? std::get_if<double>(value) : nullptr;
    if (rule.positive && !(integer ? *integer > 0 : real && std::isfinite(*real) && *real > 0.0))
      return Bad("required source scalar must be positive");
    if (!rule.equals_key.empty()) {
      const auto* other = value_for(rule.equals_key);
      const auto* expected = other ? std::get_if<std::int64_t>(other) : nullptr;
      if (!integer || !expected || *integer != *expected)
        return Bad("source scalar disagrees with its related structural parameter");
    }
  }
  // Profile requirements, including required presence, before allocating
  // mapping/synthesis/catalog validation: the mapping's own rules through the
  // one evaluator (spec::CheckRequirement), over the selected source values.
  {
    struct SelectedEnv final : spec::Env {
      const decltype(value_for)& lookup;
      explicit SelectedEnv(const decltype(value_for)& f) : lookup(f) {}
      std::expected<spec::Datum, std::string> Value(std::string_view name) const override {
        const auto* value = lookup(name);
        return value != nullptr ? DatumOf(*value, name) : spec::Datum();
      }
    } env(value_for);
    for (const auto& rule : m.params) {
      if (!rule.slot.empty()) continue;
      const auto state = spec::CheckRequirement(m, rule, env);
      if (!state || *state == spec::RequirementState::kDiffers)
        return Bad("source profile requirement disagrees");
      if (*state == spec::RequirementState::kAbsent)
        return Bad("required source profile key is absent");
    }
  }
  if (trailing_layers != 0) {
    if (layers > kLayerLimit || trailing_layers > kLayerLimit)
      return Bad("source layer count or width is outside component bounds", ItemKind::kNone,
                 kNoItem, Rule::kBounds);
    const bool gguf = s.container == "gguf";
    if (gguf && trailing_layers >= layers)
      return Bad("source trailing layers leave the stage no layer", ItemKind::kNone, kNoItem,
                 Rule::kBounds);
    if (gguf) layers -= trailing_layers;
    // A trailing layer is left out as a NextN (MTP) block only when it is
    // one: it holds a tensor of llama.cpp's NextN head (LLM_TENSOR_NEXTN_
    // EH_PROJ, ENORM, HNORM). Otherwise the count would drop a trunk layer.
    // One pass over the tensors, each name parsed once (both counts are
    // bounded above, so the marks are too).
    std::vector<bool> marked(static_cast<std::size_t>(trailing_layers), false);
    for (const Tensor& tensor : s.tensors) {
      auto name = spec::StripSourceTensorPrefix(t, tensor.name);
      const std::string_view prefix = gguf ? "blk." : "model.layers.";
      if (!name.starts_with(prefix)) continue;
      name.remove_prefix(prefix.size());
      const auto dot = name.find('.');
      if (dot == std::string_view::npos || dot == 0) continue;
      std::uint64_t n = 0;
      // NOLINTBEGIN(bugprone-suspicious-stringview-data-usage)
      const auto parsed = std::from_chars(name.data(), name.data() + dot, n);
      if (parsed.ec != std::errc{} || parsed.ptr != name.data() + dot || n < layers ||
          n - layers >= trailing_layers)
        continue;
      // NOLINTEND(bugprone-suspicious-stringview-data-usage)
      const auto rest = name.substr(dot + 1);
      if ((!gguf && rest == "eh_proj.weight") || rest.starts_with("nextn.eh_proj.") ||
          rest.starts_with("nextn.enorm.") || rest.starts_with("nextn.hnorm.") ||
          rest.starts_with("nextn.hc_head_"))
        marked[static_cast<std::size_t>(n - layers)] = true;
    }
    if (std::ranges::find(marked, false) != marked.end())
      return Bad("a source trailing layer holds no NextN block tensor", ItemKind::kNone, kNoItem,
                 Rule::kContainer);
  }
  std::uint64_t visited_layers = 0;
  if (m.schedule.count_is_visits && layers > 0 && layers <= kLayerLimit) {
    const auto int_val = [&](std::string_view key) -> std::optional<std::uint64_t> {
      const auto* v = value_for(key);
      const auto* i = v ? std::get_if<std::int64_t>(v) : nullptr;
      if (!i || *i < 0) return std::nullopt;
      return static_cast<std::uint64_t>(*i);
    };
    const auto first = int_val(m.schedule.loop_start_key);
    const auto past = int_val(m.schedule.loop_end_key);
    const auto passes = int_val(m.schedule.passes_key);
    if (!first || !past || !passes || *passes == 0 || *first >= *past || *past > layers)
      return Bad("visited layer count disagrees with its loop bounds", ItemKind::kNone, kNoItem,
                 Rule::kBounds);
    const std::uint64_t span = *past - *first;
    if (*passes - 1 > layers / span)
      return Bad("visited layer count disagrees with its loop bounds", ItemKind::kNone, kNoItem,
                 Rule::kBounds);
    const std::uint64_t extra = (*passes - 1) * span;
    if (extra >= layers || layers - extra < *past)
      return Bad("visited layer count disagrees with its loop bounds", ItemKind::kNone, kNoItem,
                 Rule::kBounds);
    visited_layers = layers;
    layers -= extra;
  }
  if (!architecture || layers == 0 || layers > kLayerLimit || width == 0 ||
      width > components::kMaxStreamWidth)
    return Bad("source layer count or width is outside component bounds", ItemKind::kNone, kNoItem,
               Rule::kBounds);
  // A stage of the source's last layers (a GGUF's MTP heads after its
  // trunk): its total states them, and names them past the trunk's.
  std::uint64_t layer_base = 0;
  if (!m.source_layers_key.empty()) {
    if (!source_layers || source_layers > kLayerLimit ||
        (s.container == "gguf" ? source_layers < layers : source_layers > kLayerLimit - layers))
      return Bad("source layer total does not hold the stage's trailing layers", ItemKind::kNone,
                 kNoItem, Rule::kBounds);
    layer_base = s.container == "gguf" ? source_layers - layers : source_layers;
  }
  std::size_t list_elements = 0;
  for (const auto& rule : t.lists) {
    const auto* value = value_for(rule.key);
    const auto* list = value ? std::get_if<std::vector<std::int64_t>>(value) : nullptr;
    const auto* reals = value ? std::get_if<std::vector<double>>(value) : nullptr;
    const auto* labels = value ? std::get_if<std::vector<std::string>>(value) : nullptr;
    std::uint64_t count = 0;
    if (list) {
      count = list->size();
    } else if (reals) {
      count = reals->size();
    } else if (labels) {
      count = labels->size();
    } else if (rule.per_layer && value &&
               (std::holds_alternative<std::int64_t>(*value) ||
                std::holds_alternative<double>(*value))) {
      count = layers;
    }
    if (labels && (!spec::MatchesCanonicalKey(m, m.layer_type_key, rule.key) ||
                   std::ranges::any_of(*labels, [&](const auto& label) {
                     return std::ranges::none_of(
                         m.layer_type_codes, [&](const auto& code) { return code.label == label; });
                   })))
      return Bad("unknown declared layer type label");
    if (!value && rule.optional) continue;
    if ((rule.min_size == 0 ? count != rule.size : (count < rule.min_size || count > rule.size)) ||
        (!rule.exact.empty() && (!list || !std::ranges::equal(*list, rule.exact.first(count)))))
      return Bad("source numeric-list profile requirement disagrees");
    if (rule.per_layer) {
      std::uint64_t extra = 0;
      bool stated = false;
      if (!rule.extra_layers_key.empty()) {
        if (const auto* v = raw_value_for(rule.extra_layers_key)) {
          const auto* n = std::get_if<std::int64_t>(v);
          if (!n || *n < 0 || static_cast<std::uint64_t>(*n) > nd::kLayerLimit - layers)
            return Bad("invalid declared extra layer count");
          extra = static_cast<std::uint64_t>(*n);
          stated = true;
        }
      }
      if (count != layers && count != layers + extra &&
          (!rule.allow_unstated_extra || stated || count <= layers))
        return Bad("source numeric list does not cover its declared layers");
    }
    if (list && (spec::MatchesCanonicalKey(m, m.layer_type_key, rule.key) ||
                 spec::MatchesCanonicalKey(m, m.layer_flags_key, rule.key))) {
      for (const auto code : *list) {
        if (spec::MatchesCanonicalKey(m, m.layer_type_key, rule.key)
                ? std::ranges::none_of(m.layer_type_codes,
                                       [&](const auto& c) { return c.value == code; })
                : (code < 0 || code > 1024))
          return Bad("source layer ratio is outside its components' domain");
      }
    }
    if (list && !rule.sections_of.empty()) {
      std::uint64_t pairs = 0;
      for (auto n : *list) {
        if (n < 0 || n > 1024) return Bad("invalid rotary section width");
        pairs += static_cast<std::uint64_t>(n);
      }
      const auto* dims = value_for(rule.sections_of);
      const auto* n = dims ? std::get_if<std::int64_t>(dims) : nullptr;
      double multiplier = 1;
      if (!rule.sections_multiplier_key.empty()) {
        if (const auto* v = value_for(rule.sections_multiplier_key)) {
          const auto* r = std::get_if<double>(v);
          const auto* i = std::get_if<std::int64_t>(v);
          if (!r && !i) return Bad("rotary section multiplier is missing");
          multiplier = r ? *r : static_cast<double>(*i);
        } else if (const auto* direct = value_for("rope.dimension_count")) {
          n = std::get_if<std::int64_t>(direct);
        } else {
          return Bad("rotary section multiplier is missing");
        }
      }
      if (!n || *n < 0 || !std::isfinite(multiplier) || multiplier <= 0 ||
          static_cast<double>(pairs * 2) != static_cast<double>(*n) * multiplier)
        return Bad("rotary sections do not cover the rotary dimension");
    }
    list_elements = std::max(list_elements, count);
  }
  for (const auto& rule : t.shapes) {
    const auto* found = tensor_for(rule.name);
    if (!found || !std::ranges::equal(found->dims, rule.shape))
      return Bad("source profile tensor shape disagrees");
  }
  // The mapped side table uses signed I32 row IDs. Preserve arbitrary source
  // hash constants, but refuse a range that cannot address its encoded table.
  for (const auto& rule : t.row_indices) {
    const auto* offsets_value = value_for(rule.offsets);
    const auto* counts_value = value_for(rule.counts);
    const auto* offsets =
        offsets_value ? std::get_if<std::vector<std::int64_t>>(offsets_value) : nullptr;
    const auto* counts =
        counts_value ? std::get_if<std::vector<std::int64_t>>(counts_value) : nullptr;
    const auto* tensor = tensor_for(rule.tensor);
    if (!offsets || !counts || offsets->size() != counts->size() || !tensor ||
        tensor->dims.size() != 2)
      return Bad("source row-index metadata is incomplete");
    const auto limit =
        std::min<std::uint64_t>(tensor->dims[1], std::numeric_limits<std::int32_t>::max());
    for (std::size_t i = 0; i < offsets->size(); ++i) {
      const auto offset = (*offsets)[i];
      const auto count = (*counts)[i];
      if (offset < 0 || count <= 0 || std::cmp_greater(offset, limit) ||
          static_cast<std::uint64_t>(count) > limit - static_cast<std::uint64_t>(offset))
        return Bad("source row-index range exceeds the encoded table");
    }
  }
  if (!architecture || layers == 0 || layers > kLayerLimit || width == 0 ||
      width > components::kMaxStreamWidth)
    return Bad("source layer count or width is outside component bounds", ItemKind::kNone, kNoItem,
               Rule::kBounds);
  for (std::size_t i = 0; i < s.metadata.size(); ++i) {
    const auto key = Classify(t, s.container, s.metadata[i].key,
                              std::holds_alternative<std::nullptr_t>(s.metadata[i].value), &s);
    if (key->kind != MetadataClass::kSelected) continue;
    const auto* list = std::get_if<std::vector<std::int64_t>>(&s.metadata[i].value);
    const auto* reals = std::get_if<std::vector<double>>(&s.metadata[i].value);
    if (!list && !reals) continue;
    const auto count = list ? list->size() : reals->size();
    const bool per_layer =
        spec::MatchesCanonicalKey(m, m.layer_flags_key, key->canonical) ||
        spec::MatchesCanonicalKey(m, m.layer_type_key, key->canonical) ||
        spec::MatchesCanonicalKey(m, "moe_layer_freq", key->canonical) ||
        std::ranges::any_of(m.layer_values,
                            [&](const auto& rule) {
                              return spec::MatchesCanonicalKey(m, rule.key, key->canonical);
                            }) ||
        std::ranges::any_of(m.slots,
                            [&](const auto& slot) {
                              return !slot.count_key.empty() &&
                                     spec::MatchesCanonicalKey(m, slot.count_key, key->canonical);
                            }) ||
        std::ranges::any_of(m.params, [&](const auto& p) {
          return spec::MatchesCanonicalKey(m, p.key, key->canonical) && p.per_layer;
        });
    const bool covered_by_list_rule = std::ranges::any_of(t.lists, [&](const auto& rule) {
      return rule.per_layer && spec::MatchesCanonicalKey(m, rule.key, key->canonical);
    });
    if (per_layer && !covered_by_list_rule && count != layers &&
        (source_layers == 0 || count != source_layers) &&
        (visited_layers == 0 || count != visited_layers))
      return Bad("selected layer list does not cover every layer", ItemKind::kKey, i);
    if (t.extended_components && !per_layer && std::ranges::none_of(t.lists, [&](const auto& rule) {
          return spec::MatchesCanonicalKey(m, rule.key, key->canonical);
        }))
      return Bad("selected list has no compiled storage/domain bound", ItemKind::kKey, i);
    for (const auto& slot : m.slots) {
      const bool alias = spec::MatchesCanonicalKey(m, slot.layers_alias, key->canonical);
      if (!spec::MatchesCanonicalKey(m, slot.layers_key, key->canonical) && !alias) continue;
      if (!list) return Bad("layer selector requires integer values");
      const auto base = alias ? slot.alias_index_base : 0;
      for (std::size_t j = 0; j < list->size(); ++j)
        if ((*list)[j] < base || std::cmp_greater_equal((*list)[j] - base, layers) ||
            (j && (*list)[j - 1] >= (*list)[j]))
          return Bad("layer selector is not ordered unique in-range layers", ItemKind::kKey, i);
    }
  }
  if (s.container == "gguf" &&
      ((split_no && *split_no != 0) ||
       (split_count &&
        (*split_count <= 0 || static_cast<std::uint64_t>(*split_count) != s.files.size())) ||
       (s.files.size() > 1 && (!split_count || !split_no)) ||
       (split_tensors && (*split_tensors < 0 || static_cast<std::uint64_t>(*split_tensors) !=
                                                    s.tensors.size() + s.skipped_tensors.size()))))
    return Bad("split structure disagrees with checkpoint files", ItemKind::kNone, kNoItem,
               Rule::kShards);
  std::uint64_t maximum = 0;
  for (const auto& rule : m.tensors) {
    if (rule.target) continue;
    maximum = a.Add(maximum, rule.pattern.contains(spec::kLayerField) ? layers : 1);
  }
  const auto ignored = std::ranges::count_if(s.tensors, [&](const Tensor& tensor) {
    return IgnoredTensor(t, tensor.name, static_cast<std::uint32_t>(layers),
                         static_cast<std::uint32_t>(trailing_layers),
                         static_cast<std::uint32_t>(layer_base)) ||
           TailIgnored(t, tensor.name, static_cast<std::uint32_t>(layers),
                       static_cast<std::uint32_t>(std::min(ignored_tail, layers)));
  });
  if (s.tensors.empty() ||
      (!IndexedSource(s, t) && s.tensors.size() - static_cast<std::size_t>(ignored) > maximum))
    return Bad("tensor count exceeds the complete mapping", ItemKind::kNone, kNoItem,
               Rule::kBounds);
  for (std::size_t i = 0; i < s.files.size(); ++i) {
    const auto& f = s.files[i];
    if (f.name.empty() || f.name.size() > kMaxKeyBytes || !NoControlCharacters(f.name) ||
        json::FirstInvalidUtf8(f.name) || f.path.native().size() > 4096 ||
        (f.path.empty() &&
         ((s.files.size() != 1 && f.embedded_bytes.empty()) || f.device != 0 || f.inode != 0)) ||
        (!f.path.empty() && (!f.path.is_absolute() || f.inode == 0)))
      return Bad("invalid source file identity", ItemKind::kShard, i);
  }
  // A skipped empty role is absent from synthesis, which owns optional,
  // fallback and conditional requiredness. Readers already check all live and
  // skipped names for duplicates across shards.
  {
    std::set<std::string_view> seen_names;
    for (const auto& skipped : s.skipped_tensors) {
      if (!seen_names.insert(skipped.name).second)
        return Bad("duplicate source tensor name", Rule::kContainer);
    }
    for (std::size_t i = 0; i < s.tensors.size(); ++i) {
      if (!seen_names.insert(s.tensors[i].name).second)
        return Bad("duplicate source tensor name", ItemKind::kTensor, i, Rule::kContainer);
    }
  }
  std::uint64_t payload = 0;
  for (std::size_t i = 0; i < s.tensors.size(); ++i) {
    const auto& tensor = s.tensors[i];
    if (tensor.name.empty() || tensor.name.size() > kMaxNameBytes ||
        !NoControlCharacters(tensor.name) || json::FirstInvalidUtf8(tensor.name))
      return Bad("invalid source tensor name", ItemKind::kTensor, i);
    const auto name = TensorName(t, s.container, tensor.name, static_cast<std::uint32_t>(layers),
                                 tensor.part, true, static_cast<std::uint32_t>(layer_base));
    const bool is_semantic = SemanticTensor(m, tensor.name) || tensor.divisor ||
                             tensor.name.ends_with(".nvfp4_csf_exceptions") ||
                             tensor.name.ends_with(".mxfp4_csf_exceptions") ||
                             tensor.name.ends_with(".g_idx") || tensor.name == "g_idx" ||
                             tensor.name.ends_with(".weight_g_idx") ||
                             tensor.name.ends_with(".weight_shape");
    if ((!name && IgnoredTensor(t, tensor.name, static_cast<std::uint32_t>(layers),
                                static_cast<std::uint32_t>(trailing_layers),
                                static_cast<std::uint32_t>(layer_base))) ||
        TailIgnored(t, tensor.name, static_cast<std::uint32_t>(layers),
                    static_cast<std::uint32_t>(std::min(ignored_tail, layers))) ||
        is_semantic) {
      const auto& extent = tensor.extent;
      const auto parts = format::PartsOf(tensor.format);
      const auto part = parts ? parts->Find(tensor.part) : std::nullopt;
      if (!part || extent.file >= s.files.size() ||
          (!SourcePartBytes(tensor) || extent.bytes != *SourcePartBytes(tensor)) ||
          extent.offset > s.files[extent.file].bytes ||
          extent.bytes > s.files[extent.file].bytes - extent.offset)
        return Bad("ignored tensor has invalid source extent", ItemKind::kTensor, i);
      continue;
    }
    if (tensor.name.empty() || tensor.name.size() > kMaxNameBytes || !name)
      return Bad("tensor has no mapping role or declared ignorable pattern", ItemKind::kTensor, i);
    const auto parts = format::PartsOf(tensor.format);
    const auto part = parts ? parts->Find(tensor.part) : std::nullopt;
    if (!part || tensor.part != name->part ||
        (tensor.experts != name->experts && !IndexedSource(s, t)) || tensor.format.stacked != 1 ||
        tensor.dims.size() > (IndexedSource(s, t) ? 8U : format::kMaxDims))
      return Bad("tensor is not a complete source part", ItemKind::kTensor, i);
    if (s.container == "exl3") {
      if (tensor.part == format::PartRole::kData) {
        if (parts->size() != 1 || tensor.format.layout != format::Layout::kDense ||
            tensor.format.params != format::EncodingParams{} ||
            tensor.dims.size() != tensor.format.shape.rank)
          return Bad("EXL3 dense tensor disagrees with its role format", ItemKind::kTensor, i);
        for (std::size_t d = 0; d < tensor.dims.size(); ++d)
          if (tensor.dims[d] != tensor.format.shape.ne[tensor.dims.size() - 1 - d])
            return Bad("EXL3 dense tensor shape disagrees with its format", ItemKind::kTensor, i);
      } else if (tensor.external_row_table && tensor.format.encoding == format::Encoding::kMxfp8 &&
                 tensor.format.layout == format::Layout::kSplit) {
        const auto k = tensor.format.shape.ne[0];
        const auto n = tensor.format.shape.ne[1];
        const bool ok =
            tensor.format.shape.rank == 2 && k % 32U == 0U &&
            ((tensor.part == format::PartRole::kCodes && tensor.dtype == "F8_E4M3" &&
              tensor.dims == std::vector<std::uint64_t>{n, k}) ||
             (tensor.part == format::PartRole::kBlockScales && tensor.dtype == "F8_E8M0" &&
              tensor.dims == std::vector<std::uint64_t>{n, k / 32U}));
        if (!ok) {
          return Bad("EXL3 external MXFP8 Engram table disagrees with its format",
                     ItemKind::kTensor, i);
        }
      } else {
        const auto bits = tensor.format.params.k_bits;
        const auto k = tensor.format.shape.ne[0];
        const auto n = tensor.format.shape.ne[1];
        if (tensor.format.encoding != format::Encoding::kExl3Trellis ||
            tensor.format.shape.rank != 2 || tensor.format.params.tensor_scale)
          return Bad("EXL3 trellis tensor disagrees with its role format", ItemKind::kTensor, i);
        bool dims_ok = false;
        if (tensor.format.layout == format::Layout::kSplit) {
          const auto group = tensor.format.params.group;
          if (group == 0 || k % group != 0)
            return Bad("EXL3 ring-trellis tensor disagrees with its role format", ItemKind::kTensor,
                       i);
          const auto groups = k / group;
          const auto words_per_group = 1ULL + ((static_cast<std::uint64_t>(group) * bits) / 16ULL);
          if (tensor.part == format::PartRole::kCodes) {
            dims_ok = (tensor.dtype == "I16" || tensor.dtype == "exl3_trellis") &&
                      tensor.dims == std::vector<std::uint64_t>{n, groups * words_per_group};
          } else if (tensor.part == format::PartRole::kInputSigns) {
            dims_ok = tensor.format.params.ring_signs &&
                      (tensor.dtype == "F16" || tensor.dtype == "exl3_trellis") &&
                      (tensor.dims == std::vector<std::uint64_t>{groups, group} ||
                       tensor.dims == std::vector<std::uint64_t>{k});
          }
        } else if (tensor.format.layout == format::Layout::kExl3Tiles) {
          const auto expected_last = (16ULL * bits) + (tensor.format.params.half_bit ? 8ULL : 0ULL);
          if (tensor.part == format::PartRole::kCodes) {
            dims_ok = (tensor.dtype == "I16" || tensor.dtype == "exl3_trellis") &&
                      tensor.dims == std::vector<std::uint64_t>{k / 16, n / 16, expected_last};
          } else if (tensor.part == format::PartRole::kInputSigns) {
            dims_ok = (tensor.dtype == "F16" || tensor.dtype == "exl3_trellis") &&
                      tensor.dims == std::vector<std::uint64_t>{k};
          } else if (tensor.part == format::PartRole::kOutputSigns) {
            dims_ok = (tensor.dtype == "F16" || tensor.dtype == "exl3_trellis") &&
                      tensor.dims == std::vector<std::uint64_t>{n};
          } else {
            dims_ok = tensor.part == format::PartRole::kCodebookMarker &&
                      (tensor.dtype == "I32" || tensor.dtype == "exl3_trellis") &&
                      tensor.dims.empty();
          }
        } else {
          return Bad("EXL3 trellis tensor disagrees with its role format", ItemKind::kTensor, i);
        }
        if (!dims_ok)
          return Bad("EXL3 trellis part dtype or dimensions disagree", ItemKind::kTensor, i);
      }
    } else if (s.container == "fitq") {
      if (tensor.format.encoding == format::Encoding::kFitqTrellis) {
        if (tensor.format.shape.rank != 2 || !format::Validate(tensor.format))
          return Bad("FITQ trellis tensor disagrees with its role format", ItemKind::kTensor, i);
      } else if (!SourceDescriptor(tensor, false)) {
        return Bad("FITQ source physical descriptor disagrees with logical format",
                   ItemKind::kTensor, i);
      }
    } else if (s.container == "tfq6") {
      if (tensor.format.encoding == format::Encoding::kTfq6) {
        if (tensor.format.shape.rank != 2 || !format::Validate(tensor.format))
          return Bad("TFQ6 tensor disagrees with its role format", ItemKind::kTensor, i);
      } else if (!SourceDescriptor(tensor, false)) {
        return Bad("TFQ6 source physical descriptor disagrees with logical format",
                   ItemKind::kTensor, i);
      }
    } else if (IndexedSource(s, t)) {
      if (!SourceDescriptor(tensor, s.container == "gguf"))
        return Bad("source physical descriptor disagrees with logical format", ItemKind::kTensor,
                   i);
    } else {
      if (parts->size() != 1 || (*parts)[0].role != format::PartRole::kData ||
          tensor.dims.size() != tensor.format.shape.rank ||
          (!format::Info(tensor.format.encoding).ggml &&
           tensor.format.encoding != format::Encoding::kPq2_0) ||
          tensor.dtype != format::Info(tensor.format.encoding).name ||
          !std::ranges::equal(tensor.dims,
                              std::span(tensor.format.shape.ne).first(tensor.dims.size())))
        return Bad("tensor is not a complete GGUF data part", ItemKind::kTensor, i);
      const auto& encoding = format::Info(tensor.format.encoding);
      auto layout = format::Layout::kGgmlBlocks;
      if (!encoding.quantized)
        layout = format::Layout::kDense;
      else if (encoding.id == format::Encoding::kNvfp4)
        layout = format::Layout::kGgmlNvfp4Blocks;
      if (tensor.format.layout != layout)
        return Bad("tensor layout is not the GGUF encoding layout", ItemKind::kTensor, i);
    }
    const auto& extent = tensor.extent;
    if (extent.file >= s.files.size() ||
        (!SourcePartBytes(tensor) || extent.bytes != *SourcePartBytes(tensor)) ||
        extent.offset > s.files[extent.file].bytes ||
        extent.bytes > s.files[extent.file].bytes - extent.offset)
      return Bad("tensor extent disagrees with its format or file", ItemKind::kTensor, i);
    payload = a.Add(payload, extent.bytes);
  }
  for (const auto& tensor : s.tensors)
    if (const auto* rule = SemanticTensor(m, tensor.name)) {
      const auto count = tensor.format.shape.rank == 1 ? tensor.format.shape.ne[0] : 0;
      if (tensor.format.encoding != format::Encoding::kI64 ||
          tensor.part != format::PartRole::kData || count == 0 || count > spec::kMaxList ||
          (rule->size != 0 && rule->size != count))
        return Bad("semantic tensor has unsupported dimensions or encoding");
      list_elements = std::max(list_elements, static_cast<std::size_t>(count));
    }
  // Requested storage ledger: canonical data, selected scalar/layer lists,
  // synthesis and validation. Count even mutually exclusive layer slots. Conservatively
  // count all synthesis and component-validation families simultaneously.
  const auto T = a.Add(std::uint64_t{s.tensors.size()}, a.Mul(2, options.draft_head_rows));
  const auto M = std::uint64_t{s.metadata.size()};
  const auto F = a.Add(std::uint64_t{s.files.size()}, options.draft_head_rows != 0 ? 1 : 0);
  std::uint64_t C = 0;
  for (const auto& slot : m.slots) {
    if (!slot.count_key.empty()) {
      const auto* v = value_for(slot.count_key);
      if (!v) v = value_for("moe_layer_freq");
      if (v) {
        if (const auto* is = std::get_if<std::vector<std::int64_t>>(v)) {
          if (is->size() != layers)
            return Bad("source component count table does not match layers");
        } else {
          const auto* count = std::get_if<std::int64_t>(v);
          if (!count || *count < 0 || std::cmp_greater(*count, layers))
            return Bad("source component count exceeds its layer domain");
        }
      }
    }
    C = a.Add(C, slot.site == spec::Site::kLayer || slot.per_layer ? layers : 1);
  }
  const auto V = [&](std::uint64_t n, std::uint64_t z) { return a.Add(a.Mul(a.Mul(3, n), z), 64); };
  const auto Str = [&](std::uint64_t n) { return a.Mul(n, 1024); };
  const auto Tree = [&](std::uint64_t n) { return a.Mul(n, 256); };
  std::uint64_t bytes = 0;
  const auto charge = [&](std::uint64_t n) { bytes = a.Add(bytes, n); };
  charge(a.Add(a.Mul(3, V(T, 256)), a.Mul(2, Str(T))));
  charge(a.Add(a.Mul(4, V(T, 8)), V(F, 256)));
  charge(a.Mul(2, V(M, 256)));
  charge(a.Add(V(kRuleLimit, 256), a.Mul(2, Str(kRuleLimit))));
  // Owned selected lists plus overlapping ParamValue copies in Synthesis::Param.
  // Per-layer extraction leaves scalars in components, not retained layer lists.
  charge(a.Mul(68, V(std::max<std::uint64_t>(layers, list_elements), 8)));
  // Params::Of's absent optional list default is empty (params.cc). Present
  // lists can coexist in source values, synthesis, validated Instances and
  // temporary parameter values; conservatively fund all 64 per component.
  if (t.extended_components) charge(a.Mul(a.Mul(a.Mul(4, C), 64), V(list_elements, 8)));
  charge(a.Add(a.Add(a.Mul(2, Tree(T)), Str(T)), Tree(kRuleLimit)));
  charge(a.Add(a.Mul(8, Tree(1024)), a.Mul(4, Str(1024))));
  charge(a.Add(a.Add(V(layers, 32), V(C, 256)), a.Add(layers * 64, Str(C))));
  charge(a.Mul(C, a.Add(V(64, 128), a.Mul(2, Str(64)))));
  charge(a.Mul(C, a.Add(V(32, 160), a.Mul(3, Str(32)))));
  charge(a.Add(a.Add(V(layers, 32), V(C, 256)), a.Add(layers * 64, a.Mul(3, V(C, 8)))));
  charge(a.Mul(C, a.Add(a.Add(V(64, 128), a.Mul(3, Str(64))), V(role_budget, 32))));
  std::uint64_t contracts = 0;
  for (const auto& slot : m.slots) {
    const auto* def = components::Find(slot.kind, slot.version);
    const auto instances = slot.site == spec::Site::kLayer || slot.per_layer ? layers : 1;
    contracts = a.Add(contracts, a.Mul(instances, def->max_state_tensors));
  }
  charge(a.Add(a.Add(V(contracts, 256), a.Mul(2, Str(contracts))), V(4, 256)));
  charge(a.Add(a.Mul(6, V(32, 256)), a.Mul(4, Str(32))));
  charge((64 * 256) + (16 * 8192));
  charge(a.Mul(options.draft_head_rows, 4096));
  if (m.role == spec::StageRole::kDrafter) {
    charge(spec::kMaxSpecBytes * 32ULL);
    // Composition resolves and owns the target's source dialect while the
    // drafter's selected mapping, target spec and synthesized spec coexist.
    // The shared resolver caps the combined rule table at kMaxMappingRules.
    charge(V(spec::kMaxMappingRules, 256));
  }
  const bool has_imported_folds = std::ranges::any_of(
      m.folds, [&](const spec::FoldRule& f) { return f.imported && f.container == s.container; });
  const bool needs_indexed = has_imported_folds || options.transcode.has_value();
  if (needs_indexed) charge(a.Add(65536, a.Mul(T, 2048)));
  // Three classification scans plus selected-key duplicate, width and constraint
  // scans total at most 2048 bounded key comparisons per metadata entry.
  std::uint64_t work = metadata_bytes;
  const auto effort = [&](std::uint64_t n) { work = a.Add(work, n); };
  effort(a.Mul(a.Mul(M, 2048), kMaxKeyBytes));
  effort(a.Mul(a.Mul(maximum, T), 256));
  effort(a.Mul(a.Mul(a.Mul(C, role_budget), 128), 256));
  effort(a.Mul(a.Mul(a.Mul(4, T), static_cast<std::uint64_t>(std::bit_width(T))), 512));
  effort(a.Mul(a.Mul(F, F), 4096));
  effort(a.Mul(a.Mul(C, 64), a.Mul(layers, 8)));
  if (m.role == spec::StageRole::kDrafter)
    effort(a.Mul(a.Mul(spec::kMaxMappingRules, spec::kMaxMappingRules), spec::kMaxText));
  effort((64ULL * 64 * 1024 * 256) + (1024ULL * 1024 * 256));
  if (needs_indexed) effort(a.Mul(T, 4096));
  if (IndexedSource(s, t) || needs_indexed) {
    const auto O = std::min<std::uint64_t>(kMaxTensors, a.Mul(T, 2));
    const auto Mem = T;
    charge(a.Add(65536 + (8 * 64),
                 a.Add(a.Mul(T, (2 * sizeof(std::uint32_t)) + sizeof(SourceDisposition) + 1),
                       a.Add(a.Mul(O, sizeof(IndexedOutput) + sizeof(std::uint32_t) +
                                          (2 * (kMaxNameBytes + 1)) + 64),
                             a.Mul(Mem, sizeof(IndexedMember) + sizeof(std::uint32_t))))));
    const auto indexed_n = a.Add(T, O);
    const auto indexed_width =
        std::max<std::uint64_t>(1, static_cast<std::uint64_t>(std::bit_width(indexed_n)));
    effort(a.Add(a.Mul(a.Mul(F, F), 4096),
                 a.Mul(a.Mul(a.Mul(64, indexed_n), indexed_width), kMaxNameBytes + 1)));
  }
  if (m.role == spec::StageRole::kTarget) {
    auto sampling = SamplingDefaultsBound(s);
    if (!sampling) return std::unexpected(sampling.error());
    charge(sampling->metadata_bytes);
    effort(sampling->work_units);
  }
  if (!a.ok) return Bad("normalization bound overflow", ItemKind::kNone, kNoItem, Rule::kBounds);
  // TailIgnored reads a name's layer digits as the stage's own 0-based
  // layer: a stage whose names are offset (layer_base) or that drops
  // trailing layers has no such tail yet.
  if (ignored_tail > 0 && (layer_base != 0 || trailing_layers != 0))
    return Bad("trailing ignored tensors in a stage of offset or dropped layers",
               Rule::kUnsupported);
  return NormalizationCost{bytes,
                           work,
                           payload,
                           static_cast<std::uint32_t>(layers),
                           static_cast<std::uint32_t>(layer_base),
                           static_cast<std::uint32_t>(trailing_layers),
                           static_cast<std::uint32_t>(std::min(ignored_tail, layers))};
}

// NOLINTNEXTLINE(readability-function-size)
std::expected<NormalizedPlan, Error> Build(Checkpoint&& source, const spec::Mapping& table,
                                           NormalizationLimits limits,
                                           const NormalizationTarget* target,
                                           NormalizeOptions options) {
  if (!table.dialects.empty()) {
    auto selected = spec::ResolveSourceMapping(table, source.architecture, source.container);
    if (!selected) return Bad("missing, ambiguous or invalid source dialect", Rule::kUnsupported);
    auto built = Build(std::move(source), selected->mapping, limits, target, std::move(options));
    if (!built) return std::unexpected(built.error());
    built->mapping_architecture_ = table.architecture;
    built->architecture_version_ = table.version;
    return built;
  }
  if (table.stage_recipe != nullptr) {
    if (target != nullptr || options.draft_head ||
        (!options.component.empty() && options.component != table.stage))
      return Bad("configured spatial imports do not accept drafter or target options",
                 Rule::kUnsupported);
    const auto cost = Bound(source, table, {std::string_view(table.stage), 0});
    if (!cost) return std::unexpected(cost.error());
    if (cost->metadata_bytes > limits.metadata_bytes || cost->work_units > limits.work_units)
      return Bad("normalization reservation is insufficient", Rule::kBounds);
    auto component = PlanSpatialComponent(source, table, limits.metadata_bytes);
    if (!component) return std::unexpected(component.error());
    NormalizedPlan plan;
    plan.cost_ = *cost;
    plan.mapping_architecture_ = std::string(table.architecture);
    plan.architecture_version_ = table.version;
    plan.cost_.payload_bytes = component->payload_bytes;
    plan.canonical_ = std::move(component->canonical);
    plan.canonical_.architecture = std::string(table.architecture);
    plan.spec_ = std::move(component->spec);
    plan.routes_ = std::move(component->routes);
    plan.groups_ = std::move(component->groups);
    plan.planned_folds_ = std::move(component->folds);
    plan.source_ = std::move(source);
    std::vector<std::uint32_t> physical(plan.source_.files.size());
    std::ranges::iota(physical, 0U);
    for (std::size_t i = 0; i < plan.source_.files.size(); ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        const auto& a = plan.source_.files[i];
        const auto& b = plan.source_.files[j];
        if ((!a.path.empty() && a.path == b.path) ||
            (a.inode != 0 && a.device == b.device && a.inode == b.inode)) {
          if (a.bytes != b.bytes || a.device != b.device || a.inode != b.inode)
            return Bad("source file aliases disagree", Rule::kConfig);
          physical[i] = physical[j];
          break;
        }
      }
    }
    plan.order_.resize(plan.routes_.size());
    std::vector<std::uint32_t> scratch(plan.routes_.size());
    std::ranges::iota(plan.order_, 0U);
    for (const auto& route : plan.routes_)
      if (route.extent.file >= physical.size() ||
          route.source_tensor >= plan.source_.tensors.size() ||
          route.extent.offset > UINT64_MAX - route.extent.bytes ||
          route.extent.offset + route.extent.bytes > plan.source_.files[route.extent.file].bytes)
        return Bad("spatial source route lies outside its authenticated file", Rule::kBounds);
    Sort(plan.order_, scratch, [&](auto x, auto y) {
      const auto& a = plan.routes_[x].extent;
      const auto& b = plan.routes_[y].extent;
      return physical[a.file] != physical[b.file] ? physical[a.file] < physical[b.file]
                                                  : a.offset < b.offset;
    });
    for (std::size_t i = 1; i < plan.order_.size(); ++i) {
      const auto& a = plan.routes_[plan.order_[i - 1]].extent;
      const auto& b = plan.routes_[plan.order_[i]].extent;
      const auto& ta = plan.source_.tensors[plan.routes_[plan.order_[i - 1]].source_tensor];
      const auto& tb = plan.source_.tensors[plan.routes_[plan.order_[i]].source_tensor];
      if (physical[a.file] == physical[b.file] && b.offset < a.offset + a.bytes &&
          !(a == b && MaySharePayload(ta, tb)))
        return Bad("spatial source payloads overlap", Rule::kBounds);
    }
    return plan;
  }
  if (table.role == spec::StageRole::kDrafter && !target)
    return Bad("drafter import requires --target TARGET_ID in the selected store",
               Rule::kUnsupported);
  const auto cost =
      Bound(source, table,
            {options.component, options.draft_head ? options.draft_head->ids.size() : 0,
             options.transcode});
  if (!cost) return std::unexpected(cost.error());
  if (cost->metadata_bytes > limits.metadata_bytes || cost->work_units > limits.work_units)
    return Bad("normalization reservation is insufficient", ItemKind::kNone, kNoItem,
               Rule::kBounds);
  if (target != nullptr && table.role != spec::StageRole::kDrafter)
    return Bad("--target applies only to a drafter import", ItemKind::kNone, kNoItem,
               Rule::kUnsupported);
  NormalizedPlan plan;
  plan.cost_ = *cost;
  plan.architecture_version_ = table.version;
  plan.source_ = std::move(source);
  spec::SamplingDefaults sampling;
  if (table.role == spec::StageRole::kTarget) {
    auto budget = SamplingDefaultsBound(plan.source_);
    if (!budget) return std::unexpected(budget.error());
    auto defaults = ReadSamplingDefaults(plan.source_, *budget, table.source_key_prefix);
    if (!defaults) return std::unexpected(defaults.error());
    sampling = *defaults;
  }
  const auto& input = plan.source_;
  plan.canonical_.architecture = std::string(table.architecture);
  plan.mapping_architecture_ = plan.canonical_.architecture;
  plan.canonical_.container = input.container;
  plan.canonical_.tensors.reserve(input.tensors.size());
  plan.routes_.reserve(input.tensors.size());
  std::optional<spec::SourceTensor> selected_ids;
  std::optional<TensorAssembly> selected_output;
  std::vector<Tensor> head_parts;
  if (options.draft_head) {
    if (!target || !table.draft || !IndexedSource(plan.source_, table))
      return Bad("selected head requires a native drafter and actual target", Rule::kUnsupported);
    const auto& head = *options.draft_head;
    auto vocab = spec::Vocabulary(target->model, target->source);
    if (!vocab || head.ids.empty() || head.file.parsed.bytes != head.file.bytes ||
        head.file.bytes == 0 || head.file.path.empty() || head.file.inode == 0 ||
        std::ranges::contains(plan.source_.files, head.file.name, &SourceFile::name))
      return Bad("selected head list lacks its complete authenticated source");
    std::int32_t previous = -1;
    for (auto id : head.ids) {
      if (id <= previous || id < 0 || std::cmp_greater_equal(id, *vocab))
        return Bad("selected head IDs must be ascending in the actual target vocabulary");
      previous = id;
    }
    // The input is a drafter checkpoint, but its output tensor names use the
    // target's checkpoint dialect. Prefer an alias the target mapping accepts;
    // canonical drafter names use the target architecture authenticated by
    // the selected drafter mapping's resolved draft recipe.
    const auto* target_mapping =
        FindImportMapping(target->source.container, target->source.architecture);
    if (!table.draft || table.draft->target_architecture.empty())
      return Bad("selected head has an invalid checkpoint source dialect");
    std::string_view checkpoint_architecture = table.draft->target_architecture;
    if (target_mapping &&
        spec::SupportsSource(*target_mapping, input.architecture, input.container))
      checkpoint_architecture = input.architecture;
    else if (target_mapping && table.draft->SupportsTarget(target_mapping->architecture))
      checkpoint_architecture = target_mapping->architecture;
    const auto* checkpoint_mapping = FindImportMapping(input.container, checkpoint_architecture);
    if (!checkpoint_mapping || !target_mapping ||
        checkpoint_mapping->architecture != target_mapping->architecture ||
        checkpoint_mapping->version != target_mapping->version)
      return Bad("selected head source does not share the target's canonical architecture");
    auto resolved =
        spec::ResolveSourceMapping(*checkpoint_mapping, checkpoint_architecture, input.container);
    if (!resolved) return Bad("selected head has an invalid checkpoint source dialect");
    const auto* dialect = &resolved->mapping;
    std::set<std::uint32_t> head_indices;
    for (std::uint32_t ti = 0; ti < input.tensors.size(); ++ti) {
      const auto& tensor = input.tensors[ti];
      const auto name =
          TensorName(*dialect, input.container, tensor.name, nd::kLayerLimit, tensor.part);
      if (!name) continue;
      const auto rule =
          std::ranges::find(dialect->tensors, name->pattern, &spec::TensorRule::pattern);
      if (rule == dialect->tensors.end()) continue;
      const auto slot = std::ranges::find(dialect->slots, rule->slot, &spec::SlotRule::slot);
      if (slot != dialect->slots.end() && slot->site == spec::Site::kOutput &&
          rule->role == "weight") {
        head_parts.push_back(tensor);
        head_indices.insert(ti);
      }
    }
    if (head_parts.empty()) return Bad("selected head requires the checkpoint output weights");
    const auto data = std::ranges::find_if(head_parts, [](const auto& tensor) {
      return tensor.part == format::PartRole::kData || tensor.part == format::PartRole::kCodes;
    });
    if (data == head_parts.end() || data->format.shape.rank != 2 ||
        data->format.shape.ne[1] != *vocab)
      return Bad("selected head output geometry differs from target vocabulary");
    std::string output_name;
    for (const auto& rule : table.tensors) {
      if (rule.target || rule.role != "weight") continue;
      const auto slot = std::ranges::find(table.slots, rule.slot, &spec::SlotRule::slot);
      if (slot != table.slots.end() && slot->site == spec::Site::kOutput) {
        output_name = rule.pattern;
        break;
      }
    }
    if (output_name.empty()) return Bad("drafter mapping has no selected output role");
    selected_output = TensorAssembly{.name = output_name, .format = data->format};
    selected_output->format.shape.ne[1] = head.ids.size();
    const auto expected_parts = format::PartsOf(data->format);
    if (!expected_parts || expected_parts->size() != head_parts.size())
      return Bad("selected head has incomplete parts");
    std::vector<Tensor> kept;
    kept.reserve(plan.source_.tensors.size());
    for (std::uint32_t ti = 0; ti < input.tensors.size(); ++ti)
      if (!head_indices.contains(ti)) kept.push_back(std::move(plan.source_.tensors[ti]));
    plan.source_.tensors = std::move(kept);
    for (const auto& part : head_parts) {
      if (part.format != data->format) return Bad("selected head parts disagree on format");
      PartAssembly assembly{.part = part.part,
                            .kind = part.part == format::PartRole::kTensorScale
                                        ? PartAssemblyKind::kSharedTensorScale
                                        : PartAssemblyKind::kRows};
      if (part.part == format::PartRole::kTensorScale) {
        assembly.sources.push_back(static_cast<std::uint32_t>(plan.source_.tensors.size()));
        plan.source_.tensors.push_back(part);
      } else {
        const auto row = format::RowBytes(part.format, part.part);
        if (!row) return Bad("selected head format has no addressable rows");
        for (std::size_t at = 0; at < head.ids.size();) {
          std::size_t end = at + 1;
          while (end < head.ids.size() && head.ids[end] == head.ids[end - 1] + 1) ++end;
          const auto first = static_cast<std::uint64_t>(head.ids[at]);
          const auto rows = end - at;
          Tensor run = part;
          run.name += std::format(".selected.{}", first);
          run.format.shape.ne[1] = rows;
          run.extent.offset += first * *row;
          run.extent.bytes = rows * *row;
          if (!run.dims.empty()) run.dims[0] = rows;
          assembly.sources.push_back(static_cast<std::uint32_t>(plan.source_.tensors.size()));
          plan.source_.tensors.push_back(std::move(run));
          at = end;
        }
      }
      selected_output->parts.push_back(std::move(assembly));
    }
    // Assemble the declared drafter roles below; synthetic head runs are
    // authorized only by this validated selection, never by a name prefix.
    const auto file = static_cast<std::uint32_t>(plan.source_.files.size());
    plan.source_.files.push_back(head.file);
    if (plan.source_.tensors.size() > kMaxTensors || plan.source_.files.size() >= kMaxSourceFiles)
      return Bad("selected head exceeds importer bounds", ItemKind::kNone, kNoItem, Rule::kBounds);
    selected_ids =
        spec::SourceTensor{.name = std::string(table.draft->head_ids),
                           .format = {.encoding = format::Encoding::kI32,
                                      .shape = {.ne = {1, head.ids.size(), 1, 1}, .rank = 2}},
                           .part = format::PartRole::kData};
    GeneratedPart generated{.file = file};
    for (auto id : head.ids)
      for (unsigned b = 0; b < 4; ++b)
        generated.bytes.push_back(
            static_cast<std::byte>((static_cast<std::uint32_t>(id) >> (8 * b)) & 255));
    plan.generated_.push_back(std::move(generated));
    plan.selected_rows_ = head.ids.size();
    plan.has_options_ = true;
    plan.options_ = "{\"component\":";
    json::AppendQuoted(table.stage, plan.options_);
    plan.options_ += ",\"draft_head\":";
    json::AppendQuoted(head.file.name, plan.options_);
    // The list's bytes, not only its name: the options digest is part of
    // the artifact's identity (D-138), and two lists of one name select
    // different rows.
    plan.options_ += ",\"draft_head_sha256\":";
    json::AppendQuoted(base::ToHex(head.file.parsed.sha256), plan.options_);
    plan.options_ += '}';
  }
  std::optional<AssemblyInventory> assembled;
  if (IndexedSource(input, table)) {
    auto inventory = Assemble(input, table, cost->layers, cost->trailing, cost->ignored_tail,
                              cost->layer_base, selected_output ? &*selected_output : nullptr);
    if (!inventory) return std::unexpected(inventory.error());
    assembled = std::move(*inventory);
    if (selected_output) assembled->outputs.push_back(std::move(*selected_output));
    // Each NVFP4 output whose every source the checkpoint declares W4A4
    // (DeclaredFp4Weights, per linear: dense matrices and expert tables
    // alike) records it as its format's fp4_inputs (artifact-format.md),
    // which the runtime reads as the stage's product declared_fp4_inputs
    // and the W4A4 implementations as the weight's own.
    const auto declared = DeclaredFp4Weights(input);
    if (!declared.empty()) {
      for (auto& out : assembled->outputs)
        if (out.format.encoding == format::Encoding::kNvfp4 &&
            DeclaresFp4Inputs(out, input, declared))
          out.format.params.fp4_inputs = true;
    }
    auto relaid = RelayoutExpertTables(assembled->outputs, table);
    if (!relaid) return std::unexpected(relaid.error());
    for (auto& out : assembled->outputs)
      if (auto relaid_matrix = RelayoutBlockScaledMatrix(out, table); !relaid_matrix)
        return std::unexpected(relaid_matrix.error());
    // Row-gathered lookup tables, by their roles' declared transform.
    for (auto& out : assembled->outputs) {
      const auto role = std::ranges::find_if(table.tensors, [&](const auto& r) {
        const auto* transform = RoleTransform(table, r);
        return transform && transform->row_table &&
               nd::Match(r.pattern, out.name, cost->layers).has_value();
      });
      if (role == table.tensors.end()) continue;
      if (auto row = RelayoutRowTable(out); !row) return std::unexpected(row.error());
    }
    if (table.role == spec::StageRole::kDrafter) {
      // A component publication authenticates only its contributing shards and
      // kept documents. The disposition table, not a family/name test, selects
      // tensors; all source and output indices are remapped together.
      std::vector<std::uint32_t> tensor_ids(input.tensors.size(),
                                            std::numeric_limits<std::uint32_t>::max());
      std::vector<Tensor> kept;
      std::vector<SourceDisposition> dispositions;
      std::vector<bool> keep_companion(input.tensors.size(), false);
      std::map<std::string_view, std::size_t> mistral_companion_idx;
      for (std::uint32_t ti = 0; ti < input.tensors.size(); ++ti) {
        if (assembled->dispositions[ti].kind == SourceDispositionKind::kAuxiliary) continue;
        const auto& t = plan.source_.tensors[ti];
        if ((!t.mistral_bf16_mxfp8 && !t.mistral_mxfp4_packed) ||
            t.part != format::PartRole::kCodes)
          continue;
        if (mistral_companion_idx.empty()) {
          for (std::size_t si = 0; si < input.tensors.size(); ++si) {
            const auto& st = plan.source_.tensors[si];
            if ((st.mistral_bf16_mxfp8 || st.mistral_mxfp4_packed) &&
                st.part == format::PartRole::kBlockScales) {
              mistral_companion_idx.emplace(st.name, si);
            }
          }
        }
        constexpr std::string_view kWeightSuffix = ".weight";
        if (!t.name.ends_with(kWeightSuffix)) continue;
        const std::string companion_name =
            t.name.substr(0, t.name.size() - kWeightSuffix.size()) +
            (t.mistral_bf16_mxfp8 ? ".qscale_weight" : ".weight_scale");
        if (const auto it = mistral_companion_idx.find(companion_name);
            it != mistral_companion_idx.end()) {
          keep_companion[it->second] = true;
        }
      }
      for (std::uint32_t ti = 0; ti < input.tensors.size(); ++ti) {
        if (assembled->dispositions[ti].kind == SourceDispositionKind::kAuxiliary &&
            !keep_companion[ti])
          continue;
        tensor_ids[ti] = static_cast<std::uint32_t>(kept.size());
        kept.push_back(std::move(plan.source_.tensors[ti]));
        dispositions.push_back(assembled->dispositions[ti]);
      }
      for (auto& out : assembled->outputs)
        for (auto& part : out.parts)
          for (auto& ti : part.sources) ti = tensor_ids[ti];
      // A tensor's references to another source tensor by index (a
      // division's divisor, an act-order g_idx) move with it; one to a
      // dropped tensor is refused, never left naming whichever tensor took
      // its place.
      const auto remap = [&](std::optional<std::size_t>& ref) {
        if (!ref) return true;
        if (*ref >= tensor_ids.size() ||
            tensor_ids[*ref] == std::numeric_limits<std::uint32_t>::max())
          return false;
        ref = tensor_ids[*ref];
        return true;
      };
      for (auto& tensor : kept) {
        if (!remap(tensor.scalar_divisor_tensor) ||
            (tensor.affine_pack && !remap(tensor.affine_pack->g_idx_tensor_index)))
          return Bad("a drafter tensor references a source tensor it does not keep", Rule::kConfig);
      }
      plan.source_.tensors = std::move(kept);
      assembled->dispositions = std::move(dispositions);
      std::vector<bool> used(input.files.size(), false);
      for (const auto& tensor : input.tensors) used[tensor.extent.file] = true;
      for (const auto& generated : plan.generated_) used[generated.file] = true;
      std::vector<std::uint32_t> file_ids(input.files.size());
      std::vector<SourceFile> files;
      for (std::uint32_t fi = 0; fi < input.files.size(); ++fi) {
        if (!used[fi] && input.files[fi].name.ends_with(".safetensors")) continue;
        file_ids[fi] = static_cast<std::uint32_t>(files.size());
        files.push_back(std::move(plan.source_.files[fi]));
      }
      for (auto& tensor : plan.source_.tensors) tensor.extent.file = file_ids[tensor.extent.file];
      for (auto& generated : plan.generated_) generated.file = file_ids[generated.file];
      plan.source_.files = std::move(files);
      std::uint64_t routed_payload = 0;
      for (std::size_t ti = 0; ti < plan.source_.tensors.size(); ++ti) {
        if (assembled->dispositions[ti].kind == SourceDispositionKind::kRouted)
          routed_payload += plan.source_.tensors[ti].extent.bytes;
      }
      for (const auto& generated : plan.generated_) routed_payload += generated.bytes.size();
      plan.cost_.payload_bytes = routed_payload;
    }
    CanonicalParts(assembled->outputs, plan.canonical_, plan.bindings_);
  }
  const auto add_ids = [&]() {
    if (!selected_ids) return;
    plan.generated_.front().tensor = static_cast<std::uint32_t>(plan.canonical_.tensors.size());
    plan.canonical_.tensors.push_back(*selected_ids);
  };
  add_ids();
  for (std::size_t i = 0; !assembled && i < input.tensors.size(); ++i) {
    auto& tensor = plan.source_.tensors[i];
    tensor.dtype = format::Info(tensor.format.encoding).name;
    const auto name = TensorName(table, input.container, tensor.name, cost->layers,
                                 format::PartRole::kData, true, cost->layer_base);
    if ((!name &&
         IgnoredTensor(table, tensor.name, cost->layers, cost->trailing, cost->layer_base)) ||
        TailIgnored(table, tensor.name, cost->layers, cost->ignored_tail))
      continue;
    if (!name) return Bad("tensor mapping changed after preflight", ItemKind::kTensor, i);
    // A declared source relayout is the assembled path's (SourceRelayoutOf).
    if (std::ranges::any_of(table.tensors, [&](const spec::TensorRule& r) {
          return r.pattern == name->pattern && r.relayout != spec::SourceRelayout::kNone;
        }))
      return Bad("a source relayout in a container the importer does not assemble",
                 ItemKind::kTensor, i, Rule::kUnsupported);
    // Apply any declared unit-axis squeeze (same bytes) so the stored
    // resource format matches the component's canonical role shape.
    format::TensorFormat fmt = tensor.format;
    for (const spec::TensorRule& r : table.tensors) {
      if (r.pattern != name->pattern) continue;
      if (const auto* transform = RoleTransform(table, r);
          transform && ApplyRoleSqueeze(fmt, *transform, 1)) {
        break;
      }
    }
    plan.canonical_.tensors.push_back(
        {.name = Expand(*name), .format = fmt, .part = tensor.part, .experts = tensor.experts});
    const auto parts = format::PartsOf(fmt);
    const auto part = parts->Find(tensor.part);
    plan.routes_.push_back({static_cast<std::uint32_t>(i), tensor.extent, part->readable});
  }
  std::vector<std::uint32_t> names(plan.canonical_.tensors.size());
  std::vector<std::uint32_t> scratch(plan.canonical_.tensors.size());
  names.reserve(input.tensors.size());
  scratch.reserve(input.tensors.size());
  std::ranges::iota(names, 0U);
  Sort(names, scratch, [&](auto x, auto y) {
    return plan.canonical_.tensors[x].name < plan.canonical_.tensors[y].name;
  });
  for (std::size_t i = 1; i < names.size(); ++i)
    if (plan.canonical_.tensors[names[i - 1]].name == plan.canonical_.tensors[names[i]].name)
      return Bad("two source tensors bind one canonical output", ItemKind::kTensor, names[i]);
  std::vector<std::uint32_t> physical(input.files.size());
  std::ranges::iota(physical, 0U);
  for (std::size_t i = 0; i < input.files.size(); ++i)
    for (std::size_t j = 0; j < i; ++j) {
      const auto& x = input.files[i];
      const auto& y = input.files[j];
      if ((!x.path.empty() && x.path == y.path) ||
          (x.inode != 0 && x.device == y.device && x.inode == y.inode)) {
        if (x.bytes != y.bytes || x.inode != y.inode || x.device != y.device)
          return Bad("source file aliases disagree", ItemKind::kShard, i);
        physical[i] = physical[j];
        break;
      }
    }
  names.resize(input.tensors.size());
  scratch.resize(input.tensors.size());
  std::ranges::iota(names, 0U);
  Sort(names, scratch, [&](auto x, auto y) {
    const auto& a = input.tensors[x].extent;
    const auto& b = input.tensors[y].extent;
    return physical[a.file] != physical[b.file] ? physical[a.file] < physical[b.file]
                                                : a.offset < b.offset;
  });
  for (std::size_t i = 1; i < names.size(); ++i) {
    const auto& a = input.tensors[names[i - 1]].extent;
    const auto& b = input.tensors[names[i]].extent;
    if (physical[a.file] == physical[b.file] && b.offset < a.offset + a.bytes &&
        !(a == b && MaySharePayload(input.tensors[names[i - 1]], input.tensors[names[i]])))
      return Bad("tensor payloads overlap in their physical source file", ItemKind::kTensor,
                 names[i]);
  }
  plan.order_.resize(plan.routes_.size());
  scratch.resize(plan.routes_.size());
  std::ranges::iota(plan.order_, 0U);
  Sort(plan.order_, scratch, [&](auto x, auto y) {
    const auto& a = plan.routes_[x].extent;
    const auto& b = plan.routes_[y].extent;
    return physical[a.file] != physical[b.file] ? physical[a.file] < physical[b.file]
                                                : a.offset < b.offset;
  });
  plan.values_.reserve(kRuleLimit);
  plan.metadata_.reserve(input.metadata.size());
  plan.auxiliary_.reserve(table.auxiliary.size() + 1 +
                          (HfConfigSource(input.container) ? spec::HfProvenanceKeys().size() : 0));
  for (const auto& aux : table.auxiliary)
    plan.auxiliary_.push_back({std::string(aux.prefix), std::string(aux.reason)});
  plan.auxiliary_.push_back({"", "unread metadata retained as source provenance"});
  if (HfConfigSource(input.container))
    for (const auto& provenance : spec::HfProvenanceKeys())
      plan.auxiliary_.push_back({std::string(provenance.prefix), std::string(provenance.reason)});
  for (std::size_t i = 0; i < input.metadata.size(); ++i) {
    const auto& e = input.metadata[i];
    const auto key = *Classify(table, input.container, e.key,
                               std::holds_alternative<std::nullptr_t>(e.value), &input);
    auto destination = key.auxiliary;
    if (key.kind == MetadataClass::kAuxiliary && key.auxiliary < table.auxiliary.size()) {
      // An auxiliary key a tensor's extent states must agree with it.
      const auto& aux = table.auxiliary[key.auxiliary];
      if (!aux.equals_tensor.empty()) {
        const auto* value = std::get_if<std::int64_t>(&e.value);
        auto tensor = std::ranges::find(input.tensors, aux.equals_tensor, &Tensor::name);
        if (tensor == input.tensors.end()) {
          tensor = std::ranges::find_if(input.tensors, [&](const Tensor& t) {
            return (t.part == format::PartRole::kData || t.part == format::PartRole::kCodes) &&
                   WeightName(t.name, t.part) == aux.equals_tensor;
          });
        }
        if (value == nullptr || tensor == input.tensors.end() || *value < 0 ||
            std::cmp_not_equal(*value, tensor->format.shape.ne[aux.equals_dim]))
          return Bad("auxiliary metadata disagrees with its tensor's extent", ItemKind::kKey, i);
      }
    }
    if (key.kind == MetadataClass::kSelected) {
      destination = static_cast<std::uint32_t>(plan.values_.size());
      spec::ParamValue value{};
      std::visit(
          [&](const auto& v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, std::int64_t> || std::is_same_v<T, double> ||
                          std::is_same_v<T, bool> || std::is_same_v<T, std::string> ||
                          std::is_same_v<T, std::vector<std::int64_t>> ||
                          std::is_same_v<T, std::vector<double>>)
              value = v;
          },
          e.value);
      if (const auto* labels = std::get_if<std::vector<std::string>>(&e.value)) {
        std::vector<std::int64_t> codes;
        for (const auto& label : *labels) {
          const auto found =
              std::ranges::find(table.layer_type_codes, label, &spec::LayerTypeCode::label);
          if (found == table.layer_type_codes.end())
            return Bad("unknown layer type label", ItemKind::kKey, i);
          codes.push_back(found->value);
        }
        value = std::move(codes);
      }
      const bool mapped_key = nd::KeyTypes(table, key.canonical, true) != 0;
      const auto canonical_key =
          mapped_key ? spec::CanonicalKey(table, key.canonical) : std::string(key.canonical);
      const auto previous = std::ranges::find(plan.values_, canonical_key, &spec::SourceValue::key);
      if (previous != plan.values_.end()) {
        if (previous->value != value) return Bad("inconsistent metadata aliases");
        destination = static_cast<std::uint32_t>(previous - plan.values_.begin());
      } else {
        plan.values_.push_back({canonical_key, std::move(value)});
      }
    }
    plan.metadata_.push_back({static_cast<std::uint32_t>(i), key.kind, destination});
  }
  for (std::uint32_t ti = 0; ti < input.tensors.size(); ++ti) {
    const auto& tensor = input.tensors[ti];
    if (auto checked = CheckCompressorApe(table, input, ti); !checked)
      return std::unexpected(checked.error());
    const auto* rule = SemanticTensor(table, tensor.name);
    if (!rule) continue;
    const auto count = tensor.format.shape.rank == 1 ? tensor.format.shape.ne[0] : 0;
    if (count == 0 || count > spec::kMaxList || (rule->size && rule->size != count) ||
        tensor.format.encoding != format::Encoding::kI64 ||
        tensor.part != format::PartRole::kData || tensor.extent.bytes != count * 8)
      return Bad("semantic tensor is not its declared I64 list", ItemKind::kTensor, ti);
    const auto key = spec::CanonicalKey(table, rule->key);
    std::vector<std::byte> bytes(count * 8);
    if (auto read = input.Read(tensor.extent, 0, bytes); !read)
      return std::unexpected(read.error());
    std::vector<std::int64_t> values;
    values.reserve(static_cast<std::size_t>(count));
    for (std::size_t i = 0; i < count; ++i) {
      std::uint64_t value = 0;
      for (unsigned b = 0; b < 8; ++b)
        value |= std::to_integer<std::uint64_t>(bytes[(i * 8) + b]) << (8 * b);
      values.push_back(std::bit_cast<std::int64_t>(value));
    }
    const auto previous = std::ranges::find(plan.values_, key, &spec::SourceValue::key);
    if (previous != plan.values_.end()) {
      const auto* list = std::get_if<std::vector<std::int64_t>>(&previous->value);
      if (!list || *list != values)
        return Bad("inconsistent duplicate semantic tensor or metadata value");
    } else {
      plan.values_.push_back({key, std::move(values)});
    }
    plan.semantic_.push_back({ti, tensor.extent, base::Sha256{}.Update(bytes).Finish()});
  }
  std::set<std::size_t> recorded_exceptions;
  for (std::size_t ti = 0; ti < plan.source_.tensors.size(); ++ti) {
    auto& tensor = plan.source_.tensors[ti];
    if (!tensor.csf) continue;
    if (tensor.csf->exceptions_tensor_index) {
      const std::size_t exc_ti = *tensor.csf->exceptions_tensor_index;
      if (exc_ti >= input.tensors.size()) return Bad("CSF exceptions tensor index out of range");
      const auto& exc_tensor = input.tensors[exc_ti];
      const auto block = format::Info(tensor.format.encoding).block_elements;
      if (block == 0) return Bad("CSF tensor encoding has 0 block elements");
      const std::uint64_t max_elements =
          tensor.format.shape.ne[1] * (tensor.format.shape.ne[0] / block);
      if (exc_tensor.extent.bytes % 4 != 0 || exc_tensor.extent.bytes / 4 > max_elements)
        return Bad("CSF exceptions tensor extent is invalid or exceeds scale grid", Rule::kBounds);
      std::vector<std::byte> exc_bytes(static_cast<std::size_t>(exc_tensor.extent.bytes));
      if (auto read = input.Read(exc_tensor.extent, 0, exc_bytes); !read)
        return std::unexpected(read.error());
      const std::size_t num_exc = exc_tensor.extent.bytes / 4;
      tensor.csf->exceptions.reserve(num_exc);
      for (std::size_t e = 0; e < num_exc; ++e) {
        std::uint32_t word = 0;
        for (unsigned b = 0; b < 4; ++b) {
          word |= std::to_integer<std::uint32_t>(exc_bytes[(e * 4) + b]) << (8 * b);
        }
        const std::uint32_t idx = word & 0x00ffffffu;
        if (idx >= max_elements) {
          return Bad("CSF exception index exceeds scale grid", Rule::kBounds);
        }
        tensor.csf->exceptions.push_back(word);
      }
      std::ranges::sort(tensor.csf->exceptions, [](std::uint32_t a, std::uint32_t b) {
        return (a & 0x00ffffffu) < (b & 0x00ffffffu);
      });
      for (std::size_t e = 1; e < tensor.csf->exceptions.size(); ++e) {
        if ((tensor.csf->exceptions[e - 1] & 0x00ffffffu) ==
            (tensor.csf->exceptions[e] & 0x00ffffffu)) {
          return Bad("CSF exception list contains duplicate index", Rule::kQuantization);
        }
      }
      if (recorded_exceptions.insert(exc_ti).second) {
        plan.semantic_.push_back({static_cast<std::uint32_t>(exc_ti), exc_tensor.extent,
                                  base::Sha256{}.Update(exc_bytes).Finish()});
      }
    }
  }
  // A scalar division's divisor (ScalarFold::kDivide): its one F32 value,
  // read now and kept with the dividend's route; its bytes are provenance.
  std::set<std::size_t> recorded_divisors;
  for (std::size_t ti = 0; ti < plan.source_.tensors.size(); ++ti) {
    auto& tensor = plan.source_.tensors[ti];
    // An ignored dividend reads no divisor (Assemble ignores the divisor
    // with it).
    if (tensor.scalar_fold != ScalarFold::kDivide ||
        (assembled && assembled->dispositions[ti].kind == SourceDispositionKind::kAuxiliary))
      continue;
    if (!tensor.scalar_divisor_tensor || *tensor.scalar_divisor_tensor >= input.tensors.size())
      return Bad("a scalar division without its divisor tensor");
    const std::size_t di = *tensor.scalar_divisor_tensor;
    const auto& divisor = input.tensors[di];
    if (!divisor.divisor || divisor.dtype != "F32" || divisor.extent.bytes != 4)
      return Bad("a scalar division's divisor is not one F32 value");
    std::array<std::byte, 4> bytes{};
    if (auto read = input.Read(divisor.extent, 0, bytes); !read)
      return std::unexpected(read.error());
    std::uint32_t bits = 0;
    for (unsigned b = 0; b < 4; ++b) bits |= std::to_integer<std::uint32_t>(bytes[b]) << (8 * b);
    const auto value = std::bit_cast<float>(bits);
    if (!std::isfinite(value) || value == 0.0F)
      return Bad("a scalar division's divisor is not finite and nonzero", Rule::kQuantization);
    tensor.scalar_divisor = bits;
    if (recorded_divisors.insert(di).second)
      plan.semantic_.push_back(
          {static_cast<std::uint32_t>(di), divisor.extent, base::Sha256{}.Update(bytes).Finish()});
  }
  std::set<std::size_t> recorded_g_idx;
  for (std::size_t ti = 0; ti < plan.source_.tensors.size(); ++ti) {
    auto& tensor = plan.source_.tensors[ti];
    if (!tensor.affine_pack || !tensor.affine_pack->g_idx_tensor_index) continue;
    const std::size_t g_idx_ti = *tensor.affine_pack->g_idx_tensor_index;
    if (g_idx_ti >= input.tensors.size()) return Bad("GPTQ g_idx tensor index out of range");
    const auto& g_tensor = input.tensors[g_idx_ti];
    const std::uint64_t k = tensor.affine_pack->k;
    const std::uint32_t group = tensor.affine_pack->group;
    if (group == 0 || g_tensor.extent.bytes != k * sizeof(std::int32_t)) {
      return Bad("GPTQ g_idx extent does not match K elements", ItemKind::kTensor,
                 static_cast<std::uint32_t>(g_idx_ti), Rule::kBounds);
    }
    base::Sha256Digest digest{};
    if (tensor.affine_pack->g_idx_sha256) {
      digest = *tensor.affine_pack->g_idx_sha256;
    } else {
      std::vector<std::byte> g_bytes(static_cast<std::size_t>(g_tensor.extent.bytes));
      if (auto read = input.Read(g_tensor.extent, 0, g_bytes); !read)
        return std::unexpected(read.error());
      if (!HasStaticGidxOrder(g_bytes, k, group)) {
        return Bad("GPTQ g_idx is not static group order", ItemKind::kTensor,
                   static_cast<std::uint32_t>(g_idx_ti), Rule::kUnsupported);
      }
      digest = base::Sha256{}.Update(g_bytes).Finish();
    }
    if (recorded_g_idx.insert(g_idx_ti).second) {
      plan.semantic_.push_back({static_cast<std::uint32_t>(g_idx_ti), g_tensor.extent, digest});
    }
  }
  // Mistral 5 / NemoChonk BF16 `.weight` + F32 power-of-two `.qscale_weight`:
  // load and validate the companion scale words during planning so
  // IndexedPartPlan::Make has complete validated scales for kCodes routing.
  {
    std::map<std::string_view, std::size_t> mistral_scales;
    for (std::size_t ti = 0; ti < plan.source_.tensors.size(); ++ti) {
      const auto& t = plan.source_.tensors[ti];
      if (!t.mistral_bf16_mxfp8 || t.part != format::PartRole::kCodes) continue;
      if (assembled && assembled->dispositions[ti].kind == SourceDispositionKind::kAuxiliary)
        continue;
      if (mistral_scales.empty()) {
        for (std::size_t si = 0; si < input.tensors.size(); ++si) {
          const auto& st = input.tensors[si];
          if (st.mistral_bf16_mxfp8 && st.part == format::PartRole::kBlockScales) {
            mistral_scales.emplace(st.name, si);
          }
        }
      }
      constexpr std::string_view kWeightSuffix = ".weight";
      if (!t.name.ends_with(kWeightSuffix)) {
        return Bad("Mistral MXFP8 code tensor name does not end with .weight", ItemKind::kTensor,
                   static_cast<std::uint32_t>(ti), Rule::kQuantization);
      }
      const std::string scale_name =
          t.name.substr(0, t.name.size() - kWeightSuffix.size()) + ".qscale_weight";
      const auto it = mistral_scales.find(scale_name);
      if (it == mistral_scales.end()) {
        return Bad("Mistral MXFP8 code tensor is missing its .qscale_weight companion",
                   ItemKind::kTensor, static_cast<std::uint32_t>(ti), Rule::kQuantization);
      }
      const auto& st = input.tensors[it->second];
      if (st.dtype != "F32" || st.format.shape.ne[0] != t.format.shape.ne[0] ||
          st.format.shape.ne[1] != t.format.shape.ne[1] || st.format.shape.ne[0] % 32U != 0 ||
          st.extent.bytes != (st.format.shape.ne[0] / 32U) * st.format.shape.ne[1] * 4U) {
        return Bad("Mistral MXFP8 .qscale_weight geometry or dtype disagrees with .weight",
                   ItemKind::kTensor, static_cast<std::uint32_t>(it->second), Rule::kQuantization);
      }
      std::vector<std::byte> raw(static_cast<std::size_t>(st.extent.bytes));
      if (auto read = input.Read(st.extent, 0, raw); !read) return std::unexpected(read.error());
      const std::size_t count = raw.size() / 4U;
      auto words = std::make_shared<std::vector<std::uint32_t>>(count);
      for (std::size_t w = 0; w < count; ++w) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, raw.data() + (w * 4U), 4U);
        if (auto ok = ValidateUe8m0ScaleBits(bits); !ok) {
          return Bad(ok.error().reason, ItemKind::kTensor, static_cast<std::uint32_t>(it->second),
                     Rule::kQuantization);
        }
        (*words)[w] = bits;
      }
      plan.source_.tensors[ti].mistral_qscales = std::move(words);
    }
  }
  // Mistral 5 / NemoChonk packed MXFP4 routed experts: validate the companion
  // `.weight_scale` E8M0 bytes during planning using one reusable buffer, and
  // record `mistral_mxfp4_scale_extent` so writer.cc streams each expert's
  // scales lazily instead of holding all 29,696 scale tensors (~2.9 GB) in RAM.
  {
    std::map<std::string_view, std::size_t> mistral_exp_scales;
    std::vector<std::byte> raw;
    for (std::size_t ti = 0; ti < plan.source_.tensors.size(); ++ti) {
      const auto& t = plan.source_.tensors[ti];
      if (!t.mistral_mxfp4_packed || t.part != format::PartRole::kCodes) continue;
      if (assembled && assembled->dispositions[ti].kind == SourceDispositionKind::kAuxiliary)
        continue;
      if (mistral_exp_scales.empty()) {
        for (std::size_t si = 0; si < input.tensors.size(); ++si) {
          const auto& st = input.tensors[si];
          if (st.mistral_mxfp4_packed && st.part == format::PartRole::kBlockScales) {
            mistral_exp_scales.emplace(st.name, si);
          }
        }
      }
      constexpr std::string_view kWeightSuffix = ".weight";
      if (!t.name.ends_with(kWeightSuffix)) {
        return Bad("Mistral MXFP4 expert code tensor name does not end with .weight",
                   ItemKind::kTensor, static_cast<std::uint32_t>(ti), Rule::kQuantization);
      }
      const std::string scale_name =
          t.name.substr(0, t.name.size() - kWeightSuffix.size()) + ".weight_scale";
      const auto it = mistral_exp_scales.find(scale_name);
      if (it == mistral_exp_scales.end()) {
        return Bad("Mistral MXFP4 expert code tensor is missing its .weight_scale companion",
                   ItemKind::kTensor, static_cast<std::uint32_t>(ti), Rule::kQuantization);
      }
      const auto& st = input.tensors[it->second];
      if ((st.dtype != "U8" && st.dtype != "F8_E8M0") ||
          st.format.shape.ne[0] != t.format.shape.ne[0] ||
          st.format.shape.ne[1] != t.format.shape.ne[1] || st.format.shape.ne[0] % 32U != 0 ||
          st.extent.bytes != (st.format.shape.ne[0] / 32U) * st.format.shape.ne[1]) {
        return Bad("Mistral MXFP4 expert .weight_scale geometry or dtype disagrees with .weight",
                   ItemKind::kTensor, static_cast<std::uint32_t>(it->second), Rule::kQuantization);
      }
      raw.resize(static_cast<std::size_t>(st.extent.bytes));
      if (auto read = input.Read(st.extent, 0, raw); !read) return std::unexpected(read.error());
      for (const auto byte : raw) {
        if (std::to_integer<std::uint8_t>(byte) == 0xFFU) {
          return Bad("Mistral MXFP4 expert .weight_scale contains NaN E8M0 (0xFF)",
                     ItemKind::kTensor, static_cast<std::uint32_t>(it->second),
                     Rule::kQuantization);
        }
      }
      plan.source_.tensors[ti].mistral_mxfp4_scale_extent = st.extent;
    }
  }
  // compressed-tensors' weight_shape companions: the logical [N, K] of the
  // quantized weight the reader assembled beside them (hf_quant.cc), which
  // they must state; each is a semantic source with its receipt.
  constexpr std::string_view kWeightShape = ".weight_shape";
  for (std::size_t ti = 0; ti < plan.source_.tensors.size(); ++ti) {
    const auto& st = plan.source_.tensors[ti];
    if (!st.name.ends_with(kWeightShape) || SemanticTensor(table, st.name) ||
        std::ranges::contains(plan.semantic_, static_cast<std::uint32_t>(ti),
                              &SemanticReceipt::source))
      continue;
    const std::string weight = st.name.substr(0, st.name.size() - kWeightShape.size()) + ".weight";
    const auto w = std::ranges::find(plan.source_.tensors, weight, &Tensor::name);
    if (w == plan.source_.tensors.end() || !w->affine_pack)
      return Bad("weight_shape without its quantized weight", ItemKind::kTensor, ti,
                 Rule::kQuantization);
    std::uint64_t element = 0;
    if (st.dtype == "I64")
      element = 8;
    else if (st.dtype == "I32")
      element = 4;
    if (element == 0 || st.extent.bytes != 2 * element)
      return Bad("weight_shape is not two I64 or I32 values", ItemKind::kTensor, ti,
                 Rule::kQuantization);
    std::vector<std::byte> bytes(static_cast<std::size_t>(st.extent.bytes));
    if (auto read = input.Read(st.extent, 0, bytes); !read) return std::unexpected(read.error());
    std::array<std::int64_t, 2> shape{};
    for (std::size_t i = 0; i < 2; ++i) {
      std::uint64_t value = 0;
      for (std::uint64_t b = 0; b < element; ++b)
        value |= std::to_integer<std::uint64_t>(bytes[(i * element) + b]) << (8 * b);
      shape[i] = element == 8 ? std::bit_cast<std::int64_t>(value)
                              : std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(value));
    }
    if (shape[0] < 0 || shape[1] < 0 || std::cmp_not_equal(shape[0], w->affine_pack->n) ||
        std::cmp_not_equal(shape[1], w->affine_pack->k))
      return Bad("weight_shape disagrees with its quantized weight", ItemKind::kTensor, ti,
                 Rule::kQuantization);
    plan.semantic_.push_back(
        {static_cast<std::uint32_t>(ti), st.extent, base::Sha256{}.Update(bytes).Finish()});
  }
  const bool drafter = table.role == spec::StageRole::kDrafter;
  if (drafter) {
    if (target == nullptr)
      return Bad("drafter import requires --target TARGET_ID in the selected store",
                 Rule::kUnsupported);
    if (auto valid = ValidateTarget(*target, table); !valid) return std::unexpected(valid.error());
  }
  const auto synthesize = [&]() -> std::expected<spec::ModelSpec, Error> {
    if (drafter && table.draft) {
      auto values = spec::ExtractValues(table, target->model, target->source, plan.canonical_);
      if (!values) return Bad("drafter target extraction failed");
      for (auto& value : *values) {
        auto at = std::ranges::find(plan.values_, value.key, &spec::SourceValue::key);
        if (at == plan.values_.end()) plan.values_.push_back(std::move(value));
      }
    }
    std::optional<spec::Hadamard> hadamard;
    const bool has_any_hd = std::ranges::any_of(plan.source_.metadata, [](const MetaEntry& e) {
      return e.key.starts_with("prism.hadamard.");
    });
    if (has_any_hd && drafter) {
      return Bad("prism.hadamard rotation is not supported on drafter stages", Rule::kUnsupported);
    }
    if (has_any_hd) {
      static constexpr std::array<std::string_view, 11> kAllowedHadamardKeys{
          "prism.hadamard.axis",          "prism.hadamard.block_size",
          "prism.hadamard.gdn_v_grouped", "prism.hadamard.inverse_weight_names",
          "prism.hadamard.sign_mode",     "prism.hadamard.sign_values",
          "prism.hadamard.sign_widths",   "prism.hadamard.tied_output",
          "prism.hadamard.transform",     "prism.hadamard.version",
          "prism.hadamard.weight_names",
      };
      for (const MetaEntry& e : plan.source_.metadata) {
        if (e.key.starts_with("prism.hadamard.") &&
            !std::ranges::contains(kAllowedHadamardKeys, std::string_view{e.key})) {
          return Bad(std::format("unsupported prism.hadamard metadata key: {}", e.key),
                     Rule::kUnsupported);
        }
      }
      const auto find_meta = [&](std::string_view key) -> const MetaValue* {
        const auto it = std::ranges::find(plan.source_.metadata, key, &MetaEntry::key);
        return it != plan.source_.metadata.end() ? &it->value : nullptr;
      };
      const auto get_int = [&](std::string_view key) -> std::optional<std::int64_t> {
        if (const auto* v = find_meta(key)) {
          if (const auto* i = std::get_if<std::int64_t>(v)) return *i;
        }
        return std::nullopt;
      };
      const auto get_opt_bool = [&](std::string_view key) -> std::expected<bool, Error> {
        const auto* v = find_meta(key);
        if (!v) return false;
        if (const auto* b = std::get_if<bool>(v)) return *b;
        return Bad(std::format("{} must be a boolean", key), Rule::kContainer);
      };
      const auto get_str = [&](std::string_view key) -> std::optional<std::string_view> {
        if (const auto* v = find_meta(key)) {
          if (const auto* s = std::get_if<std::string>(v)) return *s;
        }
        return std::nullopt;
      };
      const auto ver = get_int("prism.hadamard.version");
      if (!ver || (*ver != 1 && *ver != 2)) {
        return Bad("unsupported prism.hadamard.version", Rule::kUnsupported);
      }
      const auto tied_output = get_opt_bool("prism.hadamard.tied_output");
      if (!tied_output) return std::unexpected(tied_output.error());
      if ((*ver == 2) != *tied_output) {
        return Bad("prism.hadamard version 2 requires tied_output=true; version 1 forbids it",
                   Rule::kUnsupported);
      }
      const auto bs = get_int("prism.hadamard.block_size");
      if (!bs || *bs < 1 || *bs > 8192 || !std::has_single_bit(static_cast<std::uint64_t>(*bs))) {
        return Bad("invalid prism.hadamard.block_size", Rule::kUnsupported);
      }
      const auto transform = get_str("prism.hadamard.transform");
      if (!transform || *transform != "normalized-sylvester-walsh-hadamard") {
        return Bad("unsupported prism.hadamard.transform", Rule::kUnsupported);
      }
      const auto axis = get_str("prism.hadamard.axis");
      if (!axis || *axis != "input-last-dimension") {
        return Bad("unsupported prism.hadamard.axis", Rule::kUnsupported);
      }
      const auto sign_mode = get_str("prism.hadamard.sign_mode");
      if (!sign_mode || (*sign_mode != "identity" && *sign_mode != "explicit")) {
        return Bad("unsupported prism.hadamard.sign_mode", Rule::kUnsupported);
      }
      const auto gdn_v_grouped = get_opt_bool("prism.hadamard.gdn_v_grouped");
      if (!gdn_v_grouped) return std::unexpected(gdn_v_grouped.error());
      spec::Hadamard hd;
      hd.block_size = static_cast<std::uint32_t>(*bs);
      hd.gdn_v_grouped = *gdn_v_grouped;
      if (*sign_mode == "explicit") {
        const auto* sw_v = find_meta("prism.hadamard.sign_widths");
        const auto* sv_v = find_meta("prism.hadamard.sign_values");
        const auto* sw = sw_v ? std::get_if<std::vector<std::int64_t>>(sw_v) : nullptr;
        const auto* sv = sv_v ? std::get_if<std::vector<std::int64_t>>(sv_v) : nullptr;
        if (!sw || !sv || sw->empty()) {
          return Bad("prism.hadamard explicit sign_mode requires non-empty sign_widths/values",
                     Rule::kContainer);
        }
        std::size_t off = 0;
        std::set<std::uint64_t> seen_widths;
        for (const std::int64_t w_signed : *sw) {
          if (w_signed <= 0 || static_cast<std::uint64_t>(w_signed) % hd.block_size != 0 ||
              static_cast<std::size_t>(w_signed) > sv->size() - off) {
            return Bad("invalid prism.hadamard sign width", Rule::kContainer);
          }
          const auto w = static_cast<std::uint64_t>(w_signed);
          if (!seen_widths.insert(w).second) {
            return Bad("duplicate prism.hadamard sign width", Rule::kContainer);
          }
          std::vector<std::uint8_t> bits((w + 7U) / 8U, 0U);
          for (std::uint64_t i = 0; i < w; ++i) {
            const std::int64_t s = (*sv)[off + i];
            if (s != 1 && s != -1) {
              return Bad("prism.hadamard sign_values must be +/-1", Rule::kContainer);
            }
            if (s == -1) bits[i >> 3U] |= static_cast<std::uint8_t>(1U << (i & 7U));
          }
          off += static_cast<std::size_t>(w);
          hd.signs.push_back({.width = w, .bits = std::move(bits)});
        }
        if (off != sv->size()) {
          return Bad("prism.hadamard.sign_values length mismatch", Rule::kContainer);
        }
        std::ranges::sort(hd.signs, {}, &spec::HadamardSigns::width);
      } else if (find_meta("prism.hadamard.sign_widths") != nullptr ||
                 find_meta("prism.hadamard.sign_values") != nullptr) {
        return Bad("prism.hadamard identity sign_mode forbids sign_widths/sign_values",
                   Rule::kContainer);
      }
      const auto* wn_v = find_meta("prism.hadamard.weight_names");
      const auto* wn = wn_v ? std::get_if<std::vector<std::string>>(wn_v) : nullptr;
      if (!wn || wn->empty()) {
        return Bad("prism.hadamard.weight_names is empty", Rule::kContainer);
      }
      const auto find_canonical = [&](std::string_view name) -> const spec::SourceTensor* {
        const auto it = std::ranges::find(plan.canonical_.tensors, name, &spec::SourceTensor::name);
        return it != plan.canonical_.tensors.end() ? &*it : nullptr;
      };
      const auto check_tensor_width =
          [&](const spec::SourceTensor& t) -> std::expected<void, Error> {
        const std::uint64_t w = t.format.shape.ne[0];
        if (w == 0 || w % hd.block_size != 0) {
          return Bad("prism.hadamard block_size does not divide tensor input width",
                     Rule::kContainer);
        }
        if (!hd.signs.empty() &&
            !std::ranges::binary_search(hd.signs, w, {}, &spec::HadamardSigns::width)) {
          return Bad("prism.hadamard has no sign vector for folded tensor width", Rule::kContainer);
        }
        return {};
      };
      std::set<std::string> seen_weights;
      for (const std::string& wname : *wn) {
        if (!seen_weights.insert(wname).second) {
          return Bad("duplicate prism.hadamard weight_names entry", Rule::kContainer);
        }
        const auto* ct = find_canonical(wname);
        if (!ct) {
          return Bad("prism.hadamard weight_names references absent tensor", Rule::kContainer);
        }
        if (auto ok = check_tensor_width(*ct); !ok) return std::unexpected(ok.error());
        hd.weights.push_back(wname);
      }
      if (const auto* inv_v = find_meta("prism.hadamard.inverse_weight_names")) {
        const auto* inv = std::get_if<std::vector<std::string>>(inv_v);
        if (!inv) return Bad("invalid prism.hadamard.inverse_weight_names", Rule::kContainer);
        std::set<std::string> seen_inv;
        for (const std::string& iname : *inv) {
          if (seen_weights.contains(iname) || !seen_inv.insert(iname).second) {
            return Bad("duplicate prism.hadamard inverse_weight_names entry", Rule::kContainer);
          }
          const auto* ct = find_canonical(iname);
          if (!ct) {
            return Bad("prism.hadamard inverse_weight_names references absent tensor",
                       Rule::kContainer);
          }
          if (auto ok = check_tensor_width(*ct); !ok) return std::unexpected(ok.error());
          hd.inverse.push_back(iname);
        }
      }
      if (*tied_output) {
        if (find_canonical("output.weight") != nullptr ||
            !std::ranges::contains(hd.inverse, "token_embd.weight")) {
          return Bad(
              "prism.hadamard.tied_output requires absent output.weight and latent "
              "token_embd.weight",
              Rule::kContainer);
        }
        hd.weights.emplace_back("token_embd.weight");
      }
      std::ranges::sort(hd.weights);
      std::ranges::sort(hd.inverse);
      hadamard = std::move(hd);
    }
    std::optional<spec::ResolvedMapping> target_resolved;
    const spec::Mapping* target_mapping = drafter ? target->mapping : nullptr;
    if (drafter && !target_mapping->dialects.empty()) {
      auto selected = spec::ResolveSourceMapping(*target_mapping, target->source.architecture,
                                                 target->source.container);
      if (!selected) return Bad("target has an invalid source dialect");
      target_resolved.emplace(std::move(*selected));
      target_mapping = &target_resolved->mapping;
    }
    auto model = drafter ? spec::ComposeDrafter(target->model, *target_mapping, table,
                                                plan.canonical_, plan.values_)
                         : spec::Synthesize(table, plan.canonical_, plan.values_);
    if (!model) {
      return Failure(Error{.rule = Rule::kContainer,
                           .reason = "source does not satisfy the architecture mapping",
                           .detail = ErrorDetail(std::move(model.error()))});
    }
    if (!drafter) {
      model->stages.front().sampling = sampling;
      if (hadamard) model->stages.front().hadamard = *hadamard;
    }
    return std::move(*model);
  };
  const auto validate = [&](const spec::ModelSpec& model) -> std::expected<void, Error> {
    const std::array<std::span<const spec::SourceTensor>, 2> tables{
        drafter ? std::span(target->source.tensors) : std::span(plan.canonical_.tensors),
        plan.canonical_.tensors};
    auto valid =
        drafter ? components::ValidateSpec(model, tables, components::ValidationPurpose::kImport)
                : components::ValidateSpec(model, plan.canonical_.tensors,
                                           components::ValidationPurpose::kImport);
    if (!valid) {
      return Failure(Error{.rule = Rule::kContainer,
                           .reason = "normalized tensors do not satisfy their components",
                           .detail = ErrorDetail(std::move(valid.error()))});
    }
    return {};
  };
  auto model = synthesize();
  if (!model) return std::unexpected(model.error());
  if (!assembled)
    if (auto valid = validate(*model); !valid) return std::unexpected(valid.error());
  plan.spec_ = std::move(*model);
  const auto own_stage = [&]() -> const spec::Stage& {
    return *std::ranges::find(plan.spec_.stages, table.role, &spec::Stage::role);
  };
  const bool has_imported_folds = std::ranges::any_of(table.folds, [&](const spec::FoldRule& f) {
    return f.imported && f.container == plan.canonical_.container;
  });
  if (has_imported_folds || assembled || options.transcode.has_value()) {
    std::vector<TensorAssembly> outputs;
    // When `!assembled`, multi-part tensors (e.g. non-indexed EXL3 trellis matrices)
    // share one TensorAssembly grouped by WeightName while single-part kData tensors
    // map 1:1 to their canonical tensor index.
    std::vector<std::size_t> canonical_of_output;
    std::vector<NormalizedPartBinding> output_of_canonical;
    if (assembled) {
      outputs = std::move(assembled->outputs);
    } else {
      outputs.reserve(plan.canonical_.tensors.size());
      canonical_of_output.reserve(plan.canonical_.tensors.size());
      output_of_canonical.reserve(plan.canonical_.tensors.size());
      std::map<std::string, std::uint32_t, std::less<>> grouped_output;
      for (std::size_t ci = 0; ci < plan.canonical_.tensors.size(); ++ci) {
        const auto& t = plan.canonical_.tensors[ci];
        if (t.part == format::PartRole::kData) {
          const auto oi = static_cast<std::uint32_t>(outputs.size());
          outputs.push_back({.name = t.name,
                             .format = t.format,
                             .parts = {{.part = t.part,
                                        .kind = PartAssemblyKind::kCopy,
                                        .sources = {plan.routes_[ci].source_tensor}}}});
          canonical_of_output.push_back(ci);
          output_of_canonical.push_back({oi, t.part});
        } else {
          const std::string weight_name = WeightName(t.name, t.part);
          auto [it, inserted] =
              grouped_output.emplace(weight_name, static_cast<std::uint32_t>(outputs.size()));
          if (inserted) {
            outputs.push_back({.name = weight_name, .format = t.format});
            canonical_of_output.push_back(std::numeric_limits<std::size_t>::max());
          }
          outputs[it->second].parts.push_back({.part = t.part,
                                               .kind = PartAssemblyKind::kCopy,
                                               .sources = {plan.routes_[ci].source_tensor}});
          output_of_canonical.push_back({it->second, t.part});
        }
      }
    }
    // The imported folds a component's head ordering realizes (the others
    // are derived parameters, below).
    for (const auto& f : table.folds) {
      if (!assembled || !f.imported || f.container != input.container) continue;
      auto ordered = OrderHeads(own_stage(), f.fold, outputs);
      if (!ordered) return std::unexpected(ordered.error());
      if (!ordered->empty()) {
        plan.canonical_.folds.emplace_back(f.fold);
        plan.planned_folds_.push_back({std::string(f.fold), std::move(*ordered)});
      }
    }
    if (assembled && input.container == "exl3") {
      auto trimmed = TrimPaddedExl3Parameters(own_stage(), outputs);
      if (!trimmed) return std::unexpected(trimmed.error());
    }
    auto applied = FoldDerivedParameters(own_stage(), outputs);
    if (!applied) return std::unexpected(applied.error());
    // Small parameters in an encoding their roles do not declare, widened
    // to F32 once here (D-108's small folds), never at every step.
    auto widened = WidenUndeclaredParameters(own_stage(), plan.source_.tensors, outputs);
    if (!widened) return std::unexpected(widened.error());
    // Opt-in lossy transcode (D-108 Clause 4): quantize eligible 2D float
    // linear projection weights to Q4_K or Q4_0.
    std::vector<std::uint32_t> transcoded;
    if (options.transcode) {
      auto tc =
          TranscodeLinearWeights(own_stage(), plan.source_.tensors, *options.transcode, outputs);
      if (!tc) return std::unexpected(tc.error());
      transcoded = std::move(*tc);
      plan.has_options_ = true;
      const std::string_view tc_name = format::Info(*options.transcode).name;
      if (plan.options_.empty()) {
        plan.options_ = "{\"transcode\":";
        json::AppendQuoted(tc_name, plan.options_);
        plan.options_ += '}';
      } else {
        // Append before the closing '}' (canonical key order: "transcode" >
        // "draft_head_sha256").
        plan.options_.pop_back();
        plan.options_ += ",\"transcode\":";
        json::AppendQuoted(tc_name, plan.options_);
        plan.options_ += '}';
      }
    }
    // A merged kv_b a component's role splits (kv_b_split.h): the split
    // roles' tensors are the rule's own names for the same layer.
    if (assembled) {
      auto split = SplitMergedKvB(
          own_stage(), plan.source_.tensors,
          [&](std::string_view merged, std::string_view role) -> std::optional<std::string> {
            const spec::TensorRule* from = nullptr;
            for (const auto& r : table.tensors)
              if (!r.experts && nd::Match(r.pattern, merged, cost->layers)) {
                from = &r;
                break;
              }
            if (from == nullptr) return std::nullopt;
            const auto layer = nd::Match(from->pattern, merged, cost->layers)->digits;
            for (const auto& r : table.tensors) {
              if (r.role != role || r.slot != from->slot || r.part != from->part) continue;
              std::string name(r.pattern);
              const auto at = name.find(spec::kLayerField);
              if (at != std::string::npos) name.replace(at, spec::kLayerField.size(), layer);
              return name;
            }
            return std::nullopt;
          },
          outputs);
      if (!split) return std::unexpected(split.error());
      if (!split->empty()) {
        plan.canonical_.folds.emplace_back("mla.kv_b_split");
        plan.planned_folds_.push_back({"mla.kv_b_split", std::move(*split)});
      }
    }
    if (!assembled) {
      for (const std::uint32_t oi : *widened) {
        if (oi >= canonical_of_output.size() ||
            canonical_of_output[oi] >= plan.canonical_.tensors.size())
          return Bad("widened output has no canonical tensor", Rule::kConfig);
        const std::size_t ci = canonical_of_output[oi];
        plan.canonical_.tensors[ci].format = outputs[oi].format;
        const auto parts = format::PartsOf(outputs[oi].format);
        plan.routes_[ci].readable = parts->Find(plan.canonical_.tensors[ci].part)->readable;
      }
      for (const std::uint32_t oi : transcoded) {
        if (oi >= canonical_of_output.size() ||
            canonical_of_output[oi] >= plan.canonical_.tensors.size())
          return Bad("transcoded output has no canonical tensor", Rule::kConfig);
        const std::size_t ci = canonical_of_output[oi];
        plan.canonical_.tensors[ci].format = outputs[oi].format;
        const auto parts = format::PartsOf(outputs[oi].format);
        plan.routes_[ci].readable = parts->Find(plan.canonical_.tensors[ci].part)->readable;
      }
    }
    if (!applied->empty() || !widened->empty() || !transcoded.empty() || assembled) {
      for (auto& a : *applied) {
        if (!assembled)
          for (const std::uint32_t oi : a.outputs) {
            if (oi >= canonical_of_output.size() ||
                canonical_of_output[oi] >= plan.canonical_.tensors.size())
              return Bad("folded output has no canonical tensor", Rule::kConfig);
            const std::size_t ci = canonical_of_output[oi];
            plan.canonical_.tensors[ci].format = outputs[oi].format;
            const auto parts = format::PartsOf(outputs[oi].format);
            plan.routes_[ci].readable = parts->Find(plan.canonical_.tensors[ci].part)->readable;
          }
        plan.canonical_.folds.push_back(a.fold);
        plan.planned_folds_.push_back({std::move(a.fold), std::move(a.outputs)});
      }
      if (assembled) {
        CanonicalParts(outputs, plan.canonical_, plan.bindings_);
        add_ids();
      }
      std::ranges::sort(plan.canonical_.folds);
      auto folded_spec = synthesize();
      if (!folded_spec) return std::unexpected(folded_spec.error());
      if (auto valid = validate(*folded_spec); !valid) return std::unexpected(valid.error());
      plan.spec_ = std::move(*folded_spec);
      std::vector<SourceDisposition> dispositions(
          plan.source_.tensors.size(), SourceDisposition{SourceDispositionKind::kAuxiliary, 1U});
      if (assembled) dispositions = assembled->dispositions;
      for (const auto& route : plan.routes_)
        dispositions[route.source_tensor] = {SourceDispositionKind::kRouted, 0U};
      auto indexed_cost = IndexedPartPlan::Bound(plan.source_, outputs);
      if (!indexed_cost) return std::unexpected(indexed_cost.error());
      if (indexed_cost->metadata_bytes > limits.metadata_bytes ||
          indexed_cost->work_units > limits.work_units)
        return Bad("normalization reservation is insufficient", ItemKind::kNone, kNoItem,
                   Rule::kBounds);
      auto parts =
          IndexedPartPlan::Make(std::move(plan.source_), outputs, dispositions, *indexed_cost);
      if (!parts) return std::unexpected(parts.error());
      plan.parts_.emplace(std::move(*parts));
      if (!assembled) plan.bindings_ = std::move(output_of_canonical);
    }
  }
  for (auto& g :
       spec::PolicyGates(table, plan.spec_, plan.canonical_.container, plan.source_.architecture)) {
    if (std::ranges::none_of(plan.values_, [&](const auto& v) { return v.key == g.key; }))
      plan.values_.push_back(std::move(g));
  }
  plan.folds_.reserve(table.folds.size());
  for (const auto& fold : table.folds)
    if (!fold.imported && fold.container == plan.canonical_.container)
      plan.folds_.push_back({std::string(fold.fold), std::string(fold.container)});
  return plan;
}

std::expected<NormalizedPlan, Error> Build(const Checkpoint& source, const spec::Mapping& table,
                                           NormalizationLimits limits,
                                           const NormalizationTarget* target,
                                           NormalizeOptions options) {
  if (table.role == spec::StageRole::kDrafter && !target)
    return Bad("drafter import requires --target TARGET_ID in the selected store",
               Rule::kUnsupported);
  const auto cost =
      Bound(source, table,
            {options.component, options.draft_head ? options.draft_head->ids.size() : 0,
             options.transcode});
  if (!cost) return std::unexpected(cost.error());
  if (cost->metadata_bytes > limits.metadata_bytes || cost->work_units > limits.work_units)
    return Bad("normalization reservation is insufficient", ItemKind::kNone, kNoItem,
               Rule::kBounds);
  if (target != nullptr && table.role != spec::StageRole::kDrafter)
    return Bad("--target applies only to a drafter import", ItemKind::kNone, kNoItem,
               Rule::kUnsupported);
  Checkpoint copy = source;
  return Build(std::move(copy), table, limits, target, std::move(options));
}

}  // namespace normalization_detail

std::expected<void, Error> ValidateTarget(const NormalizationTarget& target,
                                          const spec::Mapping& drafter) {
  if (!drafter.draft || target.mapping == nullptr ||
      target.mapping != spec::FindMapping(target.source.architecture, target.source.container) ||
      target.mapping->role != spec::StageRole::kTarget ||
      !drafter.draft->SupportsTarget(target.mapping->architecture) ||
      target.model.stages.size() != 1 ||
      target.model.stages.front().role != spec::StageRole::kTarget ||
      target.model.stages.front().artifact != 0)
    return Bad("drafter target architecture/container/spec is inconsistent", ItemKind::kNone,
               kNoItem, Rule::kUnsupported);
  if (auto valid = components::ValidateSpec(target.model, target.source.tensors,
                                            components::ValidationPurpose::kImport);
      !valid)
    return Bad("drafter target spec does not satisfy its components");
  return {};
}

std::expected<DraftHeadList, Error> ReadDraftHeadList(const std::filesystem::path& path,
                                                      std::uint32_t vocab) {
  if (vocab == 0 || vocab > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()))
    return Bad("invalid draft head vocabulary", Rule::kBounds);
  const auto name = path.filename().string();
  if (name.empty() || name.size() > 255 || name == "." || name == ".." ||
      !std::ranges::all_of(name, [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
               c == '_' || c == '.' || c == '-';
      }))
    return Bad("the draft head list's file name is outside the artifact vocabulary",
               Rule::kUnsupported);
  auto opened = OpenCheckpointFile(path, 0);
  if (!opened) return std::unexpected(opened.error());
  auto text = ReadDocument(*opened, 12ULL * vocab, 0);
  if (!text) return std::unexpected(text.error());
  if (text->empty()) return Bad("the draft head list is empty");
  DraftHeadList out;
  std::string_view rest = *text;
  if (rest.ends_with('\n')) rest.remove_suffix(1);
  while (true) {
    const auto end = rest.find('\n');
    auto line = rest.substr(0, end);
    if (line.ends_with('\r')) line.remove_suffix(1);
    std::uint64_t id = 0;
    const auto parsed = std::from_chars(line.data(), line.data() + line.size(), id);
    if (line.empty() || line.size() > 10 || parsed.ec != std::errc{} ||
        parsed.ptr != line.data() + line.size() ||
        !std::ranges::all_of(line, [](char c) { return c >= '0' && c <= '9'; }))
      return Bad("the draft head list needs one decimal token ID a line");
    if (id >= vocab) return Bad("a draft head token ID is outside the vocabulary");
    if (!out.ids.empty() && std::cmp_greater_equal(out.ids.back(), id))
      return Bad("draft head token IDs must be strictly ascending");
    if (out.ids.size() == vocab) return Bad("the draft head list has more IDs than the vocabulary");
    out.ids.push_back(static_cast<std::int32_t>(id));
    if (end == std::string_view::npos) break;
    rest.remove_prefix(end + 1);
  }
  out.file = {.name = name,
              .path = opened->path,
              .bytes = opened->bytes,
              .device = opened->device,
              .inode = opened->inode,
              .parsed = {opened->bytes, base::Sha256().Update(*text).Finish()}};
  return out;
}

std::expected<NormalizationCost, Error> NormalizationBound(const Checkpoint& source,
                                                           NormalizeBoundOptions options) {
  const auto* mapping = FindImportMapping(source.container, source.architecture, options.component);
  if (!mapping) return Bad("no complete normalization table for this source", Rule::kUnsupported);
  return nd::Bound(source, *mapping, options);
}

std::expected<NormalizedPlan, Error> Normalize(Checkpoint&& source, NormalizationLimits limits,
                                               const NormalizationTarget* target,
                                               NormalizeOptions options) {
  const auto* mapping = FindImportMapping(source.container, source.architecture, options.component);
  if (!mapping) return Bad("no complete normalization table for this source", Rule::kUnsupported);
  return nd::Build(std::move(source), *mapping, limits, target, std::move(options));
}

std::expected<NormalizedPlan, Error> Normalize(const Checkpoint& source, NormalizationLimits limits,
                                               const NormalizationTarget* target,
                                               NormalizeOptions options) {
  const auto* mapping = FindImportMapping(source.container, source.architecture, options.component);
  if (!mapping) return Bad("no complete normalization table for this source", Rule::kUnsupported);
  return nd::Build(source, *mapping, limits, target, std::move(options));
}

std::expected<SourceCopyCursor, Error> NormalizedPlan::CursorFor(std::size_t output) const {
  if (output >= routes_.size()) return Bad("copy output index is outside the plan");
  return SourceCopyCursor(routes_[output].extent);
}
std::expected<std::optional<SourceCopy>, Error> SourceCopyCursor::Next(std::uint64_t maximum) {
  if (maximum == 0) return Bad("copy chunk maximum is zero");
  if (next_ == extent_.bytes) return std::optional<SourceCopy>{};
  const auto count =
      std::min({maximum, extent_.bytes - next_,
                static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())});
  const SourceCopy copy{extent_.file, extent_.offset + next_, next_, count};
  next_ += count;
  return std::optional(copy);
}
}  // namespace llmp::import
