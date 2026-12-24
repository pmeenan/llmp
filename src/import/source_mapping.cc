// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "import/source_mapping.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <string>
#include <string_view>

#include "spec/mapping.h"
#include "spec/stage_recipe.h"

namespace llmp::import {
namespace nd = normalization_detail;
namespace {
using ErrorResult = std::unexpected<Error>;
ErrorResult Invalid() {
  return ErrorResult(Error{.rule = Rule::kUnsupported,
                           .reason = "invalid or unsupported source normalization table"});
}

bool SameShape(std::string_view a, std::string_view b) {
  return (!a.contains(spec::kLayerField)) == (!b.contains(spec::kLayerField));
}
std::string_view ConcreteSecondary(std::string_view pattern,
                                   std::array<char, spec::kMaxText>& buf) {
  for (const std::string_view field : {spec::kExpertField, spec::kShardField}) {
    const auto at = pattern.find(field);
    if (at == std::string_view::npos) continue;
    auto* end = std::ranges::copy(pattern.substr(0, at), buf.begin()).out;
    *end++ = '0';
    end = std::copy(pattern.begin() + static_cast<std::ptrdiff_t>(at + field.size()), pattern.end(),
                    end);
    return {buf.data(), static_cast<std::size_t>(end - buf.data())};
  }
  return pattern;
}
std::string_view TailAfterFields(std::string_view pattern) {
  std::size_t pos = 0;
  for (const std::string_view field : {spec::kLayerField, spec::kExpertField, spec::kShardField}) {
    if (const auto at = pattern.find(field); at != std::string_view::npos) {
      pos = std::max(pos, at + field.size());
    }
  }
  return pattern.substr(pos);
}
// Bounded finite pattern language: at most 1024 decimal layer values. Prefix
// and suffix rejection makes unrelated compiled rules constant-time.
bool OverlapOneWay(std::string_view a, std::string_view b) {
  if (a == b) return true;
  std::array<char, spec::kMaxText> sec_buf{};
  const auto at = a.find(spec::kLayerField);
  const auto bt = b.find(spec::kLayerField);
  if (at == std::string_view::npos)
    return nd::Match(b, ConcreteSecondary(a, sec_buf), nd::kLayerLimit).has_value();
  if (bt == std::string_view::npos)
    return nd::Match(a, ConcreteSecondary(b, sec_buf), nd::kLayerLimit).has_value();
  const auto ap = a.substr(0, at);
  const auto bp = b.substr(0, bt);
  const auto as = a.substr(at + spec::kLayerField.size());
  const auto atail = TailAfterFields(a);
  const auto btail = TailAfterFields(b);
  if ((!ap.starts_with(bp) && !bp.starts_with(ap)) ||
      (!atail.ends_with(btail) && !btail.ends_with(atail)))
    return false;
  const auto as_concrete = ConcreteSecondary(as, sec_buf);
  std::array<char, spec::kMaxText> text{};
  for (std::uint32_t layer = 0; layer < nd::kLayerLimit; ++layer) {
    auto* end = std::ranges::copy(ap, text.begin()).out;
    end = std::to_chars(end, text.data() + text.size(), layer).ptr;
    end = std::ranges::copy(as_concrete, end).out;
    if (nd::Match(b, {text.data(), static_cast<std::size_t>(end - text.data())}, nd::kLayerLimit))
      return true;
  }
  return false;
}
bool Overlap(std::string_view a, std::string_view b) {
  return OverlapOneWay(a, b) || OverlapOneWay(b, a);
}
bool Structural(std::string_view key) {
  return key == "general.architecture" || key == "general.alignment" || key == "split.no" ||
         key == "split.count" || key == "split.tensors.count" || key == "model_type";
}
bool IsName(std::string_view s) {
  return !s.empty() && s.size() <= spec::kMaxText && (s.front() >= 'a' && s.front() <= 'z') &&
         std::ranges::all_of(s, [](char c) {
           return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
         });
}

}  // namespace

const spec::Mapping* FindImportMapping(std::string_view container, std::string_view architecture,
                                       std::string_view component) {
  if (component.empty()) return spec::FindMapping(architecture, container);
  const spec::Mapping* found = nullptr;
  for (const auto* mapping : spec::Mappings()) {
    const bool drafter = mapping->stage_recipe == nullptr &&
                         mapping->role == spec::StageRole::kDrafter && mapping->stage == component;
    const bool spatial = mapping->stage_recipe != nullptr && mapping->stage == component;
    if (!spec::SupportsSource(*mapping, architecture, container) || (!drafter && !spatial))
      continue;
    if (found) return nullptr;
    found = mapping;
  }
  return found;
}

namespace normalization_detail {
std::uint8_t KeyTypes(const spec::Mapping& m, std::string_view key, bool allow_unprefixed) {
  std::uint8_t types = 0;
  bool seen = false;
  const auto add = [&](std::uint8_t allowed) {
    types = seen ? static_cast<std::uint8_t>(types & allowed) : allowed;
    seen = true;
  };
  const auto matches = [&](std::string_view rule_key) {
    return !rule_key.empty() && (allow_unprefixed ? spec::MatchesCanonicalKey(m, rule_key, key)
                                                  : spec::IsCanonicalKey(m, rule_key, key));
  };
  if (m.draft && (matches(m.draft->depth_key) || matches(m.draft->fill_key))) add(kInteger);
  if (m.draft && matches(m.draft->sample_from_anchor_key)) add(kFlag);
  if (matches(m.layer_count_key)) add(kInteger);
  if (matches(m.source_layers_key)) add(kInteger);
  if (matches(m.trailing_layers_key)) add(kInteger);
  if (matches(m.schedule.loop_start_key) || matches(m.schedule.loop_end_key) ||
      matches(m.schedule.passes_key))
    add(kInteger);
  if (matches(m.schedule.visits_key)) add(kIntegers);
  if (matches(m.context_key)) add(kInteger);
  if (matches(m.softcap_key)) add(kInteger | kReal);
  if (matches(m.layer_type_key)) add(kIntegers | kText);
  if (matches(m.layer_type_interval_key)) add(kInteger);
  if (matches(m.layer_flags_key)) add(kIntegers);
  for (const auto& rule : m.layer_values) {
    if (matches(rule.key)) add(kIntegers | kReals);
    if (matches(rule.equals_key)) add(kInteger | kReal);
  }
  for (const auto& rule : m.params) {
    if (!key.empty() && (matches(rule.numerator_key) || matches(rule.divisor_key))) {
      add(kInteger | kReal);
    }
    // A gate compares its key's string or integer (spec::ParamRule::when_key):
    // the key is selected, so a present gate key is never read as absent.
    if (!key.empty() && matches(rule.when_key)) add(rule.when_int ? kInteger : kText);
    if (!matches(rule.key)) continue;
    switch (rule.type) {
      case spec::ValueType::kInt:
        if (rule.transform == spec::Transform::kListSize) {
          add(kIntegers);
        } else {
          add(rule.per_layer ? kInteger | kIntegers : kInteger);
        }
        break;
      case spec::ValueType::kReal:
        add(rule.per_layer ? kInteger | kReal | kReals : kInteger | kReal);
        break;
      case spec::ValueType::kBool:
        if (!rule.flag_text.empty())
          add(kText | kFlag);
        else
          add(!rule.value.text.empty() ? kText : kFlag);
        break;
      case spec::ValueType::kString:
        add(kText);
        break;
      case spec::ValueType::kInts:
        add(kIntegers);
        break;
    }
  }
  for (const auto& slot : m.slots)
    if (matches(slot.layers_key) || matches(slot.layers_alias)) add(kIntegers);
  for (const auto& read : m.reads)
    if (matches(read.layers_key)) add(kIntegers);
  for (const auto& rule : m.slots)
    if (matches(rule.gate) || matches(rule.count_key)) add(kInteger | kIntegers);
  if (matches("moe_layer_freq")) add(kIntegers);
  for (const auto& rule : m.policies)
    if (matches(rule.gate)) add(kInteger);
  for (const auto& requirement : m.requirements)
    if (!seen && matches(requirement.key)) add(requirement.boolean ? kFlag : kInteger | kReal);
  for (const auto& list : m.lists) {
    if (!seen && matches(list.key)) add(kIntegers);
    if (matches(list.sections_of)) add(kInteger);
    if (matches(list.sections_multiplier_key)) add(kInteger | kReal);
  }
  return types;
}

// Whether a selected key stated as JSON null reads as absent: only when no
// value can stand in for it, so a null can only leave a gated slot out or
// refuse as missing, never select a value in its place. Each parameter rule
// reading it must be required and the only rule of its parameter (no
// default, other key or component default a null would silently select:
// `rope_theta: null` is not the mapping's default base, nor
// `partial_rotary_factor: null` a full rotation); a requirement reading it
// (absence passes as the required value), a list, a count or a layer table
// keeps a null refused. A gate's key (a slot's, a policy's or a rule's
// `when_key`), the layer count (required) and the softcap key read null as
// absent. A null with a reviewed meaning beyond this is the mapping's
// `null_semantics`.
bool NullMeansAbsent(const spec::Mapping& m, std::string_view key, bool allow_unprefixed) {
  const auto matches = [&](std::string_view rule_key) {
    return !rule_key.empty() && (allow_unprefixed ? spec::MatchesCanonicalKey(m, rule_key, key)
                                                  : spec::IsCanonicalKey(m, rule_key, key));
  };
  if ((m.draft && (matches(m.draft->depth_key) || matches(m.draft->fill_key))) ||
      matches(m.context_key) || matches(m.layer_type_key) || matches(m.layer_type_interval_key) ||
      matches(m.layer_flags_key) || matches(m.schedule.loop_start_key) ||
      matches(m.schedule.loop_end_key) || matches(m.schedule.passes_key) ||
      matches(m.schedule.visits_key))
    return false;
  const auto overlap = [](std::string_view a, std::string_view b) {
    return a.empty() || b.empty() || std::ranges::any_of(a, [&](char c) { return b.contains(c); });
  };
  for (const auto& rule : m.params) {
    if (!matches(rule.key) && !matches(rule.numerator_key) && !matches(rule.divisor_key)) continue;
    if (rule.slot.empty() || rule.optional) return false;
    for (const auto& other : m.params)
      if (&other != &rule && other.slot == rule.slot && other.param == rule.param &&
          overlap(other.layer_types, rule.layer_types))
        return false;
  }
  for (const auto& slot : m.slots)
    if (matches(slot.layers_key) || matches(slot.layers_alias) || matches(slot.count_key))
      return false;
  for (const auto& read : m.reads)
    if (matches(read.layers_key)) return false;
  for (const auto& requirement : m.requirements)
    if (matches(requirement.key)) return false;
  return std::ranges::none_of(m.lists, [&](const auto& list) {
    return matches(list.key) || matches(list.sections_of) || matches(list.sections_multiplier_key);
  });
}

bool Pattern(std::string_view pattern) {
  if (pattern.empty() || pattern.size() > spec::kMaxText - 4) return false;
  const auto at_layer = pattern.find(spec::kLayerField);
  const auto at_expert = pattern.find(spec::kExpertField);
  const auto at_shard = pattern.find(spec::kShardField);
  if (at_expert != std::string_view::npos && at_shard != std::string_view::npos) return false;
  const auto at_idx = at_expert != std::string_view::npos ? at_expert : at_shard;
  const auto idx_field =
      at_expert != std::string_view::npos ? spec::kExpertField : spec::kShardField;
  if (at_layer == std::string_view::npos && at_idx == std::string_view::npos)
    return spec::IsSourceKey(pattern);
  if (at_layer != std::string_view::npos &&
      pattern.find(spec::kLayerField, at_layer + spec::kLayerField.size()) !=
          std::string_view::npos)
    return false;
  if (at_idx != std::string_view::npos &&
      pattern.find(idx_field, at_idx + idx_field.size()) != std::string_view::npos)
    return false;
  if (at_layer != std::string_view::npos && at_idx != std::string_view::npos &&
      at_layer + spec::kLayerField.size() >= at_idx)
    return false;
  // IsSourceKey excludes braces; inspect the literal pieces directly.
  for (std::size_t i = 0; i < pattern.size(); ++i) {
    if (i == at_layer) {
      i += spec::kLayerField.size() - 1;
      continue;
    }
    if (i == at_idx) {
      i += idx_field.size() - 1;
      continue;
    }
    const char c = pattern[i];
    if (c <= 32 || c >= 127 || c == '"' || c == '\\' || c == '{' || c == '}') return false;
  }
  return true;
}

std::optional<NameMatch> Match(std::string_view pattern, std::string_view name,
                               std::uint32_t layers) {
  const auto parse_digits = [](std::string_view digits,
                               std::uint32_t limit) -> std::optional<std::uint32_t> {
    if (digits.empty() || digits.size() > 4 || (digits.size() > 1 && digits.front() == '0'))
      return std::nullopt;
    std::uint32_t val = 0;
    const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), val);
    if (parsed.ec != std::errc{} || parsed.ptr != digits.data() + digits.size() || val >= limit)
      return std::nullopt;
    return val;
  };
  const auto at_layer = pattern.find(spec::kLayerField);
  const auto at_expert = pattern.find(spec::kExpertField);
  const auto at_shard = pattern.find(spec::kShardField);
  const bool is_expert = at_expert != std::string_view::npos;
  const auto at_idx = is_expert ? at_expert : at_shard;
  const auto idx_field = is_expert ? spec::kExpertField : spec::kShardField;
  if (at_layer == std::string_view::npos && at_idx == std::string_view::npos)
    return name == pattern ? std::optional<NameMatch>(NameMatch{}) : std::nullopt;
  if (at_idx == std::string_view::npos) {
    const auto prefix = pattern.substr(0, at_layer);
    const auto suffix = pattern.substr(at_layer + spec::kLayerField.size());
    if (name.size() <= prefix.size() + suffix.size() || !name.starts_with(prefix) ||
        !name.ends_with(suffix))
      return std::nullopt;
    const auto digits = name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
    if (!parse_digits(digits, layers)) return std::nullopt;
    return NameMatch{digits};
  }
  if (at_layer == std::string_view::npos) {
    const auto prefix = pattern.substr(0, at_idx);
    const auto suffix = pattern.substr(at_idx + idx_field.size());
    if (name.size() <= prefix.size() + suffix.size() || !name.starts_with(prefix) ||
        !name.ends_with(suffix))
      return std::nullopt;
    const auto idx_digits = name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
    const auto idx = parse_digits(idx_digits, kLayerLimit);
    if (!idx) return std::nullopt;
    return NameMatch{
        .index_digits = idx_digits, .index = idx, .is_expert = is_expert, .is_shard = !is_expert};
  }
  if (at_layer + spec::kLayerField.size() >= at_idx) return std::nullopt;
  const auto prefix = pattern.substr(0, at_layer);
  const auto middle = pattern.substr(at_layer + spec::kLayerField.size(),
                                     at_idx - (at_layer + spec::kLayerField.size()));
  const auto suffix = pattern.substr(at_idx + idx_field.size());
  if (name.size() < prefix.size() + middle.size() + suffix.size() + 2 ||
      !name.starts_with(prefix) || !name.ends_with(suffix))
    return std::nullopt;
  const auto inner = name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
  const auto mid_pos = inner.find(middle);
  if (mid_pos == std::string_view::npos) return std::nullopt;
  const auto layer_digits = inner.substr(0, mid_pos);
  const auto idx_digits = inner.substr(mid_pos + middle.size());
  const auto layer = parse_digits(layer_digits, layers);
  const auto idx = parse_digits(idx_digits, kLayerLimit);
  if (!layer || !idx) return std::nullopt;
  return NameMatch{.digits = layer_digits,
                   .index_digits = idx_digits,
                   .index = idx,
                   .is_expert = is_expert,
                   .is_shard = !is_expert};
}
}  // namespace normalization_detail

bool IgnoredTensor(std::span<const std::string_view> tensors,
                   std::span<const std::string_view> prefixes, std::string_view name,
                   std::uint32_t layers) {
  return std::ranges::any_of(prefixes, [&](std::string_view p) { return name.starts_with(p); }) ||
         std::ranges::any_of(tensors, [&](std::string_view pattern) {
           return normalization_detail::Match(pattern, name, layers).has_value();
         });
}

std::expected<void, Error> ValidateImportMapping(const spec::Mapping& table,
                                                 std::string_view container) {
  if (!table.dialects.empty()) {
    if (!spec::ValidateMapping(table)) return Invalid();
    bool found = false;
    for (const auto& dialect : table.dialects) {
      if (dialect.container != container) continue;
      auto selected = spec::ResolveSourceMapping(table, dialect.architecture, container);
      if (!selected) return Invalid();
      if (auto valid = ValidateImportMapping(selected->mapping, container); !valid) return valid;
      found = true;
    }
    return found ? std::expected<void, Error>{} : Invalid();
  }
  // Trailing NextN layers are a GGUF convention (llama.cpp stores the head as
  // `blk.<n>` after the trunk); no other container states them that way.
  if (!table.trailing_layers_key.empty() &&
      (container != "gguf" || table.containers.empty() ||
       !std::ranges::all_of(table.containers, [](std::string_view c) { return c == "gguf"; })))
    return Invalid();
  if (table.stage_recipe != nullptr) {
    if ((container != "gguf" && container != "safetensors" && container != "mlx" &&
         container != "exl3" && container != "fitq" && container != "pytorch_zip") ||
        !std::ranges::contains(table.containers, container) || !spec::ValidateMapping(table) ||
        !table.slots.empty() || !table.tensors.empty() || !table.params.empty() ||
        !table.tensor_aliases.empty() || !table.key_aliases.empty() ||
        !table.requirements.empty() || !table.lists.empty() || !table.semantic_tensors.empty() ||
        !table.shapes.empty() || !table.row_indices.empty() || !table.tensor_presence.empty() ||
        !table.policies.empty() || !table.reads.empty() || table.draft != nullptr ||
        table.companion != nullptr || table.pipeline != spec::PipelineKind::kImage ||
        table.role != table.stage_recipe->role || table.stage != table.stage_recipe->name ||
        table.ignored_tensor_prefixes.size() > 16)
      return Invalid();
    for (const auto pattern : table.ignored_tensors)
      if (!nd::Pattern(pattern)) return Invalid();
    return {};
  }
  if ((container != "gguf" && container != "exl3" && container != "fitq" &&
       container != "safetensors" && container != "mlx" && container != "tfq6") ||
      table.version == 0 || !std::ranges::contains(table.containers, container) ||
      table.tensor_aliases.size() > nd::kRuleLimit || table.key_aliases.size() > nd::kRuleLimit ||
      table.auxiliary.size() > nd::kRuleLimit || table.requirements.size() > 16 ||
      table.ignored_tensor_prefixes.size() > 8 || table.tensor_presence.size() > 8 ||
      ((container == "exl3" || container == "fitq" || container == "safetensors" ||
        container == "mlx" || container == "tfq6") &&
       table.auxiliary.empty()))
    return Invalid();
  const auto& m = table;
  if (!spec::ValidateMapping(m)) return Invalid();
  const auto tensor = [&](std::string_view name) {
    return nd::Pattern(name) && std::ranges::any_of(m.tensors, [&](const auto& rule) {
             return !rule.target && rule.pattern == name;
           });
  };
  // This retained declaration is not an ingress whitelist; readers and the
  // format/part validators determine encoding support. Registered lists are empty.
  for (const auto encoding : m.encodings)
    if (!std::ranges::contains(format::Encodings(), encoding, &format::EncodingInfo::id))
      return Invalid();
  for (const auto& rule : m.tensor_presence)
    if (!spec::IsSourceKey(rule.flag) || !tensor(rule.tensor) || (rule.exact && rule.when))
      return Invalid();
  for (const auto& rule : m.shapes)
    if (!tensor(rule.name) || rule.shape.empty() || rule.shape.size() > format::kMaxDims ||
        std::ranges::contains(rule.shape, std::uint64_t{0}))
      return Invalid();
  for (const auto& rule : m.row_indices)
    if (!tensor(rule.tensor) || (nd::KeyTypes(m, rule.offsets, true) & nd::kIntegers) == 0 ||
        (nd::KeyTypes(m, rule.counts, true) & nd::kIntegers) == 0)
      return Invalid();
  for (const auto& a : m.lists) {
    if (a.size > nd::kLayerLimit || a.min_size > a.size ||
        (!a.extra_layers_key.empty() && !spec::IsSourceKey(a.extra_layers_key)) ||
        (!a.sections_multiplier_key.empty() &&
         (a.sections_of.empty() ||
          (nd::KeyTypes(m, a.sections_multiplier_key, true) & (nd::kInteger | nd::kReal)) == 0)) ||
        (!a.sections_of.empty() && (nd::KeyTypes(m, a.sections_of, true) & nd::kInteger) == 0) ||
        (!a.exact.empty() && a.exact.size() != a.size) ||
        (nd::KeyTypes(m, a.key, true) & (nd::kIntegers | nd::kReals)) == 0)
      return Invalid();
  }
  for (auto key : m.semantic) {
    if (key.ends_with('*')) key.remove_suffix(1);
    if (!spec::IsSourceKey(key)) return Invalid();
  }
  for (const auto key : m.null_semantics)
    if (!spec::IsSourceKey(key)) return Invalid();
  // An ignored pattern names source layers by the stage's count
  // (IgnoredTensor); a stage of trailing source layers (source_layers_key)
  // would have it miss the source's later layers, so it names none.
  for (const auto pattern : m.ignored_tensors)
    if (!nd::Pattern(pattern) ||
        (!m.source_layers_key.empty() && pattern.contains(spec::kLayerField)))
      return Invalid();
  for (const auto prefix : m.ignored_tensor_prefixes)
    if (!spec::IsSourceKey(prefix)) return Invalid();
  // Patterns of a layer, with a count key, at most a rule table's worth.
  if (m.trailing_ignored_tensors.size() > nd::kRuleLimit ||
      (m.trailing_ignored_tensors.empty() != m.trailing_ignored_key.empty()) ||
      (!m.trailing_ignored_key.empty() &&
       !spec::IsSourceKey(spec::CanonicalKey(m, m.trailing_ignored_key))))
    return Invalid();
  for (const auto pattern : m.trailing_ignored_tensors)
    if (!nd::Pattern(pattern) || !pattern.contains(spec::kLayerField)) return Invalid();
  const bool drafter = m.role == spec::StageRole::kDrafter;
  if ((m.role != spec::StageRole::kTarget && !drafter) ||
      (drafter ? m.stage.empty() || !IsName(m.stage) || m.stage == "target" || m.reads.size() > 8
               : !m.stage.empty() || !m.reads.empty()))
    return Invalid();
  if (m.slots.empty() || m.slots.size() > (table.extended_components ? 16U : 8U) ||
      m.tensors.size() > nd::kRuleLimit || m.params.size() > 512 || m.folds.size() > 16 ||
      m.policies.size() > 16 || m.pipeline == spec::PipelineKind::kImage ||
      (!table.extended_components && !m.layer_type_key.empty()) ||
      !spec::IsSourceKey(spec::CanonicalKey(m, m.layer_count_key)) ||
      (!m.source_layers_key.empty() &&
       !spec::IsSourceKey(spec::CanonicalKey(m, m.source_layers_key))) ||
      (!m.trailing_layers_key.empty() &&
       !spec::IsSourceKey(spec::CanonicalKey(m, m.trailing_layers_key))))
    return Invalid();
  // A layer schedule (D-141) is extended vocabulary, of source keys.
  for (const std::string_view k : {m.schedule.loop_start_key, m.schedule.loop_end_key,
                                   m.schedule.passes_key, m.schedule.visits_key})
    if (!k.empty() && (!table.extended_components || !spec::IsSourceKey(spec::CanonicalKey(m, k))))
      return Invalid();
  for (const auto& p : m.params)
    if (!table.extended_components && p.transform == spec::Transform::kIndex) return Invalid();
  for (const auto& slot : m.slots)
    if (!table.extended_components &&
        (slot.from_pass != 0 || !slot.count_key.empty() || slot.per_layer ||
         !slot.layers_key.empty() || slot.site == spec::Site::kSide ||
         slot.site == spec::Site::kMixing))
      return Invalid();
  for (const auto& p : m.params)
    if ((p.per_layer && p.type != spec::ValueType::kInt &&
         (!table.extended_components ||
          (p.type != spec::ValueType::kReal && p.type != spec::ValueType::kString))) ||
        (!table.extended_components && p.type == spec::ValueType::kInts))
      return Invalid();
  for (const auto& r : m.tensors)
    if (!nd::Pattern(r.pattern) || (!drafter && r.target) ||
        (!drafter && !table.extended_components && r.unbound) || (r.target && r.unbound) ||
        (container == "gguf" && r.part != format::PartRole::kData) ||
        ((container == "safetensors" || container == "mlx") && r.part != format::PartRole::kData &&
         r.part != format::PartRole::kCodes && r.part != format::PartRole::kBlockScales &&
         r.part != format::PartRole::kTensorScale && r.part != format::PartRole::kBiases &&
         r.part != format::PartRole::kZeros && r.part != format::PartRole::kInputOrder) ||
        (container == "exl3" && r.part != format::PartRole::kData &&
         r.part != format::PartRole::kCodes && r.part != format::PartRole::kBlockScales &&
         r.part != format::PartRole::kInputSigns && r.part != format::PartRole::kOutputSigns &&
         r.part != format::PartRole::kCodebookMarker) ||
        (container == "fitq" && r.part != format::PartRole::kData &&
         r.part != format::PartRole::kCodes && r.part != format::PartRole::kBlockScales &&
         r.part != format::PartRole::kTensorScale && r.part != format::PartRole::kBiases &&
         r.part != format::PartRole::kZeros && r.part != format::PartRole::kInputSigns &&
         r.part != format::PartRole::kOutputSigns))
      return Invalid();
  const auto count = m.tensors.size() + table.tensor_aliases.size();
  const auto spelling = [&](std::size_t i,
                            std::array<char, spec::kMaxText>& buf) -> std::string_view {
    if (i < m.tensors.size()) return m.tensors[i].pattern;
    const std::string_view s = table.tensor_aliases[i - m.tensors.size()].source;
    if (!m.tensor_prefix.empty() && !s.starts_with(m.tensor_prefix) &&
        m.tensor_prefix.size() + s.size() <= buf.size()) {
      auto* out = std::ranges::copy(m.tensor_prefix, buf.begin()).out;
      out = std::ranges::copy(s, out).out;
      return {buf.data(), static_cast<std::size_t>(out - buf.data())};
    }
    return s;
  };
  for (const auto& a : table.tensor_aliases) {
    bool bad_alias = false;
    if (a.layer_zero) {
      bad_alias = a.stage_layer || a.source.contains(spec::kLayerField) ||
                  !a.canonical.contains(spec::kLayerField);
    } else if (a.stage_layer) {
      bad_alias = !a.source.contains(spec::kLayerField) || a.canonical.contains(spec::kLayerField);
    } else {
      const bool exl3_sliced_projection =
          std::ranges::contains(table.containers, std::string_view("exl3")) &&
          a.source.contains(".slice." + std::string(spec::kExpertField)) &&
          a.source.contains(spec::kLayerField) == a.canonical.contains(spec::kLayerField) &&
          !a.canonical.contains(spec::kExpertField) && !a.canonical.contains(spec::kShardField);
      bad_alias = !SameShape(a.source, a.canonical) && !exl3_sliced_projection;
    }
    if (!nd::Pattern(a.source) || bad_alias) return Invalid();
    std::size_t matches = 0;
    for (const auto& r : m.tensors) matches += (!r.target && r.pattern == a.canonical);
    if (matches == 0) return Invalid();
  }
  // Equal canonical names can describe opposite sides of one declared gate.
  // They still identify one physical tensor. No alias may overlap any spelling.
  const auto exclusive = [&](const spec::TensorRule& a, const spec::TensorRule& b) {
    if (a.pattern != b.pattern || a.experts != b.experts) return false;
    const spec::SlotRule* left = nullptr;
    const spec::SlotRule* right = nullptr;
    for (const auto& slot : m.slots) {
      if (slot.slot == a.slot) left = &slot;
      if (slot.slot == b.slot) right = &slot;
    }
    // One slot's rules at disjoint layer types (spec::ValidateMapping's rule).
    if (left != nullptr && left == right && a.pattern.contains(spec::kLayerField) &&
        !a.layer_types.empty() && !b.layer_types.empty() &&
        std::ranges::none_of(a.layer_types, [&](char c) { return b.layer_types.contains(c); }))
      return true;
    // One stage-level table two slots read (spec::ValidateMapping's rule):
    // one physical tensor, bound by each.
    const auto shared_site = [](spec::Site s) {
      return s == spec::Site::kLayer || s == spec::Site::kEmbedding || s == spec::Site::kOutput;
    };
    if (left != nullptr && right != nullptr && left != right) {
      const bool shared_unlayered = !a.pattern.contains(spec::kLayerField) &&
                                    shared_site(left->site) && shared_site(right->site);
      const bool shared_layered = a.pattern.contains(spec::kLayerField) &&
                                  left->site == spec::Site::kLayer &&
                                  right->site == spec::Site::kLayer;
      if ((shared_unlayered || shared_layered) && left->layer_types.empty() &&
          right->layer_types.empty() && a.pattern == b.pattern && a.fallback.empty() &&
          b.fallback.empty() && !a.unbound && !b.unbound)
        return true;
    }
    return left && right &&
           ((left->site == spec::Site::kLayer && right->site == spec::Site::kLayer &&
             !left->layer_types.empty() && !right->layer_types.empty() &&
             std::ranges::none_of(left->layer_types,
                                  [&](char c) { return right->layer_types.contains(c); })) ||
            (!left->gate.empty() && left->gate == right->gate &&
             left->gate_absent != right->gate_absent) ||
            (!left->count_key.empty() && left->count_key == right->count_key &&
             left->count_above != right->count_above &&
             left->count_from_end == right->count_from_end));
  };
  const auto is_target = [&](std::size_t k) { return k < m.tensors.size() && m.tensors[k].target; };
  std::array<char, spec::kMaxText> buf_i{};
  std::array<char, spec::kMaxText> buf_j{};
  for (std::size_t i = 0; i < count; ++i)
    for (std::size_t j = 0; j < i; ++j)
      if (is_target(i) == is_target(j) && Overlap(spelling(i, buf_i), spelling(j, buf_j)) &&
          (i >= m.tensors.size() || !exclusive(m.tensors[i], m.tensors[j])))
        return Invalid();
  // A trailing ignored pattern drops its tensors at the stage's last N
  // layers whatever rule names them, so no rule a slot binds there may name
  // them: a rule overlapping one is at a slot the same key counts from the
  // end, either before those layers (count_above false) or at them and
  // unbound (its tensor read by nothing). An optional or presence-derived
  // rule would otherwise read a dropped tensor as absent.
  for (const auto pattern : m.trailing_ignored_tensors)
    for (const auto& r : m.tensors) {
      if (r.target || !Overlap(r.pattern, pattern)) continue;
      const auto slot = std::ranges::find(m.slots, r.slot, &spec::SlotRule::slot);
      if (slot == m.slots.end() || !slot->count_from_end || slot->count_key.empty() ||
          spec::CanonicalKey(m, slot->count_key) != spec::CanonicalKey(m, m.trailing_ignored_key) ||
          (slot->count_above && !r.unbound))
        return Invalid();
    }
  for (std::size_t i = 0; i < table.key_aliases.size(); ++i) {
    const auto& a = table.key_aliases[i];
    if (!spec::IsSourceKey(a.source) || !nd::KeyTypes(m, a.canonical, true) ||
        (m.key_prefix.empty() && a.source != a.canonical && nd::KeyTypes(m, a.source)) ||
        Structural(a.source))
      return Invalid();
    if (!a.unless_present.empty() &&
        (!spec::IsSourceKey(a.unless_present) || a.unless_present == a.source ||
         std::ranges::none_of(table.key_aliases, [&](const auto& primary) {
           return primary.source == a.unless_present && primary.unless_present.empty() &&
                  spec::MatchesCanonicalKey(m, primary.canonical, a.canonical);
         })))
      return Invalid();
    for (std::size_t j = 0; j < i; ++j)
      if (a.source == table.key_aliases[j].source) return Invalid();
  }
  for (std::size_t i = 0; i < table.auxiliary.size(); ++i) {
    const auto& a = table.auxiliary[i];
    if (a.prefix.empty() || !spec::IsSourceKey(a.prefix) || a.reason.empty() ||
        a.reason.size() > spec::kMaxText ||
        (!a.mapped.empty() && (!a.prefix.ends_with('.') || !a.mapped.starts_with(a.prefix))) ||
        (!a.equals_tensor.empty() &&
         (a.prefix.ends_with('.') || !spec::IsSourceKey(a.equals_tensor) || a.equals_dim >= 4)))
      return Invalid();
    const auto matches_aux_raw = [&](std::string_view key) {
      return (a.prefix.ends_with('.') ? key.starts_with(a.prefix) : key == a.prefix) &&
             (a.mapped.empty() || key != a.mapped);
    };
    const auto matches_aux = [&](std::string_view rule_key) {
      if (rule_key.empty()) return false;
      const auto pfx = spec::KeyPrefix(m);
      if (pfx.empty() || rule_key.starts_with("llmp.") || rule_key.starts_with("tokenizer.") ||
          rule_key.starts_with("general.") || rule_key.starts_with("split.") ||
          (rule_key.size() > pfx.size() && rule_key.starts_with(pfx) &&
           rule_key[pfx.size()] == '.')) {
        return matches_aux_raw(rule_key);
      }
      if (pfx.size() + 1 + rule_key.size() > buf_i.size()) return false;
      auto* out = std::ranges::copy(pfx, buf_i.begin()).out;
      *out++ = '.';
      out = std::ranges::copy(rule_key, out).out;
      return matches_aux_raw({buf_i.data(), static_cast<std::size_t>(out - buf_i.data())});
    };
    if (matches_aux(m.layer_count_key) ||
        (!m.source_layers_key.empty() && matches_aux(m.source_layers_key)) ||
        (!m.trailing_layers_key.empty() && matches_aux(m.trailing_layers_key)) ||
        (!m.layer_flags_key.empty() && matches_aux(m.layer_flags_key)))
      return Invalid();
    for (const std::string_view k : {m.schedule.loop_start_key, m.schedule.loop_end_key,
                                     m.schedule.passes_key, m.schedule.visits_key})
      if (!k.empty() && matches_aux(k)) return Invalid();
    for (const auto& rule : m.layer_values)
      if (matches_aux(rule.key) || matches_aux(rule.equals_key)) return Invalid();
    for (const auto& slot : m.slots)
      if (!slot.gate.empty() && matches_aux(slot.gate)) return Invalid();
    for (const auto& read : m.reads)
      if (!read.layers_key.empty() && matches_aux(read.layers_key)) return Invalid();
    for (const auto& policy : m.policies)
      if (!policy.gate.empty() && matches_aux(policy.gate)) return Invalid();
    for (const auto& p : m.params)
      if ((!p.key.empty() && matches_aux(p.key)) ||
          (!p.numerator_key.empty() && matches_aux(p.numerator_key)) ||
          (!p.divisor_key.empty() && matches_aux(p.divisor_key)))
        return Invalid();
    for (const auto& k : table.key_aliases)
      if (matches_aux_raw(k.source) && k.unless_present.empty()) return Invalid();
    // Two entries overlap when one key matches both: a whole key only one
    // equal to it or under a prefix ("vocab_size" and "vocab_size_per_layer_input"
    // are two keys).
    for (std::size_t j = 0; j < i; ++j) {
      const auto& b = table.auxiliary[j];
      const auto covers = [](std::string_view x, std::string_view y) {
        return x.ends_with('.') ? y.starts_with(x) : x == y;
      };
      if (covers(a.prefix, b.prefix) || covers(b.prefix, a.prefix)) return Invalid();
    }
  }
  for (const auto& r : table.requirements) {
    if (!spec::IsSourceKey(r.key)) return Invalid();
    if (!r.unless_present.empty() && (!nd::KeyTypes(m, r.unless_present, true) || r.require_equal ||
                                      r.positive || !r.equals_key.empty()))
      return Invalid();
    if (!r.flag_of_positive.empty() &&
        (!r.boolean || r.require_equal || r.positive || !r.equals_key.empty() ||
         !r.unless_present.empty() || !spec::IsSourceKey(r.flag_of_positive) ||
         (nd::KeyTypes(m, r.flag_of_positive, true) & nd::kInteger) == 0))
      return Invalid();
    if (!r.require_equal && r.equals_key.empty() && !r.positive && !r.boolean &&
        nd::KeyTypes(m, r.key, true) != nd::kInteger)
      return Invalid();
    if ((!r.equals_key.empty() &&
         ((nd::KeyTypes(m, r.key, true) & (nd::kInteger | nd::kReal)) == 0 ||
          (nd::KeyTypes(m, r.equals_key, true) & (nd::kInteger | nd::kReal)) == 0)) ||
        (r.positive && (nd::KeyTypes(m, r.key, true) & (nd::kInteger | nd::kReal)) == 0) ||
        (r.require_equal && (!spec::IsSourceKey(r.key) || Structural(r.key))))
      return Invalid();
  }
  return {};
}
}  // namespace llmp::import
