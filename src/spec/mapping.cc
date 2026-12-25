// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mapping.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <map>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "base/check.h"
#include "format/encoding.h"
#include "format/tensor_format.h"
#include "spec/mappings/audio_conformer.h"
#include "spec/mappings/audio_qwen_omni.h"
#include "spec/mappings/breeze_tts.h"
#include "spec/mappings/clef.h"
#include "spec/mappings/dense.h"
#include "spec/mappings/drafters.h"
#include "spec/mappings/dsv4.h"
#include "spec/mappings/embedding_gemma2.h"
#include "spec/mappings/frontier.h"
#include "spec/mappings/gemma2.h"
#include "spec/mappings/gemma3.h"
#include "spec/mappings/gemma4.h"
#include "spec/mappings/glm5.h"
#include "spec/mappings/inkling.h"
#include "spec/mappings/kokoro.h"
#include "spec/mappings/lfm2.h"
#include "spec/mappings/ming_transformer.h"
#include "spec/mappings/minimax_h3.h"
#include "spec/mappings/mistral5.h"
#include "spec/mappings/mla.h"
#include "spec/mappings/nemotron_h.h"
#include "spec/mappings/qwen35.h"
#include "spec/mappings/qwen38.h"
#include "spec/mappings/qwen3_tts.h"
#include "spec/mappings/qwen3_tts_codec.h"
#include "spec/mappings/qwen3_tts_predictor.h"
#include "spec/mappings/qwen3_tts_speaker.h"
#include "spec/mappings/qwen_image_vae.h"
#include "spec/mappings/rules.h"
#include "spec/mappings/vision_dsv41.h"
#include "spec/mappings/vision_glm5.h"
#include "spec/mappings/vision_inkling.h"
#include "spec/mappings/vision_muse_glimmer.h"
#include "spec/mappings/vision_qwen_omni.h"
#include "spec/mappings/vision_radio.h"
#include "spec/mappings/vision_siglip.h"
#include "spec/mappings/whisper.h"
#include "spec/mappings/xlm_roberta.h"
#include "spec/names.h"
#include "spec/spec.h"
#include "spec/stage_recipe.h"

namespace llmp::spec {
namespace {

using Status = std::expected<void, std::string>;

std::unexpected<std::string> Refuse(std::string_view where, std::string_view what) {
  return std::unexpected(std::format("{}: {}", where, what));
}

using names::Digit;
using names::IsKind;
using names::IsName;
using names::Lower;

// An architecture as GGUF names it: a name that may also hold '-'
// ("gemma4-assistant").
bool IsArchitecture(std::string_view s) {
  return !s.empty() && s.size() <= kMaxText && Lower(s.front()) &&
         std::ranges::all_of(s,
                             [](char c) { return Lower(c) || Digit(c) || c == '_' || c == '-'; });
}

bool IsSourceArchitecture(std::string_view s) {
  const auto letter = [](char c) { return Lower(c) || (c >= 'A' && c <= 'Z'); };
  return !s.empty() && s.size() <= kMaxText && letter(s.front()) &&
         std::ranges::all_of(s,
                             [&](char c) { return letter(c) || Digit(c) || c == '_' || c == '-'; });
}

// A tensor name or source key: printable ASCII without space, quotes,
// backslash or braces.
bool IsText(std::string_view s) {
  return !s.empty() && s.size() <= kMaxText && std::ranges::all_of(s, [](char c) {
    return c > ' ' && c < 0x7F && c != '"' && c != '\\' && c != '{' && c != '}';
  });
}

bool IsPseudo(std::string_view slot) {
  return slot == kStageSlot || slot == kStreamSlot || slot == kHeadsSlot;
}

// A pattern: kLayerField exactly once when `layered`, never otherwise, and
// text around it.
bool IsPattern(std::string_view p, bool layered) {
  const std::size_t at = p.find(kLayerField);
  if (!layered) {
    return at == std::string_view::npos && IsText(p);
  }
  if (at == std::string_view::npos) {
    return false;
  }
  const std::string_view before = p.substr(0, at);
  const std::string_view after = p.substr(at + kLayerField.size());
  return p.size() <= kMaxText && (before.empty() || IsText(before)) &&
         (after.empty() || IsText(after)) && !(before.empty() && after.empty());
}

// The pattern with its layer.
std::string Expand(std::string_view pattern, std::uint32_t layer) {
  const std::size_t at = pattern.find(kLayerField);
  if (at == std::string_view::npos) {
    return std::string(pattern);
  }
  return std::format("{}{}{}", pattern.substr(0, at), layer,
                     pattern.substr(at + kLayerField.size()));
}

// Whether `name` is the pattern's, and at which layer (0 for an unlayered
// pattern): a decimal number without a leading zero, below `layers`.
std::optional<std::uint32_t> Match(std::string_view pattern, std::string_view name,
                                   std::uint32_t layers) {
  const std::size_t at = pattern.find(kLayerField);
  if (at == std::string_view::npos) {
    return pattern == name ? std::optional<std::uint32_t>(0) : std::nullopt;
  }
  const std::string_view before = pattern.substr(0, at);
  const std::string_view after = pattern.substr(at + kLayerField.size());
  if (name.size() <= before.size() + after.size() || !name.starts_with(before) ||
      !name.ends_with(after)) {
    return std::nullopt;
  }
  const std::string_view digits =
      name.substr(before.size(), name.size() - before.size() - after.size());
  if (digits.size() > 6 || (digits.size() > 1 && digits.front() == '0') ||
      !std::ranges::all_of(digits, Digit)) {
    return std::nullopt;
  }
  std::uint32_t layer = 0;
  for (const char c : digits) {
    layer = (layer * 10) + static_cast<std::uint32_t>(c - '0');
  }
  return layer < layers ? std::optional<std::uint32_t>(layer) : std::nullopt;
}

// A rule's match at a stored layer: its pattern's number less the
// rule's layer offset, within the stored layers.
std::optional<std::uint32_t> MatchRule(const TensorRule& rule, std::string_view name,
                                       std::uint32_t layers) {
  if (rule.layer_offset == 0) return Match(rule.pattern, name, layers);
  const auto at = Match(rule.pattern, name, kMaxLayers);
  if (!at) return std::nullopt;
  const std::int64_t layer = std::int64_t{*at} - rule.layer_offset;
  if (layer < 0 || std::cmp_greater_equal(layer, layers)) return std::nullopt;
  return static_cast<std::uint32_t>(layer);
}

// A rule's tensor name at a stored layer (its pattern's at the layer plus
// its offset).
std::string ExpandRule(const TensorRule& rule, std::uint32_t layer) {
  return Expand(rule.pattern, static_cast<std::uint32_t>(std::int64_t{layer} + rule.layer_offset));
}

bool HasLayerType(const Mapping& m, char type) {
  if (m.layer_types.contains(type)) return true;
  return std::ranges::any_of(m.layer_type_codes,
                             [&](const LayerTypeCode& code) { return code.type == type; });
}

bool TypesWithin(std::string_view types, const Mapping& m) {
  return std::ranges::all_of(types, [&](char c) { return HasLayerType(m, c); });
}

bool TypesWithin(std::string_view types, std::string_view letters) {
  return std::ranges::all_of(types, [&](char c) { return letters.contains(c); });
}

bool Applies(std::string_view types, char type) { return types.empty() || types.contains(type); }

const SlotRule* FindSlot(const Mapping& m, std::string_view slot) {
  const auto found = std::ranges::find(m.slots, slot, &SlotRule::slot);
  return found == m.slots.end() ? nullptr : &*found;
}

// The pseudo-slots' parameters and their types.
std::optional<ValueType> PseudoParam(std::string_view slot, std::string_view param) {
  if (slot == kStageSlot && (param == "context" || param == "inject_layer_count")) {
    return ValueType::kInt;
  }
  if (slot == kStreamSlot && (param == "width" || param == "streams")) {
    return ValueType::kInt;
  }
  if (slot == kHeadsSlot && param == "softcap") {
    return ValueType::kReal;
  }
  return std::nullopt;
}

// ---------------------------------------------------------------- values

using Values = std::map<std::string_view, const ParamValue*>;

const ParamValue* FindValue(const Mapping& m, const Values& values, std::string_view key) {
  if (key.empty()) return nullptr;
  if (const auto found = values.find(key); found != values.end()) return found->second;
  const std::string canonical = CanonicalKey(m, key);
  if (const auto found = values.find(canonical); found != values.end()) return found->second;
  for (const auto& alias : m.key_aliases) {
    if (MatchesCanonicalKey(m, alias.canonical, key) || alias.canonical == key) {
      if (const auto found = values.find(alias.source); found != values.end()) return found->second;
      const std::string alias_canonical = CanonicalKey(m, alias.source);
      if (const auto found = values.find(alias_canonical); found != values.end())
        return found->second;
    }
    if (MatchesCanonicalKey(m, alias.source, key) || alias.source == key) {
      if (const auto found = values.find(alias.canonical); found != values.end())
        return found->second;
      const std::string alias_canonical = CanonicalKey(m, alias.canonical);
      if (const auto found = values.find(alias_canonical); found != values.end())
        return found->second;
    }
  }
  return nullptr;
}

// Where a per-layer rule reads: the layer and the stage's layer count.
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them triggers -Werror=missing-field-initializers
// in designated initializers.
struct LayerAt {
  std::uint32_t layer = 0;     // the stored layer
  std::uint32_t layers = 0;    // the stored layers
  std::uint32_t trailing = 0;  // trailing layers excluded by trailing_layers_key
  // Each stored layer's type letter (empty: unknown).
  std::string_view types{};
  // Under a layer schedule (Mapping::schedule): the visit (the stage layer),
  // the visits, the visit's pass of its stored layer and that layer's
  // visits. Without one, the visit is the layer and every pass the first.
  std::uint32_t visit = 0;
  std::uint32_t visits = 0;
  std::uint32_t pass = 0;
  std::uint32_t passes = 1;
  // Whether it is read at a visit (a layer slot's component); otherwise
  // "visit", "pass" and "passes" are unbound.
  bool at_visit = false;
};
// NOLINTEND(readability-redundant-member-init)

// The environment a mapping's rules read (expr.h): the source's values by
// key or its canonical spelling, the layer a parameter is read for ("layer",
// "layers"), the source's tensors and the folds it carries.
class RuleEnv final : public Env {
 public:
  RuleEnv(const Mapping& m, const Values& values, LayerAt layer = {},
          std::span<const std::string> folds = {},
          const std::map<std::string_view, const SourceTensor*>* tensors = nullptr)
      : m_(m), values_(values), layer_(layer), folds_(folds), tensors_(tensors) {}

  std::expected<Datum, std::string> Value(std::string_view name) const override {
    const ParamValue* found = FindValue(m_, values_, name);
    return found != nullptr ? View(*found) : Datum();
  }
  std::optional<std::uint64_t> Index(std::string_view name) const override {
    if (name == "layer") return layer_.layer;
    if (name == "layers") return layer_.layers;
    if (name == "trailing_layers" && layer_.trailing > 0) return layer_.trailing;
    if (name == "source_layers" && !m_.source_layers_key.empty()) {
      if (const ParamValue* found = FindValue(m_, values_, m_.source_layers_key)) {
        if (const auto* n = std::get_if<std::int64_t>(found); n != nullptr && *n > 0) {
          return static_cast<std::uint64_t>(*n);
        }
      }
      return std::nullopt;
    }
    if (name == "visits") return layer_.visits;
    if (!layer_.at_visit) return std::nullopt;
    if (name == "visit") return layer_.visit;
    if (name == "pass") return layer_.pass;
    if (name == "passes") return layer_.passes;
    return std::nullopt;
  }
  std::expected<std::optional<TensorDims>, std::string> Tensor(
      std::string_view name) const override {
    if (tensors_ == nullptr) return std::optional<TensorDims>();
    const std::string expanded =
        name.contains(kLayerField) ? Expand(name, layer_.layer) : std::string{};
    const auto it = tensors_->find(expanded.empty() ? name : std::string_view(expanded));
    if (it == tensors_->end()) return std::optional<TensorDims>();
    const auto& shape = it->second->format.shape;
    TensorDims dims{.rank = static_cast<std::uint8_t>(shape.rank)};
    for (std::size_t d = 0; d < shape.rank && d < dims.dims.size(); ++d)
      dims.dims[d] = shape.ne[shape.rank - 1 - d];
    return std::optional(dims);
  }
  bool Fold(std::string_view name) const override { return std::ranges::contains(folds_, name); }
  std::optional<char> LayerType(std::uint64_t layer) const override {
    if (layer_.types.empty()) return std::nullopt;
    return layer_.types[layer % layer_.types.size()];
  }

 private:
  const Mapping& m_;
  const Values& values_;
  LayerAt layer_;
  std::span<const std::string> folds_;
  const std::map<std::string_view, const SourceTensor*>* tensors_;
};

// A ParamRule lowered into the value language (LowerParamRule): its gate
// (when_key/when_value, unless_fold; none: it applies) and its value. The
// nodes live in the object, which therefore never moves.
class LoweredRule {
 public:
  LoweredRule(const Mapping& m, const ParamRule& r, bool constant = false) {
    Lower(m, r, constant);
  }
  LoweredRule(const LoweredRule&) = delete;
  LoweredRule& operator=(const LoweredRule&) = delete;
  LoweredRule(LoweredRule&&) = delete;
  LoweredRule& operator=(LoweredRule&&) = delete;
  ~LoweredRule() = default;

  const Expr* gate() const { return gate_; }
  const Expr& value() const { return *value_; }

 private:
  const Expr* Add(Expr e) {
    // The largest lowering (a gate on a key and a fold, a key's transformed
    // per-layer real, a ratio's transformed real after it) holds 17 nodes.
    base::Check(used_ < nodes_.size(), "a lowered parameter rule exceeds its node capacity");
    nodes_[used_] = std::move(e);
    return &nodes_[used_++];
  }
  const Expr* Unary(ExprKind kind, const Expr* operand) {
    return Add({.kind = kind, .left = operand});
  }
  const Expr* Binary(ExprKind kind, const Expr* a, const Expr* b) {
    return Add({.kind = kind, .left = a, .right = b});
  }
  // A real's transform, then the real a parameter holds.
  const Expr* Real(const Expr* x, Transform t, double factor = 1.0) {
    switch (t) {
      case Transform::kReciprocal:
        x = Unary(ExprKind::kReciprocal, x);
        break;
      case Transform::kSqrt:
        x = Unary(ExprKind::kSqrt, x);
        break;
      case Transform::kRsqrt:
        x = Unary(ExprKind::kRsqrt, x);
        break;
      case Transform::kFloat32:
        x = Unary(ExprKind::kFloat32, x);
        break;
      case Transform::kDivideTenth:
        x = Unary(ExprKind::kFloat32,
                  Binary(ExprKind::kRealDivide, x, Add({.literal = static_cast<double>(0.1F)})));
        break;
      case Transform::kScale:
        x = Binary(ExprKind::kRealMultiply, x, Add({.literal = factor}));
        break;
      case Transform::kNone:
      case Transform::kProduct:
      case Transform::kQuotientRoot:
      case Transform::kPlus:
      case Transform::kPlusRoundUp:
      case Transform::kLastOfTypeBefore:
      case Transform::kIndex:
      case Transform::kNot:
      case Transform::kListSize:
        break;
    }
    return Unary(ExprKind::kFinite, x);
  }

  void Lower(const Mapping& m, const ParamRule& r, bool constant) {
    // The gate.
    const Expr* gate = nullptr;
    if (!r.when_key.empty()) {
      const Expr* key = Add({.kind = ExprKind::kValue, .name = r.when_key});
      if (r.when_int) {
        gate = Binary(ExprKind::kEqual, key, Add({.literal = *r.when_int}));
      } else if (r.when_value.empty()) {
        gate = Unary(ExprKind::kNot, Unary(ExprKind::kPresent, key));
      } else {
        gate = Binary(ExprKind::kEqual, key, Add({.kind = ExprKind::kText, .name = r.when_value}));
      }
    }
    if (!r.unless_fold.empty()) {
      const Expr* fold =
          Unary(ExprKind::kNot, Add({.kind = ExprKind::kFold, .name = r.unless_fold}));
      gate = gate != nullptr ? Binary(ExprKind::kAnd, gate, fold) : fold;
    }
    if (r.when_layer) {
      const Expr* eq = Binary(ExprKind::kEqual, Add({.kind = ExprKind::kIndex, .name = "layer"}),
                              Add({.literal = static_cast<std::int64_t>(*r.when_layer)}));
      gate = gate != nullptr ? Binary(ExprKind::kAnd, gate, eq) : eq;
    }
    gate_ = gate;

    // An index of the layer it is read at (Transform::kIndex).
    if (r.transform == Transform::kIndex) {
      value_ = Add({.kind = ExprKind::kIndex, .name = r.value.text});
      return;
    }
    // A tensor's presence (a flag) or an extent (an integer).
    if (!r.tensor.empty()) {
      if (r.type == ValueType::kInt) {
        value_ =
            Add({.kind = ExprKind::kTensorDim, .name = r.tensor, .fixed_index = r.tensor_axis});
      } else if (r.tensor_absent) {
        // Set true where the tensor is absent (FromTensorAbsent).
        value_ = Add({.kind = ExprKind::kSelect,
                      .left = Add({.kind = ExprKind::kTensorPresent, .name = r.tensor}),
                      .right = Add({.kind = ExprKind::kAbsent}),
                      .alternate = Add({.literal = true})});
      } else {
        value_ = Add({.kind = ExprKind::kSelect,
                      .left = Add({.kind = ExprKind::kTensorPresent, .name = r.tensor}),
                      .right = Add({.literal = true}),
                      .alternate = Add({.kind = ExprKind::kAbsent})});
      }
      return;
    }
    const bool keyed = !constant && !r.key.empty();
    const bool ratio = !constant && !r.numerator_key.empty() && !r.divisor_key.empty();
    // The constant.
    if (!keyed && !ratio) {
      switch (r.type) {
        case ValueType::kInt:
          value_ = Add({.literal = r.value.integer});
          return;
        case ValueType::kReal:
          value_ = Real(Add({.literal = r.value.real}), constant ? Transform::kNone : r.transform);
          return;
        case ValueType::kBool:
          value_ = Add({.literal = r.value.flag});
          return;
        case ValueType::kString:
          // A layer slot's constant may name its layer (kLayerField).
          value_ = Add({.kind = ExprKind::kTemplate, .literal = std::string(r.value.text)});
          return;
        case ValueType::kInts:
          value_ = Add({.kind = ExprKind::kAbsent});  // refused by ValidateMapping
          return;
      }
    }
    // The ratio (or product) of two keys, read where the key is absent.
    const Expr* from_ratio = nullptr;
    if (ratio) {
      const Expr* num = Add({.kind = ExprKind::kValue, .name = r.numerator_key});
      const Expr* den = Add({.kind = ExprKind::kValue, .name = r.divisor_key});
      const bool product = r.transform == Transform::kProduct;
      const bool root = r.transform == Transform::kQuotientRoot;
      from_ratio = r.type == ValueType::kInt
                       ? Binary(product ? ExprKind::kProduct : ExprKind::kQuotient, num, den)
                       : Real(Binary(product ? ExprKind::kRealMultiply : ExprKind::kRealDivide, num,
                                     root ? Unary(ExprKind::kSqrt, den) : den),
                              product || root ? Transform::kNone : r.transform);
    }
    if (!keyed) {
      value_ = from_ratio;
      return;
    }
    // The key's value, a per-layer key's entry for the layer, typed.
    const Expr* x = Add({.kind = ExprKind::kValue, .name = r.key});
    if (r.per_layer) x = Unary(ExprKind::kPerLayer, x);
    switch (r.type) {
      case ValueType::kInt:
        if (r.transform == Transform::kListSize) {
          x = Unary(ExprKind::kSize, x);
          break;
        }
        x = Unary(ExprKind::kAsInt, x);
        if (r.transform == Transform::kPlus)
          x = Binary(ExprKind::kAdd, x, Add({.literal = r.value.integer}));
        if (r.transform == Transform::kPlusRoundUp) {
          const Expr* step = Add({.literal = r.value.integer});
          const Expr* sum = Binary(ExprKind::kAdd, x, step);
          const Expr* biased = Binary(ExprKind::kAdd, sum, Add({.literal = r.value.integer - 1}));
          x = Binary(ExprKind::kMultiply, Binary(ExprKind::kDivideFloor, biased, step), step);
        }
        if (r.transform == Transform::kLastOfTypeBefore)
          x = Unary(
              ExprKind::kLastOfType,
              Binary(ExprKind::kSubtract, Add({.kind = ExprKind::kIndex, .name = "layers"}), x));
        break;
      case ValueType::kReal:
        x = Real(Unary(ExprKind::kAsReal, x), r.transform, r.value.real);
        break;
      case ValueType::kBool:
        if (!r.flag_text.empty()) {
          x = Add({.kind = ExprKind::kFlagText,
                   .literal = r.value.flag,
                   .name = r.flag_text,
                   .left = x});
        } else if (!r.value.text.empty()) {
          // The strings another rule (or the source's default) decides.
          accepted_ = {"none", "default"};
          for (const ParamRule& other : m.params) {
            if (other.type == ValueType::kBool && !other.value.text.empty() &&
                MatchesCanonicalKey(m, other.key, r.key))
              accepted_.push_back(other.value.text);
            if (!other.when_value.empty() && MatchesCanonicalKey(m, other.when_key, r.key))
              accepted_.push_back(other.when_value);
          }
          x = Add({.kind = ExprKind::kMatchText,
                   .literal = r.value.flag,
                   .name = r.value.text,
                   .left = x,
                   .names = accepted_});
        } else {
          x = Unary(ExprKind::kAsBool, x);
          if (r.transform == Transform::kNot) x = Unary(ExprKind::kNot, x);
        }
        break;
      case ValueType::kString:
        x = Unary(ExprKind::kAsName, x);
        break;
      case ValueType::kInts:
        x = Unary(ExprKind::kAsInts, x);
        if (r.param == "rope_sections")
          x = Add(
              {.kind = ExprKind::kPadTo, .literal = std::int64_t{0}, .fixed_index = 3, .left = x});
        break;
    }
    value_ = from_ratio != nullptr ? Binary(ExprKind::kFirst, x, from_ratio) : x;
  }

  std::array<Expr, 24> nodes_{};
  std::size_t used_ = 0;
  std::vector<std::string_view> accepted_;
  const Expr* gate_ = nullptr;
  const Expr* value_ = nullptr;
};

// Where a rule's error is: its parameter, and the key it reads.
std::string RuleWhere(std::string_view where, const ParamRule& r) {
  if (!r.key.empty()) return std::format("{} (from {})", where, r.key);
  if (!r.numerator_key.empty()) {
    const std::string_view op = [&] {
      if (r.transform == Transform::kProduct) return "*";
      if (r.transform == Transform::kQuotientRoot) return "/ sqrt";
      return "/";
    }();
    return std::format("{} (from {} {} {})", where, r.numerator_key, op, r.divisor_key);
  }
  return std::string(where);
}

bool Applies(const LoweredRule& rule, const Env& env) {
  if (rule.gate() == nullptr) return true;
  const auto holds = EvaluateFlag(*rule.gate(), env, {.strict = false});
  return holds && *holds;
}

// The parameter's value at a layer type (0: not a layer slot), by its
// rules in order; nothing when no rule applies, or none resolves and one
// is optional. A rule whose gate does not hold (its when_key's value, a
// fold the source carries) does not apply.
std::expected<std::optional<ParamValue>, std::string> Resolve(
    const Mapping& m, std::string_view slot, std::string_view param, char type,
    const Values& values, LayerAt layer = {}, std::span<const std::string> folds = {},
    const std::map<std::string_view, const SourceTensor*>* tensors = nullptr) {
  const std::string where = std::format("{}.{}", slot, param);
  const RuleEnv env(m, values, layer, folds, tensors);
  bool applied = false;
  bool optional = false;
  for (const ParamRule& r : m.params) {
    if (r.slot != slot || r.param != param || (type != 0 && !Applies(r.layer_types, type))) {
      continue;
    }
    if (r.key.empty() && r.numerator_key.empty() && r.tensor.empty() &&
        r.type == ValueType::kInts) {
      return Refuse(where, "a list without its key");
    }
    const LoweredRule lowered(m, r);
    if (!Applies(lowered, env)) continue;
    applied = true;
    optional = optional || r.optional;
    auto v = Evaluate(lowered.value(), env, {.strict = false});
    if (!v) {
      return Refuse(RuleWhere(where, r), v.error());
    }
    if (*v) {
      return v;
    }
  }
  if (applied && !optional) {
    return Refuse(where, type != 0 ? std::format("no value for layer type '{}'", type)
                                   : std::string("no value"));
  }
  return std::optional<ParamValue>();
}

}  // namespace

std::expected<RequirementState, std::string> CheckRequirement(const Mapping& m, const ParamRule& r,
                                                              const Env& env) {
  if (!r.slot.empty()) return std::unexpected("not a requirement");
  const LoweredRule lowered(m, r);
  if (!Applies(lowered, env)) return RequirementState::kNotApplied;
  auto v = Evaluate(lowered.value(), env, {.strict = false});
  if (!v) return Refuse(RuleWhere(std::format("requirement {}", r.key), r), v.error());
  if (!*v) return r.optional ? RequirementState::kNotApplied : RequirementState::kAbsent;
  const LoweredRule constant(m, r, true);
  auto want = Evaluate(constant.value(), env, {.strict = false});
  return want && *want && **v == **want ? RequirementState::kHolds : RequirementState::kDiffers;
}

namespace {

std::expected<void, std::string> CheckRequirements(const Mapping& m, const Values& values) {
  const RuleEnv env(m, values);
  for (const ParamRule& r : m.params) {
    if (!r.slot.empty()) continue;
    auto state = CheckRequirement(m, r, env);
    if (!state) return std::unexpected(state.error());
    if (*state == RequirementState::kAbsent) return Refuse(r.key, "absent from the source");
    if (*state == RequirementState::kDiffers)
      return Refuse(r.key, "not the value the mapping's components implement");
  }
  return {};
}

// ---------------------------------------------------------------- synthesis

// The layer a layer slot's rule without kLayerField binds under: every
// layer of its types binds that one tensor.
constexpr std::uint32_t kShared = ~std::uint32_t{0};

bool Layered(std::string_view pattern) { return pattern.contains(kLayerField); }

bool SourceAliasPattern(std::string_view pattern, bool layered) {
  if (pattern.empty() || pattern.size() > kMaxText) return false;
  const auto layer = pattern.find(kLayerField);
  const auto expert = pattern.find(kExpertField);
  const auto shard = pattern.find(kShardField);
  const bool indexed = expert != std::string::npos || shard != std::string::npos;
  if ((layered != (layer != std::string::npos)) ||
      (expert != std::string::npos && shard != std::string::npos) ||
      (layer != std::string::npos &&
       layer + kLayerField.size() >= (expert != std::string::npos ? expert : shard)))
    return false;
  if (layer != std::string::npos &&
      pattern.find(kLayerField, layer + kLayerField.size()) != std::string::npos)
    return false;
  const auto index = expert != std::string::npos ? expert : shard;
  if (index != std::string::npos) {
    const auto field = expert != std::string::npos ? kExpertField : kShardField;
    if (pattern.find(field, index + field.size()) != std::string::npos) return false;
  }
  if (!indexed && !layered) return IsText(pattern);
  std::string normalized(pattern);
  for (const auto field : {kLayerField, kExpertField, kShardField})
    if (const auto at = normalized.find(field); at != std::string::npos)
      normalized.replace(at, field.size(), "0");
  return IsText(normalized);
}

bool MatchesArchitecture(const Mapping& m, std::string_view arch) {
  return m.architecture == arch || std::ranges::contains(m.source_architectures, arch);
}

std::optional<std::string> CompanionStem(std::string_view name, format::PartRole part) {
  if (part != format::PartRole::kBlockScales && part != format::PartRole::kTensorScale &&
      part != format::PartRole::kBiases && part != format::PartRole::kZeros &&
      part != format::PartRole::kInputSigns && part != format::PartRole::kOutputSigns &&
      part != format::PartRole::kCodebookMarker && part != format::PartRole::kInputOrder) {
    return std::nullopt;
  }
  for (std::string_view suffix : {".weight_scale_2",
                                  ".weight_scale_inv",
                                  ".weight_scale",
                                  ".weight_bias",
                                  ".weight_zero",
                                  ".weight_input_order",
                                  ".scales",
                                  ".biases",
                                  ".zeros",
                                  ".trellis",
                                  ".suh",
                                  ".svh",
                                  ".mcg",
                                  ".mul1",
                                  ".streams",
                                  ".s_row",
                                  ".in_signs",
                                  ".out_signs",
                                  ".tfq6",
                                  ".tfq6_scales",
                                  ".su",
                                  ".sv"}) {
    if (name.size() > suffix.size() && name.ends_with(suffix)) {
      const auto stem = name.substr(0, name.size() - suffix.size());
      return stem.ends_with(".weight") ? std::string(stem) : std::format("{}.weight", stem);
    }
  }
  if (name.ends_with(".weight")) {
    return std::string(name);
  }
  return std::nullopt;
}

// Whether a gate holds for the values: the key an integer above zero, or
// (absent) the key absent or zero; an empty gate always holds.
std::expected<bool, std::string> Holds(const Mapping& m, std::string_view gate, bool absent,
                                       const Values& values) {
  if (gate.empty()) {
    return true;
  }
  std::int64_t n = 0;
  if (const ParamValue* found = FindValue(m, values, gate); found != nullptr) {
    // A flag (an approval's gate) holds when set.
    if (const auto* flag = std::get_if<bool>(found); flag != nullptr) {
      n = *flag ? 1 : 0;
    } else {
      const auto* i = std::get_if<std::int64_t>(found);
      if (i == nullptr || *i < 0) {
        return Refuse(gate, "a gate that is not a flag or an integer of at least zero");
      }
      n = *i;
    }
  }
  return absent ? n == 0 : n > 0;
}

// Two slots of which a checkpoint (or a layer) has at most one: gated by
// one key oppositely, at the layers on either side of one count, or disjoint
// in layer types.
bool Exclusive(const SlotRule& a, const SlotRule& b) {
  if (a.site == Site::kLayer && b.site == Site::kLayer && !a.layer_types.empty() &&
      !b.layer_types.empty() &&
      std::ranges::none_of(a.layer_types, [&](char c) { return b.layer_types.contains(c); })) {
    return true;
  }
  return (!a.gate.empty() && a.gate == b.gate && a.gate_absent != b.gate_absent) ||
         ((!a.count_key.empty() || !a.freq_key.empty()) && a.count_key == b.count_key &&
          a.freq_key == b.freq_key && a.count_above != b.count_above &&
          a.count_from_end == b.count_from_end && a.count_is_step == b.count_is_step &&
          a.step_layers_key == b.step_layers_key);
}

// The layers a source key names: an integer or a list of integers, each
// below `layers`.
std::expected<std::set<std::uint32_t>, std::string> LayersOf(const Mapping& m, std::string_view key,
                                                             const Values& values,
                                                             std::uint32_t layers,
                                                             std::string_view alias = {},
                                                             std::uint8_t alias_base = 0) {
  std::set<std::uint32_t> out;
  bool one_based = false;
  const ParamValue* found = FindValue(m, values, key);
  if (found == nullptr && !alias.empty()) {
    found = FindValue(m, values, alias);
    one_based = alias_base == 1;
  }
  if (found == nullptr) return out;
  std::vector<std::int64_t> list;
  if (const auto* i = std::get_if<std::int64_t>(found)) {
    list.push_back(*i);
  } else if (const auto* is = std::get_if<std::vector<std::int64_t>>(found)) {
    list = *is;
  } else {
    return Refuse(key, "not a layer or a list of layers");
  }
  if (!one_based && !alias.empty()) {
    if (const auto* other = FindValue(m, values, alias)) {
      std::vector<std::int64_t> alternate;
      if (const auto* i = std::get_if<std::int64_t>(other))
        alternate.push_back(*i);
      else if (const auto* alternate_values = std::get_if<std::vector<std::int64_t>>(other))
        alternate = *alternate_values;
      else
        return Refuse(alias, "not a layer selector");
      if (alternate.size() != list.size())
        return Refuse(alias, "alternate layer selector disagrees");
      for (std::size_t i = 0; i < list.size(); ++i)
        if (std::cmp_less(alternate[i], alias_base) ||
            alternate[i] - static_cast<std::int64_t>(alias_base) != list[i])
          return Refuse(alias, "alternate layer selector disagrees");
    }
  }
  for (std::int64_t l : list) {
    if (one_based) {
      if (l < 1) return Refuse(key, "layer index is below its declared origin");
      --l;
    }
    if (l < 0 || std::cmp_greater_equal(l, layers)) {
      return Refuse(key, std::format("a layer {} past the {} layers", l, layers));
    }
    out.insert(static_cast<std::uint32_t>(l));
  }
  return out;
}

std::expected<std::uint64_t, std::string> Count(const ParamValue* v, std::string_view where,
                                                std::uint64_t least, std::uint64_t most);

class Synthesis {
 public:
  Synthesis(const Mapping& m, const Source& s, const Values& v, std::uint32_t layers,
            std::string_view target_stage, std::string types, std::span<const std::string> folds,
            std::vector<std::uint32_t> visits, std::uint32_t trailing = 0)
      : m_(m),
        source_(s),
        values_(v),
        layers_(layers),
        trailing_(trailing),
        target_stage_(target_stage),
        folds_(folds),
        types_(std::move(types)),
        visits_(std::move(visits)),
        passes_(layers, 0) {
    // Each visit's pass: the visits of its stored layer before it.
    pass_.reserve(visits_.size());
    for (const std::uint32_t stored : visits_) pass_.push_back(passes_.at(stored)++);
  }

  // The stage's layers (visits), each visit's stored layer and pass.
  std::uint32_t Visits() const { return static_cast<std::uint32_t>(visits_.size()); }
  std::uint32_t StoredLayer(std::uint32_t visit) const { return visits_.at(visit); }
  std::uint32_t Pass(std::uint32_t visit) const { return pass_.at(visit); }
  // The visits of a stored layer.
  std::vector<std::uint32_t> VisitsOf(std::uint32_t stored) const {
    std::vector<std::uint32_t> out;
    for (std::uint32_t v = 0; v < Visits(); ++v)
      if (visits_[v] == stored) out.push_back(v);
    return out;
  }

  // The slots the source has, by their gates, and the layers a slot with a
  // layers or count key is at.
  std::expected<void, std::string> Gate() {
    for (const SlotRule& slot : m_.slots) {
      auto present = Holds(m_, slot.gate, slot.gate_absent, values_);
      if (!present) {
        return std::unexpected(present.error());
      }
      if (*present) {
        present_.insert(slot.slot);
      }
      if (!slot.layers_key.empty()) {
        auto at = LayersOf(m_, slot.layers_key, values_, layers_, slot.layers_alias,
                           slot.alias_index_base);
        if (!at) {
          return std::unexpected(at.error());
        }
        at_.emplace(slot.slot, std::move(*at));
      }
      if (slot.site == Site::kSide && slot.layers_key.empty() && slot.count_key.empty() &&
          slot.freq_key.empty()) {
        // A side input every layer reads.
        std::set<std::uint32_t> at;
        for (std::uint32_t il = 0; il < layers_; ++il) at.insert(il);
        at_.emplace(slot.slot, std::move(at));
      }
      if (!slot.count_key.empty() || !slot.freq_key.empty()) {
        std::set<std::uint32_t> at;
        const ParamValue* found =
            slot.count_key.empty() ? nullptr : FindValue(m_, values_, slot.count_key);
        if (slot.count_is_step) {
          const ParamValue* explicit_layers =
              slot.step_layers_key.empty() ? nullptr : FindValue(m_, values_, slot.step_layers_key);
          if (explicit_layers != nullptr) {
            if (found != nullptr) {
              auto parsed = Count(found, slot.count_key, 1, layers_);
              if (!parsed) return std::unexpected(parsed.error());
            }
            auto selected = LayersOf(m_, slot.step_layers_key, values_, layers_);
            if (!selected) return std::unexpected(selected.error());
            for (std::uint32_t il = 0; il < layers_; ++il) {
              const bool in_set = selected->contains(il);
              if (in_set == slot.count_above) at.insert(il);
            }
          } else {
            std::uint64_t step = 1;
            if (found != nullptr) {
              auto parsed = Count(found, slot.count_key, 1, layers_);
              if (!parsed) return std::unexpected(parsed.error());
              step = *parsed;
            }
            for (std::uint32_t il = 0; il < layers_; ++il) {
              const bool in_set = ((il + 1) % step) == 0;
              if (in_set == slot.count_above) at.insert(il);
            }
          }
        } else {
          const ParamValue* freq_val =
              slot.freq_key.empty() ? nullptr : FindValue(m_, values_, slot.freq_key);
          if (found != nullptr && freq_val != nullptr) {
            return Refuse(slot.freq_key, std::format("conflicts with {}", slot.count_key));
          }
          if (freq_val != nullptr) {
            if (const auto* is = std::get_if<std::vector<std::int64_t>>(freq_val)) {
              if (is->size() != layers_) {
                return Refuse(slot.freq_key, std::format("table size {} does not match {} layers",
                                                         is->size(), layers_));
              }
              for (std::uint32_t il = 0; il < layers_; ++il) {
                const bool in_set = (*is)[il] != 0;
                if (in_set == slot.count_above) at.insert(il);
              }
            } else {
              return Refuse(slot.freq_key, "not a list of layer frequencies");
            }
          } else {
            std::uint64_t n = 0;
            if (found != nullptr) {
              auto count = Count(found, slot.count_key, 0, layers_);
              if (!count) return std::unexpected(count.error());
              n = *count;
            }
            // Counted from the end: the slot's layers are before the last n.
            const std::uint64_t cut = slot.count_from_end ? layers_ - n : n;
            for (std::uint32_t il = 0; il < layers_; ++il) {
              if ((il < cut) != slot.count_above) at.insert(il);
            }
          }
        }
        at_.emplace(slot.slot, std::move(at));
      }
    }
    return {};
  }
  bool Present(std::string_view slot) const { return present_.contains(slot); }
  // Whether a layer slot is at layer `il` (its types and its layers key).
  bool At(const SlotRule& s, std::uint32_t il) const {
    if (!Applies(s.layer_types, Type(il)) || !Present(s.slot)) {
      return false;
    }
    // A slot from a later pass is at a stored layer with a visit of it.
    if (s.site == Site::kLayer && s.from_pass >= passes_.at(il)) return false;
    const auto found = at_.find(s.slot);
    return (s.layers_key.empty() && s.count_key.empty() && s.freq_key.empty()) ||
           (found != at_.end() && found->second.contains(il));
  }
  const std::set<std::uint32_t>& Layers(std::string_view slot) const {
    static const std::set<std::uint32_t> none;
    const auto found = at_.find(slot);
    return found == at_.end() ? none : found->second;
  }

  std::expected<void, std::string> Bind() {
    for (const SourceTensor& t : source_.tensors) {
      names_.emplace(t.name, &t);
    }
    const auto match_rule =
        [&](std::string_view tensor_name) -> std::optional<std::pair<std::size_t, std::uint32_t>> {
      std::optional<std::pair<std::size_t, std::uint32_t>> match;
      for (std::size_t i = 0; i < m_.tensors.size(); ++i) {
        const TensorRule& rule = m_.tensors[i];
        if (rule.target || !Present(rule.slot)) {
          continue;  // the target's tensor, or a slot the source has not
        }
        const auto layer = MatchRule(rule, tensor_name, layers_);
        if (!layer) {
          continue;
        }
        const SlotRule& at = *FindSlot(m_, rule.slot);
        if (at.site == Site::kLayer && Layered(rule.pattern) &&
            (!At(at, *layer) || !Applies(rule.layer_types, Type(*layer)))) {
          continue;
        }
        if (match) {
          return std::nullopt;
        }
        match = std::pair(i, Layered(rule.pattern) ? *layer : kShared);
      }
      return match;
    };
    for (const SourceTensor& t : source_.tensors) {
      std::optional<std::pair<std::size_t, std::uint32_t>> match;
      // A table the layers share that two layer slots read (Gemma 4's
      // rotation factors, its owning and its KV-shared layers'): bound to
      // each slot's rule.
      std::vector<std::pair<std::size_t, std::uint32_t>> also;
      const auto shared_table = [&](std::size_t i) {
        const TensorRule& rule = m_.tensors[i];
        const Site s = FindSlot(m_, rule.slot)->site;
        return (!Layered(rule.pattern) && (s == Site::kLayer || s == Site::kEmbedding)) ||
               (Layered(rule.pattern) && s == Site::kLayer);
      };
      for (std::size_t i = 0; i < m_.tensors.size(); ++i) {
        const TensorRule& rule = m_.tensors[i];
        if (rule.target || !Present(rule.slot)) {
          continue;  // the target's tensor, or a slot the source has not
        }
        const auto layer = MatchRule(rule, t.name, layers_);
        if (!layer) {
          continue;
        }
        const SlotRule& at = *FindSlot(m_, rule.slot);
        if (at.site == Site::kLayer && Layered(rule.pattern) &&
            (!At(at, *layer) || !Applies(rule.layer_types, Type(*layer)))) {
          continue;
        }
        const std::uint32_t bind_layer = Layered(rule.pattern) ? *layer : kShared;
        if (match) {
          if (shared_table(match->first) && shared_table(i) &&
              m_.tensors[match->first].slot != rule.slot && match->second == bind_layer) {
            also.emplace_back(i, bind_layer);
            continue;
          }
          return Refuse(t.name, "matches two of the mapping's tensor rules");
        }
        match = std::pair(i, bind_layer);
      }
      for (const auto& [i, bind_layer] : also) {
        const TensorRule& rule = m_.tensors[i];
        const SlotRule& slot = *FindSlot(m_, rule.slot);
        if ((!rule.any_part && t.part != rule.part) || t.experts != rule.experts ||
            (bind_layer == kShared && slot.site == Site::kLayer &&
             !std::ranges::any_of(std::views::iota(std::uint32_t{0}, layers_), [&](auto layer) {
               return At(slot, layer) && Applies(rule.layer_types, Type(layer));
             }))) {
          continue;  // a slot with no layer that binds it here
        }
        if (!bound_.emplace(std::pair(i, bind_layer), t.name).second) {
          return Refuse(t.name, "binds a role another tensor binds");
        }
      }
      const bool mismatched_rule =
          match &&
          ((!m_.tensors[match->first].any_part && m_.tensors[match->first].part != t.part) ||
           m_.tensors[match->first].experts != t.experts);
      if (!match || bound_.contains(*match) || mismatched_rule) {
        if (const auto stem = CompanionStem(t.name, t.part); stem && names_.contains(*stem)) {
          if (const auto stem_match = match_rule(*stem)) {
            const TensorRule& stem_rule = m_.tensors[stem_match->first];
            if (stem_rule.any_part && stem_rule.experts == t.experts) {
              auto& list = companions_[*stem];
              if (std::ranges::any_of(list,
                                      [&](const SourceTensor* c) { return c->part == t.part; })) {
                return Refuse(t.name, "binds a companion part another tensor binds");
              }
              list.push_back(&t);
              continue;
            }
          }
        }
        if (!match) {
          // A tensor only a rule's fallback names (a gate_up stacked at its
          // source, whose one scale both the gate's and the up's rules read
          // when their own tensors are absent): the component binds it
          // through that fallback, at a layer the rule's slot is at.
          const bool fallback_target = std::ranges::any_of(m_.tensors, [&](const TensorRule& r) {
            if (r.target || r.target_fallback || r.fallback.empty() || !Present(r.slot))
              return false;
            const auto layer = Match(r.fallback, t.name, layers_);
            if (!layer) return false;
            const SlotRule& at = *FindSlot(m_, r.slot);
            if (at.site == Site::kLayer && Layered(r.fallback) &&
                (!At(at, *layer) || !Applies(r.layer_types, Type(*layer)))) {
              return false;
            }
            return !names_.contains(Expand(r.pattern, *layer));
          });
          if (fallback_target) continue;
          return Refuse(t.name, "matches none of the mapping's tensor rules of the slots it has");
        }
      }
      const TensorRule& rule = m_.tensors[match->first];
      const SlotRule& slot = *FindSlot(m_, rule.slot);
      if (match->second != kShared && slot.site == Site::kLayer &&
          (!At(slot, match->second) || !Applies(rule.layer_types, Type(match->second)))) {
        return Refuse(t.name, std::format("layer {} of type '{}' has no {} {}", match->second,
                                          Type(match->second), rule.slot, rule.role));
      }
      if (match->second == kShared && slot.site == Site::kLayer &&
          !std::ranges::any_of(std::views::iota(std::uint32_t{0}, layers_), [&](auto layer) {
            return At(slot, layer) && Applies(rule.layer_types, Type(layer));
          }))
        return Refuse(t.name, "a shared tensor has no component instance that binds it");
      // A per-layer side input's table, at a layer it is at.
      if (match->second != kShared && slot.site == Site::kSide &&
          !Layers(slot.slot).contains(match->second)) {
        return Refuse(t.name,
                      std::format("layer {} has no side input {}", match->second, rule.slot));
      }
      if ((!rule.any_part && t.part != rule.part) || t.experts != rule.experts) {
        return Refuse(t.name,
                      std::format("holds {}{}, not the rule's {}{}", format::PartRoleName(t.part),
                                  t.experts ? " experts" : "", format::PartRoleName(rule.part),
                                  rule.experts ? " experts" : ""));
      }
      if (!bound_.emplace(*match, t.name).second) {
        return Refuse(t.name, "binds a role another tensor binds");
      }
    }
    return {};
  }

  char Type(std::uint32_t layer) const { return types_.at(layer % types_.size()); }

  // The component of a slot at a stored layer (0 for the others), at a
  // visit of it (a layer slot's).
  std::expected<ComponentRef, std::string> Component(
      const SlotRule& slot, std::uint32_t layer,
      std::optional<std::uint32_t> visit = std::nullopt) {
    ComponentRef c{.kind = std::string(slot.kind), .version = slot.version};
    const bool layered = slot.site == Site::kLayer;
    const char type = layered ? Type(layer) : char{0};
    const LayerAt at{.layer = layer,
                     .layers = layers_,
                     .trailing = trailing_,
                     .types = types_,
                     .visit = visit.value_or(0),
                     .visits = Visits(),
                     .pass = visit ? Pass(*visit) : 0,
                     .passes = visit ? passes_.at(layer) : 1,
                     .at_visit = visit.has_value()};
    std::set<std::string_view> seen;
    for (const ParamRule& r : m_.params) {
      if (r.slot != slot.slot || (type != 0 && !Applies(r.layer_types, type)) ||
          !seen.insert(r.param).second) {
        continue;
      }
      auto v = Resolve(m_, slot.slot, r.param, type, values_, at, folds_, &names_);
      if (!v) {
        return std::unexpected(v.error());
      }
      if (*v) {
        c.params.push_back({.name = std::string(r.param), .value = std::move(**v)});
      }
    }
    for (std::size_t i = 0; i < m_.tensors.size(); ++i) {
      const TensorRule& rule = m_.tensors[i];
      if (rule.slot != slot.slot || rule.unbound || (layered && !Applies(rule.layer_types, type))) {
        continue;
      }
      if (rule.target) {
        // The target's tensor, as its checkpoint names it; the spec's
        // validation binds it in the target's artifact.
        c.weights.push_back(WeightBinding{.role = std::string(rule.role),
                                          .tensor = Expand(rule.pattern, layer),
                                          .part = rule.part,
                                          .experts = rule.experts,
                                          .stage = std::string(target_stage_)});
        continue;
      }
      const std::uint32_t key = Layered(rule.pattern) ? layer : kShared;
      std::string tensor;
      if (const auto found = bound_.find({i, key}); found != bound_.end()) {
        tensor = found->second;
      } else if (rule.target_fallback && !target_stage_.empty()) {
        c.weights.push_back(WeightBinding{
            .role = std::string(rule.role),
            .tensor = Expand(rule.fallback.empty() ? rule.pattern : rule.fallback, layer),
            .part = rule.part,
            .experts = rule.experts,
            .stage = std::string(target_stage_)});
        continue;
      } else if (!rule.fallback.empty()) {
        tensor = Expand(rule.fallback, layer);
        if (!names_.contains(tensor)) {
          if (rule.optional) continue;
          return Refuse(Expand(rule.pattern, layer),
                        std::format("absent, and so is its fallback {}", tensor));
        }
      } else if (rule.optional ||
                 (rule.layer_offset < 0 && std::cmp_less(layer, -rule.layer_offset))) {
        continue;  // optional, or a layer before the pattern's first
      } else {
        return Refuse(ExpandRule(rule, layer), "absent from the source");
      }
      // The part it holds: the rule's, or with any_part the tensor's own.
      const auto held = names_.find(tensor);
      if (held != names_.end() && ((!rule.any_part && held->second->part != rule.part) ||
                                   held->second->experts != rule.experts))
        return Refuse(tensor, "fallback tensor has a different part or expert geometry");
      const format::PartRole part =
          rule.any_part && held != names_.end() ? held->second->part : rule.part;
      c.weights.push_back(WeightBinding{
          .role = std::string(rule.role), .tensor = tensor, .part = part, .experts = rule.experts});
      if (const auto comp_it = companions_.find(tensor); comp_it != companions_.end()) {
        for (const SourceTensor* comp : comp_it->second) {
          if (std::ranges::none_of(c.weights, [&](const WeightBinding& w) {
                return w.role == rule.role && w.part == comp->part && w.stage.empty();
              })) {
            c.weights.push_back(WeightBinding{.role = std::string(rule.role),
                                              .tensor = comp->name,
                                              .part = comp->part,
                                              .experts = comp->experts});
          }
        }
      }
    }
    return c;
  }

  std::expected<std::optional<ComponentRef>, std::string> Only(Site site) {
    for (const SlotRule& s : m_.slots) {
      if (s.site == site && Present(s.slot)) {
        auto c = Component(s, 0);
        if (!c) {
          return std::unexpected(c.error());
        }
        return std::optional<ComponentRef>(std::move(*c));
      }
    }
    return std::optional<ComponentRef>();
  }

 private:
  const Mapping& m_;
  const Source& source_;
  const Values& values_;
  std::uint32_t layers_;
  std::uint32_t trailing_ = 0;
  std::string_view target_stage_;
  std::map<std::string_view, const SourceTensor*> names_;
  std::set<std::string_view> present_;
  std::map<std::string_view, std::set<std::uint32_t>> at_;
  std::map<std::pair<std::size_t, std::uint32_t>, std::string> bound_;  // (rule, layer)
  std::map<std::string, std::vector<const SourceTensor*>, std::less<>> companions_;
  std::span<const std::string> folds_;
  std::string types_;                  // a letter a layer, or the mapping's repeating pattern
  std::vector<std::uint32_t> visits_;  // each visit's stored layer
  std::vector<std::uint32_t> passes_;  // each stored layer's visits
  std::vector<std::uint32_t> pass_;    // each visit's pass
};

std::expected<std::uint64_t, std::string> Count(const ParamValue* v, std::string_view where,
                                                std::uint64_t least, std::uint64_t most) {
  const auto* i = v != nullptr ? std::get_if<std::int64_t>(v) : nullptr;
  if (i == nullptr || *i < 0 || std::cmp_less(*i, least) || std::cmp_greater(*i, most)) {
    return Refuse(where, std::format("not an integer from {} to {}", least, most));
  }
  return static_cast<std::uint64_t>(*i);
}

// Each visit's stored layer (Mapping::schedule, LayerSchedule): a loop's
// prelude, its passes over [start, end) and its coda; a source list's; or,
// when the source states none of the keys, each stored layer once. Every
// stored layer is visited, at most kMaxLayers visits.
std::expected<std::vector<std::uint32_t>, std::string> Visits(const Mapping& m,
                                                              const Values& values,
                                                              std::uint64_t layers) {
  const LayerSchedule& schedule = m.schedule;
  const auto find = [&](std::string_view key) -> const ParamValue* {
    return key.empty() ? nullptr : FindValue(m, values, key);
  };
  const ParamValue* list = find(schedule.visits_key);
  const ParamValue* start = find(schedule.loop_start_key);
  const ParamValue* end = find(schedule.loop_end_key);
  const ParamValue* passes = find(schedule.passes_key);
  const bool loop = start != nullptr || end != nullptr || passes != nullptr;
  std::vector<std::uint32_t> visits;
  if (list != nullptr && loop) {
    return Refuse(schedule.visits_key, "a visit list beside a loop's keys");
  }
  if (list != nullptr) {
    const auto* is = std::get_if<std::vector<std::int64_t>>(list);
    if (is == nullptr || is->empty() || is->size() > kMaxLayers) {
      return Refuse(schedule.visits_key,
                    std::format("not a list of 1 to {} stored layers", kMaxLayers));
    }
    for (const std::int64_t l : *is) {
      if (l < 0 || std::cmp_greater_equal(l, layers)) {
        return Refuse(schedule.visits_key,
                      std::format("a visit of layer {} past the {} stored layers", l, layers));
      }
      visits.push_back(static_cast<std::uint32_t>(l));
    }
  } else if (loop) {
    if (start == nullptr || end == nullptr || passes == nullptr) {
      return Refuse(schedule.passes_key, "a loop without its start, end and passes");
    }
    const auto first = Count(start, schedule.loop_start_key, 0, layers);
    const auto past = Count(end, schedule.loop_end_key, 0, layers);
    const auto n = Count(passes, schedule.passes_key, 1, kMaxLayers);
    if (!first) return std::unexpected(first.error());
    if (!past) return std::unexpected(past.error());
    if (!n) return std::unexpected(n.error());
    if (*first >= *past) {
      return Refuse(schedule.loop_end_key,
                    std::format("a loop [{}, {}) of no stored layer", *first, *past));
    }
    if (layers + ((*n - 1) * (*past - *first)) > kMaxLayers) {
      return Refuse(schedule.passes_key, std::format("more than {} visits", kMaxLayers));
    }
    for (std::uint64_t l = 0; l < *first; ++l) visits.push_back(static_cast<std::uint32_t>(l));
    for (std::uint64_t p = 0; p < *n; ++p)
      for (std::uint64_t l = *first; l < *past; ++l)
        visits.push_back(static_cast<std::uint32_t>(l));
    for (std::uint64_t l = *past; l < layers; ++l) visits.push_back(static_cast<std::uint32_t>(l));
  } else {
    for (std::uint64_t l = 0; l < layers; ++l) visits.push_back(static_cast<std::uint32_t>(l));
  }
  std::vector<bool> seen(layers, false);
  for (const std::uint32_t l : visits) seen[l] = true;
  if (const auto unvisited = std::ranges::find(seen, false); unvisited != seen.end()) {
    return Refuse(schedule.visits_key.empty() ? schedule.passes_key : schedule.visits_key,
                  std::format("stored layer {} is visited by no stage layer",
                              std::distance(seen.begin(), unvisited)));
  }
  return visits;
}

// Infer per-layer types from distinguishing per-layer tensors when a hybrid
// checkpoint (e.g. llama.cpp GGUF for nemotron_h) omits layer_type_key.
std::optional<std::string> InferLayerTypesFromTensors(const Mapping& m, const Source& source,
                                                      std::uint64_t layers) {
  if (m.layer_type_codes.empty() || source.tensors.empty() || layers == 0) return std::nullopt;
  // Find non-optional layered TensorRules whose pattern belongs to exactly one layer type.
  std::vector<std::pair<std::string_view, char>> unique_rules;
  for (const TensorRule& r : m.tensors) {
    if (r.optional || r.layer_types.size() != 1 || !r.pattern.contains(kLayerField)) continue;
    const char type = r.layer_types[0];
    const bool shared = std::ranges::any_of(m.tensors, [&](const TensorRule& other) {
      return other.pattern == r.pattern && other.layer_types != r.layer_types;
    });
    if (!shared) unique_rules.emplace_back(r.pattern, type);
  }
  if (unique_rules.empty()) return std::nullopt;
  std::unordered_set<std::string_view> present;
  present.reserve(source.tensors.size());
  for (const auto& t : source.tensors) present.insert(t.name);
  std::string inferred;
  inferred.reserve(static_cast<std::size_t>(layers));
  for (std::uint64_t il = 0; il < layers; ++il) {
    char matched = 0;
    const std::string layer_str = std::to_string(il);
    for (const auto& [pattern, type] : unique_rules) {
      const std::size_t pos = pattern.find(kLayerField);
      std::string name;
      name.reserve(pattern.size() - kLayerField.size() + layer_str.size());
      name.append(pattern.substr(0, pos));
      name.append(layer_str);
      name.append(pattern.substr(pos + kLayerField.size()));
      if (present.contains(name)) {
        if (matched != 0 && matched != type) return std::nullopt;
        matched = type;
      }
    }
    if (matched == 0) return std::nullopt;
    inferred.push_back(matched);
  }
  return inferred;
}

// Each layer's type: by the layer type key's values (layer_type_key), or
// inferred from distinguishing per-layer tensors, or the mapping's repeating pattern.
std::expected<std::string, std::string> LayerTypes(const Mapping& m, const Source& source,
                                                   const Values& values, std::uint64_t layers,
                                                   std::uint64_t trailing = 0,
                                                   std::span<const std::uint32_t> visits = {}) {
  std::optional<std::uint64_t> interval;
  if (const auto* value = FindValue(m, values, m.layer_type_interval_key)) {
    const auto* integer = std::get_if<std::int64_t>(value);
    if (!integer || *integer <= 0)
      return Refuse(m.layer_type_interval_key, "not a positive interval");
    interval = static_cast<std::uint64_t>(*integer);
  }
  const auto finish = [&](std::string types,
                          bool explicit_types) -> std::expected<std::string, std::string> {
    if (!interval) return types;
    if (!explicit_types) types.resize(static_cast<std::size_t>(layers));
    for (std::uint64_t layer = 0; layer < layers; ++layer) {
      const char type = (layer + 1) % *interval == 0 ? m.layer_types.back() : m.layer_types.front();
      if (explicit_types && types[layer] != type)
        return Refuse(m.layer_type_interval_key, "disagrees with the explicit layer schedule");
      types[layer] = type;
    }
    return types;
  };
  const ParamValue* found = FindValue(m, values, m.layer_type_key);
  if (found == nullptr && !m.layer_flags_key.empty()) {
    if (const auto* value = FindValue(m, values, m.layer_flags_key)) {
      const auto* flags = std::get_if<std::vector<std::int64_t>>(value);
      const bool by_visits = m.schedule.count_is_visits && !visits.empty() && flags != nullptr &&
                             flags->size() == visits.size();
      if (flags == nullptr ||
          (flags->size() != layers && flags->size() != layers + trailing && !by_visits))
        return Refuse(m.layer_flags_key, "not a flag for each layer");
      char other = 0;
      for (const char type : m.layer_types) {
        if (type == m.layer_flag_type) continue;
        if (other != 0 && other != type)
          return Refuse(m.layer_flags_key, "flags do not describe a two-type schedule");
        other = type;
      }
      if (other == 0) return Refuse(m.layer_flags_key, "flags do not describe a two-type schedule");
      std::string types(static_cast<std::size_t>(layers), '\0');
      if (by_visits) {
        for (std::size_t v = 0; v < visits.size(); ++v) {
          const char t = (*flags)[v] != 0 ? m.layer_flag_type : other;
          const std::uint32_t il = visits[v];
          if (types[il] != '\0' && types[il] != t)
            return Refuse(m.layer_flags_key, "looped layer has inconsistent flags across visits");
          types[il] = t;
        }
      } else {
        for (std::uint64_t il = 0; il < layers; ++il)
          types[il] = (*flags)[il] != 0 ? m.layer_flag_type : other;
      }
      return finish(std::move(types), true);
    }
  }
  if (m.layer_type_key.empty()) return finish(std::string(m.layer_types), false);
  if (found != nullptr) {
    if (const auto* str = std::get_if<std::string>(found)) {
      if (str->size() < layers) {
        return Refuse(m.layer_type_key, std::format("not a value for each of {} layers", layers));
      }
      std::string mapped;
      mapped.reserve(static_cast<std::size_t>(layers));
      for (std::uint64_t il = 0; il < layers; ++il) {
        const char ch = (*str)[il];
        if (HasLayerType(m, ch)) {
          mapped.push_back(ch);
          continue;
        }
        const auto code = std::ranges::find_if(m.layer_type_codes, [&](const LayerTypeCode& c) {
          return c.symbol != 0 && c.symbol == ch;
        });
        if (code == m.layer_type_codes.end()) {
          return Refuse(
              m.layer_type_key,
              std::format("layer {}'s '{}' is none of the mapping's layer types", il, ch));
        }
        mapped.push_back(code->type);
      }
      return finish(std::move(mapped), true);
    }
  }
  if (found == nullptr && (interval || (!m.layer_type_codes.empty() && m.layer_types.size() > 1))) {
    if (!interval) {
      if (auto inferred = InferLayerTypesFromTensors(m, source, layers); inferred) {
        return finish(std::move(*inferred), true);
      }
    }
    return finish(std::string(m.layer_types), false);
  }
  const auto* list = found == nullptr ? nullptr : std::get_if<std::vector<std::int64_t>>(found);
  if (list == nullptr || list->size() < layers) {
    return Refuse(m.layer_type_key, std::format("not a value for each of {} layers", layers));
  }
  std::string types;
  for (std::uint64_t il = 0; il < layers; ++il) {
    const auto code = std::ranges::find(m.layer_type_codes, (*list)[il], &LayerTypeCode::value);
    if (code == m.layer_type_codes.end()) {
      return Refuse(m.layer_type_key, std::format("layer {}'s {} is none of the mapping's layer "
                                                  "types",
                                                  il, (*list)[il]));
    }
    types.push_back(code->type);
  }
  return finish(std::move(types), true);
}

// The per-layer lists of Mapping::layer_values against the layer types.
std::expected<void, std::string> CheckLayerValues(const Mapping& m, const Values& values,
                                                  std::string_view types, std::uint64_t layers) {
  const auto real = [](const ParamValue* v) -> std::optional<double> {
    if (v == nullptr) return std::nullopt;
    if (const auto* d = std::get_if<double>(v)) return *d;
    if (const auto* i = std::get_if<std::int64_t>(v)) return static_cast<double>(*i);
    return std::nullopt;
  };
  for (const LayerValueRequirement& rule : m.layer_values) {
    const ParamValue* found = FindValue(m, values, rule.key);
    if (found == nullptr) {
      if (rule.confirms_types && FindValue(m, values, m.layer_type_key) == nullptr)
        return Refuse(rule.key,
                      std::format("neither it nor {} states the layer schedule", m.layer_type_key));
      continue;
    }
    std::vector<double> entries;
    if (const auto* reals = std::get_if<std::vector<double>>(found)) {
      entries = *reals;
    } else if (const auto* ints = std::get_if<std::vector<std::int64_t>>(found)) {
      for (const auto i : *ints) entries.push_back(static_cast<double>(i));
    }
    if (entries.size() != layers)
      return Refuse(rule.key, std::format("not a value for each of {} layers", layers));
    auto scalar = real(FindValue(m, values, rule.equals_key));
    // Not stated: the value the parameter chain resolves it to, its literal
    // fallback after the rule that reads the key (Muse's rotary base 500000).
    for (std::size_t i = 0; !scalar && i < m.params.size(); ++i) {
      const ParamRule& from = m.params[i];
      if (from.slot.empty() || !MatchesCanonicalKey(m, from.key, rule.equals_key)) continue;
      for (std::size_t j = i + 1; j < m.params.size(); ++j) {
        const ParamRule& fallback = m.params[j];
        if (fallback.slot == from.slot && fallback.param == from.param &&
            fallback.layer_types == from.layer_types && fallback.key.empty() &&
            fallback.numerator_key.empty() && fallback.tensor.empty() &&
            fallback.when_key.empty() && !fallback.when_layer &&
            fallback.type == ValueType::kReal) {
          scalar = fallback.value.real;
          break;
        }
      }
    }
    if (!scalar) return Refuse(rule.key, std::format("{} is not stated", rule.equals_key));
    for (std::uint64_t il = 0; il < layers; ++il) {
      const bool zero = types.at(il % types.size()) == rule.zero_type;
      if (zero ? entries[il] != 0.0 : entries[il] != *scalar)
        return Refuse(rule.key, std::format("layer {}'s value disagrees with its layer type", il));
    }
  }
  return {};
}

// A layer-flag list (layer_flags_key): one flag a layer, set exactly at
// the layers of layer_flag_type.
std::expected<void, std::string> CheckLayerFlags(const Mapping& m, const Values& values,
                                                 std::string_view types, std::uint64_t layers,
                                                 std::uint64_t trailing = 0,
                                                 std::span<const std::uint32_t> visits = {}) {
  if (m.layer_flags_key.empty()) {
    return {};
  }
  const ParamValue* found = FindValue(m, values, m.layer_flags_key);
  if (found == nullptr) {
    return {};
  }
  const auto* flags = std::get_if<std::vector<std::int64_t>>(found);
  const bool by_visits = m.schedule.count_is_visits && !visits.empty() && flags != nullptr &&
                         flags->size() == visits.size();
  if (flags == nullptr ||
      (flags->size() != layers && flags->size() != layers + trailing && !by_visits)) {
    return Refuse(m.layer_flags_key, std::format("not a flag for each of {} layers", layers));
  }
  if (by_visits) {
    for (std::size_t v = 0; v < visits.size(); ++v) {
      const bool typed = types.at(visits[v] % types.size()) == m.layer_flag_type;
      if (((*flags)[v] != 0) != typed) {
        return Refuse(
            m.layer_flags_key,
            std::format("visit {} (layer {}) is not of the mapping's layer types (\"{}\")", v,
                        visits[v], m.layer_types));
      }
    }
    return {};
  }
  for (std::uint64_t il = 0; il < layers; ++il) {
    const bool typed = types.at(il % types.size()) == m.layer_flag_type;
    if (((*flags)[il] != 0) != typed) {
      return Refuse(m.layer_flags_key, std::format("layer {} is not of the mapping's layer types "
                                                   "(\"{}\")",
                                                   il, m.layer_types));
    }
  }
  return {};
}

// A stage the mapping makes of the source with `values` and `extra` (the
// composition's facts): its layers, embedding, heads and stream, its
// folds; not its name, role, artifact or reads.
struct Made {
  Stage stage;
};
std::expected<Made, std::string> MakeStage(const Mapping& mapping, const Source& source,
                                           std::span<const SourceValue> values,
                                           std::span<const SourceValue> extra,
                                           std::string_view target_stage) {
  if (auto ok = ValidateMapping(mapping); !ok) {
    return std::unexpected(ok.error());
  }
  if (!mapping.containers.empty() && !std::ranges::contains(mapping.containers, source.container))
    return Refuse("source", "container has no variant of this mapping");
  if (!MatchesArchitecture(mapping, source.architecture)) {
    return Refuse("source", std::format("architecture {}, not the mapping's {}",
                                        source.architecture, mapping.architecture));
  }
  if (source.tensors.size() > kMaxSourceTensors ||
      values.size() + extra.size() > kMaxSourceValues) {
    return Refuse("source", "too many tensors or values");
  }
  Values by_key;
  for (const auto list : {values, extra}) {
    for (const SourceValue& v : list) {
      if (!IsText(v.key) || !by_key.emplace(v.key, &v.value).second) {
        return Refuse(v.key, "an invalid key, or a key twice");
      }
    }
  }
  const ParamValue* found = FindValue(mapping, by_key, mapping.layer_count_key);
  auto layers = Count(found, mapping.layer_count_key, 1, kMaxLayers);
  if (!layers && found == nullptr && !mapping.layer_type_key.empty()) {
    if (const ParamValue* sched = FindValue(mapping, by_key, mapping.layer_type_key)) {
      std::size_t count = 0;
      if (const auto* ints = std::get_if<std::vector<std::int64_t>>(sched)) {
        count = ints->size();
      } else if (const auto* text = std::get_if<std::string>(sched)) {
        count = text->size();
      }
      if (count >= 1 && count <= kMaxLayers) {
        layers = static_cast<std::uint64_t>(count);
      }
    }
  }
  if (!layers) {
    return std::unexpected(layers.error());
  }
  // The trailing layers the stage does not hold (Mapping::trailing_layers_key).
  std::uint64_t trailing_layers = 0;
  if (!mapping.trailing_layers_key.empty() && source.container == "gguf") {
    if (const ParamValue* tv = FindValue(mapping, by_key, mapping.trailing_layers_key);
        tv != nullptr) {
      const auto trailing = Count(tv, mapping.trailing_layers_key, 0, kMaxLayers);
      if (!trailing) return std::unexpected(trailing.error());
      if (*trailing >= *layers)
        return Refuse(mapping.trailing_layers_key, "trailing layers leave the stage no layer");
      trailing_layers = *trailing;
      *layers -= trailing_layers;
    }
  }
  if (mapping.schedule.count_is_visits) {
    const ParamValue* start = FindValue(mapping, by_key, mapping.schedule.loop_start_key);
    const ParamValue* end = FindValue(mapping, by_key, mapping.schedule.loop_end_key);
    const ParamValue* passes = FindValue(mapping, by_key, mapping.schedule.passes_key);
    if (start == nullptr || end == nullptr || passes == nullptr) {
      return Refuse(mapping.schedule.passes_key, "a loop without its start, end and passes");
    }
    const auto first = Count(start, mapping.schedule.loop_start_key, 0, *layers);
    const auto past = Count(end, mapping.schedule.loop_end_key, 0, *layers);
    const auto n = Count(passes, mapping.schedule.passes_key, 1, kMaxLayers);
    if (!first) return std::unexpected(first.error());
    if (!past) return std::unexpected(past.error());
    if (!n) return std::unexpected(n.error());
    if (*first >= *past) {
      return Refuse(mapping.schedule.loop_end_key,
                    std::format("a loop [{}, {}) of no stored layer", *first, *past));
    }
    const std::uint64_t extra_visits = (*n - 1) * (*past - *first);
    if (extra_visits >= *layers || *layers - extra_visits < *past) {
      return Refuse(mapping.layer_count_key, "visited layer count disagrees with its loop bounds");
    }
    *layers -= extra_visits;
  }
  if (auto ok = CheckRequirements(mapping, by_key); !ok) {
    return std::unexpected(ok.error());
  }
  auto visits = Visits(mapping, by_key, *layers);
  if (!visits) return std::unexpected(visits.error());
  auto types = LayerTypes(mapping, source, by_key, *layers, trailing_layers, *visits);
  if (!types) return std::unexpected(types.error());
  if (auto ok = CheckLayerFlags(mapping, by_key, *types, *layers, trailing_layers, *visits); !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = CheckLayerValues(mapping, by_key, *types, *layers); !ok) {
    return std::unexpected(ok.error());
  }
  std::vector<std::string> effective_folds = source.folds;
  for (const FoldRule& f : mapping.folds)
    if (!f.imported && f.container == source.container &&
        !std::ranges::contains(effective_folds, f.fold))
      effective_folds.emplace_back(f.fold);
  Synthesis syn(mapping, source, by_key, static_cast<std::uint32_t>(*layers), target_stage,
                std::move(*types), effective_folds, std::move(*visits),
                static_cast<std::uint32_t>(trailing_layers));
  if (auto ok = syn.Gate(); !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = syn.Bind(); !ok) {
    return std::unexpected(ok.error());
  }

  Made made;
  Stage& stage = made.stage;
  const auto pseudo =
      [&](std::string_view slot,
          std::string_view param) -> std::expected<std::optional<ParamValue>, std::string> {
    return Resolve(mapping, slot, param, 0, by_key);
  };
  const auto count = [&](std::string_view slot, std::string_view param, std::uint64_t least,
                         std::uint64_t most,
                         std::uint64_t absent) -> std::expected<std::uint64_t, std::string> {
    auto v = pseudo(slot, param);
    if (!v) {
      return std::unexpected(v.error());
    }
    if (!*v) {
      return absent;
    }
    return Count(&**v, std::format("{}.{}", slot, param), least, most);
  };
  auto context = count(kStageSlot, "context", 1, kMaxContext, 0);
  if (context && *context == 0 && !mapping.context_key.empty()) {
    if (const ParamValue* cv = FindValue(mapping, by_key, mapping.context_key); cv != nullptr) {
      context = Count(cv, mapping.context_key, 1, kMaxContext);
    }
  }
  auto width = count(kStreamSlot, "width", 1, kMaxWidth, 0);
  auto streams = count(kStreamSlot, "streams", 1, kMaxStreams, 1);
  auto inject_count = count(kStageSlot, "inject_layer_count", 0, 8, 0);
  if (!context) return std::unexpected(context.error());
  if (!width) return std::unexpected(width.error());
  if (!streams) return std::unexpected(streams.error());
  if (!inject_count) return std::unexpected(inject_count.error());
  stage.context = static_cast<std::uint32_t>(*context);
  stage.stream.width = *width;
  stage.stream.streams = static_cast<std::uint32_t>(*streams);
  if (*inject_count > 0) {
    if (*inject_count > *layers) return Refuse("stage.inject_layer_count", "exceeds layer count");
    stage.inject_layers.reserve(static_cast<std::size_t>(*inject_count));
    for (std::uint64_t l = 0; l < *inject_count; ++l)
      stage.inject_layers.push_back(static_cast<std::uint32_t>(l));
  }
  auto softcap = pseudo(kHeadsSlot, "softcap");
  if (!softcap) {
    return std::unexpected(softcap.error());
  }
  if (*softcap) {
    stage.heads.softcap = std::get<double>(**softcap);
  } else if (!mapping.softcap_key.empty()) {
    if (const ParamValue* sv = FindValue(mapping, by_key, mapping.softcap_key); sv != nullptr) {
      if (const auto* d = std::get_if<double>(sv)) {
        stage.heads.softcap = *d;
      } else if (const auto* i = std::get_if<std::int64_t>(sv)) {
        stage.heads.softcap = static_cast<double>(*i);
      } else {
        return Refuse(mapping.softcap_key, "not a number");
      }
    }
  }

  auto embedding = syn.Only(Site::kEmbedding);
  if (!embedding) {
    return std::unexpected(embedding.error());
  }
  stage.embedding = std::move(*embedding);
  auto mixing = syn.Only(Site::kMixing);
  if (!mixing) {
    return std::unexpected(mixing.error());
  }
  stage.stream.mixing = std::move(*mixing);
  for (const SlotRule& s : mapping.slots) {
    if (s.site != Site::kSide || !syn.Present(s.slot)) {
      continue;
    }
    // The stage layers that read it: every visit of a stored layer it is at.
    const auto& at = syn.Layers(s.slot);
    if (s.per_layer) {
      // A side input a stored layer, of that layer's tensors.
      for (const std::uint32_t il : at) {
        auto c = syn.Component(s, il);
        if (!c) {
          return std::unexpected(
              std::format("side input {} of layer {}: {}", s.slot, il, c.error()));
        }
        stage.side.push_back({.name = std::format("{}_{}", s.slot, il),
                              .source = std::move(*c),
                              .layers = syn.VisitsOf(il)});
      }
      continue;
    }
    auto c = syn.Component(s, 0);
    if (!c) {
      return std::unexpected(std::format("side input {}: {}", s.slot, c.error()));
    }
    std::vector<std::uint32_t> readers;
    for (std::uint32_t v = 0; v < syn.Visits(); ++v)
      if (at.contains(syn.StoredLayer(v))) readers.push_back(v);
    stage.side.push_back(
        {.name = std::string(s.slot), .source = std::move(*c), .layers = std::move(readers)});
  }
  // A stage layer a visit: its stored layer's components at its pass.
  stage.layers.resize(syn.Visits());
  for (std::uint32_t visit = 0; visit < syn.Visits(); ++visit) {
    const std::uint32_t il = syn.StoredLayer(visit);
    for (const SlotRule& s : mapping.slots) {
      if (s.site != Site::kLayer || !syn.At(s, il) || syn.Pass(visit) < s.from_pass) {
        continue;
      }
      auto c = syn.Component(s, il, visit);
      if (!c) {
        return std::unexpected(
            visit == il ? std::format("layer {}: {}", visit, c.error())
                        : std::format("layer {} (stored layer {}): {}", visit, il, c.error()));
      }
      stage.layers[visit].components.push_back(std::move(*c));
    }
  }
  auto final_norm = syn.Only(Site::kFinalNorm);
  auto output = syn.Only(Site::kOutput);
  if (!final_norm || !output) {
    return std::unexpected(!final_norm ? final_norm.error() : output.error());
  }
  stage.heads.final_norm = std::move(*final_norm);
  stage.heads.output = std::move(*output);
  // The stage's folds: its container converter's and its importer's (the
  // latter validated against the catalog with the spec), sorted by
  // Canonicalize.
  for (const FoldRule& f : mapping.folds) {
    if (!f.imported && f.container == source.container &&
        !std::ranges::contains(stage.folds, f.fold)) {
      stage.folds.emplace_back(f.fold);
    }
  }
  for (const std::string& f : source.folds) {
    if (!std::ranges::contains(stage.folds, f)) {
      stage.folds.push_back(f);
    }
  }
  return made;
}

}  // namespace

bool IsSourceKey(std::string_view key) { return IsText(key); }

std::expected<Datum, std::string> SourceValuesEnv::Value(std::string_view name) const {
  const auto found = std::ranges::find(values_, name, &SourceValue::key);
  return found == values_.end() ? Datum() : View(found->value);
}

namespace {
template <typename Rule>
std::expected<std::span<const Rule>, std::string> ContextRules(
    const Mapping& mapping, PolicyContext context, std::span<const Rule> SourceDialect::* member,
    std::span<const Rule> fallback) {
  if (mapping.dialects.empty() || (context.architecture.empty() && context.container.empty()))
    return fallback;
  if (context.container.empty()) return std::unexpected("policy source context lacks a container");
  const bool has_architecture = !context.architecture.empty();
  // Container-only calls are an explicit canonical-architecture default.
  // ContextRules below accepts it only if every dialect for that container
  // selects the same static rule span.
  if (!has_architecture) context.architecture = mapping.architecture;
  if (has_architecture) {
    if (const auto* dialect = FindSourceDialect(mapping, context.architecture, context.container)) {
      const auto selected = dialect->*member;
      return selected.empty() ? fallback : selected;
    }
  }
  if (context.architecture != mapping.architecture)
    return std::unexpected("policy source context has no mapping dialect");
  std::span<const Rule> selected{};
  bool found = false;
  for (const auto& dialect : mapping.dialects) {
    if (dialect.container != context.container) continue;
    const auto declared = dialect.*member;
    const auto candidate = declared.empty() ? fallback : declared;
    if (found && (selected.data() != candidate.data() || selected.size() != candidate.size()))
      return std::unexpected("policy source context is ambiguous");
    selected = candidate;
    found = true;
  }
  if (!found) return std::unexpected("policy source context has no mapping dialect");
  return selected;
}
}  // namespace

std::expected<std::span<const PolicyRule>, std::string> PolicyRules(const Mapping& mapping,
                                                                    PolicyContext context) {
  return ContextRules(mapping, context, &SourceDialect::policies, mapping.policies);
}

std::expected<std::string_view, std::string> DefaultPolicy(const Mapping& mapping,
                                                           std::span<const SourceValue> values,
                                                           const Envelope& envelope,
                                                           PolicyContext context) {
  auto rule = DefaultRule(mapping, values, envelope, context);
  if (!rule) {
    return std::unexpected(rule.error());
  }
  return *rule == nullptr ? std::string_view{} : (*rule)->text;
}

std::expected<const PolicyRule*, std::string> DefaultRule(const Mapping& mapping,
                                                          std::span<const SourceValue> values,
                                                          const Envelope& envelope,
                                                          PolicyContext context) {
  if (auto ok = ValidateMapping(mapping); !ok) {
    return std::unexpected(ok.error());
  }
  Values by_key;
  for (const SourceValue& v : values) {
    if (!IsText(v.key) || !by_key.emplace(v.key, &v.value).second) {
      return Refuse(v.key, "an invalid key, or a key twice");
    }
  }
  auto policies = PolicyRules(mapping, context);
  if (!policies) return std::unexpected(policies.error());
  for (const PolicyRule& p : *policies) {
    if (!p.container.empty() && p.container != context.container) {
      continue;
    }
    auto holds = Holds(mapping, p.gate, p.gate_absent, by_key);
    if (!holds) {
      return std::unexpected(holds.error());
    }
    const auto within = [](std::uint32_t bound, std::uint32_t value) {
      return bound == 0 || (value != 0 && value <= bound);
    };
    if (*holds && within(p.max_context, envelope.context) && within(p.max_slots, envelope.slots)) {
      return &p;
    }
  }
  return nullptr;
}

namespace {
constexpr std::array kHfProvenance{
    AuxiliaryNamespace{"architectures", "transformers class provenance"},
    AuxiliaryNamespace{"transformers_version", "transformers writer version provenance"},
    AuxiliaryNamespace{"model_type", "transformers model type provenance"},
    AuxiliaryNamespace{"_name_or_path", "transformers loader provenance"},
    AuxiliaryNamespace{"_commit_hash", "transformers loader provenance"},
    AuxiliaryNamespace{"_attn_implementation", "transformers attention kernel choice"},
    AuxiliaryNamespace{"_attn_implementation_autoset", "transformers attention kernel choice"},
    AuxiliaryNamespace{"_torchspec_version", "training tool version provenance"},
    AuxiliaryNamespace{"fitq.", "FITQ container provenance metadata"},
    AuxiliaryNamespace{"is_multimodal",
                       "whether the release carries media components "
                       "(their tensors are the mapping's to exclude)"},
    AuxiliaryNamespace{"language_model_only",
                       "whether the release carries media components "
                       "(their tensors are the mapping's to exclude)"},
    AuxiliaryNamespace{"torch_dtype", "checkpoint nominal dtype; tensors state their own"},
    AuxiliaryNamespace{"dtype", "checkpoint nominal dtype; tensors state their own"},
    AuxiliaryNamespace{"use_cache", "transformers generation cache default"},
    AuxiliaryNamespace{"cache_implementation", "transformers cache implementation"},
    AuxiliaryNamespace{"return_dict", "transformers output container option"},
    AuxiliaryNamespace{"output_attentions", "transformers output option"},
    AuxiliaryNamespace{"output_hidden_states", "transformers output option"},
    AuxiliaryNamespace{"output_router_logits", "router training loss output"},
    AuxiliaryNamespace{"router_aux_loss_coef", "router training loss weight"},
    AuxiliaryNamespace{"router_z_loss_coef", "router training loss weight"},
    AuxiliaryNamespace{"chunk_size_feed_forward", "feed-forward chunking: the same products"},
    AuxiliaryNamespace{"pretraining_tp", "pretraining tensor-parallel slicing: the same products"},
    AuxiliaryNamespace{"id2label.", "classification head labels"},
    AuxiliaryNamespace{"label2id.", "classification head labels"},
    AuxiliaryNamespace{"problem_type", "classification head training objective"},
    AuxiliaryNamespace{"initializer_range", "weight initializer scale"},
    AuxiliaryNamespace{"initializer_factor", "weight initializer scale"},
    AuxiliaryNamespace{"attention_dropout", "training dropout"},
    AuxiliaryNamespace{"dropout", "training dropout"},
    AuxiliaryNamespace{"bos_token_id", "tokenizer framing"},
    AuxiliaryNamespace{"eos_token_id", "tokenizer framing"},
    AuxiliaryNamespace{"pad_token_id", "tokenizer framing"},
    AuxiliaryNamespace{"sep_token_id", "tokenizer framing"},
    AuxiliaryNamespace{"image_token_id", "media token of a component outside the import"},
    AuxiliaryNamespace{"image_token_index", "media token of a component outside the import"},
    AuxiliaryNamespace{"video_token_id", "media token of a component outside the import"},
    AuxiliaryNamespace{"audio_token_id", "media token of a component outside the import"},
    AuxiliaryNamespace{"vision_start_token_id", "media token of a component outside the import"},
    AuxiliaryNamespace{"vision_end_token_id", "media token of a component outside the import"},
    AuxiliaryNamespace{"boi_token_id", "media token of a component outside the import"},
    AuxiliaryNamespace{"eoi_token_id", "media token of a component outside the import"},
    AuxiliaryNamespace{"boi_token_index", "media token of a component outside the import"},
    AuxiliaryNamespace{"eoi_token_index", "media token of a component outside the import"},
    AuxiliaryNamespace{"boa_token_id", "media token of a component outside the import"},
    AuxiliaryNamespace{"eoa_token_id", "media token of a component outside the import"},
    AuxiliaryNamespace{"eoa_token_index", "media token of a component outside the import"},
    AuxiliaryNamespace{"vision_soft_tokens_per_image",
                       "media tokens of a component outside the import"},
    AuxiliaryNamespace{"mm_tokens_per_image", "media tokens of a component outside the import"},
    AuxiliaryNamespace{"generation_config.", "generation defaults (sampling, not the model)"},
    AuxiliaryNamespace{"preprocessor_config.", "multimodal processor configuration"},
    // A media sub-config given as null: the component is absent (a present
    // one's keys are "<name>_config.<key>", which the mapping classifies).
    AuxiliaryNamespace{"audio_config", "an absent audio component"},
    AuxiliaryNamespace{"vision_config", "an absent vision component"},
    AuxiliaryNamespace{"do_sample", "generation default"},
    AuxiliaryNamespace{"temperature", "generation default"},
    AuxiliaryNamespace{"top_k", "generation default"},
    AuxiliaryNamespace{"top_p", "generation default"},
    AuxiliaryNamespace{"typical_p", "generation default"},
    AuxiliaryNamespace{"repetition_penalty", "generation default"},
    AuxiliaryNamespace{"length_penalty", "generation default"},
    AuxiliaryNamespace{"max_length", "generation default"},
    AuxiliaryNamespace{"min_length", "generation default"},
};
constexpr std::array kDiffusersProvenance{
    AuxiliaryNamespace{"_class_name", "diffusers class provenance"},
    AuxiliaryNamespace{"_diffusers_version", "diffusers writer version provenance"},
    AuxiliaryNamespace{"_name_or_path", "diffusers loader provenance"},
    AuxiliaryNamespace{"_use_default_values", "diffusers defaulted keys record"},
};
bool ProvenanceMatch(std::string_view key, std::string_view entry) {
  return entry.ends_with('.') ? key.starts_with(entry) : key == entry;
}
// The sub-configs a composite transformers config nests whole model configs
// under (the text model's, and its media components'), whose leaves are
// read as the same keys at the top level. Any other "<name>_config." (a
// router's, a quantizer's) is its own namespace: a leaf there such as
// `top_k` is not the generation default of that name.
constexpr std::array<std::string_view, 5> kModelSubConfigs{
    "text_config", "llm_config", "vision_config", "audio_config", "thinker_config"};
}  // namespace

std::span<const AuxiliaryNamespace> HfProvenanceKeys() { return kHfProvenance; }
std::span<const AuxiliaryNamespace> DiffusersProvenanceKeys() { return kDiffusersProvenance; }

std::optional<std::size_t> ProvenanceIndex(std::span<const AuxiliaryNamespace> keys,
                                           std::string_view key) {
  // At most a few nesting levels; a key is bounded by the readers.
  for (std::size_t depth = 0; depth < 4; ++depth) {
    for (std::size_t i = 0; i < keys.size(); ++i)
      if (ProvenanceMatch(key, keys[i].prefix)) return i;
    const auto dot = key.find('.');
    if (dot == std::string_view::npos ||
        !std::ranges::contains(kModelSubConfigs, key.substr(0, dot)))
      break;
    key.remove_prefix(dot + 1);
  }
  return std::nullopt;
}

std::span<const Mapping* const> Mappings() {
  static const std::array all = {&mappings::Gemma2Mapping(),
                                 &mappings::Gemma3Mapping(),
                                 &mappings::Gemma4Mapping(),
                                 &mappings::Gemma4AssistantMapping(),
                                 &mappings::EmbeddingGemma2Mapping(),
                                 &mappings::Qwen38Mapping(),
                                 &mappings::Qwen38MtpMapping(),
                                 &mappings::Dsv4Mapping(),
                                 &mappings::DsparkMapping(),
                                 &mappings::Dspark41GgufMapping(),
                                 &mappings::Dsv41Mapping(),
                                 &mappings::Dsv41GgufMapping(),
                                 &mappings::DsparkV41Mapping(),
                                 &mappings::Qwen2Mapping(),
                                 &mappings::ColQwenTextMapping(),
                                 &mappings::Qwen3Mapping(),
                                 &mappings::Qwen35Mapping(),
                                 &mappings::Qwen35MoeGgufMapping(),
                                 &mappings::ClefBackboneMapping(),
                                 &mappings::Qwen3OmniMoeMapping(),
                                 &mappings::LlamaMapping(),
                                 &mappings::MistralMapping(),
                                 &mappings::Ministral3Mapping(),
                                 &mappings::Phi3Mapping(),
                                 &mappings::CommandRMapping(),
                                 &mappings::Cohere2Mapping(),
                                 &mappings::GraniteMapping(),
                                 &mappings::KimiLinearMapping(),
                                 &mappings::DeepSeek2Mapping(),
                                 &mappings::Mistral4Mapping(),
                                 &mappings::Mistral5Mapping(),
                                 &mappings::Mistral5PixtralMapping(),
                                 &mappings::Mistral5MtpMapping(),
                                 &mappings::Glm5NextMapping(),
                                 &mappings::Glm5MtpMapping(),
                                 &mappings::QwenImageVaeMapping(),
                                 &mappings::MiniMaxH3VaeEncoderMapping(),
                                 &mappings::MingTransformerMapping(),
                                 &mappings::VisionClipMapping(),
                                 &mappings::SiglipMapping(),
                                 &mappings::SiglipTextMapping(),
                                 &mappings::XlmRobertaClassifierMapping(),
                                 &mappings::VisionSiglipMapping(),
                                 &mappings::VisionQwen25Mapping(),
                                 &mappings::VisionQwen3VlNativeMapping(),
                                 &mappings::VisionQwen3VlTrellisMapping(),
                                 &mappings::VisionRadioMapping(),
                                 &mappings::VisionDsv41Mapping(),
                                 &mappings::VisionGlm5Mapping(),
                                 &mappings::VisionInklingMapping(),
                                 &mappings::VisionMuseGlimmerMapping(),
                                 &mappings::VisionQwenOmniMapping(),
                                 &mappings::AudioClipMapping(),
                                 &mappings::AudioGemma4Mapping(),
                                 &mappings::AudioQwenOmniMapping(),
                                 &mappings::NemotronHMapping(),
                                 &mappings::Lfm2Mapping(),
                                 &mappings::Lfm2MoeMapping(),
                                 &mappings::GptOssMapping(),
                                 &mappings::Mimo2Mapping(),
                                 &mappings::Llama4Mapping(),
                                 &mappings::MuseGlimmerMapping(),
                                 &mappings::MiniCpm5MoeMapping(),
                                 &mappings::Eagle3Mapping(),
                                 &mappings::Mistral4EagleMapping(),
                                 &mappings::Dflash2GgufMapping(),
                                 &mappings::Dflash2HfMapping(),
                                 &mappings::DsparkDenseGgufMapping(),
                                 &mappings::DsparkHfMapping(),
                                 &mappings::DsparkPrismGgufMapping(),
                                 &mappings::Inkling2DsparkMapping(),
                                 &mappings::Inkling2DsparkGgufMapping(),
                                 &mappings::LiLiCorrGgufMapping(),
                                 &mappings::LiLiCorrHfMapping(),
                                 &mappings::Qwen35MtpMapping(),
                                 &mappings::Qwen35MoeMtpMapping(),
                                 &mappings::Qwen3TtsCodecMapping(),
                                 &mappings::Qwen3TtsTalkerMapping(),
                                 &mappings::Qwen3TtsPredictorMapping(),
                                 &mappings::Qwen3TtsSpeakerMapping(),
                                 &mappings::BreezeTtsBackboneMapping(),
                                 &mappings::BreezeTtsPredictorMapping(),
                                 &mappings::BreezeTtsTextEncoderMapping(),
                                 &mappings::InklingMapping(),
                                 &mappings::KokoroPredictorMapping(),
                                 &mappings::KokoroAcousticMapping(),
                                 &mappings::KokoroSourceMapping(),
                                 &mappings::KokoroGeneratorMapping(),
                                 &mappings::WhisperEncoderMapping(),
                                 &mappings::WhisperCrossKvMapping(),
                                 &mappings::WhisperDecoderMapping()};
  return all;
}

const SourceDialect* FindSourceDialect(const Mapping& mapping, std::string_view architecture,
                                       std::string_view container) {
  const SourceDialect* found = nullptr;
  for (const auto& dialect : mapping.dialects) {
    if (dialect.architecture != architecture || dialect.container != container) continue;
    if (found) return nullptr;
    found = &dialect;
  }
  return found;
}

std::optional<std::string_view> StageContextCause(const Mapping& mapping,
                                                  std::string_view source_architecture,
                                                  std::string_view container,
                                                  const ModelSpec& model) {
  const SourceDialect* d = FindSourceDialect(mapping, source_architecture, container);
  if (d == nullptr || model.stages.empty()) return std::nullopt;
  for (const ContextCause& cause : d->context_causes) {
    bool seen = false;
    bool stated = false;
    bool bounded = cause.present.empty();
    for (const Layer& layer : model.stages.front().layers)
      for (const ComponentRef& c : layer.components) {
        if (c.kind != cause.kind) continue;
        seen = true;
        stated = stated || c.Find(cause.param) != nullptr;
        bounded = bounded || c.Find(cause.present) != nullptr;
      }
    if (seen && !stated && bounded) return cause.text;
  }
  return std::nullopt;
}

bool SupportsSource(const Mapping& mapping, std::string_view architecture,
                    std::string_view container) {
  if (!mapping.dialects.empty()) return FindSourceDialect(mapping, architecture, container);
  return MatchesArchitecture(mapping, architecture) &&
         std::ranges::contains(mapping.containers, container);
}

std::span<const FoldRule> SourceFolds(const Mapping& mapping, std::string_view architecture,
                                      std::string_view container) {
  if (mapping.dialects.empty()) return mapping.folds;
  const auto* dialect = FindSourceDialect(mapping, architecture, container);
  return dialect ? dialect->folds : std::span<const FoldRule>{};
}

std::expected<ResolvedMapping, std::string> ResolveSourceMapping(const Mapping& canonical,
                                                                 std::string_view architecture,
                                                                 std::string_view container) {
  ResolvedMapping out(canonical);
  if (canonical.dialects.empty()) return out;
  const auto* d = FindSourceDialect(canonical, architecture, container);
  if (!d) return Refuse(architecture, "missing or ambiguous source dialect");
  if (d->complete_params && (!d->overrides.empty() || !d->defaults.empty()))
    return Refuse(architecture,
                  "a complete source parameter table cannot append or override rules");
  std::size_t rule_count =
      canonical.params.size() + canonical.tensors.size() + canonical.slots.size();
  bool within_rule_limit = rule_count <= kMaxMappingRules;
  const auto count_rules = [&](std::size_t size) {
    if (size > kMaxMappingRules - std::min(rule_count, kMaxMappingRules)) {
      within_rule_limit = false;
      return;
    }
    rule_count += size;
  };
  count_rules(d->source_architectures.size());
  count_rules(d->layer_type_codes.size());
  count_rules(d->keys.size());
  count_rules(d->overrides.size());
  count_rules(d->params.size());
  count_rules(d->defaults.size());
  count_rules(d->tensors.size());
  count_rules(d->parts.size());
  count_rules(d->slots.size());
  count_rules(d->folds.size());
  count_rules(d->tensor_aliases.size());
  count_rules(d->key_aliases.size());
  count_rules(d->auxiliary.size());
  count_rules(d->requirements.size());
  count_rules(d->semantic.size());
  count_rules(d->ignored_tensors.size());
  count_rules(d->null_semantics.size());
  count_rules(d->ignored_tensor_prefixes.size());
  count_rules(d->tensor_presence.size());
  count_rules(d->policies.size());
  count_rules(d->gates.size());
  count_rules(d->lists.size());
  count_rules(d->encodings.size());
  count_rules(d->shapes.size());
  count_rules(d->row_indices.size());
  count_rules(d->semantic_tensors.size());
  count_rules(d->draft_values.size());
  if (!within_rule_limit) return Refuse(architecture, "too many source dialect rules");
  for (const auto& key : d->keys) {
    if (!IsText(key.canonical) || !IsText(key.source) ||
        std::ranges::count(d->keys, key.canonical, &SourceKey::canonical) != 1)
      return Refuse(architecture, "invalid or duplicate source key spelling");
    const bool scalar = key.canonical == canonical.layer_count_key ||
                        key.canonical == canonical.context_key ||
                        key.canonical == canonical.softcap_key ||
                        key.canonical == canonical.schedule.loop_start_key ||
                        key.canonical == canonical.schedule.loop_end_key ||
                        key.canonical == canonical.schedule.passes_key ||
                        key.canonical == canonical.schedule.visits_key;
    const bool parameter = std::ranges::any_of(canonical.params, [&](const auto& p) {
      return key.canonical == p.key || key.canonical == p.numerator_key ||
             key.canonical == p.divisor_key || key.canonical == p.when_key;
    });
    if (!scalar && !parameter)
      return Refuse(key.canonical, "source spelling has no supported canonical input");
  }
  const auto key = [&](std::string_view input) {
    const auto at = std::ranges::find(d->keys, input, &SourceKey::canonical);
    return at == d->keys.end() ? input : at->source;
  };
  auto& m = out.mapping;
  // Preserve the emitted source identity, including a text subarchitecture.
  m.architecture = d->execution_architecture.empty() ? d->architecture : d->execution_architecture;
  m.source_architectures = d->source_architectures;
  m.containers = std::span(&d->container, 1);
  m.dialects = {};
  m.key_prefix = d->key_prefix;
  m.unprefixed_keys = d->unprefixed_keys;
  m.tensor_prefix = d->tensor_prefix;
  m.source_key_prefix = d->source_key_prefix;
  if (d->explicit_layer_rules) {
    m.layer_count_key = d->layer_count_key;
    m.source_layers_key = d->source_layers_key;
    m.trailing_layers_key = d->trailing_layers_key;
    m.context_key = d->context_key;
    m.softcap_key = d->softcap_key;
    m.layer_types = d->layer_types;
    m.layer_type_key = d->layer_type_key;
    m.layer_type_interval_key = d->layer_type_interval_key;
    m.layer_type_codes = d->layer_type_codes;
    m.layer_values = d->layer_values;
    m.layer_flags_key = d->layer_flags_key;
    m.layer_flag_type = d->layer_flag_type;
  }
  m.layer_count_key = key(m.layer_count_key);
  m.source_layers_key = key(m.source_layers_key);
  m.trailing_layers_key = key(m.trailing_layers_key);
  m.schedule.loop_start_key = key(m.schedule.loop_start_key);
  m.schedule.loop_end_key = key(m.schedule.loop_end_key);
  m.schedule.passes_key = key(m.schedule.passes_key);
  m.schedule.visits_key = key(m.schedule.visits_key);
  m.schedule.count_is_visits = d->layer_count_is_visits;
  m.context_key = key(m.context_key);
  m.softcap_key = key(m.softcap_key);
  m.folds = d->folds;
  m.tensor_aliases = d->tensor_aliases;
  m.key_aliases = d->key_aliases;
  m.auxiliary = d->auxiliary;
  m.requirements = d->requirements;
  m.semantic = d->semantic;
  m.ignored_tensors = d->ignored_tensors;
  m.trailing_ignored_tensors = d->trailing_ignored_tensors;
  m.trailing_ignored_key = d->trailing_ignored_key;
  m.null_semantics = d->null_semantics;
  m.ignored_tensor_prefixes = d->ignored_tensor_prefixes;
  m.tensor_presence = d->tensor_presence;
  m.policies = d->policies.empty() ? canonical.policies : d->policies;
  m.gates = d->gates.empty() ? canonical.gates : d->gates;
  const auto pick = [](bool explicit_flag, auto field, auto fallback) {
    if (explicit_flag) return field;
    return field.empty() ? fallback : field;
  };
  m.lists = pick(d->explicit_source_semantics, d->lists, canonical.lists);
  m.encodings = d->encodings.empty() ? canonical.encodings : d->encodings;
  m.extended_components = d->extended_components.value_or(canonical.extended_components);
  m.shapes = pick(d->explicit_source_semantics, d->shapes, canonical.shapes);
  m.row_indices = pick(d->explicit_source_semantics, d->row_indices, canonical.row_indices);
  m.semantic_tensors =
      pick(d->explicit_source_semantics, d->semantic_tensors, canonical.semantic_tensors);
  if (!d->slots.empty()) out.slots.assign(canonical.slots.begin(), canonical.slots.end());
  for (const auto& override : d->slots) {
    if (std::ranges::count_if(d->slots,
                              [&](const auto& other) { return other.slot == override.slot; }) != 1)
      return Refuse(architecture, "duplicate source slot override");
    const auto base = std::ranges::find(out.slots, override.slot, &SlotRule::slot);
    if (base == out.slots.end()) return Refuse(override.slot, "unknown source slot override");
    if (override.alias_index_base && *override.alias_index_base > 1)
      return Refuse(override.slot, "invalid source selector index base");
    if (override.gate) base->gate = *override.gate;
    if (override.gate_absent) base->gate_absent = *override.gate_absent;
    if (override.layers_key) base->layers_key = *override.layers_key;
    if (override.count_key) base->count_key = *override.count_key;
    if (override.freq_key) base->freq_key = *override.freq_key;
    if (override.step_layers_key) base->step_layers_key = *override.step_layers_key;
    if (override.count_above) base->count_above = *override.count_above;
    if (override.count_is_step) base->count_is_step = *override.count_is_step;
    if (override.layers_alias) base->layers_alias = *override.layers_alias;
    if (override.alias_index_base) base->alias_index_base = *override.alias_index_base;
  }
  if (!out.slots.empty()) {
    m.slots = out.slots;
  }
  if (!d->draft_values.empty()) {
    if (canonical.draft == nullptr) return Refuse(architecture, "draft values on a non-drafter");
    out.drafts.push_back(*canonical.draft);
    out.drafts.back().values = d->draft_values;
    m.draft = &out.drafts.back();
  }
  std::vector<bool> used(d->overrides.size(), false);
  if (d->complete_params) {
    out.params.assign(d->params.begin(), d->params.end());
    for (const auto& rule : out.params) {
      const bool identity = std::ranges::any_of(canonical.params, [&](const auto& base) {
        return base.slot == rule.slot && base.param == rule.param;
      });
      if (!identity)
        return Refuse(architecture, "source parameter table adds a noncanonical identity");
    }
  } else {
    for (auto p : canonical.params) {
      std::optional<std::size_t> selected;
      for (std::size_t i = 0; i < d->overrides.size(); ++i) {
        const auto& r = d->overrides[i];
        if (p.slot != r.slot || p.param != r.param ||
            (r.layer_types && p.layer_types != *r.layer_types) || (r.key && p.key != *r.key))
          continue;
        if (selected) return Refuse(architecture, "overlapping source parameter overrides");
        selected = i;
      }
      if (selected) {
        const auto& r = d->overrides[*selected];
        if (r.rule.slot != r.slot || r.rule.param != r.param)
          return Refuse(architecture, "source override changes its parameter identity");
        if (!used[*selected]) out.params.push_back(r.rule);
        used[*selected] = true;
      } else {
        p.key = key(p.key);
        p.numerator_key = key(p.numerator_key);
        p.divisor_key = key(p.divisor_key);
        // A gate reads its key under the dialect's spelling too, or it
        // would see the key absent where the rule's own key is present.
        p.when_key = key(p.when_key);
        out.params.push_back(p);
      }
    }
  }
  if (!d->complete_params && std::ranges::contains(used, false))
    return Refuse(architecture, "source override has no canonical parameter");
  if (!d->complete_params) out.params.insert(out.params.end(), d->params.begin(), d->params.end());
  out.params.insert(out.params.end(), d->defaults.begin(), d->defaults.end());
  m.params = out.params;
  const auto tensor_rules = d->tensors.empty() ? canonical.tensors : d->tensors;
  if (!d->tensors.empty())
    for (const auto& rule : tensor_rules) {
      const bool canonical_role = std::ranges::any_of(canonical.tensors, [&](const auto& base) {
        return base.slot == rule.slot && base.role == rule.role;
      });
      if (!canonical_role)
        return Refuse(architecture, "source tensor table adds a noncanonical role");
    }
  for (const auto& alias : d->tensor_aliases) {
    const bool target_exists = std::ranges::any_of(tensor_rules, [&](const auto& rule) {
      return !rule.target && rule.pattern == alias.canonical;
    });
    if (!SourceAliasPattern(alias.source,
                            (Layered(alias.canonical) && !alias.layer_zero) || alias.stage_layer) ||
        (alias.layer_zero && !Layered(alias.canonical)) ||
        (alias.stage_layer && (Layered(alias.canonical) || alias.layer_zero)) || !target_exists ||
        std::ranges::count(d->tensor_aliases, alias.source, &TensorAlias::source) != 1)
      return Refuse(alias.source, std::format("invalid or unresolved source tensor alias to {}",
                                              alias.canonical));
  }
  out.tensors.assign(tensor_rules.begin(), tensor_rules.end());
  for (const auto& part : d->parts) {
    if (std::ranges::count_if(d->parts, [&](const auto& other) {
          return other.slot == part.slot && other.role == part.role;
        }) != 1)
      return Refuse(architecture, "duplicate source tensor part override");
    bool found = false;
    for (auto& tensor : out.tensors) {
      if (tensor.slot != part.slot || tensor.role != part.role) continue;
      tensor.any_part = part.any_part;
      found = true;
    }
    if (!found) return Refuse(architecture, "source part override has no canonical tensor role");
  }
  m.tensors = out.tensors;
  return out;
}

const Mapping* FindMapping(std::string_view architecture) {
  for (const Mapping* m : Mappings())
    if (m->architecture == architecture && m->version == 1) return m;
  const Mapping* result = nullptr;
  for (const Mapping* m : Mappings()) {
    const bool alias_eligible = m->role == StageRole::kTarget ||
                                (m->stage_recipe != nullptr &&
                                 (m->role == StageRole::kDenoiser || m->role == StageRole::kVae));
    if (!alias_eligible || !MatchesArchitecture(*m, architecture) || m->version != 1) continue;
    if (result) return nullptr;
    result = m;
  }
  if (result) return result;
  for (const Mapping* m : Mappings()) {
    if (m->role != StageRole::kDrafter || !MatchesArchitecture(*m, architecture) || m->version != 1)
      continue;
    if (result) return nullptr;
    result = m;
  }
  return result;
}

const Mapping* FindMapping(std::string_view architecture, std::string_view container,
                           std::uint16_t version) {
  return FindMapping(Mappings(), architecture, container, version);
}

const Mapping* FindMapping(std::span<const Mapping* const> mappings, std::string_view architecture,
                           std::string_view container, std::uint16_t version) {
  if (container.empty()) return nullptr;
  const Mapping* result = nullptr;
  for (const Mapping* m : mappings) {
    if (m->architecture != architecture || m->version != version ||
        !SupportsSource(*m, architecture, container))
      continue;
    if (result != nullptr) return nullptr;  // ambiguous registrations never pick by order
    result = m;
  }
  if (result != nullptr) return result;
  for (const Mapping* m : mappings) {
    const bool alias_eligible = m->role == StageRole::kTarget ||
                                (m->stage_recipe != nullptr &&
                                 (m->role == StageRole::kDenoiser || m->role == StageRole::kVae));
    if (!alias_eligible || !MatchesArchitecture(*m, architecture) || m->version != version ||
        !SupportsSource(*m, architecture, container))
      continue;
    if (result != nullptr) return nullptr;
    result = m;
  }
  if (result != nullptr) return result;
  for (const Mapping* m : mappings) {
    if (m->role != StageRole::kDrafter || !MatchesArchitecture(*m, architecture) ||
        m->version != version || !SupportsSource(*m, architecture, container))
      continue;
    if (result != nullptr) return nullptr;
    result = m;
  }
  return result;
}

std::vector<SourceValue> PolicyGates(const Mapping& mapping, const ModelSpec& model,
                                     std::string_view container, std::string_view architecture) {
  std::vector<SourceValue> out;
  if (model.stages.empty()) return out;
  auto gates = ContextRules(mapping, PolicyContext{architecture, container}, &SourceDialect::gates,
                            mapping.gates);
  if (!gates) return out;
  for (const GateRule& rule : *gates) {
    if (!rule.container.empty() && rule.container != container) continue;
    bool holds = false;
    EachComponent(model.stages.front(), [&](const ComponentRef& c, const std::string&) {
      if (c.kind != rule.kind) return;
      if (rule.param.empty()) {
        holds = true;
        return;
      }
      if (const auto* p = c.Find(rule.param))
        if (const auto* flag = std::get_if<bool>(&p->value); flag && *flag) holds = true;
    });
    if (holds) out.push_back({.key = std::string(rule.key), .value = true});
  }
  return out;
}

std::expected<std::uint32_t, std::string> Vocabulary(const ModelSpec& model, const Source& source) {
  if (model.stages.empty()) return Refuse("vocabulary", "model has no target stage");
  const Stage& target = model.stages.front();
  // An embedding model's output head projects to embedding_dim (e.g. 768),
  // not the token vocabulary; its token vocabulary is its embedding table's rows.
  if (model.pipeline == PipelineKind::kEmbedding) {
    if (!target.embedding) return Refuse("vocabulary", "embedding target has no token embedding");
    std::optional<std::uint32_t> rows;
    for (const WeightBinding& w : target.embedding->weights) {
      if (w.role != "table" || !w.stage.empty()) continue;
      const auto tensor = std::ranges::find(source.tensors, w.tensor, &SourceTensor::name);
      if (tensor == source.tensors.end() || tensor->format.shape.rank != 2 ||
          tensor->format.shape.ne[1] == 0 || tensor->format.shape.ne[1] > kMaxWidth)
        return Refuse("vocabulary", "embedding table lacks a bounded matrix");
      const auto count = static_cast<std::uint32_t>(tensor->format.shape.ne[1]);
      if (rows && *rows != count) return Refuse("vocabulary", "embedding parts disagree on rows");
      rows = count;
    }
    if (!rows) return Refuse("vocabulary", "embedding table has no weight binding");
    return *rows;
  }
  if (!target.heads.output) return Refuse("vocabulary", "target has no output head");
  std::optional<std::uint32_t> rows;
  for (const WeightBinding& w : target.heads.output->weights) {
    if (w.role != "weight" || !w.stage.empty()) continue;
    const auto tensor = std::ranges::find(source.tensors, w.tensor, &SourceTensor::name);
    if (tensor == source.tensors.end() || tensor->format.shape.rank != 2 ||
        tensor->format.shape.ne[1] == 0 || tensor->format.shape.ne[1] > kMaxWidth)
      return Refuse("vocabulary", "output head lacks a bounded matrix");
    auto count = static_cast<std::uint32_t>(tensor->format.shape.ne[1]);
    if (rows && *rows != count) return Refuse("vocabulary", "head parts disagree on rows");
    rows = count;
  }
  if (!rows) return Refuse("vocabulary", "output head has no weight");
  const ComponentRef& head = *model.stages.front().heads.output;
  if (head.kind == "head.linear") {
    if (const Param* p = head.Find("rows")) {
      const auto* selected = std::get_if<std::int64_t>(&p->value);
      if (!selected || *selected < 0 || std::cmp_greater(*selected, *rows))
        return Refuse("vocabulary", "output head rows exceed its weight");
      if (*selected) return static_cast<std::uint32_t>(*selected);
    }
  }
  return *rows;
}

std::expected<std::vector<SourceValue>, std::string> ExtractValues(const Mapping& mapping,
                                                                   const ModelSpec& target,
                                                                   const Source& target_source,
                                                                   const Source& source) {
  if (!mapping.dialects.empty()) {
    auto selected = ResolveSourceMapping(mapping, source.architecture, source.container);
    if (!selected) return std::unexpected(selected.error());
    return ExtractValues(selected->mapping, target, target_source, source);
  }
  if (!mapping.draft || target.stages.empty() || target.stages.front().role != StageRole::kTarget)
    return Refuse(mapping.architecture, "drafter extraction requires a target spec");
  if (auto valid = Validate(target); !valid) return std::unexpected(valid.error());
  const Stage& stage = target.stages.front();
  std::vector<SourceValue> out;
  for (const ValueRule& rule : mapping.draft->values) {
    const std::string canonical_key = CanonicalKey(mapping, rule.key);
    if (std::ranges::contains(out, canonical_key, &SourceValue::key)) continue;
    std::optional<ParamValue> value;
    switch (rule.origin) {
      case ValueOrigin::kLiteral:
        switch (rule.type) {
          case ValueType::kInt:
            value = rule.value.integer;
            break;
          case ValueType::kReal:
            value = rule.value.real;
            break;
          case ValueType::kBool:
            value = rule.value.flag;
            break;
          case ValueType::kString:
            value = std::string(rule.value.text);
            break;
          case ValueType::kInts:
            return Refuse(rule.key, "a list literal is unsupported");
        }
        break;
      case ValueOrigin::kContext:
        value = std::int64_t{stage.context};
        break;
      case ValueOrigin::kWidth:
        value = static_cast<std::int64_t>(stage.stream.width);
        break;
      case ValueOrigin::kStreams:
        value = std::int64_t{stage.stream.streams};
        break;
      case ValueOrigin::kVocabulary: {
        auto rows = Vocabulary(target, target_source);
        if (!rows) return std::unexpected(rows.error());
        value = std::int64_t{*rows};
        break;
      }
      case ValueOrigin::kComponent:
        // Last matching layer/component: MTP follows the target's last block
        // of the declared component kind. No target size or layer number is fixed.
        EachComponent(stage, [&](const ComponentRef& c, const std::string&) {
          if (c.kind == rule.kind)
            if (const Param* p = c.Find(rule.param)) value = p->value;
        });
        break;
      case ValueOrigin::kLayerCount: {
        std::set<std::uint32_t> layers;
        for (const SourceTensor& tensor : source.tensors)
          if (auto layer = Match(rule.tensor, tensor.name, kMaxLayers)) layers.insert(*layer);
        if (!layers.empty() && *layers.rbegin() + 1 == layers.size())
          value = static_cast<std::int64_t>(layers.size());
        break;
      }
      case ValueOrigin::kTensor:
        if (const auto t = std::ranges::find(source.tensors, rule.tensor, &SourceTensor::name);
            t != source.tensors.end() && rule.dimension < t->format.shape.rank)
          value = static_cast<std::int64_t>(t->format.shape.ne[rule.dimension]);
        break;
      case ValueOrigin::kTensorPresent:
        // The drafter's own layout, never the target's: a stacked or scaled
        // drafter composes with any target of its geometry.
        value = std::ranges::any_of(source.tensors, [&](const SourceTensor& tensor) {
          return Match(rule.tensor, tensor.name, kMaxLayers).has_value();
        });
        break;
    }
    if (!value) {
      if (rule.optional) continue;
      return Refuse(rule.key, "target spec or drafter tensor lacks the declared extraction fact");
    }
    if (rule.at_most) {
      auto* i = std::get_if<std::int64_t>(&*value);
      if (!i || *i <= 0) return Refuse(rule.key, "a nonpositive extraction bound");
      *i = std::min<std::int64_t>(*i, rule.at_most);
    }
    if (rule.list) {
      const auto* i = std::get_if<std::int64_t>(&*value);
      if (!i) return Refuse(rule.key, "a noninteger list extraction");
      value = std::vector<std::int64_t>{*i};
    }
    out.push_back({.key = canonical_key, .value = std::move(*value)});
  }
  return out;
}

std::vector<std::string> SourceKeys(const Mapping& m) {
  std::vector<std::string> keys;
  const auto add = [&](std::string_view key) {
    if (key.empty()) return;
    const std::string canonical = CanonicalKey(m, key);
    if (std::ranges::find(keys, canonical) == keys.end()) keys.push_back(canonical);
  };
  if (m.draft) {
    add(m.draft->depth_key);
    add(m.draft->fill_key);
    add(m.draft->sample_from_anchor_key);
  }
  add(m.layer_count_key);
  add(m.source_layers_key);
  add(m.trailing_layers_key);
  add(m.schedule.loop_start_key);
  add(m.schedule.loop_end_key);
  add(m.schedule.passes_key);
  add(m.schedule.visits_key);
  add(m.context_key);
  add(m.softcap_key);
  add(m.layer_type_key);
  add(m.layer_type_interval_key);
  add(m.layer_flags_key);
  for (const LayerValueRequirement& r : m.layer_values) {
    add(r.key);
    add(r.equals_key);
  }
  for (const SlotRule& s : m.slots) {
    add(s.gate);
    add(s.layers_key);
    add(s.layers_alias);
    add(s.count_key);
    add(s.freq_key);
    add(s.step_layers_key);
  }
  for (const ParamRule& p : m.params) {
    add(p.key);
    add(p.numerator_key);
    add(p.divisor_key);
    add(p.when_key);
  }
  for (const auto& list : m.lists) {
    add(list.key);
    add(list.sections_of);
    add(list.sections_multiplier_key);
  }
  for (const ReadRule& r : m.reads) add(r.layers_key);
  for (const PolicyRule& p : m.policies) add(p.gate);
  if (m.role == StageRole::kTarget && m.companion != nullptr &&
      m.companion->role == StageRole::kDrafter) {
    for (const std::string& k : SourceKeys(*m.companion)) {
      if (std::ranges::find(keys, k) == keys.end()) keys.push_back(k);
    }
  }
  return keys;
}

Status ValidateMapping(const Mapping& m) {
  const std::string where = std::format("mapping {}", m.architecture);
  if (m.dialects.size() > kMaxMappingRules) return Refuse(where, "too many source dialects");
  if (!m.dialects.empty() && !m.folds.empty() &&
      std::ranges::all_of(m.dialects, [](const SourceDialect& d) { return d.folds.empty(); }))
    return Refuse(where, "mapping with source dialects must declare folds on its dialects");
  for (const auto& d : m.dialects) {
    if (!MatchesArchitecture(m, d.architecture) ||
        !std::ranges::contains(m.containers, d.container))
      return Refuse(where, "source dialect outside the mapping's architecture or containers");
    if ((!d.execution_architecture.empty() && d.execution_architecture != m.architecture) ||
        std::ranges::any_of(d.source_architectures, [&](std::string_view alias) {
          return !std::ranges::contains(m.source_architectures, alias);
        }))
      return Refuse(where, "source dialect adds an execution or source architecture");
    auto selected = ResolveSourceMapping(m, d.architecture, d.container);
    if (!selected) return std::unexpected(selected.error());
    if (auto ok = ValidateMapping(selected->mapping); !ok) return ok;
  }
  if (!IsArchitecture(m.architecture) || m.version == 0 ||
      static_cast<std::uint8_t>(m.pipeline) > static_cast<std::uint8_t>(PipelineKind::kVideo)) {
    return Refuse(where, "an invalid architecture, version or pipeline");
  }
  for (std::size_t i = 0; i < m.source_architectures.size(); ++i)
    if (!IsSourceArchitecture(m.source_architectures[i]) ||
        m.source_architectures[i] == m.architecture ||
        std::ranges::count(m.source_architectures, m.source_architectures[i]) != 1)
      return Refuse(where, "invalid or duplicate source architecture");
  for (std::size_t i = 0; i < m.containers.size(); ++i)
    if (!IsName(m.containers[i]) || std::ranges::count(m.containers, m.containers[i]) != 1)
      return Refuse(where, "invalid or duplicate mapping container");
  if (m.paired_encoder && (!m.stage_recipe || m.role != StageRole::kEncoder ||
                           m.paired_encoder->role != StageRole::kEncoder ||
                           !IsName(m.paired_encoder->name) || m.paired_encoder->name == m.stage))
    return Refuse(where, "paired encoders need distinct encoder stages");
  if (m.stage_recipe != nullptr) {
    if (m.pipeline != PipelineKind::kImage || m.containers.empty() || !IsName(m.stage) ||
        (m.role != StageRole::kDenoiser && m.role != StageRole::kVae &&
         m.role != StageRole::kEncoder) ||
        m.stage_recipe->name != m.stage || m.stage_recipe->role != m.role ||
        !m.context_key.empty() || !m.softcap_key.empty() || !m.layer_types.empty() ||
        !m.layer_type_key.empty() || !m.layer_type_interval_key.empty() ||
        !m.layer_type_codes.empty() || !m.layer_flags_key.empty() || !m.slots.empty() ||
        !m.tensors.empty() || !m.params.empty() || !m.reads.empty() || !m.policies.empty() ||
        m.serving != nullptr || m.draft != nullptr || m.companion != nullptr ||
        !m.key_prefix.empty() || m.unprefixed_keys || !m.tensor_prefix.empty() ||
        !m.source_key_prefix.empty() || !m.layer_count_key.empty() || !m.gates.empty() ||
        !m.tensor_aliases.empty() || !m.key_aliases.empty() ||
        m.auxiliary.size() > kMaxMappingRules || !m.requirements.empty() || !m.lists.empty() ||
        !m.encodings.empty() || m.extended_components || !m.shapes.empty() ||
        !m.row_indices.empty() || !m.semantic.empty() ||
        m.null_semantics.size() > kMaxMappingRules || !m.tensor_presence.empty() ||
        !m.semantic_tensors.empty() || !m.dialects.empty() ||
        m.ignored_tensors.size() > kMaxMappingRules || m.ignored_tensor_prefixes.size() > 16)
      return Refuse(where,
                    "a configured spatial mapping needs one matching denoiser or VAE recipe");
    // Its config's keys the recipe does not read (import/image_pipeline.cc
    // classifies every key): each a whole key or a '.'-ended prefix.
    for (const auto& aux : m.auxiliary)
      if (!IsText(aux.prefix) || aux.reason.empty() || !aux.equals_tensor.empty())
        return Refuse(where, "invalid configuration key classification in spatial mapping");
    for (const auto key : m.null_semantics)
      if (!IsText(key)) return Refuse(where, "invalid null key in spatial mapping");
    for (const auto& fold : m.folds)
      if (!FindFold(fold.fold) || !IsName(fold.container))
        return Refuse(where, "invalid fold rule in spatial mapping");
    for (const auto pattern : m.ignored_tensors)
      if (!IsPattern(pattern, pattern.contains(kLayerField)))
        return Refuse(where, "invalid ignored tensor pattern in spatial mapping");
    for (const auto prefix : m.ignored_tensor_prefixes)
      if (!IsText(prefix)) return Refuse(where, "invalid ignored tensor prefix in spatial mapping");
    return {};
  }
  if ((!m.context_key.empty() && !IsText(m.context_key)) ||
      (!m.softcap_key.empty() && !IsText(m.softcap_key))) {
    return Refuse(where, "an invalid context or softcap key");
  }
  if (!m.source_layers_key.empty() &&
      (!IsText(m.source_layers_key) || m.source_layers_key == m.layer_count_key))
    return Refuse(where, "an invalid source layer count key");
  if (!m.trailing_layers_key.empty() &&
      (!IsText(m.trailing_layers_key) || m.trailing_layers_key == m.layer_count_key ||
       !m.source_layers_key.empty()))
    return Refuse(where, "an invalid trailing layer count key");
  // A layer schedule: a loop's three keys, or none, and its list key; each
  // distinct from the others and from the layer count's.
  {
    const LayerSchedule& sc = m.schedule;
    const std::array keys{sc.loop_start_key, sc.loop_end_key, sc.passes_key, sc.visits_key};
    const bool loop =
        !sc.loop_start_key.empty() || !sc.loop_end_key.empty() || !sc.passes_key.empty();
    const bool whole =
        !sc.loop_start_key.empty() && !sc.loop_end_key.empty() && !sc.passes_key.empty();
    bool distinct = true;
    for (std::size_t i = 0; i < keys.size(); ++i) {
      if (keys[i].empty()) continue;
      distinct = distinct && IsText(keys[i]) && keys[i] != m.layer_count_key &&
                 keys[i] != m.source_layers_key && keys[i] != m.trailing_layers_key;
      for (std::size_t j = i + 1; j < keys.size(); ++j) distinct = distinct && keys[i] != keys[j];
    }
    if ((loop && !whole) || !distinct || (sc.count_is_visits && !whole))
      return Refuse(where,
                    "an invalid layer schedule (a loop's start, end and passes keys, or a "
                    "visit list key, each distinct)");
  }
  if (!m.source_key_prefix.empty() &&
      (!m.source_key_prefix.ends_with('.') ||
       !IsText(m.source_key_prefix.substr(0, m.source_key_prefix.size() - 1))))
    return Refuse(where, "invalid source metadata nesting prefix");
  for (const SemanticTensorRule& s : m.semantic_tensors)
    if (!IsPattern(s.tensor, true) || !IsText(s.key) || s.size > kMaxList)
      return Refuse(where, "an invalid semantic tensor rule");
  for (const GateRule& rule : m.gates)
    if (!IsText(rule.key) || !IsKind(rule.kind) || (!rule.param.empty() && !IsName(rule.param)) ||
        (!rule.container.empty() && !IsName(rule.container)))
      return Refuse(where, "invalid derived policy gate");
  if (m.draft) {
    if (!IsArchitecture(m.draft->target_architecture))
      return Refuse(where, "drafter lacks a target architecture");
    for (const std::string_view extra : m.draft->target_architectures) {
      if (!IsArchitecture(extra))
        return Refuse(where, "drafter names an invalid extra target architecture");
    }
    for (const ValueRule& rule : m.draft->values)
      if (!IsText(rule.key) || rule.dimension >= format::kMaxDims ||
          static_cast<unsigned>(rule.origin) > static_cast<unsigned>(ValueOrigin::kTensorPresent) ||
          static_cast<unsigned>(rule.type) > static_cast<unsigned>(ValueType::kInts) ||
          (rule.origin == ValueOrigin::kComponent && (!IsKind(rule.kind) || !IsName(rule.param))) ||
          (rule.origin == ValueOrigin::kTensor && !IsText(rule.tensor)) ||
          (rule.origin == ValueOrigin::kLayerCount && !IsPattern(rule.tensor, true)) ||
          (rule.origin == ValueOrigin::kTensorPresent &&
           (!IsPattern(rule.tensor, true) || rule.type != ValueType::kBool)))
        return Refuse(where, "invalid drafter value extraction rule");
  }
  if (!IsText(m.layer_count_key) || m.layer_types.empty() ||
      m.layer_types.size() > kMaxLayerTypes || !std::ranges::all_of(m.layer_types, Lower)) {
    return Refuse(where, "an invalid layer count key or layer types");
  }
  if (!m.layer_type_interval_key.empty() &&
      (!IsText(m.layer_type_interval_key) || m.layer_types.size() < 2 ||
       m.layer_types.front() == m.layer_types.back() ||
       !std::ranges::all_of(m.layer_types.substr(0, m.layer_types.size() - 1),
                            [&](char type) { return type == m.layer_types.front(); })))
    return Refuse(where, "an invalid interval key or repeating layer schedule");
  if ((m.layer_type_key.empty() && !m.layer_type_codes.empty()) ||
      (!m.layer_type_key.empty() &&
       (!IsText(m.layer_type_key) ||
        !std::ranges::all_of(m.layer_type_codes, [&](const LayerTypeCode& c) {
          return HasLayerType(m, c.type) && (c.label.empty() || IsName(c.label)) &&
                 std::ranges::count(m.layer_type_codes, c.value, &LayerTypeCode::value) == 1 &&
                 (c.symbol == 0 ||
                  (!HasLayerType(m, c.symbol) &&
                   std::ranges::count(m.layer_type_codes, c.symbol, &LayerTypeCode::symbol) == 1));
        })))) {
    return Refuse(where, "a layer type key without codes of the mapping's types (each value once)");
  }
  if (!m.layer_flags_key.empty() &&
      (!IsText(m.layer_flags_key) || !m.layer_types.contains(m.layer_flag_type))) {
    return Refuse(where, "an invalid layer flag key, or a flag type of no layer");
  }
  if (m.layer_values.size() > 4 ||
      !std::ranges::all_of(m.layer_values, [&](const LayerValueRequirement& r) {
        return IsText(r.key) && IsText(r.equals_key) && m.layer_types.contains(r.zero_type) &&
               (!r.confirms_types || !m.layer_type_key.empty());
      })) {
    return Refuse(where, "an invalid per-layer value rule");
  }
  if (m.role != StageRole::kTarget && m.role != StageRole::kDrafter) {
    return Refuse(where, "a role other than a target's or a drafter's");
  }
  if (m.companion != nullptr) {
    if (m.role != StageRole::kTarget || m.companion->role != StageRole::kDrafter) {
      return Refuse(where, "a companion must be a drafter mapping on a target mapping");
    }
    if (auto ok = ValidateMapping(*m.companion); !ok) return ok;
  }
  const bool drafter = m.role == StageRole::kDrafter;
  if (drafter ? !IsName(m.stage) || m.stage == "target" : !m.stage.empty() || !m.reads.empty()) {
    return Refuse(where, "a drafter's stage name and reads, or a target's");
  }
  for (const ReadRule& r : m.reads) {
    if (!IsName(r.name) || static_cast<std::uint8_t>(r.kind) > 1 ||
        static_cast<std::uint8_t>(r.point) > static_cast<std::uint8_t>(TapPoint::kLayerMixed)) {
      return Refuse(std::format("{} read {}", where, r.name), "an invalid name, kind or point");
    }
    if (!r.layers_key.empty() && (!IsText(r.layers_key) || r.kind != ReadKind::kTap ||
                                  (r.point == TapPoint::kPostFinalNorm && !r.entering))) {
      return Refuse(std::format("{} read {}", where, r.name),
                    "a layers key of a read other than a layer's tap");
    }
    if (r.layers_key.empty() && (r.index != 0 || r.entering || r.all_layers)) {
      return Refuse(std::format("{} read {}", where, r.name), "an entry of no layers key");
    }
    if (r.all_layers &&
        (r.index != 0 || r.kind != ReadKind::kTap || r.point == TapPoint::kPostFinalNorm)) {
      return Refuse(std::format("{} read {}", where, r.name), "invalid all_layers read");
    }
  }
  // A policy's own rules are the planner's; here, printable lines.
  for (const PolicyRule& p : m.policies) {
    if (p.text.empty() || p.text.size() > kMaxPolicyText || !p.text.ends_with('\n') ||
        !std::ranges::all_of(p.text,
                             [](char ch) { return ch == '\n' || (ch >= ' ' && ch <= '~'); })) {
      return Refuse(where, "a policy text of other than printable lines");
    }
    if ((!p.gate.empty() && !IsText(p.gate)) || (p.gate.empty() && p.gate_absent)) {
      return Refuse(where, "a policy of an invalid gate");
    }
    if (p.prefill_lookahead > 2) {
      return Refuse(where, "a policy planning more than two prompt chunks ahead");
    }
    // FP4 activations trade quality for speed: only an alias's own
    // fp4_activation_encoding setting enables them (AGENTS.md rule 11, D-130).
    // Policy text is canonical (planner::ParsePolicy refuses any other), and
    // canonical text opens with max_decode_rows, so the choice is a later line.
    if (p.text.contains("\nproduct fp4_indexer\n"))
      return Refuse(where, "FP4 index scoring requires an alias opt-in");
    if (p.text.contains("\nproduct fp4_activations\n")) {
      return Refuse(where, "a policy enabling the lossy FP4 activations");
    }
    // A checkpoint's declared W4A4 (D-130's carve-out) is the artifact's
    // per-linear fact (the runtime sets it), never a mapping's choice.
    if (p.text.contains("\nproduct declared_fp4_inputs\n")) {
      return Refuse(where, "a policy enabling declared FP4 inputs");
    }
    // So is a block-FP8 checkpoint's declared W8A8 (FP8P).
    if (p.text.contains("\nproduct declared_fp8_inputs\n")) {
      return Refuse(where, "a policy enabling declared FP8 inputs");
    }
    // MXFP8 activations (G6a) are likewise the alias's choice.
    if (p.text.contains("\nproduct mxfp8_activations\n")) {
      return Refuse(where, "a policy enabling MXFP8 activations");
    }
    // As are NVFP4 weights' lossy int8 decode activations (XM8c).
    if (p.text.contains("\nproduct nvfp4_int8_activations\n")) {
      return Refuse(where, "a policy enabling NVFP4 int8 activations");
    }
    // And a declared-W4A4 checkpoint's FP4 decode products (XM8c).
    if (p.text.contains("\nproduct declared_fp4_decode\n")) {
      return Refuse(where, "a policy enabling declared FP4 decode");
    }
  }
  if (m.slots.size() + m.tensors.size() + m.params.size() + m.folds.size() + m.reads.size() +
          m.policies.size() >
      kMaxMappingRules) {
    return Refuse(where, std::format("more than {} rules", kMaxMappingRules));
  }
  std::set<std::string_view> slots;
  for (const SlotRule& s : m.slots) {
    const std::string at = std::format("{} slot {}", where, s.slot);
    if (!IsName(s.slot) || IsPseudo(s.slot) || !slots.insert(s.slot).second) {
      return Refuse(at, "not a name, a pseudo-slot's, or named twice");
    }
    if (!IsKind(s.kind) || s.version == 0 ||
        static_cast<std::uint8_t>(s.site) > static_cast<std::uint8_t>(Site::kMixing)) {
      return Refuse(at, "an invalid kind, version or site");
    }
    if (s.alias_index_base > 1 ||
        (!s.layers_alias.empty() && (s.layers_key.empty() || !IsText(s.layers_alias))) ||
        (s.layers_alias.empty() && s.alias_index_base != 0))
      return Refuse(at, "invalid alternate layer selector or index base");
    // A side input of neither key is every layer's (it must be gated: a
    // checkpoint of the architecture without it has none).
    const bool has_count_or_freq = !s.count_key.empty() || !s.freq_key.empty();
    if ((s.site == Site::kSide && s.layers_key.empty() && !has_count_or_freq && s.gate.empty()) ||
        (!s.layers_key.empty() && has_count_or_freq) ||
        (s.count_from_end && (s.count_key.empty() || !s.freq_key.empty() || s.count_is_step)) ||
        (s.count_is_step && (s.count_key.empty() || !s.freq_key.empty())) ||
        (!s.step_layers_key.empty() &&
         (!s.count_is_step || !IsText(s.step_layers_key) || s.step_layers_key == s.count_key)) ||
        (!s.freq_key.empty() && (!IsText(s.freq_key) || s.freq_key == s.count_key ||
                                 (s.site != Site::kLayer && s.site != Site::kSide))) ||
        (!s.layers_key.empty() &&
         (!IsText(s.layers_key) || (s.site != Site::kLayer && s.site != Site::kSide))) ||
        (!s.count_key.empty() &&
         (!IsText(s.count_key) || (s.site != Site::kLayer && s.site != Site::kSide))) ||
        (!has_count_or_freq && s.count_above) || (s.per_layer && s.site != Site::kSide)) {
      return Refuse(at,
                    "a side input without its layers' key, one key of its layers, or a layers "
                    "or count key off a layer");
    }
    if (s.site != Site::kLayer ? !s.layer_types.empty() : !TypesWithin(s.layer_types, m)) {
      return Refuse(at, "layer types off a layer slot, or not the mapping's");
    }
    if ((!s.gate.empty() && !IsText(s.gate)) || (s.gate.empty() && s.gate_absent)) {
      return Refuse(at, "an invalid gate");
    }
    if (s.from_pass != 0 && (s.site != Site::kLayer || m.schedule.Empty())) {
      return Refuse(at, "a pass off a layer slot, or in a mapping without a layer schedule");
    }
    // An embedding, final norm or output is a checkpoint's only one: a
    // second of the site is the alternative of the first's gate.
    if (s.site != Site::kLayer && s.site != Site::kSide) {
      for (const SlotRule& o : m.slots) {
        if (&o == &s) {
          break;
        }
        if (o.site == s.site && !Exclusive(o, s)) {
          return Refuse(at, "a second embedding, final norm or output");
        }
      }
    }
  }
  // Each pattern's rules so far: their slots and layer types.
  std::map<std::string_view, std::vector<std::pair<const SlotRule*, std::string_view>>> patterns;
  std::map<std::string_view, std::vector<std::pair<const SlotRule*, std::string_view>>>
      target_patterns;
  // The layer types each (slot, role, part) is bound at so far.
  std::map<std::tuple<std::string_view, std::string_view, format::PartRole>, std::string> roles;
  for (const TensorRule& t : m.tensors) {
    const std::string at = std::format("{} tensor {}", where, t.pattern);
    const SlotRule* slot = FindSlot(m, t.slot);
    if (slot == nullptr) {
      return Refuse(at, "a slot the mapping does not have");
    }
    const bool layered = slot->site == Site::kLayer;
    // A layer slot's pattern may name a shared tensor (no layer field); a
    // per-layer side input's names its layer's.
    const bool valid = [&] {
      if (layered) return IsPattern(t.pattern, true) || IsPattern(t.pattern, false);
      return IsPattern(t.pattern, slot->per_layer);
    }();
    // A pattern twice only in two slots of which a checkpoint has one; a
    // target's tensor names its target's checkpoint, not the source's.
    auto& names = t.target ? target_patterns : patterns;
    auto& seen_slots = names[t.pattern];
    const bool exclusive_with_all = std::ranges::all_of(seen_slots, [&](const auto& seen) {
      const auto& [prior, prior_types] = seen;
      // One slot's rules for one layered pattern at disjoint layer types (a
      // tensor some layer types require and others may lack).
      if (prior == slot && Layered(t.pattern) && !prior_types.empty() && !t.layer_types.empty() &&
          std::ranges::none_of(prior_types, [&](char c) { return t.layer_types.contains(c); }))
        return true;
      // One stage-level table two slots read (a looped layer's message queries,
      // a drafter's tap-mixing fuse_weight read by embedding and attention, a
      // target's token table read by a drafter's embedding and output head, or
      // one per-layer table multiple layer slots share (inkling2_loop GGUF's
      // blk.{layer}.loop_msg_query.weight): each slot binds it (`also`).
      const auto shared_site = [](Site s) {
        return s == Site::kLayer || s == Site::kEmbedding || s == Site::kOutput;
      };
      const bool shared_unlayered =
          !Layered(t.pattern) && shared_site(prior->site) && shared_site(slot->site);
      const bool shared_layered = Layered(t.pattern) && prior->site == Site::kLayer &&
                                  slot->site == Site::kLayer && !t.target;
      if (prior != slot && (shared_unlayered || shared_layered) && prior->layer_types.empty() &&
          slot->layer_types.empty() && t.fallback.empty() && !t.unbound)
        return true;
      if (!Exclusive(*prior, *slot)) return false;
      if (prior->site == Site::kLayer && slot->site == Site::kLayer &&
          !prior->layer_types.empty() && !slot->layer_types.empty() && !Layered(t.pattern)) {
        return false;
      }
      return true;
    });
    if (!valid || !exclusive_with_all) {
      return Refuse(at, "not a pattern of its slot's site, or twice");
    }
    seen_slots.emplace_back(slot, t.layer_types);
    if (!t.fallback.empty() && !IsPattern(t.fallback, Layered(t.pattern)) &&
        !(Layered(t.pattern) && IsPattern(t.fallback, false))) {
      return Refuse(at, "a fallback that is not a pattern of its rule's form");
    }
    if (t.layer_offset != 0 &&
        (!layered || !Layered(t.pattern) || !t.fallback.empty() || t.target || t.unbound)) {
      return Refuse(at, "a layer offset off a layer slot's own layered pattern");
    }
    const std::string_view slot_types =
        slot->layer_types.empty() ? m.layer_types : slot->layer_types;
    if (layered ? (!TypesWithin(t.layer_types, m) || !TypesWithin(t.layer_types, slot_types))
                : !t.layer_types.empty()) {
      return Refuse(at, "layer types off a layer slot, or not the mapping's");
    }
    if (t.target && (!drafter || !t.fallback.empty() || t.optional)) {
      return Refuse(at, "a target's tensor in a target's mapping, or with a fallback");
    }
    if (t.target_fallback && (!drafter || t.target || t.optional || t.unbound)) {
      return Refuse(at, "target_fallback requires a required bound drafter tensor rule");
    }
    // A source relayout is one small dense parameter's (SourceRelayout):
    // never an expert array's, an unbound tensor's or a target's.
    if (t.relayout != SourceRelayout::kNone &&
        (t.experts || t.unbound || t.target ||
         static_cast<std::uint8_t>(t.relayout) >
             static_cast<std::uint8_t>(SourceRelayout::kTransposeReversed))) {
      return Refuse(at, "a source relayout on an expert, unbound or target tensor");
    }
    // A relayout follows its tensor: never a fallback's (the role would read
    // another rule's tensor as stored), never a tensor another rule reads as
    // its fallback, and every rule naming the tensor declares the same one.
    if (t.relayout != SourceRelayout::kNone && !t.fallback.empty())
      return Refuse(at, "a source relayout on a rule with a fallback");
    if (std::ranges::any_of(m.tensors, [&](const TensorRule& o) {
          return &o != &t && o.target == t.target &&
                 ((o.pattern == t.pattern && o.relayout != t.relayout) ||
                  (t.relayout != SourceRelayout::kNone && o.fallback == t.pattern));
        }))
      return Refuse(at, "rules naming one tensor disagree on its source relayout");
    if (t.unbound) {
      // A tensor accounted for, bound to no role.
      if (!t.role.empty() || t.target || !t.fallback.empty() || t.any_part) {
        return Refuse(at, "an unbound tensor with a role, a target or a fallback");
      }
      continue;
    }
    // A role bound once a layer type: rules for one role and part may
    // split the layer types between them (no types: all of them).
    if (!IsName(t.role) || static_cast<std::uint8_t>(t.part) >
                               static_cast<std::uint8_t>(format::PartRole::kInputOrder)) {
      return Refuse(at, "an invalid role or part, or one bound twice");
    }
    std::string& bound = roles[{t.slot, t.role, t.part}];
    const std::string_view types = t.layer_types.empty() ? slot_types : t.layer_types;
    if (std::ranges::any_of(types, [&](char c) { return bound.contains(c); })) {
      return Refuse(at, "an invalid role or part, or one bound twice");
    }
    bound += types;
  }
  for (const ParamRule& r : m.params) {
    const std::string at = std::format("{} parameter {}.{}", where, r.slot, r.param);
    if (r.transform == Transform::kIndex) {
      const SlotRule* indexed = r.slot.empty() ? nullptr : FindSlot(m, r.slot);
      if (!std::ranges::contains(kScheduleIndices, r.value.text) || indexed == nullptr ||
          indexed->site != Site::kLayer || r.type != ValueType::kInt || !r.key.empty() ||
          !r.numerator_key.empty() || !r.divisor_key.empty() || !r.tensor.empty() || r.per_layer ||
          !r.when_key.empty() || !r.unless_fold.empty() || r.when_layer || !IsName(r.param) ||
          !TypesWithin(r.layer_types, m))
        return Refuse(at, "an index that is not a layer slot's integer layer, visit or pass");
      continue;
    }
    if (static_cast<std::uint8_t>(r.type) > static_cast<std::uint8_t>(ValueType::kInts) ||
        (r.type == ValueType::kInts && (r.key.empty() || r.per_layer)) ||
        static_cast<std::uint8_t>(r.transform) > static_cast<std::uint8_t>(Transform::kListSize) ||
        (r.transform != Transform::kNone && r.transform != Transform::kProduct &&
         r.transform != Transform::kPlus && r.transform != Transform::kPlusRoundUp &&
         r.transform != Transform::kLastOfTypeBefore && r.transform != Transform::kNot &&
         r.transform != Transform::kListSize && r.type != ValueType::kReal) ||
        (r.transform == Transform::kNot &&
         (r.type != ValueType::kBool || r.slot.empty() || r.key.empty() ||
          !r.numerator_key.empty() || !r.flag_text.empty() || !r.value.text.empty())) ||
        (r.transform == Transform::kListSize &&
         (r.type != ValueType::kInt || r.slot.empty() || r.key.empty() ||
          !r.numerator_key.empty() || r.per_layer)) ||
        // Its result is a stored layer, which under a schedule is not the
        // stage layer a KV-sharing component reads (D-141).
        (r.transform == Transform::kLastOfTypeBefore && !m.schedule.Empty()) ||
        (r.transform == Transform::kLastOfTypeBefore &&
         (r.type != ValueType::kInt || r.slot.empty() || r.key.empty() ||
          !r.numerator_key.empty() || r.per_layer)) ||
        (r.transform == Transform::kPlus &&
         (r.type != ValueType::kInt || r.slot.empty() || r.key.empty() ||
          !r.numerator_key.empty() || r.per_layer)) ||
        (r.transform == Transform::kPlusRoundUp &&
         (r.type != ValueType::kInt || r.slot.empty() || r.key.empty() ||
          !r.numerator_key.empty() || r.per_layer || r.value.integer <= 0)) ||
        (r.transform == Transform::kScale &&
         (r.type != ValueType::kReal || r.slot.empty() || r.key.empty() ||
          !r.numerator_key.empty() || !std::isfinite(r.value.real))) ||
        (r.transform == Transform::kQuotientRoot &&
         (r.numerator_key.empty() || !r.key.empty() || r.type != ValueType::kReal)) ||
        (r.transform == Transform::kProduct &&
         (r.numerator_key.empty() || (r.type != ValueType::kInt && r.type != ValueType::kReal)))) {
      return Refuse(at, "an unknown type or transform, or a transform of a non-real");
    }
    if (!r.key.empty() && !IsText(r.key)) {
      return Refuse(at, "an invalid key");
    }
    if (!r.tensor.empty() &&
        (!IsPattern(r.tensor, r.tensor.contains(kLayerField)) || r.slot.empty() ||
         IsPseudo(r.slot) || !r.key.empty() || !r.numerator_key.empty() || !r.divisor_key.empty() ||
         (r.type != ValueType::kBool && r.type != ValueType::kInt) ||
         r.transform != Transform::kNone || (r.type == ValueType::kBool && !r.optional) ||
         r.per_layer || !r.unless_fold.empty())) {
      return Refuse(at, "an invalid tensor presence parameter rule");
    }
    if (!r.flag_text.empty() && (r.type != ValueType::kBool || !r.slot.empty() || r.key.empty() ||
                                 !r.value.text.empty() || !IsName(r.flag_text))) {
      return Refuse(at, "an invalid boolean requirement string alias");
    }
    if (!r.value.text.empty() && r.type == ValueType::kBool &&
        (r.slot.empty() || r.key.empty() || !IsName(r.value.text) || !r.optional || r.per_layer)) {
      return Refuse(at, "an invalid string-matched flag parameter rule");
    }
    if (r.numerator_key.empty() != r.divisor_key.empty()) {
      return Refuse(at, "a ratio requires both numerator and divisor keys");
    }
    if (!r.numerator_key.empty() && (!IsText(r.numerator_key) || !IsText(r.divisor_key))) {
      return Refuse(at, "an invalid numerator or divisor key");
    }
    if (!r.numerator_key.empty() && r.type != ValueType::kInt && r.type != ValueType::kReal) {
      return Refuse(at, "a ratio must be an integer or real");
    }
    if (!r.numerator_key.empty() && r.per_layer) {
      return Refuse(at, "a ratio cannot be per-layer");
    }
    // A layer slot's constant may name its layer (kLayerField).
    const SlotRule* named = r.slot.empty() ? nullptr : FindSlot(m, r.slot);
    const bool layer_name = named != nullptr && named->site == Site::kLayer &&
                            IsPattern(r.value.text, true) && IsName(Expand(r.value.text, 0));
    if ((r.key.empty() || r.slot.empty()) && r.type == ValueType::kString &&
        !IsName(r.value.text) && !(r.key.empty() && layer_name)) {
      return Refuse(at, "a constant string that is not a name");
    }
    if ((r.key.empty() || r.slot.empty()) && r.type == ValueType::kReal &&
        !std::isfinite(r.value.real)) {
      return Refuse(at, "a constant real that is not finite");
    }
    if (!r.unless_fold.empty() && FindFold(r.unless_fold) == nullptr) {
      return Refuse(at, "unless a fold the catalog does not have");
    }
    if ((!r.when_key.empty() && !IsText(r.when_key)) ||
        (!r.when_value.empty() && (r.when_key.empty() || !IsName(r.when_value) || r.when_int)) ||
        (r.when_int && r.when_key.empty()) ||
        (!r.when_key.empty() && (r.when_key == r.key || !r.tensor.empty()))) {
      return Refuse(at, "an invalid source-key gate");
    }
    if (r.slot.empty()) {
      if (r.type == ValueType::kInts || r.key.empty() || !r.param.empty() ||
          !r.layer_types.empty() || !r.numerator_key.empty() || !r.divisor_key.empty() ||
          !r.tensor.empty() || r.transform != Transform::kNone || r.per_layer ||
          !r.unless_fold.empty() || r.when_layer) {
        return Refuse(at, "a requirement is a key and its value");
      }
      continue;
    }
    if (!IsName(r.param)) {
      return Refuse(at, "not a name");
    }
    if (IsPseudo(r.slot)) {
      if (PseudoParam(r.slot, r.param) != r.type || !r.layer_types.empty() || r.per_layer ||
          r.when_layer) {
        return Refuse(at, "not one of the pseudo-slot's parameters and types");
      }
      continue;
    }
    const SlotRule* slot = FindSlot(m, r.slot);
    if (slot == nullptr) {
      return Refuse(at, "a slot the mapping does not have");
    }
    if (!r.layer_types.empty() && (slot->site != Site::kLayer || !TypesWithin(r.layer_types, m))) {
      return Refuse(at, "layer types off a layer slot, or not the mapping's");
    }
    if (r.when_layer && slot->site != Site::kLayer) {
      return Refuse(at, "layer index gate off a layer slot");
    }
    if (r.per_layer && (slot->site != Site::kLayer || r.key.empty() ||
                        (r.type != ValueType::kInt && r.type != ValueType::kReal &&
                         r.type != ValueType::kString))) {
      return Refuse(at, "a per-layer key of a layer slot's number or string");
    }
  }
  for (const FoldRule& f : m.folds) {
    if (FindFold(f.fold) == nullptr || !IsName(f.container)) {
      return Refuse(std::format("{} fold {}", where, f.fold),
                    "not in the fold catalog, or no container");
    }
  }
  return {};
}

std::expected<ModelSpec, std::string> Synthesize(const Mapping& mapping, const Source& source,
                                                 std::span<const SourceValue> values) {
  if (!mapping.dialects.empty()) {
    auto selected = ResolveSourceMapping(mapping, source.architecture, source.container);
    if (!selected) return std::unexpected(selected.error());
    return Synthesize(selected->mapping, source, values);
  }
  if (mapping.role != StageRole::kTarget) {
    return Refuse(std::format("mapping {}", mapping.architecture),
                  "a drafter's mapping, which composes with its target");
  }
  if (mapping.companion != nullptr) {
    const std::string stage_prefix = std::format("{}.", mapping.companion->stage);
    const auto matches_rules = [](std::span<const TensorRule> rules, std::string_view name) {
      return std::ranges::any_of(rules, [&](const TensorRule& rule) {
        if (rule.target) return false;
        return Match(rule.pattern, name, kMaxLayers).has_value() ||
               (!rule.fallback.empty() && Match(rule.fallback, name, kMaxLayers).has_value());
      });
    };
    const bool has_prefixed_companion =
        std::ranges::any_of(source.tensors, [&](const SourceTensor& t) {
          return t.name.starts_with(stage_prefix) &&
                 matches_rules(mapping.companion->tensors, t.name.substr(stage_prefix.size()));
        });
    const bool has_unprefixed_companion =
        !has_prefixed_companion && std::ranges::any_of(source.tensors, [&](const SourceTensor& t) {
          return matches_rules(mapping.companion->tensors, t.name) &&
                 !matches_rules(mapping.tensors, t.name);
        });
    if (has_prefixed_companion || has_unprefixed_companion) {
      Source target_source = source;
      Source companion_source = source;
      companion_source.architecture = mapping.companion->architecture;
      target_source.tensors.clear();
      companion_source.tensors.clear();
      for (const SourceTensor& t : source.tensors) {
        if (has_prefixed_companion) {
          if (t.name.starts_with(stage_prefix) &&
              matches_rules(mapping.companion->tensors, t.name.substr(stage_prefix.size()))) {
            SourceTensor stripped = t;
            stripped.name = t.name.substr(stage_prefix.size());
            companion_source.tensors.push_back(std::move(stripped));
          } else {
            target_source.tensors.push_back(t);
          }
        } else {
          if (matches_rules(mapping.companion->tensors, t.name)) {
            companion_source.tensors.push_back(t);
          } else {
            target_source.tensors.push_back(t);
          }
        }
      }
      auto made = MakeStage(mapping, target_source, values, {}, {});
      if (!made) {
        return std::unexpected(made.error());
      }
      made->stage.name = "target";
      made->stage.role = StageRole::kTarget;
      ModelSpec target{.pipeline = mapping.pipeline};
      target.stages.push_back(std::move(made->stage));
      Canonicalize(target);
      if (auto ok = Validate(target); !ok) {
        return std::unexpected(ok.error());
      }
      auto composed = ComposeDrafter(target, mapping, *mapping.companion, companion_source, values);
      if (!composed) {
        return composed;
      }
      if (has_prefixed_companion) {
        EachComponent(composed->stages.back(), [&](ComponentRef& component, const std::string&) {
          for (WeightBinding& w : component.weights) {
            if (w.stage.empty()) {
              w.tensor = stage_prefix + w.tensor;
            }
          }
        });
      }
      composed->stages.back().artifact = 0;
      std::vector<std::string> shared_folds;
      for (const Stage& s : composed->stages) {
        if (s.artifact == 0) {
          for (const std::string& f : s.folds) {
            if (std::ranges::find(shared_folds, f) == shared_folds.end()) {
              shared_folds.push_back(f);
            }
          }
        }
      }
      std::ranges::sort(shared_folds);
      for (Stage& s : composed->stages) {
        if (s.artifact == 0) {
          s.folds = shared_folds;
        }
      }
      Canonicalize(*composed);
      if (auto ok = Validate(*composed); !ok) {
        return std::unexpected(ok.error());
      }
      return composed;
    }
  }
  auto made = MakeStage(mapping, source, values, {}, {});
  if (!made) {
    return std::unexpected(made.error());
  }
  made->stage.name = "target";
  made->stage.role = StageRole::kTarget;
  PipelineKind pipeline = mapping.pipeline;
  if (!mapping.decision_when_false_key.empty()) {
    Values map;
    for (const SourceValue& sv : values) map.emplace(sv.key, &sv.value);
    if (const ParamValue* v = FindValue(mapping, map, mapping.decision_when_false_key);
        v != nullptr) {
      if (const auto* b = std::get_if<bool>(v); b != nullptr && !*b) {
        pipeline = PipelineKind::kDecision;
      }
    }
  }
  ModelSpec spec{.pipeline = pipeline};
  spec.stages.push_back(std::move(made->stage));
  Canonicalize(spec);
  if (auto ok = Validate(spec); !ok) {
    return std::unexpected(ok.error());
  }
  return spec;
}

std::expected<ModelSpec, std::string> ComposeDrafter(const ModelSpec& target,
                                                     const Mapping& target_mapping,
                                                     const Mapping& drafter, const Source& source,
                                                     std::span<const SourceValue> values) {
  if (!drafter.dialects.empty()) {
    auto selected = ResolveSourceMapping(drafter, source.architecture, source.container);
    if (!selected) return std::unexpected(selected.error());
    return ComposeDrafter(target, target_mapping, selected->mapping, source, values);
  }
  const std::string where = std::format("mapping {}", drafter.architecture);
  if (drafter.role != StageRole::kDrafter || target_mapping.role != StageRole::kTarget) {
    return Refuse(where, "not a drafter's mapping composed with a target's");
  }
  if (auto ok = ValidateMapping(target_mapping); !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = Validate(target); !ok) {
    return std::unexpected(ok.error());
  }
  if (target.stages.empty() || target.stages.front().role != StageRole::kTarget ||
      target.pipeline != drafter.pipeline) {
    return Refuse(where, "a target spec whose first stage is not its target, or of another kind");
  }
  if (std::ranges::contains(target.stages, drafter.stage, &Stage::name)) {
    return Refuse(where, std::format("the target spec already has a stage {}", drafter.stage));
  }
  const Stage& head = target.stages.front();
  // The target's facts: its last KV-owning layer of each of its mapping's
  // types. A layer with a `kv_layer` param shares another layer's KV cache
  // (e.g. Gemma 4 E2B/E4B's trailing `shared_kv_layers`), so a drafter that
  // borrows target KV must read the last KV-owning layer of its type. When the
  // target's layers carry an attention `window` param and the mapping has a
  // binary sliding/global type split (`layer_flag_type`), infer each layer's
  // actual type from `window > 0` so both explicit per-layer `layer_type_key`
  // dialects (HF/NVFP4/MLX/EXL3) and non-default sliding patterns (E2B's 4:1)
  // resolve accurately.
  std::vector<SourceValue> facts;
  const auto layers = static_cast<std::uint32_t>(head.layers.size());
  const auto layer_owns_kv = [](const Layer& layer) {
    return std::ranges::none_of(
        layer.components, [](const ComponentRef& c) { return c.Find("kv_layer") != nullptr; });
  };
  char other_flag_type = '\0';
  if (target_mapping.layer_flag_type != '\0') {
    for (const char ch : target_mapping.layer_types) {
      if (ch == target_mapping.layer_flag_type) continue;
      if (other_flag_type == '\0') {
        other_flag_type = ch;
      } else if (other_flag_type != ch) {
        other_flag_type = '\0';
        break;
      }
    }
  }
  const auto layer_type_of = [&](std::uint32_t il) -> char {
    if (other_flag_type != '\0') {
      for (const ComponentRef& c : head.layers[il].components) {
        if (const Param* w = c.Find("window")) {
          if (const auto* win = std::get_if<std::int64_t>(&w->value)) {
            return *win > 0 ? target_mapping.layer_flag_type : other_flag_type;
          }
        }
      }
    }
    if (target_mapping.layer_type_key.empty() && !target_mapping.layer_types.empty()) {
      return target_mapping.layer_types.at(il % target_mapping.layer_types.size());
    }
    return '\0';
  };
  // A scheduled target's stage layers are visits, not its pattern's layers:
  // no facts (a drafter rule reading one refuses).
  for (const char t :
       target_mapping.schedule.Empty() ? target_mapping.layer_types : std::string_view{}) {
    const std::string key = std::format("{}{}", kTargetLastLayer, t);
    if (std::ranges::contains(facts, key, &SourceValue::key)) {
      continue;
    }
    std::optional<std::uint32_t> fallback;
    std::optional<std::uint32_t> owned;
    for (std::uint32_t il = layers; il-- > 0;) {
      if (layer_type_of(il) != t) continue;
      if (!fallback) fallback = il;
      if (layer_owns_kv(head.layers[il])) {
        owned = il;
        break;
      }
    }
    if (const auto picked = owned ? owned : fallback) {
      facts.push_back({.key = key, .value = ParamValue(std::int64_t{*picked})});
    }
  }
  if (head.heads.softcap.has_value()) {
    facts.push_back({.key = "llmp.target.softcap", .value = ParamValue(*head.heads.softcap)});
  }
  if (head.heads.output.has_value()) {
    for (const Param& p : head.heads.output->params) {
      if (p.name == "rows") {
        if (const auto* rows = std::get_if<std::int64_t>(&p.value)) {
          facts.push_back({.key = "llmp.target.vocab_rows", .value = ParamValue(*rows)});
        }
        break;
      }
    }
  }
  auto made = MakeStage(drafter, source, values, facts, head.name);
  if (!made) {
    return std::unexpected(made.error());
  }
  // A target rule names an anchor tensor, not a physical encoding part. Borrow
  // its complete logical role so split tables keep all of their source parts.
  Status borrowed;
  EachComponent(made->stage, [&](ComponentRef& component, const std::string& path) {
    if (!borrowed) return;
    std::vector<WeightBinding> bindings;
    for (const WeightBinding& requested : component.weights) {
      if (requested.stage != head.name) {
        bindings.push_back(requested);
        continue;
      }
      std::optional<std::vector<WeightBinding>> found;
      EachComponent(head, [&](const ComponentRef& owner, const std::string&) {
        if (!borrowed) return;
        for (const WeightBinding& anchor : owner.weights) {
          if (anchor.tensor != requested.tensor || anchor.experts != requested.experts) continue;
          std::vector<WeightBinding> group;
          for (const WeightBinding& part : owner.weights) {
            if (part.role != anchor.role) continue;
            auto binding = part;
            binding.role = requested.role;
            if (binding.stage.empty()) binding.stage = head.name;
            group.push_back(std::move(binding));
          }
          if (found && *found != group) {
            borrowed = Refuse(requested.tensor, "ambiguous target weight role");
            return;
          }
          found = std::move(group);
        }
      });
      if (!borrowed) return;
      // Tied-embedding targets (e.g. lfm2moe, qwen3) bind heads.output's
      // weight role to token_embd.weight rather than output.weight. When a
      // drafter's output head falls back to the target and no tensor matches
      // the anchor name literally, borrow the target's output-head role.
      if (!found && path == "heads.output" && head.heads.output.has_value()) {
        std::vector<WeightBinding> group;
        for (const WeightBinding& part : head.heads.output->weights) {
          if (part.role != requested.role || part.experts != requested.experts) continue;
          auto binding = part;
          if (binding.stage.empty()) binding.stage = head.name;
          group.push_back(std::move(binding));
        }
        if (!group.empty()) {
          found = std::move(group);
        }
      }
      if (!found) {
        borrowed = Refuse(requested.tensor, "no target weight role contains this anchor");
        return;
      }
      if (bindings.size() > kMaxWeights || found->size() > kMaxWeights - bindings.size()) {
        borrowed = Refuse(requested.tensor, "borrowed target role exceeds the weight bound");
        return;
      }
      bindings.insert(bindings.end(), found->begin(), found->end());
    }
    component.weights = std::move(bindings);
  });
  if (!borrowed) return std::unexpected(borrowed.error());
  ModelSpec spec = target;
  std::uint32_t artifact = 0;
  for (const Stage& s : spec.stages) {
    artifact = std::max(artifact, s.artifact + 1);
  }
  Stage& stage = made->stage;
  stage.name = std::string(drafter.stage);
  stage.role = StageRole::kDrafter;
  stage.artifact = artifact;
  if (drafter.draft) {
    const auto& recipe = *drafter.draft;
    const auto integer = [&](std::string_view key, std::uint64_t least,
                             std::uint64_t most) -> std::expected<std::uint64_t, std::string> {
      const auto found = std::ranges::find_if(
          values, [&](const SourceValue& v) { return MatchesCanonicalKey(drafter, key, v.key); });
      return Count(found == values.end() ? nullptr : &found->value, key, least, most);
    };
    switch (recipe.shape) {
      case DraftRecipe::Shape::kAnchored:
        stage.drafting = AnchoredDraft{};
        break;
      case DraftRecipe::Shape::kBlock: {
        bool anchor_row = recipe.anchor_row;
        if (!recipe.sample_from_anchor_key.empty()) {
          const auto found = std::ranges::find_if(values, [&](const SourceValue& v) {
            return MatchesCanonicalKey(drafter, recipe.sample_from_anchor_key, v.key);
          });
          if (found != values.end()) {
            const auto* flag = std::get_if<bool>(&found->value);
            if (flag == nullptr) {
              return Refuse(where,
                            std::format("{} must be a boolean", recipe.sample_from_anchor_key));
            }
            anchor_row = !*flag;
          }
        }
        auto depth = integer(recipe.depth_key, anchor_row ? 2 : 1, UINT32_MAX - 1);
        if (!depth) return std::unexpected(depth.error());
        std::int32_t fill_token = 0;
        if (!recipe.fill_key.empty()) {
          auto fill = integer(recipe.fill_key, 0, INT32_MAX);
          if (!fill) return std::unexpected(fill.error());
          fill_token = static_cast<std::int32_t>(*fill);
        }
        stage.drafting = BlockDraft{static_cast<std::uint32_t>(*depth - (anchor_row ? 1 : 0)),
                                    fill_token, anchor_row};
        break;
      }
      case DraftRecipe::Shape::kMtp: {
        stage.drafting = MtpDraft{};
        break;
      }
    }
  }
  Stage& target_stage = spec.stages.front();
  const auto emit_read = [&](const ReadRule& r, std::string read_name,
                             std::uint32_t idx) -> std::expected<void, std::string> {
    stage.reads.push_back({.stage = target_stage.name, .kind = r.kind, .name = read_name});
    if (r.kind != ReadKind::kTap) {
      return {};
    }
    // A layer's tap is the target's last layer's, or the one the drafter's
    // source names (the streams entering it: after the layer before).
    std::uint32_t tap_layer = r.point == TapPoint::kPostFinalNorm || target_stage.layers.empty()
                                  ? 0
                                  : static_cast<std::uint32_t>(target_stage.layers.size() - 1);
    if (!r.layers_key.empty()) {
      const auto found = std::ranges::find_if(values, [&](const SourceValue& v) {
        return MatchesCanonicalKey(drafter, r.layers_key, v.key);
      });
      const auto* list =
          found == values.end() ? nullptr : std::get_if<std::vector<std::int64_t>>(&found->value);
      const auto count = static_cast<std::int64_t>(target_stage.layers.size());
      const std::int64_t entry =
          list != nullptr && idx < list->size() ? (*list)[idx] : std::int64_t{-1};
      if (r.entering ? entry <= 0 || entry > count : entry < 0 || entry >= count) {
        return Refuse(where,
                      std::format("read {}: {} names no layer of the target's {} ({})", read_name,
                                  r.layers_key, count, r.entering ? "entering" : "after"));
      }
      // A list out of order, or naming a layer twice: the references
      // disagree on what it means (vLLM sorts and dedups the layers,
      // model_executor/models/interfaces.py:1568; the trainers concatenate
      // the features in list order), so it is ambiguous and refused.
      if (idx > 0 && (*list)[idx - 1] >= entry) {
        return Refuse(where, std::format("read {}: {} does not name ascending distinct layers",
                                         read_name, r.layers_key));
      }
      if (r.point == TapPoint::kPostFinalNorm) {
        if (entry != count) {
          return Refuse(where,
                        std::format("read {}: {} post-final-norm entry {} != target layers {}",
                                    read_name, r.layers_key, entry, count));
        }
        tap_layer = 0;
      } else {
        const std::int64_t layer = r.entering ? entry - 1 : entry;
        tap_layer = static_cast<std::uint32_t>(layer);
      }
    }
    // A single-width layer-out tap on a multi-stream hyper-connection target:
    //   - On a Sinkhorn mHC target (e.g. glm5_next, deepseek4) or when no
    //     following layer starts with `hc.mix`, collapse the layer's residual
    //     streams by unweighted mean (`TapPoint::kStreamMean` at `tap_layer`).
    //   - On a sigmoid HC target (e.g. qwen4exp) where the following layer
    //     starts with `hc.mix`, tap that layer's collapsed single-width input
    //     stream (`TapPoint::kLayerMixed` at `tap_layer + 1`, matching Qwen4
    //     DFlash2 / TensorFold `Mode.mixed`).
    const bool hc_streams = target_stage.stream.streams > 1 &&
                            target_stage.stream.mixing.has_value() &&
                            target_stage.stream.mixing->kind == "residual.hc";
    TapPoint point = r.point;
    if (r.point == TapPoint::kLayerOut && hc_streams) {
      const Param* mix = target_stage.stream.mixing->Find("mix");
      const bool sinkhorn_hc = mix != nullptr && std::holds_alternative<std::string>(mix->value) &&
                               std::get<std::string>(mix->value) == "sinkhorn";
      const std::uint32_t next_layer = tap_layer + 1;
      const bool next_has_hc_mix = !sinkhorn_hc && next_layer < target_stage.layers.size() &&
                                   std::ranges::any_of(
                                       target_stage.layers[next_layer].components,
                                       [](const ComponentRef& c) { return c.kind == "hc.mix"; });
      if (next_has_hc_mix) {
        point = TapPoint::kLayerMixed;
        tap_layer = next_layer;
      } else {
        point = TapPoint::kStreamMean;
      }
    }
    const auto tap = std::ranges::find(target_stage.taps, read_name, &FeatureTap::name);
    if (tap == target_stage.taps.end()) {
      target_stage.taps.push_back(
          {.name = std::move(read_name), .layer = tap_layer, .point = point});
    } else if (tap->point != point || tap->layer != tap_layer) {
      return Refuse(where,
                    std::format("the target's tap {} is not the one the drafter reads", read_name));
    }
    return {};
  };
  for (const ReadRule& r : drafter.reads) {
    if (r.all_layers) {
      if (r.layers_key.empty()) {
        return Refuse(where, "all_layers read requires layers_key");
      }
      const auto found = std::ranges::find_if(values, [&](const SourceValue& v) {
        return MatchesCanonicalKey(drafter, r.layers_key, v.key);
      });
      const auto* list =
          found == values.end() ? nullptr : std::get_if<std::vector<std::int64_t>>(&found->value);
      if (list == nullptr || list->empty() || list->size() > target_stage.layers.size()) {
        return Refuse(where,
                      std::format("read {}: {} must be a non-empty layer list within target layers",
                                  r.name, r.layers_key));
      }
      for (std::uint32_t i = 0; i < list->size(); ++i) {
        if (auto ok = emit_read(r, std::format("{}_{}", r.name, i), i); !ok) {
          return std::unexpected(ok.error());
        }
      }
      continue;
    }
    if (auto ok = emit_read(r, std::string(r.name), r.index); !ok) {
      return std::unexpected(ok.error());
    }
  }
  // The drafter's folds are its own artifact's, never merged with the
  // target's: the two may come from different containers.
  spec.stages.push_back(std::move(stage));
  Canonicalize(spec);
  if (auto ok = Validate(spec); !ok) {
    return std::unexpected(ok.error());
  }
  return spec;
}

}  // namespace llmp::spec
