// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "grammar/schema_validator.h"

#include <xgrammar/compiler.h>
#include <xgrammar/grammar.h>
#include <xgrammar/matcher.h>
#include <xgrammar/tokenizer_info.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <variant>
#include <vector>

#include "base/json.h"
#include "grammar/internal.h"

namespace llmp::grammar {
namespace {

using llmp::base::json::AppendQuoted;
using llmp::base::json::Document;
using llmp::base::json::Kind;
using llmp::base::json::Limits;
using llmp::base::json::Parse;
using llmp::base::json::Value;

constexpr std::array<std::string_view, 7> kValidTypes = {
    "object", "array", "string", "integer", "number", "boolean", "null",
};

constexpr std::array<std::string_view, 11> kSupportedFormats = {
    "date",     "time", "date-time", "duration", "email",        "hostname",
    "ipv4",     "ipv6", "uuid",      "uri",      "uri-reference",
};

constexpr std::array<std::string_view, 31> kSupportedKeywords = {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "minProperties",
    "maxProperties",
    "items",
    "prefixItems",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "pattern",
    "format",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "enum",
    "const",
    "anyOf",
    "oneOf",
    "allOf",
    "$defs",
    "definitions",
    "$ref",
    "$schema",
    "$id",
    "title",
    "description",
};

constexpr std::array<std::string_view, 3> kExtraMetadataKeywords = {
    "default",
    "examples",
    "$comment",
};

constexpr std::array<std::string_view, 25> kValueConstrainingKeywords = {
    "type",       "properties",       "required",         "additionalProperties",
    "minProperties", "maxProperties", "items",            "prefixItems",
    "minItems",   "maxItems",         "minLength",        "maxLength",
    "pattern",    "format",           "minimum",          "maximum",
    "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "enum",
    "const",      "anyOf",            "oneOf",            "allOf",
    "$ref",
};

bool IsInList(std::string_view value, const auto& list) {
  return std::ranges::find(list, value) != list.end();
}

bool IsSupportedKeyword(std::string_view key) {
  return IsInList(key, kSupportedKeywords) || IsInList(key, kExtraMetadataKeywords);
}

bool IsValueConstrainingKeyword(std::string_view key) {
  return IsInList(key, kValueConstrainingKeywords);
}

bool IsWholeJsonNumber(Value val) {
  if (!val.is_number()) return false;
  if (val.is_integer()) return true;
  auto d = val.float64();
  return d.has_value() && std::isfinite(*d) && *d == std::floor(*d);
}

bool ValueMatchesJsonSchemaType(Value val, std::string_view type_name) {
  if (type_name == "null") return val.is_null();
  if (type_name == "boolean") return val.is_bool();
  if (type_name == "string") return val.is_string();
  if (type_name == "array") return val.is_array();
  if (type_name == "object") return val.is_object();
  if (type_name == "number") return val.is_number();
  if (type_name == "integer") return IsWholeJsonNumber(val);
  return false;
}

bool ValueMatchesTypeKeyword(Value val, Value type_node) {
  if (type_node.is_string()) {
    return ValueMatchesJsonSchemaType(val, type_node.string());
  }
  if (type_node.is_array()) {
    for (std::size_t i = 0; i < type_node.size(); ++i) {
      Value elem = type_node.at(i);
      if (elem.is_string() && ValueMatchesJsonSchemaType(val, elem.string())) {
        return true;
      }
    }
  }
  return false;
}

bool IsValidTypeName(std::string_view name) { return IsInList(name, kValidTypes); }

bool IsSupportedFormat(std::string_view format) { return IsInList(format, kSupportedFormats); }

Error MakeError(ErrorCode code, std::string message) {
  return Error{.code = code, .message = std::move(message)};
}

bool JsonValuesEqual(Value a, Value b, std::size_t depth, std::size_t max_depth);

// Converts a JSON Schema `pattern` (ECMA-262 unanchored substring match) into a
// whole-string regex for xgrammar (which treats regexes as whole-string matches
// and ignores `^`/`$`). Rejects unescaped `^`/`$` anchors that do not sit at
// top-level alternative boundaries.
std::expected<std::string, Error> NormalizePatternForWholeStringMatch(std::string_view pattern,
                                                                      std::string_view path) {
  bool case_insensitive = false;
  std::string_view body = pattern;
  if (body.starts_with("(?i)")) {
    case_insensitive = true;
    body.remove_prefix(4);
  }

  // Split into top-level alternatives (unescaped '|' at paren depth 0 outside [...]).
  std::vector<std::string_view> alts;
  std::size_t alt_start = 0;
  std::size_t paren_depth = 0;
  bool in_class = false;
  bool class_first = false;
  for (std::size_t i = 0; i < body.size(); ++i) {
    const char ch = body[i];
    if (ch == '\\') {
      if (i + 1 < body.size()) {
        ++i;
      }
      class_first = false;
      continue;
    }
    if (in_class) {
      if (ch == ']' && !class_first) {
        in_class = false;
      } else if (ch == '^' && class_first) {
        // Negated class opening `[^` still allows literal `]` immediately after.
        continue;
      }
      class_first = false;
      continue;
    }
    if (ch == '[') {
      in_class = true;
      class_first = true;
    } else if (ch == '(') {
      ++paren_depth;
    } else if (ch == ')' && paren_depth > 0) {
      --paren_depth;
    } else if (ch == '|' && paren_depth == 0) {
      alts.push_back(body.substr(alt_start, i - alt_start));
      alt_start = i + 1;
    }
  }
  alts.push_back(body.substr(alt_start));

  std::string out;
  out.reserve(pattern.size() + alts.size() * 20U);
  if (case_insensitive) {
    out.append("(?i)");
  }

  for (std::size_t alt_idx = 0; alt_idx < alts.size(); ++alt_idx) {
    if (alt_idx > 0) {
      out.push_back('|');
    }
    const std::string_view alt = alts[alt_idx];
    const bool anchored_start = !alt.empty() && alt.front() == '^';
    const std::size_t scan_begin = anchored_start ? 1U : 0U;

    // Scan the alternative to detect a trailing unescaped '$' and reject any
    // non-boundary unescaped '^' or '$' outside character classes.
    bool anchored_end = false;
    bool alt_in_class = false;
    bool alt_class_first = false;
    for (std::size_t i = scan_begin; i < alt.size(); ++i) {
      const char ch = alt[i];
      if (ch == '\\') {
        if (i + 1 < alt.size()) {
          ++i;
        }
        alt_class_first = false;
        continue;
      }
      if (alt_in_class) {
        if (ch == ']' && !alt_class_first) {
          alt_in_class = false;
        } else if (ch == '^' && alt_class_first) {
          continue;
        }
        alt_class_first = false;
        continue;
      }
      if (ch == '[') {
        alt_in_class = true;
        alt_class_first = true;
      } else if (ch == '^') {
        return std::unexpected(MakeError(
            ErrorCode::kUnsupportedSchema,
            std::string(path) +
                ": 'pattern' anchor '^' is only supported at the start of a top-level alternative"));
      } else if (ch == '$') {
        if (i + 1 == alt.size()) {
          anchored_end = true;
        } else {
          return std::unexpected(MakeError(
              ErrorCode::kUnsupportedSchema,
              std::string(path) +
                  ": 'pattern' anchor '$' is only supported at the end of a top-level alternative"));
        }
      }
    }

    const std::size_t core_end = anchored_end ? (alt.size() - 1U) : alt.size();
    const std::string_view core = alt.substr(scan_begin, core_end - scan_begin);
    if (core.empty()) {
      if (anchored_start && anchored_end) {
        if (alts.size() == 1U) {
          out.append("^$");
        }
        // In multi-alternative regexes, an empty alternative matches the empty string.
      } else {
        out.append("[\\s\\S]*");
      }
    } else if (anchored_start && anchored_end) {
      out.append(core);
    } else {
      if (!anchored_start) {
        out.append("[\\s\\S]*");
      }
      out.append("(?:");
      out.append(core);
      out.push_back(')');
      if (!anchored_end) {
        out.append("[\\s\\S]*");
      }
    }
  }
  return out;
}

std::expected<std::string, Error> DecodeJsonPointerSegment(std::string_view segment) {
  std::string out;
  out.reserve(segment.size());
  for (std::size_t i = 0; i < segment.size(); ++i) {
    if (segment[i] == '~') {
      if (i + 1 >= segment.size()) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidSchema, "invalid '~' escape in $ref JSON pointer"));
      }
      if (segment[i + 1] == '0') {
        out.push_back('~');
      } else if (segment[i + 1] == '1') {
        out.push_back('/');
      } else {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidSchema, "invalid '~' escape sequence in $ref JSON pointer"));
      }
      ++i;
    } else {
      out.push_back(segment[i]);
    }
  }
  return out;
}

std::expected<Value, Error> ResolveJsonPointer(Value root, std::string_view ref) {
  if (!ref.starts_with("#/")) {
    return std::unexpected(MakeError(
        ErrorCode::kUnsupportedSchema,
        "unsupported $ref '" + std::string(ref) + "': only internal JSON pointers '#/' are supported"));
  }
  Value current = root;
  std::size_t pos = 2;
  while (pos <= ref.size()) {
    const std::size_t slash = ref.find('/', pos);
    const std::string_view raw_segment =
        slash == std::string_view::npos ? ref.substr(pos) : ref.substr(pos, slash - pos);
    auto segment = DecodeJsonPointerSegment(raw_segment);
    if (!segment) {
      return std::unexpected(segment.error());
    }
    if (!current.is_object()) {
      return std::unexpected(
          MakeError(ErrorCode::kInvalidSchema, "unresolved $ref '" + std::string(ref) + "'"));
    }
    auto next = current.find(*segment);
    if (!next) {
      return std::unexpected(
          MakeError(ErrorCode::kInvalidSchema, "unresolved $ref '" + std::string(ref) + "'"));
    }
    current = *next;
    if (slash == std::string_view::npos) {
      break;
    }
    pos = slash + 1;
  }
  if (!current.is_object()) {
    return std::unexpected(MakeError(
        ErrorCode::kUnsupportedSchema,
        "$ref target '" + std::string(ref) + "' must be a JSON object schema"));
  }
  return current;
}

std::expected<std::int64_t, Error> ParseSafeIntegerBound(Value value, std::string_view keyword,
                                                         std::string_view path) {
  if (!value.is_number()) {
    return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                     std::string(path) + ": '" + std::string(keyword) +
                                         "' must be a number"));
  }
  if (auto exact = value.int64(); exact.has_value()) {
    return *exact;
  }
  auto d = value.float64();
  if (!d || !std::isfinite(*d)) {
    return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                     std::string(path) + ": '" + std::string(keyword) +
                                         "' must be a finite number"));
  }
  if (*d != std::floor(*d)) {
    return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                     std::string(path) + ": '" + std::string(keyword) +
                                         "' for integer type must be a whole number"));
  }
  // Guard against IEEE-754 double rounding at the 64-bit signed integer boundary
  // (xgrammar's SchemaParser rejects ±9223372036854776000.0).
  constexpr double kSafeMin = -9223372036854775808.0;
  constexpr double kSafeMax = 9223372036854774784.0;
  if (*d <= kSafeMin || *d >= kSafeMax) {
    return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                     std::string(path) + ": '" + std::string(keyword) +
                                         "' exceeds 64-bit integer precision bounds"));
  }
  return static_cast<std::int64_t>(*d);
}

std::expected<double, Error> ParseFiniteNumber(Value value, std::string_view keyword,
                                               std::string_view path) {
  if (!value.is_number()) {
    return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                     std::string(path) + ": '" + std::string(keyword) +
                                         "' must be a number"));
  }
  auto d = value.float64();
  if (!d || !std::isfinite(*d)) {
    return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                     std::string(path) + ": '" + std::string(keyword) +
                                         "' must be a finite number"));
  }
  return *d;
}

std::expected<std::uint64_t, Error> ParseNonNegativeCount(Value value, std::string_view keyword,
                                                          std::string_view path,
                                                          std::uint64_t max_allowed) {
  if (!value.is_number() || !value.is_integer()) {
    return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                     std::string(path) + ": '" + std::string(keyword) +
                                         "' must be a non-negative integer"));
  }
  auto u = value.uint64();
  if (!u) {
    return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                     std::string(path) + ": '" + std::string(keyword) +
                                         "' must be a non-negative integer"));
  }
  if (*u > max_allowed) {
    return std::unexpected(MakeError(ErrorCode::kSchemaTooLarge,
                                     std::string(path) + ": '" + std::string(keyword) +
                                         "' exceeds maximum allowed bound"));
  }
  return *u;
}

std::expected<Value, Error> ResolveJsonPointer(Value root, std::string_view ref);

std::optional<Value> ResolveDirectRefChain(Value root, Value node, std::size_t max_ref_depth) {
  std::unordered_set<std::string> seen;
  Value cur = node;
  std::size_t hops = 0;
  while (cur.is_object()) {
    auto ref = cur.find("$ref");
    if (!ref.has_value()) {
      return cur;
    }
    if (!ref->is_string() || hops >= max_ref_depth) {
      return std::nullopt;
    }
    std::string uri(ref->string());
    if (!seen.insert(uri).second) {
      return std::nullopt;
    }
    auto target = ResolveJsonPointer(root, uri);
    if (!target) {
      return std::nullopt;
    }
    cur = *target;
    ++hops;
  }
  return std::nullopt;
}

std::optional<std::vector<Value>> ExtractFiniteValues(Value node) {
  if (!node.is_object()) return std::nullopt;
  if (auto c = node.find("const"); c.has_value()) {
    return std::vector<Value>{*c};
  }
  if (auto e = node.find("enum"); e.has_value() && e->is_array() && e->size() > 0) {
    std::vector<Value> values;
    values.reserve(e->size());
    for (std::size_t i = 0; i < e->size(); ++i) {
      values.push_back(e->at(i));
    }
    return values;
  }
  return std::nullopt;
}

std::optional<std::vector<std::string_view>> ExtractExplicitTypeSet(Value node) {
  if (!node.is_object()) return std::nullopt;
  auto t = node.find("type");
  if (!t.has_value()) return std::nullopt;
  if (t->is_string()) {
    return std::vector<std::string_view>{t->string()};
  }
  if (t->is_array() && t->size() > 0) {
    std::vector<std::string_view> types;
    types.reserve(t->size());
    for (std::size_t i = 0; i < t->size(); ++i) {
      if (!t->at(i).is_string()) return std::nullopt;
      types.push_back(t->at(i).string());
    }
    return types;
  }
  return std::nullopt;
}

bool TypeSetsOverlap(const std::vector<std::string_view>& lhs,
                     const std::vector<std::string_view>& rhs) {
  for (std::string_view a : lhs) {
    for (std::string_view b : rhs) {
      if (a == b) return true;
      if ((a == "integer" || a == "number") && (b == "integer" || b == "number")) {
        return true;
      }
    }
  }
  return false;
}

bool AreDirectTypeOrFiniteDisjoint(Value a, Value b, const SchemaLimits& limits) {
  const auto fa = ExtractFiniteValues(a);
  const auto fb = ExtractFiniteValues(b);
  const auto ta = ExtractExplicitTypeSet(a);
  const auto tb = ExtractExplicitTypeSet(b);

  if (fa && fb) {
    for (const Value& va : *fa) {
      for (const Value& vb : *fb) {
        if (JsonValuesEqual(va, vb, /*depth=*/0, limits.max_depth)) {
          return false;
        }
      }
    }
    return true;
  }
  if (fa && tb) {
    for (const Value& va : *fa) {
      for (std::string_view t : *tb) {
        if (ValueMatchesJsonSchemaType(va, t)) {
          return false;
        }
      }
    }
    return true;
  }
  if (fb && ta) {
    for (const Value& vb : *fb) {
      for (std::string_view t : *ta) {
        if (ValueMatchesJsonSchemaType(vb, t)) {
          return false;
        }
      }
    }
    return true;
  }
  if (ta && tb) {
    return !TypeSetsOverlap(*ta, *tb);
  }
  return false;
}

bool ObjectRequiresProperty(Value obj_schema, std::string_view key) {
  auto req = obj_schema.find("required");
  if (!req.has_value() || !req->is_array()) return false;
  for (std::size_t i = 0; i < req->size(); ++i) {
    if (req->at(i).is_string() && req->at(i).string() == key) {
      return true;
    }
  }
  return false;
}

bool AreOneOfPairDisjoint(Value root, Value lhs_raw, Value rhs_raw, const SchemaLimits& limits) {
  auto lhs = ResolveDirectRefChain(root, lhs_raw, limits.max_ref_depth);
  auto rhs = ResolveDirectRefChain(root, rhs_raw, limits.max_ref_depth);
  if (!lhs || !rhs) return false;

  if (AreDirectTypeOrFiniteDisjoint(*lhs, *rhs, limits)) {
    return true;
  }

  // Discriminated object union: both branches require type "object" and share
  // a required property whose schemas are provably disjoint.
  const auto ta = ExtractExplicitTypeSet(*lhs);
  const auto tb = ExtractExplicitTypeSet(*rhs);
  if (ta && tb && ta->size() == 1U && (*ta)[0] == "object" && tb->size() == 1U &&
      (*tb)[0] == "object") {
    auto req_a = lhs->find("required");
    auto props_a = lhs->find("properties");
    auto props_b = rhs->find("properties");
    if (req_a.has_value() && req_a->is_array() && props_a.has_value() && props_a->is_object() &&
        props_b.has_value() && props_b->is_object()) {
      for (std::size_t i = 0; i < req_a->size(); ++i) {
        if (!req_a->at(i).is_string()) continue;
        const std::string_view disc_key = req_a->at(i).string();
        if (!ObjectRequiresProperty(*rhs, disc_key)) continue;
        auto pa = props_a->find(disc_key);
        auto pb = props_b->find(disc_key);
        if (!pa.has_value() || !pb.has_value()) continue;
        auto pa_res = ResolveDirectRefChain(root, *pa, limits.max_ref_depth);
        auto pb_res = ResolveDirectRefChain(root, *pb, limits.max_ref_depth);
        if (pa_res && pb_res && AreDirectTypeOrFiniteDisjoint(*pa_res, *pb_res, limits)) {
          return true;
        }
      }
    }
  }
  return false;
}

bool AreOneOfBranchesPairwiseDisjoint(Value root, Value one_of_arr, const SchemaLimits& limits) {
  for (std::size_t i = 0; i < one_of_arr.size(); ++i) {
    for (std::size_t j = i + 1; j < one_of_arr.size(); ++j) {
      if (!AreOneOfPairDisjoint(root, one_of_arr.at(i), one_of_arr.at(j), limits)) {
        return false;
      }
    }
  }
  return true;
}

class SchemaValidator {
 public:
  SchemaValidator(Value root, const SchemaLimits& limits) : root_(root), limits_(limits) {}

  std::expected<void, Error> ValidateRoot() {
    if (!root_.is_object()) {
      return std::unexpected(
          MakeError(ErrorCode::kUnsupportedSchema, "root JSON schema must be a JSON object"));
    }
    return ValidateNode(root_, "#", /*depth=*/0);
  }

 private:
  std::expected<void, Error> ValidateNode(Value node, const std::string& path, std::size_t depth) {
    if (depth > limits_.max_depth) {
      return std::unexpected(MakeError(ErrorCode::kSchemaTooDeep,
                                       path + ": schema nesting depth exceeds limit"));
    }
    if (!node.is_object()) {
      return std::unexpected(
          MakeError(ErrorCode::kUnsupportedSchema, path + ": schema node must be a JSON object"));
    }

    // Check every keyword in the object against our documented subset.
    for (std::size_t i = 0; i < node.size(); ++i) {
      const std::string_view key = node.key(i);
      if (!IsSupportedKeyword(key)) {
        return std::unexpected(MakeError(
            ErrorCode::kUnsupportedSchema,
            path + ": unsupported JSON schema keyword '" + std::string(key) + "'"));
      }
    }

    // Validate $ref and detect direct pure-$ref cycles.
    if (auto ref = node.find("$ref"); ref.has_value()) {
      if (!ref->is_string()) {
        return std::unexpected(MakeError(ErrorCode::kInvalidSchema, path + ": '$ref' must be a string"));
      }
      auto target = ResolveJsonPointer(root_, ref->string());
      if (!target) {
        return std::unexpected(target.error());
      }
      // Detect pure $ref -> $ref cycles (e.g. A -> B -> A) and validate the
      // resolved target so $ref cannot point into unvalidated metadata objects
      // (such as "default", "examples", or "const").
      std::unordered_set<std::string> seen_refs;
      std::string resolved_uri(ref->string());
      seen_refs.insert(resolved_uri);
      Value cur = *target;
      std::size_t hops = 0;
      while (auto next_ref = cur.find("$ref")) {
        if (!next_ref->is_string()) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidSchema, path + ": '$ref' target has non-string '$ref'"));
        }
        ++hops;
        if (hops > limits_.max_ref_depth) {
          return std::unexpected(
              MakeError(ErrorCode::kSchemaTooDeep, path + ": $ref chain exceeds maximum depth"));
        }
        std::string next_uri(next_ref->string());
        if (!seen_refs.insert(next_uri).second) {
          return std::unexpected(MakeError(
              ErrorCode::kInvalidSchema,
              path + ": cyclic direct $ref chain involving '" + next_uri + "'"));
        }
        auto next_target = ResolveJsonPointer(root_, next_uri);
        if (!next_target) {
          return std::unexpected(next_target.error());
        }
        resolved_uri = std::move(next_uri);
        cur = *next_target;
      }
      if (validated_refs_.insert(resolved_uri).second) {
        if (auto res = ValidateNode(cur, resolved_uri, depth + 1); !res) {
          return res;
        }
      }
    }

    // Validate type.
    bool is_integer_type = false;
    bool has_number_type = false;
    if (auto type_val = node.find("type"); type_val.has_value()) {
      if (type_val->is_string()) {
        const std::string_view t = type_val->string();
        if (!IsValidTypeName(t)) {
          return std::unexpected(MakeError(
              ErrorCode::kInvalidSchema, path + ": invalid type '" + std::string(t) + "'"));
        }
        is_integer_type = (t == "integer");
        has_number_type = (t == "number");
      } else if (type_val->is_array()) {
        if (type_val->size() == 0) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidSchema, path + ": 'type' array must not be empty"));
        }
        std::unordered_set<std::string_view> seen_types;
        for (std::size_t i = 0; i < type_val->size(); ++i) {
          Value elem = type_val->at(i);
          if (!elem.is_string() || !IsValidTypeName(elem.string())) {
            return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                             path + ": 'type' array contains invalid type"));
          }
          if (!seen_types.insert(elem.string()).second) {
            return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                             path + ": 'type' array contains duplicate type"));
          }
          if (elem.string() == "integer") {
            is_integer_type = true;
          } else if (elem.string() == "number") {
            has_number_type = true;
          }
        }
      } else {
        return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                         path + ": 'type' must be a string or array of strings"));
      }
    }

    // Validate object keywords.
    if (auto props = node.find("properties"); props.has_value()) {
      if (!props->is_object()) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidSchema, path + ": 'properties' must be an object"));
      }
      for (std::size_t i = 0; i < props->size(); ++i) {
        const std::string child_path = path + "/properties/" + std::string(props->key(i));
        if (auto res = ValidateNode(props->member(i), child_path, depth + 1); !res) {
          return res;
        }
      }
    }

    if (auto req = node.find("required"); req.has_value()) {
      if (!req->is_array()) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidSchema, path + ": 'required' must be an array"));
      }
      std::unordered_set<std::string_view> seen_req;
      for (std::size_t i = 0; i < req->size(); ++i) {
        Value item = req->at(i);
        if (!item.is_string()) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidSchema, path + ": 'required' elements must be strings"));
        }
        if (!seen_req.insert(item.string()).second) {
          return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                           path + ": 'required' contains duplicate key '" +
                                               std::string(item.string()) + "'"));
        }
      }
    }

    if (auto addl = node.find("additionalProperties"); addl.has_value()) {
      if (!addl->is_bool()) {
        if (auto res = ValidateNode(*addl, path + "/additionalProperties", depth + 1); !res) {
          return res;
        }
      } else if (!addl->boolean()) {
        if (auto req = node.find("required"); req.has_value()) {
          const auto props = node.find("properties");
          for (std::size_t i = 0; i < req->size(); ++i) {
            const std::string_view req_key = req->at(i).string();
            const bool in_props = props.has_value() && props->find(req_key).has_value();
            if (!in_props) {
              return std::unexpected(MakeError(
                  ErrorCode::kInvalidSchema,
                  path + ": required property '" + std::string(req_key) +
                      "' is not declared in 'properties' while 'additionalProperties' is false"));
            }
          }
        }
      }
    }

    std::optional<std::uint64_t> min_props;
    std::optional<std::uint64_t> max_props;
    if (auto v = node.find("minProperties"); v.has_value()) {
      auto parsed = ParseNonNegativeCount(*v, "minProperties", path, limits_.max_length_bound);
      if (!parsed) return std::unexpected(parsed.error());
      min_props = *parsed;
    }
    if (auto v = node.find("maxProperties"); v.has_value()) {
      auto parsed = ParseNonNegativeCount(*v, "maxProperties", path, limits_.max_length_bound);
      if (!parsed) return std::unexpected(parsed.error());
      max_props = *parsed;
    }
    if (min_props && max_props && *min_props > *max_props) {
      return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                       path + ": minProperties exceeds maxProperties"));
    }

    // Validate array keywords.
    if (auto items = node.find("items"); items.has_value()) {
      if (auto res = ValidateNode(*items, path + "/items", depth + 1); !res) {
        return res;
      }
    }
    if (auto prefix = node.find("prefixItems"); prefix.has_value()) {
      if (!prefix->is_array() || prefix->size() == 0) {
        return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                         path + ": 'prefixItems' must be a non-empty array"));
      }
      for (std::size_t i = 0; i < prefix->size(); ++i) {
        if (auto res =
                ValidateNode(prefix->at(i), path + "/prefixItems/" + std::to_string(i), depth + 1);
            !res) {
          return res;
        }
      }
    }
    std::optional<std::uint64_t> min_items;
    std::optional<std::uint64_t> max_items;
    if (auto v = node.find("minItems"); v.has_value()) {
      auto parsed = ParseNonNegativeCount(*v, "minItems", path, limits_.max_length_bound);
      if (!parsed) return std::unexpected(parsed.error());
      min_items = *parsed;
    }
    if (auto v = node.find("maxItems"); v.has_value()) {
      auto parsed = ParseNonNegativeCount(*v, "maxItems", path, limits_.max_length_bound);
      if (!parsed) return std::unexpected(parsed.error());
      max_items = *parsed;
    }
    if (min_items && max_items && *min_items > *max_items) {
      return std::unexpected(
          MakeError(ErrorCode::kInvalidSchema, path + ": minItems exceeds maxItems"));
    }

    // Validate string keywords.
    std::optional<std::uint64_t> min_len;
    std::optional<std::uint64_t> max_len;
    if (auto v = node.find("minLength"); v.has_value()) {
      auto parsed = ParseNonNegativeCount(*v, "minLength", path, limits_.max_length_bound);
      if (!parsed) return std::unexpected(parsed.error());
      min_len = *parsed;
    }
    if (auto v = node.find("maxLength"); v.has_value()) {
      auto parsed = ParseNonNegativeCount(*v, "maxLength", path, limits_.max_length_bound);
      if (!parsed) return std::unexpected(parsed.error());
      max_len = *parsed;
    }
    if (min_len && max_len && *min_len > *max_len) {
      return std::unexpected(
          MakeError(ErrorCode::kInvalidSchema, path + ": minLength exceeds maxLength"));
    }
    if (auto pat = node.find("pattern"); pat.has_value()) {
      if (!pat->is_string()) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidSchema, path + ": 'pattern' must be a string"));
      }
      const std::string_view p = pat->string();
      if (p.size() > limits_.max_pattern_bytes) {
        return std::unexpected(
            MakeError(ErrorCode::kSchemaTooLarge, path + ": 'pattern' exceeds maximum length"));
      }
      if (p.find('\0') != std::string_view::npos) {
        return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                         path + ": 'pattern' must not contain NUL bytes"));
      }
      // XGrammar's JSONSchemaConverter only takes the validated FSM fast path
      // when every byte of `pattern` is printable ASCII (0x20..0x7e); otherwise
      // it falls back to RegexToEBNF which calls LOG(FATAL) on unsupported syntax.
      const bool all_printable_ascii = std::ranges::all_of(p, [](char ch) {
        const auto byte = static_cast<unsigned char>(ch);
        return byte >= 0x20U && byte <= 0x7eU;
      });
      if (!all_printable_ascii) {
        return std::unexpected(MakeError(
            ErrorCode::kUnsupportedSchema,
            path + ": 'pattern' must use printable ASCII regex syntax (use escape sequences for "
                   "control or non-ASCII characters)"));
      }
      auto normalized = NormalizePatternForWholeStringMatch(p, path);
      if (!normalized) {
        return std::unexpected(std::move(normalized.error()));
      }
      if (auto err = xgrammar::Grammar::ValidateRegexPattern(std::string(p)); err.has_value()) {
        return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                         path + ": invalid 'pattern' regex: " + *err));
      }
      if (auto err = xgrammar::Grammar::ValidateRegexPattern(*normalized); err.has_value()) {
        return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                         path + ": invalid 'pattern' regex: " + *err));
      }
    }
    if (auto fmt = node.find("format"); fmt.has_value()) {
      if (!fmt->is_string()) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidSchema, path + ": 'format' must be a string"));
      }
      if (!IsSupportedFormat(fmt->string())) {
        return std::unexpected(MakeError(
            ErrorCode::kUnsupportedSchema,
            path + ": unsupported string format '" + std::string(fmt->string()) + "'"));
      }
    }

    // Validate numeric bounds.
    if (is_integer_type) {
      std::optional<std::int64_t> lo;
      std::optional<std::int64_t> hi;
      if (auto v = node.find("minimum"); v.has_value()) {
        auto parsed = ParseSafeIntegerBound(*v, "minimum", path);
        if (!parsed) return std::unexpected(parsed.error());
        lo = *parsed;
      }
      if (auto v = node.find("exclusiveMinimum"); v.has_value()) {
        auto parsed = ParseSafeIntegerBound(*v, "exclusiveMinimum", path);
        if (!parsed) return std::unexpected(parsed.error());
        if (*parsed == std::numeric_limits<std::int64_t>::max()) {
          return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                           path + ": exclusiveMinimum leaves no valid integer"));
        }
        const std::int64_t eff = *parsed + 1;
        lo = lo ? std::max(*lo, eff) : eff;
      }
      if (auto v = node.find("maximum"); v.has_value()) {
        auto parsed = ParseSafeIntegerBound(*v, "maximum", path);
        if (!parsed) return std::unexpected(parsed.error());
        hi = *parsed;
      }
      if (auto v = node.find("exclusiveMaximum"); v.has_value()) {
        auto parsed = ParseSafeIntegerBound(*v, "exclusiveMaximum", path);
        if (!parsed) return std::unexpected(parsed.error());
        if (*parsed == std::numeric_limits<std::int64_t>::min()) {
          return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                           path + ": exclusiveMaximum leaves no valid integer"));
        }
        const std::int64_t eff = *parsed - 1;
        hi = hi ? std::min(*hi, eff) : eff;
      }
      if (lo && hi && *lo > *hi) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidSchema, path + ": integer minimum exceeds maximum"));
      }
      if (auto v = node.find("multipleOf"); v.has_value()) {
        if (has_number_type) {
          return std::unexpected(MakeError(
              ErrorCode::kUnsupportedSchema,
              path + ": 'multipleOf' is not supported when 'type' includes 'number'"));
        }
        auto parsed = ParseSafeIntegerBound(*v, "multipleOf", path);
        if (!parsed) return std::unexpected(parsed.error());
        if (*parsed <= 0) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidSchema, path + ": 'multipleOf' must be positive"));
        }
        // XGrammar silently ignores integer multipleOf > 1024, or multipleOf
        // combined with a one-sided bound or a range width > 10000.
        constexpr std::int64_t kMaxIntegerMultipleOf = 1024;
        constexpr std::int64_t kMaxIntegerMultipleOfRangeWidth = 10000;
        if (*parsed > kMaxIntegerMultipleOf) {
          return std::unexpected(MakeError(
              ErrorCode::kUnsupportedSchema,
              path + ": integer 'multipleOf' above 1024 is not supported"));
        }
        if (lo.has_value() || hi.has_value()) {
          if (!lo.has_value() || !hi.has_value() ||
              static_cast<__int128>(*hi) - static_cast<__int128>(*lo) >
                  kMaxIntegerMultipleOfRangeWidth) {
            return std::unexpected(MakeError(
                ErrorCode::kUnsupportedSchema,
                path + ": 'multipleOf' combined with unbounded or wide integer range is not "
                       "supported"));
          }
          const __int128 m = *parsed;
          const __int128 lo128 = *lo;
          const __int128 hi128 = *hi;
          const __int128 rem = ((lo128 % m) + m) % m;
          const __int128 first = (rem == 0) ? lo128 : (lo128 + (m - rem));
          if (first > hi128) {
            return std::unexpected(MakeError(
                ErrorCode::kInvalidSchema,
                path + ": integer range contains no value satisfying 'multipleOf'"));
          }
        }
      }
    } else {
      std::optional<double> min_v;
      std::optional<double> max_v;
      std::optional<double> ex_min_v;
      std::optional<double> ex_max_v;
      if (auto v = node.find("minimum"); v.has_value()) {
        auto parsed = ParseFiniteNumber(*v, "minimum", path);
        if (!parsed) return std::unexpected(parsed.error());
        min_v = *parsed;
      }
      if (auto v = node.find("maximum"); v.has_value()) {
        auto parsed = ParseFiniteNumber(*v, "maximum", path);
        if (!parsed) return std::unexpected(parsed.error());
        max_v = *parsed;
      }
      if (auto v = node.find("exclusiveMinimum"); v.has_value()) {
        auto parsed = ParseFiniteNumber(*v, "exclusiveMinimum", path);
        if (!parsed) return std::unexpected(parsed.error());
        ex_min_v = *parsed;
      }
      if (auto v = node.find("exclusiveMaximum"); v.has_value()) {
        auto parsed = ParseFiniteNumber(*v, "exclusiveMaximum", path);
        if (!parsed) return std::unexpected(parsed.error());
        ex_max_v = *parsed;
      }
      if (min_v && max_v && *min_v > *max_v) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidSchema, path + ": minimum exceeds maximum"));
      }
      if (ex_min_v && max_v && *ex_min_v >= *max_v) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidSchema, path + ": exclusiveMinimum >= maximum"));
      }
      if (min_v && ex_max_v && *min_v >= *ex_max_v) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidSchema, path + ": minimum >= exclusiveMaximum"));
      }
      if (ex_min_v && ex_max_v && *ex_min_v >= *ex_max_v) {
        return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                         path + ": exclusiveMinimum >= exclusiveMaximum"));
      }
      if (auto v = node.find("multipleOf"); v.has_value()) {
        auto parsed = ParseFiniteNumber(*v, "multipleOf", path);
        if (!parsed) return std::unexpected(parsed.error());
        if (*parsed <= 0.0) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidSchema, path + ": 'multipleOf' must be positive"));
        }
        return std::unexpected(MakeError(
            ErrorCode::kUnsupportedSchema,
            path + ": 'multipleOf' is not supported for non-integer numeric schemas"));
      }
    }

    // Validate enum.
    if (auto en = node.find("enum"); en.has_value()) {
      if (!en->is_array() || en->size() == 0) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidSchema, path + ": 'enum' must be a non-empty array"));
      }
    }

    // Validate combinators.
    for (std::string_view comb : {"anyOf", "oneOf", "allOf"}) {
      if (auto arr = node.find(comb); arr.has_value()) {
        if (!arr->is_array() || arr->size() == 0) {
          return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                           path + ": '" + std::string(comb) +
                                               "' must be a non-empty array"));
        }
        if (comb == "allOf" && arr->size() > 1) {
          return std::unexpected(MakeError(
              ErrorCode::kUnsupportedSchema,
              path + ": 'allOf' with multiple branches is not supported"));
        }
        for (std::size_t i = 0; i < arr->size(); ++i) {
          const std::string child_path =
              path + "/" + std::string(comb) + "/" + std::to_string(i);
          if (auto res = ValidateNode(arr->at(i), child_path, depth + 1); !res) {
            return res;
          }
        }
        if (comb == "oneOf" && arr->size() > 1 &&
            !AreOneOfBranchesPairwiseDisjoint(root_, *arr, limits_)) {
          return std::unexpected(MakeError(
              ErrorCode::kUnsupportedSchema,
              path +
                  ": 'oneOf' with overlapping or non-provably-disjoint branches is not supported"));
        }
      }
    }

    // Validate $defs / definitions.
    for (std::string_view defs_key : {"$defs", "definitions"}) {
      if (auto defs = node.find(defs_key); defs.has_value()) {
        if (!defs->is_object()) {
          return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                           path + ": '" + std::string(defs_key) +
                                               "' must be an object"));
        }
        for (std::size_t i = 0; i < defs->size(); ++i) {
          const std::string child_path =
              path + "/" + std::string(defs_key) + "/" + std::string(defs->key(i));
          if (auto res = ValidateNode(defs->member(i), child_path, depth + 1); !res) {
            return res;
          }
        }
      }
    }

    // XGrammar's SchemaParser::Parse dispatches on a single primary keyword
    // ($ref -> const -> enum -> anyOf -> oneOf -> allOf -> type) and silently
    // ignores any sibling value-constraining keywords. Reject any combination
    // where sibling constraints would be dropped.
    const auto find_disallowed_sibling =
        [&](std::string_view primary, bool allow_type) -> std::optional<std::string_view> {
      for (std::size_t i = 0; i < node.size(); ++i) {
        const std::string_view key = node.key(i);
        if (key == primary || !IsValueConstrainingKeyword(key)) {
          continue;
        }
        if (allow_type && key == "type") {
          continue;
        }
        return key;
      }
      return std::nullopt;
    };

    if (node.find("$ref").has_value()) {
      if (auto sibling = find_disallowed_sibling("$ref", /*allow_type=*/false); sibling) {
        return std::unexpected(MakeError(
            ErrorCode::kUnsupportedSchema,
            path + ": '$ref' combined with sibling constraint '" + std::string(*sibling) +
                "' is not supported"));
      }
    }

    if (auto const_val = node.find("const"); const_val.has_value()) {
      if (auto sibling = find_disallowed_sibling("const", /*allow_type=*/true); sibling) {
        return std::unexpected(MakeError(
            ErrorCode::kUnsupportedSchema,
            path + ": 'const' combined with sibling constraint '" + std::string(*sibling) +
                "' is not supported"));
      }
      if (auto type_val = node.find("type");
          type_val.has_value() && !ValueMatchesTypeKeyword(*const_val, *type_val)) {
        return std::unexpected(MakeError(
            ErrorCode::kUnsupportedSchema,
            path + ": 'const' value does not satisfy sibling 'type' constraint"));
      }
    }

    if (auto enum_val = node.find("enum"); enum_val.has_value()) {
      if (auto sibling = find_disallowed_sibling("enum", /*allow_type=*/true); sibling) {
        return std::unexpected(MakeError(
            ErrorCode::kUnsupportedSchema,
            path + ": 'enum' combined with sibling constraint '" + std::string(*sibling) +
                "' is not supported"));
      }
      if (auto type_val = node.find("type"); type_val.has_value()) {
        for (std::size_t i = 0; i < enum_val->size(); ++i) {
          if (!ValueMatchesTypeKeyword(enum_val->at(i), *type_val)) {
            return std::unexpected(MakeError(
                ErrorCode::kUnsupportedSchema,
                path + ": 'enum' contains a value that does not satisfy sibling 'type' constraint"));
          }
        }
      }
    }

    for (std::string_view comb : {"anyOf", "oneOf", "allOf"}) {
      if (node.find(comb).has_value()) {
        if (auto sibling = find_disallowed_sibling(comb, /*allow_type=*/false); sibling) {
          return std::unexpected(MakeError(
              ErrorCode::kUnsupportedSchema,
              path + ": '" + std::string(comb) + "' combined with sibling constraint '" +
                  std::string(*sibling) + "' is not supported"));
        }
      }
    }

    // XGrammar's GenerateString dispatches format before pattern, and both
    // before length bounds, silently dropping sibling constraints.
    if (node.find("format").has_value() && node.find("pattern").has_value()) {
      return std::unexpected(MakeError(
          ErrorCode::kUnsupportedSchema,
          path + ": 'format' combined with sibling 'pattern' is not supported"));
    }
    if ((node.find("pattern").has_value() || node.find("format").has_value()) &&
        (min_len.has_value() || max_len.has_value())) {
      return std::unexpected(MakeError(
          ErrorCode::kUnsupportedSchema,
          path + ": 'pattern' or 'format' combined with 'minLength'/'maxLength' is not supported"));
    }

    // When none of the primary dispatch keywords ($ref, const, enum, anyOf,
    // oneOf, allOf, type) are present, XGrammar only infers object (from
    // properties/additionalProperties) or array (from items/prefixItems), and
    // otherwise falls back to AnySpec and silently drops every other
    // value-constraining keyword.
    const bool has_primary_dispatch =
        node.find("$ref").has_value() || node.find("const").has_value() ||
        node.find("enum").has_value() || node.find("anyOf").has_value() ||
        node.find("oneOf").has_value() || node.find("allOf").has_value() ||
        node.find("type").has_value();
    if (!has_primary_dispatch) {
      constexpr std::array<std::string_view, 5> kObjectKeywords = {
          "properties", "required", "additionalProperties", "minProperties", "maxProperties",
      };
      constexpr std::array<std::string_view, 4> kArrayKeywords = {
          "items", "prefixItems", "minItems", "maxItems",
      };
      const bool infers_object =
          node.find("properties").has_value() || node.find("additionalProperties").has_value();
      const bool infers_array =
          !infers_object && (node.find("items").has_value() || node.find("prefixItems").has_value());
      for (std::size_t i = 0; i < node.size(); ++i) {
        const std::string_view key = node.key(i);
        if (!IsValueConstrainingKeyword(key)) {
          continue;
        }
        if (infers_object && IsInList(key, kObjectKeywords)) {
          continue;
        }
        if (infers_array && IsInList(key, kArrayKeywords)) {
          continue;
        }
        return std::unexpected(MakeError(
            ErrorCode::kUnsupportedSchema,
            path + ": '" + std::string(key) +
                "' without a matching 'type' is not supported"));
      }
    }

    return {};
  }

  Value root_;
  SchemaLimits limits_;
  std::unordered_set<std::string> validated_refs_;
};

void AppendCanonicalJson(Value value, std::string& out) {
  switch (value.kind()) {
    case Kind::kNull:
      out.append("null");
      return;
    case Kind::kFalse:
      out.append("false");
      return;
    case Kind::kTrue:
      out.append("true");
      return;
    case Kind::kNumber:
      out.append(value.number());
      return;
    case Kind::kString:
      AppendQuoted(value.string(), out);
      return;
    case Kind::kArray:
      out.push_back('[');
      for (std::size_t i = 0; i < value.size(); ++i) {
        if (i > 0) out.push_back(',');
        AppendCanonicalJson(value.at(i), out);
      }
      out.push_back(']');
      return;
    case Kind::kObject: {
      std::vector<std::size_t> order(value.size());
      for (std::size_t i = 0; i < value.size(); ++i) {
        order[i] = i;
      }
      std::ranges::sort(order, [&](std::size_t a, std::size_t b) {
        return value.key(a) < value.key(b);
      });
      out.push_back('{');
      for (std::size_t idx = 0; idx < order.size(); ++idx) {
        if (idx > 0) out.push_back(',');
        const std::size_t member_i = order[idx];
        AppendQuoted(value.key(member_i), out);
        out.push_back(':');
        AppendCanonicalJson(value.member(member_i), out);
      }
      out.push_back('}');
      return;
    }
  }
}

std::size_t CountUtf8CodePoints(std::string_view text) {
  std::size_t count = 0;
  for (char ch : text) {
    if ((static_cast<unsigned char>(ch) & 0xC0U) != 0x80U) {
      ++count;
    }
  }
  return count;
}

std::optional<int> CompareInt64ToDouble(std::int64_t i, double d) {
  if (!std::isfinite(d)) {
    return std::nullopt;
  }
  constexpr double kMinInt64 = -9223372036854775808.0;  // -2^63 (exact)
  constexpr double kMaxInt64Plus1 = 9223372036854775808.0;  // +2^63 (exact)
  if (d < kMinInt64) return 1;
  if (d >= kMaxInt64Plus1) return -1;
  const double f = std::floor(d);
  const auto fi = static_cast<std::int64_t>(f);
  if (d == f) {
    if (i < fi) return -1;
    if (i > fi) return 1;
    return 0;
  }
  return i <= fi ? -1 : 1;
}

std::optional<int> CompareUint64ToDouble(std::uint64_t u, double d) {
  if (!std::isfinite(d)) {
    return std::nullopt;
  }
  constexpr double kMaxUint64Plus1 = 18446744073709551616.0;  // 2^64 (exact)
  if (d < 0.0) return 1;
  if (d >= kMaxUint64Plus1) return -1;
  const double f = std::floor(d);
  const auto fu = static_cast<std::uint64_t>(f);
  if (d == f) {
    if (u < fu) return -1;
    if (u > fu) return 1;
    return 0;
  }
  return u <= fu ? -1 : 1;
}

std::optional<int> CompareJsonNumbers(Value a, Value b) {
  const auto ai = a.int64();
  const auto bi = b.int64();
  const auto au = a.uint64();
  const auto bu = b.uint64();
  if (ai && bi) {
    if (*ai < *bi) return -1;
    if (*ai > *bi) return 1;
    return 0;
  }
  if (au && bu) {
    if (*au < *bu) return -1;
    if (*au > *bu) return 1;
    return 0;
  }
  if (ai && bu) {
    if (*ai < 0) return -1;
    const auto a_u = static_cast<std::uint64_t>(*ai);
    if (a_u < *bu) return -1;
    if (a_u > *bu) return 1;
    return 0;
  }
  if (au && bi) {
    if (*bi < 0) return 1;
    const auto b_u = static_cast<std::uint64_t>(*bi);
    if (*au < b_u) return -1;
    if (*au > b_u) return 1;
    return 0;
  }
  if (ai) {
    auto bd = b.float64();
    return bd ? CompareInt64ToDouble(*ai, *bd) : std::nullopt;
  }
  if (bi) {
    auto ad = a.float64();
    auto cmp = ad ? CompareInt64ToDouble(*bi, *ad) : std::nullopt;
    return cmp ? std::optional<int>(-*cmp) : std::nullopt;
  }
  if (au) {
    auto bd = b.float64();
    return bd ? CompareUint64ToDouble(*au, *bd) : std::nullopt;
  }
  if (bu) {
    auto ad = a.float64();
    auto cmp = ad ? CompareUint64ToDouble(*bu, *ad) : std::nullopt;
    return cmp ? std::optional<int>(-*cmp) : std::nullopt;
  }
  auto ad = a.float64();
  auto bd = b.float64();
  if (!ad || !bd || !std::isfinite(*ad) || !std::isfinite(*bd)) {
    return std::nullopt;
  }
  if (*ad < *bd) return -1;
  if (*ad > *bd) return 1;
  return 0;
}

bool JsonNumbersEqual(Value a, Value b) {
  auto cmp = CompareJsonNumbers(a, b);
  return cmp.has_value() && *cmp == 0;
}

std::optional<std::uint64_t> ExtractExactIntegerMagnitude(Value v) {
  if (auto u = v.uint64(); u.has_value()) {
    return *u;
  }
  if (auto i = v.int64(); i.has_value()) {
    if (*i >= 0) {
      return static_cast<std::uint64_t>(*i);
    }
    return static_cast<std::uint64_t>(-(*i + 1)) + 1ULL;
  }
  if (auto d = v.float64(); d.has_value() && std::isfinite(*d) && std::trunc(*d) == *d) {
    constexpr double kMaxUint64Plus1 = 18446744073709551616.0;  // 2^64 (exact)
    const double abs_d = std::abs(*d);
    if (abs_d < kMaxUint64Plus1) {
      return static_cast<std::uint64_t>(abs_d);
    }
  }
  return std::nullopt;
}

std::optional<std::uint64_t> ExtractExactPositiveInteger(Value v) {
  if (auto u = v.uint64(); u.has_value()) {
    return *u > 0U ? u : std::nullopt;
  }
  if (auto i = v.int64(); i.has_value()) {
    return *i > 0 ? std::optional<std::uint64_t>(static_cast<std::uint64_t>(*i)) : std::nullopt;
  }
  if (auto d = v.float64(); d.has_value() && std::isfinite(*d) && *d > 0.0 &&
      std::trunc(*d) == *d) {
    constexpr double kMaxUint64Plus1 = 18446744073709551616.0;  // 2^64 (exact)
    if (*d < kMaxUint64Plus1) {
      return static_cast<std::uint64_t>(*d);
    }
  }
  return std::nullopt;
}

bool IsMultipleOf(Value val, Value divisor) {
  if (auto mag = ExtractExactIntegerMagnitude(val), div = ExtractExactPositiveInteger(divisor);
      mag && div) {
    return (*mag % *div) == 0U;
  }
  auto vd = val.float64();
  auto dd = divisor.float64();
  if (!vd || !dd || !std::isfinite(*vd) || !std::isfinite(*dd) || *dd <= 0.0) {
    return false;
  }
  const double q = *vd / *dd;
  if (!std::isfinite(q)) return false;
  return std::abs(q - std::round(q)) <= 1e-9 * std::max(1.0, std::abs(q));
}

bool JsonValuesEqual(Value a, Value b, std::size_t depth, std::size_t max_depth) {
  if (depth > max_depth) return false;
  if (a.is_null() && b.is_null()) return true;
  if (a.is_bool() && b.is_bool()) return a.boolean() == b.boolean();
  if (a.is_number() && b.is_number()) return JsonNumbersEqual(a, b);
  if (a.is_string() && b.is_string()) return a.string() == b.string();
  if (a.is_array() && b.is_array()) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
      if (!JsonValuesEqual(a.at(i), b.at(i), depth + 1, max_depth)) return false;
    }
    return true;
  }
  if (a.is_object() && b.is_object()) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
      auto bv = b.find(a.key(i));
      if (!bv || !JsonValuesEqual(a.member(i), *bv, depth + 1, max_depth)) {
        return false;
      }
    }
    return true;
  }
  return false;
}

const xgrammar::TokenizerInfo& StringMatchTokenizerInfo() {
  static const xgrammar::TokenizerInfo info(
      std::vector<std::string>{"<eos>"}, xgrammar::VocabType::RAW, 1,
      std::optional<std::vector<std::int32_t>>{std::vector<std::int32_t>{0}}, false);
  return info;
}

std::expected<bool, Error> MatchesXGrammarStringConstraint(std::string_view value_str,
                                                           std::string_view keyword,
                                                           std::string_view constraint_val,
                                                           std::string_view path,
                                                           const SchemaLimits& limits) {
  std::string effective_constraint(constraint_val);
  if (keyword == "pattern") {
    if (constraint_val.size() > limits.max_pattern_bytes) {
      return std::unexpected(MakeError(
          ErrorCode::kSchemaTooLarge, std::string(path) + ": 'pattern' exceeds maximum length"));
    }
    const bool all_printable_ascii = std::ranges::all_of(constraint_val, [](char ch) {
      const auto byte = static_cast<unsigned char>(ch);
      return byte >= 0x20U && byte <= 0x7eU;
    });
    if (!all_printable_ascii) {
      return std::unexpected(
          MakeError(ErrorCode::kUnsupportedSchema,
                    std::string(path) + ": 'pattern' must use printable ASCII regex syntax"));
    }
    auto normalized = NormalizePatternForWholeStringMatch(constraint_val, path);
    if (!normalized) {
      return std::unexpected(std::move(normalized.error()));
    }
    if (auto err = xgrammar::Grammar::ValidateRegexPattern(std::string(constraint_val));
        err.has_value()) {
      return std::unexpected(
          MakeError(ErrorCode::kInvalidSchema, std::string(path) + ": invalid 'pattern': " + *err));
    }
    if (auto err = xgrammar::Grammar::ValidateRegexPattern(*normalized); err.has_value()) {
      return std::unexpected(
          MakeError(ErrorCode::kInvalidSchema, std::string(path) + ": invalid 'pattern': " + *err));
    }
    effective_constraint = std::move(*normalized);
  } else if (keyword == "format") {
    if (!IsSupportedFormat(constraint_val)) {
      return std::unexpected(MakeError(ErrorCode::kUnsupportedSchema,
                                       std::string(path) + ": unsupported string format '" +
                                           std::string(constraint_val) + "'"));
    }
  }

  std::string mini_schema = R"({"type":"string",")";
  mini_schema.append(keyword);
  mini_schema.append(R"(":)");
  AppendQuoted(effective_constraint, mini_schema);
  mini_schema.push_back('}');

  auto maybe_grammar = xgrammar::Grammar::TryFromJSONSchema(
      mini_schema, /*any_whitespace=*/false, /*indent=*/std::nullopt, /*separators=*/std::nullopt,
      /*strict_mode=*/true);
  if (std::holds_alternative<std::string>(maybe_grammar)) {
    return std::unexpected(
        MakeError(ErrorCode::kInvalidSchema,
                  std::string(path) + ": " + std::get<std::string>(std::move(maybe_grammar))));
  }
  xgrammar::GrammarCompiler xg_compiler(StringMatchTokenizerInfo(), /*max_threads=*/1,
                                        /*cache_enabled=*/false);
  auto compiled =
      xg_compiler.CompileGrammar(std::get<xgrammar::Grammar>(std::move(maybe_grammar)));
  xgrammar::GrammarMatcher matcher(compiled, /*override_stop_tokens=*/std::nullopt,
                                   /*terminate_without_stop_token=*/true);

  std::string quoted_value;
  AppendQuoted(value_str, quoted_value);
  return matcher.AcceptString(quoted_value) && matcher.IsCompleted();
}

bool SchemaConstrainsObject(Value schema) {
  if (schema.find("const").has_value() || schema.find("enum").has_value()) {
    return false;
  }
  if (schema.find("properties").has_value() || schema.find("required").has_value() ||
      schema.find("minProperties").has_value() || schema.find("maxProperties").has_value()) {
    return true;
  }
  if (auto t = schema.find("type"); t.has_value()) {
    if (t->is_string()) return t->string() == "object";
    if (t->is_array()) {
      for (std::size_t i = 0; i < t->size(); ++i) {
        if (t->at(i).is_string() && t->at(i).string() == "object") return true;
      }
    }
  }
  return false;
}

class JsonValueValidator {
 public:
  JsonValueValidator(Value root_schema, bool strict_mode, const SchemaLimits& limits)
      : root_schema_(root_schema), strict_mode_(strict_mode), limits_(limits) {}

  std::expected<void, Error> Validate(Value value, Value schema, const std::string& path,
                                      std::size_t depth, std::size_t ref_depth) const {
    if (depth > limits_.max_depth) {
      return std::unexpected(
          MakeError(ErrorCode::kSchemaTooDeep, path + ": validation nesting depth exceeds limit"));
    }
    if (!schema.is_object()) {
      return std::unexpected(
          MakeError(ErrorCode::kUnsupportedSchema, path + ": schema node must be a JSON object"));
    }

    // $ref
    if (auto ref = schema.find("$ref"); ref.has_value()) {
      if (!ref->is_string()) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidSchema, path + ": '$ref' must be a string"));
      }
      if (ref_depth >= limits_.max_ref_depth) {
        return std::unexpected(
            MakeError(ErrorCode::kSchemaTooDeep, path + ": $ref depth exceeds maximum"));
      }
      auto target = ResolveJsonPointer(root_schema_, ref->string());
      if (!target) {
        return std::unexpected(target.error());
      }
      if (auto res = Validate(value, *target, path, depth, ref_depth + 1); !res) {
        return res;
      }
    }

    // const
    if (auto const_val = schema.find("const"); const_val.has_value()) {
      if (!JsonValuesEqual(value, *const_val, /*depth=*/0, limits_.max_depth)) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidArgument, path + ": value does not match 'const'"));
      }
    }

    // enum
    if (auto enum_val = schema.find("enum"); enum_val.has_value()) {
      if (!enum_val->is_array() || enum_val->size() == 0) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidSchema, path + ": 'enum' must be a non-empty array"));
      }
      bool matched = false;
      for (std::size_t i = 0; i < enum_val->size(); ++i) {
        if (JsonValuesEqual(value, enum_val->at(i), /*depth=*/0, limits_.max_depth)) {
          matched = true;
          break;
        }
      }
      if (!matched) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidArgument, path + ": value is not in 'enum'"));
      }
    }

    // type
    if (auto type_val = schema.find("type"); type_val.has_value()) {
      if (!ValueMatchesTypeKeyword(value, *type_val)) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidArgument, path + ": value violates 'type' constraint"));
      }
    }

    // Object keywords
    if (value.is_object()) {
      if (auto v = schema.find("minProperties"); v.has_value()) {
        auto bound = ParseNonNegativeCount(*v, "minProperties", path, limits_.max_length_bound);
        if (!bound) return std::unexpected(bound.error());
        if (value.size() < *bound) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidArgument, path + ": object has fewer than minProperties"));
        }
      }
      if (auto v = schema.find("maxProperties"); v.has_value()) {
        auto bound = ParseNonNegativeCount(*v, "maxProperties", path, limits_.max_length_bound);
        if (!bound) return std::unexpected(bound.error());
        if (value.size() > *bound) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidArgument, path + ": object exceeds maxProperties"));
        }
      }
      std::unordered_set<std::string_view> required_keys;
      if (auto req = schema.find("required"); req.has_value()) {
        if (!req->is_array()) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidSchema, path + ": 'required' must be an array"));
        }
        for (std::size_t i = 0; i < req->size(); ++i) {
          Value req_item = req->at(i);
          if (!req_item.is_string()) {
            return std::unexpected(MakeError(ErrorCode::kInvalidSchema,
                                             path + ": 'required' elements must be strings"));
          }
          required_keys.insert(req_item.string());
          if (!value.find(req_item.string()).has_value()) {
            return std::unexpected(
                MakeError(ErrorCode::kInvalidArgument,
                          path + ": missing required property '" + std::string(req_item.string()) +
                              "'"));
          }
        }
      }

      const auto props = schema.find("properties");
      const auto addl = schema.find("additionalProperties");
      const bool disallow_extra_by_strict =
          strict_mode_ && !addl.has_value() && SchemaConstrainsObject(schema);

      for (std::size_t i = 0; i < value.size(); ++i) {
        const std::string_view key = value.key(i);
        const Value member_val = value.member(i);
        const std::string member_path = path + "/" + std::string(key);

        if (props.has_value() && props->is_object()) {
          if (auto prop_schema = props->find(key); prop_schema.has_value()) {
            if (auto res =
                    Validate(member_val, *prop_schema, member_path, depth + 1, /*ref_depth=*/0);
                !res) {
              return res;
            }
            continue;
          }
        }

        if (addl.has_value()) {
          if (addl->is_bool()) {
            if (!addl->boolean()) {
              return std::unexpected(MakeError(ErrorCode::kInvalidArgument,
                                               path + ": unexpected additional property '" +
                                                   std::string(key) + "'"));
            }
          } else {
            if (auto res = Validate(member_val, *addl, member_path, depth + 1, /*ref_depth=*/0);
                !res) {
              return res;
            }
          }
        } else if (disallow_extra_by_strict && !required_keys.contains(key)) {
          return std::unexpected(MakeError(ErrorCode::kInvalidArgument,
                                           path + ": unexpected additional property '" +
                                               std::string(key) + "'"));
        }
      }
    }

    // Array keywords
    if (value.is_array()) {
      if (auto v = schema.find("minItems"); v.has_value()) {
        auto bound = ParseNonNegativeCount(*v, "minItems", path, limits_.max_length_bound);
        if (!bound) return std::unexpected(bound.error());
        if (value.size() < *bound) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidArgument, path + ": array has fewer than minItems"));
        }
      }
      if (auto v = schema.find("maxItems"); v.has_value()) {
        auto bound = ParseNonNegativeCount(*v, "maxItems", path, limits_.max_length_bound);
        if (!bound) return std::unexpected(bound.error());
        if (value.size() > *bound) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidArgument, path + ": array exceeds maxItems"));
        }
      }
      std::size_t prefix_count = 0;
      if (auto prefix = schema.find("prefixItems"); prefix.has_value()) {
        if (!prefix->is_array()) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidSchema, path + ": 'prefixItems' must be an array"));
        }
        prefix_count = prefix->size();
        const std::size_t limit = std::min(value.size(), prefix_count);
        for (std::size_t i = 0; i < limit; ++i) {
          if (auto res = Validate(value.at(i), prefix->at(i), path + "/" + std::to_string(i),
                                  depth + 1, /*ref_depth=*/0);
              !res) {
            return res;
          }
        }
      }
      if (auto items = schema.find("items"); items.has_value()) {
        for (std::size_t i = prefix_count; i < value.size(); ++i) {
          if (auto res = Validate(value.at(i), *items, path + "/" + std::to_string(i), depth + 1,
                                  /*ref_depth=*/0);
              !res) {
            return res;
          }
        }
      } else if (strict_mode_ && prefix_count > 0 && value.size() > prefix_count) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidArgument, path + ": array has unexpected extra items"));
      }
    }

    // String keywords
    if (value.is_string()) {
      const std::string_view text = value.string();
      if (auto v = schema.find("minLength"); v.has_value()) {
        auto bound = ParseNonNegativeCount(*v, "minLength", path, limits_.max_length_bound);
        if (!bound) return std::unexpected(bound.error());
        if (CountUtf8CodePoints(text) < *bound) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidArgument, path + ": string shorter than minLength"));
        }
      }
      if (auto v = schema.find("maxLength"); v.has_value()) {
        auto bound = ParseNonNegativeCount(*v, "maxLength", path, limits_.max_length_bound);
        if (!bound) return std::unexpected(bound.error());
        if (CountUtf8CodePoints(text) > *bound) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidArgument, path + ": string longer than maxLength"));
        }
      }
      if (auto pat = schema.find("pattern"); pat.has_value()) {
        if (!pat->is_string()) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidSchema, path + ": 'pattern' must be a string"));
        }
        auto matched = MatchesXGrammarStringConstraint(text, "pattern", pat->string(), path, limits_);
        if (!matched) return std::unexpected(matched.error());
        if (!*matched) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidArgument, path + ": string does not match 'pattern'"));
        }
      }
      if (auto fmt = schema.find("format"); fmt.has_value()) {
        if (!fmt->is_string()) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidSchema, path + ": 'format' must be a string"));
        }
        auto matched = MatchesXGrammarStringConstraint(text, "format", fmt->string(), path, limits_);
        if (!matched) return std::unexpected(matched.error());
        if (!*matched) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidArgument, path + ": string does not match 'format'"));
        }
      }
    }

    // Numeric keywords
    if (value.is_number()) {
      if (auto v = schema.find("minimum"); v.has_value()) {
        auto cmp = CompareJsonNumbers(value, *v);
        if (!cmp || *cmp < 0) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidArgument, path + ": number is below 'minimum'"));
        }
      }
      if (auto v = schema.find("exclusiveMinimum"); v.has_value()) {
        auto cmp = CompareJsonNumbers(value, *v);
        if (!cmp || *cmp <= 0) {
          return std::unexpected(MakeError(ErrorCode::kInvalidArgument,
                                           path + ": number is not above 'exclusiveMinimum'"));
        }
      }
      if (auto v = schema.find("maximum"); v.has_value()) {
        auto cmp = CompareJsonNumbers(value, *v);
        if (!cmp || *cmp > 0) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidArgument, path + ": number exceeds 'maximum'"));
        }
      }
      if (auto v = schema.find("exclusiveMaximum"); v.has_value()) {
        auto cmp = CompareJsonNumbers(value, *v);
        if (!cmp || *cmp >= 0) {
          return std::unexpected(MakeError(ErrorCode::kInvalidArgument,
                                           path + ": number is not below 'exclusiveMaximum'"));
        }
      }
      if (auto v = schema.find("multipleOf"); v.has_value()) {
        if (!IsMultipleOf(value, *v)) {
          return std::unexpected(
              MakeError(ErrorCode::kInvalidArgument, path + ": number violates 'multipleOf'"));
        }
      }
    }

    // Combinators
    if (auto all_of = schema.find("allOf"); all_of.has_value()) {
      if (!all_of->is_array() || all_of->size() == 0) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidSchema, path + ": 'allOf' must be a non-empty array"));
      }
      for (std::size_t i = 0; i < all_of->size(); ++i) {
        if (auto res = Validate(value, all_of->at(i), path, depth + 1, ref_depth); !res) {
          return res;
        }
      }
    }

    if (auto any_of = schema.find("anyOf"); any_of.has_value()) {
      if (!any_of->is_array() || any_of->size() == 0) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidSchema, path + ": 'anyOf' must be a non-empty array"));
      }
      bool matched = false;
      for (std::size_t i = 0; i < any_of->size(); ++i) {
        if (Validate(value, any_of->at(i), path, depth + 1, ref_depth).has_value()) {
          matched = true;
          break;
        }
      }
      if (!matched) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidArgument, path + ": value matches no 'anyOf' branch"));
      }
    }

    if (auto one_of = schema.find("oneOf"); one_of.has_value()) {
      if (!one_of->is_array() || one_of->size() == 0) {
        return std::unexpected(
            MakeError(ErrorCode::kInvalidSchema, path + ": 'oneOf' must be a non-empty array"));
      }
      std::size_t matches = 0;
      for (std::size_t i = 0; i < one_of->size(); ++i) {
        if (Validate(value, one_of->at(i), path, depth + 1, ref_depth).has_value()) {
          ++matches;
        }
      }
      if (matches != 1) {
        return std::unexpected(MakeError(
            ErrorCode::kInvalidArgument,
            path + ": value must match exactly one 'oneOf' branch (matched " +
                std::to_string(matches) + ")"));
      }
    }

    return {};
  }

 private:
  Value root_schema_;
  bool strict_mode_ = false;
  SchemaLimits limits_;
};

void AppendSchemaForXGrammar(Value node, bool is_schema_object, std::string& out) {
  if (!is_schema_object || !node.is_object()) {
    AppendCanonicalJson(node, out);
    return;
  }

  // XGrammar only enforces `required` property names that also appear in
  // `properties`. Materialize any missing `required` names into `properties`
  // using the `additionalProperties` schema (or `{}` when true/omitted).
  const auto props_val = node.find("properties");
  const auto req_val = node.find("required");
  const auto addl_val = node.find("additionalProperties");
  const bool addl_is_false = addl_val.has_value() && addl_val->is_bool() && !addl_val->boolean();
  const bool addl_is_schema = addl_val.has_value() && addl_val->is_object();

  std::vector<std::string_view> missing_required;
  if (req_val.has_value() && req_val->is_array() && !addl_is_false) {
    const bool has_props_obj = props_val.has_value() && props_val->is_object();
    std::unordered_set<std::string_view> seen_missing;
    for (std::size_t i = 0; i < req_val->size(); ++i) {
      const Value item = req_val->at(i);
      if (!item.is_string()) continue;
      const std::string_view req_key = item.string();
      if (has_props_obj && props_val->find(req_key).has_value()) continue;
      if (seen_missing.insert(req_key).second) {
        missing_required.push_back(req_key);
      }
    }
    std::ranges::sort(missing_required);
  }

  auto emit_materialized_prop = [&]() {
    if (addl_is_schema) {
      AppendSchemaForXGrammar(*addl_val, /*is_schema_object=*/true, out);
    } else {
      out.append("{}");
    }
  };

  auto emit_properties_object = [&](std::optional<Value> existing_props) {
    struct PropEntry {
      std::string_view key;
      std::optional<Value> existing;
    };
    std::vector<PropEntry> entries;
    const std::size_t existing_count =
        (existing_props.has_value() && existing_props->is_object()) ? existing_props->size() : 0U;
    entries.reserve(existing_count + missing_required.size());
    for (std::size_t j = 0; j < existing_count; ++j) {
      entries.push_back(
          PropEntry{.key = existing_props->key(j), .existing = existing_props->member(j)});
    }
    for (std::string_view req_key : missing_required) {
      entries.push_back(PropEntry{.key = req_key, .existing = std::nullopt});
    }
    std::ranges::sort(
        entries, [](const PropEntry& a, const PropEntry& b) { return a.key < b.key; });
    out.push_back('{');
    for (std::size_t j = 0; j < entries.size(); ++j) {
      if (j > 0) out.push_back(',');
      AppendQuoted(entries[j].key, out);
      out.push_back(':');
      if (entries[j].existing.has_value()) {
        AppendSchemaForXGrammar(*entries[j].existing, /*is_schema_object=*/true, out);
      } else {
        emit_materialized_prop();
      }
    }
    out.push_back('}');
  };

  const bool synthesize_properties = !missing_required.empty() && !props_val.has_value();
  std::vector<std::size_t> order(node.size());
  for (std::size_t i = 0; i < node.size(); ++i) {
    order[i] = i;
  }
  std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return node.key(a) < node.key(b); });

  out.push_back('{');
  bool emitted_any = false;
  bool emitted_synthesized_props = !synthesize_properties;
  for (std::size_t idx = 0; idx < order.size(); ++idx) {
    const std::size_t member_i = order[idx];
    const std::string_view key = node.key(member_i);
    if (!emitted_synthesized_props && std::string_view("properties") < key) {
      if (emitted_any) out.push_back(',');
      AppendQuoted("properties", out);
      out.push_back(':');
      emit_properties_object(std::nullopt);
      emitted_any = true;
      emitted_synthesized_props = true;
    }
    if (emitted_any) out.push_back(',');
    emitted_any = true;
    const Value val = node.member(member_i);
    AppendQuoted(key, out);
    out.push_back(':');
    if (key == "pattern" && val.is_string()) {
      auto normalized = NormalizePatternForWholeStringMatch(val.string(), "#");
      AppendQuoted(normalized ? std::string_view(*normalized) : val.string(), out);
    } else if (key == "properties") {
      if (val.is_object()) {
        emit_properties_object(val);
      } else {
        AppendCanonicalJson(val, out);
      }
    } else if (key == "$defs" || key == "definitions") {
      if (val.is_object()) {
        std::vector<std::size_t> sub_order(val.size());
        for (std::size_t j = 0; j < val.size(); ++j) sub_order[j] = j;
        std::ranges::sort(
            sub_order, [&](std::size_t a, std::size_t b) { return val.key(a) < val.key(b); });
        out.push_back('{');
        for (std::size_t j = 0; j < sub_order.size(); ++j) {
          if (j > 0) out.push_back(',');
          const std::size_t m = sub_order[j];
          AppendQuoted(val.key(m), out);
          out.push_back(':');
          AppendSchemaForXGrammar(val.member(m), /*is_schema_object=*/true, out);
        }
        out.push_back('}');
      } else {
        AppendCanonicalJson(val, out);
      }
    } else if (key == "items" || key == "additionalProperties") {
      AppendSchemaForXGrammar(val, /*is_schema_object=*/val.is_object(), out);
    } else if (key == "prefixItems" || key == "anyOf" || key == "oneOf" || key == "allOf") {
      if (val.is_array()) {
        out.push_back('[');
        for (std::size_t j = 0; j < val.size(); ++j) {
          if (j > 0) out.push_back(',');
          AppendSchemaForXGrammar(val.at(j), /*is_schema_object=*/true, out);
        }
        out.push_back(']');
      } else {
        AppendCanonicalJson(val, out);
      }
    } else {
      AppendCanonicalJson(val, out);
    }
  }
  if (!emitted_synthesized_props) {
    if (emitted_any) out.push_back(',');
    AppendQuoted("properties", out);
    out.push_back(':');
    emit_properties_object(std::nullopt);
  }
  out.push_back('}');
}

}  // namespace

std::string PrepareSchemaForXGrammar(std::string_view canonical_schema) {
  if (canonical_schema.find("\"pattern\"") == std::string_view::npos &&
      canonical_schema.find("\"required\"") == std::string_view::npos) {
    return std::string(canonical_schema);
  }
  Limits parse_limits;
  parse_limits.max_bytes = std::max<std::size_t>(parse_limits.max_bytes, canonical_schema.size());
  parse_limits.max_string_bytes =
      std::max<std::size_t>(parse_limits.max_string_bytes, canonical_schema.size());
  auto doc = Parse(canonical_schema, parse_limits);
  if (!doc || !doc->root().is_object()) {
    return std::string(canonical_schema);
  }
  std::string out;
  out.reserve(canonical_schema.size() + 64U);
  AppendSchemaForXGrammar(doc->root(), /*is_schema_object=*/true, out);
  return out;
}

std::expected<ValidatedSchema, Error> ValidateJsonSchema(std::string_view schema_json,
                                                         const SchemaLimits& limits) {
  if (schema_json.empty()) {
    return std::unexpected(MakeError(ErrorCode::kInvalidJson, "JSON schema must not be empty"));
  }
  if (schema_json.size() > limits.max_bytes) {
    return std::unexpected(
        MakeError(ErrorCode::kSchemaTooLarge, "JSON schema exceeds maximum byte limit"));
  }

  Limits json_limits;
  json_limits.max_bytes = limits.max_bytes;
  json_limits.max_depth = limits.max_depth;
  json_limits.max_values = limits.max_values;
  json_limits.max_string_bytes = limits.max_string_bytes;

  auto doc = Parse(schema_json, json_limits);
  if (!doc) {
    const std::string msg = doc.error().ToString();
    ErrorCode code = ErrorCode::kInvalidJson;
    if (doc.error().reason.find("deep") != std::string_view::npos ||
        doc.error().reason.find("depth") != std::string_view::npos) {
      code = ErrorCode::kSchemaTooDeep;
    } else if (doc.error().reason.find("limit") != std::string_view::npos ||
               doc.error().reason.find("large") != std::string_view::npos ||
               doc.error().reason.find("many") != std::string_view::npos) {
      code = ErrorCode::kSchemaTooLarge;
    }
    return std::unexpected(MakeError(code, msg));
  }

  SchemaValidator validator(doc->root(), limits);
  if (auto valid = validator.ValidateRoot(); !valid) {
    return std::unexpected(valid.error());
  }

  ValidatedSchema result;
  result.canonical_json.reserve(schema_json.size());
  AppendCanonicalJson(doc->root(), result.canonical_json);
  return result;
}

std::expected<void, Error> ValidateJsonValueAgainstSchema(const base::json::Value& value,
                                                          const base::json::Value& root_schema,
                                                          bool strict_mode,
                                                          const SchemaLimits& limits) {
  if (!root_schema.is_object()) {
    return std::unexpected(
        MakeError(ErrorCode::kUnsupportedSchema, "root JSON schema must be a JSON object"));
  }
  JsonValueValidator validator(root_schema, strict_mode, limits);
  return validator.Validate(value, root_schema, "#", /*depth=*/0, /*ref_depth=*/0);
}

std::expected<void, Error> ValidateJsonValueAgainstSchema(std::string_view json_text,
                                                          std::string_view schema_json,
                                                          bool strict_mode,
                                                          const SchemaLimits& limits) {
  if (json_text.empty()) {
    return std::unexpected(MakeError(ErrorCode::kInvalidJson, "JSON value must not be empty"));
  }
  if (schema_json.empty()) {
    return std::unexpected(MakeError(ErrorCode::kInvalidJson, "JSON schema must not be empty"));
  }
  Limits schema_parse_limits;
  schema_parse_limits.max_bytes = limits.max_bytes;
  schema_parse_limits.max_depth = limits.max_depth;
  schema_parse_limits.max_values = limits.max_values;
  schema_parse_limits.max_string_bytes = limits.max_string_bytes;

  auto schema_doc = Parse(schema_json, schema_parse_limits);
  if (!schema_doc) {
    return std::unexpected(MakeError(ErrorCode::kInvalidJson, schema_doc.error().ToString()));
  }

  auto value_doc = Parse(json_text);
  if (!value_doc) {
    return std::unexpected(MakeError(ErrorCode::kInvalidJson, value_doc.error().ToString()));
  }

  return ValidateJsonValueAgainstSchema(value_doc->root(), schema_doc->root(), strict_mode, limits);
}

}  // namespace llmp::grammar
