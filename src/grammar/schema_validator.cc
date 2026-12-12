// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "grammar/schema_validator.h"

#include <xgrammar/grammar.h>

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
#include <vector>

#include "base/json.h"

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

bool IsInList(std::string_view value, const auto& list) {
  return std::ranges::find(list, value) != list.end();
}

bool IsSupportedKeyword(std::string_view key) {
  return IsInList(key, kSupportedKeywords) || IsInList(key, kExtraMetadataKeywords);
}

bool IsValidTypeName(std::string_view name) { return IsInList(name, kValidTypes); }

bool IsSupportedFormat(std::string_view format) { return IsInList(format, kSupportedFormats); }

Error MakeError(ErrorCode code, std::string message) {
  return Error{.code = code, .message = std::move(message)};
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
      if (auto err = xgrammar::Grammar::ValidateRegexPattern(std::string(p)); err.has_value()) {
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

}  // namespace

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

}  // namespace llmp::grammar
