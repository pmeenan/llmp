// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Documented JSON Schema subset validator and canonicalizer (slice M5-07a).
//
// Validates untrusted JSON Schema inputs upfront under strict size/depth/value
// bounds without exceptions, explicitly refusing unsupported schema constructs
// with 400-ready diagnostic messages so invalid schemas never reach or crash
// the underlying grammar compiler.
//
// Supported JSON Schema subset:
//   - Types: "object", "array", "string", "integer", "number", "boolean",
//     "null", or a non-empty array of unique types from that set.
//   - Object: properties, required, additionalProperties (bool or schema),
//     minProperties, maxProperties.
//   - Array: items (schema), prefixItems (array of schemas), minItems, maxItems.
//   - String: minLength, maxLength, pattern (validated against XGrammar's FSM
//     regex engine), format (date, time, date-time, duration, email, hostname,
//     ipv4, ipv6, uuid, uri, uri-reference).
//   - Numeric: minimum, maximum, exclusiveMinimum, exclusiveMaximum, multipleOf.
//   - Value: enum (non-empty array), const.
//   - Combinators & references: anyOf, oneOf, allOf, $defs, definitions,
//     internal JSON Pointer $ref ("#/...").
//   - Ignored metadata: $schema, $id, title, description, default, examples,
//     $comment.
//
// Explicitly refused constructs (never silently ignored):
//   - Boolean root schemas, external $ref URIs, unresolved or directly cyclic
//     $ref targets, unsupported string formats, invalid regex patterns, and
//     unsupported keywords (not, if/then/else, dependentRequired,
//     dependentSchemas, dependencies, patternProperties, propertyNames,
//     unevaluatedProperties, unevaluatedItems, contains/minContains/maxContains,
//     uniqueItems, contentEncoding, contentMediaType, contentSchema,
//     $dynamicRef/$recursiveRef, and any unrecognized keyword).

#ifndef LLMP_GRAMMAR_SCHEMA_VALIDATOR_H_
#define LLMP_GRAMMAR_SCHEMA_VALIDATOR_H_

#include <cstddef>
#include <expected>
#include <string>
#include <string_view>

#include "base/json.h"
#include "grammar/error.h"

namespace llmp::grammar {

struct SchemaLimits {
  std::size_t max_bytes = std::size_t{256} << 10U;  // 256 KiB
  std::size_t max_depth = 32;
  std::size_t max_values = 8192;
  std::size_t max_string_bytes = std::size_t{256} << 10U;
  std::size_t max_pattern_bytes = 4096;
  std::size_t max_length_bound = 65536;
  std::size_t max_ref_depth = 32;
};

struct ValidatedSchema {
  // Canonical minimal RFC 8259 JSON with sorted object keys and no whitespace,
  // suitable as a deterministic cache key and safe input to XGrammar.
  std::string canonical_json;
};

// Validates an untrusted JSON Schema string against the documented subset and
// returns its canonical JSON representation on success.
std::expected<ValidatedSchema, Error> ValidateJsonSchema(std::string_view schema_json,
                                                         const SchemaLimits& limits = {});

// Semantically validates a parsed JSON value against a parsed JSON Schema
// document (completely independent of object property key order at every
// nesting level). When `strict_mode` is true, object schemas without an
// explicit `additionalProperties` keyword disallow extra properties and array
// schemas with `prefixItems` but no `items` disallow extra elements.
std::expected<void, Error> ValidateJsonValueAgainstSchema(const base::json::Value& value,
                                                          const base::json::Value& root_schema,
                                                          bool strict_mode = false,
                                                          const SchemaLimits& limits = {});

// Convenience overload parsing `json_text` and `schema_json` before validating
// semantically.
std::expected<void, Error> ValidateJsonValueAgainstSchema(std::string_view json_text,
                                                          std::string_view schema_json,
                                                          bool strict_mode = false,
                                                          const SchemaLimits& limits = {});

}  // namespace llmp::grammar

#endif  // LLMP_GRAMMAR_SCHEMA_VALIDATOR_H_
