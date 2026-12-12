// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Error types for the constrained-output grammar engine (slice M5-07a).

#ifndef LLMP_GRAMMAR_ERROR_H_
#define LLMP_GRAMMAR_ERROR_H_

#include <cstdint>
#include <string>

namespace llmp::grammar {

enum class ErrorCode : std::uint8_t {
  kInvalidJson,
  kSchemaTooLarge,
  kSchemaTooDeep,
  kUnsupportedSchema,
  kInvalidSchema,
  kInvalidVocabulary,
  kCompileFailed,
  kCancelled,
  kInvalidArgument,
};

struct Error {
  ErrorCode code = ErrorCode::kInvalidSchema;
  std::string message;
};

}  // namespace llmp::grammar

#endif  // LLMP_GRAMMAR_ERROR_H_
