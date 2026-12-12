// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Runtime constrained-output grammar bridge (slice M5-05):
// converts normalized ChatRequest structured-output / strict-tool specs into
// grammar::GrammarSpec + trigger-sequence MatcherOptions, compiles asynchronously
// through a shared byte-bounded LRU GrammarCompiler, and applies token bitmasks
// to host logits during sampling.

#ifndef LLMP_RUNTIME_GRAMMAR_CONSTRAINT_H_
#define LLMP_RUNTIME_GRAMMAR_CONSTRAINT_H_

#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "grammar/compiler.h"
#include "grammar/matcher.h"
#include "runtime/api.h"

namespace llmp::runtime {

// Stateful per-generation grammar constraint bridging grammar::GrammarMatcher
// into Llm::Choose / GenerationSession.
class GrammarConstraint {
 public:
  static std::expected<GrammarConstraint, std::string> Create(
      const grammar::CompiledGrammarHandle& compiled, grammar::MatcherOptions options = {});

  GrammarConstraint(GrammarConstraint&&) noexcept = default;
  GrammarConstraint& operator=(GrammarConstraint&&) noexcept = default;
  GrammarConstraint(const GrammarConstraint&) = delete;
  GrammarConstraint& operator=(const GrammarConstraint&) = delete;
  ~GrammarConstraint() = default;

  // Pre-fills the next-token bitmask into the internal buffer so it can be
  // overlapped with GPU forward-pass execution. Idempotent until the matcher
  // state changes (AcceptToken / Rollback / Reset). Returns true if the
  // grammar is currently active (masking required), false if unconstrained.
  bool PrepareNextBitmask();

  // Applies the next-token bitmask in-place to `logits`, reusing a bitmask
  // already prepared by PrepareNextBitmask() when available.
  // Returns true if masking was applied, or false if generation is currently
  // unconstrained (e.g. before a configured trigger sequence such as "</think>").
  bool MaskLogits(std::span<float> logits);

  // Fills `out` with the next-token bitmask without mutating logits.
  bool FillBitmask(grammar::BitmaskBuffer& out);

  bool AcceptToken(std::int32_t token_id);
  std::expected<void, grammar::Error> Rollback(int num_tokens = 1);
  void Reset();

  bool bitmask_ready() const { return bitmask_ready_; }
  bool IsTriggered() const { return matcher_.IsTriggered(); }
  bool IsCompleted() const { return matcher_.IsCompleted(); }
  bool IsTerminated() const { return matcher_.IsTerminated(); }
  std::int32_t vocab_size() const { return matcher_.vocab_size(); }
  bool refused() const { return refused_; }
  void Refuse() { refused_ = true; }

 private:
  GrammarConstraint(grammar::GrammarMatcher matcher, std::int32_t vocab_size);
  grammar::GrammarMatcher matcher_;
  grammar::BitmaskBuffer bitmask_;
  bool bitmask_ready_ = false;
  bool bitmask_active_ = false;
  bool refused_ = false;
};

// Validates that any strict: true tool definitions in `request` are paired with
// an enforceable tool_choice (named tool or single-tool required, and not
// combined with structured_output). Returns a 400 invalid_request_error with
// code "unsupported_strict_tool_choice" when strict enforcement cannot be
// guaranteed.
std::optional<api::Error> ValidateStrictToolChoice(const api::ChatRequest& request);

// Semantically validates a parsed tool call's JSON argument object against a
// compiled kStrictToolArguments schema (independent of object property key
// order at top-level and nested objects). Returns true iff the JSON value
// satisfies the schema.
bool ValidateStrictToolArguments(const grammar::CompiledGrammarHandle& compiled,
                                 std::string_view arguments_json);

// Derives a GrammarSpec from a normalized ChatRequest (structured_output or
// strict: true tool arguments). Returns nullopt when unconstrained.
std::optional<grammar::GrammarSpec> BuildGrammarSpec(const api::ChatRequest& request);

// Derives MatcherOptions (including optional trigger_sequence such as "</think>"
// so reasoning remains unconstrained until the structured payload begins).
grammar::MatcherOptions BuildMatcherOptions(const api::ChatRequest& request,
                                            std::string_view reasoning_end_marker = {});

// Process-shared async GrammarCompiler with a byte-bounded LRU compile cache.
grammar::GrammarCompiler& SharedGrammarCompiler();

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_GRAMMAR_CONSTRAINT_H_
