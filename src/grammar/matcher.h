// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Stateful grammar matcher with optional trigger-sequence start, compact
// bitmask generation, and logit masking (slice M5-07a).

#ifndef LLMP_GRAMMAR_MATCHER_H_
#define LLMP_GRAMMAR_MATCHER_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "grammar/compiler.h"
#include "grammar/error.h"

namespace llmp::grammar {

// Non-owning view over a packed 32-bit-per-word token bitmask, suitable for
// both CPU logit masking and Wave 2/3 GPU logit kernel upload.
struct BitmaskView {
  std::span<const std::int32_t> words;
  std::int32_t vocab_size = 0;

  bool IsTokenAllowed(std::int32_t token_id) const {
    if (token_id < 0 || token_id >= vocab_size) return false;
    const auto word_idx = static_cast<std::size_t>(token_id) / 32U;
    const auto bit_idx = static_cast<std::uint32_t>(token_id) % 32U;
    if (word_idx >= words.size()) return false;
    return (static_cast<std::uint32_t>(words[word_idx]) & (std::uint32_t{1} << bit_idx)) != 0U;
  }
};

// Reusable packed bitmask buffer (32 tokens per int32 word) filled on CPU
// while the GPU executes the current decode step.
class BitmaskBuffer {
 public:
  explicit BitmaskBuffer(std::int32_t vocab_size = 0);

  void Resize(std::int32_t vocab_size);
  void FillAllAllowed();

  std::int32_t vocab_size() const { return vocab_size_; }
  std::size_t word_count() const { return words_.size(); }
  std::int32_t* data() { return words_.data(); }
  const std::int32_t* data() const { return words_.data(); }
  std::span<std::int32_t> words() { return words_; }
  std::span<const std::int32_t> words() const { return words_; }
  BitmaskView view() const { return BitmaskView{.words = words_, .vocab_size = vocab_size_}; }

  bool IsTokenAllowed(std::int32_t token_id) const { return view().IsTokenAllowed(token_id); }

 private:
  std::int32_t vocab_size_ = 0;
  std::vector<std::int32_t> words_;
};

// Applies a packed token bitmask in-place to a float32 logit vector on CPU,
// setting disallowed tokens to -infinity.
void ApplyBitmaskToLogits(std::span<float> logits, BitmaskView bitmask);

struct MatcherOptions {
  // Optional trigger sequence (e.g. "</think>" or "<tool_call>"). While set
  // and not yet observed in the accepted token stream, FillNextTokenBitmask
  // leaves generation unconstrained; once the trigger completes, grammar
  // masking activates immediately (including any trailing bytes of the
  // triggering token).
  std::optional<std::string> trigger_sequence;
  // Optional stop token IDs overriding those from the VocabularyAdapter.
  std::optional<std::vector<std::int32_t>> override_stop_tokens;
  // Terminate as soon as the grammar root rule completes without requiring a
  // stop token.
  bool terminate_without_stop_token = false;
};

// Move-only stateful grammar matcher for one active generation stream.
class GrammarMatcher {
 public:
  static std::expected<GrammarMatcher, Error> Create(const CompiledGrammarHandle& compiled,
                                                     MatcherOptions options = {});

  GrammarMatcher(GrammarMatcher&&) noexcept;
  GrammarMatcher& operator=(GrammarMatcher&&) noexcept;
  GrammarMatcher(const GrammarMatcher&) = delete;
  GrammarMatcher& operator=(const GrammarMatcher&) = delete;
  ~GrammarMatcher();

  // Fills `out` with the next-token bitmask. Returns true if masking is
  // required, or false if all tokens are allowed (including before a
  // configured trigger sequence has been observed).
  bool FillNextTokenBitmask(BitmaskBuffer& out);

  // Accepts a sampled token ID and advances the matcher (or trigger detector).
  bool AcceptToken(std::int32_t token_id);

  // Accepts raw UTF-8/byte text directly (useful for tests or multi-byte
  // prefills). Treated as one rollback step.
  bool AcceptString(std::string_view text);

  // Rolls back the last `num_tokens` accepted steps (including across a
  // trigger-sequence boundary). Returns an error if `num_tokens` is negative
  // or exceeds the accepted step count.
  std::expected<void, Error> Rollback(int num_tokens = 1);

  void Reset();

  bool IsTriggered() const;
  bool IsCompleted() const;
  bool IsTerminated() const;
  std::int32_t vocab_size() const;

 private:
  struct Impl;
  explicit GrammarMatcher(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace llmp::grammar

#endif  // LLMP_GRAMMAR_MATCHER_H_
