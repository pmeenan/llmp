// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Adapter building an immutable grammar vocabulary from llmpalooza's
// Tokenizer or raw vocabulary vectors (slice M5-07a).

#ifndef LLMP_GRAMMAR_TOKENIZER_ADAPTER_H_
#define LLMP_GRAMMAR_TOKENIZER_ADAPTER_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "grammar/error.h"
#include "tokenizer/tokenizer.h"

namespace llmp::grammar {

enum class VocabEncoding : std::uint8_t {
  kRaw = 0,
  kByteFallback = 1,
  kByteLevel = 2,
};

struct RawVocabularySpec {
  std::vector<std::string> tokens;
  VocabEncoding encoding = VocabEncoding::kRaw;
  std::int32_t vocab_size = 0;  // 0 => tokens.size()
  std::vector<std::int32_t> stop_token_ids;
  bool add_prefix_space = false;
};

// Immutable, thread-safe vocabulary descriptor shared by GrammarCompiler and
// GrammarMatcher. Move-only; internally reference-counted for cheap sharing
// with compiled grammars and background compile jobs.
class VocabularyAdapter {
 public:
  // Build from a native llmpalooza Tokenizer plus optional additional stop
  // token IDs (the tokenizer's EOS token is included automatically if set).
  static std::expected<VocabularyAdapter, Error> FromTokenizer(
      const tokenizer::Tokenizer& tokenizer,
      std::span<const tokenizer::TokenId> extra_stop_tokens = {});

  // Build from a raw vocabulary specification (useful for tests or external
  // token tables).
  static std::expected<VocabularyAdapter, Error> FromRaw(const RawVocabularySpec& spec);

  VocabularyAdapter(VocabularyAdapter&&) noexcept;
  VocabularyAdapter& operator=(VocabularyAdapter&&) noexcept;
  VocabularyAdapter(const VocabularyAdapter&) = delete;
  VocabularyAdapter& operator=(const VocabularyAdapter&) = delete;
  ~VocabularyAdapter();

  VocabularyAdapter Clone() const;
  std::int32_t vocab_size() const;
  std::size_t memory_bytes() const;
  std::string_view vocab_digest() const;
  std::span<const std::int32_t> stop_token_ids() const;
  // Decoded byte sequence for a token ID (empty if out of range).
  std::string_view DecodedToken(std::int32_t token_id) const;

  struct Impl;
  const std::shared_ptr<const Impl>& impl() const { return impl_; }
  static std::optional<VocabularyAdapter> FromSharedImpl(std::shared_ptr<const Impl> impl);

 private:
  explicit VocabularyAdapter(std::shared_ptr<const Impl> impl);
  std::shared_ptr<const Impl> impl_;
};

}  // namespace llmp::grammar

#endif  // LLMP_GRAMMAR_TOKENIZER_ADAPTER_H_
