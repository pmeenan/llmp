// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "grammar/tokenizer_adapter.h"

#include <xgrammar/tokenizer_info.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/sha256.h"
#include "grammar/internal.h"

namespace llmp::grammar {
namespace {

xgrammar::VocabType ToXGrammarVocabType(VocabEncoding encoding) {
  switch (encoding) {
    case VocabEncoding::kRaw:
      return xgrammar::VocabType::RAW;
    case VocabEncoding::kByteFallback:
      return xgrammar::VocabType::BYTE_FALLBACK;
    case VocabEncoding::kByteLevel:
      return xgrammar::VocabType::BYTE_LEVEL;
  }
  return xgrammar::VocabType::RAW;
}

void HashUint64(base::Sha256& hasher, std::uint64_t value) {
  std::byte buf[8];
  for (std::size_t i = 0; i < 8; ++i) {
    buf[i] = static_cast<std::byte>((value >> (i * 8U)) & 0xFFU);
  }
  hasher.Update(buf);
}

std::string ComputeVocabDigest(const std::vector<std::string>& tokens, VocabEncoding encoding,
                               std::int32_t vocab_size,
                               const std::vector<std::int32_t>& stop_token_ids,
                               bool add_prefix_space) {
  base::Sha256 hasher;
  hasher.Update("llmp-grammar-vocab-v1");
  HashUint64(hasher, static_cast<std::uint64_t>(encoding));
  HashUint64(hasher, static_cast<std::uint64_t>(vocab_size));
  HashUint64(hasher, add_prefix_space ? 1U : 0U);
  HashUint64(hasher, stop_token_ids.size());
  for (std::int32_t stop_id : stop_token_ids) {
    HashUint64(hasher, static_cast<std::uint64_t>(static_cast<std::uint32_t>(stop_id)));
  }
  HashUint64(hasher, tokens.size());
  for (const std::string& tok : tokens) {
    HashUint64(hasher, tok.size());
    hasher.Update(tok);
  }
  return base::ToHex(hasher.Finish());
}

std::size_t EstimateTokenizerInfoBytes(const xgrammar::TokenizerInfo& info,
                                       std::int32_t vocab_size, const std::string& digest,
                                       const std::vector<std::int32_t>& stops) {
  const auto& decoded = info.GetDecodedVocab();
  const std::size_t n = std::max<std::size_t>(decoded.size(), static_cast<std::size_t>(vocab_size));
  std::size_t bytes = sizeof(VocabularyAdapter::Impl) + digest.capacity() +
                      stops.capacity() * sizeof(std::int32_t);
  // xgrammar::TokenizerInfo::Impl retains decoded_vocab_ (vector<string>),
  // sorted_decoded_vocab_ (vector<pair<int32_t, string>>), and three
  // per-token int32 tables (trie_subtree_nodes_range_,
  // token_id_to_sorted_vocab_index_, token_char_counts_).
  bytes += decoded.capacity() * sizeof(std::string);
  bytes += n * sizeof(std::pair<std::int32_t, std::string>);
  std::size_t heap_string_bytes = 0;
  for (const std::string& tok : decoded) {
    if (tok.size() > 15U) {
      heap_string_bytes += ((tok.size() + 1U + 15U) & ~std::size_t{15});
    }
  }
  bytes += 2U * heap_string_bytes;
  bytes += 3U * n * sizeof(std::int32_t);
  bytes += info.GetStopTokenIds().size() * sizeof(std::int32_t);
  bytes += info.GetSpecialTokenIds().size() * sizeof(std::int32_t);
  return std::max<std::size_t>(1, bytes);
}

}  // namespace

VocabularyAdapter::VocabularyAdapter(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
VocabularyAdapter::VocabularyAdapter(VocabularyAdapter&&) noexcept = default;
VocabularyAdapter& VocabularyAdapter::operator=(VocabularyAdapter&&) noexcept = default;
VocabularyAdapter::~VocabularyAdapter() = default;

VocabularyAdapter VocabularyAdapter::Clone() const { return VocabularyAdapter(impl_); }

std::optional<VocabularyAdapter> VocabularyAdapter::FromSharedImpl(
    std::shared_ptr<const Impl> impl) {
  if (!impl) return std::nullopt;
  return VocabularyAdapter(std::move(impl));
}

std::expected<VocabularyAdapter, Error> VocabularyAdapter::FromRaw(const RawVocabularySpec& spec) {
  if (spec.tokens.empty()) {
    return std::unexpected(
        Error{.code = ErrorCode::kInvalidVocabulary, .message = "vocabulary must not be empty"});
  }
  if (spec.tokens.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    return std::unexpected(
        Error{.code = ErrorCode::kInvalidVocabulary, .message = "vocabulary size exceeds int32"});
  }
  const std::int32_t token_count = static_cast<std::int32_t>(spec.tokens.size());
  const std::int32_t vocab_size = spec.vocab_size > 0 ? spec.vocab_size : token_count;
  if (vocab_size < token_count) {
    return std::unexpected(Error{
        .code = ErrorCode::kInvalidVocabulary,
        .message = "vocab_size must be >= tokens.size()",
    });
  }

  std::vector<std::int32_t> stops = spec.stop_token_ids;
  for (std::int32_t id : stops) {
    if (id < 0 || id >= vocab_size) {
      return std::unexpected(Error{
          .code = ErrorCode::kInvalidVocabulary,
          .message = "stop token id out of vocabulary range",
      });
    }
  }
  std::ranges::sort(stops);
  stops.erase(std::ranges::unique(stops).begin(), stops.end());

  std::optional<std::vector<std::int32_t>> opt_stops;
  if (!stops.empty()) {
    opt_stops = stops;
  }

  xgrammar::TokenizerInfo info(spec.tokens, ToXGrammarVocabType(spec.encoding),
                               static_cast<int>(vocab_size), opt_stops, spec.add_prefix_space);
  const std::vector<std::int32_t> effective_stops = info.GetStopTokenIds();
  std::string digest = ComputeVocabDigest(spec.tokens, spec.encoding, vocab_size, effective_stops,
                                          spec.add_prefix_space);

  const std::size_t mem_bytes = EstimateTokenizerInfoBytes(info, vocab_size, digest, effective_stops);
  auto impl = std::make_shared<const Impl>(std::move(info), vocab_size, std::move(digest),
                                           effective_stops, mem_bytes);
  return VocabularyAdapter(std::move(impl));
}

std::expected<VocabularyAdapter, Error> VocabularyAdapter::FromTokenizer(
    const tokenizer::Tokenizer& tokenizer, std::span<const tokenizer::TokenId> extra_stop_tokens) {
  const std::size_t n = tokenizer.size();
  if (n == 0 || n > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    return std::unexpected(Error{
        .code = ErrorCode::kInvalidVocabulary,
        .message = "tokenizer vocabulary is empty or exceeds int32",
    });
  }

  RawVocabularySpec spec;
  spec.vocab_size = static_cast<std::int32_t>(n);
  spec.tokens.reserve(n);

  bool has_byte_fallback = false;
  for (std::size_t i = 0; i < n; ++i) {
    const auto id = static_cast<tokenizer::TokenId>(i);
    if (tokenizer.Kind(id) == tokenizer::TokenKind::kByte) {
      has_byte_fallback = true;
    }
    spec.tokens.emplace_back(tokenizer.Text(id));
  }

  if (tokenizer.pre_tokenizer() == tokenizer::PreTokenizer::kByteBpe) {
    spec.encoding = VocabEncoding::kByteLevel;
  } else if (has_byte_fallback) {
    spec.encoding = VocabEncoding::kByteFallback;
  } else {
    spec.encoding = VocabEncoding::kRaw;
  }

  if (auto eos = tokenizer.eos(); eos.has_value()) {
    spec.stop_token_ids.push_back(*eos);
  }
  for (tokenizer::TokenId id : extra_stop_tokens) {
    spec.stop_token_ids.push_back(id);
  }

  return FromRaw(spec);
}

std::int32_t VocabularyAdapter::vocab_size() const { return impl_ ? impl_->vocab_size : 0; }

std::size_t VocabularyAdapter::memory_bytes() const { return impl_ ? impl_->memory_bytes : 0; }

std::string_view VocabularyAdapter::vocab_digest() const {
  return impl_ ? std::string_view(impl_->vocab_digest) : std::string_view{};
}

std::span<const std::int32_t> VocabularyAdapter::stop_token_ids() const {
  if (!impl_) return {};
  return impl_->stop_token_ids;
}

std::string_view VocabularyAdapter::DecodedToken(std::int32_t token_id) const {
  if (!impl_ || token_id < 0) return {};
  const auto& decoded = impl_->tokenizer_info.GetDecodedVocab();
  const auto idx = static_cast<std::size_t>(token_id);
  if (idx >= decoded.size()) return {};
  return decoded[idx];
}

}  // namespace llmp::grammar
