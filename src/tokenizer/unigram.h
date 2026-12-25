// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_TOKENIZER_UNIGRAM_H_
#define LLMP_TOKENIZER_UNIGRAM_H_
#include <array>
#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>
namespace llmp::tokenizer {
// SentencePiece Unigram for fixed-length contrastive text encoders.
class Unigram {
 public:
  static std::expected<Unigram, std::string> Read(std::string_view json, std::uint32_t vocabulary);
  std::expected<std::vector<std::int32_t>, std::string> Encode(
      std::string_view input, const std::function<bool()>& cancelled = {}) const;
  std::int32_t eos() const { return eos_; }

 private:
  std::int32_t eos_ = 0;
  struct Piece {
    std::int32_t id;
    double score;
  };
  std::map<std::string, Piece, std::less<>> pieces_;
  std::array<std::int32_t, 256> bytes_{};
  std::size_t longest_ = 0;
  double minimum_ = 0;
  std::vector<std::uint32_t> trie_;
  std::string replacements_;
  std::expected<std::string, std::string> Normalize(std::string_view text,
                                                    const std::function<bool()>& cancelled) const;
};
}  // namespace llmp::tokenizer
#endif
