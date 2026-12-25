// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "tokenizer/unigram.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <ranges>

#include "base/json.h"
#include "base/media.h"
#include "tokenizer/unicode.h"
namespace llmp::tokenizer {
namespace {
std::string_view Field(base::json::Value v, std::string_view key) {
  auto f = v.find(key);
  return f ? f->string() : std::string_view{};
}
// Follow tokenizer.json. Transformers' SiglipTokenizer also strips /, < and >.
constexpr std::string_view kPunctuation = R"pun(!"#$%&'()*+,-.:;=?@[\]^_`{|}~)pun";
}  // namespace
std::expected<Unigram, std::string> Unigram::Read(std::string_view json, std::uint32_t vocabulary) {
  auto doc = base::json::Parse(json);
  if (!doc) return std::unexpected(doc.error().ToString());
  auto root = doc->root();
  auto model = root.find("model");
  auto norm = root.find("normalizer");
  auto pre = root.find("pre_tokenizer");
  if (!model || Field(*model, "type") != "Unigram" || !norm || Field(*norm, "type") != "Sequence" ||
      !pre || Field(*pre, "type") != "Metaspace" || Field(*pre, "replacement") != "▁" ||
      Field(*pre, "prepend_scheme") != "always")
    return std::unexpected("unsupported Unigram tokenizer");
  auto vocab = model->find("vocab");
  auto fallback = model->find("byte_fallback");
  auto steps = norm->find("normalizers");
  if (!vocab || !vocab->is_array() || vocab->size() != vocabulary || vocabulary > INT32_MAX ||
      !fallback || !fallback->boolean() || !steps || !steps->is_array() || steps->size() != 6 ||
      Field(steps->at(0), "type") != "Lowercase" || Field(steps->at(1), "type") != "Replace" ||
      Field(steps->at(2), "type") != "Replace" || Field(steps->at(3), "type") != "Strip" ||
      Field(steps->at(4), "type") != "Precompiled" || Field(steps->at(5), "type") != "Replace" ||
      Field(steps->at(5), "content") != " ")
    return std::unexpected("invalid Unigram vocabulary or normalization");
  auto enabled = [](base::json::Value value, std::string_view name) {
    const auto flag = value.find(name);
    return flag && flag->is_bool() && flag->boolean();
  };
  if (!enabled(*pre, "split") || !enabled(steps->at(3), "strip_left") ||
      !enabled(steps->at(3), "strip_right"))
    return std::unexpected("unsupported Unigram whitespace handling");
  auto collapse = steps->at(5).find("pattern");
  if (!collapse || Field(*collapse, "Regex") != " {2,}")
    return std::unexpected("invalid whitespace normalization");
  auto punctuation = steps->at(1).find("pattern");
  auto space = steps->at(2).find("pattern");
  if (!punctuation || !space || Field(*space, "Regex") != R"(\s+)" ||
      Field(steps->at(2), "content") != " " || !Field(steps->at(1), "content").empty() ||
      Field(*punctuation, "Regex") != R"pun([!"\#\$%\&'\(\)\*\+,\-\.:;=\?@\[\\\]\^_`\{\|\}\~])pun")
    return std::unexpected("unsupported Unigram replacements");
  auto map = base::Base64Decode(Field(steps->at(4), "precompiled_charsmap"));
  if (!map || map->size() < 8) return std::unexpected("missing normalization trie");
  std::uint32_t size = 0;
  std::memcpy(&size, map->data(), 4);
  if (!size || size % 4 || size >= map->size() - 4 || map->back() != 0)
    return std::unexpected("invalid normalization trie");
  Unigram t;
  t.trie_.resize(size / 4);
  std::memcpy(t.trie_.data(), map->data() + 4, size);
  t.replacements_.assign(reinterpret_cast<const char*>(map->data() + 4 + size),
                         map->size() - 4 - size);
  for (std::size_t i = 0; i < vocab->size(); ++i) {
    auto item = vocab->at(i);
    if (!item.is_array() || item.size() != 2) return std::unexpected("invalid Unigram entry");
    auto text = item.at(0).string();
    auto score = item.at(1).float64();
    if (text.empty() || !score || !std::isfinite(*score) ||
        !t.pieces_.emplace(text, Piece{static_cast<std::int32_t>(i), *score}).second)
      return std::unexpected("invalid Unigram piece");
    t.longest_ = std::max(t.longest_, text.size());
    t.minimum_ = std::min(t.minimum_, *score);
  }
  for (std::size_t i = 0; i < t.bytes_.size(); ++i) {
    auto it = t.pieces_.find(std::format("<0x{:02X}>", i));
    if (it == t.pieces_.end()) return std::unexpected("missing byte fallback");
    t.bytes_[i] = it->second.id;
  }
  auto eos = t.pieces_.find("</s>");
  if (eos == t.pieces_.end()) return std::unexpected("missing EOS");
  auto post = root.find("post_processor");
  if (!post || Field(*post, "type") != "TemplateProcessing")
    return std::unexpected("missing Unigram template");
  auto single = post->find("single");
  if (!single || !single->is_array() || single->size() != 2)
    return std::unexpected("expected a sequence followed by EOS");
  auto sequence = single->at(0).find("Sequence");
  auto terminal = single->at(1).find("SpecialToken");
  if (!sequence || !terminal || Field(*sequence, "id") != "A" || Field(*terminal, "id") != "</s>")
    return std::unexpected("unsupported Unigram template");
  t.eos_ = eos->second.id;
  return t;
}
std::expected<std::string, std::string> Unigram::Normalize(
    std::string_view text, const std::function<bool()>& cancelled) const {
  // Bound the Viterbi table before appending any checkpoint-controlled replacement.
  constexpr std::size_t kExpansion = 4;
  const auto limit = std::min(text.size(), std::string{}.max_size() / kExpansion) * kExpansion;
  if (cancelled && cancelled()) return std::unexpected("encoding cancelled");
  std::size_t steps = 0;
  auto stop = [&] { return (++steps % 1024 == 0) && cancelled && cancelled(); };
  std::vector<char32_t> cps;
  if (!unicode::DecodeUtf8(text, cps)) return std::unexpected("invalid UTF-8");
  std::string lower;
  bool space = false;
  for (auto cp : cps) {
    if (stop()) return std::unexpected("encoding cancelled");
    if (cp < 128 && kPunctuation.contains(static_cast<char>(cp))) continue;
    if (unicode::IsWhiteSpace(cp)) {
      space = !lower.empty();
      continue;
    }
    if (space) lower += ' ';
    space = false;
    auto mapped = unicode::ToLowerFull(cp);
    for (auto c : mapped.view()) unicode::AppendUtf8(c, lower);
  }
  // SentencePiece's serialized double-array trie. Longest prefix wins.
  auto offset = [](std::uint32_t unit) { return (unit >> 10U) << ((unit & 512U) >> 6U); };
  std::string result;
  for (std::size_t pos = 0; pos < lower.size();) {
    auto node = offset(trie_.front());
    std::size_t end = pos;
    std::string_view match;
    for (auto j = pos; j < lower.size(); ++j) {
      if (stop()) return std::unexpected("encoding cancelled");
      auto c = static_cast<unsigned char>(lower[j]);
      node ^= c;
      if (!c || node >= trie_.size() || (trie_[node] & 0x800000ffU) != c) break;
      auto unit = trie_[node];
      node ^= offset(unit);
      if ((unit & 256U) == 0) continue;
      if (node >= trie_.size()) return std::unexpected("invalid normalization leaf");
      auto index = trie_[node] & 0x7fffffffU;
      if (index >= replacements_.size()) return std::unexpected("invalid normalization offset");
      match =
          std::string_view(replacements_).substr(index, replacements_.find('\0', index) - index);
      end = j + 1;
    }
    if ((end == pos ? 1 : match.size()) > limit - result.size())
      return std::unexpected("normalization expansion exceeds input budget");
    if (end == pos) {
      result += lower[pos++];
    } else {
      result += match;
      pos = end;
    }
  }
  return result;
}
std::expected<std::vector<std::int32_t>, std::string> Unigram::Encode(
    std::string_view input, const std::function<bool()>& cancelled) const {
  auto normalized = Normalize(input, cancelled);
  std::size_t steps = 0;
  if (!normalized) return std::unexpected(normalized.error());
  std::vector<std::int32_t> ids;
  for (auto word : std::views::split(*normalized, ' ')) {
    if (word.empty()) continue;  // Collapse spaces introduced by the character map.
    std::string text = "▁";
    text.append_range(word);
    struct Path {
      double score = -std::numeric_limits<double>::infinity();
      std::size_t prev = 0;
      std::int32_t id = -1;
    };
    std::vector<Path> best(text.size() + 1);
    best.front().score = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
      if ((static_cast<unsigned char>(text[i]) & 192U) == 128U) continue;
      auto next = i + 1;
      while (next < text.size() && (static_cast<unsigned char>(text[next]) & 192U) == 128U) ++next;
      bool single = false;
      for (auto j = next; j <= text.size() && j - i <= longest_; ++j) {
        if (++steps % 1024 == 0 && cancelled && cancelled())
          return std::unexpected("encoding cancelled");
        auto it = pieces_.find(std::string_view(text).substr(i, j - i));
        if (it == pieces_.end()) continue;
        single |= j == next;
        double score = best[i].score + it->second.score;
        if (score > best[j].score) best[j] = {score, i, it->second.id};
      }
      double unknown = best[i].score + minimum_ - 10;
      if (!single && unknown > best[next].score) best[next] = {unknown, i, -1};
    }
    auto first = ids.size();
    for (auto j = text.size(); j > 0; j = best[j].prev) {
      if (best[j].id >= 0)
        ids.push_back(best[j].id);
      else
        for (auto k = j; k > best[j].prev; --k)
          ids.push_back(bytes_[static_cast<unsigned char>(text[k - 1])]);
    }
    std::reverse(ids.begin() + static_cast<std::ptrdiff_t>(first), ids.end());
  }
  return ids;
}
}  // namespace llmp::tokenizer
