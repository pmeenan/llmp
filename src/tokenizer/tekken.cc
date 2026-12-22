// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "tokenizer/tekken.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/media.h"
#include "base/work_pulse.h"
#include "tokenizer/hf.h"

namespace llmp::tokenizer {
namespace {

std::unexpected<Error> Fail(Rule rule, std::string_view reason, std::uint64_t item = kNoItem) {
  return std::unexpected(Error{rule, reason, item});
}

std::optional<std::string_view> StringField(base::json::Value obj, std::string_view key) {
  const auto v = obj.find(key);
  if (!v || !v->is_string()) return std::nullopt;
  return v->string();
}

std::optional<std::uint64_t> UintField(base::json::Value obj, std::string_view key) {
  const auto v = obj.find(key);
  if (!v || !v->is_number() || !v->is_integer()) return std::nullopt;
  return v->uint64();
}

std::optional<bool> BoolField(base::json::Value obj, std::string_view key) {
  const auto v = obj.find(key);
  if (!v || !v->is_bool()) return std::nullopt;
  return v->boolean();
}

std::expected<std::optional<TekkenImageConfig>, Error> ParseImageConfig(base::json::Value root) {
  const auto img_val = root.find("image");
  if (!img_val || img_val->is_null()) return std::optional<TekkenImageConfig>{};
  if (!img_val->is_object()) return Fail(Rule::kFormat, "tekken image config is not an object");
  const auto patch = UintField(*img_val, "image_patch_size");
  const auto max_sz = UintField(*img_val, "max_image_size");
  const auto merge = UintField(*img_val, "spatial_merge_size");
  if (!patch || *patch == 0 || *patch > std::numeric_limits<std::uint32_t>::max() || !max_sz ||
      *max_sz == 0 || *max_sz > std::numeric_limits<std::uint32_t>::max() || !merge ||
      *merge == 0 || *merge > std::numeric_limits<std::uint32_t>::max()) {
    return Fail(Rule::kFormat, "tekken image config dimensions are missing or invalid");
  }
  const std::uint64_t cell = (*patch) * (*merge);
  if (cell == 0 || (*max_sz % cell) != 0) {
    return Fail(Rule::kFormat, "tekken max_image_size is not a multiple of patch * merge");
  }
  return std::optional<TekkenImageConfig>(TekkenImageConfig{
      .patch_size = static_cast<std::uint32_t>(*patch),
      .max_image_size = static_cast<std::uint32_t>(*max_sz),
      .spatial_merge_size = static_cast<std::uint32_t>(*merge),
  });
}

std::expected<std::optional<TekkenModelSettings>, Error> ParseModelSettings(
    base::json::Value root) {
  const auto ms_val = root.find("model_settings_builder");
  if (!ms_val || ms_val->is_null()) return std::optional<TekkenModelSettings>{};
  if (!ms_val->is_object())
    return Fail(Rule::kFormat, "tekken model_settings_builder is not an object");
  TekkenModelSettings out;
  if (const auto re_val = ms_val->find("reasoning_effort"); re_val && !re_val->is_null()) {
    if (!re_val->is_object())
      return Fail(Rule::kFormat, "tekken reasoning_effort setting is not an object");
    if (StringField(*re_val, "type") != "enum")
      return Fail(Rule::kUnsupported, "tekken reasoning_effort type is not 'enum'");
    const auto accepts_none = BoolField(*re_val, "accepts_none");
    if (!accepts_none) return Fail(Rule::kFormat, "tekken reasoning_effort lacks accepts_none");
    out.reasoning_effort_accepts_none = *accepts_none;
    const auto values = re_val->find("values");
    if (!values || !values->is_array() || values->size() == 0 || values->size() > 32)
      return Fail(Rule::kFormat, "tekken reasoning_effort values must be a non-empty array");
    std::set<std::string_view> seen;
    for (std::size_t i = 0; i < values->size(); ++i) {
      const auto item = values->at(i);
      if (!item.is_string() || item.string().empty())
        return Fail(Rule::kFormat, "tekken reasoning_effort value must be a non-empty string", i);
      if (!seen.insert(item.string()).second)
        return Fail(Rule::kFormat, "duplicate tekken reasoning_effort value", i);
      out.reasoning_efforts.emplace_back(item.string());
    }
    const auto def = re_val->find("default");
    if (def && !def->is_null()) {
      if (!def->is_string() || !out.AllowsReasoningEffort(def->string()))
        return Fail(Rule::kFormat, "tekken reasoning_effort default is not an allowed value");
      out.default_reasoning_effort = std::string(def->string());
    }
  }
  if (const auto js_val = ms_val->find("json_schema"); js_val && !js_val->is_null()) {
    if (!js_val->is_object())
      return Fail(Rule::kFormat, "tekken json_schema setting is not an object");
    if (StringField(*js_val, "type") != "json_schema")
      return Fail(Rule::kUnsupported, "tekken json_schema type is not 'json_schema'");
    const auto accepts_none = BoolField(*js_val, "accepts_none");
    if (!accepts_none) return Fail(Rule::kFormat, "tekken json_schema lacks accepts_none");
    out.has_json_schema = true;
    out.json_schema_accepts_none = *accepts_none;
  }
  return std::optional<TekkenModelSettings>(std::move(out));
}

struct ParsedHeader {
  TekkenAssets assets;
  std::string pattern;
  std::uint64_t num_vocab_tokens = 0;
  std::uint64_t num_special = 0;
};

std::expected<ParsedHeader, Error> ParseHeader(base::json::Value root) {
  if (!root.is_object()) return Fail(Rule::kFormat, "tekken.json root is not an object");
  const auto cfg = root.find("config");
  if (!cfg || !cfg->is_object()) return Fail(Rule::kFormat, "tekken.json lacks config object");
  const auto version = StringField(*cfg, "version");
  if (!version || version->empty())
    return Fail(Rule::kFormat, "tekken.json config lacks version string");
  if (*version != "v15") return Fail(Rule::kUnsupported, "only tekken version v15 is supported");
  const auto pattern = StringField(*cfg, "pattern");
  if (!pattern || pattern->empty())
    return Fail(Rule::kFormat, "tekken.json config lacks pre-tokenizer pattern");
  const auto num_vocab = UintField(*cfg, "num_vocab_tokens");
  const auto default_vocab = UintField(*cfg, "default_vocab_size");
  const auto num_special = UintField(*cfg, "default_num_special_tokens");
  if (!num_vocab || !default_vocab || !num_special)
    return Fail(Rule::kFormat, "tekken.json config lacks vocabulary size fields");
  if (*num_vocab == 0 || *num_vocab != *default_vocab || *num_vocab > kMaxVocabulary)
    return Fail(Rule::kVocabulary, "tekken.json vocabulary size is invalid or unsupported");
  if (*num_special == 0 || *num_special >= *num_vocab)
    return Fail(Rule::kVocabulary, "tekken.json default_num_special_tokens is out of range");

  auto image = ParseImageConfig(root);
  if (!image) return std::unexpected(image.error());
  auto model_settings = ParseModelSettings(root);
  if (!model_settings) return std::unexpected(model_settings.error());

  ParsedHeader out;
  out.assets.version = std::string(*version);
  out.assets.image = std::move(*image);
  out.assets.model_settings = std::move(*model_settings);
  out.pattern = std::string(*pattern);
  out.num_vocab_tokens = *num_vocab;
  out.num_special = *num_special;
  return out;
}

std::expected<TekkenAssets, Error> ReadTekkenImpl(std::string_view text, bool with_bpe) {
  auto doc = base::json::Parse(text);
  if (!doc) return Fail(Rule::kFormat, "tekken.json does not parse", doc.error().offset);
  const base::json::Value root = doc->root();
  auto header = ParseHeader(root);
  if (!header) return std::unexpected(header.error());

  const std::size_t num_special = static_cast<std::size_t>(header->num_special);
  const std::size_t num_normal =
      static_cast<std::size_t>(header->num_vocab_tokens - header->num_special);
  if (num_normal < 256)
    return Fail(Rule::kVocabulary, "tekken.json vocab cannot cover all 256 single bytes");

  const auto specials = root.find("special_tokens");
  if (!specials || !specials->is_array() || specials->size() != num_special)
    return Fail(Rule::kVocabulary, "tekken.json special_tokens count disagrees with config");

  TokenizerSpec& spec = header->assets.spec;
  spec.tokens.resize(num_special);
  spec.kinds.resize(num_special, TokenKind::kControl);
  std::vector<bool> seen_special(num_special, false);
  std::set<std::string_view> seen_special_text;
  for (std::size_t i = 0; i < specials->size(); ++i) {
    const auto item = specials->at(i);
    if (!item.is_object())
      return Fail(Rule::kFormat, "tekken.json special token entry is not an object", i);
    const auto rank = UintField(item, "rank");
    const auto token_str = StringField(item, "token_str");
    const auto is_control = BoolField(item, "is_control");
    if (!rank || *rank >= num_special)
      return Fail(Rule::kVocabulary, "tekken.json special token rank is out of range", i);
    if (!token_str || token_str->empty() || token_str->size() > kMaxTokenBytes)
      return Fail(Rule::kVocabulary, "tekken.json special token text is empty or oversized", i);
    if (!is_control)
      return Fail(Rule::kFormat, "tekken.json special token lacks is_control boolean", i);
    const std::size_t r = static_cast<std::size_t>(*rank);
    if (seen_special[r])
      return Fail(Rule::kVocabulary, "duplicate special token rank in tekken.json", r);
    if (!seen_special_text.insert(*token_str).second)
      return Fail(Rule::kVocabulary, "duplicate special token text in tekken.json", r);
    seen_special[r] = true;
    spec.tokens[r] = std::string(*token_str);
    // All Tekken special tokens (including `[THINK]`/`[/THINK]`, whose JSON
    // `is_control` flag is false) must be kControl so literal occurrences in
    // untrusted user text encode as ordinary BPE rather than injecting token
    // IDs 34/35; template-authored spans still map to them via EncodeMarked.
    spec.kinds[r] = TokenKind::kControl;
    if (*token_str == "<s>") {
      spec.bos = static_cast<TokenId>(r);
      spec.add_bos = true;
    } else if (*token_str == "</s>") {
      spec.eos = static_cast<TokenId>(r);
    }
  }

  if (!with_bpe) return std::move(header->assets);

  const auto vocab = root.find("vocab");
  if (!vocab || !vocab->is_array() || vocab->size() != num_normal)
    return Fail(Rule::kVocabulary, "tekken.json vocab count disagrees with config");

  std::vector<std::string> raw_by_rank(num_normal);
  std::vector<bool> seen_vocab(num_normal, false);
  for (std::size_t i = 0; i < vocab->size(); ++i) {
    if ((i & 0x3FFU) == 0 && !base::Pulse())
      return Fail(Rule::kCancelled, "tekken.json parsing was asked to stop", i);
    const auto item = vocab->at(i);
    if (!item.is_object())
      return Fail(Rule::kFormat, "tekken.json vocab entry is not an object", i);
    const auto rank = UintField(item, "rank");
    const auto b64 = StringField(item, "token_bytes");
    if (!rank || *rank >= num_normal)
      return Fail(Rule::kVocabulary, "tekken.json vocab rank is out of range", i);
    if (!b64 || b64->empty())
      return Fail(Rule::kFormat, "tekken.json vocab entry lacks base64 token_bytes", i);
    const std::size_t r = static_cast<std::size_t>(*rank);
    if (seen_vocab[r]) return Fail(Rule::kVocabulary, "duplicate vocab rank in tekken.json", r);
    auto decoded = base::Base64Decode(*b64, kMaxTokenBytes);
    if (!decoded || decoded->empty())
      return Fail(Rule::kFormat, "tekken.json vocab token_bytes is not valid non-empty base64", i);
    seen_vocab[r] = true;
    raw_by_rank[r].assign(reinterpret_cast<const char*>(decoded->data()), decoded->size());
  }

  if (auto built = BuildRankedByteBpe(raw_by_rank, header->pattern, num_special, spec); !built)
    return std::unexpected(built.error());
  return std::move(header->assets);
}

}  // namespace

bool TekkenModelSettings::AllowsReasoningEffort(std::string_view effort) const noexcept {
  // In tekken.json model_settings_builder, `accepts_none: true` means the
  // setting may be omitted/null (falling back to `default`), NOT that the
  // literal string `"none"` is an accepted enum value.
  if (effort == "none") return false;
  return std::ranges::find(reasoning_efforts, effort) != reasoning_efforts.end();
}

std::expected<TekkenAssets, Error> ReadTekkenTokenizer(std::string_view text) {
  return ReadTekkenImpl(text, true);
}

std::expected<TekkenAssets, Error> ReadTekkenMetadata(std::string_view text) {
  return ReadTekkenImpl(text, false);
}

}  // namespace llmp::tokenizer
