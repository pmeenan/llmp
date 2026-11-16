// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "tokenizer/gguf.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/gguf.h"
#include "tokenizer/error.h"
#include "tokenizer/pretokenize.h"
#include "tokenizer/tokenizer.h"

namespace llmp::tokenizer {
namespace {

namespace gg = base::gguf;
using Type = gg::Type;

std::unexpected<Error> Fail(Rule rule, std::string_view reason, std::uint64_t item = kNoItem) {
  return std::unexpected(Error{rule, reason, item});
}

std::uint64_t LittleEndian(std::span<const std::byte> bytes) {
  std::uint64_t value = 0;
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    value |= static_cast<std::uint64_t>(std::to_integer<std::uint8_t>(bytes[i])) << (8U * i);
  }
  return value;
}

// A value the tokenizer uses: views into the bytes.
struct Value {
  std::uint32_t type = 0;
  std::uint32_t element_type = 0;  // arrays
  std::uint64_t scalar = 0;        // integers and bools
  // Explicit `{}` keeps the designated initializer in ValueOf free of
  // -Wmissing-designated-field-initializers.
  std::string_view string{};                // NOLINT(readability-redundant-member-init)
  std::vector<std::string_view> strings{};  // NOLINT(readability-redundant-member-init)
  std::vector<float> floats{};              // NOLINT(readability-redundant-member-init)
  std::vector<std::int32_t> ints{};         // NOLINT(readability-redundant-member-init)
};

// A wanted key's value, its strings and arrays within the caps.
std::expected<Value, Error> ValueOf(const gg::KeyValue& kv) {
  Value v{.type = static_cast<std::uint32_t>(kv.type)};
  if (gg::ScalarBytes(kv.type) != 0) {
    v.scalar = gg::ScalarBits(kv);
    return v;
  }
  if (kv.type == Type::kString) {
    if (kv.payload.size() > kMaxGgufString) {
      return Fail(Rule::kBounds, "string longer than the cap", kv.offset);
    }
    v.string = gg::String(kv);
    return v;
  }
  if (kv.count > kMaxGgufArray) {
    return Fail(Rule::kBounds, "array longer than the cap", kv.offset);
  }
  v.element_type = static_cast<std::uint32_t>(kv.element);
  const auto count = static_cast<std::size_t>(kv.count);
  if (kv.element == Type::kString) {
    v.strings.reserve(count);
    bool long_string = false;
    gg::ForEachString(kv, [&](std::string_view s) {
      long_string = long_string || s.size() > kMaxGgufString;
      v.strings.push_back(s);
    });
    if (long_string) {
      return Fail(Rule::kBounds, "string longer than the cap", kv.offset);
    }
  } else if (kv.element == Type::kF32) {
    v.floats.reserve(count);
    for (std::uint64_t i = 0; i < kv.count; ++i) {
      v.floats.push_back(std::bit_cast<float>(static_cast<std::uint32_t>(gg::ElementBits(kv, i))));
    }
  } else if (kv.element == Type::kI32) {
    v.ints.reserve(count);
    for (std::uint64_t i = 0; i < kv.count; ++i) {
      v.ints.push_back(
          static_cast<std::int32_t>(static_cast<std::uint32_t>(gg::ElementBits(kv, i))));
    }
  }
  return v;
}

// The keys the reader uses; every other key is skipped unread.
bool Wanted(std::string_view key) {
  static constexpr std::array<std::string_view, 15> kKeys = {
      "general.architecture",
      "general.name",
      "tokenizer.ggml.scores",
      "tokenizer.ggml.model",
      "tokenizer.ggml.pre",
      "tokenizer.ggml.tokens",
      "tokenizer.ggml.token_type",
      "tokenizer.ggml.merges",
      "tokenizer.ggml.bos_token_id",
      "tokenizer.ggml.eos_token_id",
      "tokenizer.ggml.add_bos_token",
      "tokenizer.ggml.add_eos_token",
      "tokenizer.ggml.add_space_prefix",
      "tokenizer.ggml.remove_extra_whitespaces",
      "tokenizer.chat_template",
  };
  return std::ranges::find(kKeys, key) != kKeys.end();
}

}  // namespace

std::expected<GgufTokenizer, Error> ReadGgufTokenizer(std::span<const std::byte> bytes) {
  // The fixed header first, for this reader's own refusals.
  if (bytes.size() < 4) {
    return Fail(Rule::kFormat, "truncated", 0);
  }
  if (LittleEndian(bytes.first(4)) != gg::kMagic) {
    return Fail(Rule::kFormat, "not a GGUF file", 0);
  }
  if (bytes.size() < 8) {
    return Fail(Rule::kFormat, "truncated", 4);
  }
  const std::uint64_t version = LittleEndian(bytes.subspan(4, 4));
  if (version != 2 && version != 3) {
    return Fail(Rule::kUnsupported, "GGUF version", version);
  }
  if (bytes.size() < 24) {
    return Fail(Rule::kFormat, "truncated", 8);
  }
  if (const std::uint64_t keys = LittleEndian(bytes.subspan(16, 8)); keys > kMaxGgufKeys) {
    return Fail(Rule::kBounds, "more keys than the cap", keys);
  }
  // The metadata only (the bytes may stop before the tensor infos). A
  // string nothing reads needs no cap beyond the bytes it spans (some GGUFs
  // embed large documents under other keys); any array is held to the
  // array cap, before the bytes it would need are checked.
  constexpr auto kAny = std::numeric_limits<std::uint64_t>::max();
  const auto header = gg::ParseMetadata(bytes, {.max_keys = kMaxGgufKeys,
                                                .max_tensors = kAny,
                                                .max_key_bytes = kMaxGgufString,
                                                .max_string_bytes = kAny,
                                                .max_array_elements = kMaxGgufArray});
  if (!header) {
    const gg::Error& e = header.error();
    switch (e.fault) {
      case gg::Fault::kTruncated:
        return Fail(Rule::kFormat, "truncated", e.offset);
      case gg::Fault::kDuplicate:
        return Fail(Rule::kFormat, "a key repeats", e.offset);
      case gg::Fault::kBounds:
        return Fail(Rule::kBounds, e.reason, e.offset);
      case gg::Fault::kMalformed:
      case gg::Fault::kName:
        break;
    }
    return Fail(Rule::kFormat, e.reason, e.offset);
  }
  std::vector<std::pair<std::string_view, Value>> values;
  for (const gg::KeyValue& kv : header->metadata) {
    if (!Wanted(kv.key)) {
      continue;
    }
    auto v = ValueOf(kv);
    if (!v) {
      return std::unexpected(v.error());
    }
    values.emplace_back(kv.key, std::move(*v));
  }

  auto find = [&](std::string_view key) -> const Value* {
    for (const auto& [k, v] : values) {
      if (k == key) {
        return &v;
      }
    }
    return nullptr;
  };
  // A string key into *value; whether it was present.
  auto string_key = [&](std::string_view key, std::string* value) -> std::expected<bool, Error> {
    const Value* v = find(key);
    if (v == nullptr) {
      return false;
    }
    if (v->type != static_cast<std::uint32_t>(Type::kString)) {
      return Fail(Rule::kFormat, "a tokenizer key has the wrong type");
    }
    *value = std::string(v->string);
    return true;
  };

  GgufTokenizer out;
  std::string model;
  auto has_architecture = string_key("general.architecture", &out.architecture);
  auto has_model = has_architecture ? string_key("tokenizer.ggml.model", &model) : has_architecture;
  auto has_pre = has_model ? string_key("tokenizer.ggml.pre", &out.pre) : has_model;
  auto has_template = has_pre ? string_key("tokenizer.chat_template", &out.chat_template) : has_pre;
  if (!has_template) {
    return std::unexpected(has_template.error());
  }
  if (!*has_model) {
    return Fail(Rule::kFormat, "tokenizer model missing");
  }
  out.has_chat_template = *has_template;
  if (model != "gpt2" && model != "gemma4" && model != "llama") {
    return Fail(Rule::kUnsupported, "tokenizer model other than gpt2, gemma4 or llama");
  }
  const bool spm = model == "llama";
  if (spm) {
    if (*has_pre && out.pre != "default") {
      return Fail(Rule::kUnsupported, "SentencePiece pre-tokenizer");
    }
    out.pre = "default";
    out.spec.pre_tokenizer = PreTokenizer::kSentencePiece;
  } else if (model == "gemma4") {
    if (*has_pre && out.pre != "gemma4") {
      return Fail(Rule::kUnsupported, "Gemma4 pre-tokenizer");
    }
    out.pre = "gemma4";
    out.spec.pre_tokenizer = PreTokenizer::kRawBpe;
  } else {
    // The locked BPE reader explicitly maps missing/empty pre to its own
    // four-stage default, distinct from GPT-2 and SentencePiece.
    if (!*has_pre || out.pre.empty()) out.pre = "default";
    auto preset = ReadPreTokenizerPreset(out.pre);
    if (!preset) return std::unexpected(preset.error());
    out.spec.pre_tokenizer = PreTokenizer::kByteBpe;
    out.spec.split_expressions = std::move(preset->expressions);
    out.spec.split_dialect = preset->dialect;
    out.spec.ignore_merges = preset->ignore_merges;
    out.spec.add_bos = preset->add_bos;
  }
  out.spec.normalization = Normalization::kNone;

  const Value* tokens = find("tokenizer.ggml.tokens");
  const Value* types = find("tokenizer.ggml.token_type");
  const Value* merges = find("tokenizer.ggml.merges");
  const Value* scores = find("tokenizer.ggml.scores");
  if (tokens == nullptr || types == nullptr || (spm ? scores == nullptr : merges == nullptr)) {
    return Fail(Rule::kFormat, "tokens, token types or merges missing");
  }
  const auto kString = static_cast<std::uint32_t>(Type::kString);
  const auto kArray = static_cast<std::uint32_t>(Type::kArray);
  if (tokens->type != kArray || tokens->element_type != kString || types->type != kArray ||
      types->element_type != static_cast<std::uint32_t>(Type::kI32) ||
      (spm ? scores->type != kArray ||
                 scores->element_type != static_cast<std::uint32_t>(Type::kF32)
           : merges->type != kArray || merges->element_type != kString)) {
    return Fail(Rule::kFormat, "tokens, token types or merges have the wrong type");
  }
  if (types->ints.size() != tokens->strings.size()) {
    return Fail(Rule::kVocabulary, "token types and tokens differ in number", types->ints.size());
  }
  const std::size_t n = tokens->strings.size();
  if (spm) {
    if (scores->floats.size() != n) {
      return Fail(Rule::kVocabulary, "token scores and tokens differ in number");
    }
    if (merges != nullptr) {
      return Fail(Rule::kUnsupported, "SentencePiece uses scores rather than a merge list");
    }
    if (std::ranges::any_of(scores->floats, [](float score) { return !std::isfinite(score); })) {
      return Fail(Rule::kVocabulary, "nonfinite SentencePiece token score");
    }
    out.spec.scores = scores->floats;
  }
  out.spec.tokens.reserve(n);
  out.spec.kinds.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    out.spec.tokens.emplace_back(tokens->strings[i]);
    switch (types->ints[i]) {
      case 1:
        out.spec.kinds.push_back(TokenKind::kNormal);
        break;
      case 2:
        if (!spm) {
          return Fail(Rule::kUnsupported, "unknown token in a BPE vocabulary", i);
        }
        [[fallthrough]];
      case 3:
        out.spec.kinds.push_back(TokenKind::kControl);
        break;
      case 4:
        out.spec.kinds.push_back(TokenKind::kUserDefined);
        break;
      case 5:
        out.spec.kinds.push_back(TokenKind::kUnused);
        break;
      case 6:
        if (model == "gemma4" || spm) {
          out.spec.kinds.push_back(TokenKind::kByte);
          break;
        }
        [[fallthrough]];
      default:  // 2 unknown (SPM vocabularies), 0 undefined
        return Fail(Rule::kUnsupported, "token type", i);
    }
  }
  if (merges != nullptr) {
    out.spec.merges.reserve(merges->strings.size());
    for (std::size_t i = 0; i < merges->strings.size(); ++i) {
      const std::string_view m = merges->strings[i];
      const std::size_t space = m.find(' ');
      if (space == 0 || space == std::string_view::npos || space + 1 == m.size() ||
          m.find(' ', space + 1) != std::string_view::npos) {
        return Fail(Rule::kVocabulary, "a merge is not two tokens separated by one space", i);
      }
      out.spec.merges.emplace_back(std::string(m.substr(0, space)),
                                   std::string(m.substr(space + 1)));
    }
  }
  auto id_key = [&](std::string_view key) -> std::expected<std::optional<TokenId>, Error> {
    const Value* v = find(key);
    if (v == nullptr) {
      return std::optional<TokenId>{};
    }
    if (v->type != static_cast<std::uint32_t>(Type::kU32)) {
      return Fail(Rule::kFormat, "a token ID key has the wrong type");
    }
    if (v->scalar >= n) {
      return Fail(Rule::kVocabulary, "a special token ID outside the vocabulary", v->scalar);
    }
    return std::optional<TokenId>{static_cast<TokenId>(v->scalar)};
  };
  auto bool_key = [&](std::string_view key) -> std::expected<std::optional<bool>, Error> {
    const Value* v = find(key);
    if (v == nullptr) {
      return std::optional<bool>{};
    }
    if (v->type != static_cast<std::uint32_t>(Type::kBool) || v->scalar > 1) {
      return Fail(Rule::kFormat, "a flag key has the wrong type");
    }
    return std::optional<bool>{v->scalar == 1};
  };
  auto bos = id_key("tokenizer.ggml.bos_token_id");
  auto eos = bos ? id_key("tokenizer.ggml.eos_token_id") : bos;
  if (!eos) {
    return std::unexpected(eos.error());
  }
  out.spec.bos = *bos;
  out.spec.eos = *eos;
  auto add_bos = bool_key("tokenizer.ggml.add_bos_token");
  auto add_eos = add_bos ? bool_key("tokenizer.ggml.add_eos_token") : add_bos;
  auto prefix = add_eos ? bool_key("tokenizer.ggml.add_space_prefix") : add_eos;
  auto spaces = prefix ? bool_key("tokenizer.ggml.remove_extra_whitespaces") : prefix;
  if (!spaces) {
    return std::unexpected(spaces.error());
  }
  out.spec.add_bos = add_bos->value_or(spm || out.spec.add_bos);
  out.spec.add_eos = add_eos->value_or(false);
  out.spec.add_space_prefix = spm && prefix->value_or(true);
  if ((!spm && prefix->value_or(false)) || spaces->value_or(false)) {
    return Fail(Rule::kUnsupported, "space prefix or whitespace removal");
  }
  if (spm) {
    // Pinned llama.cpp overrides these EOG spellings to control before
    // partitioning, even when their original GGUF token type is user-defined.
    static constexpr auto eog = std::to_array<std::string_view>({"<|eot_id|>",
                                                                 "<|im_end|>",
                                                                 "<|end|>",
                                                                 "<|return|>",
                                                                 "<|call|>",
                                                                 "<|flush|>",
                                                                 "<|calls|>",
                                                                 "<end_of_turn>",
                                                                 "<|endoftext|>",
                                                                 "</s>",
                                                                 "<|eom_id|>",
                                                                 "<EOT>",
                                                                 "_<EOT>",
                                                                 "[EOT]",
                                                                 "[EOS]",
                                                                 "<|end_of_text|>",
                                                                 "<end_of_utterance>",
                                                                 "<eos>",
                                                                 "<turn|>",
                                                                 "<|tool_response>",
                                                                 "<｜end▁of▁sentence｜>",
                                                                 "[e~["});
    for (std::size_t i = 0; i < n; ++i) {
      if (std::ranges::find(eog, out.spec.tokens[i]) != std::end(eog) &&
          out.spec.kinds[i] != TokenKind::kUnused) {
        out.spec.kinds[i] = TokenKind::kControl;
      }
    }
    std::string name;
    if (auto present = string_key("general.name", &name); !present) {
      return std::unexpected(present.error());
    }
    for (char& c : name) {
      if (c >= 'A' && c <= 'Z') {
        c = static_cast<char>(c + ('a' - 'A'));
      }
    }
    if (name.contains("phi-3") || name.contains("phi3")) {
      out.spec.rstrip.resize(n);
      for (std::size_t i = 0; i < n; ++i) {
        const auto& token = out.spec.tokens[i];
        out.spec.rstrip[i] = (out.spec.kinds[i] == TokenKind::kControl ||
                              out.spec.kinds[i] == TokenKind::kUserDefined) &&
                             token != "<unk>" && token != "<s>" && token != "<|endoftext|>";
      }
    }
  }
  return out;
}

}  // namespace llmp::tokenizer
