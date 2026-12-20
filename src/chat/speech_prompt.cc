// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "chat/speech_prompt.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <format>
#include <optional>
#include <utility>

#include "base/json.h"

namespace llmp::chat {
namespace {

using Error = std::unexpected<std::string>;
namespace json = base::json;

std::string Lower(std::string_view text) {
  std::string out(text);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

// A member of `object` along `path` (one key a step).
std::optional<json::Value> At(json::Value object, std::initializer_list<std::string_view> path) {
  std::optional<json::Value> at = object;
  for (const auto key : path) {
    if (!at || !at->is_object()) return std::nullopt;
    at = at->find(key);
  }
  return at;
}
std::expected<std::int64_t, std::string> Integer(json::Value root,
                                                 std::initializer_list<std::string_view> path,
                                                 std::string_view name, std::int64_t least,
                                                 std::int64_t below) {
  const auto value = At(root, path);
  const auto v = value ? value->int64() : std::nullopt;
  if (!v) return Error(std::format("config.json's {} is not an integer", name));
  if (*v < least || *v >= below)
    return Error(std::format("config.json's {} ({}) is outside [{}, {})", name, *v, least, below));
  return *v;
}
const Qwen3TtsControls::Named* Find(std::span<const Qwen3TtsControls::Named> names,
                                    std::string_view name) {
  const auto it = std::ranges::lower_bound(names, name, {}, &Qwen3TtsControls::Named::name);
  return it != names.end() && it->name == name ? &*it : nullptr;
}

}  // namespace

std::expected<Qwen3TtsControls, std::string> ReadQwen3TtsControls(std::string_view config_json) {
  auto document = json::Parse(config_json);
  if (!document) return Error("config.json: " + document.error().ToString());
  const json::Value root = document->root();
  Qwen3TtsControls out;
  // The tables' rows first: every ID below is checked against its table.
  constexpr std::int64_t kRowsBound = std::int64_t{1} << 24;  // embedding.sum's F32 IDs
  const auto codec_rows =
      Integer(root, {"talker_config", "vocab_size"}, "talker_config.vocab_size", 1, kRowsBound);
  const auto text_rows = Integer(root, {"talker_config", "text_vocab_size"},
                                 "talker_config.text_vocab_size", 1, kRowsBound);
  const auto groups =
      Integer(root, {"talker_config", "num_code_groups"}, "talker_config.num_code_groups", 2, 1025);
  for (const auto* v : {&codec_rows, &text_rows, &groups})
    if (!*v) return Error(v->error());
  out.codec_rows = static_cast<std::uint32_t>(*codec_rows);
  out.text_rows = static_cast<std::uint32_t>(*text_rows);
  out.groups = static_cast<std::uint32_t>(*groups);
  const auto codec = [&](std::string_view key,
                         std::int32_t& into) -> std::expected<void, std::string> {
    auto v =
        Integer(root, {"talker_config", key}, std::format("talker_config.{}", key), 0, *codec_rows);
    if (!v) return Error(v.error());
    into = static_cast<std::int32_t>(*v);
    return {};
  };
  const auto text = [&](std::string_view key,
                        std::int32_t& into) -> std::expected<void, std::string> {
    auto v = Integer(root, {key}, key, 0, *text_rows);
    if (!v) return Error(v.error());
    into = static_cast<std::int32_t>(*v);
    return {};
  };
  for (const auto& [key, into] : std::array<std::pair<std::string_view, std::int32_t*>, 7>{
           {{"codec_pad_id", &out.codec_pad},
            {"codec_bos_id", &out.codec_bos},
            {"codec_eos_token_id", &out.codec_eos},
            {"codec_think_id", &out.codec_think},
            {"codec_nothink_id", &out.codec_nothink},
            {"codec_think_bos_id", &out.codec_think_bos},
            {"codec_think_eos_id", &out.codec_think_eos}}})
    if (auto ok = codec(key, *into); !ok) return Error(ok.error());
  for (const auto& [key, into] : std::array<std::pair<std::string_view, std::int32_t*>, 6>{
           {{"tts_pad_token_id", &out.tts_pad},
            {"tts_bos_token_id", &out.tts_bos},
            {"tts_eos_token_id", &out.tts_eos},
            {"im_start_token_id", &out.im_start},
            {"im_end_token_id", &out.im_end},
            {"assistant_token_id", &out.assistant}}})
    if (auto ok = text(key, *into); !ok) return Error(ok.error());
  if (const auto size = At(root, {"tts_model_size"}); size && size->is_string())
    out.instruct = size->string() != "0b6";
  if (const auto mtype = At(root, {"tts_model_type"}); mtype && mtype->is_string())
    out.model_type = Lower(mtype->string());
  // The languages' and speakers' codes: objects of integers.
  const auto named =
      [&](std::string_view key,
          std::vector<Qwen3TtsControls::Named>& into) -> std::expected<void, std::string> {
    const auto object = At(root, {"talker_config", key});
    if (!object || !object->is_object())
      return Error(std::format("config.json's talker_config.{} is not an object", key));
    for (std::size_t i = 0; i < object->size(); ++i) {
      const auto v = object->member(i).int64();
      if (!v || *v < 0 || *v >= *codec_rows)
        return Error(std::format("config.json's talker_config.{}.{} is not a codec code", key,
                                 object->key(i)));
      into.push_back({.name = Lower(object->key(i)), .code = static_cast<std::int32_t>(*v)});
    }
    std::ranges::sort(into, {}, &Qwen3TtsControls::Named::name);
    if (std::ranges::adjacent_find(into, {}, &Qwen3TtsControls::Named::name) != into.end())
      return Error(std::format("config.json's talker_config.{} repeats a name", key));
    return {};
  };
  if (auto ok = named("codec_language_id", out.languages); !ok) return Error(ok.error());
  if (auto ok = named("spk_id", out.speakers); !ok) return Error(ok.error());
  // Each speaker's dialect: false, or a language's name (absent: none, as a
  // Base or VoiceDesign checkpoint's empty map).
  if (const auto dialects = At(root, {"talker_config", "spk_is_dialect"}); dialects) {
    if (!dialects->is_object())
      return Error("config.json's talker_config.spk_is_dialect is not an object");
    for (std::size_t i = 0; i < dialects->size(); ++i) {
      const auto value = dialects->member(i);
      const std::string name = Lower(dialects->key(i));
      if (value.kind() == json::Kind::kFalse) continue;
      const auto* language =
          value.is_string() ? Find(out.languages, Lower(value.string())) : nullptr;
      const auto speaker =
          std::ranges::lower_bound(out.speakers, name, {}, &Qwen3TtsControls::Named::name);
      if (language == nullptr || speaker == out.speakers.end() || speaker->name != name)
        return Error(std::format(
            "config.json's talker_config.spk_is_dialect.{} names no speaker's language", name));
      speaker->dialect = language->code;
    }
  }
  return out;
}

std::expected<SpeechPrompt, std::string> BuildQwen3TtsPrompt(const Qwen3TtsControls& controls,
                                                             const SpeechPromptRequest& request) {
  const auto ids = request.assistant;
  // The role (3), at least one text token and the closing turn (5).
  if (ids.size() < 9 || ids[0] != controls.im_start || ids[1] != controls.assistant ||
      ids[ids.size() - 5] != controls.im_end || ids[ids.size() - 3] != controls.im_start ||
      ids[ids.size() - 2] != controls.assistant)
    return Error(
        "a speech prompt is <|im_start|>assistant\\n, at least one text token, then "
        "<|im_end|>\\n<|im_start|>assistant\\n");
  if (!request.instruct.empty() && !controls.instruct)
    return Error("this checkpoint takes no instruction (upstream's 0.6B models ignore one)");
  for (const auto id : request.instruct)
    if (id < 0 || std::cmp_greater_equal(id, controls.text_rows))
      return Error("an instruction token is outside the text table");
  for (const auto id : ids)
    if (id < 0 || std::cmp_greater_equal(id, controls.text_rows))
      return Error("a text token is outside the text table");
  const std::string language = Lower(request.language);
  const std::string speaker_name = Lower(request.speaker);
  std::optional<std::int32_t> language_code;
  if (language != "auto") {
    const auto* found = Find(controls.languages, language);
    if (found == nullptr || language.contains("dialect"))
      return Error(std::format("the language '{}' is not the model's", language));
    language_code = found->code;
  }
  const Qwen3TtsControls::Named* speaker = nullptr;
  if (!request.cloned_speaker && !speaker_name.empty()) {
    speaker = Find(controls.speakers, speaker_name);
    if (speaker == nullptr)
      return Error(std::format("the voice '{}' is not the model's", speaker_name));
    // A dialect speaker speaks its dialect for Chinese or an automatic language.
    if ((language == "chinese" || language == "auto") && speaker->dialect >= 0)
      language_code = speaker->dialect;
  }
  SpeechPrompt out;
  const std::size_t width = std::size_t{controls.groups} + 1;
  const auto row = [&](std::int32_t code, std::int32_t text, std::int32_t token) {
    out.side.push_back(code);
    out.side.insert(out.side.end(), controls.groups - 1, -1);
    out.side.push_back(text);
    out.tokens.push_back(token);
  };
  for (const auto id : request.instruct) row(-1, id, controls.codec_pad);
  for (std::size_t i = 0; i < 3; ++i) row(-1, ids[i], controls.codec_pad);
  std::vector<std::int32_t> codec;
  if (language_code)
    codec = {controls.codec_think, controls.codec_think_bos, *language_code,
             controls.codec_think_eos};
  else
    codec = {controls.codec_nothink, controls.codec_think_bos, controls.codec_think_eos};
  std::optional<std::size_t> cloned_idx;
  if (request.cloned_speaker) {
    cloned_idx = codec.size();
    codec.push_back(-1);  // embedding.sum adds 0; speaker embedding is added via PromptMedia
  } else if (speaker != nullptr) {
    codec.push_back(speaker->code);
  }
  codec.push_back(controls.codec_pad);
  for (std::size_t i = 0; i < codec.size(); ++i) {
    if (cloned_idx && i == *cloned_idx)
      out.speaker_row = static_cast<std::uint32_t>(out.tokens.size());
    row(codec[i], i + 1 < codec.size() ? controls.tts_pad : controls.tts_bos,
        codec[i] >= 0 ? codec[i] : controls.codec_pad);
  }
  row(controls.codec_bos, ids[3], controls.codec_bos);
  out.trailing.assign(ids.begin() + 4, ids.end() - 5);
  out.trailing.push_back(controls.tts_eos);
  if (out.side.size() != out.tokens.size() * width) return Error("a speech prompt's rows differ");
  return out;
}

std::vector<std::int32_t> Qwen3TtsFrameRow(const Qwen3TtsControls& controls,
                                           std::span<const std::int32_t> codes,
                                           std::span<const std::int32_t> trailing,
                                           std::size_t frame) {
  std::vector<std::int32_t> out(codes.begin(), codes.end());
  out.push_back(frame < trailing.size() ? trailing[frame] : controls.tts_pad);
  return out;
}

}  // namespace llmp::chat
