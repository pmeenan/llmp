// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Qwen3-TTS's talker prompt from text (slice P6a-2e, chat/speech_prompt.h).
// Unit: the layout over a small config. Models (LLMP_SPEECH_PROMPT_MODELS):
// the archived 0.6B CustomVoice's tokenizer and config.json give every
// prompt row of the four P6a clips exactly as upstream's generate built them
// (the standing truth's rows, tools/reference/qwen3_tts_talker_golden.py
// forced), and each frame's trailing text.

#include "chat/speech_prompt.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "chat/audio.h"

#ifdef LLMP_SPEECH_PROMPT_MODELS
#include "base/json.h"
#include "support/golden.h"
#include "tokenizer/hf.h"
#include "tokenizer/tokenizer.h"
#include "v1_frozen.h"
#endif

namespace {
namespace chat = llmp::chat;

#ifndef LLMP_SPEECH_PROMPT_MODELS
// Groups 4 (rows of 5 IDs), codec rows 100, text rows 1000.
constexpr std::string_view kConfig = R"({
  "assistant_token_id": 7, "im_start_token_id": 5, "im_end_token_id": 6,
  "tts_bos_token_id": 900, "tts_eos_token_id": 901, "tts_pad_token_id": 902,
  "talker_config": {
    "vocab_size": 100, "text_vocab_size": 1000, "num_code_groups": 4,
    "codec_pad_id": 50, "codec_bos_id": 51, "codec_eos_token_id": 52, "codec_think_id": 53,
    "codec_nothink_id": 54, "codec_think_bos_id": 55, "codec_think_eos_id": 56,
    "codec_language_id": {"english": 60, "chinese": 61, "sichuan_dialect": 62},
    "spk_id": {"Aiden": 70, "eric": 71},
    "spk_is_dialect": {"aiden": false, "eric": "sichuan_dialect"}
  }
})";
using V = std::vector<std::int32_t>;
V Row(std::int32_t code, std::int32_t text) { return {code, -1, -1, -1, text}; }
V Rows(std::initializer_list<V> rows) {
  V out;
  for (const auto& r : rows) out.insert(out.end(), r.begin(), r.end());
  return out;
}
// <|im_start|> assistant \n | text 10 11 12 | <|im_end|> \n <|im_start|> assistant \n
const V kAssistant{5, 7, 3, 10, 11, 12, 6, 3, 5, 7, 3};

TEST(SpeechPrompt, ReadsTheControlsAndTheirTables) {
  auto controls = chat::ReadQwen3TtsControls(kConfig);
  ASSERT_TRUE(controls) << controls.error();
  EXPECT_EQ(controls->groups, 4U);
  ASSERT_EQ(controls->speakers.size(), 2U);
  EXPECT_EQ(controls->speakers[0].name, "aiden");  // lowercased, sorted
  EXPECT_EQ(controls->speakers[0].dialect, -1);
  EXPECT_EQ(controls->speakers[1].dialect, 62);
  // An ID past its table, a dialect naming no language, a missing key.
  for (const auto& [from, to] : std::vector<std::pair<std::string, std::string>>{
           {"\"codec_bos_id\": 51", "\"codec_bos_id\": 100"},
           {"\"tts_pad_token_id\": 902", "\"tts_pad_token_id\": 1000"},
           {"\"eric\": 71", "\"eric\": -1"},
           {"\"eric\": \"sichuan_dialect\"", "\"eric\": \"klingon\""},
           {"\"codec_think_id\": 53,", ""}}) {
    std::string bad(kConfig);
    bad.replace(bad.find(from), from.size(), to);
    EXPECT_FALSE(chat::ReadQwen3TtsControls(bad)) << to;
  }
}

TEST(SpeechPrompt, BuildsUpstreamsRowsAndTrailingText) {
  auto controls = chat::ReadQwen3TtsControls(kConfig);
  ASSERT_TRUE(controls) << controls.error();
  auto prompt = chat::BuildQwen3TtsPrompt(
      *controls, {.assistant = kAssistant, .speaker = "AIDEN", .language = "English"});
  ASSERT_TRUE(prompt) << prompt.error();
  EXPECT_EQ(prompt->side,
            Rows({Row(-1, 5), Row(-1, 7), Row(-1, 3), Row(53, 902), Row(55, 902), Row(60, 902),
                  Row(56, 902), Row(70, 902), Row(50, 900), Row(51, 10)}));
  EXPECT_EQ(prompt->tokens, (V{50, 50, 50, 53, 55, 60, 56, 70, 50, 51}));
  EXPECT_EQ(prompt->trailing, (V{11, 12, 901}));
  // A frame's next row: its codes and the frame's text, tts_pad after.
  const V codes{1, 2, 3, 4};
  EXPECT_EQ(chat::Qwen3TtsFrameRow(*controls, codes, prompt->trailing, 2), (V{1, 2, 3, 4, 901}));
  EXPECT_EQ(chat::Qwen3TtsFrameRow(*controls, codes, prompt->trailing, 3), (V{1, 2, 3, 4, 902}));
}

TEST(SpeechPrompt, AutoLanguageDialectsInstructionsAndNoSpeaker) {
  auto controls = chat::ReadQwen3TtsControls(kConfig);
  ASSERT_TRUE(controls) << controls.error();
  // auto without a speaker: nothink, no language row, no speaker row.
  auto plain = chat::BuildQwen3TtsPrompt(*controls, {.assistant = kAssistant});
  ASSERT_TRUE(plain) << plain.error();
  EXPECT_EQ(plain->tokens, (V{50, 50, 50, 54, 55, 56, 50, 51}));
  // A dialect speaker speaks its dialect for Chinese or auto, not English.
  for (const auto& [language, code] :
       std::vector<std::pair<std::string_view, std::int32_t>>{{"chinese", 62}, {"auto", 62}}) {
    auto p = chat::BuildQwen3TtsPrompt(
        *controls, {.assistant = kAssistant, .speaker = "eric", .language = language});
    ASSERT_TRUE(p) << p.error();
    EXPECT_EQ(p->tokens, (V{50, 50, 50, 53, 55, code, 56, 71, 50, 51})) << language;
  }
  auto english = chat::BuildQwen3TtsPrompt(
      *controls, {.assistant = kAssistant, .speaker = "eric", .language = "english"});
  ASSERT_TRUE(english);
  EXPECT_EQ(english->tokens[5], 60);
  // An instruction's tokens are text rows before the role.
  const V instruct{5, 8, 3, 20, 6, 3};
  auto told = chat::BuildQwen3TtsPrompt(*controls, {.assistant = kAssistant, .instruct = instruct});
  ASSERT_TRUE(told);
  EXPECT_EQ(told->tokens.size(), plain->tokens.size() + instruct.size());
  EXPECT_EQ(V(told->side.begin(), told->side.begin() + 5), Row(-1, 5));
  // Refused: no text token, an unknown voice or language, a token past the table.
  const V empty{5, 7, 3, 6, 3, 5, 7, 3};
  EXPECT_FALSE(chat::BuildQwen3TtsPrompt(*controls, {.assistant = empty}));
  EXPECT_FALSE(chat::BuildQwen3TtsPrompt(*controls, {.assistant = kAssistant, .speaker = "bob"}));
  EXPECT_FALSE(
      chat::BuildQwen3TtsPrompt(*controls, {.assistant = kAssistant, .language = "klingon"}));
  // A dialect is a speaker's, not a request language (upstream's
  // _validate_languages); a 0.6B checkpoint takes no instruction.
  EXPECT_FALSE(chat::BuildQwen3TtsPrompt(*controls,
                                         {.assistant = kAssistant, .language = "sichuan_dialect"}));
  std::string small(kConfig);
  small.insert(small.find('{') + 1, R"("tts_model_size": "0b6", )");
  auto small_controls = chat::ReadQwen3TtsControls(small);
  ASSERT_TRUE(small_controls) << small_controls.error();
  EXPECT_FALSE(
      chat::BuildQwen3TtsPrompt(*small_controls, {.assistant = kAssistant, .instruct = instruct}));
  EXPECT_TRUE(chat::BuildQwen3TtsPrompt(*small_controls, {.assistant = kAssistant}));
  V past = kAssistant;
  past[4] = 1000;
  EXPECT_FALSE(chat::BuildQwen3TtsPrompt(*controls, {.assistant = past}));
}
#else
namespace fs = std::filesystem;
std::string ReadBytes(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
std::vector<std::int32_t> Slice(const std::vector<std::int32_t>& v, std::size_t at, std::size_t n) {
  const auto part = std::span(v).subspan(at, n);
  return {part.begin(), part.end()};
}
std::vector<std::int32_t> ReadI32(const fs::path& path) {
  const std::string bytes = ReadBytes(path);
  std::vector<std::int32_t> out(bytes.size() / 4);
  std::memcpy(out.data(), bytes.data(), out.size() * 4);
  return out;
}

TEST(SpeechPromptModels, EveryClipsRowsAreUpstreams) {
  const fs::path checkpoint =
      "/mnt/llm/checkpoints/hf/Qwen/"
      "Qwen3-TTS-12Hz-0.6B-CustomVoice@85e237c12c027371202489a0ec509ded67b5e4b5";
  const fs::path truth = fs::path(llmp::test_support::StandingModelsDir()) / "references" /
                         "m35-p6a" / "runs" / "forced1";
  const fs::path inputs =
      llmp::test_support::golden::DefaultPaths().experiments / "m35-p6a-qwen3-tts" / "inputs";
  ASSERT_TRUE(fs::exists(checkpoint / "config.json")) << checkpoint;
  ASSERT_TRUE(fs::exists(truth / "provenance.json")) << truth;
  auto controls = chat::ReadQwen3TtsControls(ReadBytes(checkpoint / "config.json"));
  ASSERT_TRUE(controls) << controls.error();
  auto spec = llmp::tokenizer::ReadHfSlowTokenizer(ReadBytes(checkpoint / "vocab.json"),
                                                   ReadBytes(checkpoint / "merges.txt"),
                                                   ReadBytes(checkpoint / "tokenizer_config.json"));
  ASSERT_TRUE(spec) << spec.error().ToString();
  auto tokenizer = llmp::tokenizer::Tokenizer::Create(std::move(*spec));
  ASSERT_TRUE(tokenizer) << tokenizer.error().ToString();
  const std::size_t width = controls->groups + 1;
  for (const std::string name : {"tiny", "short", "medium", "long"}) {
    SCOPED_TRACE(name);
    auto clip = llmp::base::json::Parse(ReadBytes(inputs / (name + ".json")));
    ASSERT_TRUE(clip);
    const auto field = [&](std::string_view key) {
      return std::string(clip->root().find(key)->string());
    };
    // upstream's _build_assistant_text, its control tokens marked.
    const std::string start = "<|im_start|>", end = "<|im_end|>";
    const std::string text =
        start + "assistant\n" + field("text") + end + "\n" + start + "assistant\n";
    const std::size_t close = start.size() + 10 + field("text").size();
    const std::vector<llmp::tokenizer::SpecialSpan> spans{
        {0, start.size()}, {close, end.size()}, {close + end.size() + 1, start.size()}};
    std::vector<llmp::tokenizer::TokenId> ids;
    ASSERT_TRUE(tokenizer->EncodeMarked(text, spans, {}, ids));
    const std::vector<std::int32_t> assistant(ids.begin(), ids.end());
    auto prompt = chat::BuildQwen3TtsPrompt(
        *controls,
        {.assistant = assistant, .speaker = field("speaker"), .language = field("language")});
    ASSERT_TRUE(prompt) << prompt.error();
    const auto rows = ReadI32(truth / (name + ".rows.i32"));
    const auto tokens = ReadI32(truth / (name + ".tokens.i32"));
    const auto frames = ReadI32(truth / (name + ".frames.i32"));
    const std::size_t count = frames.size() / controls->groups;
    ASSERT_EQ(rows.size(), tokens.size() * width);
    ASSERT_EQ(tokens.size(), prompt->tokens.size() + count);
    EXPECT_EQ(Slice(rows, 0, prompt->side.size()), prompt->side);
    EXPECT_EQ(Slice(tokens, 0, prompt->tokens.size()), prompt->tokens);
    // Frame f's row: its codes, then the trailing text's f-th token.
    for (std::size_t f = 0; f < count; ++f) {
      const std::span codes(frames.data() + f * controls->groups, controls->groups);
      const auto row = chat::Qwen3TtsFrameRow(*controls, codes, prompt->trailing, f);
      const std::size_t at = (prompt->tokens.size() + f) * width;
      EXPECT_EQ(Slice(rows, at, width), row) << "frame " << f;
    }
  }
}
#endif

TEST(SpeechPrompt, ClonedSpeakerSlotAndVoiceDesign) {
  chat::Qwen3TtsControls c;
  c.groups = 16;
  c.codec_rows = 3072;
  c.text_rows = 151936;
  c.codec_pad = 2148;
  c.codec_bos = 2149;
  c.codec_eos = 2150;
  c.codec_think = 2154;
  c.codec_nothink = 2155;
  c.codec_think_bos = 2156;
  c.codec_think_eos = 2157;
  c.tts_pad = 151671;
  c.tts_bos = 151672;
  c.tts_eos = 151673;
  c.im_start = 151644;
  c.im_end = 151645;
  c.assistant = 77091;
  c.languages = {{"english", 2050, -1}};
  c.model_type = "base";

  const std::vector<std::int32_t> assistant{c.im_start, c.assistant, 198,        9707,        13,
                                            c.im_end,   198,         c.im_start, c.assistant, 198};
  auto cloned = chat::BuildQwen3TtsPrompt(
      c, {.assistant = assistant, .language = "english", .cloned_speaker = true});
  ASSERT_TRUE(cloned.has_value()) << cloned.error();
  ASSERT_TRUE(cloned->speaker_row.has_value());
  // 3 role rows + 4 think/lang rows -> speaker_row == 7.
  EXPECT_EQ(*cloned->speaker_row, 7U);
  const std::size_t width = c.groups + 1;
  const std::size_t base = static_cast<std::size_t>(*cloned->speaker_row) * width;
  EXPECT_EQ(cloned->side[base], -1);
  EXPECT_EQ(cloned->side[base + c.groups], c.tts_pad);

  // VoiceDesign has no speaker row at all.
  c.model_type = "voice_design";
  auto design = chat::BuildQwen3TtsPrompt(c, {.assistant = assistant, .language = "english"});
  ASSERT_TRUE(design.has_value()) << design.error();
  EXPECT_FALSE(design->speaker_row.has_value());
  EXPECT_EQ(design->tokens.size() + 1, cloned->tokens.size());
}

TEST(SpeechPrompt, SlaneyMagnitudeLogMel) {
  chat::MelSpec spec;
  spec.rate = 24000;
  spec.bins = 128;
  spec.frame = 1024;
  spec.hop = 256;
  spec.fft = 1024;
  spec.min_hz = 0.0;
  spec.max_hz = 12000.0;
  spec.mel_floor = 1e-5;
  spec.window = 0;
  spec.style = chat::MelStyle::kSlaneyMagnitude;

  ASSERT_TRUE(chat::ValidateMelSpec(spec).has_value());
  // 24000 samples -> 24000 / 256 = 93 frames.
  EXPECT_EQ(chat::MelFrames(24000, spec), 93U);
  std::vector<float> sine(24000, 0.0F);
  for (std::size_t i = 0; i < sine.size(); ++i)
    sine[i] = static_cast<float>(
        0.5 * std::sin(2.0 * 3.14159265358979323846 * 440.0 * static_cast<double>(i) / 24000.0));
  auto mel = chat::LogMelFeatures(sine, spec);
  ASSERT_TRUE(mel.has_value()) << mel.error();
  EXPECT_EQ(mel->size(), 93U * 128U);
  for (const float v : *mel) {
    ASSERT_TRUE(std::isfinite(v));
    ASSERT_GE(v, static_cast<float>(std::log(1e-5)) - 1e-4F);
  }
  // Too short for reflect padding (384 samples) is refused cleanly.
  std::vector<float> tiny(100, 0.0F);
  EXPECT_FALSE(chat::LogMelFeatures(tiny, spec).has_value());

  // hop > fft must be rejected by ValidateMelSpec and LogMelFeatures (no unsigned underflow).
  chat::MelSpec bad = spec;
  bad.hop = bad.fft + 1;
  EXPECT_FALSE(chat::ValidateMelSpec(bad).has_value());
  EXPECT_FALSE(chat::LogMelFeatures(sine, bad).has_value());
}

}  // namespace
