// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The speech adapter's serving (slice P6a-2g; docs/runtime-serving.md,
// "Speech"): a Qwen3-TTS composition (its talker, code predictor and codec)
// on /v1/audio/speech. Written from qwen-tts 0.1.1's
// Qwen3TTSModel.generate_custom_voice and Qwen3TTSForConditionalGeneration.
// generate: the assistant text's tokens, the streaming prompt, the
// generation defaults of the checkpoint's generation_config.json (the
// signature's when it keeps none), the codec's chunked decode.

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "chat/speech_prompt.h"
#include "runtime/engine_pipeline.h"
#include "runtime/service_request.h"
#include "tokenizer/tokenizer.h"

namespace llmp::runtime {
namespace {

// A 400 of OpenAI's shape: type invalid_request_error, `code` its reason
// (unsupported_parameter, invalid_model_type, ...; empty: null).
api::Error Refusal(std::string message, std::string param, std::string code = {}) {
  api::Error e;
  e.status = 400;
  e.message = std::move(message);
  e.param = std::move(param);
  e.code = std::move(code);
  return e;
}

std::string Lower(std::string_view text) {
  std::string out(text);
  for (auto& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

// upstream's generation defaults: generation_config.json's keys, each
// within its range, else Qwen3TTSForConditionalGeneration.generate's own
// (the same values the archived checkpoints state; max_new_tokens 4096).
struct GenerationDefaults {
  bool sample = true, sub_sample = true;
  float temperature = 0.9F, top_p = 1.0F, sub_temperature = 0.9F, sub_top_p = 1.0F;
  std::uint32_t top_k = 50, sub_top_k = 50;
  float repetition_penalty = 1.05F;
  // generate_custom_voice's hard default when the file states none.
  std::uint32_t max_new_tokens = 2048;
};
std::expected<GenerationDefaults, std::string> ReadGeneration(std::string_view text) {
  GenerationDefaults out;
  if (text.empty()) return out;
  auto document = base::json::Parse(text);
  if (!document || !document->root().is_object())
    return std::unexpected("generation_config.json is not a JSON object");
  const auto root = document->root();
  const auto flag = [&](std::string_view key, bool& into) -> bool {
    const auto v = root.find(key);
    if (!v) return true;
    if (!v->is_bool()) return false;
    into = v->boolean();
    return true;
  };
  const auto real = [&](std::string_view key, float& into, double low, double high) -> bool {
    const auto v = root.find(key);
    if (!v) return true;
    const auto x = v->float64();
    if (!x || !(*x > low) || *x > high) return false;
    into = static_cast<float>(*x);
    return true;
  };
  const auto count = [&](std::string_view key, std::uint32_t& into, bool positive) -> bool {
    const auto v = root.find(key);
    if (!v) return true;
    const auto x = v->int64();
    if (!x || *x < (positive ? 1 : 0) || *x > std::numeric_limits<std::uint32_t>::max())
      return false;
    into = static_cast<std::uint32_t>(*x);
    return true;
  };
  if (!flag("do_sample", out.sample) || !flag("subtalker_dosample", out.sub_sample) ||
      !real("temperature", out.temperature, 0, 100) ||
      !real("subtalker_temperature", out.sub_temperature, 0, 100) ||
      !real("top_p", out.top_p, 0, 1) || !real("subtalker_top_p", out.sub_top_p, 0, 1) ||
      !count("top_k", out.top_k, false) || !count("subtalker_top_k", out.sub_top_k, false) ||
      !real("repetition_penalty", out.repetition_penalty, 0, 100) ||
      !count("max_new_tokens", out.max_new_tokens, true))
    return std::unexpected("generation_config.json states a key of another type or range");
  return out;
}

}  // namespace

Status EngineSpeech::Setup() {
  serves_ = false;
  if (auto set = EnginePipeline::Setup(); !set) return set;
  const auto refuse = [this](std::string why) -> Status {
    why_not_ = std::move(why);
    return {};  // the pipeline serves nothing on the route; its setup stands
  };
  if (token() == nullptr) return refuse("the composition has no talker (token stage)");
  if (!decodes_frames())
    return refuse("the composition has no code predictor and codec after its talker");
  if (token_config_.empty()) return refuse("the talker's artifact keeps no config.json");
  auto controls = chat::ReadQwen3TtsControls(token_config_);
  if (!controls) return refuse(std::format("the talker's config.json: {}", controls.error()));
  auto generation = ReadGeneration(token_generation_);
  if (!generation) return refuse(generation.error());
  // The waveform's rate: the codec checkpoint's output_sample_rate (24 kHz
  // for Qwen3-TTS-Tokenizer-12Hz), never assumed.
  if (codec_config_.empty()) return refuse("the codec's artifact keeps no config.json");
  {
    auto codec = base::json::Parse(codec_config_);
    if (!codec || !codec->root().is_object())
      return refuse("the codec's config.json is not a JSON object");
    const auto rate = codec->root().find("output_sample_rate");
    const auto hz = rate ? rate->int64() : std::nullopt;
    if (!hz || *hz < 1 || *hz > 384000)
      return refuse("the codec's config.json states no output_sample_rate in (0, 384000]");
    sample_rate_ = static_cast<std::uint32_t>(*hz);
  }
  controls_ = std::move(*controls);
  const auto& c = *controls_;
  if (c.codec_rows < 1024 || token()->logit_width() != c.codec_rows)
    return refuse("the talker's head is not its codec table's codes");
  rules_ = {};
  rules_.groups = c.groups;
  rules_.eos = c.codec_eos;
  rules_.min_frames = 2;  // upstream's min_new_tokens
  // upstream's suppress_tokens: the codec table's last 1024 codes (its
  // control codes), but EOS.
  rules_.suppress_first = static_cast<std::int32_t>(c.codec_rows) - 1024;
  rules_.suppress_end = static_cast<std::int32_t>(c.codec_rows);
  rules_.row = [controls = c](std::span<const std::int32_t> codes,
                              std::span<const std::int32_t> trailing, std::size_t frame) {
    return chat::Qwen3TtsFrameRow(controls, codes, trailing, frame);
  };
  defaults_ = {};
  // Each side's stated parameters, whether or not it samples by default: a
  // request that asks to sample starts from them (top-k 50, not none).
  stated_code0_ = execution::SamplingParams{.temperature = generation->temperature,
                                            .top_k = generation->top_k,
                                            .top_p = generation->top_p};
  stated_codes_ = execution::SamplingParams{.temperature = generation->sub_temperature,
                                            .top_k = generation->sub_top_k,
                                            .top_p = generation->sub_top_p};
  if (generation->sample) defaults_.code0 = stated_code0_;
  if (generation->sub_sample) defaults_.codes = stated_codes_;
  defaults_.repetition_penalty = generation->repetition_penalty;
  max_new_tokens_ = generation->max_new_tokens;
  serves_ = true;
  why_not_.clear();
  return {};
}

std::vector<std::string> EngineSpeech::speakers() const {
  std::vector<std::string> out;
  if (controls_)
    for (const auto& s : controls_->speakers) out.push_back(s.name);
  return out;
}

std::expected<FrameInput, api::Error> EngineSpeech::Prepare(
    const api::AudioSpeechRequest& request) const {
  if (!serves_ || !controls_)
    return std::unexpected(
        Refusal(std::format("model '{}' does not serve speech synthesis: {}", name(), why_not_),
                "model", "invalid_model_type"));
  const auto& c = *controls_;
  // upstream has no rate control and generates whole waveforms: refused,
  // never ignored.
  if (request.speed != 1.0F)
    return std::unexpected(
        Refusal(std::format("model '{}' synthesizes at its own rate only (speed 1)", name()),
                "speed", "unsupported_parameter"));
  if (request.stream)
    return std::unexpected(
        Refusal(std::format("model '{}' returns its waveform whole (stream false)", name()),
                "stream", "unsupported_parameter"));
  const std::string speaker = Lower(request.voice);
  if (std::ranges::none_of(c.speakers, [&](const auto& s) { return s.name == speaker; })) {
    std::string names;
    for (const auto& s : c.speakers) names += (names.empty() ? "" : ", ") + s.name;
    return std::unexpected(
        Refusal(std::format("voice '{}' is not one of model '{}''s speakers ({})", request.voice,
                            name(), names),
                "voice"));
  }
  const auto* talker = token();
  const auto& tokenizer = talker->tokenizer();
  // upstream's _build_assistant_text and _build_instruct_text, their
  // control tokens marked (a control token's text inside the request's
  // stays text).
  const auto encode = [&](std::string_view head, std::string_view text, std::string_view tail,
                          std::span<const std::size_t> marks,
                          std::vector<std::int32_t>& out) -> std::expected<void, api::Error> {
    std::string rendered;
    rendered.reserve(head.size() + text.size() + tail.size());
    rendered.append(head).append(text).append(tail);
    std::vector<tokenizer::SpecialSpan> spans;
    // marks: offsets into head (then into tail, past head and text) of
    // `<|im_start|>` / `<|im_end|>`.
    for (std::size_t k = 0; k + 1 < marks.size(); k += 2) spans.push_back({marks[k], marks[k + 1]});
    std::vector<tokenizer::TokenId> ids;
    if (auto done = tokenizer.EncodeMarked(rendered, spans, {}, ids); !done)
      return std::unexpected(
          Refusal(std::format("the text does not tokenize: {}", done.error().ToString()), "input"));
    out.assign(ids.begin(), ids.end());
    return {};
  };
  constexpr std::string_view kStart = "<|im_start|>", kEnd = "<|im_end|>";
  std::vector<std::int32_t> assistant, instruct;
  {
    const std::string_view head = "<|im_start|>assistant\n";
    const std::string_view tail = "<|im_end|>\n<|im_start|>assistant\n";
    const std::size_t at = head.size() + request.input.size();
    const std::array<std::size_t, 6> marks{0,           kStart.size(),        at,
                                           kEnd.size(), at + kEnd.size() + 1, kStart.size()};
    if (auto done = encode(head, request.input, tail, marks, assistant); !done)
      return std::unexpected(done.error());
  }
  if (request.instructions && !request.instructions->empty()) {
    const std::string_view head = "<|im_start|>user\n";
    const std::string_view tail = "<|im_end|>\n";
    const std::size_t at = head.size() + request.instructions->size();
    const std::array<std::size_t, 4> marks{0, kStart.size(), at, kEnd.size()};
    if (auto done = encode(head, *request.instructions, tail, marks, instruct); !done) {
      auto e = done.error();
      e.param = "instructions";
      return std::unexpected(std::move(e));
    }
  }
  const std::string language = request.language ? Lower(*request.language) : "auto";
  auto prompt = chat::BuildQwen3TtsPrompt(
      c, {.assistant = assistant, .instruct = instruct, .speaker = speaker, .language = language});
  if (!prompt) {
    const auto& why = prompt.error();
    const std::string param = why.contains("instruct")                              ? "instructions"
                              : why.contains("language") || why.contains("dialect") ? "language"
                                                                                    : "input";
    return std::unexpected(Refusal(why, param));
  }
  FrameInput in;
  in.tokens = std::move(prompt->tokens);
  in.side = std::move(prompt->side);
  in.trailing = std::move(prompt->trailing);
  // upstream's max_new_tokens less one (its last code 0 gets no codes),
  // within the talker's context (the prompt and a row a frame).
  const std::uint64_t context = talker->usable_context();
  if (in.tokens.size() + 1 > context)
    return std::unexpected(
        Refusal(std::format("the text's prompt is {} rows, past the talker's context of {}",
                            in.tokens.size(), context),
                "input", "context_length_exceeded"));
  in.max_frames = static_cast<std::uint32_t>(std::min<std::uint64_t>(
      max_new_tokens_ > 1 ? max_new_tokens_ - 1 : 1, context - in.tokens.size()));
  in.choice = defaults_;
  // A request's sampling overrides apply to every codebook's choice.
  const auto adjust = [&](std::optional<execution::SamplingParams>& p,
                          const execution::SamplingParams& stated) {
    if (request.temperature && *request.temperature == 0.0F) {
      p.reset();
      return;
    }
    if (!p && !request.temperature && !request.top_k && !request.top_p) return;
    if (!p) p = stated;
    if (request.temperature) p->temperature = *request.temperature;
    if (request.top_k) p->top_k = *request.top_k;
    if (request.top_p) p->top_p = *request.top_p;
  };
  adjust(in.choice.code0, stated_code0_);
  adjust(in.choice.codes, stated_codes_);
  if (request.repetition_penalty) in.choice.repetition_penalty = *request.repetition_penalty;
  in.choice.seed = request.seed.value_or(service_detail::RandomSeed());
  return in;
}

std::expected<std::vector<std::vector<float>>, std::string> EngineSpeech::Synthesize(
    std::span<const FrameInput* const> inputs, const std::function<bool()>& go_on) {
  if (!serves_) return std::unexpected(why_not_);
  std::vector<FrameInput> batch;
  batch.reserve(inputs.size());
  for (const auto* input : inputs) batch.push_back(*input);
  auto frames = RunFrames(batch, rules_, go_on);
  if (!frames) return std::unexpected(frames.error());
  return DecodeFrames(*frames, rules_.groups, go_on);
}

}  // namespace llmp::runtime
