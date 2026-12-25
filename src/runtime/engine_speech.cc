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
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "chat/audio.h"
#include "chat/kokoro_g2p.h"
#include "chat/speech_prompt.h"
#include "engine/adaptive_draft.h"
#include "execution/cross_history.h"
#include "execution/history_drafts.h"
#include "execution/sampling.h"
#include "ir/signal.h"
#include "runtime/engine_pipeline.h"
#include "runtime/service_request.h"
#include "runtime/serving_support.h"
#include "runtime/whisper_spec.h"
#include "tokenizer/hf.h"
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
    if (!x || *x < (positive ? 1 : 0) ||
        std::cmp_greater(*x, std::numeric_limits<std::uint32_t>::max()))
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

// Qwen3-TTS ECAPA-TDNN speaker encoder bound to EngineSpeech::voices_ (P6a-Base):
// computes Slaney magnitude log-mel features on the host and runs typed segment 2
// on the active device to produce the speaker embedding.
class Qwen3TtsSpeakerEncoder final : public SpeakerEncoder {
 public:
  Qwen3TtsSpeakerEncoder(EngineSpeech& speech, AudioInput audio, std::string identity,
                         std::uint32_t dim)
      : speech_(speech), audio_(std::move(audio)), identity_(std::move(identity)), dim_(dim) {}
  std::string identity() const override { return identity_; }
  std::uint32_t sample_rate() const override { return audio_.mel.rate; }
  std::uint32_t embedding_dim() const override { return dim_; }
  std::expected<std::vector<float>, std::string> Embed(std::span<const float> pcm) override {
    const std::uint64_t frames = chat::MelFrames(pcm.size(), audio_.mel);
    if (frames == 0) return std::unexpected("reference audio is too short for log-mel features");
    if (frames > audio_.max_frames)
      return std::unexpected(std::format("reference audio ({} mel frames) exceeds max_frames ({})",
                                         frames, audio_.max_frames));
    auto mel = chat::LogMelFeatures(pcm, audio_.mel);
    if (!mel) return std::unexpected(mel.error());
    const std::scoped_lock lock(mutex_);
    return speech_.RunSpeakerEncoder(*mel, static_cast<std::uint32_t>(frames), audio_.mel.bins);
  }

 private:
  EngineSpeech& speech_;
  AudioInput audio_;
  std::string identity_;
  std::uint32_t dim_ = 0;
  std::mutex mutex_;
};

}  // namespace

Status EngineSpeech::Setup() {
  serves_ = false;
  serves_transcription_ = false;
  if (auto set = EnginePipeline::Setup(); !set) return set;
  const auto refuse = [this](std::string why) -> Status {
    why_not_ = std::move(why);
    return {};  // the pipeline serves nothing on the route; its setup stands
  };
  if (token() == nullptr) {
    if (architecture() == "KokoroModel") return SetupKokoro();
    if (audio_input_ && audio_input_->mel.style == chat::MelStyle::kWhisper) return SetupWhisper();
    return refuse("the composition has no talker (token stage)");
  }
  if (architecture() == "BreezeTTSSpeechPipeline") return SetupBreeze();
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
  // Bind the ECAPA-TDNN speaker encoder (typed segment 2) when present in the
  // speech composition (P6a-Base).
  voices_.SetEncoders({});
  ReconcileVoiceCacheCharge();
  if (speaker_audio_input_ && stages().typed.size() >= 3) {
    std::uint32_t enc_dim = 0;
    if (auto doc = base::json::Parse(token_config_); doc && doc->root().is_object()) {
      if (const auto spk = doc->root().find("speaker_encoder_config"); spk && spk->is_object()) {
        if (const auto d = spk->find("enc_dim")) {
          if (const auto v = d->int64(); v && *v > 0 && *v <= 65536) {
            enc_dim = static_cast<std::uint32_t>(*v);
          }
        }
      }
    }
    if (enc_dim == 0)
      return refuse("the talker's config.json states no valid speaker_encoder_config.enc_dim");
    const std::uint64_t embed_bytes = token()->runner().embeds_row_bytes();
    if (embed_bytes != std::uint64_t{enc_dim} * sizeof(float))
      return refuse(
          std::format("speaker encoder dim ({}) does not match talker embedding width ({})",
                      enc_dim, embed_bytes / sizeof(float)));
    auto encoder = std::make_shared<Qwen3TtsSpeakerEncoder>(
        *this, *speaker_audio_input_,
        std::format("qwen3-tts-speaker-ecapa/1:{}", speaker_identity_), enc_dim);
    voices_.SetEncoders(std::move(encoder), {},
                        CloningNeeds{.speaker = true, .codec = false, .transcript = false});
  }
  serves_ = true;
  why_not_.clear();
  return {};
}

std::expected<std::vector<float>, std::string> EngineSpeech::RunSpeakerEncoder(
    std::span<const float> mel_features, std::uint32_t frames, std::uint32_t bins) {
  if (!speaker_audio_input_ || stages().typed.size() < 3)
    return std::unexpected("the speech pipeline has no speaker encoder stage");
  const PipelineOwner owner{
      .rows = frames,
      .staged = std::as_bytes(mel_features),
      .shape = components::SpatialShape{frames, 1, bins, 1},
      .segment = 2,
  };
  auto out = RunSegment(std::span(&owner, 1));
  if (!out) return std::unexpected(out.error());
  if (out->empty()) return std::unexpected("the speaker encoder returned no output");
  return std::move(out->front().values);
}

std::expected<std::vector<float>, std::string> EngineSpeech::RunTextEncoder(
    std::span<const std::int32_t> token_ids, const std::function<bool()>& go_on) {
  if (!breeze_ || stages().typed.size() < 3)
    return std::unexpected("the speech pipeline has no text encoder stage");
  if (token_ids.empty()) return std::unexpected("text encoder requires at least one token");
  const std::size_t width = breeze_->hidden_size;
  const auto t = static_cast<std::uint32_t>(token_ids.size());
  const PipelineOwner owner{
      .rows = t,
      .staged = std::as_bytes(token_ids),
      .shape = components::SpatialShape{1, t, 1, 1},
      .segment = 2,
  };
  auto out = RunSegment(std::span(&owner, 1), go_on);
  if (!out) return std::unexpected(out.error());
  if (out->empty()) return std::unexpected("the text encoder returned no output");
  // Output is WHCN [T, 1, hidden_size, 1] (channel-major: val[pos + T * c]);
  // transpose to row-major [T, hidden_size] for PromptMedia injection.
  const auto& vals = out->front().values;
  if (vals.size() != std::size_t{t} * width)
    return std::unexpected(
        std::format("text encoder output size {} does not match {} x {}", vals.size(), t, width));
  std::vector<float> rows(vals.size());
  for (std::size_t pos = 0; pos < t; ++pos) {
    for (std::size_t c = 0; c < width; ++c) {
      rows[(pos * width) + c] = vals[pos + (c * t)];
    }
  }
  return rows;
}

Status EngineSpeech::SetupBreeze() {
  const auto refuse = [this](std::string why) -> Status {
    why_not_ = std::move(why);
    return {};
  };
  if (!decodes_frames() || stages().typed.size() < 3)
    return refuse("the breeze composition requires talker, predictor, codec, and text_encoder");
  if (token_config_.empty()) return refuse("the breeze talker keeps no config.json");
  if (codec_config_.empty()) return refuse("the breeze codec keeps no config.json");

  BreezeControls ctrl;
  {
    auto doc = base::json::Parse(token_config_);
    if (!doc || !doc->root().is_object())
      return refuse("the breeze config.json is not a JSON object");
    const auto root = doc->root();
    const auto u32 = [&](const base::json::Value& obj, std::string_view key,
                         std::uint32_t& into) -> bool {
      const auto v = obj.find(key);
      if (!v || !v->int64() || *v->int64() <= 0 ||
          std::cmp_greater(*v->int64(), std::numeric_limits<std::uint32_t>::max()))
        return false;
      into = static_cast<std::uint32_t>(*v->int64());
      return true;
    };
    if (!u32(root, "audio_num_codebooks", ctrl.groups) ||
        !u32(root, "audio_vocab_size", ctrl.audio_vocab_size) ||
        !u32(root, "hidden_size", ctrl.hidden_size) ||
        !u32(root, "text_vocab_size", ctrl.text_vocab_size))
      return refuse("the breeze config.json lacks required geometry keys");
    if (const auto bos = root.find("bos_token_id"); bos) {
      if (!bos->int64() || *bos->int64() < 0 ||
          std::cmp_greater(*bos->int64(), std::numeric_limits<std::int32_t>::max()) ||
          std::cmp_greater_equal(*bos->int64(), ctrl.text_vocab_size))
        return refuse("the breeze config.json bos_token_id is out of range");
      ctrl.bos_token_id = static_cast<std::int32_t>(*bos->int64());
    }
    if (const auto cc = root.find("codec_config"); cc && cc->is_object()) {
      if (!u32(*cc, "codebook_size", ctrl.codec_size))
        return refuse("the breeze config.json lacks codec_config.codebook_size");
    }
    if (const auto te = root.find("text_encoder_config"); te && te->is_object()) {
      if (const auto eoi = te->find("eoi_token_index"); eoi) {
        if (!eoi->int64() || *eoi->int64() < 0 ||
            std::cmp_greater(*eoi->int64(), std::numeric_limits<std::int32_t>::max()))
          return refuse("the breeze config.json text_encoder_config.eoi_token_index is invalid");
        ctrl.eoi_token_index = static_cast<std::int32_t>(*eoi->int64());
      }
    }
    if (const auto st = root.find("text_encoder_special_tokens_config"); st && st->is_object()) {
      if (const auto spks = st->find("speaker_tokens"); spks && spks->is_array()) {
        for (std::size_t i = 0; i < spks->size(); ++i) {
          const auto v = spks->at(i);
          if (!v.is_string()) continue;
          std::string_view sv = v.string();
          if (sv.size() >= 3 && sv.front() == '[' && sv.back() == ']')
            sv = sv.substr(1, sv.size() - 2);
          ctrl.speakers.push_back(Lower(sv));
        }
      }
      if (const auto ins = st->find("instruction_tokens"); ins && ins->is_object()) {
        if (const auto b = ins->find("bos"); b && b->is_string())
          ctrl.ins_bos = std::string(b->string());
        if (const auto e = ins->find("eos"); e && e->is_string())
          ctrl.ins_eos = std::string(e->string());
      }
    }
    if (ctrl.speakers.empty()) ctrl.speakers.emplace_back("s0");
    std::ranges::sort(ctrl.speakers);
  }
  {
    auto codec = base::json::Parse(codec_config_);
    if (!codec || !codec->root().is_object())
      return refuse("the breeze codec config.json is not a JSON object");
    const auto rate = codec->root().find("output_sample_rate");
    const auto hz = rate ? rate->int64() : std::nullopt;
    if (!hz || *hz < 1 || *hz > 384000)
      return refuse("the breeze codec config.json states no output_sample_rate in (0, 384000]");
    sample_rate_ = static_cast<std::uint32_t>(*hz);
  }
  if (ctrl.codec_size > ctrl.audio_vocab_size ||
      token()->logit_width() != ctrl.audio_vocab_size + 1)
    return refuse("the breeze talker head does not match audio_vocab_size + 1");

  // Parse Breeze generation_config.json (depth_decoder_* keys).
  bool do_sample = true;
  bool dd_sample = true;
  float temperature = 0.9F;
  float top_p = 1.0F;
  float dd_temperature = 0.9F;
  float dd_top_p = 1.0F;
  std::uint32_t top_k = 50;
  std::uint32_t dd_top_k = 50;
  float repetition_penalty = 1.1F;
  std::uint32_t max_new_tokens = 750;
  if (!token_generation_.empty()) {
    auto doc = base::json::Parse(token_generation_);
    if (!doc || !doc->root().is_object())
      return refuse("the breeze generation_config.json is not a JSON object");
    const auto root = doc->root();
    const auto flag = [&](std::string_view key, bool& into) {
      if (const auto v = root.find(key); v && v->is_bool()) into = v->boolean();
    };
    const auto real = [&](std::string_view key, float& into, double lo, double hi) {
      if (const auto v = root.find(key);
          v && v->float64() && *v->float64() > lo && *v->float64() <= hi)
        into = static_cast<float>(*v->float64());
    };
    const auto count = [&](std::string_view key, std::uint32_t& into, bool pos) {
      if (const auto v = root.find(key);
          v && v->int64() && *v->int64() >= (pos ? 1 : 0) &&
          std::cmp_less_equal(*v->int64(), std::numeric_limits<std::uint32_t>::max()))
        into = static_cast<std::uint32_t>(*v->int64());
    };
    flag("do_sample", do_sample);
    flag("depth_decoder_do_sample", dd_sample);
    real("temperature", temperature, 0, 100);
    real("depth_decoder_temperature", dd_temperature, 0, 100);
    real("top_p", top_p, 0, 1);
    real("depth_decoder_top_p", dd_top_p, 0, 1);
    count("top_k", top_k, false);
    count("depth_decoder_top_k", dd_top_k, false);
    real("repetition_penalty", repetition_penalty, 0, 100);
    count("max_new_tokens", max_new_tokens, true);
  }

  breeze_ = std::move(ctrl);
  rules_ = {};
  rules_.groups = breeze_->groups;
  rules_.eos = static_cast<std::int32_t>(breeze_->audio_vocab_size);  // 2051
  rules_.min_frames = 1;
  rules_.suppress_first = static_cast<std::int32_t>(breeze_->codec_size);      // 2048
  rules_.suppress_end = static_cast<std::int32_t>(breeze_->audio_vocab_size);  // 2051
  rules_.row = [groups = breeze_->groups](std::span<const std::int32_t> codes,
                                          std::span<const std::int32_t>, std::size_t) {
    std::vector<std::int32_t> out(groups, 0);
    for (std::size_t g = 0; g < groups && g < codes.size(); ++g) out[g] = codes[g];
    return out;
  };
  defaults_ = {};
  stated_code0_ =
      execution::SamplingParams{.temperature = temperature, .top_k = top_k, .top_p = top_p};
  stated_codes_ = execution::SamplingParams{
      .temperature = dd_temperature, .top_k = dd_top_k, .top_p = dd_top_p};
  if (do_sample) defaults_.code0 = stated_code0_;
  if (dd_sample) defaults_.codes = stated_codes_;
  defaults_.repetition_penalty = repetition_penalty;
  max_new_tokens_ = max_new_tokens;
  voices_.SetEncoders({});
  {
    const std::scoped_lock lock(voice_reclaim_mutex_);
    voice_cache_restore_seconds_ = 0.0;
  }
  serves_ = true;
  why_not_.clear();
  return {};
}

std::vector<std::string> EngineSpeech::speakers() const {
  if (kokoro_) return kokoro_voices_;
  if (breeze_) return breeze_->speakers;
  std::vector<std::string> out;
  if (controls_)
    for (const auto& s : controls_->speakers) out.push_back(s.name);
  return out;
}

std::expected<FrameInput, api::Error> EngineSpeech::Prepare(const api::AudioSpeechRequest& request,
                                                            RequestMemory* memory) const {
  if (!serves_)
    return std::unexpected(
        Refusal(std::format("model '{}' does not serve speech synthesis: {}", name(), why_not_),
                "model", "invalid_model_type"));
  if (!(request.speed >= 0.25F && request.speed <= 4.F))
    return std::unexpected(Refusal("speed must be between 0.25 and 4", "speed"));
  if (kokoro_) {
    if (request.instructions && !request.instructions->empty())
      return std::unexpected(
          Refusal(std::format("model '{}' does not support style instructions", name()),
                  "instructions", "unsupported_parameter"));
    if (auto refused = RefuseCloning(request, name(), &voices_))
      return std::unexpected(std::move(*refused));
    std::string voice = Lower(request.voice);
    if (voice.empty()) {
      if (std::ranges::binary_search(kokoro_voices_, "af_heart")) {
        voice = "af_heart";
      } else if (!kokoro_voices_.empty()) {
        voice = kokoro_voices_.front();
      }
    }
    if (!std::ranges::binary_search(kokoro_voices_, voice)) {
      std::string names;
      for (std::size_t i = 0; i < std::min<std::size_t>(kokoro_voices_.size(), 10); ++i)
        names += (names.empty() ? "" : ", ") + kokoro_voices_[i];
      if (kokoro_voices_.size() > 10) names += ", ...";
      return std::unexpected(
          Refusal(std::format("voice '{}' is not one of model '{}''s voices ({})", request.voice,
                              name(), names),
                  "voice"));
    }
    const std::string_view lang = request.language ? std::string_view(*request.language) : "auto";
    auto british = chat::KokoroSelectEnglishDialect(lang, voice);
    if (!british) {
      return std::unexpected(Refusal(british.error(), request.language ? "language" : "voice",
                                     "unsupported_parameter"));
    }
    const std::string phonemes = chat::KokoroEnglishG2p(request.SpeechText(), *british);
    auto chunks = chat::KokoroChunkPhonemes(
        phonemes, *kokoro_,
        kokoro_->max_position_embeddings > 2 ? kokoro_->max_position_embeddings - 2 : 510);
    if (!chunks) return std::unexpected(Refusal(chunks.error(), "input"));
    FrameInput in;
    in.tokens = chunks->front().input_ids;
    in.max_frames = 1;
    in.kokoro_chunks = std::move(*chunks);
    in.kokoro_voice = std::move(voice);
    in.speed = request.speed;
    in.choice.seed = request.seed ? *request.seed : service_detail::RandomSeed();
    return in;
  }
  if (breeze_) {
    const auto& b = *breeze_;
    if (auto refused = RefuseCloning(request, name(), &voices_))
      return std::unexpected(std::move(*refused));
    if (request.language && !request.language->empty() && Lower(*request.language) != "auto")
      return std::unexpected(Refusal(
          std::format("model '{}' does not take an explicit language parameter (use auto or omit)",
                      name()),
          "language", "unsupported_parameter"));
    std::string spk = Lower(request.voice);
    if (spk.size() >= 3 && spk.front() == '[' && spk.back() == ']')
      spk = spk.substr(1, spk.size() - 2);
    if (spk.empty()) spk = b.speakers.front();
    if (!std::ranges::binary_search(b.speakers, spk)) {
      std::string names;
      for (const auto& s : b.speakers) names += (names.empty() ? "" : ", ") + s;
      return std::unexpected(
          Refusal(std::format("voice '{}' is not one of model '{}''s speakers ({})", request.voice,
                              name(), names),
                  "voice"));
    }
    // Format as uppercase speaker tag `[S0]` + optional `<ins_bos>instruction<ins_eos>` + text.
    std::string spk_tag = "[";
    for (char ch : spk)
      spk_tag.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
    spk_tag.push_back(']');
    std::string rendered;
    std::vector<tokenizer::SpecialSpan> spans;
    spans.push_back({0, spk_tag.size()});
    rendered.append(spk_tag);
    if (request.instructions && !request.instructions->empty()) {
      spans.push_back({rendered.size(), b.ins_bos.size()});
      rendered.append(b.ins_bos);
      rendered.append(*request.instructions);
      spans.push_back({rendered.size(), b.ins_eos.size()});
      rendered.append(b.ins_eos);
    }
    rendered.append(request.SpeechText());
    const auto* talker = token();
    std::vector<tokenizer::TokenId> encoded;
    if (auto ok = talker->tokenizer().EncodeMarked(rendered, spans, {}, encoded); !ok)
      return std::unexpected(
          Refusal(std::format("the text does not tokenize: {}", ok.error().ToString()), "input"));
    std::vector<std::int32_t> text_ids;
    text_ids.reserve(encoded.size() + 1);
    text_ids.push_back(b.bos_token_id);
    for (const auto id : encoded) {
      if (id == static_cast<tokenizer::TokenId>(b.eoi_token_index))
        return std::unexpected(Refusal("input contains unsupported EOI token", "input"));
      if (id < 0 || std::cmp_greater_equal(id, b.text_vocab_size))
        return std::unexpected(Refusal("input token ID exceeds text encoder vocabulary", "input"));
      text_ids.push_back(static_cast<std::int32_t>(id));
    }
    const std::uint64_t context = talker->usable_context();
    if (text_ids.size() + 1 > context)
      return std::unexpected(
          Refusal(std::format("the text's prompt is {} rows, past the talker's context of {}",
                              text_ids.size(), context),
                  "input", "context_length_exceeded"));
    FrameInput in;
    in.breeze_text_ids = std::move(text_ids);
    in.tokens.assign(in.breeze_text_ids.size(), 0);
    in.side.assign(in.breeze_text_ids.size() * b.groups, -1);
    in.max_frames = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        max_new_tokens_ > 0 ? max_new_tokens_ : 750, context - in.tokens.size()));
    in.choice = defaults_;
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
    in.choice.seed = request.seed ? *request.seed : service_detail::RandomSeed();
    return in;
  }
  if (!controls_)
    return std::unexpected(
        Refusal(std::format("model '{}' does not serve speech synthesis: {}", name(), why_not_),
                "model", "invalid_model_type"));
  const auto& c = *controls_;
  if (auto refused = RefuseCloning(request, name(), &voices_))
    return std::unexpected(std::move(*refused));

  const bool cloning = request.reference_audio.has_value();
  std::vector<float> reference_pcm;
  std::uint32_t reference_rate = 0;
  std::shared_ptr<MemoryCharge> reference_charge;
  std::string speaker;
  if (cloning) {
    std::uint64_t inspect_bound = 0;
    if (memory != nullptr) {
      const std::uint64_t free_bytes =
          memory->capacity() > memory->used() ? memory->capacity() - memory->used() : 0;
      inspect_bound = std::max<std::uint64_t>(free_bytes / sizeof(float), 1);
    }
    auto header = chat::InspectAudio(*request.reference_audio, 0.0, inspect_bound);
    if (!header)
      return std::unexpected(Refusal(std::format("invalid reference_audio: {}", header.error()),
                                     "reference_audio", "invalid_media"));
    if (memory != nullptr) {
      if (header->frames > inspect_bound) {
        const std::uint64_t needed =
            header->frames > std::numeric_limits<std::uint64_t>::max() / sizeof(float)
                ? std::numeric_limits<std::uint64_t>::max()
                : header->frames * sizeof(float);
        return std::unexpected(api::MemoryRefusal(*memory, needed, "reference audio"));
      }
      const std::uint64_t decoded_bytes = header->frames * sizeof(float);
      reference_charge = std::make_shared<MemoryCharge>();
      if (!reference_charge->Add(*memory, decoded_bytes))
        return std::unexpected(api::MemoryRefusal(*memory, decoded_bytes, "reference audio"));
    }
    auto decoded = chat::DecodeAudio(*request.reference_audio, header->frames);
    if (!decoded)
      return std::unexpected(Refusal(std::format("invalid reference_audio: {}", decoded.error()),
                                     "reference_audio", "invalid_media"));
    if (decoded->mono.empty())
      return std::unexpected(
          Refusal("reference_audio has no samples", "reference_audio", "invalid_media"));
    if (speaker_audio_input_) {
      const std::uint32_t target_rate = speaker_audio_input_->mel.rate;
      const std::uint64_t est_samples =
          decoded->header.rate == target_rate
              ? decoded->mono.size()
              : ((static_cast<std::uint64_t>(decoded->mono.size()) * target_rate) +
                 decoded->header.rate - 1) /
                    decoded->header.rate;
      const std::uint64_t mel_frames = chat::MelFrames(est_samples, speaker_audio_input_->mel);
      if (mel_frames == 0)
        return std::unexpected(Refusal("reference_audio is too short for the speaker encoder",
                                       "reference_audio", "invalid_media"));
      if (mel_frames > speaker_audio_input_->max_frames)
        return std::unexpected(Refusal(
            std::format("reference_audio ({} mel frames) exceeds speaker encoder limit ({})",
                        mel_frames, speaker_audio_input_->max_frames),
            "reference_audio", "invalid_media"));
    }
    reference_pcm = std::move(decoded->mono);
    reference_rate = decoded->header.rate;
  } else if (c.model_type == "voice_design") {
    // VoiceDesign checkpoints take no predefined speaker ID; natural-language
    // instructions describe the desired voice.
    speaker.clear();
  } else if (c.speakers.empty()) {
    return std::unexpected(Refusal(
        std::format("model '{}' has no predefined speakers and requires reference_audio for voice "
                    "cloning",
                    name()),
        "reference_audio", "invalid_request"));
  } else {
    speaker = Lower(request.voice);
    if (std::ranges::none_of(c.speakers, [&](const auto& s) { return s.name == speaker; })) {
      std::string names;
      for (const auto& s : c.speakers) names += (names.empty() ? "" : ", ") + s.name;
      return std::unexpected(
          Refusal(std::format("voice '{}' is not one of model '{}''s speakers ({})", request.voice,
                              name(), names),
                  "voice"));
    }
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
  constexpr std::string_view kStart = "<|im_start|>";
  constexpr std::string_view kEnd = "<|im_end|>";
  std::vector<std::int32_t> assistant;
  std::vector<std::int32_t> instruct;
  {
    const std::string_view head = "<|im_start|>assistant\n";
    const std::string_view tail = "<|im_end|>\n<|im_start|>assistant\n";
    const std::size_t at = head.size() + request.SpeechText().size();
    const std::array<std::size_t, 6> marks{0,           kStart.size(),        at,
                                           kEnd.size(), at + kEnd.size() + 1, kStart.size()};
    if (auto done = encode(head, request.SpeechText(), tail, marks, assistant); !done)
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
  auto prompt = chat::BuildQwen3TtsPrompt(c, {.assistant = assistant,
                                              .instruct = instruct,
                                              .speaker = speaker,
                                              .language = language,
                                              .cloned_speaker = cloning});
  if (!prompt) {
    const auto& why = prompt.error();
    std::string param = "input";
    if (why.contains("instruct")) {
      param = "instructions";
    } else if (why.contains("language") || why.contains("dialect")) {
      param = "language";
    }
    return std::unexpected(Refusal(why, param));
  }
  FrameInput in;
  in.tokens = std::move(prompt->tokens);
  in.side = std::move(prompt->side);
  in.trailing = std::move(prompt->trailing);
  in.speaker_row = prompt->speaker_row;
  in.reference_pcm = std::move(reference_pcm);
  in.reference_rate = reference_rate;
  if (request.reference_text) in.reference_text = *request.reference_text;
  in.reference_charge = std::move(reference_charge);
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
  in.choice.seed = request.seed ? *request.seed : service_detail::RandomSeed();
  return in;
}

std::expected<void, api::Error> EngineSpeech::ResolveVoice(FrameInput& input,
                                                           const std::function<bool()>& go_on,
                                                           RequestMemory* memory) {
  if (breeze_ && !input.breeze_text_ids.empty() && input.prompt_embeddings.empty()) {
    if (go_on && !go_on()) {
      return std::unexpected(api::Error{.status = 499,
                                        .type = "cancelled",
                                        .message = "speech cancelled before text encoding",
                                        .param = {},
                                        .code = "cancelled"});
    }
    const std::uint64_t embed_bytes = static_cast<std::uint64_t>(input.breeze_text_ids.size()) *
                                      breeze_->hidden_size * sizeof(float);
    std::shared_ptr<MemoryCharge> charge;
    MemoryCharge transpose_charge;
    if (memory != nullptr && embed_bytes > 0) {
      charge = std::make_shared<MemoryCharge>();
      if (!charge->Add(*memory, embed_bytes))
        return std::unexpected(api::MemoryRefusal(*memory, embed_bytes, "breeze text embeddings"));
      // Account for the transient 2 * embed_bytes peak while RunTextEncoder
      // transposes WHCN output into row-major prompt_embeddings; released on return.
      if (!transpose_charge.Add(*memory, embed_bytes))
        return std::unexpected(
            api::MemoryRefusal(*memory, embed_bytes, "breeze text encoder transpose buffer"));
    }
    auto embeds = RunTextEncoder(input.breeze_text_ids, go_on);
    if (!embeds) {
      if (go_on && !go_on()) {
        return std::unexpected(api::Error{.status = 499,
                                          .type = "cancelled",
                                          .message = "speech cancelled during text encoding",
                                          .param = {},
                                          .code = "cancelled"});
      }
      return std::unexpected(api::Error{.status = 500,
                                        .type = "server_error",
                                        .message = "text encoder failed: " + embeds.error(),
                                        .param = {},
                                        .code = "server_error"});
    }
    if (go_on && !go_on()) {
      return std::unexpected(api::Error{.status = 499,
                                        .type = "cancelled",
                                        .message = "speech cancelled during text encoding",
                                        .param = {},
                                        .code = "cancelled"});
    }
    input.prompt_embeddings = std::move(*embeds);
    input.prompt_charge = std::move(charge);
    return {};
  }
  if (input.reference_pcm.empty() || !input.speaker_embedding.empty()) return {};
  if (go_on && !go_on()) {
    return std::unexpected(api::Error{.status = 499,
                                      .type = "cancelled",
                                      .message = "speech cancelled before speaker encoding",
                                      .param = {},
                                      .code = "cancelled"});
  }
  MemoryCharge mel_charge;
  if (memory != nullptr && speaker_audio_input_) {
    const auto& mel = speaker_audio_input_->mel;
    const std::uint64_t est_samples =
        input.reference_rate == mel.rate
            ? input.reference_pcm.size()
            : ((static_cast<std::uint64_t>(input.reference_pcm.size()) * mel.rate) +
               input.reference_rate - 1) /
                  input.reference_rate;
    const std::uint64_t pad = mel.fft >= mel.hop ? (mel.fft - mel.hop) / 2 : 0;
    const std::uint64_t mel_frames = chat::MelFrames(est_samples, mel);
    // Account for: resampled/copied PCM (chat::Resample always copies),
    // SlaneyMagnitudeLogMel's reflect-padded buffer, and the log-mel output.
    std::uint64_t padded_samples = 0;
    std::uint64_t mel_elems = 0;
    std::uint64_t total_floats = 0;
    std::uint64_t temp_bytes = 0;
    const bool overflow = __builtin_add_overflow(est_samples, 2 * pad, &padded_samples) ||
                          __builtin_mul_overflow(mel_frames, std::uint64_t{mel.bins}, &mel_elems) ||
                          __builtin_add_overflow(est_samples, padded_samples, &total_floats) ||
                          __builtin_add_overflow(total_floats, mel_elems, &total_floats) ||
                          __builtin_mul_overflow(total_floats, sizeof(float), &temp_bytes);
    if (overflow) {
      return std::unexpected(api::MemoryRefusal(*memory, std::numeric_limits<std::uint64_t>::max(),
                                                "speaker encoder buffers"));
    }
    if (temp_bytes > 0 && !mel_charge.Add(*memory, temp_bytes)) {
      return std::unexpected(api::MemoryRefusal(*memory, temp_bytes, "speaker encoder buffers"));
    }
  }
  ReconcileVoiceCacheCharge();
  const std::size_t cached_before = voices_.size();
  const std::uint64_t bytes_before = voices_.bytes();
  const auto resolve_start = std::chrono::steady_clock::now();
  auto voice = voices_.Resolve({.pcm = input.reference_pcm,
                                .sample_rate = input.reference_rate,
                                .text = input.reference_text});
  if (!voice) return std::unexpected(VoiceFailure(voice.error()));
  const double resolve_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - resolve_start).count();
  const std::uint64_t bytes_after = voices_.bytes();
  if (bytes_after > bytes_before) {
    const std::uint64_t delta = bytes_after - bytes_before;
    if (ChargeCache(delta)) {
      {
        const std::scoped_lock lock(voice_reclaim_mutex_);
        voice_cache_charged_bytes_ += delta;
      }
      // AskReclaim inside ChargeCache may have reclaimed VoiceCache; release
      // any charge exceeding the live cached bytes.
      ReconcileVoiceCacheCharge();
    } else if (!node().open_for_setup() && node().budget().value() > 0) {
      // Catalog budget could not admit the cached voice: evict back to the
      // previously paid size (the current request keeps its shared_ptr).
      std::ignore = voices_.Trim(bytes_before);
      ReconcileVoiceCacheCharge();
    }
  } else if (bytes_after < bytes_before) {
    ReconcileVoiceCacheCharge();
  }
  {
    const std::scoped_lock lock(voice_reclaim_mutex_);
    voice_cache_last_use_ = ++voice_cache_use_tick_;
    voice_cache_stamp_ = memory::StampUse();
    if (voices_.size() > cached_before || voice_cache_restore_seconds_ == 0.0) {
      voice_cache_restore_seconds_ += resolve_seconds;
    }
  }
  if (go_on && !go_on()) {
    return std::unexpected(api::Error{.status = 499,
                                      .type = "cancelled",
                                      .message = "speech cancelled during speaker encoding",
                                      .param = {},
                                      .code = "cancelled"});
  }
  input.speaker_embedding = (*voice)->embedding;
  input.reference_pcm.clear();
  input.reference_pcm.shrink_to_fit();
  input.reference_charge.reset();
  return {};
}

std::expected<std::vector<std::vector<float>>, std::string> EngineSpeech::Synthesize(
    std::span<const FrameInput* const> inputs, const std::function<bool()>& go_on,
    RequestMemory* memory) {
  if (!serves_) return std::unexpected(why_not_);
  if (kokoro_) return SynthesizeKokoro(inputs, go_on, memory);
  std::vector<FrameInput> batch;
  batch.reserve(inputs.size());
  for (const auto* input : inputs) batch.push_back(*input);
  for (auto& item : batch) {
    const bool needs_breeze =
        breeze_ && !item.breeze_text_ids.empty() && item.prompt_embeddings.empty();
    const bool needs_voice = !item.reference_pcm.empty() && item.speaker_embedding.empty();
    if (!needs_breeze && !needs_voice) continue;
    auto resolved = ResolveVoice(item, item.go_on ? item.go_on : go_on, memory);
    if (!resolved) return std::unexpected(resolved.error().message);
  }
  auto frames = RunFrames(batch, rules_, go_on);
  if (!frames) return std::unexpected(frames.error());
  return DecodeFrames(*frames, rules_.groups, go_on);
}

// ------------------------------------------------------------------ Whisper

Status EngineSpeech::SetupWhisper() {
  const auto refuse = [this](std::string why) -> Status {
    why_not_ = std::move(why);
    return {};
  };
  if (token_config_.empty()) return refuse("the decoder artifact keeps no config.json");
  if (decoder_tokenizer_.empty()) return refuse("the decoder artifact keeps no tokenizer.json");

  WhisperControls ctrl;
  {
    auto doc = base::json::Parse(token_config_);
    if (!doc || !doc->root().is_object()) return refuse("whisper config.json is not a JSON object");
    const auto root = doc->root();
    const auto u32 = [&](std::string_view k, std::uint32_t& into) {
      if (const auto v = root.find(k); v && v->int64() && *v->int64() > 0)
        into = static_cast<std::uint32_t>(*v->int64());
    };
    const auto i32 = [&](std::string_view k, std::int32_t& into) {
      if (const auto v = root.find(k); v && v->int64() && *v->int64() >= 0)
        into = static_cast<std::int32_t>(*v->int64());
    };
    u32("max_source_positions", ctrl.max_source_positions);
    u32("max_target_positions", ctrl.max_target_positions);
    u32("d_model", ctrl.d_model);
    u32("decoder_layers", ctrl.decoder_layers);
    u32("decoder_attention_heads", ctrl.decoder_heads);
    u32("vocab_size", ctrl.vocab_size);
    i32("decoder_start_token_id", ctrl.decoder_start_token_id);
    i32("eos_token_id", ctrl.eos_token_id);
  }
  if (stages().typed.size() != 3)
    return refuse(std::format("whisper expects 3 typed stages (encoder, cross_kv, decoder), got {}",
                              stages().typed.size()));
  if (ctrl.decoder_heads == 0 || ctrl.d_model % ctrl.decoder_heads != 0)
    return refuse("whisper d_model is not divisible by decoder_attention_heads");
  if (!token_generation_.empty()) {
    auto doc = base::json::Parse(token_generation_);
    if (!doc || !doc->root().is_object())
      return refuse("whisper generation_config.json is not a JSON object");
    const auto root = doc->root();
    const auto i32 = [&](std::string_view k, std::int32_t& into) {
      if (const auto v = root.find(k); v && v->int64() && *v->int64() >= 0)
        into = static_cast<std::int32_t>(*v->int64());
    };
    i32("decoder_start_token_id", ctrl.decoder_start_token_id);
    i32("eos_token_id", ctrl.eos_token_id);
    i32("no_timestamps_token_id", ctrl.no_timestamps_token_id);
    i32("prev_sot_token_id", ctrl.prev_sot_token_id);
    if (const auto tasks = root.find("task_to_id"); tasks && tasks->is_object()) {
      if (const auto tr = tasks->find("translate")) {
        if (auto v = tr->int64(); v && *v >= 0 && *v <= std::numeric_limits<std::int32_t>::max())
          ctrl.translate_token_id = static_cast<std::int32_t>(*v);
      }
      if (const auto tr = tasks->find("transcribe")) {
        if (const auto v = tr->int64(); v && *v >= 0) {
          ctrl.transcribe_token_id = static_cast<std::int32_t>(*v);
        }
      }
    }
    if (const auto langs = root.find("lang_to_id"); langs && langs->is_object()) {
      for (std::size_t i = 0; i < langs->size(); ++i) {
        const auto k = langs->key(i);
        const auto v = langs->member(i);
        if (v.int64() && *v.int64() >= 0)
          ctrl.lang_to_id.emplace(std::string(k), static_cast<std::int32_t>(*v.int64()));
      }
    }
    const auto read_list = [&](std::string_view key, std::vector<std::int32_t>& into) {
      if (const auto arr = root.find(key); arr && arr->is_array()) {
        into.clear();
        for (std::size_t i = 0; i < arr->size(); ++i) {
          const auto v = arr->at(i);
          if (v.int64() && *v.int64() >= 0) into.push_back(static_cast<std::int32_t>(*v.int64()));
        }
      }
    };
    read_list("suppress_tokens", ctrl.suppress_tokens);
    read_list("begin_suppress_tokens", ctrl.begin_suppress_tokens);
  }
  auto spec = tokenizer::ReadHfTokenizer(decoder_tokenizer_);
  if (!spec) return refuse("whisper tokenizer.json: " + spec.error().ToString());
  // Whisper's tokenizer.json stores an empty unused slot (id 50256: "") between
  // the GPT-2 base vocabulary and added special tokens; mark empty slots unused.
  for (std::size_t i = 0; i < spec->tokens.size(); ++i) {
    if (spec->tokens[i].empty()) {
      if (i < spec->kinds.size()) spec->kinds[i] = tokenizer::TokenKind::kUnused;
      if (i < spec->model_tokens.size()) spec->model_tokens[i] = false;
      if (i < spec->added_tokens.size()) spec->added_tokens[i] = false;
    }
  }
  auto tok = tokenizer::Tokenizer::Create(std::move(*spec));
  if (!tok) return refuse("whisper tokenizer create: " + tok.error().ToString());
  if (ctrl.translate_token_id &&
      (std::cmp_greater_equal(*ctrl.translate_token_id, ctrl.vocab_size) ||
       *ctrl.translate_token_id == ctrl.transcribe_token_id))
    ctrl.translate_token_id.reset();
  whisper_ = std::move(ctrl);
  whisper_tokenizer_ = std::make_unique<tokenizer::Tokenizer>(std::move(*tok));
  whisper_tokenizer_fingerprint_ = base::ToHex(base::Sha256().Update(decoder_tokenizer_).Finish());
  whisper_cross_history_ =
      std::make_unique<execution::CrossHistoryPool>(execution::CrossHistoryPoolConfig{
          .max_total_bytes = std::uint64_t{16} << 20U,
          .ring_capacity = std::size_t{1} << 16U,
      });
  serves_transcription_ = true;
  why_not_.clear();
  return {};
}

namespace {

std::string TrimAscii(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  return std::string(s);
}

api::Error CancelledError(std::string message) {
  api::Error e;
  e.status = 499;
  e.type = "cancelled";
  e.message = std::move(message);
  e.code = "cancelled";
  return e;
}

api::Error ServerError(std::string message) {
  api::Error e;
  e.status = 500;
  e.type = "server_error";
  e.message = std::move(message);
  e.code = "server_error";
  return e;
}

}  // namespace

std::expected<api::AudioTranscriptionResult, api::Error> EngineSpeech::Transcribe(
    const api::AudioTranscriptionRequest& request, const std::function<bool()>& go_on,
    RequestMemory* memory) {
  const std::array<const api::AudioTranscriptionRequest*, 1> batch{&request};
  std::vector<std::function<bool()>> go_ons;
  if (go_on) go_ons.push_back(go_on);
  auto results = TranscribeBatch(batch, go_ons, memory);
  if (results.empty()) return std::unexpected(ServerError("transcription returned no result"));
  return std::move(results.front());
}

std::vector<std::expected<api::AudioTranscriptionResult, api::Error>> EngineSpeech::TranscribeBatch(
    std::span<const api::AudioTranscriptionRequest* const> requests,
    std::span<const std::function<bool()>> go_ons, RequestMemory* memory,
    const std::function<bool(std::size_t, std::string_view)>& emit) {
  std::vector<std::expected<api::AudioTranscriptionResult, api::Error>> out;
  out.reserve(requests.size());
  if (requests.empty()) return out;
  if (!serves_transcription_ || !whisper_ || !whisper_tokenizer_ || !audio_input_) {
    const auto err =
        Refusal(std::format("model '{}' does not serve audio transcription: {}", name(), why_not_),
                "model", "invalid_model_type");
    for (std::size_t r = 0; r < requests.size(); ++r) out.emplace_back(std::unexpected(err));
    return out;
  }
  const auto& ctrl = *whisper_;
  const auto& mel = audio_input_->mel;
  const std::uint32_t max_frames = audio_input_->max_frames;
  for (std::size_t r = 0; r < requests.size(); ++r)
    out.emplace_back(api::AudioTranscriptionResult{});

  const auto is_live = [&](std::size_t r) -> bool {
    if (r < go_ons.size() && go_ons[r]) return go_ons[r]();
    return true;
  };

  struct RequestState {
    bool active = false;
    std::vector<float> resampled;
    MemoryCharge charge;
    std::optional<std::int32_t> forced_lang;
    std::vector<std::int32_t> prompt_tokens;
    std::vector<std::int32_t> history_tokens;
    execution::CrossHistoryKey cross_key;
    std::uint64_t conv_id = 0;
    float temperature = 0.0F;
    std::uint64_t seed = 0;
    std::size_t remaining_windows = 0;
  };
  struct WindowDesc {
    std::size_t req_index = 0;
    std::uint64_t start = 0;
    std::uint64_t end = 0;
  };

  std::vector<RequestState> reqs(requests.size());
  std::vector<WindowDesc> window_descs;

  // 1. Validate, decode, resample, and charge each request independently so one
  // invalid, over-budget, or cancelled request never fails healthy peers.
  for (std::size_t r = 0; r < requests.size(); ++r) {
    if (!is_live(r)) {
      out[r] = std::unexpected(CancelledError("transcription cancelled before decode"));
      continue;
    }
    const auto& req = *requests[r];
    if (req.translate && !ctrl.translate_token_id) {
      out[r] = std::unexpected(
          Refusal("model declares no translation task", "model", "unsupported_parameter"));
      continue;
    }
    if (req.audio == nullptr || req.audio->empty()) {
      out[r] = std::unexpected(Refusal("the audio file is missing", "file", "invalid_media"));
      continue;
    }
    std::optional<std::int32_t> forced_lang;
    std::string normalized_lang;
    if (req.language && !req.language->empty()) {
      std::string key = Lower(*req.language);
      if (!key.starts_with("<|")) {
        key.insert(0, "<|");
        key += "|>";
      }
      const auto it = ctrl.lang_to_id.find(key);
      if (it == ctrl.lang_to_id.end()) {
        out[r] = std::unexpected(
            Refusal(std::format("unsupported language '{}'", *req.language), "language"));
        continue;
      }
      forced_lang = it->second;
      normalized_lang = key.size() > 4 ? key.substr(2, key.size() - 4) : key;
    }
    std::vector<std::int32_t> prompt_ids;
    if (req.prompt && !req.prompt->empty()) {
      std::vector<tokenizer::TokenId> encoded;
      if (auto ok = whisper_tokenizer_->Encode(*req.prompt, {}, encoded); !ok) {
        out[r] = std::unexpected(
            Refusal("prompt does not tokenize: " + ok.error().ToString(), "prompt"));
        continue;
      }
      const std::size_t max_prompt = ctrl.max_target_positions / 2;
      if (encoded.size() > max_prompt)
        encoded.erase(encoded.begin(),
                      encoded.begin() + static_cast<std::ptrdiff_t>(encoded.size() - max_prompt));
      prompt_ids.assign(encoded.begin(), encoded.end());
    }

    const std::function<bool()> decode_cancelled = [&] { return !is_live(r); };
    std::uint64_t inspect_bound = 0;
    if (memory != nullptr) {
      const std::uint64_t free_bytes =
          memory->capacity() > memory->used() ? memory->capacity() - memory->used() : 0;
      inspect_bound = std::max<std::uint64_t>(free_bytes / sizeof(float), 1);
    }
    // Inspect WAV header with no decode allocation; compressed clips bound count_only.
    auto header = chat::InspectAudio(*req.audio, 0, inspect_bound, &decode_cancelled);
    if (!header) {
      if (!is_live(r)) {
        out[r] = std::unexpected(CancelledError("transcription cancelled during decode"));
      } else {
        out[r] = std::unexpected(Refusal(header.error(), "file", "invalid_media"));
      }
      continue;
    }
    const std::uint64_t decoded_bytes =
        header->frames > std::numeric_limits<std::uint64_t>::max() / sizeof(float)
            ? std::numeric_limits<std::uint64_t>::max()
            : header->frames * sizeof(float);
    if (memory != nullptr &&
        (header->frames > inspect_bound || !reqs[r].charge.Add(*memory, decoded_bytes))) {
      out[r] = std::unexpected(api::MemoryRefusal(*memory, decoded_bytes, "decoded audio"));
      continue;
    }
    auto decoded = chat::DecodeAudio(*req.audio, header->frames, &decode_cancelled);
    if (!decoded) {
      reqs[r].charge = {};
      if (!is_live(r)) {
        out[r] = std::unexpected(CancelledError("transcription cancelled during decode"));
      } else {
        out[r] = std::unexpected(Refusal(decoded.error(), "file", "invalid_media"));
      }
      continue;
    }
    const double duration =
        static_cast<double>(decoded->header.frames) / static_cast<double>(decoded->header.rate);
    const std::uint64_t est_resampled_samples =
        decoded->header.rate == mel.rate
            ? decoded->mono.size()
            : ((static_cast<std::uint64_t>(decoded->mono.size()) * mel.rate) +
               decoded->header.rate - 1) /
                  decoded->header.rate;
    const std::uint64_t resampled_bytes = est_resampled_samples * sizeof(float);
    if (memory != nullptr && decoded->header.rate != mel.rate &&
        !reqs[r].charge.Add(*memory, resampled_bytes)) {
      reqs[r].charge = {};
      out[r] = std::unexpected(api::MemoryRefusal(*memory, resampled_bytes, "resampled audio"));
      continue;
    }
    auto resampled = chat::Resample(decoded->mono, decoded->header.rate, mel.rate);
    if (!resampled) {
      reqs[r].charge = {};
      out[r] = std::unexpected(Refusal(resampled.error(), "file", "invalid_media"));
      continue;
    }
    // Release decoded PCM and keep only the resampled PCM charged.
    decoded->mono.clear();
    decoded->mono.shrink_to_fit();
    if (memory != nullptr) {
      reqs[r].charge = {};
      const std::uint64_t actual_bytes =
          static_cast<std::uint64_t>(resampled->size()) * sizeof(float);
      if (!reqs[r].charge.Add(*memory, actual_bytes)) {
        out[r] = std::unexpected(api::MemoryRefusal(*memory, actual_bytes, "resampled audio"));
        continue;
      }
    }

    const auto spans = chat::AudioWindows(resampled->size(), mel);
    reqs[r].active = true;
    reqs[r].resampled = std::move(*resampled);
    reqs[r].forced_lang = forced_lang;
    reqs[r].prompt_tokens = std::move(prompt_ids);
    reqs[r].history_tokens.clear();
    if (!reqs[r].prompt_tokens.empty()) {
      reqs[r].history_tokens.assign(reqs[r].prompt_tokens.begin(), reqs[r].prompt_tokens.end());
      reqs[r].history_tokens.push_back(execution::HistoryIndex::kBoundarySentinel);
    }
    reqs[r].cross_key = execution::CrossHistoryKey{
        .principal_scope = req.principal_scope,
        .tokenizer_fingerprint = whisper_tokenizer_fingerprint_,
    };
    reqs[r].conv_id = whisper_next_conv_id_.fetch_add(1U, std::memory_order_relaxed);
    reqs[r].temperature = static_cast<float>(req.temperature);
    reqs[r].seed = service_detail::RandomSeed();
    reqs[r].remaining_windows = spans.size();
    out[r]->language = std::move(normalized_lang);
    out[r]->duration = duration;
    for (const auto& span : spans) {
      window_descs.push_back({.req_index = r, .start = span.start, .end = span.end});
    }
  }

  if (window_descs.empty()) return out;

  // Build compact byte suppression masks once.
  const auto allowed_mask =
      WhisperAllowedMask::Build(ctrl.vocab_size, ctrl.no_timestamps_token_id, ctrl.suppress_tokens,
                                ctrl.begin_suppress_tokens);

  // Canonical decoder row counts ({1, 4, 8, 16} capped to max_target_positions):
  //   - rows = 1 keeps non-speculative 1-row decode 100% fast with CUDA graph replay;
  //   - rows = 4, 8, 16 accelerate batched prefix prefill and history-copy speculative verify.
  std::vector<std::uint32_t> canonical_rows{1U};
  if (ctrl.max_target_positions >= 4U) canonical_rows.push_back(4U);
  if (ctrl.max_target_positions >= 8U) canonical_rows.push_back(8U);
  if (ctrl.max_target_positions >= 16U) canonical_rows.push_back(16U);
  const std::uint32_t max_stage_rows = canonical_rows.back();
  const std::size_t num_dec_stages = canonical_rows.size();
  const std::uint32_t ports_per_owner = static_cast<std::uint32_t>(4U + (3U * num_dec_stages));

  const auto fail_request = [&](std::size_t r, api::Error err) {
    if (!reqs[r].active) return;
    reqs[r].active = false;
    reqs[r].resampled.clear();
    reqs[r].resampled.shrink_to_fit();
    reqs[r].charge = {};
    out[r] = std::unexpected(std::move(err));
  };

  // 2. Stream windows in bounded chunks of at most kMaxSpatialOwners through
  // mel -> Segment 0 encode -> Segment 1 cross_kv -> Segment 2 KV-cached decode.
  // For a single request (even multi-window), keep owners=1 so we reuse the
  // already-installed C1 geometry and CUDA graphs without a ReplaceGeometry.
  const std::size_t max_owners = requests.size() == 1 ? 1 : components::kMaxSpatialOwners;
  const std::uint32_t dec_layers = ctrl.decoder_layers;
  const std::uint32_t dec_heads = ctrl.decoder_heads;
  const std::uint32_t head_dim = ctrl.d_model / dec_heads;
  const std::uint32_t all_cross_ch = 2 * ctrl.d_model * dec_layers;
  const std::uint32_t total_self_pos = dec_layers * ctrl.max_target_positions;
  const std::uint64_t mel_bytes_per_win =
      static_cast<std::uint64_t>(max_frames) * mel.bins * sizeof(float);
  std::vector<execution::SamplingCandidate> candidates;
  std::vector<float> scratch;

  // Combined multi-stage geometry ports (per owner):
  //   0: mel F32 [max_frames, 1, bins, 1] (persistent, uploaded on step 0)
  //   1: enc_out F32 [max_src, 1, d_model, 1] (persistent, Stage 0 -> Stage 1)
  //   2: cross_kv F32 [max_src, 1, all_cross_ch, 1] (persistent, Stage 1 -> Decoder)
  //   3: self_kv F32 [head_dim, total_self_pos, 2*dec_heads, 1] (persistent, D2D writeback)
  //   4 + 3*v + 0: token_id I32 [1, R_v, 1, 1] (non-persistent)
  //   4 + 3*v + 1: layer_pos I32 [R_v, dec_layers, 1, 1] (non-persistent)
  //   4 + 3*v + 2: self_mask F32 [max_tgt, R_v, 1, 1] (non-persistent)
  std::vector<CombinedPortSpec> combined_ports;
  combined_ports.reserve(ports_per_owner);
  combined_ports.push_back(CombinedPortSpec{.shape = {max_frames, 1, mel.bins, 1},
                                            .encoding = format::Encoding::kF32,
                                            .persistent = true});
  combined_ports.push_back(
      CombinedPortSpec{.shape = {ctrl.max_source_positions, 1, ctrl.d_model, 1},
                       .encoding = format::Encoding::kF32,
                       .persistent = true});
  combined_ports.push_back(
      CombinedPortSpec{.shape = {ctrl.max_source_positions, 1, all_cross_ch, 1},
                       .encoding = format::Encoding::kF32,
                       .persistent = true});
  combined_ports.push_back(
      CombinedPortSpec{.shape = {head_dim, total_self_pos, 2ULL * dec_heads, 1},
                       .encoding = format::Encoding::kF32,
                       .persistent = true});
  for (const std::uint32_t r_cnt : canonical_rows) {
    combined_ports.push_back(CombinedPortSpec{
        .shape = {1, r_cnt, 1, 1}, .encoding = format::Encoding::kI32, .persistent = false});
    combined_ports.push_back(CombinedPortSpec{.shape = {r_cnt, dec_layers, 1, 1},
                                              .encoding = format::Encoding::kI32,
                                              .persistent = false});
    combined_ports.push_back(CombinedPortSpec{.shape = {ctrl.max_target_positions, r_cnt, 1, 1},
                                              .encoding = format::Encoding::kF32,
                                              .persistent = false});
  }

  std::vector<CombinedStageSpec> combined_stages;
  combined_stages.reserve(2U + num_dec_stages);
  combined_stages.push_back(CombinedStageSpec{.segment = 0,
                                              .input_shape = {max_frames, 1, mel.bins, 1},
                                              .rows = max_frames,
                                              .input_ports = {0},
                                              .output_ports = {std::uint16_t{1}}});
  combined_stages.push_back(
      CombinedStageSpec{.segment = 1,
                        .input_shape = {ctrl.max_source_positions, 1, ctrl.d_model, 1},
                        .rows = ctrl.max_source_positions,
                        .input_ports = {1},
                        .output_ports = {std::uint16_t{2}}});
  for (std::size_t v = 0; v < num_dec_stages; ++v) {
    const std::uint32_t r_cnt = canonical_rows[v];
    const auto tok_p = static_cast<std::uint16_t>(4U + (3U * v));
    const auto pos_p = static_cast<std::uint16_t>(tok_p + 1U);
    const auto mask_p = static_cast<std::uint16_t>(tok_p + 2U);
    combined_stages.push_back(CombinedStageSpec{.segment = 2,
                                                .input_shape = {1, r_cnt, 1, 1},
                                                .rows = r_cnt,
                                                .input_ports = {tok_p, pos_p, mask_p, 2, 3},
                                                .output_ports = {std::nullopt, std::uint16_t{3}}});
  }

  const engine::AdaptiveDraftConfig draft_cfg{
      .max_depth = max_stage_rows > 1U ? (max_stage_rows - 1U) : 0U,
      .min_depth = 0U,
      .initial_depth = max_stage_rows > 1U ? std::min<std::uint32_t>(3U, max_stage_rows - 1U) : 0U,
  };

  for (std::size_t first = 0; first < window_descs.size(); first += max_owners) {
    const std::size_t end = std::min(window_descs.size(), first + max_owners);
    struct ChunkWindow {
      WindowDesc window;
      std::size_t req_index = 0;
      std::vector<std::vector<std::byte>> port_bytes;
      WhisperMaskCache one_row_mask_cache;
      std::optional<std::int32_t> forced_lang;
      bool needs_lang_detect = false;
      std::vector<std::int32_t> pending_prefix;
      std::vector<std::int32_t> generated;
      std::vector<std::int32_t> local_history;
      execution::HistoryIndex history_index;
      engine::AdaptiveDraftController draft_ctrl;
      bool step_is_prefix = false;
      std::uint32_t step_active_rows = 1;
      std::vector<std::int32_t> step_tokens;
      std::vector<std::int32_t> step_proposed;
      std::int32_t next_token = 0;
      std::uint32_t pos = 0;
      bool done = false;
    };
    std::vector<ChunkWindow> chunk;
    chunk.reserve(end - first);
    MemoryCharge chunk_charge;

    struct PendingMel {
      std::size_t wi = 0;
      std::size_t req_index = 0;
      std::span<const float> slice;
      std::expected<std::vector<float>, std::string> result = std::unexpected(std::string{});
    };
    std::vector<PendingMel> pending_mels;
    pending_mels.reserve(end - first);
    for (std::size_t wi = first; wi < end; ++wi) {
      const auto& wd = window_descs[wi];
      const std::size_t r = wd.req_index;
      if (!reqs[r].active) continue;
      if (!is_live(r)) {
        fail_request(r, CancelledError("transcription cancelled during execution"));
        continue;
      }
      if (memory != nullptr && !chunk_charge.Add(*memory, mel_bytes_per_win)) {
        fail_request(r, api::MemoryRefusal(*memory, mel_bytes_per_win, "whisper window buffers"));
        continue;
      }
      const auto slice = std::span<const float>(reqs[r].resampled)
                             .subspan(static_cast<std::size_t>(wd.start),
                                      static_cast<std::size_t>(wd.end - wd.start));
      pending_mels.push_back({.wi = wi, .req_index = r, .slice = slice});
    }
    if (pending_mels.size() > 1) {
      std::vector<std::jthread> workers;
      workers.reserve(pending_mels.size() - 1);
      for (std::size_t k = 1; k < pending_mels.size(); ++k) {
        workers.emplace_back(
            [&, k] { pending_mels[k].result = chat::LogMelFeatures(pending_mels[k].slice, mel); });
      }
      pending_mels[0].result = chat::LogMelFeatures(pending_mels[0].slice, mel);
    } else if (pending_mels.size() == 1) {
      pending_mels[0].result = chat::LogMelFeatures(pending_mels[0].slice, mel);
    }
    for (auto& pm : pending_mels) {
      const std::size_t r = pm.req_index;
      if (!pm.result) {
        fail_request(r, Refusal(pm.result.error(), "file", "invalid_media"));
        continue;
      }
      ChunkWindow cw;
      cw.window = window_descs[pm.wi];
      cw.req_index = r;
      cw.port_bytes.resize(ports_per_owner);
      const auto mel_raw = std::as_bytes(std::span<const float>(*pm.result));
      cw.port_bytes[0].assign(mel_raw.begin(), mel_raw.end());
      // Port 3 (self_kv) is persistent device-only: each step writes cur_pos..cur_pos+R-1
      // via cache.kv_update before self-attention, and future positions are masked with
      // -INFINITY, so no 18 MB host zero-upload is needed per window.
      cw.forced_lang = reqs[r].forced_lang;
      cw.local_history = reqs[r].history_tokens;
      cw.draft_ctrl = engine::AdaptiveDraftController(draft_cfg);
      chunk.push_back(std::move(cw));
      if (reqs[r].remaining_windows > 0) {
        --reqs[r].remaining_windows;
        if (reqs[r].remaining_windows == 0) {
          reqs[r].resampled.clear();
          reqs[r].resampled.shrink_to_fit();
          reqs[r].charge = {};
        }
      }
    }
    if (chunk.empty()) continue;

    const auto chunk_go_on = [&]() -> bool {
      return std::ranges::any_of(chunk, [&](const ChunkWindow& cw) {
        return reqs[cw.req_index].active && is_live(cw.req_index);
      });
    };

    // Initialize decoder prefix for every live window in this chunk.
    for (auto& cw : chunk) {
      const std::size_t r = cw.req_index;
      if (!reqs[r].active) {
        cw.done = true;
        continue;
      }
      cw.pending_prefix.clear();
      if (!reqs[r].prompt_tokens.empty()) {
        cw.pending_prefix.push_back(ctrl.prev_sot_token_id);
        cw.pending_prefix.insert(cw.pending_prefix.end(), reqs[r].prompt_tokens.begin(),
                                 reqs[r].prompt_tokens.end());
      }
      cw.pending_prefix.push_back(ctrl.decoder_start_token_id);
      if (cw.forced_lang) {
        cw.pending_prefix.push_back(*cw.forced_lang);
        cw.pending_prefix.push_back(requests[r]->translate ? *ctrl.translate_token_id
                                                           : ctrl.transcribe_token_id);
        cw.pending_prefix.push_back(ctrl.no_timestamps_token_id);
      } else if (!ctrl.lang_to_id.empty()) {
        cw.needs_lang_detect = true;
      } else {
        cw.pending_prefix.push_back(requests[r]->translate ? *ctrl.translate_token_id
                                                           : ctrl.transcribe_token_id);
        cw.pending_prefix.push_back(ctrl.no_timestamps_token_id);
      }
      cw.next_token = cw.pending_prefix.front();
      cw.pos = 0;
    }

    // Plans the next decoder step across all windows in `chunk`: chooses the
    // canonical decoder stage variant (0..num_dec_stages-1) and fills its
    // (token_id, layer_pos, self_mask) port buffers for every owner.
    const auto plan_next_step = [&](bool clear_unused_variants) -> std::optional<std::size_t> {
      bool any_live = false;
      std::uint32_t max_desired = 1U;
      std::uint32_t max_allowed = ctrl.max_target_positions;

      for (auto& cw : chunk) {
        if (cw.done) continue;
        const std::size_t r = cw.req_index;
        if (!reqs[r].active || !is_live(r)) {
          if (reqs[r].active)
            fail_request(r, CancelledError("transcription cancelled during decoding"));
          cw.done = true;
          continue;
        }
        if (cw.pos >= ctrl.max_target_positions) {
          cw.done = true;
          continue;
        }
        any_live = true;
        const std::uint32_t avail = ctrl.max_target_positions - cw.pos;
        max_allowed = std::min(max_allowed, avail);
        cw.step_proposed.clear();
        if (cw.pos < cw.pending_prefix.size()) {
          cw.step_is_prefix = true;
          const std::size_t rem = cw.pending_prefix.size() - cw.pos;
          cw.step_active_rows = static_cast<std::uint32_t>(
              std::min<std::size_t>(rem, std::min(max_stage_rows, avail)));
        } else {
          cw.step_is_prefix = false;
          if (reqs[r].temperature == 0.0F && max_stage_rows > 1U && avail > 1U) {
            const std::uint32_t gamma = cw.draft_ctrl.Choose();
            if (gamma == 0U) {
              cw.draft_ctrl.TickPaused();
            } else {
              const std::uint32_t max_drafts =
                  std::min<std::uint32_t>(gamma, std::min(max_stage_rows, avail) - 1U);
              cw.step_proposed = ProposeWhisperHistoryDrafts(
                  cw.local_history, cw.history_index, whisper_cross_history_.get(),
                  &reqs[r].cross_key, reqs[r].conv_id, max_drafts, allowed_mask.normal);
            }
          }
          cw.step_active_rows = 1U + static_cast<std::uint32_t>(cw.step_proposed.size());
        }
        max_desired = std::max(max_desired, cw.step_active_rows);
      }
      if (!any_live) return std::nullopt;

      const std::uint32_t chosen_rows =
          ChooseWhisperStageRows(canonical_rows, max_desired, max_allowed);
      std::size_t variant = 0;
      for (std::size_t v = 0; v < num_dec_stages; ++v) {
        if (canonical_rows[v] == chosen_rows) {
          variant = v;
          break;
        }
      }
      const std::uint32_t tok_p = 4U + (3U * static_cast<std::uint32_t>(variant));
      const std::uint32_t pos_p = tok_p + 1U;
      const std::uint32_t mask_p = tok_p + 2U;

      for (auto& cw : chunk) {
        if (clear_unused_variants) {
          for (std::size_t v = 0; v < num_dec_stages; ++v) {
            if (v == variant) continue;
            const std::uint32_t base_p = 4U + (3U * static_cast<std::uint32_t>(v));
            cw.port_bytes[base_p].clear();
            cw.port_bytes[base_p + 1U].clear();
            cw.port_bytes[base_p + 2U].clear();
          }
        }
        if (cw.done) {
          FillWhisperDecoderPorts(chosen_rows, {}, ctrl.eos_token_id, 0U, dec_layers,
                                  ctrl.max_target_positions, cw.port_bytes[tok_p],
                                  cw.port_bytes[pos_p], cw.port_bytes[mask_p],
                                  &cw.one_row_mask_cache);
          continue;
        }
        cw.step_active_rows = std::min(cw.step_active_rows, chosen_rows);
        if (!cw.step_is_prefix && cw.step_proposed.size() + 1U > chosen_rows) {
          cw.step_proposed.resize(chosen_rows - 1U);
        }
        cw.step_tokens.clear();
        cw.step_tokens.reserve(cw.step_active_rows);
        if (cw.step_is_prefix) {
          for (std::uint32_t j = 0; j < cw.step_active_rows; ++j) {
            cw.step_tokens.push_back(cw.pending_prefix[cw.pos + j]);
          }
        } else {
          cw.step_tokens.push_back(cw.next_token);
          cw.step_tokens.insert(cw.step_tokens.end(), cw.step_proposed.begin(),
                                cw.step_proposed.end());
        }
        FillWhisperDecoderPorts(chosen_rows, cw.step_tokens, ctrl.eos_token_id, cw.pos, dec_layers,
                                ctrl.max_target_positions, cw.port_bytes[tok_p],
                                cw.port_bytes[pos_p], cw.port_bytes[mask_p],
                                &cw.one_row_mask_cache);
      }
      return variant;
    };

    const auto sample_row = [&](std::size_t r, const ChunkWindow& cw, std::span<const float> raw,
                                std::uint32_t stage_rows, std::uint32_t row,
                                bool is_first) -> std::expected<std::int32_t, std::string> {
      if (raw.size() < ctrl.vocab_size * static_cast<std::size_t>(stage_rows))
        return std::unexpected("whisper decoder logits shorter than vocab_size * rows");
      scratch.resize(ctrl.vocab_size);
      const auto& allow = is_first ? allowed_mask.first : allowed_mask.normal;
      for (std::size_t id = 0; id < ctrl.vocab_size; ++id) {
        if (id >= allow.size() || allow[id] == 0U) {
          scratch[id] = -std::numeric_limits<float>::infinity();
        } else {
          const float v = raw[(id * stage_rows) + row];
          if (!std::isfinite(v))
            return std::unexpected("whisper decoder produced non-finite logits");
          scratch[id] = v;
        }
      }
      execution::SamplingParams sp{.temperature = reqs[r].temperature};
      const auto key = execution::SamplingKey(
          reqs[r].seed, 0,
          static_cast<std::uint64_t>(cw.pending_prefix.size() + cw.generated.size()));
      auto drawn = execution::Sample(scratch, sp, key, candidates);
      if (!drawn) {
        return std::unexpected(std::format("whisper sampling failed: {}",
                                           execution::SamplingErrorName(drawn.error())));
      }
      return *drawn;
    };

    std::vector<std::span<const std::vector<std::byte>>> owner_ports(chunk.size());
    if (const auto init_variant = plan_next_step(/*clear_unused_variants=*/true)) {
      for (std::size_t k = 0; k < chunk.size(); ++k) owner_ports[k] = chunk[k].port_bytes;
      const std::array<std::uint32_t, 3> first_seq{0U, 1U,
                                                   static_cast<std::uint32_t>(2U + *init_variant)};
      const CombinedBatch init_batch{
          .owners = static_cast<std::uint32_t>(chunk.size()),
          .ports = combined_ports,
          .stages = combined_stages,
          .sequence = first_seq,
          .port_bytes = owner_ports,
      };
      const auto loop_status = RunCombinedLoopMulti(
          init_batch,
          [&](std::size_t current_stage, std::span<const std::span<const float>> owner_logits,
              std::vector<engine::StagedExecution::LoopPortUpdate>& next_ports,
              std::size_t& next_stage) -> bool {
            const std::size_t cur_variant = current_stage - 2U;
            const std::uint32_t stage_rows = canonical_rows[cur_variant];
            bool any_live = false;
            for (std::size_t k = 0; k < chunk.size(); ++k) {
              auto& cw = chunk[k];
              if (cw.done) continue;
              const std::size_t r = cw.req_index;
              if (!reqs[r].active) {
                cw.done = true;
                continue;
              }
              if (!is_live(r)) {
                fail_request(r, CancelledError("transcription cancelled during decoding"));
                cw.done = true;
                continue;
              }
              const auto raw = owner_logits[k];
              if (cw.step_is_prefix) {
                cw.pos += cw.step_active_rows;
                if (cw.pos < cw.pending_prefix.size()) {
                  any_live = true;
                  continue;
                }
                const std::uint32_t last_row = cw.step_active_rows - 1U;
                if (cw.needs_lang_detect) {
                  std::int32_t best_lang = ctrl.lang_to_id.begin()->second;
                  std::string best_code;
                  float best_score = -std::numeric_limits<float>::infinity();
                  for (const auto& [tag, id] : ctrl.lang_to_id) {
                    const std::size_t idx = (static_cast<std::size_t>(id) * stage_rows) + last_row;
                    if (id >= 0 && idx < raw.size() && raw[idx] > best_score) {
                      best_score = raw[idx];
                      best_lang = id;
                      best_code = tag;
                    }
                  }
                  cw.forced_lang = best_lang;
                  cw.needs_lang_detect = false;
                  if (reqs[r].active && out[r]->language.empty() && best_code.size() > 4) {
                    out[r]->language = best_code.substr(2, best_code.size() - 4);
                  }
                  cw.pending_prefix.push_back(best_lang);
                  cw.pending_prefix.push_back(requests[r]->translate ? *ctrl.translate_token_id
                                                                     : ctrl.transcribe_token_id);
                  cw.pending_prefix.push_back(ctrl.no_timestamps_token_id);
                  any_live = true;
                  continue;
                }
                // Prefix complete: select the first generated token from `last_row`.
                std::expected<std::int32_t, std::string> picked;
                if (reqs[r].temperature > 0.0F) {
                  picked = sample_row(r, cw, raw, stage_rows, last_row, /*is_first=*/true);
                } else {
                  picked = SelectWhisperGreedyRow(raw, stage_rows, last_row, ctrl.vocab_size,
                                                  allowed_mask.first);
                }
                if (!picked) {
                  fail_request(r, ServerError(picked.error()));
                  cw.done = true;
                  continue;
                }
                if (*picked == ctrl.eos_token_id || cw.pos >= ctrl.max_target_positions) {
                  cw.done = true;
                } else {
                  cw.generated.push_back(*picked);
                  cw.local_history.push_back(*picked);
                  cw.next_token = *picked;
                  any_live = true;
                }
                continue;
              }

              // Autoregressive decode step (1-row sampling or 1+w greedy verify).
              if (reqs[r].temperature > 0.0F) {
                ++cw.pos;
                auto picked = sample_row(r, cw, raw, stage_rows, /*row=*/0U, cw.generated.empty());
                if (!picked) {
                  fail_request(r, ServerError(picked.error()));
                  cw.done = true;
                  continue;
                }
                if (*picked == ctrl.eos_token_id || cw.pos >= ctrl.max_target_positions) {
                  cw.done = true;
                } else {
                  cw.generated.push_back(*picked);
                  cw.local_history.push_back(*picked);
                  cw.next_token = *picked;
                  any_live = true;
                }
                continue;
              }

              auto verified = VerifyWhisperGreedyRows(
                  raw, stage_rows, cw.pos, ctrl.max_target_positions, ctrl.eos_token_id,
                  cw.generated.empty(), cw.step_proposed, allowed_mask);
              if (!verified) {
                fail_request(r, ServerError(verified.error()));
                cw.done = true;
                continue;
              }
              cw.pos += verified->pos_advance;
              for (const std::int32_t tok : verified->emitted) {
                cw.generated.push_back(tok);
                cw.local_history.push_back(tok);
              }
              if (!cw.step_proposed.empty()) {
                cw.draft_ctrl.Observe(static_cast<std::uint32_t>(cw.step_proposed.size()),
                                      verified->accepted_drafts,
                                      /*complete=*/!verified->hit_eos_or_limit);
              }
              if (verified->hit_eos_or_limit) {
                cw.done = true;
              } else {
                cw.next_token = verified->next_token;
                any_live = true;
              }
            }
            if (!any_live) return false;
            const auto next_variant = plan_next_step(/*clear_unused_variants=*/false);
            if (!next_variant) return false;
            next_stage = 2U + *next_variant;
            const std::uint32_t tok_p = 4U + (3U * static_cast<std::uint32_t>(*next_variant));
            next_ports.reserve(chunk.size() * 3U);
            for (std::size_t k = 0; k < chunk.size(); ++k) {
              const std::uint32_t base = static_cast<std::uint32_t>(k) * ports_per_owner;
              next_ports.push_back({base + tok_p, chunk[k].port_bytes[tok_p]});
              next_ports.push_back({base + tok_p + 1U, chunk[k].port_bytes[tok_p + 1U]});
              next_ports.push_back({base + tok_p + 2U, chunk[k].port_bytes[tok_p + 2U]});
            }
            return true;
          },
          chunk_go_on);
      if (!loop_status) {
        for (auto& cw : chunk) {
          if (cw.done) continue;
          const std::size_t r = cw.req_index;
          if (!is_live(r))
            fail_request(r, CancelledError("transcription cancelled during decoding"));
          else
            fail_request(r, ServerError("whisper decoder failed: " + loop_status.error()));
          cw.done = true;
        }
      }
    }

    // Commit finished windows' generated tokens into per-request history (for
    // subsequent 30s windows) and cross-request Whisper history pool, then
    // decode tokens into each request's text.
    for (const auto& cw : chunk) {
      const std::size_t r = cw.req_index;
      if (!reqs[r].active) continue;
      if (!cw.generated.empty()) {
        reqs[r].history_tokens.insert(reqs[r].history_tokens.end(), cw.generated.begin(),
                                      cw.generated.end());
        reqs[r].history_tokens.push_back(execution::HistoryIndex::kBoundarySentinel);
        if (whisper_cross_history_) {
          whisper_cross_history_->AppendSegment(reqs[r].cross_key, reqs[r].conv_id, cw.generated);
        }
      }
      std::vector<tokenizer::TokenId> gen;
      for (const std::int32_t tok : cw.generated) {
        const auto id = static_cast<tokenizer::TokenId>(tok);
        if (id >= 0 && id < static_cast<tokenizer::TokenId>(ctrl.eos_token_id)) gen.push_back(id);
      }
      std::string piece;
      if (!gen.empty()) {
        std::string decoded;
        if (auto ok = whisper_tokenizer_->Decode(gen, {}, decoded); !ok) {
          fail_request(r, ServerError("whisper token decode failed: " + ok.error().ToString()));
          continue;
        }
        piece = TrimAscii(decoded);
      }
      if (!piece.empty()) {
        auto& result = *out[r];
        // These are the actual input window boundaries, not word alignments.
        api::AudioSegment segment;
        segment.id = static_cast<std::uint32_t>(result.segments.size());
        segment.start = static_cast<double>(cw.window.start) / mel.rate;
        segment.end = std::min(result.duration, static_cast<double>(cw.window.end) / mel.rate);
        segment.tokens.assign(gen.begin(), gen.end());
        segment.text = piece;
        segment.temperature = requests[r]->temperature;
        result.segments.push_back(std::move(segment));
        if (!result.text.empty()) piece.insert(piece.begin(), ' ');
        result.text.append(piece);
        if (requests[r]->stream && emit && !emit(r, piece))
          fail_request(r, CancelledError("transcription stream closed"));
      }
    }
  }

  return out;
}

// ------------------------------------------------------------------ Kokoro-82M

Status EngineSpeech::SetupKokoro() {
  const auto refuse = [this](std::string why) -> Status {
    why_not_ = std::move(why);
    return {};
  };
  if (token_config_.empty()) return refuse("the kokoro composition keeps no config.json");
  if (stages().typed.size() != 4)
    return refuse(std::format("kokoro expects 4 typed stages, got {}", stages().typed.size()));
  if (kokoro_voices_.empty() || !kokoro_voice_loader_)
    return refuse("the kokoro composition keeps no voice packs");
  auto vocab = chat::ReadKokoroVocab(token_config_);
  if (!vocab) return refuse(vocab.error());
  kokoro_ = std::move(*vocab);
  sample_rate_ = chat::kKokoroSampleRate;
  serves_ = true;
  why_not_.clear();
  return {};
}

std::vector<std::expected<std::vector<float>, api::Error>> EngineSpeech::SynthesizeKokoroBatch(
    std::span<const FrameInput* const> inputs, const std::function<bool()>& go_on,
    RequestMemory* memory) {
  const auto make_err = [](int status, std::string message, std::string_view type) {
    return api::Error{.status = status,
                      .type = std::string(type),
                      .message = std::move(message),
                      .param = {},
                      .code = std::string(type)};
  };
  const auto cancel_err = [&]() {
    return make_err(499, "speech cancelled during execution", "cancelled");
  };
  std::vector<std::expected<std::vector<float>, api::Error>> results(inputs.size());
  if (!kokoro_ || !kokoro_voice_loader_) {
    for (auto& slot : results)
      slot = std::unexpected(make_err(500, "kokoro is not initialized", "server_error"));
    return results;
  }
  static const auto hann = chat::KokoroHannWindow(chat::kKokoroStftNfft);

  struct ReqState {
    bool active = false;
    std::vector<float> waveform;
    MemoryCharge waveform_charge;
  };
  struct ChunkWork {
    std::size_t req = 0;
    std::size_t chunk_index = 0;
    std::uint32_t t_len = 0;
    std::span<const std::int32_t> input_ids;
    float speed = 1.0F;
    std::uint64_t seed = 0;
    bool zero_noise = false;
    std::array<float, 128> s_dec{};
    std::array<float, 128> s_style{};
    std::array<std::vector<std::byte>, 3> port_bytes;
    std::vector<float> pred_out;
    std::uint32_t f_len = 0;
    std::uint32_t f2_len = 0;
    std::uint32_t wav_len = 0;
    std::uint32_t stft_frames = 0;
    MemoryCharge chunk_charge;
    std::vector<float> en_asr;
    std::vector<float> acoustic_out;
    std::vector<float> sine_waves;
    std::vector<float> har_source;
    std::vector<float> har;
    std::shared_ptr<const std::vector<std::byte>> istft_bytes;
  };

  std::vector<ReqState> reqs(inputs.size());
  std::vector<ChunkWork> all_chunks;

  const auto item_live = [&](std::size_t r) -> bool {
    if (inputs[r]->go_on && !inputs[r]->go_on()) return false;
    if (go_on && !go_on()) return false;
    return true;
  };
  const auto fail_req = [&](std::size_t r, api::Error err) {
    if (!reqs[r].active) return;
    reqs[r].active = false;
    reqs[r].waveform.clear();
    reqs[r].waveform.shrink_to_fit();
    reqs[r].waveform_charge = {};
    results[r] = std::unexpected(std::move(err));
  };

  for (std::size_t r = 0; r < inputs.size(); ++r) {
    const FrameInput& item = *inputs[r];
    if (!item_live(r)) {
      results[r] = std::unexpected(cancel_err());
      continue;
    }
    // Load voice pack (cached per voice name).
    const std::vector<float>* pack = nullptr;
    {
      const std::scoped_lock lock(kokoro_voice_mutex_);
      auto it = kokoro_voice_cache_.find(item.kokoro_voice);
      if (it == kokoro_voice_cache_.end()) {
        auto loaded = kokoro_voice_loader_(item.kokoro_voice);
        if (!loaded) {
          results[r] = std::unexpected(make_err(500, loaded.error(), "server_error"));
          continue;
        }
        it = kokoro_voice_cache_.emplace(item.kokoro_voice, std::move(*loaded)).first;
      }
      pack = &it->second;
    }
    bool valid_chunks = true;
    const std::size_t first_chunk = all_chunks.size();
    for (std::size_t ci = 0; ci < item.kokoro_chunks.size(); ++ci) {
      const auto& chunk = item.kokoro_chunks[ci];
      const auto t_len = static_cast<std::uint32_t>(chunk.input_ids.size());
      if (t_len < 3 || chunk.phoneme_count == 0 || chunk.phoneme_count > chat::kKokoroVoiceRows) {
        valid_chunks = false;
        break;
      }
      ChunkWork cw;
      cw.req = r;
      cw.chunk_index = ci;
      cw.t_len = t_len;
      cw.input_ids = chunk.input_ids;
      cw.speed = item.speed;
      cw.seed = item.choice.seed + ci;
      cw.zero_noise = item.kokoro_zero_noise;
      const std::size_t row_off =
          static_cast<std::size_t>(chunk.phoneme_count - 1) * chat::kKokoroStyleDim;
      std::copy_n(pack->data() + row_off, 128, cw.s_dec.begin());
      std::copy_n(pack->data() + row_off + 128, 128, cw.s_style.begin());
      all_chunks.push_back(std::move(cw));
    }
    if (!valid_chunks) {
      all_chunks.resize(first_chunk);
      results[r] = std::unexpected(
          make_err(400, "invalid Kokoro phoneme chunk length", "invalid_request_error"));
      continue;
    }
    reqs[r].active = true;
  }

  const auto get_istft_bytes = [&](std::uint32_t stft_frames)
      -> std::expected<std::shared_ptr<const std::vector<std::byte>>, std::string> {
    {
      const std::scoped_lock lock(kokoro_istft_mutex_);
      if (const auto it = kokoro_istft_cache_.find(stft_frames); it != kokoro_istft_cache_.end()) {
        it->second.last_use = ++kokoro_istft_use_tick_;
        it->second.stamp = memory::StampUse();
        return it->second.bytes;
      }
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto istft_c =
        ir::MakeIstftConstants(chat::kKokoroStftNfft, chat::kKokoroStftHop, hann, stft_frames);
    if (!istft_c) return std::unexpected(istft_c.error());
    std::vector<float> packed;
    packed.reserve(istft_c->basis.size() + istft_c->overlap.size() + istft_c->envelope.size());
    packed.insert(packed.end(), istft_c->basis.begin(), istft_c->basis.end());
    packed.insert(packed.end(), istft_c->overlap.begin(), istft_c->overlap.end());
    packed.insert(packed.end(), istft_c->envelope.begin(), istft_c->envelope.end());
    const auto raw = std::as_bytes(std::span<const float>(packed));
    auto bytes = std::make_shared<std::vector<std::byte>>(raw.begin(), raw.end());
    const double build_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const std::uint64_t size = bytes->size();
    const bool budgeted = !node().open_for_setup() && node().budget().value() > 0;
    std::uint64_t charged = 0;
    if (budgeted) {
      if (!ChargeCache(size)) return bytes;
      charged = size;
    }
    std::shared_ptr<const std::vector<std::byte>> existing;
    {
      const std::scoped_lock lock(kokoro_istft_mutex_);
      auto [it, inserted] = kokoro_istft_cache_.try_emplace(
          stft_frames, KokoroIstftEntry{.bytes = bytes,
                                        .size_bytes = size,
                                        .charged_bytes = charged,
                                        .restore_seconds = build_seconds,
                                        .last_use = ++kokoro_istft_use_tick_,
                                        .stamp = memory::StampUse()});
      if (!inserted) {
        it->second.last_use = ++kokoro_istft_use_tick_;
        it->second.stamp = memory::StampUse();
        existing = it->second.bytes;
      }
    }
    if (existing) {
      ReleaseCache(charged);
      return existing;
    }
    return bytes;
  };

  constexpr std::size_t kWaveMax = components::kMaxSpatialOwners;
  for (std::size_t first = 0; first < all_chunks.size(); first += kWaveMax) {
    const std::size_t end = std::min(all_chunks.size(), first + kWaveMax);
    std::vector<std::size_t> live;
    live.reserve(end - first);
    for (std::size_t idx = first; idx < end; ++idx) {
      const std::size_t r = all_chunks[idx].req;
      if (!reqs[r].active) continue;
      if (!item_live(r)) {
        fail_req(r, cancel_err());
        continue;
      }
      live.push_back(idx);
    }
    if (live.empty()) continue;

    const auto filter_live = [&]() {
      std::erase_if(live, [&](std::size_t idx) {
        const std::size_t r = all_chunks[idx].req;
        if (!reqs[r].active) return true;
        if (!item_live(r)) {
          fail_req(r, cancel_err());
          return true;
        }
        return false;
      });
    };

    // Stage-by-stage execution across all live chunks in this wave: each stage
    // runs every live chunk with owners=1 before switching to the next segment,
    // so C2/C4 waves switch geometries only 4 times total and reuse the
    // already-captured owners=1 CUDA graphs with zero multi-owner compile/capture
    // stall and strict per-request error/cancel isolation.

    // Segment 0: Predictor.
    {
      const std::array<components::SpatialInput, 1> port_specs{components::SpatialInput{
          .owner = 0, .slot = 0, .shape = {1, 1, 128, 1}, .encoding = format::Encoding::kF32}};
      for (const std::size_t idx : live) {
        auto& cw = all_chunks[idx];
        const std::size_t r = cw.req;
        if (!reqs[r].active) continue;
        if (!item_live(r)) {
          fail_req(r, cancel_err());
          continue;
        }
        const auto s_bytes = std::as_bytes(std::span<const float>(cw.s_style));
        cw.port_bytes[0].assign(s_bytes.begin(), s_bytes.end());
        const PipelineOwner owner{
            .rows = cw.t_len,
            .staged = std::as_bytes(cw.input_ids),
            .shape = components::SpatialShape{1, cw.t_len, 1, 1},
            .ports = port_specs,
            .port_bytes = std::span<const std::vector<std::byte>>(cw.port_bytes.data(), 1),
            .segment = 0,
        };
        auto out0 = RunSegment(std::span(&owner, 1), [&] { return item_live(r); });
        if (!out0) {
          fail_req(r, !item_live(r) ? cancel_err()
                                    : make_err(500, "kokoro predictor failed: " + out0.error(),
                                               "server_error"));
          continue;
        }
        cw.pred_out = std::move(out0->front().values);
        if (cw.pred_out.size() != std::size_t{cw.t_len} * 1202) {
          fail_req(r, make_err(500, "kokoro predictor output size mismatch", "server_error"));
        }
      }
    }

    filter_live();
    if (live.empty()) continue;

    // Host duration alignment + memory charge for each live chunk.
    for (const std::size_t idx : live) {
      auto& cw = all_chunks[idx];
      if (!reqs[cw.req].active) continue;
      std::vector<std::uint32_t> pred_dur(cw.t_len, 1);
      std::uint64_t total_frames = 0;
      bool bad_dur = false;
      for (std::uint32_t t = 0; t < cw.t_len; ++t) {
        double dur = 0.0;
        for (std::uint32_t k = 0; k < 50; ++k) {
          const auto logit =
              static_cast<double>(cw.pred_out[(std::size_t{1152 + k} * cw.t_len) + t]);
          dur += 1.0 / (1.0 + std::exp(-logit));
        }
        dur /= static_cast<double>(cw.speed);
        if (!std::isfinite(dur) || dur > 65536.0) {
          bad_dur = true;
          break;
        }
        const auto d_int = static_cast<std::int64_t>(std::nearbyint(dur));
        pred_dur[t] = static_cast<std::uint32_t>(std::max<std::int64_t>(1, d_int));
        total_frames += pred_dur[t];
      }
      if (bad_dur || total_frames == 0 || total_frames > 65536) {
        fail_req(cw.req, make_err(400, "kokoro predicted frame count out of bounds",
                                  "invalid_request_error"));
        continue;
      }
      cw.f_len = static_cast<std::uint32_t>(total_frames);
      cw.f2_len = cw.f_len * 2;
      cw.wav_len = cw.f2_len * chat::kKokoroUpsampleScale;
      cw.stft_frames = (cw.wav_len / chat::kKokoroStftHop) + 1;
      const std::uint64_t istft_elems =
          (std::uint64_t{2} * ((chat::kKokoroStftNfft / 2) + 1) * chat::kKokoroStftNfft) +
          (std::uint64_t{chat::kKokoroStftNfft} * chat::kKokoroStftNfft) + cw.wav_len;
      const std::uint64_t host_bytes =
          (std::uint64_t{cw.f_len} * 1152 * sizeof(float)) +
          (std::uint64_t{cw.f2_len} * 513 * sizeof(float)) +
          (std::uint64_t{cw.wav_len} * chat::kKokoroHarmonics * sizeof(float)) +
          (std::uint64_t{cw.wav_len} * sizeof(float)) +
          ((std::uint64_t{cw.wav_len} + chat::kKokoroStftNfft) * sizeof(float)) +
          (std::uint64_t{cw.stft_frames} * 22 * sizeof(float) * 2) +
          (istft_elems * sizeof(float) * 2) + (std::uint64_t{128} * sizeof(float) * 2);
      if (memory != nullptr && !cw.chunk_charge.Add(*memory, host_bytes)) {
        fail_req(cw.req, api::MemoryRefusal(*memory, host_bytes, "kokoro synthesis chunk"));
        continue;
      }
      cw.en_asr.assign(std::size_t{cw.f_len} * 1152, 0.0F);
      for (std::uint32_t c = 0; c < 1152; ++c) {
        float* dst = cw.en_asr.data() + (std::size_t{c} * cw.f_len);
        const float* src = cw.pred_out.data() + (std::size_t{c} * cw.t_len);
        std::size_t off = 0;
        for (std::uint32_t t = 0; t < cw.t_len; ++t) {
          std::fill_n(dst + off, pred_dur[t], src[t]);
          off += pred_dur[t];
        }
      }
      cw.pred_out.clear();
      cw.pred_out.shrink_to_fit();
    }

    filter_live();
    if (live.empty()) continue;

    // Segment 1: Acoustic.
    {
      const std::array<components::SpatialInput, 2> port_specs{
          components::SpatialInput{
              .owner = 0, .slot = 0, .shape = {1, 1, 128, 1}, .encoding = format::Encoding::kF32},
          components::SpatialInput{
              .owner = 0, .slot = 1, .shape = {1, 1, 128, 1}, .encoding = format::Encoding::kF32},
      };
      for (const std::size_t idx : live) {
        auto& cw = all_chunks[idx];
        const std::size_t r = cw.req;
        if (!reqs[r].active) continue;
        if (!item_live(r)) {
          fail_req(r, cancel_err());
          continue;
        }
        const auto s0 = std::as_bytes(std::span<const float>(cw.s_style));
        const auto s1 = std::as_bytes(std::span<const float>(cw.s_dec));
        cw.port_bytes[0].assign(s0.begin(), s0.end());
        cw.port_bytes[1].assign(s1.begin(), s1.end());
        const PipelineOwner owner{
            .rows = cw.f_len,
            .staged = std::as_bytes(std::span<const float>(cw.en_asr)),
            .shape = components::SpatialShape{cw.f_len, 1, 1152, 1},
            .ports = port_specs,
            .port_bytes = std::span<const std::vector<std::byte>>(cw.port_bytes.data(), 2),
            .segment = 1,
        };
        auto out1 = RunSegment(std::span(&owner, 1), [&] { return item_live(r); });
        cw.en_asr.clear();
        cw.en_asr.shrink_to_fit();
        if (!out1) {
          fail_req(r, !item_live(r) ? cancel_err()
                                    : make_err(500, "kokoro acoustic stage failed: " + out1.error(),
                                               "server_error"));
          continue;
        }
        cw.acoustic_out = std::move(out1->front().values);
        if (cw.acoustic_out.size() != std::size_t{cw.f2_len} * 513) {
          fail_req(r, make_err(500, "kokoro acoustic output size mismatch", "server_error"));
        }
      }
    }

    filter_live();
    if (live.empty()) continue;

    // Probe segment 2's 10-float affine source weights (9 weights + 1 bias) once
    // per load so SineGen + source projection + tanh run fused on the host with
    // zero 9x intermediate buffer or GPU round-trip.
    if (!kokoro_source_probed_) {
      kokoro_source_probed_ = true;
      constexpr std::uint32_t kProbeRows = chat::kKokoroHarmonics + 1;
      constexpr float kProbeEps = 0.01F;
      std::vector<float> probe_in(std::size_t{kProbeRows} * chat::kKokoroHarmonics, 0.0F);
      for (std::uint32_t h = 0; h < chat::kKokoroHarmonics; ++h) {
        probe_in[(std::size_t{h} * kProbeRows) + (h + 1)] = kProbeEps;
      }
      const PipelineOwner probe_owner{
          .rows = kProbeRows,
          .staged = std::as_bytes(std::span<const float>(probe_in)),
          .shape = components::SpatialShape{kProbeRows, 1, chat::kKokoroHarmonics, 1},
          .segment = 2,
      };
      if (auto probe_out = RunSegment(std::span(&probe_owner, 1), go_on);
          probe_out && probe_out->front().values.size() == kProbeRows) {
        const auto& y = probe_out->front().values;
        bool ok = std::isfinite(y[0]) && std::abs(y[0]) < 0.99F;
        const double b = ok ? std::atanh(static_cast<double>(y[0])) : 0.0;
        std::array<float, chat::kKokoroHarmonics> w{};
        for (std::uint32_t h = 0; ok && h < chat::kKokoroHarmonics; ++h) {
          if (!std::isfinite(y[h + 1]) || std::abs(y[h + 1]) >= 0.99F) {
            ok = false;
            break;
          }
          w[h] = static_cast<float>((std::atanh(static_cast<double>(y[h + 1])) - b) / kProbeEps);
        }
        if (ok) {
          kokoro_source_weights_ = w;
          kokoro_source_bias_ = static_cast<float>(b);
          kokoro_source_ready_ = true;
        }
      }
    }
    // Host SineGen -> Segment 2 (fused on host when probed, else GPU fallback).
    {
      for (const std::size_t idx : live) {
        auto& cw = all_chunks[idx];
        const std::size_t r = cw.req;
        if (!reqs[r].active) continue;
        if (!item_live(r)) {
          fail_req(r, cancel_err());
          continue;
        }
        const std::span<const float> f0_pred(
            cw.acoustic_out.data() + (std::size_t{cw.f2_len} * 512), cw.f2_len);
        if (kokoro_source_ready_) {
          cw.har_source = chat::KokoroSineSource(f0_pred, cw.seed, cw.zero_noise,
                                                 kokoro_source_weights_, kokoro_source_bias_);
          continue;
        }
        cw.sine_waves = chat::KokoroSineGen(f0_pred, cw.seed, cw.zero_noise);
        const PipelineOwner owner{
            .rows = cw.wav_len,
            .staged = std::as_bytes(std::span<const float>(cw.sine_waves)),
            .shape = components::SpatialShape{cw.wav_len, 1, chat::kKokoroHarmonics, 1},
            .segment = 2,
        };
        auto out2 = RunSegment(std::span(&owner, 1), [&] { return item_live(r); });
        cw.sine_waves.clear();
        cw.sine_waves.shrink_to_fit();
        if (!out2) {
          fail_req(r, !item_live(r) ? cancel_err()
                                    : make_err(500, "kokoro source stage failed: " + out2.error(),
                                               "server_error"));
          continue;
        }
        cw.har_source = std::move(out2->front().values);
        if (cw.har_source.size() != cw.wav_len) {
          fail_req(r, make_err(500, "kokoro source output size mismatch", "server_error"));
        }
      }
    }

    filter_live();
    if (live.empty()) continue;

    // Host forward STFT + cached packed iSTFT constants -> Segment 3 (generator).
    {
      for (const std::size_t idx : live) {
        auto& cw = all_chunks[idx];
        const std::size_t r = cw.req;
        if (!reqs[r].active) continue;
        if (!item_live(r)) {
          fail_req(r, cancel_err());
          continue;
        }
        cw.har = chat::KokoroForwardStft(cw.har_source);
        cw.har_source.clear();
        cw.har_source.shrink_to_fit();
        auto istft_b = get_istft_bytes(cw.stft_frames);
        if (!istft_b) {
          fail_req(r, make_err(500, "kokoro istft constants: " + istft_b.error(), "server_error"));
          continue;
        }
        cw.istft_bytes = std::move(*istft_b);
        const std::size_t istft_floats = cw.istft_bytes->size() / sizeof(float);
        const std::array<components::SpatialInput, 3> port_specs{
            components::SpatialInput{
                .owner = 0, .slot = 0, .shape = {1, 1, 128, 1}, .encoding = format::Encoding::kF32},
            components::SpatialInput{.owner = 0,
                                     .slot = 1,
                                     .shape = {cw.stft_frames, 1, 22, 1},
                                     .encoding = format::Encoding::kF32},
            components::SpatialInput{.owner = 0,
                                     .slot = 2,
                                     .shape = {istft_floats, 1, 1, 1},
                                     .encoding = format::Encoding::kF32},
        };
        const auto s_b = std::as_bytes(std::span<const float>(cw.s_dec));
        const auto h_b = std::as_bytes(std::span<const float>(cw.har));
        cw.port_bytes[0].assign(s_b.begin(), s_b.end());
        cw.port_bytes[1].assign(h_b.begin(), h_b.end());
        cw.port_bytes[2] = *cw.istft_bytes;
        const std::span<const float> dec_x(cw.acoustic_out.data(), std::size_t{cw.f2_len} * 512);
        const PipelineOwner owner{
            .rows = cw.f2_len,
            .staged = std::as_bytes(dec_x),
            .shape = components::SpatialShape{cw.f2_len, 1, 512, 1},
            .ports = port_specs,
            .port_bytes = cw.port_bytes,
            .segment = 3,
        };
        auto out3 = RunSegment(std::span(&owner, 1), [&] { return item_live(r); });
        if (!out3) {
          fail_req(r, !item_live(r)
                          ? cancel_err()
                          : make_err(500, "kokoro generator stage failed: " + out3.error(),
                                     "server_error"));
          continue;
        }
        const auto& wav = out3->front().values;
        const std::uint64_t wav_bytes = std::uint64_t{wav.size()} * sizeof(float);
        if (memory != nullptr && !reqs[r].waveform_charge.Add(*memory, wav_bytes)) {
          fail_req(r, api::MemoryRefusal(*memory, wav_bytes, "kokoro cumulative waveform"));
          continue;
        }
        reqs[r].waveform.insert(reqs[r].waveform.end(), wav.begin(), wav.end());
      }
    }
    // Release per-wave chunk scratch before starting the next wave.
    for (std::size_t idx = first; idx < end; ++idx) {
      all_chunks[idx] = {};
    }
  }

  for (std::size_t r = 0; r < inputs.size(); ++r) {
    if (reqs[r].active) results[r] = std::move(reqs[r].waveform);
  }
  return results;
}

std::expected<std::vector<std::vector<float>>, std::string> EngineSpeech::SynthesizeKokoro(
    std::span<const FrameInput* const> inputs, const std::function<bool()>& go_on,
    RequestMemory* memory) {
  auto per = SynthesizeKokoroBatch(inputs, go_on, memory);
  std::vector<std::vector<float>> outputs;
  outputs.reserve(per.size());
  for (auto& slot : per) {
    if (!slot) return std::unexpected(slot.error().message);
    outputs.push_back(std::move(*slot));
  }
  return outputs;
}

namespace {
constexpr std::uint64_t kVoiceCacheCandidate = std::uint64_t{1} << 61U;
// Kokoro ISTFT constant cache entries (bit 58, below bit 61/62/63).
constexpr std::uint64_t kKokoroIstftCandidateBit = std::uint64_t{1} << 58U;
constexpr std::uint64_t kKokoroIstftUpperMask =
    (std::uint64_t{1} << 63U) | (std::uint64_t{1} << 62U) | kVoiceCacheCandidate;
}  // namespace

bool EngineSpeech::ChargeCache(std::uint64_t bytes) {
  if (bytes == 0) return true;
  const std::uint64_t budget = node().budget().value();
  if (node().open_for_setup() || budget == 0) return false;
  if (!cache_allowance_) {
    std::uint64_t initial = 0;
    if (__builtin_add_overflow(bytes, engine::ExecutionMetadataAllowance::OverheadBytes(),
                               &initial)) {
      return false;
    }
    auto admitted = node().AdmitMetadata(initial, budget);
    if (!admitted) return false;
    if (!(*admitted)->Charge(bytes)) return false;
    cache_allowance_ = std::move(*admitted);
    return true;
  }
  return serving_support::ChargeExecutionMetadata(cache_allowance_, bytes, &node(), budget);
}

void EngineSpeech::ReleaseCache(std::uint64_t bytes) {
  if (!cache_allowance_ || bytes == 0) return;
  cache_allowance_->Release(bytes);
  std::ignore = serving_support::TrimExecutionMetadata(cache_allowance_, node());
}

void EngineSpeech::ReconcileVoiceCacheCharge() {
  const std::uint64_t live = voices_.bytes();
  std::uint64_t excess = 0;
  {
    const std::scoped_lock lock(voice_reclaim_mutex_);
    if (live < voice_cache_charged_bytes_) {
      excess = voice_cache_charged_bytes_ - live;
      voice_cache_charged_bytes_ = live;
    }
    if (live == 0) voice_cache_restore_seconds_ = 0.0;
  }
  ReleaseCache(excess);
}

void EngineSpeech::ReclaimCandidates(std::uint32_t owner, bool running,
                                     std::vector<memory::ReclaimCandidate>& out) {
  const auto first = out.size();
  EnginePipeline::ReclaimCandidates(owner, running, out);
  std::size_t kept = first;
  for (std::size_t i = first; i < out.size(); ++i) {
    const std::uint64_t cid = out[i].id;
    const bool collides_voice = cid == kVoiceCacheCandidate;
    const bool collides_istft =
        (cid & kKokoroIstftUpperMask) == 0 && (cid & kKokoroIstftCandidateBit) != 0;
    if (!collides_voice && !collides_istft) out[kept++] = out[i];
  }
  out.resize(kept);
  const std::uint64_t voice_bytes = voices_.bytes();
  {
    const std::scoped_lock lock(voice_reclaim_mutex_);
    const std::uint64_t reclaimable = std::min(voice_bytes, voice_cache_charged_bytes_);
    if (reclaimable > 0) {
      memory::ReclaimCandidate cand{.kind = memory::ReclaimKind::kTokenHistory,
                                    .owner = owner,
                                    .id = kVoiceCacheCandidate,
                                    .bytes = reclaimable,
                                    .last_use = voice_cache_last_use_,
                                    .restore_seconds = voice_cache_restore_seconds_,
                                    .running = running,
                                    .in_device_domain = true};
      if (voice_cache_stamp_.at != std::chrono::steady_clock::time_point{}) {
        memory::SetUse(cand, voice_cache_stamp_);
      }
      out.push_back(cand);
    }
  }
  {
    const std::scoped_lock lock(kokoro_istft_mutex_);
    for (const auto& [stft_frames, entry] : kokoro_istft_cache_) {
      if (!entry.bytes || entry.bytes.use_count() != 1 || entry.charged_bytes == 0) continue;
      memory::ReclaimCandidate cand{.kind = memory::ReclaimKind::kTokenHistory,
                                    .owner = owner,
                                    .id = kKokoroIstftCandidateBit | std::uint64_t{stft_frames},
                                    .bytes = entry.charged_bytes,
                                    .last_use = entry.last_use,
                                    .restore_seconds = entry.restore_seconds,
                                    .running = running,
                                    .in_device_domain = true};
      if (entry.stamp.at != std::chrono::steady_clock::time_point{}) {
        memory::SetUse(cand, entry.stamp);
      }
      out.push_back(cand);
    }
  }
}

std::uint64_t EngineSpeech::Reclaim(memory::ReclaimKind kind, std::uint64_t id) {
  if (kind == memory::ReclaimKind::kTokenHistory && id == kVoiceCacheCandidate) {
    std::ignore = voices_.Trim(0);
    std::uint64_t charged = 0;
    {
      const std::scoped_lock lock(voice_reclaim_mutex_);
      charged = std::exchange(voice_cache_charged_bytes_, 0);
      if (voices_.bytes() == 0) voice_cache_restore_seconds_ = 0.0;
    }
    ReleaseCache(charged);
    return charged;
  }
  if (kind == memory::ReclaimKind::kTokenHistory && (id & kKokoroIstftUpperMask) == 0 &&
      (id & kKokoroIstftCandidateBit) != 0) {
    const auto stft_frames = static_cast<std::uint32_t>(id & ~kKokoroIstftCandidateBit);
    std::uint64_t charged = 0;
    {
      const std::scoped_lock lock(kokoro_istft_mutex_);
      const auto it = kokoro_istft_cache_.find(stft_frames);
      if (it == kokoro_istft_cache_.end() || !it->second.bytes ||
          it->second.bytes.use_count() != 1) {
        return 0;
      }
      charged = it->second.charged_bytes;
      kokoro_istft_cache_.erase(it);
    }
    ReleaseCache(charged);
    return charged;
  }
  return EnginePipeline::Reclaim(kind, id);
}

void EngineSpeech::DropPlans() {
  EnginePipeline::DropPlans();
  std::uint64_t to_release = 0;
  std::ignore = voices_.Trim(0);
  {
    const std::scoped_lock lock(voice_reclaim_mutex_);
    to_release += std::exchange(voice_cache_charged_bytes_, 0);
    if (voices_.bytes() == 0) voice_cache_restore_seconds_ = 0.0;
  }
  {
    const std::scoped_lock lock(kokoro_istft_mutex_);
    for (auto it = kokoro_istft_cache_.begin(); it != kokoro_istft_cache_.end();) {
      if (it->second.bytes && it->second.bytes.use_count() == 1) {
        to_release += it->second.charged_bytes;
        it = kokoro_istft_cache_.erase(it);
      } else {
        ++it;
      }
    }
  }
  if (whisper_cross_history_) whisper_cross_history_->ClearAll();
  ReleaseCache(to_release);
}

}  // namespace llmp::runtime
