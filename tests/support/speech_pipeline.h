// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The speech TTS test support pipeline (M3.5; docs/plan.md lines 2306–2349;
// D-010, D-080, D-101): Breeze-TTS-2, Qwen3-TTS 12Hz variants, Kokoro-82M,
// fallback rule-based English phoneme table for tests and IPA tokenizer,
// bounded LRU voice cache keyed by (voice_id, codebook_hz, hidden_size, sha256_hex),
// priority first-frame streaming schedule with left-context overlap-trim,
// classifier-free guidance, and speech latency telemetry.

#ifndef LLMP_MODEL_SPEECH_PIPELINE_H_
#define LLMP_MODEL_SPEECH_PIPELINE_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace llmp::model {

// ------------------------------------------------------------- breeze-tts-2

struct BreezeTtsConfigInfo {
  std::string model_type;                   // "breeze"
  std::uint32_t audio_num_codebooks = 0;    // 16
  std::uint32_t audio_vocab_size = 0;       // 2051
  std::uint32_t audio_token_id = 0;         // 262144
  std::uint32_t audio_eos_token_id = 0;     // 262145
  std::uint32_t codebook_eos_token_id = 0;  // 0
  std::uint32_t codebook_pad_token_id = 0;  // 2050
  double codec_frame_rate = 0.0;            // 12.5
  std::uint32_t codec_sample_rate = 0;      // 24000
  std::uint32_t codec_codebook_size = 0;    // 2048
  std::uint32_t codec_codebook_dim = 0;     // 256
  std::uint32_t text_encoder_layers = 0;    // 26
  std::uint32_t decoder_layers = 0;         // 28
  std::uint32_t decoder_hidden_size = 0;    // 2048
};

std::expected<BreezeTtsConfigInfo, std::string> InspectBreezeTtsConfig(std::string_view json_text);

// ----------------------------------------------------------------- qwen3-tts

struct Qwen3TtsConfigInfo {
  std::string model_type;              // "qwen3_tts"
  std::string tts_model_size;          // "0b6" or "1b7"
  std::string tts_model_type;          // "base", "custom_voice", or "voice_design"
  std::uint32_t tts_bos_token_id = 0;  // 151672
  std::uint32_t tts_eos_token_id = 0;  // 151673
  std::uint32_t tts_pad_token_id = 0;  // 151671
  std::uint32_t speaker_enc_dim = 0;   // 1024 (0.6B-Base) or 2048 (1.7B-Base), 0 otherwise
  std::uint32_t speaker_sample_rate = 24000;
  std::uint32_t talker_layers = 0;
  std::uint32_t talker_hidden_size = 0;
  std::uint32_t code_predictor_layers = 0;
};

std::expected<Qwen3TtsConfigInfo, std::string> InspectQwen3TtsConfig(std::string_view json_text);

// ------------------------------------------------------- qwen3-tts-tokenizer

struct Qwen3TtsTokenizerConfigInfo {
  std::string model_type;                        // "qwen3_tts_tokenizer_12hz"
  std::uint32_t input_sample_rate = 0;           // 24000
  std::uint32_t output_sample_rate = 0;          // 24000
  std::uint32_t decode_upsample_rate = 0;        // 1920
  std::uint32_t encode_downsample_rate = 0;      // 1920
  std::uint32_t num_quantizers = 0;              // 16
  std::uint32_t num_semantic_quantizers = 0;     // 1
  std::uint32_t semantic_codebook_size = 0;      // 4096
  std::uint32_t codebook_size = 0;               // 2048
  std::vector<std::uint32_t> upsample_rates;     // {8, 5, 4, 3}
  std::vector<std::uint32_t> upsampling_ratios;  // {2, 2}
};

std::expected<Qwen3TtsTokenizerConfigInfo, std::string> InspectQwen3TtsTokenizerConfig(
    std::string_view json_text);

// ---------------------------------------------------------------- kokoro-82m

struct KokoroConfigInfo {
  std::uint32_t hidden_dim = 0;                     // 512
  std::uint32_t style_dim = 0;                      // 128
  std::uint32_t n_mels = 0;                         // 80
  std::uint32_t n_token = 0;                        // 178
  std::uint32_t plbert_layers = 0;                  // 12
  std::uint32_t plbert_hidden_size = 0;             // 768
  std::vector<std::uint32_t> istft_upsample_rates;  // {10, 6}
  std::uint32_t istft_hop_size = 0;                 // 5
  std::uint32_t istft_n_fft = 0;                    // 20
  std::unordered_map<std::string, std::int32_t> vocab;
};

std::expected<KokoroConfigInfo, std::string> InspectKokoroConfig(std::string_view json_text);

// Longest-match UTF-8 symbol tokenizer over Kokoro's vocab map, framed by pad token 0.
std::expected<std::vector<std::int32_t>, std::string> KokoroTokenizeIpa(
    std::string_view ipa_utf8, const std::unordered_map<std::string, std::int32_t>& vocab);

// Fallback rule-based English phoneme converter for tests (not a full G2P engine).
std::string KokoroEnglishToIpa(std::string_view english_text);

// --------------------------------------------------------------- voice cache

struct SpeechVoiceCacheKey {
  std::string voice_id;
  std::uint32_t codebook_hz = 12;
  std::uint32_t hidden_size = 0;
  std::string sha256_hex;

  bool operator==(const SpeechVoiceCacheKey&) const = default;
};

struct SpeechVoiceCacheKeyHash {
  std::size_t operator()(const SpeechVoiceCacheKey& k) const noexcept {
    std::size_t h = std::hash<std::string>{}(k.voice_id);
    h ^= std::hash<std::uint32_t>{}(k.codebook_hz) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<std::uint32_t>{}(k.hidden_size) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<std::string>{}(k.sha256_hex) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

struct CachedVoiceEntry {
  std::string voice_id;
  std::uint32_t codebook_hz = 12;
  std::uint32_t hidden_size = 0;
  std::string sha256_hex;
  std::vector<float> speaker_embedding;
  std::vector<std::int32_t> reference_codec_frames;
  std::string reference_text;
  std::uint32_t sample_rate = 24000;

  std::size_t ByteSize() const noexcept {
    return voice_id.size() + sha256_hex.size() + reference_text.size() +
           speaker_embedding.size() * sizeof(float) +
           reference_codec_frames.size() * sizeof(std::int32_t);
  }

  SpeechVoiceCacheKey Key() const {
    return SpeechVoiceCacheKey{
        .voice_id = voice_id,
        .codebook_hz = codebook_hz,
        .hidden_size =
            hidden_size != 0 ? hidden_size : static_cast<std::uint32_t>(speaker_embedding.size()),
        .sha256_hex = sha256_hex,
    };
  }
};

using SpeakerEncoderFn = std::function<std::expected<std::vector<float>, std::string>(
    std::span<const float> reference_pcm, std::uint32_t sample_rate, std::uint32_t embedding_dim)>;
using CodecEncoderFn = std::function<std::expected<std::vector<std::int32_t>, std::string>(
    std::span<const float> reference_pcm, std::uint32_t sample_rate, std::uint32_t num_codebooks)>;

class SpeechVoiceCache {
 public:
  static constexpr std::size_t kDefaultMaxEntries = 64;
  static constexpr std::size_t kDefaultMaxBytes = 16ULL * 1024ULL * 1024ULL;

  explicit SpeechVoiceCache(std::size_t max_entries = kDefaultMaxEntries,
                            std::size_t max_bytes = kDefaultMaxBytes);

  void set_max_entries(std::size_t max_entries);
  std::size_t max_entries() const;
  void set_max_bytes(std::size_t max_bytes);
  std::size_t max_bytes() const;
  std::size_t used_bytes() const;
  std::size_t size() const;

  void SetEncoders(SpeakerEncoderFn speaker_encoder, CodecEncoderFn codec_encoder = {});
  void UpsertVoice(CachedVoiceEntry entry);
  void PutVoice(CachedVoiceEntry entry);
  std::optional<CachedVoiceEntry> FindVoice(std::string_view voice_id) const;
  std::optional<CachedVoiceEntry> FindVoiceByKey(const SpeechVoiceCacheKey& key) const;
  std::vector<std::string> ListVoiceNames() const;

  std::expected<CachedVoiceEntry, std::string> GetOrComputeClonedVoice(
      std::span<const float> reference_pcm, std::uint32_t sample_rate,
      std::string_view reference_text = "", std::uint32_t embedding_dim = 1024,
      std::uint32_t num_codebooks = 16);

 private:
  void InsertOrAssignLocked(CachedVoiceEntry entry);
  void EvictOverflowLocked();
  void TouchLruLocked(const SpeechVoiceCacheKey& key) const;

  mutable std::mutex mutex_;
  std::size_t max_entries_ = kDefaultMaxEntries;
  std::size_t max_bytes_ = kDefaultMaxBytes;
  std::size_t used_bytes_ = 0;
  std::uint64_t encoder_generation_ = 0;
  SpeakerEncoderFn speaker_encoder_;
  CodecEncoderFn codec_encoder_;
  mutable std::vector<SpeechVoiceCacheKey> lru_order_;
  std::unordered_map<SpeechVoiceCacheKey, CachedVoiceEntry, SpeechVoiceCacheKeyHash> entries_;
};

// ------------------------------------------------ priority streaming chunking

struct SpeechChunkSpec {
  std::uint32_t chunk_index = 0;
  std::uint32_t start_frame = 0;
  std::uint32_t num_frames = 0;
  std::uint32_t left_context_frames = 0;
  std::uint32_t pcm_samples = 0;
  std::uint32_t trim_pcm_samples = 0;
  bool high_priority_first_chunk = false;
};

std::expected<std::vector<SpeechChunkSpec>, std::string> PlanQwen3TtsChunkSchedule(
    std::uint32_t total_codec_frames, std::uint32_t max_chunk_frames = 8,
    std::uint32_t upsample_rate = 1920, std::uint32_t max_left_context_frames = 4);
inline std::expected<std::vector<SpeechChunkSpec>, std::string> BuildQwen3TtsChunkSchedule(
    std::uint32_t total_codec_frames, std::uint32_t max_chunk_frames = 8,
    std::uint32_t upsample_rate = 1920, std::uint32_t max_left_context_frames = 4) {
  return PlanQwen3TtsChunkSchedule(total_codec_frames, max_chunk_frames, upsample_rate,
                                   max_left_context_frames);
}

// ------------------------------------------------ classifier-free guidance

std::expected<std::vector<float>, std::string> ApplyClassifierFreeGuidanceLogits(
    std::span<const float> cond_logits, std::span<const float> uncond_logits, float guidance_scale);

// ----------------------------------------------------------------- telemetry

struct SpeechLatencyMetrics {
  double time_to_first_audio_ms = 0.0;
  double total_synthesis_ms = 0.0;
  double audio_duration_ms = 0.0;
  double real_time_factor = 0.0;
};

std::expected<SpeechLatencyMetrics, std::string> ComputeSpeechLatencyMetrics(
    double first_chunk_ms, double total_synthesis_ms, std::uint64_t total_samples,
    std::uint32_t sample_rate = 24000);

}  // namespace llmp::model

#endif  // LLMP_MODEL_SPEECH_PIPELINE_H_
