// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "support/speech_pipeline.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace llmp::model {
namespace {

std::string ReadFileToString(const std::string& path) {
  std::ifstream file(path);
  if (!file.is_open()) return {};
  std::stringstream ss;
  ss << file.rdbuf();
  return ss.str();
}

// ============================================================================
// 1. Breeze-TTS-2 Config Inspection
// ============================================================================

TEST(SpeechPipelineTest, InspectBreezeTtsConfigSynthetic) {
  const std::string json = R"({
    "model_type": "breeze",
    "audio_num_codebooks": 16,
    "audio_vocab_size": 2051,
    "audio_token_id": 262144,
    "audio_eos_token_id": 262145,
    "codebook_eos_token_id": 0,
    "codebook_pad_token_id": 2050,
    "num_hidden_layers": 28,
    "hidden_size": 2048,
    "text_encoder_config": {
      "num_hidden_layers": 26
    },
    "codec_config": {
      "_frame_rate": 12.5,
      "sampling_rate": 24000,
      "codebook_size": 2048,
      "codebook_dim": 256
    }
  })";

  const auto res = InspectBreezeTtsConfig(json);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->model_type, "breeze");
  EXPECT_EQ(res->audio_num_codebooks, 16U);
  EXPECT_EQ(res->audio_vocab_size, 2051U);
  EXPECT_EQ(res->audio_token_id, 262144U);
  EXPECT_EQ(res->audio_eos_token_id, 262145U);
  EXPECT_EQ(res->codebook_eos_token_id, 0U);
  EXPECT_EQ(res->codebook_pad_token_id, 2050U);
  EXPECT_DOUBLE_EQ(res->codec_frame_rate, 12.5);
  EXPECT_EQ(res->codec_sample_rate, 24000U);
  EXPECT_EQ(res->codec_codebook_size, 2048U);
  EXPECT_EQ(res->codec_codebook_dim, 256U);
  EXPECT_EQ(res->text_encoder_layers, 26U);
  EXPECT_EQ(res->decoder_layers, 28U);
  EXPECT_EQ(res->decoder_hidden_size, 2048U);

  // Mismatch error
  const auto bad = InspectBreezeTtsConfig(R"({"model_type": "other"})");
  EXPECT_FALSE(bad.has_value());
}

TEST(SpeechPipelineTest, InspectBreezeTtsConfigRealCheckpoint) {
  const std::string path =
      "/mnt/llm/checkpoints/hf/BreezeBlue/Breeze-TTS-2@3e28c5151381a722f1d8661b4118c298caa77aa4/"
      "config.json";
  ASSERT_TRUE(std::filesystem::exists(path)) << "Checkpoint not found on /mnt/llm: " << path;
  const std::string json = ReadFileToString(path);
  ASSERT_FALSE(json.empty());

  const auto res = InspectBreezeTtsConfig(json);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->model_type, "breeze");
  EXPECT_EQ(res->audio_num_codebooks, 16U);
  EXPECT_EQ(res->audio_vocab_size, 2051U);
  EXPECT_EQ(res->audio_token_id, 262144U);
  EXPECT_EQ(res->audio_eos_token_id, 262145U);
  EXPECT_EQ(res->codebook_eos_token_id, 0U);
  EXPECT_EQ(res->codebook_pad_token_id, 2050U);
  EXPECT_DOUBLE_EQ(res->codec_frame_rate, 12.5);
  EXPECT_EQ(res->codec_sample_rate, 24000U);
  EXPECT_EQ(res->codec_codebook_size, 2048U);
  EXPECT_EQ(res->codec_codebook_dim, 256U);
  EXPECT_EQ(res->text_encoder_layers, 26U);
  EXPECT_EQ(res->decoder_layers, 28U);
  EXPECT_EQ(res->decoder_hidden_size, 2048U);
}

// ============================================================================
// 2. Qwen3-TTS 12Hz Config Inspection (All 5 variants)
// ============================================================================

TEST(SpeechPipelineTest, InspectQwen3TtsConfigRealCheckpoints) {
  const struct {
    std::string path;
    std::string expected_size;
    std::string expected_type;
    std::uint32_t expected_enc_dim;
    std::uint32_t expected_hidden_size;
  } cases[] = {
      {"/mnt/llm/checkpoints/hf/Qwen/"
       "Qwen3-TTS-12Hz-0.6B-Base@5d83992436eae1d760afd27aff78a71d676296fc/config.json",
       "0b6", "base", 1024U, 1024U},
      {"/mnt/llm/checkpoints/hf/Qwen/"
       "Qwen3-TTS-12Hz-0.6B-CustomVoice@85e237c12c027371202489a0ec509ded67b5e4b5/config.json",
       "0b6", "custom_voice", 0U, 1024U},
      {"/mnt/llm/checkpoints/hf/Qwen/"
       "Qwen3-TTS-12Hz-1.7B-Base@fd4b254389122332181a7c3db7f27e918eec64e3/config.json",
       "1b7", "base", 2048U, 2048U},
      {"/mnt/llm/checkpoints/hf/Qwen/"
       "Qwen3-TTS-12Hz-1.7B-CustomVoice@0c0e3051f131929182e2c023b9537f8b1c68adfe/config.json",
       "1b7", "custom_voice", 0U, 2048U},
      {"/mnt/llm/checkpoints/hf/Qwen/"
       "Qwen3-TTS-12Hz-1.7B-VoiceDesign@5ecdb67327fd37bb2e042aab12ff7391903235d3/config.json",
       "1b7", "voice_design", 0U, 2048U},
  };

  for (const auto& c : cases) {
    ASSERT_TRUE(std::filesystem::exists(c.path)) << "Checkpoint not found on /mnt/llm: " << c.path;
    const std::string json = ReadFileToString(c.path);
    ASSERT_FALSE(json.empty()) << "Failed to read " << c.path;

    const auto res = InspectQwen3TtsConfig(json);
    ASSERT_TRUE(res.has_value()) << "Failed for " << c.path << ": " << res.error();
    EXPECT_EQ(res->model_type, "qwen3_tts");
    EXPECT_EQ(res->tts_model_size, c.expected_size);
    EXPECT_EQ(res->tts_model_type, c.expected_type);
    EXPECT_EQ(res->tts_bos_token_id, 151672U);
    EXPECT_EQ(res->tts_eos_token_id, 151673U);
    EXPECT_EQ(res->tts_pad_token_id, 151671U);
    EXPECT_EQ(res->speaker_enc_dim, c.expected_enc_dim);
    EXPECT_EQ(res->speaker_sample_rate, 24000U);
    EXPECT_EQ(res->talker_layers, 28U);
    EXPECT_EQ(res->talker_hidden_size, c.expected_hidden_size);
    EXPECT_EQ(res->code_predictor_layers, 5U);
  }
}

// ============================================================================
// 3. Qwen3-TTS-Tokenizer-12Hz Config Inspection
// ============================================================================

TEST(SpeechPipelineTest, InspectQwen3TtsTokenizerConfigRealCheckpoint) {
  const std::string path =
      "/mnt/llm/checkpoints/hf/Qwen/"
      "Qwen3-TTS-Tokenizer-12Hz@7dd38ad4e9bad454aae9cd937d0cd577604fe229/config.json";
  ASSERT_TRUE(std::filesystem::exists(path)) << "Checkpoint not found on /mnt/llm: " << path;
  const std::string json = ReadFileToString(path);
  ASSERT_FALSE(json.empty());

  const auto res = InspectQwen3TtsTokenizerConfig(json);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->model_type, "qwen3_tts_tokenizer_12hz");
  EXPECT_EQ(res->input_sample_rate, 24000U);
  EXPECT_EQ(res->output_sample_rate, 24000U);
  EXPECT_EQ(res->decode_upsample_rate, 1920U);
  EXPECT_EQ(res->encode_downsample_rate, 1920U);
  EXPECT_EQ(res->num_quantizers, 16U);
  EXPECT_EQ(res->num_semantic_quantizers, 1U);
  EXPECT_EQ(res->semantic_codebook_size, 4096U);
  EXPECT_EQ(res->codebook_size, 2048U);
  const std::vector<std::uint32_t> expected_rates = {8, 5, 4, 3};
  EXPECT_EQ(res->upsample_rates, expected_rates);
  const std::vector<std::uint32_t> expected_ratios = {2, 2};
  EXPECT_EQ(res->upsampling_ratios, expected_ratios);

  // Validate product = 8 * 5 * 4 * 3 * 2 * 2 = 1920
  std::uint64_t prod = 1;
  for (auto r : res->upsample_rates) prod *= r;
  for (auto r : res->upsampling_ratios) prod *= r;
  EXPECT_EQ(prod, res->decode_upsample_rate);
}

TEST(SpeechPipelineTest, InspectQwen3TtsTokenizerConfigMismatch) {
  const std::string json = R"({
    "model_type": "qwen3_tts_tokenizer_12hz",
    "decode_upsample_rate": 1920,
    "decoder_config": {
      "upsample_rates": [8, 5, 4, 2],
      "upsampling_ratios": [2, 2]
    }
  })";
  const auto res = InspectQwen3TtsTokenizerConfig(json);
  EXPECT_FALSE(res.has_value());
  EXPECT_TRUE(res.error().find("upsample product") != std::string::npos);
}

// ============================================================================
// 4. Kokoro-82M Config Inspection
// ============================================================================

TEST(SpeechPipelineTest, InspectKokoroConfigRealCheckpoint) {
  const std::string path =
      "/mnt/llm/checkpoints/hf/hexgrad/Kokoro-82M@f3ff3571791e39611d31c381e3a41a3af07b4987/"
      "config.json";
  ASSERT_TRUE(std::filesystem::exists(path)) << "Checkpoint not found on /mnt/llm: " << path;
  const std::string json = ReadFileToString(path);
  ASSERT_FALSE(json.empty());

  const auto res = InspectKokoroConfig(json);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->hidden_dim, 512U);
  EXPECT_EQ(res->style_dim, 128U);
  EXPECT_EQ(res->n_mels, 80U);
  EXPECT_EQ(res->n_token, 178U);
  EXPECT_EQ(res->plbert_layers, 12U);
  EXPECT_EQ(res->plbert_hidden_size, 768U);
  const std::vector<std::uint32_t> expected_upsample = {10, 6};
  EXPECT_EQ(res->istft_upsample_rates, expected_upsample);
  EXPECT_EQ(res->istft_hop_size, 5U);
  EXPECT_EQ(res->istft_n_fft, 20U);
  EXPECT_EQ(res->vocab.size(), 114U);

  // Pad token 0 is implicit in the tokenizer framing; vocab starts at 1
  EXPECT_EQ(res->vocab.at(";"), 1);
  EXPECT_EQ(res->vocab.at(" "), 16);
  EXPECT_EQ(res->vocab.at("\xc9\xa1"), 92);  // script g U+0261
}

// ============================================================================
// 5. Kokoro English G2P & IPA Tokenizer Round-Trip
// ============================================================================

TEST(SpeechPipelineTest, KokoroEnglishToIpaAndTokenizeWithRealVocab) {
  const std::string path =
      "/mnt/llm/checkpoints/hf/hexgrad/Kokoro-82M@f3ff3571791e39611d31c381e3a41a3af07b4987/"
      "config.json";
  ASSERT_TRUE(std::filesystem::exists(path)) << "Checkpoint not found on /mnt/llm: " << path;
  const std::string json = ReadFileToString(path);
  const auto kokoro_cfg = InspectKokoroConfig(json);
  ASSERT_TRUE(kokoro_cfg.has_value());
  const auto& vocab = kokoro_cfg->vocab;

  const std::string_view test_phrases[] = {
      "Hello world!",
      "Speech synthesis with Kokoro and Breeze.",
      "The quick brown fox jumps over the lazy dog.",
      "Testing numbers 0 1 2 3 4 5 6 7 8 9.",
      "Qwen and LLMPalooza provide high performance audio models.",
  };

  for (auto phrase : test_phrases) {
    const std::string ipa = KokoroEnglishToIpa(phrase);
    EXPECT_FALSE(ipa.empty()) << "Empty IPA for phrase: " << phrase;

    const auto tokens = KokoroTokenizeIpa(ipa, vocab);
    ASSERT_TRUE(tokens.has_value()) << "Tokenization failed for phrase: '" << phrase
                                    << "' with IPA: '" << ipa << "' error: " << tokens.error();
    EXPECT_GE(tokens->size(), 2U);
    EXPECT_EQ(tokens->front(), 0);  // leading pad
    EXPECT_EQ(tokens->back(), 0);   // trailing pad
  }
}

TEST(SpeechPipelineTest, KokoroTokenizeUnmappedSymbol) {
  std::unordered_map<std::string, std::int32_t> vocab = {{"a", 1}, {"b", 2}};
  const auto res = KokoroTokenizeIpa("abc", vocab);
  EXPECT_FALSE(res.has_value());
  EXPECT_TRUE(res.error().find("unmapped symbol") != std::string::npos);

  // Fallback English phoneme table word checks (C-8)
  EXPECT_EQ(KokoroEnglishToIpa("a"), "ə");
  EXPECT_EQ(KokoroEnglishToIpa("after"), "ˈæftɚ");
  EXPECT_EQ(KokoroEnglishToIpa("are"), "ɑɹ");
}

// ============================================================================
// 6. SpeechVoiceCache Tests
// ============================================================================

TEST(SpeechPipelineTest, VoiceCacheUpsertFindAndList) {
  SpeechVoiceCache cache;

  CachedVoiceEntry v1;
  v1.voice_id = "sarah";
  v1.speaker_embedding = {0.1f, 0.2f, 0.3f};
  v1.reference_codec_frames = {1, 2, 3};
  v1.reference_text = "Hello world";
  v1.sample_rate = 24000;
  cache.UpsertVoice(v1);

  CachedVoiceEntry v2;
  v2.voice_id = "adam";
  v2.speaker_embedding = {0.4f, 0.5f, 0.6f};
  v2.sample_rate = 24000;
  cache.UpsertVoice(v2);

  const auto found = cache.FindVoice("sarah");
  ASSERT_TRUE(found.has_value());
  EXPECT_EQ(found->voice_id, "sarah");
  EXPECT_EQ(found->reference_text, "Hello world");
  EXPECT_EQ(found->speaker_embedding.size(), 3U);

  EXPECT_FALSE(cache.FindVoice("unknown").has_value());

  const auto list = cache.ListVoiceNames();
  ASSERT_EQ(list.size(), 2U);
  EXPECT_EQ(list[0], "adam");
  EXPECT_EQ(list[1], "sarah");
}

TEST(SpeechPipelineTest, VoiceCacheClonedDeterministicAndCached) {
  SpeechVoiceCache cache;

  std::vector<float> pcm(4800, 0.1f);
  for (std::size_t i = 0; i < pcm.size(); ++i) {
    pcm[i] = static_cast<float>(std::sin(static_cast<double>(i) * 0.05));
  }

  // Refuses without configured speaker encoder
  auto unconfigured = cache.GetOrComputeClonedVoice(pcm, 24000, "Reference prompt", 1024);
  EXPECT_FALSE(unconfigured.has_value());
  EXPECT_NE(unconfigured.error().find("voice cloning requires a configured speaker encoder"),
            std::string::npos);

  // Configure deterministic test encoders
  cache.SetEncoders(
      [](std::span<const float> ref_pcm, std::uint32_t srate,
         std::uint32_t dim) -> std::expected<std::vector<float>, std::string> {
        std::vector<float> emb(dim, 0.0f);
        float sum = 0.0f;
        for (float x : ref_pcm) sum += std::abs(x);
        for (std::size_t i = 0; i < dim; ++i) {
          emb[i] = (sum + static_cast<float>(srate)) / static_cast<float>(dim);
        }
        return emb;
      },
      [](std::span<const float>, std::uint32_t,
         std::uint32_t) -> std::expected<std::vector<std::int32_t>, std::string> {
        return std::vector<std::int32_t>{1, 2, 3, 4};
      });

  // First call computes and caches
  const auto c1 = cache.GetOrComputeClonedVoice(pcm, 24000, "Reference prompt", 1024);
  ASSERT_TRUE(c1.has_value());
  EXPECT_TRUE(c1->voice_id.starts_with("cloned_"));
  EXPECT_EQ(c1->speaker_embedding.size(), 1024U);
  EXPECT_EQ(c1->reference_codec_frames.size(), 4U);
  EXPECT_EQ(c1->reference_text, "Reference prompt");

  // Second call with same parameters hits cache
  const auto c2 = cache.GetOrComputeClonedVoice(pcm, 24000, "Reference prompt", 1024);
  ASSERT_TRUE(c2.has_value());
  EXPECT_EQ(c1->voice_id, c2->voice_id);
  EXPECT_EQ(c1->speaker_embedding, c2->speaker_embedding);

  // Different sample rate yields distinct cache key
  const auto c_srate = cache.GetOrComputeClonedVoice(pcm, 16000, "Reference prompt", 1024);
  ASSERT_TRUE(c_srate.has_value());
  EXPECT_NE(c1->voice_id, c_srate->voice_id);

  // Different embedding dimension yields distinct cache key
  const auto c_dim = cache.GetOrComputeClonedVoice(pcm, 24000, "Reference prompt", 512);
  ASSERT_TRUE(c_dim.has_value());
  EXPECT_NE(c1->voice_id, c_dim->voice_id);
  EXPECT_EQ(c_dim->speaker_embedding.size(), 512U);

  // Different text yields distinct cache key
  const auto c3 = cache.GetOrComputeClonedVoice(pcm, 24000, "Different text", 1024);
  ASSERT_TRUE(c3.has_value());
  EXPECT_NE(c1->voice_id, c3->voice_id);

  // PutVoice registers voice
  CachedVoiceEntry custom;
  custom.voice_id = "custom_voice";
  cache.PutVoice(custom);
  EXPECT_TRUE(cache.FindVoice("custom_voice").has_value());

  // SetEncoders clears previously cached entries and 16-codebook default yields 4 * 16 = 64 codes
  cache.SetEncoders(
      [](std::span<const float>, std::uint32_t,
         std::uint32_t dim) -> std::expected<std::vector<float>, std::string> {
        return std::vector<float>(dim, 0.25f);
      },
      [](std::span<const float>, std::uint32_t,
         std::uint32_t codebooks) -> std::expected<std::vector<std::int32_t>, std::string> {
        EXPECT_EQ(codebooks, 16U);
        return std::vector<std::int32_t>(4U * codebooks, 7);
      });
  EXPECT_FALSE(cache.FindVoice(c1->voice_id).has_value());
  EXPECT_FALSE(cache.FindVoice("custom_voice").has_value());
  const auto c_recomputed = cache.GetOrComputeClonedVoice(pcm, 24000, "Reference prompt", 1024);
  ASSERT_TRUE(c_recomputed.has_value());
  EXPECT_EQ(c_recomputed->reference_codec_frames.size(), 64U);
}

// ============================================================================
// 7. PlanQwen3TtsChunkSchedule Tests
// ============================================================================

TEST(SpeechPipelineTest, PlanQwen3TtsChunkScheduleEmpty) {
  const auto schedule = PlanQwen3TtsChunkSchedule(0, 8, 1920);
  ASSERT_TRUE(schedule.has_value());
  EXPECT_TRUE(schedule->empty());
}

TEST(SpeechPipelineTest, PlanQwen3TtsChunkScheduleSingleFrame) {
  const auto schedule = PlanQwen3TtsChunkSchedule(1, 8, 1920);
  ASSERT_TRUE(schedule.has_value());
  ASSERT_EQ(schedule->size(), 1U);
  EXPECT_EQ((*schedule)[0].chunk_index, 0U);
  EXPECT_EQ((*schedule)[0].start_frame, 0U);
  EXPECT_EQ((*schedule)[0].num_frames, 1U);
  EXPECT_EQ((*schedule)[0].pcm_samples, 1920U);
  EXPECT_TRUE((*schedule)[0].high_priority_first_chunk);
}

TEST(SpeechPipelineTest, PlanQwen3TtsChunkScheduleMultiFrameProgression) {
  // 25 frames with max 8 frames per chunk:
  // Chunk 0: 1 frame (high priority)
  // Chunk 1: 2 frames
  // Chunk 2: 4 frames
  // Chunk 3: 8 frames
  // Chunk 4: 8 frames
  // Chunk 5: 2 frames (remaining: 25 - 23 = 2)
  const auto schedule = PlanQwen3TtsChunkSchedule(25, 8, 1920);
  ASSERT_TRUE(schedule.has_value()) << schedule.error();
  ASSERT_EQ(schedule->size(), 6U);

  EXPECT_EQ((*schedule)[0].start_frame, 0U);
  EXPECT_EQ((*schedule)[0].num_frames, 1U);
  EXPECT_EQ((*schedule)[0].left_context_frames, 0U);
  EXPECT_EQ((*schedule)[0].trim_pcm_samples, 0U);
  EXPECT_TRUE((*schedule)[0].high_priority_first_chunk);

  EXPECT_EQ((*schedule)[1].start_frame, 1U);
  EXPECT_EQ((*schedule)[1].num_frames, 2U);
  EXPECT_EQ((*schedule)[1].left_context_frames, 1U);
  EXPECT_EQ((*schedule)[1].trim_pcm_samples, 1920U);
  EXPECT_FALSE((*schedule)[1].high_priority_first_chunk);

  EXPECT_EQ((*schedule)[2].start_frame, 3U);
  EXPECT_EQ((*schedule)[2].num_frames, 4U);
  EXPECT_EQ((*schedule)[2].left_context_frames, 3U);
  EXPECT_EQ((*schedule)[2].trim_pcm_samples, 3U * 1920U);

  EXPECT_EQ((*schedule)[3].start_frame, 7U);
  EXPECT_EQ((*schedule)[3].num_frames, 8U);
  EXPECT_EQ((*schedule)[3].left_context_frames, 4U);
  EXPECT_EQ((*schedule)[3].trim_pcm_samples, 4U * 1920U);

  EXPECT_EQ((*schedule)[4].start_frame, 15U);
  EXPECT_EQ((*schedule)[4].num_frames, 8U);

  EXPECT_EQ((*schedule)[5].start_frame, 23U);
  EXPECT_EQ((*schedule)[5].num_frames, 2U);

  std::uint32_t total_frames = 0;
  for (const auto& ch : *schedule) {
    total_frames += ch.num_frames;
  }
  EXPECT_EQ(total_frames, 25U);
}

// ============================================================================
// 8. Classifier-Free Guidance (CFG) Tests
// ============================================================================

TEST(SpeechPipelineTest, ApplyClassifierFreeGuidanceLogits) {
  const std::vector<float> cond = {2.0f, 4.0f, -1.0f};
  const std::vector<float> uncond = {1.0f, 1.0f, 0.0f};
  const float scale = 3.0f;

  const auto guided = ApplyClassifierFreeGuidanceLogits(cond, uncond, scale);
  ASSERT_TRUE(guided.has_value());
  ASSERT_EQ(guided->size(), 3U);

  // 1.0 + 3.0 * (2.0 - 1.0) = 4.0
  EXPECT_NEAR((*guided)[0], 4.0f, 1e-5f);
  // 1.0 + 3.0 * (4.0 - 1.0) = 10.0
  EXPECT_NEAR((*guided)[1], 10.0f, 1e-5f);
  // 0.0 + 3.0 * (-1.0 - 0.0) = -3.0
  EXPECT_NEAR((*guided)[2], -3.0f, 1e-5f);

  // Size mismatch error
  const std::vector<float> short_uncond = {1.0f};
  EXPECT_FALSE(ApplyClassifierFreeGuidanceLogits(cond, short_uncond, scale).has_value());
}

// ============================================================================
// 9. Speech Latency Metrics Telemetry Tests
// ============================================================================

TEST(SpeechPipelineTest, ComputeSpeechLatencyMetrics) {
  constexpr double kFirstChunkMs = 45.0;
  constexpr double kTotalSynthesisMs = 250.0;
  constexpr std::uint64_t kTotalSamples = 48000;  // 2.0s at 24 kHz
  constexpr std::uint32_t kSampleRate = 24000;

  const auto metrics =
      ComputeSpeechLatencyMetrics(kFirstChunkMs, kTotalSynthesisMs, kTotalSamples, kSampleRate);
  ASSERT_TRUE(metrics.has_value()) << metrics.error();
  EXPECT_DOUBLE_EQ(metrics->time_to_first_audio_ms, 45.0);
  EXPECT_DOUBLE_EQ(metrics->total_synthesis_ms, 250.0);
  EXPECT_DOUBLE_EQ(metrics->audio_duration_ms, 2000.0);
  EXPECT_DOUBLE_EQ(metrics->real_time_factor, 250.0 / 2000.0);  // 0.125 RTF

  // Invalid params
  EXPECT_FALSE(ComputeSpeechLatencyMetrics(-1.0, 100.0, 1000, 24000).has_value());
  EXPECT_FALSE(ComputeSpeechLatencyMetrics(150.0, 100.0, 1000, 24000).has_value());
  EXPECT_FALSE(ComputeSpeechLatencyMetrics(50.0, 100.0, 1000, 0).has_value());
}

TEST(SpeechPipelineTest, VoiceCacheSkipsStaleInsertionWhenSetEncodersRunsConcurrently) {
  SpeechVoiceCache cache;
  const std::vector<float> pcm(480, 0.25f);

  // Speaker encoder simulates a concurrent SetEncoders call mid-flight (while unlocked).
  cache.SetEncoders([&cache](std::span<const float>, std::uint32_t,
                             std::uint32_t dim) -> std::expected<std::vector<float>, std::string> {
    // Reconfigure encoders while the outer GetOrComputeClonedVoice is in flight.
    cache.SetEncoders([](std::span<const float>, std::uint32_t,
                         std::uint32_t d) -> std::expected<std::vector<float>, std::string> {
      return std::vector<float>(d, 0.9f);
    });
    return std::vector<float>(dim, 0.1f);
  });

  auto first = cache.GetOrComputeClonedVoice(pcm, 24000, "hello", 8, 4);
  ASSERT_TRUE(first.has_value()) << first.error();
  ASSERT_EQ(first->speaker_embedding.size(), 8U);
  EXPECT_FLOAT_EQ(first->speaker_embedding[0], 0.1f);

  // Because SetEncoders incremented encoder_generation_ while `first` was computing,
  // `first` must NOT have been inserted into the cache; the next lookup must invoke the new
  // encoder.
  EXPECT_FALSE(cache.FindVoice(first->voice_id).has_value());
  auto second = cache.GetOrComputeClonedVoice(pcm, 24000, "hello", 8, 4);
  ASSERT_TRUE(second.has_value()) << second.error();
  EXPECT_FLOAT_EQ(second->speaker_embedding[0], 0.9f);
  EXPECT_TRUE(cache.FindVoice(second->voice_id).has_value());
}

TEST(SpeechPipelineTest, VoiceCacheEnforcesMaxEntriesCap) {
  SpeechVoiceCache cache(/*max_entries=*/3);
  EXPECT_EQ(cache.max_entries(), 3U);

  for (int i = 0; i < 5; ++i) {
    CachedVoiceEntry v;
    v.voice_id = "voice_" + std::to_string(i);
    v.speaker_embedding = {static_cast<float>(i)};
    cache.UpsertVoice(v);
  }
  EXPECT_EQ(cache.size(), 3U);
  EXPECT_FALSE(cache.FindVoice("voice_0").has_value());
  EXPECT_FALSE(cache.FindVoice("voice_1").has_value());
  EXPECT_TRUE(cache.FindVoice("voice_2").has_value());
  EXPECT_TRUE(cache.FindVoice("voice_3").has_value());
  EXPECT_TRUE(cache.FindVoice("voice_4").has_value());

  // Shrinking max_entries evicts oldest entries immediately (V2-M1).
  cache.set_max_entries(2);
  EXPECT_EQ(cache.size(), 2U);
  EXPECT_FALSE(cache.FindVoice("voice_2").has_value());
  EXPECT_TRUE(cache.FindVoice("voice_3").has_value());
  EXPECT_TRUE(cache.FindVoice("voice_4").has_value());

  // Accessing voice_3 makes it MRU, so inserting voice_5 evicts voice_4 (LRU, C-14).
  EXPECT_TRUE(cache.FindVoice("voice_3").has_value());
  CachedVoiceEntry v5;
  v5.voice_id = "voice_5";
  v5.speaker_embedding.assign(64, 1.0f);
  cache.UpsertVoice(v5);
  EXPECT_EQ(cache.size(), 2U);
  EXPECT_TRUE(cache.FindVoice("voice_3").has_value());
  EXPECT_FALSE(cache.FindVoice("voice_4").has_value());
  EXPECT_TRUE(cache.FindVoice("voice_5").has_value());

  // Byte capacity cap evicts LRU entries (C-14).
  cache.set_max_bytes(v5.ByteSize());
  EXPECT_EQ(cache.size(), 1U);
}

TEST(SpeechPipelineTest, RealCheckpointSpeechTokenizerResBlockGraphMatchesPyTorchReference) {
  const std::string checkpoints[] = {
      "/mnt/llm/checkpoints/hf/Qwen/"
      "Qwen3-TTS-Tokenizer-12Hz@7dd38ad4e9bad454aae9cd937d0cd577604fe229/model.safetensors",
      "/mnt/llm/checkpoints/hf/BreezeBlue/"
      "Breeze-TTS-2@3e28c5151381a722f1d8661b4118c298caa77aa4/audio_tokenizer/model.safetensors",
  };

  constexpr std::uint32_t kNumFrames = 4;
  constexpr std::uint32_t kInChannels = 1024;
  std::vector<float> latent_codes(kInChannels * kNumFrames, 0.0f);
  for (std::uint32_t c = 0; c < kInChannels; ++c) {
    for (std::uint32_t t = 0; t < kNumFrames; ++t) {
      latent_codes[c * kNumFrames + t] =
          static_cast<float>(0.02 * std::sin(0.01 * static_cast<double>(c * kNumFrames + t) + 0.2));
    }
  }

  // Exact golden values from Qwen3-TTS-Tokenizer-12Hz / Breeze-TTS-2 audio_tokenizer F32 weights
  // (using exact std::sin in SnakeBeta).
  constexpr float kExpectedFirst8[8] = {
      -0.1057788f, -0.1746731f, -0.1359475f, -0.1221025f,
      -0.3769250f, -0.4406563f, -0.5220567f, -0.5172207f,
  };
  constexpr float kExpectedLast8[8] = {
      -0.4113201f, -0.3976417f, -0.3864079f, -0.3818832f,
      0.0842342f,  0.0554283f,  0.0485557f,  0.0453068f,
  };

  for (const auto& path : checkpoints) {
    ASSERT_TRUE(std::filesystem::exists(path)) << "Missing checkpoint: " << path;
    auto weights = LoadSpeechTokenizerResBlockSafetensors(path);
    ASSERT_TRUE(weights.has_value()) << path << ": " << weights.error();

    auto out = ExecuteSpeechTokenizerResBlockGraph(*weights, latent_codes, kNumFrames);
    ASSERT_TRUE(out.has_value()) << path << ": " << out.error();
    ASSERT_EQ(out->size(), 768U * kNumFrames);

    for (std::size_t i = 0; i < 8; ++i) {
      EXPECT_NEAR((*out)[i], kExpectedFirst8[i], 1e-5f) << path << " first[" << i << "]";
      EXPECT_NEAR((*out)[3064 + i], kExpectedLast8[i], 1e-5f) << path << " last[" << i << "]";
    }
  }
}

}  // namespace
}  // namespace llmp::model
