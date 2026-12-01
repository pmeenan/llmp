// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "support/audio_pipeline.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <span>
#include <string>
#include <vector>

namespace llmp::test_support {
namespace {

// ============================================================================
// 1. WAV Encoding, Header Inspection & Decoding Round-Trip Tests
// ============================================================================

TEST(AudioPipelineTest, EncodeInspectDecodeRoundTrip16kHz) {
  constexpr std::uint32_t kSampleRate = 16000;
  constexpr std::size_t kNumSamples = 16000;  // 1.0 second
  std::vector<float> input(kNumSamples);
  for (std::size_t i = 0; i < kNumSamples; ++i) {
    const double t = static_cast<double>(i) / kSampleRate;
    input[i] = static_cast<float>(0.5 * std::sin(2.0 * std::numbers::pi * 440.0 * t));
  }

  const auto encoded = EncodeWavPcm16(input, kSampleRate, 1);
  ASSERT_TRUE(encoded.has_value()) << encoded.error();
  EXPECT_EQ(encoded->size(), 44U + (kNumSamples * 2));

  // Pre-decode header inspection
  const auto info = InspectWavHeader(*encoded);
  ASSERT_TRUE(info.has_value()) << info.error();
  EXPECT_EQ(info->format, "wav");
  EXPECT_EQ(info->sample_rate, kSampleRate);
  EXPECT_EQ(info->channels, 1U);
  EXPECT_EQ(info->bits_per_sample, 16U);
  EXPECT_EQ(info->audio_format, 1U);
  EXPECT_EQ(info->num_frames, kNumSamples);
  EXPECT_NEAR(info->duration_seconds(), 1.0, 1e-3);

  // Decode and window
  AudioWindowConfig config;
  config.target_sample_rate = kSampleRate;
  config.window_seconds = 30.0;
  const auto windows = DecodeAndWindowWav(*encoded, config);
  ASSERT_TRUE(windows.has_value()) << windows.error();
  ASSERT_EQ(windows->size(), 1U);
  EXPECT_EQ((*windows)[0].window_index, 0U);
  EXPECT_EQ((*windows)[0].samples.size(), kNumSamples);
  EXPECT_NEAR((*windows)[0].duration_seconds, 1.0, 1e-3);

  for (std::size_t i = 0; i < kNumSamples; ++i) {
    EXPECT_NEAR((*windows)[0].samples[i], input[i], 1e-4f);
  }
}

TEST(AudioPipelineTest, EncodeInspectDecodeRoundTrip24kHz) {
  constexpr std::uint32_t kSampleRate = 24000;
  constexpr std::size_t kNumSamples = 24000;  // 1.0 second
  std::vector<float> input(kNumSamples);
  for (std::size_t i = 0; i < kNumSamples; ++i) {
    input[i] = static_cast<float>(std::sin(static_cast<double>(i) * 0.1));
  }

  const auto encoded = EncodeWavPcm16(input, kSampleRate, 1);
  ASSERT_TRUE(encoded.has_value()) << encoded.error();

  const auto info = InspectWavHeader(*encoded);
  ASSERT_TRUE(info.has_value()) << info.error();
  EXPECT_EQ(info->sample_rate, 24000U);
  EXPECT_EQ(info->num_frames, kNumSamples);

  AudioWindowConfig config;
  config.target_sample_rate = 24000;
  config.window_seconds = 10.0;
  const auto windows = DecodeAndWindowWav(*encoded, config);
  ASSERT_TRUE(windows.has_value()) << windows.error();
  ASSERT_EQ(windows->size(), 1U);
  EXPECT_EQ((*windows)[0].samples.size(), kNumSamples);
}

// ============================================================================
// 2. Pre-Decode Bounds Checking & Rejection Tests
// ============================================================================

TEST(AudioPipelineTest, RefusesPastMaxBytesBoundBeforeDecode) {
  std::vector<float> input(8000, 0.0f);
  const auto encoded = EncodeWavPcm16(input, 16000, 1);
  ASSERT_TRUE(encoded.has_value());

  // Set max_bytes smaller than file
  const auto info = InspectWavHeader(*encoded, /*max_bytes=*/100);
  ASSERT_FALSE(info.has_value());
  EXPECT_NE(info.error().find("exceeds max_bytes"), std::string::npos);

  AudioWindowConfig config;
  config.max_bytes = 100;
  const auto windows = DecodeAndWindowWav(*encoded, config);
  ASSERT_FALSE(windows.has_value());
  EXPECT_NE(windows.error().find("exceeds max_bytes"), std::string::npos);
}

TEST(AudioPipelineTest, RefusesPastMaxDurationBoundBeforeDecode) {
  // 5 seconds at 16 kHz = 80,000 samples
  std::vector<float> input(80000, 0.0f);
  const auto encoded = EncodeWavPcm16(input, 16000, 1);
  ASSERT_TRUE(encoded.has_value());

  // Bound at 3.0 seconds
  const auto info = InspectWavHeader(*encoded, /*max_bytes=*/0, /*max_duration_seconds=*/3.0);
  ASSERT_FALSE(info.has_value());
  EXPECT_NE(info.error().find("exceeds max_duration_seconds"), std::string::npos);

  AudioWindowConfig config;
  config.max_duration_seconds = 3.0;
  const auto windows = DecodeAndWindowWav(*encoded, config);
  ASSERT_FALSE(windows.has_value());
  EXPECT_NE(windows.error().find("exceeds max_duration_seconds"), std::string::npos);
}

TEST(AudioPipelineTest, RefusesCorruptOrTruncatedHeaders) {
  // Less than 12 bytes
  std::vector<std::uint8_t> short_bytes = {'R', 'I', 'F', 'F', 0, 0, 0, 0};
  EXPECT_FALSE(InspectWavHeader(short_bytes).has_value());

  // Not a WAVE RIFF
  std::vector<std::uint8_t> not_wave = {'R', 'I', 'F', 'F', 0x20, 0, 0, 0, 'A', 'V', 'I', ' '};
  EXPECT_FALSE(InspectWavHeader(not_wave).has_value());

  // Truncated chunk payload
  std::vector<std::uint8_t> trunc_chunk = {
      'R', 'I', 'F', 'F', 0x20, 0,   0,    0, 'W', 'A',
      'V', 'E', 'f', 'm', 't',  ' ', 0x10, 0, 0,   0  // says 16 bytes payload, but ends here
  };
  EXPECT_FALSE(InspectWavHeader(trunc_chunk).has_value());
}

// ============================================================================
// 3. Multi-Window Splitting (D-102) Tests
// ============================================================================

TEST(AudioPipelineTest, SplitsLongAudioInto30SecondWindowsPreservingPartial) {
  // 75 seconds of audio at 16 kHz = 1,200,000 samples
  constexpr std::uint32_t kSampleRate = 16000;
  constexpr std::size_t kNumSamples = 1200000;
  std::vector<float> input(kNumSamples, 0.1f);

  const auto encoded = EncodeWavPcm16(input, kSampleRate, 1);
  ASSERT_TRUE(encoded.has_value());

  AudioWindowConfig config;
  config.target_sample_rate = 16000;
  config.window_seconds = 30.0;
  const auto windows = DecodeAndWindowWav(*encoded, config);
  ASSERT_TRUE(windows.has_value()) << windows.error();

  // Exactly 3 windows: [0..30s], [30..60s], [60..75s]
  ASSERT_EQ(windows->size(), 3U);

  // Window 0: 30s = 480,000 samples
  EXPECT_EQ((*windows)[0].window_index, 0U);
  EXPECT_NEAR((*windows)[0].start_seconds, 0.0, 1e-4);
  EXPECT_NEAR((*windows)[0].duration_seconds, 30.0, 1e-4);
  EXPECT_EQ((*windows)[0].samples.size(), 480000U);

  // Window 1: 30s = 480,000 samples
  EXPECT_EQ((*windows)[1].window_index, 1U);
  EXPECT_NEAR((*windows)[1].start_seconds, 30.0, 1e-4);
  EXPECT_NEAR((*windows)[1].duration_seconds, 30.0, 1e-4);
  EXPECT_EQ((*windows)[1].samples.size(), 480000U);

  // Window 2: partial 15s = 240,000 samples
  EXPECT_EQ((*windows)[2].window_index, 2U);
  EXPECT_NEAR((*windows)[2].start_seconds, 60.0, 1e-4);
  EXPECT_NEAR((*windows)[2].duration_seconds, 15.0, 1e-4);
  EXPECT_EQ((*windows)[2].samples.size(), 240000U);
}

// ============================================================================
// 4. Downmixing & Resampling Tests
// ============================================================================

TEST(AudioPipelineTest, DownmixesStereoToMonoAndResamples) {
  // 2-channel 24 kHz audio for 1.0 second: 24,000 frames = 48,000 samples
  // Channel 0 = 0.4f, Channel 1 = 0.8f -> expected mono average = 0.6f
  constexpr std::uint32_t kInRate = 24000;
  constexpr std::size_t kFrames = 24000;
  std::vector<float> stereo(kFrames * 2);
  for (std::size_t i = 0; i < kFrames; ++i) {
    stereo[i * 2] = 0.4f;
    stereo[(i * 2) + 1] = 0.8f;
  }

  const auto encoded = EncodeWavPcm16(stereo, kInRate, 2);
  ASSERT_TRUE(encoded.has_value());

  // Decode with resampling to 16 kHz
  AudioWindowConfig config;
  config.target_sample_rate = 16000;
  config.window_seconds = 30.0;
  const auto windows = DecodeAndWindowWav(*encoded, config);
  ASSERT_TRUE(windows.has_value()) << windows.error();
  ASSERT_EQ(windows->size(), 1U);

  // 1.0 second at 16 kHz = 16,000 samples
  EXPECT_EQ((*windows)[0].samples.size(), 16000U);
  for (std::size_t i = 0; i < (*windows)[0].samples.size(); ++i) {
    EXPECT_NEAR((*windows)[0].samples[i], 0.6f, 1e-3f);
  }
}

// ============================================================================
// 5. Mel Filterbank & Log-Mel Spectrogram Tests
// ============================================================================

TEST(AudioPipelineTest, BuildMelFilterbankProduces128x201Bins) {
  MelConfig config;
  config.sample_rate = 16000;
  config.n_fft = 400;
  config.n_mels = 128;
  config.f_min = 0.0f;
  config.f_max = 8000.0f;

  const auto fb = BuildMelFilterbank(config);
  const std::size_t n_fft_bins = (config.n_fft / 2) + 1;
  ASSERT_EQ(n_fft_bins, 201U);
  ASSERT_EQ(fb.size(), 128U * 201U);

  // Weights should be non-negative
  for (float w : fb) {
    EXPECT_GE(w, 0.0f);
  }

  // Each mel filter should have non-zero energy
  for (std::uint32_t m = 0; m < config.n_mels; ++m) {
    float sum = 0.0f;
    for (std::size_t k = 0; k < n_fft_bins; ++k) {
      sum += fb[(m * n_fft_bins) + k];
    }
    EXPECT_GT(sum, 0.0f) << "mel filter " << m << " has zero weight";
  }
}

TEST(AudioPipelineTest, LogMelSpectrogramCaptures440HzPeak) {
  constexpr std::uint32_t kSampleRate = 16000;
  constexpr std::size_t kNumSamples = 16000;  // 1.0 second of 440 Hz sine wave
  std::vector<float> sine(kNumSamples);
  for (std::size_t i = 0; i < kNumSamples; ++i) {
    const double t = static_cast<double>(i) / kSampleRate;
    sine[i] = static_cast<float>(0.8 * std::sin(2.0 * std::numbers::pi * 440.0 * t));
  }

  MelConfig config;
  config.sample_rate = kSampleRate;
  config.n_fft = 400;
  config.hop_length = 160;
  config.win_length = 400;
  config.n_mels = 128;
  config.f_min = 0.0f;
  config.f_max = 8000.0f;

  const auto mel_spec = ComputeLogMelSpectrogram(sine, config);
  ASSERT_TRUE(mel_spec.has_value()) << mel_spec.error();

  const std::size_t num_frames = 1 + ((kNumSamples - config.win_length) / config.hop_length);
  ASSERT_EQ(mel_spec->size(), num_frames * config.n_mels);

  // Across frames in the middle, find the mel bin with maximum energy
  const std::size_t mid_frame = num_frames / 2;
  const float* frame_mel = &(*mel_spec)[mid_frame * config.n_mels];

  std::uint32_t peak_bin = 0;
  float peak_val = frame_mel[0];
  for (std::uint32_t m = 1; m < config.n_mels; ++m) {
    if (frame_mel[m] > peak_val) {
      peak_val = frame_mel[m];
      peak_bin = m;
    }
  }

  // 440 Hz is around mel bin 18-19 in 128 Slaney filters between 0 and 8000 Hz
  EXPECT_GE(peak_bin, 16U);
  EXPECT_LE(peak_bin, 21U);

  // Peak value should be significantly higher than high-frequency bins (e.g. bin 100)
  EXPECT_GT(peak_val, frame_mel[100] + 2.0f);
}

TEST(AudioPipelineTest, Gemma4AudioMelConfigUsesHtkNaturalLogFloorAnd512Fft320Win) {
  const MelConfig gemma_cfg = MelConfig::Gemma4Audio();
  EXPECT_EQ(gemma_cfg.sample_rate, 16000U);
  EXPECT_EQ(gemma_cfg.n_fft, 512U);
  EXPECT_EQ(gemma_cfg.win_length, 320U);
  EXPECT_EQ(gemma_cfg.hop_length, 160U);
  EXPECT_EQ(gemma_cfg.n_mels, 128U);
  EXPECT_FLOAT_EQ(gemma_cfg.mel_floor, 0.001f);
  EXPECT_TRUE(gemma_cfg.use_natural_log);
  EXPECT_TRUE(gemma_cfg.htk_mel);
  EXPECT_FALSE(gemma_cfg.slaney_norm);
  EXPECT_FALSE(gemma_cfg.center_pad);
  EXPECT_FALSE(gemma_cfg.whisper_dynamic_range_norm);

  const auto fb = BuildMelFilterbank(gemma_cfg);
  ASSERT_EQ(fb.size(), 128U * 257U);
  // Without slaney_norm, filter peak weight is <= 1.0
  for (float w : fb) {
    EXPECT_GE(w, 0.0f);
    EXPECT_LE(w, 1.0f);
  }

  // Silence should clamp to natural log of mel_floor = std::log(0.001f)
  std::vector<float> silence(16000, 0.0f);
  const auto spec = ComputeLogMelSpectrogram(silence, gemma_cfg);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  const std::size_t expected_frames = 1 + ((16000 - 320) / 160);
  ASSERT_EQ(spec->size(), expected_frames * 128U);
  for (float v : *spec) {
    EXPECT_NEAR(v, std::log(0.001f), 1e-5f);
  }
}

TEST(AudioPipelineTest, WhisperMelConfigAppliesCenterPadAndDynamicRangeNormalization) {
  const MelConfig whisper_cfg = MelConfig::Whisper();
  EXPECT_EQ(whisper_cfg.n_fft, 400U);
  EXPECT_EQ(whisper_cfg.win_length, 400U);
  EXPECT_EQ(whisper_cfg.hop_length, 160U);
  EXPECT_EQ(whisper_cfg.n_mels, 128U);
  EXPECT_TRUE(whisper_cfg.center_pad);
  EXPECT_TRUE(whisper_cfg.whisper_dynamic_range_norm);

  constexpr std::size_t kNumSamples = 16000;
  std::vector<float> sine(kNumSamples);
  for (std::size_t i = 0; i < kNumSamples; ++i) {
    const double t = static_cast<double>(i) / 16000.0;
    sine[i] = static_cast<float>(0.7 * std::sin(2.0 * std::numbers::pi * 440.0 * t));
  }

  const auto spec = ComputeLogMelSpectrogram(sine, whisper_cfg);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  // With center_pad=true (pad=200 on each side -> 16400 samples), frames = 1 + (16400 - 400)/160 =
  // 101
  ASSERT_EQ(spec->size(), 101U * 128U);

  float min_val = (*spec)[0];
  float max_val = (*spec)[0];
  for (float v : *spec) {
    ASSERT_TRUE(std::isfinite(v));
    min_val = std::min(min_val, v);
    max_val = std::max(max_val, v);
  }
  // Dynamic range clamp max(x, max - 8.0) followed by (x + 4.0) / 4.0 means max - min <= 2.0
  EXPECT_LE(max_val - min_val, 2.0f + 1e-4f);
}

TEST(AudioPipelineTest, ResampleLinearAppliesLowPassAntiAliasingWhenDownsampling) {
  // 48 kHz -> 16 kHz (Nyquist = 8 kHz): a 12 kHz tone is above Nyquist and would alias to 4 kHz
  // under naive point sampling, whereas the low-pass sinc filter attenuates it strongly.
  constexpr std::uint32_t kInRate = 48000;
  constexpr std::uint32_t kOutRate = 16000;
  constexpr std::size_t kInSamples = 48000;  // 1.0s
  std::vector<float> high_tone(kInSamples);
  std::vector<float> pass_tone(kInSamples);
  for (std::size_t i = 0; i < kInSamples; ++i) {
    const double t = static_cast<double>(i) / kInRate;
    high_tone[i] = static_cast<float>(std::sin(2.0 * std::numbers::pi * 12000.0 * t));
    pass_tone[i] = static_cast<float>(std::sin(2.0 * std::numbers::pi * 440.0 * t));
  }

  const auto out_high = ResampleLinear(high_tone, kInRate, kOutRate);
  const auto out_pass = ResampleLinear(pass_tone, kInRate, kOutRate);
  ASSERT_EQ(out_high.size(), 16000U);
  ASSERT_EQ(out_pass.size(), 16000U);

  double rms_high = 0.0;
  double rms_pass = 0.0;
  for (std::size_t i = 1000; i + 1000 < out_high.size(); ++i) {
    rms_high += static_cast<double>(out_high[i]) * static_cast<double>(out_high[i]);
    rms_pass += static_cast<double>(out_pass[i]) * static_cast<double>(out_pass[i]);
  }
  rms_high = std::sqrt(rms_high / 14000.0);
  rms_pass = std::sqrt(rms_pass / 14000.0);

  // Passband 440 Hz tone retains ~0.707 RMS, while stopband 12 kHz tone is heavily attenuated
  EXPECT_GT(rms_pass, 0.65);
  EXPECT_LT(rms_high, 0.05);
}

TEST(AudioPipelineTest, InspectWavHeaderValidatesBlockAlignAndClampsStreamingDataSize) {
  std::vector<float> input(1600, 0.25f);
  auto encoded = EncodeWavPcm16(input, 16000, 1);
  ASSERT_TRUE(encoded.has_value());

  // Corrupt block_align (bytes 32..33 in standard 44-byte WAV header) to 0
  auto bad_align_zero = *encoded;
  bad_align_zero[32] = 0;
  bad_align_zero[33] = 0;
  const auto res_zero = InspectWavHeader(bad_align_zero);
  ASSERT_FALSE(res_zero.has_value());
  EXPECT_NE(res_zero.error().find("block_align"), std::string::npos);

  // Corrupt block_align to 4 (mismatch for 1ch * 16-bit = 2)
  auto bad_align_mismatch = *encoded;
  bad_align_mismatch[32] = 4;
  bad_align_mismatch[33] = 0;
  const auto res_mismatch = InspectWavHeader(bad_align_mismatch);
  ASSERT_FALSE(res_mismatch.has_value());
  EXPECT_NE(res_mismatch.error().find("block_align"), std::string::npos);

  // Streaming WAV with data chunk size = 0xFFFFFFFFU clamps to remaining payload bytes
  auto streaming_wav = *encoded;
  streaming_wav[40] = 0xFF;
  streaming_wav[41] = 0xFF;
  streaming_wav[42] = 0xFF;
  streaming_wav[43] = 0xFF;
  const auto res_stream = InspectWavHeader(streaming_wav);
  ASSERT_TRUE(res_stream.has_value()) << res_stream.error();
  EXPECT_EQ(res_stream->num_frames, 1600U);
}

}  // namespace
}  // namespace llmp::test_support
