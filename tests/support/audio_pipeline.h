// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Test support, never linked into production: the audio pipeline's host
// preprocessing as M3.5's earlier rounds wrote it, moved out of llmp_model
// until it is rebuilt as native host preprocessing checked against the
// reference processor (docs/plan.md, the audio input item). Nothing here is
// verified against HF's feature extractor. Pre-decode media header inspection
// with byte and duration bounds,
// WAV decoding for PCM16/24/32 and Float32 with downmixing and linear resampling,
// 30-second window splitting preserving final partial windows, 128-bin Slaney
// log10-mel spectrogram feature extraction, and 24 kHz 16-bit PCM WAV encoding.

#ifndef LLMP_TESTS_SUPPORT_AUDIO_PIPELINE_H_
#define LLMP_TESTS_SUPPORT_AUDIO_PIPELINE_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace llmp::test_support {

// ---------------------------------------------------------------- inspection

struct AudioHeaderInfo {
  std::string_view format;  // "wav"
  std::uint32_t sample_rate = 0;
  std::uint32_t channels = 0;
  std::uint32_t bits_per_sample = 0;
  std::uint16_t audio_format = 0;  // 1 = PCM, 3 = IEEE Float
  std::uint64_t num_frames = 0;
  std::size_t data_offset = 0;
  std::size_t data_bytes = 0;

  double duration_seconds() const {
    if (sample_rate == 0) return 0.0;
    return static_cast<double>(num_frames) / static_cast<double>(sample_rate);
  }
};

// Inspects WAV audio header metadata without decoding samples, validating
// RIFF/WAVE container, fmt and data chunks, and enforcing max_bytes and
// max_duration_seconds bounds before any sample decoding.
std::expected<AudioHeaderInfo, std::string> InspectWavHeader(std::span<const std::uint8_t> bytes,
                                                             std::uint64_t max_bytes = 0,
                                                             double max_duration_seconds = 0.0);

// ---------------------------------------------------------------- windowing

struct AudioWindow {
  std::uint32_t window_index = 0;
  double start_seconds = 0.0;
  double duration_seconds = 0.0;
  std::vector<float> samples;
};

struct AudioWindowConfig {
  std::uint32_t target_sample_rate = 16000;
  double window_seconds = 30.0;
  std::uint64_t max_bytes = 0;
  double max_duration_seconds = 0.0;
};

// Resamples mono float32 audio from src_rate to target_rate. When downsampling
// (target_rate < src_rate), applies a low-pass windowed-sinc anti-aliasing filter
// at cutoff 0.5 * target_rate / src_rate.
std::vector<float> ResampleLinear(std::span<const float> samples, std::uint32_t src_rate,
                                  std::uint32_t target_rate);
std::vector<float> ResampleAudio(std::span<const float> samples, std::uint32_t src_rate,
                                 std::uint32_t target_rate);

// Inspects header bounds, decodes PCM16/24/32 or Float32 samples, downmixes to
// mono, resamples to target_sample_rate (16 kHz default), and splits into
// contiguous windows (30s default), keeping the final partial window.
std::expected<std::vector<AudioWindow>, std::string> DecodeAndWindowWav(
    std::span<const std::uint8_t> bytes, const AudioWindowConfig& config = {});

// ---------------------------------------------------------------- mel features

struct MelConfig {
  std::uint32_t sample_rate = 16000;
  std::uint32_t n_fft = 400;
  std::uint32_t hop_length = 160;
  std::uint32_t win_length = 400;
  std::uint32_t n_mels = 128;
  float f_min = 0.0f;
  float f_max = 8000.0f;
  float log_floor = 1e-10f;
  float mel_floor = 0.0f;
  bool use_natural_log = false;
  bool htk_mel = false;
  bool slaney_norm = true;
  bool center_pad = false;
  bool whisper_dynamic_range_norm = false;

  static constexpr MelConfig Gemma4Audio() noexcept {
    return MelConfig{
        .sample_rate = 16000,
        .n_fft = 512,
        .hop_length = 160,
        .win_length = 320,
        .n_mels = 128,
        .f_min = 0.0f,
        .f_max = 8000.0f,
        .log_floor = 0.001f,
        .mel_floor = 0.001f,
        .use_natural_log = true,
        .htk_mel = true,
        .slaney_norm = false,
        .center_pad = false,
        .whisper_dynamic_range_norm = false,
    };
  }

  static constexpr MelConfig Whisper(std::uint32_t n_mels = 128) noexcept {
    return MelConfig{
        .sample_rate = 16000,
        .n_fft = 400,
        .hop_length = 160,
        .win_length = 400,
        .n_mels = n_mels,
        .f_min = 0.0f,
        .f_max = 8000.0f,
        .log_floor = 1e-10f,
        .mel_floor = 1e-10f,
        .use_natural_log = false,
        .htk_mel = false,
        .slaney_norm = true,
        .center_pad = true,
        .whisper_dynamic_range_norm = true,
    };
  }
};

// Constructs an [n_mels * (n_fft / 2 + 1)] Slaney-normalized triangular mel filterbank.
std::vector<float> BuildMelFilterbank(const MelConfig& config);

// Computes [num_frames * n_mels] log10-mel spectrogram features with Hann windowing.
std::expected<std::vector<float>, std::string> ComputeLogMelSpectrogram(
    std::span<const float> samples, const MelConfig& config = {});

// ---------------------------------------------------------------- encoding

// Encodes normalized float samples in [-1.0, 1.0] to a standard 16-bit PCM WAV.
std::expected<std::vector<std::uint8_t>, std::string> EncodeWavPcm16(
    std::span<const float> samples, std::uint32_t sample_rate = 24000, std::uint32_t channels = 1);

}  // namespace llmp::test_support

#endif  // LLMP_TESTS_SUPPORT_AUDIO_PIPELINE_H_
