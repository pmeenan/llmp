// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The audio pipeline adapter (M3.5; docs/plan.md, lines 2213–2226, 2290–2300;
// D-102): pre-decode media header inspection with byte and duration bounds,
// WAV decoding for PCM16/24/32 and Float32 with downmixing and linear resampling,
// 30-second window splitting preserving final partial windows, 128-bin Slaney
// log10-mel spectrogram feature extraction, and 24 kHz 16-bit PCM WAV encoding.

#ifndef LLMP_MODEL_AUDIO_PIPELINE_H_
#define LLMP_MODEL_AUDIO_PIPELINE_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace llmp::model {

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

}  // namespace llmp::model

#endif  // LLMP_MODEL_AUDIO_PIPELINE_H_
