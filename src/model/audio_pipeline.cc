// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "model/audio_pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <numbers>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/media.h"

namespace llmp::model {
namespace {

std::unexpected<std::string> Refused(std::string why) { return std::unexpected(std::move(why)); }

// Slaney Mel conversion constants (librosa / torchaudio standard)
constexpr double kMinLogHz = 1000.0;
constexpr double kMinLogMel = 15.0;
constexpr double kLogStep = 0.06875177742094912;  // ln(6.4) / 27.0
constexpr double kLinearStep = 200.0 / 3.0;

double HzToMel(double hz) {
  if (hz >= kMinLogHz) {
    return kMinLogMel + (std::log(hz / kMinLogHz) / kLogStep);
  }
  return hz / kLinearStep;
}

double MelToHz(double mel) {
  if (mel >= kMinLogMel) {
    return kMinLogHz * std::exp(kLogStep * (mel - kMinLogMel));
  }
  return mel * kLinearStep;
}

}  // namespace

std::expected<AudioHeaderInfo, std::string> InspectWavHeader(std::span<const std::uint8_t> bytes,
                                                             std::uint64_t max_bytes,
                                                             double max_duration_seconds) {
  auto res = base::InspectWavHeader(bytes, max_bytes, max_duration_seconds);
  if (!res.has_value()) {
    return Refused(std::move(res.error()));
  }
  return AudioHeaderInfo{
      .format = res->format,
      .sample_rate = res->sample_rate,
      .channels = res->channels,
      .bits_per_sample = res->bits_per_sample,
      .audio_format = res->audio_format,
      .num_frames = res->num_frames,
      .data_offset = res->data_offset,
      .data_bytes = res->data_bytes,
  };
}

std::expected<std::vector<AudioWindow>, std::string> DecodeAndWindowWav(
    std::span<const std::uint8_t> bytes, const AudioWindowConfig& config) {
  if (config.target_sample_rate == 0 || !std::isfinite(config.window_seconds) ||
      config.window_seconds <= 0.0) {
    return Refused(
        "invalid AudioWindowConfig: target_sample_rate and window_seconds must be positive");
  }
  base::WavHeaderInfo info;
  auto mono_res =
      base::DecodeWavMonoF32(bytes, config.max_bytes, config.max_duration_seconds, &info);
  if (!mono_res.has_value()) {
    return Refused(std::move(mono_res.error()));
  }
  std::vector<float> mono = std::move(*mono_res);

  // Resample if needed
  std::vector<float> resampled;
  if (info.sample_rate == config.target_sample_rate) {
    resampled = std::move(mono);
  } else {
    const double ratio =
        static_cast<double>(config.target_sample_rate) / static_cast<double>(info.sample_rate);
    const auto out_frames = static_cast<std::size_t>(
        std::max<std::int64_t>(1, std::llround(static_cast<double>(mono.size()) * ratio)));
    resampled.resize(out_frames);
    for (std::size_t i = 0; i < out_frames; ++i) {
      const double src_pos = static_cast<double>(i) / ratio;
      const auto idx = static_cast<std::size_t>(std::floor(src_pos));
      const double frac = src_pos - static_cast<double>(idx);
      if (idx + 1 < mono.size()) {
        resampled[i] = static_cast<float>(((1.0 - frac) * static_cast<double>(mono[idx])) +
                                          (frac * static_cast<double>(mono[idx + 1])));
      } else {
        resampled[i] = mono[std::min(idx, mono.size() - 1)];
      }
    }
    std::vector<float>().swap(mono);
  }

  // Split into windows
  const auto window_samples = static_cast<std::size_t>(std::max<std::int64_t>(
      1, std::llround(static_cast<double>(config.target_sample_rate) * config.window_seconds)));

  std::vector<AudioWindow> windows;
  std::size_t offset = 0;
  std::uint32_t win_index = 0;
  while (offset < resampled.size()) {
    const std::size_t count = std::min(resampled.size() - offset, window_samples);
    AudioWindow win;
    win.window_index = win_index++;
    win.start_seconds =
        static_cast<double>(offset) / static_cast<double>(config.target_sample_rate);
    win.duration_seconds =
        static_cast<double>(count) / static_cast<double>(config.target_sample_rate);
    win.samples.assign(resampled.begin() + static_cast<std::ptrdiff_t>(offset),
                       resampled.begin() + static_cast<std::ptrdiff_t>(offset + count));
    windows.push_back(std::move(win));
    offset += count;
  }

  return windows;
}

std::vector<float> BuildMelFilterbank(const MelConfig& config) {
  const std::size_t n_fft_bins = (config.n_fft / 2) + 1;
  std::vector<float> filterbank(std::size_t{config.n_mels} * n_fft_bins, 0.0f);

  const double mel_min = HzToMel(config.f_min);
  const double mel_max = HzToMel(config.f_max);
  const double mel_step = (mel_max - mel_min) / static_cast<double>(config.n_mels + 1);

  std::vector<double> hz_pts(std::size_t{config.n_mels} + 2);
  for (std::size_t i = 0; i < hz_pts.size(); ++i) {
    hz_pts[i] = MelToHz(mel_min + (static_cast<double>(i) * mel_step));
  }

  for (std::uint32_t m = 0; m < config.n_mels; ++m) {
    const double f_left = hz_pts[m];
    const double f_center = hz_pts[m + 1];
    const double f_right = hz_pts[m + 2];
    const double enorm = 2.0 / (f_right - f_left);

    for (std::size_t k = 0; k < n_fft_bins; ++k) {
      const double f = static_cast<double>(k) * static_cast<double>(config.sample_rate) /
                       static_cast<double>(config.n_fft);
      double weight = 0.0;
      if (f >= f_left && f <= f_center && f_center > f_left) {
        weight = (f - f_left) / (f_center - f_left);
      } else if (f > f_center && f <= f_right && f_right > f_center) {
        weight = (f_right - f) / (f_right - f_center);
      }
      filterbank[(std::size_t{m} * n_fft_bins) + k] = static_cast<float>(weight * enorm);
    }
  }

  return filterbank;
}

std::expected<std::vector<float>, std::string> ComputeLogMelSpectrogram(
    std::span<const float> samples, const MelConfig& config) {
  if (config.win_length == 0 || config.hop_length == 0 || config.n_fft == 0 || config.n_mels == 0 ||
      config.sample_rate == 0 || !std::isfinite(config.f_min) || !std::isfinite(config.f_max) ||
      config.f_min < 0.0f || config.f_max <= config.f_min || !std::isfinite(config.log_floor) ||
      config.log_floor <= 0.0f) {
    return Refused("invalid MelConfig parameters");
  }

  if (samples.size() < config.win_length) {
    return std::vector<float>{};
  }

  const std::size_t num_frames = 1 + ((samples.size() - config.win_length) / config.hop_length);
  const std::size_t n_fft_bins = (config.n_fft / 2) + 1;
  const auto filterbank = BuildMelFilterbank(config);

  // Periodic Hann window
  std::vector<float> hann(config.win_length);
  for (std::size_t n = 0; n < config.win_length; ++n) {
    const double angle =
        2.0 * std::numbers::pi * static_cast<double>(n) / static_cast<double>(config.win_length);
    hann[n] = static_cast<float>(0.5 * (1.0 - std::cos(angle)));
  }

  // Precomputed twiddle factor tables: [n_fft_bins, win_length]
  std::vector<float> cos_table(n_fft_bins * config.win_length);
  std::vector<float> sin_table(n_fft_bins * config.win_length);
  for (std::size_t k = 0; k < n_fft_bins; ++k) {
    for (std::size_t n = 0; n < config.win_length; ++n) {
      const double angle =
          2.0 * std::numbers::pi * static_cast<double>(k * n) / static_cast<double>(config.n_fft);
      cos_table[(k * config.win_length) + n] = static_cast<float>(std::cos(angle));
      sin_table[(k * config.win_length) + n] = static_cast<float>(std::sin(angle));
    }
  }

  std::vector<float> out(num_frames * std::size_t{config.n_mels});
  std::vector<float> windowed(config.win_length);
  std::vector<float> power(n_fft_bins);

  for (std::size_t t = 0; t < num_frames; ++t) {
    const std::size_t start = t * config.hop_length;
    for (std::size_t n = 0; n < config.win_length; ++n) {
      windowed[n] = samples[start + n] * hann[n];
    }

    // Compute DFT power spectrum
    for (std::size_t k = 0; k < n_fft_bins; ++k) {
      float re = 0.0f;
      float im = 0.0f;
      const float* c_row = &cos_table[k * config.win_length];
      const float* s_row = &sin_table[k * config.win_length];
      for (std::size_t n = 0; n < config.win_length; ++n) {
        re += windowed[n] * c_row[n];
        im -= windowed[n] * s_row[n];
      }
      power[k] = (re * re) + (im * im);
    }

    // Multiply by filterbank and take log10
    for (std::uint32_t m = 0; m < config.n_mels; ++m) {
      float energy = 0.0f;
      const float* fb_row = &filterbank[std::size_t{m} * n_fft_bins];
      for (std::size_t k = 0; k < n_fft_bins; ++k) {
        energy += fb_row[k] * power[k];
      }
      const float val = std::log10(std::max(energy, config.log_floor));
      out[(t * config.n_mels) + m] = val;
    }
  }

  return out;
}

std::expected<std::vector<std::uint8_t>, std::string> EncodeWavPcm16(std::span<const float> samples,
                                                                     std::uint32_t sample_rate,
                                                                     std::uint32_t channels) {
  return base::EncodeWavPcm16(samples, sample_rate, channels);
}

}  // namespace llmp::model
