// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "support/audio_pipeline.h"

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

namespace llmp::test_support {
namespace {

std::unexpected<std::string> Refused(std::string why) { return std::unexpected(std::move(why)); }

// Slaney Mel conversion constants (librosa / torchaudio standard)
constexpr double kMinLogHz = 1000.0;
constexpr double kMinLogMel = 15.0;
constexpr double kLogStep = 0.06875177742094912;  // ln(6.4) / 27.0
constexpr double kLinearStep = 200.0 / 3.0;

double SlaneyHzToMel(double hz) {
  if (hz >= kMinLogHz) {
    return kMinLogMel + (std::log(hz / kMinLogHz) / kLogStep);
  }
  return hz / kLinearStep;
}

double SlaneyMelToHz(double mel) {
  if (mel >= kMinLogMel) {
    return kMinLogHz * std::exp(kLogStep * (mel - kMinLogMel));
  }
  return mel * kLinearStep;
}

double HtkHzToMel(double hz) { return 2595.0 * std::log10(1.0 + (hz / 700.0)); }

double HtkMelToHz(double mel) { return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0); }

double HzToMel(double hz, bool htk) { return htk ? HtkHzToMel(hz) : SlaneyHzToMel(hz); }

double MelToHz(double mel, bool htk) { return htk ? HtkMelToHz(mel) : SlaneyMelToHz(mel); }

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

std::vector<float> ResampleLinear(std::span<const float> samples, std::uint32_t src_rate,
                                  std::uint32_t target_rate) {
  if (samples.empty() || src_rate == 0 || target_rate == 0) {
    return {};
  }
  if (src_rate == target_rate) {
    return std::vector<float>(samples.begin(), samples.end());
  }

  const double ratio = static_cast<double>(target_rate) / static_cast<double>(src_rate);
  const auto out_frames = static_cast<std::size_t>(
      std::max<std::int64_t>(1, std::llround(static_cast<double>(samples.size()) * ratio)));
  std::vector<float> resampled(out_frames);

  if (target_rate > src_rate) {
    // Upsampling: linear interpolation
    for (std::size_t i = 0; i < out_frames; ++i) {
      const double src_pos = static_cast<double>(i) / ratio;
      const auto idx = static_cast<std::size_t>(std::floor(src_pos));
      const double frac = src_pos - static_cast<double>(idx);
      if (idx + 1 < samples.size()) {
        resampled[i] = static_cast<float>(((1.0 - frac) * static_cast<double>(samples[idx])) +
                                          (frac * static_cast<double>(samples[idx + 1])));
      } else {
        resampled[i] = samples[std::min(idx, samples.size() - 1)];
      }
    }
    return resampled;
  }

  // Downsampling (target_rate < src_rate): low-pass Hann-windowed sinc filter at
  // normalized cutoff f_c = 0.5 * target_rate / src_rate (2 * f_c = ratio).
  constexpr int kZeroCrossings = 16;
  const double filter_scale = ratio;  // 2.0 * cutoff
  const int radius = std::clamp(
      static_cast<int>(std::ceil(static_cast<double>(kZeroCrossings) / filter_scale)), 1, 512);
  const auto n_src = static_cast<std::ptrdiff_t>(samples.size());

  for (std::size_t i = 0; i < out_frames; ++i) {
    const double src_pos = static_cast<double>(i) / ratio;
    const auto center = static_cast<std::ptrdiff_t>(std::floor(src_pos));
    double sum = 0.0;
    double weight_sum = 0.0;
    for (std::ptrdiff_t k = center - radius; k <= center + radius; ++k) {
      const double x = src_pos - static_cast<double>(k);
      const double u = x * filter_scale;
      if (std::abs(u) >= static_cast<double>(kZeroCrossings)) {
        continue;
      }
      const double sinc =
          (std::abs(u) < 1e-9) ? 1.0 : (std::sin(std::numbers::pi * u) / (std::numbers::pi * u));
      const double window =
          0.5 * (1.0 + std::cos(std::numbers::pi * u / static_cast<double>(kZeroCrossings)));
      const double w = sinc * window * filter_scale;
      const std::ptrdiff_t clamped_k = std::clamp<std::ptrdiff_t>(k, 0, n_src - 1);
      sum += w * static_cast<double>(samples[static_cast<std::size_t>(clamped_k)]);
      weight_sum += w;
    }
    resampled[i] = (weight_sum > 1e-12) ? static_cast<float>(sum / weight_sum) : samples[0];
  }
  return resampled;
}

std::vector<float> ResampleAudio(std::span<const float> samples, std::uint32_t src_rate,
                                 std::uint32_t target_rate) {
  return ResampleLinear(samples, src_rate, target_rate);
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
    resampled = ResampleLinear(mono, info.sample_rate, config.target_sample_rate);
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

  const double mel_min = HzToMel(config.f_min, config.htk_mel);
  const double mel_max = HzToMel(config.f_max, config.htk_mel);
  const double mel_step = (mel_max - mel_min) / static_cast<double>(config.n_mels + 1);

  std::vector<double> hz_pts(std::size_t{config.n_mels} + 2);
  for (std::size_t i = 0; i < hz_pts.size(); ++i) {
    hz_pts[i] = MelToHz(mel_min + (static_cast<double>(i) * mel_step), config.htk_mel);
  }

  for (std::uint32_t m = 0; m < config.n_mels; ++m) {
    const double f_left = hz_pts[m];
    const double f_center = hz_pts[m + 1];
    const double f_right = hz_pts[m + 2];
    const double enorm = config.slaney_norm ? (2.0 / (f_right - f_left)) : 1.0;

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
  const float floor_val = (config.mel_floor > 0.0f) ? config.mel_floor : config.log_floor;
  if (config.win_length == 0 || config.hop_length == 0 || config.n_fft == 0 ||
      config.win_length > config.n_fft || config.n_mels == 0 || config.sample_rate == 0 ||
      !std::isfinite(config.f_min) || !std::isfinite(config.f_max) || config.f_min < 0.0f ||
      config.f_max <= config.f_min || !std::isfinite(floor_val) || floor_val <= 0.0f) {
    return Refused("invalid MelConfig parameters");
  }

  std::vector<float> padded_storage;
  std::span<const float> input = samples;
  if (config.center_pad) {
    if (samples.empty()) {
      return std::vector<float>{};
    }
    const std::size_t pad = config.n_fft / 2;
    padded_storage.resize(samples.size() + (2 * pad), 0.0f);
    for (std::size_t i = 0; i < pad; ++i) {
      const std::size_t src_idx = std::min(pad - i, samples.size() - 1);
      padded_storage[i] = samples[src_idx];
    }
    std::copy(samples.begin(), samples.end(),
              padded_storage.begin() + static_cast<std::ptrdiff_t>(pad));
    for (std::size_t i = 0; i < pad; ++i) {
      const std::size_t rev = (samples.size() > (i + 1)) ? (samples.size() - 2 - i) : 0;
      padded_storage[pad + samples.size() + i] = samples[rev];
    }
    input = padded_storage;
  }

  if (input.size() < config.win_length) {
    return std::vector<float>{};
  }

  const std::size_t num_frames = 1 + ((input.size() - config.win_length) / config.hop_length);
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
  float max_val = -std::numeric_limits<float>::infinity();

  for (std::size_t t = 0; t < num_frames; ++t) {
    const std::size_t start = t * config.hop_length;
    for (std::size_t n = 0; n < config.win_length; ++n) {
      windowed[n] = input[start + n] * hann[n];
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

    // Multiply by filterbank and take log (natural or log10)
    for (std::uint32_t m = 0; m < config.n_mels; ++m) {
      float energy = 0.0f;
      const float* fb_row = &filterbank[std::size_t{m} * n_fft_bins];
      for (std::size_t k = 0; k < n_fft_bins; ++k) {
        energy += fb_row[k] * power[k];
      }
      const float val = config.use_natural_log ? std::log(std::max(energy, 0.0f) + floor_val)
                                               : std::log10(std::max(energy, floor_val));
      out[(t * config.n_mels) + m] = val;
      max_val = std::max(max_val, val);
    }
  }

  if (config.whisper_dynamic_range_norm && !out.empty()) {
    const float min_clamp = max_val - 8.0f;
    for (float& x : out) {
      x = (std::max(x, min_clamp) + 4.0f) / 4.0f;
    }
  }

  return out;
}

std::expected<std::vector<std::uint8_t>, std::string> EncodeWavPcm16(std::span<const float> samples,
                                                                     std::uint32_t sample_rate,
                                                                     std::uint32_t channels) {
  return base::EncodeWavPcm16(samples, sample_rate, channels);
}

}  // namespace llmp::test_support
