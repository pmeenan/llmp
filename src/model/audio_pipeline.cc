// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "model/audio_pipeline.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <numbers>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llmp::model {
namespace {

std::unexpected<std::string> Refused(std::string why) { return std::unexpected(std::move(why)); }

void WriteUint32Le(std::vector<std::uint8_t>& buf, std::uint32_t val) {
  buf.push_back(static_cast<std::uint8_t>(val & 0xFF));
  buf.push_back(static_cast<std::uint8_t>((val >> 8) & 0xFF));
  buf.push_back(static_cast<std::uint8_t>((val >> 16) & 0xFF));
  buf.push_back(static_cast<std::uint8_t>((val >> 24) & 0xFF));
}

void WriteUint16Le(std::vector<std::uint8_t>& buf, std::uint16_t val) {
  buf.push_back(static_cast<std::uint8_t>(val & 0xFF));
  buf.push_back(static_cast<std::uint8_t>((val >> 8) & 0xFF));
}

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
  if (max_bytes > 0 && bytes.size() > max_bytes) {
    return Refused(
        std::format("audio size {} bytes exceeds max_bytes bound {}", bytes.size(), max_bytes));
  }
  if (bytes.size() < 12) {
    return Refused("audio data too short for WAV header (less than 12 bytes)");
  }
  if (bytes[0] != 'R' || bytes[1] != 'I' || bytes[2] != 'F' || bytes[3] != 'F' || bytes[8] != 'W' ||
      bytes[9] != 'A' || bytes[10] != 'V' || bytes[11] != 'E') {
    return Refused("unrecognized audio format: missing RIFF/WAVE header");
  }

  bool found_fmt = false;
  bool found_data = false;
  AudioHeaderInfo info;
  info.format = "wav";

  std::size_t offset = 12;
  while (offset + 8 <= bytes.size()) {
    const std::string_view chunk_id(reinterpret_cast<const char*>(&bytes[offset]), 4);
    const std::uint32_t chunk_len = static_cast<std::uint32_t>(bytes[offset + 4]) |
                                    (static_cast<std::uint32_t>(bytes[offset + 5]) << 8) |
                                    (static_cast<std::uint32_t>(bytes[offset + 6]) << 16) |
                                    (static_cast<std::uint32_t>(bytes[offset + 7]) << 24);
    const std::size_t payload = offset + 8;
    if (std::size_t{chunk_len} > bytes.size() - payload) {
      return Refused("truncated WAV chunk payload");
    }

    if (chunk_id == "fmt ") {
      if (chunk_len < 16) {
        return Refused("truncated WAV fmt chunk");
      }
      info.audio_format = static_cast<std::uint16_t>(
          bytes[payload] | (static_cast<std::uint16_t>(bytes[payload + 1]) << 8));
      info.channels = static_cast<std::uint32_t>(
          bytes[payload + 2] | (static_cast<std::uint32_t>(bytes[payload + 3]) << 8));
      info.sample_rate = static_cast<std::uint32_t>(bytes[payload + 4]) |
                         (static_cast<std::uint32_t>(bytes[payload + 5]) << 8) |
                         (static_cast<std::uint32_t>(bytes[payload + 6]) << 16) |
                         (static_cast<std::uint32_t>(bytes[payload + 7]) << 24);
      info.bits_per_sample = static_cast<std::uint32_t>(
          bytes[payload + 14] | (static_cast<std::uint32_t>(bytes[payload + 15]) << 8));

      // WAVE_FORMAT_EXTENSIBLE (0xFFFE)
      if (info.audio_format == 0xFFFE && chunk_len >= 40) {
        const std::uint16_t sub_format = static_cast<std::uint16_t>(
            bytes[payload + 24] | (static_cast<std::uint16_t>(bytes[payload + 25]) << 8));
        info.audio_format = sub_format;
      }

      if (info.audio_format != 1 && info.audio_format != 3) {
        return Refused(std::format("unsupported WAV audio format {}", info.audio_format));
      }
      if (info.audio_format == 1) {
        if (info.bits_per_sample != 16 && info.bits_per_sample != 24 &&
            info.bits_per_sample != 32) {
          return Refused(std::format("unsupported PCM bit depth {} (expected 16, 24, or 32)",
                                     info.bits_per_sample));
        }
      } else if (info.audio_format == 3) {
        if (info.bits_per_sample != 32) {
          return Refused(std::format("unsupported IEEE float bit depth {} (expected 32)",
                                     info.bits_per_sample));
        }
      }
      found_fmt = true;
    } else if (chunk_id == "data") {
      info.data_offset = payload;
      info.data_bytes = chunk_len;
      found_data = true;
      if (found_fmt) {
        break;
      }
    }

    const std::size_t padded_len = std::size_t{chunk_len} + (std::size_t{chunk_len} & 1U);
    if (padded_len > bytes.size() - payload) {
      offset = bytes.size();
    } else {
      offset = payload + padded_len;
    }
  }

  if (!found_fmt) {
    return Refused("WAV missing fmt chunk");
  }
  if (!found_data) {
    return Refused("WAV missing data chunk");
  }
  if (info.sample_rate == 0 || info.channels == 0) {
    return Refused("WAV has zero sample rate or channels");
  }

  const std::size_t bytes_per_sample = info.bits_per_sample / 8;
  const std::size_t bytes_per_frame = std::size_t{info.channels} * bytes_per_sample;
  if (bytes_per_frame == 0) {
    return Refused("invalid WAV frame size 0");
  }
  info.num_frames = info.data_bytes / bytes_per_frame;
  if (info.num_frames == 0) {
    return Refused("WAV has zero audio frames");
  }

  const double duration = info.duration_seconds();
  if (max_duration_seconds > 0.0 && duration > max_duration_seconds) {
    return Refused(std::format("audio duration {:.2f}s exceeds max_duration_seconds bound {:.2f}s",
                               duration, max_duration_seconds));
  }

  return info;
}

std::expected<std::vector<AudioWindow>, std::string> DecodeAndWindowWav(
    std::span<const std::uint8_t> bytes, const AudioWindowConfig& config) {
  if (config.target_sample_rate == 0 || !std::isfinite(config.window_seconds) ||
      config.window_seconds <= 0.0) {
    return Refused(
        "invalid AudioWindowConfig: target_sample_rate and window_seconds must be positive");
  }
  auto header_res = InspectWavHeader(bytes, config.max_bytes, config.max_duration_seconds);
  if (!header_res.has_value()) {
    return Refused(std::move(header_res.error()));
  }
  const auto& info = *header_res;

  const std::size_t bytes_per_sample = info.bits_per_sample / 8;
  const std::size_t bytes_per_frame = std::size_t{info.channels} * bytes_per_sample;
  const auto data_span = bytes.subspan(info.data_offset, info.data_bytes);

  // Decode frames into mono
  std::vector<float> mono(static_cast<std::size_t>(info.num_frames));
  for (std::size_t f = 0; f < mono.size(); ++f) {
    double sum = 0.0;
    const std::size_t frame_offset = f * bytes_per_frame;
    for (std::uint32_t c = 0; c < info.channels; ++c) {
      const std::size_t sample_offset = frame_offset + (c * bytes_per_sample);
      float val = 0.0f;
      if (info.audio_format == 1) {
        // PCM
        if (info.bits_per_sample == 16) {
          const auto raw = static_cast<std::int16_t>(
              static_cast<std::uint16_t>(data_span[sample_offset]) |
              (static_cast<std::uint16_t>(data_span[sample_offset + 1]) << 8));
          val = static_cast<float>(raw) / 32768.0f;
        } else if (info.bits_per_sample == 24) {
          const auto u = static_cast<std::uint32_t>(data_span[sample_offset]) |
                         (static_cast<std::uint32_t>(data_span[sample_offset + 1]) << 8) |
                         (static_cast<std::uint32_t>(data_span[sample_offset + 2]) << 16);
          const auto raw = static_cast<std::int32_t>((u & 0x800000U) ? (u | 0xFF000000U) : u);
          val = static_cast<float>(raw) / 8388608.0f;
        } else if (info.bits_per_sample == 32) {
          const auto u = static_cast<std::uint32_t>(data_span[sample_offset]) |
                         (static_cast<std::uint32_t>(data_span[sample_offset + 1]) << 8) |
                         (static_cast<std::uint32_t>(data_span[sample_offset + 2]) << 16) |
                         (static_cast<std::uint32_t>(data_span[sample_offset + 3]) << 24);
          const auto raw = static_cast<std::int32_t>(u);
          val = static_cast<float>(raw) / 2147483648.0f;
        }
      } else if (info.audio_format == 3) {
        // IEEE Float32
        const auto u = static_cast<std::uint32_t>(data_span[sample_offset]) |
                       (static_cast<std::uint32_t>(data_span[sample_offset + 1]) << 8) |
                       (static_cast<std::uint32_t>(data_span[sample_offset + 2]) << 16) |
                       (static_cast<std::uint32_t>(data_span[sample_offset + 3]) << 24);
        val = std::bit_cast<float>(u);
      }
      sum += static_cast<double>(std::clamp(val, -1.0f, 1.0f));
    }
    mono[f] = static_cast<float>(sum / static_cast<double>(info.channels));
  }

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
  if (sample_rate == 0 || channels == 0) {
    return Refused("sample_rate and channels must be positive");
  }
  if (samples.size() % channels != 0) {
    return Refused("sample buffer size not divisible by channel count");
  }

  const std::size_t num_samples = samples.size();
  if (num_samples > (std::size_t{0xFFFFFFFFU - 36U} / 2U)) {
    return Refused("sample buffer exceeds 32-bit RIFF WAV byte limit");
  }
  const auto data_bytes = static_cast<std::uint32_t>(num_samples * 2);
  const std::uint32_t riff_bytes = 36 + data_bytes;
  const std::uint32_t byte_rate = sample_rate * channels * 2;
  const auto block_align = static_cast<std::uint16_t>(channels * 2);

  std::vector<std::uint8_t> out;
  out.reserve(44 + std::size_t{data_bytes});

  // RIFF header
  out.push_back('R');
  out.push_back('I');
  out.push_back('F');
  out.push_back('F');
  WriteUint32Le(out, riff_bytes);
  out.push_back('W');
  out.push_back('A');
  out.push_back('V');
  out.push_back('E');

  // fmt chunk
  out.push_back('f');
  out.push_back('m');
  out.push_back('t');
  out.push_back(' ');
  WriteUint32Le(out, 16);  // chunk size 16
  WriteUint16Le(out, 1);   // audio format 1: PCM
  WriteUint16Le(out, static_cast<std::uint16_t>(channels));
  WriteUint32Le(out, sample_rate);
  WriteUint32Le(out, byte_rate);
  WriteUint16Le(out, block_align);
  WriteUint16Le(out, 16);  // bits per sample

  // data chunk
  out.push_back('d');
  out.push_back('a');
  out.push_back('t');
  out.push_back('a');
  WriteUint32Le(out, data_bytes);

  // PCM samples
  for (const float s : samples) {
    const float clamped = std::clamp(s, -1.0f, 1.0f);
    const auto pcm =
        static_cast<std::int16_t>(std::clamp(std::lrint(clamped * 32767.0f), -32768L, 32767L));
    WriteUint16Le(out, static_cast<std::uint16_t>(pcm));
  }

  return out;
}

}  // namespace llmp::model
