// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "model/video_ltx25.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <span>
#include <vector>

namespace llmp::model {

std::vector<float> Ltx25TimestepSinusoid(std::uint32_t dim, float timestep) {
  const std::uint32_t half = dim / 2;
  std::vector<float> out(dim, 0.0f);
  const double log_period = std::log(10000.0);
  for (std::uint32_t i = 0; i < half; ++i) {
    const double freq = std::exp(-log_period * static_cast<double>(i) / static_cast<double>(half));
    const double arg = static_cast<double>(timestep) * freq;
    out[i] = static_cast<float>(std::cos(arg));
    out[half + i] = static_cast<float>(std::sin(arg));
  }
  return out;
}

std::vector<float> Ltx25Gemma4RopeTable(std::uint32_t seq_len, std::uint32_t heads,
                                        std::uint32_t head_dim, double theta,
                                        double partial_rotary_factor) {
  const std::size_t half = head_dim / 2U;
  const std::size_t total_ch = std::size_t{heads} * head_dim;
  const auto rotary_pairs = static_cast<std::size_t>(
      std::floor((partial_rotary_factor * static_cast<double>(half)) + 1e-9));
  std::vector<double> inv_freq(half, 0.0);
  for (std::size_t i = 0; i < rotary_pairs && i < half; ++i) {
    const double exp = (2.0 * static_cast<double>(i)) / static_cast<double>(head_dim);
    inv_freq[i] = 1.0 / std::pow(theta, exp);
  }
  std::vector<float> out(std::size_t{seq_len} * total_ch, 0.0f);
  for (std::uint32_t p = 0; p < seq_len; ++p) {
    for (std::size_t i = 0; i < half; ++i) {
      const double angle = static_cast<double>(p) * inv_freq[i];
      const float c = i < rotary_pairs ? static_cast<float>(std::cos(angle)) : 1.0f;
      const float s = i < rotary_pairs ? static_cast<float>(std::sin(angle)) : 0.0f;
      for (std::uint32_t h = 0; h < heads; ++h) {
        const std::size_t base_c = std::size_t{h} * head_dim;
        out[((base_c + i) * seq_len) + p] = c;
        out[((base_c + half + i) * seq_len) + p] = s;
      }
    }
  }
  return out;
}

std::vector<float> Ltx25ConnectorSplitRope(std::uint32_t seq_len, std::uint32_t heads,
                                           std::uint32_t head_dim, std::uint32_t base_seq_len,
                                           double theta) {
  const std::uint32_t dim = heads * head_dim;
  const std::uint32_t r = head_dim / 2;
  const std::uint32_t total_freqs = dim / 2;
  std::vector<float> freq_base(total_freqs);
  for (std::uint32_t j = 0; j < total_freqs; ++j) {
    const double frac =
        total_freqs > 1 ? static_cast<double>(j) / static_cast<double>(total_freqs - 1) : 0.0;
    const double p = std::pow(theta, frac);
    freq_base[j] = static_cast<float>(p * (std::numbers::pi / 2.0));
  }

  // WHCN [1, seq_len, dim, 1]: index = t + seq_len * c
  std::vector<float> out(static_cast<std::size_t>(seq_len) * dim, 0.0f);
  for (std::uint32_t t = 0; t < seq_len; ++t) {
    const float g = ((static_cast<float>(t) / static_cast<float>(base_seq_len)) * 2.0f) - 1.0f;
    for (std::uint32_t h = 0; h < heads; ++h) {
      for (std::uint32_t i = 0; i < r; ++i) {
        const std::uint32_t j = (h * r) + i;
        const float angle = g * freq_base[j];
        const std::uint32_t c_cos = (h * head_dim) + i;
        const std::uint32_t c_sin = c_cos + r;
        out[t + (static_cast<std::size_t>(seq_len) * c_cos)] = std::cos(angle);
        out[t + (static_cast<std::size_t>(seq_len) * c_sin)] = std::sin(angle);
      }
    }
  }
  return out;
}

std::vector<float> Ltx25VideoSplitRope(std::uint32_t lat_t, std::uint32_t lat_h,
                                       std::uint32_t lat_w, float fps, std::uint32_t heads,
                                       std::uint32_t head_dim, double theta) {
  const std::uint32_t dim = heads * head_dim;
  const std::uint32_t r = head_dim / 2;
  const std::uint32_t expected_freqs = dim / 2;
  const std::uint32_t steps = dim / 6;  // 3 axes * 2 (cos, sin)
  const std::uint32_t used_freqs = steps * 3;
  const std::uint32_t pad_size = expected_freqs - used_freqs;

  std::vector<float> freq_base(steps);
  for (std::uint32_t k = 0; k < steps; ++k) {
    const double frac = steps > 1 ? static_cast<double>(k) / static_cast<double>(steps - 1) : 0.0;
    const double p = std::pow(theta, frac);
    freq_base[k] = static_cast<float>(p * (std::numbers::pi / 2.0));
  }

  const std::uint32_t num_tokens = lat_t * lat_h * lat_w;
  std::vector<float> out(static_cast<std::size_t>(num_tokens) * dim, 0.0f);
  std::vector<float> cos_buf(expected_freqs);
  std::vector<float> sin_buf(expected_freqs);

  for (std::uint32_t f = 0; f < lat_t; ++f) {
    const float t_start = std::max(0.0f, (static_cast<float>(f) * 8.0f) + 1.0f - 8.0f) / fps;
    const float t_end = std::max(0.0f, (static_cast<float>(f + 1) * 8.0f) + 1.0f - 8.0f) / fps;
    const float c0 = (0.5f * (t_start + t_end)) / 20.0f;
    for (std::uint32_t y = 0; y < lat_h; ++y) {
      const float c1 = ((static_cast<float>(y) + 0.5f) * 32.0f) / 2048.0f;
      for (std::uint32_t x = 0; x < lat_w; ++x) {
        const float c2 = ((static_cast<float>(x) + 0.5f) * 32.0f) / 2048.0f;
        const std::array<float, 3> g{(c0 * 2.0f) - 1.0f, (c1 * 2.0f) - 1.0f, (c2 * 2.0f) - 1.0f};
        for (std::uint32_t p = 0; p < pad_size; ++p) {
          cos_buf[p] = 1.0f;
          sin_buf[p] = 0.0f;
        }
        for (std::uint32_t k = 0; k < steps; ++k) {
          for (std::uint32_t ax = 0; ax < 3; ++ax) {
            const float angle = g[ax] * freq_base[k];
            const std::uint32_t idx = pad_size + (k * 3) + ax;
            cos_buf[idx] = std::cos(angle);
            sin_buf[idx] = std::sin(angle);
          }
        }
        const std::uint32_t tok = (((f * lat_h) + y) * lat_w) + x;
        for (std::uint32_t h = 0; h < heads; ++h) {
          for (std::uint32_t i = 0; i < r; ++i) {
            const std::uint32_t j = (h * r) + i;
            const std::uint32_t c_cos = (h * head_dim) + i;
            const std::uint32_t c_sin = c_cos + r;
            out[tok + (static_cast<std::size_t>(num_tokens) * c_cos)] = cos_buf[j];
            out[tok + (static_cast<std::size_t>(num_tokens) * c_sin)] = sin_buf[j];
          }
        }
      }
    }
  }
  return out;
}

std::vector<std::uint8_t> Ltx25WhcnToRgb8(std::span<const float> whcn, std::uint32_t width,
                                          std::uint32_t height, std::uint32_t num_frames) {
  const std::size_t pixels = static_cast<std::size_t>(width) * height;
  std::vector<std::uint8_t> rgb8(static_cast<std::size_t>(num_frames) * pixels * 3, 0);
  for (std::uint32_t f = 0; f < num_frames; ++f) {
    for (std::uint32_t y = 0; y < height; ++y) {
      for (std::uint32_t x = 0; x < width; ++x) {
        const std::size_t dst_base =
            ((static_cast<std::size_t>(f) * pixels) + (static_cast<std::size_t>(y) * width) + x) *
            3;
        for (std::uint32_t c = 0; c < 3; ++c) {
          const std::size_t src_idx = x + (static_cast<std::size_t>(width) *
                                           (y + (static_cast<std::size_t>(height) *
                                                 (c + (3ULL * static_cast<std::size_t>(f))))));
          const float v = std::clamp((whcn[src_idx] + 1.0f) * 0.5f, 0.0f, 1.0f);
          rgb8[dst_base + c] = static_cast<std::uint8_t>(std::lround(v * 255.0f));
        }
      }
    }
  }
  return rgb8;
}

}  // namespace llmp::model
