// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "ir/signal.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/op.h"

namespace llmp::ir {

std::expected<IstftConstants, std::string> MakeIstftConstants(std::uint32_t n_fft,
                                                              std::uint32_t hop,
                                                              std::span<const float> window,
                                                              std::uint32_t frames) {
  if (n_fft < 2 || hop == 0 || hop > n_fft || frames == 0 || window.size() != n_fft ||
      n_fft > (1U << 16U) || frames > (1U << 24U))
    return std::unexpected(std::format(
        "an iSTFT of {} points, hop {}, {} frames needs a window of each point and a hop "
        "within the frame",
        n_fft, hop, frames));
  const std::uint64_t n = n_fft;
  const std::uint64_t bins = (n / 2) + 1;
  const std::uint64_t pad = n / 2;
  const std::uint64_t full = (std::uint64_t{hop} * (frames - 1)) + n;
  if (full <= 2 * pad) return std::unexpected("an iSTFT whose centre padding crops it whole");
  IstftConstants c;
  c.n_fft = n_fft;
  c.hop = hop;
  c.frames = frames;
  c.basis.resize(2 * bins * n);
  for (std::uint64_t t = 0; t < n; ++t) {
    for (std::uint64_t k = 0; k < bins; ++k) {
      const double weight = (k == 0 || (n % 2 == 0 && k == n / 2)) ? 1.0 : 2.0;
      const double angle =
          2.0 * std::numbers::pi * static_cast<double>((k * t) % n) / static_cast<double>(n);
      const double scale = static_cast<double>(window[t]) * weight / static_cast<double>(n);
      c.basis[(t * 2 * bins) + k] = static_cast<float>(scale * std::cos(angle));
      c.basis[(t * 2 * bins) + bins + k] = static_cast<float>(-scale * std::sin(angle));
    }
  }
  c.overlap.assign(n * n, 0.0f);
  for (std::uint64_t i = 0; i < n; ++i) c.overlap[i + (n * i)] = 1.0f;
  const std::uint64_t length = full - (2 * pad);
  c.envelope.assign(length, 0.0f);
  std::vector<double> sum(full, 0.0);
  for (std::uint64_t f = 0; f < frames; ++f) {
    for (std::uint64_t t = 0; t < n; ++t) {
      const double w = window[t];
      sum[(f * hop) + t] += w * w;
    }
  }
  for (std::uint64_t i = 0; i < length; ++i) {
    if (!(sum[i + pad] > 1e-11))
      return std::unexpected(std::format("the window's envelope vanishes at output {}", i));
    c.envelope[i] = static_cast<float>(sum[i + pad]);
  }
  return c;
}

TensorId Istft(Builder& b, TensorId re, TensorId im, TensorId basis, TensorId overlap,
               TensorId envelope, std::uint32_t n_fft, std::uint32_t hop) {
  const TensorId spectrum = b.Concat(re, im, 0);  // [2F, T]
  const TensorId frames = b.MatMul(basis, spectrum, ProductParams{.accumulate = Accumulate::kF32});
  if (!b.ok()) return {};
  const std::uint64_t t = b.tensor(frames).ne(1);
  // [n_fft, T] -> [T, n_fft, 1]: each frame's points as the input channels.
  const TensorId rows = b.Reshape(b.Cont(b.Transpose(frames)), ShapeOf({t, n_fft, 1}));
  const TensorId signal = b.ConvTranspose1d(
      overlap, rows, {}, ConvTranspose1dParams{.stride = hop, .padding = n_fft / 2});
  return b.Div(signal, envelope);
}

}  // namespace llmp::ir
