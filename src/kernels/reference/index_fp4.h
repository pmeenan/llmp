// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>

namespace llmp::kernels::reference {
// Each pair is low nibble first. The scale is the least UE8M0 power
// covering max(abs(x))/6. Midpoints choose the even E2M1 significand.
struct IndexFp4Block {
  std::array<std::uint8_t, 16> codes{};
  std::uint8_t scale = 0;
  static constexpr std::array<double, 8> levels{0, .5, 1, 1.5, 2, 3, 4, 6};
  double Value(std::size_t i) const {
    const auto code = codes[i / 2] >> (4 * (i % 2));
    return std::ldexp((code & 8 ? -1 : 1) * levels[code & 7], int(scale) - 127);
  }
  static IndexFp4Block Pack(std::span<const double, 32> x) {
    IndexFp4Block b;
    double peak = 0;
    for (double v : x)
      if (std::isfinite(v)) peak = std::max(peak, std::abs(v));
    if (peak == 0) return b;
    int exp = 0;
    const double fraction = std::frexp(peak, &exp);
    exp = std::clamp(exp - (fraction > .75 ? 2 : 3), -127, 127);
    b.scale = static_cast<std::uint8_t>(exp + 127);
    for (std::size_t i = 0; i < x.size(); ++i) {
      if (!std::isfinite(x[i])) continue;
      const double a = std::ldexp(std::abs(x[i]), -exp);
      unsigned best = 0;
      for (unsigned j = 1; j < 8; ++j) {
        const double distance = std::abs(a - levels[j]);
        const double previous = std::abs(a - levels[best]);
        if (distance < previous || (distance == previous && j % 2 == 0)) best = j;
      }
      b.codes[i / 2] |=
          static_cast<std::uint8_t>((best | (std::signbit(x[i]) ? 8U : 0U)) << (4 * (i % 2)));
    }
    return b;
  }
};
static_assert(sizeof(IndexFp4Block) == 17);
}  // namespace llmp::kernels::reference
