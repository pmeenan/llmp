// SPDX-FileCopyrightText: 2026 TensorFold contributors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "format/tfq6.h"

#include <cstdint>
#include <optional>

namespace llmp::format {
namespace {

bool AddChecked(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
  return !__builtin_add_overflow(a, b, &out);
}

bool MulChecked(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
  return !__builtin_mul_overflow(a, b, &out);
}

bool AlignUp64Checked(std::uint64_t x, std::uint64_t& out) noexcept {
  if (!AddChecked(x, 63ULL, out)) return false;
  out &= ~63ULL;
  return true;
}

}  // namespace

std::optional<std::uint64_t> Tfq6RowblkMetaBytes(std::uint32_t nbr) noexcept {
  std::uint64_t padded_rates = 0;
  std::uint64_t offs_count = 0;
  std::uint64_t offs_bytes = 0;
  std::uint64_t total = 0;
  if (!AddChecked(nbr, 7ULL, padded_rates)) return std::nullopt;
  padded_rates &= ~7ULL;
  if (!AddChecked(nbr, 1ULL, offs_count) || !MulChecked(offs_count, 8ULL, offs_bytes) ||
      !AddChecked(padded_rates, offs_bytes, total)) {
    return std::nullopt;
  }
  return total;
}

std::optional<std::uint64_t> Tfq6MatScales(std::uint32_t r, std::uint32_t c) noexcept {
  if (r == 0U || c == 0U || (r % 128U) != 0U || (c % 128U) != 0U) return std::nullopt;
  std::uint64_t out = 0;
  if (!MulChecked(r / 128U, c / 128U, out)) return std::nullopt;
  return out;
}

std::optional<std::uint64_t> Tfq6TensorU32Words(std::uint32_t r, std::uint32_t c,
                                                std::uint32_t rate_x2) noexcept {
  const auto* rp = Tfq6RateSpecOf(rate_x2);
  if (!rp) return std::nullopt;
  const auto blks = Tfq6MatScales(r, c);
  if (!blks) return std::nullopt;
  std::uint64_t words = 0;
  if (!MulChecked(*blks, rp->Block128Words(), words)) return std::nullopt;
  return words;
}

std::optional<std::uint64_t> Tfq6TensorWeightBytes(std::uint32_t r, std::uint32_t c,
                                                   std::uint32_t rate_x2) noexcept {
  const auto words = Tfq6TensorU32Words(r, c, rate_x2);
  if (!words) return std::nullopt;
  std::uint64_t bytes = 0;
  if (!MulChecked(*words, 4ULL, bytes)) return std::nullopt;
  return bytes;
}

std::optional<std::uint64_t> Tfq6SliceEnvelopeBytes(std::uint32_t r, std::uint32_t c,
                                                    std::uint32_t rate_x2, bool has_su,
                                                    bool has_sv) noexcept {
  const auto wbytes = Tfq6TensorWeightBytes(r, c, rate_x2);
  const auto nscales = Tfq6MatScales(r, c);
  if (!wbytes || !nscales) return std::nullopt;
  std::uint64_t sc_bytes = 0;
  std::uint64_t cur = 0;
  std::uint64_t part = 0;
  if (!MulChecked(*nscales, 2ULL, sc_bytes) || !AlignUp64Checked(*wbytes, cur) ||
      !AlignUp64Checked(sc_bytes, part) || !AddChecked(cur, part, cur)) {
    return std::nullopt;
  }
  if (has_su) {
    if (!MulChecked(c, 2ULL, part) || !AlignUp64Checked(part, part) ||
        !AddChecked(cur, part, cur)) {
      return std::nullopt;
    }
  }
  if (has_sv) {
    if (!MulChecked(r, 2ULL, part) || !AlignUp64Checked(part, part) ||
        !AddChecked(cur, part, cur)) {
      return std::nullopt;
    }
  }
  return cur;
}

}  // namespace llmp::format
