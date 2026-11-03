// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Allocation-free JSON fragments. The borrowed sink consumes every fragment
// synchronously; count and fill use the identical writer, including escaping.
#ifndef LLMP_BASE_JSON_STREAM_H_
#define LLMP_BASE_JSON_STREAM_H_

#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <expected>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>

#include "base/sha256.h"

namespace llmp::base::json {
using FragmentSink = std::function<void(std::string_view)>;

// Parses a JSON number token into a finite double, clamping exponent
// accumulation so huge exponents (e.g. 1e999999) never overflow `int` and
// refusing out-of-range numbers that would overflow to +/-Inf.
inline std::expected<double, std::string> ParseFiniteDouble(std::string_view text) {
  if (text.empty()) {
    return std::unexpected("empty JSON number");
  }
  std::size_t pos = 0;
  if (text[pos] == '-') {
    ++pos;
  }
  if (pos >= text.size()) {
    return std::unexpected("invalid JSON number");
  }
  bool has_nonzero_mantissa = false;
  if (text[pos] == '0') {
    ++pos;
    if (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
      return std::unexpected("leading zero in JSON number");
    }
  } else if (text[pos] >= '1' && text[pos] <= '9') {
    has_nonzero_mantissa = true;
    while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
      ++pos;
    }
  } else {
    return std::unexpected("invalid JSON number");
  }
  if (pos < text.size() && text[pos] == '.') {
    ++pos;
    const std::size_t frac_start = pos;
    while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
      if (text[pos] != '0') {
        has_nonzero_mantissa = true;
      }
      ++pos;
    }
    if (pos == frac_start) {
      return std::unexpected("missing fraction digits in JSON number");
    }
  }
  constexpr int kMaxClampedExponent = 10000;
  int exp_sign = 1;
  int clamped_exp = 0;
  if (pos < text.size() && (text[pos] == 'e' || text[pos] == 'E')) {
    ++pos;
    if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) {
      if (text[pos] == '-') {
        exp_sign = -1;
      }
      ++pos;
    }
    const std::size_t exp_start = pos;
    while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
      const int digit = text[pos] - '0';
      if (clamped_exp < kMaxClampedExponent) {
        clamped_exp = (clamped_exp * 10) + digit;
        if (clamped_exp > kMaxClampedExponent) {
          clamped_exp = kMaxClampedExponent;
        }
      }
      ++pos;
    }
    if (pos == exp_start) {
      return std::unexpected("missing exponent digits in JSON number");
    }
  }
  if (pos != text.size()) {
    return std::unexpected("trailing characters in JSON number");
  }
  if (!has_nonzero_mantissa) {
    return text.starts_with('-') ? -0.0 : 0.0;
  }
  if (exp_sign > 0 && clamped_exp >= kMaxClampedExponent) {
    return std::unexpected("JSON number exponent out of double range");
  }
  double value = 0.0;
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (ec == std::errc::result_out_of_range) {
    if (exp_sign < 0 && value == 0.0) {
      return value;
    }
    return std::unexpected("JSON number out of double range");
  }
  if (ec != std::errc() || end != text.data() + text.size() || !std::isfinite(value)) {
    return std::unexpected("JSON number out of double range");
  }
  return value;
}

class Stream {
 public:
  explicit Stream(const FragmentSink& sink) : sink_(sink) {}
  void Raw(std::string_view text) const {
    if (sink_) sink_(text);
  }
  void Number(std::uint64_t value) const {
    std::array<char, 20> bytes{};
    const auto result = std::to_chars(bytes.data(), bytes.data() + bytes.size(), value);
    Raw({bytes.data(), static_cast<std::size_t>(result.ptr - bytes.data())});
  }
  void Float(double value) const {
    if (!std::isfinite(value)) {
      Raw("null");
      return;
    }
    std::array<char, 32> bytes{};
    const auto result = std::to_chars(bytes.data(), bytes.data() + bytes.size(), value);
    Raw({bytes.data(), static_cast<std::size_t>(result.ptr - bytes.data())});
  }
  void Boolean(bool value) const { Raw(value ? "true" : "false"); }
  void Quoted(std::string_view text) const {
    Raw("\"");
    constexpr char hex[] = "0123456789abcdef";
    std::size_t begin = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
      const auto byte = static_cast<unsigned char>(text[i]);
      if (byte != '"' && byte != '\\' && byte >= 0x20) continue;
      Raw(text.substr(begin, i - begin));
      if (byte == '"' || byte == '\\') {
        const char escaped[] = {'\\', static_cast<char>(byte)};
        Raw({escaped, sizeof(escaped)});
      } else {
        const char escaped[] = {'\\', 'u', '0', '0', hex[byte >> 4], hex[byte & 15]};
        Raw({escaped, sizeof(escaped)});
      }
      begin = i + 1;
    }
    Raw(text.substr(begin));
    Raw("\"");
  }
  void Hex(const Sha256Digest& digest) const {
    constexpr char hex[] = "0123456789abcdef";
    std::array<char, 64> out{};
    for (std::size_t i = 0; i < digest.size(); ++i) {
      out[2 * i] = hex[digest[i] >> 4];
      out[2 * i + 1] = hex[digest[i] & 15];
    }
    Raw({out.data(), out.size()});
  }

 private:
  const FragmentSink& sink_;
};
}  // namespace llmp::base::json

#endif  // LLMP_BASE_JSON_STREAM_H_
