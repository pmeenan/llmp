// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/durable_record.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

namespace llmp::runtime::durable {

namespace json = base::json;

void Seal(std::string& object) {
  const std::string digest = base::ToHex(base::Xxh3_128(object));
  object.pop_back();
  object += kDigestKey;
  object += digest;
  object += "\"}";
}

bool HasSeal(std::string_view text) {
  return text.size() >= kSuffixBytes + 2 &&
         text.substr(text.size() - kSuffixBytes, kDigestKey.size()) == kDigestKey &&
         text.ends_with("\"}");
}

std::expected<void, std::string> CheckSeal(std::string_view text) {
  if (!HasSeal(text)) {
    return std::unexpected("it does not end with its digest");
  }
  const auto digest = ParseDigest(text.substr(text.size() - 34, 32));
  if (!digest) {
    return std::unexpected("its digest is not an XXH3-128");
  }
  std::string body(text.substr(0, text.size() - kSuffixBytes));
  body += '}';
  if (base::Xxh3_128(body) != *digest) {
    return std::unexpected("its digest does not match its contents (cut short or changed)");
  }
  return {};
}

void AppendNumber(std::uint64_t value, std::string& out) {
  std::array<char, 24> digits{};
  const auto [end, error] = std::to_chars(digits.data(), digits.data() + digits.size(), value);
  (void)error;
  out.append(digits.data(), end);
}

void AppendSigned(std::int64_t value, std::string& out) {
  std::array<char, 24> digits{};
  const auto [end, error] = std::to_chars(digits.data(), digits.data() + digits.size(), value);
  (void)error;
  out.append(digits.data(), end);
}

void AppendKey(std::string_view key, std::string& out) {
  out += '"';
  out += key;
  out += "\":";
}

std::optional<base::Xxh3Digest> ParseDigest(std::string_view hex) {
  if (hex.size() != 32) {
    return std::nullopt;
  }
  base::Xxh3Digest digest{};
  for (std::size_t i = 0; i < digest.size(); ++i) {
    const auto pair = hex.substr(2 * i, 2);
    if (std::ranges::any_of(pair,
                            [](char c) { return (c < '0' || c > '9') && (c < 'a' || c > 'f'); })) {
      return std::nullopt;
    }
    const auto [end, error] =
        std::from_chars(pair.data(), pair.data() + pair.size(), digest[i], 16);
    if (error != std::errc{} || end != pair.data() + pair.size()) {
      return std::nullopt;
    }
  }
  return digest;
}

std::optional<std::uint64_t> Unsigned(json::Value value) {
  const std::string_view text = value.number();
  if (!value.is_number() || !value.is_integer() || text.empty() || text.front() == '-') {
    return std::nullopt;
  }
  std::uint64_t out = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), out);
  if (error != std::errc{} || end != text.data() + text.size()) {
    return std::nullopt;
  }
  return out;
}

json::Value At(json::Value object, std::string_view key) {
  for (std::size_t i = 0; i < object.size(); ++i) {
    if (object.key(i) == key) {
      return object.member(i);
    }
  }
  return object;
}

bool HasExactly(json::Value value, std::initializer_list<std::string_view> keys) {
  if (!value.is_object() || value.size() != keys.size()) {
    return false;
  }
  std::size_t i = 0;
  for (const std::string_view key : keys) {
    if (value.key(i) != key) {
      return false;
    }
    ++i;
  }
  return true;
}

}  // namespace llmp::runtime::durable
