// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_RUNTIME_PAIR_CODEC_H_
#define LLMP_RUNTIME_PAIR_CODEC_H_

#include <algorithm>
#include <bit>
#include <cmath>
#include <type_traits>
#include <utility>

#include "runtime/pair_protocol.h"
namespace llmp::runtime::pair {
namespace wire {
// Big endian scalars, u32 element counts. No padding or native object layout.
struct Writer {
  Bytes bytes;
  template <class... T>
  bool operator()(const T&... values) {
    return (Put(values) && ...);
  }
  template <class T>
  bool Put(const T& v) {
    if constexpr (std::is_same_v<T, float>)
      return std::isfinite(v) && Put(std::bit_cast<std::uint32_t>(v));
    else if constexpr (std::is_enum_v<T> || std::is_same_v<T, bool> || std::is_same_v<T, char>)
      return Put(static_cast<std::uint8_t>(v));
    else if constexpr (std::is_unsigned_v<T>) {
      if (bytes.size() + sizeof(T) > kMaxPayload + 4) return false;
      for (auto i = sizeof(T); i > 0; --i)
        bytes.push_back(static_cast<std::uint8_t>(v >> ((i - 1) * 8)));
      return true;
    } else {
      if (v.size() > kMaxPayload / sizeof(typename T::value_type) ||
          !Put(static_cast<std::uint32_t>(v.size())))
        return false;
      for (auto item : v)
        if (!Put(item)) return false;
      return true;
    }
  }
};
struct Reader {
  std::span<const std::uint8_t> bytes;
  template <class... T>
  bool operator()(T&... values) {
    return (Get(values) && ...);
  }
  template <class T>
  bool Get(T& v) {
    if constexpr (std::is_same_v<T, float>) {
      std::uint32_t bits = 0;
      if (!Get(bits)) return false;
      v = std::bit_cast<float>(bits);
      return std::isfinite(v);
    } else if constexpr (std::is_enum_v<T> || std::is_same_v<T, bool> || std::is_same_v<T, char>) {
      std::uint8_t n = 0;
      if (!Get(n) || (std::is_same_v<T, bool> && n > 1)) return false;
      v = static_cast<T>(n);
      return true;
    } else if constexpr (std::is_unsigned_v<T>) {
      if (bytes.size() < sizeof(T)) return false;
      std::uint64_t n = 0;
      for (auto b : bytes.first(sizeof(T))) n = (n << 8) | b;
      bytes = bytes.subspan(sizeof(T));
      v = static_cast<T>(n);
      return true;
    } else {
      std::uint32_t n = 0;
      if (!Get(n) || n > bytes.size() / sizeof(typename T::value_type)) return false;
      v.resize(n);
      for (auto& item : v)
        if (!Get(item)) return false;
      return true;
    }
  }
};
template <class V, class Fields>
std::optional<Bytes> Encode(const V& value, Fields fields) {
  Writer out;
  out.bytes.resize(4);
  if (!out(static_cast<std::uint8_t>(value.index())) ||
      !std::visit([&](const auto& item) { return fields(out, item); }, value))
    return {};
  Writer prefix;
  prefix(static_cast<std::uint32_t>(out.bytes.size() - 4));
  std::copy(prefix.bytes.begin(), prefix.bytes.end(), out.bytes.begin());
  return std::move(out.bytes);
}
template <class V, class Fields>
std::optional<V> Decode(std::span<const std::uint8_t> bytes, Fields fields) {
  if (bytes.size() < 5 || PayloadSize(bytes.first(4)) != bytes.size() - 4) return {};
  Reader in{bytes.subspan(5)};
  V value;
  bool valid = [&]<std::size_t... I>(std::index_sequence<I...>) {
    return ((bytes[4] == I && fields(in, value.template emplace<I>())) || ...);
  }(std::make_index_sequence<std::variant_size_v<V>>{});
  if (!valid || !in.bytes.empty()) return {};
  return value;
}
}  // namespace wire
}  // namespace llmp::runtime::pair
#endif  // LLMP_RUNTIME_PAIR_CODEC_H_
