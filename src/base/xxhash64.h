// SPDX-FileCopyrightText: Copyright (c) 2012-2026 Yann Collet
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: BSD-2-Clause AND Apache-2.0

// XXH64 (BSD-2-Clause / Yann Collet), one-shot and streaming with configurable
// 64-bit seed. Used for TFP6 v6 tensor checksum verification (`weight_xxh64`,
// seed = 0, matching TensorFold's `std.hash.XxHash64.hash(0, bytes)`).

#ifndef LLMP_BASE_XXHASH64_H_
#define LLMP_BASE_XXHASH64_H_

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace llmp::base {

namespace xxh64_detail {

inline constexpr std::uint64_t kPrime1 = 0x9E3779B185EBCA87ULL;
inline constexpr std::uint64_t kPrime2 = 0xC2B2AE3D27D4EB4FULL;
inline constexpr std::uint64_t kPrime3 = 0x165667B19E3779F9ULL;
inline constexpr std::uint64_t kPrime4 = 0x85EBCA77C2B2AE63ULL;
inline constexpr std::uint64_t kPrime5 = 0x27D4EB2F165667C5ULL;

inline std::uint64_t ReadLe64(const std::byte* p) noexcept {
  std::uint64_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline std::uint32_t ReadLe32(const std::byte* p) noexcept {
  std::uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline std::uint64_t Round(std::uint64_t acc, std::uint64_t input) noexcept {
  acc += input * kPrime2;
  acc = std::rotl(acc, 31);
  acc *= kPrime1;
  return acc;
}

inline std::uint64_t MergeRound(std::uint64_t acc, std::uint64_t val) noexcept {
  val = Round(0, val);
  acc ^= val;
  acc = (acc * kPrime1) + kPrime4;
  return acc;
}

inline std::uint64_t Avalanche(std::uint64_t h) noexcept {
  h ^= h >> 33U;
  h *= kPrime2;
  h ^= h >> 29U;
  h *= kPrime3;
  h ^= h >> 32U;
  return h;
}

inline std::uint64_t Finalize(std::uint64_t h, const std::byte* p, std::size_t rem) noexcept {
  while (rem >= 8U) {
    const std::uint64_t k1 = Round(0, ReadLe64(p));
    h ^= k1;
    h = (std::rotl(h, 27) * kPrime1) + kPrime4;
    p += 8U;
    rem -= 8U;
  }
  if (rem >= 4U) {
    h ^= static_cast<std::uint64_t>(ReadLe32(p)) * kPrime1;
    h = (std::rotl(h, 23) * kPrime2) + kPrime3;
    p += 4U;
    rem -= 4U;
  }
  while (rem > 0U) {
    h ^= static_cast<std::uint64_t>(std::to_integer<std::uint8_t>(*p)) * kPrime5;
    h = std::rotl(h, 11) * kPrime1;
    ++p;
    --rem;
  }
  return Avalanche(h);
}

}  // namespace xxh64_detail

// Streaming XXH64 hasher (arbitrary seed, default 0).
class Xxh64 {
 public:
  explicit Xxh64(std::uint64_t seed = 0) noexcept
      : seed_(seed),
        v_{seed + xxh64_detail::kPrime1 + xxh64_detail::kPrime2, seed + xxh64_detail::kPrime2, seed,
           seed - xxh64_detail::kPrime1} {}

  Xxh64& Update(std::span<const std::byte> bytes) noexcept {
    if (bytes.empty()) return *this;
    const std::byte* p = bytes.data();
    std::size_t rem = bytes.size();
    total_len_ += rem;

    if (buffered_ > 0U) {
      const std::size_t fill = 32U - buffered_;
      if (rem < fill) {
        std::memcpy(buf_.data() + buffered_, p, rem);
        buffered_ += rem;
        return *this;
      }
      std::memcpy(buf_.data() + buffered_, p, fill);
      ConsumeStripe(buf_.data());
      p += fill;
      rem -= fill;
      buffered_ = 0U;
    }

    while (rem >= 32U) {
      ConsumeStripe(p);
      p += 32U;
      rem -= 32U;
    }

    if (rem > 0U) {
      std::memcpy(buf_.data(), p, rem);
      buffered_ = rem;
    }
    return *this;
  }

  std::uint64_t Finish() const noexcept {
    std::uint64_t h = 0;
    if (total_len_ >= 32U) {
      h = std::rotl(v_[0], 1) + std::rotl(v_[1], 7) + std::rotl(v_[2], 12) + std::rotl(v_[3], 18);
      h = xxh64_detail::MergeRound(h, v_[0]);
      h = xxh64_detail::MergeRound(h, v_[1]);
      h = xxh64_detail::MergeRound(h, v_[2]);
      h = xxh64_detail::MergeRound(h, v_[3]);
    } else {
      h = seed_ + xxh64_detail::kPrime5;
    }
    h += total_len_;
    return xxh64_detail::Finalize(h, buf_.data(), buffered_);
  }

 private:
  void ConsumeStripe(const std::byte* p) noexcept {
    v_[0] = xxh64_detail::Round(v_[0], xxh64_detail::ReadLe64(p));
    v_[1] = xxh64_detail::Round(v_[1], xxh64_detail::ReadLe64(p + 8U));
    v_[2] = xxh64_detail::Round(v_[2], xxh64_detail::ReadLe64(p + 16U));
    v_[3] = xxh64_detail::Round(v_[3], xxh64_detail::ReadLe64(p + 24U));
  }

  std::uint64_t seed_ = 0;
  std::uint64_t total_len_ = 0;
  std::array<std::uint64_t, 4> v_{};
  std::array<std::byte, 32> buf_{};
  std::size_t buffered_ = 0;
};

inline std::uint64_t Xxh64Sum(std::span<const std::byte> bytes, std::uint64_t seed = 0) noexcept {
  const std::byte* p = bytes.data();
  std::size_t rem = bytes.size();
  std::uint64_t h = 0;
  if (rem >= 32U) {
    std::uint64_t v1 = seed + xxh64_detail::kPrime1 + xxh64_detail::kPrime2;
    std::uint64_t v2 = seed + xxh64_detail::kPrime2;
    std::uint64_t v3 = seed;
    std::uint64_t v4 = seed - xxh64_detail::kPrime1;
    do {
      v1 = xxh64_detail::Round(v1, xxh64_detail::ReadLe64(p));
      v2 = xxh64_detail::Round(v2, xxh64_detail::ReadLe64(p + 8U));
      v3 = xxh64_detail::Round(v3, xxh64_detail::ReadLe64(p + 16U));
      v4 = xxh64_detail::Round(v4, xxh64_detail::ReadLe64(p + 24U));
      p += 32U;
      rem -= 32U;
    } while (rem >= 32U);
    h = std::rotl(v1, 1) + std::rotl(v2, 7) + std::rotl(v3, 12) + std::rotl(v4, 18);
    h = xxh64_detail::MergeRound(h, v1);
    h = xxh64_detail::MergeRound(h, v2);
    h = xxh64_detail::MergeRound(h, v3);
    h = xxh64_detail::MergeRound(h, v4);
  } else {
    h = seed + xxh64_detail::kPrime5;
  }
  h += bytes.size();
  return xxh64_detail::Finalize(h, p, rem);
}

}  // namespace llmp::base

#endif  // LLMP_BASE_XXHASH64_H_
