// SPDX-FileCopyrightText: Copyright (c) 2012-2026 Yann Collet
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: BSD-2-Clause AND Apache-2.0

#include "base/xxh3.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>

#include "base/check.h"

namespace llmp::base {
namespace {

constexpr std::uint32_t kPrime32_1 = 0x9E3779B1U;
constexpr std::uint32_t kPrime32_2 = 0x85EBCA77U;
constexpr std::uint32_t kPrime32_3 = 0xC2B2AE3DU;
constexpr std::uint64_t kPrime64_1 = 0x9E3779B185EBCA87ULL;
constexpr std::uint64_t kPrime64_2 = 0xC2B2AE3D27D4EB4FULL;
constexpr std::uint64_t kPrime64_3 = 0x165667B19E3779F9ULL;
constexpr std::uint64_t kPrime64_4 = 0x85EBCA77C2B2AE63ULL;
constexpr std::uint64_t kPrime64_5 = 0x27D4EB2F165667C5ULL;
constexpr std::uint64_t kPrimeMx1 = 0x165667919E3779F9ULL;
constexpr std::uint64_t kPrimeMx2 = 0x9FB21C651E98DF25ULL;

constexpr std::array<std::uint8_t, 192> kSecret = {
    0xb8, 0xfe, 0x6c, 0x39, 0x23, 0xa4, 0x4b, 0xbe, 0x7c, 0x01, 0x81, 0x2c, 0xf7, 0x21, 0xad, 0x1c,
    0xde, 0xd4, 0x6d, 0xe9, 0x83, 0x90, 0x97, 0xdb, 0x72, 0x40, 0xa4, 0xa4, 0xb7, 0xb3, 0x67, 0x1f,
    0xcb, 0x79, 0xe6, 0x4e, 0xcc, 0xc0, 0xe5, 0x78, 0x82, 0x5a, 0xd0, 0x7d, 0xcc, 0xff, 0x72, 0x21,
    0xb8, 0x08, 0x46, 0x74, 0xf7, 0x43, 0x24, 0x8e, 0xe0, 0x35, 0x90, 0xe6, 0x81, 0x3a, 0x26, 0x4c,
    0x3c, 0x28, 0x52, 0xbb, 0x91, 0xc3, 0x00, 0xcb, 0x88, 0xd0, 0x65, 0x8b, 0x1b, 0x53, 0x2e, 0xa3,
    0x71, 0x64, 0x48, 0x97, 0xa2, 0x0d, 0xf9, 0x4e, 0x38, 0x19, 0xef, 0x46, 0xa9, 0xde, 0xac, 0xd8,
    0xa8, 0xfa, 0x76, 0x3f, 0xe3, 0x9c, 0x34, 0x3f, 0xf9, 0xdc, 0xbb, 0xc7, 0xc7, 0x0b, 0x4f, 0x1d,
    0x8a, 0x51, 0xe0, 0x4b, 0xcd, 0xb4, 0x59, 0x31, 0xc8, 0x9f, 0x7e, 0xc9, 0xd9, 0x78, 0x73, 0x64,
    0xea, 0xc5, 0xac, 0x83, 0x34, 0xd3, 0xeb, 0xc3, 0xc5, 0x81, 0xa0, 0xff, 0xfa, 0x13, 0x63, 0xeb,
    0x17, 0x0d, 0xdd, 0x51, 0xb7, 0xf0, 0xda, 0x49, 0xd3, 0x16, 0x55, 0x26, 0x29, 0xd4, 0x68, 0x9e,
    0x2b, 0x16, 0xbe, 0x58, 0x7d, 0x47, 0xa1, 0xfc, 0x8f, 0xf8, 0xb8, 0xd1, 0x7a, 0xd0, 0x31, 0xce,
    0x45, 0xcb, 0x3a, 0x8f, 0x95, 0x16, 0x04, 0x28, 0xaf, 0xd7, 0xfb, 0xca, 0xbb, 0x4b, 0x40, 0x7e,
};

inline std::uint32_t ReadLE32(const void* ptr) {
  std::uint32_t v = 0;
  std::memcpy(&v, ptr, sizeof(v));
  if constexpr (std::endian::native != std::endian::little) {
    v = std::byteswap(v);
  }
  return v;
}

inline std::uint64_t ReadLE64(const void* ptr) {
  std::uint64_t v = 0;
  std::memcpy(&v, ptr, sizeof(v));
  if constexpr (std::endian::native != std::endian::little) {
    v = std::byteswap(v);
  }
  return v;
}

inline std::uint64_t XorShift64(std::uint64_t v, int shift) { return v ^ (v >> shift); }

inline std::uint64_t Avalanche64(std::uint64_t h) {
  h ^= h >> 33;
  h *= kPrime64_2;
  h ^= h >> 29;
  h *= kPrime64_3;
  h ^= h >> 32;
  return h;
}

inline std::uint64_t Avalanche3(std::uint64_t h) {
  h ^= h >> 37;
  h *= kPrimeMx1;
  h ^= h >> 32;
  return h;
}

inline std::uint64_t Rrmxmx(std::uint64_t h, std::uint64_t len) {
  h ^= std::rotl(h, 49) ^ std::rotl(h, 24);
  h *= kPrimeMx2;
  h ^= (h >> 35) + len;
  h *= kPrimeMx2;
  return XorShift64(h, 28);
}

struct U128 {
  std::uint64_t low64 = 0;
  std::uint64_t high64 = 0;
};

inline U128 Mult64to128(std::uint64_t lhs, std::uint64_t rhs) {
  const unsigned __int128 prod = static_cast<unsigned __int128>(lhs) * rhs;
  return {static_cast<std::uint64_t>(prod), static_cast<std::uint64_t>(prod >> 64)};
}

inline std::uint64_t Mul128Fold64(std::uint64_t lhs, std::uint64_t rhs) {
  const U128 prod = Mult64to128(lhs, rhs);
  return prod.low64 ^ prod.high64;
}

inline std::uint64_t Mix16B(const std::uint8_t* input, const std::uint8_t* secret) {
  const std::uint64_t input_lo = ReadLE64(input);
  const std::uint64_t input_hi = ReadLE64(input + 8);
  return Mul128Fold64(input_lo ^ ReadLE64(secret), input_hi ^ ReadLE64(secret + 8));
}

inline U128 Mix32B(U128 acc, const std::uint8_t* input_1, const std::uint8_t* input_2,
                   const std::uint8_t* secret) {
  acc.low64 += Mix16B(input_1, secret);
  acc.low64 ^= ReadLE64(input_2) + ReadLE64(input_2 + 8);
  acc.high64 += Mix16B(input_2, secret + 16);
  acc.high64 ^= ReadLE64(input_1) + ReadLE64(input_1 + 8);
  return acc;
}

inline void Accumulate512(std::uint64_t* acc, const std::uint8_t* input,
                          const std::uint8_t* secret) {
  for (std::size_t lane = 0; lane < 8; ++lane) {
    const std::uint64_t data_val = ReadLE64(input + (lane * 8));
    const std::uint64_t data_key = data_val ^ ReadLE64(secret + (lane * 8));
    acc[lane ^ 1] += data_val;
    acc[lane] += static_cast<std::uint64_t>(static_cast<std::uint32_t>(data_key)) *
                 static_cast<std::uint64_t>(data_key >> 32);
  }
}

inline void ScrambleAcc(std::uint64_t* acc, const std::uint8_t* secret) {
  for (std::size_t lane = 0; lane < 8; ++lane) {
    const std::uint64_t key64 = ReadLE64(secret + (lane * 8));
    std::uint64_t acc64 = acc[lane];
    acc64 ^= (acc64 >> 47);
    acc64 ^= key64;
    acc64 *= kPrime32_1;
    acc[lane] = acc64;
  }
}

inline const std::uint8_t* ConsumeStripes(std::uint64_t* acc, std::size_t* nb_stripes_so_far,
                                          std::size_t nb_stripes_per_block,
                                          const std::uint8_t* input, std::size_t nb_stripes,
                                          const std::uint8_t* secret, std::size_t secret_limit) {
  const std::uint8_t* initial_secret = secret + (*nb_stripes_so_far * 8);
  if (nb_stripes >= (nb_stripes_per_block - *nb_stripes_so_far)) {
    std::size_t stripes_this_iter = nb_stripes_per_block - *nb_stripes_so_far;
    do {
      for (std::size_t i = 0; i < stripes_this_iter; ++i) {
        Accumulate512(acc, input + (i * 64), initial_secret + (i * 8));
      }
      ScrambleAcc(acc, secret + secret_limit);
      input += stripes_this_iter * 64;
      nb_stripes -= stripes_this_iter;
      stripes_this_iter = nb_stripes_per_block;
      initial_secret = secret;
    } while (nb_stripes >= nb_stripes_per_block);
    *nb_stripes_so_far = 0;
  }
  if (nb_stripes > 0) {
    for (std::size_t i = 0; i < nb_stripes; ++i) {
      Accumulate512(acc, input + (i * 64), initial_secret + (i * 8));
    }
    input += nb_stripes * 64;
    *nb_stripes_so_far += nb_stripes;
  }
  return input;
}

inline std::uint64_t Mix2Accs(const std::uint64_t* acc, const std::uint8_t* secret) {
  return Mul128Fold64(acc[0] ^ ReadLE64(secret), acc[1] ^ ReadLE64(secret + 8));
}

inline std::uint64_t MergeAccs(const std::uint64_t* acc, const std::uint8_t* secret,
                               std::uint64_t start) {
  std::uint64_t result = start;
  for (std::size_t i = 0; i < 4; ++i) {
    result += Mix2Accs(acc + (2 * i), secret + (16 * i));
  }
  return Avalanche3(result);
}

inline std::uint64_t FinalizeLong64(const std::uint64_t* acc, const std::uint8_t* secret,
                                    std::uint64_t len) {
  return MergeAccs(acc, secret + 11, len * kPrime64_1);
}

inline U128 FinalizeLong128(const std::uint64_t* acc, const std::uint8_t* secret,
                            std::uint64_t len) {
  U128 h128;
  h128.low64 = FinalizeLong64(acc, secret, len);
  h128.high64 = MergeAccs(acc, secret + 192 - 64 - 11, ~(len * kPrime64_2));
  return h128;
}

Xxh3Digest ToDigest(const U128& h128) {
  Xxh3Digest digest{};
  for (std::size_t i = 0; i < 8; ++i) {
    digest[i] = static_cast<std::uint8_t>(h128.high64 >> (56 - (8 * i)));
    digest[8 + i] = static_cast<std::uint8_t>(h128.low64 >> (56 - (8 * i)));
  }
  return digest;
}

std::uint64_t Hash64(const std::uint8_t* input, std::size_t len) {
  if (len <= 16) {
    if (len > 8) {
      const std::uint64_t bitflip1 = ReadLE64(kSecret.data() + 24) ^ ReadLE64(kSecret.data() + 32);
      const std::uint64_t bitflip2 = ReadLE64(kSecret.data() + 40) ^ ReadLE64(kSecret.data() + 48);
      const std::uint64_t input_lo = ReadLE64(input) ^ bitflip1;
      const std::uint64_t input_hi = ReadLE64(input + len - 8) ^ bitflip2;
      const std::uint64_t acc =
          len + std::byteswap(input_lo) + input_hi + Mul128Fold64(input_lo, input_hi);
      return Avalanche3(acc);
    }
    if (len >= 4) {
      const std::uint32_t input1 = ReadLE32(input);
      const std::uint32_t input2 = ReadLE32(input + len - 4);
      const std::uint64_t bitflip = ReadLE64(kSecret.data() + 8) ^ ReadLE64(kSecret.data() + 16);
      const std::uint64_t input64 = input2 + (static_cast<std::uint64_t>(input1) << 32);
      return Rrmxmx(input64 ^ bitflip, len);
    }
    if (len > 0) {
      const std::uint8_t c1 = input[0];
      const std::uint8_t c2 = input[len >> 1];
      const std::uint8_t c3 = input[len - 1];
      const std::uint32_t combined =
          (static_cast<std::uint32_t>(c1) << 16) | (static_cast<std::uint32_t>(c2) << 24) |
          (static_cast<std::uint32_t>(c3) << 0) | (static_cast<std::uint32_t>(len) << 8);
      const std::uint64_t bitflip = ReadLE32(kSecret.data()) ^ ReadLE32(kSecret.data() + 4);
      return Avalanche64(static_cast<std::uint64_t>(combined) ^ bitflip);
    }
    return Avalanche64(ReadLE64(kSecret.data() + 56) ^ ReadLE64(kSecret.data() + 64));
  }
  if (len <= 128) {
    std::uint64_t acc = len * kPrime64_1;
    if (len > 32) {
      if (len > 64) {
        if (len > 96) {
          acc += Mix16B(input + 48, kSecret.data() + 96);
          acc += Mix16B(input + len - 64, kSecret.data() + 112);
        }
        acc += Mix16B(input + 32, kSecret.data() + 64);
        acc += Mix16B(input + len - 48, kSecret.data() + 80);
      }
      acc += Mix16B(input + 16, kSecret.data() + 32);
      acc += Mix16B(input + len - 32, kSecret.data() + 48);
    }
    acc += Mix16B(input + 0, kSecret.data() + 0);
    acc += Mix16B(input + len - 16, kSecret.data() + 16);
    return Avalanche3(acc);
  }
  if (len <= 240) {
    std::uint64_t acc = len * kPrime64_1;
    for (std::size_t i = 0; i < 8; ++i) {
      acc += Mix16B(input + (16 * i), kSecret.data() + (16 * i));
    }
    std::uint64_t acc_end = Mix16B(input + len - 16, kSecret.data() + 136 - 17);
    acc = Avalanche3(acc);
    const std::size_t nb_rounds = len / 16;
    for (std::size_t i = 8; i < nb_rounds; ++i) {
      acc_end += Mix16B(input + (16 * i), kSecret.data() + (16 * (i - 8)) + 3);
    }
    return Avalanche3(acc + acc_end);
  }
  // len > 240
  std::array<std::uint64_t, 8> acc = {kPrime32_3, kPrime64_1, kPrime64_2, kPrime64_3,
                                      kPrime64_4, kPrime32_2, kPrime64_5, kPrime32_1};
  std::size_t nb_stripes_so_far = 0;
  const std::size_t nb_stripes = (len - 1) / 64;
  ConsumeStripes(acc.data(), &nb_stripes_so_far, 16, input, nb_stripes, kSecret.data(), 128);
  Accumulate512(acc.data(), input + len - 64, kSecret.data() + 192 - 64 - 7);
  return FinalizeLong64(acc.data(), kSecret.data(), len);
}

U128 Hash128(const std::uint8_t* input, std::size_t len) {
  if (len <= 16) {
    if (len > 8) {
      const std::uint64_t bitflipl = ReadLE64(kSecret.data() + 32) ^ ReadLE64(kSecret.data() + 40);
      const std::uint64_t bitfliph = ReadLE64(kSecret.data() + 48) ^ ReadLE64(kSecret.data() + 56);
      const std::uint64_t input_lo = ReadLE64(input);
      std::uint64_t input_hi = ReadLE64(input + len - 8);
      U128 m128 = Mult64to128(input_lo ^ input_hi ^ bitflipl, kPrime64_1);
      m128.low64 += static_cast<std::uint64_t>(len - 1) << 54;
      input_hi ^= bitfliph;
      m128.high64 += input_hi + (static_cast<std::uint64_t>(static_cast<std::uint32_t>(input_hi)) *
                                 (kPrime32_2 - 1));
      m128.low64 ^= std::byteswap(m128.high64);
      U128 h128 = Mult64to128(m128.low64, kPrime64_2);
      h128.high64 += m128.high64 * kPrime64_2;
      h128.low64 = Avalanche3(h128.low64);
      h128.high64 = Avalanche3(h128.high64);
      return h128;
    }
    if (len >= 4) {
      const std::uint32_t input_lo = ReadLE32(input);
      const std::uint32_t input_hi = ReadLE32(input + len - 4);
      const std::uint64_t input_64 = input_lo + (static_cast<std::uint64_t>(input_hi) << 32);
      const std::uint64_t bitflip = ReadLE64(kSecret.data() + 16) ^ ReadLE64(kSecret.data() + 24);
      const std::uint64_t keyed = input_64 ^ bitflip;
      U128 m128 = Mult64to128(keyed, kPrime64_1 + (len << 2));
      m128.high64 += (m128.low64 << 1);
      m128.low64 ^= (m128.high64 >> 3);
      m128.low64 = XorShift64(m128.low64, 35);
      m128.low64 *= kPrimeMx2;
      m128.low64 = XorShift64(m128.low64, 28);
      m128.high64 = Avalanche3(m128.high64);
      return m128;
    }
    if (len > 0) {
      const std::uint8_t c1 = input[0];
      const std::uint8_t c2 = input[len >> 1];
      const std::uint8_t c3 = input[len - 1];
      const std::uint32_t combinedl =
          (static_cast<std::uint32_t>(c1) << 16) | (static_cast<std::uint32_t>(c2) << 24) |
          (static_cast<std::uint32_t>(c3) << 0) | (static_cast<std::uint32_t>(len) << 8);
      const std::uint32_t combinedh = std::rotl(std::byteswap(combinedl), 13);
      const std::uint64_t bitflipl = ReadLE32(kSecret.data()) ^ ReadLE32(kSecret.data() + 4);
      const std::uint64_t bitfliph = ReadLE32(kSecret.data() + 8) ^ ReadLE32(kSecret.data() + 12);
      U128 h128;
      h128.low64 = Avalanche64(static_cast<std::uint64_t>(combinedl) ^ bitflipl);
      h128.high64 = Avalanche64(static_cast<std::uint64_t>(combinedh) ^ bitfliph);
      return h128;
    }
    U128 h128;
    const std::uint64_t bitflipl = ReadLE64(kSecret.data() + 64) ^ ReadLE64(kSecret.data() + 72);
    const std::uint64_t bitfliph = ReadLE64(kSecret.data() + 80) ^ ReadLE64(kSecret.data() + 88);
    h128.low64 = Avalanche64(bitflipl);
    h128.high64 = Avalanche64(bitfliph);
    return h128;
  }
  if (len <= 128) {
    U128 acc;
    acc.low64 = len * kPrime64_1;
    acc.high64 = 0;
    if (len > 32) {
      if (len > 64) {
        if (len > 96) {
          acc = Mix32B(acc, input + 48, input + len - 64, kSecret.data() + 96);
        }
        acc = Mix32B(acc, input + 32, input + len - 48, kSecret.data() + 64);
      }
      acc = Mix32B(acc, input + 16, input + len - 32, kSecret.data() + 32);
    }
    acc = Mix32B(acc, input, input + len - 16, kSecret.data());
    U128 h128;
    h128.low64 = acc.low64 + acc.high64;
    h128.high64 = (acc.low64 * kPrime64_1) + (acc.high64 * kPrime64_4) + (len * kPrime64_2);
    h128.low64 = Avalanche3(h128.low64);
    h128.high64 = static_cast<std::uint64_t>(0) - Avalanche3(h128.high64);
    return h128;
  }
  if (len <= 240) {
    U128 acc;
    acc.low64 = len * kPrime64_1;
    acc.high64 = 0;
    for (std::size_t i = 32; i < 160; i += 32) {
      acc = Mix32B(acc, input + i - 32, input + i - 16, kSecret.data() + i - 32);
    }
    acc.low64 = Avalanche3(acc.low64);
    acc.high64 = Avalanche3(acc.high64);
    for (std::size_t i = 160; i <= len; i += 32) {
      acc = Mix32B(acc, input + i - 32, input + i - 16, kSecret.data() + 3 + i - 160);
    }
    acc = Mix32B(acc, input + len - 16, input + len - 32, kSecret.data() + 136 - 17 - 16);
    U128 h128;
    h128.low64 = acc.low64 + acc.high64;
    h128.high64 = (acc.low64 * kPrime64_1) + (acc.high64 * kPrime64_4) + (len * kPrime64_2);
    h128.low64 = Avalanche3(h128.low64);
    h128.high64 = static_cast<std::uint64_t>(0) - Avalanche3(h128.high64);
    return h128;
  }
  // len > 240
  std::array<std::uint64_t, 8> acc = {kPrime32_3, kPrime64_1, kPrime64_2, kPrime64_3,
                                      kPrime64_4, kPrime32_2, kPrime64_5, kPrime32_1};
  std::size_t nb_stripes_so_far = 0;
  const std::size_t nb_stripes = (len - 1) / 64;
  ConsumeStripes(acc.data(), &nb_stripes_so_far, 16, input, nb_stripes, kSecret.data(), 128);
  Accumulate512(acc.data(), input + len - 64, kSecret.data() + 192 - 64 - 7);
  return FinalizeLong128(acc.data(), kSecret.data(), len);
}

}  // namespace

std::string ToHex(const Xxh3Digest& digest) {
  static constexpr std::string_view kDigits = "0123456789abcdef";
  std::string hex;
  hex.reserve(2 * digest.size());
  for (const std::uint8_t byte : digest) {
    hex.push_back(kDigits[byte >> 4]);
    hex.push_back(kDigits[byte & 0xf]);
  }
  return hex;
}

std::uint64_t Xxh3_64(std::span<const std::byte> bytes) {
  return Hash64(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
}

std::uint64_t Xxh3_64(std::string_view text) { return Xxh3_64(std::as_bytes(std::span(text))); }

Xxh3Digest Xxh3_128(std::span<const std::byte> bytes) {
  const U128 h128 = Hash128(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
  return ToDigest(h128);
}

Xxh3Digest Xxh3_128(std::string_view text) { return Xxh3_128(std::as_bytes(std::span(text))); }

Xxh3::Xxh3() {
  acc_ = {kPrime32_3, kPrime64_1, kPrime64_2, kPrime64_3,
          kPrime64_4, kPrime32_2, kPrime64_5, kPrime32_1};
}

Xxh3& Xxh3::Update(std::span<const std::byte> bytes) {
  Check(!finished_, "llmp::base::Xxh3::Update() called on an already-finished object");
  if (bytes.empty()) {
    return *this;
  }
  const auto* input = reinterpret_cast<const std::uint8_t*>(bytes.data());
  std::size_t len = bytes.size();
  total_len_ += len;

  if (len <= 256 - buffered_) {
    std::memcpy(buffer_.data() + buffered_, input, len);
    buffered_ += static_cast<std::uint32_t>(len);
    return *this;
  }

  if (buffered_ > 0) {
    const std::size_t load_size = 256 - buffered_;
    std::memcpy(buffer_.data() + buffered_, input, load_size);
    input += load_size;
    len -= load_size;
    ConsumeStripes(acc_.data(), &nb_stripes_so_far_, 16, buffer_.data(), 4, kSecret.data(), 128);
    buffered_ = 0;
  }

  if (len > 256) {
    const std::size_t nb_stripes = (len - 1) / 64;
    input = ConsumeStripes(acc_.data(), &nb_stripes_so_far_, 16, input, nb_stripes, kSecret.data(),
                           128);
    len -= nb_stripes * 64;
    std::memcpy(buffer_.data() + 256 - 64, input - 64, 64);
  }

  std::memcpy(buffer_.data(), input, len);
  buffered_ = static_cast<std::uint32_t>(len);
  return *this;
}

void Xxh3::DigestLong(std::uint64_t* acc_out) const {
  std::memcpy(acc_out, acc_.data(), sizeof(acc_));
  const std::uint8_t* last_stripe_ptr = nullptr;
  std::array<std::uint8_t, 64> temp_last_stripe{};
  if (buffered_ >= 64) {
    const std::size_t nb_stripes = (buffered_ - 1) / 64;
    std::size_t stripes_so_far = nb_stripes_so_far_;
    ConsumeStripes(acc_out, &stripes_so_far, 16, buffer_.data(), nb_stripes, kSecret.data(), 128);
    last_stripe_ptr = buffer_.data() + buffered_ - 64;
  } else {
    const std::size_t catchup = 64 - buffered_;
    std::memcpy(temp_last_stripe.data(), buffer_.data() + 256 - catchup, catchup);
    std::memcpy(temp_last_stripe.data() + catchup, buffer_.data(), buffered_);
    last_stripe_ptr = temp_last_stripe.data();
  }
  Accumulate512(acc_out, last_stripe_ptr, kSecret.data() + 192 - 64 - 7);
}

std::uint64_t Xxh3::Finish64() {
  Check(!finished_, "llmp::base::Xxh3::Finish64() called on an already-finished object");
  finished_ = true;
  if (total_len_ <= 240) {
    return Hash64(buffer_.data(), total_len_);
  }
  std::array<std::uint64_t, 8> acc{};
  DigestLong(acc.data());
  return FinalizeLong64(acc.data(), kSecret.data(), total_len_);
}

Xxh3Digest Xxh3::Finish() {
  Check(!finished_, "llmp::base::Xxh3::Finish() called on an already-finished object");
  finished_ = true;
  if (total_len_ <= 240) {
    return ToDigest(Hash128(buffer_.data(), total_len_));
  }
  std::array<std::uint64_t, 8> acc{};
  DigestLong(acc.data());
  return ToDigest(FinalizeLong128(acc.data(), kSecret.data(), total_len_));
}

}  // namespace llmp::base
