// SPDX-FileCopyrightText: Copyright (c) 2012-2026 Yann Collet
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: BSD-2-Clause AND Apache-2.0

// XXH3 (BSD-2-Clause / Yann Collet), for fast in-memory, checkpoint, and spill
// integrity hashing (D-054, M3.5), keeping SHA-256 on artifact manifests and shards.
//
// Provides 64-bit and 128-bit variants (seed = 0), one-shot and streaming.

#ifndef LLMP_BASE_XXH3_H_
#define LLMP_BASE_XXH3_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace llmp::base {

using Xxh3Digest = std::array<std::uint8_t, 16>;

// Lower-case hexadecimal representation (32 characters).
std::string ToHex(const Xxh3Digest& digest);

// One-shot hashing (default seed 0).
std::uint64_t Xxh3_64(std::span<const std::byte> bytes);
std::uint64_t Xxh3_64(std::string_view text);

Xxh3Digest Xxh3_128(std::span<const std::byte> bytes);
Xxh3Digest Xxh3_128(std::string_view text);

// Streaming hasher (default seed 0).
class Xxh3 {
 public:
  Xxh3();

  Xxh3& Update(std::span<const std::byte> bytes);
  Xxh3& Update(std::string_view text) { return Update(std::as_bytes(std::span(text))); }

  // The 64-bit digest of everything updated so far.
  std::uint64_t Finish64();

  // The 128-bit digest of everything updated so far; the object is then spent.
  Xxh3Digest Finish();

 private:
  void DigestLong(std::uint64_t* acc_out) const;

  alignas(64) std::array<std::uint64_t, 8> acc_{};
  alignas(64) std::array<std::uint8_t, 256> buffer_{};
  std::uint32_t buffered_ = 0;
  std::size_t nb_stripes_so_far_ = 0;
  std::uint64_t total_len_ = 0;
  bool finished_ = false;
};

}  // namespace llmp::base

#endif  // LLMP_BASE_XXH3_H_
