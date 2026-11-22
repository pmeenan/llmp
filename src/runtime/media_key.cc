// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/media_key.h"

#include <array>
#include <cstddef>
#include <memory>

#include "base/check.h"

namespace llmp::runtime {
namespace {

void Put(base::Sha256& hash, std::uint32_t v) {
  const std::array<std::uint8_t, 4> at{
      static_cast<std::uint8_t>(v), static_cast<std::uint8_t>(v >> 8U),
      static_cast<std::uint8_t>(v >> 16U), static_cast<std::uint8_t>(v >> 24U)};
  hash.Update(std::as_bytes(std::span(at)));
}

std::uint32_t DefaultHash(const base::Sha256Digest& digest, std::uint32_t rows, std::uint32_t salt,
                          std::uint32_t row) {
  base::Sha256 hash;
  hash.Update("llmp.media.row.v2");
  hash.Update(std::as_bytes(std::span(digest)));
  Put(hash, rows);
  Put(hash, salt);
  Put(hash, row);
  const auto d = hash.Finish();
  return std::uint32_t{d[0]} | (std::uint32_t{d[1]} << 8U) | (std::uint32_t{d[2]} << 16U) |
         (std::uint32_t{d[3]} << 24U);
}

// [-2^31 + 1, -2]: below every token ID and the -1 some readers keep for none.
std::int32_t KeyOf(std::uint32_t bits) {
  return -2 - static_cast<std::int32_t>(bits % 0x7FFFFFFEU);
}

std::mutex g_mutex;
std::unique_ptr<MediaKeyRegistry> g_registry;

}  // namespace

MediaKeyRegistry::MediaKeyRegistry(Hash hash) : hash_(hash != nullptr ? hash : &DefaultHash) {}

std::uint32_t MediaKeyRegistry::SaltOf(const base::Sha256Digest& digest, std::uint32_t rows) {
  const Identity self{digest, rows};
  for (std::uint32_t salt = 0;; ++salt) {
    const std::int32_t key = KeyOf(hash_(digest, rows, salt, 0));
    const auto [at, inserted] = first_.try_emplace(key, self, salt);
    if (inserted) return salt;
    if (at->second.first == self) return at->second.second;
  }
}

void MediaKeyRegistry::Fill(const base::Sha256Digest& digest, std::span<std::int32_t> out) {
  if (out.empty()) return;
  base::Check(out.size() <= UINT32_MAX, "a media span's rows exceed 32 bits");
  const auto rows = static_cast<std::uint32_t>(out.size());
  std::uint32_t salt = 0;
  {
    const std::scoped_lock lock(mutex_);
    salt = SaltOf(digest, rows);
  }
  for (std::uint32_t r = 0; r < rows; ++r) out[r] = KeyOf(hash_(digest, rows, salt, r));
}

std::int32_t MediaKeyRegistry::Key(const base::Sha256Digest& digest, std::uint32_t rows,
                                   std::uint32_t row) {
  std::uint32_t salt = 0;
  {
    const std::scoped_lock lock(mutex_);
    salt = SaltOf(digest, rows);
  }
  return KeyOf(hash_(digest, rows, salt, row));
}

MediaKeyRegistry& MediaKeys() {
  const std::scoped_lock lock(g_mutex);
  if (!g_registry) g_registry = std::make_unique<MediaKeyRegistry>();
  return *g_registry;
}

void ResetMediaKeysForTest(MediaKeyRegistry::Hash hash) {
  const std::scoped_lock lock(g_mutex);
  g_registry = std::make_unique<MediaKeyRegistry>(hash);
}

}  // namespace llmp::runtime
