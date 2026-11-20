// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_RUNTIME_MEDIA_KEY_H_
#define LLMP_RUNTIME_MEDIA_KEY_H_

#include <cstdint>
#include <map>
#include <mutex>
#include <span>
#include <utility>

#include "base/sha256.h"

namespace llmp::runtime {

// The history's keys of a media span's rows (Llm::MediaKey): negative IDs no
// token has, 31 bits each, so a hash alone can collide (N2). The registry
// makes a span's first-row key a function of its full identity, never of the
// hash alone: the identity is the span's `digest` (the caller's contract for
// everything the encoder input depends on) and its row count, compared in
// full. A hash that is already another identity's (or a restored history's)
// first-row key is rehashed under the next salt, so within the process two
// identities never share a first-row key and a history that matches a prompt
// at a span's first row holds that very span: a reuse never ends inside a
// span. Keys of rows after the first follow from the identity and its salt.
//
// Entries live as long as the registry (about 100 bytes per distinct span
// identity the process has seen). A history restored from disk (kept
// conversation, snapshot) holds keys of identities this process has not seen;
// an identity hashing to one at its first salt claims it, which is how a
// restored media conversation keeps its reuse. Only a 31-bit collision with
// such a history can then alias (RunPrefill's start-inside-a-span refusal
// stays for it); in-process keys never do.
class MediaKeyRegistry {
 public:
  // The key of row `row` of a span (digest, rows): row hash `salt`.
  using Hash = std::uint32_t (*)(const base::Sha256Digest& digest, std::uint32_t rows,
                                 std::uint32_t salt, std::uint32_t row);

  explicit MediaKeyRegistry(Hash hash = nullptr);

  // `out` (its size the span's row count) receives the span's row keys.
  void Fill(const base::Sha256Digest& digest, std::span<std::int32_t> out);
  // The key of one row of a `rows`-row span.
  std::int32_t Key(const base::Sha256Digest& digest, std::uint32_t rows, std::uint32_t row);

 private:
  struct Identity {
    base::Sha256Digest digest;
    std::uint32_t rows;
    bool operator==(const Identity&) const = default;
  };
  std::uint32_t SaltOf(const base::Sha256Digest& digest, std::uint32_t rows);  // under mutex_

  Hash hash_;
  std::mutex mutex_;
  // first-row key -> the identity that holds it (and the salt it hashed under)
  std::map<std::int32_t, std::pair<Identity, std::uint32_t>> first_;
};

// The process's registry (Llm::MediaKey). A test replaces its row hash to
// force collisions, and gets an empty registry back.
MediaKeyRegistry& MediaKeys();
void ResetMediaKeysForTest(MediaKeyRegistry::Hash hash);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_MEDIA_KEY_H_
