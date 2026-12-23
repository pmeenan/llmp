// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Native reader, strict validator, and normative hash computation for
// DeepSeek-V4.1's packed Engram token map (`engram-token-map.bin`, magic
// "DSENGR01"), matching DeepSeek's `inference/engram.py` contract.
//
// Binary layout (little-endian, exact size required):
//   Header (96 bytes):
//     [0..8)   magic "DSENGR01"
//     [8..12)  u32 raw_vocab
//     [12..16) u32 compressed_vocab
//     [16..20) u32 compressed_pad_id (lookup[pad_token_id])
//     [20..24) u32 order (max_ngram_size, >= 2)
//     [24..28) u32 heads (heads per n-gram order, >= 1)
//     [28..32) u32 layer_count (>= 1)
//     [32..64) tokenizer_sha256 (32 raw bytes)
//     [64..96) config_sha256 (32 raw bytes)
//   Layer records (layer_count records, each 8 + 8*order + 8*(order-1)*heads bytes):
//     u32 layer_id (strictly increasing across layers)
//     u32 rows (exact sum of this layer's primes)
//     u64 multipliers[order] (odd, bounded so id * m fits signed 64-bit)
//     u32 primes[(order - 1) * heads] (prime, globally unique across layers)
//     u32 offsets[(order - 1) * heads] (prefix sum of primes)
//   Lookup table:
//     u32 lookup[raw_vocab] (every entry < compressed_vocab)
//
// All input is untrusted (D-009): overflow-safe arithmetic, explicit bounds,
// primality verification, prefix-sum and multiplier checks, and optional
// SHA-256 verification of the packed file, tokenizer, and config.

#ifndef LLMP_IMPORT_ENGRAM_TOKEN_MAP_H_
#define LLMP_IMPORT_ENGRAM_TOKEN_MAP_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "base/sha256.h"
#include "import/error.h"

namespace llmp::import {

inline constexpr std::string_view kEngramMapMagic = "DSENGR01";
inline constexpr std::size_t kEngramMapHeaderBytes = 96;
inline constexpr std::uint64_t kMaxEngramMapBytes = std::uint64_t{16} << 20U;
inline constexpr std::uint32_t kMaxEngramLayers = 16;
inline constexpr std::uint32_t kMaxEngramOrder = 16;
inline constexpr std::uint32_t kMaxEngramHeads = 64;
inline constexpr std::uint32_t kMaxEngramVocab = std::uint32_t{1} << 21U;
inline constexpr std::int32_t kEngramDeadToken = -1;

// Pinned SHA-256 for DeepSeek-V4.1-Flash-1214's packed engram-token-map.bin.
inline constexpr std::string_view kDsv41EngramTokenMapSha256 =
    "b9a7cf9d341f5daf8fc435dbc36153bf4b28c1b8075be20de30d0556fb910511";
inline constexpr std::string_view kDsv41EngramTokenizerSha256 =
    "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b";
inline constexpr std::string_view kDsv41EngramConfigSha256 =
    "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879";
inline constexpr std::uint32_t kDsv41EngramVocabStart = 16'000'000;

struct EngramLayerMap {
  std::uint32_t layer_id = 0;
  std::uint32_t rows = 0;
  std::vector<std::uint64_t> multipliers;
  std::vector<std::uint32_t> primes;
  std::vector<std::uint32_t> offsets;

  std::size_t hash_cols() const noexcept { return primes.size(); }
};

struct EngramTokenMap {
  std::uint32_t raw_vocab = 0;
  std::uint32_t compressed_vocab = 0;
  std::uint32_t compressed_pad_id = 0;
  std::uint32_t order = 0;
  std::uint32_t heads = 0;
  base::Sha256Digest tokenizer_sha256{};
  base::Sha256Digest config_sha256{};
  base::Sha256Digest packed_sha256{};
  std::vector<EngramLayerMap> layers;
  std::vector<std::uint32_t> lookup;

  std::size_t hash_cols() const noexcept {
    return static_cast<std::size_t>(order - 1U) * static_cast<std::size_t>(heads);
  }
};

struct EngramMapExpectations {
  std::optional<base::Sha256Digest> packed_sha256 = std::nullopt;
  std::optional<base::Sha256Digest> tokenizer_sha256 = std::nullopt;
  std::optional<base::Sha256Digest> config_sha256 = std::nullopt;
  std::optional<std::uint32_t> vocab_start_for_derivation = std::nullopt;
};

// Streaming per-request lookback ring of the preceding compressed token IDs
// (initialized to kEngramDeadToken). Must travel with branch snapshots, spills,
// restores, and speculative rollbacks.
struct EngramHistory {
  std::array<std::int32_t, kMaxEngramOrder> ring{};
  std::uint32_t order = 4;

  EngramHistory() { Reset(4); }
  explicit EngramHistory(std::uint32_t max_order) { Reset(max_order); }

  void Reset(std::uint32_t max_order) {
    order = max_order <= kMaxEngramOrder ? max_order : kMaxEngramOrder;
    ring.fill(kEngramDeadToken);
  }

  // Pushes the current token's compressed ID (or kEngramDeadToken for an image
  // or masked position) into slot 0, shifting older entries right.
  void Push(std::int32_t compressed_id) {
    for (std::uint32_t i = order; i > 1; --i) {
      ring.at(i - 1) = ring.at(i - 2);
    }
    if (order > 0) {
      ring[0] = compressed_id;
    }
  }
};

// Deterministic primality test for 64-bit unsigned integers.
bool IsEngramPrime(std::uint64_t n);

// Exact NumPy SeedSequence(10007 * layer_id) -> PCG64 -> Lemire bounded u64
// multiplier derivation from DeepSeek's inference/engram.py.
std::expected<std::vector<std::uint64_t>, Error> ComputeEngramMultipliers(
    std::uint32_t layer_id, std::uint32_t order, std::uint32_t compressed_vocab);

// Exact disjoint prime bucket derivation from DeepSeek's EngramLayout.from_args.
std::expected<std::vector<std::vector<std::uint32_t>>, Error> DeriveEngramPrimes(
    std::span<const std::uint32_t> layer_ids, std::uint32_t order, std::uint32_t heads,
    std::uint32_t vocab_start);

// Parses and validates a raw DSENGR01 binary payload.
std::expected<EngramTokenMap, Error> ParseEngramTokenMap(
    std::span<const std::byte> bytes, const EngramMapExpectations& expectations = {});

// Opens (honoring LinkPolicy) and validates an `engram-token-map.bin` file.
std::expected<EngramTokenMap, Error> ReadEngramTokenMap(
    const std::filesystem::path& path, const EngramMapExpectations& expectations = {});

// Verifies that every layer's multipliers and prime bucket sizes match the
// normative DeepSeek derivation from `engram_vocab_start`.
std::expected<void, Error> ValidateEngramMapDerivation(const EngramTokenMap& map,
                                                       std::uint32_t engram_vocab_start);

// Computes the `(order - 1) * heads` row IDs for one position of a sequence,
// matching DeepSeek's `NgramHashState.forward`:
//   - `history[pos]` must be in `[0, raw_vocab)` (or negative for DEAD).
//   - If `token_mask` is non-empty, `token_mask.size()` must equal `history.size()`,
//     and `!token_mask[pos]` forces DEAD.
//   - Lookback stops at sequence start or the first DEAD token, filling that
//     shift and all older shifts with `map.compressed_pad_id`.
std::expected<void, Error> ComputeEngramHashes(
    const EngramTokenMap& map, std::span<const std::int32_t> history, std::size_t position,
    std::span<const bool> token_mask, std::size_t layer_index, std::span<std::int32_t> out_rows);

// Computes row IDs from a streaming per-request lookback ring (after pushing
// the current token's compressed ID, or kEngramDeadToken if masked).
std::expected<void, Error> ComputeEngramHashes(const EngramTokenMap& map,
                                               const EngramHistory& history,
                                               std::size_t layer_index,
                                               std::span<std::int32_t> out_rows);

struct BuildEngramTokenMapParams {
  std::string_view tokenizer_json{};
  base::Sha256Digest tokenizer_sha256{};
  base::Sha256Digest config_sha256{};
  std::vector<std::uint32_t> layer_ids{};
  std::vector<std::uint32_t> num_embeddings{};
  std::uint32_t order = 0;
  std::uint32_t heads = 0;
  std::uint32_t vocab_start = 0;
  std::uint32_t pad_token_id = 0;
  std::uint32_t expected_compressed_vocab = 0;
};

// Synthesizes a normative DSENGR01 `engram-token-map.bin` directly from a
// checkpoint's `tokenizer.json` and Engram config (matching DeepSeek's
// `inference/engram.py` bit-for-bit using pinned UCD 15.1.0 tables).
std::expected<std::vector<std::byte>, Error> BuildEngramTokenMap(
    const BuildEngramTokenMapParams& params);

}  // namespace llmp::import

#endif  // LLMP_IMPORT_ENGRAM_TOKEN_MAP_H_
