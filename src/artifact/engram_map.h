// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Runtime-usable, vendor-free reader and hasher for DeepSeek-V4.1's packed
// `DSENGR01` Engram token map (`meta/engram-token-map.bin`).
// Validates header, exact size, strictly increasing layer IDs, odd bounded
// multipliers, disjoint primes, prefix-sum offsets, and lookup range.

#ifndef LLMP_ARTIFACT_ENGRAM_MAP_H_
#define LLMP_ARTIFACT_ENGRAM_MAP_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "artifact/error.h"
#include "base/sha256.h"

namespace llmp::artifact {

inline constexpr std::string_view kEngramMapFilename = "engram-token-map.bin";
inline constexpr std::string_view kEngramMapMagic = "DSENGR01";
inline constexpr std::size_t kEngramMapHeaderBytes = 96;
inline constexpr std::uint64_t kMaxEngramMapBytes = std::uint64_t{16} << 20U;
inline constexpr std::uint32_t kMaxEngramLayers = 16;
inline constexpr std::uint32_t kMaxEngramOrder = 16;
inline constexpr std::uint32_t kMaxEngramHeads = 64;
inline constexpr std::uint32_t kMaxEngramVocab = std::uint32_t{1} << 21U;

struct EngramLayerTable {
  std::uint32_t layer_id = 0;
  std::uint32_t rows = 0;
  std::vector<std::uint64_t> multipliers;
  std::vector<std::uint32_t> primes;
  std::vector<std::uint32_t> offsets;

  std::size_t hash_cols() const noexcept { return primes.size(); }
};

struct EngramMap {
  std::uint32_t raw_vocab = 0;
  std::uint32_t compressed_vocab = 0;
  std::uint32_t compressed_pad_id = 0;
  std::uint32_t order = 0;
  std::uint32_t heads = 0;
  base::Sha256Digest tokenizer_sha256{};
  base::Sha256Digest config_sha256{};
  base::Sha256Digest packed_sha256{};
  std::vector<EngramLayerTable> layers;
  std::vector<std::uint32_t> lookup;

  const EngramLayerTable* FindLayer(std::uint32_t layer_id) const noexcept;
};

// Parses and validates a raw `DSENGR01` binary buffer.
std::expected<EngramMap, Error> ParseEngramMap(std::span<const std::byte> bytes);

// Computes the `(order - 1) * heads` row IDs for `position` in `history` for
// the Engram layer matching `layer_id` (matching DeepSeek `inference/engram.py`:
// negative history entries act as DEAD barriers filling that shift and all
// older shifts with `compressed_pad_id`).
std::expected<void, std::string> ComputeEngramRowsForLayer(const EngramMap& map,
                                                           std::uint32_t layer_id,
                                                           std::span<const std::int32_t> history,
                                                           std::uint32_t position,
                                                           std::span<std::int32_t> out_rows);

// Head boundaries include the terminal row. Planning uses equal strides,
// while lookup subtracts the actual first row of each range.
struct EngramPartition {
  std::uint64_t stride = 0;
  std::vector<std::int64_t> offsets{};
};
std::expected<EngramPartition, std::string> RebaseEngramHeads(
    std::span<const std::uint64_t> boundaries, std::size_t ways);

// Return local row IDs for one half of the hash heads. The real row
// offset may differ from the padded storage stride.
std::expected<void, std::string> ComputePairedEngramRows(const EngramMap& map,
                                                         std::uint32_t layer_id,
                                                         std::span<const std::int32_t> history,
                                                         std::uint32_t position, std::uint32_t rank,
                                                         std::span<std::int32_t> out);

}  // namespace llmp::artifact

#endif  // LLMP_ARTIFACT_ENGRAM_MAP_H_
