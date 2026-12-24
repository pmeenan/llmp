// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "artifact/engram_map.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <limits>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/sha256.h"

namespace llmp::artifact {
namespace {

std::unexpected<Error> Fail(Rule rule, std::string_view reason, std::uint64_t item = kNoItem) {
  return std::unexpected(Error{.rule = rule, .reason = std::string(reason), .item = item});
}

std::uint32_t ReadU32Le(std::span<const std::byte> data, std::size_t offset) {
  std::uint32_t v = 0;
  for (std::size_t i = 0; i < 4; ++i) {
    v |= static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(data[offset + i])) << (8U * i);
  }
  return v;
}

std::uint64_t ReadU64Le(std::span<const std::byte> data, std::size_t offset) {
  std::uint64_t v = 0;
  for (std::size_t i = 0; i < 8; ++i) {
    v |= static_cast<std::uint64_t>(std::to_integer<std::uint8_t>(data[offset + i])) << (8U * i);
  }
  return v;
}

std::uint64_t ModMul(std::uint64_t a, std::uint64_t b, std::uint64_t mod) {
  return static_cast<std::uint64_t>((static_cast<unsigned __int128>(a) * b) % mod);
}

std::uint64_t ModPow(std::uint64_t base, std::uint64_t exp, std::uint64_t mod) {
  std::uint64_t result = 1;
  base %= mod;
  while (exp > 0) {
    if ((exp & 1U) != 0) result = ModMul(result, base, mod);
    base = ModMul(base, base, mod);
    exp >>= 1U;
  }
  return result;
}

bool IsPrime(std::uint64_t n) {
  if (n < 2) return false;
  static constexpr std::array<std::uint64_t, 12> kSmall = {2,  3,  5,  7,  11, 13,
                                                           17, 19, 23, 29, 31, 37};
  for (const std::uint64_t p : kSmall) {
    if (n == p) return true;
    if (n % p == 0) return false;
  }
  std::uint64_t d = n - 1;
  unsigned s = 0;
  while ((d & 1U) == 0) {
    d >>= 1U;
    ++s;
  }
  for (const std::uint64_t a : kSmall) {
    if (a >= n) continue;
    std::uint64_t x = ModPow(a, d, n);
    if (x == 1 || x == n - 1) continue;
    bool witness = true;
    for (unsigned r = 1; r < s; ++r) {
      x = ModMul(x, x, n);
      if (x == n - 1) {
        witness = false;
        break;
      }
    }
    if (witness) return false;
  }
  return true;
}

}  // namespace

const EngramLayerTable* EngramMap::FindLayer(std::uint32_t layer_id) const noexcept {
  for (const auto& layer : layers) {
    if (layer.layer_id == layer_id) return &layer;
  }
  return nullptr;
}

std::expected<EngramMap, Error> ParseEngramMap(std::span<const std::byte> bytes) {
  if (bytes.size() > kMaxEngramMapBytes) {
    return Fail(Rule::kBounds, "engram-token-map.bin exceeds maximum size cap");
  }
  if (bytes.size() < kEngramMapHeaderBytes) {
    return Fail(Rule::kSchema, "engram-token-map.bin shorter than its header");
  }
  const std::string_view magic(reinterpret_cast<const char*>(bytes.data()), kEngramMapMagic.size());
  if (magic != kEngramMapMagic) {
    return Fail(Rule::kSchema, "engram-token-map.bin has invalid magic");
  }
  EngramMap out;
  out.packed_sha256 = base::Sha256().Update(bytes).Finish();
  out.raw_vocab = ReadU32Le(bytes, 8);
  out.compressed_vocab = ReadU32Le(bytes, 12);
  out.compressed_pad_id = ReadU32Le(bytes, 16);
  out.order = ReadU32Le(bytes, 20);
  out.heads = ReadU32Le(bytes, 24);
  const std::uint32_t layer_count = ReadU32Le(bytes, 28);
  if (out.raw_vocab == 0 || out.raw_vocab > kMaxEngramVocab || out.compressed_vocab == 0 ||
      out.compressed_vocab > out.raw_vocab || out.compressed_pad_id >= out.compressed_vocab ||
      out.order < 2 || out.order > kMaxEngramOrder || out.heads == 0 ||
      out.heads > kMaxEngramHeads || layer_count == 0 || layer_count > kMaxEngramLayers) {
    return Fail(Rule::kSchema, "engram-token-map.bin header dimensions are invalid");
  }
  std::memcpy(out.tokenizer_sha256.data(), bytes.data() + 32, out.tokenizer_sha256.size());
  std::memcpy(out.config_sha256.data(), bytes.data() + 64, out.config_sha256.size());

  const std::size_t hash_cols =
      static_cast<std::size_t>(out.order - 1U) * static_cast<std::size_t>(out.heads);
  std::uint64_t record_bytes = 0;
  std::uint64_t layers_bytes = 0;
  std::uint64_t lookup_bytes = 0;
  std::uint64_t expected_size = 0;
  if (__builtin_mul_overflow(std::uint64_t{out.order}, std::uint64_t{8}, &record_bytes) ||
      __builtin_add_overflow(record_bytes, std::uint64_t{8}, &record_bytes) ||
      __builtin_add_overflow(record_bytes, std::uint64_t{hash_cols} * 8U, &record_bytes) ||
      __builtin_mul_overflow(std::uint64_t{layer_count}, record_bytes, &layers_bytes) ||
      __builtin_mul_overflow(std::uint64_t{out.raw_vocab}, std::uint64_t{4}, &lookup_bytes) ||
      __builtin_add_overflow(kEngramMapHeaderBytes, layers_bytes, &expected_size) ||
      __builtin_add_overflow(expected_size, lookup_bytes, &expected_size)) {
    return Fail(Rule::kBounds, "engram-token-map.bin layout size overflows");
  }
  if (bytes.size() != expected_size) {
    return Fail(Rule::kSchema, "engram-token-map.bin size does not match header layout");
  }

  constexpr std::uint64_t kMaxLong =
      static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  const std::uint64_t max_mult_val =
      std::max<std::uint64_t>(1, (kMaxLong / out.compressed_vocab) / 2);
  const std::uint64_t max_multiplier = ((max_mult_val - 1U) * 2U) + 1U;

  std::size_t pos = kEngramMapHeaderBytes;
  std::set<std::uint32_t> seen_primes;
  out.layers.reserve(layer_count);
  for (std::uint32_t li = 0; li < layer_count; ++li) {
    EngramLayerTable layer;
    layer.layer_id = ReadU32Le(bytes, pos);
    layer.rows = ReadU32Le(bytes, pos + 4);
    pos += 8;
    if (li > 0 && layer.layer_id <= out.layers.back().layer_id) {
      return Fail(Rule::kSchema, "engram-token-map.bin layer IDs are not strictly increasing", li);
    }
    layer.multipliers.resize(out.order);
    for (std::uint32_t k = 0; k < out.order; ++k) {
      const std::uint64_t m = ReadU64Le(bytes, pos);
      pos += 8;
      if ((m & 1U) == 0 || m > max_multiplier) {
        return Fail(Rule::kSchema, "engram-token-map.bin has an invalid hash multiplier", li);
      }
      layer.multipliers[k] = m;
    }
    layer.primes.resize(hash_cols);
    for (std::size_t h = 0; h < hash_cols; ++h) {
      const std::uint32_t p = ReadU32Le(bytes, pos);
      pos += 4;
      if (!IsPrime(p) || !seen_primes.insert(p).second) {
        return Fail(Rule::kSchema, "engram-token-map.bin has a non-prime or duplicate bucket", li);
      }
      layer.primes[h] = p;
    }
    layer.offsets.resize(hash_cols);
    std::uint64_t running = 0;
    for (std::size_t h = 0; h < hash_cols; ++h) {
      const std::uint32_t off = ReadU32Le(bytes, pos);
      pos += 4;
      if (off != running) {
        return Fail(Rule::kSchema, "engram-token-map.bin bucket offset disagrees with primes", li);
      }
      if (__builtin_add_overflow(running, std::uint64_t{layer.primes[h]}, &running) ||
          running > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        return Fail(Rule::kBounds, "engram-token-map.bin bucket range overflows signed row ID", li);
      }
      layer.offsets[h] = off;
    }
    if (running != layer.rows) {
      return Fail(Rule::kSchema, "engram-token-map.bin layer row count disagrees with primes", li);
    }
    out.layers.push_back(std::move(layer));
  }

  out.lookup.resize(out.raw_vocab);
  for (std::uint32_t tok = 0; tok < out.raw_vocab; ++tok) {
    const std::uint32_t cid = ReadU32Le(bytes, pos);
    pos += 4;
    if (cid >= out.compressed_vocab) {
      return Fail(Rule::kSchema, "engram-token-map.bin lookup entry exceeds compressed vocab", tok);
    }
    out.lookup[tok] = cid;
  }
  return out;
}

std::expected<void, std::string> ComputeEngramRowsForLayer(const EngramMap& map,
                                                           std::uint32_t layer_id,
                                                           std::span<const std::int32_t> history,
                                                           std::uint32_t position,
                                                           std::span<std::int32_t> out_rows) {
  const EngramLayerTable* layer = map.FindLayer(layer_id);
  if (layer == nullptr) {
    return std::unexpected(std::format("engram-token-map.bin lacks layer {}", layer_id));
  }
  if (position >= history.size()) {
    return std::unexpected("engram row position exceeds history length");
  }
  if (out_rows.size() != layer->hash_cols()) {
    return std::unexpected("engram row output buffer has wrong column count");
  }
  std::array<std::uint64_t, kMaxEngramOrder> tokens{};
  bool blocked = false;
  for (std::uint32_t shift = 0; shift < map.order; ++shift) {
    if (blocked || shift > position) {
      blocked = true;
      tokens.at(shift) = map.compressed_pad_id;
      continue;
    }
    const std::int32_t raw_id = history[static_cast<std::size_t>(position - shift)];
    if (raw_id < 0) {
      blocked = true;
      tokens.at(shift) = map.compressed_pad_id;
      continue;
    }
    if (static_cast<std::uint32_t>(raw_id) >= map.raw_vocab) {
      return std::unexpected(
          std::format("engram token ID {} exceeds raw_vocab {}", raw_id, map.raw_vocab));
    }
    tokens.at(shift) = map.lookup[static_cast<std::size_t>(raw_id)];
  }
  std::uint64_t rolling = tokens[0] * layer->multipliers[0];
  for (std::uint32_t i = 1; i < map.order; ++i) {
    rolling ^= tokens.at(i) * layer->multipliers[i];
    const std::size_t base = static_cast<std::size_t>(i - 1U) * map.heads;
    for (std::uint32_t h = 0; h < map.heads; ++h) {
      const std::size_t col = base + h;
      const std::uint64_t row = (rolling % layer->primes[col]) + layer->offsets[col];
      if (row >= layer->rows ||
          row > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        return std::unexpected("computed engram row ID exceeds table bounds");
      }
      out_rows[col] = static_cast<std::int32_t>(row);
    }
  }
  return {};
}

std::expected<EngramPartition, std::string> RebaseEngramHeads(std::span<const std::uint64_t> rows,
                                                              std::size_t ways) {
  if (!ways || rows.size() < 2 || (rows.size() - 1) % ways || rows.front() != 0)
    return std::unexpected("invalid Engram head partition");
  EngramPartition result;
  const auto count = (rows.size() - 1) / ways;
  for (std::size_t i = 1; i < rows.size(); ++i) {
    if (rows[i] <= rows[i - 1]) return std::unexpected("non-increasing Engram rows");
    if (i % count == 0) result.stride = std::max(result.stride, rows[i] - rows[i - count]);
  }
  if (result.stride > INT32_MAX / ways) return std::unexpected("Engram row overflow");
  for (std::size_t i = 0; i + 1 < rows.size(); ++i)
    result.offsets.push_back(static_cast<std::int64_t>((i / count) * result.stride +
                                                       (rows[i] - rows[i / count * count])));
  return result;
}

std::expected<void, std::string> ComputePairedEngramRows(const EngramMap& map,
                                                         std::uint32_t layer_id,
                                                         std::span<const std::int32_t> history,
                                                         std::uint32_t position, std::uint32_t rank,
                                                         std::span<std::int32_t> out) {
  const auto* layer = map.FindLayer(layer_id);
  if (rank > 1 || !layer || layer->hash_cols() > kMaxEngramOrder * kMaxEngramHeads || out.empty() ||
      layer->hash_cols() != 2 * out.size())
    return std::unexpected("paired Engram row count differs from head slice");
  std::array<std::int32_t, kMaxEngramOrder * kMaxEngramHeads> rows;
  auto full = std::span(rows).first(layer->hash_cols());
  auto ok = ComputeEngramRowsForLayer(map, layer_id, history, position, full);
  if (!ok) return ok;
  const auto first = rank * out.size();
  const auto base = static_cast<std::int32_t>(layer->offsets[first]);
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = full[first + i] - base;
  return {};
}

}  // namespace llmp::artifact
