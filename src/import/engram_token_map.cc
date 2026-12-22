// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/engram_token_map.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <limits>
#include <set>
#include <span>
#include <string_view>
#include <vector>

#include "base/sha256.h"
#include "import/error.h"
#include "import/files.h"

namespace llmp::import {
namespace {

std::unexpected<Error> Fail(Rule rule, std::string_view reason, std::uint64_t item = kNoItem) {
  return std::unexpected(Error{.rule = rule, .reason = reason, .item = item});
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

std::uint32_t HashMix(std::uint32_t value, std::uint32_t& hash_const) {
  value ^= hash_const;
  hash_const *= 0x931e8875U;
  value *= hash_const;
  value ^= value >> 16U;
  return value;
}

std::uint32_t MixWords(std::uint32_t x, std::uint32_t y) {
  std::uint32_t r = (0xca01f9ddU * x) - (0x4973f715U * y);
  r ^= r >> 16U;
  return r;
}

// NumPy SeedSequence(seed) -> PCG64 (XSL-RR 128/64) -> Lemire bounded u64.
class NumpyPcg64 {
 public:
  explicit NumpyPcg64(std::uint64_t seed) {
    // Split seed into 32-bit little-endian entropy words (matching NumPy).
    std::array<std::uint32_t, 2> entropy = {
        static_cast<std::uint32_t>(seed & 0xffffffffULL),
        static_cast<std::uint32_t>(seed >> 32U),
    };
    const std::size_t entropy_len = entropy[1] == 0 ? 1 : 2;
    std::array<std::uint32_t, 4> mixer{};
    std::uint32_t hc = 0x43b0d7e5U;
    for (std::size_t i = 0; i < mixer.size(); ++i) {
      mixer[i] = HashMix(i < entropy_len ? entropy[i] : 0U, hc);
    }
    for (std::size_t src = 0; src < mixer.size(); ++src) {
      for (std::size_t dst = 0; dst < mixer.size(); ++dst) {
        if (src != dst) {
          mixer[dst] = MixWords(mixer[dst], HashMix(mixer[src], hc));
        }
      }
    }
    std::array<std::uint32_t, 8> out{};
    std::uint32_t hcb = 0x8b51f9ddU;
    for (std::size_t i = 0; i < out.size(); ++i) {
      std::uint32_t dv = mixer[i % mixer.size()];
      dv ^= hcb;
      hcb *= 0x58f38dedU;
      dv *= hcb;
      dv ^= dv >> 16U;
      out[i] = dv;
    }
    std::array<std::uint64_t, 4> w{};
    for (std::size_t i = 0; i < w.size(); ++i) {
      w[i] = static_cast<std::uint64_t>(out[2 * i]) |
             (static_cast<std::uint64_t>(out[(2 * i) + 1]) << 32U);
    }
    const unsigned __int128 init_state = (static_cast<unsigned __int128>(w[0]) << 64U) | w[1];
    const unsigned __int128 init_seq = (static_cast<unsigned __int128>(w[2]) << 64U) | w[3];
    inc_ = (init_seq << 1U) | 1U;
    state_ = 0;
    state_ = (state_ * kMultiplier) + inc_;
    state_ += init_state;
    state_ = (state_ * kMultiplier) + inc_;
  }

  std::uint64_t Next64() {
    state_ = (state_ * kMultiplier) + inc_;
    const auto hi = static_cast<std::uint64_t>(state_ >> 64U);
    const auto lo = static_cast<std::uint64_t>(state_);
    const auto rot = static_cast<int>(hi >> 58U);
    return std::rotr(lo ^ hi, rot);
  }

  // Lemire's bounded generator matching NumPy Generator.integers(0, bound).
  std::uint64_t BoundedBelow(std::uint64_t bound) {
    const std::uint64_t threshold = (std::uint64_t{0} - bound) % bound;
    for (;;) {
      const std::uint64_t x = Next64();
      const unsigned __int128 m = static_cast<unsigned __int128>(x) * bound;
      if (static_cast<std::uint64_t>(m) >= threshold) {
        return static_cast<std::uint64_t>(m >> 64U);
      }
    }
  }

 private:
  static constexpr unsigned __int128 kMultiplier =
      (static_cast<unsigned __int128>(0x2360ed051fc65da4ULL) << 64U) | 0x4385df649fccf645ULL;
  unsigned __int128 state_ = 0;
  unsigned __int128 inc_ = 0;
};

}  // namespace

bool IsEngramPrime(std::uint64_t n) {
  if (n < 2) return false;
  constexpr std::array<std::uint64_t, 12> kBases = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
  for (const std::uint64_t p : kBases) {
    if (n == p) return true;
    if (n % p == 0) return false;
  }
  std::uint64_t d = n - 1;
  unsigned s = 0;
  while ((d & 1U) == 0) {
    d >>= 1U;
    ++s;
  }
  for (const std::uint64_t a : kBases) {
    if (a >= n) break;
    std::uint64_t x = ModPow(a, d, n);
    if (x == 1 || x == n - 1) continue;
    bool composite = true;
    for (unsigned r = 1; r < s; ++r) {
      x = ModMul(x, x, n);
      if (x == n - 1) {
        composite = false;
        break;
      }
    }
    if (composite) return false;
  }
  return true;
}

std::expected<std::vector<std::uint64_t>, Error> ComputeEngramMultipliers(
    std::uint32_t layer_id, std::uint32_t order, std::uint32_t compressed_vocab) {
  if (order < 2 || order > kMaxEngramOrder || compressed_vocab == 0) {
    return Fail(Rule::kConfig, "invalid engram multiplier parameters");
  }
  constexpr std::uint64_t kMaxLong =
      static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  const std::uint64_t bound = std::max<std::uint64_t>(1, (kMaxLong / compressed_vocab) / 2);
  std::uint64_t seed = 0;
  if (__builtin_mul_overflow(std::uint64_t{10007}, std::uint64_t{layer_id}, &seed)) {
    return Fail(Rule::kBounds, "engram multiplier seed overflows");
  }
  NumpyPcg64 rng(seed);
  std::vector<std::uint64_t> out(order);
  for (std::uint64_t& m : out) {
    m = (rng.BoundedBelow(bound) * 2U) + 1U;
  }
  return out;
}

std::expected<std::vector<std::vector<std::uint32_t>>, Error> DeriveEngramPrimes(
    std::span<const std::uint32_t> layer_ids, std::uint32_t order, std::uint32_t heads,
    std::uint32_t vocab_start) {
  if (layer_ids.empty() || layer_ids.size() > kMaxEngramLayers || order < 2 ||
      order > kMaxEngramOrder || heads == 0 || heads > kMaxEngramHeads || vocab_start == 0) {
    return Fail(Rule::kConfig, "invalid engram prime derivation parameters");
  }
  std::vector<std::vector<std::uint32_t>> out;
  out.reserve(layer_ids.size());
  std::set<std::uint64_t> seen;
  for (std::size_t li = 0; li < layer_ids.size(); ++li) {
    std::vector<std::uint32_t> layer_primes;
    layer_primes.reserve(static_cast<std::size_t>(order - 1U) * heads);
    for (std::uint32_t n = 1; n < order; ++n) {
      std::uint64_t candidate = std::uint64_t{vocab_start} - 1U;
      for (std::uint32_t h = 0; h < heads; ++h) {
        do {
          if (candidate >= std::numeric_limits<std::uint32_t>::max()) {
            return Fail(Rule::kBounds, "engram prime bucket exceeds u32");
          }
          ++candidate;
        } while (!IsEngramPrime(candidate) || seen.contains(candidate));
        seen.insert(candidate);
        layer_primes.push_back(static_cast<std::uint32_t>(candidate));
      }
    }
    out.push_back(std::move(layer_primes));
  }
  return out;
}

std::expected<EngramTokenMap, Error> ParseEngramTokenMap(
    std::span<const std::byte> bytes, const EngramMapExpectations& expectations) {
  if (bytes.size() > kMaxEngramMapBytes) {
    return Fail(Rule::kBounds, "engram-token-map.bin exceeds maximum size cap");
  }
  if (bytes.size() < kEngramMapHeaderBytes) {
    return Fail(Rule::kContainer, "engram-token-map.bin shorter than its header");
  }
  const std::string_view magic(reinterpret_cast<const char*>(bytes.data()), kEngramMapMagic.size());
  if (magic != kEngramMapMagic) {
    return Fail(Rule::kContainer, "engram-token-map.bin has invalid magic");
  }
  EngramTokenMap out;
  out.packed_sha256 = base::Sha256().Update(bytes).Finish();
  if (expectations.packed_sha256 && out.packed_sha256 != *expectations.packed_sha256) {
    return Fail(Rule::kContainer, "engram-token-map.bin SHA-256 mismatch");
  }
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
    return Fail(Rule::kContainer, "engram-token-map.bin header dimensions are invalid");
  }
  std::memcpy(out.tokenizer_sha256.data(), bytes.data() + 32, out.tokenizer_sha256.size());
  std::memcpy(out.config_sha256.data(), bytes.data() + 64, out.config_sha256.size());
  if (expectations.tokenizer_sha256 && out.tokenizer_sha256 != *expectations.tokenizer_sha256) {
    return Fail(Rule::kContainer, "engram-token-map.bin tokenizer SHA-256 mismatch");
  }
  if (expectations.config_sha256 && out.config_sha256 != *expectations.config_sha256) {
    return Fail(Rule::kContainer, "engram-token-map.bin config SHA-256 mismatch");
  }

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
    return Fail(Rule::kContainer, "engram-token-map.bin size does not match header layout");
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
    EngramLayerMap layer;
    layer.layer_id = ReadU32Le(bytes, pos);
    layer.rows = ReadU32Le(bytes, pos + 4);
    pos += 8;
    if (li > 0 && layer.layer_id <= out.layers.back().layer_id) {
      return Fail(Rule::kContainer, "engram-token-map.bin layer IDs are not strictly increasing",
                  li);
    }
    layer.multipliers.resize(out.order);
    for (std::uint32_t k = 0; k < out.order; ++k) {
      const std::uint64_t m = ReadU64Le(bytes, pos);
      pos += 8;
      if ((m & 1U) == 0 || m > max_multiplier) {
        return Fail(Rule::kContainer, "engram-token-map.bin has an invalid hash multiplier", li);
      }
      layer.multipliers[k] = m;
    }
    layer.primes.resize(hash_cols);
    for (std::size_t h = 0; h < hash_cols; ++h) {
      const std::uint32_t p = ReadU32Le(bytes, pos);
      pos += 4;
      if (!IsEngramPrime(p) || !seen_primes.insert(p).second) {
        return Fail(Rule::kContainer, "engram-token-map.bin has a non-prime or duplicate bucket",
                    li);
      }
      layer.primes[h] = p;
    }
    layer.offsets.resize(hash_cols);
    std::uint64_t running = 0;
    for (std::size_t h = 0; h < hash_cols; ++h) {
      const std::uint32_t off = ReadU32Le(bytes, pos);
      pos += 4;
      if (off != running) {
        return Fail(Rule::kContainer, "engram-token-map.bin bucket offset disagrees with primes",
                    li);
      }
      if (__builtin_add_overflow(running, std::uint64_t{layer.primes[h]}, &running) ||
          running > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        return Fail(Rule::kBounds, "engram-token-map.bin bucket range overflows signed row ID", li);
      }
      layer.offsets[h] = off;
    }
    if (running != layer.rows) {
      return Fail(Rule::kContainer, "engram-token-map.bin layer row count disagrees with primes",
                  li);
    }
    out.layers.push_back(std::move(layer));
  }

  out.lookup.resize(out.raw_vocab);
  for (std::uint32_t tok = 0; tok < out.raw_vocab; ++tok) {
    const std::uint32_t cid = ReadU32Le(bytes, pos);
    pos += 4;
    if (cid >= out.compressed_vocab) {
      return Fail(Rule::kContainer, "engram-token-map.bin lookup entry exceeds compressed vocab",
                  tok);
    }
    out.lookup[tok] = cid;
  }

  if (expectations.vocab_start_for_derivation) {
    if (auto ok = ValidateEngramMapDerivation(out, *expectations.vocab_start_for_derivation); !ok) {
      return std::unexpected(ok.error());
    }
  }
  return out;
}

std::expected<EngramTokenMap, Error> ReadEngramTokenMap(const std::filesystem::path& path,
                                                        const EngramMapExpectations& expectations) {
  auto opened = OpenCheckpointFile(path, kNoItem);
  if (!opened) return std::unexpected(opened.error());
  auto text = ReadDocument(*opened, kMaxEngramMapBytes, kNoItem);
  if (!text) return std::unexpected(text.error());
  return ParseEngramTokenMap(std::as_bytes(std::span(*text)), expectations);
}

std::expected<void, Error> ValidateEngramMapDerivation(const EngramTokenMap& map,
                                                       std::uint32_t engram_vocab_start) {
  std::vector<std::uint32_t> layer_ids;
  layer_ids.reserve(map.layers.size());
  for (const auto& layer : map.layers) layer_ids.push_back(layer.layer_id);
  auto expected_primes = DeriveEngramPrimes(layer_ids, map.order, map.heads, engram_vocab_start);
  if (!expected_primes) return std::unexpected(expected_primes.error());
  for (std::size_t li = 0; li < map.layers.size(); ++li) {
    const auto& layer = map.layers[li];
    if (layer.primes != (*expected_primes)[li]) {
      return Fail(Rule::kContainer, "engram-token-map.bin primes disagree with normative layout",
                  li);
    }
    auto expected_mults = ComputeEngramMultipliers(layer.layer_id, map.order, map.compressed_vocab);
    if (!expected_mults) return std::unexpected(expected_mults.error());
    if (layer.multipliers != *expected_mults) {
      return Fail(Rule::kContainer,
                  "engram-token-map.bin multipliers disagree with normative PCG64 derivation", li);
    }
  }
  return {};
}

std::expected<void, Error> ComputeEngramHashes(
    const EngramTokenMap& map, std::span<const std::int32_t> history, std::size_t position,
    std::span<const bool> token_mask, std::size_t layer_index, std::span<std::int32_t> out_rows) {
  if (layer_index >= map.layers.size()) {
    return Fail(Rule::kBounds, "engram layer index out of range", layer_index);
  }
  if (position >= history.size()) {
    return Fail(Rule::kBounds, "engram hash position out of range", position);
  }
  if (!token_mask.empty() && token_mask.size() != history.size()) {
    return Fail(Rule::kBounds, "engram token_mask length disagrees with history");
  }
  const EngramLayerMap& layer = map.layers[layer_index];
  if (out_rows.size() != layer.hash_cols()) {
    return Fail(Rule::kBounds, "engram hash output buffer has wrong column count");
  }

  std::array<std::uint64_t, kMaxEngramOrder> tokens{};
  bool blocked = false;
  for (std::uint32_t shift = 0; shift < map.order; ++shift) {
    if (blocked || shift > position) {
      blocked = true;
      tokens.at(shift) = map.compressed_pad_id;
      continue;
    }
    const std::size_t src_pos = position - shift;
    if (!token_mask.empty() && !token_mask[src_pos]) {
      blocked = true;
      tokens.at(shift) = map.compressed_pad_id;
      continue;
    }
    const std::int32_t raw_id = history[src_pos];
    if (raw_id < 0) {
      blocked = true;
      tokens.at(shift) = map.compressed_pad_id;
      continue;
    }
    if (static_cast<std::uint32_t>(raw_id) >= map.raw_vocab) {
      return Fail(Rule::kBounds, "engram token ID exceeds raw_vocab", src_pos);
    }
    tokens.at(shift) = map.lookup[static_cast<std::size_t>(raw_id)];
  }

  std::uint64_t rolling = tokens[0] * layer.multipliers[0];
  for (std::uint32_t i = 1; i < map.order; ++i) {
    rolling ^= tokens.at(i) * layer.multipliers[i];
    const std::size_t base = static_cast<std::size_t>(i - 1U) * map.heads;
    for (std::uint32_t h = 0; h < map.heads; ++h) {
      const std::size_t col = base + h;
      const std::uint64_t row = (rolling % layer.primes[col]) + layer.offsets[col];
      if (row >= layer.rows ||
          row > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        return Fail(Rule::kBounds, "computed engram row ID exceeds table bounds", col);
      }
      out_rows[col] = static_cast<std::int32_t>(row);
    }
  }
  return {};
}

std::expected<void, Error> ComputeEngramHashes(const EngramTokenMap& map,
                                               const EngramHistory& history,
                                               std::size_t layer_index,
                                               std::span<std::int32_t> out_rows) {
  if (layer_index >= map.layers.size()) {
    return Fail(Rule::kBounds, "engram layer index out of range", layer_index);
  }
  const EngramLayerMap& layer = map.layers[layer_index];
  if (out_rows.size() != layer.hash_cols()) {
    return Fail(Rule::kBounds, "engram hash output buffer has wrong column count");
  }
  if (history.order != map.order) {
    return Fail(Rule::kBounds, "engram history order disagrees with map");
  }
  std::array<std::uint64_t, kMaxEngramOrder> tokens{};
  bool blocked = false;
  for (std::uint32_t shift = 0; shift < map.order; ++shift) {
    const std::int32_t cid = history.ring.at(shift);
    if (blocked || cid == kEngramDeadToken) {
      blocked = true;
      tokens.at(shift) = map.compressed_pad_id;
      continue;
    }
    if (cid < 0 || static_cast<std::uint32_t>(cid) >= map.compressed_vocab) {
      return Fail(Rule::kBounds, "engram history compressed ID exceeds compressed_vocab", shift);
    }
    tokens.at(shift) = static_cast<std::uint64_t>(cid);
  }
  std::uint64_t rolling = tokens[0] * layer.multipliers[0];
  for (std::uint32_t i = 1; i < map.order; ++i) {
    rolling ^= tokens.at(i) * layer.multipliers[i];
    const std::size_t base = static_cast<std::size_t>(i - 1U) * map.heads;
    for (std::uint32_t h = 0; h < map.heads; ++h) {
      const std::size_t col = base + h;
      const std::uint64_t row = (rolling % layer.primes[col]) + layer.offsets[col];
      if (row >= layer.rows ||
          row > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        return Fail(Rule::kBounds, "computed engram row ID exceeds table bounds", col);
      }
      out_rows[col] = static_cast<std::int32_t>(row);
    }
  }
  return {};
}

}  // namespace llmp::import
