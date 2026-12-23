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
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "import/engram_nfkd_data.h"
#include "import/error.h"
#include "import/files.h"
#include "tokenizer/unicode.h"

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

namespace {

void WriteU32Le(std::vector<std::byte>& dst, std::uint32_t v) {
  for (std::size_t i = 0; i < 4; ++i) {
    dst.push_back(static_cast<std::byte>((v >> (8U * i)) & 0xFFU));
  }
}

void WriteU64Le(std::vector<std::byte>& dst, std::uint64_t v) {
  for (std::size_t i = 0; i < 8; ++i) {
    dst.push_back(static_cast<std::byte>((v >> (8U * i)) & 0xFFU));
  }
}

std::array<std::int16_t, 512> BuildInverseByteLevelMap() {
  // Inverse of GPT-2/ByteLevel bytes_to_unicode() (code points 0..322).
  std::array<std::int16_t, 512> map{};
  map.fill(-1);
  std::array<bool, 256> kept{};
  const auto mark_range = [&](std::uint32_t lo, std::uint32_t hi) {
    for (std::uint32_t b = lo; b <= hi; ++b) {
      kept[b] = true;
      map[b] = static_cast<std::int16_t>(b);
    }
  };
  mark_range('!', '~');
  mark_range(0xA1U, 0xACU);
  mark_range(0xAEU, 0xFFU);
  std::uint32_t next_cp = 256U;
  for (std::uint32_t b = 0; b < 256U; ++b) {
    if (!kept[b]) {
      map[next_cp++] = static_cast<std::int16_t>(b);
    }
  }
  return map;
}

void DecomposeNfkd(char32_t cp, std::vector<char32_t>& out) {
  constexpr char32_t kSBase = 0xAC00U;
  constexpr char32_t kLBase = 0x1100U;
  constexpr char32_t kVBase = 0x1161U;
  constexpr char32_t kTBase = 0x11A7U;
  constexpr char32_t kLCount = 19U;
  constexpr char32_t kVCount = 21U;
  constexpr char32_t kTCount = 28U;
  constexpr char32_t kNCount = kVCount * kTCount;
  constexpr char32_t kSCount = kLCount * kNCount;
  if (cp >= kSBase && cp < kSBase + kSCount) {
    const char32_t s = cp - kSBase;
    out.push_back(kLBase + (s / kNCount));
    out.push_back(kVBase + ((s % kNCount) / kTCount));
    if (s % kTCount != 0) {
      out.push_back(kTBase + (s % kTCount));
    }
    return;
  }
  const auto it = std::ranges::lower_bound(kNfkdEntries, static_cast<std::uint32_t>(cp), {},
                                           &NfkdEntry::code_point);
  if (it == kNfkdEntries.end() || it->code_point != static_cast<std::uint32_t>(cp)) {
    out.push_back(cp);
    return;
  }
  for (std::size_t i = 0; i < it->length; ++i) {
    out.push_back(static_cast<char32_t>(kNfkdParts[it->offset + i]));
  }
}

std::string NormalizeEngramToken(std::string_view text) {
  namespace uni = llmp::tokenizer::unicode;
  std::vector<char32_t> cps;
  if (!uni::DecodeUtf8(text, cps)) {
    return std::string(text);
  }
  // NFKC followed by NFD is equivalent to NFKD (recursive compatibility
  // decomposition + canonical ordering).
  std::vector<char32_t> decomposed;
  decomposed.reserve(cps.size() + (cps.size() / 4U));
  for (const char32_t cp : cps) {
    DecomposeNfkd(cp, decomposed);
  }
  for (std::size_t i = 0; i < decomposed.size();) {
    if (uni::CombiningClass(decomposed[i]) == 0) {
      ++i;
      continue;
    }
    std::size_t j = i;
    while (j < decomposed.size() && uni::CombiningClass(decomposed[j]) != 0) {
      ++j;
    }
    if (j - i > 1) {
      std::stable_sort(
          decomposed.begin() + static_cast<std::ptrdiff_t>(i),
          decomposed.begin() + static_cast<std::ptrdiff_t>(j),
          [](char32_t a, char32_t b) { return uni::CombiningClass(a) < uni::CombiningClass(b); });
    }
    i = j;
  }
  // Rust tokenizers StripAccents() removes all Unicode Mark categories (Mn/Mc/Me).
  std::vector<char32_t> lowered;
  lowered.reserve(decomposed.size());
  for (const char32_t cp : decomposed) {
    if (uni::IsMark(cp)) continue;
    const auto lm = uni::ToLowerFull(cp);
    for (const char32_t lcp : lm.view()) {
      lowered.push_back(lcp);
    }
  }
  // Replace [ \t\r\n]+ with single space ' '.
  std::vector<char32_t> collapsed;
  collapsed.reserve(lowered.size());
  bool in_ws = false;
  for (const char32_t cp : lowered) {
    if (cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n') {
      if (!in_ws) {
        collapsed.push_back(' ');
        in_ws = true;
      }
    } else {
      collapsed.push_back(cp);
      in_ws = false;
    }
  }
  // Preserve exact single space " ", otherwise strip leading/trailing whitespace.
  std::size_t begin = 0;
  std::size_t end = collapsed.size();
  if (!(collapsed.size() == 1 && collapsed[0] == ' ')) {
    while (begin < end && uni::IsWhiteSpace(collapsed[begin])) ++begin;
    while (end > begin && uni::IsWhiteSpace(collapsed[end - 1])) --end;
  }
  std::string out;
  out.reserve(text.size());
  for (std::size_t i = begin; i < end; ++i) {
    uni::AppendUtf8(collapsed[i], out);
  }
  return out;
}

}  // namespace

std::expected<std::vector<std::byte>, Error> BuildEngramTokenMap(
    const BuildEngramTokenMapParams& params) {
  if (params.tokenizer_json.empty() || params.layer_ids.empty() ||
      params.layer_ids.size() > kMaxEngramLayers ||
      params.num_embeddings.size() != params.layer_ids.size() || params.order < 2 ||
      params.order > kMaxEngramOrder || params.heads == 0 || params.heads > kMaxEngramHeads ||
      params.vocab_start == 0 || params.expected_compressed_vocab == 0) {
    return Fail(Rule::kConfig, "invalid BuildEngramTokenMap parameters");
  }
  for (std::size_t i = 1; i < params.layer_ids.size(); ++i) {
    if (params.layer_ids[i] <= params.layer_ids[i - 1]) {
      return Fail(Rule::kConfig, "engram layer_ids must be strictly increasing");
    }
  }
  constexpr std::size_t kMaxTokBytes = std::size_t{64} << 20U;
  if (params.tokenizer_json.size() > kMaxTokBytes) {
    return Fail(Rule::kBounds, "tokenizer.json exceeds engram token map builder cap");
  }
  auto doc = base::json::Parse(params.tokenizer_json, {.max_bytes = kMaxTokBytes,
                                                       .max_depth = 32,
                                                       .max_values = 1U << 21U,
                                                       .max_string_bytes = kMaxTokBytes});
  if (!doc || !doc->root().is_object()) {
    return Fail(Rule::kContainer, "tokenizer.json is not a valid JSON object");
  }
  const auto model = doc->root().find("model");
  const auto vocab = model && model->is_object() ? model->find("vocab") : std::nullopt;
  if (!vocab || !vocab->is_object()) {
    return Fail(Rule::kContainer, "tokenizer.json lacks model.vocab object");
  }
  std::uint64_t max_id = 0;
  for (std::size_t i = 0; i < vocab->size(); ++i) {
    const auto id = vocab->member(i).int64();
    if (!id || *id < 0 || static_cast<std::uint64_t>(*id) >= kMaxEngramVocab) {
      return Fail(Rule::kBounds, "tokenizer.json vocab token ID out of bounds");
    }
    max_id = std::max(max_id, static_cast<std::uint64_t>(*id));
  }
  const auto added = doc->root().find("added_tokens");
  if (added && added->is_array()) {
    for (std::size_t i = 0; i < added->size(); ++i) {
      const auto entry = added->at(i);
      const auto id = entry.is_object() ? entry.find("id") : std::nullopt;
      const auto content = entry.is_object() ? entry.find("content") : std::nullopt;
      if (!id || !id->int64() || *id->int64() < 0 ||
          static_cast<std::uint64_t>(*id->int64()) >= kMaxEngramVocab || !content ||
          !content->is_string()) {
        return Fail(Rule::kContainer, "tokenizer.json has invalid added_tokens entry");
      }
      max_id = std::max(max_id, static_cast<std::uint64_t>(*id->int64()));
    }
  }
  const std::uint32_t raw_vocab = static_cast<std::uint32_t>(max_id + 1U);
  if (raw_vocab == 0 || raw_vocab > kMaxEngramVocab || params.pad_token_id >= raw_vocab) {
    return Fail(Rule::kBounds, "engram tokenizer raw_vocab or pad_token_id out of bounds");
  }
  std::vector<std::string_view> id_to_token(raw_vocab);
  std::vector<bool> filled(raw_vocab, false);
  std::vector<bool> is_added(raw_vocab, false);
  for (std::size_t i = 0; i < vocab->size(); ++i) {
    const auto id = static_cast<std::uint32_t>(*vocab->member(i).int64());
    if (filled[id]) {
      return Fail(Rule::kContainer, "tokenizer.json vocab has duplicate token ID", id);
    }
    id_to_token[id] = vocab->key(i);
    filled[id] = true;
  }
  if (added && added->is_array()) {
    for (std::size_t i = 0; i < added->size(); ++i) {
      const auto entry = added->at(i);
      const auto id = static_cast<std::uint32_t>(*entry.find("id")->int64());
      const std::string_view content = entry.find("content")->string();
      if (filled[id] && id_to_token[id] != content) {
        return Fail(Rule::kContainer,
                    "tokenizer.json added_tokens conflicts with existing token ID", id);
      }
      id_to_token[id] = content;
      filled[id] = true;
      is_added[id] = true;
    }
  }
  for (std::uint32_t id = 0; id < raw_vocab; ++id) {
    if (!filled[id]) {
      return Fail(Rule::kContainer, "tokenizer.json has a hole in token ID space", id);
    }
  }

  const auto inv_b2u = BuildInverseByteLevelMap();
  std::map<std::string, std::uint32_t, std::less<>> key_to_id;
  std::vector<std::uint32_t> lookup(raw_vocab);
  std::vector<char32_t> tok_cps;
  std::string raw_bytes;
  for (std::uint32_t id = 0; id < raw_vocab; ++id) {
    std::string decoded;
    if (is_added[id]) {
      decoded.assign(id_to_token[id]);
    } else {
      tok_cps.clear();
      if (!llmp::tokenizer::unicode::DecodeUtf8(id_to_token[id], tok_cps)) {
        return Fail(Rule::kContainer, "tokenizer.json vocab token is not valid UTF-8", id);
      }
      raw_bytes.clear();
      raw_bytes.reserve(tok_cps.size());
      for (const char32_t cp : tok_cps) {
        if (cp >= inv_b2u.size() || inv_b2u[cp] < 0) {
          return Fail(Rule::kContainer, "tokenizer.json contains non-ByteLevel token character",
                      id);
        }
        raw_bytes.push_back(static_cast<char>(static_cast<std::uint8_t>(inv_b2u[cp])));
      }
      decoded = llmp::tokenizer::unicode::ReplaceInvalidUtf8(raw_bytes);
    }
    std::string key;
    if (decoded.contains("\xEF\xBF\xBD")) {
      key.assign(id_to_token[id]);
    } else {
      std::string norm = NormalizeEngramToken(decoded);
      key = norm.empty() ? std::move(decoded) : std::move(norm);
    }
    const auto [it, inserted] =
        key_to_id.emplace(std::move(key), static_cast<std::uint32_t>(key_to_id.size()));
    lookup[id] = it->second;
  }
  const auto compressed_vocab = static_cast<std::uint32_t>(key_to_id.size());
  if (compressed_vocab != params.expected_compressed_vocab) {
    return Fail(Rule::kContainer, "synthesized engram compressed_vocab disagrees with config.json");
  }
  const std::uint32_t compressed_pad_id = lookup[params.pad_token_id];
  auto primes =
      DeriveEngramPrimes(params.layer_ids, params.order, params.heads, params.vocab_start);
  if (!primes) return std::unexpected(primes.error());

  std::vector<std::byte> out;
  const std::size_t hash_cols = static_cast<std::size_t>(params.order - 1U) * params.heads;
  const std::size_t record_bytes = 8U + (std::size_t{params.order} * 8U) + (hash_cols * 8U);
  out.reserve(kEngramMapHeaderBytes + (params.layer_ids.size() * record_bytes) +
              (std::size_t{raw_vocab} * 4U));
  for (const char c : kEngramMapMagic) out.push_back(static_cast<std::byte>(c));
  WriteU32Le(out, raw_vocab);
  WriteU32Le(out, compressed_vocab);
  WriteU32Le(out, compressed_pad_id);
  WriteU32Le(out, params.order);
  WriteU32Le(out, params.heads);
  WriteU32Le(out, static_cast<std::uint32_t>(params.layer_ids.size()));
  const auto tok_sha_bytes = std::as_bytes(std::span(params.tokenizer_sha256));
  const auto cfg_sha_bytes = std::as_bytes(std::span(params.config_sha256));
  out.insert(out.end(), tok_sha_bytes.begin(), tok_sha_bytes.end());
  out.insert(out.end(), cfg_sha_bytes.begin(), cfg_sha_bytes.end());

  for (std::size_t li = 0; li < params.layer_ids.size(); ++li) {
    const std::uint32_t layer_id = params.layer_ids[li];
    std::uint64_t total_rows = 0;
    std::vector<std::uint32_t> offsets;
    offsets.reserve(hash_cols);
    for (const std::uint32_t p : (*primes)[li]) {
      if (total_rows > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        return Fail(Rule::kBounds, "engram bucket offset exceeds signed row ID", li);
      }
      offsets.push_back(static_cast<std::uint32_t>(total_rows));
      total_rows += p;
    }
    if (total_rows != params.num_embeddings[li]) {
      return Fail(Rule::kConfig, "derived engram prime sum disagrees with engram_num_embeddings",
                  li);
    }
    auto mults = ComputeEngramMultipliers(layer_id, params.order, compressed_vocab);
    if (!mults) return std::unexpected(mults.error());
    WriteU32Le(out, layer_id);
    WriteU32Le(out, static_cast<std::uint32_t>(total_rows));
    for (const std::uint64_t m : *mults) WriteU64Le(out, m);
    for (const std::uint32_t p : (*primes)[li]) WriteU32Le(out, p);
    for (const std::uint32_t off : offsets) WriteU32Le(out, off);
  }
  for (const std::uint32_t cid : lookup) WriteU32Le(out, cid);

  // Self-verify against ParseEngramTokenMap before returning.
  const EngramMapExpectations exp{
      .tokenizer_sha256 = params.tokenizer_sha256,
      .config_sha256 = params.config_sha256,
      .vocab_start_for_derivation = params.vocab_start,
  };
  if (auto checked = ParseEngramTokenMap(out, exp); !checked) {
    return std::unexpected(checked.error());
  }
  return out;
}

}  // namespace llmp::import
