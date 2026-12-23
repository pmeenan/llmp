// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/engram_token_map.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "base/sha256.h"
#include "components/component.h"
#include "components/defs.h"
#include "spec/spec.h"

namespace {

using llmp::import::BuildEngramTokenMap;
using llmp::import::BuildEngramTokenMapParams;
using llmp::import::ComputeEngramHashes;
using llmp::import::ComputeEngramMultipliers;
using llmp::import::DeriveEngramPrimes;
using llmp::import::EngramHistory;
using llmp::import::EngramMapExpectations;
using llmp::import::EngramTokenMap;
using llmp::import::IsEngramPrime;
using llmp::import::kDsv41EngramConfigSha256;
using llmp::import::kDsv41EngramTokenizerSha256;
using llmp::import::kDsv41EngramTokenMapSha256;
using llmp::import::kDsv41EngramVocabStart;
using llmp::import::kEngramDeadToken;
using llmp::import::kEngramMapMagic;
using llmp::import::ParseEngramTokenMap;
using llmp::import::ReadEngramTokenMap;
using llmp::import::ValidateEngramMapDerivation;

void AppendU32Le(std::vector<std::byte>& out, std::uint32_t v) {
  for (unsigned i = 0; i < 4; ++i) {
    out.push_back(static_cast<std::byte>((v >> (8U * i)) & 0xFFU));
  }
}

void AppendU64Le(std::vector<std::byte>& out, std::uint64_t v) {
  for (unsigned i = 0; i < 8; ++i) {
    out.push_back(static_cast<std::byte>((v >> (8U * i)) & 0xFFU));
  }
}

llmp::base::Sha256Digest HexToDigest(std::string_view hex) {
  auto nib = [](char c) -> unsigned {
    return static_cast<unsigned>(c <= '9' ? c - '0' : c - 'a' + 10);
  };
  llmp::base::Sha256Digest d{};
  for (std::size_t i = 0; i < d.size(); ++i) {
    d[i] = static_cast<std::uint8_t>((nib(hex[2 * i]) << 4U) | nib(hex[(2 * i) + 1]));
  }
  return d;
}

std::vector<std::byte> BuildSyntheticMap(std::uint32_t raw_vocab = 8,
                                         std::uint32_t compressed_vocab = 6,
                                         std::uint32_t pad_id = 2, std::uint32_t order = 4,
                                         std::uint32_t heads = 2,
                                         std::span<const std::uint32_t> layer_ids = {},
                                         std::uint32_t vocab_start = 100) {
  const std::array<std::uint32_t, 2> default_layers = {1, 14};
  if (layer_ids.empty()) layer_ids = default_layers;
  auto primes = DeriveEngramPrimes(layer_ids, order, heads, vocab_start);
  EXPECT_TRUE(primes.has_value());

  std::vector<std::byte> buf;
  for (char c : kEngramMapMagic) buf.push_back(static_cast<std::byte>(c));
  AppendU32Le(buf, raw_vocab);
  AppendU32Le(buf, compressed_vocab);
  AppendU32Le(buf, pad_id);
  AppendU32Le(buf, order);
  AppendU32Le(buf, heads);
  AppendU32Le(buf, static_cast<std::uint32_t>(layer_ids.size()));
  // Zero tokenizer/config hashes for synthetic fixture.
  buf.resize(96, std::byte{0});

  for (std::size_t li = 0; li < layer_ids.size(); ++li) {
    auto mults = ComputeEngramMultipliers(layer_ids[li], order, compressed_vocab);
    EXPECT_TRUE(mults.has_value());
    const auto& lp = (*primes)[li];
    std::uint32_t rows = 0;
    for (std::uint32_t p : lp) rows += p;
    AppendU32Le(buf, layer_ids[li]);
    AppendU32Le(buf, rows);
    for (std::uint64_t m : *mults) AppendU64Le(buf, m);
    for (std::uint32_t p : lp) AppendU32Le(buf, p);
    std::uint32_t off = 0;
    for (std::uint32_t p : lp) {
      AppendU32Le(buf, off);
      off += p;
    }
  }
  for (std::uint32_t tok = 0; tok < raw_vocab; ++tok) {
    AppendU32Le(buf, tok % compressed_vocab);
  }
  return buf;
}

TEST(EngramTokenMapTest, PrimalityAndNormativeDsv41Multipliers) {
  EXPECT_FALSE(IsEngramPrime(0));
  EXPECT_FALSE(IsEngramPrime(1));
  EXPECT_TRUE(IsEngramPrime(2));
  EXPECT_TRUE(IsEngramPrime(16000057));
  EXPECT_FALSE(IsEngramPrime(16000059));
  EXPECT_TRUE(IsEngramPrime(16000889));

  auto l1 = ComputeEngramMultipliers(1, 4, 99092);
  ASSERT_TRUE(l1.has_value());
  EXPECT_EQ(*l1, (std::vector<std::uint64_t>{76632096046245ULL, 4839876093313ULL, 35959672319349ULL,
                                             73987337458391ULL}));
  auto l14 = ComputeEngramMultipliers(14, 4, 99092);
  ASSERT_TRUE(l14.has_value());
  EXPECT_EQ(*l14, (std::vector<std::uint64_t>{67716810739261ULL, 51510806800915ULL,
                                              30921347202721ULL, 82619226485591ULL}));

  const std::array<std::uint32_t, 2> layers = {1, 14};
  auto primes = DeriveEngramPrimes(layers, 4, 8, kDsv41EngramVocabStart);
  ASSERT_TRUE(primes.has_value());
  EXPECT_EQ((*primes)[0].front(), 16000057U);
  EXPECT_EQ((*primes)[0].back(), 16000463U);
  EXPECT_EQ((*primes)[1].front(), 16000477U);
  EXPECT_EQ((*primes)[1].back(), 16000889U);
}

TEST(EngramTokenMapTest, ParsesSyntheticAndRefusesTampering) {
  auto bytes = BuildSyntheticMap();
  auto parsed = ParseEngramTokenMap(bytes, {.packed_sha256 = std::nullopt,
                                            .tokenizer_sha256 = std::nullopt,
                                            .config_sha256 = std::nullopt,
                                            .vocab_start_for_derivation = 100});
  ASSERT_TRUE(parsed.has_value()) << parsed.error().ToString();
  EXPECT_EQ(parsed->raw_vocab, 8U);
  EXPECT_EQ(parsed->compressed_vocab, 6U);
  EXPECT_EQ(parsed->layers.size(), 2U);
  EXPECT_EQ(parsed->hash_cols(), 6U);

  // Bad magic.
  {
    auto bad = bytes;
    bad[0] = std::byte{'X'};
    EXPECT_FALSE(ParseEngramTokenMap(bad).has_value());
  }
  // Truncated and trailing byte.
  {
    auto trunc = bytes;
    trunc.pop_back();
    EXPECT_FALSE(ParseEngramTokenMap(trunc).has_value());
    auto extra = bytes;
    extra.push_back(std::byte{0});
    EXPECT_FALSE(ParseEngramTokenMap(extra).has_value());
  }
  // SHA-256 expectation mismatch.
  {
    llmp::base::Sha256Digest wrong{};
    wrong[0] = 0x42;
    EXPECT_FALSE(ParseEngramTokenMap(bytes, {.packed_sha256 = wrong,
                                             .tokenizer_sha256 = std::nullopt,
                                             .config_sha256 = std::nullopt,
                                             .vocab_start_for_derivation = std::nullopt})
                     .has_value());
  }
  // Even multiplier rejected.
  {
    auto bad = bytes;
    bad[96 + 8] = static_cast<std::byte>(std::to_integer<std::uint8_t>(bad[96 + 8]) & ~1U);
    EXPECT_FALSE(ParseEngramTokenMap(bad).has_value());
  }
  // Non-prime bucket rejected.
  {
    auto bad = bytes;
    const std::size_t first_prime = 96 + 8 + (4 * 8);
    bad[first_prime] = static_cast<std::byte>(100);
    bad[first_prime + 1] = std::byte{0};
    bad[first_prime + 2] = std::byte{0};
    bad[first_prime + 3] = std::byte{0};
    EXPECT_FALSE(ParseEngramTokenMap(bad).has_value());
  }
  // Lookup entry >= compressed_vocab rejected.
  {
    auto bad = bytes;
    bad[bad.size() - 4] = static_cast<std::byte>(6);
    EXPECT_FALSE(ParseEngramTokenMap(bad).has_value());
  }
  // Non-increasing layer IDs rejected.
  {
    const std::array<std::uint32_t, 2> bad_layers = {14, 1};
    auto bad = BuildSyntheticMap(8, 6, 2, 4, 2, bad_layers, 100);
    EXPECT_FALSE(ParseEngramTokenMap(bad).has_value());
  }
  // Valid odd prime that disagrees with normative derivation rejected when requested.
  {
    auto bad = bytes;
    // Flip bit 1 of first multiplier (still odd, still bounded, but wrong RNG value).
    bad[96 + 8] = static_cast<std::byte>(std::to_integer<std::uint8_t>(bad[96 + 8]) ^ 2U);
    EXPECT_TRUE(ParseEngramTokenMap(bad).has_value());
    EXPECT_FALSE(ParseEngramTokenMap(bad, {.packed_sha256 = std::nullopt,
                                           .tokenizer_sha256 = std::nullopt,
                                           .config_sha256 = std::nullopt,
                                           .vocab_start_for_derivation = 100})
                     .has_value());
  }
}

TEST(EngramTokenMapTest, HashParityBetweenSequenceAndStreamingRingAndDeadBarrier) {
  auto bytes = BuildSyntheticMap(10, 10, 2, 4, 2, {}, 100);
  auto parsed = ParseEngramTokenMap(bytes);
  ASSERT_TRUE(parsed.has_value()) << parsed.error().ToString();

  // Token sequence with an image DEAD barrier at index 2.
  const std::vector<std::int32_t> seq = {5, 3, 7, 4, 6, 1};
  const std::array<bool, 6> mask = {true, true, false, true, true, true};
  EngramHistory ring(parsed->order);

  for (std::size_t pos = 0; pos < seq.size(); ++pos) {
    ring.Push(mask[pos]
                  ? static_cast<std::int32_t>(parsed->lookup[static_cast<std::size_t>(seq[pos])])
                  : kEngramDeadToken);
    std::vector<std::int32_t> from_seq(parsed->hash_cols());
    std::vector<std::int32_t> from_ring(parsed->hash_cols());
    ASSERT_TRUE(ComputeEngramHashes(*parsed, seq, pos, mask, 0, from_seq).has_value());
    ASSERT_TRUE(ComputeEngramHashes(*parsed, ring, 0, from_ring).has_value());
    EXPECT_EQ(from_seq, from_ring) << "mismatch at pos=" << pos;

    // Independently check DeepSeek inference/engram.py rolling XOR formula.
    std::array<std::uint64_t, 4> ctx{};
    bool blocked = false;
    for (std::size_t s = 0; s < 4; ++s) {
      if (blocked || s > pos || !mask[pos - s]) {
        blocked = true;
        ctx[s] = parsed->compressed_pad_id;
      } else {
        ctx[s] = parsed->lookup[static_cast<std::size_t>(seq[pos - s])];
      }
    }
    const auto& layer = parsed->layers[0];
    std::uint64_t rolling = ctx[0] * layer.multipliers[0];
    for (std::size_t i = 1; i < 4; ++i) {
      rolling ^= ctx[i] * layer.multipliers[i];
      for (std::size_t h = 0; h < 2; ++h) {
        const std::size_t col = ((i - 1) * 2) + h;
        const auto want =
            static_cast<std::int32_t>((rolling % layer.primes[col]) + layer.offsets[col]);
        EXPECT_EQ(from_seq[col], want) << "formula mismatch at pos=" << pos << " col=" << col;
      }
    }
  }

  // Position 3 right after DEAD at 2 must ignore tokens 0 and 1.
  const std::vector<std::int32_t> alt_seq = {9, 8, 7, 4, 6, 1};
  std::vector<std::int32_t> a(parsed->hash_cols()), b(parsed->hash_cols());
  ASSERT_TRUE(ComputeEngramHashes(*parsed, seq, 3, mask, 0, a).has_value());
  ASSERT_TRUE(ComputeEngramHashes(*parsed, alt_seq, 3, mask, 0, b).has_value());
  EXPECT_EQ(a, b);
}

TEST(EngramTokenMapTest, SideNgramDeadCutsMediaMatchesEngramBarrier) {
  const auto* def = llmp::components::Find("side.ngram", 1);
  ASSERT_NE(def, nullptr);
  const auto make_inst = [&](bool dead_cuts) {
    llmp::spec::ComponentRef ref{
        .kind = "side.ngram",
        .version = 1,
        .params =
            {
                {.name = "ngram", .value = std::int64_t{4}},
                {.name = "heads_per_ngram", .value = std::int64_t{2}},
                {.name = "row", .value = std::int64_t{4}},
                {.name = "eos", .value = std::int64_t{2}},
                {.name = "media_token", .value = std::int64_t{99}},
                {.name = "multipliers", .value = std::vector<std::int64_t>{3, 5, 7, 11}},
                {.name = "offsets", .value = std::vector<std::int64_t>{0, 10, 20, 30, 40, 50}},
                {.name = "vocab", .value = std::vector<std::int64_t>{10, 10, 10, 10, 10, 10}},
                {.name = "dead_cuts_media", .value = dead_cuts},
            },
    };
    auto params = llmp::components::Params::Of(def->params, ref);
    EXPECT_TRUE(params.has_value());
    llmp::components::Instance inst{};
    inst.def = def;
    if (params) inst.params = std::move(*params);
    return inst;
  };

  const auto engram_inst = make_inst(true);
  const std::vector<std::int32_t> h1 = {5, -2, 4};
  const std::vector<std::int32_t> h2 = {9, -1, 4};
  std::vector<std::int32_t> out1(6), out2(6);
  ASSERT_TRUE(def->side_rows(engram_inst, h1, 2, out1).has_value());
  ASSERT_TRUE(def->side_rows(engram_inst, h2, 2, out2).has_value());
  EXPECT_EQ(out1, out2);

  // When dead_cuts_media is false, Qwen3.8 media_token behavior stays intact.
  const auto qwen_inst = make_inst(false);
  std::vector<std::int32_t> q1(6), q2(6);
  ASSERT_TRUE(def->side_rows(qwen_inst, h1, 2, q1).has_value());
  ASSERT_TRUE(def->side_rows(qwen_inst, h2, 2, q2).has_value());
  EXPECT_NE(q1, q2);
}

TEST(EngramTokenMapTest, ValidatesArchivedDsv41PackedMapIfPresent) {
  const std::filesystem::path archived =
      "/mnt/llm/checkpoints/hf/TensorFold/"
      "DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw@8ad7784ba0d7b93e30e97a33f67be12369b1e308/"
      "engram-token-map.bin";
  std::error_code ec;
  if (!std::filesystem::is_regular_file(archived, ec) || ec) {
    GTEST_SKIP() << "archived engram-token-map.bin not mounted on this host";
  }
  const EngramMapExpectations exp{
      .packed_sha256 = HexToDigest(kDsv41EngramTokenMapSha256),
      .tokenizer_sha256 = HexToDigest(kDsv41EngramTokenizerSha256),
      .config_sha256 = HexToDigest(kDsv41EngramConfigSha256),
      .vocab_start_for_derivation = kDsv41EngramVocabStart,
  };
  auto map = ReadEngramTokenMap(archived, exp);
  ASSERT_TRUE(map.has_value()) << map.error().ToString();
  EXPECT_EQ(map->raw_vocab, 129280U);
  EXPECT_EQ(map->compressed_vocab, 99092U);
  EXPECT_EQ(map->compressed_pad_id, 2U);
  EXPECT_EQ(map->order, 4U);
  EXPECT_EQ(map->heads, 8U);
  ASSERT_EQ(map->layers.size(), 2U);
  EXPECT_EQ(map->layers[0].layer_id, 1U);
  EXPECT_EQ(map->layers[0].rows, 384006168U);
  EXPECT_EQ(map->layers[1].layer_id, 14U);
  EXPECT_EQ(map->layers[1].rows, 384016682U);
  ASSERT_TRUE(ValidateEngramMapDerivation(*map, kDsv41EngramVocabStart).has_value());
}

TEST(EngramTokenMapTest, SynthesizesBitIdenticalDsv41PackedMapIfPresent) {
  const std::filesystem::path dir =
      "/mnt/llm/checkpoints/hf/TensorFold/"
      "DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw@8ad7784ba0d7b93e30e97a33f67be12369b1e308";
  const auto tok_path = dir / "tokenizer.json";
  const auto map_path = dir / "engram-token-map.bin";
  std::error_code ec;
  if (!std::filesystem::is_regular_file(tok_path, ec) || ec ||
      !std::filesystem::is_regular_file(map_path, ec) || ec) {
    GTEST_SKIP() << "archived DeepSeek-V4.1 tokenizer/map not mounted on this host";
  }
  const auto read_all = [](const std::filesystem::path& p) {
    std::vector<char> buf;
    std::FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return buf;
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    buf.resize(static_cast<std::size_t>(sz));
    const std::size_t got = std::fread(buf.data(), 1, buf.size(), f);
    std::fclose(f);
    if (got != buf.size()) buf.clear();
    return buf;
  };
  const auto tok_bytes = read_all(tok_path);
  const auto real_map = read_all(map_path);
  ASSERT_FALSE(tok_bytes.empty());
  ASSERT_EQ(real_map.size(), 517680U);
  auto built = BuildEngramTokenMap(BuildEngramTokenMapParams{
      .tokenizer_json = std::string_view(tok_bytes.data(), tok_bytes.size()),
      .tokenizer_sha256 = HexToDigest(kDsv41EngramTokenizerSha256),
      .config_sha256 = HexToDigest(kDsv41EngramConfigSha256),
      .layer_ids = {1U, 14U},
      .num_embeddings = {384006168U, 384016682U},
      .order = 4U,
      .heads = 8U,
      .vocab_start = kDsv41EngramVocabStart,
      .pad_token_id = 2U,
      .expected_compressed_vocab = 99092U,
  });
  ASSERT_TRUE(built.has_value()) << built.error().ToString();
  ASSERT_EQ(built->size(), real_map.size());
  EXPECT_EQ(std::memcmp(built->data(), real_map.data(), real_map.size()), 0);
  const auto sha = llmp::base::Sha256().Update(*built).Finish();
  EXPECT_EQ(llmp::base::ToHex(sha), kDsv41EngramTokenMapSha256);
}

TEST(EngramTokenMapTest, RejectsConflictingDuplicateTokenIds) {
  const std::string tok_json =
      R"({"model":{"vocab":{"a":0,"b":1}},"added_tokens":[{"id":1,"content":"different"}]})";
  const auto err = BuildEngramTokenMap(BuildEngramTokenMapParams{
      .tokenizer_json = tok_json,
      .tokenizer_sha256 = HexToDigest(kDsv41EngramTokenizerSha256),
      .config_sha256 = HexToDigest(kDsv41EngramConfigSha256),
      .layer_ids = {1U},
      .num_embeddings = {128U},
      .order = 2U,
      .heads = 1U,
      .vocab_start = 10U,
      .pad_token_id = 0U,
      .expected_compressed_vocab = 2U,
  });
  EXPECT_FALSE(err.has_value());
  EXPECT_EQ(err.error().rule, llmp::import::Rule::kContainer);
}

}  // namespace
