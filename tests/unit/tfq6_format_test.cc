// SPDX-FileCopyrightText: 2026 TensorFold contributors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "artifact/format_json.h"
#include "artifact/json.h"
#include "base/xxhash64.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "format/tfq6.h"
#include "import/reader.h"
#include "import/readers/tfq6.h"
#include "kernels/reference/tfq6_ref.h"

namespace llmp {
namespace {

namespace ref = kernels::reference::tfq6;

std::uint16_t F32ToF16Bits(float f) {
  const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
  const std::uint32_t sign = (u >> 16U) & 0x8000U;
  const int exp = static_cast<int>((u >> 23U) & 0xFFU) - 127 + 15;
  const std::uint32_t mant = u & 0x7FFFFFU;
  if (exp <= 0) return static_cast<std::uint16_t>(sign);
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00U);
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10U) |
                                    ((mant + 0x1000U) >> 13U));
}

void WriteLe16(std::byte* dst, std::uint16_t v) { std::memcpy(dst, &v, sizeof(v)); }
void WriteLe32(std::byte* dst, std::uint32_t v) { std::memcpy(dst, &v, sizeof(v)); }
void WriteLe64(std::byte* dst, std::uint64_t v) { std::memcpy(dst, &v, sizeof(v)); }
void WriteLeF32(std::byte* dst, float v) { std::memcpy(dst, &v, sizeof(v)); }

std::vector<std::byte> BuildSyntheticTfp6Shard(std::uint32_t rate_x2, std::uint32_t r = 128,
                                               std::uint32_t c = 128, std::uint32_t su_off = 0,
                                               std::uint32_t sv_off = 128,
                                               std::uint64_t seed = 0x7F666001ULL) {
  const auto wc_opt = format::Tfq6TensorU32Words(r, c, rate_x2);
  EXPECT_TRUE(wc_opt.has_value());
  const std::uint64_t wc = *wc_opt;
  const std::uint64_t off_scales = format::kTfq6Align16k;
  const std::uint64_t off_su_sv = 2ULL * format::kTfq6Align16k;
  const std::uint64_t off_weights = 3ULL * format::kTfq6Align16k;
  const std::uint64_t total_bytes = format::Tfq6AlignUp16k(off_weights + (wc * 4ULL));

  std::vector<std::byte> buf(static_cast<std::size_t>(total_bytes), std::byte{0});
  std::mt19937 rng(static_cast<std::uint32_t>(seed));
  for (std::uint64_t i = 0; i < wc; ++i) {
    WriteLe32(buf.data() + off_weights + (i * 4ULL), static_cast<std::uint32_t>(rng()));
  }
  const std::uint64_t n_sc = *format::Tfq6MatScales(r, c);
  for (std::uint64_t i = 0; i < n_sc; ++i) {
    WriteLe16(buf.data() + off_scales + (i * 2ULL), F32ToF16Bits(0.125F));
  }
  std::uniform_real_distribution<float> dist(0.8F, 1.2F);
  for (std::uint32_t i = 0; i < c; ++i) {
    WriteLe16(buf.data() + off_su_sv + ((su_off + i) * 2ULL), F32ToF16Bits(dist(rng)));
  }
  for (std::uint32_t i = 0; i < r; ++i) {
    WriteLe16(buf.data() + off_su_sv + ((sv_off + i) * 2ULL), F32ToF16Bits(dist(rng)));
  }

  const std::uint64_t w_hash = base::Xxh64Sum(
      std::span<const std::byte>(buf.data() + off_weights, static_cast<std::size_t>(wc * 4ULL)),
      0ULL);

  // Header (64 B).
  WriteLe32(buf.data() + 0, format::kTfq6Magic);
  WriteLe32(buf.data() + 4, format::kTfq6Version);
  WriteLe32(buf.data() + 8, 1U);
  WriteLe32(buf.data() + 12, format::kTfq6FlagA8Hadamard);
  WriteLe64(buf.data() + 16, 64ULL);
  WriteLe64(buf.data() + 24, off_scales);
  WriteLe64(buf.data() + 32, off_su_sv);
  WriteLe64(buf.data() + 40, off_weights);
  WriteLe64(buf.data() + 48, n_sc);
  WriteLe64(buf.data() + 56, wc);

  // Descriptor (128 B at offset 64).
  std::byte* m = buf.data() + 64;
  constexpr std::string_view kName = "proj.0";
  std::memcpy(m, kName.data(), kName.size());
  WriteLe32(m + 56, r);
  WriteLe32(m + 60, c);
  WriteLe32(m + 64, 0U);
  WriteLe32(m + 68, 0U);
  WriteLe32(m + 72, rate_x2);
  WriteLe32(m + 76, format::kTfq6FlagHasSu | format::kTfq6FlagHasSv | format::kTfq6FlagA8Hadamard);
  WriteLe32(m + 80, 0U);
  WriteLe32(m + 84, su_off);
  WriteLe32(m + 88, sv_off);
  WriteLeF32(m + 92, 24.5F);
  WriteLe64(m + 96, 0ULL);
  WriteLe64(m + 104, wc);
  WriteLe64(m + 112, w_hash);
  WriteLe64(m + 120, 0ULL);
  return buf;
}

TEST(Tfq6FormatTest, Xxh64MatchesKnownVectorsAndStreaming) {
  EXPECT_EQ(base::Xxh64Sum({}, 0ULL), 0xEF46DB3751D8E999ULL);
  constexpr std::string_view kShort = "hello";
  EXPECT_EQ(base::Xxh64Sum(std::as_bytes(std::span(kShort)), 0ULL), 0x26C7827D889F6DA3ULL);
  std::vector<std::byte> seq(101);
  for (std::size_t i = 0; i < seq.size(); ++i) seq[i] = static_cast<std::byte>(i * 37U);
  const std::uint64_t one_shot = base::Xxh64Sum(seq, 0x123456789ABCDEF0ULL);
  base::Xxh64 st(0x123456789ABCDEF0ULL);
  st.Update(std::span(seq).subspan(0, 7));
  st.Update(std::span(seq).subspan(7, 33));
  st.Update(std::span(seq).subspan(40, 1));
  st.Update(std::span(seq).subspan(41));
  EXPECT_EQ(st.Finish(), one_shot);
}

TEST(Tfq6FormatTest, AllTenNormativeTileVectorsMatchTensorFold) {
  // Exact normative vectors from TensorFold c1b50a18c `zig/src/core/tfq6_format.zig`.
  struct Vec {
    std::uint32_t r2;
    std::int32_t max_abs;
    std::uint64_t i8_xxh;
    std::uint64_t f32_xxh;
    std::int64_t sum;
    std::int64_t l2;
    std::uint32_t s0;
    std::uint32_t s63;
    std::vector<std::uint32_t> words;
  };
  const std::vector<Vec> vecs = {
      {3,
       24,
       0xd0e43863801faa1aULL,
       0x2c1a95457ccb9352ULL,
       193,
       18097,
       169654,
       134123,
       {0xdbfa27b5, 0xddfee48f, 0x3cfa8610, 0x9ccbaca2, 0xf6a1b10a, 0xf1115a90, 0xf774d7f6,
        0xae7aff1b, 0xe43303c2, 0xb4afdf01, 0x68a0e9ae, 0x0a1e0beb}},
      {4,
       27,
       0x632d0560c2e052fdULL,
       0x9f5150fa8bc7c47dULL,
       -184,
       22046,
       154276,
       91681,
       {0xa445b598, 0x7fd76471, 0x83c7d229, 0x319e27c3, 0xbd5820d4, 0xbaf7c0b3, 0x9ed2c2d1,
        0x08b49a2c, 0xd1c15ff4, 0xa236244e, 0x775d9bba, 0x09b03c39, 0x10253fe3, 0xfb4a6017,
        0x859bdcb7, 0xfe416621}},
      {5,
       31,
       0xf0ef198420730eceULL,
       0x5df70337a0ed911cULL,
       456,
       27344,
       169601,
       76335,
       {0x074e9496, 0x30123e25, 0x4d76b1e6, 0x798b3772, 0x3877a9b0, 0x9cd90ab0, 0xefeb31ab,
        0x161feeb3, 0x3f5fa116, 0x422bd41d, 0x549362eb, 0x44592a2f, 0xd45b5780, 0x7f5cbbf4,
        0x3cba8668, 0x24c58815, 0x1dcda988, 0x388f7f0f, 0xfa427cff, 0xd8f1ce6e}},
      {6,
       28,
       0x619b50de978e9d4fULL,
       0xd490ecb920eb62b7ULL,
       198,
       26922,
       154292,
       175723,
       {0xb4471ee9, 0x1e221489, 0x6beba640, 0x2ef8611b, 0xa6d06ccd, 0x9120f0f2,
        0xaabca900, 0x68f99f48, 0xa4d6d4b6, 0xc5a75ba7, 0xd43004b4, 0x6f7a945b,
        0xfabd95f3, 0xae279a1c, 0x6dcfffc7, 0xcc4aae6b, 0xf06fae1d, 0xe2b644ba,
        0x319a0392, 0xae89d05e, 0x2ceb7fb4, 0xe852fa26, 0xc1170d66, 0x47df48a3}},
      {7,
       32,
       0x76e00733b9d5b629ULL,
       0x20514d0bfb8c629aULL,
       -245,
       36037,
       169620,
       206002,
       {0x53f1fa36, 0xd6228bc0, 0xef0d2938, 0x509a2d78, 0x1984caf0, 0xcf897755, 0x2f5328fe,
        0x8f157028, 0x9ed0ce83, 0x41f9d273, 0xb8d0b091, 0x0eeb24b2, 0x18d274c6, 0x07e29357,
        0xd87ed945, 0xc5dfd366, 0x0a8adb6c, 0x4093c896, 0x4c04e191, 0x19190418, 0xe4f60995,
        0x98d00fbb, 0x47f0b52f, 0xe9dc3852, 0x4b24eb53, 0xa4d3e556, 0x5b07b8e8, 0xb4406f89}},
      {8,
       57,
       0xf293aee177a99b73ULL,
       0xa3db5ebca10dc6edULL,
       290,
       129888,
       154231,
       34265,
       {0x7782a325, 0xc022a3ef, 0xa0449390, 0x8bc35607, 0x7cfafa40, 0xf9bebf45, 0x4c87b8c1,
        0x00d76532, 0x0c8ef153, 0xc392382d, 0xca01eafa, 0xa77cdfbc, 0x690901e0, 0x79d2f118,
        0xe0d0b3b0, 0xcbb885d9, 0x6cb7370a, 0x7df14c37, 0x011050b1, 0x1c8b09c6, 0xd3b0f0df,
        0x9555dfb7, 0xc09a9a7d, 0x0ce0b910, 0xdea2e8b7, 0x843cef14, 0x002e7e49, 0x62fafd4a,
        0x1cb647d8, 0xa10d9037, 0xb3216695, 0xf98de9ea}},
      {9,
       91,
       0xe572febc9769556fULL,
       0x7c48c7f0433c7584ULL,
       418,
       336630,
       169619,
       200808,
       {0x4f666a14, 0x1cbf1059, 0x9485c71a, 0x9c2bba72, 0x0699b9d0, 0x4df06e07,
        0x840ffa56, 0xa382bfec, 0xf27fca7c, 0x106a447f, 0x718cea84, 0x499f1068,
        0x4c983c93, 0xcf8dfc1e, 0x880866b1, 0x4b9d385b, 0x6d8dba76, 0x476bfd6e,
        0x36b5030c, 0x7c4037d3, 0x97838ad1, 0x08b84efb, 0xbdb28795, 0x4c616ade,
        0x6ae701da, 0xf8b21237, 0x256991d1, 0xf97facb5, 0x1523d50a, 0x2b1ac477,
        0xc8c6bf73, 0x2fefe9de, 0x09f89a0d, 0x04240b10, 0xb2072374, 0x15c53c48}},
      {10,
       98,
       0x7dcda53dc34f9998ULL,
       0x92697e32f9f652b1ULL,
       -216,
       297804,
       154355,
       173060,
       {0xf3d362fa, 0x5c391937, 0xf647e489, 0xd19c9c66, 0x29d781ec, 0xdb39f605, 0xb28f4e10,
        0x7875ec04, 0x44d9e596, 0x41269e47, 0xcf0dcf4f, 0x09b2b668, 0xa9da53d2, 0x4e769d09,
        0x0ff403c1, 0xe14aa404, 0x4ca088de, 0xb1f65195, 0x232410ec, 0x6fcdb06b, 0xb28a564a,
        0xcbb8e8f6, 0x118c76a6, 0x9d5cafc4, 0xd3ea7f21, 0x120b1fad, 0xbc994a43, 0x8f935c5c,
        0x03e41626, 0xf70e80d8, 0x09c547d8, 0x42240435, 0xc1e15f74, 0x3b34dd2e, 0xd5fdd4de,
        0x11e598a1, 0x1495cdce, 0x133b3a6b, 0xf72624c1, 0x36fd6b68}},
      {11,
       82,
       0xf9d089906c549e06ULL,
       0x3ee4c34913140a6fULL,
       -18,
       248248,
       169600,
       18735,
       {0x033a9234, 0x79e8d21a, 0xc9549156, 0xaf4107a7, 0x610de283, 0x46519fa7, 0xa67a4233,
        0x5cce1404, 0xdc94e0f6, 0x53e4d2bf, 0xf3e8e726, 0xce74492f, 0xc7358bd0, 0xc70d2402,
        0x7356d02c, 0x63891854, 0xff6c14bf, 0x26abf88b, 0xb3d56a1e, 0x520f4473, 0x76dc7438,
        0x75b00f25, 0x4eb3b2aa, 0x8a3939eb, 0x8bd9526f, 0x2d221013, 0x0152abc7, 0xe78633a1,
        0x837b2b08, 0x1e7be240, 0x94d0b36b, 0x519d83fe, 0x115b60bc, 0xcbfdfa18, 0xcb56197f,
        0x6b5849d7, 0x88656aa9, 0xc6304295, 0xb5faa0e0, 0xec2cbb82, 0x58843d98, 0x5a676447,
        0xb9e9b4f7, 0x49f3897c}},
      {12,
       106,
       0x570ce70ee3303ac1ULL,
       0x178debab5176a94dULL,
       303,
       281189,
       154230,
       96014,
       {0x764cf0ff, 0x1669d4ee, 0x2a759be9, 0x26bf20e2, 0x61280e12, 0xf0520417, 0x3bfdaf1b,
        0x14fe0de2, 0xe250b837, 0x2e21cf9c, 0xdb0400c4, 0x07a7e4b7, 0x6a7d501b, 0x0b08aa0c,
        0x014c276f, 0x3fe5770e, 0x0687004f, 0xd7b11da2, 0x813de913, 0xff0dcea9, 0x7fc1e42a,
        0xa4dabf49, 0x7f1540c9, 0x23dcd0c1, 0x9c3bc16d, 0xe606de1b, 0x927568ef, 0x592008c6,
        0x937cb9eb, 0xfc6ea3fb, 0x7d900dec, 0x4bd64337, 0x8b5856b9, 0x60ba2d74, 0x3803245b,
        0xf3396378, 0xf478b758, 0xb237da3e, 0x522e5980, 0xe7aa4eb9, 0x3f37180d, 0xe0c418d6,
        0x78660ed7, 0x989825fe, 0x092e5a08, 0x32d3aaf5, 0xf51c10fe, 0x40043f91}},
  };

  for (const auto& v : vecs) {
    SCOPED_TRACE(v.r2);
    std::array<std::int8_t, 256> tile_i8{};
    std::array<std::uint32_t, 64> states{};
    ASSERT_TRUE(ref::DecodeTfq6TileI8(v.words, v.r2, tile_i8, &states));
    std::int32_t max_abs = 0;
    std::int64_t sum = 0;
    std::int64_t l2 = 0;
    std::array<float, 256> tile_f32{};
    const float unit = format::Tfq6RateSpecOf(v.r2)->UnitF32();
    for (std::size_t i = 0; i < 256; ++i) {
      const std::int32_t iv = tile_i8[i];
      max_abs = std::max(max_abs, iv < 0 ? -iv : iv);
      sum += iv;
      l2 += static_cast<std::int64_t>(iv) * iv;
      tile_f32[i] = static_cast<float>(iv) * unit;
    }
    EXPECT_EQ(states[0], v.s0);
    EXPECT_EQ(states[63], v.s63);
    EXPECT_EQ(max_abs, v.max_abs);
    EXPECT_EQ(sum, v.sum);
    EXPECT_EQ(l2, v.l2);
    EXPECT_EQ(base::Xxh64Sum(std::as_bytes(std::span(tile_i8)), 0ULL), v.i8_xxh);
    EXPECT_EQ(base::Xxh64Sum(std::as_bytes(std::span(tile_f32)), 0ULL), v.f32_xxh);
  }
}

TEST(Tfq6FormatTest, FormatValidationAndJsonRoundTrip) {
  format::TensorFormat fmt{
      .encoding = format::Encoding::kTfq6,
      .params = {.tfq6_rate_x2 = 1, .tfq6_a8 = true},
      .layout = format::Layout::kTfq6Tiles,
      .stacked = 1,
      .shape = {.ne = {256, 128, 1, 1}, .rank = 2},
  };
  ASSERT_TRUE(format::Validate(fmt).has_value());
  const auto parts = format::PartsOf(fmt);
  ASSERT_TRUE(parts.has_value());
  EXPECT_EQ(parts->size(), 4U);
  EXPECT_EQ(parts->Find(format::PartRole::kCodes)->bytes,
            *format::Tfq6TensorWeightBytes(128, 256, 1));
  EXPECT_EQ(parts->Find(format::PartRole::kBlockScales)->bytes, 4ULL);
  EXPECT_EQ(parts->Find(format::PartRole::kInputSigns)->bytes, 512ULL);
  EXPECT_EQ(parts->Find(format::PartRole::kOutputSigns)->bytes, 256ULL);

  std::string json_text;
  artifact::AppendFormatJson(fmt, json_text);
  EXPECT_EQ(
      json_text,
      R"({"encoding":"tfq6","layout":"tfq6_tiles","ne":[256,128],"params":{"tfq6_a8":true,"tfq6_rate_x2":1},"stacked":1})");
  auto doc = artifact::json::Parse(json_text);
  ASSERT_TRUE(doc.has_value()) << doc.error().reason;
  auto round = artifact::ParseFormat(doc->root());
  ASSERT_TRUE(round.has_value()) << round.error().reason;
  EXPECT_EQ(*round, fmt);

  // Invalid rates and shapes must fail closed.
  auto bad_rate = fmt;
  bad_rate.params.tfq6_rate_x2 = 13;
  EXPECT_FALSE(format::Validate(bad_rate).has_value());
  bad_rate.params.tfq6_rate_x2 = 0;
  EXPECT_FALSE(format::Validate(bad_rate).has_value());
  auto bad_shape = fmt;
  bad_shape.shape.ne[0] = 192;
  EXPECT_FALSE(format::Validate(bad_shape).has_value());
  auto bad_ts = fmt;
  bad_ts.params.tensor_scale = true;
  EXPECT_FALSE(format::Validate(bad_ts).has_value());
  auto bad_fp4 = fmt;
  bad_fp4.params.fp4_inputs = true;
  EXPECT_FALSE(format::Validate(bad_fp4).has_value());
  auto bad_fp8 = fmt;
  bad_fp8.params.fp8_inputs = true;
  EXPECT_FALSE(format::Validate(bad_fp8).has_value());
}

TEST(Tfq6FormatTest, ShardValidationCorruptionRefusalAndA16A8Agreement) {
  auto buf = BuildSyntheticTfp6Shard(/*rate_x2=*/9);
  auto parsed = import::ValidateTfp6Shard(buf, true);
  ASSERT_TRUE(parsed.has_value()) << parsed.error().ToString();
  ASSERT_EQ(parsed->tensors.size(), 1U);
  const auto& ti = parsed->tensors[0];

  // Check A16 vs A8 matvec agreement on the validated shard.
  const std::uint64_t wc = ti.word_count;
  std::vector<std::uint32_t> words(static_cast<std::size_t>(wc));
  std::memcpy(words.data(), buf.data() + ti.codes_file_offset, static_cast<std::size_t>(wc * 4ULL));
  std::vector<std::uint16_t> scales(1);
  std::memcpy(scales.data(), buf.data() + ti.scales_file_offset, 2);
  std::vector<std::uint16_t> su(128);
  std::vector<std::uint16_t> sv(128);
  std::memcpy(su.data(), buf.data() + ti.su_file_offset, 256);
  std::memcpy(sv.data(), buf.data() + ti.sv_file_offset, 256);

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> x(128);
  for (float& v : x) v = dist(rng);
  std::vector<double> y16(128);
  std::vector<double> y8(128);
  ASSERT_TRUE(ref::MatvecRefF64(words, scales, 128, 128, 9, su, sv, x, false, y16));
  ASSERT_TRUE(ref::MatvecRefF64(words, scales, 128, 128, 9, su, sv, x, true, y8));
  double dot = 0.0;
  double n16 = 0.0;
  double n8 = 0.0;
  for (std::size_t i = 0; i < 128; ++i) {
    dot += y16[i] * y8[i];
    n16 += y16[i] * y16[i];
    n8 += y8[i] * y8[i];
  }
  EXPECT_GT(dot / std::sqrt(n16 * n8), 0.9999);

  // Corrupt weight byte -> XXH64 checksum refusal.
  buf[static_cast<std::size_t>(ti.codes_file_offset)] ^= std::byte{1};
  EXPECT_FALSE(import::ValidateTfp6Shard(buf, true).has_value());
  buf[static_cast<std::size_t>(ti.codes_file_offset)] ^= std::byte{1};

  // NaN FP16 scale -> refusal.
  WriteLe16(buf.data() + ti.scales_file_offset, 0x7E00U);
  EXPECT_FALSE(import::ValidateTfp6Shard(buf, true).has_value());
  WriteLe16(buf.data() + ti.scales_file_offset, F32ToF16Bits(0.125F));

  // Unaligned su_off / sv_off (finite and in-bounds, but not 4-half aligned) -> refusal.
  EXPECT_FALSE(import::ValidateTfp6Shard(BuildSyntheticTfp6Shard(9, 128, 128, 2, 128)).has_value());
  EXPECT_FALSE(import::ValidateTfp6Shard(BuildSyntheticTfp6Shard(9, 128, 128, 0, 130)).has_value());

  // Bad magic / version / truncated size.
  auto bad_magic = buf;
  bad_magic[0] = std::byte{'X'};
  EXPECT_FALSE(import::ValidateTfp6Shard(bad_magic, false).has_value());
  auto bad_ver = buf;
  WriteLe32(bad_ver.data() + 4, 5U);
  EXPECT_FALSE(import::ValidateTfp6Shard(bad_ver, false).has_value());
  EXPECT_FALSE(import::ValidateTfp6Shard(std::span(buf).subspan(0, 1024), false).has_value());

  // ParseTfq6Shard produces a valid Checkpoint with kTfq6 parts and parsed receipt.
  auto cp = import::ParseTfq6Shard(buf, "moe_L00.tffp6", true);
  ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
  EXPECT_EQ(cp->container, "tfq6");
  EXPECT_EQ(cp->tensors.size(), 4U);
  EXPECT_EQ(cp->files[0].parsed.bytes, parsed->header.off_weights);
  EXPECT_NE(base::ToHex(cp->files[0].parsed.sha256), std::string(64, '0'));
  EXPECT_EQ(cp->tensors[0].format.encoding, format::Encoding::kTfq6);
  EXPECT_EQ(cp->tensors[0].format.layout, format::Layout::kTfq6Tiles);
  EXPECT_EQ(cp->tensors[0].format.params.tfq6_rate_x2, 9U);
  EXPECT_TRUE(cp->tensors[0].format.params.tfq6_a8);

  // Invalid UTF-8 in tensor name -> refusal.
  auto bad_utf8 = buf;
  bad_utf8[64] = std::byte{0xFF};
  EXPECT_FALSE(import::ValidateTfp6Shard(bad_utf8, false).has_value());

  // Missing su/sv flags -> rejected on import (consistent with kTfq6Parts).
  auto no_su = buf;
  WriteLe32(no_su.data() + 64 + 76, format::kTfq6FlagHasSv | format::kTfq6FlagA8Hadamard);
  EXPECT_FALSE(import::ParseTfq6Shard(no_su, "no_su.tffp6", true).has_value());

  // End-to-end ReadCheckpoint default-on XXH64 verification + negative corrupted payload.
  std::error_code ec;
  const std::filesystem::path tmp_path = std::filesystem::temp_directory_path(ec) /
                                         ("llmp_tfq6_test_" + std::to_string(getpid()) + ".tffp6");
  ASSERT_FALSE(ec);
  {
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    ASSERT_TRUE(ofs.good());
  }
  auto read_ok = import::ReadCheckpoint(tmp_path);
  ASSERT_TRUE(read_ok.has_value()) << read_ok.error().ToString();
  ASSERT_EQ(read_ok->files.size(), 1U);
  EXPECT_EQ(read_ok->files[0].parsed.bytes, parsed->header.off_weights);
  EXPECT_EQ(read_ok->files[0].parsed.sha256, cp->files[0].parsed.sha256);

  // Flip one payload byte on disk: default ReadCheckpoint must fail XXH64.
  auto corrupt = buf;
  corrupt[static_cast<std::size_t>(ti.codes_file_offset)] ^= std::byte{0x04};
  {
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(corrupt.data()),
              static_cast<std::streamsize>(corrupt.size()));
    ASSERT_TRUE(ofs.good());
  }
  auto read_bad = import::ReadCheckpoint(tmp_path);
  EXPECT_FALSE(read_bad.has_value());
  std::filesystem::remove(tmp_path, ec);
}

TEST(Tfq6FormatTest, RealArchivedTffp6HeadersAndChecksums) {
  const std::array<std::filesystem::path, 2> roots = {
      "/mnt/llm/checkpoints/hf/TensorFold/"
      "DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw@8ad7784ba0d7b93e30e97a33f67be12369b1e308",
      "/mnt/llm/checkpoints/hf/TensorFold/"
      "DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.00bpw@0332ca7c144c754d2553e2c1862f8c24b8eef57a",
  };
  bool any_found = false;
  bool ran_full_xxh64 = false;
  for (const auto& root : roots) {
    const auto shard_path = root / "moe_L00.tffp6";
    if (!std::filesystem::exists(shard_path)) continue;
    any_found = true;
    EXPECT_TRUE(import::ClaimsTfq6(root));
    EXPECT_TRUE(import::ClaimsTfq6(shard_path));

    // Full XXH64 verification over every tensor on at least one real shard.
    const bool do_full = !ran_full_xxh64;
    auto parsed = import::ValidateTfp6File(shard_path, /*verify_checksums=*/do_full);
    ASSERT_TRUE(parsed.has_value()) << shard_path.string() << ": " << parsed.error().ToString();
    if (do_full) ran_full_xxh64 = true;
    EXPECT_EQ(parsed->header.magic, format::kTfq6Magic);
    EXPECT_EQ(parsed->header.version, format::kTfq6Version);
    EXPECT_EQ(parsed->header.num_tensors, 1152U);
    EXPECT_EQ(parsed->header.flags, format::kTfq6FlagA8Hadamard);
    EXPECT_EQ(parsed->tensors.size(), 1152U);
    EXPECT_EQ(parsed->parsed.bytes, parsed->header.off_weights);
    EXPECT_NE(base::ToHex(parsed->parsed.sha256), std::string(64, '0'));

    // Spot-check real seed-0 XXH64 checksums covering observed rates (incl. half-bit rate_x2=1).
    auto opened = import::OpenCheckpointFile(shard_path, 0U);
    ASSERT_TRUE(opened.has_value()) << opened.error().ToString();
    std::array<bool, 13> checked_rate{};
    std::size_t verified_count = 0;
    for (const auto& ti : parsed->tensors) {
      if (ti.rate_x2 < checked_rate.size() && !checked_rate[ti.rate_x2]) {
        std::vector<std::byte> wbuf(static_cast<std::size_t>(ti.codes_bytes));
        ASSERT_TRUE(
            import::ReadExactly(opened->fd.get(), ti.codes_file_offset, wbuf, 0U).has_value());
        EXPECT_EQ(base::Xxh64Sum(wbuf, 0ULL), ti.weight_xxh64)
            << "XXH64 mismatch for " << ti.name << " rate_x2=" << ti.rate_x2;
        checked_rate[ti.rate_x2] = true;
        ++verified_count;
      }
    }
    EXPECT_GE(verified_count, 7U);
    EXPECT_TRUE(checked_rate[1]);
  }
  if (!any_found) {
    GTEST_SKIP() << "Archived TFQ6 checkpoints not mounted";
  }
}

}  // namespace
}  // namespace llmp
