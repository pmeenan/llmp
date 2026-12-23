// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-FileCopyrightText: 2026 Morrowmake
// SPDX-License-Identifier: Apache-2.0 AND CC-BY-4.0
//
// The 19 normative test vectors in NormativeFormat1Section68Vectors19Of19 are
// reproduced from Morrowmake/fitq FORMAT.md §6.8 (CC BY 4.0, LICENSES/CC-BY-4.0.txt).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "artifact/artifact.h"
#include "artifact/format_json.h"
#include "artifact/identity.h"
#include "artifact/json.h"
#include "base/json.h"
#include "base/sha256.h"
#include "format/encoding.h"
#include "format/fitq.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "import/archive_input.h"
#include "import/normalize.h"
#include "import/readers/fitq.h"
#include "import/readers/fitq2.h"
#include "import/writer.h"
#include "kernels/reference/decode_fitq.h"
#include "spec/mapping.h"

namespace {

using namespace llmp;
using format::AffineScale;
using format::Encoding;
using format::FitqCode;
using format::Layout;
using format::PartRole;
namespace ref = kernels::reference::fitq;

std::vector<std::uint32_t> XorShift32Seq(std::size_t count) {
  std::uint32_t x = 0x12345678U;
  std::vector<std::uint32_t> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    x ^= x << 13U;
    x ^= x >> 17U;
    x ^= x << 5U;
    out.push_back(x);
  }
  return out;
}

std::string Sha256Hex(std::string_view s) { return base::ToHex(base::Sha256().Update(s).Finish()); }

std::string Sha256Hex(std::span<const std::byte> b) {
  return base::ToHex(base::Sha256().Update(b).Finish());
}

void AppendU32Le(std::vector<std::byte>& out, std::uint32_t v) {
  const auto* p = reinterpret_cast<const std::byte*>(&v);
  out.insert(out.end(), p, p + 4);
}

void AppendU64Le(std::vector<std::byte>& out, std::uint64_t v) {
  const auto* p = reinterpret_cast<const std::byte*>(&v);
  out.insert(out.end(), p, p + 8);
}

// Build a signed FITQ 1.0 in-memory file with a single exact tensor plus optional extras.
std::vector<std::byte> BuildFitq1Image(std::string_view tensor_name,
                                       std::string_view record_json_body,
                                       std::string_view part_name,
                                       std::span<const std::byte> part_bytes,
                                       std::string_view snapshot = "1.0",
                                       std::string_view extra_meta = "") {
  const std::string tsha = std::format("{{\"{}\":\"{}\"}}", tensor_name, Sha256Hex(part_bytes));
  const std::string tensors = std::format("{{\"{}\":{{{}}}}}", tensor_name, record_json_body);
  const std::string wsha =
      Sha256Hex(std::format("{{\"tensor_sha256\":{},\"tensors\":{}}}", tsha, tensors));
  const std::string names =
      "{\"embedding\":\"e\",\"experts\":\"mlp.experts\",\"head\":\"h\",\"layers\":\"l.\"}";
  const std::string meta_prefix =
      std::format("{{\"names\":{},{} \"signature\":\"", names,
                  extra_meta.empty() ? "" : std::string(extra_meta) + ",");
  // Build canonical no-whitespace JSON with placeholder signature.
  std::string hdr = "{\"format\":\"FITQ\",\"meta\":{";
  if (!extra_meta.empty()) {
    hdr += extra_meta;
    hdr += ',';
  }
  hdr += "\"names\":";
  hdr += names;
  hdr += ",\"signature\":\"";
  const std::size_t sig_off = hdr.size();
  hdr += std::string(64, '0');
  hdr += "\",\"snapshot\":\"";
  hdr += snapshot;
  hdr += "\",\"tensor_sha256\":";
  hdr += tsha;
  hdr += ",\"weights_sha256\":\"";
  hdr += wsha;
  hdr += "\"},\"tensors\":";
  hdr += tensors;
  hdr += ",\"version\":1}";
  const std::string sig = Sha256Hex(hdr);
  hdr.replace(sig_off, 64, sig);
  (void)meta_prefix;
  (void)part_name;

  const std::size_t pad = (64 - ((16 + hdr.size()) % 64)) % 64;
  std::vector<std::byte> img;
  img.push_back(std::byte{'F'});
  img.push_back(std::byte{'I'});
  img.push_back(std::byte{'T'});
  img.push_back(std::byte{'Q'});
  AppendU32Le(img, 1);
  AppendU64Le(img, hdr.size() + pad);
  const auto* hp = reinterpret_cast<const std::byte*>(hdr.data());
  img.insert(img.end(), hp, hp + hdr.size());
  for (std::size_t i = 0; i < pad; ++i) img.push_back(std::byte{' '});
  img.insert(img.end(), part_bytes.begin(), part_bytes.end());
  return img;
}

std::string MakeFitq2Manifest(std::string_view shard_file, std::uint64_t shard_bytes,
                              std::uint64_t data_offset, std::string_view config_sha256,
                              std::string_view tensors_json, std::string_view tsha_json,
                              std::string_view logical_tensors_json,
                              std::string_view partial_json = "null") {
  const std::string wsha = Sha256Hex(
      std::format("{{\"tensor_sha256\":{},\"tensors\":{}}}", tsha_json, logical_tensors_json));
  std::string m =
      "{\"format\":\"FITQ\",\"meta\":{\"a8_block_size\":128,\"model\":{\"config_sha256\":\"";
  m += config_sha256;
  m += "\",\"model_type\":\"qwen4_moe\"},\"partial\":";
  m += partial_json;
  m += std::format(
      ",\"shards\":[{{\"bytes\":{},\"data_offset\":{},\"file\":\"{}\",\"group\":\"core\","
      "\"sha256\":\"{}\"}}],\"signature\":\"",
      shard_bytes, data_offset, shard_file, std::string(64, 'a'));
  const std::size_t sig_off = m.size();
  m += std::string(64, '0');
  m += "\",\"snapshot\":\"2.0-dev\",\"tensor_sha256\":";
  m += tsha_json;
  m += ",\"weights_sha256\":\"";
  m += wsha;
  m += "\"},\"tensors\":";
  m += tensors_json;
  m += ",\"tile_order\":\"input_major\",\"version\":2}";
  const std::string sig = Sha256Hex(m);
  m.replace(sig_off, 64, sig);
  return m;
}

void WriteBytes(const std::filesystem::path& p, std::span<const std::byte> data) {
  std::filesystem::create_directories(p.parent_path());
  std::ofstream out(p, std::ios::binary);
  ASSERT_TRUE(out.is_open());
  out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

void WriteText(const std::filesystem::path& p, std::string_view text) {
  std::filesystem::create_directories(p.parent_path());
  std::ofstream out(p, std::ios::binary);
  ASSERT_TRUE(out.is_open());
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

TEST(FitqFormatTest, CodeDescriptorsAndCheckedSizing) {
  EXPECT_EQ(format::FitqCodes().size(), 17U);
  EXPECT_EQ(format::FitqCodeByName("t6"), FitqCode::kT6);
  EXPECT_EQ(format::FitqCodeByName("fq6"), FitqCode::kFq6);
  EXPECT_NE(format::FitqCodeInfoOf(FitqCode::kT6)->centre_256,
            format::FitqCodeInfoOf(FitqCode::kFq6)->centre_256);
  EXPECT_EQ(format::FitqCodeInfoOf(FitqCode::kT6)->words_per_tile,
            format::FitqCodeInfoOf(FitqCode::kFq6)->words_per_tile);
  EXPECT_FALSE(format::FitqCodeInfoOf(FitqCode::kT6)->v2_allowed);
  EXPECT_TRUE(format::FitqCodeInfoOf(FitqCode::kT6)->v1_allowed);
  EXPECT_FALSE(format::FitqCodeInfoOf(FitqCode::kFq6)->v1_allowed);
  EXPECT_TRUE(format::FitqCodeInfoOf(FitqCode::kFq6)->v2_allowed);

  // Qwen4 FITQ 1.0 packedrow PLE shard: [1250028, 128] t4 -> 16 u32 words (64 B)/row.
  EXPECT_EQ(format::FitqPackedRowWords(FitqCode::kT4, 128), 16U);
  EXPECT_EQ(format::FitqPackedRowStreamBytes(FitqCode::kT4, 128, 1250028), 80001792ULL);
  EXPECT_EQ(format::FitqRingPadBits(FitqCode::kT2p5, 160), 16U);
  EXPECT_EQ(format::FitqRingPadBits(FitqCode::kT3p5, 160), 16U);
  EXPECT_EQ(format::FitqRingPadBits(FitqCode::kT3p5, 32), 16U);
  EXPECT_EQ(format::FitqRingPadBits(FitqCode::kT4, 128), 0U);
  EXPECT_FALSE(format::FitqPackedRowWords(FitqCode::kT4, 16).has_value());
  EXPECT_FALSE(format::FitqTileStreamBytes(FitqCode::kT4, 15, 16).has_value());
  EXPECT_FALSE(format::FitqTileStreamBytes(FitqCode::kT4, 1ULL << 40U, 1ULL << 40U).has_value());

  // Validate & canonical JSON round-trip for packed, plain8, and packedrow.
  format::TensorFormat tf_packed{
      .encoding = Encoding::kFitqTrellis,
      .params = {.fitq_code = FitqCode::kFq4p5,
                 .fitq_scale = AffineScale::kF32,
                 .rot_in = 128,
                 .rot_out = 128,
                 .unit_bits = 0x3DFCE181U,
                 .fitq_input_major = true},
      .layout = Layout::kFitqTiles,
      .shape = {.ne = {512, 2048, 1, 1}, .rank = 2},
  };
  auto parts = format::PartsOf(tf_packed);
  ASSERT_TRUE(parts.has_value());
  EXPECT_EQ(parts->size(), 4U);
  EXPECT_EQ(parts->Find(PartRole::kCodes)->bytes, 589824ULL);  // (512/16)*(2048/16)*36*4 B
  EXPECT_EQ(parts->Find(PartRole::kBlockScales)->bytes, 2048ULL * 4ULL);
  EXPECT_EQ(parts->Find(PartRole::kInputSigns)->bytes, 64ULL);
  EXPECT_EQ(parts->Find(PartRole::kOutputSigns)->bytes, 256ULL);

  std::string json_text;
  artifact::AppendFormatJson(tf_packed, json_text);
  auto parsed_doc = artifact::json::Parse(json_text);
  ASSERT_TRUE(parsed_doc.has_value());
  auto reparsed = artifact::ParseFormat(parsed_doc->root());
  ASSERT_TRUE(reparsed.has_value());
  EXPECT_EQ(*reparsed, tf_packed);

  // packedrow RowBytes check.
  format::TensorFormat tf_row{
      .encoding = Encoding::kFitqTrellis,
      .params = {.fitq_code = FitqCode::kT4,
                 .fitq_scale = AffineScale::kF16,
                 .unit_bits = 0x3DF62ACFU},
      .layout = Layout::kSplit,
      .shape = {.ne = {128, 1250028, 1, 1}, .rank = 2},
  };
  EXPECT_EQ(format::RowBytes(tf_row, PartRole::kCodes), 64ULL);
  EXPECT_EQ(format::RowBytes(tf_row, PartRole::kBlockScales), 2ULL);

  // Refuse invalid unit bits / zero unit on trellis / bad rotation / mixed-encoding params.
  auto bad = tf_packed;
  bad.params.unit_bits = 0x7FC00000U;  // NaN
  EXPECT_FALSE(format::Validate(bad).has_value());
  bad = tf_packed;
  bad.params.unit_bits = 0U;  // zero forbidden for trellis codes
  EXPECT_FALSE(format::Validate(bad).has_value());
  bad = tf_packed;
  bad.params.rot_in = 100;  // not power of two
  EXPECT_FALSE(format::Validate(bad).has_value());
  // plain8 requires unit_bits == 0.
  format::TensorFormat tf_plain8 = tf_packed;
  tf_plain8.params.fitq_code = FitqCode::kPlain8;
  tf_plain8.params.unit_bits = 0U;
  EXPECT_TRUE(format::Validate(tf_plain8).has_value());
  EXPECT_TRUE(artifact::IsWeightSourceName("model.fitq"));
}

TEST(FitqReferenceTest, NormativeFormat1Section68Vectors19Of19) {
  const auto xorshift = XorShift32Seq(48);
  constexpr std::uint16_t kSrow = 0x3555U;

  struct TileVec {
    FitqCode code;
    std::uint32_t unit_bits;
    std::size_t words;
    std::uint32_t sum;
    std::uint32_t check;
    std::array<std::uint32_t, 8> w_bits;
  };
  constexpr std::array<TileVec, 7> kTiles = {{
      {FitqCode::kT2,
       0x3C99E99BU,
       16,
       32953,
       0x0043D88EU,
       {0xBF2DADD8U, 0x3E824B99U, 0xBD6FEDC0U, 0x3E045C8CU, 0xBF240FD8U, 0x3F014321U, 0xBDEB5EDDU,
        0xBE87C7B6U}},
      {FitqCode::kT2p5,
       0x3CA84241U,
       20,
       31815,
       0x003F11F1U,
       {0x3E17B545U, 0xBE8D6D5DU, 0xBD9F2EBEU, 0xBE0EAC46U, 0xBE7ED16FU, 0xBE9EF32BU, 0x3F22568AU,
        0x3E876E60U}},
      {FitqCode::kT3,
       0x3CAB35F1U,
       24,
       33981,
       0x0040FF36U,
       {0x3F5553CDU, 0x3EA2C4EEU, 0x3F38CC96U, 0x3E21806DU, 0xBC8664F3U, 0x3DC2A06BU, 0x3E1A5E9FU,
        0xBE1F70A7U}},
      {FitqCode::kT3p5,
       0x3E14F4B8U,
       28,
       5395,
       0x000A6906U,
       {0xBF3A2642U, 0xBEADBD4FU, 0x3E14EB69U, 0x00000000U, 0xBEC68F36U, 0xBEC68F36U, 0x3F5F611DU,
        0x3EF83304U}},
      {FitqCode::kT4,
       0x3DF62ACFU,
       32,
       7444,
       0x000E8E63U,
       {0x3E0F8FFFU, 0x3DCD16DAU, 0xBEAE536DU, 0x3E99D124U, 0xBF002E49U, 0x3DCD16DAU, 0x3F2932DAU,
        0x3F14B092U}},
      {FitqCode::kT5,
       0x3D073D59U,
       40,
       29464,
       0x00395CEAU,
       {0xBD4ACF58U, 0x3E5BB5F4U, 0xBD92794EU, 0x3F089D72U, 0xBECDA073U, 0xBD92794EU, 0x3E8A05FFU,
        0x3E39E8BBU}},
      {FitqCode::kT6,
       0x3D16A4F8U,
       48,
       29236,
       0x0038D490U,
       {0xBE03C81CU, 0xBCFB0341U, 0x3D2FB57BU, 0x3F2B009EU, 0xBE86EB59U, 0x3DBC4270U, 0x3F087CF8U,
        0x3F1509EFU}},
  }};

  for (const auto& tv : kTiles) {
    std::array<std::uint8_t, 256> q{};
    ASSERT_TRUE(ref::CheckPadBits(tv.code, std::span(xorshift).first(tv.words), 256));
    ASSERT_TRUE(ref::DecodeTile(tv.code, std::span(xorshift).first(tv.words), q));
    std::uint32_t sum = 0;
    std::uint32_t check = 0;
    for (std::size_t i = 0; i < 256; ++i) {
      sum += q[i];
      check += static_cast<std::uint32_t>(i + 1) * q[i];
    }
    EXPECT_EQ(sum, tv.sum) << format::FitqCodeInfoOf(tv.code)->name;
    EXPECT_EQ(check, tv.check) << format::FitqCodeInfoOf(tv.code)->name;
    const auto* info = format::FitqCodeInfoOf(tv.code);
    const float unit = format::FitqUnitFromBits(tv.unit_bits);
    const float srow = ref::F16ToF32(kSrow);
    for (std::size_t i = 0; i < 8; ++i) {
      EXPECT_EQ(std::bit_cast<std::uint32_t>(ref::PackedWeight(*info, q[i], unit, srow)),
                tv.w_bits[i])
          << format::FitqCodeInfoOf(tv.code)->name << "[" << i << "]";
    }
  }

  // Short rings (12 vectors: 6 codes x {160, 32}).
  auto check_ring = [](FitqCode code, std::size_t nvals, std::span<const std::uint32_t> w,
                       std::uint32_t exp_sum, std::uint32_t exp_check) {
    ASSERT_TRUE(ref::CheckPadBits(code, w, nvals)) << format::FitqCodeInfoOf(code)->name;
    std::vector<std::uint8_t> q(nvals);
    ASSERT_TRUE(ref::DecodeRing(code, w, nvals, q));
    std::uint32_t sum = 0, check = 0;
    for (std::size_t i = 0; i < nvals; ++i) {
      sum += q[i];
      check += static_cast<std::uint32_t>(i + 1) * q[i];
    }
    EXPECT_EQ(sum, exp_sum) << format::FitqCodeInfoOf(code)->name << " ring " << nvals;
    EXPECT_EQ(check, exp_check) << format::FitqCodeInfoOf(code)->name << " ring " << nvals;
  };
  const std::array<std::uint32_t, 13> t2p5_160 = {
      0xF41BFF65U, 0xF514495EU, 0xFBC95F61U, 0xD487F913U, 0x5F1414E1U, 0x6C831E85U, 0xE5249CACU,
      0xA095D974U, 0x6CD1C189U, 0xC8F9B4D9U, 0x323F96E8U, 0xDCBC25B9U, 0x596E0000U};
  check_ring(FitqCode::kT2p5, 160, t2p5_160, 20388, 0x00199276U);
  auto t2p5_160_bad = t2p5_160;
  t2p5_160_bad.back() |= 1U;
  EXPECT_FALSE(ref::CheckPadBits(FitqCode::kT2p5, t2p5_160_bad, 160));

  const std::array<std::uint32_t, 3> t2p5_32 = {0x87985AA5U, 0x155B24A3U, 0x48200000U};
  check_ring(FitqCode::kT2p5, 32, t2p5_32, 3584, 0x0000DE96U);

  const std::array<std::uint32_t, 15> t3_160 = {0xECDB3505U, 0xC501D738U, 0x0333B1ABU, 0xD5DB8E28U,
                                                0x27C558C7U, 0x17622B89U, 0x10777280U, 0x3AC6BFF3U,
                                                0x4A2D848FU, 0xAD3F23F1U, 0x6165CD71U, 0xC1BBA394U,
                                                0x0CE65770U, 0x070EBAF4U, 0xDA5A095CU};
  check_ring(FitqCode::kT3, 160, t3_160, 20040, 0x0018BCCDU);
  check_ring(FitqCode::kT3, 32, std::span(xorshift).first(3), 4353, 0x00011CC9U);

  std::vector<std::uint32_t> t3p5_160(xorshift.begin(), xorshift.begin() + 18);
  t3p5_160[7] &= 0xFFFF0000U;
  check_ring(FitqCode::kT3p5, 160, t3p5_160, 3394, 0x00042672U);
  t3p5_160[7] |= 1U;
  EXPECT_FALSE(ref::CheckPadBits(FitqCode::kT3p5, t3p5_160, 160));

  const std::array<std::uint32_t, 4> t3p5_32 = {0x87985AA5U, 0x155B0000U, 0x4820F4C4U, 0x81B3AC98U};
  check_ring(FitqCode::kT3p5, 32, t3p5_32, 633, 0x00002C29U);
  check_ring(FitqCode::kT4, 160, std::span(xorshift).first(20), 4656, 0x0005B47DU);
  check_ring(FitqCode::kT4, 32, std::span(xorshift).first(4), 879, 0x000039F6U);
  check_ring(FitqCode::kT5, 160, std::span(xorshift).first(25), 18894, 0x00173B1BU);
  check_ring(FitqCode::kT5, 32, std::span(xorshift).first(5), 3459, 0x0000DCD3U);
  check_ring(FitqCode::kT6, 160, std::span(xorshift).first(30), 18658, 0x0016F249U);
  check_ring(FitqCode::kT6, 32, std::span(xorshift).first(6), 3540, 0x0000E2CDU);
}

TEST(FitqReferenceTest, T6VsFq6DistinctAndAllZeroInvariant) {
  const auto xorshift = XorShift32Seq(48);
  std::array<std::uint8_t, 256> qt6{}, qfq6{};
  ASSERT_TRUE(ref::DecodeTile(FitqCode::kT6, xorshift, qt6));
  ASSERT_TRUE(ref::DecodeTile(FitqCode::kFq6, xorshift, qfq6));
  EXPECT_NE(qt6, qfq6);

  // All-zero invariant across every trellis code.
  std::array<std::uint32_t, 48> zeros{};
  for (const auto& info : format::FitqCodes()) {
    if (info.family == format::FitqFamily::kPlain8) continue;
    std::array<std::uint8_t, 256> q{};
    q.fill(99);
    ASSERT_TRUE(ref::DecodeTile(info.id, std::span(zeros).first(info.words_per_tile), q));
    EXPECT_TRUE(std::ranges::all_of(q, [](std::uint8_t v) { return v == 0; })) << info.name;
  }
}

TEST(FitqReferenceTest, RotationsSignsPlain8Int8RowAndA8) {
  // Normalized Sylvester Hadamard is an involution.
  std::vector<float> v(128);
  for (std::size_t i = 0; i < v.size(); ++i) v[i] = static_cast<float>(i) * 0.125f - 4.0f;
  const std::vector<float> orig = v;
  ASSERT_TRUE(ref::ApplyHadamardBlocks(v, 128));
  ASSERT_TRUE(ref::ApplyHadamardBlocks(v, 128));
  for (std::size_t i = 0; i < v.size(); ++i) EXPECT_NEAR(v[i], orig[i], 1e-4f);

  // Sign padding check rejects non-zero unused high bits.
  const std::array<std::uint32_t, 1> bad_signs = {0x00010000U};
  EXPECT_FALSE(ref::CheckSignPadding(bad_signs, 16));
  const std::array<std::uint32_t, 1> ok_signs = {0x0000ABCDU};
  EXPECT_TRUE(ref::CheckSignPadding(ok_signs, 16));

  // R_in followed by R_out^{-1} with same signs recovers original.
  std::array<std::uint32_t, 4> s_words = {0x12345678U, 0x9ABCDEF0U, 0x0F0F0F0FU, 0x55AA55AAU};
  v = orig;
  ASSERT_TRUE(ref::ApplyInputRotation(v, 128, s_words));
  ASSERT_TRUE(ref::ApplyOutputRotationInverse(v, 128, s_words));
  for (std::size_t i = 0; i < v.size(); ++i) EXPECT_NEAR(v[i], orig[i], 1e-4f);

  // int8row decode.
  const std::array<std::uint8_t, 4> u8 = {0, 128, 129, 255};
  std::array<float, 4> row_out{};
  ASSERT_TRUE(ref::DecodeInt8Row(u8, 0x3C00U, row_out));  // scale = 1.0
  EXPECT_FLOAT_EQ(row_out[0], -128.0f);
  EXPECT_FLOAT_EQ(row_out[1], 0.0f);
  EXPECT_FLOAT_EQ(row_out[2], 1.0f);
  EXPECT_FLOAT_EQ(row_out[3], 127.0f);

  // A8MatVec matches DecodeMatrixOriginal * x closely for both whole-vector and block-128.
  const std::size_t rows = 32, cols = 256;
  const auto tile_words = XorShift32Seq(32);
  std::vector<std::byte> streams;
  for (std::size_t t = 0; t < (rows / 16) * (cols / 16); ++t) {
    for (std::uint32_t w : tile_words) AppendU32Le(streams, w);
  }
  std::vector<std::byte> srow(rows * 4);
  for (std::size_t r = 0; r < rows; ++r) {
    const float s = 0.02f + 0.001f * static_cast<float>(r);
    std::memcpy(srow.data() + r * 4, &s, 4);
  }
  std::vector<std::uint32_t> in_s(cols / 32, 0xA5A5A5A5U);
  std::vector<std::uint32_t> out_s(rows / 32, 0x3C3C3C3CU);
  std::vector<float> x(cols);
  for (std::size_t i = 0; i < cols; ++i) x[i] = std::sin(static_cast<float>(i) * 0.1f);
  const float unit = format::FitqUnitFromBits(0x3DF62ACFU);
  std::vector<float> w_orig(rows * cols), y_a8(rows);
  ASSERT_TRUE(ref::DecodeMatrixOriginal(FitqCode::kFq4, rows, cols, true, unit, AffineScale::kF32,
                                        128, 32, streams, srow, in_s, out_s, w_orig));
  ASSERT_TRUE(ref::A8MatVec(FitqCode::kFq4, rows, cols, true, unit, AffineScale::kF32, 128, 32, 128,
                            streams, srow, in_s, out_s, x, y_a8));
  for (std::size_t r = 0; r < rows; ++r) {
    float y_exact = 0.0f;
    for (std::size_t c = 0; c < cols; ++c) y_exact += w_orig[r * cols + c] * x[c];
    EXPECT_NEAR(y_a8[r], y_exact, 0.05f);
  }
  // A8MatVec validates scale_dtype and s_row size.
  EXPECT_FALSE(ref::A8MatVec(FitqCode::kFq4, rows, cols, true, unit, AffineScale::kBF16, 128, 32,
                             128, streams, srow, in_s, out_s, x, y_a8));
  EXPECT_FALSE(ref::A8MatVec(FitqCode::kFq4, rows, cols, true, unit, AffineScale::kF32, 128, 32,
                             128, streams, std::span(srow).first(4), in_s, out_s, x, y_a8));
}

void AssertMetadataSortedAndSearchable(const import::Checkpoint& ckpt) {
  for (std::size_t i = 0; i < ckpt.metadata.size(); ++i) {
    if (i > 0) {
      ASSERT_LT(ckpt.metadata[i - 1].key, ckpt.metadata[i].key)
          << "metadata not strictly sorted at index " << i;
    }
    EXPECT_NE(ckpt.FindValue(ckpt.metadata[i].key), nullptr)
        << "FindValue failed for key " << ckpt.metadata[i].key;
  }
}

TEST(FitqReaderTest, Tp2StackRetainsIndependentGateAndUpRotations) {
  const std::vector<std::byte> payload(4160, std::byte{0});
  const auto image = [&](std::string_view writer) {
    return BuildFitq1Image(
        "model.layers.0.mlp.experts.0.gate_up",
        R"("L":32,"V":4,"centre":126.35546875,"code":"t3","kS":12,"kind":"packed",)"
        R"("parts":{"out_signs":[0,64],"s_row":[64,1024],"streams":[1088,3072]},)"
        R"("role":"experts","rot_in":1,"rot_out":64,"shape":[512,16],"unit":1.0)",
        "streams", payload, "1.0",
        std::format(
            R"("converter":{{"commit":"{}"}},"rotation":{{"had_block_out":128,"tp_safe":2}})",
            writer));
  };
  const auto ordinary = import::ParseFitq(image("other"));
  ASSERT_TRUE(ordinary) << ordinary.error().reason;
  ASSERT_EQ(ordinary->tensors.size(), 3U);
  EXPECT_EQ(ordinary->tensors.front().format.shape.ne[1], 512U);
  const auto split = import::ParseFitq(image("pkg-abbf4e7018b1"));
  ASSERT_TRUE(split) << split.error().reason;
  ASSERT_EQ(split->tensors.size(), 6U);
  for (std::size_t i = 0; i < 3; ++i) {
    const auto& gate = split->tensors[i];
    const auto& up = split->tensors[i + 3];
    EXPECT_TRUE(gate.name.contains(".gate_proj.weight."));
    EXPECT_TRUE(up.name.contains(".up_proj.weight."));
    EXPECT_EQ(gate.format.shape.ne[1], 256U);
    EXPECT_EQ(up.format.shape, gate.format.shape);
    EXPECT_EQ(gate.format.params.rot_out, 64U);
    EXPECT_EQ(up.format.params.rot_out, 128U);
    EXPECT_EQ(gate.part, up.part);
    EXPECT_EQ(gate.extent.bytes, up.extent.bytes);
    EXPECT_EQ(gate.extent.offset + gate.extent.bytes, up.extent.offset);
    EXPECT_EQ(gate.extent.bytes + up.extent.bytes, ordinary->tensors[i].extent.bytes);
  }
}

TEST(FitqReaderTest, Fitq1ValidAndNegativeCases) {
  std::vector<std::byte> payload(64, std::byte{0x42});
  auto img = BuildFitq1Image("w",
                             "\"dtype\":\"U8\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{\"data\":"
                             "[0,64]},\"role\":\"r\",\"shape\":[64]",
                             "data", payload);
  auto ckpt = import::ParseFitq(img, "test.fitq");
  ASSERT_TRUE(ckpt.has_value()) << ckpt.error().reason;
  EXPECT_EQ(ckpt->container, "fitq");
  ASSERT_EQ(ckpt->tensors.size(), 1U);
  EXPECT_EQ(ckpt->tensors[0].format.encoding, Encoding::kU8);

  // Bad magic.
  auto bad = img;
  bad[0] = std::byte{'X'};
  EXPECT_FALSE(import::ParseFitq(bad).has_value());

  // Bad version.
  bad = img;
  bad[4] = std::byte{2};
  EXPECT_FALSE(import::ParseFitq(bad).has_value());

  // Tampered payload breaks tensor_sha256.
  bad = img;
  bad.back() ^= std::byte{1};
  EXPECT_FALSE(import::ParseFitq(bad).has_value());

  // Truncated payload.
  bad = img;
  bad.pop_back();
  EXPECT_FALSE(import::ParseFitq(bad).has_value());

  // Forbidden meta.sizes key on snapshot 1.0.
  auto with_sizes = BuildFitq1Image("w",
                                    "\"dtype\":\"U8\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{"
                                    "\"data\":[0,64]},\"role\":\"r\",\"shape\":[64]",
                                    "data", payload, "1.0", "\"sizes\":{}");
  EXPECT_FALSE(import::ParseFitq(with_sizes).has_value());

  // Missing "shape" on signed record must refuse cleanly (no null optional dereference).
  auto missing_shape = BuildFitq1Image(
      "w",
      "\"dtype\":\"U8\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{\"data\":[0,64]},\"role\":\"r\"",
      "data", payload);
  EXPECT_FALSE(import::ParseFitq(missing_shape).has_value());

  // Partial FITQ 1.0 file must be refused per FORMAT.md §4.2.2.
  auto partial_v1 = BuildFitq1Image("w",
                                    "\"dtype\":\"U8\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{"
                                    "\"data\":[0,64]},\"role\":\"r\",\"shape\":[64]",
                                    "data", payload, "1.0", "\"partial\":{\"layers\":[0]}");
  EXPECT_FALSE(import::ParseFitq(partial_v1).has_value());

  // Unknown 1.x snapshot string is informational and must be accepted.
  auto snap_11 = BuildFitq1Image("w",
                                 "\"dtype\":\"U8\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{"
                                 "\"data\":[0,64]},\"role\":\"r\",\"shape\":[64]",
                                 "data", payload, "1.1");
  ASSERT_TRUE(import::ParseFitq(snap_11).has_value());

  // On-disk ReadFitq receipt + auxiliary doc collection + VerifyFitqPayload tamper refusal.
  const auto tmp1 = std::filesystem::temp_directory_path() / "llmp_fitq1_disk_test";
  std::filesystem::remove_all(tmp1);
  std::filesystem::create_directories(tmp1);
  WriteBytes(tmp1 / "model.fitq", img);
  WriteText(tmp1 / "config.json", "{\"model_type\":\"qwen4_moe\"}");
  WriteText(tmp1 / "tokenizer.json", "{}");
  auto disk_ckpt = import::ReadFitq(tmp1);
  ASSERT_TRUE(disk_ckpt.has_value()) << disk_ckpt.error().reason;
  EXPECT_GT(disk_ckpt->files[0].parsed.bytes, 0U);
  bool has_config = false, has_tok = false;
  for (const auto& f : disk_ckpt->files) {
    if (f.name == "config.json") {
      has_config = true;
      EXPECT_GT(f.parsed.bytes, 0U);
    }
    if (f.name == "tokenizer.json") has_tok = true;
  }
  EXPECT_TRUE(has_config);
  EXPECT_TRUE(has_tok);
  AssertMetadataSortedAndSearchable(*disk_ckpt);

  // Relative path ("model.fitq") must still collect sibling config.json and tokenizer.json.
  {
    struct CwdGuard {
      std::filesystem::path prev;
      explicit CwdGuard(const std::filesystem::path& next) : prev(std::filesystem::current_path()) {
        std::filesystem::current_path(next);
      }
      ~CwdGuard() { std::filesystem::current_path(prev); }
    } guard(tmp1);
    auto rel_ckpt = import::ReadFitq("model.fitq");
    ASSERT_TRUE(rel_ckpt.has_value()) << rel_ckpt.error().reason;
    bool rel_cfg = false, rel_tok = false;
    for (const auto& f : rel_ckpt->files) {
      if (f.name == "config.json") rel_cfg = true;
      if (f.name == "tokenizer.json") rel_tok = true;
    }
    EXPECT_TRUE(rel_cfg);
    EXPECT_TRUE(rel_tok);
    AssertMetadataSortedAndSearchable(*rel_ckpt);
  }

  EXPECT_TRUE(import::VerifyFitqPayload(tmp1 / "model.fitq").has_value());
  auto tampered = img;
  tampered.back() ^= std::byte{0xFF};
  WriteBytes(tmp1 / "model.fitq", tampered);
  EXPECT_FALSE(import::VerifyFitqPayload(tmp1 / "model.fitq").has_value());

  // VerifyFitqPayload also rejects a tampered signature inside the header.
  auto bad_sig = img;
  std::string hdr_str(reinterpret_cast<const char*>(bad_sig.data() + 16), bad_sig.size() - 80);
  const auto sig_pos = hdr_str.find("\"signature\":\"");
  ASSERT_NE(sig_pos, std::string::npos);
  const std::size_t flip = 16 + sig_pos + 13;
  bad_sig[flip] = bad_sig[flip] == std::byte{'0'} ? std::byte{'1'} : std::byte{'0'};
  WriteBytes(tmp1 / "model.fitq", bad_sig);
  EXPECT_FALSE(import::VerifyFitqPayload(tmp1 / "model.fitq").has_value());
  std::filesystem::remove_all(tmp1);
}

TEST(FitqReaderTest, Fitq2ValidPaddingIgnoredAndNegativeCases) {
  const auto tmp = std::filesystem::temp_directory_path() / "llmp_fitq2_unit_test";
  std::filesystem::remove_all(tmp);
  std::filesystem::create_directories(tmp);

  // Build shard with __fitq_pad_0, __fitq_shard_pad, F8_E4M3 PLE shard, and BF16 weight_scale.
  const std::string sh_hdr =
      "{\"__fitq_pad_0\":{\"data_offsets\":[0,64],\"dtype\":\"U8\",\"shape\":[64]},"
      "\"__fitq_shard_pad\":{\"data_offsets\":[64,192],\"dtype\":\"U8\",\"shape\":[128]},"
      "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":"
      "{\"data_offsets\":[192,224],\"dtype\":\"F8_E4M3\",\"shape\":[2,16]},"
      "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":"
      "{\"data_offsets\":[224,226],\"dtype\":\"BF16\",\"shape\":[1]}}";
  std::string padded_hdr = sh_hdr;
  while ((8 + padded_hdr.size()) % 256 != 0) padded_hdr.push_back(' ');
  const std::uint64_t data_off = 8 + padded_hdr.size();
  std::vector<std::byte> shard_bytes;
  AppendU64Le(shard_bytes, padded_hdr.size());
  const auto* hp = reinterpret_cast<const std::byte*>(padded_hdr.data());
  shard_bytes.insert(shard_bytes.end(), hp, hp + padded_hdr.size());
  shard_bytes.resize(data_off + 226, std::byte{0});
  shard_bytes[data_off + 224] = std::byte{0xa8};
  shard_bytes[data_off + 225] = std::byte{0x3b};
  const std::string shard_name = "model-00001-of-00001.safetensors";
  WriteBytes(tmp / shard_name, shard_bytes);

  const std::string tsha = std::format(
      "{{\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":\"{}\","
      "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":\"{}\"}}",
      std::string(64, 'b'), std::string(64, 'c'));
  const std::string tensors =
      "{\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":"
      "{\"dtype\":\"F8_E4M3\",\"kind\":\"exact\",\"layer\":1,\"parts\":{\"data\":"
      "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\"},"
      "\"role\":\"table\",\"shape\":[2,16],\"shard\":0},"
      "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":"
      "{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":1,\"parts\":{\"data\":"
      "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\"},"
      "\"role\":\"native\",\"shape\":[1],\"shard\":0}}";
  const std::string logical =
      "{\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":"
      "{\"dtype\":\"F8_E4M3\",\"kind\":\"exact\",\"layer\":1,\"role\":\"table\",\"shape\":[2,16]},"
      "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":"
      "{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":1,\"role\":\"native\",\"shape\":[1]}}";
  const std::string manifest = MakeFitq2Manifest(shard_name, shard_bytes.size(), data_off,
                                                 std::string(64, 'd'), tensors, tsha, logical);
  WriteText(tmp / "fitq_manifest.json", manifest);
  // Packaged config.json intentionally differs from config_sha256 ('d'*64) due to
  // quantization_config.
  WriteText(tmp / "config.json",
            "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"fitq\"}}");
  // Auxiliary reply-ref file must be ignored (even if invalid).
  WriteText(tmp / "reply-ref-00001-of-00001.safetensors", "not-a-safetensors");

  auto ckpt = import::ReadFitq2(tmp);
  ASSERT_TRUE(ckpt.has_value()) << ckpt.error().reason;
  EXPECT_EQ(ckpt->container, "fitq");
  EXPECT_EQ(ckpt->architecture, "qwen4_moe");
  ASSERT_EQ(ckpt->tensors.size(), 2U);
  EXPECT_EQ(ckpt->tensors[0].format.encoding, Encoding::kFp8Scaled);
  EXPECT_EQ(ckpt->tensors[0].part, PartRole::kCodes);
  EXPECT_EQ(ckpt->tensors[1].part, PartRole::kBlockScales);
  EXPECT_EQ(ckpt->tensors[1].scalar_storage, Encoding::kBF16);

  // Refuse partial: true.
  const std::string partial_manifest =
      MakeFitq2Manifest(shard_name, shard_bytes.size(), data_off, std::string(64, 'd'), tensors,
                        tsha, logical, "true");
  EXPECT_FALSE(import::VerifyFitq2Manifest(partial_manifest).has_value());

  // Verify receipts and tokenizer sidecar were recorded.
  EXPECT_GT(ckpt->files[0].parsed.bytes, 0U);
  bool has_manifest = false, has_cfg = false, has_tok2 = false;
  for (const auto& f : ckpt->files) {
    if (f.name == "fitq_manifest.json") has_manifest = true;
    if (f.name == "config.json") has_cfg = true;
    if (f.name == "tokenizer.json") has_tok2 = true;
  }
  EXPECT_TRUE(has_manifest);
  EXPECT_TRUE(has_cfg);
  EXPECT_FALSE(has_tok2);  // not created in this dir
  AssertMetadataSortedAndSearchable(*ckpt);

  // VerifyFitq2Shards refuses tampered shard bytes on disk.
  EXPECT_FALSE(import::VerifyFitq2Shards(tmp).has_value());

  // Refuse scaleless F8_E4M3 PLE shard instead of falling through to dense F8.
  {
    const std::string tsha_ns = std::format(
        "{{\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":"
        "\"{}\"}}",
        std::string(64, 'b'));
    const std::string tensors_ns =
        "{\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":"
        "{\"dtype\":\"F8_E4M3\",\"kind\":\"exact\",\"layer\":1,\"parts\":{\"data\":"
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\"},"
        "\"role\":\"table\",\"shape\":[2,16],\"shard\":0}}";
    const std::string logical_ns =
        "{\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":"
        "{\"dtype\":\"F8_E4M3\",\"kind\":\"exact\",\"layer\":1,\"role\":\"table\","
        "\"shape\":[2,16]}}";
    WriteText(tmp / "fitq_manifest.json",
              MakeFitq2Manifest(shard_name, shard_bytes.size(), data_off, std::string(64, 'd'),
                                tensors_ns, tsha_ns, logical_ns));
    EXPECT_FALSE(import::ReadFitq2(tmp).has_value());
  }

  // Refuse unmatched PLE weight_scale with no paired shard.
  {
    const std::string tsha_us = std::format(
        "{{\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":"
        "\"{}\"}}",
        std::string(64, 'c'));
    const std::string tensors_us =
        "{\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":"
        "{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":1,\"parts\":{\"data\":"
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\"},"
        "\"role\":\"native\",\"shape\":[1],\"shard\":0}}";
    const std::string logical_us =
        "{\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":"
        "{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":1,\"role\":\"native\",\"shape\":[1]}}";
    WriteText(tmp / "fitq_manifest.json",
              MakeFitq2Manifest(shard_name, shard_bytes.size(), data_off, std::string(64, 'd'),
                                tensors_us, tsha_us, logical_us));
    EXPECT_FALSE(import::ReadFitq2(tmp).has_value());
  }

  // Refuse manifest-declared reply-ref-*.safetensors.
  const std::string rr_manifest =
      MakeFitq2Manifest("reply-ref-00001-of-00001.safetensors", shard_bytes.size(), data_off,
                        std::string(64, 'd'), tensors, tsha, logical);
  WriteText(tmp / "fitq_manifest.json", rr_manifest);
  EXPECT_FALSE(import::ReadFitq2(tmp).has_value());

  std::filesystem::remove_all(tmp);
}

TEST(FitqArchiveInputTest, Fitq1EmptyVariantsAndFitq2ReplyRefExcluded) {
  const auto root = std::filesystem::temp_directory_path() / "llmp_fitq_archive_input_test";
  std::filesystem::remove_all(root);
  const auto rev1 = root / "hf" / "org" / ("m1@" + std::string(40, 'a'));
  std::filesystem::create_directories(rev1);
  const std::vector<std::byte> payload(64, std::byte{7});
  const auto fitq1_img =
      BuildFitq1Image("w",
                      "\"dtype\":\"U8\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{\"data\":[0,64]}"
                      ",\"role\":\"r\",\"shape\":[64]",
                      "data", payload);
  WriteBytes(rev1 / "model.fitq", fitq1_img);
  WriteText(rev1 / "config.json", "{\"model_type\":\"qwen4_moe\"}");
  const std::string fitq1_sha = Sha256Hex(fitq1_img);
  const std::string cfg1_text = "{\"model_type\":\"qwen4_moe\"}";
  const std::string cfg1_sha = Sha256Hex(cfg1_text);
  WriteText(
      rev1 / "llmp-archive.json",
      std::format("{{\"format\":\"llmp-archive-checkpoint\",\"format_version\":1,\"origin\":\"hf\","
                  "\"repo\":\"org/m1\",\"commit\":\"{}\",\"hub\":{{}},\"files\":["
                  "{{\"path\":\"config.json\",\"size\":{},\"present\":true,\"lfs\":false,"
                  "\"sha256\":\"{}\",\"git_oid\":null}},"
                  "{{\"path\":\"model.fitq\",\"size\":{},\"present\":true,\"lfs\":false,"
                  "\"sha256\":\"{}\",\"git_oid\":null}}],"
                  "\"variants\":[]}}",
                  std::string(40, 'a'), cfg1_text.size(), cfg1_sha, fitq1_img.size(), fitq1_sha));
  auto arch1 = import::FindArchiveInput(rev1);
  ASSERT_TRUE(arch1.has_value() && arch1->has_value()) << (arch1 ? "" : arch1.error().reason);
  auto sel1 = import::SelectArchiveSource(**arch1, rev1);
  ASSERT_TRUE(sel1.has_value()) << sel1.error().reason;
  EXPECT_EQ(*sel1, rev1 / "model.fitq");
  auto ckpt1 = import::ReadFitq(*sel1);
  ASSERT_TRUE(ckpt1.has_value()) << ckpt1.error().reason;
  auto ids1 = import::ArchiveIdentities(**arch1, *ckpt1);
  ASSERT_TRUE(ids1.has_value()) << ids1.error().reason;

  // RecordArchiveImport succeeds on a FITQ 1.0 manifest with archive root marker and emits event.
  {
    WriteText(root / "llmp-archive-root.json",
              "{\"format\":\"llmp-archive-root\",\"format_version\":1}\n");
    const std::string raw_sh_body =
        "{\"__metadata__\":{\"format\":\"llmp-shard\",\"format_version\":\"1\"},"
        "\"w#0\":{\"dtype\":\"U8\",\"shape\":[64],\"data_offsets\":[0,64]},"
        "\"~pad.0\":{\"dtype\":\"U8\",\"shape\":[4032],\"data_offsets\":[64,4096]}}";
    std::string raw_sh = raw_sh_body;
    while ((8 + raw_sh.size()) % artifact::kFileAlignment != 0) raw_sh.push_back(' ');
    const std::uint64_t s_doff = 8 + raw_sh.size();
    std::vector<std::byte> sh;
    AppendU64Le(sh, raw_sh.size());
    const auto* sp = reinterpret_cast<const std::byte*>(raw_sh.data());
    sh.insert(sh.end(), sp, sp + raw_sh.size());
    sh.resize(s_doff + 4096, std::byte{0});
    const std::string hdr_sha = Sha256Hex(std::span(sh).first(s_doff));
    const std::string shard_sha = Sha256Hex(sh);
    const std::string chunk_sha = Sha256Hex(std::span(sh).subspan(s_doff, 4096));
    const std::string w_fmt =
        "{\"encoding\":\"u8\",\"layout\":\"dense\",\"ne\":[64],\"params\":{},\"stacked\":1}";
    const std::string idx_json = std::format(
        "{{\"chunk_bytes\":{},\"chunk_sha256\":[\"{}\"],\"expert_arrays\":["
        "{{\"count\":1,\"first_group\":0,\"format\":{},\"group_offset\":0,\"layer\":0,"
        "\"name\":\"w\",\"part\":\"data\",\"readable_bytes\":64,\"slice_bytes\":64}}],"
        "\"file_alignment\":{},\"format\":\"llmp-index\",\"format_version\":1,\"groups\":["
        "{{\"expert\":0,\"first_chunk\":0,\"kind\":\"expert\",\"layer\":0,\"offset\":0,"
        "\"shard\":0,\"stored_bytes\":4096,\"used_bytes\":64}}],"
        "\"member_alignment\":{},\"resources\":[],\"shards\":["
        "{{\"data_bytes\":4096,\"data_offset\":{},\"header_sha256\":\"{}\","
        "\"path\":\"data/00000.safetensors\"}}]}}\n",
        artifact::kChunkBytes, chunk_sha, w_fmt, artifact::kFileAlignment,
        artifact::kMemberAlignment, s_doff, hdr_sha);
    const std::string idx_sha = Sha256Hex(idx_json);
    const std::string manifest = std::format(
        "{{\"experimental\":true,\"files\":["
        "{{\"bytes\":{},\"path\":\"data/00000.safetensors\",\"role\":\"shard\",\"sha256\":\"{}\"}},"
        "{{\"bytes\":{},\"path\":\"index.json\",\"role\":\"index\",\"sha256\":\"{}\"}}],"
        "\"format\":\"llmp-artifact\",\"format_version\":1,"
        "\"importer\":{{\"build\":\"test\",\"name\":\"llmp-import\",\"options_sha256\":\"{}\","
        "\"version\":\"1\"}},"
        "\"layout\":{{\"byte_order\":\"little\",\"chunk_bytes\":{},\"container\":\"safetensors\","
        "\"file_alignment\":{},\"member_alignment\":{},\"profile\":\"spark\",\"profile_version\":1}"
        "},"
        "\"model\":{{\"architecture\":\"qwen4_moe\",\"container\":\"fitq\",\"expert_count\":1}},"
        "\"source\":[{{\"bytes\":{},\"name\":\"config.json\",\"sha256\":\"{}\"}},"
        "{{\"bytes\":{},\"name\":\"model.fitq\",\"sha256\":\"{}\"}}],"
        "\"transformations\":[{{\"count\":1,\"kind\":\"expert-slice\",\"tensor\":\"w\"}}]}}\n",
        sh.size(), shard_sha, idx_json.size(), idx_sha, std::string(64, '1'), artifact::kChunkBytes,
        artifact::kFileAlignment, artifact::kMemberAlignment, cfg1_text.size(), cfg1_sha,
        fitq1_img.size(), fitq1_sha);
    auto mdoc = artifact::json::Parse(manifest);
    ASSERT_TRUE(mdoc.has_value());
    const auto id = artifact::StableId(mdoc->root());
    ASSERT_TRUE(id.has_value());
    const std::string content = artifact::ContentDigestHex(mdoc->root());
    const auto art_dir = root / "art" / *id;
    WriteBytes(art_dir / "data/00000.safetensors", sh);
    WriteText(art_dir / "index.json", idx_json);
    WriteText(art_dir / "manifest.json", manifest);
    WriteText(art_dir / "content.sha256", artifact::ContentRecord(content));
    auto art1 = artifact::Artifact::Open(art_dir);
    ASSERT_TRUE(art1.has_value()) << art1.error().reason;
    auto arch1_root = import::FindArchiveInput(rev1);
    ASSERT_TRUE(arch1_root.has_value() && arch1_root->has_value());
    auto rec = import::RecordArchiveImport(**arch1_root, *ckpt1, *art1);
    ASSERT_TRUE(rec.has_value()) << rec.error().reason;
    std::size_t events = 0;
    for (const auto& entry : std::filesystem::directory_iterator(root / "catalog/events")) {
      if (entry.path().extension() == ".json") ++events;
    }
    EXPECT_EQ(events, 1U);
  }

  // FITQ 2.0 archive with auxiliary reply-ref-*.safetensors excluded.
  const auto rev2 = root / "hf" / "org" / ("m2@" + std::string(40, 'b'));
  std::filesystem::create_directories(rev2);
  const std::string sh_hdr =
      "{\"w.weight\":{\"data_offsets\":[0,16],\"dtype\":\"F32\",\"shape\":[4]}}";
  std::string padded_hdr = sh_hdr;
  while ((8 + padded_hdr.size()) % 256 != 0) padded_hdr.push_back(' ');
  const std::uint64_t data_off = 8 + padded_hdr.size();
  std::vector<std::byte> sh2;
  AppendU64Le(sh2, padded_hdr.size());
  const auto* hp = reinterpret_cast<const std::byte*>(padded_hdr.data());
  sh2.insert(sh2.end(), hp, hp + padded_hdr.size());
  sh2.resize(data_off + 16, std::byte{0});
  const std::string sh2_name = "model-00001-of-00001.safetensors";
  WriteBytes(rev2 / sh2_name, sh2);
  WriteText(rev2 / "reply-ref-00001-of-00001.safetensors", "aux");
  const std::string cfg2_text =
      "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"fitq\"}}";
  WriteText(rev2 / "config.json", cfg2_text);
  const std::string tsha2 = std::format("{{\"w.weight\":\"{}\"}}", std::string(64, 'c'));
  const std::string tensors2 =
      "{\"w.weight\":{\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{\"data\":"
      "\"w.weight\"},\"role\":\"native\",\"shape\":[4],\"shard\":0}}";
  const std::string logical2 =
      "{\"w.weight\":{\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"native\","
      "\"shape\":[4]}}";
  const std::string m2 = MakeFitq2Manifest(sh2_name, sh2.size(), data_off, std::string(64, 'd'),
                                           tensors2, tsha2, logical2);
  WriteText(rev2 / "fitq_manifest.json", m2);
  WriteText(rev2 / "llmp-archive.json",
            std::format(
                "{{\"format\":\"llmp-archive-checkpoint\",\"format_version\":1,\"origin\":\"hf\","
                "\"repo\":\"org/m2\",\"commit\":\"{}\",\"hub\":{{}},\"files\":["
                "{{\"path\":\"config.json\",\"size\":{},\"present\":true,\"lfs\":false,"
                "\"sha256\":\"{}\",\"git_oid\":null}},"
                "{{\"path\":\"fitq_manifest.json\",\"size\":{},\"present\":true,\"lfs\":false,"
                "\"sha256\":\"{}\",\"git_oid\":null}},"
                "{{\"path\":\"{}\",\"size\":{},\"present\":true,\"lfs\":false,"
                "\"sha256\":\"{}\",\"git_oid\":null}},"
                "{{\"path\":\"reply-ref-00001-of-00001.safetensors\",\"size\":3,\"present\":true,"
                "\"lfs\":false,\"sha256\":\"{}\",\"git_oid\":null}}],\"variants\":[{{\"id\":\"*\","
                "\"role\":\"weights\",\"present\":true,\"files\":[\"{}\","
                "\"reply-ref-00001-of-00001.safetensors\"]}}]}}",
                std::string(40, 'b'), cfg2_text.size(), Sha256Hex(cfg2_text), m2.size(),
                Sha256Hex(m2), sh2_name, sh2.size(), Sha256Hex(sh2), Sha256Hex("aux"), sh2_name));
  auto arch2 = import::FindArchiveInput(rev2);
  ASSERT_TRUE(arch2.has_value() && arch2->has_value());
  auto sel2 = import::SelectArchiveSource(**arch2, rev2);
  ASSERT_TRUE(sel2.has_value()) << sel2.error().reason;
  auto ckpt2 = import::ReadFitq2(*sel2);
  ASSERT_TRUE(ckpt2.has_value()) << ckpt2.error().reason;
  auto ids2 = import::ArchiveIdentities(**arch2, *ckpt2);
  ASSERT_TRUE(ids2.has_value()) << ids2.error().reason;

  std::filesystem::remove_all(root);
}

TEST(FitqHeterogeneousArtifactTest, RoundTripAndNegativeValidation) {
  const std::string id_doc = "";
  (void)id_doc;
  format::TensorFormat f0{
      .encoding = Encoding::kFitqTrellis,
      .params = {.fitq_code = FitqCode::kFq3p5,
                 .fitq_scale = AffineScale::kF32,
                 .rot_in = 16,
                 .rot_out = 16,
                 .unit_bits = 0x3E14F4B8U,
                 .fitq_input_major = true},
      .layout = Layout::kFitqTiles,
      .shape = {.ne = {128, 128, 1, 1}, .rank = 2},
  };
  format::TensorFormat f1 = f0;
  f1.params.fitq_code = FitqCode::kFq4p5;
  f1.params.unit_bits = 0x3DFCE181U;

  const auto p0 = format::PartsOf(f0)->Find(PartRole::kCodes)->bytes;
  const auto p1 = format::PartsOf(f1)->Find(PartRole::kCodes)->bytes;
  EXPECT_NE(p0, p1);
  ASSERT_EQ(p0, 7168ULL);
  ASSERT_EQ(p1, 9216ULL);

  std::string f0j, f1j;
  artifact::AppendFormatJson(f0, f0j);
  artifact::AppendFormatJson(f1, f1j);
  ASSERT_LT(f0j, f1j);

  auto make_index = [&](bool bad_unused_fmt) {
    const std::string g0_stored = "8192";
    const std::string g1_stored = "12288";
    const std::string shard_bytes = std::to_string(8192 + 12288);
    const std::string chunk_hex = std::string(64, '0');
    const std::string sf = bad_unused_fmt ? std::format("[{},{},{}]", f0j, f1j, f1j)
                                          : std::format("[{},{}]", f0j, f1j);
    const std::string srow_fmt =
        "{\"encoding\":\"f32\",\"layout\":\"dense\",\"ne\":[128],\"params\":{},\"stacked\":1}";
    const std::string idx = std::format(
        "{{\"chunk_bytes\":{},\"chunk_sha256\":[\"{}\",\"{}\"],\"expert_arrays\":["
        "{{\"count\":2,\"first_group\":0,\"format\":{},\"group_offset\":0,\"layer\":0,"
        "\"name\":\"blk.0.down.s_row\",\"part\":\"data\",\"readable_bytes\":512,"
        "\"slice_bytes\":512}},"
        "{{\"count\":2,\"first_group\":0,\"format\":{},\"group_offset\":512,\"layer\":0,"
        "\"name\":\"blk.0.gate.streams\",\"part\":\"codes\",\"readable_bytes\":{},"
        "\"slice_bytes\":{},\"slice_formats\":{},\"slices\":["
        "{{\"format\":0,\"group_offset\":512,\"readable_bytes\":{},\"slice_bytes\":{}}},"
        "{{\"format\":1,\"group_offset\":512,\"readable_bytes\":{},\"slice_bytes\":{}}}"
        "]}}],\"file_alignment\":{},\"format\":\"llmp-index\",\"format_version\":1,\"groups\":["
        "{{\"expert\":0,\"first_chunk\":0,\"kind\":\"expert\",\"layer\":0,\"offset\":0,"
        "\"shard\":0,\"stored_bytes\":{},\"used_bytes\":{}}},"
        "{{\"expert\":1,\"first_chunk\":1,\"kind\":\"expert\",\"layer\":0,\"offset\":{},"
        "\"shard\":0,\"stored_bytes\":{},\"used_bytes\":{}}}],"
        "\"member_alignment\":{},\"resources\":[],\"shards\":["
        "{{\"data_bytes\":{},\"data_offset\":256,\"header_sha256\":\"{}\","
        "\"path\":\"data/00000.safetensors\"}}]}}\n",
        artifact::kChunkBytes, chunk_hex, chunk_hex, srow_fmt, f0j, p0, p0, sf, p0, p0, p1, p1,
        artifact::kFileAlignment, g0_stored, 512 + p0, g0_stored, g1_stored, 512 + p1,
        artifact::kMemberAlignment, shard_bytes, chunk_hex);
    return idx;
  };

  // Validate parse-level acceptance by confirming slice_formats ordering & JSON round-trip.
  const std::string ok_idx = make_index(false);
  auto parsed_idx = artifact::json::Parse(ok_idx);
  ASSERT_TRUE(parsed_idx.has_value()) << parsed_idx.error().reason;
  const std::string bad_idx = make_index(true);
  auto parsed_bad = artifact::json::Parse(bad_idx);
  ASSERT_TRUE(parsed_bad.has_value());

  // Build full on-disk v1 artifact for Artifact::Open!
  auto write_and_open = [&](std::string_view idx_json) {
    const auto dir_root = std::filesystem::temp_directory_path() / "llmp_het_artifact_test";
    std::filesystem::remove_all(dir_root);
    std::filesystem::create_directories(dir_root);

    // Build exact safetensors shard header matching Artifact::Open's byte-for-byte rebuild.
    std::string raw_sh = std::format(
        "{{\"__metadata__\":{{\"format\":\"llmp-shard\",\"format_version\":\"1\"}},"
        "\"blk.0.down.s_row#0\":{{\"dtype\":\"F32\",\"shape\":[128],\"data_offsets\":[0,512]}},"
        "\"blk.0.gate.streams#0\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[512,{}]}},"
        "\"~pad.0\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[{},8192]}},"
        "\"blk.0.down.s_row#1\":{{\"dtype\":\"F32\",\"shape\":[128],\"data_offsets\":[8192,8704]}},"
        "\"blk.0.gate.streams#1\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[8704,{}]}},"
        "\"~pad.1\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[{},{}]}}}}",
        p0, 512 + p0, 8192 - (512 + p0), 512 + p0, p1, 8704 + p1, 12288 - (512 + p1), 8704 + p1,
        8192 + 12288);
    while ((8 + raw_sh.size()) % artifact::kFileAlignment != 0) raw_sh.push_back(' ');
    const std::uint64_t data_off = 8 + raw_sh.size();
    std::vector<std::byte> shard;
    AppendU64Le(shard, raw_sh.size());
    const auto* sp = reinterpret_cast<const std::byte*>(raw_sh.data());
    shard.insert(shard.end(), sp, sp + raw_sh.size());
    shard.resize(data_off + 8192 + 12288, std::byte{0});
    const std::string hdr_sha = Sha256Hex(std::span(shard).first(data_off));
    const std::string shard_sha = Sha256Hex(shard);
    const std::string chunk_sha0 = Sha256Hex(std::span(shard).subspan(data_off, 8192));
    const std::string chunk_sha1 = Sha256Hex(std::span(shard).subspan(data_off + 8192, 12288));

    std::string index = std::string(idx_json);
    const auto replace_all = [&](std::string_view from, std::string_view to) {
      std::size_t pos = 0;
      while ((pos = index.find(from, pos)) != std::string::npos) {
        index.replace(pos, from.size(), to);
        pos += to.size();
      }
    };
    const std::string zeros64(64, '0');
    // Update placeholder hashes and data_offset.
    const std::string old_doff = "\"data_offset\":256";
    replace_all(old_doff, std::format("\"data_offset\":{}", data_off));
    const auto p_chunk0 = index.find(zeros64);
    EXPECT_NE(p_chunk0, std::string::npos);
    index.replace(p_chunk0, 64, chunk_sha0);
    const auto p_chunk1 = index.find(zeros64);
    EXPECT_NE(p_chunk1, std::string::npos);
    index.replace(p_chunk1, 64, chunk_sha1);
    const auto p_hdr = index.find(zeros64);
    EXPECT_NE(p_hdr, std::string::npos);
    index.replace(p_hdr, 64, hdr_sha);

    const std::string idx_sha = Sha256Hex(index);
    const std::string manifest = std::format(
        "{{\"experimental\":true,\"files\":["
        "{{\"bytes\":{},\"path\":\"data/00000.safetensors\",\"role\":\"shard\",\"sha256\":\"{}\"}},"
        "{{\"bytes\":{},\"path\":\"index.json\",\"role\":\"index\",\"sha256\":\"{}\"}}],"
        "\"format\":\"llmp-artifact\",\"format_version\":1,"
        "\"importer\":{{\"build\":\"test\",\"name\":\"llmp-import\",\"options_sha256\":\"{}\","
        "\"version\":\"1\"}},"
        "\"layout\":{{\"byte_order\":\"little\",\"chunk_bytes\":{},\"container\":\"safetensors\","
        "\"file_alignment\":{},\"member_alignment\":{},\"profile\":\"spark\",\"profile_version\":1}"
        "},"
        "\"model\":{{\"architecture\":\"qwen4_moe\",\"container\":\"fitq\",\"expert_count\":2}},"
        "\"source\":[{{\"bytes\":16,\"name\":\"model.fitq\",\"sha256\":\"{}\"}}],"
        "\"transformations\":[{{\"count\":2,\"kind\":\"expert-slice\","
        "\"tensor\":\"blk.0.down.s_row\"}},{{\"count\":2,\"kind\":\"expert-slice\","
        "\"tensor\":\"blk.0.gate.streams\"}}]}}\n",
        shard.size(), shard_sha, index.size(), idx_sha, std::string(64, '1'), artifact::kChunkBytes,
        artifact::kFileAlignment, artifact::kMemberAlignment, std::string(64, '2'));
    auto mdoc = artifact::json::Parse(manifest);
    EXPECT_TRUE(mdoc.has_value());
    const auto id = artifact::StableId(mdoc->root());
    EXPECT_TRUE(id.has_value());
    const std::string content = artifact::ContentDigestHex(mdoc->root());

    const auto art_dir = dir_root / *id;
    WriteBytes(art_dir / "data/00000.safetensors", shard);
    WriteText(art_dir / "index.json", index);
    WriteText(art_dir / "manifest.json", manifest);
    WriteText(art_dir / "content.sha256", artifact::ContentRecord(content));
    auto res = artifact::Artifact::Open(art_dir);
    return res;
  };

  auto opened = write_and_open(ok_idx);
  ASSERT_TRUE(opened.has_value()) << opened.error().reason;
  ASSERT_EQ(opened->expert_arrays().size(), 2U);
  EXPECT_FALSE(opened->expert_arrays()[0].is_heterogeneous());
  const auto& ea = opened->expert_arrays()[1];
  EXPECT_TRUE(ea.is_heterogeneous());
  EXPECT_EQ(ea.slice_bytes_at(0).value(), p0);
  EXPECT_EQ(ea.slice_bytes_at(1).value(), p1);
  EXPECT_EQ(ea.slice_format_at(0).params.fitq_code, FitqCode::kFq3p5);
  EXPECT_EQ(ea.slice_format_at(1).params.fitq_code, FitqCode::kFq4p5);
  auto pl0 = opened->SlicePlacement(1, 0);
  auto pl1 = opened->SlicePlacement(1, 1);
  ASSERT_TRUE(pl0.has_value());
  ASSERT_TRUE(pl1.has_value());
  EXPECT_EQ(pl0->bytes.value(), p0);
  EXPECT_EQ(pl1->bytes.value(), p1);

  auto rejected = write_and_open(bad_idx);
  EXPECT_FALSE(rejected.has_value());
  std::filesystem::remove_all(std::filesystem::temp_directory_path() / "llmp_het_artifact_test");
}

TEST(FitqNasCheckTest, RealCheckpointsWhenMounted) {
  const std::filesystem::path d4 =
      "/mnt/llm/checkpoints/hf/wrldsuksgo2mars/"
      "Qwen4-35B-A3B-FITQ2-4bpw@934a62a77cf777bbd188627cc8dd37e91f8d76dd";
  if (!std::filesystem::exists(d4 / "fitq_manifest.json")) {
    GTEST_SKIP() << "NAS FITQ 2.0 checkpoint not mounted";
  }
  const std::array<std::filesystem::path, 3> dirs = {
      d4,
      "/mnt/llm/checkpoints/hf/wrldsuksgo2mars/"
      "Qwen4-35B-A3B-FITQ2-3bpw@06976b6ed0be5b9a54859c7e531f2021cedb2d4c",
      "/mnt/llm/checkpoints/hf/wrldsuksgo2mars/"
      "Qwen4-35B-A3B-FITQ2-K3.5@7d4ab381d9967bb8944490ca83b31b3d14d2faa7",
  };
  for (const auto& d : dirs) {
    std::ifstream in(d / "fitq_manifest.json", std::ios::binary);
    ASSERT_TRUE(in.is_open()) << d;
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto ok = import::VerifyFitq2Manifest(text);
    EXPECT_TRUE(ok.has_value()) << d << ": " << ok.error().reason;
  }

  // Real FITQ 1.0 drafter header read.
  const std::filesystem::path drafter =
      "/mnt/llm/checkpoints/hf/peasantsmith/"
      "Qwen4-35B-A3B-FITQ@29ddf3cab7e63a905d47d64c5e72ac31d9f0b845/"
      "Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq";
  if (std::filesystem::exists(drafter)) {
    auto dr = import::ReadFitq(drafter);
    ASSERT_TRUE(dr.has_value()) << dr.error().reason;
    EXPECT_EQ(dr->container, "fitq");
    EXPECT_EQ(dr->architecture, "qwen3");
    AssertMetadataSortedAndSearchable(*dr);
  }

  // Decode one real tile of each archived FITQ 2.0 code (fq2p5, fq3p5, fq4p5, fq6)
  // directly from the NAS safetensors shards and verify q_max & finite weights.
  auto check_real_tile = [](const std::filesystem::path& shard_path, std::string_view tensor_name,
                            FitqCode code, std::uint32_t unit_bits, float exp_mean) {
    std::ifstream f(shard_path, std::ios::binary);
    ASSERT_TRUE(f.is_open()) << shard_path;
    std::uint64_t shlen = 0;
    f.read(reinterpret_cast<char*>(&shlen), 8);
    std::string sh_text(static_cast<std::size_t>(shlen), '\0');
    f.read(sh_text.data(), static_cast<std::streamsize>(shlen));
    auto sh_doc = base::json::Parse(sh_text);
    ASSERT_TRUE(sh_doc.has_value());
    const auto st_ent = sh_doc->root().find(std::string(tensor_name) + ".streams");
    const auto sr_ent = sh_doc->root().find(std::string(tensor_name) + ".s_row");
    ASSERT_TRUE(st_ent && sr_ent);
    const std::uint64_t st_off = 8 + shlen + *st_ent->find("data_offsets")->at(0).uint64();
    const std::uint64_t sr_off = 8 + shlen + *sr_ent->find("data_offsets")->at(0).uint64();
    const auto* info = format::FitqCodeInfoOf(code);
    std::vector<std::uint32_t> words(info->words_per_tile);
    f.seekg(static_cast<std::streamoff>(st_off));
    f.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(words.size() * 4));
    float sr0 = 0.0f;
    f.seekg(static_cast<std::streamoff>(sr_off));
    f.read(reinterpret_cast<char*>(&sr0), 4);
    std::array<std::uint8_t, 256> q{};
    ASSERT_TRUE(ref::DecodeTile(code, words, q));
    double sum = 0.0;
    for (std::uint8_t v : q) {
      EXPECT_LE(v, info->q_max);
      sum += v;
      EXPECT_TRUE(
          std::isfinite(ref::PackedWeight(*info, v, format::FitqUnitFromBits(unit_bits), sr0)));
    }
    EXPECT_NEAR(sum / 256.0, exp_mean, 4.0) << tensor_name;
  };
  check_real_tile(
      "/mnt/llm/checkpoints/hf/wrldsuksgo2mars/"
      "Qwen4-35B-A3B-FITQ2-3bpw@06976b6ed0be5b9a54859c7e531f2021cedb2d4c/"
      "model-00002-of-00010.safetensors",
      "model.language_model.layers.0.mlp.experts.0.gate_proj.weight", FitqCode::kFq2p5, 0x3E05617AU,
      22.5f);
  check_real_tile(d4 / "model-00002-of-00011.safetensors",
                  "model.language_model.layers.0.mlp.experts.0.gate_proj.weight", FitqCode::kFq3p5,
                  0x3E14F4B8U, 21.0f);
  check_real_tile(d4 / "model-00002-of-00011.safetensors",
                  "model.language_model.layers.0.mlp.experts.0.down_proj.weight", FitqCode::kFq4p5,
                  0x3DFCE181U, 28.5f);
  check_real_tile(d4 / "model-00001-of-00011.safetensors", "lm_head.weight", FitqCode::kFq6,
                  0x3D116618U, 120.0f);
}

TEST(FitqNasCheckTest, RealCheckpointsNormalizeWhenMounted) {
  const std::filesystem::path hf = "/mnt/llm/checkpoints/hf";
  if (!std::filesystem::exists(hf)) {
    GTEST_SKIP() << "NAS /mnt/llm/checkpoints/hf not mounted";
  }

  auto normalize_ckpt =
      [](import::Checkpoint ckpt, const std::string& label,
         const import::NormalizationTarget* target = nullptr,
         import::NormalizeOptions opts = {}) -> std::optional<import::NormalizedPlan> {
    import::NormalizeBoundOptions bopts{.component = opts.component};
    auto bound = import::NormalizationBound(ckpt, bopts);
    EXPECT_TRUE(bound.has_value()) << label << " bound failed: " << bound.error().reason;
    if (!bound) return std::nullopt;
    auto plan = import::Normalize(std::move(ckpt), {bound->metadata_bytes, bound->work_units},
                                  target, std::move(opts));
    EXPECT_TRUE(plan.has_value()) << label << " normalize failed: " << plan.error().reason;
    if (!plan) return std::nullopt;
    auto placement = import::publication_detail::InspectPlacement(*plan, std::uint64_t{8} << 30U);
    EXPECT_TRUE(placement.has_value())
        << label << " placement failed: " << placement.error().reason;
    return std::move(*plan);
  };

  auto check_a8_blk = [](const import::NormalizedPlan& plan, std::uint16_t expected_blk,
                         const std::string& label) {
    std::size_t fitq_tiles = 0;
    for (const auto& t : plan.source().tensors) {
      if (t.format.encoding == Encoding::kFitqTrellis && t.format.layout == Layout::kFitqTiles &&
          t.format.params.rot_in > 1 && !t.format.params.fitq_a16_only) {
        ++fitq_tiles;
        EXPECT_EQ(t.format.params.fitq_a8_block_size, expected_blk) << label << ": " << t.name;
      }
    }
    EXPECT_GT(fitq_tiles, 0U) << label << " had no rotated A8 FITQ tile tensors";
  };

  // 1. FITQ 1.0 Qwen4-35B-A3B (+ DFlash2 composed & MTP if present)
  const std::filesystem::path qwen4_v1 =
      hf /
      "peasantsmith/Qwen4-35B-A3B-FITQ@29ddf3cab7e63a905d47d64c5e72ac31d9f0b845/"
      "Qwen4-35B-A3B-FITQ-4.0bpw/model.fitq";
  std::optional<import::NormalizedPlan> qwen4_plan;
  if (std::filesystem::exists(qwen4_v1)) {
    auto ckpt = import::ReadFitq(qwen4_v1);
    ASSERT_TRUE(ckpt.has_value()) << ckpt.error().reason;
    // Check if MTP tensors exist in this checkpoint before attempting MTP extraction.
    const bool has_mtp = std::ranges::any_of(
        ckpt->tensors, [](const auto& t) { return t.name.find("mtp.") != std::string::npos; });
    auto ckpt_mtp = has_mtp ? std::optional<import::Checkpoint>(*ckpt) : std::nullopt;
    qwen4_plan = normalize_ckpt(std::move(*ckpt), "qwen4-fitq1");
    if (qwen4_plan) check_a8_blk(*qwen4_plan, 0, "qwen4-fitq1");

    if (ckpt_mtp && qwen4_plan) {
      import::NormalizationTarget tgt{
          .mapping = spec::FindMapping(qwen4_plan->canonical().architecture,
                                       qwen4_plan->canonical().container),
          .model = qwen4_plan->spec(),
          .source = qwen4_plan->canonical()};
      auto mtp_plan =
          normalize_ckpt(std::move(*ckpt_mtp), "qwen4-fitq1-mtp", &tgt, {.component = "mtp"});
      if (mtp_plan) check_a8_blk(*mtp_plan, 0, "qwen4-fitq1-mtp");
    }
  } else {
    ADD_FAILURE() << "Missing expected NAS checkpoint: " << qwen4_v1;
  }

  // 2. FITQ 1.0 DFlash2 drafter
  const std::filesystem::path dflash2 =
      hf /
      "peasantsmith/Qwen4-35B-A3B-FITQ@29ddf3cab7e63a905d47d64c5e72ac31d9f0b845/"
      "Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq";
  if (std::filesystem::exists(dflash2)) {
    auto ckpt = import::ReadFitq(dflash2);
    ASSERT_TRUE(ckpt.has_value()) << ckpt.error().reason;
    std::optional<import::NormalizationTarget> tgt;
    if (qwen4_plan) {
      tgt.emplace(import::NormalizationTarget{
          .mapping = spec::FindMapping(qwen4_plan->canonical().architecture,
                                       qwen4_plan->canonical().container),
          .model = qwen4_plan->spec(),
          .source = qwen4_plan->canonical()});
    }
    auto df_plan = normalize_ckpt(std::move(*ckpt), "dflash2-fitq1", tgt ? &*tgt : nullptr,
                                  {.component = "dflash2"});
    if (df_plan) {
      EXPECT_GT(df_plan->source().tensors.size(), 0U);
    }
  } else {
    ADD_FAILURE() << "Missing expected NAS checkpoint: " << dflash2;
  }

  // 3. FITQ 1.0 Qwen3.8-Flash-Next (+ MTP if present)
  const std::filesystem::path qwen38_v1 = hf /
                                          "karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2@"
                                          "2fbd974856d55cfc55bb94e1c61b958dbca27b9a/model.fitq";
  if (std::filesystem::exists(qwen38_v1)) {
    auto ckpt = import::ReadFitq(qwen38_v1);
    ASSERT_TRUE(ckpt.has_value()) << ckpt.error().reason;
    const bool has_mtp = std::ranges::any_of(
        ckpt->tensors, [](const auto& t) { return t.name.find("mtp.") != std::string::npos; });
    auto ckpt_mtp = has_mtp ? std::optional<import::Checkpoint>(*ckpt) : std::nullopt;
    auto q38_plan = normalize_ckpt(std::move(*ckpt), "qwen38-fitq1");
    if (q38_plan) check_a8_blk(*q38_plan, 0, "qwen38-fitq1");
    if (ckpt_mtp && q38_plan) {
      import::NormalizationTarget tgt{
          .mapping = spec::FindMapping(q38_plan->canonical().architecture,
                                       q38_plan->canonical().container),
          .model = q38_plan->spec(),
          .source = q38_plan->canonical()};
      auto mtp_plan =
          normalize_ckpt(std::move(*ckpt_mtp), "qwen38-fitq1-mtp", &tgt, {.component = "mtp"});
      if (mtp_plan) check_a8_blk(*mtp_plan, 0, "qwen38-fitq1-mtp");
    }
  } else {
    ADD_FAILURE() << "Missing expected NAS checkpoint: " << qwen38_v1;
  }

  // 4. FITQ 2.0 Qwen4-35B-A3B {4bpw, 3bpw, K3.5}
  const std::array<std::pair<const char*, std::filesystem::path>, 3> v2_dirs = {{
      {"qwen4-fitq2-4bpw",
       hf / "wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-4bpw@934a62a77cf777bbd188627cc8dd37e91f8d76dd"},
      {"qwen4-fitq2-3bpw",
       hf / "wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-3bpw@06976b6ed0be5b9a54859c7e531f2021cedb2d4c"},
      {"qwen4-fitq2-k3.5",
       hf / "wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3.5@7d4ab381d9967bb8944490ca83b31b3d14d2faa7"},
  }};
  for (const auto& [label, dir] : v2_dirs) {
    ASSERT_TRUE(std::filesystem::exists(dir / "fitq_manifest.json")) << label << ": " << dir;
    auto ckpt = import::ReadFitq2(dir);
    ASSERT_TRUE(ckpt.has_value()) << label << ": " << ckpt.error().reason;
    auto plan = normalize_ckpt(std::move(*ckpt), label);
    if (plan) check_a8_blk(*plan, 128, label);
  }
}

}  // namespace
