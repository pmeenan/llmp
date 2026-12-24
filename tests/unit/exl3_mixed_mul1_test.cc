// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Unit tests for Pre-M4 Stream E Chunk E4:
//   - EXL3 mul1 1-bit (K2=2, k_bits=1, half_bit=false) format validation,
//     format JSON round-trip, circular tile wraparound extraction, and CPU
//     reference decoding against independent Exl3CodebookValue(kMul1, state).
//   - Host GEMV variant & tuning registration for Variant{1, kMul1, false},
//     plus CheckMoeCoopMixed and CheckMoeFusedMixed validation.
//   - Tight-headroom single-Spark step-row cap (`runtime::SelectStepRowsCap`)
//     keeping `kUncountedMargin = 6.0 GiB` intact.
//   - Mounted-NAS check: Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark
//     reads, resolves only the 4 external Engram embed tensors, decodes real
//     routed-00.safetensors K2=2 mul1 trellis weights, normalizes with C2
//     heterogeneous ExpertArray, and passes InspectPlacement within the
//     121.70 GiB single-Spark memory budget.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "artifact/artifact.h"
#include "artifact/format_json.h"
#include "artifact/json.h"
#include "base/sha256.h"
#include "components/step.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "import/normalize.h"
#include "import/reader.h"
#include "import/readers/exl3.h"
#include "import/writer.h"
#include "kernels/exl3/packed_tuning.h"
#include "kernels/exl3/validate.h"
#include "kernels/reference/decode.h"
#include "kernels/reference/decode_exl3.h"
#include "runtime/llm_policy.h"
#include "runtime/memory_guard.h"
#include "runtime/memory_policy.h"

namespace llmp {
namespace {

using format::Codebook;
using format::Encoding;
using format::Layout;
using format::PartRole;
using format::TensorFormat;
namespace exl3 = kernels::exl3;
namespace ref = kernels::reference;

std::uint16_t FloatToF16(float x) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  const std::uint32_t sign = (bits >> 16U) & 0x8000U;
  std::int32_t exp = static_cast<std::int32_t>((bits >> 23U) & 0xFFU) - 127 + 15;
  std::uint32_t mant = bits & 0x7FFFFFU;
  if (exp <= 0) {
    if (exp < -10) return static_cast<std::uint16_t>(sign);
    mant = (mant | 0x800000U) >> static_cast<std::uint32_t>(1 - exp);
    return static_cast<std::uint16_t>(sign | ((mant + 0x1000U) >> 13U));
  }
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00U);
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10U) |
                                    ((mant + 0x1000U) >> 13U));
}

// Independent circular MSB-first 1-bit trellis state extractor matching
// ExLlamaV3's dq8_aligned_1bit across all 256 tile positions (including wraparound).
std::uint16_t IndependentState1Bit(const std::array<std::uint32_t, 8>& words, std::uint32_t t) {
  const std::uint32_t b0 = (t + 1U + 256U - 16U);  // start bit in circular 256-bit stream
  std::uint16_t state = 0;
  for (std::uint32_t k = 0; k < 16U; ++k) {
    const std::uint32_t bi = (b0 + k) % 256U;
    const std::uint32_t w = words[bi / 32U];
    const std::uint32_t bit = (w >> (31U - (bi % 32U))) & 1U;
    state = static_cast<std::uint16_t>((static_cast<std::uint32_t>(state) << 1U) | bit);
  }
  return state;
}

TEST(Exl3MixedMul1Test, Mul1OneBitTileWraparoundMatchesExactFormula) {
  std::mt19937 rng(0xE410B17U);
  std::array<std::uint32_t, 8> words{};
  for (auto& w : words) w = static_cast<std::uint32_t>(rng());
  // Set distinctive boundary bits in word[7] and word[0] to stress lane 0..3 / 28..31 wraparound.
  words[7] = (words[7] & 0xFFFF0000U) | 0xA55AU;
  words[0] = (words[0] & 0x0000FFFFU) | 0xC33C0000U;

  // Tile 0 occupies a 128x128 matrix (only top-left 16x16 tile populated).
  constexpr std::uint64_t kDim = 128;
  constexpr std::uint64_t kTiles = (kDim / 16U) * (kDim / 16U);
  std::vector<std::byte> trellis(kTiles * 32U);
  std::memcpy(trellis.data(), words.data(), sizeof(words));

  const TensorFormat fmt{
      .encoding = Encoding::kExl3Trellis,
      .params = {.k_bits = 1, .codebook = Codebook::kMul1, .half_bit = false},
      .layout = Layout::kExl3Tiles,
      .shape = {.ne = {kDim, kDim, 1, 1}, .rank = 2},
  };
  ASSERT_TRUE(format::Validate(fmt).has_value());
  const auto parts = format::PartsOf(fmt);
  ASSERT_TRUE(parts.has_value());
  EXPECT_EQ(parts->Find(PartRole::kCodes)->bytes, trellis.size());
  EXPECT_EQ(parts->Find(PartRole::kInputSigns)->bytes, kDim * 2U);
  EXPECT_EQ(parts->Find(PartRole::kOutputSigns)->bytes, kDim * 2U);
  EXPECT_EQ(parts->Find(PartRole::kCodebookMarker)->bytes, 4U);

  std::vector<std::uint16_t> rotated(kDim * kDim);
  ref::exl3::Matrix mat{.codes = trellis};
  ref::exl3::Rotated(fmt, mat, 0, kDim, rotated);

  // Verify every single one of the 256 codebook values from tile (0, 0) appears
  // in the rotated output at ExLlamaV3's reconstruct_tile placement.
  std::array<std::uint16_t, 256> expected_vals{};
  for (std::uint32_t t = 0; t < 256U; ++t) {
    expected_vals[t] = ref::Exl3CodebookValue(Codebook::kMul1, IndependentState1Bit(words, t));
  }
  std::array<std::uint16_t, 256> got_vals{};
  for (int lane = 0; lane < 32; ++lane) {
    if ((lane & 4) != 0) continue;
    for (int reg = 0; reg < 4; ++reg) {
      for (int high = 0; high < 2; ++high) {
        const int row = ((lane % 4) * 2) + ((reg % 2) * 8) + high;
        const int pair = (lane / 8) + ((reg / 2) * 4);
        const int pos = (8 * lane) + (2 * reg) + high;
        got_vals[static_cast<std::size_t>(pos)] =
            rotated[(static_cast<std::size_t>(row) * kDim) + static_cast<std::size_t>(2 * pair)];
        got_vals[static_cast<std::size_t>(pos) + 32U] =
            rotated[(static_cast<std::size_t>(row) * kDim) +
                    static_cast<std::size_t>(2 * pair + 1)];
      }
    }
  }
  for (std::size_t t = 0; t < 256U; ++t) {
    EXPECT_EQ(got_vals[t], expected_vals[t]) << "mismatch at tile position t=" << t;
  }

  // Verify original-basis decode Rows() is finite and non-trivial.
  std::vector<std::uint16_t> suh(kDim, FloatToF16(1.0F));
  std::vector<std::uint16_t> svh(kDim, FloatToF16(1.0F));
  mat.suh = std::as_bytes(std::span(suh));
  mat.svh = std::as_bytes(std::span(svh));
  std::vector<float> rows(16U * kDim);
  ref::exl3::Rows(fmt, mat, 0, 16, rows);
  bool any_nonzero = false;
  for (const float v : rows) {
    ASSERT_TRUE(std::isfinite(v));
    if (v != 0.0F) any_nonzero = true;
  }
  EXPECT_TRUE(any_nonzero);
}

TEST(Exl3MixedMul1Test, FormatJsonRoundTripAndGemvValidation) {
  const TensorFormat fmt{
      .encoding = Encoding::kExl3Trellis,
      .params = {.k_bits = 1, .codebook = Codebook::kMul1, .half_bit = false},
      .layout = Layout::kExl3Tiles,
      .shape = {.ne = {5120, 2304, 1, 1}, .rank = 2},
  };
  std::string encoded;
  artifact::AppendFormatJson(fmt, encoded);
  auto parsed = artifact::json::Parse(encoded);
  ASSERT_TRUE(parsed.has_value());
  auto decoded = artifact::ParseFormat(parsed->root());
  ASSERT_TRUE(decoded.has_value()) << decoded.error().reason;
  EXPECT_EQ(*decoded, fmt);

  EXPECT_TRUE(exl3::RateCompiled(Codebook::kMul1, 1, false));
  EXPECT_TRUE(exl3::GemvRateCompiled(Codebook::kMul1, 1, false));
  EXPECT_FALSE(exl3::GemvRateCompiled(Codebook::kMcg, 1, false));
  EXPECT_FALSE(exl3::GemvRateCompiled(Codebook::k3Inst, 1, false));

  // Mid-sized non-5120x5120 mul1 shapes (2304x5120, 4096x4096, 5120x2304)
  // drop to 16-row packed GEMM where gemm3 beats GEMV on GB10. Square 5120x5120
  // is excluded so it keeps wide GEMV where GEMV beats dispatched gemm3.
  EXPECT_FALSE(exl3::DeviceGemvPlan(/*arch=*/121U, Codebook::kMul1, /*rows=*/1,
                                    /*k=*/5120, /*n=*/2304, /*bits=*/1,
                                    /*narrow_coresident=*/96, /*wide_coresident=*/96,
                                    /*half_bit=*/false)
                   .has_value());
  EXPECT_FALSE(exl3::DeviceGemvPlan(/*arch=*/121U, Codebook::kMul1, 1, 2304, 5120, 2, 48, 80, true)
                   .has_value());
  EXPECT_FALSE(exl3::DeviceGemvPlan(/*arch=*/121U, Codebook::kMul1, 1, 4096, 4096, 2, 48, 64, false)
                   .has_value());
  EXPECT_TRUE(exl3::DeviceGemvPlan(/*arch=*/121U, Codebook::kMul1, 1, 5120, 5120, 1, 48, 80, true)
                  .has_value());
  EXPECT_TRUE(exl3::DeviceGemvPlan(/*arch=*/121U, Codebook::kMul1, 1, 5120, 5120, 3, 48, 80, false)
                  .has_value());
  EXPECT_TRUE(exl3::DeviceGemvPlan(/*arch=*/121U, Codebook::kMul1, 1, 21504, 5376, 2, 48, 96, false)
                  .has_value());

  // CheckMoeCoopMixed and CheckMoeFusedMixed validation.
  exl3::MoeCoopMixedOperands coop{};
  coop.experts = 8;
  coop.width = 5120;
  coop.hidden = 2304;
  coop.logical_width = 5120;
  coop.logical_hidden = 2304;
  coop.used = 6;
  coop.tokens = 4;
  coop.act = 6;  // swiglu_clamp
  coop.act_limit = 10.0F;
  coop.slots_max = 64;
  coop.ctr_bytes = 1U << 20U;
  std::uint64_t addr = 0x100000000ULL;
  auto next = [&]() {
    const std::uint64_t r = addr;
    addr += 0x10000000ULL;
    return r;
  };
  for (int j = 0; j < 3; ++j) {
    coop.trellis_ptrs[j] = next();
    coop.suh_ptrs[j] = next();
    coop.svh_ptrs[j] = next();
    coop.expert_k2[j] = next();
  }
  coop.x = next();
  coop.ids = next();
  coop.weights = next();
  coop.y = next();
  coop.had_g = next();
  coop.had_u = next();
  coop.gu_g = next();
  coop.gu_u = next();
  coop.act_out = next();
  coop.d_out = next();
  coop.ctr = next();
  // Host K2 spans are mandatory so invalid rates can never reach device kernels.
  EXPECT_FALSE(exl3::CheckMoeCoopMixed(coop).has_value());

  const std::vector<std::uint8_t> valid_g{2, 3, 4, 5, 6, 8, 10, 12};
  const std::vector<std::uint8_t> valid_u{3, 2, 5, 4, 6, 8, 10, 12};
  const std::vector<std::uint8_t> valid_d{2, 4, 6, 8, 14, 16, 7, 5};
  coop.expert_k2_host = {valid_g, valid_u, valid_d};
  EXPECT_TRUE(exl3::CheckMoeCoopMixed(coop).has_value());
  for (const std::uint8_t bad_k2 : std::array<std::uint8_t, 7>{0, 1, 9, 11, 13, 15, 17}) {
    auto bad_d = valid_d;
    bad_d[3] = bad_k2;
    coop.expert_k2_host = {valid_g, valid_u, bad_d};
    EXPECT_FALSE(exl3::CheckMoeCoopMixed(coop).has_value()) << "bad_k2=" << int{bad_k2};
  }
  coop.expert_k2_host = {valid_g, valid_u, valid_d};

  // Overlap refusal in MoeCoopMixed.
  const auto saved_had_u = coop.had_u;
  coop.had_u = coop.had_g;
  EXPECT_FALSE(exl3::CheckMoeCoopMixed(coop).has_value());
  coop.had_u = saved_had_u;

  coop.expert_k2[2] = 0;
  EXPECT_FALSE(exl3::CheckMoeCoopMixed(coop).has_value());

  exl3::MoeFusedMixedOperands fused{};
  fused.experts = 8;
  fused.width = 5120;
  fused.hidden = 2304;
  fused.logical_width = 5120;
  fused.logical_hidden = 2304;
  fused.used = 6;
  fused.tokens = 64;
  fused.act = 6;
  fused.act_limit = 10.0F;
  fused.prompt_item_cap = exl3::MoeFusedPromptItemCap(64, 6, 8);
  for (int j = 0; j < 3; ++j) fused.expert_k2[j] = next();
  fused.x = next();
  fused.count = next();
  fused.slot_base = next();
  fused.token_sorted = next();
  fused.weight_sorted = next();
  fused.tables = next();
  fused.prompt_xgu = next();
  fused.prompt_xd = next();
  fused.prompt_items = next();
  fused.prompt_waves = next();
  fused.prompt_counts = next();
  fused.y = next();
  // Host K2 spans are mandatory in PromptMoE too.
  EXPECT_FALSE(exl3::CheckMoeFusedMixed(fused).has_value());

  // PromptMoE requires equal g/u K2 per expert and valid rates.
  fused.expert_k2_host = {valid_g, valid_g, valid_d};
  EXPECT_TRUE(exl3::CheckMoeFusedMixed(fused).has_value());
  fused.expert_k2_host = {valid_g, valid_u, valid_d};
  EXPECT_FALSE(exl3::CheckMoeFusedMixed(fused).has_value());
  fused.expert_k2_host = {valid_g, valid_g, valid_d};

  // GridDim.y cap (65535) and alignment/overlap checks.
  const int saved_cap = fused.prompt_item_cap;
  fused.prompt_item_cap = 65536;
  EXPECT_FALSE(exl3::CheckMoeFusedMixed(fused).has_value());
  fused.prompt_item_cap = 1;
  EXPECT_FALSE(exl3::CheckMoeFusedMixed(fused).has_value());
  fused.prompt_item_cap = saved_cap;

  const auto saved_count = fused.count;
  fused.count = saved_count + 4U;
  EXPECT_FALSE(exl3::CheckMoeFusedMixed(fused).has_value());
  fused.count = saved_count;

  const auto saved_xd = fused.prompt_xd;
  fused.prompt_xd = fused.prompt_xgu;
  EXPECT_FALSE(exl3::CheckMoeFusedMixed(fused).has_value());
  fused.prompt_xd = saved_xd;
}

TEST(Exl3MixedMul1Test, SelectStepRowsCapBoundsHighWeightSingleSpark) {
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  // Uncounted margin MUST remain intact at 6.0 GiB.
  EXPECT_EQ(runtime::kUncountedMargin, 6U * kGiB);

  // Mia single-Spark: 107.571 GiB resident weights on 115.70 GiB budget.
  const auto mia_weights = static_cast<std::uint64_t>(107.571 * static_cast<double>(kGiB));
  const auto spark_budget = static_cast<std::uint64_t>(115.70 * static_cast<double>(kGiB));
  EXPECT_EQ(runtime::SelectStepRowsCap(4096U, mia_weights, spark_budget), 1024U);
  EXPECT_EQ(runtime::SelectStepRowsCap(0U, mia_weights, spark_budget), 1024U);
  EXPECT_EQ(runtime::SelectStepRowsCap(512U, mia_weights, spark_budget), 512U);

  // Normal budget (<= 85%): requested rows pass through unchanged.
  const auto normal_weights = static_cast<std::uint64_t>(80.0 * static_cast<double>(kGiB));
  EXPECT_EQ(runtime::SelectStepRowsCap(4096U, normal_weights, spark_budget), 4096U);
  EXPECT_EQ(runtime::SelectStepRowsCap(4096U, mia_weights, 0U), 4096U);

  // Paged/overflow model (weights > domain budget): MUST NOT be throttled.
  const auto paged_weights = static_cast<std::uint64_t>(40.0 * static_cast<double>(kGiB));
  const auto discrete_vram = static_cast<std::uint64_t>(14.0 * static_cast<double>(kGiB));
  EXPECT_EQ(runtime::SelectStepRowsCap(4096U, paged_weights, discrete_vram), 4096U);

  // Exact 85% and 100% boundaries.
  EXPECT_EQ(runtime::SelectStepRowsCap(4096U, 85U, 100U), 4096U);
  EXPECT_EQ(runtime::SelectStepRowsCap(4096U, 86U, 100U), 1024U);
  EXPECT_EQ(runtime::SelectStepRowsCap(4096U, 100U, 100U), 1024U);
  EXPECT_EQ(runtime::SelectStepRowsCap(4096U, 101U, 100U), 4096U);

  // Bidirectional vision media-span floor (e.g. Gemma 4 1120 rows at 90% budget).
  EXPECT_EQ(runtime::SelectStepRowsCap(4096U, 90U, 100U, 1120U), 1120U);
  EXPECT_EQ(runtime::SelectStepRowsCap(1120U, 90U, 100U, 1120U), 1120U);
  EXPECT_EQ(runtime::SelectStepRowsCap(4096U, 90U, 100U, 512U), 1024U);
}

TEST(Exl3MixedMul1Test, ExternalMxfp8EngramWriteArtifactRoundTrip) {
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() /
                       ("llmp_e4_ext_engram_" + std::to_string(std::mt19937{0xE47AB1EU}()));
  fs::remove_all(tmp);
  ASSERT_TRUE(fs::create_directories(tmp));

  // Create a real EXL3 checkpoint directory plus an external Engram shard
  // containing paired F8_E4M3 embed.weight [4, 64] and F8_E8M0 embed.scale [4, 2]
  // (block_size = 32), plus a local norm.weight.
  constexpr std::uint64_t kRows = 4;
  constexpr std::uint64_t kCols = 64;
  constexpr std::uint64_t kScales = kCols / 32U;
  std::vector<std::byte> w_bytes(kRows * kCols, std::byte{0x38});    // 1.0 in E4M3
  std::vector<std::byte> s_bytes(kRows * kScales, std::byte{0x7F});  // 1.0 in E8M0
  std::vector<std::byte> n_bytes(kCols * sizeof(float), std::byte{0});

  const fs::path ckpt_dir = tmp / "ckpt";
  const fs::path ext_dir = tmp / "ext";
  ASSERT_TRUE(fs::create_directories(ckpt_dir));
  ASSERT_TRUE(fs::create_directories(ext_dir));

  const std::string ext_hdr =
      R"({"layers.1.engram.embed.scale":{"dtype":"F8_E8M0","shape":[4,2],"data_offsets":[256,264]},"layers.1.engram.embed.weight":{"dtype":"F8_E4M3","shape":[4,64],"data_offsets":[0,256]}})";
  std::vector<std::byte> ext_file(8U + ext_hdr.size() + w_bytes.size() + s_bytes.size());
  const std::uint64_t ext_hdr_len = ext_hdr.size();
  std::memcpy(ext_file.data(), &ext_hdr_len, 8U);
  std::memcpy(ext_file.data() + 8U, ext_hdr.data(), ext_hdr.size());
  std::memcpy(ext_file.data() + 8U + ext_hdr.size(), w_bytes.data(), w_bytes.size());
  std::memcpy(ext_file.data() + 8U + ext_hdr.size() + w_bytes.size(), s_bytes.data(),
              s_bytes.size());
  const fs::path ext_path = ext_dir / "model-00047-of-00048.safetensors";
  {
    std::ofstream out(ext_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(ext_file.data()),
              static_cast<std::streamsize>(ext_file.size()));
  }
  const auto ext_sha = base::Sha256().Update(ext_file).Finish();

  const std::string loc_hdr =
      R"({"norm.weight":{"dtype":"F32","shape":[64],"data_offsets":[0,256]}})";
  std::vector<std::byte> loc_file(8U + loc_hdr.size() + n_bytes.size());
  const std::uint64_t loc_hdr_len = loc_hdr.size();
  std::memcpy(loc_file.data(), &loc_hdr_len, 8U);
  std::memcpy(loc_file.data() + 8U, loc_hdr.data(), loc_hdr.size());
  std::memcpy(loc_file.data() + 8U + loc_hdr.size(), n_bytes.data(), n_bytes.size());
  const fs::path loc_path = ckpt_dir / "model.safetensors";
  {
    std::ofstream out(loc_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(loc_file.data()),
              static_cast<std::streamsize>(loc_file.size()));
  }
  {
    std::ofstream out(ckpt_dir / "config.json");
    out << R"({"model_type":"deepseek_v41","quantization_config":{"quant_method":"exl3","codebook":"mul1"},)"
        << R"("engram_layer_ids":[1],"engram_num_embeddings":[11],"engram_max_ngram_size":2,)"
        << R"("engram_n_heads":1,"engram_vocab_size":10,"engram_pad_token_id":0,)"
        << R"("engram_compressed_vocab_size":2})";
  }
  {
    std::ofstream out(ckpt_dir / "external_engram.json");
    out << R"({"source":"test","weight_map":{"layers.1.engram.embed.weight":"model-00047-of-00048.safetensors","layers.1.engram.embed.scale":"model-00047-of-00048.safetensors"}})";
  }
  {
    std::ofstream out(ckpt_dir / "external_engram.sha256");
    out << base::ToHex(ext_sha) << "  model-00047-of-00048.safetensors\n";
  }

  const std::string ext_hex = base::ToHex(ext_sha);
  const std::array<import::ExternalShardPin, 1> pins = {{
      {.filename = "model-00047-of-00048.safetensors",
       .layer_id = 1,
       .bytes = ext_file.size(),
       .sha256_hex = ext_hex},
  }};
  // Missing engram-token-map.bin and tokenizer.json must fail closed.
  auto missing = import::ReadExl3(
      ckpt_dir, {.engram_path = ext_dir, .verify_external_sha256 = true, .engram_pins = pins});
  ASSERT_FALSE(missing.has_value());
  EXPECT_EQ(missing.error().rule, import::Rule::kConfig);

  // Supplying tokenizer.json with engram_pad_token_id=0 synthesizes the map cleanly.
  {
    std::ofstream out(ckpt_dir / "tokenizer.json");
    out << R"({"model":{"vocab":{"a":0,"b":1}}})";
  }
  auto ckpt = import::ReadExl3(
      ckpt_dir, {.engram_path = ext_dir, .verify_external_sha256 = true, .engram_pins = pins});
  ASSERT_TRUE(ckpt.has_value()) << ckpt.error().ToString();
  const auto* w_t = ckpt->FindTensor("layers.1.engram.embed.weight");
  const auto* s_t = ckpt->FindTensor("layers.1.engram.embed.scale");
  const auto* n_t = ckpt->FindTensor("norm.weight");
  ASSERT_NE(w_t, nullptr);
  ASSERT_NE(s_t, nullptr);
  ASSERT_NE(n_t, nullptr);
  EXPECT_TRUE(w_t->external_row_table);
  EXPECT_TRUE(s_t->external_row_table);
  EXPECT_EQ(w_t->format.encoding, Encoding::kMxfp8);
  EXPECT_EQ(w_t->part, PartRole::kCodes);
  EXPECT_EQ(s_t->format.encoding, Encoding::kMxfp8);
  EXPECT_EQ(s_t->part, PartRole::kBlockScales);

  // Build minimal ComponentPlan and verify WriteArtifact -> Artifact::Open round-trip.
  spec::Source canonical;
  spec::ModelSpec mspec;
  spec::Stage stage;
  stage.name = "text";
  stage.context = 64;
  stage.stream.width = kCols;
  stage.heads.final_norm = spec::ComponentRef{
      .kind = "norm.rms",
      .version = 1,
      .params = {{.name = "eps", .value = 1e-6}},
      .weights = {{.role = "weight", .tensor = "norm.weight", .part = PartRole::kData}},
  };
  stage.side.push_back(
      {.name = "engram_side_1",
       .source = {.kind = "side.ngram",
                  .version = 1,
                  .params = {{.name = "dead_cuts_media", .value = true},
                             {.name = "eos", .value = std::int64_t{0}},
                             {.name = "heads_per_ngram", .value = std::int64_t{2}},
                             {.name = "multipliers", .value = std::vector<std::int64_t>{1, 3}},
                             {.name = "ngram", .value = std::int64_t{2}},
                             {.name = "offsets", .value = std::vector<std::int64_t>{0, 2}},
                             {.name = "row", .value = static_cast<std::int64_t>(kCols)},
                             {.name = "vocab", .value = std::vector<std::int64_t>{2, 2}}},
                  .weights = {
                      {.role = "table",
                       .tensor = "layers.1.engram.embed.weight",
                       .part = PartRole::kCodes},
                      {.role = "table",
                       .tensor = "layers.1.engram.embed.scale",
                       .part = PartRole::kBlockScales},
                  }}});
  mspec.stages.push_back(std::move(stage));
  std::vector<import::CopyRoute> routes;
  std::vector<import::ComponentGroup> groups;
  const std::vector<const import::Tensor*> items = {n_t, w_t, s_t};
  for (std::size_t idx = 0; idx < items.size(); ++idx) {
    const auto* t = items[idx];
    const auto ti = static_cast<std::uint32_t>(t - ckpt->tensors.data());
    canonical.tensors.push_back(
        {.name = t->name, .format = t->format, .part = t->part, .experts = false});
    routes.push_back({.source_tensor = ti, .extent = t->extent});
    groups.push_back({.kind = idx == 0 ? import::ComponentGroup::Kind::kHead
                                       : import::ComponentGroup::Kind::kTable,
                      .layer = 0U});
  }
  const auto valid_spec =
      components::ValidateSpec(mspec, canonical.tensors, components::ValidationPurpose::kImport);
  ASSERT_TRUE(valid_spec.has_value()) << valid_spec.error();
  import::ComponentPlan cplan{.checkpoint = *ckpt,
                              .canonical = std::move(canonical),
                              .spec = std::move(mspec),
                              .routes = std::move(routes),
                              .payload_bytes = 256U + 256U + 8U,
                              .groups = std::move(groups),
                              .mapping_architecture = "e4_engram_roundtrip",
                              .mapping_version = 1};
  auto written = import::WriteArtifact(
      cplan, {.store = tmp / "store", .build = "test", .metadata_bytes = 512U << 20U});
  ASSERT_TRUE(written.has_value()) << written.error().ToString();
  auto opened = artifact::Artifact::Open(written->path);
  ASSERT_TRUE(opened.has_value()) << opened.error().ToString();
  ASSERT_EQ(opened->external_tables().size(), 1U);
  const auto& ext = opened->external_tables()[0];
  EXPECT_EQ(ext.name, "layers.1.engram.embed");
  EXPECT_EQ(ext.shard_filename, "model-00047-of-00048.safetensors");
  EXPECT_EQ(ext.file_sha256, ext_sha);
  EXPECT_EQ(ext.rows, kRows);
  EXPECT_EQ(ext.data_encoding, Encoding::kF8E4M3);
  EXPECT_EQ(ext.data_row_bytes, kCols);
  EXPECT_EQ(ext.scale_encoding, Encoding::kE8M0);
  EXPECT_EQ(ext.scale_row_bytes, kScales);
  EXPECT_EQ(ext.block_size, 32U);
  // External Engram tables must be shard-less: only the head norm lives in shard 0.
  EXPECT_EQ(opened->groups().size(), 1U);
  const auto w_res = opened->FindResource("layers.1.engram.embed.weight");
  const auto s_res = opened->FindResource("layers.1.engram.embed.scale");
  ASSERT_TRUE(w_res.has_value());
  ASSERT_TRUE(s_res.has_value());
  EXPECT_TRUE(opened->resources()[*w_res].is_external());
  EXPECT_EQ(opened->resources()[*w_res].external_table, 0U);
  EXPECT_EQ(opened->resources()[*w_res].external_part, artifact::ExternalTablePart::kData);
  EXPECT_EQ(opened->resources()[*w_res].group, artifact::Resource::kExternalGroup);
  EXPECT_TRUE(opened->resources()[*w_res].rows);
  EXPECT_TRUE(opened->resources()[*s_res].is_external());
  EXPECT_EQ(opened->resources()[*s_res].external_table, 0U);
  EXPECT_EQ(opened->resources()[*s_res].external_part, artifact::ExternalTablePart::kScales);
  EXPECT_EQ(opened->resources()[*s_res].group, artifact::Resource::kExternalGroup);
  EXPECT_TRUE(opened->resources()[*s_res].rows);
  EXPECT_FALSE(opened->ResourcePlacement(*w_res).has_value());
  EXPECT_FALSE(opened->RowChunks(*w_res, std::array<std::uint64_t, 1>{0}).has_value());
  fs::remove_all(tmp);
}

TEST(Exl3MixedMul1Test, MiaRealCheckpointReadNormalizeAndPlacement) {
  const std::filesystem::path mia_root =
      "/mnt/llm/checkpoints/hf/Mia-AiLab/"
      "DeepSeek-V4.1-Flash-1214-One-DGX-Spark@79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0";
  const std::filesystem::path official_root =
      "/mnt/llm/checkpoints/hf/deepseek-ai/"
      "DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522";
  if (!std::filesystem::exists(mia_root / "config.json") ||
      !std::filesystem::exists(official_root / "model-00047-of-00048.safetensors")) {
    GTEST_SKIP() << "Mia DeepSeek-V4.1-Flash-1214 EXL3 or external Engram archive absent";
  }

  import::ReadOptions opts{.archive_roots = {"/mnt/llm/checkpoints"}};
  auto ckpt = import::ReadCheckpoint(mia_root, opts);
  ASSERT_TRUE(ckpt.has_value()) << ckpt.error().ToString();
  EXPECT_EQ(ckpt->container, "exl3");

  // Verify external Engram attached ONLY the 4 embed.{weight,scale} tensors
  // (leaving Mia's local EXL3 wkv and BF16 q_weight/k_weight untouched).
  std::size_t ext_engram = 0;
  std::size_t local_engram_wkv = 0;
  std::size_t k2_2_count = 0;
  std::size_t k2_3_count = 0;
  std::size_t k2_4_count = 0;
  std::size_t k2_5_count = 0;
  const import::Tensor* sample_k1 = nullptr;
  for (const auto& t : ckpt->tensors) {
    if (t.name.ends_with(".engram.embed.weight") || t.name.ends_with(".engram.embed.scale")) {
      ++ext_engram;
    }
    if (t.name.ends_with(".engram.wkv.trellis")) {
      ++local_engram_wkv;
      EXPECT_EQ(t.format.encoding, Encoding::kExl3Trellis);
    }
    if (t.name.starts_with("layers.") && t.name.ends_with(".trellis")) {
      if (t.format.params.codebook == Codebook::kMul1) {
        const int k2 = (2 * t.format.params.k_bits) + (t.format.params.half_bit ? 1 : 0);
        if (k2 == 2) {
          ++k2_2_count;
          if (!sample_k1 && t.name.starts_with("layers.0.ffn.experts.")) sample_k1 = &t;
        } else if (k2 == 3) {
          ++k2_3_count;
        } else if (k2 == 4) {
          ++k2_4_count;
        } else if (k2 == 5) {
          ++k2_5_count;
        }
      }
    }
  }
  EXPECT_EQ(ext_engram, 4U);
  EXPECT_EQ(local_engram_wkv, 2U);
  EXPECT_EQ(k2_2_count, 9200U);
  EXPECT_EQ(k2_3_count, 26761U);
  EXPECT_EQ(k2_4_count, 6438U);
  EXPECT_EQ(k2_5_count, 3681U);

  // Decode one real K2=2 (mul1 1-bit) expert tile from routed-00.safetensors.
  ASSERT_NE(sample_k1, nullptr);
  {
    const auto& src_file = ckpt->files[sample_k1->extent.file];
    std::ifstream in(src_file.path, std::ios::binary);
    ASSERT_TRUE(in.good()) << src_file.path;
    std::vector<std::byte> buf(static_cast<std::size_t>(sample_k1->extent.bytes));
    in.seekg(static_cast<std::streamoff>(sample_k1->extent.offset));
    ASSERT_TRUE(
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size())));
    std::vector<std::uint16_t> decoded_k(sample_k1->format.shape.ne[0] * 16U);
    ref::exl3::Matrix mat{.codes = buf};
    ref::exl3::Rotated(sample_k1->format, mat, 0, 16U, decoded_k);
    bool nonzero = false;
    for (const std::uint16_t h : decoded_k) {
      if ((h & 0x7FFFU) != 0U) nonzero = true;
    }
    EXPECT_TRUE(nonzero);
  }

  auto bound = import::NormalizationBound(*ckpt);
  ASSERT_TRUE(bound.has_value()) << bound.error().ToString();
  import::NormalizationLimits limits{.metadata_bytes = bound->metadata_bytes * 4ULL,
                                     .work_units = bound->work_units * 4ULL};
  auto plan = import::Normalize(*ckpt, limits);
  if (!plan.has_value() && plan.error().kind == import::ItemKind::kTensor &&
      plan.error().item < ckpt->tensors.size()) {
    const auto& t = ckpt->tensors[plan.error().item];
    ADD_FAILURE() << "failing tensor[" << plan.error().item << "] name=" << t.name
                  << " part=" << static_cast<int>(t.part)
                  << " enc=" << static_cast<int>(t.format.encoding)
                  << " layout=" << static_cast<int>(t.format.layout);
  }
  ASSERT_TRUE(plan.has_value()) << plan.error().ToString();

  auto placement = import::publication_detail::InspectPlacement(*plan, std::uint64_t{8} << 30U);
  ASSERT_TRUE(placement.has_value()) << placement.error().ToString();

  // Verify C2 heterogeneous slice_formats were emitted for routed experts.
  std::size_t het_arrays = 0;
  for (const auto& out : plan->parts().outputs()) {
    if (!out.slice_formats.empty()) ++het_arrays;
  }
  EXPECT_GT(het_arrays, 0U);

  auto instances = components::InstancesOf(plan->spec(), 0);
  ASSERT_TRUE(instances.has_value()) << instances.error();
  EXPECT_EQ(instances->layers.size(), 40U);

  // Compute real non-table resident weight bytes from the normalized checkpoint
  // (excluding external Engram row-table tensors) and verify single-Spark
  // tight-headroom capping preserves kUncountedMargin = 6.0 GiB.
  std::uint64_t non_table_bytes = 0;
  for (const auto& t : ckpt->tensors) {
    if (t.external_row_table) continue;
    if (t.name.starts_with("vision.") || t.name.starts_with("aligner.")) continue;
    non_table_bytes += t.extent.bytes;
  }
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  constexpr std::uint64_t kSparkMemTotal = static_cast<std::uint64_t>(121.70 * kGiB);
  ASSERT_EQ(runtime::kUncountedMargin, 6U * kGiB);
  const std::uint64_t spark_budget = kSparkMemTotal - runtime::kUncountedMargin;
  EXPECT_GT(non_table_bytes, (spark_budget / 20U) * 17U);
  EXPECT_LE(non_table_bytes, spark_budget);
  EXPECT_EQ(runtime::SelectStepRowsCap(4096U, non_table_bytes, spark_budget), 1024U);
  // Paged overflow (> domain budget) must NOT be capped.
  EXPECT_EQ(runtime::SelectStepRowsCap(4096U, non_table_bytes, 14U * kGiB), 4096U);
}

}  // namespace
}  // namespace llmp
