// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/external_engram.h"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "artifact/artifact.h"
#include "artifact/engram_map.h"
#include "artifact/external_table.h"
#include "artifact/identity.h"
#include "artifact/json.h"
#include "artifact/verify.h"
#include "base/sha256.h"
#include "engine/ple_rows.h"
#include "import/archive_input.h"
#include "import/engram_token_map.h"
#include "import/external_engram.h"
#include "import/normalize.h"
#include "import/reader.h"
#include "providers/fake/fake_storage.h"
#include "spec/mappings/dsv4.h"

namespace {

namespace fs = std::filesystem;
using llmp::base::Sha256;
using llmp::base::ToHex;
using llmp::engine::DecodeE8M0;
using llmp::engine::DecodeFp8E4M3;
using llmp::engine::DequantizeFp8E8m0Row;
using llmp::engine::GatherAndDequantizeFp8E8m0Rows;
using llmp::engine::kPleBlock;
using llmp::engine::PlanPlePairedRows;
using llmp::engine::PlePairedTable;
using llmp::engine::ReadPlePairedRows;
using llmp::import::BuildExternalEngramSpecFromIndex;
using llmp::import::ExternalShardPin;
using llmp::import::IsEngramProjectionTensor;
using llmp::import::IsEngramTableTensor;
using llmp::import::IsEngramTensor;
using llmp::import::ParseExternalEngramManifest;
using llmp::import::ReadCheckpoint;
using llmp::import::ReadOptions;

struct TempDir {
  fs::path path;
  explicit TempDir(std::string_view tag) {
    path = fs::temp_directory_path() / std::format("llmp-e1-engram-{}-{}", tag, ::getpid());
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

struct TensorSpec {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::vector<std::byte> payload;
};

std::vector<std::byte> MakeSafetensors(const std::vector<TensorSpec>& tensors,
                                       std::uint64_t* out_data_offset = nullptr) {
  std::string hdr = "{";
  std::uint64_t offset = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    if (i > 0) hdr += ",";
    const auto& t = tensors[i];
    hdr += std::format("\"{}\":{{\"dtype\":\"{}\",\"shape\":[", t.name, t.dtype);
    for (std::size_t d = 0; d < t.shape.size(); ++d) {
      if (d > 0) hdr += ",";
      hdr += std::to_string(t.shape[d]);
    }
    hdr += std::format("],\"data_offsets\":[{},{}]}}", offset, offset + t.payload.size());
    offset += t.payload.size();
  }
  hdr += "}";
  if (out_data_offset != nullptr) *out_data_offset = 8 + hdr.size();
  std::vector<std::byte> out;
  out.reserve(8 + hdr.size() + offset);
  const std::uint64_t n = hdr.size();
  for (unsigned i = 0; i < 8; ++i) {
    out.push_back(static_cast<std::byte>((n >> (8U * i)) & 0xFFU));
  }
  for (char c : hdr) out.push_back(static_cast<std::byte>(c));
  for (const auto& t : tensors) {
    out.insert(out.end(), t.payload.begin(), t.payload.end());
  }
  return out;
}

void WriteBytes(const fs::path& p, const std::vector<std::byte>& data) {
  fs::create_directories(p.parent_path());
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  ASSERT_TRUE(f.is_open());
  f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
  ASSERT_TRUE(f.good());
}

void WriteText(const fs::path& p, std::string_view text) {
  fs::create_directories(p.parent_path());
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  ASSERT_TRUE(f.is_open());
  f.write(text.data(), static_cast<std::streamsize>(text.size()));
  ASSERT_TRUE(f.good());
}

std::vector<TensorSpec> MakeSyntheticEngramShardTensors(std::uint32_t layer_id,
                                                        std::uint64_t rows = 20,
                                                        std::uint8_t fill_seed = 1) {
  const std::string p = std::format("layers.{}.engram.", layer_id);
  std::vector<std::byte> embed_w(rows * 256);
  std::vector<std::byte> embed_s(rows * 8);
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t c = 0; c < 256; ++c) {
      // Valid finite E4M3 codes (0x38 = 1.0, 0x40 = 2.0, etc., avoid NaN 0x7F/0xFF).
      const std::uint8_t code = static_cast<std::uint8_t>(0x38U + ((r + c + fill_seed) % 8U));
      embed_w[(r * 256) + c] = static_cast<std::byte>(code);
    }
    for (std::uint64_t b = 0; b < 8; ++b) {
      // E8M0 exponents around 127 (scale = 0.5, 1.0, 2.0, 4.0).
      embed_s[(r * 8) + b] = static_cast<std::byte>(126U + ((r + b + fill_seed) % 4U));
    }
  }
  return {
      {p + "embed.weight", "F8_E4M3", {rows, 256}, std::move(embed_w)},
      {p + "embed.scale", "F8_E8M0", {rows, 8}, std::move(embed_s)},
      {p + "q_weight", "BF16", {4, 32}, std::vector<std::byte>(4 * 32 * 2, std::byte{0x01})},
      {p + "k_weight", "BF16", {4, 32}, std::vector<std::byte>(4 * 32 * 2, std::byte{0x02})},
      {p + "wkv.weight", "F8_E4M3", {64, 64}, std::vector<std::byte>(64 * 64, std::byte{0x38})},
      {p + "wkv.scale", "F8_E8M0", {2, 2}, std::vector<std::byte>(4, std::byte{127})},
  };
}

TEST(ExternalEngramTest, TensorClassificationAndManifestValidation) {
  EXPECT_TRUE(IsEngramTensor("layers.1.engram.embed.weight"));
  EXPECT_TRUE(IsEngramTableTensor("layers.1.engram.embed.weight"));
  EXPECT_TRUE(IsEngramTableTensor("layers.14.engram.embed.scale"));
  EXPECT_FALSE(IsEngramProjectionTensor("layers.1.engram.embed.weight"));
  EXPECT_TRUE(IsEngramProjectionTensor("layers.1.engram.q_weight"));
  EXPECT_TRUE(IsEngramProjectionTensor("layers.14.engram.wkv.weight"));
  EXPECT_FALSE(IsEngramTensor("layers.1.attn.wq_a.weight"));

  // Mia-style manifest: tables_only == true (only 4 embedding tensors).
  const std::string mia_json = R"({
    "source": "DeepSeek-V4.1-Flash-1214",
    "weight_map": {
      "layers.1.engram.embed.weight": "model-00047-of-00048.safetensors",
      "layers.1.engram.embed.scale": "model-00047-of-00048.safetensors",
      "layers.14.engram.embed.weight": "model-00048-of-00048.safetensors",
      "layers.14.engram.embed.scale": "model-00048-of-00048.safetensors"
    }
  })";
  auto mia = ParseExternalEngramManifest(mia_json, std::nullopt);
  ASSERT_TRUE(mia.has_value()) << mia.error().ToString();
  EXPECT_TRUE(mia->tables_only);
  EXPECT_EQ(mia->weight_map.size(), 4U);
  EXPECT_EQ(mia->shards.size(), 2U);

  // Tampered SHA-256 disagreeing with trusted pin must fail.
  const std::string bad_sha =
      "0000000000000000000000000000000000000000000000000000000000000000  "
      "model-00047-of-00048.safetensors\n"
      "56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead  "
      "model-00048-of-00048.safetensors\n";
  EXPECT_FALSE(ParseExternalEngramManifest(mia_json, bad_sha).has_value());

  // Path traversal in shard filename rejected.
  const std::string bad_path = R"({
    "weight_map": {"layers.1.engram.embed.weight": "../escape.safetensors"}
  })";
  EXPECT_FALSE(ParseExternalEngramManifest(bad_path, std::nullopt).has_value());

  // Non-engram tensor in external_engram.json rejected.
  const std::string bad_tensor = R"({
    "weight_map": {"layers.1.attn.wo_b.weight": "model-00047-of-00048.safetensors"}
  })";
  EXPECT_FALSE(ParseExternalEngramManifest(bad_tensor, std::nullopt).has_value());

  // TFQ-style index missing entries: ambiguous without pins/hints,
  // tables_only == false (includes projections) once pinned.
  std::map<std::string, std::string, std::less<>> tfq_missing = {
      {"layers.1.engram.embed.weight", "model-00047-of-00048.safetensors"},
      {"layers.1.engram.q_weight", "model-00047-of-00048.safetensors"},
  };
  EXPECT_FALSE(BuildExternalEngramSpecFromIndex(tfq_missing).has_value());
  auto tfq = BuildExternalEngramSpecFromIndex(tfq_missing, llmp::import::kDsv41_1214EngramShards);
  ASSERT_TRUE(tfq.has_value());
  EXPECT_FALSE(tfq->tables_only);
  auto tfq_1017 = BuildExternalEngramSpecFromIndex(tfq_missing, {}, nullptr,
                                                   "deepseek-ai/DeepSeek-V4.1-Flash-1017/");
  ASSERT_TRUE(tfq_1017.has_value());
  EXPECT_EQ(ToHex(*tfq_1017->shards.at("model-00047-of-00048.safetensors").sha256),
            "76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5");

  // Commit suffix containing `1017` never overrides `1214` repo name and never
  // disambiguates a neutral repo name; parent dir `1017` is ignored too.
  auto tfq_1214_commit = BuildExternalEngramSpecFromIndex(tfq_missing, {}, nullptr,
                                                          "DeepSeek-V4.1-Flash-1214@aa1017aa");
  ASSERT_TRUE(tfq_1214_commit.has_value());
  EXPECT_EQ(ToHex(*tfq_1214_commit->shards.at("model-00047-of-00048.safetensors").sha256),
            "d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf");
  EXPECT_FALSE(BuildExternalEngramSpecFromIndex(tfq_missing, {}, nullptr, "checkpoint@aa1017aa")
                   .has_value());
  EXPECT_FALSE(BuildExternalEngramSpecFromIndex(tfq_missing, {}, nullptr, "/mnt/1017/checkpoint/")
                   .has_value());

  // Authoritative `llmp-archive.json` non-present shard digests resolve
  // revision identity and reject conflicts with repo name or external_engram.sha256.
  TempDir arch_tmp("index_digest_disambig");
  const fs::path arch_ckpt = arch_tmp.path / "neutral";
  fs::create_directories(arch_ckpt);
  WriteText(arch_ckpt / "llmp-archive.json",
            R"({"format":"llmp-archive-checkpoint","format_version":1,"files":[)"
            R"({"path":"model-00047-of-00048.safetensors","present":false,)"
            R"("sha256":"76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5"}]})");
  const std::set<std::string, std::less<>> missing_set = {"model-00047-of-00048.safetensors"};
  auto digests = llmp::import::ReadDeclaredExternalShardDigests(arch_ckpt, missing_set);
  ASSERT_TRUE(digests.has_value()) << digests.error().ToString();
  auto from_arch = BuildExternalEngramSpecFromIndex(tfq_missing, {}, &*digests, "neutral");
  ASSERT_TRUE(from_arch.has_value()) << from_arch.error().ToString();
  EXPECT_EQ(ToHex(*from_arch->shards.at("model-00047-of-00048.safetensors").sha256),
            "76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5");
  // Conflicting repo name (1214 vs 1017 digest) MUST fail.
  EXPECT_FALSE(
      BuildExternalEngramSpecFromIndex(tfq_missing, {}, &*digests, "DeepSeek-V4.1-Flash-1214")
          .has_value());
  // Conflicting external_engram.sha256 vs llmp-archive.json MUST fail.
  WriteText(arch_ckpt / "external_engram.sha256",
            "d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf  "
            "model-00047-of-00048.safetensors\n");
  EXPECT_FALSE(llmp::import::ReadDeclaredExternalShardDigests(arch_ckpt, missing_set).has_value());
}

TEST(ExternalEngramTest, PairedRowsUseRealHeadBoundary) {
  // The first half has 3 rows and the second has 5. Rank 1 starts at
  // global row 3 even though the padded storage stride is 5.
  llmp::artifact::EngramMap map{
      .raw_vocab = 2,
      .compressed_vocab = 2,
      .order = 2,
      .heads = 2,
      .layers =
          {{.layer_id = 1, .rows = 8, .multipliers = {3, 5}, .primes = {3, 5}, .offsets = {0, 3}}},
      .lookup = {0, 1}};
  const std::array<std::int32_t, 2> history{1, 1};
  std::array<std::int32_t, 1> row{};
  ASSERT_TRUE(llmp::artifact::ComputePairedEngramRows(map, 1, history, 1, 0, row));
  EXPECT_EQ(row[0], 0);
  ASSERT_TRUE(llmp::artifact::ComputePairedEngramRows(map, 1, history, 1, 1, row));
  EXPECT_EQ(row[0], 1);
}

TEST(ExternalEngramTest, OnlyZeroCompressorApeMayBeIgnored) {
  TempDir tmp("ape");
  WriteText(tmp.path / "config.json", R"({"model_type":"deepseek_v41"})");
  for (const auto prefix : {"", "language_model."}) {
    const auto name = std::string(prefix) + "layers.1.attn.compressor.ape";
    for (const auto last : {std::byte{}, std::byte{1}}) {
      std::vector<std::byte> payload(4100);
      payload.back() = last;
      WriteBytes(tmp.path / "model.safetensors", MakeSafetensors({{name, "F32", {1025}, payload}}));
      auto input = ReadCheckpoint(tmp.path);
      ASSERT_TRUE(input) << input.error().ToString();
      const auto checked = llmp::import::normalization_detail::CheckCompressorApe(
          llmp::spec::mappings::Dsv41Mapping(), *input, 0);
      EXPECT_EQ(checked.has_value(), last == std::byte{}) << name;
      if (!checked) EXPECT_TRUE(checked.error().ToString().contains("nonzero compressor APE"));
    }
  }
}

TEST(ExternalEngramTest, TfqAndMiaAccountingAndRefusals) {
  TempDir tmp("accounting");
  const fs::path ext_dir = tmp.path / "base";
  const auto s47 = MakeSafetensors(MakeSyntheticEngramShardTensors(1, 20, 1));
  const auto s48 = MakeSafetensors(MakeSyntheticEngramShardTensors(14, 20, 5));
  WriteBytes(ext_dir / "model-00047-of-00048.safetensors", s47);
  WriteBytes(ext_dir / "model-00048-of-00048.safetensors", s48);

  const std::string hex47 = ToHex(Sha256().Update(s47).Finish());
  const std::string hex48 = ToHex(Sha256().Update(s48).Finish());
  const std::array<ExternalShardPin, 2> pins = {{
      {.filename = "model-00047-of-00048.safetensors",
       .layer_id = 1,
       .bytes = s47.size(),
       .sha256_hex = hex47},
      {.filename = "model-00048-of-00048.safetensors",
       .layer_id = 14,
       .bytes = s48.size(),
       .sha256_hex = hex48},
  }};

  const std::string synth_cfg =
      R"({"model_type":"deepseek_v41","engram_layer_ids":[1,14],"engram_num_embeddings":[11,13],)"
      R"("engram_max_ngram_size":2,"engram_n_heads":1,"engram_vocab_size":10,)"
      R"("engram_pad_token_id":0,"engram_compressed_vocab_size":2})";
  const std::string synth_tok = R"({"model":{"vocab":{"a":0,"b":1}}})";

  // 1. TFQ-style checkpoint: index references all 12 external tensors.
  const fs::path tfq_dir = tmp.path / "tfq";
  WriteText(tfq_dir / "config.json", synth_cfg);
  WriteText(tfq_dir / "tokenizer.json", synth_tok);
  const auto local_tfq =
      MakeSafetensors({{"norm.weight", "BF16", {32}, std::vector<std::byte>(64, std::byte{0})}});
  WriteBytes(tfq_dir / "nonmoe-00001-of-00001.safetensors", local_tfq);
  WriteText(tfq_dir / "model.safetensors.index.json", R"({
    "metadata": {},
    "weight_map": {
      "norm.weight": "nonmoe-00001-of-00001.safetensors",
      "layers.1.engram.embed.weight": "model-00047-of-00048.safetensors",
      "layers.1.engram.embed.scale": "model-00047-of-00048.safetensors",
      "layers.1.engram.q_weight": "model-00047-of-00048.safetensors",
      "layers.1.engram.k_weight": "model-00047-of-00048.safetensors",
      "layers.1.engram.wkv.weight": "model-00047-of-00048.safetensors",
      "layers.1.engram.wkv.scale": "model-00047-of-00048.safetensors",
      "layers.14.engram.embed.weight": "model-00048-of-00048.safetensors",
      "layers.14.engram.embed.scale": "model-00048-of-00048.safetensors",
      "layers.14.engram.q_weight": "model-00048-of-00048.safetensors",
      "layers.14.engram.k_weight": "model-00048-of-00048.safetensors",
      "layers.14.engram.wkv.weight": "model-00048-of-00048.safetensors",
      "layers.14.engram.wkv.scale": "model-00048-of-00048.safetensors"
    }
  })");

  auto tfq_ckpt = ReadCheckpoint(
      tfq_dir,
      ReadOptions{.engram_path = ext_dir, .verify_external_sha256 = true, .engram_pins = pins});
  ASSERT_TRUE(tfq_ckpt.has_value()) << tfq_ckpt.error().ToString();
  EXPECT_EQ(tfq_ckpt->tensors.size(), 13U);  // 1 local + 12 external
  std::size_t ext_tables = 0;
  std::size_t ext_projs = 0;
  for (const auto& t : tfq_ckpt->tensors) {
    if (t.external_row_table) ++ext_tables;
    if (IsEngramProjectionTensor(t.name)) ++ext_projs;
  }
  EXPECT_EQ(ext_tables, 4U);
  EXPECT_EQ(ext_projs, 8U);

  // 2. Mia-style checkpoint: local projections + external_engram.json tables only.
  const fs::path mia_dir = tmp.path / "mia";
  WriteText(mia_dir / "config.json", synth_cfg);
  WriteText(mia_dir / "tokenizer.json", synth_tok);
  const auto local_mia = MakeSafetensors({
      {"norm.weight", "BF16", {32}, std::vector<std::byte>(64, std::byte{0})},
      {"layers.1.engram.q_weight", "BF16", {4, 32}, std::vector<std::byte>(256, std::byte{0x03})},
      {"layers.1.engram.k_weight", "BF16", {4, 32}, std::vector<std::byte>(256, std::byte{0x04})},
      {"layers.14.engram.q_weight", "BF16", {4, 32}, std::vector<std::byte>(256, std::byte{0x05})},
      {"layers.14.engram.k_weight", "BF16", {4, 32}, std::vector<std::byte>(256, std::byte{0x06})},
  });
  WriteBytes(mia_dir / "model.safetensors", local_mia);
  WriteText(mia_dir / "external_engram.json", R"({
    "source": "DeepSeek-V4.1-Flash-1214",
    "weight_map": {
      "layers.1.engram.embed.weight": "model-00047-of-00048.safetensors",
      "layers.1.engram.embed.scale": "model-00047-of-00048.safetensors",
      "layers.14.engram.embed.weight": "model-00048-of-00048.safetensors",
      "layers.14.engram.embed.scale": "model-00048-of-00048.safetensors"
    }
  })");
  WriteText(mia_dir / "external_engram.sha256",
            std::format("{}  model-00047-of-00048.safetensors\n{}  "
                        "model-00048-of-00048.safetensors\n",
                        hex47, hex48));

  auto mia_ckpt = ReadCheckpoint(
      mia_dir,
      ReadOptions{.engram_path = ext_dir, .verify_external_sha256 = true, .engram_pins = pins});
  ASSERT_TRUE(mia_ckpt.has_value()) << mia_ckpt.error().ToString();
  // 5 local (norm + 4 projections) + 4 external embed tables; external wkv/q/k NOT imported!
  EXPECT_EQ(mia_ckpt->tensors.size(), 9U);
  EXPECT_EQ(mia_ckpt->FindTensor("layers.1.engram.wkv.weight"), nullptr);
  EXPECT_NE(mia_ckpt->FindTensor("layers.1.engram.embed.weight"), nullptr);
  EXPECT_TRUE(mia_ckpt->FindTensor("layers.1.engram.embed.weight")->external_row_table);
  // Local q_weight stays bound to local file 0 (not external shard).
  EXPECT_EQ(mia_ckpt->FindTensor("layers.1.engram.q_weight")->extent.file, 0U);

  // EXL3_SKIP_ENGRAM_COPY: neither index entries nor a sidecar manifest.
  const auto omitted = tmp.path / "DeepSeek-V4.1-Flash-EXL3-2.9bpw@64ba41b6";
  WriteText(
      omitted / "config.json",
      R"({"model_type":"deepseek_v41","quantization_config":{"quant_method":"exl3"},"text_config":)" +
          synth_cfg + "}");
  WriteText(omitted / "tokenizer.json", synth_tok);
  WriteBytes(omitted / "model.safetensors", local_mia);
  WriteText(omitted / "model.safetensors.index.json", R"({"weight_map":{
      "norm.weight":"model.safetensors",
      "layers.1.engram.q_weight":"model.safetensors",
      "layers.1.engram.k_weight":"model.safetensors",
      "layers.14.engram.q_weight":"model.safetensors",
      "layers.14.engram.k_weight":"model.safetensors"}})");
  auto resolved = ReadCheckpoint(omitted, ReadOptions{.engram_path = ext_dir, .engram_pins = pins});
  ASSERT_TRUE(resolved) << resolved.error().ToString();
  EXPECT_EQ(resolved->tensors.size(), 9U);
  EXPECT_NE(resolved->FindTensor("layers.14.engram.embed.weight"), nullptr);

  auto unresolved = ReadCheckpoint(omitted);
  ASSERT_TRUE(unresolved) << unresolved.error().ToString();
  EXPECT_EQ(unresolved->tensors.size(), 5U);
  EXPECT_EQ(unresolved->FindTensor("layers.1.engram.embed.weight"), nullptr);
  // A digest alone selects a revision. Use a known empty directory so the
  // resolver can prove it reached shard lookup without reading real weights.
  const auto& known = llmp::import::kDsv41_1017EngramShards;
  WriteText(omitted / "external_engram.sha256",
            std::format("{}  {}\n{}  {}\n", known[0].sha256_hex, known[0].filename,
                        known[1].sha256_hex, known[1].filename));
  const auto empty = tmp.path / "empty";
  fs::create_directory(empty);
  auto identified = ReadCheckpoint(omitted, ReadOptions{.engram_path = empty});
  ASSERT_FALSE(identified);
  EXPECT_TRUE(
      identified.error().ToString().contains("does not contain required external engram shard"));
  const ReadOptions pinned{.engram_path = ext_dir, .engram_pins = pins};
  WriteText(omitted / "external_engram.sha256",
            std::format("{}  {}\n{}  {}\n", hex47, pins[0].filename, hex48, pins[1].filename));
  EXPECT_TRUE(ReadCheckpoint(omitted, pinned));
  WriteText(omitted / "external_engram.sha256",
            std::format("{}  {}\n{}  {}\n", hex48, pins[0].filename, hex47, pins[1].filename));
  auto conflict = ReadCheckpoint(omitted, pinned);
  ASSERT_FALSE(conflict);
  EXPECT_TRUE(conflict.error().ToString().contains("disagrees with trusted pin"));

  // 3. Automatic SHA-256 discovery via llmp-archive.json (no explicit --engram).
  const fs::path archive_root = tmp.path / "archive";
  const fs::path rev =
      archive_root /
      "hf/deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaa00000000000000000000000000000000";
  WriteText(archive_root / "llmp-archive-root.json",
            R"({"format":"llmp-archive-root","format_version":1})");
  WriteBytes(rev / "model-00047-of-00048.safetensors", s47);
  WriteBytes(rev / "model-00048-of-00048.safetensors", s48);
  WriteText(rev / "llmp-archive.json", std::format(R"({{
    "format":"llmp-archive-checkpoint","format_version":1,"origin":"hf",
    "repo":"deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "commit":"1589ebaa00000000000000000000000000000000","hub":{{}},
    "files":[
      {{"git_oid":null,"lfs":true,"path":"model-00047-of-00048.safetensors","present":true,"sha256":"{}","size":{}}},
      {{"git_oid":null,"lfs":true,"path":"model-00048-of-00048.safetensors","present":true,"sha256":"{}","size":{}}}
    ],
    "variants":[]
  }})",
                                                   hex47, s47.size(), hex48, s48.size()));

  auto auto_ckpt =
      ReadCheckpoint(mia_dir, ReadOptions{.archive_roots = {archive_root}, .engram_pins = pins});
  ASSERT_TRUE(auto_ckpt.has_value()) << auto_ckpt.error().ToString();
  EXPECT_EQ(auto_ckpt->tensors.size(), 9U);

  // 4. Corrupt payload refused when SHA-256 verified.
  const fs::path corrupt_dir = tmp.path / "corrupt";
  auto s47_bad = s47;
  s47_bad.back() ^= std::byte{0xFF};
  WriteBytes(corrupt_dir / "model-00047-of-00048.safetensors", s47_bad);
  WriteBytes(corrupt_dir / "model-00048-of-00048.safetensors", s48);
  EXPECT_FALSE(ReadCheckpoint(mia_dir, ReadOptions{.engram_path = corrupt_dir,
                                                   .verify_external_sha256 = true,
                                                   .engram_pins = pins})
                   .has_value());

  // 5. Truncated shard refused.
  const fs::path trunc_dir = tmp.path / "trunc";
  auto s47_trunc = s47;
  s47_trunc.pop_back();
  WriteBytes(trunc_dir / "model-00047-of-00048.safetensors", s47_trunc);
  WriteBytes(trunc_dir / "model-00048-of-00048.safetensors", s48);
  EXPECT_FALSE(ReadCheckpoint(mia_dir, ReadOptions{.engram_path = trunc_dir, .engram_pins = pins})
                   .has_value());

  // 6. Swapped shards (47 <-> 48) refused.
  const fs::path swapped_dir = tmp.path / "swapped";
  WriteBytes(swapped_dir / "model-00047-of-00048.safetensors", s48);
  WriteBytes(swapped_dir / "model-00048-of-00048.safetensors", s47);
  EXPECT_FALSE(ReadCheckpoint(mia_dir, ReadOptions{.engram_path = swapped_dir, .engram_pins = pins})
                   .has_value());

  // 7. Duplicate external + local tensor refused.
  const fs::path dup_dir = tmp.path / "dup";
  WriteText(dup_dir / "config.json", R"({"model_type":"deepseek_v41"})");
  WriteBytes(dup_dir / "model.safetensors",
             MakeSafetensors({{"layers.1.engram.embed.weight",
                               "F8_E4M3",
                               {2, 256},
                               std::vector<std::byte>(512, std::byte{0x38})}}));
  WriteText(dup_dir / "external_engram.json", R"({
    "weight_map": {
      "layers.1.engram.embed.weight": "model-00047-of-00048.safetensors",
      "layers.1.engram.embed.scale": "model-00047-of-00048.safetensors"
    }
  })");
  EXPECT_FALSE(ReadCheckpoint(dup_dir, ReadOptions{.engram_path = ext_dir, .engram_pins = pins})
                   .has_value());
}

TEST(ExternalEngramTest, SharedExternalTableRefValidationAndOpen) {
  TempDir tmp("shared_table");
  const auto data = MakeSafetensors(MakeSyntheticEngramShardTensors(1, 20, 3));
  const auto digest = Sha256().Update(data).Finish();
  const fs::path store = tmp.path / "store";
  const fs::path shared_path = llmp::artifact::SharedExternalTablePath(store, digest);
  WriteBytes(shared_path, data);

  std::uint64_t data_off = 0;
  MakeSafetensors(MakeSyntheticEngramShardTensors(1, 20, 3), &data_off);
  llmp::artifact::ExternalTableRef ref{
      .name = "layers.1.engram.embed",
      .shard_filename = "model-00047-of-00048.safetensors",
      .file_bytes = llmp::base::Bytes(data.size()),
      .file_sha256 = digest,
      .rows = 20,
      .row_data_offset = data_off,
      .row_data_bytes = 20 * 256,
      .data_encoding = llmp::format::Encoding::kF8E4M3,
      .data_row_bytes = 256,
      .scale_offset = data_off + (20 * 256),
      .scale_bytes = 20 * 8,
      .scale_encoding = llmp::format::Encoding::kE8M0,
      .scale_row_bytes = 8,
      .block_size = 32,
  };
  ASSERT_TRUE(llmp::artifact::ValidateExternalTableRef(ref).has_value());

  // Overlapping ranges refused.
  auto bad_overlap = ref;
  bad_overlap.scale_offset = ref.row_data_offset + 100;
  EXPECT_FALSE(llmp::artifact::ValidateExternalTableRef(bad_overlap).has_value());

  // Bad block size refused.
  auto bad_block = ref;
  bad_block.block_size = 16;
  EXPECT_FALSE(llmp::artifact::ValidateExternalTableRef(bad_block).has_value());

  // Opens content-addressed shared object cleanly (buffered_fallback allows tmpfs CI).
  const std::array<fs::path, 1> roots = {store};
  auto opened = llmp::artifact::OpenExternalTableForDirectRead(ref, roots, true);
  ASSERT_TRUE(opened.has_value()) << opened.error().ToString();
  EXPECT_EQ(opened->path, shared_path);

  // Wrong file_bytes refused.
  auto bad_size = ref;
  bad_size.file_bytes = llmp::base::Bytes(data.size() + 4096);
  EXPECT_FALSE(llmp::artifact::OpenExternalTableForDirectRead(bad_size, roots, true).has_value());
}

TEST(ExternalEngramTest, PairedFp8E8m0RowPagingAndDequantization) {
  // Verify exact OCP E4M3FN and E8M0 corner cases.
  EXPECT_EQ(DecodeFp8E4M3(0x00), 0.0F);
  EXPECT_EQ(DecodeFp8E4M3(0x38), 1.0F);
  EXPECT_EQ(DecodeFp8E4M3(0xB8), -1.0F);
  EXPECT_EQ(DecodeFp8E4M3(0x7E), 448.0F);
  EXPECT_TRUE(std::isnan(DecodeFp8E4M3(0x7F)));
  EXPECT_TRUE(std::isnan(DecodeFp8E4M3(0xFF)));
  EXPECT_FLOAT_EQ(DecodeFp8E4M3(0x01), 1.0F / 512.0F);
  EXPECT_EQ(DecodeE8M0(127), 1.0F);
  EXPECT_EQ(DecodeE8M0(128), 2.0F);
  EXPECT_EQ(DecodeE8M0(126), 0.5F);
  EXPECT_TRUE(std::isnan(DecodeE8M0(0xFF)));

  // Build synthetic file containing 20 F8_E4M3 [256] rows + 20 F8_E8M0 [8] rows,
  // deliberately at a non-4K-aligned safetensors header offset!
  TempDir tmp("paired_paging");
  std::uint64_t data_off = 0;
  const auto tensors = MakeSyntheticEngramShardTensors(1, 20, 7);
  auto file_bytes = MakeSafetensors(tensors, &data_off);
  // Pad file end to 4 KiB multiple so final aligned O_DIRECT reads stay inside file.
  const std::uint64_t padded_size = ((file_bytes.size() + kPleBlock - 1) / kPleBlock) * kPleBlock;
  file_bytes.resize(padded_size, std::byte{0});
  const fs::path shard_path = tmp.path / "model-00047-of-00048.safetensors";
  WriteBytes(shard_path, file_bytes);

  const int fd = ::open(shard_path.c_str(), O_RDONLY | O_CLOEXEC);
  ASSERT_GE(fd, 0);

  // Register exact shard bytes with FakeStorage (enforces 4 KiB O_DIRECT alignment).
  llmp::providers::fake::FakeStorage storage(16, static_cast<std::uint32_t>(kPleBlock));
  const int fake_fd = storage.AddFile(file_bytes);

  const std::uint64_t scale_off = data_off + (20 * 256);
  const PlePairedTable table{
      .data = {.fd = fake_fd,
               .file_offset = data_off,
               .rows = 20,
               .row_bytes = 256,
               .chunk_file_offset = (data_off / kPleBlock) * kPleBlock,
               .file_bytes = padded_size},
      .scales = {.fd = fake_fd,
                 .file_offset = scale_off,
                 .rows = 20,
                 .row_bytes = 8,
                 .chunk_file_offset = (scale_off / kPleBlock) * kPleBlock,
                 .file_bytes = padded_size},
      .block_size = 32,
  };

  // Look up duplicate rows + row 0 + row 19 (crossing boundary).
  const std::vector<std::int32_t> lookups = {19, 0, 15, 0, 19, 3};
  auto plan = PlanPlePairedRows(table, lookups, 64 * kPleBlock, 64 * kPleBlock, 16);
  ASSERT_TRUE(plan.has_value()) << plan.error();
  EXPECT_EQ(plan->distinct.distinct_rows.size(), 4U);

  // O_DIRECT-style 4 KiB-aligned landing buffers matching runtime host VMM zones.
  struct AlignedBuf {
    std::byte* ptr = nullptr;
    std::size_t size = 0;
    explicit AlignedBuf(std::size_t n) : size(n) {
      if (n > 0) {
        void* p = nullptr;
        EXPECT_EQ(::posix_memalign(&p, kPleBlock, n), 0);
        ptr = static_cast<std::byte*>(p);
        std::memset(ptr, 0, n);
      }
    }
    ~AlignedBuf() { std::free(ptr); }
    std::span<const std::byte> span() const { return {ptr, size}; }
  };
  AlignedBuf data_landing(plan->data_plan.landing_bytes);
  AlignedBuf scale_landing(plan->scales_plan.landing_bytes);
  auto read_ok = ReadPlePairedRows(storage, fake_fd, *plan, data_landing.ptr, scale_landing.ptr);
  ASSERT_TRUE(read_ok.has_value()) << read_ok.error();

  std::vector<float> actual(lookups.size() * 256);
  ASSERT_TRUE(GatherAndDequantizeFp8E8m0Rows(*plan, data_landing.span(), scale_landing.span(), 256,
                                             8, 32, actual)
                  .has_value());

  // Verify every single element matches independent FP32 reference dequantization.
  std::vector<float> ref_row(256);
  for (std::size_t i = 0; i < lookups.size(); ++i) {
    const auto r = static_cast<std::size_t>(lookups[i]);
    ASSERT_TRUE(DequantizeFp8E8m0Row(std::span(tensors[0].payload).subspan(r * 256, 256),
                                     std::span(tensors[1].payload).subspan(r * 8, 8), 32, ref_row)
                    .has_value());
    for (std::size_t c = 0; c < 256; ++c) {
      EXPECT_FLOAT_EQ(actual[(i * 256) + c], ref_row[c])
          << "mismatch at lookup=" << i << " row=" << r << " col=" << c;
    }
  }

  // Short read from storage must fail cleanly after draining.
  storage.ScriptNext({.submission = llmp::providers::Submission::kAccepted, .result = 128});
  EXPECT_FALSE(
      ReadPlePairedRows(storage, fake_fd, *plan, data_landing.ptr, scale_landing.ptr).has_value());

  // Out-of-range row ID refused.
  const std::vector<std::int32_t> oob = {20};
  EXPECT_FALSE(PlanPlePairedRows(table, oob, 64 * kPleBlock, 64 * kPleBlock, 16).has_value());

  // Real file on disk also agrees byte-for-byte with written shard.
  std::vector<std::byte> disk_check(256);
  ASSERT_EQ(::pread(fd, disk_check.data(), disk_check.size(), static_cast<off_t>(data_off)), 256);
  EXPECT_EQ(disk_check,
            std::vector<std::byte>(tensors[0].payload.begin(), tensors[0].payload.begin() + 256));

  ::close(fd);
}

TEST(ExternalEngramTest, ForgedArchiveManifestAndUnpinnedShardRefused) {
  TempDir tmp("trust_boundary");
  const auto s47 = MakeSafetensors(MakeSyntheticEngramShardTensors(1, 20, 1));
  const auto s48 = MakeSafetensors(MakeSyntheticEngramShardTensors(14, 20, 5));
  const std::string hex47 = ToHex(Sha256().Update(s47).Finish());
  const std::string hex48 = ToHex(Sha256().Update(s48).Finish());
  const std::array<ExternalShardPin, 2> pins = {{
      {.filename = "model-00047-of-00048.safetensors",
       .layer_id = 1,
       .bytes = s47.size(),
       .sha256_hex = hex47},
      {.filename = "model-00048-of-00048.safetensors",
       .layer_id = 14,
       .bytes = s48.size(),
       .sha256_hex = hex48},
  }};

  const fs::path mia_dir = tmp.path / "mia";
  WriteText(mia_dir / "config.json", R"({"model_type":"deepseek_v41"})");
  WriteBytes(mia_dir / "model.safetensors",
             MakeSafetensors({{"norm.weight", "BF16", {32}, std::vector<std::byte>(64)}}));
  WriteText(mia_dir / "external_engram.json", R"({
    "source": "DeepSeek-V4.1-Flash-1214",
    "weight_map": {
      "layers.1.engram.embed.weight": "model-00047-of-00048.safetensors",
      "layers.1.engram.embed.scale": "model-00047-of-00048.safetensors",
      "layers.14.engram.embed.weight": "model-00048-of-00048.safetensors",
      "layers.14.engram.embed.scale": "model-00048-of-00048.safetensors"
    }
  })");

  // Forged llmp-archive.json inside explicit --engram dir with corrupted shard bytes
  // MUST fail because explicit --engram always stream-hashes.
  const fs::path forged_dir = tmp.path / "forged";
  auto s47_corrupt = s47;
  s47_corrupt.back() ^= std::byte{0x01};
  WriteBytes(forged_dir / "model-00047-of-00048.safetensors", s47_corrupt);
  WriteBytes(forged_dir / "model-00048-of-00048.safetensors", s48);
  WriteText(forged_dir / "llmp-archive.json", std::format(R"({{
    "format":"llmp-archive-checkpoint","format_version":1,"origin":"hf",
    "repo":"deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "commit":"1589ebaa00000000000000000000000000000000","hub":{{}},
    "files":[
      {{"git_oid":null,"lfs":true,"path":"model-00047-of-00048.safetensors","present":true,"sha256":"{}","size":{}}},
      {{"git_oid":null,"lfs":true,"path":"model-00048-of-00048.safetensors","present":true,"sha256":"{}","size":{}}}
    ],
    "variants":[]
  }})",
                                                          hex47, s47.size(), hex48, s48.size()));
  EXPECT_FALSE(ReadCheckpoint(mia_dir, ReadOptions{.engram_path = forged_dir, .engram_pins = pins})
                   .has_value());

  // Self-contained forged archive root INSIDE checkpoint_dir MUST NOT be trusted.
  const fs::path evil_ckpt = tmp.path / "evil_ckpt";
  const fs::path evil_rev =
      evil_ckpt /
      "hf/deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaa00000000000000000000000000000000";
  WriteText(evil_ckpt / "llmp-archive-root.json",
            R"({"format":"llmp-archive-root","format_version":1})");
  WriteBytes(evil_rev / "model-00047-of-00048.safetensors", s47_corrupt);
  WriteText(
      evil_rev / "llmp-archive.json",
      std::format(
          R"({{"format":"llmp-archive-checkpoint","format_version":1,"origin":"hf","repo":"deepseek-ai/DeepSeek-V4.1-Flash-1214","commit":"1589ebaa00000000000000000000000000000000","files":[{{"path":"model-00047-of-00048.safetensors","size":{},"present":true,"sha256":"{}"}}]}})",
          s47.size(), hex47));
  llmp::import::ExternalEngramSpec evil_spec;
  evil_spec.weight_map.emplace("layers.1.engram.embed.weight", "model-00047-of-00048.safetensors");
  evil_spec.shards.emplace(
      "model-00047-of-00048.safetensors",
      llmp::import::ExpectedExternalShard{
          .bytes = s47.size(), .sha256 = Sha256().Update(s47).Finish(), .layer_id = 1});
  EXPECT_FALSE(llmp::import::ResolveExternalEngramShards(evil_ckpt, evil_spec).has_value());

  // Unpinned external shard with no expected SHA-256 MUST fail closed.
  llmp::import::ExternalEngramSpec unpinned;
  unpinned.weight_map.emplace("layers.1.engram.embed.weight", "model-00047-of-00048.safetensors");
  unpinned.shards.emplace("model-00047-of-00048.safetensors",
                          llmp::import::ExpectedExternalShard{
                              .bytes = s47.size(), .sha256 = std::nullopt, .layer_id = 1});
  llmp::import::ExternalEngramResolveOptions unpinned_opts;
  unpinned_opts.explicit_dir = forged_dir;
  EXPECT_FALSE(
      llmp::import::ResolveExternalEngramShards(mia_dir, unpinned, unpinned_opts).has_value());
}

TEST(ExternalEngramTest, RevisionPinDisambiguation1017Vs1214AndStagedDiscovery) {
  // Ambiguous manifest (no source revision, no sha256) must refuse.
  const std::string ambig_json = R"({
    "weight_map": {
      "layers.1.engram.embed.weight": "model-00047-of-00048.safetensors",
      "layers.14.engram.embed.weight": "model-00048-of-00048.safetensors"
    }
  })";
  EXPECT_FALSE(ParseExternalEngramManifest(ambig_json, std::nullopt).has_value());

  // Mixed 1017 shard 47 + 1214 shard 48 SHA-256 list must refuse.
  const std::string mixed_sha =
      "76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5  "
      "model-00047-of-00048.safetensors\n"
      "56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead  "
      "model-00048-of-00048.safetensors\n";
  EXPECT_FALSE(ParseExternalEngramManifest(ambig_json, mixed_sha).has_value());

  // Consistent 1017 SHA-256 list binds 1017 pins cleanly (never 1214!).
  const std::string sha_1017 =
      "76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5  "
      "model-00047-of-00048.safetensors\n"
      "9dc51433e195bc78b5ad846b68643cc0351d3b174e5e4309222d3b7402c83afd  "
      "model-00048-of-00048.safetensors\n";
  auto parsed_1017 = ParseExternalEngramManifest(ambig_json, sha_1017);
  ASSERT_TRUE(parsed_1017.has_value()) << parsed_1017.error().ToString();
  EXPECT_EQ(ToHex(*parsed_1017->shards.at("model-00047-of-00048.safetensors").sha256),
            "76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5");

  // OpenExternalTableForDirectRead MUST refuse plain filename-only candidate
  // (protects 1017 vs 1214 collision) and dangling symlinks (kFileType).
  TempDir tmp("staged_and_table");
  const auto s47 = MakeSafetensors(MakeSyntheticEngramShardTensors(1, 20, 1));
  const auto digest = Sha256().Update(s47).Finish();
  const fs::path plain_root = tmp.path / "plain";
  WriteBytes(plain_root / "model-00047-of-00048.safetensors", s47);
  std::uint64_t data_off = 0;
  MakeSafetensors(MakeSyntheticEngramShardTensors(1, 20, 1), &data_off);
  llmp::artifact::ExternalTableRef ref{
      .name = "layers.1.engram.embed",
      .shard_filename = "model-00047-of-00048.safetensors",
      .file_bytes = llmp::base::Bytes(s47.size()),
      .file_sha256 = digest,
      .rows = 20,
      .row_data_offset = data_off,
      .row_data_bytes = 20 * 256,
      .data_encoding = llmp::format::Encoding::kF8E4M3,
      .data_row_bytes = 256,
      .scale_offset = data_off + (20 * 256),
      .scale_bytes = 20 * 8,
      .scale_encoding = llmp::format::Encoding::kE8M0,
      .scale_row_bytes = 8,
      .block_size = 32,
  };
  const std::array<fs::path, 1> plain_roots = {plain_root};
  EXPECT_FALSE(llmp::artifact::OpenExternalTableForDirectRead(ref, plain_roots, true).has_value());

  // Dangling symlink at shared-tables/<sha256> reports Rule::kFileType.
  const fs::path store = tmp.path / "store";
  fs::create_directories(store / llmp::artifact::kSharedTablesDir);
  std::error_code ec;
  fs::create_symlink(tmp.path / "does-not-exist",
                     llmp::artifact::SharedExternalTablePath(store, digest), ec);
  ASSERT_FALSE(ec);
  const std::array<fs::path, 1> store_roots = {store};
  auto sym_res = llmp::artifact::OpenExternalTableForDirectRead(ref, store_roots, true);
  ASSERT_FALSE(sym_res.has_value());
  EXPECT_EQ(sym_res.error().rule, llmp::artifact::Rule::kFileType);

  // Staged Spark layout auto-discovery (`models/<org>/<repo>@<commit>/`)
  // resolves without `--engram` and stream-verifies SHA-256.
  const fs::path staged_root = tmp.path / "models";
  const fs::path staged_rev = staged_root / "deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaa";
  WriteBytes(staged_rev / "model-00047-of-00048.safetensors", s47);
  llmp::import::ExternalEngramSpec spec;
  spec.weight_map.emplace("layers.1.engram.embed.weight", "model-00047-of-00048.safetensors");
  spec.shards.emplace(
      "model-00047-of-00048.safetensors",
      llmp::import::ExpectedExternalShard{.bytes = s47.size(), .sha256 = digest, .layer_id = 1});
  llmp::import::ExternalEngramResolveOptions staged_opts;
  staged_opts.staged_roots = {staged_root};
  auto resolved = llmp::import::ResolveExternalEngramShards(tmp.path / "ckpt", spec, staged_opts);
  ASSERT_TRUE(resolved.has_value()) << resolved.error().ToString();
  EXPECT_FALSE(resolved->at("model-00047-of-00048.safetensors").archive_authenticated);
  EXPECT_EQ(resolved->at("model-00047-of-00048.safetensors").sha256, digest);

  // Both 1017 and 1214 staged side by side (same filename and byte size,
  // different content): resolver iterates all size-matching candidates and
  // picks the one matching the expected SHA-256 regardless of directory order.
  const fs::path dual_root = tmp.path / "dual_models";
  auto s47_alt = MakeSafetensors(MakeSyntheticEngramShardTensors(1, 20, 77));
  ASSERT_EQ(s47_alt.size(), s47.size());
  const auto digest_alt = Sha256().Update(s47_alt).Finish();
  ASSERT_NE(digest_alt, digest);
  WriteBytes(dual_root / "deepseek-ai/DeepSeek-V4.1-Flash-1017@aaaaaaaa" /
                 "model-00047-of-00048.safetensors",
             s47_alt);
  WriteBytes(dual_root / "deepseek-ai/DeepSeek-V4.1-Flash-1214@bbbbbbbb" /
                 "model-00047-of-00048.safetensors",
             s47);
  llmp::import::ExternalEngramResolveOptions dual_opts;
  dual_opts.staged_roots = {dual_root};
  auto pick_1214 = llmp::import::ResolveExternalEngramShards(tmp.path / "ckpt", spec, dual_opts);
  ASSERT_TRUE(pick_1214.has_value()) << pick_1214.error().ToString();
  EXPECT_EQ(pick_1214->at("model-00047-of-00048.safetensors").sha256, digest);
  llmp::import::ExternalEngramSpec spec_alt = spec;
  spec_alt.shards["model-00047-of-00048.safetensors"].sha256 = digest_alt;
  auto pick_1017 =
      llmp::import::ResolveExternalEngramShards(tmp.path / "ckpt", spec_alt, dual_opts);
  ASSERT_TRUE(pick_1017.has_value()) << pick_1017.error().ToString();
  EXPECT_EQ(pick_1017->at("model-00047-of-00048.safetensors").sha256, digest_alt);
}

TEST(ExternalEngramTest, ArchiveIdentitiesHandlesTfqMicroShape) {
  TempDir tmp("tfq_archive");
  const fs::path archive_root = tmp.path / "archive";
  const fs::path rev = archive_root /
                       "hf/TensorFold/"
                       "DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw@"
                       "8ad7784ba0d7b93e30e97a33f67be12369b1e308";
  const fs::path base_dir = tmp.path / "ext_base";
  const auto s47 = MakeSafetensors(MakeSyntheticEngramShardTensors(1, 20, 1));
  const auto s48 = MakeSafetensors(MakeSyntheticEngramShardTensors(14, 20, 5));
  const auto local =
      MakeSafetensors({{"norm.weight", "BF16", {32}, std::vector<std::byte>(64, std::byte{0})}});
  const std::string hex47 = ToHex(Sha256().Update(s47).Finish());
  const std::string hex48 = ToHex(Sha256().Update(s48).Finish());
  const std::string hex_local = ToHex(Sha256().Update(local).Finish());

  WriteText(archive_root / "llmp-archive-root.json",
            R"({"format":"llmp-archive-root","format_version":1})");
  WriteBytes(base_dir / "model-00047-of-00048.safetensors", s47);
  WriteBytes(base_dir / "model-00048-of-00048.safetensors", s48);
  WriteText(
      rev / "config.json",
      R"({"model_type":"deepseek_v41","engram_layer_ids":[1,14],"engram_num_embeddings":[11,13],)"
      R"("engram_max_ngram_size":2,"engram_n_heads":1,"engram_vocab_size":10,)"
      R"("engram_pad_token_id":0,"engram_compressed_vocab_size":2})");
  WriteBytes(rev / "nonmoe-00001-of-00001.safetensors", local);
  WriteText(rev / "model.safetensors.index.json", R"({
    "metadata": {},
    "weight_map": {
      "norm.weight": "nonmoe-00001-of-00001.safetensors",
      "layers.1.engram.embed.weight": "model-00047-of-00048.safetensors",
      "layers.1.engram.embed.scale": "model-00047-of-00048.safetensors",
      "layers.1.engram.q_weight": "model-00047-of-00048.safetensors",
      "layers.1.engram.k_weight": "model-00047-of-00048.safetensors",
      "layers.1.engram.wkv.weight": "model-00047-of-00048.safetensors",
      "layers.1.engram.wkv.scale": "model-00047-of-00048.safetensors",
      "layers.14.engram.embed.weight": "model-00048-of-00048.safetensors",
      "layers.14.engram.embed.scale": "model-00048-of-00048.safetensors",
      "layers.14.engram.q_weight": "model-00048-of-00048.safetensors",
      "layers.14.engram.k_weight": "model-00048-of-00048.safetensors",
      "layers.14.engram.wkv.weight": "model-00048-of-00048.safetensors",
      "layers.14.engram.wkv.scale": "model-00048-of-00048.safetensors"
    }
  })");

  // Read exact config and index hashes for llmp-archive.json.
  auto read_sha = [](const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return std::pair{s.size(), ToHex(Sha256().Update(s).Finish())};
  };
  const auto [cfg_sz, cfg_hex] = read_sha(rev / "config.json");
  const auto [idx_sz, idx_hex] = read_sha(rev / "model.safetensors.index.json");
  WriteText(rev / "tokenizer.json", R"({"model":{"vocab":{"a":0,"b":1}}})");
  const auto [tok_sz, tok_hex] = read_sha(rev / "tokenizer.json");
  const std::vector<std::byte> tfq_bytes(64, std::byte{0x5A});
  const std::string tfq_hex = ToHex(Sha256().Update(tfq_bytes).Finish());
  WriteText(rev / "llmp-archive.json",
            std::format(R"({{
    "format":"llmp-archive-checkpoint","format_version":1,"origin":"hf",
    "repo":"TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw",
    "commit":"8ad7784ba0d7b93e30e97a33f67be12369b1e308","hub":{{}},
    "files":[
      {{"git_oid":null,"lfs":false,"path":"config.json","present":true,"sha256":"{}","size":{}}},
      {{"git_oid":null,"lfs":true,"path":"model-00047-of-00048.safetensors","present":false,"sha256":"{}","size":{}}},
      {{"git_oid":null,"lfs":true,"path":"model-00048-of-00048.safetensors","present":false,"sha256":"{}","size":{}}},
      {{"git_oid":null,"lfs":false,"path":"model.safetensors.index.json","present":true,"sha256":"{}","size":{}}},
      {{"git_oid":null,"lfs":true,"path":"moe_L00.tffp6","present":true,"sha256":"{}","size":{}}},
      {{"git_oid":null,"lfs":true,"path":"nonmoe-00001-of-00001.safetensors","present":true,"sha256":"{}","size":{}}},
      {{"git_oid":null,"lfs":false,"path":"tokenizer.json","present":true,"sha256":"{}","size":{}}}
    ],
    "variants":[
      {{"id":"*","files":["model-00047-of-00048.safetensors","model-00048-of-00048.safetensors","nonmoe-00001-of-00001.safetensors"]}}
    ]
  }})",
                        cfg_hex, cfg_sz, hex47, s47.size(), hex48, s48.size(), idx_hex, idx_sz,
                        tfq_hex, tfq_bytes.size(), hex_local, local.size(), tok_hex, tok_sz));

  const std::array<ExternalShardPin, 2> pins = {{
      {.filename = "model-00047-of-00048.safetensors",
       .layer_id = 1,
       .bytes = s47.size(),
       .sha256_hex = hex47},
      {.filename = "model-00048-of-00048.safetensors",
       .layer_id = 14,
       .bytes = s48.size(),
       .sha256_hex = hex48},
  }};
  auto ckpt = ReadCheckpoint(rev, ReadOptions{.engram_path = base_dir, .engram_pins = pins});
  ASSERT_TRUE(ckpt.has_value()) << ckpt.error().ToString();
  WriteBytes(rev / "moe_L00.tffp6", tfq_bytes);
  ckpt->files.push_back(llmp::import::SourceFile{
      .name = "moe_L00.tffp6",
      .path = rev / "moe_L00.tffp6",
      .bytes = tfq_bytes.size(),
  });
  auto archive = llmp::import::FindArchiveInput(rev);
  ASSERT_TRUE(archive.has_value() && archive->has_value());
  auto ids = llmp::import::ArchiveIdentities(**archive, *ckpt);
  ASSERT_TRUE(ids.has_value()) << ids.error().ToString();
  EXPECT_EQ(ids->size(), ckpt->files.size());
  ASSERT_TRUE(ids->back().has_value());
  EXPECT_EQ(ToHex(*ids->back()), tfq_hex);
}

TEST(ExternalEngramTest, SafetyEdgeCasesSymlinkEscapeUnsupportedFlagAndUnpaddedTail) {
  TempDir tmp("safety");

  // 1. Symlinked external_engram.json escaping checkpoint_dir fails with kEscape.
  const fs::path ckpt = tmp.path / "ckpt";
  fs::create_directories(ckpt);
  WriteText(tmp.path / "outside.json", R"({"weight_map":{}})");
  std::error_code ec;
  fs::create_symlink(tmp.path / "outside.json", ckpt / "external_engram.json", ec);
  ASSERT_FALSE(ec);
  auto esc = llmp::import::ReadExternalEngramManifest(ckpt);
  ASSERT_FALSE(esc.has_value());
  EXPECT_EQ(esc.error().rule, llmp::import::Rule::kEscape);

  // 2. --engram on unsupported container (e.g. .gguf) fails with kConfig.
  const fs::path fake_gguf = tmp.path / "model.gguf";
  WriteText(fake_gguf, "not-a-gguf");
  auto gguf_res = ReadCheckpoint(fake_gguf, ReadOptions{.engram_path = tmp.path});
  ASSERT_FALSE(gguf_res.has_value());
  EXPECT_EQ(gguf_res.error().rule, llmp::import::Rule::kConfig);

  // 2b. Unused --engram on a plain safetensors checkpoint fails with kConfig.
  const fs::path plain_ckpt = tmp.path / "plain_ckpt";
  WriteText(plain_ckpt / "config.json", R"({"architectures":["LlamaForCausalLM"]})");
  WriteBytes(plain_ckpt / "model.safetensors",
             MakeSafetensors(
                 {{"w", "F32", {1}, {std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}}}}));
  auto unused_res = ReadCheckpoint(plain_ckpt, ReadOptions{.engram_path = tmp.path});
  ASSERT_FALSE(unused_res.has_value());
  EXPECT_EQ(unused_res.error().rule, llmp::import::Rule::kConfig);

  // 3. EngramHistory bounds max_order <= kMaxEngramOrder.
  llmp::import::EngramHistory hist(999);
  EXPECT_EQ(hist.order, llmp::import::kMaxEngramOrder);

  // 4. Unpadded external table: final aligned O_DIRECT read straddles EOF,
  //    accepts exact short completion, and zeroes tail bytes past EOF.
  std::uint64_t data_off = 0;
  const auto tensors = MakeSyntheticEngramShardTensors(1, 20, 9);
  auto unpadded = MakeSafetensors(tensors, &data_off);
  ASSERT_NE(unpadded.size() % kPleBlock, 0U);
  llmp::providers::fake::FakeStorage storage(16, static_cast<std::uint32_t>(kPleBlock));
  const int fake_fd = storage.AddFile(unpadded);
  const std::uint64_t scale_off = data_off + (20 * 256);
  const PlePairedTable table{
      .data = {.fd = fake_fd,
               .file_offset = data_off,
               .rows = 20,
               .row_bytes = 256,
               .chunk_file_offset = (data_off / kPleBlock) * kPleBlock,
               .file_bytes = unpadded.size()},
      .scales = {.fd = fake_fd,
                 .file_offset = scale_off,
                 .rows = 20,
                 .row_bytes = 8,
                 .chunk_file_offset = (scale_off / kPleBlock) * kPleBlock,
                 .file_bytes = unpadded.size()},
      .block_size = 32,
  };
  const std::vector<std::int32_t> lookups = {19};
  auto plan = PlanPlePairedRows(table, lookups, 64 * kPleBlock, 64 * kPleBlock, 16);
  ASSERT_TRUE(plan.has_value()) << plan.error();

  // Mismatched data/scale file_bytes must be rejected cleanly.
  PlePairedTable bad_table = table;
  bad_table.scales.file_bytes -= 1;
  EXPECT_FALSE(
      PlanPlePairedRows(bad_table, lookups, 64 * kPleBlock, 64 * kPleBlock, 16).has_value());

  // Null landing buffers must be rejected cleanly.
  EXPECT_FALSE(ReadPlePairedRows(storage, fake_fd, *plan, nullptr, nullptr).has_value());

  void* dptr = nullptr;
  void* sptr = nullptr;
  ASSERT_EQ(::posix_memalign(&dptr, kPleBlock, plan->data_plan.landing_bytes), 0);
  ASSERT_EQ(::posix_memalign(&sptr, kPleBlock, plan->scales_plan.landing_bytes), 0);
  std::memset(dptr, 0xAA, plan->data_plan.landing_bytes);
  std::memset(sptr, 0xAA, plan->scales_plan.landing_bytes);
  auto ok = ReadPlePairedRows(storage, fake_fd, *plan, static_cast<std::byte*>(dptr),
                              static_cast<std::byte*>(sptr));
  ASSERT_TRUE(ok.has_value()) << ok.error();

  std::vector<float> out(256), ref(256);
  ASSERT_TRUE(GatherAndDequantizeFp8E8m0Rows(
                  *plan, {static_cast<const std::byte*>(dptr), plan->data_plan.landing_bytes},
                  {static_cast<const std::byte*>(sptr), plan->scales_plan.landing_bytes}, 256, 8,
                  32, out)
                  .has_value());
  ASSERT_TRUE(DequantizeFp8E8m0Row(std::span(tensors[0].payload).subspan(19 * 256, 256),
                                   std::span(tensors[1].payload).subspan(19 * 8, 8), 32, ref)
                  .has_value());
  for (std::size_t c = 0; c < 256; ++c) EXPECT_FLOAT_EQ(out[c], ref[c]);
  std::free(dptr);
  std::free(sptr);
}

TEST(ExternalEngramTest, ArtifactOpenRoundTripValidatesExternalTables) {
  TempDir tmp("artifact_ext_tables");
  const auto data_bytes = std::vector<std::byte>(4096, std::byte{0});
  const std::string shard_hdr =
      R"({"__metadata__":{"format":"llmp-shard","format_version":"1"},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"~pad.0":{"dtype":"U8","shape":[4092],"data_offsets":[4,4096]}})";
  std::string padded_hdr = shard_hdr;
  const std::uint64_t hdr_total = ((8 + padded_hdr.size() + 4095) / 4096) * 4096;
  padded_hdr.resize(hdr_total - 8, ' ');
  std::string shard_file;
  for (unsigned i = 0; i < 8; ++i) {
    shard_file.push_back(static_cast<char>((padded_hdr.size() >> (8U * i)) & 0xFFU));
  }
  shard_file += padded_hdr;
  shard_file.append(4096, '\0');
  const std::string hdr_sha = ToHex(Sha256().Update(shard_file.substr(0, hdr_total)).Finish());
  const std::string shard_sha = ToHex(Sha256().Update(shard_file).Finish());
  const std::string chunk_sha = ToHex(Sha256().Update(std::string(4096, '\0')).Finish());
  const std::string ext_sha = ToHex(Sha256().Update("ext-shard").Finish());

  const auto write_artifact = [&](const fs::path& staging, std::string_view ext_entry) {
    fs::remove_all(staging);
    WriteText(staging / "data/00000.safetensors", shard_file);
    const std::string index = std::format(
        R"({{"chunk_bytes":2097152,"chunk_sha256":["{}"],"expert_arrays":[],"external_tables":[{}],"file_alignment":4096,"format":"llmp-index","format_version":1,"groups":[{{"expert":null,"first_chunk":0,"kind":"global","layer":null,"offset":0,"shard":0,"stored_bytes":4096,"used_bytes":4}}],"member_alignment":256,"resources":[{{"bytes":4,"format":{{"encoding":"f32","layout":"dense","ne":[1],"params":{{}},"stacked":1}},"group":0,"name":"w","offset":0,"part":"data","readable_bytes":4,"roles":["w"]}}],"shards":[{{"data_bytes":4096,"data_offset":{},"header_sha256":"{}","path":"data/00000.safetensors"}}]}})"
        "\n",
        chunk_sha, ext_entry, hdr_total, hdr_sha);
    const std::string idx_sha = ToHex(Sha256().Update(index).Finish());
    WriteText(staging / "index.json", index);
    const std::string cfg = "{}";
    const std::string cfg_sha = ToHex(Sha256().Update(cfg).Finish());
    const std::string opt_sha = ToHex(Sha256().Update("").Finish());
    const std::string manifest = std::format(
        R"({{"experimental":true,"files":[{{"bytes":{},"path":"data/00000.safetensors","role":"shard","sha256":"{}"}},{{"bytes":{},"path":"index.json","role":"index","sha256":"{}"}}],"format":"llmp-artifact","format_version":1,"importer":{{"build":"test","name":"llmp-import","options_sha256":"{}","version":"1"}},"layout":{{"byte_order":"little","chunk_bytes":2097152,"container":"safetensors","file_alignment":4096,"member_alignment":256,"profile":"spark","profile_version":1}},"model":{{"architecture":"deepseek_v41","container":"safetensors","expert_count":0}},"source":[{{"bytes":{},"name":"config.json","sha256":"{}"}}],"transformations":[]}})"
        "\n",
        shard_file.size(), shard_sha, index.size(), idx_sha, opt_sha, cfg.size(), cfg_sha);
    WriteText(staging / "manifest.json", manifest);
    const std::string content = ToHex(
        Sha256()
            .Update(std::format(
                R"({{"experimental":true,"files":[{{"bytes":{},"path":"data/00000.safetensors","role":"shard","sha256":"{}"}},{{"bytes":{},"path":"index.json","role":"index","sha256":"{}"}}],"format":"llmp-artifact","format_version":1,"importer":{{"build":"unknown","name":"llmp-import","options_sha256":"{}","version":"1"}},"layout":{{"byte_order":"little","chunk_bytes":2097152,"container":"safetensors","file_alignment":4096,"member_alignment":256,"profile":"spark","profile_version":1}},"model":{{"architecture":"deepseek_v41","container":"safetensors","expert_count":0}},"source":[{{"bytes":{},"name":"config.json","sha256":"{}"}}],"transformations":[]}})"
                "\n",
                shard_file.size(), shard_sha, index.size(), idx_sha, opt_sha, cfg.size(), cfg_sha))
            .Finish());
    WriteText(staging / "content.sha256", content + "\n");
    auto parsed = llmp::artifact::json::Parse(manifest, true);
    EXPECT_TRUE(parsed.has_value());
    const auto id = parsed ? llmp::artifact::StableId(parsed->root()) : std::nullopt;
    EXPECT_TRUE(id.has_value());
    if (!id) return fs::path{};
    const fs::path final_dir = tmp.path / *id;
    fs::remove_all(final_dir);
    fs::rename(staging, final_dir);
    return final_dir;
  };

  const std::string valid_entry = std::format(
      R"({{"block_size":32,"data_encoding":"f8_e4m3","data_row_bytes":256,"file_bytes":8192,"file_sha256":"{}","name":"layers.1.engram.embed","row_data_bytes":2560,"row_data_offset":664,"rows":10,"scale_bytes":80,"scale_encoding":"e8m0","scale_offset":3224,"scale_row_bytes":8,"shard_filename":"model-00047-of-00048.safetensors"}})",
      ext_sha);
  const fs::path ok_dir = write_artifact(tmp.path / "staging_ok", valid_entry);
  auto opened = llmp::artifact::Artifact::Open(ok_dir);
  ASSERT_TRUE(opened.has_value()) << opened.error().ToString();
  ASSERT_EQ(opened->external_tables().size(), 1U);
  EXPECT_EQ(opened->external_tables()[0].name, "layers.1.engram.embed");
  EXPECT_EQ(opened->external_tables()[0].rows, 10U);

  // Tampered external_tables (overlapping data and scale offsets) MUST fail.
  const std::string bad_entry = std::format(
      R"({{"block_size":32,"data_encoding":"f8_e4m3","data_row_bytes":256,"file_bytes":8192,"file_sha256":"{}","name":"layers.1.engram.embed","row_data_bytes":2560,"row_data_offset":664,"rows":10,"scale_bytes":80,"scale_encoding":"e8m0","scale_offset":1000,"scale_row_bytes":8,"shard_filename":"model-00047-of-00048.safetensors"}})",
      ext_sha);
  const fs::path bad_dir = write_artifact(tmp.path / "staging_bad", bad_entry);
  EXPECT_FALSE(llmp::artifact::Artifact::Open(bad_dir).has_value());

  // Shard-less external resource validation (valid + negative tamper cases).
  const auto write_with_res = [&](const fs::path& staging, std::string_view extra_res) {
    fs::remove_all(staging);
    WriteText(staging / "data/00000.safetensors", shard_file);
    const std::string index = std::format(
        R"({{"chunk_bytes":2097152,"chunk_sha256":["{}"],"expert_arrays":[],"external_tables":[{}],"file_alignment":4096,"format":"llmp-index","format_version":1,"groups":[{{"expert":null,"first_chunk":0,"kind":"global","layer":null,"offset":0,"shard":0,"stored_bytes":4096,"used_bytes":4}}],"member_alignment":256,"resources":[{{"bytes":4,"format":{{"encoding":"f32","layout":"dense","ne":[1],"params":{{}},"stacked":1}},"group":0,"name":"w","offset":0,"part":"data","readable_bytes":4,"roles":["w"]}},{}],"shards":[{{"data_bytes":4096,"data_offset":{},"header_sha256":"{}","path":"data/00000.safetensors"}}]}})"
        "\n",
        chunk_sha, valid_entry, extra_res, hdr_total, hdr_sha);
    const std::string idx_sha = ToHex(Sha256().Update(index).Finish());
    WriteText(staging / "index.json", index);
    const std::string cfg = "{}";
    const std::string cfg_sha = ToHex(Sha256().Update(cfg).Finish());
    const std::string opt_sha = ToHex(Sha256().Update("").Finish());
    const std::string manifest = std::format(
        R"({{"experimental":true,"files":[{{"bytes":{},"path":"data/00000.safetensors","role":"shard","sha256":"{}"}},{{"bytes":{},"path":"index.json","role":"index","sha256":"{}"}}],"format":"llmp-artifact","format_version":1,"importer":{{"build":"test","name":"llmp-import","options_sha256":"{}","version":"1"}},"layout":{{"byte_order":"little","chunk_bytes":2097152,"container":"safetensors","file_alignment":4096,"member_alignment":256,"profile":"spark","profile_version":1}},"model":{{"architecture":"deepseek_v41","container":"safetensors","expert_count":0}},"source":[{{"bytes":{},"name":"config.json","sha256":"{}"}}],"transformations":[]}})"
        "\n",
        shard_file.size(), shard_sha, index.size(), idx_sha, opt_sha, cfg.size(), cfg_sha);
    WriteText(staging / "manifest.json", manifest);
    const std::string content = ToHex(
        Sha256()
            .Update(std::format(
                R"({{"experimental":true,"files":[{{"bytes":{},"path":"data/00000.safetensors","role":"shard","sha256":"{}"}},{{"bytes":{},"path":"index.json","role":"index","sha256":"{}"}}],"format":"llmp-artifact","format_version":1,"importer":{{"build":"unknown","name":"llmp-import","options_sha256":"{}","version":"1"}},"layout":{{"byte_order":"little","chunk_bytes":2097152,"container":"safetensors","file_alignment":4096,"member_alignment":256,"profile":"spark","profile_version":1}},"model":{{"architecture":"deepseek_v41","container":"safetensors","expert_count":0}},"source":[{{"bytes":{},"name":"config.json","sha256":"{}"}}],"transformations":[]}})"
                "\n",
                shard_file.size(), shard_sha, index.size(), idx_sha, opt_sha, cfg.size(), cfg_sha))
            .Finish());
    WriteText(staging / "content.sha256", content + "\n");
    auto parsed = llmp::artifact::json::Parse(manifest, true);
    EXPECT_TRUE(parsed.has_value());
    const auto id = parsed ? llmp::artifact::StableId(parsed->root()) : std::nullopt;
    EXPECT_TRUE(id.has_value());
    if (!id) return fs::path{};
    const fs::path final_dir = tmp.path / *id;
    fs::remove_all(final_dir);
    fs::rename(staging, final_dir);
    return final_dir;
  };
  const std::string good_ext_res =
      R"({"access":"rows","bytes":2560,"external_part":"data","external_table":"layers.1.engram.embed","format":{"encoding":"mxfp8","layout":"split","ne":[256,10],"params":{},"stacked":1},"group":null,"name":"layers.1.engram.embed.weight","offset":0,"part":"codes","readable_bytes":2560,"roles":["layers.1.engram.embed.weight"]})";
  auto ok_ext =
      llmp::artifact::Artifact::Open(write_with_res(tmp.path / "st_ext_ok", good_ext_res));
  ASSERT_TRUE(ok_ext.has_value()) << ok_ext.error().ToString();
  const auto ext_idx = ok_ext->FindResource("layers.1.engram.embed.weight");
  ASSERT_TRUE(ext_idx.has_value());
  EXPECT_TRUE(ok_ext->resources()[*ext_idx].is_external());
  EXPECT_EQ(ok_ext->resources()[*ext_idx].external_table, 0U);
  EXPECT_EQ(ok_ext->resources()[*ext_idx].external_part, llmp::artifact::ExternalTablePart::kData);
  // Missing external_part.
  const std::string no_part =
      R"({"access":"rows","bytes":2560,"external_table":"layers.1.engram.embed","format":{"encoding":"mxfp8","layout":"split","ne":[256,10],"params":{},"stacked":1},"group":null,"name":"layers.1.engram.embed.weight","offset":0,"part":"codes","readable_bytes":2560,"roles":["layers.1.engram.embed.weight"]})";
  EXPECT_FALSE(llmp::artifact::Artifact::Open(write_with_res(tmp.path / "st_ext_nopart", no_part))
                   .has_value());
  // Non-null group.
  const std::string bad_group =
      R"({"access":"rows","bytes":2560,"external_part":"data","external_table":"layers.1.engram.embed","format":{"encoding":"mxfp8","layout":"split","ne":[256,10],"params":{},"stacked":1},"group":0,"name":"layers.1.engram.embed.weight","offset":0,"part":"codes","readable_bytes":2560,"roles":["layers.1.engram.embed.weight"]})";
  EXPECT_FALSE(llmp::artifact::Artifact::Open(write_with_res(tmp.path / "st_ext_grp", bad_group))
                   .has_value());
  // Non-zero offset.
  const std::string bad_off =
      R"({"access":"rows","bytes":2560,"external_part":"data","external_table":"layers.1.engram.embed","format":{"encoding":"mxfp8","layout":"split","ne":[256,10],"params":{},"stacked":1},"group":null,"name":"layers.1.engram.embed.weight","offset":256,"part":"codes","readable_bytes":2560,"roles":["layers.1.engram.embed.weight"]})";
  EXPECT_FALSE(
      llmp::artifact::Artifact::Open(write_with_res(tmp.path / "st_ext_off", bad_off)).has_value());
  // Unknown external_table name.
  const std::string bad_tbl =
      R"({"access":"rows","bytes":2560,"external_part":"data","external_table":"layers.14.engram.embed","format":{"encoding":"mxfp8","layout":"split","ne":[256,10],"params":{},"stacked":1},"group":null,"name":"layers.1.engram.embed.weight","offset":0,"part":"codes","readable_bytes":2560,"roles":["layers.1.engram.embed.weight"]})";
  EXPECT_FALSE(
      llmp::artifact::Artifact::Open(write_with_res(tmp.path / "st_ext_tbl", bad_tbl)).has_value());

  // VerifyArtifactDeep: without roots reports external_tables_unverified == 1;
  // with valid root verifies SHA-256 and sets external_tables_checked == 1;
  // with corrupted external file fails loudly.
  const fs::path ok_art_dir = write_with_res(tmp.path / "st_ext_verify", good_ext_res);
  {
    auto rep_unverified = llmp::artifact::VerifyArtifactDeep(ok_art_dir);
    ASSERT_TRUE(rep_unverified.has_value()) << rep_unverified.error().ToString();
    EXPECT_EQ(rep_unverified->external_tables_checked, 0U);
    EXPECT_EQ(rep_unverified->external_tables_unverified, 1U);
  }
  const fs::path ext_root = tmp.path / "ext_root";
  std::vector<std::byte> ext_bytes(8192);
  for (std::size_t i = 0; i < ext_bytes.size(); ++i) {
    ext_bytes[i] = static_cast<std::byte>((i * 37U + 13U) & 0xFFU);
  }
  const auto ext_digest = Sha256().Update(ext_bytes).Finish();
  // Rewrite valid artifact with the exact SHA-256 of ext_bytes.
  const std::string verify_entry = std::format(
      R"({{"block_size":32,"data_encoding":"f8_e4m3","data_row_bytes":256,"file_bytes":8192,"file_sha256":"{}","name":"layers.1.engram.embed","row_data_bytes":2560,"row_data_offset":664,"rows":10,"scale_bytes":80,"scale_encoding":"e8m0","scale_offset":3224,"scale_row_bytes":8,"shard_filename":"model-00047-of-00048.safetensors"}})",
      ToHex(ext_digest));
  const fs::path verify_dir = write_artifact(tmp.path / "st_ext_real", verify_entry);
  const fs::path shared_path = llmp::artifact::SharedExternalTablePath(ext_root, ext_digest);
  WriteBytes(shared_path, ext_bytes);
  {
    llmp::artifact::VerifyOptions vopt;
    vopt.external_table_roots.push_back(ext_root);
    auto rep_ok = llmp::artifact::VerifyArtifactDeep(verify_dir, vopt);
    ASSERT_TRUE(rep_ok.has_value()) << rep_ok.error().ToString();
    EXPECT_EQ(rep_ok->external_tables_checked, 1U);
    EXPECT_EQ(rep_ok->external_tables_unverified, 0U);
  }
  ext_bytes[123] ^= std::byte{0xFF};
  WriteBytes(shared_path, ext_bytes);
  {
    llmp::artifact::VerifyOptions vopt;
    vopt.external_table_roots.push_back(ext_root);
    auto rep_bad = llmp::artifact::VerifyArtifactDeep(verify_dir, vopt);
    EXPECT_FALSE(rep_bad.has_value());
  }

  // Unpadded external table file (not 4 KiB-aligned): VerifyArtifactDeep must
  // clear O_DIRECT before buffered pread so the tail never returns EINVAL.
  std::vector<std::byte> unpadded_ext(8192 + 123);
  for (std::size_t i = 0; i < unpadded_ext.size(); ++i) {
    unpadded_ext[i] = static_cast<std::byte>((i * 19U + 7U) & 0xFFU);
  }
  const auto unpadded_digest = Sha256().Update(unpadded_ext).Finish();
  const std::string unpadded_entry = std::format(
      R"({{"block_size":32,"data_encoding":"f8_e4m3","data_row_bytes":256,"file_bytes":{},"file_sha256":"{}","name":"layers.1.engram.embed","row_data_bytes":2560,"row_data_offset":664,"rows":10,"scale_bytes":80,"scale_encoding":"e8m0","scale_offset":3224,"scale_row_bytes":8,"shard_filename":"model-00047-of-00048.safetensors"}})",
      unpadded_ext.size(), ToHex(unpadded_digest));
  const fs::path unpadded_dir = write_artifact(tmp.path / "st_ext_unpadded", unpadded_entry);
  WriteBytes(llmp::artifact::SharedExternalTablePath(ext_root, unpadded_digest), unpadded_ext);
  {
    llmp::artifact::VerifyOptions vopt;
    vopt.external_table_roots.push_back(ext_root);
    auto rep_unpadded = llmp::artifact::VerifyArtifactDeep(unpadded_dir, vopt);
    ASSERT_TRUE(rep_unpadded.has_value()) << rep_unpadded.error().ToString();
    EXPECT_EQ(rep_unpadded->external_tables_checked, 1U);
    EXPECT_EQ(rep_unpadded->external_tables_unverified, 0U);
  }
}

TEST(ExternalEngramTest, UnpaddedEofReadAheadZeroFillsTail) {
  // File ends mid-4 KiB block (4096 + 777 = 4873 bytes).
  constexpr std::uint64_t kExactBytes = kPleBlock + 777ULL;
  std::vector<std::byte> file_bytes(static_cast<std::size_t>(kExactBytes));
  for (std::size_t i = 0; i < file_bytes.size(); ++i) {
    file_bytes[i] = static_cast<std::byte>((i * 29U + 5U) & 0xFFU);
  }
  llmp::providers::fake::FakeStorage storage(4, static_cast<std::uint32_t>(kPleBlock));
  const int fd = storage.AddFile(file_bytes);

  const std::array<llmp::engine::PleRead, 1> reads = {{
      {.file_offset = kPleBlock, .length = kPleBlock, .landing = 0},
  }};
  alignas(4096) std::array<std::byte, kPleBlock> landing{};
  landing.fill(std::byte{0xAA});

  llmp::engine::PleRowReadAhead ra;
  ra.Begin(storage, fd, reads, landing.data(), kExactBytes);
  while (!ra.Pump()) {
  }
  auto ok = ra.Wait();
  ASSERT_TRUE(ok.has_value()) << ok.error();
  for (std::size_t i = 0; i < 777U; ++i) {
    EXPECT_EQ(landing[i], file_bytes[static_cast<std::size_t>(kPleBlock) + i]);
  }
  for (std::size_t i = 777U; i < kPleBlock; ++i) {
    EXPECT_EQ(landing[i], std::byte{0x00});
  }

  // Without exact_file_bytes (0), a short EOF read must fail loudly.
  landing.fill(std::byte{0xBB});
  llmp::engine::PleRowReadAhead ra_strict;
  ra_strict.Begin(storage, fd, reads, landing.data(), /*exact_file_bytes=*/0);
  auto bad = ra_strict.Wait();
  EXPECT_FALSE(bad.has_value());
}

}  // namespace
