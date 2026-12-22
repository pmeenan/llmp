// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The importer's MLX, EXL3 and diffusers readers (import/readers/mlx.h,
// exl3.h, diffusers.h) on checkpoints built here: each quantized weight's
// parts paired into the format its scheme gives (MLX's affine at any
// width and its fp modes, per-module overrides, expert arrays; EXL3's
// trellis with each codebook), what stays dense, a refusal for each rule,
// every truncation and random corruptions; a pipeline read as its
// components and kept files; and which reader claims which directory.

#include <gtest/gtest.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <initializer_list>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "import/checkpoint.h"
#include "import/error.h"
#include "import/reader.h"
#include "import/readers/diffusers.h"
#include "import/readers/exl3.h"
#include "import/readers/mlx.h"
#include "import/readers/safetensors.h"
#include "import_fixtures.h"

namespace llmp::import {
namespace {

using format::Encoding;
using format::Layout;
using format::PartRole;
using namespace fixtures;  // NOLINT(google-build-using-namespace): the tests' builders
using test_support::Failed;

const Tensor& Named(const Checkpoint& c, std::string_view name) {
  const Tensor* t = c.FindTensor(name);
  EXPECT_NE(t, nullptr) << name;
  static const Tensor kNone{};
  return t != nullptr ? *t : kNone;
}

// ---------------------------------------------------------------- MLX

constexpr std::string_view kMlxConfig =
    R"({"model_type":"qwen3","quantization":{"group_size":32,"bits":4},
        "quantization_config":{"group_size":32,"bits":4}})";

// An affine module of K values a row: U32 codes, BF16 scales and biases.
std::vector<Entry> AffineModule(const std::string& m, std::vector<std::uint64_t> outer,
                                std::uint64_t k, std::uint32_t bits, std::uint32_t group,
                                std::string_view scale = "BF16") {
  std::vector<std::uint64_t> codes = outer;
  codes.push_back(k * bits / 32);
  std::vector<std::uint64_t> scales = outer;
  scales.push_back(k / group);
  return {E(m + ".weight", "U32", codes), E(m + ".scales", std::string(scale), scales),
          E(m + ".biases", std::string(scale), scales)};
}

std::vector<Entry> Join(std::initializer_list<std::vector<Entry>> parts) {
  std::vector<Entry> out;
  for (const auto& p : parts) {
    out.insert(out.end(), p.begin(), p.end());
  }
  return out;
}

TEST(ImportMlxTest, PairsAffineWeightsAndExpertArrays) {
  const auto shard =
      Shard(Join({AffineModule("m.q_proj", {4}, 64, 4, 32),
                  AffineModule("m.switch_mlp.gate_proj", {3, 4}, 64, 4, 32),
                  {E("m.norm.weight", "BF16", {64}), E("m.gate.weight", "BF16", {8, 64}),
                   E("m.switch_mlp.table", "BF16", {2, 3, 4}), E("lone.scales", "BF16", {2}),
                   E("m.conv1d.bias", "F32", {3})}}),
            R"({"format":"mlx"})");
  const auto c = ParseMlx(shard, kMlxConfig);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->container, "mlx");
  EXPECT_EQ(c->architecture, "qwen3");
  EXPECT_EQ(c->quantization, "mlx affine");
  ExpectConsistent(*c);
  format::TensorFormat q{
      .encoding = Encoding::kAffine,
      .params = {.bits = 4, .group = 32, .scale = format::AffineScale::kBF16, .zero_point = false},
      .layout = Layout::kSplit,
      .shape = {.ne = {64, 4, 1, 1}, .rank = 2}};
  for (const auto& [name, part] : {std::pair{"m.q_proj.weight", PartRole::kCodes},
                                   std::pair{"m.q_proj.scales", PartRole::kBlockScales},
                                   std::pair{"m.q_proj.biases", PartRole::kBiases}}) {
    EXPECT_EQ(Named(*c, name).format, q) << name;
    EXPECT_EQ(Named(*c, name).part, part) << name;
    EXPECT_FALSE(Named(*c, name).experts) << name;
  }
  EXPECT_EQ(Named(*c, "m.q_proj.weight").dtype, "U32");
  q.shape = {.ne = {64, 4, 3, 1}, .rank = 3};
  EXPECT_EQ(Named(*c, "m.switch_mlp.gate_proj.weight").format, q);
  EXPECT_TRUE(Named(*c, "m.switch_mlp.gate_proj.biases").experts);
  // Dense: norms, an unquantized linear, stray scales; a dense expert array.
  EXPECT_EQ(Named(*c, "m.gate.weight").format.encoding, Encoding::kBF16);
  EXPECT_EQ(Named(*c, "lone.scales").part, PartRole::kData);
  EXPECT_TRUE(Named(*c, "m.switch_mlp.table").experts);
  // The config's quantization is not metadata; the rest is.
  EXPECT_EQ(c->FindValue("quantization.bits"), nullptr);
  EXPECT_EQ(c->FindValue("quantization_config.bits"), nullptr);
}

TEST(ImportMlxTest, OverridesAndFpModes) {
  // Module overrides: 8 bits at group 64 with F16 scales; false where no
  // scales are; true for the default.
  const std::string config =
      R"({"model_type":"t","quantization":{"group_size":32,"bits":4,
          "a.o_proj":{"group_size":64,"bits":8},"a.gate":false,"a.k_proj":true}})";
  const auto shard = Shard(Join({AffineModule("a.o_proj", {2}, 128, 8, 64, "F16"),
                                 AffineModule("a.k_proj", {2}, 64, 4, 32),
                                 {E("a.gate.weight", "BF16", {2, 8})}}));
  const auto c = ParseMlx(shard, config);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  ExpectConsistent(*c);
  const format::TensorFormat& o = Named(*c, "a.o_proj.weight").format;
  EXPECT_EQ(o.params.bits, 8);
  EXPECT_EQ(o.params.group, 64U);
  EXPECT_EQ(o.params.scale, format::AffineScale::kF16);
  EXPECT_EQ(o.shape.ne[0], 128U);
  EXPECT_EQ(Named(*c, "a.k_proj.weight").format.params.bits, 4);
  // Every width the encoding takes, 3, 5 and 6 bits included.
  for (const std::uint32_t bits : {2U, 3U, 5U, 6U, 8U}) {
    const auto c3 = ParseMlx(
        Shard(AffineModule("w", {2}, 128, bits, 32)),
        std::format(R"({{"model_type":"t","quantization":{{"group_size":32,"bits":{}}}}})", bits));
    ASSERT_TRUE(c3.has_value()) << bits << ": " << c3.error().ToString();
    EXPECT_EQ(std::uint32_t{Named(*c3, "w.weight").format.params.bits}, bits);
  }
  // MLX's fp modes: codes and E8M0 or E4M3 scales, no biases (one beside
  // them stays dense).
  const auto fp = [](std::string_view mode, std::uint64_t k, std::uint32_t bits,
                     std::uint32_t group, std::string_view scale) {
    return ParseMlx(Shard({E("w.weight", "U32", {2, k * bits / 32}),
                           E("w.scales", std::string(scale), {2, k / group}),
                           E("w.biases", "BF16", {2, k / group})}),
                    std::format(R"({{"model_type":"t","quantization":{{"mode":"{}"}}}})", mode));
  };
  const auto mxfp4 = fp("mxfp4", 64, 4, 32, "U8");
  ASSERT_TRUE(mxfp4.has_value()) << mxfp4.error().ToString();
  EXPECT_EQ(mxfp4->quantization, "mlx mxfp4");
  EXPECT_EQ(Named(*mxfp4, "w.weight").format,
            (format::TensorFormat{.encoding = Encoding::kMxfp4,
                                  .layout = Layout::kSplit,
                                  .shape = {.ne = {64, 2, 1, 1}, .rank = 2}}));
  EXPECT_EQ(Named(*mxfp4, "w.biases").part, PartRole::kData);
  const auto nvfp4 = fp("nvfp4", 64, 4, 16, "F8_E4M3");
  ASSERT_TRUE(nvfp4.has_value()) << nvfp4.error().ToString();
  EXPECT_EQ(Named(*nvfp4, "w.scales").format.encoding, Encoding::kNvfp4);
  EXPECT_FALSE(Named(*nvfp4, "w.scales").format.params.tensor_scale);
  const auto mxfp8 = fp("mxfp8", 64, 8, 32, "F8_E8M0");
  ASSERT_TRUE(mxfp8.has_value()) << mxfp8.error().ToString();
  EXPECT_EQ(Named(*mxfp8, "w.weight").format.encoding, Encoding::kMxfp8);
  // A mode's own scale format only, and its own bits and group.
  EXPECT_EQ(RuleOf(fp("nvfp4", 64, 4, 16, "F8_E8M0")), Rule::kQuantization);
  EXPECT_EQ(RuleOf(fp("mxfp4", 64, 4, 32, "BF16")), Rule::kQuantization);
  EXPECT_EQ(RuleOf(ParseMlx(Shard(AffineModule("w", {2}, 64, 4, 32)),
                            R"({"model_type":"t","quantization":{"mode":"mxfp4","bits":8}})")),
            Rule::kConfig);
  EXPECT_EQ(RuleOf(ParseMlx(Shard(AffineModule("w", {2}, 64, 4, 32)),
                            R"({"model_type":"t","quantization":{"mode":"int4"}})")),
            Rule::kUnsupported);
}

TEST(ImportMlxTest, RefusesWhatItCannotDescribe) {
  const auto rule = [](const std::vector<Entry>& entries, std::string_view config = kMlxConfig) {
    return RuleOf(ParseMlx(Shard(entries), config));
  };
  const auto good = AffineModule("w", {2}, 64, 4, 32);
  EXPECT_EQ(rule(good), std::nullopt);
  // A module the config leaves unquantized, or with no scheme at all.
  EXPECT_EQ(rule(good, R"({"model_type":"t","quantization":{"group_size":32,"bits":4,"w":false}})"),
            Rule::kQuantization);
  EXPECT_EQ(rule(good, R"({"model_type":"t","quantization":{}})"), Rule::kConfig);
  EXPECT_EQ(rule(good, R"({"model_type":"t","quantization":{"bits":4}})"), Rule::kConfig);
  EXPECT_EQ(rule(good, R"({"model_type":"t","quantization":{"w":{"bits":4}}})"), Rule::kConfig);
  EXPECT_EQ(rule(good, R"({"model_type":"t","quantization":{"group_size":32,"bits":4,"w":1}})"),
            Rule::kConfig);
  EXPECT_EQ(rule(good, R"({"model_type":"t","quantization":{"group_size":32,"bits":9}})"),
            Rule::kConfig);
  EXPECT_EQ(rule(good, R"({"model_type":"t","quantization":{"group_size":0,"bits":4}})"),
            Rule::kConfig);
  EXPECT_EQ(rule(good, R"({"model_type":"t","quantization":{"group_size":32,"bits":"4"}})"),
            Rule::kConfig);
  EXPECT_EQ(rule(good, R"({"model_type":"t","quantization":[]})"), Rule::kConfig);
  EXPECT_EQ(rule(good, R"({"model_type":"t","quantization":{"group_size":32,"bits":4,"":true}})"),
            Rule::kConfig);
  // The scheme's bits or group against the parts' sizes.
  EXPECT_EQ(rule(good, R"({"model_type":"t","quantization":{"group_size":32,"bits":8}})"),
            Rule::kQuantization);
  EXPECT_EQ(rule(good, R"({"model_type":"t","quantization":{"group_size":12,"bits":4}})"),
            Rule::kQuantization);
  // Parts of other dtypes, shapes or ranks; biases missing or unlike the scales.
  EXPECT_EQ(rule({E("w.weight", "F16", {2, 16}), good[1], good[2]}), Rule::kQuantization);
  EXPECT_EQ(rule({good[0], E("w.scales", "U8", {2, 2}), E("w.biases", "U8", {2, 2})}),
            Rule::kQuantization);
  EXPECT_EQ(rule({good[0], good[1]}), Rule::kQuantization);
  EXPECT_EQ(rule({good[0], good[1], E("w.biases", "F16", {2, 2})}), Rule::kQuantization);
  EXPECT_EQ(rule({good[0], good[1], E("w.biases", "BF16", {1, 4})}), Rule::kQuantization);
  EXPECT_EQ(rule({good[0], E("w.scales", "BF16", {2, 3}), E("w.biases", "BF16", {2, 3})}),
            Rule::kQuantization);
  EXPECT_EQ(rule({good[0], E("w.scales", "BF16", {3, 2}), E("w.biases", "BF16", {3, 2})}),
            Rule::kQuantization);
  EXPECT_EQ(
      rule({E("w.weight", "U32", {16}), E("w.scales", "BF16", {2}), E("w.biases", "BF16", {2})}),
      Rule::kQuantization);
  // Codes of any unsigned width are the same bytes.
  EXPECT_EQ(rule({E("w.weight", "U8", {2, 32}), good[1], good[2]}), std::nullopt);
}

TEST(ImportMlxTest, EveryPrefixAndCorruptionIsRefusedOrConsistent) {
  const auto shard = Shard(Join(
      {AffineModule("m.q", {2}, 64, 4, 32), AffineModule("m.switch_mlp.up", {2, 2}, 64, 4, 32)}));
  ASSERT_TRUE(ParseMlx(shard, kMlxConfig).has_value());
  for (std::size_t n = 0; n < shard.size(); ++n) {
    EXPECT_EQ(RuleOf(ParseMlx(View(shard).first(n), kMlxConfig)), Rule::kContainer) << n;
  }
  Corrupt(shard, [](const std::vector<std::byte>& bytes) { return ParseMlx(bytes, kMlxConfig); });
}

// An unquantized MLX checkpoint is known by its shards' format: the
// safetensors reader hands it to MLX's (container "mlx", expert arrays).
TEST(ImportMlxTest, KnowsUnquantizedCheckpointsByTheirShards) {
  const std::vector<Entry> entries = {E("m.conv1d.weight", "BF16", {8, 4, 1}),
                                      E("m.switch_mlp.up_proj.weight", "BF16", {2, 4, 8})};
  const auto c = ParseSafetensors(Shard(entries, R"({"format":"mlx"})"), R"({"model_type":"t"})");
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->container, "mlx");
  EXPECT_TRUE(c->quantization.empty());
  // Dims as stored: MLX's channels-last [channels, kernel, 1].
  EXPECT_EQ(Named(*c, "m.conv1d.weight").dims, (std::vector<std::uint64_t>{8, 4, 1}));
  EXPECT_TRUE(Named(*c, "m.switch_mlp.up_proj.weight").experts);
  // Another writer's format, or none, is safetensors'.
  for (const std::string_view metadata : {R"({"format":"pt"})", R"({"other":"mlx"})", ""}) {
    const auto pt = ParseSafetensors(Shard(entries, metadata), R"({"model_type":"t"})");
    ASSERT_TRUE(pt.has_value()) << pt.error().ToString();
    EXPECT_EQ(pt->container, "safetensors") << metadata;
  }
}

// ---------------------------------------------------------------- EXL3

constexpr std::string_view kExl3Config =
    R"({"model_type":"qwen2","quantization_config":{"quant_method":"exl3","bits":4.0,
        "codebook":"mcg"}})";
// Without a stated codebook, each linear's markers give its own.
constexpr std::string_view kExl3MixedConfig =
    R"({"model_type":"qwen2","quantization_config":{"quant_method":"exl3","bits":4.0}})";

// An EXL3 linear of K inputs and N outputs at k bits a weight.
std::vector<Entry> Linear(const std::string& m, std::uint64_t k, std::uint64_t n,
                          std::uint64_t bits, std::string_view marker = "mcg") {
  std::vector<Entry> out = {E(m + ".trellis", "I16", {k / 16, n / 16, 16 * bits}),
                            E(m + ".suh", "F16", {k}), E(m + ".svh", "F16", {n})};
  if (!marker.empty()) {
    out.push_back(E(m + "." + std::string(marker), "I32", {}));
  }
  return out;
}

TEST(ImportExl3Test, PairsTrellisesWithEachCodebook) {
  const auto shard =
      Shard(Join({Linear("l.q_proj", 32, 48, 4),
                  Linear("l.k_proj", 32, 16, 5, "mul1"),
                  Linear("lm_head", 16, 64, 8, ""),
                  {E("l.q_proj.bias", "F16", {48}), E("embed.weight", "BF16", {10, 32}),
                   E("orphan.suh", "F16", {8})}}));
  const auto c = ParseExl3(shard, kExl3MixedConfig);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->container, "exl3");
  EXPECT_EQ(c->quantization, "exl3");
  ExpectConsistent(*c);
  const format::TensorFormat q{.encoding = Encoding::kExl3Trellis,
                               .params = {.k_bits = 4, .codebook = format::Codebook::kMcg},
                               .layout = Layout::kExl3Tiles,
                               .shape = {.ne = {32, 48, 1, 1}, .rank = 2}};
  for (const auto& [name, part] : {std::pair{"l.q_proj.trellis", PartRole::kCodes},
                                   std::pair{"l.q_proj.suh", PartRole::kInputSigns},
                                   std::pair{"l.q_proj.svh", PartRole::kOutputSigns},
                                   std::pair{"l.q_proj.mcg", PartRole::kCodebookMarker}}) {
    EXPECT_EQ(Named(*c, name).format, q) << name;
    EXPECT_EQ(Named(*c, name).part, part) << name;
  }
  EXPECT_EQ(Named(*c, "l.k_proj.trellis").format.params.codebook, format::Codebook::kMul1);
  EXPECT_EQ(Named(*c, "l.k_proj.mul1").part, PartRole::kCodebookMarker);
  const format::TensorFormat& head = Named(*c, "lm_head.trellis").format;
  EXPECT_EQ(head.params.codebook, format::Codebook::k3Inst);
  EXPECT_EQ(head.params.k_bits, 8);
  EXPECT_EQ(Named(*c, "l.q_proj.bias").format.encoding, Encoding::kF16);
  EXPECT_EQ(Named(*c, "orphan.suh").part, PartRole::kData);
  EXPECT_EQ(c->FindValue("quantization_config.bits"), nullptr);
}

TEST(ImportExl3Test, RefusesWhatItCannotDescribe) {
  const auto rule = [](const std::vector<Entry>& entries, std::string_view config = kExl3Config) {
    return RuleOf(ParseExl3(Shard(entries), config));
  };
  const auto good = Linear("w", 32, 16, 4);
  EXPECT_EQ(rule(good), std::nullopt);
  // Rates with no format: above 8 bits, non-half-integer; half-integer (e.g. 2.5 bits = 40) is
  // supported on mul1 and refused on mcg.
  EXPECT_EQ(rule(Linear("w", 32, 16, 9)), Rule::kUnsupported);
  EXPECT_EQ(rule({E("w.trellis", "I16", {2, 1, 40}), good[1], good[2], good[3]}),
            Rule::kUnsupported);
  EXPECT_EQ(rule({E("w.trellis", "I16", {2, 1, 40}), good[1], good[2], E("w.mul1", "I32", {})},
                 kExl3MixedConfig),
            std::nullopt);
  EXPECT_EQ(rule({E("w.trellis", "I16", {2, 1, 36}), good[1], good[2]}), Rule::kUnsupported);
  // A trellis of another dtype or rank; its signs missing, packed, or not
  // F16 of its sides; both markers; a marker of other than 4 bytes.
  EXPECT_EQ(rule({E("w.trellis", "U16", {2, 1, 64}), good[1], good[2]}), Rule::kQuantization);
  EXPECT_EQ(rule({E("w.trellis", "I16", {2, 64}), good[1], good[2]}), Rule::kQuantization);
  EXPECT_EQ(rule({good[0], good[1]}), Rule::kQuantization);
  EXPECT_EQ(rule({good[0], E("w.su", "I16", {2}), E("w.sv", "I16", {1})}), Rule::kUnsupported);
  EXPECT_EQ(rule({good[0], E("w.suh", "F32", {32}), good[2]}), Rule::kQuantization);
  EXPECT_EQ(rule({good[0], E("w.suh", "F16", {48}), good[2]}), Rule::kQuantization);
  EXPECT_EQ(rule({good[0], good[1], E("w.svh", "F16", {32})}), Rule::kQuantization);
  EXPECT_EQ(rule(Join({good, {E("w.mul1", "I32", {})}})), Rule::kQuantization);
  EXPECT_EQ(rule({good[0], good[1], good[2], E("w.mcg", "I64", {})}), Rule::kQuantization);
  // Unpacked signs beside packed ones: upstream reads the unpacked.
  EXPECT_EQ(rule(Join({good, {E("w.su", "I16", {2})}})), std::nullopt);
  // Sign vectors of any shape holding their side's values.
  EXPECT_EQ(rule({good[0], E("w.suh", "F16", {2, 16}), good[2], good[3]}), std::nullopt);
  // Not an EXL3 config.
  EXPECT_EQ(rule(good, R"({"model_type":"t"})"), Rule::kConfig);
  // EXL3's and MLX's quantization both: ambiguous.
  EXPECT_EQ(rule(good, R"({"model_type":"t","quantization_config":{"quant_method":"exl3"},
                          "quantization":{"group_size":32,"bits":4}})"),
            Rule::kConfig);
  // The safetensors reader leaves EXL3 to its own reader.
  EXPECT_EQ(RuleOf(ParseSafetensors(Shard(good), kExl3Config)), Rule::kUnsupported);
}

TEST(ImportExl3Test, EveryPrefixAndCorruptionIsRefusedOrConsistent) {
  const auto shard = Shard(Join({Linear("a", 32, 16, 4), Linear("b", 16, 32, 2, "")}));
  ASSERT_TRUE(ParseExl3(shard, kExl3MixedConfig).has_value());
  for (std::size_t n = 0; n < shard.size(); ++n) {
    EXPECT_EQ(RuleOf(ParseExl3(View(shard).first(n), kExl3MixedConfig)), Rule::kContainer) << n;
  }
  Corrupt(shard,
          [](const std::vector<std::byte>& bytes) { return ParseExl3(bytes, kExl3MixedConfig); });
}

// ---------------------------------------------------------------- diffusers

TEST(ImportDiffusersTest, ParsesModelIndex) {
  const auto index = ParseModelIndex(R"({
    "_class_name": "QwenImagePipeline", "_diffusers_version": "0.37.0",
    "vae": ["diffusers", "AutoencoderKL"], "text_encoder": ["transformers", "Qwen3VL"],
    "safety_checker": [null, null], "requires_safety_checker": false,
    "pair": [1, 2], "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"]})");
  ASSERT_TRUE(index.has_value()) << index.error().ToString();
  EXPECT_EQ(index->architecture, "QwenImagePipeline");
  EXPECT_EQ(index->roles, (std::vector<std::string>{"scheduler", "text_encoder", "vae"}));
  const auto vae = std::ranges::find(index->metadata, "vae", &MetaEntry::key);
  ASSERT_NE(vae, index->metadata.end());
  EXPECT_EQ(std::get<std::vector<std::string>>(vae->value),
            (std::vector<std::string>{"diffusers", "AutoencoderKL"}));
  const auto rule = [](std::string_view text) {
    return Failed(ParseModelIndex(text), &Error::rule);
  };
  EXPECT_EQ(rule("{"), Rule::kConfig);
  EXPECT_EQ(rule("[]"), Rule::kConfig);
  EXPECT_EQ(rule(R"({"vae":["d","V"]})"), Rule::kConfig);
  EXPECT_EQ(rule(R"({"_class_name":""})"), Rule::kConfig);
  // Component names that are not roles (or paths).
  for (const std::string_view key : {"../vae", "Vae", "v/ae", "9vae", "vae.x"}) {
    EXPECT_EQ(rule(std::format(R"({{"_class_name":"P","{}":["d","V"]}})", key)), Rule::kConfig)
        << key;
  }
  EXPECT_EQ(rule(std::format(R"({{"_class_name":"P","{}":["d","V"]}})", std::string(65, 'a'))),
            Rule::kConfig);
  std::string many = R"({"_class_name":"P")";
  for (std::size_t i = 0; i <= kMaxPipelineEntries; ++i) {
    many += std::format(R"(,"c{}":["d","V"])", i);
  }
  EXPECT_EQ(rule(many + "}"), Rule::kBounds);
  EXPECT_EQ(rule(std::string(kMaxModelIndexBytes + 1, ' ')), Rule::kBounds);
}

using ImportDiffusersFilesTest = ScratchTest;

TEST_F(ImportDiffusersFilesTest, ReadsComponentsAndKeptFiles) {
  const std::filesystem::path p = dir_ / "pipeline";
  Write(p / "model_index.json", R"({"_class_name":"P","_diffusers_version":"0.37.0",
      "text_encoder":["transformers","T"],"transformer":["diffusers","D"],"vae":["diffusers","V"],
      "scheduler":["diffusers","S"],"tokenizer":["transformers","K"],"absent":[null,null]})");
  Write(p / "README.md", std::string_view("not kept"));
  // A transformers component, sharded.
  Write(p / "text_encoder" / "config.json", R"({"model_type":"qwen3_vl"})");
  Write(p / "text_encoder" / "model-1.safetensors", Shard({E("a", "BF16", {4})}));
  Write(p / "text_encoder" / "model-2.safetensors", Shard({E("b", "BF16", {2})}));
  Write(p / "text_encoder" / "model.safetensors.index.json",
        Index({{"a", "model-1.safetensors"}, {"b", "model-2.safetensors"}}));
  // Diffusers components, sharded and not.
  Write(p / "transformer" / "config.json", R"({"_class_name":"D","num_layers":2})");
  Write(p / "transformer" / "diffusion_pytorch_model-1.safetensors", Shard({E("x", "BF16", {4})}));
  Write(p / "transformer" / "diffusion_pytorch_model.safetensors.index.json",
        Index({{"x", "diffusion_pytorch_model-1.safetensors"}}));
  Write(p / "vae" / "config.json", R"({"_class_name":"V"})");
  Write(p / "vae" / "diffusion_pytorch_model.safetensors", Shard({E("y", "F32", {3})}));
  // Files kept as they are, a subdirectory left out.
  Write(p / "scheduler" / "scheduler_config.json", std::string_view("{}"));
  Write(p / "tokenizer" / "vocab.json", std::string_view("{}"));
  Write(p / "tokenizer" / "merges.txt", std::string_view("a b"));
  Write(p / "tokenizer" / "sub" / "x.json", std::string_view("{}"));

  const auto c = ReadCheckpoint(p);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->container, "diffusers");
  EXPECT_EQ(c->architecture, "P");
  EXPECT_TRUE(c->tensors.empty());
  ASSERT_NE(c->FindValue("_diffusers_version"), nullptr);
  ASSERT_EQ(c->components.size(), 3U);
  EXPECT_EQ(c->components[0].role, "text_encoder");
  EXPECT_EQ(c->components[0].architecture, "qwen3_vl");
  EXPECT_EQ(c->components[0].container, "safetensors");
  EXPECT_EQ(c->components[0].tensors.size(), 2U);
  EXPECT_EQ(c->components[1].role, "transformer");
  EXPECT_EQ(c->components[1].architecture, "D");
  ASSERT_NE(c->components[1].FindValue("num_layers"), nullptr);
  EXPECT_EQ(c->components[1].files[0].name, "diffusion_pytorch_model-1.safetensors");
  EXPECT_EQ(c->components[2].role, "vae");
  EXPECT_EQ(c->components[2].files[0].name, "diffusion_pytorch_model.safetensors");
  std::vector<std::string> files;
  for (const SourceFile& f : c->files) {
    files.push_back(f.name);
  }
  EXPECT_EQ(files, (std::vector<std::string>{"model_index.json", "scheduler/scheduler_config.json",
                                             "tokenizer/merges.txt", "tokenizer/vocab.json"}));
  EXPECT_TRUE(c->skipped.empty());
  EXPECT_EQ(c->files[2].bytes, 3U);
  // A component read alone is an ordinary safetensors checkpoint.
  const auto vae = ReadCheckpoint(p / "vae");
  ASSERT_TRUE(vae.has_value()) << vae.error().ToString();
  EXPECT_EQ(vae->architecture, "V");
}

TEST_F(ImportDiffusersFilesTest, RefusesPipelinesItCannotDescribe) {
  const std::filesystem::path p = dir_ / "pipeline";
  const auto rule = [&] { return RuleOf(ReadDiffusers(p)); };
  Write(p / "model_index.json", R"({"_class_name":"P","vae":["d","V"],"scheduler":["d","S"]})");
  Write(p / "vae" / "config.json", R"({"_class_name":"V"})");
  Write(p / "vae" / "diffusion_pytorch_model.safetensors", Shard({E("y", "F32", {3})}));
  Write(p / "scheduler" / "scheduler_config.json", std::string_view("{}"));
  ASSERT_EQ(rule(), std::nullopt);
  // Weights under both names.
  Write(p / "vae" / "model.safetensors", Shard({E("y", "F32", {3})}));
  EXPECT_EQ(rule(), Rule::kShards);
  std::filesystem::remove(p / "vae" / "model.safetensors");
  // A component's directory missing. One others could change is read
  // (D-073 as amended on 2026-10-09).
  std::filesystem::rename(p / "scheduler", p / "s");
  EXPECT_EQ(rule(), Rule::kFileType);
  std::filesystem::rename(p / "s", p / "scheduler");
  ::chmod((p / "scheduler").c_str(), 0777);
  ::chmod((p / "scheduler" / "scheduler_config.json").c_str(), 0666);
  EXPECT_EQ(rule(), std::nullopt);
  ::chmod((p / "scheduler").c_str(), 0755);
  ::chmod((p / "scheduler" / "scheduler_config.json").c_str(), 0644);
  // A kept file whose name has a control character.
  Write(p / "scheduler" / "a\x01.json", std::string_view("{}"));
  EXPECT_EQ(rule(), Rule::kFileType);
  std::filesystem::remove(p / "scheduler" / "a\x01.json");
  // A kept file linking to nothing (a blob a cache never fetched) is not
  // silently left out; a FIFO is not a file to keep and is passed over.
  std::filesystem::create_symlink("../blobs/never-fetched", p / "scheduler" / "extra.json");
  EXPECT_EQ(rule(), Rule::kFileType);
  std::filesystem::remove(p / "scheduler" / "extra.json");
  ASSERT_EQ(::mkfifo((p / "scheduler" / "fifo.json").c_str(), 0600), 0);
  EXPECT_EQ(rule(), std::nullopt);
  std::filesystem::remove(p / "scheduler" / "fifo.json");
  // A component's own refusal is the pipeline's.
  Write(p / "vae" / "config.json", R"({"nothing":1})");
  EXPECT_EQ(rule(), Rule::kConfig);
  Write(p / "vae" / "config.json", R"({"_class_name":"V"})");
  // No component with weights; no model_index.json.
  Write(p / "model_index.json", R"({"_class_name":"P","scheduler":["d","S"]})");
  EXPECT_EQ(rule(), Rule::kConfig);
  std::filesystem::remove(p / "model_index.json");
  EXPECT_EQ(rule(), Rule::kFileType);
  // A component directory with its own model_index.json is not read as a
  // pipeline.
  Write(p / "model_index.json", R"({"_class_name":"P","vae":["d","V"]})");
  Write(p / "vae" / "model_index.json", R"({"_class_name":"Q","vae":["d","V"]})");
  const auto c = ReadDiffusers(p);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->components.at(0).container, "safetensors");
}

TEST_F(ImportDiffusersFilesTest, BoundsTheDirectoriesItLists) {
  const std::filesystem::path p = dir_ / "pipeline";
  Write(p / "model_index.json", R"({"_class_name":"P","vae":["d","V"],"tokenizer":["t","T"]})");
  Write(p / "vae" / "config.json", R"({"_class_name":"V"})");
  Write(p / "vae" / "diffusion_pytorch_model.safetensors", Shard({E("y", "F32", {3})}));
  // Kept files: at most kMaxPipelineFiles.
  for (std::size_t i = 0; i < kMaxPipelineFiles; ++i) {
    Write(p / "tokenizer" / std::format("f{}", i), std::string_view("{}"));
  }
  const auto c = ReadDiffusers(p);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->files.size(), 1 + kMaxPipelineFiles);
  Write(p / "tokenizer" / "one_more", std::string_view("{}"));
  EXPECT_EQ(RuleOf(ReadDiffusers(p)), Rule::kBounds);
  std::filesystem::remove(p / "tokenizer" / "one_more");
  // Entries listed: at most kMaxPipelineDirectoryEntries, directories too.
  std::error_code error;
  for (std::size_t i = kMaxPipelineFiles; i < kMaxPipelineDirectoryEntries; ++i) {
    std::filesystem::create_directory(p / "tokenizer" / std::format("d{}", i), error);
  }
  EXPECT_TRUE(ReadDiffusers(p).has_value());
  std::filesystem::create_directory(p / "tokenizer" / "one_more", error);
  EXPECT_EQ(RuleOf(ReadDiffusers(p)), Rule::kBounds);
}

TEST_F(ImportDiffusersFilesTest, ComponentsStayInsideThePipelineAndNameThemselves) {
  const std::filesystem::path p = dir_ / "pipeline";
  Write(p / "model_index.json", R"({"_class_name":"P","unet":["d","U"],"vae":["d","V"]})");
  Write(p / "unet" / "config.json", R"({"_class_name":"U"})");
  Write(p / "unet" / "diffusion_pytorch_model.safetensors", Shard({E("u", "F32", {3})}));
  Write(dir_ / "elsewhere" / "config.json", R"({"_class_name":"V"})");
  Write(dir_ / "elsewhere" / "diffusion_pytorch_model.safetensors", Shard({E("y", "F32", {3})}));
  std::error_code error;
  // A component directory linked out of the pipeline: an escape.
  std::filesystem::create_directory_symlink("../elsewhere", p / "vae", error);
  ASSERT_FALSE(error) << error.message();
  auto c = ReadDiffusers(p);
  ASSERT_FALSE(c.has_value());
  EXPECT_EQ(c.error().rule, Rule::kEscape);
  EXPECT_EQ(c.error().component, 1U);  // vae: roles unet, vae
  EXPECT_TRUE(c.error().ToString().contains("(component 1)")) << c.error().ToString();
  // Linked to the pipeline itself: not beneath it either.
  std::filesystem::remove(p / "vae");
  std::filesystem::create_directory_symlink(".", p / "vae", error);
  EXPECT_EQ(RuleOf(ReadDiffusers(p)), Rule::kEscape);
  // Linked inside the pipeline: read.
  std::filesystem::remove(p / "vae");
  std::filesystem::rename(dir_ / "elsewhere", p / "vae_real");
  std::filesystem::create_directory_symlink("vae_real", p / "vae", error);
  c = ReadDiffusers(p);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->components.at(1).architecture, "V");
  // An error inside a component names it, beside its own file and item.
  Write(p / "vae_real" / "diffusion_pytorch_model.safetensors", RawShard("{", 0));
  c = ReadDiffusers(p);
  EXPECT_EQ(RuleOf(c), Rule::kContainer);
  EXPECT_EQ(Failed(c, &Error::component), 1U);
  EXPECT_EQ(Failed(c, &Error::file), 0U);
}

TEST_F(ImportDiffusersFilesTest, ReadsAVariantWhenItIsTheOnlyWeights) {
  const std::filesystem::path p = dir_ / "pipeline";
  Write(p / "model_index.json", R"({"_class_name":"P","vae":["d","V"],"text_encoder":["t","T"]})");
  Write(p / "vae" / "config.json", R"({"_class_name":"V"})");
  Write(p / "vae" / "diffusion_pytorch_model.fp16.safetensors", Shard({E("y", "F16", {3})}));
  // transformers' sharded variant: the index's name ends .<v>.json, its
  // shards' names are the index's.
  Write(p / "text_encoder" / "config.json", R"({"model_type":"t5"})");
  Write(p / "text_encoder" / "model.fp16-00001-of-00002.safetensors", Shard({E("a", "F16", {2})}));
  Write(p / "text_encoder" / "model.fp16-00002-of-00002.safetensors", Shard({E("b", "F16", {2})}));
  Write(p / "text_encoder" / "model.safetensors.index.fp16.json",
        Index({{"a", "model.fp16-00001-of-00002.safetensors"},
               {"b", "model.fp16-00002-of-00002.safetensors"}}));
  auto c = ReadDiffusers(p);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->components.at(0).role, "text_encoder");
  EXPECT_EQ(c->components.at(0).tensors.size(), 2U);
  EXPECT_EQ(c->components.at(0).files.back().name, "model.safetensors.index.fp16.json");
  EXPECT_EQ(c->components.at(1).files.at(0).name, "diffusion_pytorch_model.fp16.safetensors");
  // Two variants and no default: ambiguous.
  Write(p / "vae" / "diffusion_pytorch_model.bf16.safetensors", Shard({E("y", "BF16", {3})}));
  c = ReadDiffusers(p);
  EXPECT_EQ(RuleOf(c), Rule::kShards);
  EXPECT_EQ(Failed(c, &Error::component), 1U);
  // With the default beside them, the default (as diffusers loads it).
  Write(p / "vae" / "diffusion_pytorch_model.safetensors", Shard({E("y", "F32", {3})}));
  c = ReadDiffusers(p);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->components.at(1).files.at(0).name, "diffusion_pytorch_model.safetensors");
  EXPECT_EQ(c->components.at(1).tensors.at(0).dtype, "F32");
  // A variant of each base: ambiguous too; nothing but non-variants: none.
  std::filesystem::remove(p / "vae" / "diffusion_pytorch_model.safetensors");
  std::filesystem::remove(p / "vae" / "diffusion_pytorch_model.bf16.safetensors");
  Write(p / "vae" / "model.fp16.safetensors", Shard({E("y", "F16", {3})}));
  EXPECT_EQ(RuleOf(ReadDiffusers(p)), Rule::kShards);
  std::filesystem::remove(p / "vae" / "model.fp16.safetensors");
  std::filesystem::remove(p / "vae" / "diffusion_pytorch_model.fp16.safetensors");
  Write(p / "vae" / "diffusion_pytorch_model.fp-16.safetensors", Shard({E("y", "F16", {3})}));
  Write(p / "vae" / "diffusion_pytorch_model.bin", std::string_view("x"));
  EXPECT_EQ(RuleOf(ReadDiffusers(p)), Rule::kFileType);
}

TEST_F(ImportDiffusersFilesTest, BoundsTheBytesItKeeps) {
  const std::filesystem::path p = dir_ / "pipeline";
  Write(p / "model_index.json", R"({"_class_name":"P","vae":["d","V"],"tokenizer":["t","T"]})");
  Write(p / "vae" / "config.json", R"({"_class_name":"V"})");
  Write(p / "vae" / "diffusion_pytorch_model.safetensors", Shard({E("y", "F32", {3})}));
  // Kept files are opened, not read: sparse files of their sizes.
  const auto sized = [&](const std::string& name, std::uint64_t bytes) {
    Write(p / "tokenizer" / name, std::string_view(""));
    std::filesystem::resize_file(p / "tokenizer" / name, bytes);
  };
  sized("a", kMaxPipelineFileBytes);
  sized("b", kMaxPipelineFilesBytes - kMaxPipelineFileBytes);
  ASSERT_TRUE(ReadDiffusers(p).has_value());
  sized("c", 1);
  EXPECT_EQ(RuleOf(ReadDiffusers(p)), Rule::kBounds);
  std::filesystem::remove(p / "tokenizer" / "c");
  sized("a", kMaxPipelineFileBytes + 1);
  sized("b", 0);
  EXPECT_EQ(RuleOf(ReadDiffusers(p)), Rule::kBounds);
}

// ---------------------------------------------------------------- claims

using ImportClaimsTest = ScratchTest;

TEST_F(ImportClaimsTest, EachDirectoryGoesToItsReader) {
  const auto container = [&](const std::filesystem::path& p) {
    const auto c = ReadCheckpoint(p);
    EXPECT_TRUE(c.has_value()) << p << ": " << c.error().ToString();
    return c ? c->container : std::string();
  };
  Write(dir_ / "mlx" / "config.json", std::string(kMlxConfig));
  Write(dir_ / "mlx" / "model.safetensors", Shard(AffineModule("w", {2}, 64, 4, 32)));
  EXPECT_EQ(container(dir_ / "mlx"), "mlx");
  EXPECT_EQ(RuleOf(ReadSafetensors(dir_ / "mlx")), Rule::kUnsupported);
  Write(dir_ / "exl3" / "config.json", std::string(kExl3Config));
  Write(dir_ / "exl3" / "model.safetensors", Shard(Linear("w", 32, 16, 4)));
  EXPECT_EQ(container(dir_ / "exl3"), "exl3");
  Write(dir_ / "plain" / "config.json", std::string_view(R"({"model_type":"t"})"));
  Write(dir_ / "plain" / "model.safetensors", Shard({E("a", "F32", {2})}));
  EXPECT_EQ(container(dir_ / "plain"), "safetensors");
  // An MLX or EXL3 config.json that cannot be read is the safetensors
  // reader's to refuse (no reader claims on what it could not check).
  std::filesystem::remove(dir_ / "mlx" / "config.json");
  std::filesystem::create_directory(dir_ / "mlx" / "config.json");
  EXPECT_EQ(RuleOf(ReadCheckpoint(dir_ / "mlx")), Rule::kFileType);
  // A reader called directly on another's checkpoint.
  EXPECT_EQ(RuleOf(ReadExl3(dir_ / "plain")), Rule::kConfig);
  const auto unquantized = ReadMlx(dir_ / "plain");
  ASSERT_TRUE(unquantized.has_value()) << unquantized.error().ToString();
  EXPECT_EQ(unquantized->container, "mlx");
  EXPECT_TRUE(unquantized->quantization.empty());
}

// An unquantized MLX directory (its shards say "mlx") is MLX's; shards of
// MLX's format beside another's are refused.
TEST_F(ImportClaimsTest, ShardFormatsMakeADirectoryMlx) {
  const std::filesystem::path p = dir_ / "mlx";
  Write(p / "config.json", std::string_view(R"({"model_type":"t"})"));
  Write(p / "model-1.safetensors", Shard({E("a", "BF16", {4})}, R"({"format":"mlx"})"));
  Write(p / "model-2.safetensors", Shard({E("b", "BF16", {4})}, R"({"format":"mlx"})"));
  Write(p / "model.safetensors.index.json",
        Index({{"a", "model-1.safetensors"}, {"b", "model-2.safetensors"}}));
  const auto c = ReadCheckpoint(p);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->container, "mlx");
  Write(p / "model-2.safetensors", Shard({E("b", "BF16", {4})}, R"({"format":"pt"})"));
  EXPECT_EQ(RuleOf(ReadCheckpoint(p)), Rule::kShards);
  Write(p / "model-2.safetensors", Shard({E("b", "BF16", {4})}));
  EXPECT_TRUE(ReadCheckpoint(p).has_value());
}

// A reader holds each file open only while it reads it: more shards than
// the usual soft open-file limit (1,024, systemd's for a service) read
// without raising it, and their bytes read back.
TEST_F(ImportClaimsTest, ReadsMoreShardsThanTheUsualSoftLimit) {
  rlimit limit{};
  ASSERT_EQ(::getrlimit(RLIMIT_NOFILE, &limit), 0);
  constexpr std::size_t kShardCount = 1100;
  if (limit.rlim_max != RLIM_INFINITY && limit.rlim_max < kShardCount + 256) {
    GTEST_SKIP() << "an open-file hard limit of " << limit.rlim_max;
  }
  struct Restore {
    rlimit saved;
    ~Restore() { ::setrlimit(RLIMIT_NOFILE, &saved); }
  } restore{limit};
  rlimit low = limit;
  low.rlim_cur = 1024;
  ASSERT_EQ(::setrlimit(RLIMIT_NOFILE, &low), 0);
  const std::filesystem::path p = dir_ / "many";
  Write(p / "config.json", std::string_view(R"({"model_type":"t"})"));
  std::map<std::string, std::string> index;
  for (std::size_t i = 0; i < kShardCount; ++i) {
    const std::string shard = std::format("model-{:05}.safetensors", i);
    const std::string tensor = std::format("t{}", i);
    Write(p / shard, Shard({E(tensor, "U8", {1})}));
    index.emplace(tensor, shard);
  }
  Write(p / "model.safetensors.index.json", Index(index));
  const auto c = ReadCheckpoint(p);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->files.size(), kShardCount + 2);
  rlimit after{};
  ASSERT_EQ(::getrlimit(RLIMIT_NOFILE, &after), 0);
  EXPECT_EQ(after.rlim_cur, 1024U);
  std::vector<std::byte> one(1);
  const Tensor* last = c->FindTensor(std::format("t{}", kShardCount - 1));
  ASSERT_NE(last, nullptr);
  EXPECT_TRUE(c->Read(last->extent, 0, one).has_value());
}

// A file a pipeline keeps verbatim must resolve inside it (files.h): one
// a cloned repository links to a file elsewhere is left out and named, not
// refused; a Hugging Face cache's snapshot links into its blobs are kept.
TEST_F(ImportDiffusersFilesTest, SkipsKeptFilesThatResolveOutside) {
  const std::filesystem::path cache = dir_ / "models--org--pipeline";
  const std::filesystem::path p = cache / "snapshots" / "0123abcd";
  Write(p / "model_index.json", R"({"_class_name":"P","vae":["d","V"],"tokenizer":["t","T"]})");
  Write(p / "vae" / "config.json", R"({"_class_name":"V"})");
  Write(p / "vae" / "diffusion_pytorch_model.safetensors", Shard({E("y", "F32", {3})}));
  Write(cache / "blobs" / "f00d", std::string_view("{\"vocab\":1}"));
  std::filesystem::create_directories(p / "tokenizer");
  std::filesystem::create_symlink("../../../blobs/f00d", p / "tokenizer" / "vocab.json");
  Write(dir_ / "secret", std::string_view("the user's own"));
  std::filesystem::create_symlink(dir_ / "secret", p / "tokenizer" / "planted.txt");
  const auto c = ReadDiffusers(p);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  std::vector<std::string> files;
  for (const SourceFile& f : c->files) {
    files.push_back(f.name);
  }
  EXPECT_EQ(files, (std::vector<std::string>{"model_index.json", "tokenizer/vocab.json"}));
  ASSERT_EQ(c->skipped.size(), 1U);
  EXPECT_EQ(c->skipped[0].name, "tokenizer/planted.txt");
  EXPECT_EQ(c->skipped[0].reason, "resolves outside the checkpoint");
}

TEST(ImportSafetensorsTest, ModelOptGgmlPackedValidationAndBlockConfigsHardening) {
  // Valid ModelOpt MIXED_PRECISION Q8_0 + IQ2_XXS GGML-packed weights + block_configs.
  const std::string valid_cfg = R"({
    "model_type": "nemotron_h_puzzle",
    "block_configs": [
      {"block_type": "mamba"},
      {"block_type": "moe", "n_routed_experts": 4, "num_experts_per_tok": 2}
    ],
    "quantization_config": {
      "quant_method": "modelopt",
      "quant_algo": "MIXED_PRECISION",
      "quantized_layers": {
        "q": {"quant_algo": "Q8_0", "group_size": 32, "block_payload_bytes": 34, "packing": "ggml"},
        "e": {"quant_algo": "IQ2_XXS", "group_size": 256, "block_payload_bytes": 66, "packing": "ggml"}
      }
    }
  })";
  const auto valid_shard =
      Shard({E("q.weight", "U8", {4, 2, 34}), E("e.weight", "U8", {8, 1, 66})});
  const auto ok = ParseSafetensors(valid_shard, valid_cfg);
  ASSERT_TRUE(ok.has_value()) << ok.error().ToString();
  const Tensor* q = ok->FindTensor("q.weight");
  const Tensor* e = ok->FindTensor("e.weight");
  ASSERT_NE(q, nullptr);
  ASSERT_NE(e, nullptr);
  EXPECT_EQ(q->format.encoding, format::Encoding::kQ8_0);
  EXPECT_EQ(q->format.layout, format::Layout::kGgmlBlocks);
  EXPECT_EQ(q->format.shape.ne[0], 64U);
  EXPECT_EQ(q->format.shape.ne[1], 4U);
  EXPECT_EQ(e->format.encoding, format::Encoding::kIQ2_XXS);
  EXPECT_EQ(e->format.layout, format::Layout::kGgmlBlocks);
  EXPECT_EQ(e->format.shape.ne[0], 256U);
  EXPECT_EQ(e->format.shape.ne[1], 8U);

  // Non-string packing refused as kConfig.
  const std::string bad_packing = R"({
    "model_type": "nemotron_h_puzzle",
    "quantization_config": {
      "quant_method": "modelopt",
      "quant_algo": "MIXED_PRECISION",
      "quantized_layers": {"q": {"quant_algo": "Q8_0", "packing": 123}}
    }
  })";
  const auto r_pack = ParseSafetensors(Shard({E("q.weight", "U8", {4, 2, 34})}), bad_packing);
  ASSERT_FALSE(r_pack.has_value());
  EXPECT_EQ(r_pack.error().rule, Rule::kConfig);

  // Malformed block_bytes refused as kQuantization.
  const auto r_blk = ParseSafetensors(Shard({E("q.weight", "U8", {4, 2, 32})}), valid_cfg);
  ASSERT_FALSE(r_blk.has_value());
  EXPECT_EQ(r_blk.error().rule, Rule::kQuantization);

  // GGML-packed weight with .weight_scale companion refused as kQuantization.
  const auto r_scale = ParseSafetensors(
      Shard({E("q.weight", "U8", {4, 2, 34}), E("q.weight_scale", "F32", {1})}), valid_cfg);
  ASSERT_FALSE(r_scale.has_value());
  EXPECT_EQ(r_scale.error().rule, Rule::kQuantization);

  // Empty (skipped) GGML-packed weight refused as kQuantization.
  const auto r_empty = ParseSafetensors(Shard({E("q.weight", "U8", {0, 2, 34})}), valid_cfg);
  ASSERT_FALSE(r_empty.has_value());
  EXPECT_EQ(r_empty.error().rule, Rule::kQuantization);

  // block_configs empty member name refused as kConfig.
  const auto r_empty_key = ParseSafetensors(Shard({E("w", "F32", {4})}),
                                            R"({"model_type":"m","block_configs":[{"":1}]})");
  ASSERT_FALSE(r_empty_key.has_value());
  EXPECT_EQ(r_empty_key.error().rule, Rule::kConfig);

  // block_configs mixed-type field refused as kConfig.
  const auto r_mixed = ParseSafetensors(
      Shard({E("w", "F32", {4})}), R"({"model_type":"m","block_configs":[{"a":1},{"a":"two"}]})");
  ASSERT_FALSE(r_mixed.has_value());
  EXPECT_EQ(r_mixed.error().rule, Rule::kConfig);

  // block_configs >64 fields refused as kBounds.
  std::string many_fields = R"({"model_type":"m","block_configs":[{)";
  for (int i = 0; i < 65; ++i) {
    if (i > 0) many_fields += ',';
    many_fields += std::format(R"("f{}":{})", i, i);
  }
  many_fields += "}]}";
  const auto r_fields = ParseSafetensors(Shard({E("w", "F32", {4})}), many_fields);
  ASSERT_FALSE(r_fields.has_value());
  EXPECT_EQ(r_fields.error().rule, Rule::kBounds);
}

TEST_F(ScratchTest, SafetensorsDiscoversTokenizerCompatAndTiktokenFallback) {
  // Case 1: Checkpoint with root tiktoken.model + tokenizer_config.json and
  // tokenizer-compat/{tokenizer.json, chat_template.jinja, tokenizer_config.json} (Qwen4 layout).
  const auto compat_dir = dir_ / "qwen4_compat";
  Write(compat_dir / "config.json", R"({"model_type":"qwen4"})");
  Write(compat_dir / "model.safetensors", Shard({E("w", "F32", {4})}));
  Write(compat_dir / "tiktoken.model", std::string_view("IQ== 0\n"));
  Write(compat_dir / "tokenizer_config.json", R"({"tokenizer_class":"Qwen4Tokenizer"})");
  Write(compat_dir / "tokenizer-compat" / "tokenizer.json", R"({"version":"1.0"})");
  Write(compat_dir / "tokenizer-compat" / "chat_template.jinja",
        std::string_view("{{ messages }}"));
  Write(compat_dir / "tokenizer-compat" / "tokenizer_config.json",
        R"({"tokenizer_class":"TokenizersBackend"})");

  const auto c1 = ReadCheckpoint(compat_dir);
  ASSERT_TRUE(c1.has_value()) << c1.error().ToString();
  std::map<std::string, std::filesystem::path> kept1;
  for (const SourceFile& f : c1->files) kept1.emplace(f.name, f.path);
  EXPECT_TRUE(kept1.contains("tokenizer.json"));
  EXPECT_EQ(kept1["tokenizer.json"].parent_path().filename(), "tokenizer-compat");
  EXPECT_TRUE(kept1.contains("chat_template.jinja"));
  EXPECT_EQ(kept1["chat_template.jinja"].parent_path().filename(), "tokenizer-compat");
  // Root tokenizer_config.json wins over tokenizer-compat/tokenizer_config.json.
  ASSERT_TRUE(kept1.contains("tokenizer_config.json"));
  EXPECT_EQ(kept1["tokenizer_config.json"].parent_path(), compat_dir);
  // tiktoken.model is omitted when tokenizer-compat/tokenizer.json supplies a fast tokenizer.
  EXPECT_FALSE(kept1.contains("tiktoken.model"));

  // Case 2: Checkpoint with tiktoken.model + tokenizer_config.json only (no tokenizer-compat/).
  const auto tik_dir = dir_ / "tiktoken_only";
  Write(tik_dir / "config.json", R"({"model_type":"qwen4"})");
  Write(tik_dir / "model.safetensors", Shard({E("w", "F32", {4})}));
  Write(tik_dir / "tiktoken.model", std::string_view("IQ== 0\n"));
  Write(tik_dir / "tokenizer_config.json", R"({"tokenizer_class":"Qwen4Tokenizer"})");

  const auto c2 = ReadCheckpoint(tik_dir);
  ASSERT_TRUE(c2.has_value()) << c2.error().ToString();
  std::set<std::string> kept2;
  for (const SourceFile& f : c2->files) kept2.insert(f.name);
  EXPECT_TRUE(kept2.contains("tiktoken.model"));
  EXPECT_TRUE(kept2.contains("tokenizer_config.json"));

  // Case 3: Symlink inside tokenizer-compat/ escaping the checkpoint tree is skipped,
  // and an escaped tokenizer-compat/tokenizer.json does NOT suppress root tiktoken.model.
  const auto esc_dir = dir_ / "compat_escape";
  Write(esc_dir / "config.json", R"({"model_type":"qwen4"})");
  Write(esc_dir / "model.safetensors", Shard({E("w", "F32", {4})}));
  Write(esc_dir / "tiktoken.model", std::string_view("IQ== 0\n"));
  Write(dir_ / "outside.jinja", std::string_view("secret"));
  Write(dir_ / "outside.json", std::string_view("{}"));
  std::filesystem::create_directories(esc_dir / "tokenizer-compat");
  std::filesystem::create_symlink(dir_ / "outside.jinja",
                                  esc_dir / "tokenizer-compat" / "chat_template.jinja");
  std::filesystem::create_symlink(dir_ / "outside.json",
                                  esc_dir / "tokenizer-compat" / "tokenizer.json");
  const auto c3 = ReadCheckpoint(esc_dir);
  ASSERT_TRUE(c3.has_value()) << c3.error().ToString();
  ASSERT_EQ(c3->skipped.size(), 2U);
  std::set<std::string> kept3;
  for (const SourceFile& f : c3->files) kept3.insert(f.name);
  EXPECT_TRUE(kept3.contains("tiktoken.model"));
  EXPECT_FALSE(kept3.contains("tokenizer.json"));
}

TEST_F(ScratchTest, SafetensorsFlattensPreprocessorConfigIntoMetadata) {
  const auto model_dir = dir_ / "qwen4_proc";
  Write(model_dir / "config.json", R"({"model_type":"qwen4_moe"})");
  Write(model_dir / "model.safetensors", Shard({E("w", "F32", {4})}));
  Write(
      model_dir / "preprocessor_config.json",
      R"({"size":{"shortest_edge":65536,"longest_edge":16777216},"patch_size":16,"merge_size":2})");

  const auto c = ReadCheckpoint(model_dir);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  auto find = [&](std::string_view key) -> const MetaValue* {
    for (const auto& entry : c->metadata) {
      if (entry.key == key) return &entry.value;
    }
    return nullptr;
  };
  const MetaValue* shortest = find("preprocessor_config.size.shortest_edge");
  const MetaValue* longest = find("preprocessor_config.size.longest_edge");
  ASSERT_NE(shortest, nullptr);
  ASSERT_NE(longest, nullptr);
  EXPECT_EQ(std::get<std::int64_t>(*shortest), 65536);
  EXPECT_EQ(std::get<std::int64_t>(*longest), 16777216);
  EXPECT_TRUE(std::ranges::is_sorted(c->metadata, {}, &MetaEntry::key));
}

TEST_F(ScratchTest, FractionalQ4AndMxfp8ScaleInvImportCorrectlyAndRefuseBadParts) {
  // Valid fractional_q4 (g=256 weight_offset) + vision PTQ int4_affine (g=32 weight_min).
  const auto fq4_dir = dir_ / "frac_q4_ok";
  Write(
      fq4_dir / "config.json",
      R"({"model_type":"muse_glimmer","quantization_config":{"quant_method":"fractional_q4","format":"packed","bits":4,"group_size":256}})");
  Write(
      fq4_dir / "qat_quantization_spec.json",
      R"({"activations":{"format":"int8","granularity":"dynamic_per_token","symmetry":"symmetric"}})");
  Write(fq4_dir / "model.safetensors",
        Shard({
            E("model.language_model.embed_tokens.weight_packed", "U8", {4, 128}),
            E("model.language_model.embed_tokens.weight_scale", "F16", {4, 1}),
            E("model.language_model.embed_tokens.weight_offset", "F16", {4, 1}),
            E("model.language_model.layers.0.self_attn.q_proj.weight_packed", "U8", {4, 128}),
            E("model.language_model.layers.0.self_attn.q_proj.weight_scale", "F16", {4, 1}),
            E("model.language_model.layers.0.self_attn.q_proj.weight_offset", "F16", {4, 1}),
            E("model.vision_tower.layers.0.attn.q_proj.weight_packed", "U8", {2, 32}),
            E("model.vision_tower.layers.0.attn.q_proj.weight_scale", "F16", {2, 2}),
            E("model.vision_tower.layers.0.attn.q_proj.weight_min", "F16", {2, 2}),
        }));
  const auto c_ok = ReadCheckpoint(fq4_dir);
  ASSERT_TRUE(c_ok.has_value()) << c_ok.error().ToString();
  const auto find_t = [&](const Checkpoint& cp, std::string_view name) -> const Tensor* {
    for (const auto& t : cp.tensors) {
      if (t.name == name) return &t;
    }
    return nullptr;
  };
  const auto* emb_w = find_t(*c_ok, "model.language_model.embed_tokens.weight");
  ASSERT_NE(emb_w, nullptr);
  EXPECT_TRUE(emb_w->format.params.fractional_offset);
  EXPECT_FALSE(emb_w->format.params.i8_inputs);
  const auto* llm_w = find_t(*c_ok, "model.language_model.layers.0.self_attn.q_proj.weight");
  const auto* llm_b = find_t(*c_ok, "model.language_model.layers.0.self_attn.q_proj.weight_bias");
  ASSERT_NE(llm_w, nullptr);
  ASSERT_NE(llm_b, nullptr);
  EXPECT_EQ(llm_w->format.encoding, format::Encoding::kAffine);
  EXPECT_EQ(llm_w->format.layout, format::Layout::kSplit);
  EXPECT_EQ(llm_w->format.params.bits, 4U);
  EXPECT_EQ(llm_w->format.params.group, 256U);
  EXPECT_EQ(llm_w->format.params.scale, format::AffineScale::kF16);
  EXPECT_TRUE(llm_w->format.params.fractional_offset);
  EXPECT_TRUE(llm_w->format.params.i8_inputs);
  EXPECT_FALSE(llm_w->format.params.zero_point);
  EXPECT_EQ(llm_w->part, format::PartRole::kCodes);
  EXPECT_EQ(llm_b->part, format::PartRole::kBiases);

  // Without qat_quantization_spec.json (e.g. W4A16 DFlash-2 assistant), i8_inputs stays false.
  const auto fq4_w4a16 = dir_ / "frac_q4_w4a16";
  Write(
      fq4_w4a16 / "config.json",
      R"({"model_type":"muse_glimmer","quantization_config":{"quant_method":"fractional_q4","format":"packed","bits":4,"group_size":256}})");
  Write(fq4_w4a16 / "model.safetensors", Shard({
                                             E("m.weight_packed", "U8", {4, 128}),
                                             E("m.weight_scale", "F16", {4, 1}),
                                             E("m.weight_offset", "F16", {4, 1}),
                                         }));
  const auto c_w4a16 = ReadCheckpoint(fq4_w4a16);
  ASSERT_TRUE(c_w4a16.has_value()) << c_w4a16.error().ToString();
  const auto* m_w = find_t(*c_w4a16, "m.weight");
  ASSERT_NE(m_w, nullptr);
  EXPECT_TRUE(m_w->format.params.fractional_offset);
  EXPECT_FALSE(m_w->format.params.i8_inputs);

  const auto* vit_w = find_t(*c_ok, "model.vision_tower.layers.0.attn.q_proj.weight");
  ASSERT_NE(vit_w, nullptr);
  EXPECT_EQ(vit_w->format.encoding, format::Encoding::kAffine);
  EXPECT_EQ(vit_w->format.params.group, 32U);
  EXPECT_FALSE(vit_w->format.params.fractional_offset);

  // Refuse fractional_q4 with both weight_offset and weight_min.
  const auto fq4_both = dir_ / "frac_q4_both";
  Write(
      fq4_both / "config.json",
      R"({"model_type":"muse_glimmer","quantization_config":{"quant_method":"fractional_q4","format":"packed","bits":4,"group_size":256}})");
  Write(fq4_both / "model.safetensors", Shard({
                                            E("m.weight_packed", "U8", {2, 128}),
                                            E("m.weight_scale", "F16", {2, 1}),
                                            E("m.weight_offset", "F16", {2, 1}),
                                            E("m.weight_min", "F16", {2, 1}),
                                        }));
  EXPECT_FALSE(ReadCheckpoint(fq4_both).has_value());

  // Accept ModelOpt MIXED_PRECISION MXFP8 with U8 .weight_scale_inv.
  const auto mx_dir = dir_ / "mxfp8_scale_inv_ok";
  Write(mx_dir / "config.json", R"({"model_type":"muse_glimmer"})");
  Write(
      mx_dir / "hf_quant_config.json",
      R"({"quantization":{"quant_algo":"MIXED_PRECISION","quantized_layers":{"model.vision_tower.layers.0.attn.q_proj":{"quant_algo":"MXFP8","group_size":32}}}})");
  Write(mx_dir / "model.safetensors",
        Shard({
            E("model.vision_tower.layers.0.attn.q_proj.weight", "F8_E4M3", {4, 64}),
            E("model.vision_tower.layers.0.attn.q_proj.weight_scale_inv", "U8", {4, 2}),
        }));
  const auto c_mx = ReadCheckpoint(mx_dir);
  ASSERT_TRUE(c_mx.has_value()) << c_mx.error().ToString();
  const auto* mx_w = find_t(*c_mx, "model.vision_tower.layers.0.attn.q_proj.weight");
  const auto* mx_s = find_t(*c_mx, "model.vision_tower.layers.0.attn.q_proj.weight_scale_inv");
  ASSERT_NE(mx_w, nullptr);
  ASSERT_NE(mx_s, nullptr);
  EXPECT_EQ(mx_w->format.encoding, format::Encoding::kMxfp8);
  EXPECT_EQ(mx_w->part, format::PartRole::kCodes);
  EXPECT_EQ(mx_s->part, format::PartRole::kBlockScales);

  // Refuse MXFP8 with both .weight_scale and .weight_scale_inv.
  const auto mx_dup = dir_ / "mxfp8_scale_inv_dup";
  Write(mx_dup / "config.json", R"({"model_type":"muse_glimmer"})");
  Write(
      mx_dup / "hf_quant_config.json",
      R"({"quantization":{"quant_algo":"MIXED_PRECISION","quantized_layers":{"m":{"quant_algo":"MXFP8","group_size":32}}}})");
  Write(mx_dup / "model.safetensors", Shard({
                                          E("m.weight", "F8_E4M3", {4, 64}),
                                          E("m.weight_scale", "U8", {4, 2}),
                                          E("m.weight_scale_inv", "U8", {4, 2}),
                                      }));
  EXPECT_FALSE(ReadCheckpoint(mx_dup).has_value());
}

TEST_F(ScratchTest, Int8SymmetricVisionPtqReadsAndRefusesMalformed) {
  const auto find_t = [](const Checkpoint& c, std::string_view name) -> const Tensor* {
    for (const auto& t : c.tensors) {
      if (t.name == name) return &t;
    }
    return nullptr;
  };
  const auto ok_dir = dir_ / "int8_sym_ok";
  Write(
      ok_dir / "config.json",
      R"({"model_type":"muse_glimmer","quantization_config":{"quant_method":"fractional_q4","format":"packed","bits":4,"group_size":256}})");
  Write(ok_dir / "model.safetensors",
        Shard({
            E("model.vision_tower.layers.0.attn.v_proj.weight", "I8", {4, 64}),
            E("model.vision_tower.layers.0.attn.v_proj.weight_scale", "F16", {4, 2}),
        }));
  const auto c_ok = ReadCheckpoint(ok_dir);
  ASSERT_TRUE(c_ok.has_value()) << c_ok.error().ToString();
  const auto* w = find_t(*c_ok, "model.vision_tower.layers.0.attn.v_proj.weight");
  const auto* s = find_t(*c_ok, "model.vision_tower.layers.0.attn.v_proj.weight_scale");
  ASSERT_NE(w, nullptr);
  ASSERT_NE(s, nullptr);
  EXPECT_EQ(w->format.encoding, format::Encoding::kAffine);
  EXPECT_EQ(w->format.params.bits, 8U);
  EXPECT_EQ(w->format.params.group, 32U);
  EXPECT_EQ(w->format.params.scale, format::AffineScale::kF16);
  EXPECT_TRUE(w->format.params.zero_point);
  EXPECT_TRUE(w->format.params.symmetric);
  EXPECT_TRUE(w->format.params.signed_codes);
  EXPECT_EQ(w->part, format::PartRole::kCodes);
  EXPECT_EQ(s->part, format::PartRole::kBlockScales);

  // Missing weight_scale must be refused.
  const auto bad_dir = dir_ / "int8_sym_missing_scale";
  Write(
      bad_dir / "config.json",
      R"({"model_type":"muse_glimmer","quantization_config":{"quant_method":"fractional_q4","format":"packed","bits":4,"group_size":256}})");
  Write(bad_dir / "model.safetensors",
        Shard({E("model.vision_tower.layers.0.attn.v_proj.weight", "I8", {4, 64})}));
  EXPECT_FALSE(ReadCheckpoint(bad_dir).has_value());

  // Spurious weight_min companion must be refused.
  const auto bad_min = dir_ / "int8_sym_with_min";
  Write(
      bad_min / "config.json",
      R"({"model_type":"muse_glimmer","quantization_config":{"quant_method":"fractional_q4","format":"packed","bits":4,"group_size":256}})");
  Write(bad_min / "model.safetensors",
        Shard({
            E("model.vision_tower.layers.0.attn.v_proj.weight", "I8", {4, 64}),
            E("model.vision_tower.layers.0.attn.v_proj.weight_scale", "F16", {4, 2}),
            E("model.vision_tower.layers.0.attn.v_proj.weight_min", "F16", {4, 2}),
        }));
  EXPECT_FALSE(ReadCheckpoint(bad_min).has_value());
}

}  // namespace
}  // namespace llmp::import
