// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "components/step.h"
#include "import/normalize.h"
#include "import/readers/exl3.h"
#include "import/readers/mlx.h"
#include "qwen38_fixture.h"
#include "qwen38_gguf_normalization_fixture.h"
#include "spec/mappings/qwen38.h"

namespace llmp::import {
namespace {
using format::Encoding;
using format::PartRole;
struct NativeFixture {
  spec::Source source{};
  std::vector<spec::SourceValue> values{};
};
// The native target as Normalize publishes it.
NativeFixture Native() {
  auto form = test_support::qwen38::NativeModelOpt();
  return {std::move(form.source), std::move(form.values)};
}
const spec::Param* ParamOf(const spec::ComponentRef& c, std::string_view name) {
  return c.Find(name);
}
TEST(ImportModelOptNormalizeTest, NativeRelaidTargetValidatesAcrossCompleteTarget) {
  auto f = Native();
  auto resolved = spec::ResolveSourceMapping(spec::mappings::Qwen38Mapping(), f.source.architecture,
                                             f.source.container);
  ASSERT_TRUE(resolved) << resolved.error();
  const auto& mapping = resolved->mapping;
  ASSERT_TRUE(std::ranges::any_of(mapping.folds, [&](const spec::FoldRule& fold) {
    return fold.container == f.source.container;
  }));
  EXPECT_TRUE(std::ranges::all_of(mapping.folds, [&](const spec::FoldRule& fold) {
    return fold.container != f.source.container || fold.imported;
  }));
  // Activation scales select the native rule; structural patterns default
  // on in either form and arithmetic changes still require separate evidence.
  ASSERT_EQ(mapping.policies.size(), 2U);
  EXPECT_EQ(mapping.policies[0].gate, "llmp.qwen4exp.expert_activation_scales");
  EXPECT_EQ(mapping.policies[0].text, spec::mappings::Qwen38Mapping().policies[0].text);
  EXPECT_TRUE(mapping.policies[1].gate.empty());
  EXPECT_EQ(mapping.policies[1].text, spec::mappings::Qwen38Mapping().policies.back().text);
  EXPECT_FALSE(mapping.policies[1].text.contains("enable moe_experts\n"));
  // The experts' tables in the scale-atom layout: gate-up stacked.
  std::size_t tables = 0, vectors = 0;
  for (const auto& t : f.source.tensors) {
    if (t.experts) {
      ++tables;
      EXPECT_EQ(t.format.layout, format::Layout::kScaleAtoms) << t.name;
      EXPECT_EQ(t.format.stacked, t.name.contains("gate_up") ? 2U : 1U) << t.name;
      EXPECT_FALSE(t.format.params.tensor_scale) << t.name;
    }
    if (t.name.ends_with("_exps.weight_scale_2")) {
      ++vectors;
      EXPECT_EQ(t.format.encoding, Encoding::kF32);
      EXPECT_EQ(t.format.shape.ne[0], 512U);
    }
  }
  EXPECT_EQ(tables, 48U * 4);
  EXPECT_EQ(vectors, 48U * 3);
  // Its zero-centered norms and A folded into F32 by role.
  EXPECT_EQ(f.source.folds,
            (std::vector<std::string>{"gdn.value_heads_tiled", "norm.plus_one", "ssm.a_neg_exp"}));
  for (const auto& t : f.source.tensors)
    // ssm_norm is widened to F32 at import (NORMW-3/NORMW-6; qwen38_fixture.h).
    if (t.name.ends_with("ssm_a") || t.name.ends_with("attn_q_norm.weight") ||
        t.name.ends_with("hc_attn_norm.weight") || t.name == "output_hc_norm.weight" ||
        t.name.ends_with("ssm_norm.weight"))
      EXPECT_EQ(t.format.encoding, Encoding::kF32) << t.name;
    else if (t.name.ends_with("attn_norm.weight"))
      EXPECT_EQ(t.format.encoding, Encoding::kBF16) << t.name;
  EXPECT_EQ(f.source.tensors.size(), 1789U);
  auto spec = spec::Synthesize(mapping, f.source, f.values);
  ASSERT_TRUE(spec) << spec.error();
  auto valid = components::ValidateSpec(*spec, f.source.tensors);
  ASSERT_TRUE(valid) << valid.error();
  ASSERT_EQ(spec->stages.size(), 1U);
  const auto& stage = spec->stages[0];
  ASSERT_EQ(stage.layers.size(), 48U);
  EXPECT_EQ(stage.folds, f.source.folds);
  unsigned linears = 0, attention = 0, moes = 0;
  for (const auto& layer : stage.layers)
    for (const auto& c : layer.components) {
      // The folds left no derived parameter to compute.
      EXPECT_EQ(ParamOf(c, "a_log"), nullptr) << c.kind;
      EXPECT_EQ(ParamOf(c, "norm_zero_centered"), nullptr) << c.kind;
      if (c.kind == "attention.gdn") ++linears;
      if (c.kind == "attention.qsa") ++attention;
      if (c.kind == "ffn.moe") {
        ++moes;
        EXPECT_EQ(std::get<bool>(ParamOf(c, "projection_scales")->value), false);
        for (const auto scale : {"gate_scale", "up_scale", "down_scale"})
          EXPECT_EQ(std::get<bool>(ParamOf(c, scale)->value), true);
        EXPECT_EQ(std::get<bool>(ParamOf(c, "stacked")->value), true);
        for (const auto& [role, count] :
             std::array<std::pair<std::string_view, int>, 5>{{{"gate_up_experts", 2},
                                                              {"down_experts", 2},
                                                              {"gate_scale", 1},
                                                              {"up_scale", 1},
                                                              {"down_scale", 1}}})
          EXPECT_EQ(std::ranges::count_if(c.weights, [&](const auto& w) { return w.role == role; }),
                    count)
              << role;
      }
    }
  EXPECT_EQ(linears, 36U);
  EXPECT_EQ(attention, 12U);
  EXPECT_EQ(moes, 48U);
  // The n-gram table row-interleaved: its rows and its tensor scale.
  ASSERT_EQ(stage.side.size(), 1U);
  EXPECT_EQ(stage.side[0].source.weights.size(), 2U);
  // Its policy: the W4A4 form; without activation scales, the ladder's.
  auto rule = spec::DefaultRule(mapping, f.values, {.context = 8192, .slots = 1});
  ASSERT_TRUE(rule && *rule != nullptr);
  EXPECT_EQ(*rule, &mapping.policies[0]);
  EXPECT_FALSE((**rule).text.contains("candidate_numerics "));
  auto w4a16 = f.values;
  for (auto& v : w4a16)
    if (v.key == "llmp.qwen4exp.expert_activation_scales") v.value = false;
  rule = spec::DefaultRule(mapping, w4a16, {.context = 8192, .slots = 1});
  ASSERT_TRUE(rule && *rule != nullptr);
  EXPECT_EQ(*rule, &mapping.policies[1]);
  EXPECT_FALSE((**rule).text.contains("candidate_numerics "));
}
TEST(ImportModelOptNormalizeTest, NativeMappingRejectsMissingPartAndReadsItsFolds) {
  auto f = Native();
  auto before = f.source.tensors;
  std::erase_if(f.source.tensors,
                [](const auto& t) { return t.name == "blk.0.ffn_down_exps.weight_scale"; });
  auto missing = spec::Synthesize(spec::mappings::Qwen38Mapping(), f.source, f.values);
  if (missing) EXPECT_FALSE(components::ValidateSpec(*missing, f.source.tensors));
  f.source.tensors = std::move(before);
  // Without a fold, its flag returns (the checkpoint's convention, as an
  // import that could not fold publishes it).
  for (const auto& [fold, flag] : std::array<std::pair<std::string_view, std::string_view>, 2>{
           {{"norm.plus_one", "norm_zero_centered"}, {"ssm.a_neg_exp", "a_log"}}}) {
    f.source.folds = {"gdn.value_heads_tiled", std::string(fold)};
    auto spec = spec::Synthesize(spec::mappings::Qwen38Mapping(), f.source, f.values);
    ASSERT_TRUE(spec) << spec.error();
    // The flag the fold clears is back on: the other one's.
    const std::string_view back = flag == "a_log" ? "norm_zero_centered" : "a_log";
    bool found = false;
    for (const auto& layer : spec->stages[0].layers)
      for (const auto& c : layer.components) {
        EXPECT_EQ(ParamOf(c, flag), nullptr);
        if (const auto* p = ParamOf(c, back)) found = found || std::get<bool>(p->value);
      }
    EXPECT_TRUE(found) << fold;
  }
  // Unpermuted (no fold recorded): the value heads stay in the checkpoint's
  // key-grouped order, which attention.gdn runs too (F17c).
  f.source.folds.clear();
  auto unpermuted = spec::Synthesize(spec::mappings::Qwen38Mapping(), f.source, f.values);
  ASSERT_TRUE(unpermuted);
  EXPECT_TRUE(components::ValidateSpec(*unpermuted, f.source.tensors));
}
TEST(ImportModelOptNormalizeTest, CanonicalAndGgufMappingsKeepTheirDistinctContracts) {
  const auto& canonical = spec::mappings::Qwen38Mapping();
  EXPECT_FALSE(canonical.folds.empty());
  EXPECT_FALSE(canonical.policies.empty());
  EXPECT_TRUE(std::ranges::any_of(canonical.tensors, [](const auto& t) {
    return t.role == "gate_scale" && t.part == PartRole::kData;
  }));

  auto resolved = spec::ResolveSourceMapping(canonical, "qwen4exp", "gguf");
  ASSERT_TRUE(resolved) << resolved.error();
  const auto& gguf = resolved->mapping;
  EXPECT_TRUE(std::ranges::none_of(gguf.params, [](const auto& p) {
    return p.param == "a_log" || p.param == "norm_zero_centered";
  }));
  EXPECT_TRUE(
      std::ranges::none_of(gguf.tensors, [](const auto& t) { return t.role == "gate_scale"; }));
}
TEST(ImportModelOptNormalizeTest, RegistryRecognitionIsUniqueAndRequiresAllSourceFields) {
  constexpr std::array<std::pair<std::string_view, std::string_view>, 2> kIndexed = {{
      {"safetensors", "modelopt nvfp4+mxfp8"},
      {"mlx", "mlx affine"},
  }};
  for (const auto& [container, quantization] : kIndexed) {
    Checkpoint source;
    source.container = std::string(container);
    source.architecture = "qwen4_exp";
    source.quantization = std::string(quantization);
    EXPECT_NE(FindImportMapping(source.container, source.architecture), nullptr);
    source.quantization += "-unknown";
    EXPECT_FALSE(NormalizationBound(source));
    source.quantization = std::string(quantization);
    source.container += "-unknown";
    EXPECT_EQ(FindImportMapping(source.container, source.architecture), nullptr);
    source.container = std::string(container);
    source.architecture += "-unknown";
    EXPECT_EQ(FindImportMapping(source.container, source.architecture), nullptr);
  }
}

TEST(ImportModelOptNormalizeTest, UnknownSourceRefusalKeepsSourceOwnership) {
  Checkpoint source;
  source.container = "mlx";
  source.architecture = "qwen3_8_flash_next";
  source.tensors.push_back({.name = "owned source"});
  const auto* owned = source.tensors.data();
  EXPECT_FALSE(NormalizationBound(source));
  EXPECT_FALSE(Normalize(std::move(source), {}));
  EXPECT_EQ(source.tensors.data(), owned);
  ASSERT_EQ(source.tensors.size(), 1U);
  EXPECT_EQ(source.tensors[0].name, "owned source");
}

TEST(ImportModelOptNormalizeTest, Qwen4MoeArchitectureAnd128ShardPleTableNormalize) {
  // Verify qwen4_moe and qwen4_moe_text resolve to the native qwen4exp mapping,
  // and that 128-shard PLE tables (both BF16 and scalar-scaled F8_E4M3) assemble
  // as streaming kRows + kSharedTensorScale with total row count and block_rows updated.
  for (const std::string_view arch : {"qwen4_moe", "qwen4_moe_text"}) {
    EXPECT_NE(FindImportMapping("safetensors", arch), nullptr) << arch;
    EXPECT_NE(FindImportMapping("mlx", arch), nullptr) << arch;
  }

  for (const bool fp8_ple : {false, true}) {
    SCOPED_TRACE(fp8_ple ? "fp8_scalar_ple" : "bf16_ple");
    Checkpoint source;
    source.container = "safetensors";
    source.architecture = "qwen4_moe";
    source.quantization = fp8_ple ? "modelopt MIXED_PRECISION" : "";
    source.files.push_back({.name = "model.safetensors", .bytes = 1ULL << 30U});

    constexpr std::uint32_t kShards = 128;
    constexpr std::uint64_t kRowsPerShard = 8;
    constexpr std::uint64_t kWidth = 128;
    const format::TensorFormat shard_fmt =
        fp8_ple
            ? format::TensorFormat{.encoding = Encoding::kFp8Scaled,
                                   .params = {.block_rows = kRowsPerShard, .block_cols = kWidth},
                                   .layout = format::Layout::kSplit,
                                   .shape = {.ne = {kWidth, kRowsPerShard, 1, 1}, .rank = 2}}
            : format::TensorFormat{.encoding = Encoding::kBF16,
                                   .layout = format::Layout::kDense,
                                   .shape = {.ne = {kWidth, kRowsPerShard, 1, 1}, .rank = 2}};
    std::uint64_t off = 0;
    const std::uint64_t shard_bytes =
        fp8_ple ? (kRowsPerShard * kWidth) : (kRowsPerShard * kWidth * 2);
    for (std::uint32_t s = 0; s < kShards; ++s) {
      source.tensors.push_back({
          .name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" +
                  std::to_string(s) + ".weight",
          .format = shard_fmt,
          .part = fp8_ple ? PartRole::kCodes : PartRole::kData,
          .extent = {.file = 0, .offset = off, .bytes = shard_bytes},
          .dtype = fp8_ple ? "F8_E4M3" : "BF16",
          .dims = {kRowsPerShard, kWidth},
      });
      off += shard_bytes;
    }
    if (fp8_ple) {
      source.tensors.push_back({
          .name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale",
          .format = shard_fmt,
          .part = PartRole::kBlockScales,
          .extent = {.file = 0, .offset = off, .bytes = 2},
          .dtype = "BF16",
          .dims = {1, 1},
          .scalar_storage = Encoding::kBF16,
      });
    }

    // Validate the indexed part assembly plan directly via IndexedPartPlan::Bound + Make.
    TensorAssembly out{.name = "per_layer_token_embd.weight", .format = shard_fmt};
    out.format.shape.ne[1] = kShards * kRowsPerShard;
    if (fp8_ple) out.format.params.block_rows = static_cast<std::uint32_t>(kShards * kRowsPerShard);
    PartAssembly rows_part{.part = fp8_ple ? PartRole::kCodes : PartRole::kData,
                           .kind = PartAssemblyKind::kRows};
    for (std::uint32_t s = 0; s < kShards; ++s) rows_part.sources.push_back(s);
    out.parts.push_back(std::move(rows_part));
    if (fp8_ple) {
      out.parts.push_back({.part = PartRole::kBlockScales,
                           .kind = PartAssemblyKind::kSharedTensorScale,
                           .sources = {kShards}});
    }
    std::vector<TensorAssembly> outputs;
    outputs.push_back(std::move(out));
    auto bound = IndexedPartPlan::Bound(source, outputs);
    ASSERT_TRUE(bound) << bound.error().ToString();
    std::vector<SourceDisposition> disp(source.tensors.size(),
                                        {.kind = SourceDispositionKind::kRouted, .rule = 0});
    auto plan = IndexedPartPlan::Make(std::move(source), outputs, disp, *bound);
    ASSERT_TRUE(plan) << plan.error().ToString();
    EXPECT_EQ(plan->outputs().size(), 1U);
    EXPECT_EQ(plan->outputs()[0].format.shape.ne[1], kShards * kRowsPerShard);
    if (fp8_ple) {
      EXPECT_EQ(plan->outputs()[0].format.params.block_rows, kShards * kRowsPerShard);
      EXPECT_EQ(plan->members().size(), kShards + 1U);
    } else {
      EXPECT_EQ(plan->members().size(), kShards);
    }
  }

  // Verify GGUF normalization with trailing NextN layer (block_count = 49,
  // nextn_predict_layers = 1, 49-element compress_ratios & recurrent_layers,
  // plus blk.48.* tensors, as in unsloth UD-Q4_K_XL).
  Checkpoint gguf = test_support::Qwen38GgufCheckpoint();
  std::vector<std::int64_t> recurrent;
  for (auto& m : gguf.metadata) {
    if (m.key == "qwen4exp.block_count") m.value = std::int64_t{49};
    if (m.key == "qwen4exp.attention.compress_ratios") {
      auto& list = std::get<std::vector<std::int64_t>>(m.value);
      for (const auto r : list) recurrent.push_back(r == 0 ? 1 : 0);
      list.push_back(4);
      recurrent.push_back(0);
    }
  }
  gguf.metadata.push_back({"qwen4exp.nextn_predict_layers", std::int64_t{1}});
  gguf.metadata.push_back({"qwen4exp.attention.recurrent_layers", std::move(recurrent)});
  std::ranges::sort(gguf.metadata, {}, &MetaEntry::key);
  std::uint64_t gguf_end = 0;
  for (const auto& t : gguf.tensors)
    gguf_end = std::max(gguf_end, t.extent.offset + t.extent.bytes);
  gguf_end = ((gguf_end + 31U) / 32U) * 32U;
  const std::uint64_t nextn_bytes = 256ULL * 10240 * 2;
  gguf.tensors.push_back({
      .name = "blk.48.nextn.hc_head_up.weight",
      .format = {.encoding = Encoding::kBF16,
                 .layout = format::Layout::kDense,
                 .shape = {.ne = {256, 10240, 1, 1}, .rank = 2}},
      .part = PartRole::kData,
      .extent = {.file = 0, .offset = gguf_end, .bytes = nextn_bytes},
      .dtype = "BF16",
      .dims = {256, 10240},
  });
  gguf.files[0].bytes = gguf_end + nextn_bytes;
  auto gguf_bound = NormalizationBound(gguf);
  ASSERT_TRUE(gguf_bound) << gguf_bound.error().ToString();
  auto gguf_plan =
      Normalize(std::move(gguf), NormalizationLimits{.metadata_bytes = gguf_bound->metadata_bytes,
                                                     .work_units = gguf_bound->work_units});
  ASSERT_TRUE(gguf_plan) << gguf_plan.error().ToString();
  ASSERT_EQ(gguf_plan->spec().stages.size(), 1U);
  EXPECT_EQ(gguf_plan->spec().stages[0].layers.size(), 48U);
}

TEST(ImportModelOptNormalizeTest, Qwen4MoeMlx128ShardAffinePleAndRealCheckpoints) {
  // Synthetic 128-shard affine PLE (U32 codes + BF16 scales + BF16 biases,
  // 4-bit group 64) streaming into one paged/resident row table without widening.
  {
    Checkpoint source;
    source.container = "mlx";
    source.architecture = "qwen4_moe";
    source.quantization = "mlx affine";
    source.files.push_back({.name = "model-00001-of-00007.safetensors", .bytes = 1ULL << 30U});

    constexpr std::uint32_t kShards = 128;
    constexpr std::uint64_t kRowsPerShard = 8;
    constexpr std::uint64_t kWidth = 128;
    const format::TensorFormat shard_fmt{
        .encoding = Encoding::kAffine,
        .params = {.bits = 4, .group = 64, .scale = format::AffineScale::kBF16},
        .layout = format::Layout::kSplit,
        .shape = {.ne = {kWidth, kRowsPerShard, 1, 1}, .rank = 2}};
    const auto shard_parts = format::PartsOf(shard_fmt);
    ASSERT_TRUE(shard_parts);
    const std::uint64_t code_bytes = shard_parts->Find(PartRole::kCodes)->bytes;
    const std::uint64_t scale_bytes = shard_parts->Find(PartRole::kBlockScales)->bytes;
    const std::uint64_t bias_bytes = shard_parts->Find(PartRole::kBiases)->bytes;
    std::uint64_t off = 0;
    PartAssembly codes_part{.part = PartRole::kCodes, .kind = PartAssemblyKind::kRows};
    PartAssembly scales_part{.part = PartRole::kBlockScales, .kind = PartAssemblyKind::kRows};
    PartAssembly biases_part{.part = PartRole::kBiases, .kind = PartAssemblyKind::kRows};
    for (std::uint32_t s = 0; s < kShards; ++s) {
      const std::string base =
          "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards." +
          std::to_string(s);
      codes_part.sources.push_back(static_cast<std::uint32_t>(source.tensors.size()));
      source.tensors.push_back({.name = base + ".weight",
                                .format = shard_fmt,
                                .part = PartRole::kCodes,
                                .extent = {.file = 0, .offset = off, .bytes = code_bytes},
                                .dtype = "U32",
                                .dims = {kRowsPerShard, kWidth / 8}});
      off += code_bytes;
      scales_part.sources.push_back(static_cast<std::uint32_t>(source.tensors.size()));
      source.tensors.push_back({.name = base + ".scales",
                                .format = shard_fmt,
                                .part = PartRole::kBlockScales,
                                .extent = {.file = 0, .offset = off, .bytes = scale_bytes},
                                .dtype = "BF16",
                                .dims = {kRowsPerShard, kWidth / 64}});
      off += scale_bytes;
      biases_part.sources.push_back(static_cast<std::uint32_t>(source.tensors.size()));
      source.tensors.push_back({.name = base + ".biases",
                                .format = shard_fmt,
                                .part = PartRole::kBiases,
                                .extent = {.file = 0, .offset = off, .bytes = bias_bytes},
                                .dtype = "BF16",
                                .dims = {kRowsPerShard, kWidth / 64}});
      off += bias_bytes;
    }
    TensorAssembly out{.name = "per_layer_token_embd.weight", .format = shard_fmt};
    out.format.shape.ne[1] = kShards * kRowsPerShard;
    out.parts.push_back(std::move(codes_part));
    out.parts.push_back(std::move(scales_part));
    out.parts.push_back(std::move(biases_part));
    std::vector<TensorAssembly> outputs;
    outputs.push_back(std::move(out));
    auto bound = IndexedPartPlan::Bound(source, outputs);
    ASSERT_TRUE(bound) << bound.error().ToString();
    std::vector<SourceDisposition> disp(source.tensors.size(),
                                        {.kind = SourceDispositionKind::kRouted, .rule = 0});
    auto plan = IndexedPartPlan::Make(std::move(source), outputs, disp, *bound);
    ASSERT_TRUE(plan) << plan.error().ToString();
    EXPECT_EQ(plan->outputs().size(), 1U);
    EXPECT_EQ(plan->outputs()[0].format.shape.ne[1], kShards * kRowsPerShard);
    EXPECT_EQ(plan->members().size(), kShards * 3U);
  }

  // Real archived MLX-4bit checkpoint (main + MTP) when NAS is mounted.
  const std::filesystem::path mlx_dir =
      "/mnt/llm/checkpoints/hf/unsloth/"
      "Qwen4-35B-A3B-MLX-4bit@ee9d210744422f9c29214c69ad16ac2f13e0b115";
  if (std::filesystem::is_directory(mlx_dir)) {
    auto cp = ReadMlx(mlx_dir);
    ASSERT_TRUE(cp) << cp.error().ToString();
    auto main_bound = NormalizationBound(*cp);
    ASSERT_TRUE(main_bound) << main_bound.error().ToString();
    auto main_plan =
        Normalize(*cp, NormalizationLimits{.metadata_bytes = main_bound->metadata_bytes,
                                           .work_units = main_bound->work_units});
    ASSERT_TRUE(main_plan) << main_plan.error().ToString();
    NormalizationTarget target{.mapping = &spec::mappings::Qwen38Mapping(),
                               .model = main_plan->spec(),
                               .source = main_plan->canonical()};
    auto mtp_bound = NormalizationBound(*cp, {.component = "mtp"});
    ASSERT_TRUE(mtp_bound) << mtp_bound.error().ToString();
    auto mtp_plan = Normalize(*cp,
                              NormalizationLimits{.metadata_bytes = mtp_bound->metadata_bytes,
                                                  .work_units = mtp_bound->work_units},
                              &target, {.component = "mtp"});
    EXPECT_TRUE(mtp_plan) << mtp_plan.error().ToString();
  }

  // Real archived EXL3 checkpoints (4.17, 6.08, 2.65 bpw; main + MTP) when NAS is mounted.
  for (const std::string_view dir_name : {
           "Qwen4-35B-A3B-exl3@e13beea67ce3420aa976c3d07274380700071ae0",
           "Qwen4-35B-A3B-exl3@93fb81c53567fcd19ccbabcc874f9e17ec6e7602",
           "Qwen4-35B-A3B-exl3@dde56d7540f721f9519168559ded9a2ac2c9406e",
       }) {
    const std::filesystem::path exl3_dir =
        std::filesystem::path("/mnt/llm/checkpoints/hf/turboderp") / dir_name;
    if (!std::filesystem::is_directory(exl3_dir)) continue;
    SCOPED_TRACE(std::string(dir_name));
    auto cp = ReadExl3(exl3_dir);
    ASSERT_TRUE(cp) << cp.error().ToString();
    auto main_bound = NormalizationBound(*cp);
    ASSERT_TRUE(main_bound) << main_bound.error().ToString();
    auto main_plan =
        Normalize(*cp, NormalizationLimits{.metadata_bytes = main_bound->metadata_bytes,
                                           .work_units = main_bound->work_units});
    ASSERT_TRUE(main_plan) << main_plan.error().ToString();
    NormalizationTarget target{.mapping = &spec::mappings::Qwen38Mapping(),
                               .model = main_plan->spec(),
                               .source = main_plan->canonical()};
    auto mtp_bound = NormalizationBound(*cp, {.component = "mtp"});
    ASSERT_TRUE(mtp_bound) << mtp_bound.error().ToString();
    auto mtp_plan = Normalize(*cp,
                              NormalizationLimits{.metadata_bytes = mtp_bound->metadata_bytes,
                                                  .work_units = mtp_bound->work_units},
                              &target, {.component = "mtp"});
    EXPECT_TRUE(mtp_plan) << mtp_plan.error().ToString();
  }
}
}  // namespace
}  // namespace llmp::import
