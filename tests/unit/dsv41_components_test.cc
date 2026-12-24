// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Unit tests for Pre-M4 Stream E Chunk E2 (DeepSeek-V4.1-Flash-1214):
//   - Declarative `deepseek_v41`, `dspark_v41`, and `deepseek_v41_vision`
//     mappings validation and key geometry.
//   - HF `quant_method: "fp8"` with `scale_fmt: "ue8m0"` and
//     `expert_dtype: "fp4"` normalization + pairing (`F8_E4M3`+`F8_E8M0` 32x32,
//     `engram.embed` 1x32 MXFP8, `mtp.0..2` packed `I8`+`F8_E8M0` MXFP4) and
//     exact lossless E8M0->F32 scale widening.
//   - Shifted 4-stream Sinkhorn-Knopp hyper-connections (`hc.mix` reference +
//     `HcSplitSinkhornCpu` / `HcShiftSinkhornNormCpu`).
//   - CSA2 packed cache byte counts (`528`/`288`/`68 B/row`, `~0.869 GiB` at 1M),
//     hierarchical L20 `2048x8` candidate block selection, and exact YOCO
//     backward row-liveness cone.
//   - Per-modality routing bias (`router_bias_vl`) in `ffn.moe`: bias affects
//     top-k selection only, never the returned routing weights.
//   - DeepSeek-V4.1 Engram gate-and-add (`EngramGateAddCpu`) math.
//   - DeepSeek-V4.1 ViT + 3x3 aligner image grid planner (`<= 1024` tokens,
//     reading order delimiters) and recipe validation.
//   - Real-checkpoint ReadCheckpoint + Normalize + Synthesize + InstancesOf
//     (skips cleanly when the checkpoint archive is absent).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "components/component.h"
#include "components/image_grid.h"
#include "components/step.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "import/checkpoint.h"
#include "import/normalize.h"
#include "import/reader.h"
#include "import/readers/hf_quant.h"
#include "import/readers/safetensors.h"
#include "import/source_mapping.h"
#include "import/stage_recipe.h"
#include "import/transforms.h"
#include "ir/builder.h"
#include "ir/infer.h"
#include "kernels/ggml/engram_gate.h"
#include "kernels/ggml/hc_sinkhorn.h"
#include "planner/partition.h"
#include "spec/mapping.h"
#include "spec/mappings/dsv4.h"
#include "spec/mappings/vision_dsv41.h"
#include "spec/stage_recipe.h"

namespace llmp {
namespace {

using format::Encoding;
using format::PartRole;

TEST(Dsv41ComponentsTest, MappingsValidateCleanly) {
  const auto& dsv41 = spec::mappings::Dsv41Mapping();
  const auto& dspark = spec::mappings::DsparkV41Mapping();
  const auto& vision = spec::mappings::VisionDsv41Mapping();

  EXPECT_EQ(dsv41.architecture, "deepseek_v41");
  EXPECT_EQ(dspark.architecture, "dspark_v41");
  EXPECT_TRUE(import::ValidateImportMapping(vision, "exl3").has_value());
  EXPECT_EQ(vision.architecture, "deepseek_v41_vision");
  EXPECT_EQ(dspark.role, spec::StageRole::kDrafter);
  EXPECT_EQ(vision.role, spec::StageRole::kEncoder);

  EXPECT_EQ(spec::FindMapping("deepseek_v41"), &dsv41);
  EXPECT_EQ(spec::FindMapping("dspark_v41"), &dspark);
  EXPECT_EQ(spec::FindMapping("deepseek_v41_vision"), &vision);

  const auto v1 = spec::ValidateMapping(dsv41);
  EXPECT_TRUE(v1.has_value()) << (v1 ? "" : v1.error());
  const auto v2 = spec::ValidateMapping(dspark);
  EXPECT_TRUE(v2.has_value()) << (v2 ? "" : v2.error());
  const auto v3 = spec::ValidateMapping(vision);
  EXPECT_TRUE(v3.has_value()) << (v3 ? "" : v3.error());
}

TEST(Dsv41ComponentsTest, DsparkConfidenceProjectionUsesSharedOutputRole) {
  const auto& mapping = spec::mappings::DsparkV41Mapping();
  const auto alias = std::ranges::find(mapping.tensor_aliases, "mtp.2.confidence_head.proj.weight",
                                       &spec::TensorAlias::source);
  ASSERT_NE(alias, mapping.tensor_aliases.end());
  EXPECT_EQ(alias->canonical, "conf_proj.weight");
  const auto rule =
      std::ranges::find(mapping.tensors, alias->canonical, &spec::TensorRule::pattern);
  ASSERT_NE(rule, mapping.tensors.end());
  EXPECT_EQ(rule->slot, "output");
  EXPECT_EQ(rule->role, "conf_proj");
  EXPECT_FALSE(rule->unbound);
  EXPECT_TRUE(std::ranges::any_of(mapping.params, [&](const auto& p) {
    return p.slot == "output" && p.param == "confidence" && p.tensor == alias->canonical;
  }));
}

TEST(Dsv41ComponentsTest, HfQuantAcceptsUe8m0AndFp4Experts) {
  constexpr std::string_view kConfigJson = R"({
    "quantization_config": {
      "quant_method": "fp8",
      "activation_scheme": "dynamic",
      "weight_block_size": [32, 32],
      "scale_fmt": "ue8m0",
      "expert_dtype": "fp4"
    }
  })";
  auto parsed = base::json::Parse(kConfigJson);
  ASSERT_TRUE(parsed.has_value()) << parsed.error().reason;

  auto q = import::RecognizeQuantization(parsed->root(), nullptr);
  ASSERT_TRUE(q.has_value()) << q.error().reason;
  ASSERT_TRUE(q->has_value());
  EXPECT_EQ((**q).method, "fp8");
  EXPECT_EQ((**q).scheme, import::QuantScheme::kFp8Scaled);
  EXPECT_EQ((**q).block_rows, 32U);
  EXPECT_EQ((**q).block_cols, 32U);
  EXPECT_TRUE((**q).fp8_dynamic_inputs);
  EXPECT_TRUE((**q).ue8m0_scales);
  EXPECT_TRUE((**q).fp4_experts);

  // Pair 2D 32x32 FP8+UE8M0 weight, 1x32 MXFP8 engram.embed, and I8+UE8M0 MXFP4 MTP expert.
  std::vector<import::Tensor> tensors;
  auto push = [&](std::string name, std::string dtype, std::vector<std::uint64_t> dims,
                  std::uint64_t bytes) {
    tensors.push_back({.name = std::move(name),
                       .extent = {.file = 0, .offset = 0, .bytes = bytes},
                       .dtype = std::move(dtype),
                       .dims = std::move(dims)});
  };
  push("layers.0.attn.wq_a.weight", "F8_E4M3", {1280, 5120}, 1280ULL * 5120ULL);
  push("layers.0.attn.wq_a.scale", "F8_E8M0", {40, 160}, 40ULL * 160ULL);
  push("layers.1.engram.embed.weight", "F8_E4M3", {1024, 256}, 1024ULL * 256ULL);
  push("layers.1.engram.embed.scale", "F8_E8M0", {1024, 8}, 1024ULL * 8ULL);
  push("mtp.0.ffn.experts.0.w1.weight", "I8", {2304, 2560}, 2304ULL * 2560ULL);
  push("mtp.0.ffn.experts.0.w1.scale", "F8_E8M0", {2304, 160}, 2304ULL * 160ULL);

  auto applied = import::ApplyQuantization(*q, tensors, {});
  ASSERT_TRUE(applied.has_value()) << applied.error().reason;

  // Non-MoE FP8 32x32.
  EXPECT_EQ(tensors[0].format.encoding, Encoding::kFp8Scaled);
  EXPECT_EQ(tensors[0].format.params.block_rows, 32U);
  EXPECT_EQ(tensors[0].format.params.block_cols, 32U);
  EXPECT_TRUE(tensors[0].format.params.fp8_inputs);
  EXPECT_EQ(tensors[0].part, PartRole::kCodes);
  EXPECT_EQ(tensors[1].part, PartRole::kBlockScales);
  EXPECT_EQ(tensors[1].scalar_storage, Encoding::kE8M0);

  // Engram embed 1x32 MXFP8.
  EXPECT_EQ(tensors[2].format.encoding, Encoding::kMxfp8);
  EXPECT_EQ(tensors[2].part, PartRole::kCodes);
  EXPECT_EQ(tensors[3].part, PartRole::kBlockScales);
  EXPECT_FALSE(tensors[3].scalar_storage.has_value());

  // MTP expert packed I8 MXFP4.
  EXPECT_EQ(tensors[4].format.encoding, Encoding::kMxfp4);
  EXPECT_EQ(tensors[4].format.shape.ne[0], 5120ULL);
  EXPECT_EQ(tensors[4].format.shape.ne[1], 2304ULL);
  EXPECT_EQ(tensors[4].part, PartRole::kCodes);
  EXPECT_EQ(tensors[5].part, PartRole::kBlockScales);

  // Still refuses expert_dtype: fp4 without scale_fmt: ue8m0.
  constexpr std::string_view kBadConfig = R"({
    "quantization_config": {
      "quant_method": "fp8",
      "weight_block_size": [32, 32],
      "scale_fmt": "float",
      "expert_dtype": "fp4"
    }
  })";
  auto bad_parsed = base::json::Parse(kBadConfig);
  ASSERT_TRUE(bad_parsed.has_value());
  EXPECT_FALSE(import::RecognizeQuantization(bad_parsed->root(), nullptr).has_value());
}

TEST(Dsv41ComponentsTest, E8m0IdentityFoldIsExact) {
  const std::array<std::byte, 4> in{std::byte{0x00}, std::byte{0x7E}, std::byte{0x7F},
                                    std::byte{0xFF}};
  std::array<std::byte, 16> out{};
  auto ok = import::FoldScalar(import::ScalarFold::kIdentity, Encoding::kE8M0, in, out);
  ASSERT_TRUE(ok.has_value()) << ok.error().reason;
  std::array<std::uint32_t, 4> bits{};
  for (std::size_t i = 0; i < 4; ++i) {
    std::uint32_t v = 0;
    for (std::size_t b = 0; b < 4; ++b) {
      v |= std::to_integer<std::uint32_t>(out[(i * 4) + b]) << (b * 8U);
    }
    bits[i] = v;
  }
  EXPECT_EQ(bits[0], 0x00400000U);  // 2^-127 exact subnormal
  EXPECT_FLOAT_EQ(std::bit_cast<float>(bits[1]), 0.5F);
  EXPECT_FLOAT_EQ(std::bit_cast<float>(bits[2]), 1.0F);
  EXPECT_TRUE(std::isnan(std::bit_cast<float>(bits[3])));
}

TEST(Dsv41ComponentsTest, ShiftedSinkhornHcMatchesReference) {
  constexpr std::uint32_t kHc = 4;
  constexpr std::uint32_t kW = 8;
  constexpr std::uint32_t kMixHc = (2 + kHc) * kHc;
  constexpr float kHcEps = 1e-6F;
  constexpr float kNormEps = 1e-20F;

  std::vector<float> x(kHc * kW);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = 0.25F * static_cast<float>(i + 1);
  std::vector<float> fn(kMixHc * kHc * kW, 0.0F);
  for (std::size_t m = 0; m < kMixHc; ++m) fn[(m * kHc * kW) + (m % (kHc * kW))] = 0.3F;
  const std::array<float, 3> scale{0.5F, 0.7F, 1.1F};
  std::vector<float> base(kMixHc, 0.1F);
  std::vector<float> prev_pre{1.0F, 0.0F, 0.0F, 0.0F};
  std::vector<float> post_norm(kW, 1.0F);

  std::vector<float> out_shifted(kW), next_pre(kHc), post_out(kHc), comb_out(kHc * kHc);
  kernels::ggml::HcShiftSinkhornNormCpu(x, fn, scale, base, prev_pre, post_norm,
                                        {.width = kW,
                                         .streams = kHc,
                                         .iterations = 20,
                                         .norm_eps = kNormEps,
                                         .hc_eps = kHcEps,
                                         .shifted = true},
                                        out_shifted, next_pre, post_out, comb_out);

  // Doubly stochastic matrix check after 20 Sinkhorn iterations.
  for (std::uint32_t j = 0; j < kHc; ++j) {
    float rsum = 0.0F;
    float csum = 0.0F;
    for (std::uint32_t k = 0; k < kHc; ++k) {
      rsum += comb_out[(j * kHc) + k];
      csum += comb_out[(k * kHc) + j];
    }
    EXPECT_NEAR(rsum, 1.0F, 1e-4F);
    EXPECT_NEAR(csum, 1.0F, 1e-4F);
  }

  // Because prev_pre is [1, 0, 0, 0], shifted output equals RMSNorm(stream 0).
  double sq0 = 0.0;
  for (std::uint32_t i = 0; i < kW; ++i) sq0 += static_cast<double>(x[i]) * x[i];
  const double rstd0 = 1.0 / std::sqrt((sq0 / kW) + kNormEps);
  for (std::uint32_t i = 0; i < kW; ++i) {
    EXPECT_NEAR(out_shifted[i], static_cast<float>(x[i] * rstd0), 1e-5F);
  }

  // Compare against `hc.mix` component reference with `shifted = true`.
  const spec::ComponentRef ref{
      .kind = "hc.mix",
      .params = {spec::Param{.name = "mix", .value = std::string("sinkhorn")},
                 spec::Param{.name = "shifted", .value = true},
                 spec::Param{.name = "eps", .value = static_cast<double>(kNormEps)},
                 spec::Param{.name = "hc_eps", .value = static_cast<double>(kHcEps)},
                 spec::Param{.name = "iterations", .value = std::int64_t{20}}}};
  const components::StageFacts stage{.width = kW, .context = 128, .streams = kHc};
  auto inst = components::MakeInstance(ref, stage, components::Site::kLayer, 0, 0);
  ASSERT_TRUE(inst.has_value()) << inst.error();

  components::RefIO io;
  io.instance = &*inst;
  io.segments = {{.rows = 1, .past = 0, .read_cells = 0, .outputs = 1}};
  io.residual.assign(x.begin(), x.end());
  io.pre_mix.assign(prev_pre.begin(), prev_pre.end());
  io.weights.resize(7);
  io.weights[3] = fn;
  io.weights[4] = base;
  io.weights[5].assign(scale.begin(), scale.end());
  io.weights[6] = post_norm;

  auto ok = inst->def->reference(io);
  ASSERT_TRUE(ok.has_value()) << ok.error();
  ASSERT_EQ(io.stream.size(), kW);
  ASSERT_EQ(io.pre_mix.size(), kHc);
  for (std::uint32_t i = 0; i < kW; ++i) EXPECT_NEAR(io.stream[i], out_shifted[i], 1e-5);
  for (std::uint32_t j = 0; j < kHc; ++j) EXPECT_NEAR(io.pre_mix[j], next_pre[j], 1e-5);
}

TEST(Dsv41ComponentsTest, Csa2PackedKvAndCandidatePreFilterAndYocoLiveness) {
  // 1M context native packed KV+Index bytes ~= 0.869 GiB.
  const std::uint64_t bytes_1m = components::Dsv41PackedKvBytesForContext(1'048'576ULL);
  const double gib_1m = static_cast<double>(bytes_1m) / static_cast<double>(1ULL << 30U);
  EXPECT_NEAR(gib_1m, 0.869, 0.01);

  // Hierarchical candidate block pre-filter: 4 blocks of 8 positions, keep top 2.
  // Block 0 has score 10, block 1 has score 20, block 2 has score 1,
  // block 3 holds the newest reachable position (26) with score -5 and MUST be pinned.
  std::vector<float> logits(32, -10.0F);
  logits[3] = 10.0F;
  logits[10] = 20.0F;
  logits[17] = 1.0F;
  logits[26] = -5.0F;
  for (std::size_t i = 27; i < 32; ++i) logits[i] = -std::numeric_limits<float>::infinity();

  const auto keep = components::SelectCandidateBlocks(logits, /*compress_len=*/27,
                                                      /*topk_blocks=*/2, /*block_size=*/8);
  ASSERT_EQ(keep.size(), 32U);
  EXPECT_EQ(keep[0], 0);   // block 0 dropped
  EXPECT_EQ(keep[10], 1);  // block 1 kept (highest score 20)
  EXPECT_EQ(keep[17], 0);  // block 2 dropped
  EXPECT_EQ(keep[26], 1);  // block 3 pinned (newest reachable)

  // YOCO backward row-liveness cone across 40 DeepSeek-V4.1 layers.
  std::vector<components::YocoLayerInfo> layers(40);
  for (std::uint32_t l = 0; l < 40; ++l) {
    auto& info = layers[l];
    info.sliding_window = 128;
    if (l >= 2 && l <= 19) {
      info.compress_ratio = 2;
      info.kv_source_layer = (l < 8) ? 2 : (l < 14 ? 8 : 14);
      info.index_source_layer = (l < 8) ? 2 : (l < 14 ? 8 : 14);
    } else if (l >= 20) {
      info.compress_ratio = 1;
      info.kv_source_layer = 20;
      info.index_source_layer = static_cast<std::int32_t>(20 + (((l - 20) / 4) * 4));
    }
    info.is_kv_source = (l == 2 || l == 8 || l == 14 || l == 20);
    info.is_index_source =
        (l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 || l == 36);
    info.is_candidate_source = (l == 20);
    info.is_dspark_tap = (l >= 37 && l <= 39);
  }

  // Intermediate full-prompt chunk (no outputs, no snapshot): L21..39 skipped (0 rows!).
  const auto mid = components::ComputeYocoRowLiveness(layers, {.chunk_start = 0,
                                                               .chunk_rows = 4096,
                                                               .total_prompt_rows = 16384,
                                                               .requested_outputs = 0,
                                                               .snapshot_boundary = false});
  for (std::size_t l = 0; l <= 20; ++l) EXPECT_EQ(mid.row_count[l], 4096ULL) << "layer " << l;
  for (std::size_t l = 21; l < 40; ++l) EXPECT_EQ(mid.row_count[l], 0ULL) << "layer " << l;

  // Final chunk requesting 1 output token: L39 extends its own window KV by
  // win-1 = 127 rows (total 128 rows), L20 stays full chunk.
  const auto tail = components::ComputeYocoRowLiveness(layers, {.chunk_start = 12288,
                                                                .chunk_rows = 4096,
                                                                .total_prompt_rows = 16384,
                                                                .requested_outputs = 1,
                                                                .snapshot_boundary = false});
  EXPECT_EQ(tail.row_count[20], 4096ULL);
  EXPECT_EQ(tail.row_count[39], 128ULL);
  EXPECT_EQ(tail.row_count[21], 19ULL * 128ULL);

  // 512-row chunk followed by a 1-row final chunk (total=513, win=128):
  // L39 must keep the last win-1 = 127 rows of chunk 0 for its window KV ring!
  const auto one_tok_tail =
      components::ComputeYocoRowLiveness(layers, {.chunk_start = 0,
                                                  .chunk_rows = 512,
                                                  .total_prompt_rows = 513,
                                                  .requested_outputs = 0,
                                                  .snapshot_boundary = false});
  EXPECT_EQ(one_tok_tail.first_row[39], 385ULL);
  EXPECT_EQ(one_tok_tail.row_count[39], 127ULL);
  EXPECT_EQ(one_tok_tail.row_count[20], 512ULL);

  // Multi-chunk with a short final chunk: total 1000 rows, chunk 0 [0, 512)
  // requesting 0 outputs locally, chunk 1 [512, 1000) requesting 1 output.
  // L39 at row 999 reaches back 4*128 = 512 rows to L35 (row 487 < 512).
  // L35's own window KV extends back win-1 = 127 rows to row 360.
  // L36 starts at row 615 (self-window reach 488 < 512 -> last 24 rows live).
  const auto c0 = components::ComputeYocoRowLiveness(layers, {.chunk_start = 0,
                                                              .chunk_rows = 512,
                                                              .total_prompt_rows = 1000,
                                                              .requested_outputs = 0,
                                                              .snapshot_boundary = false});
  EXPECT_EQ(c0.row_count[39], 0ULL);
  EXPECT_EQ(c0.row_count[38], 0ULL);
  EXPECT_EQ(c0.row_count[37], 0ULL);
  EXPECT_EQ(c0.first_row[36], 488ULL);
  EXPECT_EQ(c0.row_count[36], 24ULL);
  EXPECT_EQ(c0.first_row[35], 360ULL);
  EXPECT_EQ(c0.row_count[35], 152ULL);
  EXPECT_EQ(c0.row_count[20], 512ULL);

  // Index source layers on L21..36 are NOT forced to all chunk rows (top-K is
  // per row): verify a 3-layer cone keeps only the consumer's live rows.
  std::vector<components::YocoLayerInfo> mini(3);
  mini[0] = {.is_kv_source = true, .sliding_window = 16};
  mini[1] = {
      .kv_source_layer = 0, .index_source_layer = 1, .is_index_source = true, .sliding_window = 16};
  mini[2] = {.kv_source_layer = 0, .index_source_layer = 1, .sliding_window = 16};
  const auto mini_live = components::ComputeYocoRowLiveness(mini, {.chunk_start = 0,
                                                                   .chunk_rows = 100,
                                                                   .total_prompt_rows = 100,
                                                                   .requested_outputs = 1,
                                                                   .snapshot_boundary = false});
  EXPECT_EQ(mini_live.row_count[0], 100ULL);
  EXPECT_LT(mini_live.row_count[1], 100ULL);
  EXPECT_EQ(mini_live.first_row[2], 84ULL);
  EXPECT_EQ(mini_live.row_count[2], 16ULL);
}

TEST(Dsv41ComponentsTest, MoePerModalityBiasAffectsSelectionOnly) {
  constexpr std::uint32_t kW = 4;
  constexpr std::uint32_t kE = 4;
  const spec::ComponentRef ref{
      .kind = "ffn.moe",
      .params = {spec::Param{.name = "placement", .value = std::string("none")},
                 spec::Param{.name = "eps", .value = 1e-6},
                 spec::Param{.name = "activation", .value = std::string("silu_clamp")},
                 spec::Param{.name = "hidden", .value = std::int64_t{0}},
                 spec::Param{.name = "experts", .value = std::int64_t{kE}},
                 spec::Param{.name = "used", .value = std::int64_t{1}},
                 spec::Param{.name = "expert_hidden", .value = std::int64_t{2}},
                 spec::Param{.name = "router", .value = std::string("sqrt_softplus")},
                 spec::Param{.name = "router_input", .value = std::string("stream")},
                 spec::Param{.name = "normalize", .value = true},
                 spec::Param{.name = "route_scale", .value = 1.5},
                 spec::Param{.name = "router_bias_vl", .value = true},
                 spec::Param{.name = "limit", .value = 10.0}}};
  const components::StageFacts stage{.width = kW, .context = 64, .streams = 1};
  auto inst = components::MakeInstance(ref, stage, components::Site::kLayer, 0, 0);
  ASSERT_TRUE(inst.has_value()) << inst.error();

  // Construct 2 identical rows: row 0 is text (mask=0) -> bias picks expert 0;
  // row 1 is image (mask=1) -> bias_vl picks expert 2.
  // Expert 0 outputs [1,1,1,1]; expert 2 outputs [3,3,3,3].
  components::RefIO io;
  io.instance = &*inst;
  io.segments = {{.rows = 2, .past = 0, .read_cells = 0, .outputs = 2}};
  io.stream = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0};
  // Sentinel carry proves router_bias_vl uses image_mask and never aliases
  // hc.mix's post-weight carry.
  io.carry = {99.0, 99.0};
  io.image_mask = {0.0, 1.0};
  io.weights.resize(inst->def->roles.size());
  const auto role_id = [&](std::string_view name) -> std::size_t {
    for (std::size_t i = 0; i < inst->def->roles.size(); ++i) {
      if (inst->def->roles[i].name == name) return i;
    }
    return inst->def->roles.size();
  };
  // kRouter: zero weights so raw scores are equal -> weights = 1.5 for both!
  io.weights[role_id("router")].assign(kW * kE, 0.0F);
  io.weights[role_id("gate_experts")].assign(kE * 2 * kW, 1.0F);
  io.weights[role_id("up_experts")].assign(kE * 2 * kW, 1.0F);
  const std::size_t down_role = role_id("down_experts");
  io.weights[down_role].assign(kE * kW * 2, 0.0F);
  for (std::uint32_t i = 0; i < kW * 2; ++i) {
    io.weights[down_role][i] = 1.0F;                 // expert 0
    io.weights[down_role][(2 * kW * 2) + i] = 3.0F;  // expert 2
  }
  // kRouterBias favors expert 0; kRouterBiasVl favors expert 2.
  io.weights[role_id("router_bias")] = {100.0F, 0.0F, 0.0F, 0.0F};
  io.weights[role_id("router_bias_vl")] = {0.0F, 0.0F, 100.0F, 0.0F};

  auto ok = inst->def->reference(io);
  ASSERT_TRUE(ok.has_value()) << ok.error();
  // Ratio of image row output to text row output must be exactly 3.0 (proving
  // bias_vl changed expert selection without altering the unbiased routing weight).
  EXPECT_NEAR(io.stream[kW] / io.stream[0], 3.0, 1e-5);
  EXPECT_DOUBLE_EQ(io.carry[0], 99.0);
  EXPECT_DOUBLE_EQ(io.carry[1], 99.0);

  // InferRoute must accept a 2D [E, rows] bias for kSqrtSoftplusBias.
  ir::Builder b;
  const auto fmt_2d = ir::Dense(Encoding::kF32, ir::ShapeOf({kE, 2}));
  const ir::TensorId logits = b.Input(fmt_2d, "logits");
  const ir::TensorId bias_2d = b.Input(fmt_2d, "bias_2d");
  const ir::Outputs routed = b.Route(logits, bias_2d, {}, {},
                                     {.kind = ir::RouteKind::kSqrtSoftplusBias,
                                      .normalize = true,
                                      .experts = kE,
                                      .used = 1,
                                      .scale = 1.5F});
  auto g = std::move(b).Finish();
  ASSERT_TRUE(g.has_value()) << g.error().detail;
  EXPECT_TRUE(routed[0].valid());
  EXPECT_TRUE(routed[1].valid());
}

TEST(Dsv41ComponentsTest, EngramGateMath) {
  constexpr std::uint32_t kDim = 4;
  constexpr std::uint32_t kHc = 2;
  std::vector<float> h{1.0F, 2.0F, 3.0F, 4.0F, 4.0F, 3.0F, 2.0F, 1.0F,   // row 0 (active)
                       1.0F, 1.0F, 1.0F, 1.0F, 2.0F, 2.0F, 2.0F, 2.0F};  // row 1 (masked)
  const std::vector<float> h_orig = h;
  const std::vector<float> key = h;
  const std::vector<float> value{0.5F, -0.5F, 1.0F, -1.0F, 10.0F, 10.0F, 10.0F, 10.0F};
  const std::vector<float> qw(kHc * kDim, 1.0F);
  const std::vector<float> kw(kHc * kDim, 1.0F);
  const std::vector<std::uint8_t> mask{1, 0};
  std::vector<float> gates(2 * kHc, -1.0F);

  kernels::ggml::EngramGateAddCpu(
      h, key, value, qw, kw, mask,
      {.dim = kDim, .hc_mult = kHc, .eps = 1e-20F, .clamp_value = 1e-6F}, gates);

  // Row 0 active: positive dot => gate > 0.5 and h updated.
  EXPECT_GT(gates[0], 0.5F);
  EXPECT_GT(gates[1], 0.5F);
  EXPECT_NEAR(h[0], h_orig[0] + (gates[0] * value[0]), 1e-5F);

  // Row 1 masked: gate == 0 and h untouched.
  EXPECT_FLOAT_EQ(gates[2], 0.0F);
  EXPECT_FLOAT_EQ(gates[3], 0.0F);
  for (std::size_t i = kHc * kDim; i < h.size(); ++i) EXPECT_FLOAT_EQ(h[i], h_orig[i]);
}

TEST(Dsv41ComponentsTest, VisionImageGridAndReadingOrder) {
  const auto& vision = spec::mappings::VisionDsv41Mapping();
  EXPECT_TRUE(std::ranges::contains(vision.source_architectures, std::string_view("deepseek_v41")));
  ASSERT_NE(vision.stage_recipe, nullptr);

  bool saw_input = false;
  bool saw_rope = false;
  for (const auto& step : vision.stage_recipe->steps) {
    if (step.kind == spec::RecipeStep::Kind::kNode && step.node != nullptr &&
        step.node->component_kind == "image.input") {
      saw_input = true;
      for (const auto& p : step.node->params) {
        if (p.name == "align") {
          EXPECT_EQ(p.value.kind, spec::ExprKind::kMultiply);
        }
        if (p.name == "filter") {
          EXPECT_EQ(p.value.kind, spec::ExprKind::kText);
          EXPECT_EQ(p.value.name, "bicubic");
        }
        if (p.name == "pad") {
          EXPECT_EQ(p.value.kind, spec::ExprKind::kText);
          EXPECT_EQ(p.value.name, "none");
        }
        if (p.name == "media_begin" || p.name == "media_end") {
          const auto* bytes = std::get_if<std::vector<std::int64_t>>(&p.value.literal);
          ASSERT_NE(bytes, nullptr);
          std::string text;
          for (const auto v : *bytes) text.push_back(static_cast<char>(v));
          EXPECT_NE(text.find("\xEF\xBD\x9C"), std::string::npos);
        }
      }
    }
    if (step.kind == spec::RecipeStep::Kind::kRepeat && step.repeat != nullptr) {
      EXPECT_EQ(step.repeat->input.name, "patches");
      for (const auto& inner : step.repeat->body) {
        if (inner.kind == spec::RecipeStep::Kind::kNode && inner.node != nullptr &&
            inner.node->component_kind == "rope.spatial") {
          saw_rope = true;
          EXPECT_FALSE(inner.node->has_auxiliary);
          for (const auto& p : inner.node->params) {
            if (p.name == "layout") {
              EXPECT_EQ(p.value.kind, spec::ExprKind::kText);
              EXPECT_EQ(p.value.name, "vision");
            }
            if (p.name == "prefix_tokens") {
              const auto* iv = std::get_if<std::int64_t>(&p.value.literal);
              ASSERT_NE(iv, nullptr);
              EXPECT_EQ(*iv, 0);
            }
          }
        }
      }
    }
  }
  EXPECT_TRUE(saw_input);
  EXPECT_TRUE(saw_rope);
  // Large 4096x4096 image must shrink to <= 1024 LLM tokens.
  const auto big = llmp::components::PlanImageGrid(4096, 4096, 14, 3, 1024, 295936, 0);
  EXPECT_LE(spec::mappings::Dsv41NumImageTokens(big.llm_h, big.llm_w), 1024U);
  EXPECT_EQ(big.vit_h * 14U, big.best_height);
  EXPECT_EQ(big.vit_w * 14U, big.best_width);

  // Reading order layout: [START] + ([IMAGE]*w + [NEWLINE])*h + [END].
  const auto types = spec::mappings::Dsv41BuildImageTokenTypes(2, 3);
  ASSERT_EQ(types.size(), spec::mappings::Dsv41NumImageTokens(2, 3));
  EXPECT_EQ(types.size(), 10U);
  EXPECT_EQ(types[0], spec::mappings::Dsv41ImageTokenType::kImageStart);
  EXPECT_EQ(types[1], spec::mappings::Dsv41ImageTokenType::kImage);
  EXPECT_EQ(types[2], spec::mappings::Dsv41ImageTokenType::kImage);
  EXPECT_EQ(types[3], spec::mappings::Dsv41ImageTokenType::kImage);
  EXPECT_EQ(types[4], spec::mappings::Dsv41ImageTokenType::kImageNewline);
  EXPECT_EQ(types[8], spec::mappings::Dsv41ImageTokenType::kImageNewline);
  EXPECT_EQ(types[9], spec::mappings::Dsv41ImageTokenType::kImageEnd);
}

TEST(Dsv41ComponentsTest, Gguf1214Backbone) {
  const std::filesystem::path dir =
      "/mnt/llm/checkpoints/hf/unsloth/"
      "DeepSeek-V4.1-Flash-1214-GGUF@d84dcdef7b153330554f89c54070152486b12b8f";
  const auto path = dir / "UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf";
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "GGUF archive absent";
  auto source = import::ReadCheckpoint(path);
  ASSERT_TRUE(source) << source.error().ToString();
  constexpr import::NormalizationLimits limits{4ULL << 30U, 1ULL << 48U};
  auto plan = import::Normalize(*source, limits);
  ASSERT_TRUE(plan) << plan.error().ToString();
  EXPECT_EQ(plan->spec().stages.front().layers.size(), 40U);
  auto valid = components::ValidateSpec(plan->spec(), plan->canonical().tensors);
  ASSERT_TRUE(valid) << valid.error();
  const auto* a = source->FindTensor("blk.1.engram_table.weight");
  const auto* b = source->FindTensor("blk.14.engram_table.weight");
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  EXPECT_EQ(a->format.encoding, Encoding::kIQ4_NL);
  EXPECT_EQ(b->format.encoding, Encoding::kIQ4_NL);
  EXPECT_EQ(a->extent.offset + a->extent.bytes, b->extent.offset);
  const import::NormalizationTarget target{&spec::mappings::Dsv41GgufMapping(), plan->spec(),
                                           plan->canonical()};
  auto dspark = import::ReadCheckpoint(dir / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf");
  ASSERT_TRUE(dspark) << dspark.error().ToString();
  auto draft = import::Normalize(*dspark, limits, &target, {.component = "dspark_v41"});
  ASSERT_TRUE(draft) << draft.error().ToString();
  const std::array<std::span<const spec::SourceTensor>, 2> tables{plan->canonical().tensors,
                                                                  draft->canonical().tensors};
  auto composed =
      components::ValidateSpec(draft->spec(), tables, components::ValidationPurpose::kImport);
  ASSERT_TRUE(composed) << composed.error();
}

TEST(Dsv41ComponentsTest, Dspark1214ConfidenceBinding) {
  const std::filesystem::path path =
      "/mnt/llm/checkpoints/hf/Mia-AiLab/"
      "DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw@deadcf390b3057d7d4b359ba26dc42fb9a071635";
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "NAS checkpoint not mounted";
  import::ReadOptions opts{.archive_roots = {"/mnt/llm/checkpoints"}};
  auto ckpt = import::ReadCheckpoint(path, opts);
  ASSERT_TRUE(ckpt) << ckpt.error().ToString();
  // Mia omits the embedding tables entirely, including from its index.
  // Resolve upstream shard descriptors via the TFQ manifest for this metadata check.
  const std::filesystem::path upstream =
      "/mnt/llm/checkpoints/hf/TensorFold/"
      "DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw@8ad7784ba0d7b93e30e97a33f67be12369b1e308";
  if (!std::filesystem::exists(upstream)) GTEST_SKIP() << "external Engram tables absent";
  auto official = import::ReadSafetensors(upstream, opts);
  ASSERT_TRUE(official) << official.error().ToString();
  for (auto t : official->tensors) {
    if (!t.name.contains(".engram.embed.") || ckpt->FindTensor(t.name)) continue;
    auto f = official->files[t.extent.file];
    auto it = std::ranges::find(ckpt->files, f.path, &import::SourceFile::path);
    t.extent.file = static_cast<std::uint32_t>(it - ckpt->files.begin());
    if (it == ckpt->files.end()) ckpt->files.push_back(f);
    ckpt->tensors.push_back(std::move(t));
  }
  constexpr import::NormalizationLimits limits{4ULL << 30U, 1ULL << 48U};
  auto plan = import::Normalize(*ckpt, limits);
  ASSERT_TRUE(plan) << plan.error().ToString();
  const import::NormalizationTarget target{&spec::mappings::Dsv41Mapping(), plan->spec(),
                                           plan->canonical()};
  const auto validate = [&](const auto& composed) {
    const std::array<std::span<const spec::SourceTensor>, 2> tables{plan->canonical().tensors,
                                                                    composed.canonical().tensors};
    auto valid =
        components::ValidateSpec(composed.spec(), tables, components::ValidationPurpose::kImport);
    EXPECT_TRUE(valid) << valid.error();
  };
  const std::filesystem::path gguf =
      "/mnt/llm/checkpoints/hf/unsloth/"
      "DeepSeek-V4.1-Flash-1214-GGUF@d84dcdef7b153330554f89c54070152486b12b8f/"
      "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf";
  if (std::filesystem::exists(gguf)) {
    auto source = import::ReadCheckpoint(gguf);
    ASSERT_TRUE(source) << source.error().ToString();
    auto q8 = import::Normalize(*source, limits, &target, {.component = "dspark_v41"});
    EXPECT_TRUE(q8) << q8.error().ToString();
    if (q8) {
      EXPECT_EQ(q8->spec().stages.back().layers.size(), 3U);
      validate(*q8);
    }
  }
  auto draft = import::Normalize(*ckpt, limits, &target, {.component = "dspark"});
  ASSERT_TRUE(draft) << draft.error().ToString();
  validate(*draft);
  EXPECT_TRUE(std::ranges::any_of(draft->canonical().tensors,
                                  [](const auto& t) { return t.name == "conf_proj.weight"; }));
}

TEST(Dsv41ComponentsTest, RealCheckpointNormalizeSynthesizeAndInstances) {
  const std::filesystem::path official_root =
      "/mnt/llm/checkpoints/hf/deepseek-ai/"
      "DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522";
  const std::filesystem::path tfq_root =
      "/mnt/llm/checkpoints/hf/TensorFold/"
      "DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw@8ad7784ba0d7b93e30e97a33f67be12369b1e308";
  if (!std::filesystem::exists(official_root / "config.json") ||
      !std::filesystem::exists(tfq_root / "config.json")) {
    GTEST_SKIP() << "DeepSeek-V4.1-Flash-1214 checkpoint archive absent";
  }

  // Read the non-MoE safetensors shards directly here (TFQ6 directory
  // ReadCheckpoint routes through ReadTfq6, which returns container="tfq6" and
  // is tested by RealCheckpointVisionRecipeExpands + Tfq6FormatTest).
  import::ReadOptions opts{.archive_roots = {"/mnt/llm/checkpoints"}};
  auto ckpt = import::ReadSafetensors(tfq_root, opts);
  ASSERT_TRUE(ckpt.has_value()) << ckpt.error().ToString();

  // Append the official DeepSeek-V4.1 MXFP4 routed expert headers for layers
  // 0..39 (TFQ 1.15 stores routed experts in moe_L*.tffp6, which is Chunk E3).
  // Re-run ApplyQuantization on the real checkpoint's quantization config so
  // the added descriptors match official shard headers verbatim.
  const auto synthetic_file = static_cast<std::uint32_t>(ckpt->files.size());
  std::uint64_t next_offset = 0;
  auto add_expert = [&](std::uint32_t layer, std::uint32_t expert, std::string_view proj,
                        std::uint64_t n, std::uint64_t k_packed) {
    const format::TensorFormat fmt{.encoding = Encoding::kMxfp4,
                                   .layout = format::Layout::kSplit,
                                   .shape = ir::ShapeOf({k_packed * 2ULL, n})};
    const std::string base = "layers." + std::to_string(layer) + ".ffn.experts." +
                             std::to_string(expert) + "." + std::string(proj);
    const std::uint64_t wbytes = n * k_packed;
    const std::uint64_t sbytes = n * (k_packed / 16ULL);
    ckpt->tensors.push_back(
        {.name = base + ".weight",
         .format = fmt,
         .part = PartRole::kCodes,
         .experts = false,
         .extent = {.file = synthetic_file, .offset = next_offset, .bytes = wbytes},
         .dtype = "I8",
         .dims = {n, k_packed},
         .scalar_storage = std::nullopt});
    next_offset += wbytes;
    ckpt->tensors.push_back(
        {.name = base + ".scale",
         .format = fmt,
         .part = PartRole::kBlockScales,
         .experts = false,
         .extent = {.file = synthetic_file, .offset = next_offset, .bytes = sbytes},
         .dtype = "F8_E8M0",
         .dims = {n, k_packed / 16ULL},
         .scalar_storage = std::nullopt});
    next_offset += sbytes;
  };
  for (std::uint32_t l = 0; l < 40; ++l) {
    for (std::uint32_t e = 0; e < 384; ++e) {
      add_expert(l, e, "w1", 2304, 2560);
      add_expert(l, e, "w3", 2304, 2560);
      add_expert(l, e, "w2", 5120, 1152);
    }
  }
  ckpt->files.push_back({.name = "synthetic-moe-headers",
                         .path = "/synthetic/moe-headers.safetensors",
                         .bytes = next_offset,
                         .device = 1,
                         .inode = 1});

  auto bound = import::NormalizationBound(*ckpt);
  ASSERT_TRUE(bound.has_value()) << bound.error().ToString();
  import::NormalizationLimits limits{.metadata_bytes = bound->metadata_bytes * 4ULL,
                                     .work_units = bound->work_units * 4ULL};
  auto plan = import::Normalize(*ckpt, limits);
  if (!plan.has_value() && plan.error().kind == import::ItemKind::kTensor &&
      plan.error().item < ckpt->tensors.size()) {
    const auto& t = ckpt->tensors[plan.error().item];
    ADD_FAILURE() << "failing tensor[" << plan.error().item << "] name=" << t.name
                  << " dtype=" << t.dtype << " bytes=" << t.extent.bytes
                  << " part=" << static_cast<int>(t.part)
                  << " enc=" << static_cast<int>(t.format.encoding)
                  << " layout=" << static_cast<int>(t.format.layout)
                  << " rank=" << t.format.shape.rank << " dims=" << t.dims.size();
  }
  ASSERT_TRUE(plan.has_value()) << plan.error().ToString();

  const auto& spec = plan->spec();
  ASSERT_FALSE(spec.stages.empty());
  auto instances = components::InstancesOf(spec, 0);
  ASSERT_TRUE(instances.has_value()) << instances.error();
  EXPECT_EQ(instances->layers.size(), 40U);

  // Verify CSA2 source layer ownership on synthesized attention instances.
  EXPECT_EQ(instances->layers[2].at(1).params.Int("kv_source_layer"), 2);
  EXPECT_EQ(instances->layers[7].at(1).params.Int("kv_source_layer"), 2);
  EXPECT_EQ(instances->layers[19].at(1).params.Int("kv_source_layer"), 14);
  EXPECT_EQ(instances->layers[20].at(1).params.Int("kv_source_layer"), 20);
  EXPECT_EQ(instances->layers[39].at(1).params.Int("kv_source_layer"), 20);
  EXPECT_EQ(instances->layers[23].at(1).params.Int("index_source_layer"), 20);
  EXPECT_EQ(instances->layers[24].at(1).params.Int("index_source_layer"), 24);
  EXPECT_EQ(instances->layers[39].at(1).params.Int("index_source_layer"), 36);

  // Verify Engram side instances on layers {1, 14}.
  EXPECT_EQ(instances->side.size(), 2U);

  // Also validate direct Synthesize on the canonical source.
  auto synth = spec::Synthesize(spec::mappings::Dsv41Mapping(), plan->canonical(), plan->values());
  ASSERT_TRUE(synth.has_value()) << synth.error();
}

TEST(Dsv41ComponentsTest, RealCheckpointVisionRecipeExpands) {
  const std::filesystem::path tfq_root =
      "/mnt/llm/checkpoints/hf/TensorFold/"
      "DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw@8ad7784ba0d7b93e30e97a33f67be12369b1e308";
  if (!std::filesystem::exists(tfq_root / "config.json")) {
    GTEST_SKIP() << "DeepSeek-V4.1-Flash-1214 checkpoint archive absent";
  }

  // Read through ReadCheckpoint -> ReadTfq6 (validating all 40 .tffp6 headers
  // + delegating non-MoE Vision tensors from safetensors shards). Skip full
  // 73.5 GiB NAS XXH64 payload hashing in this vision-recipe test; full real
  // shard XXH64 verification is covered by Tfq6FormatTest.
  import::ReadOptions opts{.archive_roots = {"/mnt/llm/checkpoints"},
                           .verify_tfq6_checksums = false};
  auto ckpt = import::ReadCheckpoint(tfq_root, opts);
  ASSERT_TRUE(ckpt.has_value()) << ckpt.error().ToString();

  // The tower, aligner and three learned boundary tokens.
  std::vector<import::Tensor> vis_tensors;
  for (const auto& t : ckpt->tensors) {
    if (t.name.starts_with("vision.") || t.name.starts_with("aligner.") ||
        t.name.starts_with("image_")) {
      vis_tensors.push_back(t);
    }
  }
  ASSERT_EQ(vis_tensors.size(), 266U);

  const auto& vision = spec::mappings::VisionDsv41Mapping();
  ASSERT_NE(vision.stage_recipe, nullptr);
  auto preflight = import::PreflightStageRecipe(*vision.stage_recipe, {}, UINT64_MAX,
                                                ckpt->metadata, vis_tensors, ckpt->container);
  ASSERT_TRUE(preflight.has_value()) << preflight.error();
  auto expanded = import::ExpandStageRecipe(*vision.stage_recipe, {}, 512ULL << 20U, ckpt->metadata,
                                            vis_tensors, ckpt->container);
  ASSERT_TRUE(expanded.has_value()) << expanded.error();
  EXPECT_EQ(expanded->tensors.size(), vis_tensors.size());
  EXPECT_EQ(expanded->stage.role, spec::StageRole::kEncoder);
  EXPECT_EQ(expanded->stage.name, "vision");
}

TEST(Dsv41ComponentsTest, EngramReferenceRespectsImageMask) {
  constexpr std::uint64_t kW = 4;
  constexpr std::uint64_t kHc = 2;
  constexpr std::uint64_t kInW = 3;
  const spec::ComponentRef ref{
      .kind = "residual.engram",
      .params = {spec::Param{.name = "input", .value = std::string("engram_side_1")},
                 spec::Param{.name = "input_width", .value = static_cast<std::int64_t>(kInW)},
                 spec::Param{.name = "eps", .value = 1e-20},
                 spec::Param{.name = "clamp_value", .value = 1e-6}}};
  const components::StageFacts stage{.width = kW, .context = 128, .streams = kHc};
  auto inst = components::MakeInstance(ref, stage, components::Site::kLayer, 1, 0);
  ASSERT_TRUE(inst.has_value()) << inst.error();
  ASSERT_NE(inst->def->reference, nullptr);

  components::RefIO io;
  io.instance = &*inst;
  io.segments = {{.rows = 2}};
  io.residual = {1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0};
  const std::vector<double> orig = io.residual;
  io.side = {0.5, -0.25, 1.0, 0.5, -0.25, 1.0};
  io.image_mask = {0.0, 1.0};  // row 0 text (active), row 1 image (masked)
  io.weights.resize(3);
  io.weights[0].assign(kW * kHc, 1.0F);
  io.weights[1].assign(kW * kHc, 1.0F);
  io.weights[2].assign(((1 + kHc) * kW) * kInW, 0.25F);

  auto ok = inst->def->reference(io);
  ASSERT_TRUE(ok.has_value()) << ok.error();

  // Row 0 active: residual changed.
  bool row0_changed = false;
  for (std::size_t i = 0; i < kW * kHc; ++i) {
    if (std::fabs(io.residual[i] - orig[i]) > 1e-9) row0_changed = true;
  }
  EXPECT_TRUE(row0_changed);
  // Row 1 masked: gate forced to 0, residual untouched.
  for (std::size_t i = kW * kHc; i < orig.size(); ++i) {
    EXPECT_DOUBLE_EQ(io.residual[i], orig[i]);
  }
}

TEST(Dsv41ComponentsTest, Csa2CrossLayerIndexSharingReference) {
  // Small CSA2 producer (layer 20) -> consumer (layer 21) sharing kv & index.
  constexpr std::uint64_t kW = 8;
  constexpr std::uint64_t kHeads = 2;
  constexpr std::uint64_t kD = 4;
  constexpr std::uint64_t kQr = 4;
  constexpr std::uint64_t kOr = 4;
  constexpr std::uint64_t kG = 1;
  constexpr std::uint64_t kIdim = 4;
  constexpr std::uint64_t kIh = 2;
  constexpr std::uint64_t kTopK = 1;
  const spec::ComponentRef ref{
      .kind = "attention.mqa",
      .params = {spec::Param{.name = "placement", .value = std::string("none")},
                 spec::Param{.name = "eps", .value = 1e-6},
                 spec::Param{.name = "heads", .value = static_cast<std::int64_t>(kHeads)},
                 spec::Param{.name = "head_dim", .value = static_cast<std::int64_t>(kD)},
                 spec::Param{.name = "rope_dims", .value = static_cast<std::int64_t>(2)},
                 spec::Param{.name = "q_rank", .value = static_cast<std::int64_t>(kQr)},
                 spec::Param{.name = "o_rank", .value = static_cast<std::int64_t>(kOr)},
                 spec::Param{.name = "o_groups", .value = static_cast<std::int64_t>(kG)},
                 spec::Param{.name = "window", .value = static_cast<std::int64_t>(4)},
                 spec::Param{.name = "rope_base", .value = 10000.0},
                 spec::Param{.name = "ratio", .value = static_cast<std::int64_t>(1)},
                 spec::Param{.name = "no_ape", .value = true},
                 spec::Param{.name = "indexer", .value = true},
                 spec::Param{.name = "indexer_heads", .value = static_cast<std::int64_t>(kIh)},
                 spec::Param{.name = "index_dim", .value = static_cast<std::int64_t>(kIdim)},
                 spec::Param{.name = "top_k", .value = static_cast<std::int64_t>(kTopK)},
                 spec::Param{.name = "kv_source_layer", .value = static_cast<std::int64_t>(20)},
                 spec::Param{.name = "index_source_layer", .value = static_cast<std::int64_t>(20)},
                 spec::Param{.name = "cache", .value = std::string("full")}}};
  const components::StageFacts stage{.width = kW, .context = 128, .streams = 1};
  auto prod_inst = components::MakeInstance(ref, stage, components::Site::kLayer, 20, 0);
  ASSERT_TRUE(prod_inst.has_value()) << prod_inst.error();
  auto cons_inst = components::MakeInstance(ref, stage, components::Site::kLayer, 21, 0);
  ASSERT_TRUE(cons_inst.has_value()) << cons_inst.error();
  ASSERT_NE(prod_inst->def->reference, nullptr);

  auto prod_shapes = prod_inst->def->shapes(*prod_inst);
  ASSERT_TRUE(prod_shapes.has_value()) << prod_shapes.error();
  auto cons_shapes = cons_inst->def->shapes(*cons_inst);
  ASSERT_TRUE(cons_shapes.has_value()) << cons_shapes.error();

  std::map<std::pair<std::int32_t, std::size_t>, std::vector<std::vector<std::int32_t>>> shared;
  const std::vector<double> stream(kW * 3, 0.25);

  auto fill_weights = [&](const std::vector<components::RoleShape>& shapes,
                          std::vector<std::vector<float>>& weights) {
    weights.resize(prod_inst->def->roles.size());
    for (const auto& rs : shapes) {
      std::uint64_t count = 1;
      for (std::size_t i = 0; i < rs.rank; ++i) count *= rs.ne[i];
      weights[rs.role].assign(static_cast<std::size_t>(count), 0.125F);
    }
  };

  components::RefIO pio;
  pio.instance = &*prod_inst;
  pio.segments = {{.rows = 3, .past = 0, .read_cells = 4}};
  pio.stream = stream;
  fill_weights(*prod_shapes, pio.weights);
  pio.state_cells = {4, 4, 1, 1, 4, 1, 1};
  pio.state.resize(1);
  pio.state[0] = {std::vector<double>(4 * kD, 0.0),    std::vector<double>(4 * kD, 0.0),
                  std::vector<double>(kD, 0.0),        std::vector<double>(kD, 0.0),
                  std::vector<double>(4 * kIdim, 0.0), std::vector<double>(kIdim, 0.0),
                  std::vector<double>(kIdim, 0.0)};
  pio.publish_index_ids = [&](std::int32_t layer, std::size_t seg,
                              const std::vector<std::vector<std::int32_t>>& ids) {
    shared[{layer, seg}] = ids;
  };
  auto pok = prod_inst->def->reference(pio);
  ASSERT_TRUE(pok.has_value()) << pok.error();
  ASSERT_EQ(shared.size(), 1U);
  ASSERT_EQ(shared.at({20, 0}).size(), 3U);

  // Consumer layer 21 must refuse when no shared_index_ids hook is supplied.
  components::RefIO cio_missing;
  cio_missing.instance = &*cons_inst;
  cio_missing.segments = pio.segments;
  cio_missing.stream = stream;
  fill_weights(*cons_shapes, cio_missing.weights);
  cio_missing.state_cells = pio.state_cells;
  cio_missing.state = pio.state;
  EXPECT_FALSE(cons_inst->def->reference(cio_missing).has_value());

  // Consumer layer 21 succeeds when supplied producer layer 20's top-K ids.
  components::RefIO cio = cio_missing;
  cio.shared_index_ids = [&](std::int32_t layer,
                             std::size_t seg) -> const std::vector<std::vector<std::int32_t>>* {
    const auto it = shared.find({layer, seg});
    return it == shared.end() ? nullptr : &it->second;
  };
  auto cok = cons_inst->def->reference(cio);
  ASSERT_TRUE(cok.has_value()) << cok.error();
  ASSERT_EQ(cio.stream.size(), pio.stream.size());
  for (std::size_t i = 0; i < cio.stream.size(); ++i) {
    EXPECT_NEAR(cio.stream[i], pio.stream[i], 1e-12);
  }
  // With tied scores the first 2047 blocks and the last block must win.
  // Make an excluded cell the next indexer's strongest match.
  constexpr std::uint32_t kCells = 20480;
  auto hierarchical = ref;
  hierarchical.params.push_back({.name = "candidate_source_layer", .value = std::int64_t{20}});
  hierarchical.params.push_back({.name = "candidate_topk_blocks", .value = std::int64_t{2048}});
  hierarchical.params.push_back({.name = "candidate_block_size", .value = std::int64_t{8}});
  hierarchical.params.push_back({.name = "indexer_hadamard", .value = false});
  const components::StageFacts large{.width = kW, .context = kCells, .streams = 1};
  auto source = components::MakeInstance(hierarchical, large, components::Site::kLayer, 20, 0);
  ASSERT_TRUE(source) << source.error();
  auto missing = hierarchical;
  std::erase_if(missing.params, [](const auto& p) { return p.name == "candidate_source_layer"; });
  EXPECT_FALSE(components::MakeInstance(missing, large, components::Site::kLayer, 20, 0));

  // Above 2048 x 8 cells the rounded mask no longer fuses selection.
  spec::Stage admission{.name = "target", .context = 262144};
  admission.stream.width = kW;
  admission.layers.resize(21);
  admission.layers.back().components.push_back(hierarchical);
  const spec::ModelSpec model_spec{.stages = {admission}};
  auto bound = components::StagePrefillRows(model_spec, 0, 262144, 4096, true);
  ASSERT_TRUE(bound) << bound.error();
  EXPECT_EQ(*bound, 2047U);
  components::RefIO producer;
  producer.instance = &*source;
  producer.segments = {{.rows = 1, .past = kCells - 1, .read_cells = kCells}};
  producer.stream.assign(kW, 0.25);
  fill_weights(*prod_shapes, producer.weights);
  for (auto& w : producer.weights) std::ranges::fill(w, 0.0F);
  producer.state_cells = {kCells, kCells, 1, 1, kCells, 1, 1};
  producer.state = pio.state;
  for (auto index : {0U, 1U, 4U}) producer.state[0][index].resize(kCells * kD);
  components::RefIO::Candidates masks;
  producer.publish_candidates = [&](std::int32_t layer, std::size_t segment, const auto& rows) {
    EXPECT_EQ(layer, 20);
    EXPECT_EQ(segment, 0U);
    masks = rows;
  };
  auto published = source->def->reference(producer);
  ASSERT_TRUE(published) << published.error();
  ASSERT_EQ(masks.size(), 1U);
  ASSERT_EQ(masks[0].size(), kCells);
  for (std::size_t c = 0; c < kCells; ++c)
    ASSERT_EQ(masks[0][c], c < 2047 * 8 || c >= kCells - 8) << c;

  for (auto& param : hierarchical.params)
    if (param.name == "index_source_layer") param.value = std::int64_t{24};
  auto next = components::MakeInstance(hierarchical, large, components::Site::kLayer, 24, 0);
  ASSERT_TRUE(next) << next.error();
  auto next_shapes = next->def->shapes(*next);
  ASSERT_TRUE(next_shapes) << next_shapes.error();
  auto consumer = producer;
  consumer.instance = &*next;
  consumer.stream.assign(kW, 0.25);
  fill_weights(*next_shapes, consumer.weights);
  consumer.state[0][4][0] = 10;
  consumer.state[0][4][18000 * kIdim] = 1000;
  consumer.shared_candidates = [&](std::int32_t layer, std::size_t segment) {
    EXPECT_EQ(layer, 20);
    EXPECT_EQ(segment, 0U);
    return &masks;
  };
  consumer.publish_index_ids = pio.publish_index_ids;
  auto unfiltered = consumer;
  auto filtered = next->def->reference(consumer);
  ASSERT_TRUE(filtered) << filtered.error();
  EXPECT_EQ(shared.at({24, 0}).at(0).at(0), 0);
  auto partial = hierarchical;
  for (auto& param : partial.params)
    if (param.name == "top_k") param.value = std::int64_t{2};
  auto sparse = components::MakeInstance(partial, large, components::Site::kLayer, 24, 0);
  ASSERT_TRUE(sparse) << sparse.error();
  consumer.instance = &*sparse;
  std::ranges::fill(masks[0], 0);
  masks[0].back() = 1;
  ASSERT_TRUE(sparse->def->reference(consumer));
  EXPECT_EQ(shared.at({24, 0}).at(0), std::vector<std::int32_t>{kCells - 1});
  std::ranges::fill(masks[0], 1);
  ASSERT_TRUE(next->def->reference(unfiltered));
  EXPECT_EQ(shared.at({24, 0}).at(0).at(0), 18000);
}

TEST(Dsv41ComponentsTest, ValidateImportMappingAcceptsTfq6Container) {
  const auto dsv41 = import::ValidateImportMapping(spec::mappings::Dsv41Mapping(), "tfq6");
  ASSERT_TRUE(dsv41.has_value()) << dsv41.error().ToString();
  const auto dspark = import::ValidateImportMapping(spec::mappings::DsparkV41Mapping(), "tfq6");
  ASSERT_TRUE(dspark.has_value()) << dspark.error().ToString();
}

}  // namespace
}  // namespace llmp
