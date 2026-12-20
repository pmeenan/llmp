// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "components/component.h"
#include "import/parameter_folds.h"
#include "import/transforms.h"
#include "spec/spec.h"

namespace llmp::import {
namespace {

using format::Encoding;
using format::PartRole;

// Every derived role names a flag its component takes and a catalog fold.
TEST(ImportParameterFoldsTest, DerivedRolesNameTheirFlagAndACatalogFold) {
  std::size_t derived = 0;
  for (const components::ComponentDef* def : components::Catalog())
    for (const auto& role : def->roles) {
      if (role.derived.fold.empty() && role.derived.flag.empty()) continue;
      ++derived;
      SCOPED_TRACE(std::string(def->kind) + "." + std::string(role.name));
      EXPECT_NE(spec::FindFold(role.derived.fold), nullptr);
      EXPECT_TRUE(std::ranges::any_of(def->params, [&](const auto& p) {
        return p.name == role.derived.flag && p.type == components::ParamType::kBool;
      }));
    }
  EXPECT_GE(derived, 12U);
}

TensorAssembly Dense(std::string name, std::uint64_t n) {
  return {.name = std::move(name),
          .format = {.encoding = Encoding::kBF16,
                     .layout = format::Layout::kDense,
                     .shape = {.ne = {n, 1, 1, 1}, .rank = 1}},
          .parts = {{.part = PartRole::kData, .kind = PartAssemblyKind::kCopy, .sources = {0}}}};
}

spec::ComponentRef Ref(std::string kind, std::vector<spec::Param> params,
                       std::vector<std::pair<std::string, std::string>> weights) {
  spec::ComponentRef c{.kind = std::move(kind), .version = 1, .params = std::move(params)};
  for (auto& [role, tensor] : weights)
    c.weights.push_back({.role = std::move(role), .tensor = std::move(tensor)});
  return c;
}

// One layer: a gated delta rule (its A logarithmic) and a hyper-connection
// mix (its norm zero-centered).
struct Case {
  spec::Stage stage;
  std::vector<TensorAssembly> outputs;
};
Case Make(bool a_log, bool zero_centered) {
  Case c;
  c.stage.layers.push_back({.components = {
                                Ref("attention.gdn", {{"a_log", a_log}},
                                    {{"a", "blk.0.ssm_a"}, {"norm", "blk.0.ssm_norm.weight"}}),
                                Ref("hc.mix", {{"norm_zero_centered", zero_centered}},
                                    {{"norm", "blk.0.hc_attn_norm.weight"}}),
                            }});
  c.stage.heads.final_norm =
      Ref("hc.mix", {{"norm_zero_centered", zero_centered}}, {{"norm", "output_hc_norm.weight"}});
  c.outputs = {Dense("blk.0.ssm_a", 48), Dense("blk.0.ssm_norm.weight", 128),
               Dense("blk.0.hc_attn_norm.weight", 10240), Dense("output_hc_norm.weight", 10240)};
  return c;
}

TEST(ImportParameterFoldsTest, FoldsWhatTheFlagsDeriveByRole) {
  auto c = Make(true, true);
  auto applied = FoldDerivedParameters(c.stage, c.outputs);
  ASSERT_TRUE(applied) << applied.error().ToString();
  ASSERT_EQ(applied->size(), 2U);
  EXPECT_EQ((*applied)[0].fold, "norm.plus_one");
  EXPECT_EQ((*applied)[0].outputs, (std::vector<std::uint32_t>{2, 3}));
  EXPECT_EQ((*applied)[1].fold, "ssm.a_neg_exp");
  EXPECT_EQ((*applied)[1].outputs, (std::vector<std::uint32_t>{0}));
  EXPECT_EQ(c.outputs[0].fold, ScalarFold::kANegExp);
  EXPECT_EQ(c.outputs[0].format.encoding, Encoding::kF32);
  // The gated delta rule's own norm derives nothing: unchanged.
  EXPECT_FALSE(c.outputs[1].fold);
  EXPECT_EQ(c.outputs[1].format.encoding, Encoding::kBF16);
  for (const std::size_t o : {2U, 3U}) {
    EXPECT_EQ(c.outputs[o].fold, ScalarFold::kNormPlusOne);
    EXPECT_EQ(c.outputs[o].format.encoding, Encoding::kF32);
  }
}

TEST(ImportParameterFoldsTest, AFoldCoversAllItsTensorsOrNone) {
  {  // flags off: nothing derived, nothing folded
    auto c = Make(false, false);
    auto applied = FoldDerivedParameters(c.stage, c.outputs);
    ASSERT_TRUE(applied);
    EXPECT_TRUE(applied->empty());
  }
  {  // one governed norm not a foldable copy: no norm fold, A still
    auto c = Make(true, true);
    c.outputs[3].format.encoding = Encoding::kI32;
    auto applied = FoldDerivedParameters(c.stage, c.outputs);
    ASSERT_TRUE(applied);
    ASSERT_EQ(applied->size(), 1U);
    EXPECT_EQ(applied->front().fold, "ssm.a_neg_exp");
    EXPECT_FALSE(c.outputs[2].fold);
    EXPECT_EQ(c.outputs[2].format.encoding, Encoding::kBF16);
  }
  {  // a governed norm bound by another stage's artifact
    auto c = Make(false, true);
    c.stage.heads.final_norm->weights[0].stage = "target";
    auto applied = FoldDerivedParameters(c.stage, c.outputs);
    ASSERT_TRUE(applied);
    EXPECT_TRUE(applied->empty());
  }
  {  // a governed tensor also read by a role that does not derive it
    auto c = Make(true, false);
    c.stage.layers[0].components[1].weights[0].tensor = "blk.0.ssm_a";
    auto applied = FoldDerivedParameters(c.stage, c.outputs);
    ASSERT_TRUE(applied);
    EXPECT_TRUE(applied->empty());
    EXPECT_FALSE(c.outputs[0].fold);
  }
  {  // a role that could derive the fold and explicitly opts out with flag == false
     // (Muse Glimmer's final norm): only the flagged norm folds; the opted-out norm stays raw
    auto c = Make(false, true);
    for (auto& p : c.stage.heads.final_norm->params)
      if (p.name == "norm_zero_centered") p.value = false;
    auto applied = FoldDerivedParameters(c.stage, c.outputs);
    ASSERT_TRUE(applied) << applied.error().ToString();
    ASSERT_EQ(applied->size(), 1U);
    EXPECT_EQ(applied->front().fold, "norm.plus_one");
    EXPECT_EQ(applied->front().outputs, (std::vector<std::uint32_t>{2}));
    EXPECT_EQ(c.outputs[2].fold, ScalarFold::kNormPlusOne);
    EXPECT_EQ(c.outputs[2].format.encoding, Encoding::kF32);
    EXPECT_FALSE(c.outputs[3].fold);
    EXPECT_EQ(c.outputs[3].format.encoding, Encoding::kBF16);
  }
  {  // a role that could derive the fold but omits the flag (neither true nor false):
     // once the stage carries the fold, FoldTensors treats an absent flag as folded, so
     // an unflagged role must opt out explicitly; omitting it leaves the fold unapplied
    auto c = Make(false, true);
    c.stage.heads.final_norm->params.clear();
    auto applied = FoldDerivedParameters(c.stage, c.outputs);
    ASSERT_TRUE(applied);
    EXPECT_TRUE(applied->empty());
    EXPECT_FALSE(c.outputs[2].fold);
    EXPECT_EQ(c.outputs[2].format.encoding, Encoding::kBF16);
  }
  {  // a fold the stage already carries never applies twice
    auto c = Make(true, true);
    c.stage.folds = {"norm.plus_one"};
    auto applied = FoldDerivedParameters(c.stage, c.outputs);
    ASSERT_TRUE(applied);
    ASSERT_EQ(applied->size(), 1U);
    EXPECT_EQ(applied->front().fold, "ssm.a_neg_exp");
  }
  {  // a governed tensor wider than a per-channel vector: no norm fold
    auto c = Make(false, true);
    c.outputs[3].format.shape.ne[0] = (std::uint64_t{1} << 18U) + 1;  // over 1 MiB in F32
    auto applied = FoldDerivedParameters(c.stage, c.outputs);
    ASSERT_TRUE(applied);
    EXPECT_TRUE(applied->empty());
    EXPECT_EQ(c.outputs[2].format.encoding, Encoding::kBF16);
  }
  {  // a matrix, however small
    auto c = Make(false, true);
    c.outputs[2].format.shape = {.ne = {4, 4, 1, 1}, .rank = 2};
    auto applied = FoldDerivedParameters(c.stage, c.outputs);
    ASSERT_TRUE(applied);
    EXPECT_TRUE(applied->empty());
  }
  {  // a component the catalog lacks
    auto c = Make(true, true);
    c.stage.layers[0].components[0].kind = "attention.unknown";
    EXPECT_FALSE(FoldDerivedParameters(c.stage, c.outputs));
  }
}

// The attention's per-dimension scale (attn.softplus_scale, a derived role of
// attention.relative): folded when the flag is on and the mapping allows the
// fold, left to the graph otherwise; the receipt names every governed tensor.
TEST(ImportParameterFoldsTest, SoftplusScaleFoldHonorsTheMappingsAllowedFolds) {
  const auto make = [](bool flag) {
    Case c;
    c.stage.layers.push_back({.components = {Ref("attention.relative", {{"softplus_scale", flag}},
                                                 {{"query_scale", "a.0.per_dim_scale"}})}});
    c.stage.layers.push_back({.components = {Ref("attention.relative", {{"softplus_scale", flag}},
                                                 {{"query_scale", "a.1.per_dim_scale"}})}});
    c.outputs = {Dense("a.0.per_dim_scale", 128), Dense("a.1.per_dim_scale", 128)};
    return c;
  };
  const std::array<std::string_view, 1> allowed{"attn.softplus_scale"};
  const std::array<std::string_view, 1> other{"norm.plus_one"};
  {
    auto c = make(true);
    auto applied = FoldDerivedParameters(c.stage, c.outputs, allowed);
    ASSERT_TRUE(applied) << applied.error().ToString();
    ASSERT_EQ(applied->size(), 1U);
    EXPECT_EQ(applied->front().fold, "attn.softplus_scale");
    EXPECT_EQ(applied->front().outputs, (std::vector<std::uint32_t>{0, 1}));
    for (const auto& o : c.outputs) {
      EXPECT_EQ(o.fold, ScalarFold::kSoftplus);
      EXPECT_EQ(o.format.encoding, Encoding::kF32);
    }
  }
  {  // a mapping that does not list the fold keeps the scale raw, run-time
    auto c = make(true);
    auto applied = FoldDerivedParameters(c.stage, c.outputs, other);
    ASSERT_TRUE(applied);
    EXPECT_TRUE(applied->empty());
    EXPECT_FALSE(c.outputs[0].fold);
  }
  {  // the flag off: the role holds softplus already
    auto c = make(false);
    auto applied = FoldDerivedParameters(c.stage, c.outputs, allowed);
    ASSERT_TRUE(applied);
    EXPECT_TRUE(applied->empty());
  }
}

// The safetensors depthwise kernel [channels, 1, taps] is the role's
// [taps, channels] taps without its unit axis, and its BF16 widens exactly.
TEST(ImportParameterFoldsTest, DepthwiseKernelRoleSqueezesTheUnitAxisAndWidens) {
  const components::ComponentDef* def = nullptr;
  for (const components::ComponentDef* d : components::Catalog())
    if (d->kind == "conv.depthwise") def = d;
  ASSERT_NE(def, nullptr);
  const auto role = components::RoleIndex(*def, "kernel");
  ASSERT_TRUE(role.has_value());
  EXPECT_EQ(def->roles[*role].import_transform.squeeze_rank, 3);
  EXPECT_EQ(def->roles[*role].import_transform.squeeze_axes, 0b010U);
  EXPECT_TRUE(def->roles[*role].small_parameter);
}

// attention.dense's convolution taps (k_conv, v_conv: F32-only small
// parameters) squeeze a converter's [channels, 1, kernel] as conv.short's
// weight does, and a squeezed BF16 copy widens once at import (the same
// elements, in order); an f32_read role's squeezed copy (mamba2's conv)
// keeps its encoding and its per-step convert.
TEST(ImportParameterFoldsTest, SqueezedConvTapsAnF32OnlyRoleRefusesWidenAtImport) {
  const components::ComponentDef* attention = components::Find("attention.dense", 1);
  ASSERT_NE(attention, nullptr);
  for (const auto name : {"k_conv", "v_conv"}) {
    const auto role = components::RoleIndex(*attention, name);
    ASSERT_TRUE(role);
    EXPECT_EQ(attention->roles[*role].import_transform.squeeze_rank, 3);
    EXPECT_EQ(attention->roles[*role].import_transform.squeeze_axes, 0b011U);
  }
  spec::Stage stage;
  stage.layers.push_back(
      {.components = {
           Ref("attention.dense", {},
               {{"k_conv", "blk.0.attn_k_conv.weight"}, {"v_conv", "blk.0.attn_v_conv.weight"}}),
           Ref("attention.mamba2", {}, {{"conv", "blk.0.ssm_conv1d.weight"}})}});
  const auto squeezed = [](std::string name, std::uint64_t kernel, std::uint64_t channels) {
    return TensorAssembly{
        .name = std::move(name),
        .format = {.encoding = Encoding::kBF16,
                   .layout = format::Layout::kDense,
                   .shape = {.ne = {kernel, channels, 1, 1}, .rank = 2}},
        .parts = {{.part = PartRole::kData, .kind = PartAssemblyKind::kDenseReshape}}};
  };
  std::vector<TensorAssembly> outputs{squeezed("blk.0.attn_k_conv.weight", 4, 1024),
                                      squeezed("blk.0.attn_v_conv.weight", 4, 1024),
                                      squeezed("blk.0.ssm_conv1d.weight", 4, 256)};
  std::vector<Tensor> sources;
  for (std::uint32_t i = 0; i < outputs.size(); ++i) {
    outputs[i].parts[0].sources = {i};
    auto f = outputs[i].format;
    f.shape = {.ne = {f.shape.ne[0], 1, f.shape.ne[1], 1}, .rank = 3};  // [C, 1, K]
    sources.push_back({.name = outputs[i].name, .format = f});
  }
  auto widened = WidenUndeclaredParameters(stage, sources, outputs);
  ASSERT_TRUE(widened) << widened.error().ToString();
  EXPECT_EQ(*widened, (std::vector<std::uint32_t>{0, 1}));
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_EQ(outputs[i].format.encoding, Encoding::kF32);
    EXPECT_EQ(outputs[i].fold, ScalarFold::kIdentity);
    EXPECT_EQ(outputs[i].parts[0].kind, PartAssemblyKind::kDenseReshape);
  }
  EXPECT_EQ(outputs[2].format.encoding, Encoding::kBF16);
  EXPECT_FALSE(outputs[2].fold);
  // A transposed table (already F32, TensorAssembly::transpose) never widens again.
  std::vector<TensorAssembly> table{squeezed("blk.0.attn_k_conv.weight", 4, 1024)};
  table[0].parts[0] = {.part = PartRole::kData, .kind = PartAssemblyKind::kCopy, .sources = {0}};
  table[0].transpose = DenseTranspose{.rows = 4, .cols = 1024, .reversed = true};
  std::vector<Tensor> table_source{{.name = table[0].name, .format = table[0].format}};
  widened = WidenUndeclaredParameters(stage, table_source, table);
  ASSERT_TRUE(widened);
  EXPECT_TRUE(widened->empty());
}

// The importer widens to F32 only what a role marks as a small parameter
// (WeightRole::small_parameter) stored in an encoding the role does not
// declare: BF16 attention biases and sinks do; a conv.spatial kernel (F16,
// which its role does not declare) and its bias carry no marker and never
// widen. A BF16 norm its role declares widens too (NV4P-GLIM): the role
// reads it as F32 only (WeightRole::f32_read), so the importer converts it
// once instead of every step, up to 1 MiB as F32.
TEST(ImportParameterFoldsTest, WidensOnlyMarkedSmallParameters) {
  const auto tensor = [](std::string name, Encoding e, std::vector<std::uint64_t> ne) {
    TensorAssembly t{
        .name = std::move(name),
        .format = {.encoding = e, .layout = format::Layout::kDense},
        .parts = {{.part = PartRole::kData, .kind = PartAssemblyKind::kCopy, .sources = {0}}}};
    t.format.shape.rank = static_cast<std::uint8_t>(ne.size());
    for (std::size_t d = 0; d < ne.size(); ++d) t.format.shape.ne[d] = ne[d];
    return t;
  };
  spec::Stage stage;
  stage.layers.push_back({.components = {Ref("attention.dense", {},
                                             {{"q_bias", "blk.0.attn_q.bias"},
                                              {"sinks", "blk.0.attn_sinks.weight"},
                                              {"norm", "blk.0.attn_norm.weight"},
                                              {"post_norm", "blk.0.post_attention_norm.weight"}}),
                                         Ref("conv.spatial", {},
                                             {{"kernel", "conv.weight"}, {"bias", "conv.bias"}})}});
  std::vector<TensorAssembly> outputs{
      tensor("blk.0.attn_q.bias", Encoding::kBF16, {64}),
      tensor("blk.0.attn_sinks.weight", Encoding::kBF16, {8}),
      tensor("blk.0.attn_norm.weight", Encoding::kBF16, {64}),
      tensor("conv.weight", Encoding::kF16, {3, 3, 4, 4}),
      tensor("conv.bias", Encoding::kF16, {4}),
      tensor("blk.0.post_attention_norm.weight", Encoding::kBF16, {(std::uint64_t{1} << 18U) + 1})};
  std::vector<Tensor> sources;
  for (std::uint32_t i = 0; i < outputs.size(); ++i) {
    outputs[i].parts[0].sources = {i};
    sources.push_back({.name = outputs[i].name, .format = outputs[i].format});
  }
  auto widened = WidenUndeclaredParameters(stage, sources, outputs);
  ASSERT_TRUE(widened) << widened.error().ToString();
  EXPECT_EQ(*widened, (std::vector<std::uint32_t>{0, 1, 2}));
  EXPECT_EQ(outputs[0].format.encoding, Encoding::kF32);
  EXPECT_EQ(outputs[1].format.encoding, Encoding::kF32);
  EXPECT_EQ(outputs[2].format.encoding, Encoding::kF32);
  EXPECT_EQ(outputs[2].fold, ScalarFold::kIdentity);
  EXPECT_EQ(outputs[5].format.encoding, Encoding::kBF16);  // over 1 MiB as F32
  EXPECT_EQ(outputs[3].format.encoding, Encoding::kF16);
  EXPECT_EQ(outputs[4].format.encoding, Encoding::kF16);
  EXPECT_FALSE(outputs[3].fold);
  // The marker sits on small parameters only: never on a role without a
  // declared encoding (a bulk weight) or on a spatial kernel (conv.depthwise's
  // [taps, channels] kernel is a per-channel tap vector, as conv.short's weight).
  for (const components::ComponentDef* def : components::Catalog())
    for (const auto& role : def->roles) {
      if (!role.small_parameter && !role.f32_read) continue;
      SCOPED_TRACE(std::string(def->kind) + "." + std::string(role.name));
      EXPECT_FALSE(role.encodings.empty());
      if (def->kind != "conv.depthwise") EXPECT_NE(role.name, "kernel");
      // A role read as F32 only takes F32 (the widened copy).
      if (role.f32_read) EXPECT_TRUE(std::ranges::contains(role.encodings, Encoding::kF32));
    }
}

// RE-088: a head-permuted vector widens with its permutation kept (the route
// reorders the BF16 source and widens it in one step), a permuted one past the
// buffered bound or a permuted matrix does not.
TEST(ImportParameterFoldsTest, WidensAPermutedVectorUpToTheRouteBound) {
  spec::Stage stage;
  stage.layers.push_back({.components = {Ref("attention.gdn", {{"a_log", false}},
                                             {{"dt_bias", "blk.0.ssm_dt.bias"}})}});

  const auto run = [&](std::uint64_t heads, std::uint64_t keys, bool permute) {
    auto o = Dense("blk.0.ssm_dt.bias", heads);
    if (permute) {
      auto plan = HeadPermutationPlan::Make(o.format, HeadAxis::kColumns, keys, heads, 1);
      EXPECT_TRUE(plan) << plan.error().ToString();
      o.permutation = std::move(*plan);
    }
    std::vector<TensorAssembly> outputs{std::move(o)};
    std::vector<Tensor> sources{{.name = "blk.0.ssm_dt.bias", .format = outputs[0].format}};
    auto widened = WidenUndeclaredParameters(stage, sources, outputs);
    EXPECT_TRUE(widened);
    return std::pair{widened ? widened->size() : 0U, std::move(outputs[0])};
  };
  auto [n, out] = run(48, 16, true);
  EXPECT_EQ(n, 1U);
  EXPECT_EQ(out.format.encoding, Encoding::kF32);
  EXPECT_EQ(out.fold, ScalarFold::kIdentity);
  ASSERT_TRUE(out.permutation);
  EXPECT_EQ(out.permutation->format().encoding, Encoding::kBF16);  // the source it reorders
  auto [big, kept] = run(16384, 16, true);
  EXPECT_EQ(big, 0U);
  EXPECT_EQ(kept.format.encoding, Encoding::kBF16);
  EXPECT_EQ(run(48, 16, false).first, 1U);
}

TEST(ImportParameterFoldsTest, TranscodeLinearWeightsSelectsEligibleLinearsAndRefusesQuantized) {
  auto matrix = [](std::string name, std::uint64_t cols, std::uint64_t rows,
                   Encoding enc = Encoding::kBF16, std::uint32_t src_idx = 0) {
    return TensorAssembly{
        .name = std::move(name),
        .format = {.encoding = enc,
                   .layout = format::Layout::kDense,
                   .shape = {.ne = {cols, rows, 1, 1}, .rank = 2}},
        .parts = {{.part = format::PartRole::kData,
                   .kind = PartAssemblyKind::kCopy,
                   .sources = {src_idx}}},
    };
  };
  spec::Stage stage;
  stage.embedding = Ref("embedding.token", {}, {{"table", "token_embd.weight"}});
  stage.layers.push_back(
      {.components = {Ref("norm.rms", {}, {{"weight", "blk.0.attn_norm.weight"}}),
                      Ref("ffn.glu", {},
                          {{"gate", "blk.0.ffn_gate.weight"},
                           {"up", "blk.0.ffn_up.weight"},
                           {"down", "blk.0.ffn_down.weight"}})}});
  stage.heads.output = Ref("head.linear", {}, {{"weight", "output.weight"}});

  std::vector<TensorAssembly> outputs{
      matrix("token_embd.weight", 256, 64, Encoding::kBF16, 0),
      Dense("blk.0.attn_norm.weight", 256),
      matrix("blk.0.ffn_gate.weight", 256, 512, Encoding::kBF16, 2),
      matrix("blk.0.ffn_up.weight", 128, 512, Encoding::kBF16, 3),  // ne[0]=128: !%256, %32
      matrix("blk.0.ffn_down.weight", 512, 256, Encoding::kF16, 4),
      matrix("output.weight", 256, 64, Encoding::kBF16, 5),
  };
  outputs[1].parts[0].sources = {1};
  std::vector<Tensor> sources;
  for (const auto& o : outputs) sources.push_back({.name = o.name, .format = o.format});

  // Q4_K: transcodes ffn_gate (ne[0]=256) and ffn_down (ne[0]=512, F16); preserves
  // token_embd (row_table), attn_norm (1D), ffn_up (ne[0]=128 not multiple of 256),
  // and output.weight (lm_head).
  auto q4k_out = outputs;
  auto res_q4k = TranscodeLinearWeights(stage, sources, Encoding::kQ4_K, q4k_out);
  ASSERT_TRUE(res_q4k) << res_q4k.error().ToString();
  EXPECT_EQ(*res_q4k, (std::vector<std::uint32_t>{2, 4}));
  EXPECT_EQ(q4k_out[0].format.encoding, Encoding::kBF16);
  EXPECT_EQ(q4k_out[1].format.encoding, Encoding::kBF16);
  EXPECT_EQ(q4k_out[2].format.encoding, Encoding::kQ4_K);
  EXPECT_EQ(q4k_out[2].format.layout, format::Layout::kGgmlBlocks);
  EXPECT_EQ(q4k_out[2].transcode_from, Encoding::kBF16);
  EXPECT_EQ(q4k_out[3].format.encoding, Encoding::kBF16);
  EXPECT_EQ(q4k_out[4].format.encoding, Encoding::kQ4_K);
  EXPECT_EQ(q4k_out[4].transcode_from, Encoding::kF16);
  EXPECT_EQ(q4k_out[5].format.encoding, Encoding::kBF16);

  // Q4_0 and Q4_1: also transcode ffn_up (ne[0]=128 is a multiple of 32).
  for (const Encoding target : {Encoding::kQ4_0, Encoding::kQ4_1}) {
    auto q4_out = outputs;
    auto res_q4 = TranscodeLinearWeights(stage, sources, target, q4_out);
    ASSERT_TRUE(res_q4) << res_q4.error().ToString();
    EXPECT_EQ(*res_q4, (std::vector<std::uint32_t>{2, 3, 4}));
    EXPECT_EQ(q4_out[3].format.encoding, target);
    EXPECT_EQ(q4_out[3].format.layout, format::Layout::kGgmlBlocks);
  }

  // Already-quantized checkpoint is refused with Rule::kQuantization.
  auto quant_out = outputs;
  quant_out[2].format.encoding = Encoding::kQ8_0;
  quant_out[2].format.layout = format::Layout::kGgmlBlocks;
  auto refused = TranscodeLinearWeights(stage, sources, Encoding::kQ4_K, quant_out);
  ASSERT_FALSE(refused);
  EXPECT_EQ(refused.error().rule, Rule::kQuantization);
}

TEST(ImportParameterFoldsTest, TranscodeLinearWeightsExcludesSensitiveNonBackboneRoles) {
  auto matrix = [](std::string name, std::uint64_t cols, std::uint64_t rows,
                   std::uint32_t src_idx) {
    return TensorAssembly{
        .name = std::move(name),
        .format = {.encoding = Encoding::kBF16,
                   .layout = format::Layout::kDense,
                   .shape = {.ne = {cols, rows, 1, 1}, .rank = 2}},
        .parts = {{.part = format::PartRole::kData,
                   .kind = PartAssemblyKind::kCopy,
                   .sources = {src_idx}}},
    };
  };
  spec::Stage stage;
  stage.embedding = Ref("embedding.inject", {}, {{"fc", "fc.weight"}});
  stage.layers.push_back({.components = {Ref("attention.dense", {},
                                             {{"q", "blk.0.attn_q.weight"},
                                              {"k", "blk.0.attn_k.weight"},
                                              {"v", "blk.0.attn_v.weight"},
                                              {"output", "blk.0.attn_output.weight"},
                                              {"conv_proj", "blk.0.attn_conv_proj.weight"}}),
                                         Ref("ffn.glu", {},
                                             {{"gate", "blk.0.ffn_gate.weight"},
                                              {"up", "blk.0.ffn_up.weight"},
                                              {"down", "blk.0.ffn_down.weight"},
                                              {"conv_proj", "blk.0.ffn_conv_proj.weight"}})}});
  stage.heads.output = Ref("head.linear", {}, {{"selector_hidden", "selector_hidden.weight"}});

  std::vector<TensorAssembly> outputs{
      matrix("fc.weight", 512, 256, 0),
      matrix("blk.0.attn_q.weight", 256, 256, 1),
      matrix("blk.0.attn_k.weight", 256, 256, 2),
      matrix("blk.0.attn_v.weight", 256, 256, 3),
      matrix("blk.0.attn_output.weight", 256, 256, 4),
      matrix("blk.0.attn_conv_proj.weight", 256, 256, 5),
      matrix("blk.0.ffn_gate.weight", 256, 512, 6),
      matrix("blk.0.ffn_up.weight", 256, 512, 7),
      matrix("blk.0.ffn_down.weight", 512, 256, 8),
      matrix("blk.0.ffn_conv_proj.weight", 256, 256, 9),
      matrix("selector_hidden.weight", 256, 256, 10),
  };
  std::vector<Tensor> sources;
  for (const auto& o : outputs) sources.push_back({.name = o.name, .format = o.format});

  for (const Encoding target : {Encoding::kQ4_K, Encoding::kQ4_0, Encoding::kQ4_1}) {
    auto out = outputs;
    auto res = TranscodeLinearWeights(stage, sources, target, out);
    ASSERT_TRUE(res) << res.error().ToString();
    // Standard attn/ffn backbone linears are transcoded; fc, conv_proj, and
    // selector_hidden remain in source BF16.
    EXPECT_EQ(*res, (std::vector<std::uint32_t>{1, 2, 3, 4, 6, 7, 8}));
    for (const std::size_t kept : {0U, 5U, 9U, 10U}) {
      EXPECT_EQ(out[kept].format.encoding, Encoding::kBF16);
      EXPECT_EQ(out[kept].format.layout, format::Layout::kDense);
      EXPECT_FALSE(out[kept].transcode_from.has_value());
    }
    for (const std::size_t q : {1U, 2U, 3U, 4U, 6U, 7U, 8U}) {
      EXPECT_EQ(out[q].format.encoding, target);
      EXPECT_EQ(out[q].format.layout, format::Layout::kGgmlBlocks);
      EXPECT_EQ(out[q].transcode_from, Encoding::kBF16);
    }
  }
}

}  // namespace
}  // namespace llmp::import
