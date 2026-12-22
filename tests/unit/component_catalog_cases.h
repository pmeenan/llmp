// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_TESTS_UNIT_COMPONENT_CATALOG_CASES_H_
#define LLMP_TESTS_UNIT_COMPONENT_CATALOG_CASES_H_

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <map>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "components/component.h"
#include "components/spatial.h"
#include "components/step.h"
#include "format/encoding.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/signal.h"
#include "kernels/reference/exec.h"
#include "model/state_contract.h"
#include "planner/step_shape.h"
#include "spec/spec.h"

namespace llmp::components::test_catalog {

namespace ref = llmp::kernels::reference;
using format::Encoding;
using spec::ComponentRef;
using spec::Param;
using spec::ParamValue;

inline constexpr std::array<Encoding, 5> kProductEncodings{
    Encoding::kF32, Encoding::kF16, Encoding::kBF16, Encoding::kQ8_0, Encoding::kQ4_0,
};

inline ComponentRef MakeRef(std::string kind, std::uint16_t version, std::vector<Param> params,
                            std::vector<spec::WeightBinding> weights = {}) {
  std::ranges::sort(params, {}, &Param::name);
  std::ranges::sort(weights, {}, &spec::WeightBinding::role);
  return {
      .kind = std::move(kind),
      .version = version,
      .params = std::move(params),
      .weights = std::move(weights),
  };
}

inline Param P(std::string name, ParamValue v) {
  return {.name = std::move(name), .value = std::move(v)};
}
inline ParamValue I(std::int64_t v) { return ParamValue(v); }
inline ParamValue R(double v) { return ParamValue(v); }
inline ParamValue N(std::string v) { return ParamValue(std::move(v)); }
inline ParamValue B(bool v) { return ParamValue(v); }
inline ParamValue L(std::vector<std::int64_t> v) { return ParamValue(std::move(v)); }

inline planner::Segment Seg(std::uint8_t slot, std::uint32_t rows, std::uint32_t past,
                            std::uint32_t read, std::uint32_t outputs, bool greedy = false) {
  return {
      .slot = slot,
      .rows = rows,
      .past = past,
      .read_cells = read,
      .outputs = outputs,
      .greedy = greedy,
  };
}

inline const std::vector<std::string>& GdnFolds() {
  static const std::vector<std::string> folds{"gdn.value_heads_tiled", "norm.plus_one",
                                              "ssm.a_neg_exp"};
  return folds;
}

inline const std::vector<std::string>& KdaFolds() {
  static const std::vector<std::string> folds{"ssm.a_neg_exp"};
  return folds;
}

inline double Gap(std::span<const float> got, std::span<const double> want) {
  EXPECT_EQ(got.size(), want.size());
  double worst = 0.0;
  double scale = 1.0;
  for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(want[i])) {
      if (static_cast<double>(got[i]) == want[i]) continue;
      return std::numeric_limits<double>::infinity();
    }
    worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
    scale = std::max(scale, std::fabs(want[i]));
  }
  return worst / scale;
}

struct CatalogTokenCase {
  std::string label{};
  ComponentRef ref{};
  StageFacts stage{};
  Site site = Site::kLayer;
  ComponentInputs inputs{};
  std::uint64_t table_rows = 40;
  std::vector<std::uint64_t> cells{};
  planner::StepShape shape{};
  std::vector<std::int32_t> tokens{};
  std::vector<format::TensorFormat> formats{};
  std::map<std::uint16_t, std::pair<float, float>> ranges{};
  bool random_state = false;
  double tolerance = 2e-2;
  double state_tolerance = 2e-2;
};

// Whether a case's greedy tokens are compared with its reference's: a
// candidate selector's walk (head.linear's selector_top_k) at F32 weights,
// whose near exact arithmetic leaves no argmax near ties.
inline bool SelectorWalkChecked(const CatalogTokenCase& tc) {
  const auto* k = tc.ref.Find("selector_top_k");
  return k != nullptr && std::holds_alternative<std::int64_t>(k->value) &&
         std::get<std::int64_t>(k->value) != 0 && tc.label == "f32";
}

struct CatalogTokenRecipe {
  std::string_view kind{};
  std::uint16_t version = 1;
  std::vector<CatalogTokenCase> cases{};
};

struct CatalogSpatialCase {
  std::string label{};
  ComponentRef ref{};
  SpatialOwner owner{0, {2, 2, 2, 1}};
  std::vector<SpatialInput> inputs{};
  std::vector<SpatialLink> links{};
  std::vector<BoundTensor> tensors{};
  double tolerance = 2e-2;
  // A component of several ports (a decision head's, decision_head.cc):
  // each port bound from `port_values` when given (indices, masks), else
  // random; the reference takes its weights by binding and its input,
  // auxiliary and carry from the link's ports (GeneralSpatialOracle).
  bool general = false;
  std::vector<std::vector<double>> port_values{};
};

// F32 tensors named by role for every role `ref`'s instance uses (free
// extents `free_extent`), for a general case.
inline std::vector<BoundTensor> RoleTensors(const ComponentRef& ref, std::uint64_t width,
                                            std::uint64_t free_extent) {
  spec::Stage stage{.name = "vae", .role = spec::StageRole::kVae, .artifact = 0};
  stage.stream.width = width;
  stage.layers.push_back({.components = {ref}});
  spec::ModelSpec model{.pipeline = spec::PipelineKind::kImage, .stages = {std::move(stage)}};
  spec::Canonicalize(model);
  std::vector<BoundTensor> out;
  auto instances = InstancesOf(model, 0);
  if (!instances) return out;
  const Instance& in = instances->layers[0][0];
  auto shapes = in.def->shapes(in);
  if (!shapes) return out;
  for (const auto& r : *shapes) {
    format::Shape sh;
    sh.rank = r.rank;
    for (std::uint8_t d = 0; d < 4; ++d) sh.ne[d] = r.ne[d] == 0 ? free_extent : r.ne[d];
    format::TensorFormat f{
        .encoding = Encoding::kF32, .layout = format::Layout::kDense, .shape = sh};
    out.push_back({.name = std::string(in.def->roles[r.role].name), .format = f});
  }
  return out;
}
// The role bindings of a general case: each role bound to its own tensor.
inline std::vector<spec::WeightBinding> RoleBindings(
    std::initializer_list<std::string_view> roles) {
  std::vector<spec::WeightBinding> out;
  for (const auto role : roles)
    out.push_back({.role = std::string(role), .tensor = std::string(role)});
  return out;
}

struct CatalogSpatialRecipe {
  std::string_view kind{};
  std::uint16_t version = 1;
  std::vector<CatalogSpatialCase> cases{};
};

inline format::TensorFormat MakeRoleFormat(const RoleShape& r, Encoding enc,
                                           std::uint64_t free_extent) {
  format::Shape sh;
  sh.rank = r.rank;
  for (std::uint8_t d = 0; d < r.rank; ++d) {
    sh.ne[d] = r.ne[d] == 0 ? free_extent : r.ne[d];
  }
  format::TensorFormat f = ir::Dense(enc, sh);
  f.shape.rank = r.rank;
  if (format::Info(enc).quantized) {
    f.layout = format::Layout::kGgmlBlocks;
  }
  return f;
}

inline bool RoleAcceptsEncoding(const ComponentDef& def, const RoleShape& r, Encoding enc,
                                std::uint64_t free_extent) {
  const auto& role = def.roles[r.role];
  const std::uint64_t ne0 = r.ne[0] == 0 ? free_extent : r.ne[0];
  if (format::Info(enc).quantized && (r.rank < 2 || ne0 % 32 != 0)) {
    return false;
  }
  if (r.rank == 3 && role.encodings.empty() && !format::Info(enc).quantized) {
    return false;
  }
  if (role.encodings.empty()) {
    return std::ranges::contains(kProductEncodings, enc);
  }
  return std::ranges::contains(role.encodings, enc);
}

inline void AppendFormatCases(CatalogTokenCase proto, std::vector<CatalogTokenCase>* out) {
  auto in = MakeInstance(proto.ref, proto.stage, proto.site, 0, 1);
  ASSERT_TRUE(in.has_value()) << proto.ref.kind << ": " << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value()) << proto.ref.kind << ": " << shapes.error();

  const format::TensorFormat dummy = ir::Dense(Encoding::kF32, ir::ShapeOf({1}));
  proto.formats.assign(in->def->roles.size(), dummy);
  for (const RoleShape& r : *shapes) {
    const auto& role = in->def->roles[r.role];
    const Encoding base_enc = !role.encodings.empty() ? role.encodings.front()
                              : r.rank == 3           ? Encoding::kQ8_0
                                                      : Encoding::kF32;
    proto.formats[r.role] = MakeRoleFormat(r, base_enc, proto.table_rows);
  }
  if (shapes->empty()) {
    proto.label = "f32";
    out->push_back(std::move(proto));
    return;
  }

  constexpr std::array<Encoding, 6> kAllEncodings{
      Encoding::kF32,  Encoding::kF16,  Encoding::kBF16,
      Encoding::kQ8_0, Encoding::kQ4_0, Encoding::kI32,
  };
  for (Encoding enc : kAllEncodings) {
    CatalogTokenCase c = proto;
    bool any = false;
    for (const RoleShape& r : *shapes) {
      if (RoleAcceptsEncoding(*in->def, r, enc, c.table_rows)) {
        c.formats[r.role] = MakeRoleFormat(r, enc, c.table_rows);
        any = true;
      }
    }
    if (!any) continue;
    const bool any_quant = std::ranges::any_of(c.formats, [](const format::TensorFormat& f) {
      return f.encoding == Encoding::kQ8_0 || f.encoding == Encoding::kQ4_0;
    });
    if (any_quant) {
      c.tolerance = std::max(c.tolerance, 0.25);
      c.state_tolerance = std::max(c.state_tolerance, 0.25);
    } else if (enc == Encoding::kF16 || enc == Encoding::kBF16) {
      c.tolerance = std::max(c.tolerance, 5e-2);
      c.state_tolerance = std::max(c.state_tolerance, 5e-2);
    }
    c.label = std::string(format::Info(enc).name);
    out->push_back(std::move(c));
  }
}

inline std::vector<CatalogTokenRecipe> CatalogTokenRecipes() {
  std::vector<CatalogTokenRecipe> recipes;

  // A case over joined segments (several owners' rows in one step).
  auto add_joined =
      [&](std::string_view kind, std::uint16_t version, Site site, StageFacts stage,
          std::vector<Param> params, ComponentInputs inputs, std::vector<std::uint64_t> cells,
          std::vector<planner::Segment> segments, std::vector<std::int32_t> tokens = {},
          std::map<std::uint16_t, std::pair<float, float>> ranges = {}, bool random_state = false,
          planner::Phase phase = planner::Phase::kPrefill, std::uint64_t table_rows = 40) {
        CatalogTokenCase proto{
            .label = {},
            .ref = MakeRef(std::string(kind), version, std::move(params)),
            .stage = stage,
            .site = site,
            .inputs = inputs,
            .table_rows = table_rows,
            .cells = std::move(cells),
            .shape = {.phase = phase, .segments = std::move(segments)},
            .tokens = std::move(tokens),
            .formats = {},
            .ranges = std::move(ranges),
            .random_state = random_state,
        };
        CatalogTokenRecipe recipe{.kind = kind, .version = version, .cases = {}};
        AppendFormatCases(std::move(proto), &recipe.cases);
        recipes.push_back(std::move(recipe));
      };
  auto add =
      [&](std::string_view kind, std::uint16_t version, Site site, StageFacts stage,
          std::vector<Param> params, ComponentInputs inputs, std::vector<std::uint64_t> cells,
          planner::Segment seg, std::vector<std::int32_t> tokens = {},
          std::map<std::uint16_t, std::pair<float, float>> ranges = {}, bool random_state = false,
          planner::Phase phase = planner::Phase::kPrefill, std::uint64_t table_rows = 40) {
        add_joined(kind, version, site, stage, std::move(params), inputs, std::move(cells), {seg},
                   std::move(tokens), std::move(ranges), random_state, phase, table_rows);
      };

  // 1. attention.borrowed v1
  add("attention.borrowed", 1, Site::kLayer, {.width = 64, .context = 4096},
      {P("eps", R(1e-6)), P("heads", I(4)), P("key_dim", I(64)), P("kv_heads", I(2)),
       P("placement", N("sandwich")), P("qk_norm", B(true)), P("rope_base", R(10000.0)),
       P("rope_dims", I(64)), P("rope_freqs", B(false)), P("rope_scale", R(1.0)),
       P("rotation", N("neox")), P("scale", R(1.0 / std::sqrt(64.0))), P("target_layer", I(3)),
       P("value_dim", I(64)), P("window", I(8))},
      {}, {256, 256}, Seg(0, 1, 5, 256, 1), {}, {}, true, planner::Phase::kDecode);

  // 2. attention.dense v1
  add("attention.dense", 1, Site::kLayer, {.width = 64, .context = 4096},
      {P("eps", R(1e-6)), P("heads", I(4)), P("key_dim", I(64)), P("kv_heads", I(2)),
       P("placement", N("sandwich")), P("qk_norm", B(true)), P("rope_base", R(10000.0)),
       P("rope_dims", I(64)), P("rope_scale", R(1.0)), P("rotation", N("neox")),
       P("scale", R(1.0 / std::sqrt(64.0))), P("softcap", R(0.0)), P("value_dim", I(64)),
       P("window", I(8))},
      {}, {256, 256}, Seg(0, 3, 0, 256, 3));

  // 2b. attention.dense v1: a block drafter's injected cache (a ring of 256
  // cells, the device block mask's step, past which the rows sit, every row
  // of the block seen) wrapped in conv.dynamic (DFlash2's).
  add("attention.dense", 1, Site::kLayer, {.width = 64, .context = 4096},
      {P("cache", N("injected")), P("cells", I(256)), P("conv_group", I(16)), P("conv_taps", I(2)),
       P("eps", R(1e-6)), P("heads", I(4)), P("key_dim", I(64)), P("kv_heads", I(2)),
       P("placement", N("pre")), P("qk_norm", B(true)), P("rope_base", R(10000.0)),
       P("rope_dims", I(64)), P("rope_scale", R(1.0)), P("rotation", N("neox")),
       P("scale", R(1.0 / std::sqrt(64.0))), P("softcap", R(0.0)), P("value_dim", I(64)),
       P("window", I(8))},
      {}, {256, 256}, Seg(0, 4, 300, 512, 4), {}, {}, true, planner::Phase::kDraft);
  // 2c. The same over two joined blocks (two owners' rings, at other
  // positions): each block's conv taps start at its own first row (none
  // reads the other block's rows), and each block's mask is its own ring's.
  add_joined("attention.dense", 1, Site::kLayer, {.width = 64, .context = 4096},
             {P("cache", N("injected")), P("cells", I(256)), P("conv_group", I(16)),
              P("conv_taps", I(2)), P("eps", R(1e-6)), P("heads", I(4)), P("key_dim", I(64)),
              P("kv_heads", I(2)), P("placement", N("pre")), P("qk_norm", B(true)),
              P("rope_base", R(10000.0)), P("rope_dims", I(64)), P("rope_scale", R(1.0)),
              P("rotation", N("neox")), P("scale", R(1.0 / std::sqrt(64.0))), P("softcap", R(0.0)),
              P("value_dim", I(64)), P("window", I(8))},
             {}, {256, 256}, {Seg(0, 4, 300, 512, 4), Seg(1, 4, 37, 512, 4)}, {}, {}, true,
             planner::Phase::kDraft);

  // 2d. attention.dense v1, Gemma 4's global layers from a transformers
  // config: proportional rotation of a quarter of the pairs (rope_partial_factor,
  // RopeParams::rotated_dims) at positions past 40, V normed.
  add("attention.dense", 1, Site::kLayer, {.width = 64, .context = 4096},
      {P("eps", R(1e-6)), P("heads", I(4)), P("key_dim", I(64)), P("kv_heads", I(2)),
       P("placement", N("sandwich")), P("qk_norm", B(true)), P("rope_base", R(1000000.0)),
       P("rope_dims", I(64)), P("rope_partial_factor", R(0.25)), P("rope_scale", R(1.0)),
       P("rotation", N("neox")), P("scale", R(1.0)), P("softcap", R(0.0)), P("v_norm", B(true)),
       P("value_dim", I(64)), P("window", I(0))},
      {}, {256, 256}, Seg(0, 3, 40, 256, 3), {}, {}, true);
  // 2e. The same with every pair rotated (2d failed on the GPU alone: the
  // norm-rope-sections fusion took the proportional rotation for a whole one).
  add("attention.dense", 1, Site::kLayer, {.width = 64, .context = 4096},
      {P("eps", R(1e-6)), P("heads", I(4)), P("key_dim", I(64)), P("kv_heads", I(2)),
       P("placement", N("sandwich")), P("qk_norm", B(true)), P("rope_base", R(1000000.0)),
       P("rope_dims", I(64)), P("rope_scale", R(1.0)), P("rotation", N("neox")), P("scale", R(1.0)),
       P("softcap", R(0.0)), P("v_norm", B(true)), P("value_dim", I(64)), P("window", I(0))},
      {}, {256, 256}, Seg(0, 3, 40, 256, 3), {}, {}, true);
  // 2f. 2d from position 0 over zero state (its angles small enough there
  // that the whole rotation passed: why 2d starts past 40).
  add("attention.dense", 1, Site::kLayer, {.width = 64, .context = 4096},
      {P("eps", R(1e-6)), P("heads", I(4)), P("key_dim", I(64)), P("kv_heads", I(2)),
       P("placement", N("sandwich")), P("qk_norm", B(true)), P("rope_base", R(1000000.0)),
       P("rope_dims", I(64)), P("rope_partial_factor", R(0.25)), P("rope_scale", R(1.0)),
       P("rotation", N("neox")), P("scale", R(1.0)), P("softcap", R(0.0)), P("v_norm", B(true)),
       P("value_dim", I(64)), P("window", I(0))},
      {}, {256, 256}, Seg(0, 3, 0, 256, 3));

  // 2x. attention.dense v1 with Inkling 2's extras (INK-3c): no rotation,
  // explicit scores (the scale on them), Q's learned scale and L2 clip, K's
  // clip, K/V input norms, the K/V short convolutions over random
  // histories, the relative bias by distance, per-row sinks, V's norm and
  // the sigmoid gate. A sliding layer (static convolutions, a window ring
  // past its first wrap) and a full layer (dynamic convolutions, log
  // scaling at a floor of 8), a prefill, a decode and two owners joined.
  const auto inkling = [](bool full) {
    std::vector<Param> p{
        P("eps", R(1e-6)),
        P("explicit_scores", B(true)),
        P("heads", I(4)),
        P("k_clip", R(2.0)),
        P("key_dim", I(16)),
        P("kv_conv", I(4)),
        P("kv_conv_residual", B(true)),
        P("kv_conv_scale", R(full ? 1.0 / 3.0 : 1.0 / std::sqrt(5.0))),
        P("kv_heads", I(2)),
        P("kv_input_norms", B(true)),
        P("placement", N("pre")),
        P("q_clip", R(2.0)),
        P("q_scale", B(true)),
        P("rel_clip", R(1.5)),
        P("rel_dim", I(4)),
        P("rel_extent", I(full ? 16 : 8)),
        P("relative_bias", B(true)),
        P("rope_base", R(10000.0)),
        P("rope_dims", I(0)),
        P("rope_scale", R(1.0)),
        P("rotation", N("none")),
        P("row_sinks", B(true)),
        P("scale", R(0.25)),
        P("scale_scores", B(true)),
        P("separate_output_gate", B(true)),
        P("softcap", R(0.0)),
        P("v_norm", B(true)),
        P("value_dim", I(16)),
        P("window", I(full ? 0 : 8)),
    };
    if (full) {
      p.push_back(P("kv_conv_dynamic", B(true)));
      p.push_back(P("log_scaling_alpha", R(0.1)));
      p.push_back(P("log_scaling_floor", R(8.0)));
    }
    return p;
  };
  for (const bool full : {false, true}) {
    // A ring of 16 cells for the window of 8 (past 20: wrapped).
    // Rings hold whole 256-cell pads (the device mask's): a sliding layer's
    // ring of 256 past 300 positions (wrapped) for its window of 8.
    const std::vector<std::uint64_t> cells{256, 256, 1, 1};
    const std::uint32_t at = full ? 20 : 300;
    add("attention.dense", 1, Site::kLayer, {.width = 64, .context = 4096}, inkling(full), {},
        cells, Seg(0, 5, at, at + 256, 5), {}, {}, true);
    add("attention.dense", 1, Site::kLayer, {.width = 64, .context = 4096}, inkling(full), {},
        cells, Seg(0, 1, at + 10, at + 256, 1), {}, {}, true, planner::Phase::kDecode);
    add_joined("attention.dense", 1, Site::kLayer, {.width = 64, .context = 4096}, inkling(full),
               {}, cells, {Seg(0, 3, at + 1, at + 256, 3), Seg(1, 2, 0, 256, 2)}, {}, {}, true);
    // A wrapped ring's prefill past its slack: RingW sub-segments, each over
    // its own cells' positions.
    if (!full) {
      add("attention.dense", 1, Site::kLayer, {.width = 64, .context = 4096}, inkling(full), {},
          cells, Seg(0, 260, 300, 1024, 260), {}, {}, true);
    }
  }

  // 2d. Inkling's attention inside block attention residuals: pre-normed
  // without its residual add (placement normed), K's and V's inputs the
  // layer's carries (kv_streams), each normed by its own norm (full) or the
  // layer's (sliding).
  for (const bool full : {false, true}) {
    auto params = inkling(full);
    for (auto& p : params)
      if (p.name == "placement") p.value = std::string("normed");
    if (!full) std::erase_if(params, [](const Param& p) { return p.name == "kv_input_norms"; });
    params.push_back(P("kv_streams", B(true)));
    std::ranges::sort(params, {}, &Param::name);
    const std::vector<std::uint64_t> cells{256, 256, 1, 1};
    add("attention.dense", 1, Site::kLayer, {.width = 64, .context = 4096}, params,
        {.carry = 64, .carry2_width = 64}, cells, Seg(0, 5, 20, 276, 5), {}, {}, true);
  }

  // 2b. attention.dsa v1 (NemoChonk / Mistral 5 sparse MQA): dense (read <=
  // top_k), sparse (read > top_k), and joined multi-owner sparse over
  // uncompressed F16 KV + F16 indexer K (sharing="full", fp8_indexer=false).
  {
    const auto dsa_params = [](std::int64_t top_k) {
      return std::vector<Param>{
          P("eps", R(1e-5)),        P("fp8_indexer", B(false)), P("head_dim", I(32)),
          P("heads", I(4)),         P("index_dim", I(32)),      P("indexer_eps", R(1e-6)),
          P("indexer_heads", I(2)), P("kv_encoding", N("f16")), P("kv_heads", I(1)),
          P("sharing", N("full")),  P("top_k", I(top_k)),
      };
    };
    add("attention.dsa", 1, Site::kLayer, {.width = 64, .context = 4096}, dsa_params(16), {},
        {256, 256, 256}, Seg(0, 4, 0, 256, 4));
    add("attention.dsa", 1, Site::kLayer, {.width = 64, .context = 4096}, dsa_params(2), {},
        {256, 256, 256}, Seg(0, 4, 2, 256, 4), {}, {}, true);
    add_joined("attention.dsa", 1, Site::kLayer, {.width = 64, .context = 4096}, dsa_params(2), {},
               {256, 256, 256}, {Seg(0, 3, 2, 256, 3), Seg(1, 2, 3, 256, 2)}, {}, {}, true);
  }

  // 3. attention.gdn v1
  add("attention.gdn", 1, Site::kLayer,
      {.width = 64, .context = 4096, .streams = 4, .folds = GdnFolds()},
      {P("conv", I(4)), P("eps", R(1e-6)), P("head_dim", I(16)), P("k_heads", I(2)),
       P("v_heads", I(4))},
      {}, {1, 1}, Seg(0, 3, 0, 256, 3), {},
      {{4, {-0.5F, 0.5F}}, {5, {-1.2F, 0.5F}}, {6, {-0.6F, 0.6F}}});
  // 3b. Its recurrent state kept in F16 (Q35-C8): widened for the
  // recurrence, rounded once a pass by its store.
  add("attention.gdn", 1, Site::kLayer,
      {.width = 64, .context = 4096, .streams = 4, .folds = GdnFolds()},
      {P("conv", I(4)), P("eps", R(1e-6)), P("head_dim", I(16)), P("k_heads", I(2)),
       P("state_encoding", N("f16")), P("v_heads", I(4))},
      {}, {1, 1}, Seg(0, 3, 0, 256, 3), {},
      {{4, {-0.5F, 0.5F}}, {5, {-1.2F, 0.5F}}, {6, {-0.6F, 0.6F}}});
  // 3c. Rectangular Householder-3 GDP (NemoChonk): norm_before_gate=false,
  // per-head o_norm [v_heads * v_head_dim], FP32 state, prefill and joined.
  add("attention.gdn", 1, Site::kLayer, {.width = 64, .context = 4096, .streams = 1},
      {P("a_log", B(true)), P("conv", I(4)), P("eps", R(1e-5)), P("head_dim", I(32)),
       P("k_heads", I(2)), P("norm_before_gate", B(false)), P("num_householder", I(3)),
       P("output_gate", N("silu")), P("placement", N("none")), P("v_head_dim", I(16)),
       P("v_heads", I(2))},
      {}, {1, 1}, Seg(0, 3, 0, 256, 3), {},
      {{4, {-0.5F, 0.5F}}, {5, {-1.2F, 0.5F}}, {6, {-0.6F, 0.6F}}});
  add_joined("attention.gdn", 1, Site::kLayer, {.width = 64, .context = 4096, .streams = 1},
             {P("a_log", B(true)), P("conv", I(4)), P("eps", R(1e-5)), P("head_dim", I(32)),
              P("k_heads", I(2)), P("norm_before_gate", B(false)), P("num_householder", I(3)),
              P("output_gate", N("silu")), P("placement", N("none")), P("v_head_dim", I(16)),
              P("v_heads", I(2))},
             {}, {1, 1}, {Seg(0, 3, 0, 256, 3), Seg(1, 2, 0, 256, 2)}, {},
             {{4, {-0.5F, 0.5F}}, {5, {-1.2F, 0.5F}}, {6, {-0.6F, 0.6F}}});

  // conv.short v1 (Inkling 2's short convolution with its residual and
  // output scale): a prefill and a decode over a random history, and two
  // owners joined.
  for (const auto phase : {planner::Phase::kPrefill, planner::Phase::kDecode}) {
    const bool decode = phase == planner::Phase::kDecode;
    add("conv.short", 1, Site::kLayer, {.width = 64, .context = 4096},
        {P("kernel", I(4)), P("residual", B(true)), P("scale", R(1.0 / std::sqrt(5.0)))}, {}, {1},
        decode ? Seg(0, 1, 7, 256, 1) : Seg(0, 5, 3, 256, 5), {}, {}, true, phase);
  }
  add_joined("conv.short", 1, Site::kLayer, {.width = 64, .context = 4096}, {P("kernel", I(3))}, {},
             {1}, {Seg(0, 3, 2, 256, 3), Seg(1, 2, 0, 256, 2)}, {}, {}, true);

  // conv.gated_short v1 (LFM2/LFM2.5 gated short convolution): prefill, decode,
  // and two owners joined (equal and unequal segment lengths).
  for (const auto phase : {planner::Phase::kPrefill, planner::Phase::kDecode}) {
    const bool decode = phase == planner::Phase::kDecode;
    add("conv.gated_short", 1, Site::kLayer, {.width = 64, .context = 4096},
        {P("kernel", I(3)), P("placement", N("pre")), P("eps", R(1e-5))}, {}, {1},
        decode ? Seg(0, 1, 7, 256, 1) : Seg(0, 5, 3, 256, 5), {}, {}, true, phase);
  }
  add_joined("conv.gated_short", 1, Site::kLayer, {.width = 64, .context = 4096},
             {P("kernel", I(3)), P("placement", N("pre")), P("eps", R(1e-5))}, {}, {1},
             {Seg(0, 3, 2, 256, 3), Seg(1, 2, 0, 256, 2)}, {}, {}, true);

  // attention.kda v1
  add("attention.kda", 1, Site::kLayer,
      {.width = 64, .context = 4096, .streams = 4, .folds = KdaFolds()},
      {P("conv", I(4)), P("eps", R(1e-6)), P("head_dim", I(16)), P("heads", I(4)),
       P("f_rank", I(8)), P("g_rank", I(8))},
      {}, {1, 1}, Seg(0, 3, 0, 256, 3));

  // attention.mamba2 v1
  add("attention.mamba2", 1, Site::kLayer, {.width = 64, .context = 4096, .streams = 4},
      {P("conv", I(4)), P("eps", R(1e-6)), P("head_dim", I(16)), P("heads", I(4)),
       P("state_size", I(16)), P("groups", I(2))},
      {}, {1, 1}, Seg(0, 3, 0, 256, 3));

  // attention.mla v1
  add("attention.mla", 1, Site::kLayer, {.width = 64, .context = 4096},
      {P("eps", R(1e-6)), P("heads", I(4)), P("q_lora_rank", I(16)), P("kv_lora_rank", I(16)),
       P("qk_nope_dim", I(16)), P("qk_rope_dim", I(16)), P("v_dim", I(16)),
       P("rope_base", R(10000.0))},
      {}, {256, 256}, Seg(0, 3, 0, 256, 3));

  // 4. attention.mqa v1 (head_dim = 256, heads = 8, o_groups = 4 -> per = 512)
  add("attention.mqa", 1, Site::kLayer, {.width = 64, .context = 4096, .streams = 1},
      {P("cache", N("ring")), P("eps", R(1e-6)), P("head_dim", I(256)), P("heads", I(8)),
       P("o_groups", I(4)), P("o_rank", I(64)), P("q_rank", I(64)), P("rope_base", R(10000.0)),
       P("rope_dims", I(64)), P("window", I(6))},
      {}, {256}, Seg(0, 3, 0, 256, 3));

  // 5. attention.qsa v1
  add("attention.qsa", 1, Site::kLayer,
      {.width = 64, .context = 4096, .streams = 4, .folds = GdnFolds()},
      {P("budget", I(256)), P("eps", R(1e-6)), P("head_dim", I(64)), P("heads", I(4)),
       P("indexer", N("fused")), P("indexer_dim", I(64)), P("indexer_heads", I(2)),
       P("kv_heads", I(2)), P("ratio", I(4)), P("rope_base", R(10000.0)), P("rope_dims", I(64)),
       P("rope_sections", L({11, 11, 10, 0}))},
      {}, {256, 256, 256, 64}, Seg(0, 4, 0, 256, 4));

  // 6. concat.spatial v1
  add("concat.spatial", 1, Site::kLayer, {.width = 64, .context = 256}, {P("axis", I(2))},
      {.side = 64}, {}, Seg(0, 2, 0, 256, 2));

  // 7. condition.rows v1
  add("condition.rows", 1, Site::kLayer, {.width = 64, .context = 256},
      {P("prefix_rows", I(1)), P("quarter", I(0)), P("quarters", I(2))}, {.side = 128}, {},
      Seg(0, 2, 0, 256, 2));

  // 7b. embedding.eagle3 v1
  add("embedding.eagle3", 1, Site::kEmbedding, {.width = 64, .context = 4096},
      {P("eps", R(1e-6)), P("tap", N("features")), P("taps", I(3))}, {}, {9}, Seg(0, 3, 0, 256, 3),
      {7, 1, 3});
  // 7c. embedding.eagle3 v1 with fuse_linear (Mistral-4 EAGLE: [embed; hidden] -> eagle_linear)
  add("embedding.eagle3", 1, Site::kEmbedding, {.width = 64, .context = 4096},
      {P("eps", R(1e-6)), P("fuse_linear", B(true)), P("tap", N("features")), P("taps", I(1))}, {},
      {9}, Seg(0, 3, 0, 256, 3), {7, 1, 3});

  // 8. embedding.inject v1
  add("embedding.inject", 1, Site::kEmbedding, {.width = 64, .context = 4096},
      {P("cells", I(32)), P("eps", R(1e-6)), P("tap", N("features")), P("taps", I(3))}, {}, {},
      Seg(0, 3, 0, 256, 3), {7, 1, 3}, {}, false, planner::Phase::kDraft);

  // 9. embedding.mtp v1
  add("embedding.mtp", 1, Site::kEmbedding,
      {.width = 64, .context = 4096, .streams = 4, .folds = GdnFolds()},
      {P("eps", R(1e-6)), P("tap", N("streams"))}, {}, {9}, Seg(0, 3, 0, 256, 3), {4, 0, 9});

  // 11. embedding.projected v1
  add("embedding.projected", 1, Site::kEmbedding, {.width = 64, .context = 4096},
      {P("feature", I(64)), P("scale", R(8.0)), P("tap", N("features"))}, {}, {16},
      Seg(0, 3, 0, 256, 3), {4, 0, 9});

  // 11b. embedding.sum v1 (P6a-2: a multi-codebook talker's input): a
  // table, three stacked tables and a projected table, every id present
  // (summed_embedding_test covers absent ones).
  add("embedding.sum", 1, Site::kEmbedding, {.width = 64, .context = 4096},
      {P("projection_hidden", I(24)), P("stack", I(3)), P("stack_rows", I(40)),
       P("table_rows", I(40)), P("text_rows", I(40)), P("text_width", I(32))},
      {}, {}, Seg(0, 3, 0, 256, 3), {}, {}, false, planner::Phase::kPrefill, 40);
  // 11c. embedding.sum v1 with packed table_groups (P6b: Breeze-TTS-2).
  add("embedding.sum", 1, Site::kEmbedding, {.width = 64, .context = 4096},
      {P("table_groups", I(4)), P("table_rows", I(40))}, {}, {}, Seg(0, 3, 0, 256, 3), {}, {},
      false, planner::Phase::kPrefill, 40);

  // 12. embedding.token v1
  add("embedding.token", 1, Site::kEmbedding, {.width = 64, .context = 4096}, {P("scale", R(8.0))},
      {}, {}, Seg(0, 3, 0, 256, 3), {4, 0, 9});
  // 12b. Its rows RMS-normed by a learned weight (Inkling 2's embed_norm).
  add("embedding.token", 1, Site::kEmbedding, {.width = 64, .context = 4096},
      {P("norm_eps", R(1e-6)), P("norm_weight", B(true))}, {}, {}, Seg(0, 3, 0, 256, 3), {4, 0, 9});

  // 13. ffn.glu v1
  add("ffn.glu", 1, Site::kLayer, {.width = 64, .context = 4096},
      {P("activation", N("silu")), P("eps", R(1e-6)), P("hidden", I(96)),
       P("placement", N("sandwich"))},
      {}, {}, Seg(0, 3, 0, 256, 3));

  // 13b. ffn.glu v1 wrapped in conv.dynamic (DFlash2's mlp_conv).
  add("ffn.glu", 1, Site::kLayer, {.width = 64, .context = 4096},
      {P("activation", N("silu")), P("conv_group", I(16)), P("conv_taps", I(2)), P("eps", R(1e-6)),
       P("hidden", I(96)), P("placement", N("pre"))},
      {}, {}, Seg(0, 4, 0, 256, 4));
  // 13c. The same over two joined blocks: each block's taps start at its own
  // first row.
  add_joined("ffn.glu", 1, Site::kLayer, {.width = 64, .context = 4096},
             {P("activation", N("silu")), P("conv_group", I(16)), P("conv_taps", I(2)),
              P("eps", R(1e-6)), P("hidden", I(96)), P("placement", N("pre"))},
             {}, {}, {Seg(0, 4, 0, 256, 4), Seg(1, 3, 9, 256, 3)});

  // 13d. Ungated clamped relu2 FFN (NemoChonk dense layers: Scale->Tanh->Scale).
  add("ffn.glu", 1, Site::kLayer, {.width = 64, .context = 4096},
      {P("activation", N("relu2")), P("clamp_scale", R(16.0)), P("eps", R(1e-5)),
       P("gated", B(false)), P("hidden", I(96)), P("placement", N("pre")), P("ungated", B(true))},
      {}, {}, Seg(0, 3, 0, 256, 3));

  // 14. ffn.moe v1
  add("ffn.moe", 1, Site::kLayer, {.width = 64, .context = 4096},
      {P("activation", N("gelu_tanh")), P("eps", R(1e-6)), P("expert_hidden", I(32)),
       P("expert_scales", B(true)), P("experts", I(8)), P("hidden", I(64)), P("normalize", B(true)),
       P("placement", N("parallel")), P("router", N("softmax_topk")),
       P("router_input", N("rms_scaled")), P("stacked", B(true)), P("used", I(3))},
      {}, {}, Seg(0, 3, 0, 256, 3), {}, {{12, {0.5F, 0.5F}}});
  // 14b. Inkling 2's layer: the F32 sigmoid router with its bias, the
  // selected weights normalized and scaled, the softcapped SwiGLU (softcaps
  // small enough to saturate here), the router F32-summed (router_f32) over
  // every router encoding: a quantized router's product sums its Q8_1-prepared
  // input in F32 (kernels/ggml/lower.cc, the prepared MMVQ).
  add("ffn.moe", 1, Site::kLayer, {.width = 64, .context = 4096},
      {P("activation", N("silu_softcap")), P("eps", R(1e-6)), P("expert_hidden", I(32)),
       P("experts", I(8)), P("gate_softcap", R(0.5)), P("normalize", B(true)),
       P("placement", N("none")), P("route_scale", R(8.0)), P("router", N("sigmoid_topk")),
       P("router_bias", B(true)), P("router_f32", B(true)), P("router_input", N("stream")),
       P("stacked", B(true)), P("up_softcap", R(0.8)), P("used", I(3))},
      {}, {}, Seg(0, 3, 0, 256, 3));

  // 14c. Inkling 2's layer inside block attention residuals: its own norm,
  // no residual add (placement normed).
  add("ffn.moe", 1, Site::kLayer, {.width = 64, .context = 4096},
      {P("activation", N("silu_softcap")), P("eps", R(1e-6)), P("expert_hidden", I(32)),
       P("experts", I(8)), P("gate_softcap", R(0.5)), P("normalize", B(true)),
       P("placement", N("normed")), P("route_scale", R(8.0)), P("router", N("sigmoid_topk")),
       P("router_bias", B(true)), P("router_f32", B(true)), P("router_input", N("stream")),
       P("stacked", B(true)), P("up_softcap", R(0.8)), P("used", I(3))},
      {}, {}, Seg(0, 3, 0, 256, 3));

  // 14d. Shortcut latent MoE with ungated clamped relu2 + latent_rms_norm (NemoChonk).
  add("ffn.moe", 1, Site::kLayer, {.width = 64, .context = 4096},
      {P("activation", N("relu2")), P("clamp_scale", R(16.0)), P("eps", R(1e-5)),
       P("expert_hidden", I(32)), P("experts", I(4)), P("hidden", I(32)), P("latent_dim", I(32)),
       P("latent_rms_norm", B(true)), P("normalize", B(true)), P("placement", N("normed")),
       P("route_scale", R(3.16)), P("router", N("sigmoid_topk")), P("router_bias", B(true)),
       P("router_f32", B(true)), P("router_input", N("stream")), P("shortcut_routed", B(true)),
       P("ungated", B(true)), P("used", I(2))},
      {.carry = 64}, {}, Seg(0, 3, 0, 256, 3));

  // 15. hc.combine v1
  add("hc.combine", 1, Site::kLayer,
      {.width = 32, .context = 4096, .streams = 4, .folds = GdnFolds()}, {},
      {.residual = true, .carry = 128}, {}, Seg(0, 3, 0, 256, 3));

  // 16. hc.mix v1
  add("hc.mix", 1, Site::kLayer, {.width = 32, .context = 4096, .streams = 4, .folds = GdnFolds()},
      {P("eps", R(1e-6)), P("rank", I(8))}, {.residual = true}, {}, Seg(0, 3, 0, 256, 3));

  // 17. head.linear v1
  add("head.linear", 1, Site::kOutput, {.width = 64, .context = 4096}, {}, {}, {},
      Seg(0, 3, 0, 256, 1));

  // 17b. head.linear v1 with a candidate selector (DFlash2's): a greedy
  // block of an anchor and three mask rows, its walk over the mask rows.
  add("head.linear", 1, Site::kOutput, {.width = 64, .context = 4096},
      {P("gather", B(true)), P("selector_top_k", I(4))}, {}, {}, Seg(0, 4, 0, 256, 3, true),
      {5, 1, 2, 3}, {}, false, planner::Phase::kDraft);
  // 17c. The same over two joined blocks: each block's walk starts from its
  // own anchor (its first row's token), not the previous block's last pick.
  add_joined("head.linear", 1, Site::kOutput, {.width = 64, .context = 4096},
             {P("gather", B(true)), P("selector_top_k", I(4))}, {}, {},
             {Seg(0, 4, 0, 256, 3, true), Seg(1, 4, 0, 256, 3, true)}, {5, 1, 2, 3, 11, 1, 2, 3},
             {}, false, planner::Phase::kDraft);

  // 17a. modulate.scale v1
  add("modulate.scale", 1, Site::kLayer, {.width = 64, .context = 256}, {P("side", N("scale"))},
      {.side = 64}, {}, Seg(0, 3, 0, 256, 3));

  // 18. norm.adaptive v1
  add("norm.adaptive", 1, Site::kLayer, {.width = 64, .context = 256},
      {P("eps", R(1e-6)), P("side", N("scale"))}, {.side = 64}, {}, Seg(0, 3, 0, 256, 3));

  // 19. norm.channel v1
  add("norm.channel", 1, Site::kLayer, {.width = 64, .context = 256}, {P("silu", B(false))}, {}, {},
      Seg(0, 3, 0, 256, 3));

  // 20. norm.rms v1
  add("norm.rms", 1, Site::kFinalNorm, {.width = 64, .context = 4096}, {P("eps", R(1e-6))}, {}, {},
      Seg(0, 3, 0, 256, 3));

  // 21. projection.spatial v1
  add("projection.spatial", 1, Site::kLayer, {.width = 64, .context = 256},
      {P("in_channels", I(64)), P("out_channels", I(64)), P("silu", B(true))}, {}, {},
      Seg(0, 3, 0, 256, 3));

  // 22. residual.gated v1
  add("residual.gated", 1, Site::kLayer, {.width = 64, .context = 256}, {P("side", N("gate"))},
      {.carry = 64, .side = 64}, {}, Seg(0, 3, 0, 256, 3));

  // 22b. block attention residuals (Inkling 2's, block_residuals.cc): four
  // block slots, the partial and two message slots (7 streams) of width 32,
  // blocks of 6 stored layers.
  {
    const StageFacts blocks{.width = 32, .context = 4096, .streams = 7};
    const auto mix = [](std::string_view point, std::int64_t layer, std::int64_t queries) {
      return std::vector<Param>{P("block_layers", I(6)),
                                P("blocks", I(4)),
                                P("eps", R(1e-6)),
                                P("layer", I(layer)),
                                P("point", N(std::string(point))),
                                P("queries", I(queries))};
    };
    add("residual.blocks", 1, Site::kMixing, blocks, {}, {}, {}, Seg(0, 3, 0, 256, 3));
    // The attention input: a layer inside a block (one query), a boundary
    // (Q's, K's and V's), the stage's first (no mix), a loop's restart (its
    // second pass of stored layer 6: messages from blocks [2, 3) and the stream).
    add("block.mix", 1, Site::kLayer, blocks, mix("attention", 7, 1), {.residual = true}, {},
        Seg(0, 3, 0, 256, 3));
    add("block.mix", 1, Site::kLayer, blocks, mix("attention", 12, 3), {.residual = true}, {},
        Seg(0, 3, 0, 256, 3));
    add("block.mix", 1, Site::kLayer, blocks, mix("attention", 0, 1), {.residual = true}, {},
        Seg(0, 3, 0, 256, 3));
    {
      auto restart = mix("attention", 6, 1);
      for (auto& p :
           std::vector<Param>{P("loop_end", I(18)), P("loop_start", I(6)), P("pass", I(1))})
        restart.push_back(std::move(p));
      add("block.mix", 1, Site::kLayer, blocks, std::move(restart), {.residual = true}, {},
          Seg(0, 3, 0, 256, 3));
    }
    // The MLP input at a boundary (the block restarts) and inside a block,
    // the layer's add, and the output mix with its norm.
    add("block.mix", 1, Site::kLayer, blocks, mix("mlp", 12, 1), {.residual = true}, {},
        Seg(0, 3, 0, 256, 3));
    add("block.mix", 1, Site::kLayer, blocks, mix("mlp", 13, 1), {.residual = true}, {},
        Seg(0, 3, 0, 256, 3));
    add("block.mix", 1, Site::kLayer, blocks, mix("add", 13, 1), {.residual = true, .carry = 32},
        {}, Seg(0, 3, 0, 256, 3));
    {
      auto output = std::vector<Param>{P("block_layers", I(6)), P("blocks", I(4)),
                                       P("eps", R(1e-6)),       P("layers", I(24)),
                                       P("norm_eps", R(1e-6)),  P("point", N("output"))};
      add("block.mix", 1, Site::kFinalNorm, blocks, std::move(output), {.residual = true}, {},
          Seg(0, 3, 0, 256, 3));
    }
    // A message gate on Q's input (the stream) and on V's (carry2), rank 8,
    // its query row 2 · (7 - 6) + 1 of a table of 24.
    for (const std::string_view value : {"stream", "carry2"}) {
      add("gate.message", 1, Site::kLayer, blocks,
          {P("blocks", I(4)), P("eps", R(1e-6)), P("input", N(std::string(value))),
           P("layer", I(7)), P("loop_start", I(6)), P("messages", I(2)),
           P("output", N(std::string(value))), P("query_offset", I(1)), P("query_stride", I(2)),
           P("rank", I(8))},
          {.residual = true, .carry2_width = value == "carry2" ? 32U : 0U}, {},
          Seg(0, 3, 0, 256, 3));
    }
  }

  // 23. residual.hc v1
  add("residual.hc", 1, Site::kMixing,
      {.width = 32, .context = 4096, .streams = 4, .folds = GdnFolds()}, {P("mix", N("sigmoid"))},
      {}, {}, Seg(0, 3, 0, 256, 3));

  // 24. residual.ple v1
  add("residual.ple", 1, Site::kLayer,
      {.width = 32, .context = 4096, .streams = 4, .folds = GdnFolds()},
      {P("conv", I(4)), P("dilation", I(3)), P("eps", R(1e-6)), P("input", N("ngram"))},
      {.residual = true, .side = 64}, {1}, Seg(0, 3, 0, 256, 3), {}, {{5, {-0.6F, 0.6F}}}, false,
      planner::Phase::kPrefill, 64);

  // 24a. residual.engram v1 (DeepSeek-V4.1): unmasked and image-masked rows.
  add("residual.engram", 1, Site::kLayer,
      {.width = 32, .context = 4096, .streams = 4, .folds = GdnFolds()},
      {P("clamp_value", R(1e-6)), P("eps", R(1e-6)), P("input", N("engram_side")),
       P("input_width", I(16))},
      {.residual = true, .side = 16, .image_mask = true}, {}, Seg(0, 3, 0, 256, 3));

  // 24b. residual.per_layer v1 (Gemma 4 E2B/E4B): layer 0's slice of a
  // three-layer side input.
  add("residual.per_layer", 1, Site::kLayer, {.width = 64, .context = 4096},
      {P("activation", N("gelu_tanh")), P("eps", R(1e-6)), P("input", N("ple_input")),
       P("layers", I(3)), P("row", I(32))},
      {.side = 96}, {}, Seg(0, 3, 0, 256, 3));

  // 25. residual.scaled v1
  add("residual.scaled", 1, Site::kLayer, {.width = 64, .context = 256}, {},
      {.carry = 64, .side = 1}, {}, Seg(0, 3, 0, 256, 3));

  // 26. residual.spatial v1
  add("residual.spatial", 1, Site::kLayer, {.width = 64, .context = 256}, {}, {.carry = 64}, {},
      Seg(0, 3, 0, 256, 3));

  // 27. scale.learned v1
  add("scale.learned", 1, Site::kLayer, {.width = 64, .context = 4096}, {}, {}, {},
      Seg(0, 3, 0, 256, 3));

  // 28. side.hash v1
  add("side.hash", 1, Site::kSide, {.width = 64, .context = 4096},
      {P("experts", I(8)), P("used", I(3))}, {}, {}, Seg(0, 3, 0, 256, 0), {}, {}, false,
      planner::Phase::kPrefill, 12);

  // 29. side.ngram v1
  add("side.ngram", 1, Site::kSide,
      {.width = 32, .context = 4096, .streams = 4, .folds = GdnFolds()},
      {P("eos", I(0)), P("heads_per_ngram", I(1)), P("multipliers", L({3, 5, 7})), P("ngram", I(3)),
       P("offsets", L({0, 40})), P("row", I(32)), P("vocab", L({40, 40}))},
      {}, {}, Seg(0, 3, 0, 256, 3), {}, {}, false, planner::Phase::kPrefill, 80);

  // 29b. side.per_layer v1 (Gemma 4 E2B/E4B): three layers' slices of 32.
  add("side.per_layer", 1, Site::kSide, {.width = 64, .context = 4096},
      {P("eps", R(1e-6)), P("input_scale", R(0.70710678118654752)), P("layers", I(3)),
       P("projection_scale", R(0.125)), P("row", I(32)), P("table_scale", R(5.656854249492381))},
      {}, {}, Seg(0, 3, 0, 256, 3), {}, {}, false, planner::Phase::kPrefill, 40);

  // 30. slice.spatial v1
  add("slice.spatial", 1, Site::kLayer, {.width = 64, .context = 256},
      {P("input_rows", I(3)), P("rows", I(2)), P("start", I(1))}, {}, {}, Seg(0, 3, 0, 256, 3));

  // 30b. wide.read v1 (NemoChonk 3-stream residual read, layer shortcut + final norm gather).
  add("wide.read", 1, Site::kLayer, {.width = 32, .context = 4096, .streams = 3},
      {P("eps", R(1e-5)), P("shortcut", B(true))}, {.residual = true}, {}, Seg(0, 3, 0, 256, 3));
  add("wide.read", 1, Site::kFinalNorm, {.width = 32, .context = 4096, .streams = 3},
      {P("eps", R(1e-5)), P("gather", B(true)), P("shortcut", B(false))}, {.residual = true}, {},
      Seg(0, 3, 0, 256, 1));

  // 30c. wide.write v1 (NemoChonk 3-stream residual write with retention).
  add("wide.write", 1, Site::kLayer, {.width = 32, .context = 4096, .streams = 3},
      {P("max_forget", R(0.1))}, {.residual = true}, {}, Seg(0, 3, 0, 256, 3));

  return recipes;
}

inline std::vector<CatalogSpatialRecipe> CatalogSpatialRecipes() {
  std::vector<CatalogSpatialRecipe> recipes;

  // 31. affine.channel v1
  recipes.push_back({
      .kind = "affine.channel",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32",
          .ref = MakeRef("affine.channel", 1, {}),
          .owner = SpatialOwner{0, {2, 2, 2, 1}},
          .inputs = {SpatialInput{0, 0, {1, 2, 2, 1}}},
          .links = {SpatialLink{.input = 0, .auxiliary_port = 0}},
          .tensors = {},
      }},
  });

  // 32. attention.spatial v1
  recipes.push_back({
      .kind = "attention.spatial",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32",
          .ref = MakeRef("attention.spatial", 1, {P("heads", I(1)), P("kv_heads", I(1))}),
          .owner = SpatialOwner{0, {2, 2, 192, 1}},
          .inputs = {},
          .links = {},
          .tensors = {},
      }},
  });

  // IMG2-Flux spatial primitives: denorm.batch, norm.group, norm.head, unpatchify.spatial.
  recipes.push_back({
      .kind = "denorm.batch",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32",
          .ref =
              MakeRef("denorm.batch", 1, {P("channels", I(4)), P("eps", R(1e-4))},
                      {{.role = "mean", .tensor = "bn.mean"}, {.role = "var", .tensor = "bn.var"}}),
          .owner = SpatialOwner{0, {2, 3, 4, 1}},
          .inputs = {},
          .links = {},
          .tensors = {BoundTensor{"bn.mean", ir::Dense(Encoding::kF32, ir::ShapeOf({4}))},
                      BoundTensor{"bn.var", ir::Dense(Encoding::kF32, ir::ShapeOf({4}))}},
      }},
  });
  recipes.push_back({
      .kind = "norm.group",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32-silu",
          .ref = MakeRef(
              "norm.group", 1,
              {P("channels", I(6)), P("eps", R(1e-6)), P("groups", I(2)), P("silu", B(true))},
              {{.role = "bias", .tensor = "gn.bias"}, {.role = "weight", .tensor = "gn.weight"}}),
          .owner = SpatialOwner{0, {2, 3, 6, 1}},
          .inputs = {},
          .links = {},
          .tensors = {BoundTensor{"gn.weight", ir::Dense(Encoding::kF32, ir::ShapeOf({6}))},
                      BoundTensor{"gn.bias", ir::Dense(Encoding::kF32, ir::ShapeOf({6}))}},
      }},
  });
  recipes
      .push_back(
          {
              .kind = "norm.head",
              .version = 1,
              .cases =
                  {
                      CatalogSpatialCase{
                          .label = "f32",
                          .ref = MakeRef("norm.head", 1,
                                         {P("eps", R(1e-6)), P("head_dim", I(4)), P("heads", I(2))},
                                         {{.role = "weight", .tensor = "hn.weight"}}),
                          .owner = SpatialOwner{0, {1, 3, 8, 1}},
                          .inputs = {},
                          .links = {},
                          .tensors = {BoundTensor{"hn.weight",
                                                  ir::Dense(Encoding::kF32, ir::ShapeOf({4}))}},
                      },
                      CatalogSpatialCase{
                          .label = "weightless",
                          .ref = MakeRef("norm.head", 1,
                                         {P("eps", R(1e-6)), P("head_dim", I(4)), P("heads", I(2)),
                                          P("weightless", B(true))},
                                         {}),
                          .owner = SpatialOwner{0, {1, 3, 8, 1}},
                          .inputs = {},
                          .links = {},
                          .tensors = {},
                      },
                  },
          });
  recipes.push_back({
      .kind = "rope.table",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "partial-f32",
          .ref = MakeRef("rope.table", 1,
                         {P("head_dim", I(8)), P("heads", I(2)), P("rotary_dim", I(6))}),
          .owner = SpatialOwner{0, {1, 3, 16, 1}},
          .inputs = {SpatialInput{0, 0, {1, 3, 12, 1}}},
          .links = {SpatialLink{.input = 0, .auxiliary_port = 0}},
          .tensors = {},
      }},
  });
  recipes.push_back({
      .kind = "unpatchify.spatial",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32-p2",
          .ref = MakeRef("unpatchify.spatial", 1, {P("patch_size", I(2))}),
          .owner = SpatialOwner{0, {2, 3, 8, 1}},
          .inputs = {},
          .links = {},
          .tensors = {},
      }},
  });

  // P8-LTX25 video spatial primitives: bias.add, denorm.stats, gate.heads,
  // norm.pixel, rope.split_table, upsample.depth_to_space_3d.
  recipes.push_back({
      .kind = "bias.add",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32-2x4",
          .ref = MakeRef("bias.add", 1, {P("cols", I(4)), P("rows", I(2))},
                         {{.role = "bias", .tensor = "ba.bias"}}),
          .owner = SpatialOwner{0, {1, 2, 8, 1}},
          .inputs = {},
          .links = {},
          .tensors = {BoundTensor{"ba.bias", ir::Dense(Encoding::kF32, ir::ShapeOf({4, 2}))}},
      }},
  });
  recipes
      .push_back(
          {
              .kind = "denorm.stats",
              .version = 1,
              .cases =
                  {
                      CatalogSpatialCase{
                          .label = "f32",
                          .ref = MakeRef("denorm.stats", 1, {P("channels", I(4))},
                                         {{.role = "mean", .tensor = "ds.mean"},
                                          {.role = "std", .tensor = "ds.std"}}),
                          .owner = SpatialOwner{0, {2, 2, 4, 2}},
                          .inputs = {},
                          .links = {},
                          .tensors =
                              {BoundTensor{"ds.mean", ir::Dense(Encoding::kF32, ir::ShapeOf({4}))},
                               BoundTensor{"ds.std", ir::Dense(Encoding::kF32, ir::ShapeOf({4}))}},
                      },
                      CatalogSpatialCase{
                          .label = "f32-invert",
                          .ref = MakeRef("denorm.stats",
                                         1, {P("channels", I(4)), P("invert", B(true))},
                                         {{.role = "mean", .tensor = "ds.mean"},
                                          {.role = "std", .tensor = "ds.std"}}),
                          .owner = SpatialOwner{0, {2, 2, 4, 2}},
                          .inputs = {},
                          .links = {},
                          .tensors =
                              {BoundTensor{"ds.mean", ir::Dense(Encoding::kF32, ir::ShapeOf({4}))},
                               BoundTensor{"ds.std", ir::Dense(Encoding::kF32, ir::ShapeOf({4}))}},
                      },
                  },
          });
  recipes.push_back({
      .kind = "downsample.space_to_depth_3d",
      .version = 1,
      .cases =
          {
              CatalogSpatialCase{
                  .label = "f32-patch4-swaphw",
                  .ref = MakeRef("downsample.space_to_depth_3d", 1,
                                 {P("stride_h", I(4)), P("stride_t", I(1)), P("stride_w", I(4)),
                                  P("swap_hw", B(true))}),
                  .owner = SpatialOwner{0, {8, 8, 3, 1}},
                  .inputs = {},
                  .links = {},
                  .tensors = {},
              },
              CatalogSpatialCase{
                  .label = "f32-2x2x2-pad1-gmean4",
                  .ref = MakeRef("downsample.space_to_depth_3d", 1,
                                 {P("group_mean", I(4)), P("pad_t", I(1)), P("stride_h", I(2)),
                                  P("stride_t", I(2)), P("stride_w", I(2))}),
                  .owner = SpatialOwner{0, {4, 4, 4, 1}},
                  .inputs = {},
                  .links = {},
                  .tensors = {},
              },
          },
  });
  recipes.push_back({
      .kind = "gate.heads",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32-h2",
          .ref = MakeRef("gate.heads", 1, {P("heads", I(2)), P("scale", R(2.0))}),
          .owner = SpatialOwner{0, {1, 3, 8, 1}},
          .inputs = {SpatialInput{0, 0, {1, 3, 2, 1}}},
          .links = {spec::GraphLink{.input = 0, .auxiliary_port = 0}},
          .tensors = {},
      }},
  });
  recipes.push_back({
      .kind = "norm.pixel",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32-silu",
          .ref = MakeRef("norm.pixel", 1, {P("eps", R(1e-6)), P("silu", B(true))}),
          .owner = SpatialOwner{0, {2, 2, 4, 2}},
          .inputs = {},
          .links = {},
          .tensors = {},
      }},
  });
  recipes.push_back({
      .kind = "residual.scaled",
      .version = 1,
      .cases =
          {
              CatalogSpatialCase{
                  .label = "f32-scalar",
                  .ref = MakeRef("residual.scaled", 1, {}),
                  .owner = SpatialOwner{0, {1, 4, 8, 1}},
                  .inputs = {SpatialInput{0, 0, {1, 1, 1, 1}}, SpatialInput{0, 1, {1, 4, 8, 1}}},
                  .links = {spec::GraphLink{.input = 0, .auxiliary_port = 0, .carry_port = 1}},
                  .tensors = {},
              },
              CatalogSpatialCase{
                  .label = "f32-per-row",
                  .ref = MakeRef("residual.scaled", 1, {}),
                  .owner = SpatialOwner{0, {1, 4, 8, 1}},
                  .inputs = {SpatialInput{0, 0, {1, 4, 1, 1}}, SpatialInput{0, 1, {1, 4, 8, 1}}},
                  .links = {spec::GraphLink{.input = 0, .auxiliary_port = 0, .carry_port = 1}},
                  .tensors = {},
              },
          },
  });
  recipes.push_back({
      .kind = "rope.split_table",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32-h2",
          .ref = MakeRef("rope.split_table", 1, {P("heads", I(2))}),
          .owner = SpatialOwner{0, {1, 3, 8, 1}},
          .inputs = {SpatialInput{0, 0, {1, 3, 8, 1}}},
          .links = {spec::GraphLink{.input = 0, .auxiliary_port = 0}},
          .tensors = {},
      }},
  });
  recipes.push_back({
      .kind = "upsample.depth_to_space_3d",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32-2x2x2-trim1",
          .ref = MakeRef(
              "upsample.depth_to_space_3d", 1,
              {P("stride_h", I(2)), P("stride_t", I(2)), P("stride_w", I(2)), P("trim_t", I(1))}),
          .owner = SpatialOwner{0, {2, 2, 16, 2}},
          .inputs = {},
          .links = {},
          .tensors = {},
      }},
  });

  // 33. conv.spatial v1: a causal 3-D kernel's first frame (its
  // temporal_kernel's last tap, a folded view of the source bytes), and 2-D.
  recipes.push_back({
      .kind = "conv.spatial",
      .version = 1,
      .cases =
          {CatalogSpatialCase{
               .label = "bf16-temporal-folded-view-preserves-source-bytes",
               .ref = MakeRef(
                   "conv.spatial", 1,
                   {P("in_channels", I(2)), P("kernel", I(2)), P("out_channels", I(3)),
                    P("padding", I(1)), P("temporal_kernel", I(3))},
                   {{.role = "kernel", .tensor = "kernel"}, {.role = "bias", .tensor = "bias"}}),
               .owner = SpatialOwner{0, {3, 2, 2, 1}},
               .inputs = {},
               .links = {},
               .tensors = {BoundTensor{"kernel",
                                       ir::Dense(Encoding::kBF16, ir::ShapeOf({2, 2, 3, 6}))},
                           BoundTensor{"bias", ir::Dense(Encoding::kBF16, ir::ShapeOf({3}))}},
           },
           CatalogSpatialCase{
               .label = "f32",
               .ref = MakeRef("conv.spatial", 1,
                              {P("in_channels", I(2)), P("kernel", I(3)), P("out_channels", I(3)),
                               P("padding", I(1))},
                              {{.role = "kernel", .tensor = "kernel"},
                               {.role = "bias", .tensor = "bias"}}),
               .owner = SpatialOwner{0, {2, 2, 2, 1}},
               .inputs = {},
               .links = {},
               .tensors = {BoundTensor{"kernel",
                                       ir::Dense(Encoding::kF32, ir::ShapeOf({3, 3, 2, 3}))},
                           BoundTensor{"bias", ir::Dense(Encoding::kF32, ir::ShapeOf({3}))}},
           },
           // Qwen3-VL's patch embedding (slice P3b-1b): two BF16 kernels
           // summed in F32, strided and unpadded.
           CatalogSpatialCase{
               .label = "bf16-paired",
               .ref = MakeRef("conv.spatial", 1,
                              {P("in_channels", I(3)), P("kernel", I(2)), P("out_channels", I(4)),
                               P("paired", B(true)), P("stride", I(2))},
                              {{.role = "kernel", .tensor = "kernel"},
                               {.role = "bias", .tensor = "bias"},
                               {.role = "kernel2", .tensor = "kernel2"}}),
               .owner = SpatialOwner{0, {4, 6, 3, 1}},
               .inputs = {},
               .links = {},
               .tensors =
                   {BoundTensor{"kernel", ir::Dense(Encoding::kBF16, ir::ShapeOf({2, 2, 3, 4}))},
                    BoundTensor{"bias", ir::Dense(Encoding::kF32, ir::ShapeOf({4}))},
                    BoundTensor{"kernel2", ir::Dense(Encoding::kBF16, ir::ShapeOf({2, 2, 3, 4}))}},
           },
           // Qwen3-VL video temporal pair (slice P5c): two distinct frames
           // [4, 6, 3, 2] convolved with kernel and kernel2 -> [2, 3, 4, 1].
           CatalogSpatialCase{
               .label = "bf16-paired-video-pair",
               .ref = MakeRef("conv.spatial", 1,
                              {P("in_channels", I(3)), P("kernel", I(2)), P("out_channels", I(4)),
                               P("paired", B(true)), P("stride", I(2))},
                              {{.role = "kernel", .tensor = "kernel"},
                               {.role = "bias", .tensor = "bias"},
                               {.role = "kernel2", .tensor = "kernel2"}}),
               .owner = SpatialOwner{0, {4, 6, 3, 2}},
               .inputs = {},
               .links = {},
               .tensors =
                   {BoundTensor{"kernel", ir::Dense(Encoding::kBF16, ir::ShapeOf({2, 2, 3, 4}))},
                    BoundTensor{"bias", ir::Dense(Encoding::kF32, ir::ShapeOf({4}))},
                    BoundTensor{"kernel2", ir::Dense(Encoding::kBF16, ir::ShapeOf({2, 2, 3, 4}))}},
           }},
  });

  // projection.spatial keeps the matrix in its source encoding and widens
  // only the small per-channel bias for the F32 add.
  recipes.push_back({
      .kind = "projection.spatial",
      .version = 1,
      .cases =
          {CatalogSpatialCase{
               .label = "f32-weight-f32-bias-plain",
               .ref = MakeRef(
                   "projection.spatial", 1,
                   {P("bias", B(true)), P("in_channels", I(3)), P("out_channels", I(5))},
                   {{.role = "weight", .tensor = "weight"}, {.role = "bias", .tensor = "bias"}}),
               .owner = SpatialOwner{0, {1, 2, 3, 1}},
               .tensors = {BoundTensor{"weight", ir::Dense(Encoding::kF32, ir::ShapeOf({3, 5}))},
                           BoundTensor{"bias", ir::Dense(Encoding::kF32, ir::ShapeOf({5}))}},
           },
           CatalogSpatialCase{
               .label = "bf16-weight-bf16-bias-silu",
               .ref = MakeRef(
                   "projection.spatial", 1,
                   {P("bias", B(true)), P("in_channels", I(3)), P("out_channels", I(5)),
                    P("silu", B(true))},
                   {{.role = "weight", .tensor = "weight"}, {.role = "bias", .tensor = "bias"}}),
               .owner = SpatialOwner{0, {1, 2, 3, 1}},
               .tensors = {BoundTensor{"weight", ir::Dense(Encoding::kBF16, ir::ShapeOf({3, 5}))},
                           BoundTensor{"bias", ir::Dense(Encoding::kBF16, ir::ShapeOf({5}))}},
           },
           CatalogSpatialCase{
               .label = "f32-weight-f16-bias-gelu",
               .ref = MakeRef(
                   "projection.spatial", 1,
                   {P("bias", B(true)), P("gelu", B(true)), P("in_channels", I(3)),
                    P("out_channels", I(5))},
                   {{.role = "weight", .tensor = "weight"}, {.role = "bias", .tensor = "bias"}}),
               .owner = SpatialOwner{0, {1, 2, 3, 1}},
               .tensors = {BoundTensor{"weight", ir::Dense(Encoding::kF32, ir::ShapeOf({3, 5}))},
                           BoundTensor{"bias", ir::Dense(Encoding::kF16, ir::ShapeOf({5}))}},
           }},
  });

  // 34. reshape.spatial v1
  recipes.push_back({
      .kind = "reshape.spatial",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32",
          .ref = MakeRef("reshape.spatial", 1, {P("height", I(2)), P("width", I(2))}),
          .owner = SpatialOwner{0, {1, 4, 2, 1}},
          .inputs = {},
          .links = {},
          .tensors = {},
      }},
  });

  // 35. residual.upsample v1
  recipes.push_back({
      .kind = "residual.upsample",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32",
          .ref = MakeRef("residual.upsample", 1, {P("factor_t", I(1))}),
          .owner = SpatialOwner{0, {4, 4, 2, 1}},
          .inputs = {SpatialInput{0, 0, {2, 2, 8, 1}}},
          .links = {SpatialLink{.input = 0, .auxiliary_port = 0}},
          .tensors = {},
      }},
  });

  // 35b. residual.downsample v1
  recipes.push_back({
      .kind = "residual.downsample",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32",
          .ref = MakeRef("residual.downsample", 1, {P("factor_t", I(1))}),
          .owner = SpatialOwner{0, {2, 2, 2, 1}},
          .inputs = {SpatialInput{0, 0, {4, 4, 2, 1}}},
          .links = {SpatialLink{.input = 0, .auxiliary_port = 0}},
          .tensors = {},
      }},
  });

  // 36. upsample.nearest v1
  recipes.push_back({
      .kind = "upsample.nearest",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32",
          .ref = MakeRef("upsample.nearest", 1, {P("factor", I(2))}),
          .owner = SpatialOwner{0, {2, 2, 2, 1}},
          .inputs = {},
          .links = {},
          .tensors = {},
      }},
  });

  recipes.push_back({
      .kind = "affine.scalar",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32",
          .ref = MakeRef("affine.scalar", 1, {P("bias", R(0.25)), P("scale", R(1.5))}),
          .owner = SpatialOwner{0, {2, 1, 2, 1}},
          .inputs = {},
          .links = {},
          .tensors = {},
      }},
  });

  recipes.push_back({
      .kind = "activation.elementwise",
      .version = 1,
      .cases =
          {
              CatalogSpatialCase{
                  .label = "silu",
                  .ref = MakeRef("activation.elementwise", 1, {P("activation", N("silu"))}),
                  .owner = SpatialOwner{0, {2, 1, 2, 1}},
                  .inputs = {},
                  .links = {},
                  .tensors = {},
              },
              CatalogSpatialCase{
                  .label = "hardtanh",
                  .ref = MakeRef("activation.elementwise", 1, {P("activation", N("hardtanh"))}),
                  .owner = SpatialOwner{0, {1, 2, 2, 1}},
                  .inputs = {},
                  .links = {},
                  .tensors = {},
              },
              CatalogSpatialCase{
                  .label = "gelu_erf",
                  .ref = MakeRef("activation.elementwise", 1, {P("activation", N("gelu_erf"))}),
                  .owner = SpatialOwner{0, {3, 1, 2, 1}},
                  .inputs = {},
                  .links = {},
                  .tensors = {},
              },
              CatalogSpatialCase{
                  .label = "tanh",
                  .ref = MakeRef("activation.elementwise", 1, {P("activation", N("tanh"))}),
                  .owner = SpatialOwner{0, {3, 1, 2, 1}},
                  .inputs = {},
                  .links = {},
                  .tensors = {},
              },
              CatalogSpatialCase{
                  .label = "sigmoid",
                  .ref = MakeRef("activation.elementwise", 1, {P("activation", N("sigmoid"))}),
                  .owner = SpatialOwner{0, {3, 1, 2, 1}},
                  .inputs = {},
                  .links = {},
                  .tensors = {},
              },
          },
  });
  recipes.push_back({
      .kind = "unpatchify.spatial",
      .version = 1,
      .cases =
          {
              CatalogSpatialCase{
                  .label = "2x2",
                  .ref = MakeRef("unpatchify.spatial", 1,
                                 {P("channels", I(2)), P("grid_h", I(2)), P("grid_w", I(2)),
                                  P("patch_h", I(2)), P("patch_w", I(2))}),
                  .owner = SpatialOwner{0, {1, 4, 8, 1}},
                  .inputs = {},
                  .links = {},
                  .tensors = {},
              },
          },
  });

  // The decision head's components (decision_head.cc): rows [w, n], their
  // per-request ports (indices, masks and pooling) from the case.
  {
    constexpr double kNo = -std::numeric_limits<double>::infinity();
    const auto general = [&](std::string_view kind, std::vector<Param> params,
                             std::initializer_list<std::string_view> roles, SpatialShape owner,
                             std::vector<SpatialInput> inputs, SpatialLink link,
                             std::vector<std::vector<double>> values, std::uint64_t free = 10) {
      auto ref = MakeRef(std::string(kind), 1, std::move(params), RoleBindings(roles));
      auto tensors = RoleTensors(ref, owner.width, free);
      recipes.push_back({.kind = kind,
                         .version = 1,
                         .cases = {CatalogSpatialCase{.label = "f32",
                                                      .ref = std::move(ref),
                                                      .owner = SpatialOwner{0, owner},
                                                      .inputs = std::move(inputs),
                                                      .links = {link},
                                                      .tensors = std::move(tensors),
                                                      .general = true,
                                                      .port_values = std::move(values)}}});
    };
    const auto port = [](std::uint16_t slot, SpatialShape shape, Encoding e = Encoding::kF32) {
      return SpatialInput{.owner = 0, .slot = slot, .shape = shape, .encoding = e};
    };
    // hidden 8, width 8, heads 2; T 5 rows, Q 2 questions, O 3 options, L 4 tokens, S 6.
    general("norm.layer", {P("width", I(8)), P("eps", R(1e-5))}, {"bias", "weight"}, {8, 5, 1, 1},
            {}, {.input = 0}, {});
    general("linear.rows", {P("in", I(8)), P("out", I(4)), P("bias", B(true))}, {"bias", "weight"},
            {8, 5, 1, 1}, {}, {.input = 0}, {});
    general("pool.matrix", {}, {}, {8, 5, 1, 1}, {port(0, {5, 6, 1, 1})},
            {.input = 0, .auxiliary_port = 0}, {});
    general("lookup.rows", {P("width", I(8))}, {"table"}, {1, 1, 1, 1},
            {port(0, {4, 1, 1, 1}, Encoding::kI32)}, {.input = 0, .input_port = 0}, {{3, 9, 0, 3}});
    general("lookup.add", {P("width", I(8))}, {"table"}, {8, 2, 1, 1},
            {port(0, {2, 1, 1, 1}, Encoding::kI32)}, {.input = 0, .auxiliary_port = 0}, {{2, 0}},
            3);
    // A codec's codes (slice P6a-1): codebook 1 of two, its rows normalized.
    general("lookup.codebook",
            {P("codebooks", I(2)), P("index", I(1)), P("entries", I(5)), P("dim", I(3)),
             P("normalized", B(true)), P("eps", R(0.5))},
            {"table", "usage"}, {1, 1, 1, 1}, {port(0, {2, 3, 1, 1}, Encoding::kI32)},
            {.input = 0, .input_port = 0}, {{0, 4, 1, 2, 3, 0}});
    // The code predictor's device choice (P6a-2h): block 1 of two of a
    // port's rows (greedy, then a forced code), and the chosen rows' table
    // rows. Sampled rows are left out: the reference (execution::SampleRow)
    // draws from the device's distribution, not its token for a key.
    {
      constexpr double kTopP = 1065353216;  // 1.0F's bits
      std::vector<double> rows;
      for (int r = 0; r < 6; ++r) {
        const double forced = r == 4 ? 2 : -1;
        rows.insert(rows.end(), {0, 0, kTopP, 0, 7, 0, 3, 0, 9, 0, forced, 0});
      }
      general("sample.rows", {P("block", I(1)), P("blocks", I(2))}, {}, {1, 3, 6, 1},
              {port(0, {12, 6, 1, 1}, Encoding::kI32)}, {.input = 0, .auxiliary_port = 0}, {rows});
      std::vector<double> chosen(24, 0.5);
      chosen[18] = 4;
      chosen[19] = 0;
      chosen[20] = 6;
      chosen[21] = chosen[22] = chosen[23] = 0;
      general("lookup.chosen", {P("channel", I(6)), P("entries", I(7)), P("dim", I(3))}, {"table"},
              {1, 1, 1, 1}, {port(0, {1, 3, 8, 1})}, {.input = 0, .input_port = 0}, {chosen});
    }
    general("decision.option_query", {P("hidden", I(8)), P("width", I(4))},
            {"context", "lexical", "question"}, {8, 6, 1, 1},
            {port(0, {8, 3, 1, 1}), port(1, {3, 1, 1, 1}, Encoding::kI32)},
            {.input = 0, .auxiliary_port = 0, .carry_port = 1}, {{}, {0, 1, 1}});
    general(
        "decision.cross_block",
        {P("width", I(8)), P("heads", I(2)), P("feedforward", I(16)), P("memory_norm", B(true))},
        {"qkv", "qkv_bias", "output", "output_bias", "query_norm", "query_norm_bias", "memory_norm",
         "memory_norm_bias", "ffn_norm", "ffn_norm_bias", "up", "up_bias", "down", "down_bias"},
        {8, 3, 1, 1}, {port(0, {8, 5, 1, 1}), port(1, {5, 1, 1, 1})},
        {.input = 0, .auxiliary_port = 0, .carry_port = 1}, {{}, {0, 0, 0, 0, kNo}});
    general(
        "decision.self_block", {P("width", I(8)), P("heads", I(2)), P("packed", B(false))},
        {"q", "q_bias", "k", "k_bias", "v", "v_bias", "output", "output_bias", "norm", "norm_bias"},
        {8, 3, 1, 1}, {port(0, {3, 1, 1, 1})}, {.input = 0, .carry_port = 0}, {{0, 0, kNo}});
    general("decision.summary", {P("hidden", I(8)), P("width", I(8))},
            {"global", "norm", "norm_bias", "question"}, {8, 3, 1, 1},
            {port(0, {8, 6, 1, 1}), port(1, {3, 2, 1, 1})},
            {.input = 0, .auxiliary_port = 0, .carry_port = 1}, {{}, {0, kNo, kNo, kNo, 0, 0}});
    general("decision.prior", {P("hidden", I(8))}, {"scale"}, {8, 3, 1, 1},
            {port(0, {8, 6, 1, 1}), port(1, {3, 1, 1, 1}, Encoding::kI32)},
            {.input = 0, .auxiliary_port = 0, .carry_port = 1}, {{}, {0, 1, 1}});
    general("decision.score", {P("width", I(8))},
            {"field_norm", "field_norm_bias", "option_norm", "option_norm_bias", "scale", "scorer",
             "scorer_bias", "scorer_out", "scorer_out_bias"},
            {8, 2, 1, 1}, {port(0, {8, 3, 1, 1}), port(1, {3, 1, 1, 1}, Encoding::kI32)},
            {.input = 0, .auxiliary_port = 0, .carry_port = 1}, {{}, {0, 1, 1}});
    general("decision.logits", {}, {"gate"}, {1, 3, 1, 1}, {port(0, {1, 3, 1, 1})},
            {.input = 0, .auxiliary_port = 0}, {});
    // Whisper KV-cache row scatter (WH-KV-SPEED): cache [dim, layers*max_pos, 2*heads, 1],
    // new_kv [T_new, 1, 2*heads*dim, 1], pos [T_new, layers, 1, 1] (I32).
    general("cache.kv_update", {P("heads", I(2)), P("layers", I(2)), P("layer", I(1))}, {},
            {4, 6, 4, 1}, {port(0, {2, 1, 16, 1}), port(1, {2, 2, 1, 1}, Encoding::kI32)},
            {.input = 0, .auxiliary_port = 0, .carry_port = 1}, {{}, {1, 4, 2, 5}});
  }
  // Vision towers (components/vision_blocks.cc, slice P3a).
  recipes.push_back({
      .kind = "image.input",
      .version = 1,
      .cases = {CatalogSpatialCase{
                    .label = "f32",
                    .ref = MakeRef("image.input", 1,
                                   {P("width", I(2)), P("height", I(3)), P("mean_r", R(0.5)),
                                    P("mean_g", R(-0.25)), P("mean_b", R(0.125)),
                                    P("std_r", R(0.5)), P("std_g", R(2.0)), P("std_b", R(0.25)),
                                    P("filter", N("bilinear")), P("pad", N("ceil"))}),
                    .owner = SpatialOwner{0, {1, 6, 3, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {},
                },
                CatalogSpatialCase{
                    .label = "dynamic-video-pair",
                    .ref = MakeRef(
                        "image.input", 1,
                        {P("width", I(4)), P("height", I(4)), P("mean_r", R(0.5)),
                         P("mean_g", R(-0.25)), P("mean_b", R(0.125)), P("std_r", R(0.5)),
                         P("std_g", R(2.0)), P("std_b", R(0.25)), P("filter", N("bicubic")),
                         P("pad", N("ceil")), P("align", I(2)), P("max_pixels", I(64))}),
                    .owner = SpatialOwner{0, {4, 6, 3, 2}},
                    .inputs = {},
                    .links = {},
                    .tensors = {},
                }},
  });
  recipes.push_back({
      .kind = "pool.average",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32",
          .ref = MakeRef("pool.average", 1, {P("kernel", I(2))}),
          .owner = SpatialOwner{0, {4, 2, 2, 1}},
          .inputs = {},
          .links = {},
          .tensors = {},
      }},
  });
  recipes.push_back({
      .kind = "window.spatial",
      .version = 1,
      .cases = {CatalogSpatialCase{
                    .label = "single",
                    .ref = MakeRef("window.spatial", 1, {P("heads", I(2)), P("window", I(4))}),
                    .owner = SpatialOwner{0, {4, 4, 12, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {},
                },
                CatalogSpatialCase{
                    .label = "multi-exact",
                    .ref = MakeRef("window.spatial", 1, {P("heads", I(2)), P("window", I(4))}),
                    .owner = SpatialOwner{0, {8, 8, 12, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {},
                },
                CatalogSpatialCase{
                    .label = "four-quadrant",
                    .ref = MakeRef("window.spatial", 1, {P("heads", I(2)), P("window", I(4))}),
                    .owner = SpatialOwner{0, {10, 10, 24, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {},
                }},
  });
  recipes.push_back({
      .kind = "embedding.position",
      .version = 1,
      .cases = {CatalogSpatialCase{
                    .label = "f32",
                    .ref = MakeRef("embedding.position", 1,
                                   {P("channels", I(2)), P("positions", I(4))},
                                   {{.role = "table", .tensor = "table"}}),
                    .owner = SpatialOwner{0, {2, 2, 2, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {{"table", ir::Dense(Encoding::kF32, ir::ShapeOf({2, 4}))}},
                },
                // A square table resized to the planes (Qwen3-VL's, slice P3b-1b), with
                // aligned and half-pixel corners, up and down in each axis.
                CatalogSpatialCase{
                    .label = "side-aligned",
                    .ref = MakeRef("embedding.position", 1,
                                   {P("channels", I(3)), P("positions", I(16)), P("side", I(4))},
                                   {{.role = "table", .tensor = "table"}}),
                    .owner = SpatialOwner{0, {7, 3, 3, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {{"table", ir::Dense(Encoding::kF32, ir::ShapeOf({3, 16}))}},
                },
                CatalogSpatialCase{
                    .label = "side-half-pixel",
                    .ref = MakeRef("embedding.position", 1,
                                   {P("channels", I(3)), P("corners", N("half_pixel")),
                                    P("positions", I(16)), P("side", I(4))},
                                   {{.role = "table", .tensor = "table"}}),
                    .owner = SpatialOwner{0, {3, 7, 3, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {{"table", ir::Dense(Encoding::kF32, ir::ShapeOf({3, 16}))}},
                }},
  });
  // Gemma 4's gemma4v tower (components/vision_blocks.cc, slice P3a-3).
  recipes.push_back({
      .kind = "rope.spatial",
      .version = 1,
      .cases = {CatalogSpatialCase{
                    .label = "f32",
                    .ref = MakeRef("rope.spatial", 1, {P("heads", I(2)), P("base", R(100.0))}),
                    .owner = SpatialOwner{0, {3, 2, 8, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {},
                },
                // Qwen3-VL's (slice P3b-1b): GGML's VISION sections over a fused Q, K, V.
                CatalogSpatialCase{
                    .label = "vision-qkv",
                    .ref = MakeRef("rope.spatial", 1,
                                   {P("heads", I(2)), P("base", R(10000.0)),
                                    P("layout", N("vision")), P("qkv", B(true))}),
                    .owner = SpatialOwner{0, {4, 3, 48, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {},
                },
                // A codec's frames (slice P6a-1): whole heads by the frame index.
                CatalogSpatialCase{
                    .label = "sequence",
                    .ref = MakeRef(
                        "rope.spatial", 1,
                        {P("heads", I(2)), P("base", R(10000.0)), P("layout", N("sequence"))}),
                    .owner = SpatialOwner{0, {5, 1, 16, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {},
                }},
  });
  // Qwen3-VL's 2 x 2 merge (slice P3b-1b), both orders, and a 3 x 3 one.
  recipes.push_back({
      .kind = "merge.spatial",
      .version = 1,
      .cases = {CatalogSpatialCase{
                    .label = "row",
                    .ref = MakeRef("merge.spatial", 1, {P("kernel", I(2))}),
                    .owner = SpatialOwner{0, {6, 4, 5, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {},
                },
                CatalogSpatialCase{
                    .label = "column",
                    .ref =
                        MakeRef("merge.spatial", 1, {P("kernel", I(2)), P("order", N("column"))}),
                    .owner = SpatialOwner{0, {6, 4, 5, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {},
                },
                CatalogSpatialCase{
                    .label = "column-3x3",
                    .ref =
                        MakeRef("merge.spatial", 1, {P("kernel", I(3)), P("order", N("column"))}),
                    .owner = SpatialOwner{0, {6, 9, 2, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {},
                }},
  });
  recipes.push_back({
      .kind = "glu.spatial",
      .version = 1,
      .cases = {CatalogSpatialCase{
                    .label = "gelu_tanh",
                    .ref = MakeRef("glu.spatial", 1, {P("activation", N("gelu_tanh"))}),
                    .owner = SpatialOwner{0, {2, 2, 2, 1}},
                    .inputs = {SpatialInput{0, 0, {2, 2, 2, 1}}},
                    .links = {SpatialLink{.input = 0, .auxiliary_port = 0}},
                    .tensors = {},
                },
                CatalogSpatialCase{
                    .label = "gelu_quick",
                    .ref = MakeRef("glu.spatial", 1, {P("activation", N("gelu_quick"))}),
                    .owner = SpatialOwner{0, {2, 2, 2, 1}},
                    .inputs = {SpatialInput{0, 0, {2, 2, 2, 1}}},
                    .links = {SpatialLink{.input = 0, .auxiliary_port = 0}},
                    .tensors = {},
                }},
  });
  recipes.push_back({
      .kind = "standardize.channel",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32",
          .ref =
              MakeRef("standardize.channel", 1, {P("channels", I(2))},
                      {{.role = "scale", .tensor = "scale"}, {.role = "shift", .tensor = "shift"}}),
          .owner = SpatialOwner{0, {2, 2, 2, 1}},
          .inputs = {},
          .links = {},
          .tensors = {{"scale", ir::Dense(Encoding::kF32, ir::ShapeOf({2}))},
                      {"shift", ir::Dense(Encoding::kF32, ir::ShapeOf({2}))}},
      }},
  });
  recipes.push_back({
      .kind = "token.spatial",
      .version = 1,
      .cases = {CatalogSpatialCase{
                    .label = "append",
                    .ref =
                        MakeRef("token.spatial", 1, {P("channels", I(2)), P("mode", N("append"))},
                                {{.role = "token", .tensor = "tok"}}),
                    .owner = SpatialOwner{0, {2, 2, 2, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {{"tok", ir::Dense(Encoding::kF32, ir::ShapeOf({2}))}},
                },
                CatalogSpatialCase{
                    .label = "prepend_multi",
                    .ref = MakeRef("token.spatial", 1,
                                   {P("channels", I(2)), P("count", I(3)), P("mode", N("prepend"))},
                                   {{.role = "token", .tensor = "tok"}}),
                    .owner = SpatialOwner{0, {2, 2, 2, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {{"tok", ir::Dense(Encoding::kF32, ir::ShapeOf({2, 3}))}},
                },
                CatalogSpatialCase{
                    .label = "row_break",
                    .ref = MakeRef("token.spatial", 1,
                                   {P("channels", I(2)), P("mode", N("row_break"))},
                                   {{.role = "token", .tensor = "tok"}}),
                    .owner = SpatialOwner{0, {2, 3, 2, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {{"tok", ir::Dense(Encoding::kF32, ir::ShapeOf({2}))}},
                }},
  });

  // Gemma 4's gemma4a audio tower (components/audio_blocks.cc, slice P4),
  // and the shared blocks' additions it uses.
  recipes.push_back({
      .kind = "audio.input",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32",
          .ref =
              MakeRef("audio.input", 1,
                      {P("bins", I(2)), P("rate", I(16000)), P("frame", I(320)), P("hop", I(160)),
                       P("fft", I(512)), P("min_hz", R(0.0)), P("max_hz", R(8000.0)),
                       P("mel_floor", R(1e-3)), P("window", I(480000)), P("max_frames", I(4))}),
          .owner = SpatialOwner{0, {2, 3, 1, 1}},
          .inputs = {},
          .links = {},
          .tensors = {},
      }},
  });
  recipes.push_back({
      .kind = "audio.chunk",
      .version = 1,
      .cases = {CatalogSpatialCase{
                    .label = "single",
                    .ref = MakeRef("audio.chunk", 1, {P("chunk_len", I(4))}),
                    .owner = SpatialOwner{0, {3, 3, 1, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {},
                },
                CatalogSpatialCase{
                    .label = "padded",
                    .ref = MakeRef("audio.chunk", 1, {P("chunk_len", I(4))}),
                    .owner = SpatialOwner{0, {3, 6, 1, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {},
                }},
  });
  recipes.push_back({
      .kind = "audio.unchunk",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32",
          .ref = MakeRef("audio.unchunk", 1, {P("chunk_len", I(4)), P("stride", I(2))}),
          .owner = SpatialOwner{0, {2, 2, 3, 2}},
          .inputs = {SpatialInput{0, 0, {3, 6, 1, 1}}},
          .links = {SpatialLink{.input = 0, .auxiliary_port = 0}},
          .tensors = {},
      }},
  });
  recipes.push_back({
      .kind = "embedding.sinusoid",
      .version = 1,
      .cases = {CatalogSpatialCase{
                    .label = "f32",
                    .ref = MakeRef("embedding.sinusoid", 1, {P("channels", I(4))}),
                    .owner = SpatialOwner{0, {5, 1, 4, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {},
                },
                CatalogSpatialCase{
                    .label = "periodic",
                    .ref =
                        MakeRef("embedding.sinusoid", 1, {P("channels", I(4)), P("period", I(3))}),
                    .owner = SpatialOwner{0, {5, 1, 4, 1}},
                    .inputs = {},
                    .links = {},
                    .tensors = {},
                }},
  });
  recipes.push_back({
      .kind = "fold.channels",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32",
          .ref = MakeRef("fold.channels", 1, {}),
          .owner = SpatialOwner{0, {3, 2, 2, 1}},
          .inputs = {},
          .links = {},
          .tensors = {},
      }},
  });
  recipes.push_back({
      .kind = "glu.halves",
      .version = 1,
      .cases =
          {
              CatalogSpatialCase{
                  .label = "sigmoid",
                  .ref = MakeRef("glu.halves", 1, {P("activation", N("sigmoid"))}),
                  .owner = SpatialOwner{0, {3, 1, 4, 1}},
                  .inputs = {},
                  .links = {},
                  .tensors = {},
              },
              CatalogSpatialCase{
                  .label = "silu",
                  .ref = MakeRef("glu.halves", 1, {P("activation", N("silu"))}),
                  .owner = SpatialOwner{0, {3, 1, 4, 1}},
                  .inputs = {},
                  .links = {},
                  .tensors = {},
              },
          },
  });
  recipes.push_back({
      .kind = "conv.depthwise",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32",
          .ref = MakeRef("conv.depthwise", 1, {P("channels", I(2)), P("kernel", I(3))},
                         {{.role = "kernel", .tensor = "dw"}}),
          .owner = SpatialOwner{0, {5, 1, 2, 1}},
          .inputs = {},
          .links = {},
          .tensors = {{"dw", ir::Dense(Encoding::kF32, ir::ShapeOf({3, 2}))}},
      }},
  });
  recipes.push_back({
      .kind = "attention.relative",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32",
          .ref = MakeRef(
              "attention.relative", 1,
              {P("channels", I(4)), P("heads", I(2)), P("window", I(2)), P("softcap", R(5.0)),
               P("query_scale", R(0.7)), P("key_scale", R(1.3)), P("timescale", R(100.0))},
              {{.role = "query_scale", .tensor = "pds"}, {.role = "relative", .tensor = "rel"}}),
          .owner = SpatialOwner{0, {4, 1, 12, 1}},
          .inputs = {},
          .links = {},
          .tensors = {{"pds", ir::Dense(Encoding::kF32, ir::ShapeOf({2}))},
                      {"rel", ir::Dense(Encoding::kF32, ir::ShapeOf({4, 4}))}},
      }},
  });
  // The audio codec decoders' blocks (slice P6a-1, codec_blocks.cc).
  const auto codec_case = [&](std::string_view kind, std::vector<Param> params,
                              std::vector<spec::WeightBinding> weights, SpatialShape owner,
                              std::vector<BoundTensor> tensors) {
    recipes.push_back(
        {.kind = kind,
         .version = 1,
         .cases = {CatalogSpatialCase{
             .label = "f32",
             .ref = MakeRef(std::string(kind), 1, std::move(params), std::move(weights)),
             .owner = SpatialOwner{0, owner},
             .inputs = {},
             .links = {},
             .tensors = std::move(tensors)}}});
  };
  const auto f32 = [](std::string name, std::initializer_list<std::uint64_t> ne) {
    return BoundTensor{std::move(name), ir::Dense(Encoding::kF32, ir::ShapeOf(ne))};
  };
  codec_case("conv.causal",
             {P("in_channels", I(4)), P("out_channels", I(2)), P("kernel", I(3)),
              P("dilation", I(2)), P("groups", I(2)), P("bias", B(true))},
             {{.role = "kernel", .tensor = "k"}, {.role = "bias", .tensor = "b"}}, {5, 1, 4, 1},
             {f32("k", {3, 2, 2}), f32("b", {2})});
  codec_case("conv.transpose",
             {P("in_channels", I(2)), P("out_channels", I(3)), P("kernel", I(4)), P("stride", I(2)),
              P("bias", B(true))},
             {{.role = "kernel", .tensor = "k"}, {.role = "bias", .tensor = "b"}}, {3, 1, 2, 1},
             {f32("k", {4, 3, 2}), f32("b", {3})});
  codec_case("snake.beta", {P("channels", I(2))},
             {{.role = "alpha", .tensor = "a"}, {.role = "beta", .tensor = "b"}}, {4, 1, 2, 1},
             {f32("a", {2}), f32("b", {2})});
  codec_case("scale.channel", {P("channels", I(2))}, {{.role = "scale", .tensor = "s"}},
             {3, 1, 2, 1}, {f32("s", {2})});
  codec_case("mask.causal", {P("window", I(2))}, {}, {4, 1, 2, 1}, {});
  recipes.push_back({
      .kind = "projection.spatial",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "clipped",
          .ref =
              MakeRef("projection.spatial", 1,
                      {P("in_channels", I(2)), P("out_channels", I(2)), P("input_min", R(-0.5)),
                       P("input_max", R(0.5)), P("output_min", R(-0.25)), P("output_max", R(0.25))},
                      {{.role = "weight", .tensor = "w"}}),
          .owner = SpatialOwner{0, {2, 2, 2, 1}},
          .inputs = {},
          .links = {},
          .tensors = {{"w", ir::Dense(Encoding::kF32, ir::ShapeOf({2, 2}))}},
      }},
  });

  recipes
      .push_back(
          {
              .kind = "conv.sequence",
              .version = 1,
              .cases =
                  {
                      CatalogSpatialCase{
                          .label = "f32",
                          .ref = MakeRef(
                              "conv.sequence", 1,
                              {P("in_channels", I(4)), P("out_channels", I(2)), P("kernel", I(3)),
                               P("stride", I(2)), P("padding", I(1)), P("bias", B(true))},
                              {{.role = "kernel", .tensor = "k"}, {.role = "bias", .tensor = "b"}}),
                          .owner = SpatialOwner{0, {6, 1, 4, 1}},
                          .inputs = {},
                          .links = {},
                          .tensors = {f32("k", {3, 4, 2}), f32("b", {2})},
                      },
                      CatalogSpatialCase{
                          .label = "reflect-dilated",
                          .ref = MakeRef(
                              "conv.sequence", 1,
                              {P("in_channels", I(3)), P("out_channels", I(2)), P("kernel", I(3)),
                               P("padding", I(2)), P("dilation", I(2)), P("bias", B(true)),
                               P("reflect", B(true))},
                              {{.role = "kernel", .tensor = "k"}, {.role = "bias", .tensor = "b"}}),
                          .owner = SpatialOwner{0, {6, 1, 3, 1}},
                          .inputs = {},
                          .links = {},
                          .tensors = {f32("k", {3, 3, 2}), f32("b", {2})},
                      },
                      CatalogSpatialCase{
                          .label = "pointwise-k1",
                          .ref = MakeRef("conv.sequence", 1,
                                         {P("in_channels", I(4)), P("out_channels", I(3)),
                                          P("kernel", I(1)), P("bias", B(true))},
                                         {{.role = "kernel", .tensor = "k"},
                                          {.role = "bias", .tensor = "b"}}),
                          .owner = SpatialOwner{0, {5, 1, 4, 1}},
                          .inputs = {},
                          .links = {},
                          .tensors = {f32("k", {1, 4, 3}), f32("b", {3})},
                      },
                      CatalogSpatialCase{
                          .label = "pointwise-k1-t1",
                          .ref = MakeRef("conv.sequence", 1,
                                         {P("in_channels", I(4)), P("out_channels", I(3)),
                                          P("kernel", I(1)), P("bias", B(true))},
                                         {{.role = "kernel", .tensor = "k"},
                                          {.role = "bias", .tensor = "b"}}),
                          .owner = SpatialOwner{0, {1, 1, 4, 1}},
                          .inputs = {},
                          .links = {},
                          .tensors = {f32("k", {1, 4, 3}), f32("b", {3})},
                      },
                  },
          });
  recipes.push_back({
      .kind = "pool.sequence",
      .version = 1,
      .cases =
          {
              CatalogSpatialCase{
                  .label = "mean",
                  .ref = MakeRef("pool.sequence", 1, {P("mode", N("mean"))}),
                  .owner = SpatialOwner{0, {5, 1, 3, 1}},
                  .inputs = {},
                  .links = {},
                  .tensors = {},
              },
              CatalogSpatialCase{
                  .label = "stats_concat",
                  .ref = MakeRef("pool.sequence", 1,
                                 {P("mode", N("stats_concat")), P("eps", R(1e-12))}),
                  .owner = SpatialOwner{0, {5, 1, 3, 1}},
                  .inputs = {},
                  .links = {},
                  .tensors = {},
              },
              CatalogSpatialCase{
                  .label = "attentive_stats",
                  .ref = MakeRef("pool.sequence", 1,
                                 {P("mode", N("attentive_stats")), P("eps", R(1e-12))}),
                  .owner = SpatialOwner{0, {5, 1, 3, 1}},
                  .inputs = {SpatialInput{0, 0, {5, 1, 3, 1}}},
                  .links = {SpatialLink{.input = 0, .auxiliary_port = 0}},
                  .tensors = {},
              },
          },
  });
  recipes.push_back({
      .kind = "mul.spatial",
      .version = 1,
      .cases =
          {
              CatalogSpatialCase{
                  .label = "same-shape",
                  .ref = MakeRef("mul.spatial", 1, {}),
                  .owner = SpatialOwner{0, {4, 1, 3, 1}},
                  .inputs = {SpatialInput{0, 0, {4, 1, 3, 1}}},
                  .links = {SpatialLink{.input = 0, .auxiliary_port = 0}},
                  .tensors = {},
              },
              CatalogSpatialCase{
                  .label = "broadcast",
                  .ref = MakeRef("mul.spatial", 1, {}),
                  .owner = SpatialOwner{0, {4, 1, 3, 1}},
                  .inputs = {SpatialInput{0, 0, {1, 1, 3, 1}}},
                  .links = {SpatialLink{.input = 0, .auxiliary_port = 0}},
                  .tensors = {},
              },
          },
  });
  recipes.push_back({
      .kind = "broadcast.sequence",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "style-to-seq",
          .ref = MakeRef("broadcast.sequence", 1, {}),
          .owner = SpatialOwner{0, {1, 1, 4, 1}},
          .inputs = {SpatialInput{0, 0, {5, 1, 3, 1}}},
          .links = {SpatialLink{.input = 0, .auxiliary_port = 0}},
          .tensors = {},
          .general = true,
      }},
  });
  recipes
      .push_back(
          {
              .kind = "lstm.sequence",
              .version = 1,
              .cases =
                  {
                      CatalogSpatialCase{
                          .label = "bidir-f32",
                          .ref = MakeRef("lstm.sequence", 1,
                                         {P("in_channels", I(6)), P("hidden", I(4)),
                                          P("bidirectional", B(true))},
                                         {{"weight_ih", "w_ih"},
                                          {"weight_hh", "w_hh"},
                                          {"bias_ih", "b_ih"},
                                          {"bias_hh", "b_hh"},
                                          {"weight_ih_reverse", "w_ih_r"},
                                          {"weight_hh_reverse", "w_hh_r"},
                                          {"bias_ih_reverse", "b_ih_r"},
                                          {"bias_hh_reverse", "b_hh_r"}}),
                          .owner = SpatialOwner{0, {5, 1, 6, 1}},
                          .tensors =
                              {BoundTensor{"w_ih", ir::Dense(Encoding::kF32, ir::ShapeOf({6, 16}))},
                               BoundTensor{"w_hh", ir::Dense(Encoding::kF32, ir::ShapeOf({4, 16}))},
                               BoundTensor{"b_ih", ir::Dense(Encoding::kF32, ir::ShapeOf({16}))},
                               BoundTensor{"b_hh", ir::Dense(Encoding::kF32, ir::ShapeOf({16}))},
                               BoundTensor{"w_ih_r",
                                           ir::Dense(Encoding::kF32, ir::ShapeOf({6, 16}))},
                               BoundTensor{"w_hh_r",
                                           ir::Dense(Encoding::kF32, ir::ShapeOf({4, 16}))},
                               BoundTensor{"b_ih_r", ir::Dense(Encoding::kF32, ir::ShapeOf({16}))},
                               BoundTensor{"b_hh_r", ir::Dense(Encoding::kF32, ir::ShapeOf({16}))}},
                          .general = true,
                      },
                  },
          });
  recipes
      .push_back(
          {
              .kind = "norm.adain",
              .version = 1,
              .cases =
                  {
                      CatalogSpatialCase{
                          .label = "instance",
                          .ref = MakeRef("norm.adain", 1,
                                         {P("channels", I(4)), P("style_dim", I(3)),
                                          P("mode", N("instance")), P("eps", R(1e-5))},
                                         {{"weight", "w"}, {"bias", "b"}}),
                          .owner = SpatialOwner{0, {6, 1, 4, 1}},
                          .inputs = {SpatialInput{0, 0, {1, 1, 3, 1}}},
                          .links = {SpatialLink{.input = 0, .auxiliary_port = 0}},
                          .tensors =
                              {BoundTensor{"w", ir::Dense(Encoding::kF32, ir::ShapeOf({3, 8}))},
                               BoundTensor{"b", ir::Dense(Encoding::kF32, ir::ShapeOf({8}))}},
                          .general = true,
                      },
                      CatalogSpatialCase{
                          .label = "layer",
                          .ref = MakeRef("norm.adain", 1,
                                         {P("channels", I(4)), P("style_dim", I(3)),
                                          P("mode", N("layer")), P("eps", R(1e-5))},
                                         {{"weight", "w"}, {"bias", "b"}}),
                          .owner = SpatialOwner{0, {6, 1, 4, 1}},
                          .inputs = {SpatialInput{0, 0, {1, 1, 3, 1}}},
                          .links = {SpatialLink{.input = 0, .auxiliary_port = 0}},
                          .tensors =
                              {BoundTensor{"w", ir::Dense(Encoding::kF32, ir::ShapeOf({3, 8}))},
                               BoundTensor{"b", ir::Dense(Encoding::kF32, ir::ShapeOf({8}))}},
                          .general = true,
                      },
                  },
          });
  recipes.push_back({
      .kind = "pad.sequence",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "reflect-left",
          .ref = MakeRef("pad.sequence", 1,
                         {P("left", I(1)), P("right", I(0)), P("mode", N("reflect"))}),
          .owner = SpatialOwner{0, {5, 1, 3, 1}},
          .general = true,
      }},
  });
  recipes.push_back({
      .kind = "snake.alpha",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32",
          .ref = MakeRef("snake.alpha", 1, {P("channels", I(4))}, {{"alpha", "a"}}),
          .owner = SpatialOwner{0, {5, 1, 4, 1}},
          .tensors = {BoundTensor{
              "a", format::TensorFormat{.encoding = Encoding::kF32,
                                        .layout = format::Layout::kDense,
                                        .shape = format::Shape{.ne = {1, 4, 1, 1}, .rank = 3}}}},
          .general = true,
      }},
  });
  recipes.push_back({
      .kind = "upsample.sequence",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "x2",
          .ref = MakeRef("upsample.sequence", 1, {P("factor", I(2))}),
          .owner = SpatialOwner{0, {4, 1, 3, 1}},
          .general = true,
      }},
  });
  {
    std::vector<float> win(8, 1.0F);
    auto c = ir::MakeIstftConstants(8, 2, win, 5);
    std::vector<double> packed;
    if (c) {
      packed.insert(packed.end(), c->basis.begin(), c->basis.end());
      packed.insert(packed.end(), c->overlap.begin(), c->overlap.end());
      packed.insert(packed.end(), c->envelope.begin(), c->envelope.end());
    }
    recipes.push_back({
        .kind = "signal.istft",
        .version = 1,
        .cases = {CatalogSpatialCase{
            .label = "exp-sin",
            .ref = MakeRef("signal.istft", 1,
                           {P("n_fft", I(8)), P("hop", I(2)), P("mode", N("exp_sin"))}),
            .owner = SpatialOwner{0, {5, 1, 10, 1}},
            .inputs = {SpatialInput{0, 0, {packed.size(), 1, 1, 1}}},
            .links = {SpatialLink{.input = 0, .auxiliary_port = 0}},
            .general = true,
            .port_values = {std::move(packed)},
        }},
    });
  }
  recipes.push_back({
      .kind = "slice.spatial",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "axis2-channels",
          .ref = MakeRef("slice.spatial", 1, {P("axis", I(2)), P("rows", I(2)), P("start", I(2))}),
          .owner = SpatialOwner{0, {4, 1, 6, 1}},
          .inputs = {},
          .links = {},
          .tensors = {},
      }},
  });
  recipes.push_back({
      .kind = "attention.cross",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "f32",
          .ref = MakeRef("attention.cross", 1, {P("heads", I(2)), P("kv_heads", I(2))}),
          .owner = SpatialOwner{0, {3, 1, 16, 1}},
          .inputs = {SpatialInput{0, 0, {5, 1, 32, 1}}},
          .links = {SpatialLink{.input = 0, .auxiliary_port = 0}},
          .tensors = {},
      }},
  });
  recipes.push_back({
      .kind = "gather.sequence",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "i32-index",
          .ref = MakeRef("gather.sequence", 1, {}),
          .owner = SpatialOwner{0, {4, 1, 3, 1}},
          .inputs = {SpatialInput{0, 0, {2, 1, 1, 1}, Encoding::kI32}},
          .links = {SpatialLink{.input = 0, .auxiliary_port = 0}},
          .tensors = {},
          .general = true,
          .port_values = {{1.0, 3.0}},
      }},
  });
  // P6b shared component option coverage:
  // - norm.rms per-head zero-centered (T5Gemma2 q_norm/k_norm)
  recipes.push_back({
      .kind = "norm.rms",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "per-head-zero-centered",
          .ref = MakeRef("norm.rms", 1,
                         {P("channels", I(16)), P("heads", I(2)), P("eps", R(1.0e-6)),
                          P("norm_zero_centered", B(true))},
                         {{"weight", "n.w"}}),
          .owner = SpatialOwner{0, {4, 1, 16, 1}},
          .inputs = {},
          .links = {},
          .tensors = {BoundTensor{"n.w", ir::Dense(Encoding::kF32, ir::ShapeOf({8}))}},
      }},
  });
  // - rope.spatial sequence layout with linear scale and Llama-3 scaling
  recipes.push_back({
      .kind = "rope.spatial",
      .version = 1,
      .cases = {CatalogSpatialCase{
                    .label = "sequence-linear-scale",
                    .ref = MakeRef("rope.spatial", 1,
                                   {P("heads", I(2)), P("base", R(1000000.0)),
                                    P("layout", N("sequence")), P("scale", R(0.125))}),
                    .owner = SpatialOwner{0, {5, 1, 16, 1}},
                },
                CatalogSpatialCase{
                    .label = "sequence-llama3-blocked",
                    .ref = MakeRef(
                        "rope.spatial", 1,
                        {P("heads", I(2)), P("base", R(500000.0)), P("layout", N("sequence")),
                         P("blocks", I(3)), P("llama3", B(true)), P("scale", R(0.03125)),
                         P("original_context", I(16)), P("low_freq_factor", R(0.001953125)),
                         P("high_freq_factor", R(0.0078125))}),
                    .owner = SpatialOwner{0, {1, 6, 16, 1}},
                }},
  });
  // - lookup.codebook with scale (T5Gemma2 scaled word embedding)
  recipes.push_back({
      .kind = "lookup.codebook",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "scaled",
          .ref = MakeRef("lookup.codebook", 1,
                         {P("codebooks", I(1)), P("index", I(0)), P("entries", I(12)),
                          P("dim", I(8)), P("scale", R(3.5))},
                         {{"table", "cb.t"}}),
          .owner = SpatialOwner{0, {1, 1, 1, 1}},
          .inputs = {SpatialInput{0, 0, {1, 4, 1, 1}, Encoding::kI32}},
          .links = {SpatialLink{.input = 0, .input_port = 0}},
          .tensors = {BoundTensor{"cb.t", ir::Dense(Encoding::kF32, ir::ShapeOf({8, 12}))}},
          .general = true,
          .port_values = {{0.0, 3.0, 7.0, 11.0}},
      }},
  });
  // - lookup.chosen with offset (Breeze packed codebook embedding table)
  recipes.push_back({
      .kind = "lookup.chosen",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "offset",
          .ref =
              MakeRef("lookup.chosen", 1,
                      {P("channel", I(6)), P("entries", I(18)), P("dim", I(4)), P("offset", I(6))},
                      {{"table", "ch.t"}}),
          .owner = SpatialOwner{0, {1, 1, 1, 1}},
          .inputs = {SpatialInput{0, 0, {1, 2, 8, 1}}},
          .links = {SpatialLink{.input = 0, .input_port = 0}},
          .tensors = {BoundTensor{"ch.t", ir::Dense(Encoding::kF32, ir::ShapeOf({4, 18}))}},
          .general = true,
          .port_values = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 5.0,
                           0.0, 0.0}},
      }},
  });
  // - mask.causal bidirectional sliding window (T5Gemma2)
  recipes.push_back({
      .kind = "mask.causal",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "bidirectional-window",
          .ref = MakeRef("mask.causal", 1, {P("window", I(4)), P("bidirectional", B(true))}),
          .owner = SpatialOwner{0, {7, 1, 4, 1}},
      }},
  });
  // - projection.spatial 3-D sliced transposed weight (Breeze codebooks_head)
  recipes.push_back({
      .kind = "projection.spatial",
      .version = 1,
      .cases = {CatalogSpatialCase{
          .label = "sliced-transposed",
          .ref = MakeRef("projection.spatial", 1,
                         {P("in_channels", I(6)), P("out_channels", I(5)), P("transposed", B(true)),
                          P("slices", I(3)), P("slice", I(1))},
                         {{"weight", "p.w"}}),
          .owner = SpatialOwner{0, {1, 3, 6, 1}},
          .tensors = {BoundTensor{"p.w", ir::Dense(Encoding::kF32, ir::ShapeOf({5, 6, 3}))}},
      }},
  });

  return recipes;
}

inline void RunCatalogTokenCpuCase(const CatalogTokenCase& tc) {
  auto in = MakeInstance(tc.ref, tc.stage, tc.site, 0, 1);
  ASSERT_TRUE(in.has_value()) << tc.ref.kind << ": " << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value()) << tc.ref.kind << ": " << shapes.error();

  std::mt19937 rng(77);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  RefIO io{.instance = &*in};
  io.weights.resize(in->def->roles.size());
  io.weight_shapes.resize(in->def->roles.size());
  std::vector<std::vector<std::byte>> encoded(in->def->roles.size());
  for (const RoleShape& r : *shapes) {
    const auto& f = tc.formats[r.role];
    std::vector<float> v(ir::Elements(f.shape));
    const bool norm = f.shape.rank == 1;
    const auto range = tc.ranges.find(r.role);
    for (float& x : v) {
      x = range != tc.ranges.end() ? range->second.first + (range->second.second * (1.0F + u(rng)))
          : norm                   ? 1.0F + (0.25F * u(rng))
                                   : 0.3F * u(rng);
    }
    const auto parts = format::PartsOf(f);
    ASSERT_TRUE(parts.has_value());
    encoded[r.role].resize((*parts)[0].bytes);
    if (f.encoding == Encoding::kI32) {
      io.weights[r.role].resize(v.size());
      for (std::size_t i = 0; i < v.size(); ++i) {
        const auto id = static_cast<std::int32_t>((i * 5) % 8);
        std::memcpy(encoded[r.role].data() + (i * 4), &id, 4);
        io.weights[r.role][i] = static_cast<float>(id);
      }
      io.weight_shapes[r.role] = f.shape;
      continue;
    }
    const std::uint64_t matrices = format::Matrices(f);
    const std::size_t per = v.size() / matrices;
    io.weights[r.role].resize(v.size());
    for (std::uint64_t m = 0; m < matrices; ++m) {
      ASSERT_TRUE(ref::EncodeRows(f, m, 0, std::span(v).subspan(m * per, per), encoded[r.role]));
    }
    const ref::PartView part{.role = format::PartRole::kData, .bytes = encoded[r.role]};
    for (std::uint64_t m = 0; m < matrices; ++m) {
      ASSERT_TRUE(ref::DecodeRows(f, std::span(&part, 1), m, 0,
                                  f.shape.ne[1] * f.shape.ne[2] / matrices,
                                  std::span(io.weights[r.role]).subspan(m * per, per)));
    }
    io.weight_shapes[r.role] = f.shape;
  }

  const model::StateContract contract =
      in->def->state != nullptr ? in->def->state(*in) : model::StateContract{};
  io.state_cells.assign(tc.cells.begin(), tc.cells.end());

  auto graph = BuildComponent(*in, tc.shape, tc.formats, tc.cells, tc.inputs);
  ASSERT_TRUE(graph.has_value()) << tc.ref.kind << " (" << tc.label << "): " << graph.error();
  auto exec = ref::Executor::Create(graph->step.graph);
  ASSERT_TRUE(exec.has_value()) << tc.ref.kind << " (" << tc.label << "): " << exec.error().detail;

  for (const RoleShape& r : *shapes) {
    const ir::TensorId leaf = graph->weights[r.role];
    if (!leaf.valid()) continue;
    const ref::PartView part{.role = format::PartRole::kData, .bytes = encoded[r.role]};
    ASSERT_TRUE(exec->Bind(leaf, std::span(&part, 1)));
  }

  std::map<std::uint8_t, std::vector<std::vector<double>>> ref_state;
  for (const StepState& st : graph->step.state) {
    const std::uint8_t slot = tc.shape.segments.at(st.ref.segment).slot;
    auto& start = ref_state[slot];
    if (start.empty()) start.resize(contract.tensors.size());
    std::vector<float> values(ir::Elements(graph->step.graph.tensor(st.tensor).shape()), 0.0F);
    if (tc.random_state) {
      for (float& x : values) x = 0.25F * u(rng);
    }
    ASSERT_TRUE(exec->BindValues(st.tensor, values));
    auto held = exec->Values(st.tensor);
    ASSERT_TRUE(held.has_value());
    start[st.ref.tensor].assign(held->begin(), held->end());
  }
  for (const planner::Segment& s : tc.shape.segments) {
    io.segments.push_back(
        {.rows = s.rows, .past = s.past, .read_cells = s.read_cells, .outputs = s.outputs});
    auto& st = ref_state[s.slot];
    if (st.empty()) st.resize(contract.tensors.size());
    io.state.push_back(st);
  }

  for (const StepInput& input : graph->step.inputs) {
    const auto random = [&](std::vector<double>& into, float scale) {
      std::vector<float> f(ir::Elements(graph->step.graph.tensor(input.tensor).shape()));
      for (float& x : f) x = scale * u(rng);
      EXPECT_TRUE(exec->BindValues(input.tensor, f));
      into.assign(f.begin(), f.end());
    };
    switch (input.kind) {
      case InputKind::kStream:
        random(io.stream, 1.0F);
        continue;
      case InputKind::kResidual:
        random(io.residual, 1.0F);
        continue;
      case InputKind::kCarry:
        random(input.tensor == graph->carry2_in ? io.carry2 : io.carry, 1.0F);
        continue;
      case InputKind::kSide:
        if (input.tensor == graph->image_mask_in) {
          const std::uint64_t n = ir::Elements(graph->step.graph.tensor(input.tensor).shape());
          std::vector<float> mask(static_cast<std::size_t>(n), 0.0F);
          for (std::size_t i = 0; i < mask.size(); ++i) mask[i] = (i % 2 == 1) ? 1.0F : 0.0F;
          ASSERT_TRUE(exec->BindValues(input.tensor, mask));
          io.image_mask.assign(mask.begin(), mask.end());
          continue;
        }
        random(io.side, 1.0F);
        continue;
      case InputKind::kFeatures:
        random(io.features, 1.0F);
        continue;
      case InputKind::kSideRows: {
        std::uniform_int_distribution<std::int64_t> pick(
            0, static_cast<std::int64_t>(tc.table_rows) - 1);
        std::vector<std::int64_t> rows(
            ir::Elements(graph->step.graph.tensor(input.tensor).shape()));
        for (auto& r : rows) r = pick(rng);
        ASSERT_TRUE(exec->BindInts(input.tensor, rows));
        io.side_rows = rows;
        continue;
      }
      default:
        break;
    }
    auto values = InputValues(input, tc.shape, tc.tokens);
    ASSERT_TRUE(values.has_value()) << values.error();
    ASSERT_TRUE(exec->BindInts(input.tensor, *values));
  }

  auto ran = exec->Run();
  ASSERT_TRUE(ran.has_value()) << tc.ref.kind << " (" << tc.label << "): " << ran.error().detail;

  io.tokens = tc.tokens;
  io.greedy = graph->step.greedy.valid();
  ASSERT_NE(in->def->reference, nullptr) << tc.ref.kind;
  auto r = in->def->reference(io);
  ASSERT_TRUE(r.has_value()) << tc.ref.kind << " (" << tc.label << "): " << r.error();

  const auto check = [&](ir::TensorId t, std::span<const double> want, std::string_view what) {
    if (!t.valid()) return;
    auto got = exec->Values(t);
    ASSERT_TRUE(got.has_value());
    EXPECT_LE(Gap(*got, want), tc.tolerance) << tc.ref.kind << " (" << tc.label << ") " << what;
  };
  if (graph->step.logits.valid()) {
    check(graph->step.logits, io.logits, "logits");
  } else if (tc.ref.kind == "side.hash") {
    auto got = exec->Ints(graph->stream_out);
    ASSERT_TRUE(got.has_value());
    EXPECT_EQ(*got, io.side_ids) << tc.ref.kind;
  } else {
    check(graph->stream_out, io.stream, "stream");
    check(graph->residual_out, io.residual, "residual");
    check(graph->carry_out, io.carry, "carry");
    check(graph->carry2_out, io.carry2, "carry2");
  }
  check(graph->step.features, io.features_out, "features");
  check(graph->step.confidence, io.confidence_out, "confidence");
  // A candidate selector's walk (its greedy tokens), against the reference's,
  // where the arithmetic is near exact (F32 weights: no argmax near ties).
  if (SelectorWalkChecked(tc) && graph->step.greedy.valid()) {
    auto got = exec->Ints(graph->step.greedy);
    ASSERT_TRUE(got.has_value());
    const std::vector<std::int64_t> want(io.tokens_out.begin(), io.tokens_out.end());
    EXPECT_EQ(*got, want) << tc.ref.kind << " (" << tc.label << ") selector walk";
  }
  for (const StepState& st : graph->step.state) {
    if (!st.written) continue;
    auto values = exec->Values(st.tensor);
    ASSERT_TRUE(values.has_value());
    EXPECT_LE(Gap(*values, io.state[st.ref.segment][st.ref.tensor]), tc.state_tolerance)
        << tc.ref.kind << " (" << tc.label << ") state " << st.ref.tensor;
  }
}

inline spec::ModelSpec MakeSingleSpatialSpec(const CatalogSpatialCase& sc) {
  spec::Stage stage{.name = "vae", .role = spec::StageRole::kVae, .artifact = 0};
  stage.stream.width = sc.owner.shape.channels;
  spec::Layer layer;
  layer.components.push_back(sc.ref);
  stage.layers.push_back(std::move(layer));
  spec::ModelSpec model{.pipeline = spec::PipelineKind::kImage, .stages = {std::move(stage)}};
  spec::Canonicalize(model);
  return model;
}

inline SpatialPayment UnboundedSpatialPayment() {
  return {[](std::uint64_t) { return true; }, [](std::uint64_t) {}};
}

// A general case's ports bound into `exec` (graph inputs 1.. in slot
// order), each its values as the reference reads them.
template <class Exec, class Rng>
std::vector<std::vector<double>> BindGeneralPorts(const CatalogSpatialCase& sc,
                                                  const ir::Graph& graph, Exec& exec, Rng& rng) {
  std::uniform_real_distribution<float> u(-0.6F, 0.6F);
  std::vector<std::vector<double>> out;
  for (std::size_t p = 0; p < sc.inputs.size(); ++p) {
    const auto id = graph.inputs()[1 + p];
    const auto count = static_cast<std::size_t>(ir::Elements(graph.tensor(id).shape()));
    std::vector<double> values = p < sc.port_values.size() && !sc.port_values[p].empty()
                                     ? sc.port_values[p]
                                     : std::vector<double>(count);
    if (p >= sc.port_values.size() || sc.port_values[p].empty())
      for (auto& v : values) v = u(rng);
    if (sc.inputs[p].encoding == Encoding::kI32) {
      std::vector<std::int64_t> ints(values.begin(), values.end());
      EXPECT_TRUE(exec.BindInts(id, ints));
    } else {
      std::vector<float> floats(values.begin(), values.end());
      EXPECT_TRUE(exec.BindValues(id, floats));
      values.assign(floats.begin(), floats.end());
    }
    out.push_back(std::move(values));
  }
  return out;
}
// Runs a general case's FP64 reference: weights by binding (`roles` by role
// index), input, auxiliary and carry per its one link.
inline std::expected<std::vector<double>, std::string> GeneralSpatialOracle(
    const CatalogSpatialCase& sc, const Instance& instance, std::span<const double> input,
    const std::vector<std::vector<double>>& ports, std::span<const std::span<const float>> roles) {
  std::vector<std::span<const float>> bound;
  for (const spec::WeightBinding& binding : instance.ref->weights) {
    const auto role = std::ranges::find(instance.def->roles, binding.role, &WeightRole::name);
    if (role == instance.def->roles.end()) return std::unexpected("unknown role");
    bound.push_back(roles[static_cast<std::size_t>(role - instance.def->roles.begin())]);
  }
  const SpatialLink link = sc.links.empty() ? SpatialLink{} : sc.links[0];
  SpatialRefIO io{.instance = instance, .shape = sc.owner.shape, .input = input};
  if (link.input_port) {
    io.input = ports[*link.input_port];
    io.shape = sc.inputs[*link.input_port].shape;
  }
  if (link.auxiliary_port) {
    io.auxiliary = ports[*link.auxiliary_port];
    io.auxiliary_shape = sc.inputs[*link.auxiliary_port].shape;
  }
  if (link.carry_port) {
    io.carry = ports[*link.carry_port];
    io.carry_shape = sc.inputs[*link.carry_port].shape;
  }
  io.weights = bound;
  if (auto r = RunSpatialReference(io); !r) return std::unexpected(r.error());
  return std::move(io.output);
}

inline void RunCatalogSpatialCpuCase(const CatalogSpatialCase& sc) {
  const spec::ModelSpec model = MakeSingleSpatialSpec(sc);
  const std::array<std::span<const BoundTensor>, 1> tables{sc.tensors};
  const std::array<SpatialOwner, 1> owners{sc.owner};
  auto graph = BuildSpatialStep(model, tables, owners, UnboundedSpatialPayment(),
                                {.links = sc.links, .inputs = sc.inputs});
  ASSERT_TRUE(graph.has_value()) << sc.ref.kind << " (" << sc.label << "): " << graph.error();

  auto exec = ref::Executor::Create(graph->graph());
  ASSERT_TRUE(exec.has_value()) << sc.ref.kind << " (" << sc.label << "): " << exec.error().detail;

  std::mt19937 rng(99);
  std::uniform_real_distribution<float> u(-0.6F, 0.6F);

  std::vector<std::vector<float>> weights(graph->weights().size());
  std::vector<std::span<const float>> roles(32);
  for (std::size_t i = 0; i < weights.size(); ++i) {
    const auto& w = graph->weights()[i];
    const auto count = ir::Elements(graph->graph().tensor(w.tensor).shape());
    weights[i].resize(static_cast<std::size_t>(count));
    for (float& x : weights[i]) {
      x = u(rng);
      if (sc.ref.kind == "denorm.batch" && w.ref.role == 1) x = std::fabs(x) + 0.05F;
    }
    ASSERT_TRUE(exec->BindValues(w.tensor, weights[i]));
    auto decoded_weights = exec->Values(w.tensor);
    ASSERT_TRUE(decoded_weights.has_value());
    weights[i].assign(decoded_weights->begin(), decoded_weights->end());
    roles.at(w.ref.role) = weights[i];
  }

  const auto in_count = ir::Elements(graph->graph().tensor(graph->graph().inputs()[0]).shape());
  std::vector<float> input_f(static_cast<std::size_t>(in_count));
  for (float& x : input_f) x = u(rng);
  ASSERT_TRUE(exec->BindValues(graph->graph().inputs()[0], input_f));
  std::vector<double> input_d(input_f.begin(), input_f.end());

  if (sc.general) {
    const auto ports = BindGeneralPorts(sc, graph->graph(), *exec, rng);
    auto ran = exec->Run();
    ASSERT_TRUE(ran.has_value()) << sc.ref.kind << " (" << sc.label << "): " << ran.error().detail;
    auto instances = InstancesOf(model, 0);
    ASSERT_TRUE(instances.has_value()) << instances.error();
    auto want = GeneralSpatialOracle(sc, instances->layers[0][0], input_d, ports, roles);
    ASSERT_TRUE(want.has_value()) << sc.ref.kind << " (" << sc.label << "): " << want.error();
    auto actual = exec->Values(graph->graph().outputs()[0]);
    ASSERT_TRUE(actual.has_value());
    EXPECT_LE(Gap(*actual, *want), sc.tolerance) << sc.ref.kind << " (" << sc.label << ")";
    return;
  }

  std::vector<double> aux_d;
  std::optional<SpatialShape> aux_shape;
  std::vector<double> carry_d;
  std::optional<SpatialShape> carry_shape;
  if (!sc.inputs.empty()) {
    ASSERT_GE(graph->graph().inputs().size(), 2U);
    const auto aux_id = graph->graph().inputs()[1];
    const auto aux_count = ir::Elements(graph->graph().tensor(aux_id).shape());
    std::vector<float> aux_f(static_cast<std::size_t>(aux_count), 0.0F);
    if (sc.ref.kind != "attention.spatial") {
      for (float& x : aux_f) x = u(rng);
    }
    ASSERT_TRUE(exec->BindValues(aux_id, aux_f));
    aux_d.assign(aux_f.begin(), aux_f.end());
    aux_shape = sc.inputs[0].shape;
  }
  if (sc.inputs.size() >= 2U) {
    ASSERT_GE(graph->graph().inputs().size(), 3U);
    const auto carry_id = graph->graph().inputs()[2];
    const auto carry_count = ir::Elements(graph->graph().tensor(carry_id).shape());
    std::vector<float> carry_f(static_cast<std::size_t>(carry_count), 0.0F);
    for (float& x : carry_f) x = u(rng);
    ASSERT_TRUE(exec->BindValues(carry_id, carry_f));
    carry_d.assign(carry_f.begin(), carry_f.end());
    carry_shape = sc.inputs[1].shape;
  }

  auto ran = exec->Run();
  ASSERT_TRUE(ran.has_value()) << sc.ref.kind << " (" << sc.label << "): " << ran.error().detail;

  auto instances = InstancesOf(model, 0);
  ASSERT_TRUE(instances.has_value()) << instances.error();
  const Instance& instance = instances->layers[0][0];
  ASSERT_NE(instance.def->spatial, nullptr);
  ASSERT_NE(instance.def->spatial->reference, nullptr);

  SpatialRefIO oracle{
      .instance = instance,
      .shape = sc.owner.shape,
      .input = input_d,
      .kernel = roles[0],
      .bias = roles[1],
      .output = {},
      .auxiliary = aux_d,
      .auxiliary_shape = aux_shape,
      .carry = carry_d,
      .carry_shape = carry_shape,
  };
  // Weights by role where the kernel and bias do not hold them all (a
  // paired convolution's second kernel).
  const bool by_role = sc.ref.kind == "projection.spatial" ||
                       (sc.ref.kind == "conv.spatial" && instance.params.Flag("paired"));
  if (by_role) {
    std::vector<std::span<const float>> bound_weights;
    bound_weights.reserve(instance.ref->weights.size());
    for (const spec::WeightBinding& binding : instance.ref->weights) {
      const auto role = std::ranges::find(instance.def->roles, binding.role, &WeightRole::name);
      ASSERT_NE(role, instance.def->roles.end());
      const auto role_index = static_cast<std::uint16_t>(role - instance.def->roles.begin());
      bound_weights.emplace_back(roles.at(role_index));
    }
    oracle.kernel = {};
    oracle.bias = {};
    oracle.weights = bound_weights;
    auto ref_st = RunSpatialReference(oracle);
    ASSERT_TRUE(ref_st.has_value()) << sc.ref.kind << " (" << sc.label << "): " << ref_st.error();
  } else {
    auto ref_st = RunSpatialReference(oracle);
    ASSERT_TRUE(ref_st.has_value()) << sc.ref.kind << " (" << sc.label << "): " << ref_st.error();
  }

  auto actual = exec->Values(graph->graph().outputs()[0]);
  ASSERT_TRUE(actual.has_value());
  EXPECT_LE(Gap(*actual, oracle.output), sc.tolerance) << sc.ref.kind << " (" << sc.label << ")";
}

}  // namespace llmp::components::test_catalog

#endif  // LLMP_TESTS_UNIT_COMPONENT_CATALOG_CASES_H_
