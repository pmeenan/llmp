// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Unit tests for slice WH (Whisper encoder-decoder audio transcription):
//   - Whisper log-mel front end (Slaney filterbank, power spectrum, log10,
//     dynamic range clamp & norm, WHCN [frames, 1, bins] layout);
//   - Shared components: conv.1d, attention.cross, gather.sequence, and
//     embedding.position with slice=true (IR emission + reference execution vs
//     FP64 analytical reference);
//   - WhisperEncoderMapping & WhisperDecoderMapping recipe expansion, spec
//     validation, PipelineStagesOf for two-stage speech encoder-decoder,
//     end-to-end synthetic tiny Whisper encoder + decoder graph execution, and
//     causal invariance across decoder padding tokens.

#include "spec/mappings/whisper.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include "chat/audio.h"
#include "components/component.h"
#include "components/defs.h"
#include "components/spatial.h"
#include "engine/adaptive_draft.h"
#include "execution/cross_history.h"
#include "execution/history_drafts.h"
#include "format/encoding.h"
#include "format/tensor_format.h"
#include "import/checkpoint.h"
#include "import/stage_recipe.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/reference/exec.h"
#include "runtime/whisper_spec.h"
#include "spec/mapping.h"
#include "spec/spec.h"
#include "spec/stored.h"

namespace llmp {
namespace {

using format::Encoding;

components::SpatialPayment UnlimitedPayment() {
  return {.charge = [](std::uint64_t) { return true; }, .release = [](std::uint64_t) {}};
}

format::TensorFormat DenseF32(std::initializer_list<std::uint64_t> ne) {
  return ir::Dense(Encoding::kF32, ir::ShapeOf(ne));
}

template <typename T>
std::vector<std::byte> AsBytes(std::span<const T> values) {
  const auto raw = std::as_bytes(values);
  return {raw.begin(), raw.end()};
}

std::vector<float> RunRefGraph(
    const components::SpatialGraph& sg, std::span<const std::span<const std::byte>> inputs,
    std::span<const std::pair<ir::WeightRef, std::vector<std::byte>>> weights) {
  const auto& g = sg.graph();
  auto ex = kernels::reference::Executor::Create(g);
  EXPECT_TRUE(ex.has_value()) << (ex ? "" : ex.error().detail);
  if (!ex) return {};
  const auto& in_ids = g.inputs();
  EXPECT_EQ(in_ids.size(), inputs.size());
  for (std::size_t i = 0; i < in_ids.size(); ++i) {
    const std::array parts{
        kernels::reference::PartView{.role = format::PartRole::kData, .bytes = inputs[i]}};
    auto ok = ex->Bind(in_ids[i], parts);
    EXPECT_TRUE(ok.has_value()) << (ok ? "" : ok.error().detail);
  }
  for (const auto& [ref, bytes] : weights) {
    for (std::uint32_t tid = 0; tid < g.tensor_count(); ++tid) {
      const auto& t = g.tensor(ir::TensorId{tid});
      if (t.role == ir::Role::kWeight && std::holds_alternative<ir::WeightRef>(t.binding) &&
          std::get<ir::WeightRef>(t.binding) == ref) {
        const std::array parts{
            kernels::reference::PartView{.role = format::PartRole::kData, .bytes = bytes}};
        auto ok = ex->Bind(ir::TensorId{tid}, parts);
        EXPECT_TRUE(ok.has_value()) << (ok ? "" : ok.error().detail);
      }
    }
  }
  auto ran = ex->Run();
  EXPECT_TRUE(ran.has_value()) << (ran ? "" : ran.error().detail);
  if (!ran) return {};
  auto vals = ex->Values(g.outputs().front());
  EXPECT_TRUE(vals.has_value()) << (vals ? "" : vals.error().detail);
  return vals ? std::move(*vals) : std::vector<float>{};
}

// ------------------------------------------------------------------ Log-Mel

TEST(WhisperTest, LogMelSilenceAndSine) {
  chat::MelSpec spec{
      .rate = 16000,
      .bins = 128,
      .frame = 400,
      .hop = 160,
      .fft = 400,
      .min_hz = 0.0,
      .max_hz = 8000.0,
      .mel_floor = 1e-10,
      .window = 480000,
      .style = chat::MelStyle::kWhisper,
  };
  ASSERT_TRUE(chat::ValidateMelSpec(spec).has_value());
  EXPECT_EQ(chat::MelFrames(16000, spec), 3000U);

  // Silence: every mel bin = 1e-10 -> log10 = -10.0 -> (-10 + 4) / 4 = -1.5.
  std::vector<float> silence(16000, 0.0F);
  auto silent_mel = chat::LogMelFeatures(silence, spec);
  ASSERT_TRUE(silent_mel.has_value()) << silent_mel.error();
  ASSERT_EQ(silent_mel->size(), 128U * 3000U);
  for (const float v : *silent_mel) {
    EXPECT_NEAR(v, -1.5F, 1e-5F);
  }

  // 440 Hz tone for 1 s: energy peaks in low-mid mel bins, far above 6 kHz bins.
  std::vector<float> tone(16000);
  for (std::size_t i = 0; i < tone.size(); ++i)
    tone[i] = 0.5F * std::sin(static_cast<float>(2.0 * std::numbers::pi * 440.0 *
                                                 static_cast<double>(i) / 16000.0));
  auto tone_mel = chat::LogMelFeatures(tone, spec);
  ASSERT_TRUE(tone_mel.has_value()) << tone_mel.error();
  ASSERT_EQ(tone_mel->size(), 128U * 3000U);
  float max_low = -1e9F;
  float max_high = -1e9F;
  for (std::size_t m = 5; m < 25; ++m) max_low = std::max(max_low, (*tone_mel)[(m * 3000) + 50]);
  for (std::size_t m = 100; m < 120; ++m)
    max_high = std::max(max_high, (*tone_mel)[(m * 3000) + 50]);
  EXPECT_GT(max_low, max_high + 0.5F);
}

// --------------------------------------------------------- Shared Components

TEST(WhisperTest, Conv1dMatchesReference) {
  const auto* def = components::Find("conv.sequence", 1);
  ASSERT_NE(def, nullptr);
  ASSERT_NE(def->spatial, nullptr);

  spec::ComponentRef ref{
      .kind = "conv.sequence",
      .version = 1,
      .params = {{.name = "bias", .value = true},
                 {.name = "in_channels", .value = std::int64_t{4}},
                 {.name = "kernel", .value = std::int64_t{3}},
                 {.name = "out_channels", .value = std::int64_t{6}},
                 {.name = "padding", .value = std::int64_t{1}},
                 {.name = "stride", .value = std::int64_t{2}}},
      .weights = {{.role = "bias", .tensor = "b"}, {.role = "kernel", .tensor = "k"}},
  };
  spec::ModelSpec model;
  model.pipeline = spec::PipelineKind::kImage;
  model.stages.push_back(spec::Stage{
      .name = "s",
      .role = spec::StageRole::kEncoder,
      .stream = {.streams = 1, .width = 4},
      .layers = {{.components = {ref}}},
  });
  const std::array bound{
      components::BoundTensor{.name = "k", .format = DenseF32({3, 4, 6})},
      components::BoundTensor{.name = "b", .format = DenseF32({6})},
  };
  const std::array tables{std::span<const components::BoundTensor>(bound)};
  const std::array owners{components::SpatialOwner{.owner = 0, .shape = {8, 1, 4, 1}}};
  auto sg = components::BuildSpatialStep(model, tables, owners, UnlimitedPayment(), {});
  ASSERT_TRUE(sg.has_value()) << sg.error();
  ASSERT_EQ(sg->outputs().size(), 1U);
  EXPECT_EQ(sg->outputs()[0].shape, (components::SpatialShape{4, 1, 6, 1}));

  std::vector<float> input(32);
  for (std::size_t i = 0; i < input.size(); ++i) input[i] = 0.1F * static_cast<float>((i % 7) - 3);
  std::vector<float> kernel(3 * 4 * 6);
  for (std::size_t i = 0; i < kernel.size(); ++i)
    kernel[i] = 0.05F * static_cast<float>((i % 11) - 5);
  std::vector<float> bias{0.1F, -0.2F, 0.3F, -0.4F, 0.5F, -0.6F};

  const auto in_bytes = AsBytes<float>(input);
  const std::array in_spans{std::span<const std::byte>(in_bytes)};
  std::vector<std::pair<ir::WeightRef, std::vector<std::byte>>> w_spans;
  for (const auto& sw : sg->weights()) {
    if (sw.parts[0].first == "k") w_spans.emplace_back(sw.ref, AsBytes<float>(kernel));
    if (sw.parts[0].first == "b") w_spans.emplace_back(sw.ref, AsBytes<float>(bias));
  }
  const auto got = RunRefGraph(*sg, in_spans, w_spans);
  ASSERT_EQ(got.size(), 4U * 6U);

  auto params = components::Params::Of(def->params, ref);
  ASSERT_TRUE(params.has_value());
  components::Instance inst{
      .def = def, .ref = &ref, .params = *params, .stage = {}, .site = components::Site::kLayer};
  std::vector<double> in_d(input.begin(), input.end());
  const std::array w_ref{std::span<const float>(bias), std::span<const float>(kernel)};
  components::SpatialRefIO io{
      .instance = inst, .shape = {8, 1, 4, 1}, .input = in_d, .weights = w_ref};
  ASSERT_TRUE(def->spatial->reference(io).has_value());
  ASSERT_EQ(io.output.size(), got.size());
  for (std::size_t i = 0; i < got.size(); ++i) {
    EXPECT_NEAR(got[i], static_cast<float>(io.output[i]), 1e-5F) << "index " << i;
  }
}

TEST(WhisperTest, AttentionCrossMatchesReference) {
  const auto* def = components::Find("attention.cross", 1);
  ASSERT_NE(def, nullptr);
  ASSERT_NE(def->spatial, nullptr);

  spec::ComponentRef ref{
      .kind = "attention.cross",
      .version = 1,
      .params = {{.name = "heads", .value = std::int64_t{4}}},
  };
  spec::ModelSpec model;
  model.pipeline = spec::PipelineKind::kImage;
  model.stages.push_back(spec::Stage{
      .name = "s",
      .role = spec::StageRole::kEncoder,
      .stream = {.streams = 1, .width = 16},
      .layers = {{.components = {ref}}},
      .links = {{.input = 0, .auxiliary_port = 0}},
  });
  const std::array<std::span<const components::BoundTensor>, 1> tables{{}};
  const std::array owners{components::SpatialOwner{.owner = 0, .shape = {3, 1, 16, 1}}};
  const std::array ports{components::SpatialInput{
      .owner = 0, .slot = 0, .shape = {5, 1, 32, 1}, .encoding = Encoding::kF32}};
  auto sg = components::BuildSpatialStep(model, tables, owners, UnlimitedPayment(),
                                         {.links = model.stages[0].links, .inputs = ports});
  ASSERT_TRUE(sg.has_value()) << sg.error();
  EXPECT_EQ(sg->outputs()[0].shape, (components::SpatialShape{3, 1, 16, 1}));

  std::vector<float> q(3 * 16);
  for (std::size_t i = 0; i < q.size(); ++i) q[i] = 0.1F * static_cast<float>((i % 9) - 4);
  std::vector<float> kv(5 * 32);
  for (std::size_t i = 0; i < kv.size(); ++i) kv[i] = 0.08F * static_cast<float>((i % 13) - 6);

  const auto q_bytes = AsBytes<float>(q);
  const auto kv_bytes = AsBytes<float>(kv);
  const std::array in_spans{std::span<const std::byte>(q_bytes),
                            std::span<const std::byte>(kv_bytes)};
  const auto got = RunRefGraph(*sg, in_spans, {});
  ASSERT_EQ(got.size(), q.size());

  auto params = components::Params::Of(def->params, ref);
  ASSERT_TRUE(params.has_value());
  components::Instance inst{
      .def = def, .ref = &ref, .params = *params, .stage = {}, .site = components::Site::kLayer};
  std::vector<double> q_d(q.begin(), q.end());
  std::vector<double> kv_d(kv.begin(), kv.end());
  components::SpatialRefIO io{.instance = inst,
                              .shape = {3, 1, 16, 1},
                              .input = q_d,
                              .auxiliary = kv_d,
                              .auxiliary_shape = components::SpatialShape{5, 1, 32, 1}};
  ASSERT_TRUE(def->spatial->reference(io).has_value());
  ASSERT_EQ(io.output.size(), got.size());
  for (std::size_t i = 0; i < got.size(); ++i) {
    EXPECT_NEAR(got[i], static_cast<float>(io.output[i]), 1e-5F) << "index " << i;
  }
}

TEST(WhisperTest, GatherSequenceAndSlicedPosition) {
  // 1. gather.sequence
  {
    const auto* def = components::Find("gather.sequence", 1);
    ASSERT_NE(def, nullptr);
    spec::ComponentRef ref{.kind = "gather.sequence", .version = 1};
    spec::ModelSpec model;
    model.pipeline = spec::PipelineKind::kImage;
    model.stages.push_back(spec::Stage{
        .name = "s",
        .role = spec::StageRole::kEncoder,
        .stream = {.streams = 1, .width = 4},
        .layers = {{.components = {ref}}},
        .links = {{.input = 0, .auxiliary_port = 0}},
    });
    const std::array<std::span<const components::BoundTensor>, 1> tables{{}};
    const std::array owners{components::SpatialOwner{.owner = 0, .shape = {5, 1, 4, 1}}};
    const std::array ports{components::SpatialInput{
        .owner = 0, .slot = 0, .shape = {1, 1, 1, 1}, .encoding = Encoding::kI32}};
    auto sg = components::BuildSpatialStep(model, tables, owners, UnlimitedPayment(),
                                           {.links = model.stages[0].links, .inputs = ports});
    ASSERT_TRUE(sg.has_value()) << sg.error();
    EXPECT_EQ(sg->outputs()[0].shape, (components::SpatialShape{1, 1, 4, 1}));

    std::vector<float> seq(5 * 4);
    for (std::size_t c = 0; c < 4; ++c)
      for (std::size_t t = 0; t < 5; ++t) seq[(c * 5) + t] = static_cast<float>((c * 10) + t);
    const std::array<std::int32_t, 1> idx{3};
    const auto seq_b = AsBytes<float>(seq);
    const auto idx_b = AsBytes<std::int32_t>(idx);
    const std::array in_spans{std::span<const std::byte>(seq_b), std::span<const std::byte>(idx_b)};
    const auto got = RunRefGraph(*sg, in_spans, {});
    ASSERT_EQ(got.size(), 4U);
    EXPECT_FLOAT_EQ(got[0], 3.0F);
    EXPECT_FLOAT_EQ(got[1], 13.0F);
    EXPECT_FLOAT_EQ(got[2], 23.0F);
    EXPECT_FLOAT_EQ(got[3], 33.0F);
  }

  // 2. embedding.position with slice=true
  {
    spec::ComponentRef ref{
        .kind = "embedding.position",
        .version = 1,
        .params = {{.name = "channels", .value = std::int64_t{4}},
                   {.name = "positions", .value = std::int64_t{8}},
                   {.name = "slice", .value = true}},
        .weights = {{.role = "table", .tensor = "pos"}},
    };
    spec::ModelSpec model;
    model.pipeline = spec::PipelineKind::kImage;
    model.stages.push_back(spec::Stage{
        .name = "s",
        .role = spec::StageRole::kEncoder,
        .stream = {.streams = 1, .width = 4},
        .layers = {{.components = {ref}}},
    });
    const std::array bound{components::BoundTensor{.name = "pos", .format = DenseF32({4, 8})}};
    const std::array tables{std::span<const components::BoundTensor>(bound)};
    const std::array owners{components::SpatialOwner{.owner = 0, .shape = {3, 1, 4, 1}}};
    auto sg = components::BuildSpatialStep(model, tables, owners, UnlimitedPayment(), {});
    ASSERT_TRUE(sg.has_value()) << sg.error();

    std::vector<float> in(3 * 4, 1.0F);
    std::vector<float> tbl(4 * 8);
    for (std::size_t p = 0; p < 8; ++p)
      for (std::size_t c = 0; c < 4; ++c) tbl[(p * 4) + c] = static_cast<float>((p * 10) + c);
    const auto in_b = AsBytes<float>(in);
    const std::array in_spans{std::span<const std::byte>(in_b)};
    const std::array w_spans{std::pair{sg->weights()[0].ref, AsBytes<float>(tbl)}};
    const auto got = RunRefGraph(*sg, in_spans, w_spans);
    ASSERT_EQ(got.size(), 3U * 4U);
    for (std::size_t c = 0; c < 4; ++c)
      for (std::size_t p = 0; p < 3; ++p)
        EXPECT_FLOAT_EQ(got[(c * 3) + p], 1.0F + static_cast<float>((p * 10) + c));
  }
}

// ----------------------------------------- Whisper Mapping & End-to-End Graph

TEST(WhisperTest, TinyEncoderDecoderMappingAndCausalInvariance) {
  constexpr std::int64_t kD = 16;
  constexpr std::int64_t kFfn = 32;
  constexpr std::int64_t kHeads = 4;
  constexpr std::int64_t kEncL = 2;
  constexpr std::int64_t kDecL = 2;
  constexpr std::int64_t kMel = 8;
  constexpr std::int64_t kMaxSrc = 6;
  constexpr std::int64_t kMaxTgt = 20;  // >= decoder recipe's initial 16 tokens
  constexpr std::int64_t kVocab = 32;

  std::vector<import::MetaEntry> meta{
      {.key = "d_model", .value = kD},
      {.key = "encoder_layers", .value = kEncL},
      {.key = "decoder_layers", .value = kDecL},
      {.key = "encoder_attention_heads", .value = kHeads},
      {.key = "decoder_attention_heads", .value = kHeads},
      {.key = "encoder_ffn_dim", .value = kFfn},
      {.key = "decoder_ffn_dim", .value = kFfn},
      {.key = "num_mel_bins", .value = kMel},
      {.key = "max_source_positions", .value = kMaxSrc},
      {.key = "max_target_positions", .value = kMaxTgt},
      {.key = "vocab_size", .value = kVocab},
      {.key = "activation_function", .value = std::string("gelu")},
      {.key = "scale_embedding", .value = false},
  };

  std::vector<import::Tensor> src_tensors;
  std::vector<components::BoundTensor> bound_tensors;
  auto add_t = [&](std::string name, std::initializer_list<std::uint64_t> ne_innermost) {
    const auto fmt = DenseF32(ne_innermost);
    src_tensors.push_back({.name = name, .format = fmt});
    bound_tensors.push_back({.name = std::move(name), .format = fmt});
  };

  // Encoder tensors (innermost-first).
  add_t("model.encoder.conv1.weight", {3, kMel, kD});
  add_t("model.encoder.conv1.bias", {kD});
  add_t("model.encoder.conv2.weight", {3, kD, kD});
  add_t("model.encoder.conv2.bias", {kD});
  add_t("model.encoder.embed_positions.weight", {kD, kMaxSrc});
  for (int i = 0; i < kEncL; ++i) {
    const std::string p = "model.encoder.layers." + std::to_string(i) + ".";
    add_t(p + "self_attn_layer_norm.weight", {kD});
    add_t(p + "self_attn_layer_norm.bias", {kD});
    add_t(p + "self_attn.q_proj.weight", {kD, kD});
    add_t(p + "self_attn.q_proj.bias", {kD});
    add_t(p + "self_attn.k_proj.weight", {kD, kD});
    add_t(p + "self_attn.v_proj.weight", {kD, kD});
    add_t(p + "self_attn.v_proj.bias", {kD});
    add_t(p + "self_attn.out_proj.weight", {kD, kD});
    add_t(p + "self_attn.out_proj.bias", {kD});
    add_t(p + "final_layer_norm.weight", {kD});
    add_t(p + "final_layer_norm.bias", {kD});
    add_t(p + "fc1.weight", {kD, kFfn});
    add_t(p + "fc1.bias", {kFfn});
    add_t(p + "fc2.weight", {kFfn, kD});
    add_t(p + "fc2.bias", {kD});
  }
  add_t("model.encoder.layer_norm.weight", {kD});
  add_t("model.encoder.layer_norm.bias", {kD});

  // Decoder tensors (innermost-first).
  add_t("model.decoder.embed_tokens.weight", {kD, kVocab});
  add_t("model.decoder.embed_positions.weight", {kD, kMaxTgt});
  for (int i = 0; i < kDecL; ++i) {
    const std::string p = "model.decoder.layers." + std::to_string(i) + ".";
    add_t(p + "self_attn_layer_norm.weight", {kD});
    add_t(p + "self_attn_layer_norm.bias", {kD});
    add_t(p + "self_attn.q_proj.weight", {kD, kD});
    add_t(p + "self_attn.q_proj.bias", {kD});
    add_t(p + "self_attn.k_proj.weight", {kD, kD});
    add_t(p + "self_attn.v_proj.weight", {kD, kD});
    add_t(p + "self_attn.v_proj.bias", {kD});
    add_t(p + "self_attn.out_proj.weight", {kD, kD});
    add_t(p + "self_attn.out_proj.bias", {kD});
    add_t(p + "encoder_attn_layer_norm.weight", {kD});
    add_t(p + "encoder_attn_layer_norm.bias", {kD});
    add_t(p + "encoder_attn.q_proj.weight", {kD, kD});
    add_t(p + "encoder_attn.q_proj.bias", {kD});
    add_t(p + "encoder_attn.k_proj.weight", {kD, kD});
    add_t(p + "encoder_attn.v_proj.weight", {kD, kD});
    add_t(p + "encoder_attn.v_proj.bias", {kD});
    add_t(p + "encoder_attn.out_proj.weight", {kD, kD});
    add_t(p + "encoder_attn.out_proj.bias", {kD});
    add_t(p + "final_layer_norm.weight", {kD});
    add_t(p + "final_layer_norm.bias", {kD});
    add_t(p + "fc1.weight", {kD, kFfn});
    add_t(p + "fc1.bias", {kFfn});
    add_t(p + "fc2.weight", {kFfn, kD});
    add_t(p + "fc2.bias", {kD});
  }
  add_t("model.decoder.layer_norm.weight", {kD});
  add_t("model.decoder.layer_norm.bias", {kD});

  const auto& enc_map = spec::mappings::WhisperEncoderMapping();
  const auto& ckv_map = spec::mappings::WhisperCrossKvMapping();
  const auto& dec_map = spec::mappings::WhisperDecoderMapping();
  ASSERT_NE(enc_map.stage_recipe, nullptr);
  ASSERT_NE(ckv_map.stage_recipe, nullptr);
  ASSERT_NE(dec_map.stage_recipe, nullptr);

  const spec::ModelSpec empty_family{.pipeline = spec::PipelineKind::kImage};
  constexpr std::uint64_t kBudget = std::uint64_t{64} << 20U;
  auto enc_exp = import::ExpandStageRecipe(*enc_map.stage_recipe, empty_family, kBudget, meta,
                                           src_tensors, "safetensors");
  ASSERT_TRUE(enc_exp.has_value()) << enc_exp.error();
  auto ckv_exp = import::ExpandStageRecipe(*ckv_map.stage_recipe, empty_family, kBudget, meta,
                                           src_tensors, "safetensors");
  ASSERT_TRUE(ckv_exp.has_value()) << ckv_exp.error();
  auto dec_exp = import::ExpandStageRecipe(*dec_map.stage_recipe, empty_family, kBudget, meta,
                                           src_tensors, "safetensors");
  ASSERT_TRUE(dec_exp.has_value()) << dec_exp.error();

  // Validate 3-stage kSpeech composition in PipelineStagesOf.
  spec::ModelSpec composed{.pipeline = spec::PipelineKind::kSpeech,
                           .stages = {enc_exp->stage, ckv_exp->stage, dec_exp->stage}};
  composed.stages[0].artifact = 2;
  composed.stages[1].artifact = 0;
  composed.stages[2].artifact = 1;
  spec::Canonicalize(composed);
  ASSERT_TRUE(spec::Validate(composed).has_value());
  auto pipe = spec::PipelineStagesOf(composed);
  ASSERT_TRUE(pipe.has_value()) << pipe.error();
  EXPECT_FALSE(pipe->token.has_value());
  ASSERT_EQ(pipe->typed.size(), 3U);
  EXPECT_EQ(pipe->edges[0].kind, spec::PipelineEdgeKind::kRequest);
  EXPECT_EQ(pipe->edges[1].kind, spec::PipelineEdgeKind::kRequest);
  EXPECT_EQ(pipe->edges[2].kind, spec::PipelineEdgeKind::kRequest);

  // Build and execute the tiny Whisper Encoder + Cross-KV graphs on CPU reference.
  spec::ModelSpec enc_model{.pipeline = spec::PipelineKind::kImage, .stages = {enc_exp->stage}};
  const std::array enc_tables{std::span<const components::BoundTensor>(bound_tensors)};
  const std::array enc_owners{
      components::SpatialOwner{.owner = 0, .shape = {2 * kMaxSrc, 1, kMel, 1}}};
  auto enc_sg = components::BuildSpatialStep(enc_model, enc_tables, enc_owners, UnlimitedPayment(),
                                             {.links = enc_exp->stage.links});
  ASSERT_TRUE(enc_sg.has_value()) << enc_sg.error();
  EXPECT_EQ(enc_sg->outputs()[0].shape, (components::SpatialShape{kMaxSrc, 1, kD, 1}));

  auto make_weights = [&](const components::SpatialGraph& sg) {
    std::vector<std::pair<ir::WeightRef, std::vector<std::byte>>> out;
    for (std::size_t wi = 0; wi < sg.weights().size(); ++wi) {
      const auto& sw = sg.weights()[wi];
      const auto found =
          std::ranges::find(bound_tensors, sw.parts[0].first, &components::BoundTensor::name);
      EXPECT_NE(found, bound_tensors.end());
      const std::size_t elems =
          static_cast<std::size_t>(found->format.shape.ne[0] * found->format.shape.ne[1] *
                                   found->format.shape.ne[2] * found->format.shape.ne[3]);
      std::vector<float> vals(elems);
      for (std::size_t i = 0; i < elems; ++i)
        vals[i] = 0.02F * static_cast<float>(static_cast<int>((i + wi) % 13) - 6);
      out.emplace_back(sw.ref, AsBytes<float>(vals));
    }
    return out;
  };
  std::vector<float> mel_in(2 * kMaxSrc * kMel, 0.25F);
  const auto mel_b = AsBytes<float>(mel_in);
  const std::array enc_ins{std::span<const std::byte>(mel_b)};
  const auto enc_w = make_weights(*enc_sg);
  const auto enc_out = RunRefGraph(*enc_sg, enc_ins, enc_w);
  ASSERT_EQ(enc_out.size(), static_cast<std::size_t>(kMaxSrc * kD));
  for (const float v : enc_out) EXPECT_TRUE(std::isfinite(v));

  spec::ModelSpec ckv_model{.pipeline = spec::PipelineKind::kImage, .stages = {ckv_exp->stage}};
  const std::array ckv_owners{components::SpatialOwner{.owner = 0, .shape = {kMaxSrc, 1, kD, 1}}};
  auto ckv_sg = components::BuildSpatialStep(ckv_model, enc_tables, ckv_owners, UnlimitedPayment(),
                                             {.links = ckv_exp->stage.links});
  ASSERT_TRUE(ckv_sg.has_value()) << ckv_sg.error();
  constexpr std::uint64_t kAllCrossCh = static_cast<std::uint64_t>(2 * kD * kDecL);
  EXPECT_EQ(ckv_sg->outputs()[0].shape, (components::SpatialShape{kMaxSrc, 1, kAllCrossCh, 1}));
  const auto enc_out_b = AsBytes<float>(enc_out);
  const std::array ckv_ins{std::span<const std::byte>(enc_out_b)};
  const auto ckv_w = make_weights(*ckv_sg);
  const auto cross_kv = RunRefGraph(*ckv_sg, ckv_ins, ckv_w);
  ASSERT_EQ(cross_kv.size(), static_cast<std::size_t>(kMaxSrc * kAllCrossCh));

  // Helper to run multi-output SpatialGraph on CPU reference executor.
  auto run_dec = [&](const components::SpatialGraph& sg,
                     std::span<const std::span<const std::byte>> inputs,
                     std::span<const std::pair<ir::WeightRef, std::vector<std::byte>>> weights)
      -> std::pair<std::vector<float>, std::vector<float>> {
    const auto& g = sg.graph();
    auto ex = kernels::reference::Executor::Create(g);
    EXPECT_TRUE(ex.has_value()) << (ex ? "" : ex.error().detail);
    if (!ex) return {};
    for (std::size_t i = 0; i < g.inputs().size(); ++i) {
      const std::array parts{
          kernels::reference::PartView{.role = format::PartRole::kData, .bytes = inputs[i]}};
      auto ok = ex->Bind(g.inputs()[i], parts);
      EXPECT_TRUE(ok.has_value()) << (ok ? "" : ok.error().detail);
    }
    for (const auto& [ref, bytes] : weights) {
      for (std::uint32_t tid = 0; tid < g.tensor_count(); ++tid) {
        const auto& t = g.tensor(ir::TensorId{tid});
        if (t.role == ir::Role::kWeight && std::holds_alternative<ir::WeightRef>(t.binding) &&
            std::get<ir::WeightRef>(t.binding) == ref) {
          const std::array parts{
              kernels::reference::PartView{.role = format::PartRole::kData, .bytes = bytes}};
          auto ok = ex->Bind(ir::TensorId{tid}, parts);
          EXPECT_TRUE(ok.has_value()) << (ok ? "" : ok.error().detail);
        }
      }
    }
    auto ran = ex->Run();
    EXPECT_TRUE(ran.has_value()) << (ran ? "" : ran.error().detail);
    if (!ran) return {};
    auto out0 = ex->Values(g.outputs()[0]);
    auto out1 = ex->Values(g.outputs()[1]);
    EXPECT_TRUE(out0.has_value() && out1.has_value());
    return {out0 ? std::move(*out0) : std::vector<float>{},
            out1 ? std::move(*out1) : std::vector<float>{}};
  };

  // Build cached decoder graph for T_new = 1 and T_new = 3 (full-prefix reference),
  // verifying step-by-step incremental KV caching matches full-prefix causal decoding
  // and that dirty/stale KV entries beyond current position never leak.
  constexpr std::uint64_t kHeadDim = static_cast<std::uint64_t>(kD / kHeads);
  constexpr std::uint64_t kTotalSelfPos = static_cast<std::uint64_t>(kDecL * kMaxTgt);
  constexpr std::uint64_t kTwoHeads = static_cast<std::uint64_t>(2 * kHeads);
  const std::size_t self_kv_elems = static_cast<std::size_t>(kHeadDim * kTotalSelfPos * kTwoHeads);

  spec::ModelSpec dec_model{.pipeline = spec::PipelineKind::kImage, .stages = {dec_exp->stage}};
  auto build_dec = [&](std::uint64_t t_new) {
    const std::array owners{components::SpatialOwner{.owner = 0, .shape = {1, t_new, 1, 1}}};
    const std::array ports{
        components::SpatialInput{
            .owner = 0, .slot = 0, .shape = {t_new, kDecL, 1, 1}, .encoding = Encoding::kI32},
        components::SpatialInput{
            .owner = 0, .slot = 1, .shape = {kMaxTgt, t_new, 1, 1}, .encoding = Encoding::kF32},
        components::SpatialInput{.owner = 0,
                                 .slot = 2,
                                 .shape = {kMaxSrc, 1, kAllCrossCh, 1},
                                 .encoding = Encoding::kF32},
        components::SpatialInput{.owner = 0,
                                 .slot = 3,
                                 .shape = {kHeadDim, kTotalSelfPos, kTwoHeads, 1},
                                 .encoding = Encoding::kF32},
    };
    return components::BuildSpatialStep(dec_model, enc_tables, owners, UnlimitedPayment(),
                                        {.links = dec_exp->stage.links,
                                         .input_encoding = Encoding::kI32,
                                         .exports = dec_exp->stage.exports,
                                         .inputs = ports});
  };
  auto dec1_sg = build_dec(1);
  ASSERT_TRUE(dec1_sg.has_value()) << dec1_sg.error();
  auto dec3_sg = build_dec(3);
  ASSERT_TRUE(dec3_sg.has_value()) << dec3_sg.error();

  const auto dec1_w = make_weights(*dec1_sg);
  const auto dec3_w = make_weights(*dec3_sg);
  const auto cross_kv_b = AsBytes<float>(cross_kv);

  // Full-prefix run for tokens {1, 5, 9} at positions {0, 1, 2}.
  const std::array<std::int32_t, 3> seq_toks{1, 5, 9};
  constexpr std::size_t kDecLU = static_cast<std::size_t>(kDecL);
  constexpr std::size_t kMaxTgtU = static_cast<std::size_t>(kMaxTgt);
  std::vector<std::int32_t> pos3(3 * kDecLU);
  for (std::size_t l = 0; l < kDecLU; ++l)
    for (std::size_t t = 0; t < 3; ++t)
      pos3[(l * 3) + t] = static_cast<std::int32_t>((l * kMaxTgtU) + t);
  std::vector<float> mask3(kMaxTgtU * 3, -1.0e30F);
  for (std::size_t q = 0; q < 3; ++q)
    for (std::size_t k = 0; k <= q; ++k) mask3[(q * kMaxTgtU) + k] = 0.0F;
  std::vector<float> zero_kv(self_kv_elems, 0.0F);
  const auto t3_b = AsBytes<std::int32_t>(seq_toks);
  const auto p3_b = AsBytes<std::int32_t>(pos3);
  const auto m3_b = AsBytes<float>(mask3);
  const auto zkv_b = AsBytes<float>(zero_kv);
  const std::array ins3{std::span<const std::byte>(t3_b), std::span<const std::byte>(p3_b),
                        std::span<const std::byte>(m3_b), std::span<const std::byte>(cross_kv_b),
                        std::span<const std::byte>(zkv_b)};
  const auto [logits3, kv3] = run_dec(*dec3_sg, ins3, dec3_w);
  ASSERT_EQ(logits3.size(), static_cast<std::size_t>(3 * kVocab));

  // Incremental step-by-step run (pos = 0, 1, 2) starting from a poisoned cache
  // (filled with 99.0F) to prove zero cross-request / stale-slot leak!
  std::vector<float> cur_kv(self_kv_elems, 99.0F);
  std::vector<float> step2_logits;
  for (std::size_t step = 0; step < 3; ++step) {
    const std::array<std::int32_t, 1> tok1{seq_toks[step]};
    std::vector<std::int32_t> pos1(kDecLU);
    for (std::size_t l = 0; l < kDecLU; ++l)
      pos1[l] = static_cast<std::int32_t>((l * kMaxTgtU) + step);
    std::vector<float> mask1(kMaxTgtU, -1.0e30F);
    for (std::size_t k = 0; k <= step; ++k) mask1[k] = 0.0F;
    const auto t1_b = AsBytes<std::int32_t>(tok1);
    const auto p1_b = AsBytes<std::int32_t>(pos1);
    const auto m1_b = AsBytes<float>(mask1);
    const auto ckv_b = AsBytes<float>(cur_kv);
    const std::array ins1{std::span<const std::byte>(t1_b), std::span<const std::byte>(p1_b),
                          std::span<const std::byte>(m1_b), std::span<const std::byte>(cross_kv_b),
                          std::span<const std::byte>(ckv_b)};
    auto [lg, next_kv] = run_dec(*dec1_sg, ins1, dec1_w);
    ASSERT_EQ(lg.size(), static_cast<std::size_t>(kVocab));
    ASSERT_EQ(next_kv.size(), self_kv_elems);
    // Compare logits at step against row `step` of full-prefix logits3 (WHCN [3, 1, kVocab, 1]).
    for (std::size_t v = 0; v < static_cast<std::size_t>(kVocab); ++v) {
      EXPECT_TRUE(std::isfinite(lg[v]));
      EXPECT_NEAR(lg[v], logits3[(v * 3) + step], 1e-5F)
          << "cached vs uncached mismatch at step " << step << " vocab " << v;
    }
    cur_kv = std::move(next_kv);
    if (step == 2) step2_logits = std::move(lg);
  }
  ASSERT_EQ(step2_logits.size(), static_cast<std::size_t>(kVocab));

  // Also verify untied proj_out.weight is bound (not ignored) when present.
  auto src_untied = src_tensors;
  src_untied.push_back({.name = "proj_out.weight", .format = DenseF32({kD, kVocab})});
  auto dec_untied = import::ExpandStageRecipe(*dec_map.stage_recipe, empty_family, kBudget, meta,
                                              src_untied, "safetensors");
  ASSERT_TRUE(dec_untied.has_value()) << dec_untied.error();
  bool saw_proj_out = false;
  for (const auto& layer : dec_untied->stage.layers)
    for (const auto& c : layer.components)
      for (const auto& w : c.weights)
        if (w.tensor == "proj_out.weight") saw_proj_out = true;
  EXPECT_TRUE(saw_proj_out);
}

TEST(WhisperTest, LogMelRejectsPrimeAndDegenerateFft) {
  chat::MelSpec bad_one{
      .rate = 16000,
      .bins = 8,
      .frame = 1,
      .hop = 1,
      .fft = 1,
      .min_hz = 0.0,
      .max_hz = 8000.0,
      .mel_floor = 1e-10,
      .window = 0,
      .style = chat::MelStyle::kWhisper,
  };
  EXPECT_FALSE(chat::ValidateMelSpec(bad_one).has_value());

  chat::MelSpec bad_prime{
      .rate = 16000,
      .bins = 8,
      .frame = 400,
      .hop = 160,
      .fft = 65521,  // prime > 1024; would OOM twiddle table if accepted
      .min_hz = 0.0,
      .max_hz = 8000.0,
      .mel_floor = 1e-10,
      .window = 0,
      .style = chat::MelStyle::kWhisper,
  };
  EXPECT_FALSE(chat::ValidateMelSpec(bad_prime).has_value());
  std::vector<float> pcm(400, 0.0F);
  EXPECT_FALSE(chat::LogMelFeatures(pcm, bad_prime).has_value());
}

TEST(WhisperTest, CrossAttentionTemporariesMatchScoreMatrix) {
  const auto* def = components::Find("attention.cross", 1);
  ASSERT_NE(def, nullptr);
  ASSERT_NE(def->spatial, nullptr);
  ASSERT_NE(def->spatial->temporary_values_aux, nullptr);
  spec::ComponentRef ref{
      .kind = "attention.cross",
      .version = 1,
      .params = {{.name = "heads", .value = std::int64_t{20}}},
  };
  auto params = components::Params::Of(def->params, ref);
  ASSERT_TRUE(params.has_value()) << params.error();
  components::Instance inst{
      .def = def, .ref = &ref, .params = *params, .stage = {}, .site = components::Site::kLayer};
  const components::SpatialShape q{1, 64, 1280, 1};
  const components::SpatialShape kv{1500, 1, 2560, 1};
  EXPECT_EQ(def->spatial->temporary_values_aux(inst, q, kv), 1500ULL * 64ULL * 20ULL);
}

TEST(WhisperTest, IndexedPositionAndKvUpdateMatchReference) {
  // 1. embedding.position with indexed auxiliary port [T, layers, 1, 1]
  {
    const auto* def = components::Find("embedding.position", 1);
    ASSERT_NE(def, nullptr);
    spec::ComponentRef ref{
        .kind = "embedding.position",
        .version = 1,
        .params = {{.name = "channels", .value = std::int64_t{4}},
                   {.name = "positions", .value = std::int64_t{8}},
                   {.name = "slice", .value = true}},
        .weights = {{.role = "table", .tensor = "pos"}},
    };
    spec::ModelSpec model;
    model.pipeline = spec::PipelineKind::kImage;
    model.stages.push_back(spec::Stage{
        .name = "s",
        .role = spec::StageRole::kEncoder,
        .stream = {.streams = 1, .width = 4},
        .layers = {{.components = {ref}}},
        .links = {{.input = 0, .auxiliary_port = 0}},
    });
    const std::array bound{components::BoundTensor{.name = "pos", .format = DenseF32({4, 8})}};
    const std::array tables{std::span<const components::BoundTensor>(bound)};
    const std::array owners{components::SpatialOwner{.owner = 0, .shape = {2, 1, 4, 1}}};
    const std::array ports{components::SpatialInput{
        .owner = 0, .slot = 0, .shape = {2, 3, 1, 1}, .encoding = Encoding::kI32}};
    auto sg = components::BuildSpatialStep(model, tables, owners, UnlimitedPayment(),
                                           {.links = model.stages[0].links, .inputs = ports});
    ASSERT_TRUE(sg.has_value()) << sg.error();

    std::vector<float> in(2 * 4, 1.0F);
    std::vector<float> tbl(4 * 8);
    for (std::size_t p = 0; p < 8; ++p)
      for (std::size_t c = 0; c < 4; ++c) tbl[(p * 4) + c] = static_cast<float>((p * 10) + c);
    // Layer 0 uses positions {5, 2}; layers 1..2 carry shifted indices.
    const std::array<std::int32_t, 6> pos_ids{5, 2, 13, 10, 21, 18};
    const auto in_b = AsBytes<float>(in);
    const auto pos_b = AsBytes<std::int32_t>(pos_ids);
    const std::array in_spans{std::span<const std::byte>(in_b), std::span<const std::byte>(pos_b)};
    const std::array w_spans{std::pair{sg->weights()[0].ref, AsBytes<float>(tbl)}};
    const auto got = RunRefGraph(*sg, in_spans, w_spans);
    ASSERT_EQ(got.size(), 2U * 4U);
    for (std::size_t c = 0; c < 4; ++c) {
      EXPECT_FLOAT_EQ(got[(c * 2) + 0], 1.0F + static_cast<float>((5 * 10) + c));
      EXPECT_FLOAT_EQ(got[(c * 2) + 1], 1.0F + static_cast<float>((2 * 10) + c));
    }
  }

  // 2. cache.kv_update matches analytical reference
  {
    const auto* def = components::Find("cache.kv_update", 1);
    ASSERT_NE(def, nullptr);
    spec::ComponentRef ref{
        .kind = "cache.kv_update",
        .version = 1,
        .params = {{.name = "heads", .value = std::int64_t{2}},
                   {.name = "layer", .value = std::int64_t{1}},
                   {.name = "layers", .value = std::int64_t{2}}},
    };
    spec::ModelSpec model;
    model.pipeline = spec::PipelineKind::kImage;
    model.stages.push_back(spec::Stage{
        .name = "s",
        .role = spec::StageRole::kEncoder,
        .stream = {.streams = 1, .width = 4},
        .layers = {{.components = {ref}}},
        .links = {{.input = 0, .auxiliary_port = 0, .carry_port = 1}},
    });
    const std::array<std::span<const components::BoundTensor>, 1> tables{{}};
    const std::array owners{components::SpatialOwner{.owner = 0, .shape = {3, 8, 4, 1}}};
    const std::array ports{
        components::SpatialInput{
            .owner = 0, .slot = 0, .shape = {1, 1, 12, 1}, .encoding = Encoding::kF32},
        components::SpatialInput{
            .owner = 0, .slot = 1, .shape = {1, 2, 1, 1}, .encoding = Encoding::kI32},
    };
    auto sg = components::BuildSpatialStep(model, tables, owners, UnlimitedPayment(),
                                           {.links = model.stages[0].links, .inputs = ports});
    ASSERT_TRUE(sg.has_value()) << sg.error();

    std::vector<float> cache(3 * 8 * 4, -1.0F);
    std::vector<float> new_kv(12);
    for (std::size_t i = 0; i < 12; ++i) new_kv[i] = static_cast<float>(i + 10);
    const std::array<std::int32_t, 2> pos_ids{2, 6};  // layer 1 writes row 6
    const auto c_b = AsBytes<float>(cache);
    const auto n_b = AsBytes<float>(new_kv);
    const auto p_b = AsBytes<std::int32_t>(pos_ids);
    const std::array ins{std::span<const std::byte>(c_b), std::span<const std::byte>(n_b),
                         std::span<const std::byte>(p_b)};
    const auto got = RunRefGraph(*sg, ins, {});
    ASSERT_EQ(got.size(), cache.size());

    auto params = components::Params::Of(def->params, ref);
    ASSERT_TRUE(params.has_value());
    components::Instance inst{
        .def = def, .ref = &ref, .params = *params, .stage = {}, .site = components::Site::kLayer};
    std::vector<double> c_d(cache.begin(), cache.end());
    std::vector<double> n_d(new_kv.begin(), new_kv.end());
    std::vector<double> p_d(pos_ids.begin(), pos_ids.end());
    components::SpatialRefIO io{.instance = inst,
                                .shape = {3, 8, 4, 1},
                                .input = c_d,
                                .auxiliary = n_d,
                                .auxiliary_shape = components::SpatialShape{1, 1, 12, 1},
                                .carry = p_d,
                                .carry_shape = components::SpatialShape{1, 2, 1, 1}};
    ASSERT_TRUE(def->spatial->reference(io).has_value());
    ASSERT_EQ(io.output.size(), got.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
      EXPECT_FLOAT_EQ(got[i], static_cast<float>(io.output[i])) << "index " << i;
    }
  }
}

// ----------------------------------------- M3.9 Wave 5a: Multi-Row & Speculative Verify

TEST(WhisperTest, MultiRowCausalMaskAndLayerPosLayout) {
  constexpr std::uint32_t kDecLayers = 4;
  constexpr std::uint32_t kMaxTgt = 24;
  constexpr std::int32_t kEos = 50257;

  runtime::WhisperMaskCache one_row_cache;
  std::vector<std::byte> tok_b, pos_b, mask_b;

  // Verify port packing for rows = 1..8 across multiple cur_pos values.
  for (std::uint32_t rows = 1; rows <= 8; ++rows) {
    const std::uint32_t cur_pos = 3;
    std::vector<std::int32_t> active_toks;
    const std::uint32_t active_n = std::max<std::uint32_t>(1U, rows > 1U ? rows - 1U : 1U);
    for (std::uint32_t r = 0; r < active_n; ++r) active_toks.push_back(100 + static_cast<int>(r));

    runtime::FillWhisperDecoderPorts(rows, active_toks, kEos, cur_pos, kDecLayers, kMaxTgt, tok_b,
                                     pos_b, mask_b, rows == 1U ? &one_row_cache : nullptr);

    ASSERT_EQ(tok_b.size(), rows * sizeof(std::int32_t));
    ASSERT_EQ(pos_b.size(), rows * kDecLayers * sizeof(std::int32_t));
    ASSERT_EQ(mask_b.size(), rows * kMaxTgt * sizeof(float));

    const auto* tok = reinterpret_cast<const std::int32_t*>(tok_b.data());
    const auto* pos = reinterpret_cast<const std::int32_t*>(pos_b.data());
    const auto* mask = reinterpret_cast<const float*>(mask_b.data());

    for (std::uint32_t r = 0; r < rows; ++r) {
      EXPECT_EQ(tok[r], r < active_n ? active_toks[r] : kEos);
      for (std::uint32_t l = 0; l < kDecLayers; ++l) {
        EXPECT_EQ(pos[(l * rows) + r], static_cast<std::int32_t>((l * kMaxTgt) + cur_pos + r));
      }
      for (std::uint32_t k = 0; k < kMaxTgt; ++k) {
        const float m = mask[(r * kMaxTgt) + k];
        if (k <= cur_pos + r) {
          EXPECT_FLOAT_EQ(m, 0.0F);
        } else {
          EXPECT_TRUE(std::isinf(m) && m < 0.0F);
        }
      }
    }
  }

  // Verify WhisperMaskCache monotonic advance and backward reset match full mask.
  one_row_cache.Reset(kMaxTgt);
  for (const std::uint32_t p : {0U, 1U, 2U, 5U, 1U, 0U, 23U}) {
    std::vector<std::byte> t1, p1, m1_cached, m1_full;
    const std::array<std::int32_t, 1> tok{42};
    runtime::FillWhisperDecoderPorts(1U, tok, kEos, p, kDecLayers, kMaxTgt, t1, p1, m1_cached,
                                     &one_row_cache);
    runtime::FillWhisperDecoderPorts(1U, tok, kEos, p, kDecLayers, kMaxTgt, t1, p1, m1_full,
                                     nullptr);
    EXPECT_EQ(m1_cached, m1_full) << "cached mask mismatch at pos=" << p;
  }

  // Verify FillWhisperDecoderPorts clamps layer_pos safely when cur_pos + rows >
  // max_target_positions.
  {
    std::vector<std::byte> tc, pc, mc;
    const std::array<std::int32_t, 2> tail_toks{11, 12};
    runtime::FillWhisperDecoderPorts(4U, tail_toks, kEos, kMaxTgt - 2U, kDecLayers, kMaxTgt, tc, pc,
                                     mc);
    const auto* pos = reinterpret_cast<const std::int32_t*>(pc.data());
    const auto* mask = reinterpret_cast<const float*>(mc.data());
    for (std::uint32_t l = 0; l < kDecLayers; ++l) {
      EXPECT_EQ(pos[(l * 4U) + 0U], static_cast<std::int32_t>((l * kMaxTgt) + kMaxTgt - 2U));
      EXPECT_EQ(pos[(l * 4U) + 1U], static_cast<std::int32_t>((l * kMaxTgt) + kMaxTgt - 1U));
      EXPECT_EQ(pos[(l * 4U) + 2U], static_cast<std::int32_t>((l * kMaxTgt) + kMaxTgt - 1U));
      EXPECT_EQ(pos[(l * 4U) + 3U], static_cast<std::int32_t>((l * kMaxTgt) + kMaxTgt - 1U));
    }
    for (std::uint32_t k = 0; k < kMaxTgt; ++k) {
      EXPECT_FLOAT_EQ(mask[(3U * kMaxTgt) + k], 0.0F);
    }
  }

  // Verify ChooseWhisperStageRows canonical selection and bounds (including bucket 16).
  const std::array<std::uint32_t, 4> canonical{1U, 4U, 8U, 16U};
  EXPECT_EQ(runtime::ChooseWhisperStageRows(canonical, 1U, 100U), 1U);
  EXPECT_EQ(runtime::ChooseWhisperStageRows(canonical, 2U, 100U), 4U);
  EXPECT_EQ(runtime::ChooseWhisperStageRows(canonical, 4U, 100U), 4U);
  EXPECT_EQ(runtime::ChooseWhisperStageRows(canonical, 5U, 100U), 8U);
  EXPECT_EQ(runtime::ChooseWhisperStageRows(canonical, 8U, 100U), 8U);
  EXPECT_EQ(runtime::ChooseWhisperStageRows(canonical, 9U, 100U), 16U);
  EXPECT_EQ(runtime::ChooseWhisperStageRows(canonical, 16U, 100U), 16U);
  EXPECT_EQ(runtime::ChooseWhisperStageRows(canonical, 16U, 15U), 8U);
  EXPECT_EQ(runtime::ChooseWhisperStageRows(canonical, 8U, 5U), 4U);
  EXPECT_EQ(runtime::ChooseWhisperStageRows(canonical, 4U, 3U), 1U);
}

TEST(WhisperTest, BatchedPrefixPrefillMatchesOneRow) {
  // Build a tiny Whisper decoder graph for rows = 1, 4, 8 and verify that
  // batched prefix prefill (8 + 2 padded into 4-row) + next decode step
  // matches 1-row-at-a-time prefix feeding + decode step bit-for-bit on argmax
  // and within 1e-5F on all logits (proving rejected/padded KV slots never leak).
  constexpr std::int64_t kD = 16;
  constexpr std::int64_t kFfn = 32;
  constexpr std::int64_t kHeads = 4;
  constexpr std::int64_t kDecL = 2;
  constexpr std::int64_t kMaxSrc = 4;
  constexpr std::int64_t kMaxTgt = 16;
  constexpr std::int64_t kVocab = 32;
  constexpr std::uint64_t kHeadDim = static_cast<std::uint64_t>(kD / kHeads);
  constexpr std::uint64_t kTotalSelfPos = static_cast<std::uint64_t>(kDecL * kMaxTgt);
  constexpr std::uint64_t kTwoHeads = static_cast<std::uint64_t>(2 * kHeads);
  constexpr std::uint64_t kAllCrossCh = static_cast<std::uint64_t>(2 * kD * kDecL);

  std::vector<import::MetaEntry> meta{
      {.key = "d_model", .value = kD},
      {.key = "encoder_layers", .value = std::int64_t{1}},
      {.key = "decoder_layers", .value = kDecL},
      {.key = "encoder_attention_heads", .value = kHeads},
      {.key = "decoder_attention_heads", .value = kHeads},
      {.key = "encoder_ffn_dim", .value = kFfn},
      {.key = "decoder_ffn_dim", .value = kFfn},
      {.key = "num_mel_bins", .value = std::int64_t{8}},
      {.key = "max_source_positions", .value = kMaxSrc},
      {.key = "max_target_positions", .value = kMaxTgt},
      {.key = "vocab_size", .value = kVocab},
      {.key = "activation_function", .value = std::string("gelu")},
      {.key = "scale_embedding", .value = false},
  };
  std::vector<import::Tensor> src_tensors;
  std::vector<components::BoundTensor> bound_tensors;
  auto add_t = [&](std::string name, std::initializer_list<std::uint64_t> ne) {
    const auto fmt = DenseF32(ne);
    src_tensors.push_back({.name = name, .format = fmt});
    bound_tensors.push_back({.name = std::move(name), .format = fmt});
  };
  add_t("model.decoder.embed_tokens.weight", {kD, kVocab});
  add_t("model.decoder.embed_positions.weight", {kD, kMaxTgt});
  for (int i = 0; i < kDecL; ++i) {
    const std::string p = "model.decoder.layers." + std::to_string(i) + ".";
    add_t(p + "self_attn_layer_norm.weight", {kD});
    add_t(p + "self_attn_layer_norm.bias", {kD});
    add_t(p + "self_attn.q_proj.weight", {kD, kD});
    add_t(p + "self_attn.q_proj.bias", {kD});
    add_t(p + "self_attn.k_proj.weight", {kD, kD});
    add_t(p + "self_attn.v_proj.weight", {kD, kD});
    add_t(p + "self_attn.v_proj.bias", {kD});
    add_t(p + "self_attn.out_proj.weight", {kD, kD});
    add_t(p + "self_attn.out_proj.bias", {kD});
    add_t(p + "encoder_attn_layer_norm.weight", {kD});
    add_t(p + "encoder_attn_layer_norm.bias", {kD});
    add_t(p + "encoder_attn.q_proj.weight", {kD, kD});
    add_t(p + "encoder_attn.q_proj.bias", {kD});
    add_t(p + "encoder_attn.out_proj.weight", {kD, kD});
    add_t(p + "encoder_attn.out_proj.bias", {kD});
    add_t(p + "final_layer_norm.weight", {kD});
    add_t(p + "final_layer_norm.bias", {kD});
    add_t(p + "fc1.weight", {kD, kFfn});
    add_t(p + "fc1.bias", {kFfn});
    add_t(p + "fc2.weight", {kFfn, kD});
    add_t(p + "fc2.bias", {kD});
  }
  add_t("model.decoder.layer_norm.weight", {kD});
  add_t("model.decoder.layer_norm.bias", {kD});

  const spec::ModelSpec empty_family{.pipeline = spec::PipelineKind::kImage};
  auto dec_exp =
      import::ExpandStageRecipe(*spec::mappings::WhisperDecoderMapping().stage_recipe, empty_family,
                                std::uint64_t{64} << 20U, meta, src_tensors, "safetensors");
  ASSERT_TRUE(dec_exp.has_value()) << dec_exp.error();
  spec::ModelSpec dec_model{.pipeline = spec::PipelineKind::kImage, .stages = {dec_exp->stage}};
  const std::array tables{std::span<const components::BoundTensor>(bound_tensors)};

  auto build_dec = [&](std::uint64_t rows) {
    const std::array owners{components::SpatialOwner{.owner = 0, .shape = {1, rows, 1, 1}}};
    const std::array ports{
        components::SpatialInput{
            .owner = 0, .slot = 0, .shape = {rows, kDecL, 1, 1}, .encoding = Encoding::kI32},
        components::SpatialInput{
            .owner = 0, .slot = 1, .shape = {kMaxTgt, rows, 1, 1}, .encoding = Encoding::kF32},
        components::SpatialInput{.owner = 0,
                                 .slot = 2,
                                 .shape = {kMaxSrc, 1, kAllCrossCh, 1},
                                 .encoding = Encoding::kF32},
        components::SpatialInput{.owner = 0,
                                 .slot = 3,
                                 .shape = {kHeadDim, kTotalSelfPos, kTwoHeads, 1},
                                 .encoding = Encoding::kF32},
    };
    return components::BuildSpatialStep(dec_model, tables, owners, UnlimitedPayment(),
                                        {.links = dec_exp->stage.links,
                                         .input_encoding = Encoding::kI32,
                                         .exports = dec_exp->stage.exports,
                                         .inputs = ports});
  };
  auto dec1 = build_dec(1);
  auto dec4 = build_dec(4);
  auto dec8 = build_dec(8);
  ASSERT_TRUE(dec1 && dec4 && dec8);

  auto make_w = [&](const components::SpatialGraph& sg) {
    std::vector<std::pair<ir::WeightRef, std::vector<std::byte>>> out;
    for (std::size_t wi = 0; wi < sg.weights().size(); ++wi) {
      const auto& sw = sg.weights()[wi];
      const auto it =
          std::ranges::find(bound_tensors, sw.parts[0].first, &components::BoundTensor::name);
      EXPECT_NE(it, bound_tensors.end());
      const std::size_t elems =
          static_cast<std::size_t>(it->format.shape.ne[0] * it->format.shape.ne[1] *
                                   it->format.shape.ne[2] * it->format.shape.ne[3]);
      std::vector<float> vals(elems);
      for (std::size_t i = 0; i < elems; ++i)
        vals[i] = 0.03F * static_cast<float>(static_cast<int>((i + wi) % 11) - 5);
      out.emplace_back(sw.ref, AsBytes<float>(vals));
    }
    return out;
  };
  const auto w1 = make_w(*dec1);
  const auto w4 = make_w(*dec4);
  const auto w8 = make_w(*dec8);

  std::vector<float> cross_kv(static_cast<std::size_t>(kMaxSrc * kAllCrossCh), 0.1F);
  for (std::size_t i = 0; i < cross_kv.size(); ++i)
    cross_kv[i] = 0.05F * static_cast<float>(static_cast<int>(i % 7) - 3);
  const auto cross_kv_b = AsBytes<float>(cross_kv);

  auto run_step = [&](const components::SpatialGraph& sg,
                      std::span<const std::pair<ir::WeightRef, std::vector<std::byte>>> weights,
                      std::uint32_t stage_rows, std::span<const std::int32_t> toks,
                      std::uint32_t cur_pos, std::vector<float>& kv) -> std::vector<float> {
    std::vector<std::byte> tb, pb, mb;
    runtime::FillWhisperDecoderPorts(stage_rows, toks, /*pad=*/31, cur_pos,
                                     static_cast<std::uint32_t>(kDecL),
                                     static_cast<std::uint32_t>(kMaxTgt), tb, pb, mb);
    const auto kv_b = AsBytes<float>(kv);
    const std::array ins{std::span<const std::byte>(tb), std::span<const std::byte>(pb),
                         std::span<const std::byte>(mb), std::span<const std::byte>(cross_kv_b),
                         std::span<const std::byte>(kv_b)};
    const auto& g = sg.graph();
    auto ex = kernels::reference::Executor::Create(g);
    EXPECT_TRUE(ex.has_value());
    for (std::size_t i = 0; i < g.inputs().size(); ++i) {
      const std::array parts{
          kernels::reference::PartView{.role = format::PartRole::kData, .bytes = ins[i]}};
      EXPECT_TRUE(ex->Bind(g.inputs()[i], parts).has_value());
    }
    for (const auto& [ref, bytes] : weights) {
      for (std::uint32_t tid = 0; tid < g.tensor_count(); ++tid) {
        const auto& t = g.tensor(ir::TensorId{tid});
        if (t.role == ir::Role::kWeight && std::holds_alternative<ir::WeightRef>(t.binding) &&
            std::get<ir::WeightRef>(t.binding) == ref) {
          const std::array parts{
              kernels::reference::PartView{.role = format::PartRole::kData, .bytes = bytes}};
          EXPECT_TRUE(ex->Bind(ir::TensorId{tid}, parts).has_value());
        }
      }
    }
    EXPECT_TRUE(ex->Run().has_value());
    auto out0 = ex->Values(g.outputs()[0]);
    auto out1 = ex->Values(g.outputs()[1]);
    EXPECT_TRUE(out0 && out1);
    kv = std::move(*out1);
    return std::move(*out0);
  };

  // 10-token prefix (e.g. prompt + <|sot|> + lang + transcribe + notimestamps).
  const std::array<std::int32_t, 10> prefix{2, 7, 11, 4, 9, 15, 20, 3, 8, 12};
  const std::size_t self_kv_elems = static_cast<std::size_t>(kHeadDim * kTotalSelfPos * kTwoHeads);

  // Path A: 1-row-at-a-time prefix feeding (10 steps), then 1 decode step.
  std::vector<float> kv_1row(self_kv_elems, 77.0F);
  std::vector<float> ref_first_logits;
  for (std::uint32_t p = 0; p < 10U; ++p) {
    const std::array<std::int32_t, 1> t{prefix[p]};
    ref_first_logits = run_step(*dec1, w1, 1U, t, p, kv_1row);
  }
  const auto allowed = runtime::WhisperAllowedMask::Build(kVocab, 30, {}, {});
  auto ref_tok0 = runtime::SelectWhisperGreedyRow(ref_first_logits, 1U, 0U, kVocab, allowed.first);
  ASSERT_TRUE(ref_tok0.has_value());
  const std::array<std::int32_t, 1> t_next{*ref_tok0};
  const auto ref_second_logits = run_step(*dec1, w1, 1U, t_next, 10U, kv_1row);

  // Path B: Batched prefix prefill (8 tokens in dec8, then 2 tokens padded in dec4),
  // then 1 decode step at pos = 10 (overwriting the 2 padded KV slots at pos 10..11).
  std::vector<float> kv_batched(self_kv_elems, -55.0F);
  (void)run_step(*dec8, w8, 8U, std::span<const std::int32_t>(prefix).first(8), 0U, kv_batched);
  const auto batch_last_logits =
      run_step(*dec4, w4, 4U, std::span<const std::int32_t>(prefix).subspan(8, 2), 8U, kv_batched);
  ASSERT_EQ(batch_last_logits.size(), static_cast<std::size_t>(4 * kVocab));
  // Row 1 (0-based) of dec4 corresponds to prefix[9] (last prefix token).
  for (std::size_t v = 0; v < static_cast<std::size_t>(kVocab); ++v) {
    EXPECT_NEAR(batch_last_logits[(v * 4U) + 1U], ref_first_logits[v], 1e-5F)
        << "batched vs 1-row prefix logit mismatch at vocab " << v;
  }
  auto batch_tok0 =
      runtime::SelectWhisperGreedyRow(batch_last_logits, 4U, 1U, kVocab, allowed.first);
  ASSERT_TRUE(batch_tok0.has_value());
  EXPECT_EQ(*batch_tok0, *ref_tok0);

  // Decode next token at pos = 10 (overwriting padded pos 10, masking padded pos 11).
  const std::array<std::int32_t, 1> t_next_b{*batch_tok0};
  const auto batch_second_logits = run_step(*dec1, w1, 1U, t_next_b, 10U, kv_batched);
  for (std::size_t v = 0; v < static_cast<std::size_t>(kVocab); ++v) {
    EXPECT_NEAR(batch_second_logits[v], ref_second_logits[v], 1e-5F)
        << "post-batched-prefix decode mismatch at vocab " << v;
  }
}

TEST(WhisperTest, GreedySpeculativeVerifyBitExactAndAdaptivePause) {
  constexpr std::uint32_t kVocab = 128;
  constexpr std::int32_t kEos = 120;
  constexpr std::int32_t kNoTimestamps = 121;
  constexpr std::uint32_t kMaxTgt = 256;
  const std::array<std::int32_t, 2> suppress{1, 2};
  const std::array<std::int32_t, 1> begin_suppress{3};
  const auto mask =
      runtime::WhisperAllowedMask::Build(kVocab, kNoTimestamps, suppress, begin_suppress);
  const std::array<std::uint32_t, 3> canonical{1U, 4U, 8U};

  // Oracle producing WHCN [stage_rows, 1, kVocab, 1] logits for a target token
  // sequence `truth` (including suppressed decoy logits that must be ignored).
  auto make_logits = [&](std::span<const std::int32_t> truth, std::uint32_t gen_offset,
                         std::uint32_t stage_rows, std::span<const std::int32_t> fed_tokens) {
    std::vector<float> raw(static_cast<std::size_t>(stage_rows) * kVocab, -10.0F);
    for (std::uint32_t r = 0; r < stage_rows; ++r) {
      // Check whether prefix fed_tokens[0..r] matches truth up to gen_offset + r.
      const std::size_t target_idx = gen_offset + r;
      std::int32_t target = kEos;
      if (target_idx < truth.size()) {
        bool context_ok = true;
        for (std::uint32_t prev = 1; prev <= r; ++prev) {
          if (gen_offset + prev - 1U >= truth.size() ||
              fed_tokens[prev] != truth[gen_offset + prev - 1U]) {
            context_ok = false;
            break;
          }
        }
        target = context_ok ? truth[target_idx]
                            : static_cast<std::int32_t>(10 + ((target_idx * 7U + r) % 80U));
      }
      // Put higher decoy logits on suppressed tokens to verify mask enforcement.
      raw[(1U * stage_rows) + r] = 100.0F;
      if (target_idx == 0U) raw[(3U * stage_rows) + r] = 90.0F;
      raw[(static_cast<std::size_t>(target) * stage_rows) + r] = 10.0F;
    }
    return raw;
  };

  struct RunStats {
    std::vector<std::int32_t> generated;
    std::uint32_t steps = 0;
    std::uint32_t total_accepted = 0;
    std::uint32_t final_draft_depth = 0;
  };

  auto run_speculative =
      [&](std::span<const std::int32_t> truth, std::span<const std::int32_t> seed_history,
          execution::CrossHistoryPool* cross_pool, const execution::CrossHistoryKey* cross_key,
          std::uint64_t conv_id) -> RunStats {
    RunStats stats;
    std::vector<std::int32_t> local_history(seed_history.begin(), seed_history.end());
    execution::HistoryIndex index;
    engine::AdaptiveDraftController ctrl({.max_depth = 7U, .min_depth = 0U, .initial_depth = 3U});
    std::uint32_t pos = 4U;  // after 4-token header
    std::int32_t next_tok = 99;
    bool done = false;

    while (!done && pos < kMaxTgt) {
      std::vector<std::int32_t> proposed;
      const std::uint32_t avail = kMaxTgt - pos;
      if (!stats.generated.empty() && avail > 1U) {
        const std::uint32_t gamma = ctrl.Choose();
        if (gamma == 0U) {
          ctrl.TickPaused();
        } else {
          const std::uint32_t max_d = std::min<std::uint32_t>(gamma, std::min(8U, avail) - 1U);
          proposed = runtime::ProposeWhisperHistoryDrafts(local_history, index, cross_pool,
                                                          cross_key, conv_id, max_d, mask.normal);
        }
      }
      const std::uint32_t desired = 1U + static_cast<std::uint32_t>(proposed.size());
      const std::uint32_t stage_rows = runtime::ChooseWhisperStageRows(canonical, desired, avail);
      if (proposed.size() + 1U > stage_rows) proposed.resize(stage_rows - 1U);

      std::vector<std::int32_t> fed;
      fed.push_back(next_tok);
      fed.insert(fed.end(), proposed.begin(), proposed.end());
      while (fed.size() < stage_rows) fed.push_back(kEos);

      const auto logits =
          make_logits(truth, static_cast<std::uint32_t>(stats.generated.size()), stage_rows, fed);
      auto verified = runtime::VerifyWhisperGreedyRows(logits, stage_rows, pos, kMaxTgt, kEos,
                                                       stats.generated.empty(), proposed, mask);
      EXPECT_TRUE(verified.has_value()) << (verified ? "" : verified.error());
      ++stats.steps;
      pos += verified->pos_advance;
      stats.total_accepted += verified->accepted_drafts;
      for (const std::int32_t t : verified->emitted) {
        stats.generated.push_back(t);
        local_history.push_back(t);
      }
      if (!proposed.empty()) {
        ctrl.Observe(static_cast<std::uint32_t>(proposed.size()), verified->accepted_drafts,
                     !verified->hit_eos_or_limit);
      }
      if (verified->hit_eos_or_limit) {
        done = true;
      } else {
        next_tok = verified->next_token;
      }
    }
    stats.final_draft_depth = ctrl.current_depth();
    return stats;
  };

  // 1. Repeated chorus: bit-exact match and substantial step reduction.
  {
    const std::vector<std::int32_t> phrase{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
    std::vector<std::int32_t> truth;
    for (int rep = 0; rep < 4; ++rep) truth.insert(truth.end(), phrase.begin(), phrase.end());
    const auto stats = run_speculative(truth, {}, nullptr, nullptr, 1U);
    EXPECT_EQ(stats.generated, truth);
    EXPECT_GT(stats.total_accepted, 15U);
    EXPECT_LT(stats.steps, truth.size());
  }

  // 2. Prompt-conditioned transcription: prompt tokens accelerate first pass.
  {
    const std::vector<std::int32_t> prompt{30, 31, 32, 33, 34, 35, 36, 37, 38, 39};
    std::vector<std::int32_t> seed = prompt;
    seed.push_back(execution::HistoryIndex::kBoundarySentinel);
    const std::vector<std::int32_t> truth{30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41};
    const auto stats = run_speculative(truth, seed, nullptr, nullptr, 2U);
    EXPECT_EQ(stats.generated, truth);
    EXPECT_GT(stats.total_accepted, 0U);
    EXPECT_LT(stats.steps, truth.size());
  }

  // 3. Multi-chunk & cross-request history pool: chunk 0 seeds CrossHistoryPool,
  // chunk 1 (different conv_id) copies repeated domain phrases bit-exactly.
  {
    execution::CrossHistoryPool pool(
        {.max_total_bytes = std::uint64_t{4} << 20U, .ring_capacity = 4096U});
    const execution::CrossHistoryKey key{.principal_scope = "default",
                                         .tokenizer_fingerprint = "whisper-test"};
    const std::vector<std::int32_t> chunk0{50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61};
    pool.AppendSegment(key, /*conv_id=*/10U, chunk0);
    const std::vector<std::int32_t> chunk1{50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62};
    const auto stats = run_speculative(chunk1, {}, &pool, &key, /*conv_id=*/11U);
    EXPECT_EQ(stats.generated, chunk1);
    EXPECT_GT(stats.total_accepted, 0U);
    EXPECT_LT(stats.steps, chunk1.size());
  }

  // 4a. Non-repetitive audio: zero proposals, zero wasted verify steps, bit-exact.
  {
    std::vector<std::int32_t> truth;
    for (int i = 0; i < 40; ++i) truth.push_back(10 + i);
    const auto stats = run_speculative(truth, {}, nullptr, nullptr, 3U);
    EXPECT_EQ(stats.generated, truth);
    EXPECT_EQ(stats.total_accepted, 0U);
    EXPECT_EQ(stats.steps, truth.size() + 1U);  // 1 step per token + EOS step
  }

  // 4b. Adversarial unique 4-grams that each diverge on their second occurrence:
  // AdaptiveDraftController pauses cleanly to depth 0 while staying bit-exact.
  {
    std::vector<std::int32_t> truth;
    for (int g = 0; g < 5; ++g) {
      const std::int32_t b = 10 + (g * 10);
      // First occurrence of 4-gram {b, b+1, b+2, b+3} followed by b+4.
      truth.insert(truth.end(), {b, b + 1, b + 2, b + 3, b + 4, b + 5});
      // Second occurrence diverges immediately to b+6 (unique match -> proposed & rejected).
      truth.insert(truth.end(), {b, b + 1, b + 2, b + 3, b + 6, b + 7});
    }
    const auto stats = run_speculative(truth, {}, nullptr, nullptr, 4U);
    EXPECT_EQ(stats.generated, truth);
    EXPECT_EQ(stats.total_accepted, 0U);
    EXPECT_EQ(stats.final_draft_depth, 0U);
  }

  // 5. begin_suppress applies ONLY to row 0 (first generated token) and NOT to rows 1..w.
  {
    constexpr std::uint32_t kRows = 4U;
    std::vector<float> raw(kRows * kVocab, -10.0F);
    // Row 0: begin_suppress token (3) has highest logit, normal token (15) second highest.
    raw[(3U * kRows) + 0U] = 90.0F;
    raw[(15U * kRows) + 0U] = 10.0F;
    // Row 1: begin_suppress token (3) has highest logit and MUST be selected (not suppressed).
    raw[(3U * kRows) + 1U] = 90.0F;
    raw[(16U * kRows) + 1U] = 10.0F;
    // Row 2: EOS terminates.
    raw[(static_cast<std::size_t>(kEos) * kRows) + 2U] = 10.0F;
    const std::array<std::int32_t, 2> proposed{15, 3};
    auto verified = runtime::VerifyWhisperGreedyRows(raw, kRows, /*cur_pos=*/4U, kMaxTgt, kEos,
                                                     /*is_first_token=*/true, proposed, mask);
    ASSERT_TRUE(verified.has_value()) << verified.error();
    EXPECT_EQ(verified->emitted, (std::vector<std::int32_t>{15, 3}));
    EXPECT_EQ(verified->accepted_drafts, 2U);
    EXPECT_TRUE(verified->hit_eos_or_limit);
  }
}

TEST(WhisperTest, SinglePassVerifyMatchesPerRowReferenceAcrossBuckets) {
  constexpr std::uint32_t kVocab = 256;
  constexpr std::int32_t kEos = 240;
  constexpr std::int32_t kNoTimestamps = 245;
  constexpr std::uint32_t kMaxTgt = 64;
  const std::array<std::int32_t, 3> suppress{1, 2, 200};
  const std::array<std::int32_t, 2> begin_suppress{3, 4};
  const auto mask =
      runtime::WhisperAllowedMask::Build(kVocab, kNoTimestamps, suppress, begin_suppress);

  // Reference per-row verification using SelectWhisperGreedyRow.
  auto ref_verify = [&](std::span<const float> raw, std::uint32_t stage_rows, std::uint32_t cur_pos,
                        bool is_first_token, std::span<const std::int32_t> proposed)
      -> std::expected<runtime::WhisperVerifyOutcome, std::string> {
    runtime::WhisperVerifyOutcome out;
    std::uint32_t pos = cur_pos;
    bool first = is_first_token;
    for (std::size_t r = 0; r <= proposed.size(); ++r) {
      const auto allowed = first ? std::span<const std::uint8_t>(mask.first)
                                 : std::span<const std::uint8_t>(mask.normal);
      auto picked = runtime::SelectWhisperGreedyRow(raw, stage_rows, static_cast<std::uint32_t>(r),
                                                    mask.vocab_size, allowed);
      if (!picked) return std::unexpected(std::move(picked.error()));
      ++pos;
      ++out.pos_advance;
      if (*picked == kEos || pos >= kMaxTgt) {
        out.hit_eos_or_limit = true;
        break;
      }
      out.emitted.push_back(*picked);
      out.next_token = *picked;
      first = false;
      if (r < proposed.size()) {
        if (*picked == proposed[r]) {
          ++out.accepted_drafts;
        } else {
          break;
        }
      }
    }
    return out;
  };

  for (const std::uint32_t stage_rows : {1U, 4U, 8U, 16U}) {
    std::vector<float> raw(static_cast<std::size_t>(stage_rows) * kVocab, -5.0F);
    std::vector<std::int32_t> expected_targets(stage_rows);
    for (std::uint32_t r = 0; r < stage_rows; ++r) {
      // Decoy suppressed tokens with huge logits.
      raw[(1U * stage_rows) + r] = 999.0F;
      raw[(3U * stage_rows) + r] = 50.0F;  // begin_suppress: blocked on row 0, allowed on rows >= 1
      const std::int32_t tok = (r == 1U) ? 3 : static_cast<std::int32_t>(10 + (r * 3U));
      // Add an equal-value tie at a higher token ID to verify strict `>` tie-break.
      raw[(static_cast<std::size_t>(tok) * stage_rows) + r] = 20.0F;
      if (tok != 3) raw[(static_cast<std::size_t>(tok + 1) * stage_rows) + r] = 20.0F;
      expected_targets[r] = tok;
    }

    // All drafts match across the full stage (up to 15 drafts for stage_rows = 16).
    const std::vector<std::int32_t> all_match(expected_targets.begin(),
                                              expected_targets.begin() + (stage_rows - 1U));
    for (const bool is_first : {true, false}) {
      auto got = runtime::VerifyWhisperGreedyRows(raw, stage_rows, /*cur_pos=*/4U, kMaxTgt, kEos,
                                                  is_first, all_match, mask);
      auto ref = ref_verify(raw, stage_rows, /*cur_pos=*/4U, is_first, all_match);
      ASSERT_TRUE(got.has_value()) << got.error();
      ASSERT_TRUE(ref.has_value()) << ref.error();
      EXPECT_EQ(got->emitted, ref->emitted);
      EXPECT_EQ(got->pos_advance, ref->pos_advance);
      EXPECT_EQ(got->accepted_drafts, ref->accepted_drafts);
      EXPECT_EQ(got->hit_eos_or_limit, ref->hit_eos_or_limit);
      EXPECT_EQ(got->next_token, ref->next_token);
    }

    // Non-finite detection: NaN on an active row must fail; NaN on an unvisited
    // row after a mismatch must NOT fail (exact parity with per-row loop).
    if (stage_rows >= 4U) {
      auto raw_nan_active = raw;
      raw_nan_active[(25U * stage_rows) + 1U] = std::numeric_limits<float>::quiet_NaN();
      auto got_nan = runtime::VerifyWhisperGreedyRows(raw_nan_active, stage_rows, 4U, kMaxTgt, kEos,
                                                      /*is_first_token=*/true, all_match, mask);
      EXPECT_FALSE(got_nan.has_value());

      // Force mismatch on row 0 so row 1 is never reached; NaN on row 1 must be ignored.
      auto mismatched = all_match;
      mismatched[0] = 99;
      auto got_unreached = runtime::VerifyWhisperGreedyRows(
          raw_nan_active, stage_rows, 4U, kMaxTgt, kEos, /*is_first_token=*/true, mismatched, mask);
      auto ref_unreached =
          ref_verify(raw_nan_active, stage_rows, 4U, /*is_first_token=*/true, mismatched);
      ASSERT_TRUE(got_unreached.has_value()) << got_unreached.error();
      ASSERT_TRUE(ref_unreached.has_value()) << ref_unreached.error();
      EXPECT_EQ(got_unreached->emitted, ref_unreached->emitted);
      EXPECT_EQ(got_unreached->accepted_drafts, 0U);
    }
  }
}

TEST(WhisperTest, ProposeWhisperHistoryDraftsLongestSuffixTieBreakAndPrincipalIsolation) {
  std::vector<std::uint8_t> allowed(1000, 1U);
  execution::CrossHistoryPool pool(
      {.max_total_bytes = std::uint64_t{4} << 20U, .ring_capacity = 4096U});
  const execution::CrossHistoryKey alice{.principal_scope = "alice",
                                         .tokenizer_fingerprint = "whisper-tok"};
  const execution::CrossHistoryKey bob{.principal_scope = "bob",
                                       .tokenizer_fingerprint = "whisper-tok"};

  // Cross history (alice, conv 1) has an 8-token match [10..17] -> [501, 502, 503].
  pool.AppendSegment(alice, /*conv_id=*/1U,
                     std::vector<std::int32_t>{10, 11, 12, 13, 14, 15, 16, 17, 501, 502, 503});

  constexpr std::int32_t kSep = execution::HistoryIndex::kBoundarySentinel;

  // 1. Cross wins when unambiguous and strictly longer than own's unambiguous match (8 > 4).
  {
    execution::HistoryIndex local_idx;
    // Own history has a 4-token match [14..17] -> [601, 602], ending with [10..17].
    const std::vector<std::int32_t> local_hist{14, 15, 16, 17, 601, 602, kSep, 10,
                                               11, 12, 13, 14, 15,  16,  17};
    const auto drafts = runtime::ProposeWhisperHistoryDrafts(local_hist, local_idx, &pool, &alice,
                                                             /*conv_id=*/2U, 4U, allowed);
    EXPECT_EQ(drafts, (std::vector<std::int32_t>{501, 502, 503}));

    // Principal isolation: bob with the same tokenizer never sees alice's cross match
    // and falls back to bob's own 4-token local match [601, 602].
    execution::HistoryIndex bob_idx;
    const auto bob_drafts = runtime::ProposeWhisperHistoryDrafts(local_hist, bob_idx, &pool, &bob,
                                                                 /*conv_id=*/2U, 4U, allowed);
    EXPECT_EQ(bob_drafts, (std::vector<std::int32_t>{601, 602}));
  }

  // 2. Own wins when unambiguous and own.match_len >= cross.match_len (8 == 8).
  {
    execution::HistoryIndex local_idx;
    const std::vector<std::int32_t> local_hist{10,   11, 12, 13, 14, 15, 16, 17, 701, 702,
                                               kSep, 10, 11, 12, 13, 14, 15, 16, 17};
    const auto drafts = runtime::ProposeWhisperHistoryDrafts(local_hist, local_idx, &pool, &alice,
                                                             /*conv_id=*/2U, 4U, allowed);
    EXPECT_EQ(drafts, (std::vector<std::int32_t>{701, 702}));
  }

  // 3. Unambiguous cross wins when own is AMBIGUOUS at a shorter match_len (8 > 4).
  {
    execution::HistoryIndex local_idx;
    const std::vector<std::int32_t> local_hist{14,  15,   16, 17, 801, kSep, 14, 15, 16, 17,
                                               802, kSep, 10, 11, 12,  13,   14, 15, 16, 17};
    const auto drafts = runtime::ProposeWhisperHistoryDrafts(local_hist, local_idx, &pool, &alice,
                                                             /*conv_id=*/2U, 4U, allowed);
    EXPECT_EQ(drafts, (std::vector<std::int32_t>{501, 502, 503}));
  }

  // 4. Own ambiguous at the SAME match_len as cross (8 == 8) suppresses proposal.
  {
    execution::HistoryIndex local_idx;
    const std::vector<std::int32_t> local_hist{10, 11, 12, 13, 14, 15, 16, 17, 801, kSep,
                                               10, 11, 12, 13, 14, 15, 16, 17, 802, kSep,
                                               10, 11, 12, 13, 14, 15, 16, 17};
    const auto drafts = runtime::ProposeWhisperHistoryDrafts(local_hist, local_idx, &pool, &alice,
                                                             /*conv_id=*/2U, 4U, allowed);
    EXPECT_TRUE(drafts.empty());
  }
}

}  // namespace
}  // namespace llmp
