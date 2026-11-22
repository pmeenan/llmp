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
#include "format/encoding.h"
#include "format/tensor_format.h"
#include "import/checkpoint.h"
#include "import/stage_recipe.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/reference/exec.h"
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
  const auto& dec_map = spec::mappings::WhisperDecoderMapping();
  ASSERT_NE(enc_map.stage_recipe, nullptr);
  ASSERT_NE(dec_map.stage_recipe, nullptr);

  const spec::ModelSpec empty_family{.pipeline = spec::PipelineKind::kImage};
  constexpr std::uint64_t kBudget = std::uint64_t{64} << 20U;
  auto enc_exp = import::ExpandStageRecipe(*enc_map.stage_recipe, empty_family, kBudget, meta,
                                           src_tensors, "safetensors");
  ASSERT_TRUE(enc_exp.has_value()) << enc_exp.error();
  auto dec_exp = import::ExpandStageRecipe(*dec_map.stage_recipe, empty_family, kBudget, meta,
                                           src_tensors, "safetensors");
  ASSERT_TRUE(dec_exp.has_value()) << dec_exp.error();

  // Validate 2-stage kSpeech composition in PipelineStagesOf.
  spec::ModelSpec composed{.pipeline = spec::PipelineKind::kSpeech,
                           .stages = {enc_exp->stage, dec_exp->stage}};
  composed.stages[0].artifact = 1;
  composed.stages[1].artifact = 0;
  spec::Canonicalize(composed);
  ASSERT_TRUE(spec::Validate(composed).has_value());
  auto pipe = spec::PipelineStagesOf(composed);
  ASSERT_TRUE(pipe.has_value()) << pipe.error();
  EXPECT_FALSE(pipe->token.has_value());
  ASSERT_EQ(pipe->typed.size(), 2U);
  EXPECT_EQ(pipe->edges[0].kind, spec::PipelineEdgeKind::kRequest);
  EXPECT_EQ(pipe->edges[1].kind, spec::PipelineEdgeKind::kRequest);

  // Build and execute the tiny Whisper Encoder graph on CPU reference.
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

  // Build and execute the tiny Whisper Decoder graph at bucket B = 6 (<= kMaxTgt),
  // verifying causal invariance when padding tokens past select_pos=2 change.
  spec::ModelSpec dec_model{.pipeline = spec::PipelineKind::kImage, .stages = {dec_exp->stage}};
  const std::array dec_owners{components::SpatialOwner{.owner = 0, .shape = {1, 6, 1, 1}}};
  const std::array dec_ports{
      components::SpatialInput{
          .owner = 0, .slot = 0, .shape = {kMaxSrc, 1, kD, 1}, .encoding = Encoding::kF32},
      components::SpatialInput{
          .owner = 0, .slot = 1, .shape = {1, 1, 1, 1}, .encoding = Encoding::kI32},
  };
  auto dec_sg = components::BuildSpatialStep(
      dec_model, enc_tables, dec_owners, UnlimitedPayment(),
      {.links = dec_exp->stage.links, .input_encoding = Encoding::kI32, .inputs = dec_ports});
  ASSERT_TRUE(dec_sg.has_value()) << dec_sg.error();
  EXPECT_EQ(dec_sg->outputs()[0].shape, (components::SpatialShape{1, 1, kVocab, 1}));

  const auto dec_w = make_weights(*dec_sg);
  const auto enc_out_b = AsBytes<float>(enc_out);
  const std::array<std::int32_t, 1> sel{2};
  const auto sel_b = AsBytes<std::int32_t>(sel);

  const std::array<std::int32_t, 6> toks_a{1, 5, 9, 0, 0, 0};
  const std::array<std::int32_t, 6> toks_b{1, 5, 9, 17, 23, 31};
  const auto ta_b = AsBytes<std::int32_t>(toks_a);
  const auto tb_b = AsBytes<std::int32_t>(toks_b);

  const std::array ins_a{std::span<const std::byte>(ta_b), std::span<const std::byte>(enc_out_b),
                         std::span<const std::byte>(sel_b)};
  const std::array ins_b{std::span<const std::byte>(tb_b), std::span<const std::byte>(enc_out_b),
                         std::span<const std::byte>(sel_b)};
  const auto logits_a = RunRefGraph(*dec_sg, ins_a, dec_w);
  const auto logits_b = RunRefGraph(*dec_sg, ins_b, dec_w);
  ASSERT_EQ(logits_a.size(), static_cast<std::size_t>(kVocab));
  ASSERT_EQ(logits_b.size(), static_cast<std::size_t>(kVocab));
  for (std::size_t i = 0; i < logits_a.size(); ++i) {
    EXPECT_TRUE(std::isfinite(logits_a[i]));
    EXPECT_NEAR(logits_a[i], logits_b[i], 1e-6F) << "causal leak at vocab " << i;
  }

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

}  // namespace
}  // namespace llmp
