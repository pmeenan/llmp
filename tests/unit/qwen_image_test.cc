// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The Qwen-Image-2.1 adapter (model/image_pipeline.h): the flow-matching
// schedule against the values diffusers set for the reference run
// (docs/experiments/qwen-image-native, reference.py's sigmas), the tensor
// lists and their binding, the VAE decoder's plan, the rotary tables and
// the timestep's sinusoid by their definitions, and the pixels' rounding.
// The family is the published composition's, frozen in-tree
// (tests/support/image_family.h); its published component artifacts are
// bound where the v1 store holds them (a Spark) and skipped elsewhere.

#include "spec/mappings/qwen_image.h"

#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "artifact/composition.h"
#include "artifact_writer.h"
#include "image_family.h"
#include "image_published.h"
#include "spec/image_spatial.h"
#include "model/image_pipeline.h"

namespace {

namespace md = llmp::model;
namespace fm = llmp::format;

TEST(QwenImage, TheScheduleIsDiffusers) {
  // FlowMatchEulerDiscreteScheduler.sigmas for 40 steps over 4,096 image
  // tokens (float32 values as Python printed them from the reference run).
  const std::array<double, 41> want = {1.0,
                                       0.9869637489318848,
                                       0.97359299659729,
                                       0.9598749279975891,
                                       0.9457955360412598,
                                       0.9313406348228455,
                                       0.9164948463439941,
                                       0.9012421369552612,
                                       0.8855656385421753,
                                       0.8694472312927246,
                                       0.8528681993484497,
                                       0.8358084559440613,
                                       0.8182465434074402,
                                       0.8001601696014404,
                                       0.7815254926681519,
                                       0.7623172402381897,
                                       0.7425084114074707,
                                       0.7220702171325684,
                                       0.7009725570678711,
                                       0.679182767868042,
                                       0.6566662788391113,
                                       0.6333861351013184,
                                       0.6093027591705322,
                                       0.5843738913536072,
                                       0.5585541129112244,
                                       0.5317949056625366,
                                       0.5040440559387207,
                                       0.4752454161643982,
                                       0.4453383684158325,
                                       0.41425788402557373,
                                       0.3819332718849182,
                                       0.3482884168624878,
                                       0.31324076652526855,
                                       0.2767007350921631,
                                       0.2385709285736084,
                                       0.19874519109725952,
                                       0.1571078896522522,
                                       0.11353254318237305,
                                       0.06788057088851929,
                                       0.019999980926513672,
                                       0.0};
  const auto s =
      md::ImageSchedulerSigmas(::llmp::test_support::QwenImageProfile().scheduler, 40, 4096);
  ASSERT_TRUE(s.has_value()) << s.error();
  EXPECT_DOUBLE_EQ(s->mu, 0.6935483870967742);
  ASSERT_EQ(s->sigmas.size(), want.size());
  for (std::size_t i = 0; i < want.size(); ++i) {
    EXPECT_EQ(s->sigmas[i], static_cast<float>(want[i])) << i;
  }
  ASSERT_EQ(s->timesteps.size(), 40U);
  EXPECT_EQ(s->timesteps[1], 986.9637451171875f);
  const auto one =
      md::ImageSchedulerSigmas(::llmp::test_support::QwenImageProfile().scheduler, 1, 4096);
  ASSERT_TRUE(one);
  EXPECT_EQ(one->sigmas, (std::vector<float>{1.F, 0.F}));
  EXPECT_EQ(one->timesteps, (std::vector<float>{1000.F}));
  const auto many =
      md::ImageSchedulerSigmas(::llmp::test_support::QwenImageProfile().scheduler, 1001, 4096);
  ASSERT_TRUE(many);
  ASSERT_EQ(many->sigmas.size(), 1002U);
  EXPECT_EQ(many->sigmas.front(), 1.F);
  EXPECT_EQ(many->sigmas.back(), 0.F);
  for (std::size_t i = 1; i < many->sigmas.size(); ++i) {
    EXPECT_TRUE(std::isfinite(many->sigmas[i]));
    EXPECT_LE(many->sigmas[i], many->sigmas[i - 1]);
  }
  EXPECT_FALSE(
      md::ImageSchedulerSigmas(::llmp::test_support::QwenImageProfile().scheduler, 0, 4096));
  EXPECT_FALSE(
      md::ImageSchedulerSigmas(::llmp::test_support::QwenImageProfile().scheduler, 2, UINT32_MAX));
}

TEST(QwenImage, TensorListsNameTheCheckpoint) {
  const md::ImageProfile& p = ::llmp::test_support::QwenImageProfile();
  const auto text = md::TextEncoderTensors(p.text, ::llmp::test_support::QwenImageNames().text);
  ASSERT_EQ(text.size(), 1 + (36 * static_cast<std::size_t>(md::TextTensor::kCount)));
  EXPECT_EQ(text[0].name, "model.language_model.embed_tokens.weight");
  EXPECT_EQ(text[1 + static_cast<std::size_t>(md::TextTensor::kK)].shape,
            (std::vector<std::uint64_t>{1024, 4096}));
  const auto dit = md::DenoiserTensors(p.denoiser, ::llmp::test_support::QwenImageNames().denoiser);
  ASSERT_EQ(dit.size(), static_cast<std::size_t>(md::DenoiserGlobal::kCount) +
                            (32 * static_cast<std::size_t>(md::BlockTensor::kCount)));
  EXPECT_EQ(dit[static_cast<std::size_t>(md::DenoiserGlobal::kModulation)].shape,
            (std::vector<std::uint64_t>{16384, 4096}));
  EXPECT_EQ(dit.back().name, "transformer_blocks.31.img_mlp.out.weight");
  const auto vae = md::VaeDecoderTensors(p.vae, ::llmp::test_support::QwenImageNames().vae);
  for (const auto& t : vae) {
    EXPECT_EQ(t.dtype, "F32") << t.name;
    EXPECT_TRUE(t.name.starts_with("decoder.") || t.name.starts_with("post_quant_conv")) << t.name;
  }
}

TEST(QwenImage, BindingRefusesWhatTheProfileDoesNotRead) {
  const std::vector<md::ImageTensor> tensors = {{"a.weight", "BF16", {4, 2}},
                                                {"b.weight", "F32", {3}}};
  std::vector<md::ImageResource> resources = {{{"b.weight"}, "plain", "F32", {3}},
                                              {{"a.weight", "alias"}, "plain", "BF16", {4, 2}}};
  const auto bound = md::BindImageComponent(tensors, "Arch", "Arch", resources);
  ASSERT_TRUE(bound.has_value()) << bound.error();
  EXPECT_EQ(*bound, (std::vector<std::uint32_t>{1, 0}));
  EXPECT_FALSE(md::BindImageComponent(tensors, "Arch", "Other", resources).has_value());
  resources[0].dtype = "BF16";
  EXPECT_FALSE(md::BindImageComponent(tensors, "Arch", "Arch", resources).has_value());
  resources[0].dtype = "F32";
  resources[1].shape = {2, 4};
  EXPECT_FALSE(md::BindImageComponent(tensors, "Arch", "Arch", resources).has_value());
  resources[1].shape = {4, 2};
  resources[1].family = "ggml";
  EXPECT_FALSE(md::BindImageComponent(tensors, "Arch", "Arch", resources).has_value());
  auto q4 = fm::TensorFormat{};
  q4.encoding = fm::Encoding::kQ4_K;
  q4.layout = fm::Layout::kGgmlBlocks;
  q4.shape.rank = 2;
  q4.shape.ne[0] = 256;
  q4.shape.ne[1] = 2;
  resources[1].family = "other";
  resources[1].shape = {2, 256};
  resources[1].actual_format = q4;
  const std::vector<md::ImageTensor> quantized = {{"a.weight", "BF16", {2, 256}}};
  const auto encoded = md::BindImageComponent(quantized, "Arch", "Arch", resources);
  ASSERT_TRUE(encoded.has_value()) << encoded.error();
  EXPECT_EQ(*encoded, (std::vector<std::uint32_t>{1}));
  resources[1].actual_format->shape.rank = 5;
  EXPECT_FALSE(md::BindImageComponent(quantized, "Arch", "Arch", resources).has_value());
  resources[1].actual_format = q4;
  resources[1].actual_format->layout = fm::Layout::kScaleAtoms;
  EXPECT_FALSE(md::BindImageComponent(quantized, "Arch", "Arch", resources).has_value());
  resources[1].actual_format = q4;
  const std::vector<md::ImageTensor> wrong_actual_shape = {{"a.weight", "BF16", {2, 128}}};
  EXPECT_FALSE(md::BindImageComponent(wrong_actual_shape, "Arch", "Arch", resources).has_value());
  resources[1].part = fm::PartRole::kCodes;
  EXPECT_FALSE(md::BindImageComponent(quantized, "Arch", "Arch", resources).has_value());
  resources.pop_back();
  EXPECT_FALSE(md::BindImageComponent(tensors, "Arch", "Arch", resources).has_value());
}

TEST(QwenImage, TheVaePlanUpsamplesSixteenFold) {
  const md::ImageVaeProfile& p = ::llmp::test_support::QwenImageProfile().vae;
  const auto tensors = md::VaeDecoderTensors(p, ::llmp::test_support::QwenImageNames().vae);
  const auto steps = md::VaeDecoderPlan(p, 64, 64);
  int upsamples = 0;
  int dupups = 0;
  for (const md::VaeStep& s : steps) {
    upsamples += s.kind == md::VaeStep::Kind::kUpsample ? 1 : 0;
    dupups += s.kind == md::VaeStep::Kind::kAddDupUp ? 1 : 0;
    EXPECT_LT(s.weight, static_cast<std::int32_t>(tensors.size()));
    EXPECT_LT(s.bias, static_cast<std::int32_t>(tensors.size()));
    EXPECT_LT(s.in, md::kVaeBuffers);
    EXPECT_LT(s.out, md::kVaeBuffers);
    if (s.kind == md::VaeStep::Kind::kConv3x3 || s.kind == md::VaeStep::Kind::kConv1x1) {
      const auto& w = tensors[static_cast<std::size_t>(s.weight)].shape;
      EXPECT_EQ(w[0], s.out_channels);
      EXPECT_EQ(w[1], s.in_channels);
    }
  }
  EXPECT_EQ(upsamples, 4);
  EXPECT_EQ(dupups, 4);
  // The first step is post_quant_conv on the 64-channel latent; the last
  // writes the 4 output channels at 1024 x 1024 into x.
  EXPECT_EQ(steps.front().in_channels, 64U);
  EXPECT_EQ(steps.back().out_channels, 4U);
  EXPECT_EQ(steps.back().height, 1024U);
  EXPECT_EQ(steps.back().out, md::kVaeX);
  // The last two up blocks' shortcuts are temporal (factor 2) then spatial only.
  std::vector<std::uint32_t> factors;
  for (const md::VaeStep& s : steps) {
    if (s.kind == md::VaeStep::Kind::kAddDupUp) {
      factors.push_back(s.factor_t);
    }
  }
  EXPECT_EQ(factors, (std::vector<std::uint32_t>{2, 2, 2, 1}));
}

TEST(QwenImage, RotaryTablesFollowTheirDefinitions) {
  const md::ImageDenoiserProfile& d = ::llmp::test_support::QwenImageProfile().denoiser;
  const std::uint32_t text = 3;
  const std::uint32_t grid = 4;
  const auto f = md::ImageDenoiserRotary(d, text, grid);
  ASSERT_EQ(f.size(), (text + (grid * grid)) * 64U * 2U);
  // Row 0 is position 0 on every axis: cos 1, sin 0.
  for (std::size_t k = 0; k < 64; ++k) {
    EXPECT_EQ(f[2 * k], 1.0f);
    EXPECT_EQ(f[(2 * k) + 1], 0.0f);
  }
  // The image's first token: frame 3, height -2, width -2 (a grid of 4
  // centred on 0); the frame axis' first pair turns by 3 radians.
  const std::size_t row = text;
  EXPECT_FLOAT_EQ(f[row * 128], std::cos(3.0f));
  // Height's first pair (pair 8) turns by -2.
  EXPECT_FLOAT_EQ(f[(row * 128) + 16], std::cos(-2.0f));
  EXPECT_FLOAT_EQ(f[(row * 128) + 17], std::sin(-2.0f));
  // Text rotary: position 2, the first frequency is 1 (theta^0).
  const auto t = md::ImageTextRotary(::llmp::test_support::QwenImageProfile().text, 3);
  EXPECT_EQ(t.cos[std::size_t{2} * 128], md::ToBf16(std::cos(2.0f)));
  EXPECT_EQ(t.sin[(std::size_t{2} * 128) + 64], md::ToBf16(std::sin(2.0f)));
}

TEST(QwenImage, RectangularOddAxesRetainIndependentSourceCenters) {
  // Independent explicit source coordinates, height3/width5: [-2,-1,0] and
  // [-3,-2,-1,0,1]. Text precedes image and freezes its frame coordinate.
  constexpr std::array<std::int32_t, 3> ys{-2, -1, 0};
  constexpr std::array<std::int32_t, 5> xs{-3, -2, -1, 0, 1};
  EXPECT_EQ(md::ImageDenoiserPosition(2, 3, 5, 1), (std::array<std::int32_t, 3>{1, 1, 1}));
  for (std::uint32_t y = 0; y < 3; ++y)
    for (std::uint32_t x = 0; x < 5; ++x) {
      EXPECT_EQ(md::ImageDenoiserPosition(2, 3, 5, 2 + y * 5 + x),
                (std::array<std::int32_t, 3>{2, ys[y], xs[x]}));
      EXPECT_EQ(md::ImageDenoiserPosition(2, 5, 3, 2 + x * 3 + y),
                (std::array<std::int32_t, 3>{2, xs[x], ys[y]}));
    }
}

TEST(QwenImage, TimestepSinusoidAndPixelsRoundAsDiffusers) {
  const md::ImageDenoiserProfile& d = ::llmp::test_support::QwenImageProfile().denoiser;
  const auto s = md::ImageTimestepSinusoid(d, 1000.0f);
  ASSERT_EQ(s.size(), 512U);
  EXPECT_EQ(s[0], md::ToBf16(std::cos(1000.0f)));  // freq 1: cos(1000)
  EXPECT_EQ(s[128], md::ToBf16(std::sin(1000.0f)));
  EXPECT_EQ(s[256], md::ToBf16(1.0f));  // the t = 0 row
  EXPECT_EQ(s[256 + 128], md::ToBf16(0.0f));
  // -1 -> 0, 1 -> 255, 0 -> 127.5 -> 128 (half to even), beyond 1 clamps.
  const std::vector<std::uint16_t> decoded = {md::ToBf16(-1.0f), md::ToBf16(1.0f), md::ToBf16(0.0f),
                                              md::ToBf16(3.0f)};
  const auto px = md::ImagePixels(decoded, 1, 2, 2);
  EXPECT_EQ(px, (std::vector<std::uint8_t>{0, 255, 128, 255}));
  EXPECT_EQ(md::ToBf16(1.0f), 0x3f80);
  EXPECT_EQ(md::FromBf16(0x3f80), 1.0f);
}

TEST(QwenImage, InstalledComponentsBind) {
  // The published v1 composition (the pinned map's "qwen-image", in the v1
  // store), its components bound by the frozen family's tensor lists.
  namespace ts = llmp::test_support;
  const auto& mapping = llmp::spec::mappings::QwenImage21Mapping();
  const auto id = ts::QwenImageComposition();
  ASSERT_FALSE(id.empty()) << "the pinned v1 map names no qwen-image";
  const auto root = ts::QwenImagePublished(id);
  std::error_code error;
  if (!std::filesystem::is_directory(root, error))
    GTEST_SKIP() << "no published Qwen-Image composition at " << root;
  auto composition = llmp::artifact::OpenComposition(root, id);
  ASSERT_TRUE(composition.has_value()) << composition.error().ToString();
  ASSERT_EQ(composition->architecture(), mapping.architecture);
  const std::array<std::vector<md::ImageTensor>, 3> tensors = {
      llmp::test_support::QwenImageTextTensors(), llmp::test_support::QwenImageDenoiserTensors(),
      llmp::test_support::QwenImageVaeTensors()};
  ASSERT_EQ(mapping.components.size(), tensors.size());
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const auto* c = composition->Find(mapping.components[i].role);
    ASSERT_NE(c, nullptr) << mapping.components[i].role;
    auto a = llmp::artifact::Artifact::Open(ts::QwenImagePublished(c->artifact));
    ASSERT_TRUE(a.has_value()) << a.error().ToString();
    const auto bound = md::BindImageComponent(tensors[i], c->architecture, *a);
    EXPECT_TRUE(bound.has_value()) << c->role << ": " << bound.error();
  }
}

TEST(QwenImage, BindsV1Artifact) {
  namespace ts = llmp::test;
  namespace fmt = llmp::format;
  const std::filesystem::path store =
      std::filesystem::temp_directory_path() /
      std::format("llmp-test-qwen-image-v1-{}", ::getpid());  // one per process
  std::error_code error;
  std::filesystem::remove_all(store, error);

  ts::V1Plan plan;
  plan.architecture = "toy_arch";
  ts::V1Resource r1;
  r1.name = "weight_a";
  // ne = {128, 64} (in GGML order: innermost first: ne[0]=128, ne[1]=64)
  // which corresponds to outer-to-inner shape {64, 128}
  r1.format.encoding = fmt::Encoding::kBF16;
  r1.format.layout = fmt::Layout::kDense;
  r1.format.shape.rank = 2;
  r1.format.shape.ne[0] = 128;
  r1.format.shape.ne[1] = 64;
  r1.part = fmt::PartRole::kData;

  ts::V1Group group{.kind = llmp::artifact::GroupKind::kLayer, .layer = 0};
  group.resources.push_back(std::move(r1));
  plan.groups.push_back(std::move(group));

  const auto root = ts::Publish(store, ts::Render(plan));
  auto artifact = llmp::artifact::Artifact::Open(root);
  ASSERT_TRUE(artifact.has_value()) << artifact.error().ToString();
  EXPECT_EQ(artifact->format_version(), 1U);

  // Successful binding
  const std::vector<md::ImageTensor> want = {
      {.name = "weight_a", .dtype = "BF16", .shape = {64, 128}},
  };
  auto bound = md::BindImageComponent(want, "toy_arch", *artifact);
  ASSERT_TRUE(bound.has_value()) << bound.error();
  EXPECT_EQ(bound->size(), 1U);

  // Refusal: architecture mismatch
  EXPECT_FALSE(md::BindImageComponent(want, "wrong_arch", *artifact).has_value());

  // Refusal: shape mismatch
  const std::vector<md::ImageTensor> bad_shape = {
      {.name = "weight_a", .dtype = "BF16", .shape = {128, 64}},
  };
  EXPECT_FALSE(md::BindImageComponent(bad_shape, "toy_arch", *artifact).has_value());

  // Refusal: dtype mismatch
  const std::vector<md::ImageTensor> bad_dtype = {
      {.name = "weight_a", .dtype = "F32", .shape = {64, 128}},
  };
  // The artifact's stored format is authoritative; the legacy dtype hint is
  // not allowed to disguise or reject the actual source encoding.
  EXPECT_TRUE(md::BindImageComponent(bad_dtype, "toy_arch", *artifact).has_value());

  // An actual v1 artifact's encoded matrix is bound from its stored format,
  // with no BF16/F32 reconstruction in the image adapter.
  ts::V1Plan q4_plan = plan;
  auto& encoded_resource = q4_plan.groups.front().resources.front();
  encoded_resource.format.encoding = llmp::format::Encoding::kQ4_K;
  encoded_resource.format.layout = llmp::format::Layout::kGgmlBlocks;
  encoded_resource.format.shape.rank = 2;
  encoded_resource.format.shape.ne[0] = 256;
  encoded_resource.format.shape.ne[1] = 2;
  const auto q4_root = ts::Publish(store, ts::Render(q4_plan));
  auto q4_artifact = llmp::artifact::Artifact::Open(q4_root);
  ASSERT_TRUE(q4_artifact.has_value()) << q4_artifact.error().ToString();
  const std::vector<md::ImageTensor> encoded_weight = {
      {.name = "weight_a", .dtype = "F32", .shape = {2, 256}}};
  const auto encoded_binding = md::BindImageComponent(encoded_weight, "toy_arch", *q4_artifact);
  ASSERT_TRUE(encoded_binding.has_value()) << encoded_binding.error();
  EXPECT_EQ(*encoded_binding, (std::vector<std::uint32_t>{0}));

  // Refusal: artifact with folds
  ts::V1Plan plan_with_folds = plan;
  plan_with_folds.folds = {{"norm.plus_one", {"weight_a"}}};
  const auto root_folds = ts::Publish(store, ts::Render(plan_with_folds));
  auto artifact_folds = llmp::artifact::Artifact::Open(root_folds);
  ASSERT_TRUE(artifact_folds.has_value());
  EXPECT_FALSE(md::BindImageComponent(want, "toy_arch", *artifact_folds).has_value());

  std::filesystem::remove_all(store, error);
}

TEST(QwenImage, EditDimensionsPositionsMaskMRoPEAndSpecs) {
  // 1. CalculateQwenImageDimensions
  EXPECT_EQ(md::CalculateQwenImageDimensions(512ULL * 512, 256, 256), (std::pair{512U, 512U}));
  EXPECT_EQ(md::CalculateQwenImageDimensions(1024ULL * 1024, 1920, 1080),
            (std::pair{1376U, 768U}));
  EXPECT_EQ(md::CalculateQwenImageDimensions(1024ULL * 1024, 1080, 1920),
            (std::pair{768U, 1376U}));

  // 2. Edit positions & block-causal mask: 0 conds == T2I
  const auto t2i_pos = md::ImageDenoiserEditPositions(5, {}, 4, 4);
  ASSERT_EQ(t2i_pos.size(), 5U + 16U);
  for (std::uint32_t r = 0; r < t2i_pos.size(); ++r) {
    EXPECT_EQ(t2i_pos[r], md::ImageDenoiserPosition(5, 4, 4, r));
  }

  // 3. Edit positions & block-causal mask with 2 adjacent condition images:
  //    text_rows = 6: [text0 (2), img1_pad (1 -> 2x2=4 latents), img2_pad (1 -> 2x2=4 latents), text1 (2)]
  //    plus target 2x2 = 4 latents -> joint = 2 + 4 + 4 + 2 + 4 = 16.
  const std::array<md::ConditionImageLayout, 2> conds{
      md::ConditionImageLayout{.text_slot_start = 2, .merged_tokens = 1, .latent_height = 2, .latent_width = 2},
      md::ConditionImageLayout{.text_slot_start = 3, .merged_tokens = 1, .latent_height = 2, .latent_width = 2}};
  const auto edit_pos = md::ImageDenoiserEditPositions(6, conds, 2, 2);
  ASSERT_EQ(edit_pos.size(), 16U);
  // Text0 at 0, 1: (0,0,0), (1,1,1)
  EXPECT_EQ(edit_pos[0], (std::array<std::int32_t, 3>{0, 0, 0}));
  EXPECT_EQ(edit_pos[1], (std::array<std::int32_t, 3>{1, 1, 1}));
  // Cond1 at 2..5: frame=2, h/w in {-1, 0}
  EXPECT_EQ(edit_pos[2], (std::array<std::int32_t, 3>{2, -1, -1}));
  EXPECT_EQ(edit_pos[5], (std::array<std::int32_t, 3>{2, 0, 0}));
  // Cond2 at 6..9: frame=2+max(2,2)=4
  EXPECT_EQ(edit_pos[6], (std::array<std::int32_t, 3>{4, -1, -1}));
  // Text1 at 10, 11: frame=4+2=6, 7
  EXPECT_EQ(edit_pos[10], (std::array<std::int32_t, 3>{6, 6, 6}));
  EXPECT_EQ(edit_pos[11], (std::array<std::int32_t, 3>{7, 7, 7}));
  // Target at 12..15: frame=8
  EXPECT_EQ(edit_pos[12], (std::array<std::int32_t, 3>{8, -1, -1}));

  const auto mask = md::ImageDenoiserEditMask(6, conds, 2, 2);
  ASSERT_EQ(mask.size(), 16U * 16U);
  // Within cond1 (2..5): bidirectional (q=2 sees k=5).
  EXPECT_EQ(mask[2 * 16 + 5], 0.0f);
  // Across adjacent cond1 and cond2: causal only (q=2 does NOT see k=6; q=6 DOES see k=2).
  EXPECT_TRUE(std::isinf(mask[2 * 16 + 6]) && mask[2 * 16 + 6] < 0.0f);
  EXPECT_EQ(mask[6 * 16 + 2], 0.0f);
  // Target (12..15) sees everything and is bidirectional internally.
  EXPECT_EQ(mask[12 * 16 + 15], 0.0f);
  EXPECT_EQ(mask[12 * 16 + 0], 0.0f);

  // 4. Qwen3-VL 4-section M-RoPE positions
  const std::array<md::ConditionImageLayout, 1> pre_cond{
      md::ConditionImageLayout{.text_slot_start = 2, .merged_tokens = 4, .latent_height = 4, .latent_width = 4}};
  const auto mrope = md::ImageTextEditMRoPEPositions(8, pre_cond);
  ASSERT_EQ(mrope.size(), 8U);
  EXPECT_EQ(mrope[1], (std::array<std::int32_t, 4>{1, 1, 1, 0}));
  EXPECT_EQ(mrope[2], (std::array<std::int32_t, 4>{2, 2, 2, 0}));
  EXPECT_EQ(mrope[3], (std::array<std::int32_t, 4>{2, 2, 3, 0}));
  EXPECT_EQ(mrope[4], (std::array<std::int32_t, 4>{2, 3, 2, 0}));
  EXPECT_EQ(mrope[5], (std::array<std::int32_t, 4>{2, 3, 3, 0}));
  // Next text token after 2x2 merged grid advances by max(2, 2) = 2 -> position 4.
  EXPECT_EQ(mrope[6], (std::array<std::int32_t, 4>{4, 4, 4, 0}));

  // 5. Tensor counts match Qwen-Image-2.1 checkpoint (98 VAE encoder, 351 vision tower).
  const auto vae_enc_tensors = md::VaeEncoderTensors(md::ImageVaeEncoderProfile{});
  EXPECT_EQ(vae_enc_tensors.size(), 98U);
  const auto vis_tensors = md::VisionTowerTensors(md::ImageVisionTowerProfile{});
  EXPECT_EQ(vis_tensors.size(), 351U);

  // 6. Spec builders validate cleanly.
  const auto vae_enc_spec = llmp::spec::ImageVaeEncoderSpec(md::ImageVaeEncoderProfile{}, 16, 16);
  ASSERT_TRUE(vae_enc_spec.has_value()) << vae_enc_spec.error();
  EXPECT_EQ(vae_enc_spec->exports.size(), 1U);

  const auto vis_spec = llmp::spec::ImageVisionTowerSpec(md::ImageVisionTowerProfile{}, 16, 16);
  ASSERT_TRUE(vis_spec.has_value()) << vis_spec.error();
  EXPECT_EQ(vis_spec->exports.size(), 4U);  // [vis_embeds, ds0, ds1, ds2]

  const auto& family = llmp::test_support::QwenImage();
  const auto text_tensors =
      md::TextEncoderTensors(family.profile.text, family.mapping->names.text);
  const auto text_edit_spec =
      llmp::spec::ImageTextEditSpec(family.profile.text, 10, 2, text_tensors, pre_cond);
  ASSERT_TRUE(text_edit_spec.has_value()) << text_edit_spec.error();
  EXPECT_EQ(text_edit_spec->exports.size(), 1U);

  const auto denoiser_edit_spec = llmp::spec::ImageDenoiserEditSpec(
      family.profile.denoiser, family.mapping->names.denoiser, 6, conds, 16);
  ASSERT_TRUE(denoiser_edit_spec.has_value()) << denoiser_edit_spec.error();
  EXPECT_EQ(denoiser_edit_spec->exports.size(), 2U);
}

}  // namespace
