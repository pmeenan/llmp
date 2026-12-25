// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/llm_policy.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>

#include "runtime/component_domain.h"

namespace {
namespace rt = llmp::runtime;

rt::LlmSourceCapabilities Source() {
  return {.batching = {.max_segments = 16, .join_prefill = true, .mixed_heads = true},
          .context = 8192,
          .max_rows = 128,
          .indexed_masks = true};
}
constexpr llmp::kernels::BackendCapabilities kBackend{
    .owner_lanes = 4, .device_tokens = true, .indexed_masks = true};
rt::LlmPolicyRequest Request() {
  return {.owners = 4, .read_align = 256, .wave_lanes = true, .lookahead = 3};
}

// The read buckets a request names are the policy's (the slots' and the
// composer's, runtime/component_build.cc); none by default.
TEST(LlmServingPolicyTest, CarriesTheRequestedReadBuckets) {
  auto request = Request();
  const auto plain = rt::LlmServingPolicy::Resolve(Source(), kBackend, request);
  ASSERT_TRUE(plain) << plain.error();
  EXPECT_EQ(plain->read_buckets(), 0U);
  request.read_buckets = 4;
  const auto bucketed = rt::LlmServingPolicy::Resolve(Source(), kBackend, request);
  ASSERT_TRUE(bucketed) << bucketed.error();
  EXPECT_EQ(bucketed->read_buckets(), 4U);
  EXPECT_EQ(bucketed->read_align(), 256U);
}

TEST(LlmServingPolicyTest, ActualCapabilitiesAndPreferencesDetermineOneOwnedValue) {
  auto source = Source();
  auto request = Request();
  const auto policy = rt::LlmServingPolicy::Resolve(source, kBackend, request);
  ASSERT_TRUE(policy) << policy.error();
  source.batching.max_segments = 1;
  request.owners = 1;
  EXPECT_EQ(policy->owners(), 4U);
  EXPECT_EQ(policy->batching().max_segments, 4U);
  EXPECT_EQ(policy->batching().max_segment_rows, 128U);
  EXPECT_TRUE(policy->batching().join_prefill);
  EXPECT_EQ(policy->lanes().count, 4U);
  EXPECT_TRUE(policy->device_tokens());
  EXPECT_TRUE(policy->indexed_masks());
  EXPECT_EQ(policy->lookahead(), 3U);
}

// A backend's real per-step bound splits joined prompt steps, never refuses
// them, and a rule's own tighter bound stays (D2f-2d).
TEST(LlmServingPolicyTest, TheBackendsJoinedRowBoundCapsJoinedPromptSteps) {
  auto backend = kBackend;
  EXPECT_EQ(
      rt::LlmServingPolicy::Resolve(Source(), backend, Request())->batching().max_prompt_step_rows,
      0U);
  backend.max_joined_rows = 25344;
  auto policy = rt::LlmServingPolicy::Resolve(Source(), backend, Request());
  ASSERT_TRUE(policy) << policy.error();
  EXPECT_EQ(policy->batching().max_prompt_step_rows, 25344U);
  auto request = Request();
  request.joined_prompt_rows = 2048;
  policy = rt::LlmServingPolicy::Resolve(Source(), backend, request);
  ASSERT_TRUE(policy) << policy.error();
  EXPECT_EQ(policy->batching().max_prompt_step_rows, 2048U);
  // One owner's chunk beyond the bound splits too (a user's 32,768 override).
  auto wide = Source();
  wide.context = 65536;
  wide.max_rows = 32768;
  wide.batching.max_segment_rows = 32768;
  policy = rt::LlmServingPolicy::Resolve(wide, backend, Request());
  ASSERT_TRUE(policy) << policy.error();
  EXPECT_EQ(policy->batching().max_segment_rows, 25344U);
}

TEST(LlmServingPolicyTest, DisablingLanesRemovesTheirActualWorkspace) {
  auto request = Request();
  request.wave_lanes = false;
  const auto policy = rt::LlmServingPolicy::Resolve(Source(), kBackend, request);
  ASSERT_TRUE(policy) << policy.error();
  EXPECT_EQ(policy->lanes().count, 0U);
}

TEST(LlmServingPolicyTest, ParallelBranchesEnableLanesAtAllSegmentCounts) {
  auto source = Source();
  source.parallel_branches = true;
  auto request = Request();
  request.wave_lanes = false;
  // C4 (max_segments > 1) without wave_lanes gets 1 secondary lane (2 total streams).
  const auto multi = rt::LlmServingPolicy::Resolve(source, kBackend, request);
  ASSERT_TRUE(multi) << multi.error();
  EXPECT_EQ(multi->lanes().count, 1U);
  // C1 (owners_alone -> max_segments == 1) also gets 1 secondary lane (2 total streams).
  request.owners_alone = true;
  const auto solo = rt::LlmServingPolicy::Resolve(source, kBackend, request);
  ASSERT_TRUE(solo) << solo.error();
  EXPECT_EQ(solo->batching().max_segments, 1U);
  EXPECT_EQ(solo->lanes().count, 1U);
  // With wave_lanes at max_segments > 1, full owner_lanes (4) is preserved.
  request.owners_alone = false;
  request.wave_lanes = true;
  const auto wave = rt::LlmServingPolicy::Resolve(source, kBackend, request);
  ASSERT_TRUE(wave) << wave.error();
  EXPECT_EQ(wave->lanes().count, kBackend.owner_lanes);
}

TEST(LlmServingPolicyTest, ASettingCannotSupplyAbsentBackendSupport) {
  auto backend = kBackend;
  backend.owner_lanes = 0;
  EXPECT_FALSE(rt::LlmServingPolicy::Resolve(Source(), backend, Request()));
  auto request = Request();
  request.wave_lanes = false;
  backend.device_tokens = false;
  backend.indexed_masks = false;
  const auto policy = rt::LlmServingPolicy::Resolve(Source(), backend, request);
  ASSERT_TRUE(policy) << policy.error();
  EXPECT_FALSE(policy->device_tokens());
  EXPECT_FALSE(policy->indexed_masks());
}

TEST(LlmServingPolicyTest, ActualComponentAndAdmittedCompositionBoundsStayEffective) {
  auto source = Source();
  source.batching.max_segments = 2;
  source.batching.max_segment_rows = 64;
  source.indexed_masks = false;
  auto request = Request();
  request.owners_alone = true;
  request.prompts_alone = true;
  const auto policy = rt::LlmServingPolicy::Resolve(source, kBackend, request);
  ASSERT_TRUE(policy) << policy.error();
  EXPECT_EQ(policy->owners(), 4U);  // Four conversations; one physical owner per step.
  EXPECT_EQ(policy->batching().max_segments, 1U);
  EXPECT_EQ(policy->batching().max_segment_rows, 64U);
  EXPECT_FALSE(policy->batching().join_prefill);
  EXPECT_FALSE(policy->indexed_masks());
  EXPECT_EQ(policy->lanes().count, 0U);
}

// The admitted rule's joined prompt bound reaches the composer, the tighter
// of it and the components' own (slice J1b); none leaves the step unbounded.
TEST(LlmServingPolicyTest, JoinedPromptRowBoundIsTheTighter) {
  auto source = Source();
  auto request = Request();
  auto policy = rt::LlmServingPolicy::Resolve(source, kBackend, request);
  ASSERT_TRUE(policy) << policy.error();
  EXPECT_EQ(policy->batching().max_prompt_step_rows, 0U);
  request.joined_prompt_rows = 2048;
  policy = rt::LlmServingPolicy::Resolve(source, kBackend, request);
  ASSERT_TRUE(policy) << policy.error();
  EXPECT_EQ(policy->batching().max_prompt_step_rows, 2048U);
  source.batching.max_prompt_step_rows = 1024;
  policy = rt::LlmServingPolicy::Resolve(source, kBackend, request);
  ASSERT_TRUE(policy) << policy.error();
  EXPECT_EQ(policy->batching().max_prompt_step_rows, 1024U);
}

TEST(LlmServingPolicyTest, MalformedPhysicalDeclarationsFailBeforeAssembly) {
  auto source = Source();
  source.max_rows = source.context + 1;
  EXPECT_FALSE(rt::LlmServingPolicy::Resolve(source, kBackend, Request()));
  auto request = Request();
  request.read_align = 257;
  EXPECT_FALSE(rt::LlmServingPolicy::Resolve(Source(), kBackend, request));
  auto backend = kBackend;
  backend.owner_lanes = 5;
  EXPECT_FALSE(rt::LlmServingPolicy::Resolve(Source(), backend, Request()));
  backend.owner_lanes = 0;
  EXPECT_FALSE(rt::LlmServingPolicy::Resolve(Source(), backend, Request()));
}

TEST(LlmServingPolicyTest, AnExplicitDomainCannotManufacturePhysicalStageOrOwnerCapacity) {
  namespace en = llmp::engine;
  namespace md = llmp::model;
  namespace pl = llmp::planner;
  auto domain =
      en::NumericalDomain::Create({{.stage = 0,
                                    .name = "target",
                                    .uses = {en::NumericalUse::kPrompt, en::NumericalUse::kDecode},
                                    .phases = {{.phase = pl::Phase::kPrefill,
                                                .max_owners = 4,
                                                .max_owner_rows = 64,
                                                .max_total_rows = 256}}}});
  ASSERT_TRUE(domain) << domain.error();
  std::array<md::StateLayoutDerived, 1> layouts{};
  layouts[0].context = 8192;
  layouts[0].max_rows = 128;
  std::array batching{Source().batching};
  EXPECT_TRUE(rt::ValidateServingEnvelope(*domain, layouts, batching, 4));
  EXPECT_FALSE(rt::ValidateServingEnvelope(*domain, layouts, batching, 2));
  batching[0].max_segments = 2;
  EXPECT_FALSE(rt::ValidateServingEnvelope(*domain, layouts, batching, 4));
  batching[0].max_segments = 16;
  batching[0].max_step_rows = 128;
  EXPECT_FALSE(rt::ValidateServingEnvelope(*domain, layouts, batching, 4));
  batching[0].max_step_rows = 0;
  layouts[0].max_rows = 32;
  EXPECT_FALSE(rt::ValidateServingEnvelope(*domain, layouts, batching, 4));
  EXPECT_FALSE(rt::ValidateServingEnvelope(*domain, {}, batching, 4));
}

TEST(ComponentSetupTest, ShiftedHcMeasuresShortPrefillBeforeTheFusedChunk) {
  std::array<llmp::model::StateLayoutDerived, 1> layouts{};
  layouts[0].context = 512;
  std::array batching{Source().batching};
  for (const auto chunk : {16U, 32U, 33U, 256U, 288U, 289U}) {
    SCOPED_TRACE(chunk);
    layouts[0].max_rows = chunk;
    batching[0].max_step_rows = chunk;
    for (const auto owners : {1U, 4U}) {
      SCOPED_TRACE(owners);
      const auto shapes =
          rt::ComponentSetupShapes(layouts, batching, owners, 256, {}, nullptr, {}, true, false,
                                   false, false, false, false, true, false, /*shifted_hc=*/true);
      ASSERT_TRUE(shapes) << shapes.error();
      for (const bool greedy : {false, true}) {
        for (unsigned width = 1; width <= owners; ++width) {
          const auto has_prefill = [&](unsigned rows) {
            return std::ranges::any_of(*shapes, [=](const auto& shape) {
              return shape.phase == llmp::planner::Phase::kPrefill && shape.rows() == rows &&
                     shape.segments.size() == width && shape.segments.front().greedy == greedy;
            });
          };
          EXPECT_TRUE(has_prefill(width * (chunk / width)));
          EXPECT_EQ(has_prefill(width * (32U / width)), chunk >= 32 && chunk <= 288);
        }
      }
    }
  }
}

TEST(ComponentSetupTest, AutomaticMeasurementsFollowTheActualScheduleAndComponentRowBound) {
  namespace md = llmp::model;
  namespace pl = llmp::planner;
  std::array<md::StateLayoutDerived, 1> layouts{};
  layouts[0].context = 8192;
  layouts[0].max_rows = 128;
  std::array batching{Source().batching};
  batching[0].max_step_rows = 32;
  const auto measured = rt::ComponentSetupShapes(layouts, batching, 4, 256, {});
  ASSERT_TRUE(measured) << measured.error();
  EXPECT_EQ(measured->size(), 12U);  // Four prompt widths and two decode widths, both modes.
  for (const auto width : {2U, 3U, 4U}) {
    for (const bool greedy : {false, true}) {
      EXPECT_TRUE(std::ranges::any_of(*measured, [=](const auto& shape) {
        return shape.phase == pl::Phase::kPrefill && shape.segments.size() == width &&
               shape.segments.front().greedy == greedy && shape.rows() == width * (32U / width);
      }));
    }
  }
  for (const bool greedy : {false, true})
    EXPECT_TRUE(std::ranges::any_of(*measured, [greedy](const auto& shape) {
      return shape.phase == pl::Phase::kPrefill && shape.segments.front().greedy == greedy;
    }));
  for (const auto& shape : *measured) {
    EXPECT_LE(shape.rows(), 32U);
    EXPECT_NE(shape.phase, pl::Phase::kScore);  // Legal Score != eagerly paid batch output.
    for (const auto& segment : shape.segments) {
      EXPECT_EQ(segment.read_cells, 8192U);
      EXPECT_EQ(segment.past + segment.rows, 8192U);
      EXPECT_EQ(segment.outputs, 1U);
    }
  }
}

// T6a-2: a build that samples on the device measures its sampled plain
// decode steps (lone and joined) beside the greedy ones.
TEST(ComponentSetupTest, DeviceSamplingMeasuresSampledDecodeLoneAndJoined) {
  namespace md = llmp::model;
  namespace pl = llmp::planner;
  std::array<md::StateLayoutDerived, 1> layouts{};
  layouts[0].context = 8192;
  layouts[0].max_rows = 128;
  std::array batching{Source().batching};
  batching[0].max_step_rows = 32;
  const auto plain = rt::ComponentSetupShapes(layouts, batching, 4, 256, {});
  const auto sampled = rt::ComponentSetupShapes(layouts, batching, 4, 256, {}, nullptr, {}, true,
                                                false, false, true);
  ASSERT_TRUE(plain) << plain.error();
  ASSERT_TRUE(sampled) << sampled.error();
  EXPECT_EQ(sampled->size(), plain->size() + 2);
  std::vector<std::size_t> widths;
  for (const auto& shape : *sampled) {
    const bool any = std::ranges::any_of(shape.segments, [](const auto& s) { return s.sampled; });
    if (!any) continue;
    EXPECT_EQ(shape.phase, pl::Phase::kDecode);
    for (const auto& segment : shape.segments) {
      EXPECT_TRUE(segment.sampled && segment.greedy);
      EXPECT_EQ(segment.rows, 1U);
    }
    widths.push_back(shape.segments.size());
  }
  std::ranges::sort(widths);
  EXPECT_EQ(widths, (std::vector<std::size_t>{1, 4}));
  for (const auto& shape : *plain)
    for (const auto& segment : shape.segments) EXPECT_FALSE(segment.sampled);
}

TEST(ComponentSetupTest, ExactDiagnosticShapesAreOwnedAndNeverManufactureWiderSupport) {
  namespace en = llmp::engine;
  namespace md = llmp::model;
  namespace pl = llmp::planner;
  auto domain = en::NumericalDomain::Create({{.stage = 0,
                                              .name = "target",
                                              .uses = {en::NumericalUse::kScore},
                                              .phases = {{.phase = pl::Phase::kPrefill,
                                                          .max_owners = 4,
                                                          .max_owner_rows = 2,
                                                          .max_total_rows = 8},
                                                         {.phase = pl::Phase::kDecode,
                                                          .max_owners = 4,
                                                          .max_owner_rows = 1,
                                                          .max_total_rows = 4},
                                                         {.phase = pl::Phase::kScore,
                                                          .max_owners = 4,
                                                          .max_owner_rows = 2,
                                                          .max_total_rows = 8}}}});
  ASSERT_TRUE(domain) << domain.error();
  std::array<md::StateLayoutDerived, 1> layouts{};
  layouts[0].context = 512;
  layouts[0].max_rows = 2;
  std::array batching{Source().batching};
  pl::StepShape score{.stage = 0,
                      .phase = pl::Phase::kScore,
                      .segments = {},
                      .row_invariant = false,
                      .read_align = 256};
  for (std::uint8_t i = 0; i < 4; ++i)
    score.segments.push_back({.slot = i, .rows = 2, .past = 254, .read_cells = 256, .outputs = 2});
  std::array supplied{score};
  auto shapes = rt::ComponentSetupShapes(layouts, batching, 4, 256, {}, &*domain, supplied);
  ASSERT_TRUE(shapes) << shapes.error();
  const auto found = std::ranges::find(*shapes, score);
  ASSERT_NE(found, shapes->end());
  EXPECT_EQ(found->segments.front().past, 254U);
  supplied.front().segments.front().read_cells = 512;
  EXPECT_EQ(found->segments.front().read_cells, 256U);
  EXPECT_FALSE(rt::ComponentSetupShapes(layouts, batching, 4, 256, {}, nullptr, supplied));
  supplied.front() = score;
  supplied.front().segments.front().rows = 3;
  EXPECT_FALSE(rt::ComponentSetupShapes(layouts, batching, 4, 256, {}, &*domain, supplied));
  supplied.front() = score;
  supplied.front().segments.front().slot = 4;
  EXPECT_FALSE(rt::ComponentSetupShapes(layouts, batching, 4, 256, {}, &*domain, supplied));
  supplied.front() = score;
  supplied.front().segments.front().past = 511;
  EXPECT_FALSE(rt::ComponentSetupShapes(layouts, batching, 4, 256, {}, &*domain, supplied));
  supplied.front() = score;
  supplied.front().segments.front().outputs = 3;
  EXPECT_FALSE(rt::ComponentSetupShapes(layouts, batching, 4, 256, {}, &*domain, supplied));
  supplied.front() = score;
  batching[0].group_segments = 2;
  EXPECT_FALSE(rt::ComponentSetupShapes(layouts, batching, 4, 256, {}, &*domain, supplied));
  batching[0].group_segments = 0;
  supplied.front() = score;
  supplied.front().segments.front().greedy = true;
  EXPECT_FALSE(rt::ComponentSetupShapes(layouts, batching, 4, 256, {}, &*domain, supplied, false));
}

TEST(ComponentSetupTest, TheHistoryVerifyFrontierIsMeasuredAndAbsentWithoutIt) {
  namespace en = llmp::engine;
  namespace md = llmp::model;
  namespace pl = llmp::planner;
  std::array<md::StateLayoutDerived, 1> layouts{};
  layouts[0].context = 512;
  layouts[0].max_rows = 8;
  std::array batching{Source().batching};
  const en::DecodingMode history{.kind = en::DecodingMode::Kind::kSpeculative,
                                 .drafters = {},
                                 .combine = en::DecodingMode::Drafters::kCascade,
                                 .row_invariant = false,
                                 .history_depth = 3};
  EXPECT_EQ(history.verify_rows(), 4U);
  const auto shapes =
      rt::ComponentSetupShapes(layouts, batching, 4, 256, history, nullptr, {}, true);
  ASSERT_TRUE(shapes) << shapes.error();
  for (const bool greedy : {false, true}) {
    EXPECT_TRUE(std::ranges::any_of(*shapes, [greedy](const auto& shape) {
      return shape.stage == 0 && shape.phase == pl::Phase::kVerify && shape.segments.size() == 4 &&
             shape.segments.front().rows == 4 && shape.segments.front().outputs == 4 &&
             shape.segments.front().greedy == greedy;
    })) << greedy;
  }
  // history_rows = 0: the plain mode measures no verify and its shapes are the same
  // as without a mode.
  const en::DecodingMode plain{.kind = en::DecodingMode::Kind::kPlain};
  EXPECT_EQ(plain.verify_rows(), 1U);
  const auto base = rt::ComponentSetupShapes(layouts, batching, 4, 256, {}, nullptr, {}, true);
  const auto none = rt::ComponentSetupShapes(layouts, batching, 4, 256, plain, nullptr, {}, true);
  ASSERT_TRUE(base && none);
  EXPECT_EQ(*base, *none);
  EXPECT_TRUE(std::ranges::none_of(
      *base, [](const auto& shape) { return shape.phase == pl::Phase::kVerify; }));
  // Hybrid mode: verify_rows is max(drafter_depth, history_depth) + 1, not their sum.
  {
    std::array<md::StateLayoutDerived, 2> hybrid_layouts{};
    for (auto& state : hybrid_layouts) {
      state.context = 512;
      state.max_rows = 8;
    }
    std::array hybrid_batching{Source().batching, Source().batching};
    const en::DecodingMode hybrid{.kind = en::DecodingMode::Kind::kSpeculative,
                                  .drafters = {en::DrafterSpec{.stage = 1, .max_depth = 3}},
                                  .combine = en::DecodingMode::Drafters::kCascade,
                                  .row_invariant = false,
                                  .history_depth = 7};
    EXPECT_EQ(hybrid.verify_rows(), 8U);
    const auto hybrid_shapes = rt::ComponentSetupShapes(hybrid_layouts, hybrid_batching, 4, 256,
                                                        hybrid, nullptr, {}, true);
    ASSERT_TRUE(hybrid_shapes) << hybrid_shapes.error();
    EXPECT_TRUE(std::ranges::any_of(*hybrid_shapes, [](const auto& shape) {
      return shape.stage == 0 && shape.phase == pl::Phase::kVerify && shape.segments.size() == 1 &&
             shape.segments.front().rows == 8 && shape.segments.front().outputs == 8;
    }));
    EXPECT_TRUE(std::ranges::any_of(*hybrid_shapes, [](const auto& shape) {
      return shape.stage == 0 && shape.phase == pl::Phase::kVerify && shape.segments.size() == 4 &&
             shape.segments.front().rows == 8 && shape.segments.front().outputs == 8;
    }));
  }
  // Dense H = 15 (verify_rows = 16): emits 1 upper-bound kVerify envelope
  // frontier per width with width >= 2 capped to runtime bounds
  // (rows = 16 at width = 1, rows = 8 at width = 2, rows = 4 at width = 4).
  {
    std::array<md::StateLayoutDerived, 1> dense_layouts{};
    dense_layouts[0].context = 512;
    dense_layouts[0].max_rows = 32;
    const en::DecodingMode dense_history{.kind = en::DecodingMode::Kind::kSpeculative,
                                         .drafters = {},
                                         .combine = en::DecodingMode::Drafters::kCascade,
                                         .row_invariant = false,
                                         .history_depth = 15};
    EXPECT_EQ(dense_history.verify_rows(), 16U);
    const auto collect_verify_rows = [](const std::vector<pl::StepShape>& shapes,
                                        std::size_t width) {
      std::vector<std::uint32_t> out;
      for (const auto& shape : shapes) {
        if (shape.stage == 0 && shape.phase == pl::Phase::kVerify &&
            shape.segments.size() == width && shape.segments.front().greedy) {
          out.push_back(shape.segments.front().rows);
        }
      }
      return out;
    };
    const auto dense_shapes_c4 =
        rt::ComponentSetupShapes(dense_layouts, batching, 4, 256, dense_history, nullptr, {}, true);
    ASSERT_TRUE(dense_shapes_c4) << dense_shapes_c4.error();
    EXPECT_EQ(collect_verify_rows(*dense_shapes_c4, 1U), (std::vector<std::uint32_t>{16U}));
    EXPECT_EQ(collect_verify_rows(*dense_shapes_c4, 4U), (std::vector<std::uint32_t>{4U}));

    const auto dense_shapes_c2 =
        rt::ComponentSetupShapes(dense_layouts, batching, 2, 256, dense_history, nullptr, {}, true);
    ASSERT_TRUE(dense_shapes_c2) << dense_shapes_c2.error();
    EXPECT_EQ(collect_verify_rows(*dense_shapes_c2, 1U), (std::vector<std::uint32_t>{16U}));
    EXPECT_EQ(collect_verify_rows(*dense_shapes_c2, 2U), (std::vector<std::uint32_t>{8U}));

    // Dense H = 7 (!is_moe) is not multi-slot capped in Speculate(), so C=4
    // keeps the full 8-row envelope; MoE H = 7 is capped to 4 rows at C=4.
    en::DecodingMode dense_h7 = dense_history;
    dense_h7.history_depth = 7;
    const auto dense_h7_c4 =
        rt::ComponentSetupShapes(dense_layouts, batching, 4, 256, dense_h7, nullptr, {}, true);
    ASSERT_TRUE(dense_h7_c4) << dense_h7_c4.error();
    EXPECT_EQ(collect_verify_rows(*dense_h7_c4, 4U), (std::vector<std::uint32_t>{8U}));

    en::DecodingMode moe_h7 = dense_h7;
    moe_h7.is_moe = true;
    const auto moe_h7_c4 =
        rt::ComponentSetupShapes(dense_layouts, batching, 4, 256, moe_h7, nullptr, {}, true);
    ASSERT_TRUE(moe_h7_c4) << moe_h7_c4.error();
    EXPECT_EQ(collect_verify_rows(*moe_h7_c4, 4U), (std::vector<std::uint32_t>{4U}));
  }
  // A verify wider than the target's rows is refused.
  layouts[0].max_rows = 3;
  EXPECT_FALSE(rt::ComponentSetupShapes(layouts, batching, 4, 256, history));
}

TEST(ComponentSetupTest, TheCompleteDrafterFrontierIsMeasuredInBothOutputModes) {
  namespace en = llmp::engine;
  namespace md = llmp::model;
  namespace pl = llmp::planner;
  std::array<md::StateLayoutDerived, 2> layouts{};
  for (auto& state : layouts) {
    state.context = 512;
    state.max_rows = 8;
  }
  std::array batching{Source().batching, Source().batching};
  en::DecodingMode mode{.kind = en::DecodingMode::Kind::kSpeculative,
                        .drafters = {{.stage = 1,
                                      .shape = en::DrafterSpec::Shape::kBlock,
                                      .max_depth = 3,
                                      .device_tokens = true}}};
  const auto shapes = rt::ComponentSetupShapes(layouts, batching, 4, 256, mode);
  ASSERT_TRUE(shapes) << shapes.error();
  for (const bool greedy : {false, true}) {
    EXPECT_TRUE(std::ranges::any_of(*shapes, [greedy](const auto& shape) {
      return shape.stage == 0 && shape.phase == pl::Phase::kVerify && shape.segments.size() == 4 &&
             shape.segments.front().rows == 4 && shape.segments.front().outputs == 4 &&
             shape.segments.front().greedy == greedy;
    }));
    EXPECT_TRUE(std::ranges::any_of(*shapes, [greedy](const auto& shape) {
      return shape.stage == 1 && shape.phase == pl::Phase::kDraft && shape.segments.size() == 4 &&
             shape.segments.front().rows == 3 && shape.segments.front().outputs == 3 &&
             shape.segments.front().greedy == greedy;
    }));
  }
  layouts[0].max_rows = 3;
  EXPECT_FALSE(rt::ComponentSetupShapes(layouts, batching, 4, 256, mode));
}

}  // namespace
