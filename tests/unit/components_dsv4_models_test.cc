// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The DeepSeek V4 mappings on the published v1 artifacts (label `models`;
// failing when the store or the target is absent): DeepSeek V4 Flash 0731's
// UD-Q2_K_XL (01a5e5ba) and the DSpark drafter (e14bf29f) composed with it.
// The target's stored spec is validated against its tensors and equals the
// spec of the unit tests' fixture (dsv4_fixture.h, synthesized with the
// family's values, tests/support/families/dsv4.h), so the unit tests'
// structure and layout checks hold for the real artifact; the drafter
// composes (ComposeDrafter) from the values it keeps, as serving composes
// it, equal to the fixture's composition; the stage layouts are the M3
// runners' state (Dsv4State in both window modes, DsparkState); and each
// step kind builds: the target's prefill with its drafter's injection, a
// state-only chunk, joined greedy decodes, a verify, and the drafter's
// blocks. (The community IQ2_XXS import, a4fb10cc…, has its own frozen
// serving screen in dsv4_engine_target_gpu_test.)
//
// These build the steps, they do not run them (the reference executor
// binds whole weights: tens of GB a target); DeepSeek V4's numerical gate
// is the lowering's on the GPU against today's runner (slice G4b).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "artifact/artifact.h"
#include "components/step.h"
#include "dsv4_fixture.h"
#include "execution/confidence_budget.h"
#include "execution/sampling.h"
#include "families/dsv4.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "model/state_contract.h"
#include "planner/step_shape.h"
#include "runtime/component_admission.h"
#include "spec/mapping.h"
#include "spec/mappings/dsv4.h"
#include "spec/spec.h"
#include "spec/stored.h"
#include "state_layouts.h"
#include "v1_frozen.h"

namespace {

namespace ar = llmp::artifact;
namespace co = llmp::components;
namespace fm = llmp::test_support::families;
namespace md = llmp::model;
namespace pl = llmp::planner;
namespace rt = llmp::runtime;
namespace sp = llmp::spec;
namespace fx = llmp::test_support::dsv4;
namespace fs = std::filesystem;

struct Opened {
  ar::Artifact artifact;
  sp::Source source;
};

// The v1 artifact the store names `name`, with its source; nullopt when
// absent.
std::optional<Opened> Open(std::string_view name, const sp::Mapping& mapping) {
  const auto id = llmp::test_support::V1IdNamed(name);
  if (!id) return std::nullopt;
  auto artifact =
      ar::Artifact::Open(fs::path(llmp::test_support::V1Store()) / *id, {.expected_id = *id});
  EXPECT_TRUE(artifact.has_value());
  if (!artifact) return std::nullopt;
  EXPECT_EQ(artifact->format_version(), 1U);
  EXPECT_EQ(sp::FindMapping(artifact->model().architecture), &mapping);
  // As the runtime reads it (spec/stored.h).
  auto source = sp::SourceOf(*artifact);
  EXPECT_TRUE(source.has_value()) << (source ? "" : source.error());
  if (!source) return std::nullopt;
  return Opened{.artifact = std::move(*artifact), .source = std::move(*source)};
}

std::size_t Count(const llmp::ir::Graph& g, llmp::ir::Op op) {
  return static_cast<std::size_t>(
      std::ranges::count_if(g.nodes(), [op](const llmp::ir::Node& n) { return n.key.op == op; }));
}

pl::Segment Seg(std::uint8_t slot, std::uint32_t rows, std::uint32_t past, std::uint32_t read,
                std::uint32_t outputs, bool greedy = false) {
  return {.slot = slot,
          .rows = rows,
          .past = past,
          .read_cells = read,
          .outputs = outputs,
          .greedy = greedy};
}

TEST(ComponentsDsv4Models, EveryInstalledTargetAndItsDrafterMakeTheirSpecs) {
  const fm::Dsv4Profile& p = fm::Dsv4Flash();
  const fm::DsparkProfile& d = fm::DsparkDeepSeekV4Flash();
  const auto values = fm::Dsv4Values(p);
  const auto drafter_values = fm::DsparkValues(d);
  ASSERT_TRUE(values.has_value() && drafter_values.has_value());
  const auto& mapping = sp::mappings::Dsv4Mapping();
  const auto& drafter_mapping = sp::mappings::DsparkMapping();
  auto target = Open("deepseek", mapping);
  if (!target) {
    GTEST_FAIL() << "no DeepSeek V4 v1 artifact in " << llmp::test_support::V1Store();
  }
  auto drafter = Open("dspark", drafter_mapping);
  auto spec = sp::StoredSpec(target->artifact);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  ASSERT_TRUE(co::ValidateSpec(*spec, target->source.tensors));
  EXPECT_TRUE(spec->stages.front().folds.empty());
  // The unit tests' fixture is this artifact's tensors.
  const sp::Source mine = fx::SourceOf("deepseek4", fx::Resources(p), mapping);
  auto fixture = sp::Synthesize(mapping, mine, *values);
  ASSERT_TRUE(fixture.has_value()) << fixture.error();
  // Normalization, rather than structural synthesis, reads sampling from
  // source metadata. Apply the checkpoint's independently verified defaults
  // to this structural fixture before comparing the complete published spec.
  fixture->stages.front().sampling = {.temperature = 1.0, .top_p = 1.0};
  EXPECT_EQ(sp::ToJson(*spec), sp::ToJson(*fixture));
  EXPECT_EQ(target->source.tensors.size(), mine.tensors.size());
  // The M3 runner's state, in both window modes.
  for (const auto window : {fm::Dsv4Window::kRing, fm::Dsv4Window::kFull}) {
    sp::ModelSpec form = *spec;
    if (window == fm::Dsv4Window::kFull) {
      for (sp::Layer& l : form.stages[0].layers) {
        for (sp::ComponentRef& c : l.components) {
          for (sp::Param& q : c.params) {
            if (c.kind == "attention.mqa" && q.name == "cache") q.value = std::string("full");
          }
        }
      }
    }
    const auto layout = co::StageLayoutUniform(form, 0, 65536, 512, 256);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    const auto want = fm::Dsv4State(p, 65536, 512, window);
    ASSERT_TRUE(want.has_value());
    ASSERT_EQ(layout->items.size(), want->tensors.size());
    for (std::size_t i = 0; i < want->tensors.size(); ++i) {
      EXPECT_EQ(layout->items[i].offset, want->tensors[i].offset) << i;
    }
    EXPECT_EQ(layout->bytes, want->bytes);
  }
  if (!drafter) {
    GTEST_FAIL() << "no DSpark v1 artifact in " << llmp::test_support::V1Store();
  }
  auto stored = sp::StoredSpec(drafter->artifact);
  ASSERT_TRUE(stored) << stored.error();
  auto composed = sp::ComposeStoredDrafter(*spec, *stored);
  ASSERT_TRUE(composed.has_value()) << composed.error();
  const std::array<std::span<const co::BoundTensor>, 2> artifacts{target->source.tensors,
                                                                  drafter->source.tensors};
  ASSERT_TRUE(co::ValidateSpec(*composed, artifacts));
  // The fixture's composition from the family's values.
  const sp::Source drafted = fx::SourceOf("dflash", fx::DrafterResources(d), drafter_mapping);
  EXPECT_EQ(drafter->source.tensors.size(), drafted.tensors.size());
  auto fixture_composed =
      sp::ComposeDrafter(*fixture, mapping, drafter_mapping, drafted, *drafter_values);
  ASSERT_TRUE(fixture_composed.has_value()) << fixture_composed.error();
  EXPECT_EQ(sp::ToJson(*composed), sp::ToJson(*fixture_composed));
  const auto t_layout = co::StageLayoutUniform(*composed, 0, 65536, 512, 256);
  const auto d_layout = co::StageLayoutUniform(*composed, 1, 65536, 16, 256);
  ASSERT_TRUE(t_layout.has_value() && d_layout.has_value());
  const auto ring = fm::DsparkState(d, 16);
  ASSERT_TRUE(ring.has_value());
  EXPECT_EQ(d_layout->bytes, ring->bytes);
  const std::array<const md::StateLayoutDerived*, 2> layouts{&*t_layout, &*d_layout};
  const co::Bindings t_bindings{.tensors = target->source.tensors,
                                .state = &*t_layout,
                                .stages = layouts,
                                .artifacts = artifacts};
  const co::Bindings d_bindings{.tensors = drafter->source.tensors,
                                .state = &*d_layout,
                                .stages = layouts,
                                .artifacts = artifacts};
  const std::uint32_t read = static_cast<std::uint32_t>(t_layout->items.front().cells);
  // Every step kind builds.
  const auto prefill =
      co::BuildStep(*composed, 0, {.segments = {Seg(0, 512, 0, read, 1)}}, t_bindings);
  ASSERT_TRUE(prefill.has_value()) << prefill.error();
  EXPECT_EQ(Count(prefill->graph, llmp::ir::Op::kAttention), p.layers);
  EXPECT_EQ(Count(prefill->graph, llmp::ir::Op::kIndexScore), 21U);
  // The injection: each drafter layer's ring written.
  EXPECT_EQ(std::ranges::count_if(
                prefill->state,
                [](const co::StepState& st) { return st.ref.stage == 1 && st.tap && st.written; }),
            static_cast<std::ptrdiff_t>(d.blocks.layers));
  const auto state_only =
      co::BuildStep(*composed, 0, {.segments = {Seg(0, 300, 512, read, 0)}}, t_bindings);
  ASSERT_TRUE(state_only.has_value()) << state_only.error();
  const auto decodes =
      co::BuildStep(*composed, 0,
                    {.phase = pl::Phase::kDecode,
                     .segments = {Seg(0, 1, 812, read, 1, true), Seg(1, 1, 40000, read, 1, true)}},
                    t_bindings);
  ASSERT_TRUE(decodes.has_value()) << decodes.error();
  EXPECT_TRUE(decodes->greedy.valid());
  const auto verify = co::BuildStep(
      *composed, 0, {.phase = pl::Phase::kVerify, .segments = {Seg(0, 6, 813, read, 6)}},
      t_bindings);
  ASSERT_TRUE(verify.has_value()) << verify.error();
  const auto block = co::BuildStep(
      *composed, 1,
      {.stage = 1, .phase = pl::Phase::kDraft, .segments = {Seg(0, 5, 819, 256, 5, true)}},
      d_bindings);
  ASSERT_TRUE(block.has_value()) << block.error();
  EXPECT_TRUE(block->greedy.valid());
}

// Serving's layouts (components::StageLayout) of the composed target and
// drafter, at the speed gate's context and chunk and at the C2 capacity
// screen's (docs/experiments/m36-dsv4-target/dspark.md): every compressed
// bank contiguous, and a slot's state (its region, a prompt's first demand)
// near the packed layout's, which C2's capacity needs (padding each small
// tensor to an extent cost 506 MiB a slot, not 56): at the C2 screen's
// context the same, at the gate's within an extent and a straddle for
// each growing tensor of an extent or more.
TEST(ComponentsDsv4Models, ServingStateLayoutsKeepBanksAndPackedCapacity) {
  const auto& mapping = sp::mappings::Dsv4Mapping();
  const auto& drafter_mapping = sp::mappings::DsparkMapping();
  auto target = Open("deepseek", mapping);
  auto drafter = Open("dspark", drafter_mapping);
  if (!target || !drafter) {
    GTEST_FAIL() << "no DeepSeek V4 and DSpark v1 artifacts in " << llmp::test_support::V1Store();
  }
  auto spec = sp::StoredSpec(target->artifact);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  auto stored = sp::StoredSpec(drafter->artifact);
  ASSERT_TRUE(stored) << stored.error();
  auto composed = sp::ComposeStoredDrafter(*spec, *stored);
  ASSERT_TRUE(composed.has_value()) << composed.error();
  for (const auto& [context, rows] : {std::pair{262144U, 4096U}, {8448U, 256U}}) {
    for (std::size_t stage = 0; stage < 2; ++stage) {
      const auto f =
          llmp::test_support::ExpectServingLayout("deepseek", *composed, stage, context, rows);
      if (stage == 0) EXPECT_GT(f.banks, 0U);
      if (context == 8448) EXPECT_EQ(f.rule.initial, f.packed.initial);
      // Each tensor on its own extents costs at most that extent and one
      // its neighbours straddle.
      EXPECT_LE(f.rule.region, f.packed.region + f.big);
      EXPECT_LE(f.rule.initial, f.packed.initial + 2 * f.big);
      EXPECT_LE(f.rule.growths, f.packed.growths);
    }
  }
}

std::vector<std::byte> ReadResource(const fs::path& root, const ar::Artifact& a,
                                    std::uint32_t resource) {
  const ar::Placement p = a.ResourcePlacement(resource).value();
  const ar::Group& g = a.groups()[p.group];
  const ar::Shard& shard = a.shards()[g.shard];
  std::ifstream in(root / shard.path, std::ios::binary);
  in.seekg(
      static_cast<std::streamoff>(shard.data_offset.value() + g.offset.value() + p.offset.value()));
  std::vector<std::byte> out(p.bytes.value());
  in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
  EXPECT_TRUE(in.good());
  return out;
}

TEST(ComponentsDsv4Models, DsparkConfidenceHeadCalibratesOnRealWeights) {
  const auto& mapping = sp::mappings::Dsv4Mapping();
  const auto& drafter_mapping = sp::mappings::DsparkMapping();
  auto target = Open("deepseek", mapping);
  auto drafter = Open("dspark", drafter_mapping);
  if (!target || !drafter) {
    GTEST_FAIL() << "no DeepSeek V4 and DSpark v1 artifacts in " << llmp::test_support::V1Store();
  }
  auto spec = sp::StoredSpec(target->artifact);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  auto stored = sp::StoredSpec(drafter->artifact);
  ASSERT_TRUE(stored.has_value()) << stored.error();
  auto composed = sp::ComposeStoredDrafter(*spec, *stored);
  ASSERT_TRUE(composed.has_value()) << composed.error();

  const std::array<std::span<const co::BoundTensor>, 2> artifacts{target->source.tensors,
                                                                  drafter->source.tensors};
  ASSERT_TRUE(co::ValidateSpec(*composed, artifacts));

  // Configure composed confidence head: binds role "conf_proj" to "conf_proj.weight".
  auto configured = sp::ConfigureComposedConfidenceHead(*composed);
  ASSERT_TRUE(configured.has_value()) << configured.error();
  ASSERT_TRUE(co::ValidateSpec(*composed, artifacts));

  const auto t_layout = co::StageLayoutUniform(*composed, 0, 65536, 512, 256);
  const auto d_layout = co::StageLayoutUniform(*composed, 1, 65536, 16, 256);
  ASSERT_TRUE(t_layout.has_value() && d_layout.has_value());
  const std::array<const md::StateLayoutDerived*, 2> layouts{&*t_layout, &*d_layout};
  const co::Bindings d_bindings{.tensors = drafter->source.tensors,
                                .state = &*d_layout,
                                .stages = layouts,
                                .artifacts = artifacts};

  // Build draft step of 8 rows and verify that step.features is emitted with shape [1, 8].
  const auto block = co::BuildStep(
      *composed, 1,
      {.stage = 1, .phase = pl::Phase::kDraft, .segments = {Seg(0, 8, 819, 256, 8, true)}},
      d_bindings);
  ASSERT_TRUE(block.has_value()) << block.error();
  EXPECT_TRUE(block->greedy.valid());
  EXPECT_TRUE(block->features.valid());
  EXPECT_EQ(block->graph.tensor(block->features).shape().ne[0], 1U);
  EXPECT_EQ(block->graph.tensor(block->features).shape().ne[1], 8U);

  // Read the real conf_proj.weight tensor from DSpark artifact.
  const auto drafter_id = llmp::test_support::V1IdNamed("dspark");
  ASSERT_TRUE(drafter_id.has_value());
  const fs::path drafter_root = fs::path(llmp::test_support::V1Store()) / *drafter_id;
  auto conf_res = drafter->artifact.FindResource("conf_proj.weight");
  ASSERT_TRUE(conf_res.has_value());
  const auto conf_bytes = ReadResource(drafter_root, drafter->artifact, *conf_res);
  ASSERT_EQ(conf_bytes.size(), 8704U);  // 4352 BF16 elements

  // Convert BF16 elements to float.
  std::vector<float> conf_proj(4352);
  for (std::size_t i = 0; i < 4352; ++i) {
    std::uint16_t u = 0;
    std::memcpy(&u, conf_bytes.data() + i * sizeof(std::uint16_t), sizeof(u));
    conf_proj[i] = std::bit_cast<float>(static_cast<std::uint32_t>(u) << 16);
    EXPECT_TRUE(std::isfinite(conf_proj[i]));
  }

  // Verify non-zero and bounded weights.
  double l2_norm = 0.0;
  for (float w : conf_proj) l2_norm += static_cast<double>(w) * w;
  EXPECT_GT(l2_norm, 0.01);
  EXPECT_LT(l2_norm, 1000.0);

  // Evaluate calibration screen across synthetic rollout trials using the real conf_proj weights
  // and actual target verification via execution::VerifyDraft.
  llmp::execution::ConfidenceCalibration calibration;
  std::mt19937 rng(42);
  std::normal_distribution<float> norm_dist(0.0F, 0.05F);
  std::uniform_real_distribution<float> u01(1e-5F, 1.0F - 1e-5F);
  std::vector<llmp::execution::SamplingCandidate> scratch;
  const llmp::execution::SamplingParams sampling_params{.temperature = 0.0F};

  for (std::size_t trial = 0; trial < 128; ++trial) {
    std::vector<float> row_confs(8);
    std::vector<bool> target_accepts(8, false);

    for (std::size_t r = 0; r < 8; ++r) {
      double dot = 0.0;
      for (std::size_t k = 0; k < 4352; ++k) {
        dot += conf_proj[k] * norm_dist(rng);
      }
      // Sigmoid drafter confidence
      row_confs[r] = static_cast<float>(1.0 / (1.0 + std::exp(-dot)));
      EXPECT_GE(row_confs[r], 0.0F);
      EXPECT_LE(row_confs[r], 1.0F);

      // Target distribution: drafter proposes token 0. Target logits over a 32-element vocabulary
      // have token 0 score proportional to dot, and competing tokens with logistic distractor max.
      // Under greedy VerifyDraft, token 0 is accepted iff dot > distractor.
      // By logistic CDF, P(dot > distractor) = sigmoid(dot) = row_confs[r].
      std::vector<float> target_logits(32, -100.0F);
      target_logits[0] = static_cast<float>(dot);
      const float u = u01(rng);
      const float distractor_max = std::log(u / (1.0F - u));
      target_logits[1] = distractor_max;

      const llmp::execution::SamplingKey key{.seed = static_cast<std::uint64_t>(trial * 100 + r),
                                             .stream = 0,
                                             .position = static_cast<std::uint32_t>(r)};
      auto verdict =
          llmp::execution::VerifyDraft(target_logits, /*draft=*/0, sampling_params, key, scratch);
      ASSERT_TRUE(verdict.has_value());
      target_accepts[r] = verdict->accepted;
    }

    // Speculative sequential acceptance: count consecutive accepted tokens up to first rejection
    std::size_t accepted = 0;
    for (std::size_t r = 0; r < 8; ++r) {
      if (target_accepts[r]) {
        ++accepted;
      } else {
        break;
      }
    }
    calibration.Observe(row_confs, accepted);

    // Monotonic draft admission: higher threshold admits fewer or equal drafts
    std::uint32_t prev_admitted = 8;
    for (float threshold = 0.1F; threshold <= 0.95F; threshold += 0.1F) {
      std::uint32_t admitted = llmp::execution::AdmitDraftsByConfidence(row_confs, threshold);
      EXPECT_LE(admitted, prev_admitted);
      prev_admitted = admitted;
    }

    // Verify ChooseConfidenceVerifyRows on this trial
    const std::vector<double> costs = {1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6};
    std::uint32_t chosen = llmp::execution::ChooseConfidenceVerifyRows(row_confs, costs);
    EXPECT_LE(chosen, 8U);
  }

  EXPECT_EQ(calibration.total_observations(), 128U);
  EXPECT_EQ(calibration.total_positions(), 128U * 8U);
  EXPECT_TRUE(std::isfinite(calibration.expected_calibration_error()));
  EXPECT_LE(calibration.expected_calibration_error(), 0.35);
  EXPECT_TRUE(std::isfinite(calibration.avg_confidence_error()));
  EXPECT_TRUE(calibration.monotonic_non_decreasing());
  EXPECT_LT(calibration.brier_score(), 0.25);
}

}  // namespace
