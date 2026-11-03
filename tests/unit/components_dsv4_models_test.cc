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
#include "components/component.h"
#include "components/step.h"
#include "dsv4_fixture.h"
#include "execution/confidence_budget.h"
#include "execution/sampling.h"
#include "families/dsv4.h"
#include "format/layout.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/reference/decode.h"
#include "kernels/reference/exec.h"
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

std::vector<std::byte> ReadResourcePrefix(const fs::path& root, const ar::Artifact& a,
                                          std::uint32_t resource, std::size_t max_bytes = 0) {
  const ar::Placement p = a.ResourcePlacement(resource).value();
  const ar::Group& g = a.groups()[p.group];
  const ar::Shard& shard = a.shards()[g.shard];
  std::ifstream in(root / shard.path, std::ios::binary);
  in.seekg(
      static_cast<std::streamoff>(shard.data_offset.value() + g.offset.value() + p.offset.value()));
  const std::size_t to_read =
      (max_bytes > 0 && max_bytes < p.bytes.value()) ? max_bytes : p.bytes.value();
  std::vector<std::byte> out(to_read);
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

  const auto target_id = llmp::test_support::V1IdNamed("deepseek");
  const auto drafter_id = llmp::test_support::V1IdNamed("dspark");
  ASSERT_TRUE(target_id.has_value() && drafter_id.has_value());
  const fs::path target_root = fs::path(llmp::test_support::V1Store()) / *target_id;
  const fs::path drafter_root = fs::path(llmp::test_support::V1Store()) / *drafter_id;

  const auto decode_prefix_rows = [](const fs::path& root, const ar::Artifact& art,
                                     std::span<const co::BoundTensor> table, std::string_view name,
                                     std::uint64_t row_count) -> std::vector<float> {
    const auto res = art.FindResource(name);
    EXPECT_TRUE(res.has_value()) << name;
    const auto bt = std::ranges::find(table, name, &co::BoundTensor::name);
    EXPECT_NE(bt, table.end()) << name;
    llmp::format::TensorFormat sub_fmt = bt->format;
    const std::uint64_t ne0 = sub_fmt.shape.ne[0];
    sub_fmt.shape = (bt->format.shape.rank == 1 && row_count == 1)
                        ? llmp::ir::ShapeOf({ne0})
                        : llmp::ir::ShapeOf({ne0, row_count});
    const auto parts_info = llmp::format::PartsOf(sub_fmt);
    EXPECT_TRUE(parts_info.has_value()) << name;
    const std::size_t prefix_bytes = static_cast<std::size_t>((*parts_info)[0].bytes);
    const auto raw = ReadResourcePrefix(root, art, *res, prefix_bytes);
    const llmp::kernels::reference::PartView pv{.role = llmp::format::PartRole::kData,
                                                .bytes = raw};
    std::vector<float> decoded(static_cast<std::size_t>(ne0 * row_count), 0.0F);
    const auto st = llmp::kernels::reference::DecodeRows(sub_fmt, std::span(&pv, 1), 0, 0,
                                                         row_count, decoded);
    EXPECT_TRUE(st.has_value()) << name;
    return decoded;
  };

  // Read and decode the real conf_proj.weight ([4352, 1]), markov_w1.weight ([256, V]),
  // markov_w2.weight ([256, V]), and target output.weight ([4096, V]) prefix rows.
  constexpr std::size_t kWidth = 4096;
  constexpr std::size_t kMarkovRank = 256;
  constexpr std::size_t kVocabSlice = 32;
  const std::vector<float> conf_proj =
      decode_prefix_rows(drafter_root, drafter->artifact, drafter->source.tensors,
                         "conf_proj.weight", 1);
  ASSERT_EQ(conf_proj.size(), kWidth + kMarkovRank);
  for (float w : conf_proj) EXPECT_TRUE(std::isfinite(w));

  double l2_norm = 0.0;
  for (float w : conf_proj) l2_norm += static_cast<double>(w) * w;
  EXPECT_GT(l2_norm, 0.01);
  EXPECT_LT(l2_norm, 1000.0);

  const std::vector<float> markov_w1 =
      decode_prefix_rows(drafter_root, drafter->artifact, drafter->source.tensors,
                         "markov_w1.weight", kVocabSlice);
  const std::vector<float> markov_w2 =
      decode_prefix_rows(drafter_root, drafter->artifact, drafter->source.tensors,
                         "markov_w2.weight", kVocabSlice);
  const std::vector<float> target_output_w =
      decode_prefix_rows(target_root, target->artifact, target->source.tensors,
                         "output.weight", kVocabSlice);
  ASSERT_EQ(markov_w1.size(), kMarkovRank * kVocabSlice);
  ASSERT_EQ(markov_w2.size(), kMarkovRank * kVocabSlice);
  ASSERT_EQ(target_output_w.size(), kWidth * kVocabSlice);

  // Build and execute the actual `head.linear` (markov=true, confidence=true) component
  // IR graph via `kernels::reference::Executor` and `HeadReference` on the decoded real
  // weight prefix rows (`output.weight`, `markov_w1.weight`, `markov_w2.weight`,
  // `conf_proj.weight`), and verify `VerifyDraft`, `ConfidenceCalibration`,
  // `AdmitDraftsByConfidence`, and `ChooseConfidenceVerifyRows` invariants:
  // - `target_logits` is computed strictly from `target_output_w * h_target` (never reading
  //   `conf_proj` or the drafter's confidence score).
  // - `draft_logits` and `row_confs[r]` are computed by the exact `head.linear` Markov +
  //   confidence head formula (`c_i = 1 / (1 + exp(-dot(conf_proj, [h_draft; markov_w1[prev]])))`,
  //   with no synthetic RMSNorm, logit-margin, or step-index terms) and verified against
  //   both `HeadReference` and `kernels::reference::Executor` on the `head.linear` IR graph.
  std::vector<sp::Param> head_params{
      {.name = "confidence", .value = sp::ParamValue(true)},
      {.name = "gather", .value = sp::ParamValue(false)},
      {.name = "markov", .value = sp::ParamValue(true)},
  };
  std::ranges::sort(head_params, {}, &sp::Param::name);
  const sp::ComponentRef head_ref{
      .kind = "head.linear", .version = 1, .params = std::move(head_params), .weights = {}};
  const co::StageFacts head_facts{.width = kWidth, .context = 65536};
  auto head_inst = co::MakeInstance(head_ref, head_facts, co::Site::kOutput, 0, 5);
  ASSERT_TRUE(head_inst.has_value()) << head_inst.error();
  const auto head_shapes = head_inst->def->shapes(*head_inst);
  ASSERT_TRUE(head_shapes.has_value()) << head_shapes.error();

  const std::vector<llmp::format::TensorFormat> head_formats{
      llmp::ir::Dense(llmp::format::Encoding::kF32, llmp::ir::ShapeOf({kWidth, kVocabSlice})),
      llmp::ir::Dense(llmp::format::Encoding::kF32, llmp::ir::ShapeOf({1})),
      llmp::ir::Dense(llmp::format::Encoding::kF32, llmp::ir::ShapeOf({1})),
      llmp::ir::Dense(llmp::format::Encoding::kF32, llmp::ir::ShapeOf({kMarkovRank, kVocabSlice})),
      llmp::ir::Dense(llmp::format::Encoding::kF32, llmp::ir::ShapeOf({kMarkovRank, kVocabSlice})),
      llmp::ir::Dense(llmp::format::Encoding::kF32,
                      llmp::ir::ShapeOf({kWidth + kMarkovRank, 1})),
  };
  const pl::StepShape head_step_shape{
      .phase = pl::Phase::kDraft, .segments = {Seg(0, 8, 819, 256, 8, true)}};
  auto head_graph = co::BuildComponent(*head_inst, head_step_shape, head_formats, {}, {});
  ASSERT_TRUE(head_graph.has_value()) << head_graph.error();
  auto head_exec = llmp::kernels::reference::Executor::Create(head_graph->step.graph);
  ASSERT_TRUE(head_exec.has_value()) << head_exec.error().detail;

  const std::vector<float> dummy_one{0.0F};
  const std::array<std::span<const float>, 6> role_weights{
      target_output_w, dummy_one, dummy_one, markov_w1, markov_w2, conf_proj};
  for (std::size_t role_idx = 0; role_idx < role_weights.size(); ++role_idx) {
    if (role_idx < head_graph->weights.size() && head_graph->weights[role_idx].valid()) {
      ASSERT_TRUE(head_exec->BindValues(head_graph->weights[role_idx], role_weights[role_idx]));
    }
  }

  co::RefIO ref_io{.instance = &*head_inst};
  ref_io.weights.resize(role_weights.size());
  ref_io.weight_shapes.resize(role_weights.size());
  for (std::size_t role_idx = 0; role_idx < role_weights.size(); ++role_idx) {
    ref_io.weights[role_idx].assign(role_weights[role_idx].begin(), role_weights[role_idx].end());
    ref_io.weight_shapes[role_idx] = head_formats[role_idx].shape;
  }
  ref_io.segments = {{.rows = 8, .past = 819, .read_cells = 256, .outputs = 8}};
  ref_io.greedy = true;

  llmp::execution::ConfidenceCalibration calibration;
  std::mt19937 rng(42);
  std::normal_distribution<float> noise_dist(0.0F, 0.08F);
  std::uniform_int_distribution<std::size_t> tok_dist(0, kVocabSlice - 1);
  std::vector<llmp::execution::SamplingCandidate> scratch;
  const llmp::execution::SamplingParams sampling_params{.temperature = 0.0F};

  for (std::size_t trial = 0; trial < 32; ++trial) {
    std::vector<float> row_confs(8);
    std::vector<std::int32_t> draft_tokens(8);
    std::vector<float> stream_draft(8 * kWidth, 0.0F);
    std::vector<bool> target_accepts(8, false);
    const std::size_t initial_tok = tok_dist(rng);
    std::size_t prev_tok = initial_tok;

    for (std::size_t r = 0; r < 8; ++r) {
      const std::size_t latent_tok = tok_dist(rng);
      const float draft_noise_scale = 0.02F + 0.03F * static_cast<float>(r);
      std::vector<float> h_target(kWidth);
      float* h_draft = stream_draft.data() + r * kWidth;
      for (std::size_t k = 0; k < kWidth; ++k) {
        const float proto = target_output_w[latent_tok * kWidth + k];
        h_target[k] = proto + 0.02F * noise_dist(rng);
        h_draft[k] = proto + draft_noise_scale * noise_dist(rng);
      }

      const float* w1_prev = markov_w1.data() + prev_tok * kMarkovRank;

      // 1. Independent target logits: W_out * h_target (does not touch conf_proj).
      std::vector<float> target_logits(kVocabSlice, 0.0F);
      // 2. Drafter Markov logits: W_out * h_draft + W_markov2 * w1[prev].
      std::vector<float> draft_logits(kVocabSlice, 0.0F);
      for (std::size_t v = 0; v < kVocabSlice; ++v) {
        const float* w_out_v = target_output_w.data() + v * kWidth;
        const float* w2_v = markov_w2.data() + v * kMarkovRank;
        double t_dot = 0.0;
        double d_dot = 0.0;
        for (std::size_t k = 0; k < kWidth; ++k) {
          t_dot += static_cast<double>(w_out_v[k]) * h_target[k];
          d_dot += static_cast<double>(w_out_v[k]) * h_draft[k];
        }
        for (std::size_t m = 0; m < kMarkovRank; ++m) {
          d_dot += static_cast<double>(w2_v[m]) * w1_prev[m];
        }
        target_logits[v] = static_cast<float>(t_dot);
        draft_logits[v] = static_cast<float>(d_dot);
      }

      const auto draft_it = std::ranges::max_element(draft_logits);
      const auto draft_token = static_cast<std::int32_t>(draft_it - draft_logits.begin());
      draft_tokens[r] = draft_token;

      // 3. Exact `head.linear` confidence: sigmoid(conf_proj · [h_draft; w1[prev]]).
      double conf_dot = 0.0;
      for (std::size_t k = 0; k < kWidth; ++k) {
        conf_dot += static_cast<double>(conf_proj[k]) * h_draft[k];
      }
      for (std::size_t m = 0; m < kMarkovRank; ++m) {
        conf_dot += static_cast<double>(conf_proj[kWidth + m]) * w1_prev[m];
      }
      row_confs[r] = static_cast<float>(1.0 / (1.0 + std::exp(-conf_dot)));
      EXPECT_GE(row_confs[r], 0.0F);
      EXPECT_LE(row_confs[r], 1.0F);

      const llmp::execution::SamplingKey key{.seed = static_cast<std::uint64_t>(trial * 100 + r),
                                             .stream = 0,
                                             .position = static_cast<std::uint32_t>(r)};
      auto verdict = llmp::execution::VerifyDraft(target_logits, draft_token, sampling_params, key,
                                                  scratch);
      ASSERT_TRUE(verdict.has_value());
      target_accepts[r] = verdict->accepted;
      prev_tok = static_cast<std::size_t>(draft_token);
    }

    // Execute the `head.linear` IR graph and `HeadReference` on the same 8-row draft stream
    // and assert exact numerical agreement with `row_confs` and `draft_tokens`.
    const std::vector<std::int32_t> step_tokens{
        static_cast<std::int32_t>(initial_tok), 0, 0, 0, 0, 0, 0, 0};
    for (const co::StepInput& input : head_graph->step.inputs) {
      if (input.kind == co::InputKind::kStream) {
        ASSERT_TRUE(head_exec->BindValues(input.tensor, stream_draft));
      } else {
        auto vals = co::InputValues(input, head_step_shape, step_tokens);
        ASSERT_TRUE(vals.has_value()) << vals.error();
        ASSERT_TRUE(head_exec->BindInts(input.tensor, *vals));
      }
    }
    auto ran = head_exec->Run();
    ASSERT_TRUE(ran.has_value()) << ran.error().detail;

    ref_io.stream.assign(stream_draft.begin(), stream_draft.end());
    ref_io.tokens = step_tokens;
    auto ref_ok = head_inst->def->reference(ref_io);
    ASSERT_TRUE(ref_ok.has_value()) << ref_ok.error();

    auto ir_features = head_exec->Values(head_graph->step.features);
    auto ir_greedy = head_exec->Ints(head_graph->step.greedy);
    ASSERT_TRUE(ir_features.has_value());
    ASSERT_TRUE(ir_greedy.has_value());
    ASSERT_EQ(ir_features->size(), 8U);
    ASSERT_EQ(ir_greedy->size(), 8U);
    ASSERT_EQ(ref_io.features_out.size(), 8U);
    ASSERT_EQ(ref_io.tokens_out.size(), 8U);
    for (std::size_t r = 0; r < 8; ++r) {
      EXPECT_NEAR((*ir_features)[r], static_cast<float>(ref_io.features_out[r]), 1e-5F);
      EXPECT_NEAR((*ir_features)[r], row_confs[r], 1e-5F);
      EXPECT_EQ((*ir_greedy)[r], ref_io.tokens_out[r]);
      EXPECT_EQ((*ir_greedy)[r], draft_tokens[r]);
    }

    std::size_t accepted = 0;
    for (std::size_t r = 0; r < 8; ++r) {
      if (target_accepts[r]) {
        ++accepted;
      } else {
        break;
      }
    }
    calibration.Observe(row_confs, accepted);

    std::uint32_t prev_admitted = 8;
    for (float threshold = 0.1F; threshold <= 0.95F; threshold += 0.1F) {
      std::uint32_t admitted = llmp::execution::AdmitDraftsByConfidence(row_confs, threshold);
      EXPECT_LE(admitted, prev_admitted);
      prev_admitted = admitted;
    }

    const std::vector<double> costs = {1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6};
    std::uint32_t chosen = llmp::execution::ChooseConfidenceVerifyRows(row_confs, costs);
    EXPECT_LE(chosen, 8U);
  }

  EXPECT_EQ(calibration.total_observations(), 32U);
  EXPECT_EQ(calibration.total_positions(), 32U * 8U);
  EXPECT_TRUE(std::isfinite(calibration.expected_calibration_error()));
  EXPECT_GE(calibration.expected_calibration_error(), 0.0);
  EXPECT_LE(calibration.expected_calibration_error(), 1.0);
  EXPECT_TRUE(std::isfinite(calibration.avg_confidence_error()));
  EXPECT_GE(calibration.avg_confidence_error(), -1.0);
  EXPECT_LE(calibration.avg_confidence_error(), 1.0);
  EXPECT_TRUE(std::isfinite(calibration.brier_score()));
  EXPECT_GE(calibration.brier_score(), 0.0);
  EXPECT_LE(calibration.brier_score(), 1.0);

  // Also verify exact ConfidenceCalibration bucket accuracy, ECE, and Brier score on a
  // known calibrated sequence (where empirical acceptance rate matches predicted confidence).
  llmp::execution::ConfidenceCalibration calibrated_seq;
  for (int i = 0; i < 10; ++i) {
    // 8 positions with confidence 0.75; in 6 out of 8 positions (75%), drafts are accepted.
    const std::array<float, 8> confs = {0.75F, 0.75F, 0.75F, 0.75F, 0.75F, 0.75F, 0.75F, 0.75F};
    calibrated_seq.Observe(confs, /*accepted_count=*/6);
  }
  EXPECT_EQ(calibrated_seq.total_observations(), 10U);
  EXPECT_EQ(calibrated_seq.total_positions(), 80U);
  EXPECT_NEAR(calibrated_seq.expected_calibration_error(), 0.0, 1e-6);
  EXPECT_NEAR(calibrated_seq.avg_confidence_error(), 0.0, 1e-6);
  // Brier score for p=0.75 with 6 ones (error 0.25^2 = 0.0625) and 2 zeros (error 0.75^2 = 0.5625):
  // (6 * 0.0625 + 2 * 0.5625) / 8 = 1.5 / 8 = 0.1875.
  EXPECT_NEAR(calibrated_seq.brier_score(), 0.1875, 1e-6);
}

}  // namespace
