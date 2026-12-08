// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "artifact/artifact.h"
#include "base/sha256.h"
#include "chat/chat.h"
#include "components/step.h"
#include "import/normalize.h"
#include "import/reader.h"
#include "import/source_mapping.h"
#include "import/writer.h"
#if defined(LLMP_HAS_CUDA)
#include "kernels/decode/selected_source.h"
#endif
#include "qwen38_fixture.h"
#include "runtime/approvals.h"
#include "runtime/component_admission.h"
#include "runtime/component_admission_internal.h"
#include "spec/mappings/drafters.h"
#include "spec/mappings/dsv4.h"
#include "spec/mappings/frontier.h"
#include "spec/mappings/qwen35.h"
#include "spec/mappings/qwen38.h"
#include "staged_source.h"
#include "tokenizer_fixtures.h"

namespace llmp::import {
namespace {
namespace fx = llmp::test_support::qwen38;
using format::Encoding;
using format::PartRole;

TEST(ImportMlxNormalizeTest, NativeSplitPartsValidateAcrossCompleteTarget) {
  auto f = fx::NativeMlx();
  EXPECT_EQ(f.source.architecture, "qwen4exp");
  EXPECT_EQ(f.source.container, "mlx");
  // The head reorder and the parameter folds (by role, as ModelOpt's).
  EXPECT_EQ(f.source.folds,
            (std::vector<std::string>{"gdn.value_heads_tiled", "norm.plus_one", "ssm.a_neg_exp"}));
  EXPECT_EQ(f.source.tensors.size(), 2954U);

  // Verify inventory hash computation
  std::vector<const spec::SourceTensor*> sorted;
  sorted.reserve(f.source.tensors.size());
  for (const auto& t : f.source.tensors) sorted.push_back(&t);
  std::ranges::sort(sorted, {}, [](const auto* tensor) { return tensor->name; });
  base::Sha256 hash;
  for (const auto* tensor : sorted) {
    hash.Update(tensor->name)
        .Update("\n")
        .Update(format::Info(tensor->format.encoding).name)
        .Update("\n");
    for (std::uint8_t i = 0; i < tensor->format.shape.rank; ++i)
      hash.Update(std::to_string(tensor->format.shape.ne[i])).Update(",");
    hash.Update("\n");
  }
  const auto hex = base::ToHex(hash.Finish());
  // Its folded norms and A in F32 (the parameter folds) are in it.
  EXPECT_EQ(hex, "cfeffcf6b5bdb813b2f3cab5ab4554a9aba1d83ef965a4881dabe03956f408da");

  auto resolved = spec::ResolveSourceMapping(spec::mappings::Qwen38Mapping(), f.source.architecture,
                                             f.source.container);
  ASSERT_TRUE(resolved) << resolved.error();
  const auto& mapping = resolved->mapping;
  for (const auto& fold : mapping.folds) {
    if (fold.container == "mlx" && fold.fold == "norm.plus_one") {
      EXPECT_FALSE(fold.imported);
    } else {
      EXPECT_TRUE(fold.imported);
    }
    if (fold.container == f.source.container)
      EXPECT_TRUE(std::ranges::contains(f.source.folds, fold.fold));
  }
  // The ModelOpt target's fast forms (W4A4 and the format ladder's); MLX's
  // admission keeps the planner's default (runtime/component_admission.cc).
  EXPECT_EQ(mapping.policies.size(), 2U);

  auto spec = spec::Synthesize(mapping, f.source, f.values);
  ASSERT_TRUE(spec) << spec.error();
  auto valid = components::ValidateSpec(*spec, f.source.tensors);
  ASSERT_TRUE(valid) << valid.error();
  ASSERT_EQ(spec->stages.size(), 1U);
  const auto& stage = spec->stages[0];
  ASSERT_EQ(stage.layers.size(), 48U);
  EXPECT_EQ(stage.folds, f.source.folds);

  // Embedding and output head must NOT be tied.
  ASSERT_TRUE(stage.embedding);
  ASSERT_TRUE(stage.heads.output);
  EXPECT_NE(stage.embedding->weights[0].tensor, stage.heads.output->weights[0].tensor);

  unsigned linears = 0, attention = 0, moes = 0;
  for (const auto& layer : stage.layers) {
    for (const auto& c : layer.components) {
      // The folds left no derived parameter to compute.
      EXPECT_EQ(c.Find("a_log"), nullptr) << c.kind;
      EXPECT_EQ(c.Find("norm_zero_centered"), nullptr) << c.kind;
      if (c.kind == "attention.gdn") ++linears;
      if (c.kind == "attention.qsa") ++attention;
      if (c.kind == "ffn.moe") {
        ++moes;
        ASSERT_NE(c.Find("projection_scales"), nullptr);
        EXPECT_EQ(std::get<bool>(c.Find("projection_scales")->value), false);
        for (const auto role : {"gate_experts", "up_experts", "down_experts"}) {
          EXPECT_EQ(std::ranges::count_if(c.weights, [&](const auto& w) { return w.role == role; }),
                    3);
          EXPECT_EQ(std::ranges::count_if(c.weights,
                                          [&](const auto& w) {
                                            return w.role == role && w.part == PartRole::kBiases &&
                                                   w.experts;
                                          }),
                    1);
          EXPECT_EQ(std::ranges::count_if(c.weights,
                                          [&](const auto& w) {
                                            return w.role == role &&
                                                   w.part == PartRole::kBlockScales && w.experts;
                                          }),
                    1);
          EXPECT_EQ(std::ranges::count_if(c.weights,
                                          [&](const auto& w) {
                                            return w.role == role && w.part == PartRole::kCodes &&
                                                   w.experts;
                                          }),
                    1);
        }
      }
    }
  }
  EXPECT_EQ(linears, 36U);
  EXPECT_EQ(attention, 12U);
  EXPECT_EQ(moes, 48U);
  ASSERT_EQ(stage.side.size(), 1U);
  EXPECT_EQ(stage.side[0].source.weights.size(), 3U);
}

TEST(ImportMlxNormalizeTest, EachLayerDerivesItsOwnExpertLayoutFromItsTensors) {
  auto fixture = fx::NativeModelOpt();
  auto affine = fx::NativeMlx();
  const auto selected = [](const spec::SourceTensor& tensor) {
    return tensor.name.starts_with("blk.1.") && tensor.experts;
  };
  std::erase_if(fixture.source.tensors, [&](const auto& tensor) {
    return selected(tensor) ||
           (tensor.name.starts_with("blk.1.") && tensor.name.ends_with("_exps.weight_scale_2"));
  });
  for (const auto& tensor : affine.source.tensors)
    if (selected(tensor)) fixture.source.tensors.push_back(tensor);
  auto model = spec::Synthesize(spec::mappings::Qwen38Mapping(), fixture.source, fixture.values);
  ASSERT_TRUE(model) << model.error();
  auto valid = components::ValidateSpec(*model, fixture.source.tensors);
  ASSERT_TRUE(valid) << valid.error();
  for (std::size_t layer = 0; layer < 2; ++layer) {
    const auto& components = model->stages.front().layers[layer].components;
    const auto moe =
        std::ranges::find(components, std::string("ffn.moe"), &spec::ComponentRef::kind);
    ASSERT_NE(moe, components.end());
    EXPECT_EQ(std::get<bool>(moe->Find("stacked")->value), layer == 0);
    EXPECT_EQ(std::get<bool>(moe->Find("projection_scales")->value), false);
    for (const auto scale : {"gate_scale", "up_scale", "down_scale"})
      EXPECT_EQ(std::get<bool>(moe->Find(scale)->value), layer == 0);
  }
}

TEST(ImportMlxNormalizeTest, ProjectionsWithinOneLayerKeepIndependentScalarBindings) {
  for (const bool dense_down : {false, true}) {
    SCOPED_TRACE(dense_down);
    auto fixture = fx::NativeModelOpt();
    std::erase_if(fixture.source.tensors, [&](const auto& tensor) {
      if (!tensor.name.starts_with("blk.0.ffn_")) return false;
      return dense_down ? tensor.name.contains("down_exps")
                        : tensor.name.contains("gate_up_exps") ||
                              tensor.name.contains("gate_exps") || tensor.name.contains("up_exps");
    });
    for (const auto projection : {"gate", "up", "down"}) {
      const bool down = std::string_view(projection) == "down";
      if (down != dense_down) continue;
      fixture.source.tensors.push_back(
          {.name = std::string("blk.0.ffn_") + projection + "_exps.weight",
           .format = {.encoding = Encoding::kBF16,
                      .layout = format::Layout::kDense,
                      .shape = {.ne = {down ? 640U : 2560U, down ? 2560U : 640U, 512, 1},
                                .rank = 3}},
           .experts = true});
    }
    auto model = spec::Synthesize(spec::mappings::Qwen38Mapping(), fixture.source, fixture.values);
    ASSERT_TRUE(model) << model.error();
    auto valid = components::ValidateSpec(*model, fixture.source.tensors);
    ASSERT_TRUE(valid) << valid.error();
    const auto& block = model->stages.front().layers.front().components;
    const auto moe = std::ranges::find(block, std::string("ffn.moe"), &spec::ComponentRef::kind);
    ASSERT_NE(moe, block.end());
    for (const auto role : {"gate_scale", "up_scale", "down_scale"}) {
      const bool down = std::string_view(role) == "down_scale";
      EXPECT_EQ(std::ranges::count(moe->weights, std::string(role), &spec::WeightBinding::role),
                down == dense_down ? 0 : 1);
    }
  }
}

TEST(ImportMlxNormalizeTest, DeclaredPleWidthMatchesItsTableAndBothProjectionInputs) {
  auto fixture = fx::NativeMlx();
  const auto table =
      std::ranges::find(fixture.source.tensors, std::string("per_layer_token_embd.weight"),
                        &spec::SourceTensor::name);
  ASSERT_NE(table, fixture.source.tensors.end());
  const auto rows = table->format.shape.ne[1];
  std::erase_if(fixture.source.tensors, [](const auto& tensor) {
    return tensor.name.starts_with("per_layer_token_embd.") ||
           tensor.name.starts_with("blk.1.ple_key.") || tensor.name.starts_with("blk.1.ple_value.");
  });
  for (const auto& [name, width, height] :
       std::array<std::tuple<std::string, std::uint64_t, std::uint64_t>, 3>{
           {{"per_layer_token_embd.weight", 4, rows},
            {"blk.1.ple_key.weight", 64, 10240},
            {"blk.1.ple_value.weight", 64, 2560}}})
    fixture.source.tensors.push_back(
        {.name = name,
         .format = {.encoding = Encoding::kBF16,
                    .layout = format::Layout::kDense,
                    .shape = {.ne = {width, height, 1, 1}, .rank = 2}}});
  for (auto& value : fixture.values)
    if (value.key == "qwen4exp.embedding_length_per_layer_input") value.value = std::int64_t{4};
  fixture.values.push_back({"qwen4exp.ple.embed_dim", std::int64_t{64}});
  const auto validate = [&]() {
    auto model = spec::Synthesize(spec::mappings::Qwen38Mapping(), fixture.source, fixture.values);
    EXPECT_TRUE(model) << (model ? "" : model.error());
    return model && components::ValidateSpec(*model, fixture.source.tensors).has_value();
  };
  EXPECT_TRUE(validate());
  fixture.values.back().value = std::int64_t{2560};
  EXPECT_FALSE(validate());
  fixture.values.back().value = std::int64_t{64};
  auto key = std::ranges::find(fixture.source.tensors, std::string("blk.1.ple_key.weight"),
                               &spec::SourceTensor::name);
  key->format.shape.ne[0] = 32;
  EXPECT_FALSE(validate());
}

TEST(ImportMlxNormalizeTest, PleLayerAndHashGeometryComeFromTheirDeclaredSourceValues) {
  auto fixture = fx::NativeMlx();
  for (auto& tensor : fixture.source.tensors)
    if (tensor.name.starts_with("blk.1.ple")) tensor.name.replace(0, 6, "blk.2.");
  for (auto& value : fixture.values) {
    if (value.key == "qwen4exp.ple.layers") {
      value.key = "qwen4exp.ple.layer_ids";
      value.value = std::vector<std::int64_t>{3};
    }
    if (value.key == "qwen4exp.ple.ngram_size") value.value = std::int64_t{5};
    if (value.key == "qwen4exp.ple.heads_per_ngram") value.value = std::int64_t{4};
    if (value.key == "qwen4exp.ple.layer_multipliers")
      value.value = std::vector<std::int64_t>{3, 5, 7, 11, 13};
  }
  const auto& mapping = spec::mappings::Qwen38Mapping();
  auto model = spec::Synthesize(mapping, fixture.source, fixture.values);
  ASSERT_TRUE(model) << model.error();
  auto valid = components::ValidateSpec(*model, fixture.source.tensors);
  ASSERT_TRUE(valid) << valid.error();
  const auto& side = model->stages.front().side.front().source;
  EXPECT_EQ(std::get<std::int64_t>(side.Find("ngram")->value), 5);
  EXPECT_EQ(std::get<std::vector<std::int64_t>>(side.Find("multipliers")->value).size(), 5U);
  for (std::size_t layer = 1; layer <= 2; ++layer) {
    const auto& components = model->stages.front().layers[layer].components;
    EXPECT_EQ(
        std::ranges::count(components, std::string("residual.ple"), &spec::ComponentRef::kind),
        layer == 2 ? 1 : 0);
  }
  fixture.values.push_back({"qwen4exp.ple.layers", std::vector<std::int64_t>{1}});
  EXPECT_FALSE(spec::Synthesize(mapping, fixture.source, fixture.values));
}

TEST(ImportMlxNormalizeTest, NativeMappingRejectsMissingPartAndReadsRecordedFolds) {
  auto f = fx::NativeMlx();
  auto before = f.source.tensors;
  std::erase_if(f.source.tensors,
                [](const auto& t) { return t.name == "blk.0.ffn_gate_exps.weight_bias"; });
  auto missing = spec::Synthesize(spec::mappings::Qwen38Mapping(), f.source, f.values);
  ASSERT_TRUE(missing);
  EXPECT_FALSE(components::ValidateSpec(*missing, f.source.tensors));

  f.source.tensors = std::move(before);
  // A recorded fold clears the flag it applied (ParamRule::unless_fold):
  // the spec never derives a folded value again.
  for (const auto& [fold, flag] : std::array<std::pair<std::string_view, std::string_view>, 2>{
           {{"norm.plus_one", "norm_zero_centered"}, {"ssm.a_neg_exp", "a_log"}}}) {
    f.source.folds = {"gdn.value_heads_tiled", std::string(fold)};
    auto folded = spec::Synthesize(spec::mappings::Qwen38Mapping(), f.source, f.values);
    ASSERT_TRUE(folded) << folded.error();
    for (const auto& layer : folded->stages[0].layers)
      for (const auto& c : layer.components) EXPECT_EQ(c.Find(flag), nullptr) << fold;
  }
  // Unpermuted (no fold recorded): the value heads stay in the checkpoint's
  // key-grouped order, which attention.gdn runs too (F17c).
  f.source.folds.clear();
  auto unpermuted = spec::Synthesize(spec::mappings::Qwen38Mapping(), f.source, f.values);
  ASSERT_TRUE(unpermuted);
  EXPECT_TRUE(components::ValidateSpec(*unpermuted, f.source.tensors));
}

TEST(ImportMlxNormalizeTest, UnknownSourceRefusalKeepsSourceOwnership) {
  Checkpoint source;
  source.container = "safetensors";
  source.architecture = "qwen4_exp";
  source.quantization = "mlx affine";
  source.tensors.push_back({.name = "owned source"});
  const auto* owned = source.tensors.data();
  EXPECT_FALSE(NormalizationBound(source));
  EXPECT_FALSE(Normalize(std::move(source), {}));
  EXPECT_EQ(source.tensors.data(), owned);
  ASSERT_EQ(source.tensors.size(), 1U);
  EXPECT_EQ(source.tensors[0].name, "owned source");
}

TEST(ImportMlxNormalizeTest, DrafterBoundRefusesInvalidCheckpoint) {
  Checkpoint source;
  source.container = "safetensors";
  source.architecture = "qwen4_exp";
  source.quantization = "mlx affine";
  EXPECT_FALSE(NormalizationBound(source, {.component = "mtp"}));
  EXPECT_FALSE(Normalize(source, {}, nullptr, {.component = "mtp"}));
}

TEST(ImportMlxNormalizeModelsTest,
     RealStagedCheckpointNormalizesPublishesAdmitsAndPlansAffineSplitWeights) {
  const char* env_path = std::getenv("LLMP_MLX_QWEN38_SOURCE");
  const std::filesystem::path path =
      env_path != nullptr ? std::filesystem::path(env_path)
                          : std::filesystem::path(test_support::ModelsDir()) /
                                "models/TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa80";
  std::error_code ec;
  if (env_path != nullptr)
    ASSERT_TRUE(std::filesystem::exists(path)) << path;
  else
    LLMP_SKIP_UNLESS_STAGED(path);
  auto checkpoint = ReadCheckpoint(path);
  ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->container, "mlx");
  EXPECT_EQ(checkpoint->architecture, "qwen4_exp");
  EXPECT_EQ(checkpoint->quantization, "mlx affine");
  // 22 shards, config/index, four tokenizer documents and preprocessor_config.json.
  EXPECT_EQ(checkpoint->files.size(), 29U);

  auto bound = NormalizationBound(*checkpoint);
  ASSERT_TRUE(bound) << bound.error().ToString();

  NormalizationLimits limits{bound->metadata_bytes, bound->work_units};
  auto plan = Normalize(std::move(*checkpoint), limits);
  ASSERT_TRUE(plan) << plan.error().ToString();
  EXPECT_EQ(plan->canonical().tensors.size(), 2954U);
  // The head reorder and A's -exp(A_log) in F32 (norm.plus_one is already
  // folded in the MLX checkpoint, matching Qwen3.5 MLX, so the importer must
  // NOT apply norm.plus_one a second time; instead WidenUndeclaredParameters
  // widens the 148 BF16 norm weights to F32 with identity).
  ASSERT_EQ(plan->planned_folds().size(), 2U);
  EXPECT_EQ(plan->planned_folds()[0].fold, "gdn.value_heads_tiled");
  EXPECT_EQ(plan->planned_folds()[1].fold, "ssm.a_neg_exp");
  EXPECT_EQ(plan->planned_folds()[1].outputs.size(), 36U);
  EXPECT_EQ(plan->canonical().folds,
            (std::vector<std::string>{"gdn.value_heads_tiled", "ssm.a_neg_exp"}));
  ASSERT_FALSE(plan->spec().stages.empty());
  EXPECT_EQ(plan->spec().stages[0].folds,
            (std::vector<std::string>{"gdn.value_heads_tiled", "norm.plus_one", "ssm.a_neg_exp"}));
  // Beyond the derived folds, the import widens (identity, BF16 -> F32) every
  // f32_read per-channel parameter no fold covers (WidenUndeclaredParameters):
  // the 148 already-folded norm weights, the 36 GDN layers' gated-norm weights
  // `ssm_norm.weight` (128 elements), and, since NORMW-3 (RE-088), their
  // head-permuted `ssm_dt.bias` vectors (rank 1, at most 8,192 elements,
  // reordered and widened in one step).
  std::size_t folded_members = 0;
  std::size_t widened_norm = 0;
  std::size_t widened_dt_bias = 0;
  for (const auto& member : plan->parts().members()) {
    const auto& output = plan->parts().outputs()[member.output];
    const bool folded =
        output.format.encoding == Encoding::kF32 &&
        plan->parts().source().tensors[member.source].format.encoding == Encoding::kBF16;
    EXPECT_EQ(member.route.output_bytes(), member.route.input_bytes() * (folded ? 2 : 1));
    folded_members += folded ? 1 : 0;
    if (folded) {
      EXPECT_EQ(output.format.shape.rank, 1U) << output.name;
      const std::string_view name = output.name;
      widened_norm += name.ends_with(".ssm_norm.weight") ? 1 : 0;
      widened_dt_bias += name.ends_with(".ssm_dt.bias") ? 1 : 0;
    }
  }
  EXPECT_EQ(widened_norm, 36U);
  EXPECT_EQ(widened_dt_bias, 36U);
  // 148 identity-widened MLX norms + 36 ssm.a_neg_exp + 36 ssm_norm + 36 ssm_dt.bias.
  EXPECT_EQ(folded_members, 148U + 36U + 36U + 36U);
  // Source provenance retains config.json's dialect; the artifact uses the
  // mapping's canonical architecture.
  EXPECT_EQ(plan->parts().source().architecture, "qwen4_exp");
  EXPECT_EQ(plan->canonical().architecture, "qwen4exp");

#if defined(LLMP_HAS_CUDA)
  // Verify DecodeSelectedSource supports all Affine split decoders
  auto decode_source = kernels::decode::DecodeSelectedSource(format::Encoding::kAffine);
  ASSERT_TRUE(decode_source) << (decode_source ? "" : decode_source.error());
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.grouped.affine.split"));
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.rows.affine.split"));
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.vector.affine.split"));
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.vector_glu.affine.split"));
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.matrix.affine.split"));
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.matrix_fma.affine.split"));
#endif

  // Verify component spec validation and stage layout for admitted spec
  const std::array<std::span<const spec::SourceTensor>, 1> tables{plan->canonical().tensors};
  auto valid_spec = components::ValidateSpec(plan->spec(), tables);
  ASSERT_TRUE(valid_spec) << (valid_spec ? "" : valid_spec.error());

  auto stage_layout = components::StageLayout(plan->spec(), 0, 8192, 512);
  ASSERT_TRUE(stage_layout) << (stage_layout ? "" : stage_layout.error());
  EXPECT_GT(stage_layout->bytes, 0U);
  RecordProperty("stage_layout_bytes", std::to_string(stage_layout->bytes));

  // The publication half writes the whole 106 GB checkpoint: an opt-in proof
  // (docs/experiments/m35-f12-frozen/README.md, "Opt-in tests"), after the
  // normalization checks above, which every models run makes.
  // NOLINTNEXTLINE(concurrency-mt-unsafe): read-only test environment.
  const char* store_root = std::getenv("LLMP_TEST_MLX_PUBLICATION_STORE");
  if (store_root == nullptr || *store_root == '\0')
    GTEST_SKIP() << "normalization checked; the opt-in 106 GB publication half needs "
                    "LLMP_TEST_MLX_PUBLICATION_STORE (a scratch store directory)";
  const std::filesystem::path scratch(store_root);
  std::filesystem::remove_all(scratch, ec);
  std::filesystem::create_directories(scratch, ec);

  // `llmp import`'s default budget: 4 GiB, less what normalization used.
  ASSERT_LT(bound->metadata_bytes, std::uint64_t{4} << 30U);
  WriteOptions options{
      .store = scratch / "mlx-qwen38-v1",
      .build = "test",
      .metadata_bytes = (std::uint64_t{4} << 30U) - bound->metadata_bytes,
  };
  auto published = WriteArtifact(*plan, options);
  ASSERT_TRUE(published) << published.error().ToString();
  RecordProperty("artifact_id", published->id);
  RecordProperty("artifact_path", published->path.string());

  auto artifact = artifact::Artifact::Open(published->path, {.expected_id = published->id});
  ASSERT_TRUE(artifact) << artifact.error().ToString();

  // Verify admission
  auto artifact_admitted = runtime::CheckComponentArtifactAdmission(*artifact);
  ASSERT_TRUE(artifact_admitted) << (artifact_admitted ? "" : artifact_admitted.error());

  auto admission = runtime::ReadComponentAdmission(*artifact);
  ASSERT_TRUE(admission) << (admission ? "" : admission.error());
  EXPECT_EQ(admission->model.pipeline, spec::PipelineKind::kLlm);
  EXPECT_EQ(admission->model.stages.size(), 1U);
  EXPECT_EQ(admission->model.stages[0].layers.size(), 48U);
  EXPECT_EQ(admission->model.stages[0].folds,
            (std::vector<std::string>{"gdn.value_heads_tiled", "norm.plus_one", "ssm.a_neg_exp"}));
  EXPECT_EQ(admission->source.container, "mlx");
  EXPECT_EQ(admission->source.architecture, "qwen4exp");

  spec::Envelope envelope{.context = 8192, .slots = 1};
  auto policy = runtime::ComponentAdmissionPolicy(admission->model, admission->source,
                                                  artifact->sources(), envelope);
  ASSERT_TRUE(policy) << (policy ? "" : policy.error());

  RecordProperty("published_tensors", std::to_string(admission->source.tensors.size()));

  std::filesystem::remove_all(scratch, ec);
}

TEST(ImportMlxNormalizeModelsTest, RealStagedCheckpointNormalizesMlxDrafter) {
  const char* env_path = std::getenv("LLMP_MLX_QWEN38_SOURCE");
  const std::filesystem::path path =
      env_path != nullptr ? std::filesystem::path(env_path)
                          : std::filesystem::path(test_support::ModelsDir()) /
                                "models/TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa80";
  std::error_code ec;
  if (env_path != nullptr)
    ASSERT_TRUE(std::filesystem::exists(path)) << path;
  else
    LLMP_SKIP_UNLESS_STAGED(path);
  auto checkpoint = ReadCheckpoint(path);
  ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();

  auto f = fx::NativeMlx();
  NormalizationTarget target{.mapping = &spec::mappings::Qwen38Mapping(),
                             .model = std::move(f.model),
                             .source = std::move(f.source)};

  auto bound = NormalizationBound(*checkpoint, {.component = "mtp"});
  ASSERT_TRUE(bound) << bound.error().ToString();

  NormalizationLimits limits{bound->metadata_bytes, bound->work_units};
  auto plan = Normalize(*checkpoint, limits, &target, {.component = "mtp"});
  ASSERT_TRUE(plan) << plan.error().ToString();
  EXPECT_EQ(plan->canonical().architecture, "qwen4exp-mtp");
  EXPECT_EQ(plan->canonical().container, "mlx");
  EXPECT_EQ(plan->canonical().tensors.size(), 76U);
  EXPECT_TRUE(plan->canonical().folds.empty());
  EXPECT_TRUE(plan->planned_folds().empty());
  ASSERT_EQ(plan->spec().stages.size(), 2U);
  EXPECT_EQ(plan->spec().stages[0].role, spec::StageRole::kTarget);
  EXPECT_EQ(plan->spec().stages[1].role, spec::StageRole::kDrafter);
  EXPECT_EQ(plan->spec().stages[1].folds, std::vector<std::string>{"norm.plus_one"});
}

TEST(ImportMlxNormalizeTest, Qwen38MlxDialectAssertsNormPlusOneWithoutImporterFold) {
  for (const auto* mapping :
       {&spec::mappings::Qwen38Mapping(), &spec::mappings::Qwen38MtpMapping()}) {
    bool saw_mlx = false;
    bool saw_safetensors = false;
    for (const auto& dialect : mapping->dialects) {
      if (dialect.container == "mlx") {
        saw_mlx = true;
        const auto it = std::ranges::find_if(dialect.folds, [](const auto& r) {
          return r.fold == "norm.plus_one" && r.container == "mlx";
        });
        ASSERT_NE(it, dialect.folds.end());
        const bool qwen4_moe =
            dialect.architecture == "qwen4_moe" || dialect.architecture == "qwen4_moe_text";
        if (qwen4_moe) {
          EXPECT_TRUE(it->imported)
              << dialect.architecture
              << ": Qwen4 MoE MLX keeps HF zero-centered (gamma - 1) norms and needs import fold";
        } else {
          EXPECT_FALSE(it->imported)
              << dialect.architecture
              << ": Qwen3.8 MLX already stores 1 + w; importer must not double-fold norm.plus_one";
        }
      } else if (dialect.container == "safetensors") {
        saw_safetensors = true;
        const auto it = std::ranges::find_if(dialect.folds, [](const auto& r) {
          return r.fold == "norm.plus_one" && r.container == "safetensors";
        });
        ASSERT_NE(it, dialect.folds.end());
        EXPECT_TRUE(it->imported);
      }
    }
    EXPECT_TRUE(saw_mlx);
    EXPECT_TRUE(saw_safetensors);
  }
}

TEST(ImportMlxNormalizeTest, Qwen35DenseAndMoeMlxSynthesizeAndValidateSplitParts) {
  using format::AffineScale;
  using format::Encoding;
  using format::Layout;
  using format::PartRole;

  for (const bool is_moe : {false, true}) {
    spec::Source source;
    source.architecture = is_moe ? "qwen3_5_moe" : "qwen3_5";
    source.container = "mlx";
    source.folds = {"gdn.value_heads_tiled", "norm.plus_one", "ssm.a_neg_exp"};

    const auto dense = [&](std::string name, Encoding enc, std::vector<std::uint64_t> ne) {
      format::TensorFormat f{
          .encoding = enc,
          .layout = Layout::kDense,
          .shape = {.ne = {1, 1, 1, 1}, .rank = static_cast<std::uint8_t>(ne.size())}};
      for (std::size_t i = 0; i < ne.size(); ++i) f.shape.ne[i] = ne[i];
      source.tensors.push_back(
          {.name = std::move(name), .format = f, .part = PartRole::kData, .experts = false});
    };

    const auto affine = [&](const std::string& base, std::uint8_t bits, std::uint32_t group,
                            std::vector<std::uint64_t> ne, bool experts = false) {
      format::TensorFormat f{
          .encoding = Encoding::kAffine,
          .params = {.bits = bits, .group = group, .scale = AffineScale::kBF16},
          .layout = Layout::kSplit,
          .shape = {.ne = {1, 1, 1, 1}, .rank = static_cast<std::uint8_t>(ne.size())}};
      for (std::size_t i = 0; i < ne.size(); ++i) f.shape.ne[i] = ne[i];
      source.tensors.push_back(
          {.name = base + ".weight", .format = f, .part = PartRole::kCodes, .experts = experts});
      source.tensors.push_back({.name = base + ".weight_scale",
                                .format = f,
                                .part = PartRole::kBlockScales,
                                .experts = experts});
      source.tensors.push_back({.name = base + ".weight_bias",
                                .format = f,
                                .part = PartRole::kBiases,
                                .experts = experts});
    };

    affine("token_embd", 4, 32, {1024, 248320});
    dense("output_norm.weight", Encoding::kF32, {1024});
    affine("output", 4, 32, {1024, 248320});

    // 4 layers: 0, 1, 2 = linear (l), 3 = full attention (f)
    for (std::uint32_t l = 0; l < 4; ++l) {
      dense(std::format("blk.{}.attn_norm.weight", l), Encoding::kF32, {1024});
      if (l < 3) {
        // linear attention (attention.gdn)
        affine(std::format("blk.{}.attn_qkv", l), 4, 32, {1024, 2048});
        affine(std::format("blk.{}.attn_gate", l), 4, 32, {1024, 1024});
        affine(std::format("blk.{}.ssm_beta", l), 4, 32, {1024, 16});
        affine(std::format("blk.{}.ssm_alpha", l), 4, 32, {1024, 16});
        dense(std::format("blk.{}.ssm_dt.bias", l), Encoding::kF32, {16});
        dense(std::format("blk.{}.ssm_a", l), Encoding::kF32, {16});
        dense(std::format("blk.{}.ssm_conv1d.weight", l), Encoding::kBF16, {4, 2048});
        dense(std::format("blk.{}.ssm_norm.weight", l), Encoding::kF32, {64});
        affine(std::format("blk.{}.ssm_out", l), 4, 32, {1024, 1024});
      } else {
        // full attention (attention.dense)
        affine(std::format("blk.{}.attn_q", l), 4, 32, {1024, 2048});
        affine(std::format("blk.{}.attn_k", l), 4, 32, {1024, 256});
        affine(std::format("blk.{}.attn_v", l), 4, 32, {1024, 256});
        dense(std::format("blk.{}.attn_q_norm.weight", l), Encoding::kF32, {128});
        dense(std::format("blk.{}.attn_k_norm.weight", l), Encoding::kF32, {128});
        affine(std::format("blk.{}.attn_output", l), 4, 32, {1024, 1024});
      }

      dense(std::format("blk.{}.ffn_norm.weight", l), Encoding::kF32, {1024});
      if (!is_moe) {
        // dense FFN
        affine(std::format("blk.{}.ffn_gate", l), 4, 32, {1024, 2048});
        affine(std::format("blk.{}.ffn_up", l), 4, 32, {1024, 2048});
        affine(std::format("blk.{}.ffn_down", l), 4, 32, {2048, 1024});
      } else {
        // MoE
        // 8-bit affine router and shared-expert gate
        affine(std::format("blk.{}.ffn_gate_inp", l), 8, 64, {1024, 64});
        affine(std::format("blk.{}.ffn_gate_inp_shexp", l), 8, 64, {1024, 1});
        // 4-bit affine shared-expert projections
        affine(std::format("blk.{}.ffn_gate_shexp", l), 4, 32, {1024, 512});
        affine(std::format("blk.{}.ffn_up_shexp", l), 4, 32, {1024, 512});
        affine(std::format("blk.{}.ffn_down_shexp", l), 4, 32, {512, 1024});
        // 3D expert tensors with .experts = true
        affine(std::format("blk.{}.ffn_gate_exps", l), 4, 32, {1024, 512, 64}, true);
        affine(std::format("blk.{}.ffn_up_exps", l), 4, 32, {1024, 512, 64}, true);
        affine(std::format("blk.{}.ffn_down_exps", l), 4, 32, {512, 1024, 64}, true);
      }
    }

    std::vector<spec::SourceValue> values{
        {"context_length", std::int64_t{8192}},
        {"embedding_length", std::int64_t{1024}},
        {"block_count", std::int64_t{4}},
        {"attention.layer_norm_rms_epsilon", 1e-6},
        {"ssm.group_count", std::int64_t{8}},
        {"ssm.time_step_rank", std::int64_t{16}},
        {"ssm.state_size", std::int64_t{64}},
        {"ssm.conv_kernel", std::int64_t{4}},
        {"ssm.value_head_dim", std::int64_t{64}},
        {"attention.head_count", std::int64_t{8}},
        {"attention.head_count_kv", std::int64_t{2}},
        {"attention.key_length", std::int64_t{128}},
        {"attention.value_length", std::int64_t{128}},
        {"rope.dimension_count", std::int64_t{64}},
        {"rope.freq_base", 10000000.0},
        {"rope.scaling.type", "default"},
        {"hidden_act", "silu"},
        {"mamba_ssm_dtype", "float32"},
        {"output_gate_type", "swish"},
        {"attn_output_gate", true},
        {"attention_bias", false},
        {"is_encoder_decoder", false},
        {"rope.mrope_interleaved", true},
    };

    if (!is_moe) {
      values.push_back({"feed_forward_length", std::int64_t{2048}});
    } else {
      values.push_back({"expert_count", std::int64_t{64}});
      values.push_back({"expert_used_count", std::int64_t{8}});
      values.push_back({"expert_feed_forward_length", std::int64_t{512}});
      values.push_back({"expert_shared_feed_forward_length", std::int64_t{512}});
    }

    auto resolved = spec::ResolveSourceMapping(spec::mappings::Qwen35Mapping(), source.architecture,
                                               source.container);
    ASSERT_TRUE(resolved) << (is_moe ? "moe: " : "dense: ") << resolved.error();
    const auto& mapping = resolved->mapping;

    auto spec = spec::Synthesize(mapping, source, values);
    ASSERT_TRUE(spec) << (is_moe ? "moe: " : "dense: ") << spec.error();

    auto valid = components::ValidateSpec(*spec, source.tensors);
    ASSERT_TRUE(valid) << (is_moe ? "moe: " : "dense: ") << valid.error();

    ASSERT_EQ(spec->stages.size(), 1U);
    const auto& stage = spec->stages[0];
    ASSERT_EQ(stage.layers.size(), 4U);

    for (const auto& layer : stage.layers) {
      for (const auto& c : layer.components) {
        EXPECT_EQ(c.Find("norm_zero_centered"), nullptr) << c.kind;
        if (c.kind == "attention.gdn") {
          EXPECT_EQ(c.Find("a_log"), nullptr);
        }
        if (c.kind == "ffn.moe") {
          for (const auto role : {"gate_experts", "up_experts", "down_experts"}) {
            EXPECT_EQ(
                std::ranges::count_if(c.weights, [&](const auto& w) { return w.role == role; }), 3);
            EXPECT_EQ(std::ranges::count_if(c.weights,
                                            [&](const auto& w) {
                                              return w.role == role &&
                                                     w.part == PartRole::kBiases && w.experts;
                                            }),
                      1);
            EXPECT_EQ(std::ranges::count_if(c.weights,
                                            [&](const auto& w) {
                                              return w.role == role &&
                                                     w.part == PartRole::kBlockScales && w.experts;
                                            }),
                      1);
            EXPECT_EQ(std::ranges::count_if(c.weights,
                                            [&](const auto& w) {
                                              return w.role == role && w.part == PartRole::kCodes &&
                                                     w.experts;
                                            }),
                      1);
          }
        }
      }
    }
  }
}

TEST(ImportMlxNormalizeTest, RealStagedQwen35DenseAndMoeMlxCheckpointsNormalizeAndValidate) {
  const std::array<std::filesystem::path, 2> paths = {
      "/mnt/llm/checkpoints/hf/TensorFold/"
      "Qwen3.8-27B-MLX-4bit@70ae7fac63274ff2eac54152031433374cb80f2f",
      "/mnt/llm/checkpoints/hf/TensorFold/"
      "Qwen3.6-35B-A3B-MLX-4bit-MTP@81169a9bc511a27c1b4eedb77a2cd98ced431847",
  };

  for (const auto& path : paths) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
      GTEST_SKIP() << "checkpoint does not exist: " << path;
    }

    auto checkpoint = ReadCheckpoint(path);
    ASSERT_TRUE(checkpoint.has_value()) << path << ": " << checkpoint.error().ToString();
    EXPECT_EQ(checkpoint->container, "mlx");

    auto bound = NormalizationBound(*checkpoint);
    ASSERT_TRUE(bound.has_value()) << path << ": " << bound.error().ToString();

    NormalizationLimits limits{bound->metadata_bytes, bound->work_units};
    auto plan = Normalize(std::move(*checkpoint), limits);
    ASSERT_TRUE(plan.has_value()) << path << ": " << plan.error().ToString();

    // Verify component spec validation and stage layout for admitted spec
    const std::array<std::span<const spec::SourceTensor>, 1> tables{plan->canonical().tensors};
    auto valid_spec = components::ValidateSpec(plan->spec(), tables);
    ASSERT_TRUE(valid_spec) << path << ": " << (valid_spec ? "" : valid_spec.error());

    auto stage_layout = components::StageLayout(plan->spec(), 0, 8192, 512);
    ASSERT_TRUE(stage_layout) << path << ": " << (stage_layout ? "" : stage_layout.error());
    EXPECT_GT(stage_layout->bytes, 0U);

    // Verify planned folds contains gdn.value_heads_tiled and ssm.a_neg_exp (2 planned folds)
    EXPECT_EQ(plan->planned_folds().size(), 2U);
    bool has_gdn = false, has_ssm = false, has_norm = false;
    for (const auto& f : plan->planned_folds()) {
      if (f.fold == "gdn.value_heads_tiled") has_gdn = true;
      if (f.fold == "ssm.a_neg_exp") has_ssm = true;
      if (f.fold == "norm.plus_one") has_norm = true;
    }
    EXPECT_TRUE(has_gdn) << path;
    EXPECT_TRUE(has_ssm) << path;
    EXPECT_FALSE(has_norm) << path;  // norm.plus_one is NOT planned/double-folded

    // Verify plan->spec().stages[0].folds contains all three folds
    ASSERT_FALSE(plan->spec().stages.empty());
    const auto& stage_folds = plan->spec().stages[0].folds;
    EXPECT_TRUE(std::ranges::contains(stage_folds, "gdn.value_heads_tiled")) << path;
    EXPECT_TRUE(std::ranges::contains(stage_folds, "norm.plus_one")) << path;
    EXPECT_TRUE(std::ranges::contains(stage_folds, "ssm.a_neg_exp")) << path;
  }
}

// ggml-org's Qwen3.8-27B Q4_K_M (F1, docs/experiments/m35-qwen38-27b): the
// GGUF lists each layer's recurrence (`qwen35.attention.recurrent_layers`),
// which the mapping consumes against its interval schedule; a list that
// disagrees with the schedule is refused.
TEST(Qwen38DenseGgufModelsTest, RecurrentLayersAgreeWithTheSchedule) {
  const std::filesystem::path path =
      "/mnt/llm/checkpoints/hf/ggml-org/"
      "Qwen3.8-27B-GGUF@71bc7b627595dc8a91039addd9c791ae548d6747/Qwen3.8-27B-Q4_K_M.gguf";
  std::error_code ec;
  ASSERT_TRUE(std::filesystem::exists(path, ec)) << "missing archived checkpoint " << path;
  auto checkpoint = ReadCheckpoint(path);
  ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->architecture, "qwen35");
  const Checkpoint original = *checkpoint;

  auto bound = NormalizationBound(*checkpoint);
  ASSERT_TRUE(bound) << bound.error().ToString();
  const NormalizationLimits limits{bound->metadata_bytes, bound->work_units};
  auto plan = Normalize(std::move(*checkpoint), limits);
  ASSERT_TRUE(plan) << plan.error().ToString();
  const std::array<std::span<const spec::SourceTensor>, 1> tables{plan->canonical().tensors};
  auto valid = components::ValidateSpec(plan->spec(), tables);
  ASSERT_TRUE(valid) << valid.error();
  ASSERT_EQ(plan->spec().stages.size(), 1U);
  const auto& layers = plan->spec().stages[0].layers;
  ASSERT_EQ(layers.size(), 64U);
  for (std::size_t i = 0; i < layers.size(); ++i) {
    const bool full = (i + 1) % 4 == 0;
    std::vector<std::string_view> kinds;
    for (const auto& c : layers[i].components) kinds.push_back(c.kind);
    EXPECT_EQ(kinds, (std::vector<std::string_view>{full ? "attention.dense" : "attention.gdn",
                                                    "ffn.glu"}))
        << "layer " << i;
    if (!full) {
      const auto* gate = layers[i].components[0].Find("output_gate");
      ASSERT_NE(gate, nullptr);
      EXPECT_EQ(std::get<std::string>(gate->value), "silu");
    }
  }

  // Its approval (runtime/approvals.cc) pins this source: its folds, its
  // complete native inventory and the spec the importer synthesizes.
  const auto* approval = runtime::FindApprovalNamed("qwen3.8-27b-q4_k_m");
  ASSERT_NE(approval, nullptr);
  EXPECT_EQ(approval->architecture, plan->canonical().architecture);
  EXPECT_EQ(approval->container, plan->canonical().container);
  std::string folds;
  for (const auto& fold : plan->canonical().folds) folds += fold + " ";
  EXPECT_TRUE(std::ranges::equal(approval->folds, plan->canonical().folds)) << folds;
  EXPECT_EQ(approval->tensors, plan->canonical().tensors.size());
  const auto inventory = runtime::internal::CheckInventory(plan->canonical(), *approval);
  EXPECT_TRUE(inventory) << (inventory ? "" : inventory.error());
  EXPECT_EQ(base::ToHex(plan->spec().Digest()), approval->spec);

  // Its chat template is the Qwen3.8 template byte for byte, so serving
  // renders it with the native `qwen3.8-flash-next` renderer (chat_test's
  // Qwen38 fixture; docs/experiments/m35-qwen38-27b, "Chat template").
  const auto* tmpl = original.FindValue("tokenizer.chat_template");
  ASSERT_NE(tmpl, nullptr);
  const auto* text = std::get_if<std::string>(tmpl);
  ASSERT_NE(text, nullptr);
  const std::string template_sha = base::ToHex(base::Sha256().Update(*text).Finish());
  EXPECT_EQ(template_sha, "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041");
  const auto pinned = chat::FindTemplateForText(*text);
  ASSERT_TRUE(pinned) << (pinned ? "" : pinned.error());
  EXPECT_EQ((*pinned)->name, "qwen3.8-flash-next");

  // One layer's flag flipped: the list no longer matches the interval.
  Checkpoint flipped = original;
  auto entry = std::ranges::find(
      flipped.metadata, std::string_view("qwen35.attention.recurrent_layers"), &MetaEntry::key);
  ASSERT_NE(entry, flipped.metadata.end());
  auto* flags = std::get_if<std::vector<std::int64_t>>(&entry->value);
  ASSERT_NE(flags, nullptr);
  ASSERT_EQ(flags->size(), 64U);
  EXPECT_EQ(std::ranges::count(*flags, 0), 16);
  (*flags)[3] = 1;
  auto refused = Normalize(std::move(flipped), limits);
  ASSERT_FALSE(refused);
  EXPECT_NE(refused.error().ToString().find("disagrees with layer flags"), std::string::npos)
      << refused.error().ToString();
}

// ornith-ai's Ornith-1.5-35B-A3B Q4_K_M (F2, docs/experiments/m35-ornith-35b):
// llama.cpp's `qwen35moe` conversion. Its `block_count` (41) counts the MTP
// head stored as the last block (`nextn_predict_layers` 1), which is not the
// trunk's: the stage holds the 40 layers before it, every one a Gated
// DeltaNet or gated full-attention layer (`lllf`) over a routed-expert block
// (256 experts, 8 used) with a gated shared expert, and the trailing block's
// tensors are left out as the source's own.
TEST(OrnithGgufModelsTest, TheTrunkIsTheLayersBeforeTheMtpBlock) {
  const std::filesystem::path path =
      "/mnt/llm/checkpoints/hf/ornith-ai/"
      "Ornith-1.5-35B-A3B-GGUF@12393612fd4f730ff5aadc23e9b8f9648aa49ceb/"
      "Ornith-1.5-35B-Q4_K_M.gguf";
  std::error_code ec;
  ASSERT_TRUE(std::filesystem::exists(path, ec)) << "missing archived checkpoint " << path;
  auto checkpoint = ReadCheckpoint(path);
  ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->architecture, "qwen35moe");
  const Checkpoint original = *checkpoint;
  EXPECT_EQ(FindImportMapping("gguf", "qwen35moe"), &spec::mappings::Qwen35MoeGgufMapping());

  auto bound = NormalizationBound(*checkpoint);
  ASSERT_TRUE(bound) << bound.error().ToString();
  const NormalizationLimits limits{bound->metadata_bytes, bound->work_units};
  auto plan = Normalize(std::move(*checkpoint), limits);
  ASSERT_TRUE(plan) << plan.error().ToString();
  const std::array<std::span<const spec::SourceTensor>, 1> tables{plan->canonical().tensors};
  auto valid = components::ValidateSpec(plan->spec(), tables);
  ASSERT_TRUE(valid) << valid.error();
  ASSERT_EQ(plan->spec().stages.size(), 1U);
  const auto& layers = plan->spec().stages[0].layers;
  ASSERT_EQ(layers.size(), 40U);
  for (std::size_t i = 0; i < layers.size(); ++i) {
    const bool full = (i + 1) % 4 == 0;
    std::vector<std::string_view> kinds;
    for (const auto& c : layers[i].components) kinds.push_back(c.kind);
    EXPECT_EQ(kinds, (std::vector<std::string_view>{full ? "attention.dense" : "attention.gdn",
                                                    "ffn.moe"}))
        << "layer " << i;
    const auto* moe = layers[i].components[1].Find("experts");
    ASSERT_NE(moe, nullptr);
    EXPECT_EQ(std::get<std::int64_t>(moe->value), 256);
    const auto* used = layers[i].components[1].Find("used");
    ASSERT_NE(used, nullptr);
    EXPECT_EQ(std::get<std::int64_t>(used->value), 8);
  }
  // No tensor of the trailing block is the stage's: all 17 are source
  // tensors the stage does not read (blk.40.*).
  std::size_t trailing = 0;
  for (const auto& tensor : plan->canonical().tensors)
    if (tensor.name.starts_with("blk.40.")) ++trailing;
  EXPECT_EQ(trailing, 0U);

  // Its approval (runtime/approvals.cc) pins this source.
  const auto* approval = runtime::FindApprovalNamed("ornith-1.5-35b-a3b-q4_k_m");
  ASSERT_NE(approval, nullptr);
  EXPECT_EQ(approval->architecture, plan->canonical().architecture);
  EXPECT_EQ(approval->container, plan->canonical().container);
  EXPECT_TRUE(std::ranges::equal(approval->folds, plan->canonical().folds));
  EXPECT_EQ(approval->tensors, plan->canonical().tensors.size());
  const auto inventory = runtime::internal::CheckInventory(plan->canonical(), *approval);
  EXPECT_TRUE(inventory) << (inventory ? "" : inventory.error());
  EXPECT_EQ(base::ToHex(plan->spec().Digest()), approval->spec);

  // A trailing count that leaves no layer, or that is not an integer, is refused.
  for (const std::int64_t count : {41, 1000}) {
    Checkpoint all = original;
    auto entry = std::ranges::find(all.metadata, std::string_view("qwen35moe.nextn_predict_layers"),
                                   &MetaEntry::key);
    ASSERT_NE(entry, all.metadata.end());
    entry->value = count;
    auto refused = Normalize(std::move(all), limits);
    ASSERT_FALSE(refused) << count;
    EXPECT_NE(refused.error().reason.find("leave the stage no layer"), std::string::npos)
        << count << ": " << refused.error().ToString();
    EXPECT_EQ(refused.error().kind, ItemKind::kNone) << count;
  }
  // A tensor of a 42nd layer, past the declared trailing block, is no one's:
  // refused, not left out. (The trailing block's own norm moved to blk.41, so
  // it keeps its own extent; the bound is recomputed for the changed source.)
  Checkpoint stray = original;
  const auto moved =
      std::ranges::find(stray.tensors, std::string("blk.40.attn_norm.weight"), &Tensor::name);
  ASSERT_NE(moved, stray.tensors.end());
  moved->name = "blk.41.attn_norm.weight";
  const auto stray_item = static_cast<std::uint64_t>(moved - stray.tensors.begin());
  auto stray_bound = NormalizationBound(stray);
  auto stray_refused =
      stray_bound
          ? Normalize(std::move(stray), {stray_bound->metadata_bytes, stray_bound->work_units})
          : std::expected<NormalizedPlan, Error>(std::unexpected(stray_bound.error()));
  ASSERT_FALSE(stray_refused);
  EXPECT_EQ(stray_refused.error().reason,
            "tensor has no mapping role or declared ignorable pattern")
      << stray_refused.error().ToString();
  EXPECT_EQ(stray_refused.error().kind, ItemKind::kTensor);
  EXPECT_EQ(stray_refused.error().item, stray_item);
  // Without a trailing count the 41st layer is a trunk layer, which the source cannot supply.
  Checkpoint none = original;
  auto entry = std::ranges::find(none.metadata, std::string_view("qwen35moe.nextn_predict_layers"),
                                 &MetaEntry::key);
  ASSERT_NE(entry, none.metadata.end());
  entry->value = std::int64_t{0};
  auto untrimmed = Normalize(std::move(none), limits);
  EXPECT_FALSE(untrimmed) << "41 layers would need blk.40 to be a gated full-attention one";
}

// Meta's `muse-glimmer` GGUF (F3): 52 dense layers, three sliding-window
// (2,048) RoPE layers then a global NoPE one, each attention with a separate
// sigmoid output gate over the block's input and sandwich norms whose post-norms
// run at 1e-8, an unweighted RMS norm of the embedding rows, and a head with
// the output multiplier and the tanh softcap (llama.cpp's muse-glimmer.cpp).
TEST(MuseGlimmerGgufModelsTest, TheDenseGatedNopeHybridImports) {
  const std::filesystem::path path =
      "/mnt/llm/checkpoints/hf/meta-models/"
      "Muse-Glimmer-30B-GGUF@70bf1b61ac09f91b24d39038091b41c582bc5d7a/"
      "Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf";
  std::error_code ec;
  ASSERT_TRUE(std::filesystem::exists(path, ec)) << "missing archived checkpoint " << path;
  auto checkpoint = ReadCheckpoint(path);
  ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->architecture, "muse-glimmer");
  EXPECT_EQ(FindImportMapping("gguf", "muse-glimmer"), &spec::mappings::MuseGlimmerMapping());
  auto bound = NormalizationBound(*checkpoint);
  ASSERT_TRUE(bound) << bound.error().ToString();
  auto plan = Normalize(std::move(*checkpoint), {bound->metadata_bytes, bound->work_units});
  ASSERT_TRUE(plan) << plan.error().ToString();
  const std::array<std::span<const spec::SourceTensor>, 1> tables{plan->canonical().tensors};
  auto valid = components::ValidateSpec(plan->spec(), tables);
  ASSERT_TRUE(valid) << valid.error();
  ASSERT_EQ(plan->spec().stages.size(), 1U);
  const auto& stage = plan->spec().stages[0];
  ASSERT_EQ(stage.layers.size(), 52U);
  const auto integer = [](const spec::ComponentRef& c, std::string_view name) {
    const auto* p = c.Find(name);
    return p == nullptr ? std::int64_t{-1} : std::get<std::int64_t>(p->value);
  };
  const auto real = [](const spec::ComponentRef& c, std::string_view name) {
    const auto* p = c.Find(name);
    return p == nullptr ? -1.0 : std::get<double>(p->value);
  };
  for (std::size_t i = 0; i < stage.layers.size(); ++i) {
    const bool global = (i + 1) % 4 == 0;
    ASSERT_EQ(stage.layers[i].components.size(), 2U) << i;
    const auto& attention = stage.layers[i].components[0];
    const auto& ffn = stage.layers[i].components[1];
    EXPECT_EQ(attention.kind, "attention.dense") << i;
    EXPECT_EQ(ffn.kind, "ffn.glu") << i;
    EXPECT_EQ(integer(attention, "window"), global ? 0 : 2048) << i;
    EXPECT_EQ(integer(attention, "rope_dims"), global ? 0 : 128) << i;
    EXPECT_EQ(integer(attention, "heads"), 32) << i;
    EXPECT_EQ(integer(attention, "kv_heads"), 2) << i;
    EXPECT_NEAR(real(attention, "post_eps"), 1e-8, 1e-15) << i;
    EXPECT_NEAR(real(ffn, "post_eps"), 1e-8, 1e-15) << i;
    EXPECT_NEAR(real(attention, "eps"), 1e-5, 1e-9) << i;
    ASSERT_NE(attention.Find("separate_output_gate"), nullptr) << i;
    EXPECT_TRUE(std::get<bool>(attention.Find("separate_output_gate")->value)) << i;
    ASSERT_NE(attention.Find("rotation"), nullptr) << i;
    EXPECT_EQ(std::get<std::string>(attention.Find("rotation")->value), "normal") << i;
  }
  ASSERT_TRUE(stage.embedding.has_value());
  EXPECT_NEAR(real(*stage.embedding, "norm_eps"), 1e-5, 1e-9);
  ASSERT_TRUE(stage.heads.softcap.has_value());
  EXPECT_DOUBLE_EQ(*stage.heads.softcap, 20.0);
  ASSERT_TRUE(stage.heads.output.has_value());
  EXPECT_NEAR(real(*stage.heads.output, "scale"), 0.1961161345243454, 1e-12);

  // Its approval (runtime/approvals.cc) pins this source.
  const auto* approval = runtime::FindApprovalNamed("muse-glimmer-30b-q4_k_m");
  ASSERT_NE(approval, nullptr);
  EXPECT_EQ(approval->architecture, plan->canonical().architecture);
  EXPECT_EQ(approval->container, plan->canonical().container);
  EXPECT_EQ(approval->tensors, plan->canonical().tensors.size());
  const auto inventory = runtime::internal::CheckInventory(plan->canonical(), *approval);
  EXPECT_TRUE(inventory) << (inventory ? "" : inventory.error());
  EXPECT_EQ(base::ToHex(plan->spec().Digest()), approval->spec);
}

// The two archived transformers-form Muse Glimmer checkpoints (F3, the ModelOpt NVFP4 and the
// ExLlamaV3 4.0 bpw): the nested `text_config` is read under the dialect's own architecture
// name `muse_glimmer`, queries and keys are normed without a weight and the block norms are
// stored as w for the components' zero-centered flag (applied as 1 + w at run time), because the
// final norm is not zero-centered and a stage's fold covers all its norm roles or none. The
// layers hold the schedule the config's `layer_types` states (read by the dialect; the archived
// ones are the mapping's "sssg"): another schedule is followed, an unknown label refused.
TEST(MuseGlimmerHfModelsTest, BothCheckpointsFoldOnlyBlockNormsViaNormPlusOne) {
  const std::array<std::filesystem::path, 2> paths = {
      "/mnt/llm/checkpoints/hf/nvidia/"
      "Muse-Glimmer-30B-NVFP4@47818374517751c48c55cde2621594926b1888b6",
      "/mnt/llm/checkpoints/hf/turboderp/"
      "Muse-Glimmer-30B-exl3@cbe266d6c3be4476bf7f47ae7cf8402d990a2bdc"};
  for (const auto& path : paths) {
    SCOPED_TRACE(path.string());
    std::error_code ec;
    ASSERT_TRUE(std::filesystem::exists(path, ec)) << "missing archived checkpoint " << path;
    auto checkpoint = ReadCheckpoint(path);
    ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
    EXPECT_EQ(checkpoint->architecture, "muse_glimmer");
    {
      // The dialect reads the config's schedule: layer 0 stated global (with its rotary base
      // 0) is global (no window, NoPE), not the mapping's repeated "sssg". A label no layer
      // type has, a schedule its rotary bases contradict, and a config stating neither list
      // are refused.
      const auto edited = [&](std::optional<std::string> label, std::optional<double> theta,
                              bool drop_both = false) {
        Checkpoint changed = *checkpoint;
        if (drop_both) {
          std::erase_if(changed.metadata, [](const MetaEntry& e) {
            return e.key == "text_config.layer_types" || e.key == "text_config.layer_rope_theta";
          });
          return changed;
        }
        for (auto& e : changed.metadata) {
          if (e.key == "text_config.layer_types" && label) {
            auto* labels = std::get_if<std::vector<std::string>>(&e.value);
            EXPECT_NE(labels, nullptr);
            if (labels != nullptr && !labels->empty()) labels->front() = *label;
          }
          if (e.key == "text_config.layer_rope_theta" && theta) {
            auto* thetas = std::get_if<std::vector<double>>(&e.value);
            EXPECT_NE(thetas, nullptr);
            if (thetas != nullptr && !thetas->empty()) thetas->front() = *theta;
          }
        }
        return changed;
      };
      const auto normalized = [&](Checkpoint source) -> std::expected<NormalizedPlan, Error> {
        auto b = NormalizationBound(source);
        if (!b) return std::unexpected(b.error());
        return Normalize(std::move(source), {b->metadata_bytes, b->work_units});
      };
      auto global_plan = normalized(edited("full_attention", 0.0));
      ASSERT_TRUE(global_plan) << global_plan.error().ToString();
      const auto& first = global_plan->spec().stages.at(0).layers.at(0).components.at(0);
      const auto* window = first.Find("window");
      ASSERT_NE(window, nullptr);
      EXPECT_EQ(std::get<std::int64_t>(window->value), 0);
      const auto& second = global_plan->spec().stages.at(0).layers.at(1).components.at(0);
      const auto* second_window = second.Find("window");
      ASSERT_NE(second_window, nullptr);
      EXPECT_EQ(std::get<std::int64_t>(second_window->value), 2048);
      // One list changed alone: the other contradicts it.
      for (const auto& [label, theta] :
           std::array<std::pair<std::optional<std::string>, std::optional<double>>, 2>{
               {{"full_attention", std::nullopt}, {std::nullopt, 0.0}}}) {
        auto refused = normalized(edited(label, theta));
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().reason, "source does not satisfy the architecture mapping")
            << refused.error().ToString();
        EXPECT_NE(refused.error().ToString().find("layer 0's value disagrees with its layer type"),
                  std::string::npos)
            << refused.error().ToString();
        EXPECT_EQ(refused.error().kind, ItemKind::kNone);
        EXPECT_EQ(refused.error().item, kNoItem);
      }
      auto neither = normalized(edited(std::nullopt, std::nullopt, true));
      ASSERT_FALSE(neither);
      EXPECT_NE(neither.error().ToString().find("states the layer schedule"), std::string::npos)
          << neither.error().ToString();
      EXPECT_EQ(neither.error().kind, ItemKind::kNone);
      EXPECT_EQ(neither.error().item, kNoItem);
      // `layer_types` absent: the repeated "sssg" stands only because the rotary
      // bases confirm it (layer 3 global, layer 0 sliding).
      {
        Checkpoint types_absent = *checkpoint;
        std::erase_if(types_absent.metadata,
                      [](const MetaEntry& e) { return e.key == "text_config.layer_types"; });
        auto confirmed = normalized(std::move(types_absent));
        ASSERT_TRUE(confirmed) << confirmed.error().ToString();
        const auto& layers = confirmed->spec().stages.at(0).layers;
        ASSERT_EQ(layers.size(), 52U);
        for (const std::size_t i : {std::size_t{0}, std::size_t{3}}) {
          const auto* w = layers[i].components.at(0).Find("window");
          ASSERT_NE(w, nullptr);
          EXPECT_EQ(std::get<std::int64_t>(w->value), i == 3 ? 0 : 2048) << i;
        }
      }
      // No stated rotary base: the list is held to the chain's fallback (500000).
      {
        Checkpoint base_absent = *checkpoint;
        const auto before = base_absent.metadata.size();
        std::erase_if(base_absent.metadata, [](const MetaEntry& e) {
          return e.key == "text_config.rope_parameters.rope_theta";
        });
        ASSERT_EQ(base_absent.metadata.size() + 1, before);
        auto fallback = normalized(std::move(base_absent));
        EXPECT_TRUE(fallback) << fallback.error().ToString();
      }
      // A rotary-base list one short covers no schedule: refused at its key.
      {
        Checkpoint short_list = *checkpoint;
        const auto at = std::ranges::find(
            short_list.metadata, std::string_view("text_config.layer_rope_theta"), &MetaEntry::key);
        ASSERT_NE(at, short_list.metadata.end());
        auto* thetas = std::get_if<std::vector<double>>(&at->value);
        ASSERT_NE(thetas, nullptr);
        thetas->pop_back();
        const auto theta_item = static_cast<std::uint64_t>(at - short_list.metadata.begin());
        auto refused = normalized(std::move(short_list));
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().reason, "selected layer list does not cover every layer")
            << refused.error().ToString();
        EXPECT_EQ(refused.error().kind, ItemKind::kKey);
        EXPECT_EQ(refused.error().item, theta_item);
      }
      auto unknown_source = edited("chunked_attention", std::nullopt);
      const auto label_at = std::ranges::find(
          unknown_source.metadata, std::string_view("text_config.layer_types"), &MetaEntry::key);
      ASSERT_NE(label_at, unknown_source.metadata.end());
      const auto label_item =
          static_cast<std::uint64_t>(label_at - unknown_source.metadata.begin());
      auto unknown = normalized(std::move(unknown_source));
      ASSERT_FALSE(unknown) << "an unknown layer type label must be refused";
      EXPECT_EQ(unknown.error().reason, "unknown layer type label") << unknown.error().ToString();
      EXPECT_EQ(unknown.error().kind, ItemKind::kKey);
      EXPECT_EQ(unknown.error().item, label_item);
    }
    auto bound = NormalizationBound(*checkpoint);
    ASSERT_TRUE(bound) << bound.error().ToString();
    auto plan = Normalize(std::move(*checkpoint), {bound->metadata_bytes, bound->work_units});
    ASSERT_TRUE(plan) << plan.error().ToString();
    const std::array<std::span<const spec::SourceTensor>, 1> tables{plan->canonical().tensors};
    auto valid = components::ValidateSpec(plan->spec(), tables);
    ASSERT_TRUE(valid) << valid.error();
    ASSERT_EQ(plan->spec().stages.size(), 1U);
    const auto& stage = plan->spec().stages[0];
    ASSERT_EQ(stage.layers.size(), 52U);
    EXPECT_EQ(stage.folds, std::vector<std::string>{"norm.plus_one"});
    ASSERT_EQ(plan->planned_folds().size(), 1U);
    EXPECT_EQ(plan->planned_folds()[0].fold, "norm.plus_one");
    EXPECT_EQ(plan->planned_folds()[0].outputs.size(), 52U * 4U);
    ASSERT_TRUE(plan->is_indexed());
    for (const std::uint32_t oi : plan->planned_folds()[0].outputs) {
      const auto& name = plan->parts().outputs()[oi].name;
      EXPECT_NE(name, "output_norm.weight");
      EXPECT_NE(name, "model.norm.weight");
    }
    const auto integer = [](const spec::ComponentRef& c, std::string_view name) {
      const auto* p = c.Find(name);
      return p == nullptr ? std::int64_t{-1} : std::get<std::int64_t>(p->value);
    };
    const auto real = [](const spec::ComponentRef& c, std::string_view name) {
      const auto* p = c.Find(name);
      return p == nullptr ? -1.0 : std::get<double>(p->value);
    };
    const auto flag = [](const spec::ComponentRef& c, std::string_view name) {
      const auto* p = c.Find(name);
      return p != nullptr && std::get<bool>(p->value);
    };
    // The config's own per-layer lists: `layer_types` (read by the dialect) and
    // `layer_rope_theta` (0 on the global NoPE layers) agree with the schedule built.
    const auto list_of = [&](std::string_view key) {
      std::ifstream in(path / "config.json");
      std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      const auto at = text.find(std::format("\"{}\"", key));
      EXPECT_NE(at, std::string::npos) << key;
      const auto open = text.find('[', at);
      const auto close = text.find(']', open);
      return text.substr(open + 1, close - open - 1);
    };
    const std::string types = list_of("layer_types"), thetas = list_of("layer_rope_theta");
    std::size_t sliding_in_config = 0, full_in_config = 0, zero_thetas = 0;
    for (std::size_t at = 0; (at = types.find("sliding_attention", at)) != std::string::npos; ++at)
      ++sliding_in_config;
    for (std::size_t at = 0; (at = types.find("full_attention", at)) != std::string::npos; ++at)
      ++full_in_config;
    for (std::size_t from = 0; from < thetas.size();) {
      const auto comma = thetas.find(',', from);
      const std::string item =
          thetas.substr(from, comma == std::string::npos ? comma : comma - from);
      const auto digit = item.find_first_not_of(" \n\t");
      if (digit != std::string::npos && item[digit] == '0') ++zero_thetas;
      from = comma == std::string::npos ? thetas.size() : comma + 1;
    }
    EXPECT_EQ(sliding_in_config, 39U);
    EXPECT_EQ(full_in_config, 13U);
    EXPECT_EQ(zero_thetas, 13U);
    for (std::size_t i = 0; i < stage.layers.size(); ++i) {
      const bool global = (i + 1) % 4 == 0;
      const auto& attention = stage.layers[i].components[0];
      const auto& ffn = stage.layers[i].components[1];
      EXPECT_EQ(integer(attention, "window"), global ? 0 : 2048) << i;
      EXPECT_EQ(integer(attention, "rope_dims"), global ? 0 : 128) << i;
      EXPECT_NEAR(real(attention, "post_eps"), 1e-8, 1e-15) << i;
      EXPECT_NEAR(real(ffn, "post_eps"), 1e-8, 1e-15) << i;
      EXPECT_EQ(attention.Find("norm_zero_centered"), nullptr) << i;
      EXPECT_EQ(ffn.Find("norm_zero_centered"), nullptr) << i;
      EXPECT_TRUE(flag(attention, "qk_norm_unweighted")) << i;
      EXPECT_FALSE(flag(attention, "qk_norm")) << i;
      EXPECT_NEAR(real(attention, "scale"), 3.87 / std::sqrt(128.0), 1e-6) << i;
    }
    ASSERT_TRUE(stage.heads.final_norm.has_value());
    ASSERT_NE(stage.heads.final_norm->Find("norm_zero_centered"), nullptr);
    EXPECT_FALSE(flag(*stage.heads.final_norm, "norm_zero_centered"));
    ASSERT_TRUE(stage.heads.output.has_value());
    EXPECT_NEAR(real(*stage.heads.output, "scale"), 0.19611613513818404, 1e-9);
    ASSERT_TRUE(stage.heads.softcap.has_value());
    EXPECT_DOUBLE_EQ(*stage.heads.softcap, 20.0);
  }
}

// The archived ModelOpt NVFP4 checkpoint (F2): its 130 FP8 projections are
// single-block fp8_scaled tensors, the value-head fold is planned over them,
// and the spec validates.
TEST(OrnithNvfp4ModelsTest, Fp8ProjectionsAreSingleBlockAndTheFoldIsPlanned) {
  const std::filesystem::path path =
      "/mnt/llm/checkpoints/hf/ornith-ai/"
      "Ornith-1.5-35B-A3B-NVFP4@94e431d9cc47fa1986a7a1a4e9a80f7f118b03aa";
  std::error_code ec;
  ASSERT_TRUE(std::filesystem::exists(path, ec)) << "missing archived checkpoint " << path;
  auto checkpoint = ReadCheckpoint(path);
  ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
  auto bound = NormalizationBound(*checkpoint);
  ASSERT_TRUE(bound) << bound.error().ToString();
  auto plan = Normalize(std::move(*checkpoint), {bound->metadata_bytes, bound->work_units});
  ASSERT_TRUE(plan) << plan.error().ToString();
  const std::array<std::span<const spec::SourceTensor>, 1> tables{plan->canonical().tensors};
  auto valid = components::ValidateSpec(plan->spec(), tables);
  ASSERT_TRUE(valid) << valid.error();
  std::size_t fp8 = 0;
  for (const auto& t : plan->canonical().tensors) {
    if (t.format.encoding != Encoding::kFp8Scaled || t.part != PartRole::kCodes) continue;
    ++fp8;
    EXPECT_EQ(t.format.params.block_rows, t.format.shape.ne[1]) << t.name;
    EXPECT_EQ(t.format.params.block_cols, t.format.shape.ne[0]) << t.name;
  }
  EXPECT_EQ(fp8, 130U);
  bool tiled = false;
  for (const auto& f : plan->planned_folds()) tiled = tiled || f.fold == "gdn.value_heads_tiled";
  EXPECT_TRUE(tiled);
}

// The archived Qwen3.8-27B releases (F17c): where every GDN role's parts
// permute (ModelOpt's single-block FP8 projections) the value heads are tiled
// at import; where some do not (EXL3's trellis, the official FP8's 128 x 128
// blocks, whose BF16 block scales widen to F32) the stage keeps the
// checkpoint's key-grouped order and records no fold; every spec validates.
TEST(Qwen38Dense27BModelsTest, ValueHeadOrderFollowsWhatTheEncodingsPermute) {
  const std::string root = "/mnt/llm/checkpoints/hf/";
  const std::array<std::pair<std::string_view, bool>, 4> releases{{
      {"turboderp/Qwen3.8-27B-exl3@113cf7ab958054860e43fb7f3063b1af19171095", false},
      {"turboderp/Qwen3.8-27B-exl3@86b95530f9d365d90dd24d01a997a8de0cdf6c55", false},
      {"Qwen/Qwen3.8-27B-FP8@017b9c7af6b5689d5dd426a76e0bc077eb5ca20a", false},
      {"nvidia/Qwen3.8-27B-NVFP4@482ca0f3832238542f8f5295dde86b5f22711d80", true},
  }};
  for (const auto& [release, tiled] : releases) {
    SCOPED_TRACE(release);
    const std::filesystem::path path = root + std::string(release);
    std::error_code ec;
    ASSERT_TRUE(std::filesystem::exists(path, ec)) << "missing archived checkpoint " << path;
    auto checkpoint = ReadCheckpoint(path);
    ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
    auto bound = NormalizationBound(*checkpoint);
    ASSERT_TRUE(bound) << bound.error().ToString();
    auto plan = Normalize(std::move(*checkpoint), {bound->metadata_bytes, bound->work_units});
    ASSERT_TRUE(plan) << plan.error().ToString();
    const std::array<std::span<const spec::SourceTensor>, 1> tables{plan->canonical().tensors};
    auto valid = components::ValidateSpec(plan->spec(), tables);
    ASSERT_TRUE(valid) << valid.error();
    bool planned = false;
    for (const auto& f : plan->planned_folds())
      planned = planned || f.fold == "gdn.value_heads_tiled";
    EXPECT_EQ(planned, tiled);
    ASSERT_FALSE(plan->spec().stages.empty());
    EXPECT_EQ(std::ranges::contains(plan->spec().stages[0].folds, "gdn.value_heads_tiled"), tiled);
    EXPECT_TRUE(std::ranges::contains(plan->spec().stages[0].folds, "ssm.a_neg_exp"));
    // ModelOpt's NVFP4 linears (the MLPs and the output head) write an
    // input_scale, which declares them W4A4 (fp4_inputs); nothing else is.
    std::size_t declared = 0;
    for (const auto& t : plan->canonical().tensors) {
      if (t.part != PartRole::kCodes || !t.format.params.fp4_inputs) continue;
      ++declared;
      EXPECT_EQ(t.format.encoding, Encoding::kNvfp4) << t.name;
    }
    EXPECT_EQ(declared, tiled ? (64U * 3U) + 1U : 0U);
  }
}

// The same revision's MTP drafter (`mtp-Qwen3.8-27B-Q4_0.gguf`, llama.cpp's
// `convert_hf_to_gguf.py --mtp`: general.architecture qwen35, block_count 65,
// its NextN block stored as blk.64) imports by naming its component onto the
// F1 target (P2a, docs/experiments/m35-qwen38-27b-mtp): its layer renumbered
// from 0 (Mapping::source_layers_key), its stage-level NextN tensors named
// without the layer (TensorAlias::stage_layer), the target's final norm copy
// not read, the drafter composed as one full-attention stage reading the
// target's final norm output of every row. A total that does not hold the
// block, or more than the one block llama.cpp's graph_mtp runs, is refused.
TEST(Qwen38DenseGgufModelsTest, TheMtpDrafterImportsOntoItsTarget) {
  const std::filesystem::path dir =
      "/mnt/llm/checkpoints/hf/ggml-org/Qwen3.8-27B-GGUF@71bc7b627595dc8a91039addd9c791ae548d6747";
  std::error_code ec;
  ASSERT_TRUE(std::filesystem::exists(dir / "mtp-Qwen3.8-27B-Q4_0.gguf", ec)) << dir;
  auto target_checkpoint = ReadCheckpoint(dir / "Qwen3.8-27B-Q4_K_M.gguf");
  ASSERT_TRUE(target_checkpoint) << target_checkpoint.error().ToString();
  auto target_bound = NormalizationBound(*target_checkpoint);
  ASSERT_TRUE(target_bound) << target_bound.error().ToString();
  auto target_plan = Normalize(std::move(*target_checkpoint),
                               {target_bound->metadata_bytes, target_bound->work_units});
  ASSERT_TRUE(target_plan) << target_plan.error().ToString();
  const NormalizationTarget target{&spec::mappings::Qwen35Mapping(), target_plan->spec(),
                                   target_plan->canonical()};

  auto checkpoint = ReadCheckpoint(dir / "mtp-Qwen3.8-27B-Q4_0.gguf");
  ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->architecture, "qwen35");
  EXPECT_EQ(FindImportMapping("gguf", "qwen35", "mtp"), &spec::mappings::Qwen35MtpMapping());
  const Checkpoint original = *checkpoint;
  const NormalizeOptions options{.component = "mtp"};
  const auto normalize = [&](Checkpoint source) -> std::expected<NormalizedPlan, Error> {
    auto bound = NormalizationBound(source, {.component = "mtp"});
    if (!bound) return std::unexpected(bound.error());
    return Normalize(std::move(source), {bound->metadata_bytes, bound->work_units}, &target,
                     options);
  };
  auto plan = normalize(original);
  ASSERT_TRUE(plan) << plan.error().ToString();
  EXPECT_EQ(plan->canonical().architecture, "qwen35-mtp");
  std::vector<std::string> names;
  for (const auto& t : plan->canonical().tensors) names.push_back(t.name);
  std::ranges::sort(names);
  EXPECT_EQ(names, (std::vector<std::string>{
                       "blk.0.attn_k.weight", "blk.0.attn_k_norm.weight", "blk.0.attn_norm.weight",
                       "blk.0.attn_output.weight", "blk.0.attn_q.weight",
                       "blk.0.attn_q_norm.weight", "blk.0.attn_v.weight", "blk.0.ffn_down.weight",
                       "blk.0.ffn_gate.weight", "blk.0.ffn_norm.weight", "blk.0.ffn_up.weight",
                       "nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight",
                       "nextn.shared_head_norm.weight", "output.weight", "token_embd.weight"}));
  // The composed spec: the target, then the drafter's stage.
  const auto& model = plan->spec();
  ASSERT_EQ(model.stages.size(), 2U);
  const auto& stage = model.stages[1];
  EXPECT_EQ(stage.name, "mtp");
  ASSERT_TRUE(stage.drafting.has_value());
  EXPECT_TRUE(std::holds_alternative<spec::MtpDraft>(*stage.drafting));
  ASSERT_EQ(stage.layers.size(), 1U);
  std::vector<std::string_view> kinds;
  for (const auto& c : stage.layers[0].components) kinds.push_back(c.kind);
  EXPECT_EQ(kinds, (std::vector<std::string_view>{"attention.dense", "ffn.glu"}));
  ASSERT_TRUE(stage.embedding.has_value());
  EXPECT_EQ(stage.embedding->kind, "embedding.mtp");
  const auto* joined = stage.embedding->Find("joined");
  ASSERT_NE(joined, nullptr);
  EXPECT_TRUE(std::get<bool>(joined->value));
  ASSERT_TRUE(stage.heads.final_norm.has_value());
  const auto* features = stage.heads.final_norm->Find("features");
  ASSERT_NE(features, nullptr);
  EXPECT_TRUE(std::get<bool>(features->value));
  // The target writes the drafter's feature: its final norm's output.
  const auto tap = std::ranges::find(model.stages[0].taps, "features", &spec::FeatureTap::name);
  ASSERT_NE(tap, model.stages[0].taps.end());
  EXPECT_EQ(tap->point, spec::TapPoint::kPostFinalNorm);
  const std::array<std::span<const spec::SourceTensor>, 2> tables{target_plan->canonical().tensors,
                                                                  plan->canonical().tensors};
  auto valid = components::ValidateSpec(model, tables, components::ValidationPurpose::kImport);
  EXPECT_TRUE(valid) << (valid ? "" : valid.error());
  // Its approval pins this source, its native inventory and the composition
  // with the approved target.
  const auto* approval = runtime::FindApprovalNamed("mtp-qwen3.8-27b-q4_0");
  ASSERT_NE(approval, nullptr);
  EXPECT_TRUE(approval->drafter);
  EXPECT_EQ(approval->target, "qwen3.8-27b-q4_k_m");
  EXPECT_EQ(approval->architecture, plan->canonical().architecture);
  EXPECT_EQ(approval->container, plan->canonical().container);
  EXPECT_TRUE(plan->canonical().folds.empty());
  EXPECT_EQ(approval->tensors, plan->canonical().tensors.size());
  const auto inventory = runtime::internal::CheckInventory(plan->canonical(), *approval);
  EXPECT_TRUE(inventory) << (inventory ? "" : inventory.error());
  EXPECT_EQ(base::ToHex(model.Digest()), approval->spec);

  const auto with = [&](std::string_view key, std::int64_t value) {
    Checkpoint changed = original;
    auto entry = std::ranges::find(changed.metadata, key, &MetaEntry::key);
    EXPECT_NE(entry, changed.metadata.end()) << key;
    if (entry != changed.metadata.end()) entry->value = value;
    return changed;
  };
  const auto refused = [](const std::expected<NormalizedPlan, Error>& got, Rule rule,
                          std::string_view reason) {
    ASSERT_FALSE(got) << "accepted";
    EXPECT_EQ(got.error().rule, rule) << got.error().ToString();
    EXPECT_NE(got.error().reason.find(reason), std::string::npos) << got.error().ToString();
  };
  // A total of 64 places the drafter's layer at blk.63: blk.64 is no layer.
  refused(normalize(with("qwen35.block_count", 64)), Rule::kContainer,
          "tensor has no mapping role or declared ignorable pattern");
  // A total below the stage's layers is no trailing block at all.
  refused(normalize(with("qwen35.block_count", 0)), Rule::kBounds,
          "source layer total does not hold the stage's trailing layers");
  // Two NextN blocks are not graph_mtp's one.
  refused(normalize(with("qwen35.nextn_predict_layers", 2)), Rule::kContainer,
          "source profile requirement disagrees");
}

// The revision's DFlash2 drafter (dflash-Qwen3.8-27B-Q4_0.gguf, llama.cpp's
// `dflash` architecture with a candidate selector; slice P2b) imports onto
// the F1 target by naming its component (`dflash2`; the architecture alone
// still selects DSpark's mapping): five non-causal sliding-window layers whose
// attention and FFN conv.dynamic wraps, an injected cache the target's taps
// entering dflash.target_layers write, the target's token table and head, a
// candidate selector of 16; a block of 8 rows whose first is its anchor
// (seven proposals), its ring the source's window and 256 cells. A causal,
// unwindowed or other-sectioned source is refused; another window is not.
TEST(Qwen38DenseGgufModelsTest, TheDflash2DrafterImportsOntoItsTarget) {
  const std::filesystem::path dir =
      "/mnt/llm/checkpoints/hf/ggml-org/Qwen3.8-27B-GGUF@71bc7b627595dc8a91039addd9c791ae548d6747";
  std::error_code ec;
  ASSERT_TRUE(std::filesystem::exists(dir / "dflash-Qwen3.8-27B-Q4_0.gguf", ec)) << dir;
  auto target_checkpoint = ReadCheckpoint(dir / "Qwen3.8-27B-Q4_K_M.gguf");
  ASSERT_TRUE(target_checkpoint) << target_checkpoint.error().ToString();
  auto target_bound = NormalizationBound(*target_checkpoint);
  ASSERT_TRUE(target_bound) << target_bound.error().ToString();
  auto target_plan = Normalize(std::move(*target_checkpoint),
                               {target_bound->metadata_bytes, target_bound->work_units});
  ASSERT_TRUE(target_plan) << target_plan.error().ToString();
  const NormalizationTarget target{&spec::mappings::Qwen35Mapping(), target_plan->spec(),
                                   target_plan->canonical()};

  auto checkpoint = ReadCheckpoint(dir / "dflash-Qwen3.8-27B-Q4_0.gguf");
  ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->architecture, "dflash");
  EXPECT_EQ(FindImportMapping("gguf", "dflash", "dflash2"), &spec::mappings::Dflash2GgufMapping());
  EXPECT_EQ(FindImportMapping("gguf", "dflash"), &spec::mappings::DsparkMapping());
  const Checkpoint original = *checkpoint;
  const NormalizeOptions options{.component = "dflash2"};
  const auto normalize = [&](Checkpoint source) -> std::expected<NormalizedPlan, Error> {
    auto bound = NormalizationBound(source, {.component = "dflash2"});
    if (!bound) return std::unexpected(bound.error());
    return Normalize(std::move(source), {bound->metadata_bytes, bound->work_units}, &target,
                     options);
  };
  auto plan = normalize(original);
  ASSERT_TRUE(plan) << plan.error().ToString();
  EXPECT_EQ(plan->canonical().architecture, "dflash2");
  EXPECT_TRUE(plan->canonical().folds.empty());
  // Its own 81 tensors (the target's table and head are bound by stage).
  std::vector<std::string> names;
  for (const auto& t : plan->canonical().tensors) names.push_back(t.name);
  std::ranges::sort(names);
  EXPECT_EQ(names.size(), 81U);
  for (const std::string_view name :
       {"fc.weight", "enc.output_norm.weight", "output_norm.weight", "selector_hidden.weight",
        "selector_predecessor.weight", "selector_successor.weight", "blk.4.attn_conv_base",
        "blk.4.attn_conv_proj.weight", "blk.4.ffn_conv_base", "blk.4.ffn_conv_proj.weight"})
    EXPECT_TRUE(std::ranges::contains(names, name)) << name;
  const auto& model = plan->spec();
  ASSERT_EQ(model.stages.size(), 2U);
  const auto& stage = model.stages[1];
  EXPECT_EQ(stage.name, "dflash2");
  ASSERT_TRUE(stage.drafting.has_value());
  const auto* block = std::get_if<spec::BlockDraft>(&*stage.drafting);
  ASSERT_NE(block, nullptr);
  EXPECT_EQ(block->max_proposals, 7U);
  EXPECT_EQ(block->fill_token, 248070);
  EXPECT_TRUE(block->anchor_row);
  ASSERT_EQ(stage.layers.size(), 5U);
  for (const auto& layer : stage.layers) {
    std::vector<std::string_view> kinds;
    for (const auto& c : layer.components) kinds.push_back(c.kind);
    EXPECT_EQ(kinds, (std::vector<std::string_view>{"attention.dense", "ffn.glu"}));
    const auto& attention = layer.components[0];
    EXPECT_EQ(std::get<std::string>(attention.Find("cache")->value), "injected");
    EXPECT_EQ(std::get<std::int64_t>(attention.Find("window")->value), 2048);
    EXPECT_EQ(std::get<std::int64_t>(attention.Find("cells")->value), 2048 + 256);
    EXPECT_EQ(std::get<std::int64_t>(attention.Find("conv_taps")->value), 2);
    EXPECT_EQ(std::get<std::int64_t>(attention.Find("conv_group")->value), 16);
    EXPECT_EQ(std::get<std::int64_t>(layer.components[1].Find("conv_taps")->value), 2);
  }
  ASSERT_TRUE(stage.embedding.has_value());
  EXPECT_EQ(stage.embedding->kind, "embedding.inject");
  EXPECT_EQ(std::get<std::int64_t>(stage.embedding->Find("taps")->value), 5);
  EXPECT_EQ(std::get<std::int64_t>(stage.embedding->Find("cells")->value), 2048 + 256);
  ASSERT_TRUE(stage.heads.output.has_value());
  EXPECT_EQ(std::get<std::int64_t>(stage.heads.output->Find("selector_top_k")->value), 16);
  // The target writes the injection's taps: the streams entering layers
  // 6, 20, 34, 48 and 62 (those after 5, 19, 33, 47 and 61).
  const std::array<std::uint32_t, 5> after{5, 19, 33, 47, 61};
  for (std::size_t i = 0; i < after.size(); ++i) {
    const auto tap = std::ranges::find(model.stages[0].taps, std::format("features_{}", i),
                                       &spec::FeatureTap::name);
    ASSERT_NE(tap, model.stages[0].taps.end()) << i;
    EXPECT_EQ(tap->point, spec::TapPoint::kLayerOut);
    EXPECT_EQ(tap->layer, after[i]);
  }
  const std::array<std::span<const spec::SourceTensor>, 2> tables{target_plan->canonical().tensors,
                                                                  plan->canonical().tensors};
  auto valid = components::ValidateSpec(model, tables, components::ValidationPurpose::kImport);
  EXPECT_TRUE(valid) << (valid ? "" : valid.error());
  // Its approval pins this source, its native inventory and the composition
  // with the approved target.
  const auto* approval = runtime::FindApprovalNamed("dflash2-qwen3.8-27b-q4_0");
  ASSERT_NE(approval, nullptr);
  EXPECT_TRUE(approval->drafter);
  EXPECT_EQ(approval->target, "qwen3.8-27b-q4_k_m");
  EXPECT_EQ(approval->architecture, plan->canonical().architecture);
  EXPECT_EQ(approval->container, plan->canonical().container);
  EXPECT_EQ(approval->tensors, plan->canonical().tensors.size());
  const auto inventory = runtime::internal::CheckInventory(plan->canonical(), *approval);
  EXPECT_TRUE(inventory) << (inventory ? "" : inventory.error());
  EXPECT_EQ(base::ToHex(model.Digest()), approval->spec);

  const auto refused = [](const std::expected<NormalizedPlan, Error>& got) {
    ASSERT_FALSE(got) << "accepted";
    EXPECT_EQ(got.error().rule, Rule::kContainer) << got.error().ToString();
  };
  const auto with = [&](std::string_view key, MetaValue value) {
    Checkpoint changed = original;
    auto entry = std::ranges::find(changed.metadata, key, &MetaEntry::key);
    EXPECT_NE(entry, changed.metadata.end()) << key;
    if (entry != changed.metadata.end()) entry->value = std::move(value);
    return changed;
  };
  // Causal block attention is another model.
  refused(normalize(with("dflash.attention.causal", true)));
  // Another window sizes the ring from the source's key (the window and a
  // 256-cell step of block rows): not one checkpoint's 2,048.
  {
    auto other = normalize(with("dflash.attention.sliding_window", std::int64_t{1024}));
    ASSERT_TRUE(other) << other.error().ToString();
    const auto& other_stage = other->spec().stages[1];
    for (const auto& layer : other_stage.layers) {
      const auto& attention = layer.components[0];
      EXPECT_EQ(std::get<std::int64_t>(attention.Find("window")->value), 1024);
      EXPECT_EQ(std::get<std::int64_t>(attention.Find("cells")->value), 1024 + 256);
    }
    ASSERT_TRUE(other_stage.embedding.has_value());
    EXPECT_EQ(std::get<std::int64_t>(other_stage.embedding->Find("cells")->value), 1024 + 256);
    const std::array<std::span<const spec::SourceTensor>, 2> other_tables{
        target_plan->canonical().tensors, other->canonical().tensors};
    auto other_valid = components::ValidateSpec(other->spec(), other_tables,
                                                components::ValidationPurpose::kImport);
    EXPECT_TRUE(other_valid) << (other_valid ? "" : other_valid.error());
  }
  // An inconsistent window (none) is refused: at import, or by the injected
  // attention's validation (a windowed ring of more cells than its window).
  {
    auto none = normalize(with("dflash.attention.sliding_window", std::int64_t{0}));
    if (none) {
      const std::array<std::span<const spec::SourceTensor>, 2> none_tables{
          target_plan->canonical().tensors, none->canonical().tensors};
      EXPECT_FALSE(components::ValidateSpec(none->spec(), none_tables,
                                            components::ValidationPurpose::kImport))
          << "a drafter without a window validated";
    }
  }
  // A rotation of two sections is not the whole head's at the row's position.
  refused(
      normalize(with("dflash.rope.dimension_sections", std::vector<std::int64_t>{32, 32, 0, 0})));
  // A layer without the window.
  refused(normalize(
      with("dflash.attention.sliding_window_pattern", std::vector<std::int64_t>{1, 1, 0, 1, 1})));
}

TEST(ImportMlxNormalizeTest, RealStagedNemotronLightningNormalizesCleanly) {
  const char* env_path = std::getenv("LLMP_MLX_NEMOTRON_SOURCE");
  const std::filesystem::path path = env_path != nullptr
                                         ? std::filesystem::path(env_path)
                                         : std::filesystem::path(
                                               "/mnt/llm/checkpoints/hf/TensorFold/"
                                               "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit@"
                                               "8bbcb5b6a46a4409d47832b6fdc2fcc9183c83e8");
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) {
    GTEST_SKIP() << "no staged MLX Nemotron source: " << path;
  }
  auto checkpoint = ReadCheckpoint(path);
  ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->container, "mlx");
  EXPECT_EQ(checkpoint->architecture, "nemotron_h");
  EXPECT_EQ(checkpoint->tensors.size(), 729U);

  auto bound = NormalizationBound(*checkpoint);
  ASSERT_TRUE(bound) << bound.error().ToString();

  NormalizationLimits limits{bound->metadata_bytes, bound->work_units};
  auto plan = Normalize(std::move(*checkpoint), limits);
  ASSERT_TRUE(plan) << plan.error().ToString();
  EXPECT_EQ(plan->canonical().architecture, "nemotron_h");
  EXPECT_EQ(plan->canonical().container, "mlx");
  EXPECT_EQ(plan->canonical().tensors.size(), 729U);

  ASSERT_EQ(plan->spec().stages.size(), 1U);
  const auto& stage = plan->spec().stages[0];
  EXPECT_EQ(stage.layers.size(), 52U);

  unsigned mamba_count = 0;
  unsigned attention_count = 0;
  unsigned moe_count = 0;
  for (const auto& layer : stage.layers) {
    for (const auto& c : layer.components) {
      if (c.kind == "attention.mamba2") {
        ++mamba_count;
      } else if (c.kind == "attention.dense") {
        ++attention_count;
      } else if (c.kind == "ffn.moe") {
        ++moe_count;
      }
    }
  }
  EXPECT_EQ(mamba_count, 23U);
  EXPECT_EQ(attention_count, 6U);
  EXPECT_EQ(moe_count, 23U);
}

}  // namespace
}  // namespace llmp::import
