// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "import/decision_pipeline.h"

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <system_error>
#include <variant>
#include <vector>

#include "base/sha256.h"
#include "components/spatial.h"
#include "import/files.h"
#include "import/image_pipeline.h"
#include "import/readers/safetensors.h"
#include "model/image_pipeline.h"
#include "spec/mappings/clef.h"
#include "spec/stored.h"

namespace llmp::import {
namespace {

constexpr std::string_view kWeights = "joint_head.safetensors";
constexpr std::string_view kConfig = "joint_head_config.json";
constexpr std::string_view kArchitecture = "clef_joint_head";
constexpr std::string_view kOmniArchitecture = "clef_omni_joint_head";

std::unexpected<Error> Bad(std::string_view reason, Rule rule = Rule::kConfig) {
  return std::unexpected(Error{.rule = rule, .reason = reason});
}

}  // namespace

bool HasDecisionHead(const std::filesystem::path& directory) {
  std::error_code error;
  return std::filesystem::is_regular_file(directory / kWeights, error) &&
         std::filesystem::is_regular_file(directory / kConfig, error);
}

std::expected<Checkpoint, Error> ReadDecisionHead(const std::filesystem::path& directory) {
  // The release's own joint_schema_model.py decides the record and head
  // this mapping implements: only the script it was written from imports.
  const auto script_path = directory / "joint_schema_model.py";
  std::error_code ec;
  const auto status = std::filesystem::symlink_status(script_path, ec);
  if (ec == std::errc::no_such_file_or_directory ||
      status.type() == std::filesystem::file_type::not_found) {
    return Bad("the release holds no joint_schema_model.py", Rule::kFileType);
  }
  if (ec) {
    return Bad("cannot stat joint_schema_model.py", Rule::kIo);
  }
  if (!ResolvesInside(directory, script_path)) {
    return Bad("joint_schema_model.py resolves outside source directory", Rule::kEscape);
  }
  auto opened = OpenCheckpointFile(script_path, kNoItem);
  if (!opened) {
    return std::unexpected(opened.error());
  }
  if (opened->bytes > kMaxConfigBytes) {
    return Bad("joint_schema_model.py exceeds size limit", Rule::kBounds);
  }
  std::string text(static_cast<std::size_t>(opened->bytes), '\0');
  if (auto ok = ReadExactly(opened->fd.get(), 0, std::as_writable_bytes(std::span(text)), kNoItem);
      !ok) {
    return std::unexpected(ok.error());
  }
  const std::string digest = base::ToHex(base::Sha256().Update(text).Finish());
  std::string_view architecture;
  if (digest == spec::mappings::kClefScriptSha256 || digest == spec::mappings::kClef2ScriptSha256)
    architecture = kArchitecture;
  else if (digest == spec::mappings::kClefOmniScriptSha256)
    architecture = kOmniArchitecture;
  else
    return Bad("the release's joint_schema_model.py is not the one this decision mapping follows",
               Rule::kUnsupported);
  return ReadSafetensorsSidecar(directory, kWeights, kConfig, architecture);
}

std::expected<DecisionPlan, Error> PlanDecisionPipeline(const Checkpoint& head,
                                                        const artifact::Artifact& backbone) {
  const bool gguf = head.container == "gguf";
  const bool omni = !gguf && head.architecture == kOmniArchitecture;
  if (!gguf && head.architecture != kArchitecture && !omni)
    return Bad("not a decision head", Rule::kUnsupported);
  if (gguf && head.architecture != "clef")
    return Bad("not a Clef GGUF's decision head", Rule::kUnsupported);
  auto stored = spec::StoredSpec(backbone);
  auto lender = spec::SourceOf(backbone);
  if (!stored || !lender || stored->stages.size() != 1 ||
      stored->stages[0].role != spec::StageRole::kTarget)
    return Bad("the decision backbone is no stored target with an output head", Rule::kUnsupported);
  const auto& output_opt = stored->stages[0].heads.output;
  if (!output_opt)
    return Bad("the decision backbone is no stored target with an output head", Rule::kUnsupported);
  const auto& output = *output_opt;
  const auto lexical =
      std::ranges::find(output.weights, std::string_view("weight"), &spec::WeightBinding::role);
  if (lexical == output.weights.end() || !lexical->stage.empty())
    return Bad("the decision backbone's output head binds no weight of its own",
               Rule::kUnsupported);
  const auto value = [&](std::string_view key) -> std::uint64_t {
    const auto* v = head.FindValue(key);
    const auto* n = v != nullptr ? std::get_if<std::int64_t>(v) : nullptr;
    return n != nullptr && *n > 0 ? static_cast<std::uint64_t>(*n) : 0;
  };
  spec::mappings::ClefHeadFacts facts{.lexical_tensor = lexical->tensor};
  if (!gguf) {
    // joint_head_config.json: JointSchemaHead's keyword arguments (its
    // dropout, if stated, is inference-inert).
    for (const auto& entry : head.metadata)
      if (entry.key != "hidden_size" && entry.key != "width" && entry.key != "routing_layers" &&
          entry.key != "layers" && entry.key != "heads" && entry.key != "feedforward" &&
          entry.key != "dropout")
        return Bad("joint_head_config.json has a key the head does not read");
    facts.hidden = value("hidden_size");
    facts.width = value("width");
    facts.routing_layers = value("routing_layers");
    facts.layers = value("layers");
    facts.heads = value("heads");
    facts.feedforward = value("feedforward");
  } else {
    // llama.cpp's clef.decision.* keys and its head's tensors: the widths
    // from the first evidence block's feed-forward (ffn_up [width, ff]).
    const auto* up = head.FindTensor("dec.blk.0.ffn_up.weight");
    if (up == nullptr || up->format.shape.rank != 2)
      return Bad("the Clef GGUF has no decision blocks");
    facts.naming = spec::mappings::ClefHeadFacts::Naming::kGguf;
    facts.hidden = value("clef.embedding_length");
    facts.width = up->format.shape.ne[0];
    facts.feedforward = up->format.shape.ne[1];
    facts.routing_layers = value("clef.decision.routing_block_count");
    facts.layers = value("clef.decision.block_count");
    facts.heads = value("clef.decision.head_count");
    const auto* eps = head.FindValue("clef.attention.layer_norm_epsilon");
    if (eps == nullptr || !std::holds_alternative<double>(*eps))
      return Bad("the Clef GGUF states no decision LayerNorm epsilon");
    facts.eps = std::get<double>(*eps);
  }
  auto composition = spec::mappings::ClefDecisionSpec(stored->stages[0], facts);
  if (!composition) return Bad("the decision head and backbone make no decision spec");
  // The head artifact's own spec: its stage alone, as a typed stage runs.
  spec::ModelSpec alone{.pipeline = spec::PipelineKind::kImage, .stages = {}};
  for (const auto& stage : composition->stages)
    if (stage.role != spec::StageRole::kTarget) alone.stages.push_back(stage);
  if (alone.stages.size() != 1) return Bad("the decision spec has no single head stage");
  alone.stages[0].artifact = 0;
  alone.stages[0].reads.clear();
  // Every tensor the head binds, at its source shape (the components'
  // roles check the shapes); none else may be in the file.
  std::vector<model::ImageTensor> tensors;
  for (const auto& layer : alone.stages[0].layers)
    for (const auto& component : layer.components)
      for (const auto& binding : component.weights) {
        if (!binding.stage.empty() ||
            std::ranges::any_of(tensors, [&](const auto& t) { return t.name == binding.tensor; }))
          continue;  // borrowed, or one tensor several roles read (decision.scales)
        const auto* found = head.FindTensor(binding.tensor);
        if (found == nullptr) return Bad("the decision head lacks a tensor its mapping names");
        model::ImageTensor tensor{.name = binding.tensor, .dtype = {}, .shape = {}};
        for (std::size_t d = found->format.shape.rank; d > 0; --d)
          tensor.shape.push_back(found->format.shape.ne[d - 1]);
        tensors.push_back(std::move(tensor));
      }
  const std::array lent{components::SpatialBuildOptions::Borrowed{
      .stage = facts.backbone_stage, .index = 0, .tensors = lender->tensors}};
  // A Clef GGUF also holds the backbone (its own import's): left out here.
  static constexpr std::array<std::string_view, 4> kBackbone{"blk.", "output.", "output_norm.",
                                                             "token_embd."};
  auto plan = image_pipeline_detail::PlanComponent(
      head, tensors, {}, alone, {},
      gguf ? std::span<const std::string_view>(kBackbone) : std::span<const std::string_view>{}, {},
      lent);
  if (!plan) return std::unexpected(plan.error());
  // Its stored spec: the decision spec, the head its second stage (as a
  // drafter's artifact stores its target beside it).
  plan->spec = *composition;
  plan->mapping_architecture = std::string(omni ? spec::mappings::kClefOmniDecisionArchitecture
                                                : spec::mappings::kClefDecisionArchitecture);
  plan->mapping_version = 1;
  return DecisionPlan{.head = std::move(*plan), .composition = std::move(*composition)};
}

}  // namespace llmp::import
