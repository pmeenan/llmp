// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The clip mapping (spec/mappings/vision_siglip.cc, slice P3a) on the
// archived Gemma 3 mmproj (ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d0
// mmproj-model-f16-4B.gguf): its recipe preflights and expands over the
// real header, and the planned component is one encoder stage whose every
// tensor the recipe binds, in its source encoding, its input contract
// image.input's and its output Gemma 3's 16 x 16 rows of 2,560. A
// projector type it does not map is refused.

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <string>

#include "components/spatial.h"
#include "import/image_pipeline.h"
#include "import/reader.h"
#include "import/source_mapping.h"
#include "import/stage_recipe.h"
#include "spec/mapping.h"

namespace {
namespace im = llmp::import;
namespace sp = llmp::spec;

const std::filesystem::path kMmproj =
    "/mnt/llm/checkpoints/hf/ggml-org/gemma-3-4b-it-qat-GGUF@"
    "bbcac0d065076c47042838c0675c602411b0dd4c/mmproj-model-f16-4B.gguf";

TEST(VisionMapping, Gemma3MmprojPlansOneEncoderStage) {
  auto source = im::ReadCheckpoint(kMmproj);
  ASSERT_TRUE(source) << source.error().reason;
  EXPECT_EQ(source->container, "gguf");
  EXPECT_EQ(source->architecture, "clip");
  const sp::Mapping* mapping = im::FindImportMapping(source->container, source->architecture);
  ASSERT_NE(mapping, nullptr);
  ASSERT_NE(mapping->stage_recipe, nullptr);
  auto preflight = im::PreflightStageRecipe(*mapping->stage_recipe, {}, UINT64_MAX,
                                            source->metadata, source->tensors, source->container);
  ASSERT_TRUE(preflight) << preflight.error();
  auto expanded = im::ExpandStageRecipe(*mapping->stage_recipe, {}, 512ULL << 20U, source->metadata,
                                        source->tensors, source->container);
  ASSERT_TRUE(expanded) << expanded.error();
  // Every source tensor is bound (the 27 blocks' 16 and 7 others).
  EXPECT_EQ(expanded->tensors.size(), source->tensors.size());
  EXPECT_EQ(source->tensors.size(), 439U);
  auto plan = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_TRUE(plan) << plan.error().reason;
  ASSERT_EQ(plan->spec.stages.size(), 1U);
  const auto& stage = plan->spec.stages.front();
  EXPECT_EQ(stage.role, sp::StageRole::kEncoder);
  EXPECT_EQ(stage.name, "vision");
  ASSERT_FALSE(stage.layers.empty());
  EXPECT_EQ(stage.layers.front().components.front().kind, "image.input");
  // The stored stage compiles over one image (the runner's geometry), its
  // output Gemma 3's 16 x 16 rows of 2,560.
  std::uint64_t paid = 0;
  const llmp::components::SpatialPayment payment{[&](std::uint64_t n) {
                                                   paid += n;
                                                   return true;
                                                 },
                                                 [&](std::uint64_t n) { paid -= n; }};
  const std::array<std::span<const llmp::components::BoundTensor>, 1> tables{
      plan->canonical.tensors};
  const std::array owners{llmp::components::SpatialOwner{0, {1, 896ULL * 896ULL, 3, 1}}};
  auto graph = llmp::components::BuildSpatialStep(
      plan->spec, tables, owners, payment,
      {.links = stage.links, .reference_buffers = false, .exports = stage.exports});
  if (!graph) {
    // Which component refuses: the longest prefix that compiles.
    std::size_t total = 0;
    for (const auto& layer : stage.layers) total += layer.components.size();
    for (std::size_t n = 1; n <= total; ++n) {
      auto prefix = plan->spec;
      std::size_t kept = 0;
      for (auto& layer : prefix.stages.front().layers) {
        const std::size_t take = std::min(layer.components.size(), n - std::min(n, kept));
        kept += layer.components.size();
        layer.components.resize(take);
      }
      std::erase_if(prefix.stages.front().layers,
                    [](const auto& layer) { return layer.components.empty(); });
      if (!prefix.stages.front().links.empty()) prefix.stages.front().links.resize(n);
      prefix.stages.front().exports.clear();
      auto partial = llmp::components::BuildSpatialStep(
          prefix, tables, owners, payment,
          {.links = prefix.stages.front().links, .reference_buffers = false});
      if (!partial) {
        std::size_t at = n - 1, seen = 0;
        std::string kind;
        for (const auto& layer : stage.layers)
          for (const auto& c : layer.components)
            if (seen++ == at) kind = c.kind;
        ADD_FAILURE() << "component " << at << " (" << kind << "): " << partial.error();
        break;
      }
    }
  }
  ASSERT_TRUE(graph) << graph.error();
  ASSERT_EQ(graph->outputs().size(), 1U);
  EXPECT_EQ(graph->outputs()[0].shape, (llmp::components::SpatialShape{16, 16, 2560, 1}));
}

TEST(VisionMapping, AnUnmappedProjectorIsRefused) {
  auto source = im::ReadCheckpoint(kMmproj);
  ASSERT_TRUE(source) << source.error().reason;
  for (auto& entry : source->metadata)
    if (entry.key == "clip.projector_type") entry.value = std::string("qwen3vl_merger");
  const sp::Mapping* mapping = im::FindImportMapping(source->container, source->architecture);
  ASSERT_NE(mapping, nullptr);
  EXPECT_FALSE(im::ExpandStageRecipe(*mapping->stage_recipe, {}, 512ULL << 20U, source->metadata,
                                     source->tensors, source->container));
}

}  // namespace
