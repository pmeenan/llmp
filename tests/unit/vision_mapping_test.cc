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
#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <variant>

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

// Slice P3a-3: Gemma 4 26B-A4B's gemma4v tower (unsloth/gemma-4-26B-A4B-it-
// GGUF@c099eb48 mmproj-BF16.gguf): every tensor bound in its source
// encoding (27 blocks' 13 and 5 others), image.input's dynamic geometry
// and spans on the sliding layers, and the stored stage compiling over two
// images of their own geometries, each with its own rows (mtmd's grids:
// 480 x 384 is 10 x 8 cells, 768 x 768 is 16 x 16).
TEST(VisionMapping, Gemma4MmprojPlansADynamicEncoderStage) {
  const std::filesystem::path mmproj =
      "/mnt/llm/checkpoints/hf/unsloth/gemma-4-26B-A4B-it-GGUF@"
      "c099eb48e663fd284577b04978a94ffccb261841/mmproj-BF16.gguf";
  auto source = im::ReadCheckpoint(mmproj);
  ASSERT_TRUE(source) << source.error().reason;
  EXPECT_EQ(source->architecture, "clip");
  const sp::Mapping* mapping = im::FindImportMapping(source->container, source->architecture);
  ASSERT_NE(mapping, nullptr);
  auto expanded = im::ExpandStageRecipe(*mapping->stage_recipe, {}, 512ULL << 20U, source->metadata,
                                        source->tensors, source->container);
  ASSERT_TRUE(expanded) << expanded.error();
  EXPECT_EQ(source->tensors.size(), 27U * 13U + 5U);
  EXPECT_EQ(expanded->tensors.size(), source->tensors.size());
  auto plan = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_TRUE(plan) << plan.error().reason;
  ASSERT_EQ(plan->spec.stages.size(), 1U);
  const auto& stage = plan->spec.stages.front();
  const auto& input = stage.layers.front().components.front();
  ASSERT_EQ(input.kind, "image.input");
  const auto param = [&](std::string_view name) { return input.Find(name); };
  ASSERT_NE(param("align"), nullptr);
  EXPECT_EQ(std::get<std::int64_t>(param("align")->value), 48);
  EXPECT_EQ(std::get<std::int64_t>(param("min_pixels")->value), 70 * 48 * 48);
  EXPECT_EQ(std::get<std::int64_t>(param("max_pixels")->value), 1120 * 48 * 48);
  EXPECT_EQ(std::get<std::string>(param("filter")->value), "bicubic");
  EXPECT_EQ(std::get<std::string>(param("span_layers")->value), "windowed");
  std::uint64_t paid = 0;
  const llmp::components::SpatialPayment payment{[&](std::uint64_t n) {
                                                   paid += n;
                                                   return true;
                                                 },
                                                 [&](std::uint64_t n) { paid -= n; }};
  const std::array<std::span<const llmp::components::BoundTensor>, 1> tables{
      plan->canonical.tensors};
  const std::array owners{llmp::components::SpatialOwner{0, {480, 384, 3, 1}},
                          llmp::components::SpatialOwner{1, {768, 768, 3, 1}}};
  auto graph = llmp::components::BuildSpatialStep(
      plan->spec, tables, owners, payment,
      {.links = stage.links, .reference_buffers = false, .exports = stage.exports});
  ASSERT_TRUE(graph) << graph.error();
  ASSERT_EQ(graph->outputs().size(), 2U);
  EXPECT_EQ(graph->outputs()[0].shape, (llmp::components::SpatialShape{10, 8, 2816, 1}));
  EXPECT_EQ(graph->outputs()[1].shape, (llmp::components::SpatialShape{16, 16, 2816, 1}));
  auto inferred = llmp::components::InferSpatialStage(plan->spec, {480, 384, 3, 1});
  ASSERT_TRUE(inferred) << inferred.error();
  EXPECT_EQ(*inferred, (llmp::components::SpatialShape{10, 8, 2816, 1}));
  // Not a multiple of the 48-pixel cell: refused.
  EXPECT_FALSE(llmp::components::InferSpatialStage(plan->spec, {500, 384, 3, 1}));
}

// Slice AUDIO-3: Gemma 4 E2B's and E4B's gemma4v towers (unsloth/gemma-4-
// E2B-it-GGUF@0314792d, unsloth/gemma-4-E4B-it-GGUF@bfc15c38 mmproj-
// BF16.gguf) carry Gemma4ClippableLinear's clamp scalars (v.blk.*.
// {input,output}_{min,max}) and no std_bias/std_scale (vision_config
// standardize false), beside an audio tower: each of the seven linears of
// every block reads its four clamps as parameters (consumed, not stored),
// no standardize.channel is planned, the audio tower's tensors are left
// out, and their rows are causal in the LLM (mtmd's rule for an LLM 1536
// or 2560 wide; the releases' use_bidirectional_attention null).
TEST(VisionMapping, AGemma4TowerWithClampScalarsPlansItsClampsAndNoStandardization) {
  for (const std::string_view mmproj :
       {"/mnt/llm/checkpoints/hf/unsloth/gemma-4-E2B-it-GGUF@"
        "0314792d7f1f7e229411f620751375812bb9faf2/mmproj-BF16.gguf",
        "/mnt/llm/checkpoints/hf/unsloth/gemma-4-E4B-it-GGUF@"
        "bfc15c382204943c3a8fff0c750b94ae2364d7a3/mmproj-BF16.gguf"}) {
    SCOPED_TRACE(mmproj);
    auto source = im::ReadCheckpoint(std::filesystem::path(mmproj));
    ASSERT_TRUE(source) << source.error().reason;
    const auto clamps = std::ranges::count_if(source->tensors, [](const auto& tensor) {
      return tensor.name.starts_with("v.") && tensor.name.ends_with(".input_min");
    });
    EXPECT_GT(clamps, 0);
    const sp::Mapping* mapping = im::FindImportMapping(source->container, source->architecture);
    ASSERT_NE(mapping, nullptr);
    auto plan = im::PlanSpatialComponent(*source, *mapping);
    ASSERT_TRUE(plan) << plan.error().reason;
    const auto& stage = plan->spec.stages.front();
    std::size_t clipped = 0, projections = 0, standardized = 0;
    for (const auto& layer : stage.layers)
      for (const auto& c : layer.components) {
        if (c.kind == "standardize.channel") ++standardized;
        if (c.kind != "projection.spatial") continue;
        ++projections;
        if (c.Find("input_min") != nullptr && c.Find("input_max") != nullptr &&
            c.Find("output_min") != nullptr && c.Find("output_max") != nullptr)
          ++clipped;
      }
    EXPECT_EQ(clipped, static_cast<std::size_t>(clamps));
    EXPECT_EQ(projections, clipped + 1);  // the projection into the LLM is not clipped
    EXPECT_EQ(standardized, 0U);
    const auto& input = stage.layers.front().components.front();
    ASSERT_EQ(input.kind, "image.input");
    EXPECT_EQ(std::get<std::string>(input.Find("span_layers")->value), "none");
    for (const auto& tensor : plan->canonical.tensors) {
      EXPECT_FALSE(tensor.name.starts_with("a.") || tensor.name.starts_with("mm.a."))
          << tensor.name;
      EXPECT_FALSE(tensor.name.ends_with("_min") || tensor.name.ends_with("_max")) << tensor.name;
    }
  }
}

// Slice P3b-1b: Qwen3.8-27B's qwen3vl_merger tower (ggml-org/Qwen3.8-27B-
// GGUF@71bc7b62 mmproj-Qwen3.8-27B-BF16.gguf): every tensor bound in its
// source encoding (27 blocks' 12 and 10 others: both patch kernels, the
// 48 x 48 position table, the merger's two products), image.input on the
// 32-pixel cell (16-pixel patches merged 2 x 2; at most 2,304 cells, the
// GB10's measured fit) with causal rows (mtmd's
// qwen3vl decodes them causally), and the stored stage compiling over two
// images of their own geometries, each with its merged grid (mtmd's: 448 x
// 352 is 14 x 11, 640 x 480 is 20 x 15) of 5,120.
TEST(VisionMapping, Qwen3vlMmprojPlansADynamicEncoderStage) {
  const std::filesystem::path mmproj =
      "/mnt/llm/checkpoints/hf/ggml-org/Qwen3.8-27B-GGUF@"
      "71bc7b627595dc8a91039addd9c791ae548d6747/mmproj-Qwen3.8-27B-BF16.gguf";
  auto source = im::ReadCheckpoint(mmproj);
  ASSERT_TRUE(source) << source.error().reason;
  EXPECT_EQ(source->architecture, "clip");
  const sp::Mapping* mapping = im::FindImportMapping(source->container, source->architecture);
  ASSERT_NE(mapping, nullptr);
  auto expanded = im::ExpandStageRecipe(*mapping->stage_recipe, {}, 512ULL << 20U, source->metadata,
                                        source->tensors, source->container);
  ASSERT_TRUE(expanded) << expanded.error();
  EXPECT_EQ(source->tensors.size(), 27U * 12U + 10U);
  EXPECT_EQ(expanded->tensors.size(), source->tensors.size());
  auto plan = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_TRUE(plan) << plan.error().reason;
  ASSERT_EQ(plan->spec.stages.size(), 1U);
  const auto& stage = plan->spec.stages.front();
  const auto& input = stage.layers.front().components.front();
  ASSERT_EQ(input.kind, "image.input");
  const auto param = [&](std::string_view name) { return input.Find(name); };
  ASSERT_NE(param("align"), nullptr);
  EXPECT_EQ(std::get<std::int64_t>(param("align")->value), 32);
  EXPECT_EQ(std::get<std::int64_t>(param("min_pixels")->value), 8 * 32 * 32);
  EXPECT_EQ(std::get<std::int64_t>(param("max_pixels")->value), 2304 * 32 * 32);
  EXPECT_EQ(std::get<std::string>(param("filter")->value), "bicubic");
  EXPECT_EQ(std::get<std::string>(param("span_layers")->value), "none");
  std::uint64_t paid = 0;
  const llmp::components::SpatialPayment payment{[&](std::uint64_t n) {
                                                   paid += n;
                                                   return true;
                                                 },
                                                 [&](std::uint64_t n) { paid -= n; }};
  const std::array<std::span<const llmp::components::BoundTensor>, 1> tables{
      plan->canonical.tensors};
  const std::array owners{llmp::components::SpatialOwner{0, {448, 352, 3, 1}},
                          llmp::components::SpatialOwner{1, {640, 480, 3, 1}}};
  auto graph = llmp::components::BuildSpatialStep(
      plan->spec, tables, owners, payment,
      {.links = stage.links, .reference_buffers = false, .exports = stage.exports});
  ASSERT_TRUE(graph) << graph.error();
  ASSERT_EQ(graph->outputs().size(), 2U);
  EXPECT_EQ(graph->outputs()[0].shape, (llmp::components::SpatialShape{14, 11, 5120, 1}));
  EXPECT_EQ(graph->outputs()[1].shape, (llmp::components::SpatialShape{20, 15, 5120, 1}));
  auto inferred = llmp::components::InferSpatialStage(plan->spec, {448, 352, 3, 1});
  ASSERT_TRUE(inferred) << inferred.error();
  EXPECT_EQ(*inferred, (llmp::components::SpatialShape{14, 11, 5120, 1}));
  // Not a multiple of the 32-pixel cell: refused.
  EXPECT_FALSE(llmp::components::InferSpatialStage(plan->spec, {448, 340, 3, 1}));
}

// A qwen3vl_merger tower with a DeepStack layer (v.deepstack.*, which the
// topology does not map) is refused rather than run without it.
TEST(VisionMapping, AQwen3vlTowerWithDeepStackIsRefused) {
  auto source = im::ReadCheckpoint(
      "/mnt/llm/checkpoints/hf/ggml-org/Qwen3.8-27B-GGUF@"
      "71bc7b627595dc8a91039addd9c791ae548d6747/mmproj-Qwen3.8-27B-BF16.gguf");
  ASSERT_TRUE(source) << source.error().reason;
  const sp::Mapping* mapping = im::FindImportMapping(source->container, source->architecture);
  ASSERT_NE(mapping, nullptr);
  ASSERT_TRUE(im::PlanSpatialComponent(*source, *mapping));
  // A small DeepStack tensor (eight values of a vector's encoding) over
  // the GGUF's header bytes, which no tensor holds: only its name differs
  // from an admissible tensor's.
  auto layer = *std::ranges::find_if(
      source->tensors, [](const auto& tensor) { return tensor.name == "v.post_ln.bias"; });
  ASSERT_EQ(layer.format.shape.rank, 1U);
  const std::uint64_t each = layer.extent.bytes / layer.format.shape.ne[0];
  layer.name = "v.deepstack.8.norm.bias";
  layer.format.shape.ne[0] = 8;
  layer.dims = {8};
  layer.extent.offset = 0;
  layer.extent.bytes = 8 * each;
  source->tensors.push_back(layer);
  auto plan = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_FALSE(plan) << "a tower with a DeepStack layer was planned";
  std::printf("refused: %.*s\n", static_cast<int>(plan.error().reason.size()),
              plan.error().reason.data());
}

TEST(VisionMapping, PixtralMmprojPlansADynamicEncoderStage) {
  const std::filesystem::path mmproj =
      "/mnt/llm/checkpoints/hf/unsloth/Mistral-Small-4-119B-2603-GGUF@"
      "bd93c721735aa32c035c0f19e738cb3371fd56ff/mmproj-BF16.gguf";
  auto source = im::ReadCheckpoint(mmproj);
  ASSERT_TRUE(source) << source.error().reason;
  EXPECT_EQ(source->architecture, "clip");
  const sp::Mapping* mapping = im::FindImportMapping(source->container, source->architecture);
  ASSERT_NE(mapping, nullptr);
  auto expanded = im::ExpandStageRecipe(*mapping->stage_recipe, {}, 512ULL << 20U, source->metadata,
                                        source->tensors, source->container);
  ASSERT_TRUE(expanded) << expanded.error();
  EXPECT_EQ(source->tensors.size(), 223U);
  EXPECT_EQ(expanded->tensors.size(), source->tensors.size());
  auto plan = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_TRUE(plan) << plan.error().reason;
  ASSERT_EQ(plan->spec.stages.size(), 1U);
  const auto& stage = plan->spec.stages.front();
  const auto& input = stage.layers.front().components.front();
  ASSERT_EQ(input.kind, "image.input");
  EXPECT_EQ(std::get<std::int64_t>(input.Find("align")->value), 28);
  EXPECT_EQ(std::get<std::int64_t>(input.Find("min_pixels")->value), 8 * 28 * 28);
  EXPECT_EQ(std::get<std::int64_t>(input.Find("max_pixels")->value), 1024 * 28 * 28);
  EXPECT_EQ(std::get<std::string>(input.Find("filter")->value), "bicubic");
  EXPECT_EQ(std::get<std::string>(input.Find("span_layers")->value), "none");
  EXPECT_EQ(input.Find("media_begin"), nullptr);
  ASSERT_NE(input.Find("media_end"), nullptr);
  std::uint64_t paid = 0;
  const llmp::components::SpatialPayment payment{[&](std::uint64_t n) {
                                                   paid += n;
                                                   return true;
                                                 },
                                                 [&](std::uint64_t n) { paid -= n; }};
  const std::array<std::span<const llmp::components::BoundTensor>, 1> tables{
      plan->canonical.tensors};
  const std::array owners{llmp::components::SpatialOwner{0, {448, 336, 3, 1}},
                          llmp::components::SpatialOwner{1, {280, 560, 3, 1}}};
  auto graph = llmp::components::BuildSpatialStep(
      plan->spec, tables, owners, payment,
      {.links = stage.links, .reference_buffers = false, .exports = stage.exports});
  ASSERT_TRUE(graph) << graph.error();
  ASSERT_EQ(graph->outputs().size(), 2U);
  // 448x336 -> 16x12 cells + 11 IMG_BREAK = 203 rows; 280x560 -> 10x20 + 19 = 219 rows.
  EXPECT_EQ(graph->outputs()[0].shape, (llmp::components::SpatialShape{1, 203, 4096, 1}));
  EXPECT_EQ(graph->outputs()[1].shape, (llmp::components::SpatialShape{1, 219, 4096, 1}));
  EXPECT_FALSE(llmp::components::InferSpatialStage(plan->spec, {440, 336, 3, 1}));
}

TEST(VisionMapping, Llama4MmprojPlansAFixedTiledEncoderStage) {
  const std::filesystem::path mmproj =
      "/mnt/llm/checkpoints/hf/unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF@"
      "72a6853f56a66dc13a3a4b6bdc9cf7ee4c364b47/mmproj-BF16.gguf";
  auto source = im::ReadCheckpoint(mmproj);
  ASSERT_TRUE(source) << source.error().reason;
  EXPECT_EQ(source->architecture, "clip");
  const sp::Mapping* mapping = im::FindImportMapping(source->container, source->architecture);
  ASSERT_NE(mapping, nullptr);
  auto expanded = im::ExpandStageRecipe(*mapping->stage_recipe, {}, 512ULL << 20U, source->metadata,
                                        source->tensors, source->container);
  ASSERT_TRUE(expanded) << expanded.error();
  EXPECT_EQ(source->tensors.size(), 554U);
  EXPECT_EQ(expanded->tensors.size(), source->tensors.size());
  auto plan = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_TRUE(plan) << plan.error().reason;
  ASSERT_EQ(plan->spec.stages.size(), 1U);
  const auto& stage = plan->spec.stages.front();
  const auto& input = stage.layers.front().components.front();
  ASSERT_EQ(input.kind, "image.input");
  EXPECT_EQ(std::get<std::int64_t>(input.Find("width")->value), 336);
  EXPECT_EQ(std::get<std::int64_t>(input.Find("height")->value), 336);
  EXPECT_EQ(std::get<std::int64_t>(input.Find("max_tiles_per_side")->value), 3);
  EXPECT_EQ(std::get<std::string>(input.Find("filter")->value), "bicubic");
  EXPECT_EQ(std::get<std::string>(input.Find("span_layers")->value), "none");
  std::uint64_t paid = 0;
  const llmp::components::SpatialPayment payment{[&](std::uint64_t n) {
                                                   paid += n;
                                                   return true;
                                                 },
                                                 [&](std::uint64_t n) { paid -= n; }};
  const std::array<std::span<const llmp::components::BoundTensor>, 1> tables{
      plan->canonical.tensors};
  const std::array owners{llmp::components::SpatialOwner{0, {1, 336ULL * 336ULL, 3, 1}}};
  auto graph = llmp::components::BuildSpatialStep(
      plan->spec, tables, owners, payment,
      {.links = stage.links, .reference_buffers = false, .exports = stage.exports});
  ASSERT_TRUE(graph) << graph.error();
  ASSERT_EQ(graph->outputs().size(), 1U);
  EXPECT_EQ(graph->outputs()[0].shape, (llmp::components::SpatialShape{12, 12, 5120, 1}));
}

TEST(VisionMapping, AnUnmappedProjectorIsRefused) {
  auto source = im::ReadCheckpoint(kMmproj);
  ASSERT_TRUE(source) << source.error().reason;
  for (auto& entry : source->metadata)
    if (entry.key == "clip.projector_type") entry.value = std::string("unknown_projector");
  const sp::Mapping* mapping = im::FindImportMapping(source->container, source->architecture);
  ASSERT_NE(mapping, nullptr);
  EXPECT_FALSE(im::ExpandStageRecipe(*mapping->stage_recipe, {}, 512ULL << 20U, source->metadata,
                                     source->tensors, source->container));
}

TEST(VisionMapping, NemotronSuperVlPlansRadioVisionEncoderStage) {
  const std::filesystem::path dir =
      "/mnt/llm/checkpoints/hf/nvidia/"
      "NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4@da5b2650a835292c678994a1fa3fb653250fb508";
  if (!std::filesystem::exists(dir / "config.json")) {
    GTEST_SKIP() << "Nemotron 3.5 Super VL checkpoint not present";
  }
  auto source = im::ReadCheckpoint(dir);
  ASSERT_TRUE(source) << source.error().reason;
  EXPECT_EQ(source->container, "safetensors");
  EXPECT_EQ(source->architecture, "nemotron_h_omni");
  const sp::Mapping* mapping =
      im::FindImportMapping(source->container, source->architecture, "vision");
  ASSERT_NE(mapping, nullptr);
  EXPECT_EQ(mapping->architecture, "radio_vision");
  auto plan = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_TRUE(plan) << plan.error().reason;
  ASSERT_EQ(plan->spec.stages.size(), 1U);
  EXPECT_EQ(plan->canonical.tensors.size(), 392U);
  const auto& stage = plan->spec.stages.front();
  const auto& input = stage.layers.front().components.front();
  ASSERT_EQ(input.kind, "image.input");
  EXPECT_EQ(std::get<std::int64_t>(input.Find("align")->value), 32);
  EXPECT_EQ(std::get<std::int64_t>(input.Find("min_pixels")->value), 1024 * 16 * 16);
  EXPECT_EQ(std::get<std::int64_t>(input.Find("max_pixels")->value), 13312 * 16 * 16);
  EXPECT_EQ(std::get<std::string>(input.Find("filter")->value), "bicubic");
  EXPECT_EQ(std::get<std::string>(input.Find("span_layers")->value), "none");
  std::uint64_t paid = 0;
  const llmp::components::SpatialPayment payment{[&](std::uint64_t n) {
                                                   paid += n;
                                                   return true;
                                                 },
                                                 [&](std::uint64_t n) { paid -= n; }};
  const std::array<std::span<const llmp::components::BoundTensor>, 1> tables{
      plan->canonical.tensors};
  const std::array owners{llmp::components::SpatialOwner{0, {512, 512, 3, 1}},
                          llmp::components::SpatialOwner{1, {640, 480, 3, 1}}};
  auto graph = llmp::components::BuildSpatialStep(
      plan->spec, tables, owners, payment,
      {.links = stage.links, .reference_buffers = false, .exports = stage.exports});
  ASSERT_TRUE(graph) << graph.error();
  ASSERT_EQ(graph->outputs().size(), 2U);
  EXPECT_EQ(graph->outputs()[0].shape, (llmp::components::SpatialShape{16, 16, 4096, 1}));
  EXPECT_EQ(graph->outputs()[1].shape, (llmp::components::SpatialShape{20, 15, 4096, 1}));
  EXPECT_FALSE(llmp::components::InferSpatialStage(plan->spec, {500, 512, 3, 1}));
}

TEST(VisionMapping, Inkling2MiniPlansVisionEncoderStage) {
  const std::filesystem::path dir =
      "/mnt/llm/checkpoints/hf/thinkingmachines/"
      "Inkling-2-Mini@ed40e7da625f594fc9c4990f5f66be24873c22d7";
  if (!std::filesystem::exists(dir / "config.json")) {
    GTEST_SKIP() << "Inkling-2-Mini checkpoint not present";
  }
  auto source = im::ReadCheckpoint(dir);
  ASSERT_TRUE(source) << source.error().reason;
  EXPECT_EQ(source->container, "safetensors");
  EXPECT_EQ(source->architecture, "inkling2_loop");
  const sp::Mapping* mapping =
      im::FindImportMapping(source->container, source->architecture, "vision");
  ASSERT_NE(mapping, nullptr);
  EXPECT_EQ(mapping->architecture, "inkling2_vision");
  auto plan = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_TRUE(plan) << plan.error().reason;
  ASSERT_EQ(plan->spec.stages.size(), 1U);
  EXPECT_EQ(plan->canonical.tensors.size(), 422U);
  const auto& stage = plan->spec.stages.front();
  const auto& input = stage.layers.front().components.front();
  ASSERT_EQ(input.kind, "image.input");
  EXPECT_EQ(std::get<std::int64_t>(input.Find("align")->value), 40);
  EXPECT_EQ(std::get<std::int64_t>(input.Find("min_pixels")->value), 40 * 40);
  EXPECT_EQ(std::get<std::string>(input.Find("filter")->value), "bicubic");
  EXPECT_EQ(std::get<std::string>(input.Find("span_layers")->value), "none");
  std::uint64_t paid = 0;
  const llmp::components::SpatialPayment payment{[&](std::uint64_t n) {
                                                   paid += n;
                                                   return true;
                                                 },
                                                 [&](std::uint64_t n) { paid -= n; }};
  const std::array<std::span<const llmp::components::BoundTensor>, 1> tables{
      plan->canonical.tensors};
  const std::array owners{llmp::components::SpatialOwner{0, {480, 480, 3, 1}},
                          llmp::components::SpatialOwner{1, {320, 720, 3, 1}},
                          llmp::components::SpatialOwner{2, {800, 480, 3, 1}}};
  auto graph = llmp::components::BuildSpatialStep(
      plan->spec, tables, owners, payment,
      {.links = stage.links, .reference_buffers = false, .exports = stage.exports});
  ASSERT_TRUE(graph) << graph.error();
  ASSERT_EQ(graph->outputs().size(), 3U);
  EXPECT_EQ(graph->outputs()[0].shape, (llmp::components::SpatialShape{12, 12, 2304, 1}));
  EXPECT_EQ(graph->outputs()[1].shape, (llmp::components::SpatialShape{8, 18, 2304, 1}));
  EXPECT_EQ(graph->outputs()[2].shape, (llmp::components::SpatialShape{20, 12, 2304, 1}));
  EXPECT_FALSE(llmp::components::InferSpatialStage(plan->spec, {500, 480, 3, 1}));
}

}  // namespace
