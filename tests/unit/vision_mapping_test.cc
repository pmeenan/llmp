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
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "components/spatial.h"
#include "components/step.h"
#include "import/image_pipeline.h"
#include "import/normalize.h"
#include "import/reader.h"
#include "import/source_mapping.h"
#include "import/stage_recipe.h"
#include "kernels/reference/exec.h"
#include "spec/mapping.h"

namespace {
namespace im = llmp::import;
namespace sp = llmp::spec;

const std::filesystem::path kMmproj =
    "/mnt/llm/checkpoints/hf/ggml-org/gemma-3-4b-it-qat-GGUF@"
    "bbcac0d065076c47042838c0675c602411b0dd4c/mmproj-model-f16-4B.gguf";

TEST(VisionMapping, Glm5SyntheticImageAndTemporalForward) {
  namespace comp = llmp::components;
  im::Checkpoint c;
  c.container = "safetensors";
  c.architecture = "glm5_next";
  c.files = {{.name = "model.safetensors", .path = "model.safetensors", .bytes = 1ULL << 24U}};
  c.metadata = {{"vision_config.temporal_patch_size", std::int64_t{2}},
                {"vision_config.depth", std::int64_t{1}},
                {"vision_config.hidden_size", std::int64_t{8}},
                {"vision_config.num_heads", std::int64_t{1}},
                {"vision_config.intermediate_size", std::int64_t{16}},
                {"vision_config.patch_size", std::int64_t{14}},
                {"vision_config.spatial_merge_size", std::int64_t{2}},
                {"vision_config.out_hidden_size", std::int64_t{8}},
                {"vision_config.projection_intermediate_size", std::int64_t{16}},
                {"vision_config.rms_norm_eps", 1e-6},
                {"vision_config.swiglu_limit", 10.0},
                {"vision_config.image_size", std::int64_t{112}}};
  std::uint64_t offset = 0;
  auto add = [&](std::string name, std::vector<std::uint64_t> dims) {
    im::Tensor t;
    t.name = std::move(name);
    t.dtype = "F32";
    t.dims = dims;
    t.format.encoding = llmp::format::Encoding::kF32;
    t.format.layout = llmp::format::Layout::kDense;
    const std::size_t rank = dims.size();
    t.format.shape.rank = static_cast<std::uint8_t>(std::min<std::size_t>(rank, 4U));
    t.format.shape.ne = {1, 1, 1, 1};
    std::uint64_t elems = 1;
    for (std::size_t d = 0; d < rank; ++d) {
      const std::uint64_t dim = dims[rank - 1 - d];
      elems *= dim;
      if (d < 4U)
        t.format.shape.ne[d] = dim;
      else
        t.format.shape.ne[3] *= dim;
    }
    t.extent = {.file = 0, .offset = offset, .bytes = elems * 4U};
    offset += t.extent.bytes;
    c.tensors.push_back(std::move(t));
  };

  add("model.visual.patch_embed.proj.weight", {8, 3, 2, 14, 14});
  add("model.visual.patch_embed.proj.bias", {8});
  const std::string block = "model.visual.blocks.0.";
  for (const auto* suffix : {"norm1.weight", "norm2.weight", "attn.q_norm.weight",
                             "attn.k_norm.weight", "attn.proj.bias", "mlp.down_proj.bias"})
    add(block + suffix, {8});
  add(block + "attn.qkv.weight", {24, 8});
  add(block + "attn.qkv.bias", {24});
  add(block + "attn.proj.weight", {8, 8});
  for (const auto* proj : {"gate_proj", "up_proj"}) {
    add(block + "mlp." + proj + ".weight", {16, 8});
    add(block + "mlp." + proj + ".bias", {16});
    add(std::string("model.visual.merger.") + proj + ".weight", {16, 8});
  }
  add(block + "mlp.down_proj.weight", {8, 16});
  add("model.visual.post_layernorm.weight", {8});
  add("model.visual.downsample.weight", {8, 8, 2, 2});
  add("model.visual.downsample.bias", {8});
  add("model.visual.merger.proj.weight", {8, 8});
  add("model.visual.merger.post_projection_norm.weight", {8});
  add("model.visual.merger.post_projection_norm.bias", {8});
  add("model.visual.merger.down_proj.weight", {8, 16});
  const auto* mapping = im::FindImportMapping(c.container, c.architecture, "vision");
  ASSERT_NE(mapping, nullptr);
  auto plan = im::PlanSpatialComponent(c, *mapping);
  ASSERT_TRUE(plan) << plan.error().ToString();
  const auto& stage = plan->spec.stages.front();
  const std::array<std::span<const comp::BoundTensor>, 1> tables{plan->canonical.tensors};
  const comp::SpatialPayment payment{[](std::uint64_t) { return true; }, [](std::uint64_t) {}};
  for (std::uint32_t frames : {1U, 2U}) {
    const std::array owners{comp::SpatialOwner{0, {112, 112, 3, frames}}};
    auto graph = comp::BuildSpatialStep(plan->spec, tables, owners, payment,
                                        {.links = stage.links, .exports = stage.exports});
    ASSERT_TRUE(graph) << graph.error();
    auto exec = llmp::kernels::reference::Executor::Create(graph->graph());
    ASSERT_TRUE(exec) << exec.error().detail;
    for (const auto& w : graph->weights()) {
      const auto* t = c.FindTensor(w.parts[0].first);
      ASSERT_NE(t, nullptr) << w.parts[0].first;
      std::vector<float> values(t->extent.bytes / 4);
      for (std::size_t j = 0; j < values.size(); ++j)
        values[j] = static_cast<float>(static_cast<int>(j % 19) - 8) / 32.0F;
      ASSERT_TRUE(exec->BindValues(w.tensor, values));
    }
    std::vector<float> pixels(112ULL * 112 * 3 * frames, 0.3F);
    if (frames == 2) std::fill(pixels.begin() + (112L * 112 * 3), pixels.end(), 0.7F);
    ASSERT_TRUE(exec->BindValues(graph->graph().inputs()[0], pixels));
    auto ran = exec->Run();
    ASSERT_TRUE(ran) << ran.error().detail;
    auto result = exec->Values(graph->graph().outputs()[0]);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->size(), 16U * 8U);
    EXPECT_TRUE(std::ranges::all_of(*result, [](float x) { return std::isfinite(x); }));
    EXPECT_TRUE(std::ranges::any_of(*result, [](float x) { return x != 0; }));
  }
}

void CheckGlmVision(const std::filesystem::path& path, std::string_view container) {
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "NAS checkpoint not mounted";
  auto source = im::ReadCheckpoint(path);
  ASSERT_TRUE(source) << source.error().ToString();
  ASSERT_EQ(source->container, container);
  const auto* mapping = im::FindImportMapping(source->container, source->architecture, "vision");
  ASSERT_NE(mapping, nullptr);
  auto plan = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_TRUE(plan) << plan.error().ToString();
  auto shape = llmp::components::InferSpatialStage(plan->spec, {448, 448, 3, 1});
  ASSERT_TRUE(shape) << shape.error();
  EXPECT_EQ(shape->channels, 4096U);
  EXPECT_EQ(shape->width * shape->height, 256U);
  auto video = llmp::components::InferSpatialStage(plan->spec, {448, 448, 3, 2});
  ASSERT_TRUE(video) << video.error();
  EXPECT_EQ(video->images, 1U);
  EXPECT_EQ(video->width * video->height, 256U);
}

TEST(VisionMapping, Glm5NextExl3Tower) {
  CheckGlmVision(
      "/mnt/llm/checkpoints/hf/Mia-AiLab/"
      "GLM-5.3-Flash-EXL3-v2-4bpw@d07468e7a82c6e9949cdb6c2a81eae530fa89d74",
      "exl3");
}
TEST(VisionMapping, Glm5NextNvidiaTower) {
  CheckGlmVision(
      "/mnt/llm/checkpoints/hf/nvidia/GLM-5.3-Flash-NVFP4@da920bb0b9f4a06727223a349e55468e38352348",
      "safetensors");
}
TEST(VisionMapping, Glm5NextCsfTower) {
  CheckGlmVision(
      "/mnt/llm/checkpoints/hf/local-inference-lab/"
      "GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD@dec48abd33efa73c3bb7c95b74eee10cad34f9be",
      "safetensors");
}
TEST(VisionMapping, DeepSeek1214Exl3Tower) {
  const std::filesystem::path path =
      "/mnt/llm/checkpoints/hf/Mia-AiLab/"
      "DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw@deadcf390b3057d7d4b359ba26dc42fb9a071635";
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "NAS checkpoint not mounted";
  auto source = im::ReadCheckpoint(path);
  ASSERT_TRUE(source) << source.error().ToString();
  ASSERT_EQ(source->container, "exl3");
  const auto* mapping = im::FindImportMapping(source->container, source->architecture, "vision");
  ASSERT_NE(mapping, nullptr);
  auto plan = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_TRUE(plan) << plan.error().ToString();
  auto shape = llmp::components::InferSpatialStage(plan->spec, {672, 672, 3, 1});
  ASSERT_TRUE(shape) << shape.error();
  EXPECT_EQ(shape->channels, 5120U);
  EXPECT_EQ(shape->width * shape->height, 274U);
  auto partial = llmp::components::InferSpatialStage(plan->spec, {686, 700, 3, 1});
  ASSERT_TRUE(partial) << partial.error();
  EXPECT_EQ(partial->height, (17U * 18U) + 2U);
}

TEST(VisionMapping, DeepSeek1214GgufTower) {
  const std::filesystem::path path =
      "/mnt/llm/checkpoints/hf/unsloth/"
      "DeepSeek-V4.1-Flash-1214-GGUF@d84dcdef7b153330554f89c54070152486b12b8f/mmproj-BF16.gguf";
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "NAS checkpoint not mounted";
  auto source = im::ReadCheckpoint(path);
  ASSERT_TRUE(source) << source.error().ToString();
  ASSERT_EQ(source->container, "gguf");
  const auto* mapping = im::FindImportMapping(source->container, source->architecture, "vision");
  ASSERT_NE(mapping, nullptr);
  auto plan = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_TRUE(plan) << plan.error().ToString();
  auto shape = llmp::components::InferSpatialStage(plan->spec, {672, 672, 3, 1});
  ASSERT_TRUE(shape) << shape.error();
  EXPECT_EQ(shape->channels, 5120U);
  EXPECT_EQ(shape->width * shape->height, 274U);
  auto partial = llmp::components::InferSpatialStage(plan->spec, {686, 700, 3, 1});
  ASSERT_TRUE(partial) << partial.error();
  EXPECT_EQ(partial->height, (17U * 18U) + 2U);
}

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
        std::size_t at = n - 1;
        std::size_t seen = 0;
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
  EXPECT_EQ(source->tensors.size(), (27U * 13U) + 5U);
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
    std::size_t clipped = 0;
    std::size_t projections = 0;
    std::size_t standardized = 0;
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
  EXPECT_EQ(source->tensors.size(), (27U * 12U) + 10U);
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
  EXPECT_FALSE(plan.error().reason.empty());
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

TEST(VisionMapping, Qwen4GgufMmprojPlansAndBounds) {
  for (const std::string_view mmproj :
       {"/mnt/llm/checkpoints/hf/ggml-org/Qwen4-35B-A3B-GGUF@"
        "a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/mmproj-Qwen4-35B-A3B-Q8_0.gguf",
        "/mnt/llm/checkpoints/hf/unsloth/Qwen4-35B-A3B-GGUF@"
        "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/mmproj-BF16.gguf"}) {
    SCOPED_TRACE(mmproj);
    if (!std::filesystem::exists(mmproj)) {
      GTEST_SKIP() << "Qwen4 GGUF mmproj checkpoint not present: " << mmproj;
    }
    auto source = im::ReadCheckpoint(std::filesystem::path(mmproj));
    ASSERT_TRUE(source) << source.error().reason;
    EXPECT_EQ(source->container, "gguf");
    EXPECT_EQ(source->architecture, "clip");
    const sp::Mapping* mapping = im::FindImportMapping(source->container, source->architecture);
    ASSERT_NE(mapping, nullptr);
    auto bound = im::NormalizationBound(*source);
    ASSERT_TRUE(bound) << bound.error().reason;
    auto plan = im::PlanSpatialComponent(*source, *mapping);
    ASSERT_TRUE(plan) << plan.error().reason;
    EXPECT_EQ(plan->canonical.tensors.size(), 334U);
    const auto& stage = plan->spec.stages.front();
    const auto& input = stage.layers.front().components.front();
    ASSERT_EQ(input.kind, "image.input");
    EXPECT_EQ(std::get<std::int64_t>(input.Find("align")->value), 32);
    EXPECT_EQ(std::get<std::string>(input.Find("span_layers")->value), "none");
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
    EXPECT_EQ(graph->outputs()[0].shape, (llmp::components::SpatialShape{14, 11, 2048, 1}));
    EXPECT_EQ(graph->outputs()[1].shape, (llmp::components::SpatialShape{20, 15, 2048, 1}));
  }
}

TEST(VisionMapping, XlmRobertaClassifier) {
  namespace comp = llmp::components;
  const std::filesystem::path dir =
      "/mnt/llm/checkpoints/hf/BAAI/"
      "bge-reranker-v2-m3@953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e";
  if (!std::filesystem::exists(dir / "config.json")) GTEST_SKIP() << "requires archived XLM-R";
  auto source = im::ReadCheckpoint(dir);
  ASSERT_TRUE(source) << source.error().reason;
  const auto* mapping = im::FindImportMapping(source->container, source->architecture, "rerank");
  ASSERT_NE(mapping, nullptr) << source->architecture;
  auto plan = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_TRUE(plan) << plan.error().ToString();
  auto codes = comp::SpatialStageCodesInput(plan->spec);
  if (!codes) FAIL() << "missing row bounds";
  EXPECT_EQ(codes->codebooks, 1U);
  EXPECT_EQ(codes->entries, 250002U);
  const auto& stage = plan->spec.stages.front();
  const std::array<std::span<const comp::BoundTensor>, 1> tables{plan->canonical.tensors};
  const std::array owners{comp::SpatialOwner{0, {1, 18, 1, 1}},
                          comp::SpatialOwner{1, {1, 17, 1, 1}}};
  const comp::SpatialPayment payment{[](std::uint64_t) { return true; }, [](std::uint64_t) {}};
  auto graph = comp::BuildSpatialStep(plan->spec, tables, owners, payment,
                                      {.links = stage.links,
                                       .reference_buffers = false,
                                       .input_encoding = llmp::format::Encoding::kI32,
                                       .exports = stage.exports});
  ASSERT_TRUE(graph) << graph.error();
  ASSERT_EQ(graph->outputs().size(), 2U);
  EXPECT_EQ(graph->outputs()[0].shape, (comp::SpatialShape{1, 1, 1, 1}));
  EXPECT_EQ(graph->outputs()[1].shape, graph->outputs()[0].shape);
}

TEST(VisionMapping, SiglipText) {
  namespace comp = llmp::components;
  const std::filesystem::path dir =
      "/mnt/llm/checkpoints/hf/google/"
      "siglip-base-patch16-224@7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed";
  if (!std::filesystem::exists(dir / "config.json")) GTEST_SKIP() << "requires archived SigLIP";
  auto source = im::ReadCheckpoint(dir);
  ASSERT_TRUE(source) << source.error().reason;
  const auto* paired = im::FindImportMapping(source->container, source->architecture, "");
  ASSERT_NE(paired, nullptr);
  auto combined = im::PlanSpatialComponent(*source, *paired);
  ASSERT_TRUE(combined) << combined.error().ToString();
  ASSERT_EQ(combined->spec.stages.size(), 2U);
  EXPECT_EQ(combined->spec.stages[0].name, "text");
  EXPECT_EQ(combined->spec.stages[1].name, "vision");
  auto text_shape =
      comp::InferSpatialStage(combined->spec, {1, 64, 1, 1}, llmp::format::Encoding::kI32);
  ASSERT_TRUE(text_shape) << text_shape.error();
  auto vision_shape = comp::InferSpatialStage(
      {.pipeline = combined->spec.pipeline, .stages = {combined->spec.stages.back()}},
      {1, 224ULL * 224, 3, 1});
  ASSERT_TRUE(vision_shape) << vision_shape.error();
  EXPECT_EQ(*text_shape, *vision_shape);
  EXPECT_EQ(*text_shape, (comp::SpatialShape{1, 1, 768, 1}));
  EXPECT_EQ(combined->canonical.tensors.size() + 2, source->tensors.size());
  const auto* mapping = im::FindImportMapping(source->container, source->architecture, "text");
  ASSERT_NE(mapping, nullptr) << source->architecture;
  auto plan = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_TRUE(plan) << plan.error().ToString();
  auto codes = comp::SpatialStageCodesInput(plan->spec);
  if (!codes) FAIL() << "missing row bounds";
  EXPECT_EQ(codes->codebooks, 1U);
  EXPECT_EQ(codes->entries, 32000U);
  const auto& stage = plan->spec.stages.front();
  const std::array<std::span<const comp::BoundTensor>, 1> tables{plan->canonical.tensors};
  const std::array owners{comp::SpatialOwner{0, {1, 64, 1, 1}},
                          comp::SpatialOwner{1, {1, 64, 1, 1}}};
  const comp::SpatialPayment payment{[](std::uint64_t) { return true; }, [](std::uint64_t) {}};
  auto graph = comp::BuildSpatialStep(plan->spec, tables, owners, payment,
                                      {.links = stage.links,
                                       .reference_buffers = false,
                                       .input_encoding = llmp::format::Encoding::kI32,
                                       .exports = stage.exports});
  ASSERT_TRUE(graph) << graph.error();
  ASSERT_EQ(graph->outputs().size(), 2U);
  EXPECT_EQ(graph->outputs()[0].shape, (comp::SpatialShape{1, 1, 768, 1}));
  EXPECT_EQ(graph->outputs()[1].shape, graph->outputs()[0].shape);
  // Exercise explicit settings as well as the archived checkpoint's defaults.
  source->metadata.push_back({"text_config.max_position_embeddings", std::int64_t{64}});
  source->metadata.push_back({"text_config.hidden_act", std::string("gelu_pytorch_tanh")});
  source->metadata.push_back({"text_config.layer_norm_eps", 1e-5});
  std::ranges::sort(source->metadata, {}, &im::MetaEntry::key);
  auto configured = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_TRUE(configured) << configured.error().ToString();
  for (const auto* key : {"text_config.max_position_embeddings", "text_config.vocab_size",
                          "text_config.hidden_act"}) {
    SCOPED_TRACE(key);
    auto entry = std::ranges::find(source->metadata, key, &im::MetaEntry::key);
    ASSERT_NE(entry, source->metadata.end());
    const auto saved = entry->value;
    if (entry->key.ends_with("hidden_act"))
      entry->value = std::string("silu");
    else
      entry->value = std::int64_t{123};
    EXPECT_FALSE(im::PlanSpatialComponent(*source, *mapping));
    entry->value = saved;
  }
}

TEST(VisionMapping, SiglipAttentionPooling) {
  namespace comp = llmp::components;
  const std::filesystem::path dir =
      "/mnt/llm/checkpoints/hf/google/"
      "siglip-base-patch16-224@7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed";
  if (!std::filesystem::exists(dir / "config.json")) GTEST_SKIP() << "requires archived SigLIP";
  auto source = im::ReadCheckpoint(dir);
  ASSERT_TRUE(source) << source.error().reason;
  const auto* mapping = im::FindImportMapping(source->container, source->architecture, "vision");
  ASSERT_NE(mapping, nullptr) << source->architecture;
  auto plan = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_TRUE(plan) << plan.error().ToString();
  const auto& stage = plan->spec.stages.front();
  const std::array<std::span<const comp::BoundTensor>, 1> tables{plan->canonical.tensors};
  const std::array owners{comp::SpatialOwner{0, {1, 224ULL * 224, 3, 1}},
                          comp::SpatialOwner{1, {1, 224ULL * 224, 3, 1}}};
  const comp::SpatialPayment payment{[](std::uint64_t) { return true; }, [](std::uint64_t) {}};
  auto graph = comp::BuildSpatialStep(
      plan->spec, tables, owners, payment,
      {.links = stage.links, .reference_buffers = false, .exports = stage.exports});
  ASSERT_TRUE(graph) << graph.error();
  ASSERT_EQ(graph->outputs().size(), 2U);
  EXPECT_EQ(graph->outputs()[0].shape, (comp::SpatialShape{1, 1, 768, 1}));
  EXPECT_EQ(graph->outputs()[1].shape, graph->outputs()[0].shape);
  // Exercise explicit settings as well as the archived checkpoint's defaults.
  // A partial final patch is discarded, leaving the same 14 by 14 table.
  for (auto& entry : source->metadata)
    if (entry.key == "preprocessor_config.size.width" ||
        entry.key == "preprocessor_config.size.height")
      entry.value = std::int64_t{225};
  source->metadata.push_back({"vision_config.hidden_size", std::int64_t{768}});
  source->metadata.push_back({"vision_config.intermediate_size", std::int64_t{3072}});
  source->metadata.push_back({"vision_config.image_size", std::int64_t{225}});
  source->metadata.push_back({"vision_config.hidden_act", std::string("gelu_pytorch_tanh")});
  source->metadata.push_back({"vision_config.layer_norm_eps", 1e-5});
  std::ranges::sort(source->metadata, {}, &im::MetaEntry::key);
  auto configured = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_TRUE(configured) << configured.error().ToString();
  for (const auto* key : {"vision_config.hidden_size", "vision_config.intermediate_size",
                          "vision_config.image_size", "vision_config.hidden_act"}) {
    SCOPED_TRACE(key);
    auto entry = std::ranges::find(source->metadata, key, &im::MetaEntry::key);
    ASSERT_NE(entry, source->metadata.end());
    const auto saved = entry->value;
    if (entry->key.ends_with("hidden_act"))
      entry->value = std::string("silu");
    else
      entry->value = std::int64_t{123};
    EXPECT_FALSE(im::PlanSpatialComponent(*source, *mapping));
    entry->value = saved;
  }
}

TEST(VisionMapping, ColQwenVisionRequiresExplicitComponent) {
  const auto* vision = im::FindImportMapping("safetensors", "qwen2_5_vl", "vision");
  ASSERT_NE(vision, nullptr);
  EXPECT_EQ(vision->architecture, "qwen2_5_vl_vision");
  EXPECT_NE(im::FindImportMapping("safetensors", "qwen2_5_vl"), vision);
}

TEST(VisionMapping, ColQwenWindowedVision) {
  namespace comp = llmp::components;
  const std::filesystem::path dir =
      "/mnt/llm/checkpoints/hf/vidore/colqwen2.5-base@92908120384b7a2110c5beda3ab29cbdb2c08e49";
  if (!std::filesystem::exists(dir / "config.json"))
    GTEST_SKIP() << "requires archived ColQwen base";
  auto source = im::ReadCheckpoint(dir);
  ASSERT_TRUE(source) << source.error().reason;
  const auto* mapping = im::FindImportMapping(source->container, source->architecture, "vision");
  ASSERT_NE(mapping, nullptr) << source->architecture;
  auto plan = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_TRUE(plan) << plan.error().ToString();
  const auto& stage = plan->spec.stages.front();
  unsigned blocks = 0;
  for (const auto& layer : stage.layers)
    for (const auto& node : layer.components) {
      if (node.kind == "window.spatial" || node.kind == "attention.spatial") {
        ++blocks;
        EXPECT_EQ(node.kind, blocks % 8 == 0 ? "attention.spatial" : "window.spatial");
      }
    }
  EXPECT_EQ(blocks, 32U);
  const std::array<std::span<const comp::BoundTensor>, 1> tables{plan->canonical.tensors};
  const std::array owners{comp::SpatialOwner{0, {224, 224, 3, 1}},
                          comp::SpatialOwner{1, {252, 196, 3, 1}}};
  const comp::SpatialPayment payment{[](std::uint64_t) { return true; }, [](std::uint64_t) {}};
  auto graph = comp::BuildSpatialStep(
      plan->spec, tables, owners, payment,
      {.links = stage.links, .reference_buffers = false, .exports = stage.exports});
  ASSERT_TRUE(graph) << graph.error();
  ASSERT_EQ(graph->outputs().size(), 2U);
  EXPECT_EQ(graph->outputs()[0].shape, (comp::SpatialShape{8, 8, 2048, 1}));
  EXPECT_EQ(graph->outputs()[1].shape, (comp::SpatialShape{9, 7, 2048, 1}));
}

TEST(VisionMapping, Qwen4SafetensorsMlxAndExl3PlanQwen3VlMergerStage) {
  struct Case {
    std::string_view label;
    std::string_view dir;
    std::string_view expected_container;
    std::size_t expected_canonical_tensors;
  };
  const std::array cases{
      Case{"BF16",
           "/mnt/llm/checkpoints/hf/Qwen/Qwen4-35B-A3B@"
           "e45bb9529f2e6c3f4c2c91984926a3e1619f296d",
           "safetensors", 333U},
      Case{"FP8",
           "/mnt/llm/checkpoints/hf/Qwen/Qwen4-35B-A3B-FP8@"
           "aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c",
           "safetensors", 333U},
      Case{"MLX",
           "/mnt/llm/checkpoints/hf/unsloth/Qwen4-35B-A3B-MLX-4bit@"
           "ee9d210744422f9c29214c69ad16ac2f13e0b115",
           "mlx", 333U},
  };
  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.label);
    const std::filesystem::path dir(tc.dir);
    if (!std::filesystem::exists(dir / "config.json")) {
      GTEST_SKIP() << "Qwen4 checkpoint not present: " << tc.dir;
    }
    auto source = im::ReadCheckpoint(dir);
    ASSERT_TRUE(source) << source.error().reason;
    EXPECT_EQ(source->container, tc.expected_container);
    EXPECT_EQ(source->architecture, "qwen4_moe");
    const sp::Mapping* mapping =
        im::FindImportMapping(source->container, source->architecture, "vision");
    ASSERT_NE(mapping, nullptr);
    EXPECT_EQ(mapping->architecture, "qwen3vl_merger");
    auto bound = im::NormalizationBound(*source, {.component = "vision"});
    ASSERT_TRUE(bound) << bound.error().reason;
    auto plan = im::PlanSpatialComponent(*source, *mapping);
    ASSERT_TRUE(plan) << plan.error().reason;
    ASSERT_EQ(plan->spec.stages.size(), 1U);
    EXPECT_EQ(plan->canonical.tensors.size(), tc.expected_canonical_tensors);
    const auto& stage = plan->spec.stages.front();
    const auto& input = stage.layers.front().components.front();
    ASSERT_EQ(input.kind, "image.input");
    EXPECT_EQ(std::get<std::int64_t>(input.Find("align")->value), 32);
    EXPECT_EQ(std::get<std::int64_t>(input.Find("min_pixels")->value), 64LL * 32 * 32);
    EXPECT_EQ(std::get<std::int64_t>(input.Find("max_pixels")->value), 16384LL * 32 * 32);
    EXPECT_EQ(std::get<std::string>(input.Find("span_layers")->value), "none");
    auto grid_1600 = llmp::components::InferSpatialStage(plan->spec, {1600, 1600, 3, 1});
    ASSERT_TRUE(grid_1600) << grid_1600.error();
    EXPECT_EQ(*grid_1600, (llmp::components::SpatialShape{50, 50, 2048, 1}));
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
    EXPECT_EQ(graph->outputs()[0].shape, (llmp::components::SpatialShape{14, 11, 2048, 1}));
    EXPECT_EQ(graph->outputs()[1].shape, (llmp::components::SpatialShape{20, 15, 2048, 1}));
    EXPECT_FALSE(llmp::components::InferSpatialStage(plan->spec, {448, 340, 3, 1}));
  }
}

TEST(VisionMapping, Qwen4Exl3VisionShardPlansQwen3VlMergerStage) {
  const std::filesystem::path dir =
      "/mnt/llm/checkpoints/hf/turboderp/Qwen4-35B-A3B-exl3@"
      "e13beea67ce3420aa976c3d07274380700071ae0";
  const std::filesystem::path shard = dir / "model-00003-of-00003.safetensors";
  if (!std::filesystem::exists(shard) || !std::filesystem::exists(dir / "config.json")) {
    GTEST_SKIP() << "Qwen4 EXL3 checkpoint not present";
  }
  // turboderp/Qwen4-35B-A3B-exl3 splits mtp.* into mtp4.safetensors without
  // updating model.safetensors.index.json; symlink the real vision shard +
  // config.json to exercise ReadCheckpoint/ReadExl3 on all 987 real vision
  // tensors without weakening shard-index integrity checks.
  const std::filesystem::path tmp =
      std::filesystem::temp_directory_path() / "llmp_qwen4_exl3_vit_test";
  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  ASSERT_TRUE(std::filesystem::create_directories(tmp, ec)) << ec.message();
  struct Cleanup {
    explicit Cleanup(std::filesystem::path p) : path(std::move(p)) {}
    Cleanup(const Cleanup&) = delete;
    Cleanup(Cleanup&&) = delete;
    Cleanup& operator=(const Cleanup&) = delete;
    Cleanup& operator=(Cleanup&&) = delete;
    std::filesystem::path path;
    ~Cleanup() {
      std::error_code ignored;
      std::filesystem::remove_all(path, ignored);
    }
  } cleanup{tmp};
  std::filesystem::create_symlink(dir / "config.json", tmp / "config.json", ec);
  ASSERT_FALSE(ec) << ec.message();
  std::filesystem::create_symlink(shard, tmp / "model.safetensors", ec);
  ASSERT_FALSE(ec) << ec.message();

  auto source = im::ReadCheckpoint(tmp);
  ASSERT_TRUE(source) << source.error().reason;
  EXPECT_EQ(source->container, "exl3");
  EXPECT_EQ(source->architecture, "qwen4_moe");
  const sp::Mapping* mapping =
      im::FindImportMapping(source->container, source->architecture, "vision");
  ASSERT_NE(mapping, nullptr);
  EXPECT_EQ(mapping->architecture, "qwen3vl_merger");
  auto bound = im::NormalizationBound(*source, {.component = "vision"});
  ASSERT_TRUE(bound) << bound.error().reason;
  auto plan = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_TRUE(plan) << plan.error().reason;
  ASSERT_EQ(plan->spec.stages.size(), 1U);
  // 987 visual tensors - 54 leftover unquantized attn.qkv.{weight,bias} = 933 canonical parts.
  EXPECT_EQ(plan->canonical.tensors.size(), 933U);
  const auto& stage = plan->spec.stages.front();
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
  EXPECT_EQ(graph->outputs()[0].shape, (llmp::components::SpatialShape{14, 11, 2048, 1}));
  EXPECT_EQ(graph->outputs()[1].shape, (llmp::components::SpatialShape{20, 15, 2048, 1}));
}

TEST(VisionMapping, SyntheticQwen4MoeVisionSafetensorsMlxAndDeepstackRefusal) {
  auto make_source = [](std::string container, const std::string& prefix, bool channel_last_patch,
                        bool with_deepstack) {
    im::Checkpoint c;
    c.container = std::move(container);
    c.architecture = "qwen4_moe";
    c.files = {{.name = "model.safetensors", .path = "model.safetensors", .bytes = 1ULL << 24U}};
    c.metadata = {
        {"model_type", std::string("qwen4_moe")},
        {"image_token_id", std::int64_t{248056}},
        {"video_token_id", std::int64_t{248057}},
        {"vision_start_token_id", std::int64_t{248053}},
        {"vision_end_token_id", std::int64_t{248054}},
        {"vision_config.model_type", std::string("qwen4_moe_vision")},
        {"vision_config.depth", std::int64_t{1}},
        {"vision_config.hidden_size", std::int64_t{64}},
        {"vision_config.intermediate_size", std::int64_t{128}},
        {"vision_config.num_heads", std::int64_t{4}},
        {"vision_config.in_channels", std::int64_t{3}},
        {"vision_config.patch_size", std::int64_t{4}},
        {"vision_config.temporal_patch_size", std::int64_t{2}},
        {"vision_config.spatial_merge_size", std::int64_t{2}},
        {"vision_config.num_position_embeddings", std::int64_t{16}},
        {"vision_config.out_hidden_size", std::int64_t{96}},
        {"vision_config.hidden_act", std::string("gelu_pytorch_tanh")},
        {"vision_config.deepstack_visual_indexes",
         with_deepstack ? std::vector<std::int64_t>{0} : std::vector<std::int64_t>{}},
    };
    std::uint64_t offset = 0;
    auto add_bf16 = [&](std::string name, std::vector<std::uint64_t> dims) {
      im::Tensor t;
      t.name = std::move(name);
      t.dtype = "BF16";
      t.dims = dims;
      t.format.encoding = llmp::format::Encoding::kBF16;
      t.format.layout = llmp::format::Layout::kDense;
      const std::size_t rank = dims.size();
      t.format.shape.rank = static_cast<std::uint8_t>(std::min<std::size_t>(rank, 4U));
      t.format.shape.ne = {1, 1, 1, 1};
      std::uint64_t elems = 1;
      for (std::size_t d = 0; d < rank; ++d) {
        const std::uint64_t dim = dims[rank - 1 - d];
        elems *= dim;
        if (d < 4U)
          t.format.shape.ne[d] = dim;
        else
          t.format.shape.ne[3] *= dim;
      }
      t.extent = {.file = 0, .offset = offset, .bytes = elems * 2U};
      offset += t.extent.bytes;
      c.tensors.push_back(std::move(t));
    };
    add_bf16(prefix + "patch_embed.proj.weight", channel_last_patch
                                                     ? std::vector<std::uint64_t>{64, 2, 4, 4, 3}
                                                     : std::vector<std::uint64_t>{64, 3, 2, 4, 4});
    add_bf16(prefix + "patch_embed.proj.bias", {64});
    add_bf16(prefix + "pos_embed.weight", {16, 64});
    add_bf16(prefix + "blocks.0.norm1.weight", {64});
    add_bf16(prefix + "blocks.0.norm1.bias", {64});
    add_bf16(prefix + "blocks.0.attn.qkv.weight", {192, 64});
    add_bf16(prefix + "blocks.0.attn.qkv.bias", {192});
    add_bf16(prefix + "blocks.0.attn.proj.weight", {64, 64});
    add_bf16(prefix + "blocks.0.attn.proj.bias", {64});
    add_bf16(prefix + "blocks.0.norm2.weight", {64});
    add_bf16(prefix + "blocks.0.norm2.bias", {64});
    add_bf16(prefix + "blocks.0.mlp.linear_fc1.weight", {128, 64});
    add_bf16(prefix + "blocks.0.mlp.linear_fc1.bias", {128});
    add_bf16(prefix + "blocks.0.mlp.linear_fc2.weight", {64, 128});
    add_bf16(prefix + "blocks.0.mlp.linear_fc2.bias", {64});
    add_bf16(prefix + "merger.norm.weight", {64});
    add_bf16(prefix + "merger.norm.bias", {64});
    add_bf16(prefix + "merger.linear_fc1.weight", {256, 256});
    add_bf16(prefix + "merger.linear_fc1.bias", {256});
    add_bf16(prefix + "merger.linear_fc2.weight", {96, 256});
    add_bf16(prefix + "merger.linear_fc2.bias", {96});
    // Language model tensors ignored cleanly.
    add_bf16("model.language_model.embed_tokens.weight", {16, 96});
    add_bf16("lm_head.weight", {16, 96});
    return c;
  };

  for (const auto& [container, prefix, ch_last] :
       std::array<std::tuple<std::string, std::string, bool>, 2>{
           {{"safetensors", "model.visual.", false}, {"mlx", "vision_tower.", true}}}) {
    SCOPED_TRACE(container);
    auto source = make_source(container, prefix, ch_last, /*with_deepstack=*/false);
    const sp::Mapping* mapping =
        im::FindImportMapping(source.container, source.architecture, "vision");
    ASSERT_NE(mapping, nullptr);
    EXPECT_EQ(mapping->architecture, "qwen3vl_merger");
    auto bound = im::NormalizationBound(source, {.component = "vision"});
    ASSERT_TRUE(bound) << bound.error().reason;
    auto plan = im::PlanSpatialComponent(source, *mapping);
    ASSERT_TRUE(plan) << plan.error().reason;
    EXPECT_EQ(plan->canonical.tensors.size(), 21U);
    std::uint64_t paid = 0;
    const llmp::components::SpatialPayment payment{[&](std::uint64_t n) {
                                                     paid += n;
                                                     return true;
                                                   },
                                                   [&](std::uint64_t n) { paid -= n; }};
    const std::array<std::span<const llmp::components::BoundTensor>, 1> tables{
        plan->canonical.tensors};
    const std::array owners{llmp::components::SpatialOwner{0, {32, 24, 3, 1}}};
    const auto& stage = plan->spec.stages.front();
    auto graph = llmp::components::BuildSpatialStep(
        plan->spec, tables, owners, payment,
        {.links = stage.links, .reference_buffers = false, .exports = stage.exports});
    ASSERT_TRUE(graph) << graph.error();
    ASSERT_EQ(graph->outputs().size(), 1U);
    EXPECT_EQ(graph->outputs()[0].shape, (llmp::components::SpatialShape{4, 3, 96, 1}));
  }

  // Non-empty deepstack_visual_indexes is refused.
  auto ds_source = make_source("safetensors", "model.visual.", false, /*with_deepstack=*/true);
  const sp::Mapping* mapping =
      im::FindImportMapping(ds_source.container, ds_source.architecture, "vision");
  ASSERT_NE(mapping, nullptr);
  EXPECT_FALSE(im::PlanSpatialComponent(ds_source, *mapping));

  // Non-square, zero, and negative num_position_embeddings are refused.
  for (const std::int64_t bad_pos : {std::int64_t{15}, std::int64_t{0}, std::int64_t{-4}}) {
    SCOPED_TRACE(bad_pos);
    auto bad_src = make_source("safetensors", "model.visual.", false, /*with_deepstack=*/false);
    for (auto& kv : bad_src.metadata) {
      if (kv.key == "vision_config.num_position_embeddings") kv.value = bad_pos;
    }
    EXPECT_FALSE(im::PlanSpatialComponent(bad_src, *mapping));
  }

  // Malformed EXL3 multi-part .trellis weights (stray .suh next to dense .trellis,
  // or conflicting .mcg + .mul1 codebook markers) are refused.
  {
    auto make_exl3_source = [&]() {
      im::Checkpoint c = make_source("exl3", "model.visual.", false, /*with_deepstack=*/false);
      // Replace linear weights with split q/k/v + .trellis placeholders.
      std::erase_if(c.tensors, [](const im::Tensor& t) {
        return t.name.ends_with(".attn.qkv.weight") || t.name.ends_with(".attn.qkv.bias") ||
               t.name.ends_with(".attn.proj.weight") ||
               t.name.ends_with(".mlp.linear_fc1.weight") ||
               t.name.ends_with(".mlp.linear_fc2.weight") ||
               t.name.ends_with(".merger.linear_fc1.weight") ||
               t.name.ends_with(".merger.linear_fc2.weight");
      });
      std::uint64_t off = 1ULL << 20U;
      auto add_exl3 = [&](const std::string& stem, std::uint64_t rows, std::uint64_t cols,
                          bool add_conflicting_mul1) {
        llmp::format::TensorFormat fmt{};
        fmt.encoding = llmp::format::Encoding::kExl3Trellis;
        fmt.layout = llmp::format::Layout::kExl3Tiles;
        fmt.params.k_bits = 4;
        fmt.params.codebook = llmp::format::Codebook::kMcg;
        fmt.shape.rank = 2;
        fmt.shape.ne = {cols, rows, 1, 1};
        const auto parts = llmp::format::PartsOf(fmt);
        ASSERT_TRUE(parts.has_value());
        for (std::size_t pi = 0; pi < parts->size(); ++pi) {
          const auto& p = (*parts)[pi];
          im::Tensor t;
          t.format = fmt;
          t.part = p.role;
          if (p.role == llmp::format::PartRole::kCodes)
            t.name = stem + ".trellis";
          else if (p.role == llmp::format::PartRole::kInputSigns)
            t.name = stem + ".suh";
          else if (p.role == llmp::format::PartRole::kOutputSigns)
            t.name = stem + ".svh";
          else if (p.role == llmp::format::PartRole::kCodebookMarker)
            t.name = stem + ".mcg";
          t.extent = {.file = 0, .offset = off, .bytes = p.bytes};
          off += p.bytes;
          c.tensors.push_back(std::move(t));
        }
        if (add_conflicting_mul1) {
          im::Tensor dup = c.tensors.back();
          dup.name = stem + ".mul1";
          dup.extent.offset = off;
          off += dup.extent.bytes;
          c.tensors.push_back(std::move(dup));
        }
      };
      auto add_bias = [&](std::string name, std::uint64_t n) {
        im::Tensor t;
        t.name = std::move(name);
        t.dtype = "BF16";
        t.dims = {n};
        t.format.encoding = llmp::format::Encoding::kBF16;
        t.format.layout = llmp::format::Layout::kDense;
        t.format.shape.rank = 1;
        t.format.shape.ne = {n, 1, 1, 1};
        t.extent = {.file = 0, .offset = off, .bytes = n * 2U};
        off += t.extent.bytes;
        c.tensors.push_back(std::move(t));
      };
      add_exl3("model.visual.blocks.0.attn.q_proj", 64, 64, false);
      add_bias("model.visual.blocks.0.attn.q_proj.bias", 64);
      add_exl3("model.visual.blocks.0.attn.k_proj", 64, 64, false);
      add_bias("model.visual.blocks.0.attn.k_proj.bias", 64);
      add_exl3("model.visual.blocks.0.attn.v_proj", 64, 64, false);
      add_bias("model.visual.blocks.0.attn.v_proj.bias", 64);
      add_exl3("model.visual.blocks.0.attn.proj", 64, 64, false);
      add_exl3("model.visual.blocks.0.mlp.linear_fc1", 128, 64, false);
      add_exl3("model.visual.blocks.0.mlp.linear_fc2", 64, 128, false);
      add_exl3("model.visual.merger.linear_fc1", 256, 256, false);
      add_exl3("model.visual.merger.linear_fc2", 96, 256, false);
      return c;
    };
    const sp::Mapping* exl3_mapping = im::FindImportMapping("exl3", "qwen4_moe", "vision");
    ASSERT_NE(exl3_mapping, nullptr);
    auto valid = make_exl3_source();
    auto ok_plan = im::PlanSpatialComponent(valid, *exl3_mapping);
    ASSERT_TRUE(ok_plan) << ok_plan.error().reason;

    // Adding a conflicting .mul1 alongside .mcg must be refused.
    auto dup_marker = valid;
    for (const auto& t : valid.tensors) {
      if (t.name == "model.visual.blocks.0.attn.q_proj.mcg") {
        im::Tensor extra = t;
        extra.name = "model.visual.blocks.0.attn.q_proj.mul1";
        dup_marker.tensors.push_back(std::move(extra));
        break;
      }
    }
    EXPECT_FALSE(im::PlanSpatialComponent(dup_marker, *exl3_mapping));

    // Missing .svh must be refused.
    auto missing_svh = valid;
    std::erase_if(missing_svh.tensors, [](const im::Tensor& t) {
      return t.name == "model.visual.blocks.0.attn.q_proj.svh";
    });
    EXPECT_FALSE(im::PlanSpatialComponent(missing_svh, *exl3_mapping));
  }
}

TEST(VisionMapping, Qwen4VisionResizeBoundsFromProcessorMetadataAndFallback) {
  auto make_qwen4_source = [](std::vector<im::MetaEntry> extra_meta) {
    im::Checkpoint c;
    c.container = "safetensors";
    c.architecture = "qwen4_moe";
    c.files = {{.name = "model.safetensors", .path = "model.safetensors", .bytes = 1ULL << 24U}};
    c.metadata = {
        {"model_type", std::string("qwen4_moe")},
        {"image_token_id", std::int64_t{248056}},
        {"video_token_id", std::int64_t{248057}},
        {"vision_start_token_id", std::int64_t{248053}},
        {"vision_end_token_id", std::int64_t{248054}},
        {"vision_config.model_type", std::string("qwen4_moe_vision")},
        {"vision_config.depth", std::int64_t{1}},
        {"vision_config.hidden_size", std::int64_t{64}},
        {"vision_config.intermediate_size", std::int64_t{128}},
        {"vision_config.num_heads", std::int64_t{4}},
        {"vision_config.in_channels", std::int64_t{3}},
        {"vision_config.patch_size", std::int64_t{16}},
        {"vision_config.temporal_patch_size", std::int64_t{2}},
        {"vision_config.spatial_merge_size", std::int64_t{2}},
        {"vision_config.num_position_embeddings", std::int64_t{16}},
        {"vision_config.out_hidden_size", std::int64_t{96}},
        {"vision_config.hidden_act", std::string("gelu_pytorch_tanh")},
    };
    for (auto& e : extra_meta) c.metadata.push_back(std::move(e));
    std::ranges::sort(c.metadata, {}, &im::MetaEntry::key);
    std::uint64_t offset = 0;
    auto add_bf16 = [&](std::string name, std::vector<std::uint64_t> dims) {
      im::Tensor t;
      t.name = std::move(name);
      t.dtype = "BF16";
      t.dims = dims;
      t.format.encoding = llmp::format::Encoding::kBF16;
      t.format.layout = llmp::format::Layout::kDense;
      const std::size_t rank = dims.size();
      t.format.shape.rank = static_cast<std::uint8_t>(std::min<std::size_t>(rank, 4U));
      t.format.shape.ne = {1, 1, 1, 1};
      std::uint64_t elems = 1;
      for (std::size_t d = 0; d < rank; ++d) {
        const std::uint64_t dim = dims[rank - 1 - d];
        elems *= dim;
        if (d < 4U)
          t.format.shape.ne[d] = dim;
        else
          t.format.shape.ne[3] *= dim;
      }
      t.extent = {.file = 0, .offset = offset, .bytes = elems * 2U};
      offset += t.extent.bytes;
      c.tensors.push_back(std::move(t));
    };
    add_bf16("model.visual.patch_embed.proj.weight", {64, 3, 2, 16, 16});
    add_bf16("model.visual.patch_embed.proj.bias", {64});
    add_bf16("model.visual.pos_embed.weight", {16, 64});
    add_bf16("model.visual.blocks.0.norm1.weight", {64});
    add_bf16("model.visual.blocks.0.norm1.bias", {64});
    add_bf16("model.visual.blocks.0.attn.qkv.weight", {192, 64});
    add_bf16("model.visual.blocks.0.attn.qkv.bias", {192});
    add_bf16("model.visual.blocks.0.attn.proj.weight", {64, 64});
    add_bf16("model.visual.blocks.0.attn.proj.bias", {64});
    add_bf16("model.visual.blocks.0.norm2.weight", {64});
    add_bf16("model.visual.blocks.0.norm2.bias", {64});
    add_bf16("model.visual.blocks.0.mlp.linear_fc1.weight", {128, 64});
    add_bf16("model.visual.blocks.0.mlp.linear_fc1.bias", {128});
    add_bf16("model.visual.blocks.0.mlp.linear_fc2.weight", {64, 128});
    add_bf16("model.visual.blocks.0.mlp.linear_fc2.bias", {64});
    add_bf16("model.visual.merger.norm.weight", {64});
    add_bf16("model.visual.merger.norm.bias", {64});
    add_bf16("model.visual.merger.linear_fc1.weight", {256, 256});
    add_bf16("model.visual.merger.linear_fc1.bias", {256});
    add_bf16("model.visual.merger.linear_fc2.weight", {96, 256});
    add_bf16("model.visual.merger.linear_fc2.bias", {96});
    return c;
  };

  const sp::Mapping* mapping = im::FindImportMapping("safetensors", "qwen4_moe", "vision");
  ASSERT_NE(mapping, nullptr);

  // 1. Qwen4-35B-A3B processor metadata (shortest_edge = 64*32^2, longest_edge = 16384*32^2):
  //    a 1600x1600 image retains its 50x50 merged grid.
  {
    auto src = make_qwen4_source({
        {"preprocessor_config.size.shortest_edge", std::int64_t{65536}},
        {"preprocessor_config.size.longest_edge", std::int64_t{16777216}},
        {"preprocessor_config.patch_size", std::int64_t{16}},
        {"preprocessor_config.merge_size", std::int64_t{2}},
        {"preprocessor_config.processor_class", std::string("Qwen4VLProcessor")},
    });
    auto plan = im::PlanSpatialComponent(src, *mapping);
    ASSERT_TRUE(plan) << plan.error().reason;
    const auto& input = plan->spec.stages.front().layers.front().components.front();
    ASSERT_EQ(input.kind, "image.input");
    EXPECT_EQ(std::get<std::int64_t>(input.Find("align")->value), 32);
    EXPECT_EQ(std::get<std::int64_t>(input.Find("min_pixels")->value), 65536);
    EXPECT_EQ(std::get<std::int64_t>(input.Find("max_pixels")->value), 16777216);
    auto out = llmp::components::InferSpatialStage(plan->spec, {1600, 1600, 3, 1});
    ASSERT_TRUE(out) << out.error();
    EXPECT_EQ(*out, (llmp::components::SpatialShape{50, 50, 96, 1}));
  }

  // 2. Custom processor size bounds override the fallback.
  {
    auto src = make_qwen4_source({
        {"preprocessor_config.size.shortest_edge", std::int64_t{32768}},
        {"preprocessor_config.size.longest_edge", std::int64_t{4194304}},
    });
    auto plan = im::PlanSpatialComponent(src, *mapping);
    ASSERT_TRUE(plan) << plan.error().reason;
    const auto& input = plan->spec.stages.front().layers.front().components.front();
    EXPECT_EQ(std::get<std::int64_t>(input.Find("min_pixels")->value), 32768);
    EXPECT_EQ(std::get<std::int64_t>(input.Find("max_pixels")->value), 4194304);
  }

  // 3. Legacy preprocessor_config.{min_pixels, max_pixels} keys are also honored.
  {
    auto src = make_qwen4_source({
        {"preprocessor_config.min_pixels", std::int64_t{3136}},
        {"preprocessor_config.max_pixels", std::int64_t{12845056}},
    });
    auto plan = im::PlanSpatialComponent(src, *mapping);
    ASSERT_TRUE(plan) << plan.error().reason;
    const auto& input = plan->spec.stages.front().layers.front().components.front();
    EXPECT_EQ(std::get<std::int64_t>(input.Find("min_pixels")->value), 3136);
    EXPECT_EQ(std::get<std::int64_t>(input.Find("max_pixels")->value), 12845056);
  }

  // 4. Fallback when processor metadata is absent resolves cleanly to 64..16384 cells.
  {
    auto src = make_qwen4_source({});
    auto plan = im::PlanSpatialComponent(src, *mapping);
    ASSERT_TRUE(plan) << plan.error().reason;
    const auto& input = plan->spec.stages.front().layers.front().components.front();
    EXPECT_EQ(std::get<std::int64_t>(input.Find("min_pixels")->value), 64LL * 32 * 32);
    EXPECT_EQ(std::get<std::int64_t>(input.Find("max_pixels")->value), 16384LL * 32 * 32);
    auto out = llmp::components::InferSpatialStage(plan->spec, {1600, 1600, 3, 1});
    ASSERT_TRUE(out) << out.error();
    EXPECT_EQ(*out, (llmp::components::SpatialShape{50, 50, 96, 1}));
  }

  // 5. Tight max_pixels (longest_edge = 65536 = 8x8 cells = 256x256): initial
  //    grid shrinks to 256x256 (8x8 output) so import succeeds, while official
  //    Qwen4 [65536, 16777216] stays 512x512 (16x16 output).
  {
    auto official = make_qwen4_source({
        {"preprocessor_config.size.shortest_edge", std::int64_t{65536}},
        {"preprocessor_config.size.longest_edge", std::int64_t{16777216}},
    });
    auto official_plan = im::PlanSpatialComponent(official, *mapping);
    ASSERT_TRUE(official_plan) << official_plan.error().reason;
    const auto& official_in = official_plan->spec.stages.front().layers.front().components.front();
    EXPECT_EQ(std::get<std::int64_t>(official_in.Find("width")->value), 512);
    EXPECT_EQ(std::get<std::int64_t>(official_in.Find("height")->value), 512);

    auto tight = make_qwen4_source({
        {"preprocessor_config.size.shortest_edge", std::int64_t{65536}},
        {"preprocessor_config.size.longest_edge", std::int64_t{65536}},
    });
    auto tight_plan = im::PlanSpatialComponent(tight, *mapping);
    ASSERT_TRUE(tight_plan) << tight_plan.error().reason;
    const auto& tight_in = tight_plan->spec.stages.front().layers.front().components.front();
    EXPECT_EQ(std::get<std::int64_t>(tight_in.Find("width")->value), 256);
    EXPECT_EQ(std::get<std::int64_t>(tight_in.Find("height")->value), 256);
    auto tight_out = llmp::components::InferSpatialStage(tight_plan->spec, {256, 256, 3, 1});
    ASSERT_TRUE(tight_out) << tight_out.error();
    EXPECT_EQ(*tight_out, (llmp::components::SpatialShape{8, 8, 96, 1}));

    // When min_pixels > 512x512 (e.g. 32x32 cells = 1048576), initial grid
    // rises to 1024x1024.
    auto raised = make_qwen4_source({
        {"preprocessor_config.size.shortest_edge", std::int64_t{1048576}},
        {"preprocessor_config.size.longest_edge", std::int64_t{16777216}},
    });
    auto raised_plan = im::PlanSpatialComponent(raised, *mapping);
    ASSERT_TRUE(raised_plan) << raised_plan.error().reason;
    const auto& raised_in = raised_plan->spec.stages.front().layers.front().components.front();
    EXPECT_EQ(std::get<std::int64_t>(raised_in.Find("width")->value), 1024);
    EXPECT_EQ(std::get<std::int64_t>(raised_in.Find("height")->value), 1024);
  }
}

TEST(VisionMapping, Muse15MmprojPlansDynamicEncoderAndWindowAttention) {
  const std::filesystem::path mmproj =
      "/mnt/llm/checkpoints/hf/meta-models/"
      "Muse-Glimmer-1.5-30B-GGUF@916bf4e6737f6e99751310a7d4c569f21da516aa/"
      "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf";
  if (!std::filesystem::exists(mmproj)) GTEST_SKIP() << "Muse 1.5 mmproj not staged";
  auto source = im::ReadCheckpoint(mmproj);
  ASSERT_TRUE(source) << source.error().reason;
  const sp::Mapping* mapping = im::FindImportMapping(source->container, source->architecture);
  ASSERT_NE(mapping, nullptr);
  ASSERT_NE(mapping->stage_recipe, nullptr);
  auto plan = im::PlanSpatialComponent(*source, *mapping);
  ASSERT_TRUE(plan) << plan.error().reason;
  EXPECT_EQ(plan->spec.stages.size(), 1U);
  const auto& stage = plan->spec.stages.front();
  EXPECT_EQ(stage.role, sp::StageRole::kEncoder);
  EXPECT_EQ(stage.name, "vision");
  EXPECT_EQ(stage.layers.back().components.back().kind, "norm.rms");
  bool saw_pos_zeros = false;
  bool saw_swap_hw = false;
  bool saw_merge_unfold = false;
  bool saw_rope_normal = false;
  for (const auto& layer : stage.layers) {
    for (const auto& c : layer.components) {
      if (c.kind == "embedding.position") {
        if (c.Find("padding") && c.Find("padding")->value == sp::ParamValue(std::string("zeros")))
          saw_pos_zeros = true;
        if (c.Find("swap_hw") && c.Find("swap_hw")->value == sp::ParamValue(true))
          saw_swap_hw = true;
      }
      if (c.kind == "merge.spatial" && c.Find("order") &&
          c.Find("order")->value == sp::ParamValue(std::string("unfold")))
        saw_merge_unfold = true;
      if (c.kind == "rope.spatial" && c.Find("layout") &&
          c.Find("layout")->value == sp::ParamValue(std::string("axes_normal")))
        saw_rope_normal = true;
    }
  }
  EXPECT_TRUE(saw_pos_zeros);
  EXPECT_TRUE(saw_swap_hw);
  EXPECT_TRUE(saw_merge_unfold);
  EXPECT_TRUE(saw_rope_normal);

  // Verify dynamic inference at default (448x448), non-square (560x840), and high-res (1792x1792).
  auto out448 = llmp::components::InferSpatialStage(plan->spec, {448, 448, 3, 1});
  ASSERT_TRUE(out448) << out448.error();
  EXPECT_EQ(*out448, (llmp::components::SpatialShape{16, 16, 6656, 1}));

  auto out_rect = llmp::components::InferSpatialStage(plan->spec, {560, 840, 3, 1});
  ASSERT_TRUE(out_rect) << out_rect.error();
  EXPECT_EQ(*out_rect, (llmp::components::SpatialShape{20, 30, 6656, 1}));

  auto out_hi = llmp::components::InferSpatialStage(plan->spec, {1792, 1792, 3, 1});
  ASSERT_TRUE(out_hi) << out_hi.error();
  EXPECT_EQ(*out_hi, (llmp::components::SpatialShape{64, 64, 6656, 1}));

  // Verify the stored graph builds cleanly at 560x840 (non-square boundary quadrants).
  std::uint64_t paid = 0;
  const llmp::components::SpatialPayment payment{[&](std::uint64_t n) {
                                                   paid += n;
                                                   return true;
                                                 },
                                                 [&](std::uint64_t n) { paid -= n; }};
  const std::array<std::span<const llmp::components::BoundTensor>, 1> tables{
      plan->canonical.tensors};
  const std::array owners{llmp::components::SpatialOwner{0, {560, 840, 3, 1}}};
  auto graph = llmp::components::BuildSpatialStep(
      plan->spec, tables, owners, payment,
      {.links = stage.links, .reference_buffers = false, .exports = stage.exports});
  ASSERT_TRUE(graph) << graph.error();
  ASSERT_EQ(graph->outputs().size(), 1U);
  EXPECT_EQ(graph->outputs()[0].shape, (llmp::components::SpatialShape{20, 30, 6656, 1}));
}

TEST(VisionMapping, Muse15HfVisionPlansAllThreeQuantFormats) {
  const std::array<std::filesystem::path, 3> dirs{
      "/mnt/llm/checkpoints/hf/meta-models/"
      "Muse-Glimmer-1.5-30B@4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
      "/mnt/llm/checkpoints/hf/meta-models/"
      "Muse-Glimmer-1.5-30B-NVFP4@10be8b0abc62ea899ac715f7d9ad29517b203604",
      "/mnt/llm/checkpoints/hf/meta-models/"
      "Muse-Glimmer-1.5-30B-INT4@a40eef960bfbb0afd41ced4ba1fc168f46d968bf",
  };
  int tested = 0;
  for (const auto& dir : dirs) {
    if (!std::filesystem::exists(dir)) continue;
    SCOPED_TRACE(dir.filename().string());
    ++tested;
    auto source = im::ReadCheckpoint(dir);
    ASSERT_TRUE(source) << source.error().reason;
    const sp::Mapping* mapping = sp::FindMapping("muse-glimmer-vision", source->container);
    ASSERT_NE(mapping, nullptr);
    auto plan = im::PlanSpatialComponent(*source, *mapping);
    ASSERT_TRUE(plan) << plan.error().reason;
    ASSERT_EQ(plan->spec.stages.size(), 1U);
    auto out = llmp::components::InferSpatialStage(plan->spec, {560, 840, 3, 1});
    ASSERT_TRUE(out) << out.error();
    EXPECT_EQ(*out, (llmp::components::SpatialShape{20, 30, 6656, 1}));
    const auto& input = plan->spec.stages.front().layers.front().components.front();
    EXPECT_EQ(std::get<std::int64_t>(input.Find("video_temporal_patch")->value), 2);
    EXPECT_EQ(std::get<std::int64_t>(input.Find("video_compression_ratio")->value), 4);
    const auto& stage = plan->spec.stages.front();
    EXPECT_EQ(stage.layers.back().components.back().kind, "norm.rms");
    bool saw_pos_zeros = false;
    bool saw_swap_hw = false;
    bool saw_merge_unfold = false;
    bool saw_rope_neox = false;
    for (const auto& layer : stage.layers) {
      for (const auto& c : layer.components) {
        if (c.kind == "embedding.position") {
          if (c.Find("padding") && c.Find("padding")->value == sp::ParamValue(std::string("zeros")))
            saw_pos_zeros = true;
          if (c.Find("swap_hw") && c.Find("swap_hw")->value == sp::ParamValue(true))
            saw_swap_hw = true;
        }
        if (c.kind == "merge.spatial" && c.Find("order") &&
            c.Find("order")->value == sp::ParamValue(std::string("unfold")))
          saw_merge_unfold = true;
        if (c.kind == "rope.spatial" && c.Find("layout") &&
            c.Find("layout")->value == sp::ParamValue(std::string("axes_neox")))
          saw_rope_neox = true;
      }
    }
    EXPECT_TRUE(saw_pos_zeros);
    EXPECT_TRUE(saw_swap_hw);
    EXPECT_TRUE(saw_merge_unfold);
    EXPECT_TRUE(saw_rope_neox);
    if (tested == 1) {
      // Invalid layer_types entry and length mismatch must be refused.
      auto bad_name = *source;
      for (auto& m : bad_name.metadata) {
        if (m.key == "vision_config.layer_types") {
          std::get<std::vector<std::string>>(m.value)[0] = "bogus_attention";
        }
      }
      EXPECT_FALSE(im::PlanSpatialComponent(bad_name, *mapping));
      auto bad_len = *source;
      for (auto& m : bad_len.metadata) {
        if (m.key == "vision_config.layer_types") {
          std::get<std::vector<std::string>>(m.value).pop_back();
        }
      }
      EXPECT_FALSE(im::PlanSpatialComponent(bad_len, *mapping));
    }
  }
  if (tested == 0) GTEST_SKIP() << "no Muse 1.5 HF checkpoints staged";
}

TEST(VisionMapping, Muse15Dflash2AllFourFormatsNormalize) {
  struct Pair {
    std::filesystem::path target;
    std::filesystem::path drafter;
  };
  const std::array<Pair, 4> cases{{
      {"/mnt/llm/checkpoints/hf/meta-models/"
       "Muse-Glimmer-1.5-30B@4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
       "/mnt/llm/checkpoints/hf/meta-models/"
       "Muse-Glimmer-1.5-30B-assistant@f8417c127ef82fd30337acd210ea2a89c9f9f65c"},
      {"/mnt/llm/checkpoints/hf/meta-models/"
       "Muse-Glimmer-1.5-30B-NVFP4@10be8b0abc62ea899ac715f7d9ad29517b203604",
       "/mnt/llm/checkpoints/hf/meta-models/"
       "Muse-Glimmer-1.5-30B-NVFP4-assistant@29586efd3008f8df8f0c6fd573ec283e3cd85e43"},
      {"/mnt/llm/checkpoints/hf/meta-models/"
       "Muse-Glimmer-1.5-30B-INT4@a40eef960bfbb0afd41ced4ba1fc168f46d968bf",
       "/mnt/llm/checkpoints/hf/meta-models/"
       "Muse-Glimmer-1.5-30B-INT4-assistant@1966a87abdb368b106ae19d1382667ecf6d0b928"},
      {"/mnt/llm/checkpoints/hf/meta-models/"
       "Muse-Glimmer-1.5-30B-GGUF@916bf4e6737f6e99751310a7d4c569f21da516aa/"
       "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
       "/mnt/llm/checkpoints/hf/meta-models/"
       "Muse-Glimmer-1.5-30B-GGUF@916bf4e6737f6e99751310a7d4c569f21da516aa/"
       "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"},
  }};
  constexpr im::NormalizationLimits kLimits{4ULL << 30U, 1ULL << 48U};
  int tested = 0;
  for (const auto& [target_path, drafter_path] : cases) {
    if (!std::filesystem::exists(target_path) || !std::filesystem::exists(drafter_path)) continue;
    SCOPED_TRACE(drafter_path.filename().string());
    ++tested;
    auto target_ckpt = im::ReadCheckpoint(target_path);
    ASSERT_TRUE(target_ckpt) << target_ckpt.error().ToString();
    auto target_plan = im::Normalize(std::move(*target_ckpt), kLimits);
    ASSERT_TRUE(target_plan) << target_plan.error().ToString();
    const sp::Mapping* target_mapping =
        sp::FindMapping(target_plan->canonical().architecture, target_plan->canonical().container);
    ASSERT_NE(target_mapping, nullptr);
    EXPECT_EQ(target_mapping->architecture, "muse-glimmer");

    auto drafter_ckpt = im::ReadCheckpoint(drafter_path);
    ASSERT_TRUE(drafter_ckpt) << drafter_ckpt.error().ToString();
    const sp::Mapping* drafter_mapping = sp::FindMapping("dflash2", drafter_ckpt->container);
    ASSERT_NE(drafter_mapping, nullptr);
    ASSERT_NE(drafter_mapping->draft, nullptr);
    EXPECT_TRUE(drafter_mapping->draft->SupportsTarget("muse-glimmer"));

    const im::NormalizationTarget target{target_mapping, target_plan->spec(),
                                         target_plan->canonical()};
    auto composed = im::Normalize(*drafter_ckpt, kLimits, &target, {.component = "dflash2"});
    ASSERT_TRUE(composed) << composed.error().ToString();

    const std::array<std::span<const sp::SourceTensor>, 2> tables{target_plan->canonical().tensors,
                                                                  composed->canonical().tensors};
    auto validated = llmp::components::ValidateSpec(composed->spec(), tables,
                                                    llmp::components::ValidationPurpose::kImport);
    ASSERT_TRUE(validated) << validated.error();
    ASSERT_EQ(composed->spec().stages.size(), 2U);
    const sp::Stage& tgt = composed->spec().stages[0];
    const sp::Stage& dft = composed->spec().stages[1];
    EXPECT_EQ(tgt.role, sp::StageRole::kTarget);
    EXPECT_EQ(dft.role, sp::StageRole::kDrafter);
    EXPECT_EQ(dft.name, "dflash2");
    EXPECT_EQ(dft.layers.size(), 5U);
    ASSERT_EQ(tgt.taps.size(), 5U);
    const std::array<std::uint32_t, 5> want_layers{1, 13, 25, 37, 49};
    for (std::size_t i = 0; i < 5U; ++i) {
      EXPECT_EQ(tgt.taps[i].point, sp::TapPoint::kLayerOut);
      EXPECT_EQ(tgt.taps[i].layer, want_layers[i]);
    }
  }
  if (tested == 0) GTEST_SKIP() << "no Muse 1.5 DFlash-2 checkpoints staged";
}

}  // namespace
