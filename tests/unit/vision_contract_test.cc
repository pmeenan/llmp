// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A vision LLM's contract on the CPU (slice P3b-1b): each image's merged
// grid from the encoder stage's shapes (EncoderGridOf: Qwen3.8-27B's
// archived qwen3vl_merger mmproj planned by the clip mapping, mtmd's grids;
// a fixed geometry, Gemma 3's, states none), and the media chunk rule a
// vision LLM's setup applies (MediaChunkRefusal: bidirectional rows fit one
// chunk, causal rows any chunk may split).

#include <gtest/gtest.h>

#include <expected>
#include <filesystem>
#include <format>
#include <memory>
#include <string>

#include "import/image_pipeline.h"
#include "import/reader.h"
#include "import/source_mapping.h"
#include "runtime/engine_vision.h"
#include "spec/mapping.h"
#include "spec/spec.h"

namespace {
namespace im = llmp::import;
namespace rt = llmp::runtime;
namespace sp = llmp::spec;

std::expected<rt::VisionContract, std::string> ContractOf(const std::filesystem::path& mmproj,
                                                          std::uint32_t rows, std::uint32_t width) {
  auto source = im::ReadCheckpoint(mmproj);
  if (!source) return std::unexpected(std::string(source.error().reason));
  const sp::Mapping* mapping = im::FindImportMapping(source->container, source->architecture);
  if (mapping == nullptr) return std::unexpected("no mapping");
  auto plan = im::PlanSpatialComponent(*source, *mapping);
  if (!plan) return std::unexpected(std::string(plan.error().reason));
  auto contract = rt::VisionContractOf(plan->spec.stages.front(), "fixture", rows, width);
  if (!contract) return std::unexpected(contract.error());
  sp::ModelSpec alone{.pipeline = sp::PipelineKind::kVideo, .stages = {plan->spec.stages.front()}};
  alone.stages.front().artifact = 0;
  sp::Canonicalize(alone);
  contract->stage = std::make_shared<const sp::ModelSpec>(alone);
  return contract;
}

TEST(VisionContract, Qwen3vlGridsAreTheMergedCells) {
  auto contract = ContractOf(
      "/mnt/llm/checkpoints/hf/ggml-org/Qwen3.8-27B-GGUF@"
      "71bc7b627595dc8a91039addd9c791ae548d6747/mmproj-Qwen3.8-27B-BF16.gguf",
      2304, 5120);
  ASSERT_TRUE(contract) << contract.error();
  EXPECT_EQ(contract->spans, rt::VisionSpans::kNone);
  struct Case {
    std::uint32_t width, height, grid_w, grid_h;
  };
  // mtmd's grids (llamacpp_mtmd_mrope's chunk layouts): shapes.png and
  // photo.jpg of the prompt, the tower gate's crops.
  for (const auto& c : {Case{448, 336, 14, 11}, Case{640, 480, 20, 15}, Case{288, 672, 9, 21},
                        Case{896, 480, 28, 15}, Case{448, 320, 14, 10}}) {
    SCOPED_TRACE(std::format("{} x {}", c.width, c.height));
    auto grid = rt::EncoderGridOf(*contract, c.width, c.height);
    ASSERT_TRUE(grid) << grid.error();
    EXPECT_EQ(grid->width, c.grid_w);
    EXPECT_EQ(grid->height, c.grid_h);
    auto rows = rt::EncoderRowsOf(*contract, c.width, c.height);
    ASSERT_TRUE(rows) << rows.error();
    EXPECT_EQ(*rows, c.grid_w * c.grid_h);
  }
  // A lowered pixel limit (an image's detail) fits a smaller grid.
  auto low = rt::EncoderGridOf(*contract, 640, 480, 8ULL * 32 * 32);
  ASSERT_TRUE(low) << low.error();
  EXPECT_LE(std::uint64_t{low->width} * low->height, 8U + 8U);
}

TEST(VisionContract, AFixedGeometryStatesNoGrid) {
  auto contract = ContractOf(
      "/mnt/llm/checkpoints/hf/ggml-org/gemma-3-4b-it-qat-GGUF@"
      "bbcac0d065076c47042838c0675c602411b0dd4c/mmproj-model-f16-4B.gguf",
      256, 2560);
  ASSERT_TRUE(contract) << contract.error();
  auto grid = rt::EncoderGridOf(*contract, 640, 480);
  ASSERT_TRUE(grid) << grid.error();
  EXPECT_EQ(grid->width, 0U);
  EXPECT_EQ(grid->height, 0U);
  auto rows = rt::EncoderRowsOf(*contract, 640, 480);
  ASSERT_TRUE(rows) << rows.error();
  EXPECT_EQ(*rows, 256U);
}

TEST(VisionContract, OnlyBidirectionalRowsMustFitOneChunk) {
  // A chunk of 4,064 rows, an image of up to 4,096 rows.
  EXPECT_FALSE(rt::MediaChunkRefusal(rt::VisionSpans::kNone, 4064, 4096));
  EXPECT_TRUE(rt::MediaChunkRefusal(rt::VisionSpans::kAll, 4064, 4096));
  EXPECT_TRUE(rt::MediaChunkRefusal(rt::VisionSpans::kWindowed, 4064, 4096));
  EXPECT_FALSE(rt::MediaChunkRefusal(rt::VisionSpans::kAll, 4096, 4096));
  EXPECT_FALSE(rt::MediaChunkRefusal(rt::VisionSpans::kWindowed, 1120, 1120));
}

}  // namespace
