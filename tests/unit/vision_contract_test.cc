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

TEST(VisionContract, PartialMergeCellsKeepPatchResolution) {
  rt::VisionContract contract{};
  contract.input = {.pad = llmp::chat::ResizePad::kNone,
                    .align = 42,
                    .min_pixels = 295936,
                    .max_pixels = 1024 * 42 * 42};
  contract.rows = 1024;
  contract.row_end_merge = 3;
  auto input = rt::ImageFit(contract, 680, 680, contract.input.max_pixels);
  auto fit = llmp::chat::FitSizeOf(680, 680, input);
  ASSERT_TRUE(fit);
  EXPECT_EQ(fit->width, 686U);
  EXPECT_EQ(fit->height, 686U);
}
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

TEST(VisionContract, VideoQualificationIsBoundToRecipeAndArtifact) {
  auto utf8 = [](std::string_view s) {
    std::vector<std::int64_t> out;
    out.reserve(s.size());
    for (char c : s) out.push_back(static_cast<unsigned char>(c));
    return out;
  };
  auto make_input = [&](std::vector<sp::Param> extra) {
    sp::ComponentRef c{.kind = "image.input",
                       .version = 1,
                       .params = {{"width", std::int64_t{512}},
                                  {"height", std::int64_t{512}},
                                  {"mean_r", 0.5},
                                  {"mean_g", 0.5},
                                  {"mean_b", 0.5},
                                  {"std_r", 0.5},
                                  {"std_g", 0.5},
                                  {"std_b", 0.5},
                                  {"filter", std::string("bicubic")},
                                  {"pad", std::string("ceil")},
                                  {"align", std::int64_t{32}},
                                  {"max_pixels", std::int64_t{2304LL * 32 * 32}},
                                  {"media_begin", utf8("<|vision_start|>")},
                                  {"media_end", utf8("<|vision_end|>")}}};
    for (auto& p : extra) c.params.push_back(std::move(p));
    return c;
  };
  // Paired qwen3vl_merger stage: only qwen38-vision at width 5120 is qualified;
  // clef-vision (also 5120-wide qwen3vl_merger) must stay refused.
  sp::Stage qwen_stage{.name = "vision", .role = sp::StageRole::kEncoder};
  sp::ComponentRef paired_conv{.kind = "conv.spatial",
                               .version = 1,
                               .params = {{"in_channels", std::int64_t{3}},
                                          {"out_channels", std::int64_t{1152}},
                                          {"kernel", std::int64_t{16}},
                                          {"stride", std::int64_t{16}},
                                          {"paired", true}}};
  qwen_stage.layers.push_back(
      {.components = {make_input({{"span_layers", std::string("none")}}), paired_conv}});
  constexpr std::string_view kQwen38Vision =
      "2d0e830e04c48163559b8e3a37a3082647446a25a4f026fa05ad5d81c91bb5ad";
  constexpr std::string_view kClefVision =
      "380927d7153bdacc93ff5903fadd6c9cecc6e03af322f1627258ec8e204a3dbc";
  auto qwen_ok = rt::VisionContractOf(qwen_stage, kQwen38Vision, 2304, 5120);
  ASSERT_TRUE(qwen_ok) << qwen_ok.error();
  EXPECT_TRUE(qwen_ok->video.qualified);
  auto clef_refused = rt::VisionContractOf(qwen_stage, kClefVision, 2304, 5120);
  ASSERT_TRUE(clef_refused) << clef_refused.error();
  EXPECT_FALSE(clef_refused->video.qualified);
  // Wrong width for qwen38-vision stays refused.
  auto qwen_wrong_w = rt::VisionContractOf(qwen_stage, kQwen38Vision, 2304, 2816);
  ASSERT_TRUE(qwen_wrong_w) << qwen_wrong_w.error();
  EXPECT_FALSE(qwen_wrong_w->video.qualified);

  // Gemma 4 mmss stage: width 2816 qualified, width 5120 and 5376 refused.
  sp::Stage gemma_stage{.name = "vision", .role = sp::StageRole::kEncoder};
  gemma_stage.layers.push_back({.components = {make_input({{"video_frames", std::int64_t{32}},
                                                           {"video_cells", std::int64_t{70}},
                                                           {"video_text", std::string("mmss")}})}});
  auto g26 = rt::VisionContractOf(gemma_stage, "any-gemma26", 280, 2816);
  ASSERT_TRUE(g26) << g26.error();
  EXPECT_TRUE(g26->video.qualified);
  auto g31 = rt::VisionContractOf(gemma_stage, "any-gemma31", 280, 5376);
  ASSERT_TRUE(g31) << g31.error();
  EXPECT_FALSE(g31->video.qualified);
  auto g_wrong = rt::VisionContractOf(gemma_stage, kQwen38Vision, 280, 5120);
  ASSERT_TRUE(g_wrong) << g_wrong.error();
  EXPECT_FALSE(g_wrong->video.qualified);
}

TEST(VisionContract, PixtralContractHasEmptyBeginAndRowBreakRows) {
  auto contract = ContractOf(
      "/mnt/llm/checkpoints/hf/unsloth/Mistral-Small-4-119B-2603-GGUF@"
      "bd93c721735aa32c035c0f19e738cb3371fd56ff/mmproj-BF16.gguf",
      2047, 4096);
  ASSERT_TRUE(contract) << contract.error();
  EXPECT_TRUE(contract->begin.empty());
  EXPECT_EQ(contract->end, "[IMG_END]");
  EXPECT_EQ(contract->spans, rt::VisionSpans::kNone);
  // 448x336 -> 16x12 cells + 11 IMG_BREAK = 203 rows.
  auto rows = rt::EncoderRowsOf(*contract, 448, 336);
  ASSERT_TRUE(rows) << rows.error();
  EXPECT_EQ(*rows, 203U);
  // 280x560 -> 10x20 cells + 19 IMG_BREAK = 219 rows.
  auto tall = rt::EncoderRowsOf(*contract, 280, 560);
  ASSERT_TRUE(tall) << tall.error();
  EXPECT_EQ(*tall, 219U);
}

TEST(VisionContract, Llama4ContractTilesImagesWithLlavaUhd) {
  auto contract = ContractOf(
      "/mnt/llm/checkpoints/hf/unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF@"
      "72a6853f56a66dc13a3a4b6bdc9cf7ee4c364b47/mmproj-BF16.gguf",
      144, 5120);
  ASSERT_TRUE(contract) << contract.error();
  EXPECT_EQ(contract->begin, "<|image_start|>");
  EXPECT_EQ(contract->end, "<|image_end|>");
  EXPECT_EQ(contract->spans, rt::VisionSpans::kNone);
  EXPECT_EQ(contract->input.max_tiles_per_side, 3U);
  // <= 336x336: 1 tile (144 rows).
  auto small = rt::EncoderRowsOf(*contract, 300, 300);
  ASSERT_TRUE(small) << small.error();
  EXPECT_EQ(*small, 144U);
  // 672x336: 2x1 tiles + overview = 3 tiles (432 rows).
  auto wide = rt::EncoderRowsOf(*contract, 672, 336);
  ASSERT_TRUE(wide) << wide.error();
  EXPECT_EQ(*wide, 432U);
  // 1000x1000: 3x3 tiles + overview = 10 tiles (1440 rows).
  auto big = rt::EncoderRowsOf(*contract, 1000, 1000);
  ASSERT_TRUE(big) << big.error();
  EXPECT_EQ(*big, 1440U);

  // DecodeOptionsOf disables reduced JPEG decode for tiled towers so
  // PlanChatImages and FitTiles agree on full-resolution decode bounds.
  rt::VisionContract reduced_tiled = *contract;
  reduced_tiled.reduced_decode = true;
  const auto opts = rt::DecodeOptionsOf(reduced_tiled, 900, 500, 0);
  EXPECT_EQ(opts.least_width, 0U);
  EXPECT_EQ(opts.least_height, 0U);

  // PlanTiles edge cases: max_tiles_per_side <= 1 is single-tile; sides past
  // 65536 are refused cleanly without overflow.
  llmp::chat::ImageInputSpec one_tile = contract->input;
  one_tile.max_tiles_per_side = 1;
  auto single = llmp::chat::PlanTiles(900, 500, one_tile);
  ASSERT_TRUE(single) << single.error();
  EXPECT_EQ(single->tile_count, 1U);
  EXPECT_EQ(single->grid_x, 0U);
  EXPECT_EQ(single->grid_y, 0U);
  EXPECT_FALSE(llmp::chat::PlanTiles(70000, 500, contract->input).has_value());
  EXPECT_FALSE(llmp::chat::PlanTiles(500, 70000, contract->input).has_value());
}

TEST(VisionContract, Inkling2VisionContractDynamicGeometryAndWraps) {
  const auto utf8 = [](std::string_view s) {
    std::vector<std::int64_t> bytes;
    for (const char ch : s) bytes.push_back(static_cast<unsigned char>(ch));
    return bytes;
  };
  sp::Stage stage{.name = "vision", .role = sp::StageRole::kEncoder};
  stage.stream.width = 3;
  sp::ComponentRef input{.kind = "image.input",
                         .version = 1,
                         .params = {{"width", std::int64_t{480}},
                                    {"height", std::int64_t{480}},
                                    {"mean_r", 0.5},
                                    {"mean_g", 0.5},
                                    {"mean_b", 0.5},
                                    {"std_r", 0.5},
                                    {"std_g", 0.5},
                                    {"std_b", 0.5},
                                    {"filter", std::string("bicubic")},
                                    {"pad", std::string("none")},
                                    {"pad_r", std::int64_t{0}},
                                    {"pad_g", std::int64_t{0}},
                                    {"pad_b", std::int64_t{0}},
                                    {"media_begin", utf8("<|content_image|>")},
                                    {"media_end", utf8("<|end_message|>")},
                                    {"align", std::int64_t{40}},
                                    {"min_pixels", std::int64_t{40 * 40}},
                                    {"max_pixels", std::int64_t{4096LL * 40 * 40}},
                                    {"span_layers", std::string("none")}}};
  sp::ComponentRef conv{.kind = "conv.spatial",
                        .version = 1,
                        .params = {{"in_channels", std::int64_t{3}},
                                   {"out_channels", std::int64_t{1024}},
                                   {"kernel", std::int64_t{20}},
                                   {"stride", std::int64_t{20}},
                                   {"padding", std::int64_t{0}},
                                   {"flat_kernel", true},
                                   {"channel_last", true}},
                        .weights = {{.role = "kernel", .tensor = "k"}}};
  sp::ComponentRef merge{.kind = "merge.spatial",
                         .version = 1,
                         .params = {{"kernel", std::int64_t{2}}, {"order", std::string("row")}}};
  sp::ComponentRef proj{
      .kind = "projection.spatial",
      .version = 1,
      .params = {{"in_channels", std::int64_t{4096}}, {"out_channels", std::int64_t{2304}}}};
  stage.layers.push_back({.components = {input, conv, merge, proj}});
  auto contract = rt::VisionContractOf(stage, "inkling2-vision-fixture", 4096, 2304);
  ASSERT_TRUE(contract) << contract.error();
  contract->stage = std::make_shared<sp::ModelSpec>(
      sp::ModelSpec{.pipeline = sp::PipelineKind::kImage, .stages = {stage}});
  EXPECT_EQ(contract->begin, "<|content_image|>");
  EXPECT_EQ(contract->end, "<|end_message|>");
  EXPECT_EQ(contract->spans, rt::VisionSpans::kNone);
  EXPECT_EQ(contract->input.align, 40U);
  EXPECT_EQ(contract->input.min_pixels, 1600U);
  EXPECT_EQ(contract->input.max_pixels, 4096ULL * 1600ULL);
  EXPECT_EQ(contract->video.frames, 0U);
  // Causal image spans can cross chunk boundaries cleanly.
  EXPECT_FALSE(rt::MediaChunkRefusal(contract->spans, 64, 4096).has_value());

  struct Case {
    std::uint32_t w, h, gw, gh;
  };
  const std::array<Case, 5> cases{{
      {480, 480, 12, 12},
      {640, 480, 16, 12},
      {320, 720, 8, 18},
      {800, 480, 20, 12},
      {120, 80, 3, 2},
  }};
  for (const auto& c : cases) {
    auto grid = rt::EncoderGridOf(*contract, c.w, c.h);
    ASSERT_TRUE(grid) << grid.error();
    EXPECT_EQ(grid->width, c.gw);
    EXPECT_EQ(grid->height, c.gh);
    auto rows = rt::EncoderRowsOf(*contract, c.w, c.h);
    ASSERT_TRUE(rows) << rows.error();
    EXPECT_EQ(*rows, c.gw * c.gh);
  }
}

TEST(VisionContract, DeepStackEncoderGridAndAdmissionUseRowValues) {
  const auto utf8 = [](std::string_view s) {
    std::vector<std::int64_t> bytes;
    for (const char ch : s) bytes.push_back(static_cast<unsigned char>(ch));
    return bytes;
  };
  constexpr std::uint32_t kWidth = 2048;
  constexpr std::uint32_t kDeepStack = 3;
  constexpr std::uint32_t kTotalChannels = kWidth * (1 + kDeepStack);  // 8192
  sp::Stage stage{.name = "vision", .role = sp::StageRole::kEncoder};
  stage.stream.width = 3;
  sp::ComponentRef input{.kind = "image.input",
                         .version = 1,
                         .params = {{"width", std::int64_t{448}},
                                    {"height", std::int64_t{448}},
                                    {"mean_r", 0.5},
                                    {"mean_g", 0.5},
                                    {"mean_b", 0.5},
                                    {"std_r", 0.5},
                                    {"std_g", 0.5},
                                    {"std_b", 0.5},
                                    {"filter", std::string("bicubic")},
                                    {"pad", std::string("none")},
                                    {"pad_r", std::int64_t{0}},
                                    {"pad_g", std::int64_t{0}},
                                    {"pad_b", std::int64_t{0}},
                                    {"media_begin", utf8("<|vision_start|>")},
                                    {"media_end", utf8("<|vision_end|>")},
                                    {"align", std::int64_t{32}},
                                    {"min_pixels", std::int64_t{32 * 32}},
                                    {"max_pixels", std::int64_t{2048LL * 32 * 32}},
                                    {"span_layers", std::string("none")},
                                    {"deepstack_layers", std::vector<std::int64_t>{0, 1, 2}}}};
  sp::ComponentRef conv{.kind = "conv.spatial",
                        .version = 1,
                        .params = {{"in_channels", std::int64_t{3}},
                                   {"out_channels", std::int64_t{1024}},
                                   {"kernel", std::int64_t{16}},
                                   {"stride", std::int64_t{16}},
                                   {"padding", std::int64_t{0}},
                                   {"flat_kernel", true},
                                   {"channel_last", true}},
                        .weights = {{.role = "kernel", .tensor = "k"}}};
  sp::ComponentRef merge{.kind = "merge.spatial",
                         .version = 1,
                         .params = {{"kernel", std::int64_t{2}}, {"order", std::string("row")}}};
  // DeepStack encoder emits (1 + 3) * 2048 = 8192 channels per spatial cell.
  sp::ComponentRef proj{.kind = "projection.spatial",
                        .version = 1,
                        .params = {{"in_channels", std::int64_t{4096}},
                                   {"out_channels", std::int64_t{kTotalChannels}}}};
  stage.layers.push_back({.components = {input, conv, merge, proj}});
  auto contract = rt::VisionContractOf(stage, "clef-omni-deepstack-fixture", 2048, kWidth);
  ASSERT_TRUE(contract) << contract.error();
  contract->stage = std::make_shared<sp::ModelSpec>(
      sp::ModelSpec{.pipeline = sp::PipelineKind::kImage, .stages = {stage}});
  EXPECT_EQ(contract->width, kWidth);
  EXPECT_EQ(contract->deepstack_layers.size(), kDeepStack);
  EXPECT_EQ(contract->row_values(), kTotalChannels);

  // EncoderGridOf, EncoderRowsOf, and FrameGridOf must accept 8192 channels
  // (contract.row_values()) rather than rejecting against contract.width (2048).
  auto grid = rt::EncoderGridOf(*contract, 256, 192);
  ASSERT_TRUE(grid) << grid.error();
  EXPECT_EQ(grid->width, 8U);
  EXPECT_EQ(grid->height, 6U);
  auto rows = rt::EncoderRowsOf(*contract, 256, 192);
  ASSERT_TRUE(rows) << rows.error();
  EXPECT_EQ(*rows, 48U);
  auto frame_grid = rt::FrameGridOf(*contract, 256, 192);
  ASSERT_TRUE(frame_grid) << frame_grid.error();
  EXPECT_EQ(frame_grid->width, 8U);
  EXPECT_EQ(frame_grid->height, 6U);

  // Admission charge for encoded rows scales by contract.row_values(), not contract.width.
  const std::uint64_t plain_row_bytes = std::uint64_t{*rows} * contract->width * sizeof(float);
  const std::uint64_t full_row_bytes =
      std::uint64_t{*rows} * contract->row_values() * sizeof(float);
  EXPECT_EQ(full_row_bytes, plain_row_bytes * (1 + kDeepStack));
}

}  // namespace
