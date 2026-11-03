// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "support/vision_encoder.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <set>
#include <string_view>
#include <vector>

namespace llmp::model {
namespace {

TEST(VisionEncoderTest, ParseVisionEncoderConfigRecognizesAllMultimodalFamilies) {
  // 1. Qwen3-VL
  const std::string_view qwen_json = R"({
    "model_type": "qwen3_5",
    "vision_config": {
      "model_type": "qwen3_5_vision",
      "depth": 27,
      "hidden_size": 1152,
      "intermediate_size": 4304,
      "num_heads": 16,
      "patch_size": 16,
      "spatial_merge_size": 2,
      "temporal_patch_size": 2,
      "out_hidden_size": 4096,
      "mrope_section": [24, 20, 20]
    }
  })";
  auto qwen_cfg = ParseVisionEncoderConfig(qwen_json);
  ASSERT_TRUE(qwen_cfg.has_value()) << qwen_cfg.error();
  EXPECT_EQ(qwen_cfg->family, VisionFamily::kQwen3Vl);
  EXPECT_EQ(qwen_cfg->depth, 27U);
  EXPECT_EQ(qwen_cfg->hidden_size, 1152U);
  EXPECT_EQ(qwen_cfg->intermediate_size, 4304U);
  EXPECT_EQ(qwen_cfg->num_heads, 16U);
  EXPECT_EQ(qwen_cfg->patch_size, 16U);
  EXPECT_EQ(qwen_cfg->spatial_merge_size, 2U);
  EXPECT_EQ(qwen_cfg->out_hidden_size, 4096U);
  const std::vector<std::uint32_t> expected_mrope = {24, 20, 20};
  EXPECT_EQ(qwen_cfg->mrope_sections, expected_mrope);

  // 2. Qwen3-Omni (thinker_config.vision_config)
  const std::string_view omni_json = R"({
    "model_type": "qwen3_omni_moe",
    "thinker_config": {
      "vision_config": {
        "model_type": "qwen3_omni_moe_vision_encoder",
        "depth": 27,
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "num_heads": 16,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "deepstack_visual_indexes": [8, 16, 24]
      }
    }
  })";
  auto omni_cfg = ParseVisionEncoderConfig(omni_json);
  ASSERT_TRUE(omni_cfg.has_value()) << omni_cfg.error();
  EXPECT_EQ(omni_cfg->family, VisionFamily::kQwen3Vl);
  const std::vector<std::uint32_t> expected_tap = {8, 16, 24};
  EXPECT_EQ(omni_cfg->deepstack_visual_indexes, expected_tap);

  // 3. Gemma 4 Vision
  const std::string_view gemma4_json = R"({
    "model_type": "embedding_gemma2",
    "vision_config": {
      "model_type": "gemma4_vision",
      "num_hidden_layers": 16,
      "hidden_size": 768,
      "intermediate_size": 3072,
      "num_attention_heads": 12,
      "patch_size": 16,
      "pooling_kernel_size": 3,
      "default_output_length": 280
    }
  })";
  auto gemma4_cfg = ParseVisionEncoderConfig(gemma4_json);
  ASSERT_TRUE(gemma4_cfg.has_value()) << gemma4_cfg.error();
  EXPECT_EQ(gemma4_cfg->family, VisionFamily::kGemma4Vision);
  EXPECT_EQ(gemma4_cfg->depth, 16U);
  EXPECT_EQ(gemma4_cfg->pooling_kernel_size, 3U);
  EXPECT_EQ(gemma4_cfg->default_output_length, 280U);

  // 4. SigLIP / Gemma 3
  const std::string_view siglip_json = R"({
    "model_type": "gemma3",
    "vision_config": {
      "model_type": "siglip_vision_model",
      "num_hidden_layers": 27,
      "hidden_size": 1152,
      "intermediate_size": 4304,
      "num_attention_heads": 16,
      "patch_size": 14,
      "image_size": 896
    }
  })";
  auto siglip_cfg = ParseVisionEncoderConfig(siglip_json);
  ASSERT_TRUE(siglip_cfg.has_value()) << siglip_cfg.error();
  EXPECT_EQ(siglip_cfg->family, VisionFamily::kSigLip);
  EXPECT_EQ(siglip_cfg->patch_size, 14U);
  EXPECT_EQ(siglip_cfg->image_size, 896U);

  // 5. Llama 4 Scout
  const std::string_view llama4_json = R"({
    "model_type": "llama4",
    "vision_config": {
      "model_type": "llama4_vision_model",
      "num_hidden_layers": 34,
      "hidden_size": 1408,
      "intermediate_size": 5632,
      "num_attention_heads": 16,
      "patch_size": 14,
      "pixel_shuffle_ratio": 0.5,
      "vision_output_dim": 4096
    }
  })";
  auto llama4_cfg = ParseVisionEncoderConfig(llama4_json);
  ASSERT_TRUE(llama4_cfg.has_value()) << llama4_cfg.error();
  EXPECT_EQ(llama4_cfg->family, VisionFamily::kLlama4Vision);
  EXPECT_EQ(llama4_cfg->depth, 34U);
  EXPECT_FLOAT_EQ(llama4_cfg->pixel_shuffle_ratio, 0.5f);
  EXPECT_EQ(llama4_cfg->out_hidden_size, 4096U);

  // 6. Pixtral
  const std::string_view pixtral_json = R"({
    "model_type": "mistral3",
    "vision_config": {
      "model_type": "pixtral",
      "num_hidden_layers": 24,
      "hidden_size": 1024,
      "intermediate_size": 4096,
      "num_attention_heads": 16,
      "patch_size": 14,
      "image_size": 1540
    }
  })";
  auto pixtral_cfg = ParseVisionEncoderConfig(pixtral_json);
  ASSERT_TRUE(pixtral_cfg.has_value()) << pixtral_cfg.error();
  EXPECT_EQ(pixtral_cfg->family, VisionFamily::kPixtral);
  EXPECT_EQ(pixtral_cfg->depth, 24U);

  // 7. GLM / GLM5
  const std::string_view glm_json = R"({
    "model_type": "glm5_next",
    "vision_config": {
      "model_type": "glm5_next_vision",
      "depth": 24,
      "hidden_size": 1024,
      "intermediate_size": 4096,
      "num_heads": 16,
      "patch_size": 14,
      "spatial_merge_size": 2,
      "swiglu_limit": 10.0
    }
  })";
  auto glm_cfg = ParseVisionEncoderConfig(glm_json);
  ASSERT_TRUE(glm_cfg.has_value()) << glm_cfg.error();
  EXPECT_EQ(glm_cfg->family, VisionFamily::kGlm4vVision);
  EXPECT_FLOAT_EQ(glm_cfg->swiglu_limit, 10.0f);

  // 8. DeepSeek V4 / V4.1
  const std::string_view deepseek_json = R"({
    "model_type": "deepseek_v41",
    "vision_config": {
      "model_type": "deepseek_v41_vision",
      "num_hidden_layers": 32,
      "hidden_size": 1024,
      "intermediate_size": 2816,
      "num_attention_heads": 16,
      "patch_size": 14,
      "downsample_ratio": 3,
      "max_image_tokens": 1024
    }
  })";
  auto deepseek_cfg = ParseVisionEncoderConfig(deepseek_json);
  ASSERT_TRUE(deepseek_cfg.has_value()) << deepseek_cfg.error();
  EXPECT_EQ(deepseek_cfg->family, VisionFamily::kDeepSeekOcr2);
  EXPECT_EQ(deepseek_cfg->downsample_ratio, 3U);
  EXPECT_EQ(deepseek_cfg->max_tokens, 1024U);
}

TEST(VisionEncoderTest, ComputeVisionPatchGridCalculatesExactGrids) {
  // Qwen3-VL: patch_size=16, spatial_merge=2
  VisionEncoderConfig qwen_cfg;
  qwen_cfg.family = VisionFamily::kQwen3Vl;
  qwen_cfg.patch_size = 16;
  qwen_cfg.spatial_merge_size = 2;

  auto grid_qwen = ComputeVisionPatchGrid(qwen_cfg, 640, 480);
  EXPECT_EQ(grid_qwen.patch_width, 40U);
  EXPECT_EQ(grid_qwen.patch_height, 30U);
  EXPECT_EQ(grid_qwen.raw_patches, 1200U);
  EXPECT_EQ(grid_qwen.merged_width, 20U);
  EXPECT_EQ(grid_qwen.merged_height, 15U);
  EXPECT_EQ(grid_qwen.token_count, 300U);

  // Odd dimensions rounded up to spatial_merge multiple
  auto grid_odd = ComputeVisionPatchGrid(qwen_cfg, 50, 50);
  EXPECT_EQ(grid_odd.patch_width, 4U);   // ceil(50/16)=4, multiple of 2
  EXPECT_EQ(grid_odd.patch_height, 4U);  // ceil(50/16)=4, multiple of 2
  EXPECT_EQ(grid_odd.merged_width, 2U);
  EXPECT_EQ(grid_odd.merged_height, 2U);
  EXPECT_EQ(grid_odd.token_count, 4U);

  // Gemma 4 with fixed output length
  VisionEncoderConfig gemma_cfg;
  gemma_cfg.family = VisionFamily::kGemma4Vision;
  gemma_cfg.patch_size = 16;
  gemma_cfg.pooling_kernel_size = 3;
  gemma_cfg.default_output_length = 280;

  auto grid_gemma = ComputeVisionPatchGrid(gemma_cfg, 896, 896);
  EXPECT_EQ(grid_gemma.token_count, 280U);

  // DeepSeek with downsample ratio 3
  VisionEncoderConfig ds_cfg;
  ds_cfg.family = VisionFamily::kDeepSeekOcr2;
  ds_cfg.patch_size = 14;
  ds_cfg.downsample_ratio = 3;
  ds_cfg.max_tokens = 500;

  auto grid_ds = ComputeVisionPatchGrid(ds_cfg, 840, 840);
  // 840 / 14 = 60 patches. Downsampled by 3 -> 20x20 = 400 tokens
  EXPECT_EQ(grid_ds.patch_width, 60U);
  EXPECT_EQ(grid_ds.patch_height, 60U);
  EXPECT_EQ(grid_ds.merged_width, 20U);
  EXPECT_EQ(grid_ds.merged_height, 20U);
  EXPECT_EQ(grid_ds.token_count, 400U);

  // Pixtral: row-break token at the end of each row except the last, plus 1 image-end token
  VisionEncoderConfig pixtral_cfg;
  pixtral_cfg.family = VisionFamily::kPixtral;
  pixtral_cfg.patch_size = 14;
  pixtral_cfg.spatial_merge_size = 1;

  auto grid_pix = ComputeVisionPatchGrid(pixtral_cfg, 140, 70);
  // 10 cols x 5 rows -> 50 patch tokens + 4 row-break tokens + 1 image-end token = 55 tokens
  EXPECT_EQ(grid_pix.patch_width, 10U);
  EXPECT_EQ(grid_pix.patch_height, 5U);
  EXPECT_EQ(grid_pix.row_break_tokens, 4U);
  EXPECT_EQ(grid_pix.image_end_tokens, 1U);
  EXPECT_EQ(grid_pix.token_count, 55U);
}

TEST(VisionEncoderTest, ComputeVideoTimestampedGridCalculatesVideoTokensAndTimestamps) {
  VisionEncoderConfig cfg;
  cfg.family = VisionFamily::kQwen3Vl;
  cfg.patch_size = 16;
  cfg.spatial_merge_size = 2;
  cfg.temporal_patch_size = 2;

  // 10 second video sampled at 2 fps -> 20 frames
  auto vgrid = ComputeVideoTimestampedGrid(cfg, 640, 480, 10.0, 2.0);
  EXPECT_EQ(vgrid.frame_count, 20U);
  EXPECT_DOUBLE_EQ(vgrid.duration_s, 10.0);
  EXPECT_DOUBLE_EQ(vgrid.sample_fps, 2.0);

  // Each frame produces 300 visual tokens. Temporal patch size 2 groups 20 frames into 10 temporal
  // frames.
  EXPECT_EQ(vgrid.frame_grid.token_count, 300U);
  EXPECT_EQ(vgrid.total_visual_tokens, 10U * 300U);

  ASSERT_EQ(vgrid.frame_timestamps_s.size(), 20U);
  EXPECT_DOUBLE_EQ(vgrid.frame_timestamps_s[0], 0.0);
  EXPECT_DOUBLE_EQ(vgrid.frame_timestamps_s[1], 0.5);
  EXPECT_DOUBLE_EQ(vgrid.frame_timestamps_s[19], 9.5);
}

TEST(VisionEncoderTest, ExtractImagePatches2x2ExtractsAccuratePatches) {
  // 1 channel, 4x4 image, patch_size=2 -> 2x2 = 4 patches
  const std::uint32_t width = 4;
  const std::uint32_t height = 4;
  const std::uint32_t channels = 1;
  const std::uint32_t patch_size = 2;

  std::vector<float> img(16);
  for (std::size_t i = 0; i < 16; ++i) {
    img[i] = static_cast<float>(i);
  }

  auto patches = ExtractImagePatches2x2(img, channels, width, height, patch_size);
  ASSERT_EQ(patches.size(), 16U);

  // Patch 0 (top-left 2x2): rows 0-1, cols 0-1: {0, 1, 4, 5}
  EXPECT_FLOAT_EQ(patches[0], 0.0f);
  EXPECT_FLOAT_EQ(patches[1], 1.0f);
  EXPECT_FLOAT_EQ(patches[2], 4.0f);
  EXPECT_FLOAT_EQ(patches[3], 5.0f);

  // Patch 1 (top-right 2x2): rows 0-1, cols 2-3: {2, 3, 6, 7}
  EXPECT_FLOAT_EQ(patches[4], 2.0f);
  EXPECT_FLOAT_EQ(patches[5], 3.0f);
  EXPECT_FLOAT_EQ(patches[6], 6.0f);
  EXPECT_FLOAT_EQ(patches[7], 7.0f);

  // Patch 2 (bottom-left 2x2): rows 2-3, cols 0-1: {8, 9, 12, 13}
  EXPECT_FLOAT_EQ(patches[8], 8.0f);
  EXPECT_FLOAT_EQ(patches[9], 9.0f);
  EXPECT_FLOAT_EQ(patches[10], 12.0f);
  EXPECT_FLOAT_EQ(patches[11], 13.0f);

  // Patch 3 (bottom-right 2x2): rows 2-3, cols 2-3: {10, 11, 14, 15}
  EXPECT_FLOAT_EQ(patches[12], 10.0f);
  EXPECT_FLOAT_EQ(patches[13], 11.0f);
  EXPECT_FLOAT_EQ(patches[14], 14.0f);
  EXPECT_FLOAT_EQ(patches[15], 15.0f);
}

TEST(VisionEncoderTest, SpatialMerge2x2Concatenates4TokensAccurately) {
  // 2x2 patch grid, each patch has hidden_size = 2
  const std::uint32_t patch_w = 2;
  const std::uint32_t patch_h = 2;
  const std::uint32_t hidden_size = 2;

  std::vector<float> raw_tokens = {
      10.0f, 11.0f,  // (0, 0)
      20.0f, 21.0f,  // (0, 1)
      30.0f, 31.0f,  // (1, 0)
      40.0f, 41.0f,  // (1, 1)
  };

  auto merged = SpatialMerge2x2(raw_tokens, patch_w, patch_h, hidden_size);
  ASSERT_EQ(merged.size(), 8U);  // 1 merged token of length 4 * 2 = 8

  const std::vector<float> expected = {
      10.0f, 11.0f, 20.0f, 21.0f, 30.0f, 31.0f, 40.0f, 41.0f,
  };
  EXPECT_EQ(merged, expected);
}

TEST(VisionEncoderTest, BuildInterleavedMRoPE3DAndPositionsProduceExactTracks) {
  ImagePatchGrid grid{
      .orig_width = 64,
      .orig_height = 64,
      .patch_width = 4,
      .patch_height = 4,
      .raw_patches = 16,
      .merged_width = 2,
      .merged_height = 2,
      .token_count = 4,
  };

  const std::vector<std::uint32_t> sections = {24, 20, 20};
  const std::uint32_t temporal_id = 7;

  // 1. Interleaved MRoPE3D: d % 3 == 0 -> t, d % 3 == 1 -> h, d % 3 == 2 -> w
  auto interleaved = BuildInterleavedMRoPE3D(grid, sections, temporal_id, /*start_position=*/10);
  ASSERT_EQ(interleaved.size(), 4U * 64U);

  // Check token 0 (row 0, col 0): t=17, h=10, w=10
  for (std::size_t d = 0; d < 60; ++d) {
    const std::uint32_t expected = (d % 3 == 0) ? 17U : 10U;
    EXPECT_EQ(interleaved[d], expected) << "d=" << d;
  }
  // Remaining 4 temporal slots after h/w sections (20 each) are exhausted:
  for (std::size_t d = 60; d < 64; ++d) {
    EXPECT_EQ(interleaved[d], 17U) << "d=" << d;
  }

  // Check token 1 (row 0, col 1) -> offset 1 * 64 = 64: t=17, h=10, w=11
  const std::size_t t1_offset = 1 * 64;
  for (std::size_t d = 0; d < 60; ++d) {
    const std::uint32_t expected = (d % 3 == 0) ? 17U : ((d % 3 == 1) ? 10U : 11U);
    EXPECT_EQ(interleaved[t1_offset + d], expected) << "d=" << d;
  }

  // Check token 3 (row 1, col 1) -> offset 3 * 64 = 192: t=17, h=11, w=11
  const std::size_t t3_offset = 3 * 64;
  for (std::size_t d = 0; d < 60; ++d) {
    const std::uint32_t expected = (d % 3 == 0) ? 17U : 11U;
    EXPECT_EQ(interleaved[t3_offset + d], expected) << "d=" << d;
  }

  // 2. Sectioned MRoPE3D: contiguous [t_sec, h_sec, w_sec]
  auto sectioned = BuildSectionedMRoPE3D(grid, sections, temporal_id, /*start_position=*/0);
  ASSERT_EQ(sectioned.size(), 4U * 64U);
  for (std::size_t d = 0; d < 24; ++d) EXPECT_EQ(sectioned[d], 7U);
  for (std::size_t d = 24; d < 44; ++d) EXPECT_EQ(sectioned[d], 0U);
  for (std::size_t d = 44; d < 64; ++d) EXPECT_EQ(sectioned[d], 0U);
  for (std::size_t d = 0; d < 24; ++d) EXPECT_EQ(sectioned[t3_offset + d], 7U);
  for (std::size_t d = 24; d < 44; ++d) EXPECT_EQ(sectioned[t3_offset + d], 1U);
  for (std::size_t d = 44; d < 64; ++d) EXPECT_EQ(sectioned[t3_offset + d], 1U);

  // 3. Check standard 3-track output with start_position offset
  auto positions = BuildQwenMRopePositions(grid, temporal_id, /*start_position=*/5);
  ASSERT_EQ(positions.size(), 3U * 4U);

  // Track 0 (temporal): all 5 + 7 = 12
  for (std::size_t i = 0; i < 4; ++i) EXPECT_EQ(positions[0 * 4 + i], 12U);
  // Track 1 (height): {5, 5, 6, 6}
  EXPECT_EQ(positions[1 * 4 + 0], 5U);
  EXPECT_EQ(positions[1 * 4 + 1], 5U);
  EXPECT_EQ(positions[1 * 4 + 2], 6U);
  EXPECT_EQ(positions[1 * 4 + 3], 6U);
  // Track 2 (width): {5, 6, 5, 6}
  EXPECT_EQ(positions[2 * 4 + 0], 5U);
  EXPECT_EQ(positions[2 * 4 + 1], 6U);
  EXPECT_EQ(positions[2 * 4 + 2], 5U);
  EXPECT_EQ(positions[2 * 4 + 3], 6U);
}

TEST(VisionEncoderTest, BuildGemmaBidirectionalSpanMaskCreatesSpanBidirectionalMask) {
  const std::size_t total_seq_len = 8;
  const std::vector<std::pair<std::size_t, std::size_t>> image_spans = {{2, 5}};  // tokens 2, 3, 4

  auto mask = BuildGemmaBidirectionalSpanMask(total_seq_len, image_spans, /*sliding_window=*/0);
  ASSERT_EQ(mask.size(), 64U);

  // Within image span [2, 5): tokens attend bidirectionally
  for (std::size_t i = 2; i < 5; ++i) {
    for (std::size_t j = 2; j < 5; ++j) {
      EXPECT_EQ(mask[i * total_seq_len + j], 1U) << "m[" << i << ", " << j << "] should be 1";
    }
  }

  // Tokens in image span cannot attend to subsequent tokens outside
  EXPECT_EQ(mask[3 * total_seq_len + 5], 0U);
  EXPECT_EQ(mask[4 * total_seq_len + 6], 0U);

  // Subsequent token (e.g. 6) can attend causally to all earlier tokens
  for (std::size_t j = 0; j <= 6; ++j) {
    EXPECT_EQ(mask[6 * total_seq_len + j], 1U);
  }

  // Strict sliding window: i - j < sliding_window allows sliding_window tokens [i - W + 1, i]
  auto sw_mask = BuildGemmaBidirectionalSpanMask(total_seq_len, image_spans, /*sliding_window=*/3);
  // For i = 6, dist = 6 - j < 3 -> j in {4, 5, 6} allowed, j <= 3 masked (0)
  EXPECT_EQ(sw_mask[6 * total_seq_len + 3], 0U);
  EXPECT_EQ(sw_mask[6 * total_seq_len + 4], 1U);
  EXPECT_EQ(sw_mask[6 * total_seq_len + 5], 1U);
  EXPECT_EQ(sw_mask[6 * total_seq_len + 6], 1U);
  // Within the same image span [2, 5), bidirectional attention overrides sliding window
  EXPECT_EQ(sw_mask[2 * total_seq_len + 4], 1U);
  EXPECT_EQ(sw_mask[4 * total_seq_len + 2], 1U);
}

TEST(VisionEncoderTest, PackDeepSeekNLayoutRowPairsProducesBijectivePermutation) {
  // Even height: 4 columns x 4 rows = 16 tokens
  const std::uint32_t pw = 4;
  const std::uint32_t ph = 4;

  auto n_order = PackDeepSeekNLayoutRowPairs(pw, ph);
  ASSERT_EQ(n_order.size(), 16U);

  // Verify bijectivity: all indices 0..15 must appear once
  std::set<std::size_t> seen(n_order.begin(), n_order.end());
  EXPECT_EQ(seen.size(), 16U);
  EXPECT_EQ(*seen.begin(), 0U);
  EXPECT_EQ(*seen.rbegin(), 15U);

  // Verify N-layout row-pair order:
  // First pair: (0, 0)->0, (1, 0)->4, (0, 1)->1, (1, 1)->5
  EXPECT_EQ(n_order[0], 0U);
  EXPECT_EQ(n_order[1], 4U);
  EXPECT_EQ(n_order[2], 1U);
  EXPECT_EQ(n_order[3], 5U);

  // Odd height: 3 rows x 4 columns = 12 tokens
  auto n_order_odd = PackDeepSeekNLayoutRowPairs(4, 3);
  ASSERT_EQ(n_order_odd.size(), 12U);
  std::set<std::size_t> seen_odd(n_order_odd.begin(), n_order_odd.end());
  EXPECT_EQ(seen_odd.size(), 12U);
}

TEST(VisionEncoderTest, InspectVisionCheckpointRecognizesRealArchivedCheckpoints) {
  const std::string vision_checkpoints[] = {
      "/mnt/llm/checkpoints/hf/Cloudflare/clef-flash@17f0b0ad64efb65d273590632833508766b2aae6",
      "/mnt/llm/checkpoints/hf/Cloudflare/clef-omni@0db1cd2607d76a7bdb2a382f659e7b313079f84b",
      "/mnt/llm/checkpoints/hf/google/embeddinggemma-2@914f7f89142e33e77833254d9c9b90c3cef7303b",
      "/mnt/llm/checkpoints/hf/nvidia/"
      "Llama-4-Scout-17B-16E-Instruct-NVFP4@9417590c9bc99b359f3ac66d1346ecd54249888e",
  };

  for (const auto& cp : vision_checkpoints) {
    ASSERT_TRUE(std::filesystem::exists(cp)) << "Missing checkpoint: " << cp;
    auto res = InspectVisionCheckpoint(cp);
    ASSERT_TRUE(res.has_value()) << "Inspect failed for: " << cp << " error: " << res.error();
    EXPECT_TRUE(*res) << "Expected vision checkpoint for: " << cp;
  }

  // Non-vision checkpoint check
  const std::string text_only =
      "/mnt/llm/checkpoints/hf/google/gemma-2-27b-it@aaf20e6b9f4c0fcf043f6fb2a2068419086d77b0";
  ASSERT_TRUE(std::filesystem::exists(text_only)) << "Missing checkpoint: " << text_only;
  auto res = InspectVisionCheckpoint(text_only);
  ASSERT_TRUE(res.has_value());
  EXPECT_FALSE(*res) << "Expected false for text-only checkpoint: " << text_only;
}

TEST(VisionEncoderTest, RealCheckpointGemma4VisionLayerAndAdapterGraphMatchesPyTorchReference) {
  const std::string safetensors_path =
      "/mnt/llm/checkpoints/hf/google/"
      "gemma-4-E2B-it@3e22461f65e89153144f8adb70e3b8c2cc9845a7/model.safetensors";
  ASSERT_TRUE(std::filesystem::exists(safetensors_path))
      << "Missing checkpoint: " << safetensors_path;

  auto weights = LoadGemma4VisionSafetensors(safetensors_path, /*layer_index=*/0);
  ASSERT_TRUE(weights.has_value()) << weights.error();

  constexpr std::uint32_t kNumPatches = 4;
  constexpr std::uint32_t kPatchDim = 768;
  std::vector<float> patches(kNumPatches * kPatchDim, 0.0f);
  for (std::uint32_t p = 0; p < kNumPatches; ++p) {
    for (std::uint32_t d = 0; d < kPatchDim; ++d) {
      patches[p * kPatchDim + d] =
          static_cast<float>(0.05 * std::sin(0.01 * static_cast<double>(p * kPatchDim + d) + 0.3));
    }
  }
  const std::vector<float> pos_y = {0.0f, 0.0f, 1.0f, 1.0f};
  const std::vector<float> pos_x = {0.0f, 1.0f, 0.0f, 1.0f};

  auto exec_res =
      ExecuteGemma4VisionLayerAndAdapterGraph(*weights, patches, pos_y, pos_x, kNumPatches);
  ASSERT_TRUE(exec_res.has_value()) << exec_res.error();
  ASSERT_EQ(exec_res->layer_output.size(), kNumPatches * 768U);
  ASSERT_EQ(exec_res->projected_output.size(), kNumPatches * 1536U);

  // Golden reference values computed from the real Gemma-4-E2B-it BF16 safetensors weights.
  constexpr float kExpectedLayerOut0[8] = {
      1.5485339f,  -0.4014010f, 0.9098554f, 0.0488741f,
      -0.4125856f, -0.0453094f, 0.0840583f, 0.0242585f,
  };
  constexpr float kExpectedProjOut0[8] = {
      1.8414950f,  0.9314242f, 0.8486619f, 3.1558980f,
      -1.3608240f, 0.1337377f, 0.7079813f, -1.2881111f,
  };
  constexpr float kExpectedProjOut3[8] = {
      1.5405706f,  1.6444181f,  1.0608292f, 4.0593307f,
      -1.6885607f, -0.1216388f, 0.9013434f, -0.8752666f,
  };

  for (std::size_t i = 0; i < 8; ++i) {
    EXPECT_NEAR(exec_res->layer_output[i], kExpectedLayerOut0[i], 1e-4f)
        << "layer_output[0][" << i << "]";
    EXPECT_NEAR(exec_res->projected_output[i], kExpectedProjOut0[i], 1e-4f)
        << "projected_output[0][" << i << "]";
    EXPECT_NEAR(exec_res->projected_output[3 * 1536 + i], kExpectedProjOut3[i], 1e-4f)
        << "projected_output[3][" << i << "]";
  }
}

}  // namespace
}  // namespace llmp::model
