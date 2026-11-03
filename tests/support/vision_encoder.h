// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Test-only vision encoder config inspection, scalar patch/position reference
// helpers, and raw safetensors loader for unit tests (D-009, D-107, D-128).

#ifndef LLMP_TESTS_SUPPORT_VISION_ENCODER_H_
#define LLMP_TESTS_SUPPORT_VISION_ENCODER_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "model/vision_encoder.h"

namespace llmp::model {

enum class VisionFamily : std::uint8_t {
  kQwen3Vl = 0,
  kGemma4Vision = 1,
  kSigLip = 2,
  kLlama4Vision = 3,
  kPixtral = 4,
  kGlm4vVision = 5,
  kDeepSeekOcr2 = 6,
};

struct VisionEncoderConfig {
  VisionFamily family = VisionFamily::kQwen3Vl;
  std::string model_type;
  std::uint32_t depth = 0;
  std::uint32_t hidden_size = 0;
  std::uint32_t intermediate_size = 0;
  std::uint32_t num_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t patch_size = 14;
  std::uint32_t in_channels = 3;
  std::uint32_t out_hidden_size = 0;
  std::uint32_t spatial_merge_size = 1;
  std::uint32_t temporal_patch_size = 2;
  std::uint32_t image_size = 0;
  std::vector<std::uint32_t> mrope_sections = {24, 20, 20};
  std::vector<std::uint32_t> deepstack_visual_indexes;
  std::uint32_t pooling_kernel_size = 0;
  std::uint32_t default_output_length = 0;
  float pixel_shuffle_ratio = 1.0f;
  std::uint32_t downsample_ratio = 1;
  std::uint32_t max_tokens = 0;
  float swiglu_limit = 0.0f;
};

struct ImagePatchGrid {
  std::uint32_t orig_width = 0;
  std::uint32_t orig_height = 0;
  std::uint32_t patch_width = 0;
  std::uint32_t patch_height = 0;
  std::uint32_t raw_patches = 0;
  std::uint32_t merged_width = 0;
  std::uint32_t merged_height = 0;
  std::uint32_t row_break_tokens = 0;
  std::uint32_t image_end_tokens = 0;
  std::uint32_t token_count = 0;
};

struct VideoTimestampedGrid {
  ImagePatchGrid frame_grid;
  std::uint32_t frame_count = 0;
  double duration_s = 0.0;
  double sample_fps = 2.0;
  std::uint32_t total_visual_tokens = 0;
  std::vector<double> frame_timestamps_s;
};

std::expected<VisionEncoderConfig, std::string> ParseVisionEncoderConfig(
    std::string_view config_json);

ImagePatchGrid ComputeVisionPatchGrid(const VisionEncoderConfig& cfg, std::uint32_t width,
                                      std::uint32_t height);

VideoTimestampedGrid ComputeVideoTimestampedGrid(const VisionEncoderConfig& cfg,
                                                 std::uint32_t width, std::uint32_t height,
                                                 double duration_s, double sample_fps = 2.0);

std::vector<float> ExtractImagePatches2x2(std::span<const float> image_chw, std::uint32_t channels,
                                          std::uint32_t width, std::uint32_t height,
                                          std::uint32_t patch_size);

std::vector<float> SpatialMerge2x2(std::span<const float> raw_patch_tokens, std::uint32_t patch_w,
                                   std::uint32_t patch_h, std::uint32_t hidden_size);

std::vector<std::uint32_t> BuildInterleavedMRoPE3D(const ImagePatchGrid& grid,
                                                   std::span<const std::uint32_t> mrope_sections,
                                                   std::uint32_t temporal_id = 0,
                                                   std::uint32_t start_position = 0);

std::vector<std::uint32_t> BuildSectionedMRoPE3D(const ImagePatchGrid& grid,
                                                 std::span<const std::uint32_t> mrope_sections,
                                                 std::uint32_t temporal_id = 0,
                                                 std::uint32_t start_position = 0);

std::vector<std::uint32_t> BuildQwenMRopePositions(const ImagePatchGrid& grid,
                                                   std::uint32_t temporal_id = 0,
                                                   std::uint32_t start_position = 0);

std::vector<std::uint8_t> BuildGemmaBidirectionalSpanMask(
    std::size_t total_seq_len, std::span<const std::pair<std::size_t, std::size_t>> image_spans,
    std::size_t sliding_window = 0);

std::vector<std::size_t> PackDeepSeekNLayoutRowPairs(std::uint32_t patch_w, std::uint32_t patch_h);

std::expected<bool, std::string> InspectVisionCheckpoint(const std::filesystem::path& dir);

std::expected<Gemma4VisionLayerWeights, std::string> LoadGemma4VisionSafetensors(
    std::string_view path, std::uint32_t layer_index = 0);

}  // namespace llmp::model

#endif  // LLMP_TESTS_SUPPORT_VISION_ENCODER_H_
