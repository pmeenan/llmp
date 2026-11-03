// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llmp::model {

// Supported multimodal vision encoder families.
enum class VisionFamily : std::uint8_t {
  kQwen3Vl = 0,
  kGemma4Vision = 1,
  kSigLip = 2,
  kLlama4Vision = 3,
  kPixtral = 4,
  kGlm4vVision = 5,
  kDeepSeekOcr2 = 6,
};

// Hyperparameters parsed from vision_config in config.json or GGUF metadata.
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

// Patch and token grid geometry for a single 2D image.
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

// Video grid geometry with sampled frames, temporal grouping, and timestamps.
struct VideoTimestampedGrid {
  ImagePatchGrid frame_grid;
  std::uint32_t frame_count = 0;
  double duration_s = 0.0;
  double sample_fps = 2.0;
  std::uint32_t total_visual_tokens = 0;
  std::vector<double> frame_timestamps_s;
};

// Parses vision configuration from HuggingFace config.json.
std::expected<VisionEncoderConfig, std::string> ParseVisionEncoderConfig(
    std::string_view config_json);

// Calculates 2D patch and output token grid dimensions for an image given its dimensions.
ImagePatchGrid ComputeVisionPatchGrid(const VisionEncoderConfig& cfg, std::uint32_t width,
                                      std::uint32_t height);

// Calculates video grid geometry, temporal token count, and frame timestamps.
VideoTimestampedGrid ComputeVideoTimestampedGrid(const VisionEncoderConfig& cfg,
                                                 std::uint32_t width, std::uint32_t height,
                                                 double duration_s, double sample_fps = 2.0);

// Extracts non-overlapping patches from a planar CHW image buffer into flattened patch vectors.
std::vector<float> ExtractImagePatches2x2(std::span<const float> image_chw, std::uint32_t channels,
                                          std::uint32_t width, std::uint32_t height,
                                          std::uint32_t patch_size);

// Performs 2x2 spatial merge on a grid of patch tokens: combines [2x2] tokens into 4*hidden_size.
std::vector<float> SpatialMerge2x2(std::span<const float> raw_patch_tokens, std::uint32_t patch_w,
                                   std::uint32_t patch_h, std::uint32_t hidden_size);

// Interleaved 3D M-RoPE position IDs across (temporal, height, width) frequencies
// (d % 3 == 0 -> t, 1 -> h, 2 -> w, matching ggml rope.cu is_imrope).
std::vector<std::uint32_t> BuildInterleavedMRoPE3D(const ImagePatchGrid& grid,
                                                   std::span<const std::uint32_t> mrope_sections,
                                                   std::uint32_t temporal_id = 0,
                                                   std::uint32_t start_position = 0);

// Contiguous 3D M-RoPE position IDs across [t_sec, h_sec, w_sec] sections.
std::vector<std::uint32_t> BuildSectionedMRoPE3D(const ImagePatchGrid& grid,
                                                 std::span<const std::uint32_t> mrope_sections,
                                                 std::uint32_t temporal_id = 0,
                                                 std::uint32_t start_position = 0);

// Standard 3-track (t, h, w) position tables for Qwen-VL architecture.
std::vector<std::uint32_t> BuildQwenMRopePositions(const ImagePatchGrid& grid,
                                                   std::uint32_t temporal_id = 0,
                                                   std::uint32_t start_position = 0);

// Generates bidirectional image token span mask for Gemma 4 sliding/full attention.
std::vector<std::uint8_t> BuildGemmaBidirectionalSpanMask(
    std::size_t total_seq_len, std::span<const std::pair<std::size_t, std::size_t>> image_spans,
    std::size_t sliding_window = 0);

// Generates DeepSeek N-layout row-pair permutation indices mapping raster order to N-layout.
std::vector<std::size_t> PackDeepSeekNLayoutRowPairs(std::uint32_t patch_w, std::uint32_t patch_h);

// Inspects a checkpoint directory for config.json and safetensors/GGUF vision weights.
std::expected<bool, std::string> InspectVisionCheckpoint(const std::filesystem::path& dir);

}  // namespace llmp::model
