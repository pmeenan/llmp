// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_SPEC_MAPPINGS_VISION_DSV41_H_
#define LLMP_SPEC_MAPPINGS_VISION_DSV41_H_

#include <cstdint>
#include <vector>

#include "spec/mapping.h"

namespace llmp::spec::mappings {

// DeepSeek-V4.1 BF16 vision encoder + 3x3 unfold GELU aligner
// (deepseek-ai/DeepSeek-V4.1-Flash-1214 safetensors checkpoints), an
// on-demand encoder stage (`vision`, 0 MiB resident when idle).
const Mapping& VisionDsv41Mapping();

// Exact C++ port of `inference/image_processor.py` image token planning.
enum class Dsv41ImageTokenType : std::int8_t {
  kText = -1,
  kImageStart = 0,
  kImage = 1,
  kImageNewline = 2,
  kImageEnd = 3,
};

struct Dsv41ImagePlan {
  std::uint32_t llm_h = 0;
  std::uint32_t llm_w = 0;
  std::uint32_t vit_h = 0;
  std::uint32_t vit_w = 0;
  std::uint32_t best_height = 0;
  std::uint32_t best_width = 0;
};

inline std::uint32_t Dsv41NumImageTokens(std::uint32_t llm_h, std::uint32_t llm_w) {
  return (llm_h * (llm_w + 1)) + 2;
}

Dsv41ImagePlan Dsv41PlanImageGrid(std::uint32_t width, std::uint32_t height,
                                  std::uint32_t patch_size = 14, std::uint32_t downsample_ratio = 3,
                                  std::uint32_t max_image_tokens = 1024,
                                  std::uint32_t min_pixels = 295936,
                                  std::uint32_t max_wh_ratio = 0);

// Reading-order token layout:
// [IMAGE_START] + ([IMAGE] * llm_w + [IMAGE_NEW_LINE]) * llm_h + [IMAGE_END].
std::vector<Dsv41ImageTokenType> Dsv41BuildImageTokenTypes(std::uint32_t llm_h,
                                                           std::uint32_t llm_w);

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_VISION_DSV41_H_
