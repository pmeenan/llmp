// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_COMPONENTS_IMAGE_GRID_H_
#define LLMP_COMPONENTS_IMAGE_GRID_H_
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace llmp::components {
// Patch-aligned input with partial merge cells, one token per row ending and two boundaries.
struct ImageGrid {
  std::uint32_t llm_h = 0;
  std::uint32_t llm_w = 0;
  std::uint32_t vit_h = 0;
  std::uint32_t vit_w = 0;
  std::uint32_t best_height = 0;
  std::uint32_t best_width = 0;
};

inline ImageGrid PlanImageGrid(std::uint32_t width, std::uint32_t height, std::uint32_t patch_size,
                               std::uint32_t downsample_ratio, std::uint32_t max_image_tokens,
                               std::uint32_t min_pixels, std::uint32_t max_wh_ratio) {
  auto ceil_div = [](std::uint32_t a, std::uint32_t b) { return (a + b - 1) / b; };
  std::uint32_t w = width;
  std::uint32_t h = height;
  if (max_wh_ratio != 0 && w > h * max_wh_ratio) {
    w = h * max_wh_ratio;
  }
  const std::uint64_t area = std::uint64_t{w} * h;
  if (area > 0 && area < min_pixels) {
    const double ratio = std::sqrt(static_cast<double>(min_pixels) / static_cast<double>(area));
    w = static_cast<std::uint32_t>(static_cast<double>(w) * ratio);
    h = static_cast<std::uint32_t>(static_cast<double>(h) * ratio);
  }
  if (w == 0) w = 1;
  if (h == 0) h = 1;
  std::uint32_t best_w = ceil_div(w, patch_size) * patch_size;
  std::uint32_t best_h = ceil_div(h, patch_size) * patch_size;
  std::uint32_t llm_h = ceil_div(best_h / patch_size, downsample_ratio);
  std::uint32_t llm_w = ceil_div(best_w / patch_size, downsample_ratio);

  if (std::uint64_t{llm_h} * (llm_w + 1) + 2 > max_image_tokens) {
    const double r = static_cast<double>(h) / static_cast<double>(w);
    const double max_w_f = std::sqrt((static_cast<double>(max_image_tokens - 2) / r) + 0.25) - 0.5;
    const double max_h_f = max_w_f * r;
    const std::uint32_t cell = patch_size * downsample_ratio;
    if (max_w_f < 1.0) {
      best_h = ((max_image_tokens - 2) / 2) * cell;
      best_w = cell;
    } else if (max_h_f < 1.0) {
      best_h = cell;
      best_w = (max_image_tokens - 3) * cell;
    } else {
      const double beta =
          std::min(std::floor(max_w_f) * static_cast<double>(cell) / static_cast<double>(w),
                   std::floor(max_h_f) * static_cast<double>(cell) / static_cast<double>(h));
      best_h = static_cast<std::uint32_t>(
                   std::floor(static_cast<double>(h) * beta / static_cast<double>(patch_size))) *
               patch_size;
      best_w = static_cast<std::uint32_t>(
                   std::floor(static_cast<double>(w) * beta / static_cast<double>(patch_size))) *
               patch_size;
    }
    if (best_h < patch_size) best_h = patch_size;
    if (best_w < patch_size) best_w = patch_size;
    llm_h = ceil_div(best_h / patch_size, downsample_ratio);
    llm_w = ceil_div(best_w / patch_size, downsample_ratio);
  }
  return {.llm_h = llm_h,
          .llm_w = llm_w,
          .vit_h = best_h / patch_size,
          .vit_w = best_w / patch_size,
          .best_height = best_h,
          .best_width = best_w};
}

}  // namespace llmp::components
#endif
