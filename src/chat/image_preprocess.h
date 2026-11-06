// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Vision encoder input preprocessing (M3.5 P3a): an RGB8 image resized to
// an encoder's input geometry as the pinned reference processor does
// (llama.cpp mtmd v0.6.0 d8123504, tools/mtmd/mtmd-image.cpp: img_tool's
// resize, its Pillow-compatible separable resampling with 22-bit fixed-point
// weights, and the aspect-preserving pad), then laid out for the encoder's
// first stage as F32 planes [width, height, 3] of u8 / 255 (clip_image_f32
// from_u8). The channel normalization ((x - mean) / std) is the encoder's
// first component (image.input), on the device. Ported from llama.cpp,
// which adapted Pillow's Resample.c.

#ifndef LLMP_CHAT_IMAGE_PREPROCESS_H_
#define LLMP_CHAT_IMAGE_PREPROCESS_H_

#include <array>
#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <vector>

#include "chat/image_decode.h"

namespace llmp::chat {

enum class ResizeFilter : std::uint8_t { kBilinear, kBicubic, kLanczos };
// kNone stretches to the target; kCeil and kNearest keep the aspect ratio
// (the scaled side rounded up or to nearest), centered on the pad color.
enum class ResizePad : std::uint8_t { kNone, kCeil, kNearest };

std::expected<ResizeFilter, std::string> ResizeFilterNamed(std::string_view name);
std::expected<ResizePad, std::string> ResizePadNamed(std::string_view name);

// An encoder's input geometry and its resize (the reference processor's,
// from the encoder's spec: components image.input). A fixed geometry is
// width x height; with `align` > 0 each image keeps its own size, fitted
// as FittedSize says (width x height then only the first geometry's).
struct ImageInputSpec {
  std::uint32_t width = 0, height = 0;
  ResizeFilter filter = ResizeFilter::kBilinear;
  ResizePad pad = ResizePad::kCeil;
  std::array<std::uint8_t, 3> pad_color{};
  std::uint32_t align = 0;
  std::uint64_t min_pixels = 0, max_pixels = 0;
};

// The size an image of `width` x `height` is fitted to: the fixed
// geometry, or for a dynamic one llama.cpp mtmd's calc_size_preserved_ratio
// (tools/mtmd/mtmd-image.cpp, its float arithmetic): each side rounded to
// the nearest multiple of `align` (at least one), then, past max_pixels,
// both scaled down by sqrt(pixels / max_pixels) and floored to multiples
// (at least one), or below min_pixels scaled up by sqrt(min_pixels /
// pixels) and ceiled. Where a side's one-cell floor leaves the product past
// max_pixels (an extreme aspect ratio), the other side is cut to the cells
// left (transformers' Gemma4ImageProcessor; mtmd keeps the excess). Refused
// for an empty image or a side past 65536.
struct FittedSize {
  std::uint32_t width = 0, height = 0;
};
std::expected<FittedSize, std::string> FitSizeOf(std::uint32_t width, std::uint32_t height,
                                                 const ImageInputSpec& spec);

// `image` resized to (width, height) by `filter`, unchanged when it already
// is that size. Refused for an empty image or a target past 65536 a side.
std::expected<RgbImage, std::string> ResizeImage(const RgbImage& image, std::uint32_t width,
                                                 std::uint32_t height, ResizeFilter filter);

// The reference's resize to `spec`'s geometry (FitSizeOf), padding as it
// says.
std::expected<RgbImage, std::string> FitImage(const RgbImage& image, const ImageInputSpec& spec);

// F32 planes [width, height, 3] (x fastest, then y, then R, G, B) of each
// byte / 255.
std::vector<float> PlanarUnit(const RgbImage& image);

// FitImage then PlanarUnit: the encoder's input, F32 planes of the fitted
// size (FitSizeOf of the image's).
std::expected<std::vector<float>, std::string> PreprocessImage(const RgbImage& image,
                                                               const ImageInputSpec& spec);

}  // namespace llmp::chat

#endif  // LLMP_CHAT_IMAGE_PREPROCESS_H_
