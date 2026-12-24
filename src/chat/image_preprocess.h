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
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "chat/chat.h"
#include "chat/image_decode.h"

namespace llmp::chat {

enum class ResizeFilter : std::uint8_t { kBilinear, kBicubic, kLanczos, kArea };
// kNone stretches to the target; kCeil and kNearest keep the aspect ratio
// (the scaled side rounded up or to nearest), centered on the pad color.
// kBottomRight rounds the canvas up to alignment and anchors content at (0,0).
enum class ResizePad : std::uint8_t { kNone, kCeil, kNearest, kBottomRight };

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
  // Longest-side cap for dynamic encoders (e.g. Pixtral's max_image_size=1540):
  // when > 0 with align > 0, scales down proportionally if max(w, h) > max_side,
  // then rounds each side up to a multiple of `align` (no min_pixels inflation).
  std::uint32_t max_side = 0;
  // Multi-tile slicing (llama.cpp mtmd_image_preprocessor_llava_uhd, e.g.
  // Llama 4's 336x336 tiles up to 3x3 + overview; 0: single image).
  std::uint32_t max_tiles_per_side = 0;
  // Composite transparent PNG images over white (255, 255, 255).
  bool white_alpha_bg = false;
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

// The most pixels an image asking for `detail` is fitted to (P3a-3c;
// OpenAI image_url.detail): a dynamic geometry's max_pixels for auto and
// high, its min_pixels for low (the processor's least budget: Gemma 4's
// 70 cells, transformers' least max_soft_tokens and mtmd's minimum); 0 (no
// limit of its own) for a fixed geometry, which has one size.
std::uint64_t DetailMostPixels(const ImageInputSpec& spec, ImageDetail detail);

// `spec` with its max_pixels lowered to `most` (an image's own limit:
// its detail, or the remaining context's scale), never below min_pixels
// and never above its own; unchanged for a fixed geometry or `most` 0.
ImageInputSpec WithMostPixels(const ImageInputSpec& spec, std::uint64_t most);

// Images fitted to the rows left in a context (P3a-3c): one linear scale
// s in [0, 1] for every image of a request, each then fitted to at most
// max(min_pixels, s^2 x its own fitted pixels) (its aspect kept, FitSizeOf),
// the largest s whose rows sum to at most `budget`. `sources` are the
// images' sizes, `most` each one's own limit (its detail; 0: the spec's)
// and `rows` an image's rows at a limit (the encoder's: EncoderRowsOf).
// Refused when even each image's minimum does not fit, or for a fixed
// geometry (one size: it cannot shrink).
struct ContextFit {
  double scale = 1.0;
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<std::uint64_t> most = {};  // each image's limit at `scale`
  std::uint64_t rows = 0;                // their rows at it
};
using ImageRowsAt = std::function<std::expected<std::uint32_t, std::string>(
    std::uint32_t width, std::uint32_t height, std::uint64_t most)>;
std::expected<ContextFit, std::string> FitImagesToRows(const ImageInputSpec& spec,
                                                       std::span<const FittedSize> sources,
                                                       std::span<const std::uint64_t> most,
                                                       std::uint64_t budget,
                                                       const ImageRowsAt& rows);

// `image` resized to (width, height) by `filter`, unchanged when it already
// is that size. Refused for an empty image or a target past 65536 a side.
std::expected<RgbImage, std::string> ResizeImage(const RgbImage& image, std::uint32_t width,
                                                 std::uint32_t height, ResizeFilter filter);

// How an image of `width` x `height` is fitted: its fitted geometry
// (FitSizeOf), the size it is resized to within it (the whole geometry,
// or for a padded spec its aspect kept, the reference's float arithmetic)
// and where that sits on the pad.
struct FitPlan {
  FittedSize fitted{}, resized{};
  std::uint32_t x = 0, y = 0;
};
std::expected<FitPlan, std::string> PlanFit(std::uint32_t width, std::uint32_t height,
                                            const ImageInputSpec& spec);

// The reference's resize to `spec`'s geometry (PlanFit), padding as it
// says. An image decoded at a reduced scale (chat/image_decode.h) states
// its source's size: its fit is the source's, the reduced pixels resized
// to it.
std::expected<RgbImage, std::string> FitImage(const RgbImage& image, const ImageInputSpec& spec,
                                              std::uint32_t source_width = 0,
                                              std::uint32_t source_height = 0);

// F32 planes [width, height, 3] (x fastest, then y, then R, G, B) of each
// byte / 255.
std::vector<float> PlanarUnit(const RgbImage& image);

// FitImage then PlanarUnit: the encoder's input, F32 planes of the fitted
// size (FitSizeOf of the image's).
std::expected<std::vector<float>, std::string> PreprocessImage(const RgbImage& image,
                                                               const ImageInputSpec& spec);

// Multi-tile plan (llama.cpp mtmd_image_preprocessor_llava_uhd with
// set_llava_uhd_res_candidates(max_tiles_per_side) and ov_img_first=false):
// images <= tile_size on both sides yield 1 overview tile; larger images
// yield grid_x * grid_y cropped tiles of tile_size x tile_size in raster
// order followed by 1 overview tile.
struct TilePlan {
  std::uint32_t grid_x = 0, grid_y = 0;
  std::uint32_t tile_count = 1;
  FittedSize refined{};
};
std::expected<TilePlan, std::string> PlanTiles(std::uint32_t width, std::uint32_t height,
                                               const ImageInputSpec& spec);
std::expected<std::vector<RgbImage>, std::string> TileImage(const RgbImage& image,
                                                            const ImageInputSpec& spec,
                                                            std::uint32_t source_width = 0,
                                                            std::uint32_t source_height = 0);

}  // namespace llmp::chat

#endif  // LLMP_CHAT_IMAGE_PREPROCESS_H_
