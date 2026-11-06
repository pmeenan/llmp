// SPDX-FileCopyrightText: 1997-2011 Secret Labs AB
// SPDX-FileCopyrightText: 1995-2011 Fredrik Lundh and contributors
// SPDX-FileCopyrightText: 2010 Jeffrey A. Clark and contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND MIT-CMU AND Apache-2.0

// Ported from llama.cpp v0.6.0 (d8123504) tools/mtmd/mtmd-image.cpp,
// img_tool::calc_size_preserved_ratio (a dynamic geometry's fitted size),
// img_tool::resize and resize_pillow, which adapt Pillow's
// src/libImaging/Resample.c. The arithmetic is the reference's: double
// filter weights normalized per output pixel, rounded half away from zero
// to 22-bit fixed point, int32 accumulation from a half-unit bias, an
// arithmetic shift and a clamp to [0, 255]; the horizontal pass first.

#include "chat/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llmp::chat {
namespace {

constexpr int kPrecisionBits = 32 - 8 - 2;

double FilterSupport(ResizeFilter filter) {
  switch (filter) {
    case ResizeFilter::kBilinear:
      return 1.0;
    case ResizeFilter::kBicubic:
      return 2.0;
    case ResizeFilter::kLanczos:
      return 3.0;
  }
  return 1.0;
}

double Filter(ResizeFilter filter, double x) {
  if (filter == ResizeFilter::kLanczos) {
    if (-3.0 <= x && x < 3.0) {
      const auto sinc = [](double v) {
        if (v == 0.0) return 1.0;
        const double pi_v = v * 3.141592653589793238462643383279502884;
        return std::sin(pi_v) / pi_v;
      };
      return sinc(x) * sinc(x / 3.0);
    }
    return 0.0;
  }
  if (x < 0.0) x = -x;
  if (filter == ResizeFilter::kBilinear) return x < 1.0 ? 1.0 - x : 0.0;
  // Pillow's bicubic (a = -0.5).
  constexpr double a = -0.5;
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
  if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
  return 0.0;
}

std::uint8_t Clip8(std::int32_t v) {
  return v < 0 ? std::uint8_t{0} : v > 255 ? std::uint8_t{255} : static_cast<std::uint8_t>(v);
}

constexpr std::size_t Z(int v) { return static_cast<std::size_t>(v); }

// One axis's coefficients: each output pixel's first input pixel and count
// (bounds), and its ksize fixed-point weights.
std::size_t Weights(ResizeFilter filter, int in, int out, std::vector<int>& bounds,
                    std::vector<std::int32_t>& weights) {
  double filterscale = static_cast<double>(in) / out;
  const double scale = filterscale;
  if (filterscale < 1.0) filterscale = 1.0;
  const double support = FilterSupport(filter) * filterscale;
  const std::size_t ksize = (Z(static_cast<int>(std::ceil(support))) * 2) + 1;
  std::vector<double> pre(Z(out) * ksize);
  bounds.resize(Z(out) * 2);
  for (int xx = 0; xx < out; ++xx) {
    const double center = (xx + 0.5) * scale;
    double ww = 0.0;
    const double ss = 1.0 / filterscale;
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > in) xmax = in;
    xmax -= xmin;
    double* k = &pre[Z(xx) * ksize];
    int x = 0;
    for (; x < xmax; ++x) {
      const double w = Filter(filter, (x + xmin - center + 0.5) * ss);
      k[x] = w;
      ww += w;
    }
    for (x = 0; x < xmax; ++x)
      if (ww != 0.0) k[x] /= ww;
    for (std::size_t z = Z(xmax); z < ksize; ++z) k[z] = 0;
    bounds[(Z(xx) * 2) + 0] = xmin;
    bounds[(Z(xx) * 2) + 1] = xmax;
  }
  weights.resize(Z(out) * ksize);
  const double unit = std::ldexp(1.0, kPrecisionBits);
  for (std::size_t i = 0; i < weights.size(); ++i)
    weights[i] = static_cast<std::int32_t>((pre[i] * unit) + (pre[i] < 0 ? -0.5 : 0.5));
  return ksize;
}

std::vector<std::uint8_t> Horizontal(const std::uint8_t* src, int in_w, int in_h, int out_w,
                                     std::size_t ksize, const std::vector<int>& bounds,
                                     const std::vector<std::int32_t>& weights) {
  std::vector<std::uint8_t> out(Z(out_w) * Z(in_h) * 3);
  for (std::size_t yy = 0; yy < Z(in_h); ++yy) {
    const std::uint8_t* row = src + (yy * Z(in_w) * 3);
    std::uint8_t* dst = out.data() + (yy * Z(out_w) * 3);
    for (std::size_t xx = 0; xx < Z(out_w); ++xx) {
      const int xmin = bounds[(xx * 2) + 0];
      const int xcnt = bounds[(xx * 2) + 1];
      const std::int32_t* k = &weights[xx * ksize];
      const std::uint8_t* p = row + (Z(xmin) * 3);
      std::int32_t s0 = 1 << (kPrecisionBits - 1), s1 = s0, s2 = s0;
      for (int x = 0; x < xcnt; ++x, p += 3) {
        s0 += p[0] * k[x];
        s1 += p[1] * k[x];
        s2 += p[2] * k[x];
      }
      dst[(xx * 3) + 0] = Clip8(s0 >> kPrecisionBits);
      dst[(xx * 3) + 1] = Clip8(s1 >> kPrecisionBits);
      dst[(xx * 3) + 2] = Clip8(s2 >> kPrecisionBits);
    }
  }
  return out;
}

std::vector<std::uint8_t> Vertical(const std::uint8_t* src, int in_w, int out_h, std::size_t ksize,
                                   const std::vector<int>& bounds,
                                   const std::vector<std::int32_t>& weights) {
  const std::size_t row = Z(in_w) * 3;
  std::vector<std::uint8_t> out(row * Z(out_h));
  std::vector<std::int32_t> acc(row);
  for (std::size_t yy = 0; yy < Z(out_h); ++yy) {
    const int ymin = bounds[(yy * 2) + 0];
    const int ycnt = bounds[(yy * 2) + 1];
    const std::int32_t* k = &weights[yy * ksize];
    std::ranges::fill(acc, 1 << (kPrecisionBits - 1));
    for (int y = 0; y < ycnt; ++y) {
      const std::uint8_t* s = src + (Z(ymin + y) * row);
      const std::int32_t w = k[y];
      for (std::size_t i = 0; i < row; ++i) acc[i] += s[i] * w;
    }
    std::uint8_t* d = out.data() + (yy * row);
    for (std::size_t i = 0; i < row; ++i) d[i] = Clip8(acc[i] >> kPrecisionBits);
  }
  return out;
}

}  // namespace

std::expected<ResizeFilter, std::string> ResizeFilterNamed(std::string_view name) {
  if (name == "bilinear") return ResizeFilter::kBilinear;
  if (name == "bicubic") return ResizeFilter::kBicubic;
  if (name == "lanczos") return ResizeFilter::kLanczos;
  return std::unexpected(std::format("unknown resize filter '{}'", name));
}

std::expected<ResizePad, std::string> ResizePadNamed(std::string_view name) {
  if (name == "none") return ResizePad::kNone;
  if (name == "ceil") return ResizePad::kCeil;
  if (name == "nearest") return ResizePad::kNearest;
  return std::unexpected(std::format("unknown resize pad '{}'", name));
}

std::expected<RgbImage, std::string> ResizeImage(const RgbImage& image, std::uint32_t width,
                                                 std::uint32_t height, ResizeFilter filter) {
  if (image.width == 0 || image.height == 0 ||
      image.rgb.size() != std::size_t{image.width} * image.height * 3)
    return std::unexpected("an empty or inconsistent image cannot be resized");
  if (width == 0 || height == 0 || width > 65536 || height > 65536)
    return std::unexpected(std::format("a resize target of {}x{} is out of range", width, height));
  if (image.width > 65536 * 64 || image.height > 65536 * 64)
    return std::unexpected("the image is too large to resize");
  const int in_w = static_cast<int>(image.width), in_h = static_cast<int>(image.height);
  const int out_w = static_cast<int>(width), out_h = static_cast<int>(height);
  RgbImage out{.width = width, .height = height};
  const bool horizontal = out_w != in_w, vertical = out_h != in_h;
  std::vector<int> hb, vb;
  std::vector<std::int32_t> hw, vw;
  const std::size_t hk = horizontal ? Weights(filter, in_w, out_w, hb, hw) : 0;
  const std::size_t vk = vertical ? Weights(filter, in_h, out_h, vb, vw) : 0;
  if (horizontal && vertical) {
    const auto tmp = Horizontal(image.rgb.data(), in_w, in_h, out_w, hk, hb, hw);
    out.rgb = Vertical(tmp.data(), out_w, out_h, vk, vb, vw);
  } else if (horizontal) {
    out.rgb = Horizontal(image.rgb.data(), in_w, in_h, out_w, hk, hb, hw);
  } else if (vertical) {
    out.rgb = Vertical(image.rgb.data(), in_w, out_h, vk, vb, vw);
  } else {
    out.rgb = image.rgb;
  }
  return out;
}

std::expected<FittedSize, std::string> FitSizeOf(std::uint32_t width, std::uint32_t height,
                                                 const ImageInputSpec& spec) {
  if (width == 0 || height == 0) return std::unexpected("an empty image cannot be resized");
  if (spec.align == 0) return FittedSize{.width = spec.width, .height = spec.height};
  if (width > 65536 || height > 65536) return std::unexpected("an image side past 65536");
  // calc_size_preserved_ratio's arithmetic: int sides as floats, each
  // division and product rounded to float, std::round/floor/ceil.
  const int f = static_cast<int>(spec.align);
  const auto by = [f](float x, auto op) {
    return static_cast<int>(op(x / static_cast<float>(f))) * f;
  };
  const auto round = [](float x) { return std::round(x); };
  const auto floor = [](float x) { return std::floor(x); };
  const auto ceil = [](float x) { return std::ceil(x); };
  const int w = static_cast<int>(width), h = static_cast<int>(height);
  std::int64_t w_bar = std::max(f, by(static_cast<float>(w), round));
  std::int64_t h_bar = std::max(f, by(static_cast<float>(h), round));
  const auto max_pixels = static_cast<std::int64_t>(spec.max_pixels);
  const auto min_pixels = static_cast<std::int64_t>(spec.min_pixels);
  if (max_pixels > 0 && h_bar * w_bar > max_pixels) {
    const float beta =
        std::sqrt(static_cast<float>(h) * static_cast<float>(w) / static_cast<float>(max_pixels));
    h_bar = std::max(f, by(static_cast<float>(h) / beta, floor));
    w_bar = std::max(f, by(static_cast<float>(w) / beta, floor));
    // An extreme aspect ratio: the short side's clamp to one cell can
    // leave the product past max_pixels (mtmd keeps it, past its own
    // token limit). The long side is cut to the cells left, as
    // transformers' Gemma4ImageProcessor does (get_aspect_ratio_preserving_
    // size's max_side_length), so a fitted image never exceeds max_pixels.
    if (h_bar * w_bar > max_pixels) {
      const std::int64_t most = max_pixels / f / f * f;
      if (h_bar == f) w_bar = std::min(w_bar, most);
      if (w_bar == f) h_bar = std::min(h_bar, most);
    }
    // Float rounding of `beta` can also leave the product a cell past
    // max_pixels with neither side at one cell (mtmd keeps it and refuses
    // it later): the longer side gives up a cell at a time until it fits.
    while (h_bar * w_bar > max_pixels && (w_bar > f || h_bar > f)) {
      if (w_bar >= h_bar && w_bar > f)
        w_bar -= f;
      else
        h_bar -= f;
    }
  } else if (min_pixels > 0 && h_bar * w_bar < min_pixels) {
    const float beta =
        std::sqrt(static_cast<float>(min_pixels) / (static_cast<float>(h) * static_cast<float>(w)));
    h_bar = by(static_cast<float>(h) * beta, ceil);
    w_bar = by(static_cast<float>(w) * beta, ceil);
  }
  if (w_bar <= 0 || h_bar <= 0 || w_bar > 65536 || h_bar > 65536)
    return std::unexpected("the image's fitted size is out of range");
  return FittedSize{.width = static_cast<std::uint32_t>(w_bar),
                    .height = static_cast<std::uint32_t>(h_bar)};
}

std::expected<RgbImage, std::string> FitImage(const RgbImage& image, const ImageInputSpec& fit) {
  auto size = FitSizeOf(image.width, image.height, fit);
  if (!size) return std::unexpected(size.error());
  ImageInputSpec spec = fit;
  spec.width = size->width;
  spec.height = size->height;
  if (image.width == spec.width && image.height == spec.height) return image;
  if (spec.pad == ResizePad::kNone) return ResizeImage(image, spec.width, spec.height, spec.filter);
  if (image.width == 0 || image.height == 0)
    return std::unexpected("an empty image cannot be resized");
  // The reference's float arithmetic: an int side times a float scale.
  const float scale_w = static_cast<float>(spec.width) / static_cast<float>(image.width);
  const float scale_h = static_cast<float>(spec.height) / static_cast<float>(image.height);
  const float scale = std::min(scale_w, scale_h);
  const float sw = static_cast<float>(image.width) * scale;
  const float sh = static_cast<float>(image.height) * scale;
  const bool nearest = spec.pad == ResizePad::kNearest;
  const int target_w = static_cast<int>(spec.width), target_h = static_cast<int>(spec.height);
  const int new_w = std::min(static_cast<int>(nearest ? std::round(sw) : std::ceil(sw)), target_w);
  const int new_h = std::min(static_cast<int>(nearest ? std::round(sh) : std::ceil(sh)), target_h);
  if (new_w <= 0 || new_h <= 0) return std::unexpected("the image scales to nothing");
  auto resized = ResizeImage(image, static_cast<std::uint32_t>(new_w),
                             static_cast<std::uint32_t>(new_h), spec.filter);
  if (!resized) return resized;
  RgbImage out{.width = spec.width, .height = spec.height};
  out.rgb.resize(std::size_t{spec.width} * spec.height * 3);
  for (std::size_t i = 0; i < out.rgb.size(); i += 3)
    std::copy_n(spec.pad_color.data(), 3, out.rgb.data() + i);
  const int ox = nearest ? static_cast<int>(std::round(static_cast<float>(target_w - new_w) / 2.0F))
                         : (target_w - new_w) / 2;
  const int oy = nearest ? static_cast<int>(std::round(static_cast<float>(target_h - new_h) / 2.0F))
                         : (target_h - new_h) / 2;
  for (int y = 0; y < new_h; ++y) {
    for (int x = 0; x < new_w; ++x) {
      const int dx = x + ox, dy = y + oy;
      if (dx < 0 || dy < 0 || dx >= target_w || dy >= target_h) continue;
      const std::uint8_t* from = resized->rgb.data() + (((Z(y) * Z(new_w)) + Z(x)) * 3);
      std::uint8_t* to = out.rgb.data() + (((Z(dy) * Z(target_w)) + Z(dx)) * 3);
      std::copy_n(from, 3, to);
    }
  }
  return out;
}

std::vector<float> PlanarUnit(const RgbImage& image) {
  const std::size_t plane = std::size_t{image.width} * image.height;
  std::vector<float> out(plane * 3);
  for (std::size_t i = 0; i < plane; ++i)
    for (std::size_t c = 0; c < 3; ++c)
      out[(c * plane) + i] = static_cast<float>(image.rgb[(i * 3) + c]) / 255.0F;
  return out;
}

std::expected<std::vector<float>, std::string> PreprocessImage(const RgbImage& image,
                                                               const ImageInputSpec& spec) {
  auto fit = FitImage(image, spec);
  if (!fit) return std::unexpected(fit.error());
  return PlanarUnit(*fit);
}

}  // namespace llmp::chat
