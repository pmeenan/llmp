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
#include <limits>
#include <numbers>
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
    case ResizeFilter::kArea:
      return 0.5;
  }
  return 1.0;
}

double Filter(ResizeFilter filter, double x) {
  if (filter == ResizeFilter::kLanczos) {
    if (-3.0 <= x && x < 3.0) {
      const auto sinc = [](double v) {
        if (v == 0.0) return 1.0;
        const double pi_v = v * std::numbers::pi;
        return std::sin(pi_v) / pi_v;
      };
      return sinc(x) * sinc(x / 3.0);
    }
    return 0.0;
  }
  if (x < 0.0) x = -x;
  if (filter == ResizeFilter::kBilinear) return x < 1.0 ? 1.0 - x : 0.0;
  if (filter == ResizeFilter::kArea) return x <= 0.5 ? 1.0 : 0.0;
  // Pillow's bicubic (a = -0.5).
  constexpr double a = -0.5;
  if (x < 1.0) return ((((a + 2.0) * x) - (a + 3.0)) * x * x) + 1;
  if (x < 2.0) return (((((x - 5) * x) + 8) * x) - 4) * a;
  return 0.0;
}

std::uint8_t Clip8(std::int32_t v) {
  return static_cast<std::uint8_t>(std::clamp<std::int32_t>(v, 0, 255));
}

constexpr std::size_t Z(int v) { return static_cast<std::size_t>(v); }

// One axis's coefficients: each output pixel's first input pixel and count
// (bounds), and its ksize fixed-point weights.
std::size_t Weights(ResizeFilter filter, int in, int out, std::vector<int>& bounds,
                    std::vector<std::int32_t>& weights) {
  const double scale = static_cast<double>(in) / out;
  if (filter == ResizeFilter::kArea) {
    // True box-area overlap weighting: output pixel xx covers [xx*scale, (xx+1)*scale],
    // each input pixel x covers [x, x+1]. For 3->2 (scale=1.5): [2/3, 1/3] and [1/3, 2/3].
    const std::size_t ksize = Z(static_cast<int>(std::ceil(scale))) + 2;
    std::vector<double> pre(Z(out) * ksize);
    bounds.resize(Z(out) * 2);
    for (int xx = 0; xx < out; ++xx) {
      const double l = static_cast<double>(xx) * scale;
      const double r = static_cast<double>(xx + 1) * scale;
      const int xmin = std::clamp(static_cast<int>(std::floor(l)), 0, in);
      const int xmax_abs = std::clamp(static_cast<int>(std::ceil(r)), xmin, in);
      const int xcnt = xmax_abs - xmin;
      double* k = &pre[Z(xx) * ksize];
      double ww = 0.0;
      for (int i = 0; i < xcnt; ++i) {
        const double px = static_cast<double>(xmin + i);
        const double w = std::max(0.0, std::min(r, px + 1.0) - std::max(l, px));
        k[i] = w;
        ww += w;
      }
      if (ww > 0.0) {
        for (int i = 0; i < xcnt; ++i) k[i] /= ww;
      }
      bounds[(Z(xx) * 2) + 0] = xmin;
      bounds[(Z(xx) * 2) + 1] = xcnt;
    }
    weights.resize(Z(out) * ksize);
    const double unit = std::ldexp(1.0, kPrecisionBits);
    for (std::size_t i = 0; i < weights.size(); ++i)
      weights[i] = static_cast<std::int32_t>((pre[i] * unit) + (pre[i] < 0 ? -0.5 : 0.5));
    return ksize;
  }
  double filterscale = std::max(scale, 1.0);
  const double support = FilterSupport(filter) * filterscale;
  const std::size_t ksize = (Z(static_cast<int>(std::ceil(support))) * 2) + 1;
  std::vector<double> pre(Z(out) * ksize);
  bounds.resize(Z(out) * 2);
  for (int xx = 0; xx < out; ++xx) {
    const double center = (xx + 0.5) * scale;
    double ww = 0.0;
    const double ss = 1.0 / filterscale;
    // NOLINTNEXTLINE(bugprone-incorrect-roundings): Pillow's truncation
    int xmin = static_cast<int>(center - support + 0.5);
    xmin = std::max(xmin, 0);
    // NOLINTNEXTLINE(bugprone-incorrect-roundings): Pillow's truncation
    int xmax = static_cast<int>(center + support + 0.5);
    xmax = std::min(xmax, in);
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
      std::int32_t s0 = 1 << (kPrecisionBits - 1);
      std::int32_t s1 = s0;
      std::int32_t s2 = s0;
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
  if (name == "area") return ResizeFilter::kArea;
  return std::unexpected(std::format("unknown resize filter '{}'", name));
}

std::expected<ResizePad, std::string> ResizePadNamed(std::string_view name) {
  if (name == "none") return ResizePad::kNone;
  if (name == "ceil") return ResizePad::kCeil;
  if (name == "bottom_right") return ResizePad::kBottomRight;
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
  const int in_w = static_cast<int>(image.width);
  const int in_h = static_cast<int>(image.height);
  const int out_w = static_cast<int>(width);
  const int out_h = static_cast<int>(height);
  RgbImage out{.width = width, .height = height};
  const bool horizontal = out_w != in_w;
  const bool vertical = out_h != in_h;
  std::vector<int> hb;
  std::vector<int> vb;
  std::vector<std::int32_t> hw;
  std::vector<std::int32_t> vw;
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

std::uint64_t DetailMostPixels(const ImageInputSpec& spec, ImageDetail detail) {
  if (spec.align == 0) return 0;
  return detail == ImageDetail::kLow ? spec.min_pixels : spec.max_pixels;
}

ImageInputSpec WithMostPixels(const ImageInputSpec& spec, std::uint64_t most) {
  if (spec.align == 0 || most == 0) return spec;
  ImageInputSpec out = spec;
  if (out.max_pixels == 0 || most < out.max_pixels) out.max_pixels = most;
  out.max_pixels = std::max(out.max_pixels, out.min_pixels);
  return out;
}

std::expected<ContextFit, std::string> FitImagesToRows(const ImageInputSpec& spec,
                                                       std::span<const FittedSize> sources,
                                                       std::span<const std::uint64_t> most,
                                                       std::uint64_t budget,
                                                       const ImageRowsAt& rows) {
  if (sources.size() != most.size()) return std::unexpected("each image needs its own limit");
  if (spec.align == 0)
    return std::unexpected("a fixed-resolution encoder's images have one size and cannot shrink");
  // Each image's fitted pixels at its own limit (the scale's unit).
  std::vector<double> own(sources.size());
  for (std::size_t i = 0; i < sources.size(); ++i) {
    auto size = FitSizeOf(sources[i].width, sources[i].height, WithMostPixels(spec, most[i]));
    if (!size) return std::unexpected(size.error());
    own[i] = static_cast<double>(std::uint64_t{size->width} * size->height);
  }
  const auto at = [&](double s) -> std::expected<ContextFit, std::string> {
    ContextFit fit{.scale = s};
    fit.most.resize(sources.size());
    for (std::size_t i = 0; i < sources.size(); ++i) {
      fit.most[i] =
          s >= 1.0 ? most[i]
                   : std::max<std::uint64_t>(
                         spec.min_pixels, static_cast<std::uint64_t>(std::floor(s * s * own[i])));
      if (fit.most[i] == 0) fit.most[i] = 1;
      auto r = rows(sources[i].width, sources[i].height, fit.most[i]);
      if (!r) return std::unexpected(r.error());
      fit.rows += *r;
    }
    return fit;
  };
  auto whole = at(1.0);
  if (!whole) return whole;
  if (whole->rows <= budget) return whole;
  auto least = at(0.0);
  if (!least) return least;
  if (least->rows > budget)
    return std::unexpected(std::format(
        "the images take {} rows at their encoder's least size, more than the {} the context "
        "has left",
        least->rows, budget));
  // The largest scale that fits (rows grow with it): bisected to well
  // below a pixel.
  double lo = 0.0;
  double hi = 1.0;
  ContextFit best = *least;
  for (int i = 0; i < 40; ++i) {
    const double mid = (lo + hi) / 2.0;
    auto fit = at(mid);
    if (!fit) return fit;
    if (fit->rows <= budget) {
      lo = mid;
      best = std::move(*fit);
    } else {
      hi = mid;
    }
  }
  return best;
}

std::expected<FittedSize, std::string> FitSizeOf(std::uint32_t width, std::uint32_t height,
                                                 const ImageInputSpec& spec) {
  if (width == 0 || height == 0) return std::unexpected("an empty image cannot be resized");
  if (spec.align == 0) return FittedSize{.width = spec.width, .height = spec.height};
  if (width > 65536 || height > 65536) return std::unexpected("an image side past 65536");
  // Longest-side cap + round-up-to-align mode (mistral-common image.py for Pixtral):
  // cap max(w, h) at max_side while preserving aspect, then ceil each side to align.
  if (spec.max_side > 0) {
    double w_d = static_cast<double>(width);
    double h_d = static_cast<double>(height);
    const double max_s = static_cast<double>(spec.max_side);
    const double ratio = std::max(w_d / max_s, h_d / max_s);
    if (ratio > 1.0) {
      const auto round_half_to_even = [](double x) {
        const double fl = std::floor(x);
        const double frac = x - fl;
        if (frac > 0.5 || (frac == 0.5 && std::fmod(fl, 2.0) != 0.0)) return fl + 1.0;
        return fl;
      };
      w_d = std::max(1.0, round_half_to_even(w_d / ratio));
      h_d = std::max(1.0, round_half_to_even(h_d / ratio));
    }
    const auto align = static_cast<std::int64_t>(spec.align);
    const double align_d = static_cast<double>(spec.align);
    const auto w_bar = std::max(align, static_cast<std::int64_t>(std::ceil(w_d / align_d)) * align);
    const auto h_bar = std::max(align, static_cast<std::int64_t>(std::ceil(h_d / align_d)) * align);
    if (w_bar <= 0 || h_bar <= 0 || w_bar > 65536 || h_bar > 65536)
      return std::unexpected("the image's fitted size is out of range");
    return FittedSize{.width = static_cast<std::uint32_t>(w_bar),
                      .height = static_cast<std::uint32_t>(h_bar)};
  }
  // calc_size_preserved_ratio's arithmetic: int sides as floats, each
  // division and product rounded to float, std::round/floor/ceil.
  const int f = static_cast<int>(spec.align);
  const auto by = [f](float x, auto op) {
    return static_cast<int>(op(x / static_cast<float>(f))) * f;
  };
  const auto round = [&](float x) {
    return spec.pad == ResizePad::kBottomRight ? std::ceil(x) : std::round(x);
  };
  const auto floor = [](float x) { return std::floor(x); };
  const auto ceil = [](float x) { return std::ceil(x); };
  const int w = static_cast<int>(width);
  const int h = static_cast<int>(height);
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
    // Padded video has a hard per-frame cap. Rounding both sides up to
    // reach the minimum can exceed it even when the source would fit.
    if (spec.pad == ResizePad::kBottomRight && max_pixels > 0 && h_bar * w_bar > max_pixels) {
      const auto cells = max_pixels / f / f;
      if (cells == 0) return std::unexpected("the frame cannot fit one aligned cell");
      if (w_bar >= h_bar) {
        h_bar = std::min(h_bar, cells * f);
        w_bar = std::max<std::int64_t>(f, max_pixels / h_bar / f * f);
      } else {
        w_bar = std::min(w_bar, cells * f);
        h_bar = std::max<std::int64_t>(f, max_pixels / w_bar / f * f);
      }
    }
  }
  if (w_bar <= 0 || h_bar <= 0 || w_bar > 65536 || h_bar > 65536)
    return std::unexpected("the image's fitted size is out of range");
  return FittedSize{.width = static_cast<std::uint32_t>(w_bar),
                    .height = static_cast<std::uint32_t>(h_bar)};
}

std::expected<FitPlan, std::string> PlanFit(std::uint32_t width, std::uint32_t height,
                                            const ImageInputSpec& spec) {
  auto size = FitSizeOf(width, height, spec);
  if (!size) return std::unexpected(size.error());
  FitPlan plan{.fitted = *size, .resized = *size};
  if ((width == size->width && height == size->height) || spec.pad == ResizePad::kNone) return plan;
  // Alignment alone adds empty pixels without enlarging the source.
  if (spec.pad == ResizePad::kBottomRight && width <= size->width && height <= size->height &&
      size->width - width < spec.align && size->height - height < spec.align) {
    plan.resized = {width, height};
    return plan;
  }
  // The reference's float arithmetic: an int side times a float scale.
  const float scale_w = static_cast<float>(size->width) / static_cast<float>(width);
  const float scale_h = static_cast<float>(size->height) / static_cast<float>(height);
  const float scale = std::min(scale_w, scale_h);
  const float sw = static_cast<float>(width) * scale;
  const float sh = static_cast<float>(height) * scale;
  const bool nearest = spec.pad == ResizePad::kNearest;
  const int target_w = static_cast<int>(size->width);
  const int target_h = static_cast<int>(size->height);
  const int new_w = std::min(static_cast<int>(nearest ? std::round(sw) : std::ceil(sw)), target_w);
  const int new_h = std::min(static_cast<int>(nearest ? std::round(sh) : std::ceil(sh)), target_h);
  if (new_w <= 0 || new_h <= 0) return std::unexpected("the image scales to nothing");
  plan.resized = {.width = static_cast<std::uint32_t>(new_w),
                  .height = static_cast<std::uint32_t>(new_h)};
  if (spec.pad == ResizePad::kBottomRight) return plan;
  plan.x = static_cast<std::uint32_t>(
      nearest ? static_cast<int>(std::round(static_cast<float>(target_w - new_w) / 2.0F))
              : (target_w - new_w) / 2);
  plan.y = static_cast<std::uint32_t>(
      nearest ? static_cast<int>(std::round(static_cast<float>(target_h - new_h) / 2.0F))
              : (target_h - new_h) / 2);
  return plan;
}

std::expected<RgbImage, std::string> FitImage(const RgbImage& image, const ImageInputSpec& spec,
                                              std::uint32_t source_width,
                                              std::uint32_t source_height) {
  if (image.width == 0 || image.height == 0)
    return std::unexpected("an empty image cannot be resized");
  const bool reduced = source_width != 0 || source_height != 0;
  auto plan =
      PlanFit(reduced ? source_width : image.width, reduced ? source_height : image.height, spec);
  if (!plan) return std::unexpected(plan.error());
  const auto& fitted = plan->fitted;
  const auto& resized_size = plan->resized;
  // Resized straight to the geometry when it fills it (unchanged when the
  // image already is that size); otherwise resized and padded, even when
  // the image (a reduced decode) happens to have the geometry's size.
  if (resized_size.width == fitted.width && resized_size.height == fitted.height)
    return ResizeImage(image, fitted.width, fitted.height, spec.filter);
  auto resized = ResizeImage(image, resized_size.width, resized_size.height, spec.filter);
  if (!resized) return resized;
  RgbImage out{.width = fitted.width, .height = fitted.height};
  out.rgb.resize(std::size_t{fitted.width} * fitted.height * 3);
  for (std::size_t i = 0; i < out.rgb.size(); i += 3)
    std::copy_n(spec.pad_color.data(), 3, out.rgb.data() + i);
  for (std::uint32_t y = 0; y < resized_size.height; ++y) {
    const std::uint32_t dy = y + plan->y;
    if (dy >= fitted.height) continue;
    for (std::uint32_t x = 0; x < resized_size.width; ++x) {
      const std::uint32_t dx = x + plan->x;
      if (dx >= fitted.width) continue;
      const std::uint8_t* from =
          resized->rgb.data() + (((std::size_t{y} * resized_size.width) + x) * 3);
      std::uint8_t* to = out.rgb.data() + (((std::size_t{dy} * fitted.width) + dx) * 3);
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

std::expected<TilePlan, std::string> PlanTiles(std::uint32_t width, std::uint32_t height,
                                               const ImageInputSpec& spec) {
  if (width == 0 || height == 0) return std::unexpected("an empty image cannot be tiled");
  if (width > 65536 || height > 65536) return std::unexpected("an image side past 65536");
  if (spec.max_tiles_per_side <= 1 || spec.width == 0 || spec.width != spec.height)
    return TilePlan{
        .grid_x = 0, .grid_y = 0, .tile_count = 1, .refined = {spec.width, spec.height}};
  const std::uint32_t tile = spec.width;
  if (static_cast<std::uint64_t>(spec.max_tiles_per_side) * tile > 65536)
    return std::unexpected("the tiled canvas side is past 65536");
  if (width <= tile && height <= tile)
    return TilePlan{.grid_x = 0, .grid_y = 0, .tile_count = 1, .refined = {0, 0}};
  // llama.cpp select_best_resolution over candidates (x*tile, y*tile) for
  // x, y in 1..max_tiles_per_side excluding (1, 1).
  std::uint32_t best_w = tile;
  std::uint32_t best_h = tile;
  std::int64_t min_wasted = std::numeric_limits<std::int64_t>::max();
  std::int64_t max_effective = 0;
  const std::int64_t orig_area = static_cast<std::int64_t>(width) * height;
  for (std::uint32_t gx = 1; gx <= spec.max_tiles_per_side; ++gx) {
    for (std::uint32_t gy = 1; gy <= spec.max_tiles_per_side; ++gy) {
      if (gx == 1 && gy == 1) continue;
      const std::uint32_t cw = gx * tile;
      const std::uint32_t ch = gy * tile;
      const float sw = static_cast<float>(cw) / static_cast<float>(width);
      const float sh = static_cast<float>(ch) / static_cast<float>(height);
      const float scale = std::min(sw, sh);
      const auto tw = static_cast<std::int64_t>(std::ceil(static_cast<float>(width) * scale));
      const auto th = static_cast<std::int64_t>(std::ceil(static_cast<float>(height) * scale));
      const std::int64_t effective = std::min(tw * th, orig_area);
      const std::int64_t wasted = (static_cast<std::int64_t>(cw) * ch) - effective;
      if (effective > max_effective || (effective == max_effective && wasted < min_wasted)) {
        max_effective = effective;
        min_wasted = wasted;
        best_w = cw;
        best_h = ch;
      }
    }
  }
  const std::uint32_t gx = best_w / tile;
  const std::uint32_t gy = best_h / tile;
  return TilePlan{.grid_x = gx,
                  .grid_y = gy,
                  .tile_count = (gx * gy) + 1,
                  .refined = {.width = best_w, .height = best_h}};
}

std::expected<std::vector<RgbImage>, std::string> TileImage(const RgbImage& image,
                                                            const ImageInputSpec& spec,
                                                            std::uint32_t source_width,
                                                            std::uint32_t source_height) {
  if (image.width == 0 || image.height == 0)
    return std::unexpected("an empty image cannot be tiled");
  const bool reduced = source_width != 0 || source_height != 0;
  const std::uint32_t src_w = reduced ? source_width : image.width;
  const std::uint32_t src_h = reduced ? source_height : image.height;
  auto plan = PlanTiles(src_w, src_h, spec);
  if (!plan) return std::unexpected(plan.error());
  // llama.cpp clip-model.h: overview tile uses PAD_NONE (stretched), while
  // refined grid uses spec.pad (PAD_CEIL).
  ImageInputSpec ov_spec = spec;
  ov_spec.pad = ResizePad::kNone;
  auto overview = FitImage(image, ov_spec, source_width, source_height);
  if (!overview) return std::unexpected(overview.error());
  std::vector<RgbImage> out;
  out.reserve(plan->tile_count);
  if (plan->grid_x > 0 && plan->grid_y > 0) {
    ImageInputSpec refined_spec = spec;
    refined_spec.width = plan->refined.width;
    refined_spec.height = plan->refined.height;
    refined_spec.align = 0;
    auto refined = FitImage(image, refined_spec, source_width, source_height);
    if (!refined) return std::unexpected(refined.error());
    const std::uint32_t tile = spec.width;
    for (std::uint32_t ty = 0; ty < plan->grid_y; ++ty) {
      for (std::uint32_t tx = 0; tx < plan->grid_x; ++tx) {
        RgbImage crop{.width = tile, .height = tile};
        crop.rgb.resize(std::size_t{tile} * tile * 3);
        for (std::uint32_t y = 0; y < tile; ++y) {
          const std::uint8_t* src =
              refined->rgb.data() +
              (((std::size_t{(ty * tile) + y} * refined->width) + (tx * tile)) * 3);
          std::uint8_t* dst = crop.rgb.data() + (std::size_t{y} * tile * 3);
          std::copy_n(src, std::size_t{tile} * 3, dst);
        }
        out.push_back(std::move(crop));
      }
    }
  }
  out.push_back(std::move(*overview));
  return out;
}

}  // namespace llmp::chat
