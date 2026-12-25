// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "chat/video_sample.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>

namespace llmp::chat {

VideoFrameSpec VideoForDetail(VideoFrameSpec spec, const ImageInputSpec& input,
                              ImageDetail detail) {
  if (detail != ImageDetail::kLow) return spec;
  if (spec.fps > 0)
    spec.fps = std::max(spec.fps * 0.5, std::numeric_limits<double>::denorm_min());
  else if (spec.text == VideoText::kSeconds || spec.text == VideoText::kSecondsAfter)
    spec.fps = 1.0;
  const auto limit = DetailMostPixels(input, detail);
  // A one-cell image minimum is only an alignment constraint. Keep the
  // tower's normal spatial budget in that case and reduce the rate alone.
  const auto cell = std::uint64_t{spec.align} * spec.align;
  if (cell && limit / cell > 1) {
    if (!spec.max_frame_pixels || spec.max_frame_pixels > limit) spec.max_frame_pixels = limit;
    if (spec.cells > limit / cell) spec.cells = static_cast<std::uint32_t>(limit / cell);
  }
  return spec;
}

std::vector<std::uint64_t> UniformFrameIndices(std::uint64_t total, std::uint32_t n) {
  const std::uint64_t count = std::min<std::uint64_t>(total, n);
  std::vector<std::uint64_t> out;
  out.reserve(count);
  // i * total / count without overflow: total < 2^63 and i < 2^32 would
  // not overflow 128 bits.
  for (std::uint64_t i = 0; i < count; ++i)
    out.push_back(static_cast<std::uint64_t>((static_cast<unsigned __int128>(i) * total) / count));
  return out;
}

std::vector<std::uint64_t> LinspaceFrameIndices(std::uint64_t total, std::uint32_t n) {
  const std::uint64_t count = std::min<std::uint64_t>(total, n);
  std::vector<std::uint64_t> out;
  out.reserve(count);
  if (count == 0) return out;
  if (count == 1) {
    out.push_back(0);
    return out;
  }
  const double span = static_cast<double>(total - 1);
  const double denom = static_cast<double>(count - 1);
  for (std::uint64_t i = 0; i < count; ++i) {
    const double pos = (static_cast<double>(i) * span) / denom;
    // IEEE 754 round-half-to-even, matching np.linspace(...).round().astype(int).
    const auto rounded = static_cast<std::uint64_t>(std::nearbyint(pos));
    out.push_back(std::min(rounded, total - 1));
  }
  return out;
}

std::expected<ImageInputSpec, std::string> PaddedFrameInput(const VideoFrameSpec& spec,
                                                            std::uint32_t count) {
  const auto temporal = std::max(1U, spec.temporal_patch);
  const auto frames =
      ((std::uint64_t{std::max(count, temporal)} + temporal - 1) / temporal) * temporal;
  auto cap = spec.max_pixels ? spec.max_pixels / frames : spec.max_frame_pixels;
  if (spec.max_frame_pixels) cap = std::min(cap, spec.max_frame_pixels);
  if (spec.align == 0 ||
      ((spec.max_pixels || spec.max_frame_pixels) && cap < std::uint64_t{spec.align} * spec.align))
    return std::unexpected("video exceeds its pixel budget");
  return ImageInputSpec{.pad = spec.pad,
                        .align = spec.align,
                        .min_pixels = spec.min_pixels / frames + (spec.min_pixels % frames != 0),
                        .max_pixels = cap};
}
std::expected<FittedSize, std::string> SmartResizeVideo(std::uint32_t num_frames,
                                                        std::uint32_t width, std::uint32_t height,
                                                        const VideoFrameSpec& spec) {
  if (width == 0 || height == 0) return std::unexpected("an empty frame cannot be resized");
  if (spec.align == 0) return std::unexpected("a video input without a cell size");
  const std::uint32_t factor = spec.align;
  const std::uint32_t temporal = std::max<std::uint32_t>(1, spec.temporal_patch);
  const std::uint32_t n = std::max(num_frames, temporal);
  double h = static_cast<double>(height);
  double w = static_cast<double>(width);
  if (spec.pad == ResizePad::kBottomRight) {
    auto input = PaddedFrameInput(spec, n);
    if (!input) return std::unexpected(input.error());
    return FitSizeOf(width, height, *input);
  }
  if (h < factor || w < factor) {
    const double scale = std::max(static_cast<double>(factor) / h, static_cast<double>(factor) / w);
    h = std::floor(h * scale);
    w = std::floor(w * scale);
  }
  if (std::max(h, w) / std::min(h, w) > 200.0)
    return std::unexpected("the video frame's aspect ratio exceeds 200");
  const std::uint64_t factor_sq = std::uint64_t{factor} * factor;
  const std::uint64_t min_pixels = spec.min_pixels > 0 ? spec.min_pixels : factor_sq;
  std::uint64_t max_pixels = spec.max_pixels;
  if (spec.cells > 0) {
    std::uint64_t frame_cap = 0;
    if (__builtin_mul_overflow(std::uint64_t{spec.cells}, factor_sq, &frame_cap))
      return std::unexpected("the video cell budget overflows");
    if (spec.max_frame_pixels > 0) frame_cap = std::min(frame_cap, spec.max_frame_pixels);
    const std::uint64_t even_share = max_pixels > 0 ? (max_pixels / n) : frame_cap;
    const auto floor_px = static_cast<std::uint64_t>(static_cast<double>(min_pixels) * 1.05);
    const std::uint64_t pixels_per_frame = std::max(std::min(frame_cap, even_share), floor_px);
    if (__builtin_mul_overflow(pixels_per_frame, std::uint64_t{n}, &max_pixels))
      max_pixels = std::numeric_limits<std::uint64_t>::max();
  } else if (spec.max_frame_pixels > 0) {
    std::uint64_t cap_total = 0;
    if (!__builtin_mul_overflow(spec.max_frame_pixels, std::uint64_t{n}, &cap_total) &&
        (max_pixels == 0 || max_pixels > cap_total))
      max_pixels = cap_total;
  }
  auto h_bar = static_cast<std::uint64_t>(std::nearbyint(h / factor)) * factor;
  auto w_bar = static_cast<std::uint64_t>(std::nearbyint(w / factor)) * factor;
  const auto t_bar =
      static_cast<std::uint64_t>(std::nearbyint(static_cast<double>(n) / temporal)) * temporal;
  std::uint64_t hw_bar = 0;
  std::uint64_t thw_bar = 0;
  const bool thw_overflow = __builtin_mul_overflow(h_bar, w_bar, &hw_bar) ||
                            __builtin_mul_overflow(t_bar, hw_bar, &thw_bar);
  if (max_pixels > 0 && (thw_overflow || thw_bar > max_pixels)) {
    const double beta =
        std::sqrt((static_cast<double>(n) * h * w) / static_cast<double>(max_pixels));
    h_bar = std::max<std::uint64_t>(
        factor, static_cast<std::uint64_t>(std::floor(h / beta / factor)) * factor);
    w_bar = std::max<std::uint64_t>(
        factor, static_cast<std::uint64_t>(std::floor(w / beta / factor)) * factor);
  } else if (!thw_overflow && thw_bar < min_pixels) {
    const double beta =
        std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(n) * h * w));
    h_bar = static_cast<std::uint64_t>(std::ceil(h * beta / factor)) * factor;
    w_bar = static_cast<std::uint64_t>(std::ceil(w * beta / factor)) * factor;
  }
  std::uint64_t final_hw = 0;
  if (spec.max_frame_pixels > 0 &&
      (__builtin_mul_overflow(h_bar, w_bar, &final_hw) || final_hw > spec.max_frame_pixels)) {
    const double beta = std::sqrt((static_cast<double>(h_bar) * static_cast<double>(w_bar)) /
                                  static_cast<double>(spec.max_frame_pixels));
    h_bar = std::max<std::uint64_t>(
        factor, static_cast<std::uint64_t>(std::floor(static_cast<double>(h_bar) / beta / factor)) *
                    factor);
    w_bar = std::max<std::uint64_t>(
        factor, static_cast<std::uint64_t>(std::floor(static_cast<double>(w_bar) / beta / factor)) *
                    factor);
    // Rounding the short side up to one cell can push a panoramic frame
    // back over its cap. Limit the other side to whole cells that still fit.
    const auto longest = spec.max_frame_pixels / factor_sq * factor;
    w_bar = std::min(w_bar, longest);
    h_bar = std::min(h_bar, longest);
  }
  if (w_bar == 0 || h_bar == 0 || w_bar > 65536 || h_bar > 65536)
    return std::unexpected(
        std::format("a {} x {} video frame does not fit the encoder", width, height));
  return FittedSize{.width = static_cast<std::uint32_t>(w_bar),
                    .height = static_cast<std::uint32_t>(h_bar)};
}

std::expected<FittedSize, std::string> AspectPreservingCellSize(std::uint32_t width,
                                                                std::uint32_t height,
                                                                std::uint32_t align,
                                                                std::uint32_t cells) {
  if (width == 0 || height == 0) return std::unexpected("an empty frame cannot be resized");
  if (align == 0 || cells == 0) return std::unexpected("a video input without a cell size");
  // Python's float (double) arithmetic, as transformers computes it.
  const double total = static_cast<double>(width) * static_cast<double>(height);
  const double target = static_cast<double>(cells) * static_cast<double>(align) * align;
  const double factor = std::sqrt(target / total);
  const double side = align;
  auto th = static_cast<std::uint64_t>(std::floor(factor * height / side)) * align;
  auto tw = static_cast<std::uint64_t>(std::floor(factor * width / side)) * align;
  if (th == 0 && tw == 0) return std::unexpected("the frame fits no cell");
  const std::uint64_t most_side = std::uint64_t{cells} * align;
  if (th == 0) {
    th = align;
    tw = std::min<std::uint64_t>((width / height) * std::uint64_t{align}, most_side);
  } else if (tw == 0) {
    tw = align;
    th = std::min<std::uint64_t>((height / width) * std::uint64_t{align}, most_side);
  }
  if (static_cast<double>(th * tw) > target || tw == 0 || th == 0 || tw > 65536 || th > 65536)
    return std::unexpected(
        std::format("a {} x {} frame does not fit {} cells", width, height, cells));
  return FittedSize{.width = static_cast<std::uint32_t>(tw),
                    .height = static_cast<std::uint32_t>(th)};
}

std::string MmSs(std::uint64_t index, double fps) {
  // int(seconds // 60), int(seconds % 60): floors of a non-negative double.
  const double seconds = static_cast<double>(index) / fps;
  const auto minutes = static_cast<std::uint64_t>(std::floor(seconds / 60.0));
  const auto within = static_cast<std::uint64_t>(std::floor(std::fmod(seconds, 60.0)));
  return std::format("{:02d}:{:02d}", minutes, within);
}

std::string SecondsText(std::uint64_t first, std::uint64_t second, double fps) {
  const double t = ((static_cast<double>(first) / fps) + (static_cast<double>(second) / fps)) / 2.0;
  return std::format("<{:.1f} seconds>", t);
}

std::expected<VideoSampling, std::string> SampleVideo(const VideoFrameSpec& spec,
                                                      std::uint32_t width, std::uint32_t height,
                                                      std::uint64_t total, double fps,
                                                      std::uint32_t most_frames) {
  const bool after = spec.text == VideoText::kSecondsAfter;
  if (spec.frames == 0 ||
      (!after && spec.text != VideoText::kMmSs && spec.text != VideoText::kSeconds))
    return std::unexpected("this model takes no video");
  if (total == 0) return std::unexpected("the video holds no frames");
  if (!(fps > 0) || !std::isfinite(fps)) return std::unexpected("the video states no frame rate");
  // Its timestamps whole seconds in 64 bits (a container's rate is at
  // least 1 / INT_MAX, so FFmpeg's never come near).
  if (!(static_cast<double>(total) / fps < 9.0e18))
    return std::unexpected("the video's duration passes its timestamps' range");
  if (after || spec.text == VideoText::kSeconds) {
    const std::uint32_t temporal = std::max<std::uint32_t>(1, spec.temporal_patch);
    const double target_fps = spec.fps > 0.0 ? spec.fps : 2.0;
    const double raw = (static_cast<double>(total) / fps) * target_fps;
    const auto target = raw >= static_cast<double>(spec.frames)
                            ? std::uint64_t{spec.frames}
                            : static_cast<std::uint64_t>(std::floor(raw));
    std::uint64_t n =
        std::min<std::uint64_t>(std::max<std::uint64_t>(target, spec.min_frames), spec.frames);
    n = std::min<std::uint64_t>(n, total);
    if (most_frames > 0) n = std::min<std::uint64_t>(n, most_frames);
    if (n == 0) return std::unexpected("the context has no room for a video frame");
    auto size = SmartResizeVideo(static_cast<std::uint32_t>(n), width, height, spec);
    if (!size) return std::unexpected(size.error());
    VideoSampling out;
    if (after) {
      // The GLM processor floors the evenly spaced indices.
      out.indices.reserve(n);
      for (std::uint64_t i = 0; i < n; ++i)
        out.indices.push_back(
            n == 1 ? 0
                   : static_cast<std::uint64_t>((static_cast<unsigned __int128>(i) * (total - 1)) /
                                                (n - 1)));
    } else {
      out.indices = LinspaceFrameIndices(total, static_cast<std::uint32_t>(n));
    }
    out.sampled_frames = static_cast<std::uint32_t>(out.indices.size());
    out.temporal_patch = temporal;
    while (out.indices.size() % temporal != 0) out.indices.push_back(out.indices.back());
    out.frame = *size;
    out.rows = (size->width / spec.align) * (size->height / spec.align);
    const std::size_t spans = out.indices.size() / temporal;
    out.prefix.reserve(spans);
    for (std::size_t s = 0; s < spans; ++s) {
      const std::uint64_t first = out.indices[s * temporal];
      const std::uint64_t last = out.indices[(s * temporal) + temporal - 1];
      out.prefix.push_back(
          after ? std::format("{:.1f} seconds", std::floor(static_cast<double>(first) / fps))
                : SecondsText(first, last, fps));
    }
    return out;
  }
  const std::uint32_t n = most_frames == 0 ? spec.frames : std::min(spec.frames, most_frames);
  if (n == 0) return std::unexpected("the context has no room for a video frame");
  auto size = AspectPreservingCellSize(width, height, spec.align, spec.cells);
  if (!size) return std::unexpected(size.error());
  VideoSampling out;
  out.indices = UniformFrameIndices(total, n);
  out.sampled_frames = static_cast<std::uint32_t>(out.indices.size());
  out.temporal_patch = 1;
  out.frame = *size;
  out.rows = (size->width / spec.align) * (size->height / spec.align);
  out.prefix.reserve(out.indices.size());
  for (std::size_t i = 0; i < out.indices.size(); ++i)
    out.prefix.push_back(std::format("{}{} ", i == 0 ? "" : " ", MmSs(out.indices[i], fps)));
  return out;
}

}  // namespace llmp::chat
