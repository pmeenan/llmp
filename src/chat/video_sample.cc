// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "chat/video_sample.h"

#include <algorithm>
#include <cmath>
#include <format>

namespace llmp::chat {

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
  return FittedSize{.width = static_cast<std::uint32_t>(tw), .height = static_cast<std::uint32_t>(th)};
}

std::string MmSs(std::uint64_t index, double fps) {
  // int(seconds // 60), int(seconds % 60): floors of a non-negative double.
  const double seconds = static_cast<double>(index) / fps;
  const auto minutes = static_cast<std::uint64_t>(std::floor(seconds / 60.0));
  const auto within = static_cast<std::uint64_t>(std::floor(std::fmod(seconds, 60.0)));
  return std::format("{:02d}:{:02d}", minutes, within);
}

std::expected<VideoSampling, std::string> SampleVideo(const VideoFrameSpec& spec,
                                                      std::uint32_t width, std::uint32_t height,
                                                      std::uint64_t total, double fps,
                                                      std::uint32_t most_frames) {
  if (spec.frames == 0 || spec.text != VideoText::kMmSs)
    return std::unexpected("this model takes no video");
  if (total == 0) return std::unexpected("the video holds no frames");
  if (!(fps > 0) || !std::isfinite(fps)) return std::unexpected("the video states no frame rate");
  // Its timestamps whole seconds in 64 bits (a container's rate is at
  // least 1 / INT_MAX, so FFmpeg's never come near).
  if (!(static_cast<double>(total) / fps < 9.0e18))
    return std::unexpected("the video's duration passes its timestamps' range");
  const std::uint32_t n =
      most_frames == 0 ? spec.frames : std::min(spec.frames, most_frames);
  if (n == 0) return std::unexpected("the context has no room for a video frame");
  auto size = AspectPreservingCellSize(width, height, spec.align, spec.cells);
  if (!size) return std::unexpected(size.error());
  VideoSampling out;
  out.indices = UniformFrameIndices(total, n);
  out.frame = *size;
  out.rows = (size->width / spec.align) * (size->height / spec.align);
  out.prefix.reserve(out.indices.size());
  for (std::size_t i = 0; i < out.indices.size(); ++i)
    out.prefix.push_back(std::format("{}{} ", i == 0 ? "" : " ", MmSs(out.indices[i], fps)));
  return out;
}

}  // namespace llmp::chat
