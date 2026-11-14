// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Video frame sampling (slice P5): which of a video's frames a model sees,
// at what size, and the text around each, as its reference video processor
// chooses them (transformers 5.22.1's video processors; the model's
// image.input video_* parameters carry its choices as data).
//
// Pure arithmetic over a video's header (media::VideoHeader): no decode.

#ifndef LLMP_CHAT_VIDEO_SAMPLE_H_
#define LLMP_CHAT_VIDEO_SAMPLE_H_

#include <cstdint>
#include <expected>
#include <string>
#include <vector>

#include "chat/image_preprocess.h"

namespace llmp::chat {

// The text around a frame's rows.
enum class VideoText : std::uint8_t {
  kNone,
  // Gemma 4 (Gemma4Processor.replace_video_token): "MM:SS " before each
  // frame's wrap, the frames joined by one space; MM the whole minutes
  // (at least two digits), SS the whole seconds within the minute.
  kMmSs,
};

// A model's video recipe (VisionContract::video).
struct VideoFrameSpec {
  std::uint32_t frames = 0;  // uniform frames sampled (0: no video)
  std::uint32_t cells = 0;   // a frame's most cells (soft tokens)
  std::uint32_t align = 0;   // a cell's side in pixels (patch x pool)
  VideoText text = VideoText::kNone;
  // Served only once the model's video path has passed its reply-score gate
  // (G4, docs/experiments/m35-p5-video/bounds-g4.json). Set by the runtime
  // from the encoder's recipe family, never by the artifact (so that
  // qualifying a family does not re-import its towers); false refuses
  // video with a 400 (slice P5b flips it).
  bool qualified = false;
};

// transformers' default_sample_indices_fn with num_frames: frame i of n at
// i * total / n (integer division), n at most `total` (where transformers
// refuses a video shorter than its num_frames, every frame is taken).
std::vector<std::uint64_t> UniformFrameIndices(std::uint64_t total, std::uint32_t n);

// Gemma4VideoProcessor's get_aspect_ratio_preserving_size: the largest
// size, each side a multiple of `align`, within `cells` x align^2 pixels,
// scaled from height x width by sqrt(target / pixels) (up or down) and
// floored; a side floored to zero takes one cell and the other its aspect
// in cells, at most (cells / 1) cells long. Refused where transformers
// raises (both sides zero, or past the budget).
std::expected<FittedSize, std::string> AspectPreservingCellSize(std::uint32_t width,
                                                                std::uint32_t height,
                                                                std::uint32_t align,
                                                                std::uint32_t cells);

// A frame's timestamp text (VideoText::kMmSs), from its index and the
// stream's frame rate (VideoMetadata.timestamps: index / fps).
std::string MmSs(std::uint64_t index, double fps);

// What a video becomes for a model: its sampled frames, each frame's
// fitted size and rows, and the text before each frame.
struct VideoSampling {
  std::vector<std::uint64_t> indices;
  FittedSize frame{};
  std::uint32_t rows = 0;            // a frame's rows (cells)
  std::vector<std::string> prefix;   // before each frame's wrap
};

// The sampling of a `total`-frame video of width x height at `fps`, its
// frames at most `most_frames` (the context's room; 0: the spec's).
std::expected<VideoSampling, std::string> SampleVideo(const VideoFrameSpec& spec,
                                                      std::uint32_t width, std::uint32_t height,
                                                      std::uint64_t total, double fps,
                                                      std::uint32_t most_frames = 0);

}  // namespace llmp::chat

#endif  // LLMP_CHAT_VIDEO_SAMPLE_H_
