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
  // Qwen3-VL / Qwen3.5 (Qwen3VLProcessor.replace_video_token):
  // "<t.t seconds>" before each temporal pair's wrap, where t is the mean
  // timestamp (in seconds) of the pair's first and last frames.
  kSeconds,
  // Timestamp of the first frame in each temporal patch, after its image.
  kSecondsAfter,
};

// A model's video recipe (VisionContract::video).
struct VideoFrameSpec {
  std::uint32_t frames = 0;  // uniform count (fps == 0) or max_frames (fps > 0); 0: none
  std::uint32_t cells = 0;   // per-frame max cells (Gemma 4: 70; Qwen3-VL: max_video_tokens 768)
  std::uint32_t align = 0;   // a cell's side in pixels (patch x pool)
  VideoText text = VideoText::kNone;
  // Rate-based sampling (Qwen3-VL: fps = 2.0, min_frames = 4, temporal_patch = 2).
  // When fps == 0, uniform sampling of `frames` frames is used (Gemma 4).
  double fps = 0.0;
  std::uint32_t min_frames = 0;
  std::uint32_t temporal_patch = 1;    // frames collapsed per encoder span (1 or 2)
  std::uint64_t min_pixels = 0;        // smart_resize shortest_edge (0: unused)
  std::uint64_t max_pixels = 0;        // smart_resize longest_edge (0: unused)
  std::uint64_t max_frame_pixels = 0;  // per-frame encoder pixel cap (0: unbounded)
  // Extra begin/end wrap around the whole video's timestamped spans
  // (Qwen3VLProcessor's chat_template + replace_video_token).
  bool wrap_outer = false;
  ResizePad pad = ResizePad::kNone;
  // Served only once the model's video path has passed its reply-score gate
  // (G4, docs/experiments/m35-p5-video/bounds-g4.json). Set by the runtime
  // from the encoder's recipe family, never by the artifact (so that
  // qualifying a family does not re-import its towers); false refuses
  // video with a 400 (slice P5b flips it).
  bool qualified = false;
};

VideoFrameSpec VideoForDetail(VideoFrameSpec spec, const ImageInputSpec& input, ImageDetail detail);

// transformers' default_sample_indices_fn with num_frames: frame i of n at
// i * total / n (integer division), n at most `total` (where transformers
// refuses a video shorter than its num_frames, every frame is taken).
std::vector<std::uint64_t> UniformFrameIndices(std::uint64_t total, std::uint32_t n);

// Qwen3VLVideoProcessor.sample_frames: np.linspace(0, total - 1, n).round().astype(int).
std::vector<std::uint64_t> LinspaceFrameIndices(std::uint64_t total, std::uint32_t n);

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

// Per-frame bounds for a clip padded to whole temporal patches.
std::expected<ImageInputSpec, std::string> PaddedFrameInput(const VideoFrameSpec& spec,
                                                            std::uint32_t count);

// Qwen3VLVideoProcessor's smart_resize with cap_pixels_per_frame=True:
// per-frame pixel budget capped at min(cells * align^2, max_pixels / n) and
// floored at int(min_pixels * 1.05), then smart_resize to multiples of align.
std::expected<FittedSize, std::string> SmartResizeVideo(std::uint32_t num_frames,
                                                        std::uint32_t width, std::uint32_t height,
                                                        const VideoFrameSpec& spec);

// A frame's timestamp text (VideoText::kMmSs), from its index and the
// stream's frame rate (VideoMetadata.timestamps: index / fps).
std::string MmSs(std::uint64_t index, double fps);

// A temporal pair's timestamp text (VideoText::kSeconds): "<t.t seconds>"
// where t = (first / fps + second / fps) / 2.
std::string SecondsText(std::uint64_t first, std::uint64_t second, double fps);

// What a video becomes for a model: its sampled frames (padded to a multiple
// of temporal_patch by repeating the last index), each frame's fitted size
// and rows per span, and the text before each span.
struct VideoSampling {
  std::vector<std::uint64_t> indices;
  std::uint32_t sampled_frames = 0;  // unique sampled frames before temporal padding
  std::uint32_t temporal_patch = 1;  // frames per span (1 or 2)
  FittedSize frame{};
  std::uint32_t rows = 0;           // a span's rows (cells)
  std::vector<std::string> prefix;  // before each span's wrap
  std::size_t spans() const { return prefix.size(); }
};

// The sampling of a `total`-frame video of width x height at `fps`, its
// frames at most `most_frames` (the context's room; 0: the spec's).
std::expected<VideoSampling, std::string> SampleVideo(const VideoFrameSpec& spec,
                                                      std::uint32_t width, std::uint32_t height,
                                                      std::uint64_t total, double fps,
                                                      std::uint32_t most_frames = 0);

}  // namespace llmp::chat

#endif  // LLMP_CHAT_VIDEO_SAMPLE_H_
