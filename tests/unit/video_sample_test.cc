// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Video frame sampling (slice P5) against transformers 5.22.1's own
// arithmetic: the expected values were computed by running
// Gemma4VideoProcessor's get_aspect_ratio_preserving_size,
// default_sample_indices_fn and Gemma4Processor.replace_video_token's
// timestamp format from that release's sources.

#include "chat/video_sample.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string_view>
#include <tuple>
#include <vector>

#include "chat/mp4_encode.h"

namespace chat = llmp::chat;

TEST(VideoSample, FrameSizesAreGemma4ProcessorsAtSeventyCells) {
  // (width, height) -> (fitted width, height, cells), 16 px patches pooled 3.
  const std::vector<
      std::tuple<std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>>
      cases{{1920, 1080, 528, 288, 66}, {1280, 720, 528, 288, 66}, {320, 240, 432, 336, 63},
            {3840, 2160, 528, 288, 66}, {100, 2000, 48, 1776, 37}, {4000, 30, 3360, 48, 70},
            {48, 48, 384, 384, 64},     {77, 51, 480, 288, 60}};
  for (const auto& [w, h, fw, fh, cells] : cases) {
    auto size = chat::AspectPreservingCellSize(w, h, 48, 70);
    ASSERT_TRUE(size.has_value()) << w << "x" << h << ": " << size.error();
    EXPECT_EQ(size->width, fw) << w << "x" << h;
    EXPECT_EQ(size->height, fh) << w << "x" << h;
    EXPECT_EQ((size->width / 48) * (size->height / 48), cells) << w << "x" << h;
  }
  EXPECT_FALSE(chat::AspectPreservingCellSize(0, 10, 48, 70));
}

TEST(VideoSample, UniformIndicesAreTransformersDefaultSampler) {
  const auto a = chat::UniformFrameIndices(300, 32);
  ASSERT_EQ(a.size(), 32U);
  EXPECT_EQ((std::vector<std::uint64_t>(a.begin(), a.begin() + 6)),
            (std::vector<std::uint64_t>{0, 9, 18, 28, 37, 46}));
  const auto b = chat::UniformFrameIndices(1000, 32);
  EXPECT_EQ((std::vector<std::uint64_t>(b.begin(), b.begin() + 6)),
            (std::vector<std::uint64_t>{0, 31, 62, 93, 125, 156}));
  // Shorter than its frames: every frame (transformers refuses).
  EXPECT_EQ(chat::UniformFrameIndices(31, 32).size(), 31U);
  // A frame-count bomb's indices stay exact past 2^32 frames.
  const auto c = chat::UniformFrameIndices(std::uint64_t{1} << 40, 32);
  EXPECT_EQ(c.back(), (std::uint64_t{31} << 40) / 32);
}

TEST(VideoSample, TimestampsAreMinutesAndSeconds) {
  EXPECT_EQ(chat::MmSs(0, 29.97), "00:00");
  EXPECT_EQ(chat::MmSs(1798, 29.97), "00:59");
  EXPECT_EQ(chat::MmSs(1799, 29.97), "01:00");
  EXPECT_EQ(chat::MmSs(3600, 29.97), "02:00");
  EXPECT_EQ(chat::MmSs(6000 * 60 * 30, 30.0), "6000:00");
}

TEST(VideoSample, ASamplingsFramesAreSpacedTimestamped) {
  const chat::VideoFrameSpec spec{
      .frames = 32, .cells = 70, .align = 48, .text = chat::VideoText::kMmSs};
  auto s = chat::SampleVideo(spec, 1920, 1080, 300, 30.0);
  ASSERT_TRUE(s.has_value()) << s.error();
  EXPECT_EQ(s->indices.size(), 32U);
  EXPECT_EQ(s->rows, 66U);
  ASSERT_EQ(s->prefix.size(), 32U);
  EXPECT_EQ(s->prefix[0], "00:00 ");
  EXPECT_EQ(s->prefix[1], " 00:00 ");
  EXPECT_EQ(s->prefix[31], " 00:09 ");  // frame 290 at 30 fps
  EXPECT_FALSE(chat::SampleVideo(spec, 1920, 1080, 300, 0.0));
  EXPECT_FALSE(chat::SampleVideo(chat::VideoFrameSpec{}, 1920, 1080, 300, 30.0));
}

TEST(VideoSample, RatesWithoutTimestampsAreRefused) {
  constexpr chat::VideoFrameSpec spec{
      .frames = 32, .cells = 70, .align = 48, .text = chat::VideoText::kMmSs};
  EXPECT_FALSE(chat::SampleVideo(spec, 320, 240, 50, 0.0).has_value());
  EXPECT_FALSE(
      chat::SampleVideo(spec, 320, 240, 50, std::numeric_limits<double>::quiet_NaN()).has_value());
  // A rate so small the timestamps pass 64 bits.
  EXPECT_FALSE(chat::SampleVideo(spec, 320, 240, 50, 1e-300).has_value());
  EXPECT_TRUE(chat::SampleVideo(spec, 320, 240, 50, 1.0 / 2147483647.0).has_value());
}

TEST(VideoSample, GlmTemporalPairsHaveTrailingSeconds) {
  constexpr chat::VideoFrameSpec spec{.frames = 2048,
                                      .cells = 240000,
                                      .align = 28,
                                      .text = chat::VideoText::kSecondsAfter,
                                      .fps = 2.0,
                                      .min_frames = 2,
                                      .temporal_patch = 2,
                                      .min_pixels = 25088,
                                      .max_pixels = 376320000,
                                      .max_frame_pixels = 6272000,
                                      .wrap_outer = true,
                                      .pad = chat::ResizePad::kBottomRight};
  auto sample = chat::SampleVideo(spec, 448, 448, 10, 4.0);
  ASSERT_TRUE(sample) << sample.error();
  EXPECT_EQ(sample->indices, (std::vector<std::uint64_t>{0, 2, 4, 6, 9, 9}));
  EXPECT_EQ(sample->prefix,
            (std::vector<std::string>{"0.0 seconds", "1.0 seconds", "2.0 seconds"}));
  EXPECT_EQ(sample->rows, 256U);
  auto odd = chat::SampleVideo(spec, 448, 40, 5, 2.0);
  ASSERT_TRUE(odd);
  EXPECT_EQ(odd->indices, (std::vector<std::uint64_t>{0, 1, 2, 3, 4, 4}));
  EXPECT_EQ(odd->frame.width, 448U);
  EXPECT_EQ(odd->frame.height, 56U);
  auto tight = spec;
  tight.max_pixels = 5 * 448 * 448;
  auto bounded = chat::SampleVideo(tight, 448, 448, 5, 2.0);
  ASSERT_TRUE(bounded);
  EXPECT_EQ(bounded->frame.width, 392U);
  EXPECT_EQ(bounded->frame.height, 392U);
}

TEST(VideoSample, GlmImageAndFramePadRightAndBottom) {
  chat::ImageInputSpec input{.pad = chat::ResizePad::kBottomRight,
                             .align = 28,
                             .min_pixels = 12544,
                             .max_pixels = 6272000};
  for (auto width : {447U, 448U}) {
    chat::RgbImage source{
        .width = width, .height = 40, .rgb = std::vector<std::uint8_t>(width * 40 * 3, 255)};
    auto image = chat::FitImage(source, input);
    ASSERT_TRUE(image);
    ASSERT_EQ(image->width, 448U);
    ASSERT_EQ(image->height, 56U);
    EXPECT_EQ(image->rgb.front(), 255);
    EXPECT_EQ(image->rgb[(39 * 448 + width - 1) * 3], 255);
    EXPECT_EQ(image->rgb[(39 * 448 + width) * 3], 0);
    EXPECT_EQ(image->rgb[40 * 448 * 3], 0);
  }
}

TEST(VideoSample, Qwen3VlSamplingAndTimestampsMatchProcessor) {
  // Qwen3VLVideoProcessor defaults for Qwen3.8-27B: 2 fps, min 4, max 768,
  // temporal_patch 2, align 32, cells 768, min_pixels 4096, max_pixels 25165824.
  constexpr chat::VideoFrameSpec qwen{.frames = 768,
                                      .cells = 768,
                                      .align = 32,
                                      .text = chat::VideoText::kSeconds,
                                      .fps = 2.0,
                                      .min_frames = 4,
                                      .temporal_patch = 2,
                                      .min_pixels = 4096,
                                      .max_pixels = 25165824,
                                      .max_frame_pixels = 2304ULL * 32 * 32,
                                      .wrap_outer = true};
  // 10 frames at 4 fps (2.5 s): target = int(10/4 * 2) = 5 (odd -> padded to 6 -> 3 spans).
  // np.linspace(0, 9, 5).round() = [0, 2, 4, 7, 9], padded -> [0, 2, 4, 7, 9, 9].
  // timestamps: (0+2)/8=0.25 -> <0.2 seconds>, (4+7)/8=1.375 -> <1.4 seconds>,
  // (9+9)/8=2.25 -> <2.2 seconds>.
  auto odd = chat::SampleVideo(qwen, 320, 240, 10, 4.0);
  ASSERT_TRUE(odd.has_value()) << odd.error();
  EXPECT_EQ(odd->sampled_frames, 5U);
  EXPECT_EQ(odd->temporal_patch, 2U);
  EXPECT_EQ(odd->indices, (std::vector<std::uint64_t>{0, 2, 4, 7, 9, 9}));
  EXPECT_EQ(odd->frame.width, 320U);
  EXPECT_EQ(odd->frame.height, 256U);  // round(240/32)*32 = 8*32 = 256
  EXPECT_EQ(odd->rows, 80U);
  ASSERT_EQ(odd->spans(), 3U);
  EXPECT_EQ(odd->prefix[0], "<0.2 seconds>");
  EXPECT_EQ(odd->prefix[1], "<1.4 seconds>");
  EXPECT_EQ(odd->prefix[2], "<2.2 seconds>");

  // 32 frames at 4 fps (8 s): target = 16 frames (even -> 8 spans), 640x480 stays 640x480.
  auto ev = chat::SampleVideo(qwen, 640, 480, 32, 4.0);
  ASSERT_TRUE(ev.has_value()) << ev.error();
  EXPECT_EQ(ev->sampled_frames, 16U);
  EXPECT_EQ(ev->indices.size(), 16U);
  EXPECT_EQ(ev->spans(), 8U);
  EXPECT_EQ(ev->frame.width, 640U);
  EXPECT_EQ(ev->frame.height, 480U);
  EXPECT_EQ(ev->rows, 300U);

  // Context budget cap (most_frames = 4): caps to 4 frames (2 spans).
  auto capped = chat::SampleVideo(qwen, 640, 480, 32, 4.0, 4);
  ASSERT_TRUE(capped.has_value()) << capped.error();
  EXPECT_EQ(capped->sampled_frames, 4U);
  EXPECT_EQ(capped->spans(), 2U);

  // 1080p capped per frame to <= 768 cells (cap_pixels_per_frame=True).
  auto hd = chat::SampleVideo(qwen, 1920, 1080, 40, 25.0);
  ASSERT_TRUE(hd.has_value()) << hd.error();
  EXPECT_LE(hd->rows, 768U);
  EXPECT_EQ(hd->frame.width % 32U, 0U);
  EXPECT_EQ(hd->frame.height % 32U, 0U);
}

TEST(Mp4Encode, RejectsDimensionRateAndExtentOverflows) {
  const std::vector<std::uint8_t> dummy(64, 128);
  // 16-bit ISO-BMFF dimension limit (width/height > 65535)
  EXPECT_FALSE(chat::EncodeMp4Rgb8(dummy, 65536, 1, 1, 24).has_value());
  EXPECT_FALSE(chat::EncodeMp4Rgb8(dummy, 1, 65536, 1, 24).has_value());
  // 32-bit timescale / duration overflow (fps * 1000 or num_frames * 1000)
  constexpr std::uint32_t kOver = (std::numeric_limits<std::uint32_t>::max() / 1000U) + 1U;
  EXPECT_FALSE(chat::EncodeMp4Rgb8(dummy, 2, 2, 1, kOver).has_value());
  EXPECT_FALSE(chat::EncodeMp4Rgb8(dummy, 2, 2, kOver, 24).has_value());
  // Extent mismatch / zero parameters
  EXPECT_FALSE(chat::EncodeMp4Rgb8(dummy, 0, 8, 1, 24).has_value());
  EXPECT_FALSE(chat::EncodeMp4Rgb8(dummy, 8, 8, 1, 24).has_value());
  // Valid small 8x8x2 MP4 produces fast-start ftyp + moov + mdat
  const std::vector<std::uint8_t> rgb(8U * 8U * 3U * 2U, 96);
  auto mp4 = chat::EncodeMp4Rgb8(rgb, 8, 8, 2, 24);
  ASSERT_TRUE(mp4.has_value()) << mp4.error();
  ASSERT_GT(mp4->size(), 64U);
  const std::string_view sv(reinterpret_cast<const char*>(mp4->data()), mp4->size());
  EXPECT_EQ(sv.substr(4, 4), "ftyp");
  EXPECT_NE(sv.find("moov"), std::string_view::npos);
  EXPECT_NE(sv.find("mdat"), std::string_view::npos);
}

TEST(VideoSample, LowDetailCapsFrameAreaAndHalvesRateWithMinimum) {
  const chat::VideoFrameSpec spec{.frames = 128,
                                  .cells = 768,
                                  .align = 32,
                                  .text = chat::VideoText::kSeconds,
                                  .fps = 2,
                                  .min_frames = 4,
                                  .temporal_patch = 2,
                                  .min_pixels = 4096,
                                  .max_pixels = 25165824};
  const chat::ImageInputSpec input{.align = 32, .min_pixels = 16384, .max_pixels = 1048576};
  const auto low = chat::VideoForDetail(spec, input, chat::ImageDetail::kLow);
  EXPECT_EQ(low.max_frame_pixels, input.min_pixels);
  EXPECT_EQ(low.fps, 1);
  const auto sample = chat::SampleVideo(low, 1280, 720, 300, 30);
  ASSERT_TRUE(sample) << sample.error();
  EXPECT_EQ(sample->sampled_frames, 10U);
  EXPECT_LE(sample->frame.width * sample->frame.height, input.min_pixels);
  const auto wide = chat::SampleVideo(low, 4096, 32, 300, 30);
  ASSERT_TRUE(wide);
  EXPECT_LE(wide->frame.width * wide->frame.height, input.min_pixels);
  const auto brief = chat::SampleVideo(low, 1280, 720, 30, 30);
  ASSERT_TRUE(brief);
  EXPECT_EQ(brief->sampled_frames, 4U);
  for (auto detail : {chat::ImageDetail::kAuto, chat::ImageDetail::kHigh}) {
    auto full = chat::SampleVideo(chat::VideoForDetail(spec, input, detail), 1280, 720, 300, 30);
    ASSERT_TRUE(full);
    EXPECT_EQ(full->sampled_frames, 20U);
    EXPECT_GT(full->rows, sample->rows);
  }
}

TEST(VideoSample, LowDetailPaddedMinimumRespectsFrameCap) {
  const chat::VideoFrameSpec spec{.align = 28,
                                  .min_pixels = 25088,
                                  .max_frame_pixels = 6272000,
                                  .pad = chat::ResizePad::kBottomRight};
  const auto low =
      chat::VideoForDetail(spec, {.align = 28, .min_pixels = 12544}, chat::ImageDetail::kLow);
  auto frame = chat::SmartResizeVideo(2, 56, 112, low);
  ASSERT_TRUE(frame);
  EXPECT_LE(frame->width * frame->height, 12544U);
  const auto tiny =
      chat::VideoForDetail(spec, {.align = 28, .min_pixels = 1}, chat::ImageDetail::kLow);
  EXPECT_EQ(tiny.max_frame_pixels, spec.max_frame_pixels);
}
