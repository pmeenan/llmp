// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Video frame sampling (slice P5) against transformers 5.22.1's own
// arithmetic: the expected values were computed by running
// Gemma4VideoProcessor's get_aspect_ratio_preserving_size,
// default_sample_indices_fn and Gemma4Processor.replace_video_token's
// timestamp format from that release's sources.

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

#include "chat/video_sample.h"

namespace chat = llmp::chat;

TEST(VideoSample, FrameSizesAreGemma4ProcessorsAtSeventyCells) {
  // (width, height) -> (fitted width, height, cells), 16 px patches pooled 3.
  const std::vector<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
                               std::uint32_t>>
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
