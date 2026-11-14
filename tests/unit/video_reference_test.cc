// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
//
// Video against transformers' Gemma4VideoProcessor (slice P5,
// docs/experiments/m35-p5-video/bounds.json): G1, the sampled indices,
// timestamps, frame size and rows equal the processor's exactly; G2, each
// fitted frame is within 0.5 dB of the processor's frame in PSNR against the
// truth (the source frame resized by the processor's own resize), and ours
// against the processor's averages at least 35 dB; the dropped-frames and
// blank-video controls must fall outside G2.
//
// The goldens are made by tools/reference/video_gemma4_golden.sh. The
// committed clips (data/media/inputs/video) are checked against the committed
// index (data/media/golden/video-gemma4.json) as unit tests; every clip
// (1080p and odd sizes too) and the fitted-frame PNGs live on the Sparks under
// <models>/references/m35-p5/ and are checked by the `models`-labelled cases.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <span>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include "base/json.h"
#include "chat/image_decode.h"
#include "chat/image_preprocess.h"
#include "chat/media_decode.h"
#include "chat/video_sample.h"
#include "expected_error.h"
#include "v1_frozen.h"

namespace {

namespace fs = std::filesystem;
namespace json = llmp::base::json;
using namespace llmp::chat;
using namespace llmp::chat::media;

// The gemma4v recipe's video input (spec/mappings/vision_siglip.cc).
constexpr VideoFrameSpec kGemma4{.frames = 32, .cells = 70, .align = 48, .text = VideoText::kMmSs};

std::string ReadText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
std::vector<std::uint8_t> ReadBytes(const fs::path& path) {
  const auto text = ReadText(path);
  return {text.begin(), text.end()};
}

[[maybe_unused]] fs::path UnitData() {
  const char* dir = std::getenv("LLMP_TEST_DATA");
  return fs::path(dir != nullptr ? dir : "") / "media";
}
[[maybe_unused]] fs::path References() {
  return fs::path(llmp::test_support::StandingModelsDir()) / "references" / "m35-p5";
}

std::int64_t Int(const json::Value& v, std::string_view key) {
  auto m = v.find(key);
  return m && m->int64() ? *m->int64() : -1;
}

[[maybe_unused]] double Psnr(const std::uint8_t* a, const std::uint8_t* b, std::size_t n) {
  double sum = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = double(a[i]) - double(b[i]);
    sum += d * d;
  }
  return sum == 0 ? 99.0 : 10 * std::log10(255.0 * 255.0 * double(n) / sum);
}

// G1 for one clip: our header, then SampleVideo, against the processor's.
void CheckSampling(const json::Value& e, std::span<const std::uint8_t> bytes, VideoHeader* out) {
  const std::string name(e.find("name")->string());
  SCOPED_TRACE(name);
  auto header = InspectVideo(bytes, {});
  ASSERT_TRUE(header.has_value()) << llmp::test_support::Failed(header).value_or("");
  EXPECT_EQ(header->width, Int(e, "width"));
  EXPECT_EQ(header->height, Int(e, "height"));
  EXPECT_EQ(header->frames, static_cast<std::uint64_t>(Int(e, "total_frames")));
  EXPECT_DOUBLE_EQ(header->fps, *e.find("fps")->float64());
  auto s = SampleVideo(kGemma4, header->width, header->height, header->frames, header->fps);
  ASSERT_TRUE(s.has_value()) << s.error();
  const auto idx = *e.find("indices");
  const auto stamps = *e.find("timestamps");
  ASSERT_EQ(s->indices.size(), idx.size());
  ASSERT_EQ(s->prefix.size(), stamps.size());
  for (std::size_t i = 0; i < idx.size(); ++i) {
    EXPECT_EQ(s->indices[i], static_cast<std::uint64_t>(*idx.at(i).int64())) << i;
    // Gemma4Processor.replace_video_token: "MM:SS <boi>..." joined by " ".
    EXPECT_EQ(s->prefix[i], std::string(i == 0 ? "" : " ") + std::string(stamps.at(i).string()) + " ")
        << i;
  }
  EXPECT_EQ(s->frame.width, Int(e, "frame_width"));
  EXPECT_EQ(s->frame.height, Int(e, "frame_height"));
  EXPECT_EQ(s->rows, Int(e, "rows"));
  if (out != nullptr) *out = *header;
}

std::expected<json::Document, json::Error> Index(const fs::path& path) {
  return json::Parse(ReadText(path));
}

#ifndef LLMP_VIDEO_REFERENCE_MODELS
TEST(VideoReference, CommittedClipsSampleAsTheProcessor) {
  const auto doc = Index(UnitData() / "golden" / "video-gemma4.json");
  ASSERT_TRUE(doc.has_value());
  const auto files = *doc->root().find("files");
  int checked = 0;
  for (std::size_t i = 0; i < files.size(); ++i) {
    const auto e = files.at(i);
    const auto path = UnitData() / "inputs" / "video" / std::string(e.find("name")->string());
    if (!fs::exists(path)) continue;  // a clip kept only with the references
    CheckSampling(e, ReadBytes(path), nullptr);
    ++checked;
  }
  EXPECT_GE(checked, 8);
}
#else

class VideoReferenceModels : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!fs::exists(References() / "golden" / "index.json"))
      GTEST_SKIP() << "no video references at " << References();
  }
};

TEST_F(VideoReferenceModels, EveryClipSamplesAsTheProcessor) {
  const auto doc = Index(References() / "golden" / "index.json");
  ASSERT_TRUE(doc.has_value());
  const auto files = *doc->root().find("files");
  ASSERT_GE(files.size(), 18u);  // golden/inputs.json: the image has no AV1 encoder
  for (std::size_t i = 0; i < files.size(); ++i) {
    const auto e = files.at(i);
    CheckSampling(e, ReadBytes(References() / "inputs" / "video" / std::string(e.find("name")->string())),
                  nullptr);
  }
}

struct Frames {
  std::vector<std::uint8_t> rgb;  // frames stacked vertically
  std::size_t frame_bytes = 0;
};

Frames Png(const fs::path& path, std::uint32_t width, std::uint32_t height, std::size_t count) {
  const auto bytes = ReadBytes(path);
  auto im = DecodeImage(bytes, {.max_bytes = std::uint64_t{1} << 30,
                                .max_pixels = std::uint64_t{1} << 30,
                                .max_decode_bytes = std::uint64_t{1} << 32});
  EXPECT_TRUE(im.has_value()) << path;
  if (!im) return {};
  EXPECT_EQ(im->width, width);
  EXPECT_EQ(im->height, std::uint64_t{height} * count);
  return {.rgb = std::move(im->rgb), .frame_bytes = std::size_t{width} * height * 3};
}

TEST_F(VideoReferenceModels, FittedFramesAreAsCloseToTruthAsTheProcessors) {
  const auto doc = Index(References() / "golden" / "index.json");
  ASSERT_TRUE(doc.has_value());
  const auto files = *doc->root().find("files");
  for (std::size_t f = 0; f < files.size(); ++f) {
    const auto e = files.at(f);
    const std::string name(e.find("name")->string());
    SCOPED_TRACE(name);
    const auto bytes = ReadBytes(References() / "inputs" / "video" / name);
    VideoHeader header;
    CheckSampling(e, bytes, &header);
    auto s = SampleVideo(kGemma4, header.width, header.height, header.frames, header.fps);
    ASSERT_TRUE(s.has_value());
    const std::size_t n = s->indices.size();
    const auto ref = Png(References() / "golden" / (name + ".ref.png"), s->frame.width,
                         s->frame.height, n);
    const auto truth = Png(References() / "golden" / (name + ".truth.png"), s->frame.width,
                           s->frame.height, n);
    ASSERT_EQ(ref.rgb.size(), truth.rgb.size());
    ASSERT_EQ(ref.rgb.size(), ref.frame_bytes * n);
    std::vector<std::uint8_t> ours;
    ours.reserve(ref.rgb.size());
    std::function<std::expected<void, std::string>(std::size_t, RgbImage&&)> sink =
        [&](std::size_t, RgbImage&& frame) -> std::expected<void, std::string> {
      auto fitted = ResizeImage(frame, s->frame.width, s->frame.height, ResizeFilter::kBicubic);
      if (!fitted) return std::unexpected(fitted.error());
      ours.insert(ours.end(), fitted->rgb.begin(), fitted->rgb.end());
      return {};
    };
    auto decoded = DecodeVideoFrames(bytes, {.indices = s->indices, .width = header.width,
                                             .height = header.height, .sink = &sink});
    ASSERT_TRUE(decoded.has_value()) << decoded.error();
    ASSERT_EQ(ours.size(), ref.rgb.size());
    const std::size_t fb = ref.frame_bytes;
    // G2 for a candidate's frames: the worst margin to the processor's, and
    // the mean agreement with it.
    auto gate = [&](const std::vector<std::uint8_t>& cand, double* worst, double* agree) {
      *worst = std::numeric_limits<double>::infinity();
      double sum = 0;
      for (std::size_t i = 0; i < n; ++i) {
        const auto* c = cand.data() + i * fb;
        const auto* r = ref.rgb.data() + i * fb;
        const auto* t = truth.rgb.data() + i * fb;
        *worst = std::min(*worst, Psnr(c, t, fb) - Psnr(r, t, fb));
        sum += Psnr(c, r, fb);
      }
      *agree = sum / double(n);
    };
    double worst = 0, agree = 0;
    gate(ours, &worst, &agree);
    std::printf("[ video ] %s %zu frames %ux%u: worst margin to truth %+.3f dB, vs processor %.2f dB\n",
                name.c_str(), n, s->frame.width, s->frame.height, worst, agree);
    EXPECT_GE(worst, -0.5);
    EXPECT_GE(agree, 35.0);
    // Controls: every other sampled frame replaced by its neighbour, and a
    // grey video; each must fall outside G2.
    std::vector<std::uint8_t> dropped = ours, grey(ours.size(), 128);
    for (std::size_t i = 1; i < n; i += 2)
      std::copy_n(ours.data() + (i - 1) * fb, fb, dropped.data() + i * fb);
    double cw = 0, ca = 0;
    if (n > 1) {
      gate(dropped, &cw, &ca);
      std::printf("[ video ] %s dropped-frames control: %+.3f dB, %.2f dB\n", name.c_str(), cw, ca);
      EXPECT_TRUE(cw < -0.5 || ca < 35.0) << "the dropped-frames control passes G2";
    }
    gate(grey, &cw, &ca);
    EXPECT_TRUE(cw < -0.5 || ca < 35.0) << "the blank control passes G2";
  }
}

#endif  // LLMP_VIDEO_REFERENCE_MODELS

}  // namespace
