// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// MediaIn: the FFmpeg decoders against the independent reference (Pillow,
// pillow-heif, soundfile in llmp-media-reference:20261114; fixtures and
// goldens in data/media, made by tools/reference/media_golden.sh), under the
// bounds written before the first run (docs/experiments/m35-mediain/
// bounds.json). In the copyleft-disabled profile (no media module) the same
// inputs are refused by name, and PNG and JPEG still decode.

#include "chat/media_decode.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include "chat/audio.h"
#include "chat/image_decode.h"
#include "expected_error.h"

namespace llmp::chat {
namespace {

namespace fs = std::filesystem;

template <typename T>
std::string Why(const std::expected<T, std::string>& result) {
  return test_support::Failed(result).value_or("");
}

fs::path Data() {
  const char* dir = std::getenv("LLMP_TEST_DATA");
  return fs::path(dir != nullptr ? dir : "") / "media";
}

std::vector<std::uint8_t> Read(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  EXPECT_TRUE(in) << path;
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::vector<std::uint8_t> Image(const std::string& name) {
  return Read(Data() / "inputs" / "images" / name);
}
std::vector<std::uint8_t> Clip(const std::string& name) {
  return Read(Data() / "inputs" / "audio" / name);
}

constexpr ImageDecodeBounds kBounds{.max_bytes = std::uint64_t{64} << 20,
                                    .max_pixels = std::uint64_t{1} << 26,
                                    .max_decode_bytes = std::uint64_t{1} << 30};

RgbImage Decode(const std::string& name) {
  auto bytes = Image(name);
  auto decoded = DecodeImage(bytes, kBounds);
  EXPECT_TRUE(decoded.has_value()) << name << ": " << Why(decoded);
  return decoded.has_value() ? *decoded : RgbImage{};
}

// EXIF orientation 6 applied: the stored image turned a quarter clockwise.
RgbImage Turn6(const RgbImage& in) {
  RgbImage out{.width = in.height, .height = in.width};
  out.rgb.resize(in.rgb.size());
  for (std::uint32_t y = 0; y < out.height; ++y)
    for (std::uint32_t x = 0; x < out.width; ++x)
      std::memcpy(&out.rgb[(std::size_t{y} * out.width + x) * 3],
                  &in.rgb[(std::size_t{in.height - 1 - x} * in.width + y) * 3], 3);
  return out;
}

double Psnr(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
  if (a.size() != b.size() || a.empty()) return -1;
  double sum = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = double(a[i]) - double(b[i]);
    sum += d * d;
  }
  const double mse = sum / double(a.size());
  return mse == 0 ? std::numeric_limits<double>::infinity() : 10 * std::log10(255.0 * 255.0 / mse);
}

const char* const kStills[] = {
    "webp-lossless.webp", "anim.gif",          "tiff-raw.tiff",       "tiff-lzw.tiff",
    "tiff-packbits.tiff", "tiff-orient6.tiff", "bmp24.bmp",           "bmp24-odd.bmp",
    "bmp32.bmp",          "webp-lossy.webp",   "webp-lossy-odd.webp", "webp-exif6.webp",
    "photo.heic",         "photo-odd.heic",    "heic-orient6.heic",   "photo.avif",
    "photo-odd.avif"};

TEST(MediaDecode, LosslessStillsEqualTheReference) {
  if (!media::Available()) GTEST_SKIP() << "the core profile refuses these (CoreProfile tests)";
  for (const char* name :
       {"webp-lossless.webp", "anim.gif", "tiff-raw.tiff", "tiff-lzw.tiff", "tiff-packbits.tiff",
        "tiff-orient6.tiff", "bmp24.bmp", "bmp24-odd.bmp", "bmp32.bmp"}) {
    SCOPED_TRACE(name);
    const RgbImage ours = Decode(name);
    const auto golden = Read(Data() / "golden" / (std::string(name) + ".rgb"));
    ASSERT_EQ(ours.rgb.size(), golden.size());
    EXPECT_TRUE(ours.rgb == golden);
  }
  // The lossless WebP is the source itself.
  EXPECT_TRUE(Decode("webp-lossless.webp").rgb == Decode("source.png").rgb);
}

TEST(MediaDecode, LossyStillsAreAsCloseToTruthAsTheReference) {
  if (!media::Available()) GTEST_SKIP() << "the core profile refuses these (CoreProfile tests)";
  struct Case {
    const char* name;
    const char* truth;
    bool turned;
  };
  for (const Case& c :
       {Case{"webp-lossy.webp", "source.png", false},
        Case{"webp-lossy-odd.webp", "source-odd.png", false},
        Case{"webp-exif6.webp", "source.png", true}, Case{"photo.heic", "source.png", false},
        Case{"photo-odd.heic", "source-odd.png", false},
        Case{"heic-orient6.heic", "source.png", true}, Case{"photo.avif", "source.png", false},
        Case{"photo-odd.avif", "source-odd.png", false}}) {
    SCOPED_TRACE(c.name);
    const RgbImage ours = Decode(c.name);
    RgbImage truth = Decode(c.truth);
    if (c.turned) truth = Turn6(truth);
    ASSERT_EQ(ours.width, truth.width);
    ASSERT_EQ(ours.height, truth.height);
    const auto golden = Read(Data() / "golden" / (std::string(c.name) + ".rgb"));
    ASSERT_EQ(golden.size(), ours.rgb.size());
    const double mine = Psnr(ours.rgb, truth.rgb);
    const double theirs = Psnr(golden, truth.rgb);
    const double agree = Psnr(ours.rgb, golden);
    std::printf("[ MEDIA    ] %s psnr_truth ours %.3f ref %.3f agreement %.3f\n", c.name, mine,
                theirs, agree);
    EXPECT_GE(mine, theirs - 0.5);
    EXPECT_GE(agree, 30.0);
  }
}

TEST(MediaDecode, StillsOutsideTheAllowlistAreRefused) {
  for (const char* name : {"refuse.jp2", "refuse.ico", "refuse.ppm"}) {
    SCOPED_TRACE(name);
    auto bytes = Image(name);
    EXPECT_FALSE(DecodeImage(bytes, kBounds).has_value());
    EXPECT_FALSE(PlanImageDecode(bytes, kBounds).has_value());
  }
}

TEST(MediaDecode, CoreProfileRefusesByNameAndKeepsPngAndJpeg) {
  if (media::Available()) GTEST_SKIP() << "the media module decodes these";
  for (const char* name : kStills) {
    SCOPED_TRACE(name);
    auto bytes = Image(name);
    auto plan = PlanImageDecode(bytes, kBounds);
    ASSERT_FALSE(plan.has_value());
    EXPECT_NE(Why(plan).find("copyleft-disabled"), std::string::npos) << Why(plan);
  }
  for (const char* name : {"mono16k.mp3", "mono16k.flac", "mono16k.opus.ogg", "mono16k.m4a"}) {
    SCOPED_TRACE(name);
    auto bytes = Clip(name);
    auto header = InspectAudio(bytes);
    ASSERT_FALSE(header.has_value());
    EXPECT_NE(Why(header).find("copyleft-disabled"), std::string::npos);
  }
  EXPECT_GT(Decode("source.png").rgb.size(), 0u);
  EXPECT_GT(Decode("photo.jpg").rgb.size(), 0u);
}

TEST(MediaDecode, StillBoundsRefuseBeforeDecoding) {
  if (!media::Available()) GTEST_SKIP();
  auto bytes = Image("photo.heic");
  ImageDecodeBounds small = kBounds;
  small.max_pixels = 96 * 64 - 1;
  EXPECT_FALSE(PlanImageDecode(bytes, small).has_value());
  small = kBounds;
  small.max_decode_bytes = media::StillPeakBytes(96, 64) - 1;
  EXPECT_FALSE(PlanImageDecode(bytes, small).has_value());
  small = kBounds;
  small.max_bytes = bytes.size() - 1;
  EXPECT_FALSE(PlanImageDecode(bytes, small).has_value());
  // Truncated inputs are refused, never concealed.
  for (const char* name : {"photo.heic", "photo.avif", "webp-lossy.webp", "tiff-lzw.tiff"}) {
    SCOPED_TRACE(name);
    auto whole = Image(name);
    std::vector<std::uint8_t> cut(whole.begin(),
                                  whole.begin() + std::ptrdiff_t(whole.size() * 3 / 4));
    EXPECT_FALSE(DecodeImage(cut, kBounds).has_value());
  }
}

// ISO-BMFF item tables FFmpeg's demuxer would allocate or scan
// quadratically (the review's inputs): refused before it reads them.
std::vector<std::uint8_t> Box(const char* type, std::vector<std::uint8_t> body) {
  const auto size = static_cast<std::uint32_t>(body.size() + 8);
  std::vector<std::uint8_t> out{std::uint8_t(size >> 24), std::uint8_t(size >> 16),
                                std::uint8_t(size >> 8), std::uint8_t(size)};
  out.insert(out.end(), type, type + 4);
  out.insert(out.end(), body.begin(), body.end());
  return out;
}

std::vector<std::uint8_t> ItemFile(std::uint32_t stated, std::uint32_t entries) {
  std::vector<std::uint8_t> iloc{2,
                                 0,
                                 0,
                                 0,
                                 0x44,
                                 0x00,
                                 std::uint8_t(stated >> 24),
                                 std::uint8_t(stated >> 16),
                                 std::uint8_t(stated >> 8),
                                 std::uint8_t(stated)};
  for (std::uint32_t i = 0; i < entries; ++i) {
    iloc.insert(iloc.end(), {std::uint8_t(i >> 24), std::uint8_t(i >> 16), std::uint8_t(i >> 8),
                             std::uint8_t(i), 0, 0, 0, 0});
  }
  std::vector<std::uint8_t> meta{0, 0, 0, 0};
  const auto inner = Box("iloc", iloc);
  meta.insert(meta.end(), inner.begin(), inner.end());
  auto file = Box("ftyp", {'M', '4', 'A', ' ', 0, 0, 0, 0, 'M', '4', 'A', ' '});
  const auto m = Box("meta", meta);
  file.insert(file.end(), m.begin(), m.end());
  return file;
}

TEST(MediaDecode, ItemTablesAreCheckedBeforeTheDemuxer) {
  if (!media::Available()) GTEST_SKIP();
  // An item count far past the box: FFmpeg would allocate ~2 GB for it.
  auto huge = ItemFile(0x0FFFFFF0, 0);
  auto refused = InspectAudio(huge);
  ASSERT_FALSE(refused.has_value());
  EXPECT_NE(Why(refused).find("more items than it holds"), std::string::npos) << Why(refused);
  // 100,000 well-formed items: audio holds none, and an image only as many
  // as its pixels admit.
  auto many = ItemFile(100000, 100000);
  refused = InspectAudio(many);
  ASSERT_FALSE(refused.has_value());
  EXPECT_NE(Why(refused).find("items, more than"), std::string::npos) << Why(refused);
}

std::vector<float> Floats(const fs::path& path) {
  auto raw = Read(path);
  std::vector<float> out(raw.size() / 4);
  std::memcpy(out.data(), raw.data(), out.size() * 4);
  return out;
}

// SNR of `x` against `truth` at x's best lag within +-2048 samples (dB).
double Snr(const std::vector<float>& x, const std::vector<float>& truth) {
  double best = -1e9;
  for (int lag = -2048; lag <= 2048; ++lag) {
    double signal = 0, noise = 0;
    for (std::size_t i = 0; i < truth.size(); ++i) {
      const auto j = static_cast<std::ptrdiff_t>(i) + lag;
      if (j < 0 || j >= static_cast<std::ptrdiff_t>(x.size())) continue;
      const double d = double(x[static_cast<std::size_t>(j)]) - truth[i];
      signal += double(truth[i]) * truth[i];
      noise += d * d;
    }
    if (noise > 0) best = std::max(best, 10 * std::log10(signal / noise));
  }
  return best;
}

TEST(MediaDecode, AudioAgainstTheReference) {
  if (!media::Available()) GTEST_SKIP() << "the core profile refuses these (CoreProfile tests)";
  const auto truth = Floats(Data() / "golden" / "mono16k.wav.f32");
  auto decode = [](const std::string& name) {
    auto bytes = Clip(name);
    auto header = InspectAudio(bytes);
    EXPECT_TRUE(header.has_value()) << name << ": " << Why(header);
    auto decoded = DecodeAudio(bytes);
    EXPECT_TRUE(decoded.has_value()) << name << ": " << Why(decoded);
    if (!header || !decoded) return DecodedAudio{};
    EXPECT_EQ(header->frames, decoded->header.frames) << name;
    EXPECT_EQ(decoded->mono.size(), decoded->header.frames) << name;
    return *decoded;
  };
  {
    const auto flac = decode("mono16k.flac");
    const auto golden = Floats(Data() / "golden" / "mono16k.flac.f32");
    EXPECT_EQ(flac.header.rate, 16000u);
    EXPECT_TRUE(flac.mono == golden);
  }
  for (const char* name : {"mono16k.mp3", "mono16k.vorbis.ogg"}) {
    SCOPED_TRACE(name);
    const auto ours = decode(name);
    const auto golden = Floats(Data() / "golden" / (std::string(name) + ".f32"));
    EXPECT_EQ(ours.mono.size(), golden.size());
    const double mine = Snr(ours.mono, truth), theirs = Snr(golden, truth);
    std::printf("[ MEDIA    ] %s snr_truth ours %.3f ref %.3f samples %zu ref %zu\n", name, mine,
                theirs, ours.mono.size(), golden.size());
    EXPECT_GE(mine, theirs - 0.5);
  }
  for (const char* name : {"mono16k.aac", "mono16k.m4a"}) {
    SCOPED_TRACE(name);
    const auto ours = decode(name);
    const double mine = Snr(ours.mono, truth);
    std::printf("[ MEDIA    ] %s snr_truth ours %.3f samples %zu\n", name, mine, ours.mono.size());
    EXPECT_GE(mine, 15.0);
  }
  {
    const auto ours = decode("mono16k.opus.ogg");
    const auto golden = Floats(Data() / "golden" / "mono16k.opus.ogg.f32");
    EXPECT_EQ(ours.header.rate, 48000u);
    EXPECT_EQ(ours.mono.size(), golden.size());
    const double agree = Snr(ours.mono, golden);
    std::printf("[ MEDIA    ] mono16k.opus.ogg snr_ref %.3f\n", agree);
    EXPECT_GE(agree, 20.0);
  }
  // Every stereo container decodes (downmixed) at its rate.
  for (const char* name : {"stereo44k.flac", "stereo44k.mp3", "stereo44k.aac", "stereo44k.m4a",
                           "stereo44k.vorbis.ogg", "stereo44k.opus.ogg"}) {
    SCOPED_TRACE(name);
    const auto ours = decode(name);
    EXPECT_EQ(ours.header.channels, 2u);
  }
}

TEST(MediaDecode, AudioBoundsRefuse) {
  if (!media::Available()) GTEST_SKIP();
  auto bytes = Clip("mono16k.mp3");
  EXPECT_FALSE(InspectAudio(bytes, 1.0).has_value());  // a 2 s clip
  EXPECT_TRUE(InspectAudio(bytes, 3.0).has_value());
  EXPECT_FALSE(DecodeAudio(bytes, 1000).has_value());
  std::vector<std::uint8_t> cut(bytes.begin(), bytes.begin() + 64);
  auto refused = DecodeAudio(cut);
  (void)refused;  // a truncated stream: refused or short, never a crash
}


// ------------------------------------------------------------------ video
// Slice P5: the committed clips' headers and frames (their sampling and
// pixels against transformers' processor are video_reference_test's).

std::vector<std::uint8_t> Video(const std::string& name) {
  return Read(Data() / "inputs" / "video" / name);
}

const char* const kVideos[] = {"h264.mp4",          "h264-320x240.mp4", "hevc.mp4",
                               "hevc-320x240.mp4",  "vp9.webm",         "vp9-320x240.webm",
                               "av1.mkv",           "av1-320x240.mkv"};

TEST(MediaDecode, VideoHeadersAndFrames) {
  if (!media::Available()) GTEST_SKIP() << "the core profile refuses video (CoreProfile tests)";
  for (const char* name : kVideos) {
    SCOPED_TRACE(name);
    const auto bytes = Video(name);
    auto header = media::InspectVideo(bytes, {});
    ASSERT_TRUE(header.has_value()) << Why(header);
    EXPECT_FALSE(header->codec.empty());
    EXPECT_GT(header->frames, 0u);
    EXPECT_GT(header->fps, 0.0);
    EXPECT_NEAR(header->duration_seconds, double(header->frames) / header->fps, 1e-9);
    // The first, a middle and the last frame, at the header's size.
    const std::vector<std::uint64_t> idx{0, header->frames / 2, header->frames - 1};
    auto frames = media::DecodeVideoFrames(
        bytes, {.indices = idx, .width = header->width, .height = header->height});
    ASSERT_TRUE(frames.has_value()) << Why(frames);
    ASSERT_EQ(frames->size(), idx.size());
    for (const auto& f : *frames) {
      EXPECT_EQ(f.width, header->width);
      EXPECT_EQ(f.height, header->height);
      EXPECT_EQ(f.rgb.size(), std::size_t{f.width} * f.height * 3);
    }
    // Frames move: the first and the last differ.
    EXPECT_LT(Psnr((*frames)[0].rgb, (*frames)[2].rgb), 30.0);
    // The sink takes the same frames, one at a time, in order.
    std::vector<std::size_t> seen;
    std::function<std::expected<void, std::string>(std::size_t, RgbImage&&)> sink =
        [&](std::size_t i, RgbImage&& f) -> std::expected<void, std::string> {
      EXPECT_TRUE(f.rgb == (*frames)[i].rgb) << i;
      seen.push_back(i);
      return {};
    };
    auto sunk = media::DecodeVideoFrames(
        bytes, {.indices = idx, .width = header->width, .height = header->height, .sink = &sink});
    ASSERT_TRUE(sunk.has_value()) << Why(sunk);
    EXPECT_TRUE(sunk->empty());
    EXPECT_EQ(seen, (std::vector<std::size_t>{0, 1, 2}));
  }
}

TEST(MediaDecode, VideoBoundsAndRefusals) {
  if (!media::Available()) GTEST_SKIP();
  const auto bytes = Video("h264-320x240.mp4");
  auto header = media::InspectVideo(bytes, {});
  ASSERT_TRUE(header.has_value()) << Why(header);
  const std::uint32_t w = header->width, h = header->height;
  // Pixel and frame bounds refuse before decoding.
  EXPECT_FALSE(media::InspectVideo(bytes, {.max_pixels = std::uint64_t{w} * h - 1}).has_value());
  EXPECT_TRUE(media::InspectVideo(bytes, {.max_pixels = std::uint64_t{w} * h}).has_value());
  EXPECT_FALSE(media::InspectVideo(bytes, {.max_frames = header->frames - 1}).has_value());
  EXPECT_TRUE(media::InspectVideo(bytes, {.max_frames = header->frames}).has_value());
  // Matroska states no count: its packets are counted, and bounded as they are.
  const auto mkv = Video("av1-320x240.mkv");
  auto counted = media::InspectVideo(mkv, {});
  ASSERT_TRUE(counted.has_value()) << Why(counted);
  EXPECT_TRUE(counted->frames_counted);
  EXPECT_FALSE(media::InspectVideo(mkv, {.max_frames = counted->frames - 1}).has_value());
  // An index past the stream, indices out of order, a wrong size: refused.
  const std::vector<std::uint64_t> past{header->frames};
  auto refused = media::DecodeVideoFrames(bytes, {.indices = past, .width = w, .height = h});
  ASSERT_FALSE(refused.has_value());
  EXPECT_NE(Why(refused).find("ends at frame"), std::string::npos) << Why(refused);
  const std::vector<std::uint64_t> backwards{3, 1};
  EXPECT_FALSE(
      media::DecodeVideoFrames(bytes, {.indices = backwards, .width = w, .height = h}).has_value());
  const std::vector<std::uint64_t> first{0};
  EXPECT_FALSE(
      media::DecodeVideoFrames(bytes, {.indices = first, .width = w + 2, .height = h}).has_value());
  // Cancellation stops both.
  std::function<bool()> cancelled = [] { return true; };
  refused = media::DecodeVideoFrames(
      bytes, {.indices = first, .width = w, .height = h, .cancelled = &cancelled});
  ASSERT_FALSE(refused.has_value());
  EXPECT_NE(Why(refused).find("cancelled"), std::string::npos) << Why(refused);
  EXPECT_FALSE(media::InspectVideo(bytes, {.cancelled = &cancelled}).has_value());
  // A sink's error stops the decode with it.
  std::function<std::expected<void, std::string>(std::size_t, RgbImage&&)> sink =
      [](std::size_t, RgbImage&&) -> std::expected<void, std::string> {
    return std::unexpected("sink full");
  };
  refused = media::DecodeVideoFrames(bytes,
                                     {.indices = first, .width = w, .height = h, .sink = &sink});
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(Why(refused), "sink full");
  // Truncated: refused or short, never a crash; audio alone is not a video.
  for (std::size_t cut : {std::size_t{64}, bytes.size() / 2}) {
    std::vector<std::uint8_t> part(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(cut));
    if (auto hdr = media::InspectVideo(part, {}))
      (void)media::DecodeVideoFrames(part, {.indices = first, .width = hdr->width,
                                            .height = hdr->height});
  }
  EXPECT_FALSE(media::InspectVideo(Clip("mono16k.m4a"), {}).has_value());
  // A sample table counting 89M samples in a few hundred bytes (the
  // review's input: mov.c would size a 2 GB index from it): refused before
  // the demuxer reads it, as is a time table doing the same.
  for (const char* table : {"stsz", "stts"}) {
    SCOPED_TRACE(table);
    const std::uint32_t n = 89'000'000;
    std::vector<std::uint8_t> body = std::string_view(table) == "stsz"
        ? std::vector<std::uint8_t>{0, 0, 0, 0, 0, 0, 0, 1, std::uint8_t(n >> 24),
                                    std::uint8_t(n >> 16), std::uint8_t(n >> 8), std::uint8_t(n)}
        : std::vector<std::uint8_t>{0, 0, 0, 0, 0, 0, 0, 1, std::uint8_t(n >> 24),
                                    std::uint8_t(n >> 16), std::uint8_t(n >> 8), std::uint8_t(n),
                                    0, 0, 0, 1};
    auto bomb = Box("ftyp", {'i', 's', 'o', 'm', 0, 0, 2, 0, 'i', 's', 'o', 'm'});
    const auto moov = Box("moov", Box("trak", Box("mdia", Box("minf", Box("stbl",
                                                                         Box(table, body))))));
    bomb.insert(bomb.end(), moov.begin(), moov.end());
    auto bombed = media::InspectVideo(bomb, {});
    ASSERT_FALSE(bombed.has_value());
    EXPECT_NE(Why(bombed).find("samples"), std::string::npos) << Why(bombed);
  }
  EXPECT_TRUE(media::SniffVideo(Image("webp-lossy.webp")).empty());
}

}  // namespace
}  // namespace llmp::chat
