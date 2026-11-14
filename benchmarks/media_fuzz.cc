// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A fuzzing entry for llmpalooza's boundary into its media decoders (slice
// MediaIn): untrusted bytes into base::InspectImageHeader and
// chat::InspectImage, PlanImageDecode and DecodeImage (stb_image,
// libjpeg-turbo, and FFmpeg's WebP, GIF, TIFF, BMP, HEIF and AVIF through
// chat/media_decode_ffmpeg.cc), and chat::InspectAudio and DecodeAudio (WAV,
// and FFmpeg's demuxers and audio decoders), and chat::media::InspectVideo
// and DecodeVideoFrames (slice P5: MP4/MOV and Matroska/WebM, H.264, HEVC,
// VP8, VP9 and AV1), under small bounds so a
// mutation that inflates is refused rather than decoded.
//
// The entry aborts when an accepted decode breaks its contract: an image
// whose size is not its plan's or whose pixels are not width * height * 3
// bytes, audio whose samples are not its header's count, or a header past
// its bounds. Crashes, hangs and sanitizer reports are the rest.
//
// Built as a plain driver: every file named on the command line or under
// --corpus=DIR (default: none) runs once, then deterministic mutations of
// them (bit flips, byte runs, truncations, splices, length-field edits) run
// for --iterations=N or --seconds=S, whichever ends first; --save-last=PATH
// keeps the input in flight for replaying an abort. With -DLLMP_LIBFUZZER
// and clang's -fsanitize=fuzzer it is a libFuzzer target instead. Never run
// by CTest.

#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/media.h"
#include "chat/audio.h"
#include "chat/image_decode.h"
#include "chat/media_decode.h"
#include "chat/video_sample.h"

namespace {

void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "llmp_media_fuzz: contract broken: %s\n", what);
    std::abort();
  }
}

// Bounds small enough that the fuzzer explores refusals as well as decodes.
constexpr std::uint64_t kMostBytes = std::uint64_t{8} << 20;
constexpr std::uint64_t kMostPixels = std::uint64_t{4096} * 4096;
constexpr std::uint64_t kMostVideoPixels = std::uint64_t{1920} * 1088;

void RunOne(std::span<const std::uint8_t> bytes) {
  using namespace llmp;
  if (auto header = base::InspectImageHeader(bytes, kMostBytes, kMostPixels)) {
    Check(header->width > 0 && header->height > 0, "an image header of zero size");
    Check(header->pixels() <= kMostPixels, "an image header past its pixel bound");
  }
  const chat::ImageDecodeBounds bounds{.max_bytes = kMostBytes,
                                       .max_pixels = kMostPixels,
                                       .max_decode_bytes = std::uint64_t{1} << 30};
  if (auto plan = chat::PlanImageDecode(bytes, bounds)) {
    Check(plan->peak_bytes <= bounds.max_decode_bytes, "a plan past its memory bound");
    if (auto image = chat::DecodeImage(bytes, bounds)) {
      Check(image->width == plan->decoded_width && image->height == plan->decoded_height,
            "an image whose size is not its plan's");
      Check(image->rgb.size() == std::size_t{image->width} * image->height * 3,
            "an image whose pixels are not its size");
    }
  }
  if (auto video = chat::media::InspectVideo(
          bytes, {.max_pixels = kMostVideoPixels, .max_frames = bytes.size()})) {
    Check(video->width > 0 && video->height > 0, "a video header of zero size");
    Check(std::uint64_t{video->width} * video->height <= kMostVideoPixels,
          "a video header past its pixel bound");
    Check(video->frames > 0 && video->frames <= bytes.size(), "a video's frames past its bytes");
    Check(video->fps > 0 && std::isfinite(video->fps), "a video without a frame rate");
    // A sampling's frames as Gemma 4 takes them (at most 8 here).
    const auto indices = chat::UniformFrameIndices(video->frames, 8);
    if (auto frames = chat::media::DecodeVideoFrames(
            bytes, {.indices = indices, .width = video->width, .height = video->height})) {
      Check(frames->size() == indices.size(), "a video decode without its sampled frames");
      for (const auto& f : *frames)
        Check(f.width == video->width && f.height == video->height &&
                  f.rgb.size() == std::size_t{f.width} * f.height * 3,
              "a video frame whose pixels are not its header's size");
    }
  }
  if (auto header = chat::InspectAudio(bytes, 600.0)) {
    Check(header->rate > 0 && header->channels > 0, "an audio header without rate or channels");
    if (auto audio = chat::DecodeAudio(bytes, std::uint64_t{600} * 768000)) {
      Check(audio->mono.size() == audio->header.frames, "audio whose samples are not its count");
      Check(audio->header.frames == header->frames, "a decode's count is not its inspection's");
    }
  }
}

}  // namespace

#ifdef LLMP_LIBFUZZER
extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  RunOne({data, size});
  return 0;
}
#else

namespace {

std::vector<std::uint8_t> Read(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::string g_save_last;

void Save(std::span<const std::uint8_t> bytes) {
  if (g_save_last.empty()) return;
  std::ofstream(g_save_last, std::ios::binary | std::ios::trunc)
      .write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
}

// One deterministic mutation of `in` from `rng`.
std::vector<std::uint8_t> Mutate(const std::vector<std::uint8_t>& in, std::mt19937_64& rng,
                                 const std::vector<std::vector<std::uint8_t> >& seeds) {
  std::vector<std::uint8_t> out = in;
  const int edits = 1 + static_cast<int>(rng() % 4);
  for (int e = 0; e < edits; ++e) {
    if (out.empty()) out.push_back(0);
    const std::size_t at = rng() % out.size();
    switch (rng() % 7) {
      case 0:
        out[at] ^= static_cast<std::uint8_t>(1u << (rng() % 8));
        break;
      case 1:
        out[at] = static_cast<std::uint8_t>(rng());
        break;
      case 2: {  // an interesting value over a length or size field
        static constexpr std::uint32_t kValues[] = {
            0, 1, 0x7F, 0x80, 0xFF, 0x7FFF, 0xFFFF, 0x10000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF};
        const std::uint32_t v = kValues[rng() % std::size(kValues)];
        for (int b = 0; b < 4 && at + static_cast<std::size_t>(b) < out.size(); ++b)
          out[at + static_cast<std::size_t>(b)] =
              static_cast<std::uint8_t>(rng() % 2 ? v >> (8 * (3 - b)) : v >> (8 * b));
        break;
      }
      case 3:
        out.resize(at);
        break;   // truncation
      case 4: {  // a run removed
        const std::size_t n = std::min<std::size_t>(out.size() - at, 1 + rng() % 64);
        out.erase(out.begin() + std::ptrdiff_t(at), out.begin() + std::ptrdiff_t(at + n));
        break;
      }
      case 5: {  // a run duplicated
        const std::size_t n = std::min<std::size_t>(out.size() - at, 1 + rng() % 256);
        std::vector<std::uint8_t> run(out.begin() + std::ptrdiff_t(at),
                                      out.begin() + std::ptrdiff_t(at + n));
        out.insert(out.begin() + std::ptrdiff_t(at), run.begin(), run.end());
        break;
      }
      default: {  // a splice from another seed
        const auto& other = seeds[rng() % seeds.size()];
        if (other.empty()) break;
        const std::size_t from = rng() % other.size();
        const std::size_t n = std::min<std::size_t>(other.size() - from, 1 + rng() % 512);
        out.insert(out.begin() + std::ptrdiff_t(at), other.begin() + std::ptrdiff_t(from),
                   other.begin() + std::ptrdiff_t(from + n));
        break;
      }
    }
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::vector<std::uint8_t> > seeds;
  std::uint64_t iterations = 0;
  double seconds = 0;
  std::uint64_t seed = 1;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    auto number = [&](std::string_view prefix, auto& value) {
      const std::string_view v = arg.substr(prefix.size());
      const auto [p, ec] = std::from_chars(v.data(), v.data() + v.size(), value);
      if (ec != std::errc{} || p != v.data() + v.size()) {
        std::fprintf(stderr, "llmp_media_fuzz: invalid %s\n", argv[i]);
        std::exit(2);
      }
    };
    if (arg.starts_with("--iterations=")) {
      number("--iterations=", iterations);
    } else if (arg.starts_with("--seconds=")) {
      number("--seconds=", seconds);
    } else if (arg.starts_with("--seed=")) {
      number("--seed=", seed);
    } else if (arg.starts_with("--save-last=")) {
      g_save_last = std::string(arg.substr(std::string_view("--save-last=").size()));
    } else if (arg.starts_with("--corpus=")) {
      std::error_code ec;
      for (const auto& entry : std::filesystem::recursive_directory_iterator(
               std::filesystem::path(arg.substr(std::string_view("--corpus=").size())), ec))
        if (entry.is_regular_file() && entry.path().extension() != ".license")
          seeds.push_back(Read(entry.path()));
      if (ec) {
        std::fprintf(stderr, "llmp_media_fuzz: cannot read %s\n", argv[i]);
        return 2;
      }
    } else {
      seeds.push_back(Read(argv[i]));
    }
  }
  std::printf("llmp_media_fuzz: %s, %zu seeds\n",
              std::string(llmp::chat::media::Identity()).c_str(), seeds.size());
  for (const auto& s : seeds) {
    Save(s);
    RunOne(s);
  }
  if (seeds.empty() || (iterations == 0 && seconds == 0)) return 0;
  std::mt19937_64 rng(seed);
  const auto start = std::chrono::steady_clock::now();
  std::uint64_t done = 0;
  for (; iterations == 0 || done < iterations; ++done) {
    if (seconds > 0 &&
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > seconds)
      break;
    const auto input = Mutate(seeds[rng() % seeds.size()], rng, seeds);
    Save(input);
    RunOne(input);
  }
  std::printf("llmp_media_fuzz: %llu mutations in %.1f s, no contract broken\n",
              static_cast<unsigned long long>(done),
              std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  return 0;
}
#endif
