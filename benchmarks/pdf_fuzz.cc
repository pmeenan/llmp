// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A fuzzing entry for llmpalooza's boundary into PDFium (slice DocIn-2b):
// untrusted bytes into pdf::ExtractText (the text extraction llmp-pdf runs, with
// its right-to-left reordering) and into chat::ParsePdfOutput and
// chat::FramePdfDocument, under small bounds so a mutation that inflates is
// refused rather than read. The entry aborts when an accepted extraction
// breaks its contract (pages out of order, an end for a PDF not read
// whole, a page that is not UTF-8 or holds a NUL, a refusal without a reason,
// a well-formed record stream that does not parse back). Crashes, hangs and
// sanitizer reports are the rest. Same driver as media_fuzz.cc: files named
// or --corpus=DIR run once, then mutations for --iterations=N or --seconds=S;
// --save-last=PATH keeps the input in flight. Never run by CTest.

#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "chat/document_intake.h"
#include "chat/image_decode.h"
#include "pdf/pdf_png.h"
#include "pdf/pdf_text.h"

namespace {

void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "llmp_pdf_fuzz: contract broken: %s\n", what);
    std::abort();
  }
}

// Bounds small enough that the fuzzer explores refusals as well as decodes.
constexpr std::uint64_t kMostPages = 64;
constexpr std::uint64_t kMostOutput = std::uint64_t{8} << 20;
constexpr std::uint64_t kMostPixels = std::uint64_t{1} << 18;

void RunOne(std::span<const std::uint8_t> bytes) {
  using namespace llmp;
  // The extraction llmp-pdf runs, in process (no confinement: the sanitizer
  // runtime needs the system calls it blocks), under small bounds so a
  // mutation that inflates is refused rather than read.
  int pages_seen = 0;
  std::string reason;
  bool ended = false;
  const auto status = pdf::ExtractText(
      bytes, kMostPages, kMostOutput,
      [&](int page, std::string_view text, const pdf::PageImage* image) {
        if (page == 0) {
          ended = true;
          return;
        }
        Check(image != nullptr, "a drawn page when drawing was asked for");
        Check(image->rgb.size() == std::size_t{image->width} * image->height * 3,
              "a page image whose pixels do not fill its size");
        Check(std::uint64_t{image->width} * image->height <= kMostPixels, "a page past the bound");
        const auto png = pdf::EncodePagePng(*image);
        Check(png.has_value(), "a page image that does not encode");
        const auto back = chat::DecodeImage(*png, {.max_bytes = std::uint64_t{64} << 20,
                                                   .max_pixels = kMostPixels,
                                                   .max_decode_bytes = std::uint64_t{1} << 30});
        Check(back.has_value() && back->width == image->width && back->height == image->height &&
                  std::ranges::equal(back->rgb, image->rgb),
              "a page's PNG that does not decode to its pixels");
        Check(page == pages_seen + 1, "pages out of order");
        pages_seen = page;
        Check(!base::json::FirstInvalidUtf8(text).has_value(), "a page that is not UTF-8");
        Check(text.find('\0') == std::string_view::npos, "a page with a NUL");
      },
      reason, pdf::RenderOptions{.dpi = 24, .max_pixels = kMostPixels});
  Check((status == pdf::Status::kOk) == ended, "an end line exactly for a PDF read whole");
  Check(status == pdf::Status::kOk || !reason.empty(), "a refusal without a reason");
  // The runtime's reader of the extractor's protocol, on the same bytes (a
  // mutation of a record stream) and on a well-formed stream of the pages.
  (void)chat::ParsePdfOutput(
      std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
  std::string stream = "llmp-pdf 2\n";
  chat::PdfPages pages;
  pdf::Status again = pdf::ExtractText(
      bytes, kMostPages, kMostOutput,
      [&](int page, std::string_view text, const pdf::PageImage*) {
        if (page == 0) {
          stream += std::format("end {}\n", pages.size());
          return;
        }
        stream += std::format("page {} {}\n", page, text.size());
        stream += text;
        stream += '\n';
        pages.emplace_back(text);
      },
      reason);
  if (again == pdf::Status::kOk) {
    auto parsed = chat::ParsePdfOutput(stream);
    Check(parsed.has_value() && parsed->pages == pages,
          "a well-formed record stream that does not parse");
    (void)chat::FramePdfDocument({.title = "t"}, pages);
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
        std::fprintf(stderr, "llmp_pdf_fuzz: invalid %s\n", argv[i]);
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
        std::fprintf(stderr, "llmp_pdf_fuzz: cannot read %s\n", argv[i]);
        return 2;
      }
    } else {
      seeds.push_back(Read(argv[i]));
    }
  }
  std::printf("llmp_pdf_fuzz: %zu seeds\n", seeds.size());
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
  std::printf("llmp_pdf_fuzz: %llu mutations in %.1f s, no contract broken\n",
              static_cast<unsigned long long>(done),
              std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  return 0;
}
#endif
