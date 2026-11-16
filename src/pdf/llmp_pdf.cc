// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// llmp-pdf: reads one PDF from standard input and writes the text of each
// page to standard output (M3.5 DocIn-2). It is the only process that runs
// PDFium on request bytes: it confines itself (no file access, no sockets)
// before it parses anything, and its caller bounds its memory and kills it on
// cancellation.
//
//   llmp-pdf [--max-input BYTES] [--max-pages N] [--max-output BYTES]
//            [--max-memory BYTES] [--render-dpi DPI] [--max-image-pixels N]
//            [--max-image-output BYTES] [--no-confine]
//
// Output, on success (exit 0), is the text of each page as UTF-8 in order:
//   "llmp-pdf 2\n"
//   "page <index> <byte count>\n<bytes>\n"   for each page, index from 1
//   "image <index> <byte count>\n<bytes>\n"  after each page, with --render-dpi:
//                                            the page drawn, as a PNG
//   "end <page count>\n"
// --render-dpi draws each page's crop box at that many pixels per inch
// (0: not drawn), shrunk to --max-image-pixels when it would pass it; the
// PNGs together may not pass --max-image-output (exit 3).
// A limit of 0 (the default) is no limit beyond the machine's. On failure
// nothing but the reason goes to standard error and the exit status says why:
//   2  not a PDF or damaged beyond reading
//   3  a limit was exceeded
//   4  encrypted (no password is ever supplied)
//   5  the process could not confine itself
//   6  bad arguments or a read or write error
// A caller trusts the output only after exit 0 and the final "end" line: on
// any other exit stdout may hold a partial record and is to be discarded. A
// --max-memory overrun ends the process by a signal (PDFium aborts on
// allocation failure), which the caller counts as exceeding a limit. The
// output limit counts the framing as well as the text. --no-confine is for
// tests; the runtime never passes it.
// Lines of right-to-left text are put in logical order (PDFium reports the
// drawn order). Text is what PDFium's text page reports: the page's characters in reading
// order, line ends as "\n", NUL and other control characters (but tab and
// newline) removed.

#include <sys/resource.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pdf/pdf_png.h"
#include "pdf/pdf_text.h"
#include "platform/confine.h"

namespace {

constexpr int kBad = 2;
constexpr int kLimit = 3;
constexpr int kEncrypted = 4;
constexpr int kConfine = 5;
constexpr int kUsage = 6;

struct Limits {
  std::uint64_t input = 0;
  std::uint64_t pages = 0;
  std::uint64_t output = 0;
  std::uint64_t memory = 0;
  std::uint64_t render_dpi = 0;
  std::uint64_t image_pixels = 0;
  std::uint64_t image_output = 0;
  bool confine = true;
};

[[noreturn]] void Fail(int status, std::string_view reason) {
  (void)std::fwrite(reason.data(), 1, reason.size(), stderr);
  (void)std::fputc('\n', stderr);
  (void)std::fflush(stderr);
  std::_Exit(status);
}

// Output errors surface at the final fflush, as before.
void Emit(std::string_view bytes) { (void)std::fwrite(bytes.data(), 1, bytes.size(), stdout); }

bool ParseNumber(const char* text, std::uint64_t& out) {
  if (text == nullptr || *text < '0' || *text > '9') return false;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(text, &end, 10);
  if (*end != '\0') return false;
  out = v;
  return true;
}

std::vector<unsigned char> ReadInput(std::uint64_t cap) {
  std::vector<unsigned char> data;
  std::vector<unsigned char> chunk(1 << 16);
  for (;;) {
    const std::size_t n = std::fread(chunk.data(), 1, chunk.size(), stdin);
    if (n > 0) {
      if (cap != 0 && data.size() + n > cap) Fail(kLimit, "the PDF is larger than the input limit");
      data.insert(data.end(), chunk.begin(), chunk.begin() + static_cast<std::ptrdiff_t>(n));
    }
    if (n < chunk.size()) {
      if (std::ferror(stdin)) Fail(kUsage, "reading the PDF failed");
      break;
    }
  }
  return data;
}

}  // namespace

int main(int argc, char** argv) {
  Limits limits;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    std::uint64_t* target = nullptr;
    const std::array<std::pair<std::string_view, std::uint64_t*>, 7> flags{
        {{"--max-input", &limits.input},
         {"--max-pages", &limits.pages},
         {"--max-output", &limits.output},
         {"--max-memory", &limits.memory},
         {"--render-dpi", &limits.render_dpi},
         {"--max-image-pixels", &limits.image_pixels},
         {"--max-image-output", &limits.image_output}}};
    for (const auto& [name, field] : flags) {
      if (arg == name) target = field;
    }
    if (arg == "--no-confine") {
      limits.confine = false;
    } else if (target != nullptr && i + 1 < argc && ParseNumber(argv[i + 1], *target)) {
      ++i;
    } else {
      Fail(kUsage,
           "usage: llmp-pdf [--max-input N] [--max-pages N] [--max-output N] "
           "[--max-memory N] [--render-dpi N] [--max-image-pixels N] "
           "[--max-image-output N] [--no-confine] < in.pdf > out.txt");
    }
  }
  if (limits.memory != 0) {
    const rlimit lim{.rlim_cur = limits.memory, .rlim_max = limits.memory};
    if (setrlimit(RLIMIT_AS, &lim) != 0) Fail(kUsage, "setting the memory limit failed");
  }
  std::vector<unsigned char> pdf = ReadInput(limits.input);
  if (limits.confine) {
    const auto confined = llmp::platform::ConfineSelf({});
    if (!confined) Fail(kConfine, "cannot confine: " + confined.error());
  }

  std::string reason;
  (void)std::fputs("llmp-pdf 2\n", stdout);
  int pages_written = 0;
  std::uint64_t image_bytes = 0;
  const auto status = llmp::pdf::ExtractText(
      pdf, limits.pages, limits.output,
      [&](int page, std::string_view text, const llmp::pdf::PageImage* image) {
        if (page == 0) {
          Emit(std::format("end {}\n", pages_written));
          return;
        }
        pages_written = page;
        Emit(std::format("page {} {}\n", page, text.size()));
        Emit(text);
        Emit("\n");
        if (image == nullptr) return;
        const auto png = llmp::pdf::EncodePagePng(*image);
        if (!png) Fail(kUsage, png.error());
        image_bytes += png->size();
        if (limits.image_output != 0 && image_bytes > limits.image_output) {
          Fail(kLimit, "the page images are larger than the image output limit");
        }
        Emit(std::format("image {} {}\n", page, png->size()));
        Emit(std::string_view(reinterpret_cast<const char*>(png->data()), png->size()));
        Emit("\n");
      },
      reason,
      llmp::pdf::RenderOptions{.dpi = static_cast<double>(limits.render_dpi),
                               .max_pixels = limits.image_pixels});
  switch (status) {
    case llmp::pdf::Status::kOk:
      break;
    case llmp::pdf::Status::kBad:
      Fail(kBad, reason);
    case llmp::pdf::Status::kLimit:
      Fail(kLimit, reason);
    case llmp::pdf::Status::kEncrypted:
      Fail(kEncrypted, reason);
  }
  if (std::fflush(stdout) != 0) Fail(kUsage, "writing the text failed");
  return 0;
}
