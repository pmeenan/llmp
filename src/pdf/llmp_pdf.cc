// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// llmp-pdf: reads one PDF from standard input and writes the text of each
// page to standard output (M3.5 DocIn-2). It is the only process that runs
// PDFium on request bytes: it confines itself (no file access, no sockets)
// before it parses anything, and its caller bounds its memory and kills it on
// cancellation.
//
//   llmp-pdf [--max-input BYTES] [--max-pages N] [--max-output BYTES]
//            [--max-memory BYTES] [--no-confine]
//
// Output, on success (exit 0), is the text of each page as UTF-8 in order:
//   "llmp-pdf 1\n"
//   "page <index> <byte count>\n<bytes>\n"   for each page, index from 1
//   "end <page count>\n"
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
// Text is what PDFium's text page reports: the page's characters in reading
// order, line ends as "\n", NUL and other control characters (but tab and
// newline) removed.

#include <sys/resource.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "platform/confine.h"
#include "public/fpdf_text.h"
#include "public/fpdfview.h"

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
  bool confine = true;
};

[[noreturn]] void Fail(int status, std::string_view reason) {
  std::fwrite(reason.data(), 1, reason.size(), stderr);
  std::fputc('\n', stderr);
  std::fflush(stderr);
  std::_Exit(status);
}

bool ParseNumber(const char* text, std::uint64_t& out) {
  if (text == nullptr || *text < '0' || *text > '9') return false;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(text, &end, 10);
  if (*end != '\0') return false;
  out = v;
  return true;
}

// Appends the UTF-8 of UTF-16 `units`, with unpaired surrogates as U+FFFD and
// control characters other than tab and newline dropped ("\r\n" and "\r"
// become "\n").
void AppendUtf8(std::string& out, const unsigned short* units, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    std::uint32_t c = units[i];
    if (c >= 0xD800 && c <= 0xDBFF && i + 1 < count && units[i + 1] >= 0xDC00 &&
        units[i + 1] <= 0xDFFF) {
      c = 0x10000 + ((c - 0xD800) << 10) + (units[i + 1] - 0xDC00);
      ++i;
    } else if (c >= 0xD800 && c <= 0xDFFF) {
      c = 0xFFFD;
    }
    if (c == '\r') {
      if (i + 1 < count && units[i + 1] == '\n') continue;
      c = '\n';
    }
    if ((c < 0x20 && c != '\n' && c != '\t') || c == 0x7F || (c >= 0x80 && c < 0xA0)) continue;
    if (c < 0x80) {
      out += static_cast<char>(c);
    } else if (c < 0x800) {
      out += static_cast<char>(0xC0 | (c >> 6));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
      out += static_cast<char>(0xE0 | (c >> 12));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (c >> 18));
      out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    }
  }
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
    std::uint64_t* target = arg == "--max-input"    ? &limits.input
                            : arg == "--max-pages"  ? &limits.pages
                            : arg == "--max-output" ? &limits.output
                            : arg == "--max-memory" ? &limits.memory
                                                    : nullptr;
    if (arg == "--no-confine") {
      limits.confine = false;
    } else if (target != nullptr && i + 1 < argc && ParseNumber(argv[i + 1], *target)) {
      ++i;
    } else {
      Fail(kUsage, "usage: llmp-pdf [--max-input N] [--max-pages N] [--max-output N] "
                   "[--max-memory N] [--no-confine] < in.pdf > out.txt");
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

  FPDF_InitLibrary();
  FPDF_DOCUMENT doc = FPDF_LoadMemDocument64(pdf.data(), pdf.size(), nullptr);
  if (doc == nullptr) {
    const unsigned long error = FPDF_GetLastError();
    Fail(error == FPDF_ERR_PASSWORD ? kEncrypted : kBad,
         error == FPDF_ERR_PASSWORD ? "the PDF is encrypted" : "the PDF cannot be read");
  }
  const int pages = FPDF_GetPageCount(doc);
  if (limits.pages != 0 && static_cast<std::uint64_t>(pages) > limits.pages) {
    Fail(kLimit, "the PDF has more pages than the page limit");
  }

  std::fputs("llmp-pdf 1\n", stdout);
  std::uint64_t written = 0;
  std::string text;
  std::vector<unsigned short> units;
  for (int p = 0; p < pages; ++p) {
    FPDF_PAGE page = FPDF_LoadPage(doc, p);
    if (page == nullptr) Fail(kBad, "page " + std::to_string(p + 1) + " cannot be read");
    FPDF_TEXTPAGE text_page = FPDFText_LoadPage(page);
    if (text_page == nullptr) Fail(kBad, "page " + std::to_string(p + 1) + " has no text layer");
    text.clear();
    if (const int chars = FPDFText_CountChars(text_page); chars > 0) {
      units.assign(static_cast<std::size_t>(chars) + 1, 0);
      const int got = FPDFText_GetText(text_page, 0, chars, units.data());
      if (got > 1) AppendUtf8(text, units.data(), static_cast<std::size_t>(got - 1));
    }
    FPDFText_ClosePage(text_page);
    FPDF_ClosePage(page);
    written += text.size() + 32;  // the record's framing, bounded
    if (limits.output != 0 && written > limits.output) {
      Fail(kLimit, "the extracted text is larger than the output limit");
    }
    std::fprintf(stdout, "page %d %zu\n", p + 1, text.size());
    std::fwrite(text.data(), 1, text.size(), stdout);
    std::fputc('\n', stdout);
  }
  std::fprintf(stdout, "end %d\n", pages);
  if (std::fflush(stdout) != 0) Fail(kUsage, "writing the text failed");
  FPDF_CloseDocument(doc);
  FPDF_DestroyLibrary();
  return 0;
}
