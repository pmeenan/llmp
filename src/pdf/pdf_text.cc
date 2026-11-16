// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "pdf/pdf_text.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "public/fpdf_text.h"
#include "public/fpdfview.h"

namespace llmp::pdf {
namespace {

// ---- Right-to-left lines. PDFium's order for a line of Hebrew or Arabic
// depends on how the producer split the line into text runs (measured: a
// Pango/cairo line comes out with each word's letters reversed). So a line
// that holds right-to-left letters is rebuilt from the characters'
// positions: sorted left to right (the visual string, spaces made from the
// gaps), then put in logical order by a reduced form of UAX #9 (no
// embeddings, isolates or overrides): strong R (Hebrew, Arabic, and their
// presentation forms), strong L (other letters), digits kept left to right,
// neutrals taking the direction around them, else the line's. A reader
// wants logical order, as pdftotext gives.

bool IsRtlLetter(std::uint32_t c) {
  return (c >= 0x0590 && c <= 0x08FF && c != 0x0600 && (c < 0x0660 || c > 0x0669)) ||
         (c >= 0xFB1D && c <= 0xFDFF) || (c >= 0xFE70 && c <= 0xFEFF) ||
         (c >= 0x10800 && c <= 0x10FFF) || (c >= 0x1E800 && c <= 0x1EFFF);
}

bool IsDigit(std::uint32_t c) { return (c >= '0' && c <= '9') || (c >= 0x0660 && c <= 0x0669); }

bool IsLtrLetter(std::uint32_t c) {
  if (c < 0x80) return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
  if (IsRtlLetter(c)) return false;
  // Letters outside ASCII: everything but the common punctuation, symbol and
  // space blocks.
  return (c < 0x80 || c > 0xBF) && (c < 0x2000 || c > 0x2BFF) && (c < 0x3000 || c > 0x303F) &&
         (c < 0xFF00 || c > 0xFF0F) && (c < 0xFE30 || c > 0xFE6F);
}

void AppendCodePoint(std::string& out, std::uint32_t c) {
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

// `line` (visual order) in logical order.
std::u32string ReorderRtlLine(const std::u32string& line) {
  std::size_t rtl = 0;
  std::size_t ltr = 0;
  for (const char32_t c : line) {
    if (IsRtlLetter(c))
      ++rtl;
    else if (IsLtrLetter(c))
      ++ltr;
  }
  if (rtl == 0) return line;
  const int base = rtl >= ltr ? 1 : 0;
  const std::size_t n = line.size();
  // 0 L, 1 R, 2 digit, 3 neutral
  std::vector<int> kind(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (IsRtlLetter(line[i])) {
      kind[i] = 1;
    } else if (IsDigit(line[i])) {
      kind[i] = 2;
    } else {
      kind[i] = IsLtrLetter(line[i]) ? 0 : 3;
    }
  }
  std::vector<int> level(n, base);
  for (std::size_t i = 0; i < n; ++i) {
    if (kind[i] == 0) {
      level[i] = 0;
    } else if (kind[i] == 1) {
      level[i] = 1;
    } else if (kind[i] == 2) {
      level[i] = 2;  // digits stay left to right, above an R run
    }
  }
  // Neutrals: a run between two strong characters of one direction (digits
  // count as R after R, L after L) takes it, else the line's.
  for (std::size_t i = 0; i < n;) {
    if (kind[i] != 3) {
      ++i;
      continue;
    }
    std::size_t j = i;
    while (j < n && kind[j] == 3) ++j;
    const auto dir_of = [&](std::ptrdiff_t at) {
      if (at < 0 || std::cmp_greater_equal(at, n)) return base;
      return kind[static_cast<std::size_t>(at)] == 0 ? 0 : 1;
    };
    const int before = dir_of(static_cast<std::ptrdiff_t>(i) - 1);
    const int after = dir_of(static_cast<std::ptrdiff_t>(j));
    const int dir = before == after ? before : base;
    for (std::size_t k = i; k < j; ++k) level[k] = dir;
    i = j;
  }
  // Digits between L context stay level 0.
  for (std::size_t i = 0; i < n; ++i) {
    if (kind[i] == 2) {
      std::size_t b = i;
      while (b > 0 && (kind[b - 1] == 2 || kind[b - 1] == 3)) --b;
      const bool after_r = b > 0 && kind[b - 1] == 1;
      std::size_t e = i;
      while (e + 1 < n && kind[e + 1] == 2) ++e;
      const bool before_r = e + 1 < n && kind[e + 1] == 1;
      level[i] = (after_r || before_r || (b == 0 && base == 1)) ? 2 : 0;
    }
  }
  std::u32string out = line;
  int highest = 0;
  int lowest = 99;
  for (const int l : level) {
    highest = std::max(highest, l);
    if (l % 2 == 1) lowest = std::min(lowest, l);
  }
  for (int l = highest; l >= lowest && l >= 1; --l) {
    for (std::size_t i = 0; i < n;) {
      if (level[i] < l) {
        ++i;
        continue;
      }
      std::size_t j = i;
      while (j < n && level[j] >= l) ++j;
      std::reverse(out.begin() + static_cast<std::ptrdiff_t>(i),
                   out.begin() + static_cast<std::ptrdiff_t>(j));
      std::reverse(level.begin() + static_cast<std::ptrdiff_t>(i),
                   level.begin() + static_cast<std::ptrdiff_t>(j));
      i = j;
    }
  }
  return out;
}

struct Glyph {
  std::uint32_t cp = 0;
  int index = 0;  // the character's index on the text page
};

// One line's characters as text: control characters other than tab dropped
// (the page's own newlines end lines before this).
void AppendFiltered(std::string& out, const std::u32string& cps) {
  for (const char32_t c : cps) {
    if ((c < 0x20 && c != '\t') || c == 0x7F || (c >= 0x80 && c < 0xA0)) continue;
    AppendCodePoint(out, c);
  }
}

// A right-to-left line in logical order from the characters' positions.
std::u32string RtlLineByPosition(FPDF_TEXTPAGE text_page, const std::vector<Glyph>& glyphs) {
  struct Placed {
    std::uint32_t cp;
    double left;
    double right;
  };
  std::vector<Placed> placed;
  for (const Glyph& g : glyphs) {
    if (g.cp == ' ' || g.cp == 0xA0 || g.cp == '\t') continue;
    double l = 0;
    double r = 0;
    double bottom = 0;
    double top = 0;
    if (!FPDFText_GetCharBox(text_page, g.index, &l, &r, &bottom, &top)) continue;
    if (r < l) std::swap(l, r);
    placed.push_back({g.cp, l, r});
  }
  if (placed.empty()) return {};
  std::ranges::stable_sort(
      placed, [](const Placed& a, const Placed& b) { return a.left + a.right < b.left + b.right; });
  std::vector<double> widths;
  for (const Placed& p : placed) {
    if (p.right > p.left) widths.push_back(p.right - p.left);
  }
  double typical = 0;
  if (!widths.empty()) {
    std::ranges::nth_element(widths,
                             widths.begin() + static_cast<std::ptrdiff_t>(widths.size() / 2));
    typical = widths[widths.size() / 2];
  }
  std::u32string visual;
  double previous_right = placed.front().left;
  for (const Placed& p : placed) {
    if (!visual.empty() && p.left - previous_right > 0.45 * typical) visual += U' ';
    visual += static_cast<char32_t>(p.cp);
    previous_right = std::max(previous_right, p.right);
  }
  return ReorderRtlLine(visual);
}

// The page's text from its UTF-16 `units`: lines end at "\n" or "\r" ("\r\n"
// one end), a line with right-to-left letters is rebuilt by position.
void AppendPageText(FPDF_TEXTPAGE text_page, const std::vector<unsigned short>& units,
                    std::size_t count, std::string& out) {
  std::vector<Glyph> line;
  int index = 0;
  const auto flush = [&] {
    bool rtl = false;
    for (const Glyph& g : line) rtl = rtl || IsRtlLetter(g.cp);
    std::u32string cps;
    if (rtl) {
      cps = RtlLineByPosition(text_page, line);
    } else {
      for (const Glyph& g : line) cps += static_cast<char32_t>(g.cp);
    }
    AppendFiltered(out, cps);
    line.clear();
  };
  for (std::size_t i = 0; i < count; ++i, ++index) {
    std::uint32_t c = units[i];
    if (c >= 0xD800 && c <= 0xDBFF && i + 1 < count && units[i + 1] >= 0xDC00 &&
        units[i + 1] <= 0xDFFF) {
      c = 0x10000 + ((c - 0xD800) << 10) + (units[i + 1] - 0xDC00);
      ++i;
    } else if (c >= 0xD800 && c <= 0xDFFF) {
      c = 0xFFFD;
    }
    if (c == '\r' || c == '\n') {
      if (c == '\r' && i + 1 < count && units[i + 1] == '\n') {
        ++i;
        ++index;
      }
      flush();
      out += '\n';
      continue;
    }
    line.push_back({c, index});
  }
  flush();
}

// Draws `page` (as a viewer shows it: annotations, no form fields) on a white
// bitmap of the size `render` gives, into `rgb`. False when the bitmap cannot
// be made.
bool RenderPage(FPDF_PAGE page, const RenderOptions& render, std::vector<std::uint8_t>& rgb,
                std::uint32_t& width, std::uint32_t& height) {
  const double raw_w = FPDF_GetPageWidthF(page);
  const double raw_h = FPDF_GetPageHeightF(page);
  if (!std::isfinite(raw_w) || !std::isfinite(raw_h)) return false;
  const double points_w = std::max(raw_w, 1.0);
  const double points_h = std::max(raw_h, 1.0);
  double scale = render.dpi / 72.0;
  double w = points_w * scale;
  double h = points_h * scale;
  // The bitmap's own limits: PDFium's stride is a 32-bit int.
  constexpr double kMostSide = 16384;
  double shrink = 1.0;
  if (render.max_pixels != 0 && w * h > static_cast<double>(render.max_pixels)) {
    shrink = std::sqrt(static_cast<double>(render.max_pixels) / (w * h));
  }
  shrink = std::min({shrink, kMostSide / w, kMostSide / h});
  scale *= shrink;
  width = static_cast<std::uint32_t>(std::max(1.0, std::floor(points_w * scale)));
  height = static_cast<std::uint32_t>(std::max(1.0, std::floor(points_h * scale)));
  FPDF_BITMAP bitmap = FPDFBitmap_Create(static_cast<int>(width), static_cast<int>(height), 0);
  if (bitmap == nullptr) return false;
  FPDFBitmap_FillRect(bitmap, 0, 0, static_cast<int>(width), static_cast<int>(height), 0xFFFFFFFFU);
  FPDF_RenderPageBitmap(bitmap, page, 0, 0, static_cast<int>(width), static_cast<int>(height), 0,
                        FPDF_ANNOT);
  const auto* bgra = static_cast<const std::uint8_t*>(FPDFBitmap_GetBuffer(bitmap));
  const auto stride = static_cast<std::size_t>(FPDFBitmap_GetStride(bitmap));
  rgb.resize(static_cast<std::size_t>(width) * height * 3);
  for (std::uint32_t y = 0; y < height; ++y) {
    const std::uint8_t* in = bgra + (y * stride);
    std::uint8_t* out = rgb.data() + (static_cast<std::size_t>(y) * width * 3);
    for (std::uint32_t x = 0; x < width; ++x, in += 4, out += 3) {
      out[0] = in[2];
      out[1] = in[1];
      out[2] = in[0];
    }
  }
  FPDFBitmap_Destroy(bitmap);
  return true;
}

}  // namespace

Status ExtractText(std::span<const std::uint8_t> pdf, std::uint64_t max_pages,
                   std::uint64_t max_output, const PageSink& sink, std::string& reason,
                   const RenderOptions& render) {
  static const bool initialized = [] {
    FPDF_InitLibrary();
    return true;
  }();
  (void)initialized;
  FPDF_DOCUMENT doc = FPDF_LoadMemDocument64(pdf.data(), pdf.size(), nullptr);
  if (doc == nullptr) {
    const unsigned long error = FPDF_GetLastError();
    reason = error == FPDF_ERR_PASSWORD ? "the PDF is encrypted" : "the PDF cannot be read";
    return error == FPDF_ERR_PASSWORD ? Status::kEncrypted : Status::kBad;
  }
  const int pages = FPDF_GetPageCount(doc);
  Status status = Status::kOk;
  if (max_pages != 0 && std::cmp_greater(pages, max_pages)) {
    reason = "the PDF has more pages than the page limit";
    status = Status::kLimit;
  }
  std::uint64_t written = 0;
  std::string text;
  std::vector<unsigned short> units;
  std::vector<std::uint8_t> rgb;
  for (int p = 0; p < pages && status == Status::kOk; ++p) {
    FPDF_PAGE page = FPDF_LoadPage(doc, p);
    if (page == nullptr) {
      reason = "page " + std::to_string(p + 1) + " cannot be read";
      status = Status::kBad;
      break;
    }
    FPDF_TEXTPAGE text_page = FPDFText_LoadPage(page);
    if (text_page == nullptr) {
      reason = "page " + std::to_string(p + 1) + " has no text layer";
      FPDF_ClosePage(page);
      status = Status::kBad;
      break;
    }
    text.clear();
    if (const int chars = FPDFText_CountChars(text_page); chars > 0) {
      units.assign(static_cast<std::size_t>(chars) + 1, 0);
      const int got = FPDFText_GetText(text_page, 0, chars, units.data());
      AppendPageText(text_page, units, got > 1 ? static_cast<std::size_t>(got - 1) : 0, text);
    }
    FPDFText_ClosePage(text_page);
    PageImage image;
    if (render.dpi > 0) {
      if (!RenderPage(page, render, rgb, image.width, image.height)) {
        reason = "page " + std::to_string(p + 1) + " cannot be drawn";
        FPDF_ClosePage(page);
        status = Status::kBad;
        break;
      }
      image.rgb = rgb;
    }
    FPDF_ClosePage(page);
    written += text.size() + 32;  // the record's framing, bounded
    if (max_output != 0 && written > max_output) {
      reason = "the extracted text is larger than the output limit";
      status = Status::kLimit;
      break;
    }
    sink(p + 1, text, render.dpi > 0 ? &image : nullptr);
  }
  FPDF_CloseDocument(doc);
  if (status == Status::kOk) sink(0, {}, nullptr);  // the end
  return status;
}

}  // namespace llmp::pdf
