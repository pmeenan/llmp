// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The text of a PDF, page by page, through PDFium (M3.5 DocIn-2), and
// optionally each page drawn (DocIn-2c): what llmp-pdf writes and the fuzz
// entry exercises. Lines of right-to-left text come out in logical order
// (PDFium reports the drawn order).

#ifndef LLMP_PDF_PDF_TEXT_H_
#define LLMP_PDF_PDF_TEXT_H_

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace llmp::pdf {

enum class Status : std::uint8_t { kOk, kBad, kLimit, kEncrypted };

// A page drawn on white by PDFium's renderer (AGG, its own fonts for what a
// PDF does not embed): interleaved 8-bit RGB, row-major from the top left.
struct PageImage {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::span<const std::uint8_t> rgb;  // width * height * 3
};

// How pages are drawn: `dpi` pixels per inch of the page's size in points
// (72 to the inch), the whole page (its crop box, rotation applied), shrunk
// by one factor in both directions when it would pass `max_pixels` (0: no
// bound beyond the format's). `dpi` 0 draws nothing.
struct RenderOptions {
  double dpi = 0;
  std::uint64_t max_pixels = 0;
};

// Called with (page index from 1, the page's text, its drawn image or null
// when pages are not drawn) for each page, and once with (0, {}, null) after
// the last page of a PDF read whole. The image is valid during the call.
using PageSink = std::function<void(int page, std::string_view text, const PageImage* image)>;

// Reads `pdf` (0 for a limit: none): every page to `sink` in order. On a
// status but kOk, `reason` says why and the pages given so far are not the
// document's text.
Status ExtractText(std::span<const std::uint8_t> pdf, std::uint64_t max_pages,
                   std::uint64_t max_output, const PageSink& sink, std::string& reason,
                   const RenderOptions& render = {});

}  // namespace llmp::pdf

#endif  // LLMP_PDF_PDF_TEXT_H_
