// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The text of a PDF, page by page, through PDFium (M3.5 DocIn-2): what
// llmp-pdf writes and the fuzz entry exercises. Lines of right-to-left text
// come out in logical order (PDFium reports the drawn order).

#ifndef LLMP_PDF_PDF_TEXT_H_
#define LLMP_PDF_PDF_TEXT_H_

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace llmp::pdf {

enum class Status : std::uint8_t { kOk, kBad, kLimit, kEncrypted };

// Called with (page index from 1, the page's text) for each page, and once
// with (0, {}) after the last page of a PDF read whole.
using PageSink = std::function<void(int page, std::string_view text)>;

// Reads `pdf` (0 for a limit: none): every page to `sink` in order. On a
// status but kOk, `reason` says why and the pages given so far are not the
// document's text.
Status ExtractText(std::span<const std::uint8_t> pdf, std::uint64_t max_pages,
                   std::uint64_t max_output, const PageSink& sink, std::string& reason);

}  // namespace llmp::pdf

#endif  // LLMP_PDF_PDF_TEXT_H_
