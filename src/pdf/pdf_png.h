// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A page image as a PNG (M3.5 DocIn-2c): llmp-pdf's encoding of what PDFium
// drew, deflate-compressed through the zlib the PDF module already links
// (base::EncodePng stores uncompressed blocks, which would make a page
// several megabytes). Lossless, so the image a model sees is the pixels
// PDFium drew.

#ifndef LLMP_PDF_PDF_PNG_H_
#define LLMP_PDF_PDF_PNG_H_

#include <cstdint>
#include <expected>
#include <string>
#include <vector>

#include "pdf/pdf_text.h"

namespace llmp::pdf {

// `image` as an 8-bit RGB PNG (filter type 0 on every row, one IDAT).
std::expected<std::vector<std::uint8_t>, std::string> EncodePagePng(const PageImage& image);

}  // namespace llmp::pdf

#endif  // LLMP_PDF_PDF_PNG_H_
