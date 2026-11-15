// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The runtime's side of PDF inputs (M3.5 DocIn-2b; docs/plan.md, "DocIn"):
// llmp-pdf, the confined extractor program (src/pdf), run per PDF as a child
// process on pipes, killed when the request's client leaves, its bounds
// derived from real memory (D-102).

#ifndef LLMP_RUNTIME_PDF_EXTRACT_H_
#define LLMP_RUNTIME_PDF_EXTRACT_H_

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>

#include "chat/document_intake.h"

namespace llmp::runtime {

class RequestMemory;

// The extractor that runs the program at `program`. Never passes
// --no-confine: a process that cannot confine itself fails the extraction.
std::shared_ptr<const chat::PdfExtractor> MakeProcessPdfExtractor(std::filesystem::path program);

// Where the installed llmp-pdf is: beside the running executable (the
// package's libexec/llmp, or a build directory's src/runtime next to
// ../pdf). None when this build has none (the core profile).
std::optional<std::filesystem::path> LocatePdfProgram();

// Registers the process extractor when llmp-pdf is found (once, at startup).
void InstallPdfExtractor();

// The bounds for a PDF of `input_bytes` while `memory` (null: a fixed
// room) has its remaining capacity to hold the text and its framing, the
// child's address space half the memory available now. Never 0. With
// `page_images` the pages are drawn too (DocIn-2c) and the PNGs' bytes are
// bounded by the room as well.
chat::PdfLimits DerivePdfLimits(const RequestMemory* memory, std::uint64_t input_bytes,
                                bool page_images = false);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_PDF_EXTRACT_H_
