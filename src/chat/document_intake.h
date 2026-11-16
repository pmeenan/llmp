// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Document inputs (M3.5 DocIn-1; docs/plan.md, "DocIn"): an Anthropic
// `document` block or an OpenAI `file` part that holds a plain-text document
// becomes one framed text part of the turn, so its tokens are counted by the
// tokenizer like any other text and every model reads it. Hosted APIs never
// show a model document bytes either: they show extracted text. A document
// this module cannot read as text (HTML and Office formats, binary data) is
// refused with a reason; nothing is guessed. A PDF (DocIn-2b) is read by the
// out-of-process extractor llmp-pdf (src/pdf; the optional `pdf` module): its
// text, page by page, each page framed as one `<document>`, and, for a model
// that takes images (DocIn-2c), each page drawn as an image the way the hosted
// APIs show a PDF page: the page's `<document>` text, then its image through
// the same image intake as any other. The extractor
// itself is a PdfExtractor the runtime registers; this module holds the
// protocol's reader, the framing and the refusals.

#ifndef LLMP_CHAT_DOCUMENT_INTAKE_H_
#define LLMP_CHAT_DOCUMENT_INTAKE_H_

#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace llmp::chat {

// What the request said about one document.
struct DocumentFields {
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string_view media_type = {};  // as declared (parameters allowed), may be empty
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string_view filename = {};  // OpenAI's `filename`, may be empty
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string_view title = {};  // Anthropic's `title`, may be empty
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string_view context = {};  // Anthropic's `context`, may be empty
};

// The media type a document's bytes are read as: the declared one without
// parameters, lowercased; an empty or generic (application/octet-stream)
// declaration falls back to the filename's extension. Empty when the type is
// not a plain-text one this module reads.
std::string TextDocumentType(const DocumentFields& fields);

// Whether `media_type` (parameters allowed) names a PDF.
bool IsPdfMediaType(std::string_view media_type);
// Whether the document is a PDF: declared one, or a generic type with a
// `.pdf` filename or title.
bool IsPdfDocument(const DocumentFields& fields);

// The text a text document contributes to its turn:
//   <document>
//   <source>NAME</source>            (title, else filename, when present)
//   <context>CONTEXT</context>       (when present)
//   <document_content>
//   BYTES (UTF-8, a leading byte order mark dropped)
//   </document_content>
//   </document>
// the framing Anthropic documents for documents placed in a prompt. Refuses
// bytes that are not well-formed UTF-8, hold a NUL, or a type that is not
// plain text, with the reason for the 400.
std::expected<std::string, std::string> FrameTextDocument(const DocumentFields& fields,
                                                          std::string_view bytes);

// ------------------------------------------------------------------ PDF

// Why a PDF could not be read; each is an honest 400 (rule 11), `kLimit`
// names the bound that was passed, `kCancelled` is a client that left.
struct PdfFailure {
  enum class Kind : std::uint8_t {
    kUnavailable,  // this build or install has no extractor (core profile)
    kBad,          // not a PDF, or damaged beyond reading
    kEncrypted,    // password-protected: no password is ever supplied
    kLimit,        // passed the input, page, output or memory bound
    kNoText,       // read, but no page has a text layer (no OCR)
    kCancelled,    // the request ended while the PDF was read
    kFailed,       // the extractor could not run or broke its protocol
  };
  Kind kind = Kind::kFailed;
  std::string message;
};

// The bounds an extraction runs under, from real memory (D-102): never 0.
struct PdfLimits {
  std::uint64_t max_input = 0;  // the PDF's bytes
  std::uint64_t max_pages = 0;
  std::uint64_t max_output = 0;  // the extractor's whole output, framing included
  std::uint64_t max_memory = 0;  // the extractor's address space
  // Pages drawn as images (DocIn-2c); render_dpi 0 draws none.
  std::uint64_t render_dpi = 0;
  std::uint64_t max_image_pixels = 0;  // per page: the drawing is shrunk to fit
  std::uint64_t max_image_output = 0;  // the PNGs together
};

// One PDF's text, a string per page (page i + 1), trimmed of nothing.
using PdfPages = std::vector<std::string>;

// What the extractor read: the text of each page and, when pages were drawn,
// each page's PNG (the same count as `pages`, else empty).
struct PdfRead {
  PdfPages pages;
  std::vector<std::vector<std::uint8_t>> images;
  bool operator==(const PdfRead&) const = default;
};

// Runs the extractor on `pdf` under `limits`. Registered by the runtime
// (RegisterPdfExtractor); implementations end the extraction promptly when
// PdfCancelRequested() says so.
class PdfExtractor {
 public:
  PdfExtractor() = default;
  PdfExtractor(const PdfExtractor&) = delete;
  PdfExtractor& operator=(const PdfExtractor&) = delete;
  PdfExtractor(PdfExtractor&&) = delete;
  PdfExtractor& operator=(PdfExtractor&&) = delete;
  virtual ~PdfExtractor() = default;
  virtual std::expected<PdfRead, PdfFailure> Extract(std::span<const std::uint8_t> pdf,
                                                     const PdfLimits& limits) const = 0;
};

// The extractor requests use: process-wide, null until registered (a core
// build registers none, and a PDF is refused by name).
void RegisterPdfExtractor(std::shared_ptr<const PdfExtractor> extractor);
std::shared_ptr<const PdfExtractor> RegisteredPdfExtractor();

// While alive, the calling thread's extractions poll `cancelled` (null: never):
// the request's client leaving ends the extractor process.
class PdfCancelScope {
 public:
  explicit PdfCancelScope(const std::function<bool()>* cancelled);
  PdfCancelScope(const PdfCancelScope&) = delete;
  PdfCancelScope& operator=(const PdfCancelScope&) = delete;
  PdfCancelScope(PdfCancelScope&&) = delete;
  PdfCancelScope& operator=(PdfCancelScope&&) = delete;
  ~PdfCancelScope();

 private:
  const std::function<bool()>* previous_;
};
bool PdfCancelRequested();

// Whether the request being parsed on this thread may be given page images
// (DocIn-2c): its model takes images. The server's parse thread holds
// `takes_images` (model name -> whether it takes images) in a PdfImageScope;
// each request parser then opens a PdfModelScope with the request's model
// before it reads content. Without both, no page is drawn.
class PdfImageScope {
 public:
  explicit PdfImageScope(const std::function<bool(std::string_view)>* takes_images);
  PdfImageScope(const PdfImageScope&) = delete;
  PdfImageScope& operator=(const PdfImageScope&) = delete;
  PdfImageScope(PdfImageScope&&) = delete;
  PdfImageScope& operator=(PdfImageScope&&) = delete;
  ~PdfImageScope();

 private:
  const std::function<bool(std::string_view)>* previous_;
};
class PdfModelScope {
 public:
  explicit PdfModelScope(std::string_view model);
  PdfModelScope(const PdfModelScope&) = delete;
  PdfModelScope& operator=(const PdfModelScope&) = delete;
  PdfModelScope(PdfModelScope&&) = delete;
  PdfModelScope& operator=(PdfModelScope&&) = delete;
  ~PdfModelScope();

 private:
  bool previous_;
};
bool PdfPageImagesWanted();

// The pixels one drawn page may hold, and the resolution it is drawn at
// before that shrinks it: pages at 144 dpi (twice the 72 points to the inch,
// as hosted APIs draw them, about 1,190 by 1,680 for A4) and no more than
// kPdfPagePixels (the image intake's own bound on one image, 32 Mi pixels,
// is far above both).
inline constexpr std::uint64_t kPdfRenderDpi = 144;
inline constexpr std::uint64_t kPdfPagePixels = 4ULL << 20;

// One piece of a document's contribution to its turn: framed text, or a page
// image (PNG), exactly one of them set.
struct DocumentPart {
  std::string text;
  std::vector<std::uint8_t> png;
};

// Framed text of PDFs already read by one parse (the runtime keeps it across
// the retries of a parse that waits for request memory, so the extractor is
// not started again); ReadPdfDocument uses the calling thread's, if set.
struct PdfResultCache {
  // SHA-256 of the bytes, fields and drawing -> the parts
  std::map<std::string, std::shared_ptr<const std::vector<DocumentPart>>> framed;
};
class PdfCacheScope {
 public:
  explicit PdfCacheScope(PdfResultCache* cache);
  PdfCacheScope(const PdfCacheScope&) = delete;
  PdfCacheScope& operator=(const PdfCacheScope&) = delete;
  PdfCacheScope(PdfCacheScope&&) = delete;
  PdfCacheScope& operator=(PdfCacheScope&&) = delete;
  ~PdfCacheScope();

 private:
  PdfResultCache* previous_;
};

// Reads llmp-pdf's standard output ("llmp-pdf 2", a "page N BYTES" record with
// its bytes and a newline per page, each followed, when pages are drawn, by an
// "image N BYTES" record holding a PNG, then "end N"): the pages in order,
// every one well-formed UTF-8, every image a PNG signature and all or none
// drawn. Anything else, including bytes after "end", is a broken protocol.
std::expected<PdfRead, std::string> ParsePdfOutput(std::string_view output);

// Maps the extractor's exit status to its failure: `exit_code` (-1 when it
// ended by a signal): SIGABRT (PDFium aborts when an allocation fails under
// the memory bound) is a passed limit; any other signal is a 500, because a
// SIGSEGV under RLIMIT_AS cannot honestly be told from a crash. The start of
// its standard error is kept.
PdfFailure PdfExitFailure(int exit_code, int signal, std::string_view standard_error);

// The text a PDF contributes: one `<document>` per page with text, in the
// framing above, its <source> the title or filename and "page N of M". A PDF
// whose pages hold no text is refused (kNoText).
std::expected<std::string, PdfFailure> FramePdfDocument(const DocumentFields& fields,
                                                        const PdfPages& pages);

// What a PDF read contributes as ordered parts. Without drawn pages: the one
// text FramePdfDocument gives (a PDF with no text layer is refused: no OCR).
// With them (a model that takes images): per page its `<document>` text, if
// it has any, then its image; a PDF without a text layer is then its images
// alone, which the model reads itself.
std::expected<std::vector<DocumentPart>, PdfFailure> FramePdfParts(const DocumentFields& fields,
                                                                   const PdfRead& read);

// The whole intake: extraction under `limits`, then framing. The parts'
// pages are drawn when `limits.render_dpi` is set.
std::expected<std::vector<DocumentPart>, PdfFailure> ReadPdfDocument(
    const DocumentFields& fields, std::span<const std::uint8_t> pdf, const PdfLimits& limits);

}  // namespace llmp::chat

#endif  // LLMP_CHAT_DOCUMENT_INTAKE_H_
