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
// text, page by page, each page framed as one `<document>`. The extractor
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
  std::string_view media_type = {};  // as declared (parameters allowed), may be empty
  std::string_view filename = {};    // OpenAI's `filename`, may be empty
  std::string_view title = {};       // Anthropic's `title`, may be empty
  std::string_view context = {};     // Anthropic's `context`, may be empty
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
};

// One PDF's text, a string per page (page i + 1), trimmed of nothing.
using PdfPages = std::vector<std::string>;

// Runs the extractor on `pdf` under `limits`. Registered by the runtime
// (RegisterPdfExtractor); implementations end the extraction promptly when
// PdfCancelRequested() says so.
class PdfExtractor {
 public:
  virtual ~PdfExtractor() = default;
  virtual std::expected<PdfPages, PdfFailure> Extract(std::span<const std::uint8_t> pdf,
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
  ~PdfCancelScope();

 private:
  const std::function<bool()>* previous_;
};
bool PdfCancelRequested();

// Framed text of PDFs already read by one parse (the runtime keeps it across
// the retries of a parse that waits for request memory, so the extractor is
// not started again); ReadPdfDocument uses the calling thread's, if set.
struct PdfResultCache {
  std::map<std::string, std::string> framed;  // SHA-256 of the bytes and fields -> text
};
class PdfCacheScope {
 public:
  explicit PdfCacheScope(PdfResultCache* cache);
  PdfCacheScope(const PdfCacheScope&) = delete;
  PdfCacheScope& operator=(const PdfCacheScope&) = delete;
  ~PdfCacheScope();

 private:
  PdfResultCache* previous_;
};

// Reads llmp-pdf's standard output ("llmp-pdf 1", a "page N BYTES" record with
// its bytes and a newline per page, then "end N"): the pages in order, every
// one well-formed UTF-8. Anything else, including bytes after "end", is a
// broken protocol.
std::expected<PdfPages, std::string> ParsePdfOutput(std::string_view output);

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

// The whole intake: extraction under `limits`, then framing.
std::expected<std::string, PdfFailure> ReadPdfDocument(const DocumentFields& fields,
                                                       std::span<const std::uint8_t> pdf,
                                                       const PdfLimits& limits);

}  // namespace llmp::chat

#endif  // LLMP_CHAT_DOCUMENT_INTAKE_H_
