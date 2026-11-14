// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "chat/document_intake.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <expected>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

#include "base/json.h"
#include "base/sha256.h"

namespace llmp::chat {
namespace {

std::string Lower(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

std::string_view Trim(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  return s;
}

// "Text/Plain; charset=utf-8" -> "text/plain".
std::string BaseType(std::string_view declared) {
  const auto semi = declared.find(';');
  if (semi != std::string_view::npos) declared = declared.substr(0, semi);
  return Lower(Trim(declared));
}

bool IsGeneric(std::string_view type) {
  return type.empty() || type == "application/octet-stream" || type == "binary/octet-stream";
}

// Types whose bytes are text a model reads as written. text/html is left
// out: reading markup as prose is not the conversion the plan asks for.
bool IsPlainTextType(std::string_view type) {
  if (type == "text/html" || type == "text/rtf" || type == "text/richtext") return false;
  if (type.starts_with("text/")) return true;
  static constexpr auto kApplication = std::to_array<std::string_view>(
      {"application/json", "application/x-ndjson", "application/jsonl", "application/yaml",
       "application/x-yaml", "application/toml", "application/xml", "application/javascript",
       "application/x-javascript", "application/x-sh", "application/sql", "application/x-sql",
       "application/x-httpd-php", "application/typescript"});
  return std::ranges::find(kApplication, type) != kApplication.end();
}

// Extensions of text documents (code, data, markup written as text).
std::string TypeFromExtension(std::string_view filename) {
  const auto dot = filename.rfind('.');
  if (dot == std::string_view::npos) return {};
  const std::string ext = Lower(filename.substr(dot + 1));
  static constexpr auto kText = std::to_array<std::string_view>(
      {"txt",  "text",  "md",    "markdown", "rst",   "csv",  "tsv", "json", "jsonl", "ndjson",
       "yaml", "yml",   "toml",  "ini",      "cfg",   "conf", "log", "xml",  "sql",   "sh",
       "bash", "zsh",   "py",    "js",       "mjs",   "ts",   "tsx", "jsx",  "c",     "h",
       "cc",   "cpp",   "cxx",   "hpp",      "hh",    "cu",   "cuh", "rs",   "go",    "java",
       "kt",   "swift", "rb",    "php",      "pl",    "lua",  "r",   "cs",   "scala", "css",
       "tex",  "diff",  "patch", "proto",    "cmake", "mk"});
  if (std::ranges::find(kText, std::string_view(ext)) == kText.end()) return {};
  return "text/plain";
}

void AppendTag(std::string& out, std::string_view tag, std::string_view body) {
  out += std::format("<{}>", tag);
  out += body;
  out += std::format("</{}>\n", tag);
}

}  // namespace

bool IsPdfMediaType(std::string_view media_type) {
  const std::string t = BaseType(media_type);
  return t == "application/pdf" || t == "application/x-pdf";
}

bool IsPdfDocument(const DocumentFields& fields) {
  if (IsPdfMediaType(fields.media_type)) return true;
  if (!IsGeneric(BaseType(fields.media_type))) return false;
  const auto pdf_name = [](std::string_view name) { return Lower(name).ends_with(".pdf"); };
  return pdf_name(fields.filename) || pdf_name(fields.title);
}

std::string TextDocumentType(const DocumentFields& fields) {
  std::string type = BaseType(fields.media_type);
  if (IsGeneric(type)) {
    type = TypeFromExtension(fields.filename);
    if (type.empty()) type = TypeFromExtension(fields.title);
  }
  return IsPlainTextType(type) ? type : std::string();
}

std::expected<std::string, std::string> FrameTextDocument(const DocumentFields& fields,
                                                          std::string_view bytes) {
  if (IsPdfDocument(fields)) {
    return std::unexpected(std::string("a PDF document takes a base64 source (application/pdf)"));
  }
  if (const auto semi = fields.media_type.find(';'); semi != std::string_view::npos) {
    const std::string params = Lower(fields.media_type.substr(semi));
    if (const auto cs = params.find("charset="); cs != std::string::npos) {
      std::string_view value = Trim(std::string_view(params).substr(cs + 8));
      if (const auto end = value.find(';'); end != std::string_view::npos)
        value = value.substr(0, end);
      std::string v(value);
      std::erase(v, '"');
      if (v != "utf-8" && v != "utf8" && v != "us-ascii" && v != "ascii") {
        return std::unexpected(
            std::format("the document's charset {} is not supported: only UTF-8", v));
      }
    }
  }
  if (TextDocumentType(fields).empty()) {
    const std::string declared = BaseType(fields.media_type);
    return std::unexpected(std::format(
        "documents of type {} are not supported: plain text documents (text/*, JSON, YAML, XML, "
        "source code) are read as written",
        declared.empty() ? std::string("(none)") : declared));
  }
  if (bytes.starts_with("\xEF\xBB\xBF")) bytes.remove_prefix(3);
  if (const auto bad = base::json::FirstInvalidUtf8(bytes)) {
    return std::unexpected(
        std::format("the document is not valid UTF-8 (first bad byte at offset {})", *bad));
  }
  if (bytes.find('\0') != std::string_view::npos) {
    return std::unexpected("the document holds NUL bytes, so it is not plain text");
  }
  std::string out;
  out.reserve(bytes.size() + 128 + fields.title.size() + fields.filename.size() +
              fields.context.size());
  out += "<document>\n";
  const std::string_view name = !fields.title.empty() ? fields.title : fields.filename;
  if (!name.empty()) AppendTag(out, "source", name);
  if (!fields.context.empty()) AppendTag(out, "context", fields.context);
  out += "<document_content>\n";
  out += bytes;
  if (!bytes.empty() && bytes.back() != '\n') out += '\n';
  out += "</document_content>\n</document>";
  return out;
}

// ------------------------------------------------------------------ PDF

namespace {

std::mutex g_extractor_mutex;
std::shared_ptr<const PdfExtractor>
    g_extractor;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
thread_local const std::function<bool()>* t_cancel = nullptr;
thread_local PdfResultCache* t_cache = nullptr;

bool ReadNumber(std::string_view& s, std::uint64_t& out) {
  const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
  if (ec != std::errc() || end == s.data()) return false;
  s.remove_prefix(static_cast<std::size_t>(end - s.data()));
  return true;
}

}  // namespace

void RegisterPdfExtractor(std::shared_ptr<const PdfExtractor> extractor) {
  const std::scoped_lock lock(g_extractor_mutex);
  g_extractor = std::move(extractor);
}

std::shared_ptr<const PdfExtractor> RegisteredPdfExtractor() {
  const std::scoped_lock lock(g_extractor_mutex);
  return g_extractor;
}

PdfCancelScope::PdfCancelScope(const std::function<bool()>* cancelled) : previous_(t_cancel) {
  t_cancel = cancelled;
}
PdfCancelScope::~PdfCancelScope() { t_cancel = previous_; }

PdfCacheScope::PdfCacheScope(PdfResultCache* cache) : previous_(t_cache) { t_cache = cache; }
PdfCacheScope::~PdfCacheScope() { t_cache = previous_; }

bool PdfCancelRequested() { return t_cancel != nullptr && *t_cancel && (*t_cancel)(); }

std::expected<PdfPages, std::string> ParsePdfOutput(std::string_view out) {
  constexpr std::string_view kHeader = "llmp-pdf 1\n";
  if (!out.starts_with(kHeader)) return std::unexpected("the extractor's output has no header");
  out.remove_prefix(kHeader.size());
  PdfPages pages;
  for (;;) {
    if (out.starts_with("end ")) {
      out.remove_prefix(4);
      std::uint64_t count = 0;
      if (!ReadNumber(out, count) || out != "\n") {
        return std::unexpected("the extractor's end line is malformed");
      }
      if (count != pages.size()) {
        return std::unexpected("the extractor's page count does not match its pages");
      }
      return pages;
    }
    if (!out.starts_with("page ")) return std::unexpected("the extractor's output is cut short");
    out.remove_prefix(5);
    std::uint64_t index = 0;
    std::uint64_t bytes = 0;
    if (!ReadNumber(out, index) || !out.starts_with(' ')) {
      return std::unexpected("a page record is malformed");
    }
    out.remove_prefix(1);
    if (!ReadNumber(out, bytes) || !out.starts_with('\n')) {
      return std::unexpected("a page record is malformed");
    }
    out.remove_prefix(1);
    if (index != pages.size() + 1) return std::unexpected("the pages are out of order");
    if (bytes > out.size() || out.size() - bytes < 1 || out[bytes] != '\n') {
      return std::unexpected("a page's bytes run past the output");
    }
    const std::string_view text = out.substr(0, bytes);
    if (base::json::FirstInvalidUtf8(text) || text.find('\0') != std::string_view::npos) {
      return std::unexpected("a page's text is not well-formed UTF-8");
    }
    pages.emplace_back(text);
    out.remove_prefix(bytes + 1);
  }
}

PdfFailure PdfExitFailure(int exit_code, int signal, std::string_view standard_error) {
  using Kind = PdfFailure::Kind;
  while (!standard_error.empty() && std::isspace(static_cast<unsigned char>(standard_error.back())))
    standard_error.remove_suffix(1);
  const std::string reason(standard_error.substr(0, 200));
  if (signal == 6) {  // SIGABRT: PDFium aborts when an allocation fails under the memory bound
    return {Kind::kLimit, "the PDF took more memory to read than the memory limit allows"};
  }
  if (signal != 0) {
    return {Kind::kFailed, std::format("the PDF extractor was ended by signal {}", signal)};
  }
  switch (exit_code) {
    case 2:
      return {Kind::kBad, "the PDF cannot be read: it is damaged or not a PDF"};
    case 3:
      return {Kind::kLimit, "the PDF is larger than a limit: " + reason};
    case 4:
      return {Kind::kEncrypted,
              "the PDF is encrypted: password-protected PDFs are not supported (no password is "
              "ever supplied)"};
    default:
      return {Kind::kFailed,
              std::format("the PDF extractor failed (status {}): {}", exit_code, reason)};
  }
}

std::expected<std::string, PdfFailure> FramePdfDocument(const DocumentFields& fields,
                                                        const PdfPages& pages) {
  const std::string_view name = !fields.title.empty() ? fields.title : fields.filename;
  std::string out;
  std::size_t with_text = 0;
  for (std::size_t i = 0; i < pages.size(); ++i) {
    std::string_view text = pages[i];
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())))
      text.remove_suffix(1);
    std::size_t lead = 0;
    while (lead < text.size() && std::isspace(static_cast<unsigned char>(text[lead]))) ++lead;
    text.remove_prefix(lead);
    if (text.empty()) continue;
    ++with_text;
    if (!out.empty()) out += '\n';
    out += "<document>\n";
    std::string label = name.empty() ? std::string() : std::string(name) + ", ";
    label += std::format("page {} of {}", i + 1, pages.size());
    AppendTag(out, "source", label);
    if (!fields.context.empty()) AppendTag(out, "context", fields.context);
    out += "<document_content>\n";
    out += text;
    out += "\n</document_content>\n</document>";
  }
  if (with_text == 0) {
    return std::unexpected(PdfFailure{
        PdfFailure::Kind::kNoText,
        "the PDF has no text layer (its pages are images); text is read from a PDF's text layer "
        "and there is no OCR"});
  }
  return out;
}

std::expected<std::string, PdfFailure> ReadPdfDocument(const DocumentFields& fields,
                                                       std::span<const std::uint8_t> pdf,
                                                       const PdfLimits& limits) {
  const auto extractor = RegisteredPdfExtractor();
  if (extractor == nullptr) {
    return std::unexpected(PdfFailure{
        PdfFailure::Kind::kUnavailable,
        "PDF documents are not available in this build: llmp-pdf, the PDF text extractor (the "
        "optional pdf module), is not installed"});
  }
  // A parse retried while it waits for request memory reads the same bytes
  // again: the framed text is kept, not extracted again.
  // Keyed by a SHA-256 of the exact bytes and the framing fields (a weaker
  // key could return another PDF's text), plus the size.
  base::Sha256 hash;
  for (const std::string_view part : {fields.title, fields.filename, fields.context}) {
    const std::uint64_t n = part.size();
    hash.Update(std::string_view(reinterpret_cast<const char*>(&n), sizeof n)).Update(part);
  }
  hash.Update(std::as_bytes(pdf));
  const std::string key = std::format("{}:{}", pdf.size(), base::ToHex(hash.Finish()));
  if (t_cache != nullptr) {
    if (const auto it = t_cache->framed.find(key); it != t_cache->framed.end()) return it->second;
  }
  auto pages = extractor->Extract(pdf, limits);
  if (!pages) return std::unexpected(std::move(pages.error()));
  auto framed = FramePdfDocument(fields, *pages);
  if (framed && t_cache != nullptr) t_cache->framed[key] = *framed;
  return framed;
}

}  // namespace llmp::chat
