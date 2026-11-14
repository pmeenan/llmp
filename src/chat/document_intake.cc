// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "chat/document_intake.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <expected>
#include <format>
#include <string>
#include <string_view>
#include <utility>

#include "base/json.h"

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
  if (IsPdfMediaType(fields.media_type)) {
    return std::unexpected(std::string(
        "PDF documents are not supported yet: a PDF needs PDFium's text extraction (DocIn-2)"));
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

}  // namespace llmp::chat
