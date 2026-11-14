// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Document inputs (M3.5 DocIn-1; docs/plan.md, "DocIn"): an Anthropic
// `document` block or an OpenAI `file` part that holds a plain-text document
// becomes one framed text part of the turn, so its tokens are counted by the
// tokenizer like any other text and every model reads it. Hosted APIs never
// show a model document bytes either: they show extracted text. A document
// this module cannot read as text (PDF until DocIn-2, HTML and Office
// formats, binary data) is refused with a reason; nothing is guessed.

#ifndef LLMP_CHAT_DOCUMENT_INTAKE_H_
#define LLMP_CHAT_DOCUMENT_INTAKE_H_

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>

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

}  // namespace llmp::chat

#endif  // LLMP_CHAT_DOCUMENT_INTAKE_H_
