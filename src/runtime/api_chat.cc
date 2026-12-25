// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "base/json.h"
#include "chat/document_intake.h"
#include "chat/media_intake.h"
#include "grammar/compiler.h"
#include "grammar/schema_validator.h"
#include "runtime/api.h"
#include "runtime/api_files.h"
#include "runtime/pdf_extract.h"
#include "runtime/reasoning_sig.h"

namespace llmp::runtime::api {
namespace detail {
bool ModifierField(std::string_view key) {
  return key == "presence_penalty" || key == "frequency_penalty" || key == "repetition_penalty" ||
         key == "logit_bias" || key == "typical_p" || key == "dry_multiplier" ||
         key == "dry_base" || key == "dry_allowed_length" || key == "dry_penalty_last_n";
}
std::expected<void, Error> ParseModifier(ChatRequest& request, std::string_view key,
                                         const base::json::Value& v) {
  auto& m = request.modifiers;
  const std::string name(key);
  auto invalid = [&] { return Bad("invalid " + name + " value", name); };
  if (v.is_null()) return {};
  if (key == "logit_bias") {
    if (!v.is_object() || v.size() > 65536) return invalid();
    m.bias.reserve(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
      auto id = v.key(i);
      std::uint32_t token = 0;
      auto [end, ec] = std::from_chars(id.data(), id.data() + id.size(), token);
      auto b = v.member(i);
      auto bias = b.is_number() ? b.float64() : std::nullopt;
      if (ec != std::errc{} || end != id.data() + id.size() || token > INT32_MAX || !bias ||
          !std::isfinite(*bias) || std::abs(*bias) > 100)
        return invalid();
      m.bias.emplace_back(static_cast<std::int32_t>(token), static_cast<float>(*bias));
    }
    std::ranges::sort(m.bias);
    if (std::ranges::adjacent_find(m.bias, {}, &decltype(m.bias)::value_type::first) !=
        m.bias.end())
      return invalid();
    return {};
  }
  auto x = v.is_number() ? v.float64() : std::nullopt;
  if (!x || !std::isfinite(*x)) return invalid();
  if (key == "presence_penalty" || key == "frequency_penalty") {
    if (std::abs(*x) > 2) return invalid();
    (key == "presence_penalty" ? m.presence_penalty : m.frequency_penalty) = *x;
  } else if (key == "repetition_penalty") {
    if (*x <= 0) return invalid();
    m.repetition_penalty = *x;
  } else if (key == "typical_p") {
    if (*x <= 0 || *x > 1) return invalid();
    m.typical_p = *x;
  } else if (key == "dry_multiplier") {
    if (*x < 0) return invalid();
    m.dry_multiplier = *x;
  } else if (key == "dry_base") {
    if (*x < 1) return invalid();
    m.dry_base = *x;
  } else {
    auto n = v.int64();
    if (!n || *n < 0 || *n > INT32_MAX || (key == "dry_allowed_length" && *n == 0))
      return invalid();
    (key == "dry_allowed_length" ? m.dry_allowed_length : m.dry_penalty_last_n) =
        static_cast<std::uint32_t>(*n);
  }
  return {};
}

std::expected<StructuredOutputSpec, Error> ParseConstraint(std::string_view kind,
                                                           const base::json::Value& v) {
  auto invalid = [&] {
    return Bad("invalid or unsupported " + std::string(kind) + " constraint",
               "structured_outputs." + std::string(kind));
  };
  std::string source;
  if (kind == "choice") {
    if (!v.is_array() || !v.size() || v.size() > 8192) return invalid();
    source = "root ::= ";
    for (std::size_t i = 0; i < v.size(); ++i) {
      if (!v.at(i).is_string() || v.at(i).string().size() > grammar::SchemaLimits{}.max_bytes)
        return invalid();
      if (i) source += " | ";
      base::json::AppendValue(v.at(i), source);
      if (source.size() > grammar::SchemaLimits{}.max_bytes) return invalid();
    }
  } else {
    if (!v.is_string() || v.string().size() > grammar::SchemaLimits{}.max_bytes) return invalid();
    source = v.string();
  }
  auto ebnf = grammar::CheckedEbnf(source, kind == "regex");
  if (!ebnf) return invalid();
  return StructuredOutputSpec{
      .kind = kind == "regex" ? ResponseFormatKind::kRegex : ResponseFormatKind::kEbnf,
      .canonical_schema_json = std::move(*ebnf)};
}
}  // namespace detail
namespace {

namespace json = base::json;
using detail::Bad;
using detail::Ignored;
using detail::kNameIndexEntryBytes;
using detail::ParseMaxTokens;
using detail::ParseStop;
using detail::Quoted;

// A number that must equal `value` (a parameter accepted only at the
// value that means "off").
bool NumberIs(const json::Value& v, double value) {
  if (!v.is_number()) {
    return false;
  }
  const std::optional<double> x = v.float64();
  return x && *x == value;
}

// A message's content: a string, or owned ordered text/media parts.
std::expected<chat::Content, Error> Content(const json::Value& content, const std::string& at,
                                            Ignored& ignored, RequestMemory* memory,
                                            MemoryCharge& charge, Role role) {
  if (content.is_string()) {
    return chat::Content(std::string(content.string()));
  }
  if (!content.is_array()) {
    return Bad(std::format("{}.content must be a string or an array of text parts", at),
               at + ".content");
  }
  // Any number of parts: their bytes are the body's (D-102).
  const std::uint64_t parts_bytes = content.size() * sizeof(chat::MessagePart);
  if (memory != nullptr && !charge.Add(*memory, parts_bytes)) {
    return std::unexpected(MemoryRefusal(*memory, parts_bytes, "message parts"));
  }
  std::vector<chat::MessagePart> text;
  text.reserve(content.size());
  for (std::size_t j = 0; j < content.size(); ++j) {
    const json::Value part = content.at(j);
    const std::string where = std::format("{}.content[{}]", at, j);
    if (!part.is_object()) {
      return Bad(where + " must be an object", where);
    }
    auto type = part.find("type");
    if (!type || !type->is_string()) {
      return Bad(where + ".type must be a string", where + ".type");
    }
    const std::string_view ptype = type->string();
    if (ptype == "text") {
      for (std::size_t k = 0; k < part.size(); ++k) {
        const std::string_view key = part.key(k);
        if (key == "type" || key == "text" || key == "cache_control") {
          continue;  // cache_control: an advisory retention hint (D-045), ignored
        }
        ignored.Add("messages[].content[].", key);
      }
      auto piece = part.find("text");
      if (!piece || !piece->is_string()) {
        return Bad(where + ".text must be a string", where + ".text");
      }
      text.emplace_back(chat::TextPart{std::string(piece->string())});
    } else if (ptype == "image_url") {
      if (role != Role::kUser && role != Role::kTool) {
        return Bad(where + ": image_url parts are only supported in user and tool messages",
                   where + ".type", "unsupported_content_type");
      }
      auto img = part.find("image_url");
      std::string_view url_sv;
      chat::ImageDetail detail = chat::ImageDetail::kAuto;
      if (img && img->is_object()) {
        if (auto u = img->find("url"); u && u->is_string()) {
          url_sv = u->string();
        }
        // OpenAI's detail (P3a-3c): the fit the image asks for.
        if (auto d = img->find("detail"); d && !d->is_null()) {
          const std::string_view value = d->is_string() ? d->string() : std::string_view();
          if (value == "low") {
            detail = chat::ImageDetail::kLow;
          } else if (value == "high") {
            detail = chat::ImageDetail::kHigh;
          } else if (value != "auto") {
            return Bad(std::format(R"({}.image_url.detail must be "auto", "low" or "high")", where),
                       where + ".image_url.detail");
          }
        }
      } else if (img && img->is_string()) {
        url_sv = img->string();
      }
      auto id = part.find("file_id");
      if (img) {
        if (auto nested = img->find("file_id"); nested && !nested->is_null()) id = nested;
      }
      if (id && !id->is_null()) {
        if (!url_sv.empty()) return Bad("ambiguous file_id and url", where);
        auto image = FileImage(id->string(), charge, detail);
        if (!image) return std::unexpected(image.error());
        text.emplace_back(std::move(*image));
        continue;
      }
      if (url_sv.empty()) {
        return Bad(std::format("{}.type is {}: this route takes text only", where, Quoted(ptype)),
                   where + ".type", "unsupported_content_type");
      }
      const std::uint64_t b64_bound = ((url_sv.size() * 3) / 4) + 64;
      if (memory != nullptr && !charge.Add(*memory, b64_bound)) {
        return std::unexpected(MemoryRefusal(*memory, b64_bound, "image content part"));
      }
      auto parsed = chat::ParseMediaSource(url_sv, "image/png", 64ULL * 1024 * 1024, false);
      if (!parsed) {
        return Bad(std::format("{}.image_url: {}", where, parsed.error()), where + ".image_url");
      }
      std::string media_type = std::move(parsed->media_type);
      parsed = std::expected<chat::ParsedMediaSource, std::string>();
      for (std::size_t k = 0; k < part.size(); ++k) {
        const std::string_view key = part.key(k);
        if (key != "type" && key != "image_url" && key != "cache_control") {
          ignored.Add("messages[].content[].", key);
        }
      }
      text.emplace_back(chat::ImagePart{
          .media_type = std::move(media_type), .source = std::string(url_sv), .detail = detail});
    } else if (ptype == "file") {
      // DocIn-1/2b: OpenAI's file part with inline `file_data` (a data URI or
      // base64) or a local file_id holding plain text or a PDF read by llmp-pdf.
      // Only a user's message carries documents, as on the Messages route.
      if (role != Role::kUser) {
        return Bad(where + ": file parts are only read in user messages", where + ".type",
                   "unsupported_content_type");
      }
      auto file = part.find("file");
      if (!file || !file->is_object()) {
        return Bad(where + ".file must be an object", where + ".file");
      }
      if (auto id = file->find("file_id"); id && !id->is_null()) {
        if (auto data = file->find("file_data"); data && !data->is_null())
          return Bad("ambiguous file_id and file_data", where);
        auto docs = FileDocument(id->string(), memory, charge);
        if (!docs) return std::unexpected(docs.error());
        auto added = AppendDocumentParts(std::move(*docs), text, memory, charge, "file text");
        if (!added) return std::unexpected(added.error());
        continue;
      }
      auto data = file->find("file_data");
      if (!data || !data->is_string() || data->string().empty()) {
        return Bad(where + ".file.file_data must be a nonempty data URI or base64 string",
                   where + ".file.file_data");
      }
      std::string_view filename;
      if (auto f = file->find("filename"); f && !f->is_null()) {
        if (!f->is_string()) return Bad(where + ".file.filename must be a string", where + ".file");
        filename = f->string();
      }
      {
        const std::string_view fd = data->string();
        const bool is_uri = fd.size() > 5 && (fd.starts_with("data:") || fd.starts_with("DATA:"));
        const auto comma = fd.find(',');
        if (is_uri &&
            (comma == std::string_view::npos || !fd.substr(0, comma).contains(";base64"))) {
          return Bad(where + ".file.file_data must be base64 (a data URI with ;base64)",
                     where + ".file.file_data");
        }
      }
      // The decoded bytes are charged once, the framed text as the string it
      // is (below).
      const std::uint64_t bound = ((data->string().size() * 3) / 4) + 64;
      if (memory != nullptr && !charge.Add(*memory, bound)) {
        return std::unexpected(MemoryRefusal(*memory, bound, "file content part"));
      }
      auto parsed = chat::ParseMediaSource(data->string(), "application/octet-stream",
                                           256ULL * 1024 * 1024, false);
      if (!parsed) {
        return Bad(std::format("{}.file.file_data: {}", where, parsed.error()),
                   where + ".file.file_data");
      }
      const chat::DocumentFields doc{.media_type = parsed->media_type, .filename = filename};
      std::vector<chat::DocumentPart> doc_parts;
      if (chat::IsPdfDocument(doc)) {
        auto pdf = chat::ReadPdfDocument(
            doc, parsed->bytes,
            DerivePdfLimits(memory, parsed->bytes.size(), chat::PdfPageImagesWanted()));
        if (!pdf) return PdfRefusal(pdf.error(), where + ".file", where + ".file");
        doc_parts = std::move(*pdf);
      } else {
        auto framed = chat::FrameTextDocument(
            doc, std::string_view(reinterpret_cast<const char*>(parsed->bytes.data()),
                                  parsed->bytes.size()));
        if (!framed) {
          return Bad(std::format("{}.file: {}", where, framed.error()), where + ".file",
                     "unsupported_content_type");
        }
        doc_parts.push_back({.text = std::move(*framed), .png = {}});
      }
      parsed = std::expected<chat::ParsedMediaSource, std::string>();
      for (std::size_t k = 0; k < part.size(); ++k) {
        const std::string_view key = part.key(k);
        if (key != "type" && key != "file" && key != "cache_control") {
          ignored.Add("messages[].content[].", key);
        }
      }
      if (auto added = AppendDocumentParts(std::move(doc_parts), text, memory, charge, "file text");
          !added) {
        return std::unexpected(std::move(added.error()));
      }
    } else if (ptype == "input_audio") {
      if (role != Role::kUser) {
        return Bad(where + ": input_audio parts are only supported in user messages",
                   where + ".type", "unsupported_content_type");
      }
      auto aud = part.find("input_audio");
      std::string_view data_sv;
      std::string default_mime = "audio/wav";
      if (aud && aud->is_object()) {
        if (auto d = aud->find("data"); d && d->is_string()) {
          data_sv = d->string();
        }
        if (auto f = aud->find("format"); f && f->is_string() && !f->string().empty()) {
          default_mime = std::format("audio/{}", f->string());
        }
      }
      if (data_sv.empty()) {
        return Bad(std::format("{}.type is {}: this route takes text only", where, Quoted(ptype)),
                   where + ".type", "unsupported_content_type");
      }
      const std::uint64_t b64_bound = ((data_sv.size() * 3) / 4) + 64;
      if (memory != nullptr && !charge.Add(*memory, b64_bound)) {
        return std::unexpected(MemoryRefusal(*memory, b64_bound, "audio content part"));
      }
      auto parsed = chat::ParseMediaSource(data_sv, default_mime, 64ULL * 1024 * 1024, false);
      if (!parsed) {
        return Bad(std::format("{}.input_audio: {}", where, parsed.error()),
                   where + ".input_audio");
      }
      std::string media_type = std::move(parsed->media_type);
      parsed = std::expected<chat::ParsedMediaSource, std::string>();
      for (std::size_t k = 0; k < part.size(); ++k) {
        const std::string_view key = part.key(k);
        if (key != "type" && key != "input_audio" && key != "cache_control") {
          ignored.Add("messages[].content[].", key);
        }
      }
      text.emplace_back(
          chat::AudioPart{.media_type = std::move(media_type), .source = std::string(data_sv)});
    } else if (ptype == "video_url") {
      if (role != Role::kUser) {
        return Bad(where + ": video_url parts are only supported in user messages", where + ".type",
                   "unsupported_content_type");
      }
      // vLLM's video part (slice P5): {"type": "video_url", "video_url":
      // {"url": "data:video/mp4;base64,..."}}, inline data only.
      auto vid = part.find("video_url");
      std::string_view url_sv;
      if (vid && vid->is_object()) {
        if (auto u = vid->find("url"); u && u->is_string()) url_sv = u->string();
      } else if (vid && vid->is_string()) {
        url_sv = vid->string();
      }
      if (url_sv.empty()) {
        return Bad(std::format("{}.video_url has no url", where), where + ".video_url");
      }
      const std::uint64_t b64_bound = ((url_sv.size() * 3) / 4) + 64;
      if (memory != nullptr && !charge.Add(*memory, b64_bound)) {
        return std::unexpected(MemoryRefusal(*memory, b64_bound, "video content part"));
      }
      auto parsed = chat::ParseMediaSource(url_sv, "video/mp4",
                                           chat::MediaIntakeBounds{}.max_video_bytes, false);
      if (!parsed) {
        return Bad(std::format("{}.video_url: {}", where, parsed.error()), where + ".video_url");
      }
      std::string media_type = std::move(parsed->media_type);
      parsed = std::expected<chat::ParsedMediaSource, std::string>();
      for (std::size_t k = 0; k < part.size(); ++k) {
        const std::string_view key = part.key(k);
        if (key != "type" && key != "video_url" && key != "cache_control") {
          ignored.Add("messages[].content[].", key);
        }
      }
      text.emplace_back(
          chat::VideoPart{.media_type = std::move(media_type), .source = std::string(url_sv)});
    } else {
      return Bad(std::format("{}.type is {}: this route takes text only", where, Quoted(ptype)),
                 where + ".type", "unsupported_content_type");
    }
  }
  return chat::Content(std::move(text));
}

void AppendJson(json::Value v, std::string& out) { json::AppendValue(v, out); }

bool SameJson(json::Value a, json::Value b) {
  if (a.kind() != b.kind()) return false;
  if (a.is_string()) return a.string() == b.string();
  if (a.is_number()) return a.number() == b.number();
  if (!a.is_array() && !a.is_object()) return true;
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a.is_array()) {
      if (!SameJson(a.at(i), b.at(i))) return false;
    } else {
      const auto member = b.find(a.key(i));
      if (!member || !SameJson(a.member(i), *member)) return false;
    }
  }
  return true;
}

std::expected<chat::ToolUsePart, Error> ParseCall(json::Value value, bool legacy,
                                                  const std::string& where, Ignored& ignored,
                                                  RequestMemory* memory) {
  if (!value.is_object()) return Bad(where + " must be an object", where);
  chat::ToolUsePart out;
  if (!legacy) {
    auto type = value.find("type");
    if (!type || !type->is_string() || type->string() != "function")
      return Bad(where + ".type must be function", where);
    if (auto id = value.find("id")) {
      if (!id->is_string()) return Bad(where + ".id must be a string", where + ".id");
      out.id = std::string(id->string());
    }
    for (std::size_t i = 0; i < value.size(); ++i)
      if (value.key(i) != "id" && value.key(i) != "type" && value.key(i) != "function")
        ignored.Add("messages[].tool_calls[].", value.key(i));
    const auto function = value.find("function");
    if (!function || !function->is_object())
      return Bad(where + ".function must be an object", where);
    value = *function;
  }
  auto name = value.find("name");
  auto args = value.find("arguments");
  if (!name || !name->is_string() || name->string().empty() || !args || !args->is_string())
    return Bad(where + " requires a nonempty name and JSON string arguments", where);
  MemoryCharge working;
  const auto bytes = json::ParseWorkingBytes(args->string());
  if (memory != nullptr && !working.Add(*memory, bytes))
    return std::unexpected(MemoryRefusal(*memory, bytes, "tool call arguments"));
  const auto size = args->string().size();
  auto document = json::Parse(args->string(), {.max_bytes = size,
                                               .max_depth = kMaxJsonDepth,
                                               .max_values = size + 1,
                                               .max_string_bytes = size + 1});
  if (!document || !document->root().is_object())
    return Bad(where + ".arguments must encode a JSON object", where);
  out.name = std::string(name->string());
  out.input_json = std::string(args->string());
  for (std::size_t i = 0; i < value.size(); ++i)
    if (value.key(i) != "name" && value.key(i) != "arguments")
      ignored.Add(legacy ? "messages[].function_call." : "messages[].tool_calls[].function.",
                  value.key(i));
  return out;
}

struct PendingReasoningCheck {
  std::string text;
  std::string signature;
};

std::expected<Message, Error> ParseMessage(const json::Value& m, std::size_t index,
                                           Ignored& ignored, RequestMemory* memory,
                                           MemoryCharge& charge,
                                           std::vector<chat::MessagePart>& deferred_tool_images,
                                           std::vector<PendingReasoningCheck>& reasoning_checks) {
  const std::string at = std::format("messages[{}]", index);
  if (!m.is_object()) return Bad(at + " must be an object", at);
  Message out;
  auto role = m.find("role");
  if (!role || !role->is_string()) return Bad(at + ".role must be a string", at + ".role");
  const std::string_view r = role->string();
  if (r == "system" || r == "developer")
    out.role = Role::kSystem;
  else if (r == "user")
    out.role = Role::kUser;
  else if (r == "assistant")
    out.role = Role::kAssistant;
  else if (r == "tool" || r == "function")
    out.role = Role::kTool;
  else
    return Bad(at + ".role must be system, developer, user, assistant, tool or function",
               at + ".role");
  const bool assistant = out.role == Role::kAssistant;
  bool has_content = false;
  bool null_content = false;
  std::string details_reasoning;
  chat::ToolResultPart result;
  for (std::size_t k = 0; k < m.size(); ++k) {
    const std::string_view key = m.key(k);
    const json::Value v = m.member(k);
    const std::string where = std::format("{}.{}", at, key);
    if (key == "role") continue;
    if (key == "content") {
      if (v.is_null() && assistant) {
        null_content = true;
        has_content = true;
        continue;
      }
      auto text = Content(v, at, ignored, memory, charge, out.role);
      if (!text) return std::unexpected(text.error());
      out.content = std::move(*text);
      has_content = true;
    } else if (key == "name") {
      if (!v.is_string()) return Bad(where + " must be a string", where);
      if (out.role == Role::kTool) result.name = std::string(v.string());
    } else if (out.role == Role::kTool && key == "tool_call_id") {
      if (!v.is_string()) return Bad(where + " must be a string", where);
      result.tool_use_id = std::string(v.string());
    } else if (out.role == Role::kTool && key == "is_error") {
      if (!v.is_bool()) return Bad(where + " must be a boolean", where);
      result.is_error = v.boolean();
    } else if (assistant && (key == "reasoning" || key == "reasoning_content")) {
      if (v.is_null()) continue;
      if (!v.is_string()) return Bad(where + " must be a string", where);
      if (out.reasoning) return Bad(at + " has both reasoning and reasoning_content", where);
      out.reasoning = std::string(v.string());
    } else if (assistant && key == "reasoning_details") {
      if (v.is_null()) continue;
      if (!v.is_array()) return Bad(where + " must be an array", where);
      for (std::size_t di = 0; di < v.size(); ++di) {
        const json::Value item = v.at(di);
        const std::string dat = std::format("{}[{}]", where, di);
        if (!item.is_object()) return Bad(dat + " must be an object", dat);
        auto dtype = item.find("type");
        if (!dtype || !dtype->is_string()) return Bad(dat + ".type must be a string", dat);
        const std::string_view dt = dtype->string();
        std::string item_text;
        if (dt == "reasoning.text") {
          auto tx = item.find("text");
          if (!tx || !tx->is_string()) return Bad(dat + ".text must be a string", dat);
          item_text = std::string(tx->string());
        } else if (dt == "reasoning.summary") {
          auto sm = item.find("summary");
          if (!sm || !sm->is_string()) return Bad(dat + ".summary must be a string", dat);
          item_text = std::string(sm->string());
        } else if (dt == "reasoning.encrypted") {
          // Opaque encrypted block; verified if signature/data present.
        } else {
          return Bad(std::format("{}.type '{}' is not supported", dat, dt), dat);
        }
        if (auto sig = item.find("signature"); sig && !sig->is_null()) {
          if (!sig->is_string()) return Bad(dat + ".signature must be a string", dat);
          if (!sig->string().empty()) {
            reasoning_checks.push_back(
                PendingReasoningCheck{.text = item_text, .signature = std::string(sig->string())});
          }
        }
        details_reasoning += item_text;
      }
    } else if (assistant && ((key == "tool_calls" || key == "function_call") ||
                             (key == "annotations" && v.is_array()) ||
                             ((key == "refusal" || key == "audio") && v.is_null()))) {
      // tool_calls/function_call are decoded together below, independent of object-member order.
      continue;
    } else if (assistant && key == "refusal") {
      return Bad(where + ": send a refusal as content", where);
    } else if (assistant && key == "audio") {
      return Bad(where + ": audio is not supported by this route", where);
    } else {
      ignored.Add("messages[].", key);
    }
  }
  if (assistant && !out.reasoning && !details_reasoning.empty()) {
    out.reasoning = std::move(details_reasoning);
  }
  if (!assistant && !has_content) return Bad(at + ".content is required", at + ".content");
  if (out.role == Role::kTool) {
    if (auto* parts = out.content.mutable_parts()) {
      for (auto& part : *parts) {
        if (const auto* tp = std::get_if<chat::TextPart>(&part)) {
          result.text += tp->text;
        } else if (auto* ip = std::get_if<chat::ImagePart>(&part)) {
          deferred_tool_images.emplace_back(std::move(*ip));
        } else {
          return Bad(at + ".content: unsupported non-text part in tool message", at + ".content",
                     "unsupported_content_type");
        }
      }
    } else if (out.content.text()) {
      result.text = *out.content.text();
    }
    if (memory != nullptr && !charge.Add(*memory, sizeof(chat::MessagePart)))
      return std::unexpected(MemoryRefusal(*memory, sizeof(chat::MessagePart), "tool result"));
    std::vector<chat::MessagePart> parts;
    parts.emplace_back(std::move(result));
    out.content = chat::Content(std::move(parts));
  }
  if (assistant) {
    auto modern = m.find("tool_calls");
    auto legacy = m.find("function_call");
    const bool has_modern = modern && !modern->is_null();
    const bool has_legacy = legacy && !legacy->is_null();
    if (has_modern && !modern->is_array())
      return Bad(at + ".tool_calls must be an array", at + ".tool_calls");
    const std::size_t count = [&]() -> std::size_t {
      if (has_modern) return modern->size();
      return has_legacy ? 1 : 0;
    }();
    if (has_legacy && has_modern && count != 1)
      return Bad(at + " has conflicting tool_calls and function_call", at + ".function_call");
    if (!has_content && count == 0) return Bad(at + ".content is required", at + ".content");
    // Call-only assistant history may omit content. Preserve its absence,
    // exactly as explicit null, while validating every call below.
    null_content = null_content || !has_content;
    const auto* old = out.content.parts();
    const std::size_t text_count = [&]() -> std::size_t {
      if (old != nullptr) return old->size();
      return (!null_content && out.content.text()) ? 1 : 0;
    }();
    const std::uint64_t bytes = (count + text_count) * sizeof(chat::MessagePart);
    if (count && memory != nullptr && !charge.Add(*memory, bytes))
      return std::unexpected(MemoryRefusal(*memory, bytes, "assistant tool calls"));
    std::vector<chat::MessagePart> parts;
    if (count) {
      // Moved, not copied: the text parts' bytes are charged once, with the
      // message (the charge above covers only the part slots).
      if (auto* text_parts = out.content.mutable_parts())
        parts = std::move(*text_parts);
      else if (auto* text = out.content.mutable_text(); !null_content && text && *text)
        parts.emplace_back(chat::TextPart{std::move(**text)});
      parts.reserve(count + text_count);
    }
    for (std::size_t i = 0; i < count; ++i) {
      const auto where =
          has_modern ? std::format("{}.tool_calls[{}]", at, i) : at + ".function_call";
      auto call = [&]() -> std::expected<chat::ToolUsePart, Error> {
        if (modern && !modern->is_null()) {
          return ParseCall(modern->at(i), false, where, ignored, memory);
        }
        if (legacy) {
          return ParseCall(*legacy, true, where, ignored, memory);
        }
        return Bad("missing function_call", at + ".function_call");
      }();
      if (!call) return std::unexpected(call.error());
      if (has_legacy && has_modern) {
        auto old_call = ParseCall(*legacy, true, at + ".function_call", ignored, memory);
        if (!old_call) return std::unexpected(old_call.error());
        // Parsed JSON equality below admits irrelevant whitespace/key ordering.
        MemoryCharge comparison;
        const auto compare_bytes = json::ParseWorkingBytes(call->input_json) +
                                   json::ParseWorkingBytes(old_call->input_json);
        if (memory != nullptr && !comparison.Add(*memory, compare_bytes))
          return std::unexpected(MemoryRefusal(*memory, compare_bytes, "tool call comparison"));
        auto a = json::Parse(call->input_json);
        auto b = json::Parse(old_call->input_json);
        if (call->name != old_call->name || !a || !b || !SameJson(a->root(), b->root()))
          return Bad(at + " has conflicting tool_calls and function_call", at + ".function_call");
      }
      parts.emplace_back(std::move(*call));
    }
    if (count) out.content = chat::Content(std::move(parts));
  }
  return out;
}

std::expected<chat::ToolChoice, Error> ParseToolChoice(json::Value v, bool legacy,
                                                       Ignored& ignored) {
  const std::string field = legacy ? "function_call" : "tool_choice";
  if (v.is_string()) {
    if (v.string() == "auto") return chat::ToolChoice{chat::ToolChoiceKind::kAuto, {}};
    if (v.string() == "none") return chat::ToolChoice{chat::ToolChoiceKind::kNone, {}};
    if (v.string() == "required") return chat::ToolChoice{chat::ToolChoiceKind::kRequired, {}};
  } else if (v.is_object()) {
    if (!legacy) {
      auto type = v.find("type");
      auto function = v.find("function");
      if (!type || !type->is_string() || type->string() != "function" || !function ||
          !function->is_object())
        return Bad("tool_choice must select a function", field);
      for (std::size_t i = 0; i < v.size(); ++i)
        if (v.key(i) != "type" && v.key(i) != "function") ignored.Add("tool_choice.", v.key(i));
      v = *function;
    }
    auto name = v.find("name");
    if (name && name->is_string() && !name->string().empty()) {
      for (std::size_t i = 0; i < v.size(); ++i)
        if (v.key(i) != "name")
          ignored.Add(legacy ? "function_call." : "tool_choice.function.", v.key(i));
      return chat::ToolChoice{chat::ToolChoiceKind::kNamed, std::string(name->string())};
    }
  }
  return Bad(field + " must be auto, none, required or a named function", field);
}

std::expected<std::vector<chat::ToolDefinition>, Error> ParseDefinitions(json::Value v, bool legacy,
                                                                         Ignored& ignored,
                                                                         RequestMemory* memory,
                                                                         MemoryCharge& charge) {
  const std::string field = legacy ? "functions" : "tools";
  if (!v.is_array()) return Bad(field + " must be an array", field);
  const std::uint64_t bytes = v.size() * sizeof(chat::ToolDefinition);
  if (memory != nullptr && !charge.Add(*memory, bytes))
    return std::unexpected(MemoryRefusal(*memory, bytes, "tool definitions"));
  std::vector<chat::ToolDefinition> out;
  out.reserve(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) {
    auto definition = v.at(i);
    const auto where = std::format("{}[{}]", field, i);
    if (!definition.is_object()) return Bad(where + " must be an object", field);
    if (!legacy) {
      auto type = definition.find("type");
      auto function = definition.find("function");
      if (!type || !type->is_string() || type->string() != "function" || !function ||
          !function->is_object())
        return Bad(where + " must contain a function definition", field);
      for (std::size_t k = 0; k < definition.size(); ++k)
        if (definition.key(k) != "type" && definition.key(k) != "function")
          ignored.Add("tools[].", definition.key(k));
      definition = *function;
    }
    auto name = definition.find("name");
    if (!name || !name->is_string() || name->string().empty())
      return Bad(where + ".name must be nonempty", field);
    chat::ToolDefinition parsed;
    parsed.name = std::string(name->string());
    // The template receives the function object as the client sent it.
    AppendJson(definition, parsed.function_json);
    if (memory != nullptr && !charge.Add(*memory, parsed.function_json.capacity()))
      return std::unexpected(
          MemoryRefusal(*memory, parsed.function_json.capacity(), "tool definitions"));
    for (std::size_t k = 0; k < definition.size(); ++k) {
      auto key = definition.key(k);
      auto value = definition.member(k);
      if (key == "name") continue;
      if (key == "description") {
        if (!value.is_string()) return Bad(where + ".description must be a string", field);
        parsed.description = std::string(value.string());
      } else if (key == "parameters") {
        if (!value.is_object()) return Bad(where + ".parameters must be an object", field);
        parsed.parameters_json.clear();
        AppendJson(value, parsed.parameters_json);
      } else if (key == "strict") {
        if (!value.is_bool()) return Bad(where + ".strict must be a boolean", field);
        parsed.strict = value.boolean();
      } else {
        ignored.Add(legacy ? "functions[]." : "tools[].function.", key);
      }
    }
    if (parsed.strict && !parsed.parameters_json.empty()) {
      auto validated = grammar::ValidateJsonSchema(parsed.parameters_json);
      if (!validated) {
        return Bad(std::format("{}.parameters: {}", where, validated.error().message), field,
                   "unsupported_schema");
      }
      parsed.parameters_json = std::move(validated->canonical_json);
    }
    out.push_back(std::move(parsed));
  }
  return out;
}

std::expected<std::shared_ptr<const ToolOptions>, Error> ParseTools(json::Value root,
                                                                    Ignored& ignored,
                                                                    RequestMemory* memory,
                                                                    MemoryCharge& charge) {
  auto tools = root.find("tools");
  auto functions = root.find("functions");
  auto modern_choice = root.find("tool_choice");
  auto legacy_choice = root.find("function_call");
  auto parallel = root.find("parallel_tool_calls");
  const bool has_tools = tools && !tools->is_null();
  const bool has_functions = functions && !functions->is_null();
  const bool has_modern_choice = modern_choice && !modern_choice->is_null();
  const bool has_legacy_choice = legacy_choice && !legacy_choice->is_null();
  const bool has_parallel = parallel && !parallel->is_null();
  if (!has_tools && !has_functions && !has_modern_choice && !has_legacy_choice && !has_parallel)
    return std::shared_ptr<const ToolOptions>();
  std::vector<chat::ToolDefinition> definitions;
  if (tools && !tools->is_null()) {
    auto parsed = ParseDefinitions(*tools, false, ignored, memory, charge);
    if (!parsed) return std::unexpected(parsed.error());
    definitions = std::move(*parsed);
  } else if (functions && !functions->is_null()) {
    auto parsed = ParseDefinitions(*functions, true, ignored, memory, charge);
    if (!parsed) return std::unexpected(parsed.error());
    definitions = std::move(*parsed);
  }
  if (tools && !tools->is_null() && functions && !functions->is_null()) {
    auto legacy = ParseDefinitions(*functions, true, ignored, memory, charge);
    if (!legacy) return std::unexpected(legacy.error());
    if (definitions.size() != legacy->size())
      return Bad("tools and functions conflict", "functions");
    // Each definition's legacy twin, by name (the first of a repeated name).
    MemoryCharge index_charge;
    const std::uint64_t index_bytes = legacy->size() * kNameIndexEntryBytes;
    if (memory != nullptr && !index_charge.Add(*memory, index_bytes))
      return std::unexpected(MemoryRefusal(*memory, index_bytes, "tool definition comparison"));
    std::unordered_map<std::string_view, std::size_t> by_name;
    by_name.reserve(legacy->size());
    for (std::size_t i = 0; i < legacy->size(); ++i) by_name.try_emplace((*legacy)[i].name, i);
    for (const auto& definition : definitions) {
      const auto found = by_name.find(definition.name);
      if (found == by_name.end()) return Bad("tools and functions conflict", "functions");
      const auto other = legacy->begin() + static_cast<std::ptrdiff_t>(found->second);
      if (definition.description != other->description || definition.strict != other->strict)
        return Bad("tools and functions conflict", "functions");
      MemoryCharge comparison;
      const auto bytes = json::ParseWorkingBytes(definition.parameters_json) +
                         json::ParseWorkingBytes(other->parameters_json);
      if (memory != nullptr && !comparison.Add(*memory, bytes))
        return std::unexpected(MemoryRefusal(*memory, bytes, "tool definition comparison"));
      auto a = json::Parse(definition.parameters_json);
      auto b = json::Parse(other->parameters_json);
      if (!a || !b || !SameJson(a->root(), b->root()))
        return Bad("tools and functions conflict", "functions");
    }
  }
  chat::ToolChoice choice{
      definitions.empty() ? chat::ToolChoiceKind::kNone : chat::ToolChoiceKind::kAuto, {}};
  if (modern_choice && !modern_choice->is_null()) {
    auto parsed = ParseToolChoice(*modern_choice, false, ignored);
    if (!parsed) return std::unexpected(parsed.error());
    choice = std::move(*parsed);
  } else if (legacy_choice && !legacy_choice->is_null()) {
    auto parsed = ParseToolChoice(*legacy_choice, true, ignored);
    if (!parsed) return std::unexpected(parsed.error());
    choice = std::move(*parsed);
  }
  if (modern_choice && !modern_choice->is_null() && legacy_choice && !legacy_choice->is_null()) {
    auto parsed = ParseToolChoice(*legacy_choice, true, ignored);
    if (!parsed) return std::unexpected(parsed.error());
    if (choice.kind != parsed->kind || choice.name != parsed->name)
      return Bad("tool_choice and function_call conflict", "function_call");
  }
  // `auto` with nothing declared is no tools, as when nothing is sent (a
  // required or named choice still needs its definitions).
  if (definitions.empty() && choice.kind == chat::ToolChoiceKind::kAuto)
    choice.kind = chat::ToolChoiceKind::kNone;
  if (parallel && !parallel->is_null() && !parallel->is_bool())
    return Bad("parallel_tool_calls must be a boolean", "parallel_tool_calls");
  const auto bound = chat::ToolRequestBytes(definitions);
  if (!bound || *bound > std::numeric_limits<std::uint64_t>::max() - sizeof(ToolOptions) -
                             choice.name.capacity())
    return Bad("tool definitions exceed addressable memory", "tools");
  const std::uint64_t bytes = *bound + sizeof(ToolOptions) + choice.name.capacity();
  MemoryCharge owned;
  if (memory != nullptr && !owned.Add(*memory, bytes))
    return std::unexpected(MemoryRefusal(*memory, bytes, "normalized tool definitions"));
  // The paid bound covers canonical envelope expansion as well as the source fields.
  const json::Limits limits{.max_bytes = *bound,
                            .max_depth = kMaxJsonDepth,
                            .max_values = *bound,
                            .max_string_bytes = *bound};
  auto request =
      chat::ToolRequest::Create(definitions, std::move(choice),
                                !parallel || parallel->is_null() || parallel->boolean(), limits);
  if (!request) {
    const char* const param = [&]() -> const char* {
      if (has_tools) return "tools";
      return has_functions ? "functions" : "tool_choice";
    }();
    return Bad(request.error(), param);
  }
  return std::make_shared<const ToolOptions>(ToolOptions{std::move(*request), std::move(owned)});
}

// The fields this route knows, whose null means their default.
constexpr std::array<std::string_view, 37> kKnown = {"prediction",
                                                     "max_tokens",
                                                     "max_completion_tokens",
                                                     "temperature",
                                                     "top_p",
                                                     "top_k",
                                                     "min_p",
                                                     "seed",
                                                     "stop",
                                                     "stream",
                                                     "stream_options",
                                                     "n",
                                                     "presence_penalty",
                                                     "frequency_penalty",
                                                     "repetition_penalty",
                                                     "logprobs",
                                                     "top_logprobs",
                                                     "tools",
                                                     "tool_choice",
                                                     "functions",
                                                     "function_call",
                                                     "response_format",
                                                     "structured_outputs",
                                                     "reasoning",
                                                     "reasoning_effort",
                                                     "enable_thinking",
                                                     "logit_bias",
                                                     "modalities",
                                                     "audio",
                                                     "user",
                                                     "safety_identifier",
                                                     "prompt_cache_key",
                                                     "metadata",
                                                     "service_tier",
                                                     "parallel_tool_calls",
                                                     "chat_template_kwargs",
                                                     "store"};

std::expected<ChatRequest, Error> ParseRequest(
    std::string_view body, CompletionRequest* literal, RequestMemory* memory,
    std::string_view principal_scope = {}, std::optional<CompletionRequest>* inspection = nullptr,
    bool decode = false, const SignatureModelResolver& resolve = {}) {
  MemoryCharge charge;
  if (memory != nullptr) {
    const std::uint64_t working =
        std::uint64_t{json::ParseWorkingBytes(body)} + (std::uint64_t{2} * body.size());
    if (!charge.Add(*memory, working)) {
      return std::unexpected(MemoryRefusal(*memory, working, "the request body"));
    }
  }
  const std::size_t bytes = std::min<std::size_t>(body.size(), config::kMaxBodyCeiling);
  const json::Limits limits{.max_bytes = static_cast<std::size_t>(config::kMaxBodyCeiling),
                            .max_depth = kMaxJsonDepth,
                            .max_values = bytes + 1,
                            .max_string_bytes = bytes + 1};
  auto document = json::Parse(body, limits);
  if (!document) {
    return Bad(std::format("the body is not valid JSON: {}", document.error().ToString()));
  }
  const json::Value root = document->root();
  if (!root.is_object()) {
    return Bad("the body must be a JSON object");
  }
  // Whether this request's model takes images decides if a PDF's pages are
  // drawn (DocIn-2c); the model may come after the messages in the body.
  std::optional<chat::PdfModelScope> pdf_model_scope;
  if (const auto model_field = root.find("model"); model_field && model_field->is_string()) {
    pdf_model_scope.emplace(model_field->string());
  }
  if (inspection) {
    inspection->reset();
    if (decode || root.find("prompt")) {
      literal = &inspection->emplace();
      for (std::size_t i = 0; i < root.size(); ++i) {
        auto key = root.key(i);
        if (key != "model" &&
            (decode ? key != "tokens" : key != "prompt" && key != "add_special_tokens"))
          return Bad("unexpected inspection field", std::string(key));
      }
    } else if (root.find("tokens"))
      return Bad("expected prompt or messages", "tokens");
  }
  ChatRequest request;
  Ignored ignored(request.ignored);
  bool has_model = false;
  bool has_messages = false;
  bool has_prompt = false;
  std::optional<bool> generation_prompt;
  std::optional<bool> continue_final;
  std::optional<std::uint32_t> max_tokens;
  std::optional<std::uint32_t> max_completion_tokens;
  bool want_logprobs = false;
  std::optional<std::uint32_t> top_logprobs;
  std::vector<PendingReasoningCheck> reasoning_checks;
  bool has_response_format_constraint = false;
  bool has_structured_outputs_constraint = false;
  for (std::size_t k = 0; k < root.size(); ++k) {
    const std::string_view key = root.key(k);
    const json::Value v = root.member(k);
    const std::string name(key);
    if (key == "transforms" || key == "plugins") {
      // OpenRouter's, refused at the wire whatever their value (D-046).
      return Bad(std::format("{} is not supported: this is not a routing service", key), name);
    }
    if (key == "model") {
      if (!v.is_string() || v.string().empty() || !ModelNameFits(v.string())) {
        return Bad(std::format("model must be a string of 1 to {} bytes", kMaxModelBytes), "model");
      }
      request.model = std::string(v.string());
      has_model = true;
    } else if (inspection && key == "add_special_tokens") {
      if (!v.is_bool()) return Bad("add_special_tokens must be boolean", name);
      if (literal)
        literal->add_special_tokens = v.boolean();
      else
        request.add_special_tokens = v.boolean();
    } else if (literal != nullptr && key == (decode ? "tokens" : "prompt")) {
      if (inspection && !(decode ? v.is_array() : v.is_string()))
        return Bad("expected a token array or a text prompt", name);
      has_prompt = true;
      if (v.is_string()) {
        literal->prompt = std::string(v.string());  // its bytes are the body's
      } else if (v.is_array() && (decode || v.size() > 0)) {
        // One value a token, bounded by the body; the model's context decides.
        literal->token_ids.reserve(v.size());
        for (std::size_t i = 0; i < v.size(); ++i) {
          const auto token = v.at(i).int64();
          if (!v.at(i).is_integer() || !token || *token < 0 ||
              *token > std::numeric_limits<std::int32_t>::max()) {
            return Bad(
                "prompt must be one string or one nonempty array of nonnegative int32 token IDs",
                name);
          }
          literal->token_ids.push_back(static_cast<std::int32_t>(*token));
        }
      } else {
        return Bad(
            "prompt must be one string or one nonempty token-ID array; batches are not supported",
            name);
      }
    } else if (literal != nullptr && (key == "echo" || key == "add_special_tokens" ||
                                      key == "return_tokens_as_token_ids")) {
      if (!v.is_null()) {
        if (!v.is_bool()) {
          return Bad(name + " must be a boolean", name);
        }
        if (key == "echo") {
          literal->echo = v.boolean();
        } else if (key == "add_special_tokens") {
          literal->add_special_tokens = v.boolean();
        } else {
          literal->return_tokens_as_token_ids = v.boolean();
        }
      }
    } else if (literal != nullptr && (key == "logprobs" || key == "prompt_logprobs")) {
      if (!v.is_null()) {
        // Up to the vocabulary: the largest a tokenizer accepts here, the
        // model's own and the response's bytes at admission (D-102).
        const auto count = v.int64();
        if (!v.is_integer() || !count || *count < 0 ||
            std::cmp_greater(*count, kMaxTopLogprobsAtParse)) {
          return Bad(
              std::format("{} must be an integer from 0 to the model's vocabulary size", name),
              name);
        }
        (key == "logprobs" ? literal->logprobs : literal->prompt_logprobs) =
            static_cast<std::uint32_t>(*count);
      }
    } else if (literal != nullptr && key == "best_of") {
      if (!v.is_null() && !NumberIs(v, 1)) {
        return Bad("best_of must be 1", name);
      }
    } else if (literal != nullptr && key == "suffix") {
      if (!v.is_null()) {
        if (!v.is_string()) {
          return Bad("suffix must be a string", name);
        }
        literal->suffix = std::string(v.string());
        literal->fim_required = true;
      }
    } else if (literal != nullptr && (key == "truncate_prompt_tokens" || key == "prompt_embeds" ||
                                      key == "allowed_token_ids" || key == "logprob_token_ids")) {
      if (!v.is_null()) {
        return Bad(
            name + " is not supported; no prompt truncation or distribution restriction is applied",
            name);
      }
    } else if (literal != nullptr && key == "ignore_eos") {
      if (!v.is_null()) {
        if (!v.is_bool()) {
          return Bad(name + " must be a boolean", name);
        }
        request.ignore_eos = v.boolean();
      }
    } else if (literal != nullptr && key == "use_beam_search") {
      if (!v.is_null() && (!v.is_bool() || v.boolean())) {
        return Bad(name + " must be false", name);
      }
    } else if (literal != nullptr && key == "min_tokens") {
      if (!v.is_null() && !NumberIs(v, 0)) {
        return Bad("min_tokens must be 0", name);
      }
    } else if (literal != nullptr && key == "skip_special_tokens") {
      if (!v.is_null() && (!v.is_bool() || !v.boolean())) {
        return Bad("skip_special_tokens must be true", name);
      }
    } else if (key == "messages") {
      if (literal != nullptr) {
        return Bad("messages is not accepted by the literal completions route", name);
      }
      if (!v.is_array() || v.size() == 0) {
        return Bad("messages must be a non-empty array", "messages");
      }
      // Any number: their bytes are the body's, their tokens the context's.
      const std::uint64_t message_bytes = v.size() * sizeof(Message);
      if (memory != nullptr && !charge.Add(*memory, message_bytes)) {
        return std::unexpected(MemoryRefusal(*memory, message_bytes, "messages"));
      }
      request.messages.reserve(v.size());
      std::vector<chat::MessagePart> deferred_tool_images;
      const auto flush_deferred_tool_images = [&]() -> std::expected<void, Error> {
        if (deferred_tool_images.empty()) return {};
        if (memory != nullptr && !charge.Add(*memory, sizeof(Message))) {
          return std::unexpected(MemoryRefusal(*memory, sizeof(Message), "tool result images"));
        }
        request.messages.push_back(
            Message{.role = Role::kUser,
                    .content = chat::Content(std::move(deferred_tool_images)),
                    .reasoning = std::nullopt});
        deferred_tool_images.clear();
        return {};
      };
      for (std::size_t i = 0; i < v.size(); ++i) {
        std::vector<chat::MessagePart> msg_tool_images;
        auto m =
            ParseMessage(v.at(i), i, ignored, memory, charge, msg_tool_images, reasoning_checks);
        if (!m) {
          return std::unexpected(m.error());
        }
        if (m->role != Role::kTool) {
          if (auto flushed = flush_deferred_tool_images(); !flushed) {
            return std::unexpected(std::move(flushed.error()));
          }
        }
        request.messages.push_back(std::move(*m));
        for (auto& img : msg_tool_images) {
          deferred_tool_images.push_back(std::move(img));
        }
      }
      if (auto flushed = flush_deferred_tool_images(); !flushed) {
        return std::unexpected(std::move(flushed.error()));
      }
      has_messages = true;
    } else if (key == "add_generation_prompt" || key == "continue_final_message") {
      if (literal || !v.is_bool()) return Bad(name + " requires a boolean on a chat request", name);
      (key == "add_generation_prompt" ? generation_prompt : continue_final) = v.boolean();
    } else if (detail::ModifierField(key)) {
      auto result = detail::ParseModifier(request, key, v);
      if (!result) return std::unexpected(result.error());
      if (literal && request.modifiers.active()) return Bad("unsupported literal sampler", name);
    } else if (std::ranges::find(kKnown, key) == kKnown.end()) {
      ignored.Add({}, key);  // unknown: ignored, its name counted
    } else if (v.is_null()) {
      continue;  // a known field's default
    } else if (key == "max_tokens") {
      auto n = ParseMaxTokens(v, key, literal != nullptr ? 0 : 1);
      if (!n) {
        return std::unexpected(n.error());
      }
      max_tokens = *n;
    } else if (key == "max_completion_tokens") {
      auto n = ParseMaxTokens(v, key, literal != nullptr ? 0 : 1);
      if (!n) {
        return std::unexpected(n.error());
      }
      max_completion_tokens = *n;
    } else if (key == "temperature") {
      const std::optional<double> t = v.is_number() ? v.float64() : std::nullopt;
      if (!t || !std::isfinite(*t) || *t < 0 || *t > kMaxTemperature) {
        return Bad(std::format("temperature must be a number from 0 to {}", kMaxTemperature), name);
      }
      request.temperature = *t;
      request.sent |= ChatRequest::kSentTemperature;
    } else if (key == "top_p") {
      const std::optional<double> p = v.is_number() ? v.float64() : std::nullopt;
      if (!p || !std::isfinite(*p) || *p <= 0 || *p > 1 || static_cast<float>(*p) <= 0.0F) {
        return Bad("top_p must be a number greater than 0 and at most 1", name);
      }
      request.top_p = *p;
      request.sent |= ChatRequest::kSentTopP;
    } else if (key == "top_k") {
      const std::optional<std::int64_t> n = v.int64();
      if (!v.is_integer() || !n || *n < -1 || *n >= kMaxTopK) {
        return Bad(std::format("top_k must be an integer from -1 (or 0: off) to {}", kMaxTopK - 1),
                   name);
      }
      request.top_k = *n < 0 ? 0U : static_cast<std::uint32_t>(*n);
      request.sent |= ChatRequest::kSentTopK;
    } else if (key == "min_p") {
      const std::optional<double> p = v.is_number() ? v.float64() : std::nullopt;
      if (!p || !std::isfinite(*p) || *p < 0 || *p > 1) {
        return Bad("min_p must be a number from 0 to 1", name);
      }
      request.min_p = *p;
      request.sent |= ChatRequest::kSentMinP;
    } else if (key == "seed") {
      const std::optional<std::int64_t> s = v.int64();
      if (!v.is_integer() || !s) {
        return Bad("seed must be an integer that fits in 64 signed bits", name);
      }
      request.seed = static_cast<std::uint64_t>(*s);
    } else if (key == "stop") {
      auto stops = ParseStop(v, memory, charge);
      if (!stops) {
        return std::unexpected(stops.error());
      }
      request.stop = std::move(*stops);
    } else if (key == "stream") {
      if (!v.is_bool()) {
        return Bad("stream must be a boolean", name);
      }
      request.stream = v.boolean();
    } else if (key == "stream_options") {
      if (!v.is_object()) {
        return Bad("stream_options must be an object", name);
      }
      for (std::size_t j = 0; j < v.size(); ++j) {
        const std::string where = std::format("stream_options.{}", v.key(j));
        const bool usage = v.key(j) == "include_usage";
        if (!usage && v.key(j) != "include_obfuscation") {
          ignored.Add("stream_options.", v.key(j));
          continue;
        }
        if (!v.member(j).is_bool()) {
          return Bad(where + " must be a boolean", where);
        }
        if (usage) {
          request.include_usage = v.member(j).boolean();
        }  // include_obfuscation: none is sent on this route
      }
    } else if (key == "n") {
      const auto count = v.int64();
      if (!v.is_integer() || !count || *count < 1 || *count > (literal ? 1 : kMaxCandidates))
        return Bad("n is outside the supported candidate range", name);
      request.candidates = static_cast<std::uint32_t>(*count);
    } else if (key == "prediction") {
      if (literal || !v.is_object()) return Bad("expected a content prediction", name);
      auto type = v.find("type");
      auto content = v.find("content");
      if (!type || !type->is_string() || type->string() != "content" || !content)
        return Bad("prediction requires type content and text", name);
      constexpr std::size_t limit = 1U << 20;
      std::string text;
      if (content->is_string() && content->string().size() <= limit)
        text = content->string();
      else if (content->is_array() && content->size()) {
        for (std::size_t i = 0; i < content->size(); ++i) {
          const auto part = content->at(i);
          if (!part.is_object()) return Bad("expected prediction text part", name);
          auto kind = part.find("type");
          auto value = part.find("text");
          if (!kind || !kind->is_string() || kind->string() != "text" || !value ||
              !value->is_string() || value->string().size() > limit - text.size())
            return Bad("prediction requires text parts totaling at most 1 MiB", name);
          text += value->string();
        }
      } else
        return Bad("prediction requires text of at most 1 MiB", name);
      request.prediction = std::make_shared<const std::string>(std::move(text));
    } else if (key == "logprobs") {
      if (!v.is_bool()) return Bad("logprobs must be a boolean", name);
      want_logprobs = v.boolean();
    } else if (key == "top_logprobs") {
      const auto count = v.int64();
      if (!v.is_integer() || !count || *count < 0 || *count > kMaxChatTopLogprobs) {
        return Bad(std::format("top_logprobs must be an integer from 0 to {}", kMaxChatTopLogprobs),
                   name);
      }
      if (literal != nullptr && *count != 0) {
        return Bad("top_logprobs is a chat field; the literal route's is logprobs", name);
      }
      top_logprobs = static_cast<std::uint32_t>(*count);
    } else if (key == "tools" || key == "functions" || key == "tool_choice" ||
               key == "function_call") {
      // Normalize the related modern and legacy fields together after parsing.
    } else if (key == "response_format") {
      if (!v.is_object()) {
        return Bad("response_format must be an object", name);
      }
      auto type = v.find("type");
      if (!type || !type->is_string()) {
        return Bad("response_format.type must be a string", name);
      }
      const std::string_view rtype = type->string();
      if (rtype == "text") {
        // Unconstrained text output.
      } else if (literal != nullptr) {
        return Bad("structured response_format is not supported by the literal completions route",
                   name);
      } else if (rtype == "json_object") {
        if (has_structured_outputs_constraint) {
          return Bad("response_format and structured_outputs cannot both be set", name);
        }
        request.structured_output = StructuredOutputSpec{.kind = ResponseFormatKind::kJsonObject};
        has_response_format_constraint = true;
      } else if (rtype == "json_schema") {
        if (has_structured_outputs_constraint) {
          return Bad("response_format and structured_outputs cannot both be set", name);
        }
        auto js = v.find("json_schema");
        if (!js || !js->is_object()) {
          return Bad("response_format.json_schema must be an object", name);
        }
        auto schema = js->find("schema");
        if (!schema || !schema->is_object()) {
          return Bad("response_format.json_schema.schema must be a JSON Schema object", name);
        }
        std::string schema_name;
        if (auto n = js->find("name"); n && !n->is_null()) {
          if (!n->is_string() || n->string().empty()) {
            return Bad("response_format.json_schema.name must be a nonempty string", name);
          }
          schema_name = std::string(n->string());
        }
        bool strict = true;
        if (auto s = js->find("strict"); s && !s->is_null()) {
          if (!s->is_bool()) {
            return Bad("response_format.json_schema.strict must be a boolean", name);
          }
          strict = s->boolean();
        }
        std::string raw_schema;
        json::AppendValue(*schema, raw_schema);
        auto validated = grammar::ValidateJsonSchema(raw_schema);
        if (!validated) {
          return Bad(
              std::format("response_format.json_schema.schema: {}", validated.error().message),
              name, "unsupported_schema");
        }
        request.structured_output =
            StructuredOutputSpec{.kind = ResponseFormatKind::kJsonSchema,
                                 .schema_name = std::move(schema_name),
                                 .canonical_schema_json = std::move(validated->canonical_json),
                                 .strict = strict};
        has_response_format_constraint = true;
      } else {
        return Bad(std::format("response_format.type '{}' is not supported", rtype), name);
      }
    } else if (key == "structured_outputs") {
      if (literal != nullptr) {
        return Bad("structured_outputs is not supported by the literal completions route", name);
      }
      if (!v.is_object()) {
        return Bad("structured_outputs must be an object", name);
      }
      for (std::size_t j = 0; j < v.size(); ++j) {
        const std::string_view skey = v.key(j);
        const json::Value sval = v.member(j);
        if (sval.is_null()) continue;
        if (skey == "regex" || skey == "choice" || skey == "grammar") {
          if (has_response_format_constraint || has_structured_outputs_constraint)
            return Bad("conflicting structured outputs", name);
          auto parsed = detail::ParseConstraint(skey, sval);
          if (!parsed) return std::unexpected(parsed.error());
          request.structured_output = std::move(*parsed);
          has_structured_outputs_constraint = true;
        } else if (skey == "json") {
          if (has_response_format_constraint || has_structured_outputs_constraint) {
            return Bad("structured_outputs conflicts with another structured output setting",
                       "structured_outputs.json");
          }
          std::string raw_schema;
          if (sval.is_object()) {
            json::AppendValue(sval, raw_schema);
          } else if (sval.is_string()) {
            raw_schema = std::string(sval.string());
          } else {
            return Bad("structured_outputs.json must be a JSON Schema object or string",
                       "structured_outputs.json");
          }
          auto validated = grammar::ValidateJsonSchema(raw_schema);
          if (!validated) {
            return Bad(std::format("structured_outputs.json: {}", validated.error().message),
                       "structured_outputs.json", "unsupported_schema");
          }
          request.structured_output =
              StructuredOutputSpec{.kind = ResponseFormatKind::kJsonSchema,
                                   .canonical_schema_json = std::move(validated->canonical_json),
                                   .strict = true};
          has_structured_outputs_constraint = true;
        } else if (skey == "json_object") {
          if (!sval.is_bool()) {
            return Bad("structured_outputs.json_object must be a boolean",
                       "structured_outputs.json_object");
          }
          if (sval.boolean()) {
            if (has_response_format_constraint || has_structured_outputs_constraint) {
              return Bad("structured_outputs conflicts with another structured output setting",
                         "structured_outputs.json_object");
            }
            request.structured_output =
                StructuredOutputSpec{.kind = ResponseFormatKind::kJsonObject};
            has_structured_outputs_constraint = true;
          }
        } else {
          return Bad(std::format("structured_outputs.{} is not supported", skey),
                     std::format("structured_outputs.{}", skey));
        }
      }
    } else if (key == "reasoning") {
      if (literal != nullptr) {
        return Bad("reasoning is not supported by the literal completions route", name);
      }
      if (!v.is_object()) {
        return Bad("reasoning must be an object", name);
      }
      for (std::size_t j = 0; j < v.size(); ++j) {
        const std::string_view rkey = v.key(j);
        const json::Value rval = v.member(j);
        if (rval.is_null()) continue;
        if (rkey == "effort") {
          if (!rval.is_string() || !chat::IsValidReasoningEffort(rval.string())) {
            return Bad(
                "reasoning.effort must be one of none, minimal, low, medium, high, "
                "xhigh, max",
                "reasoning.effort");
          }
          request.reasoning_effort = std::string(rval.string());
        } else if (rkey == "max_tokens") {
          const auto bval = rval.int64();
          if (!rval.is_integer() || !bval || *bval < 1 ||
              std::cmp_greater(*bval, kMaxTokensCeiling)) {
            return Bad("reasoning.max_tokens must be a positive integer", "reasoning.max_tokens");
          }
          request.thinking_budget_tokens = static_cast<std::uint32_t>(*bval);
        } else if (rkey == "exclude") {
          if (!rval.is_bool()) {
            return Bad("reasoning.exclude must be a boolean", "reasoning.exclude");
          }
          request.exclude_reasoning = rval.boolean();
        } else if (rkey == "enabled") {
          if (!rval.is_bool()) {
            return Bad("reasoning.enabled must be a boolean", "reasoning.enabled");
          }
          request.enable_thinking = rval.boolean();
        } else if (rkey == "summary") {
          if (!rval.is_string() || (rval.string() != "auto" && rval.string() != "concise" &&
                                    rval.string() != "detailed")) {
            return Bad("reasoning.summary must be auto, concise, or detailed", "reasoning.summary");
          }
          request.reasoning_summary = std::string(rval.string());
        } else {
          ignored.Add("reasoning.", rkey);
        }
      }
    } else if (key == "reasoning_effort") {
      if (literal != nullptr) {
        return Bad("reasoning_effort is not supported by the literal completions route", name);
      }
      if (!v.is_string() || !chat::IsValidReasoningEffort(v.string())) {
        return Bad("reasoning_effort must be one of none, minimal, low, medium, high, xhigh, max",
                   name);
      }
      request.reasoning_effort = std::string(v.string());
    } else if (key == "enable_thinking") {
      if (literal != nullptr) {
        return Bad("enable_thinking is not supported by the literal completions route", name);
      }
      if (!v.is_bool()) {
        return Bad("enable_thinking must be a boolean", name);
      }
      request.enable_thinking = v.boolean();
    } else if (key == "modalities") {
      if (!v.is_array() || v.size() != 1 || !v.at(0).is_string() || v.at(0).string() != "text") {
        return Bad("modalities must be [\"text\"]", name);
      }
    } else if (key == "audio") {
      return Bad("audio output is not supported by this route", name);
    } else if (key == "service_tier") {
      if (!v.is_null()) {
        const auto tier = v.is_string() ? ParseServiceTier(v.string()) : std::nullopt;
        if (!tier)
          return Bad("service_tier must be auto, default, flex, scale, fast or priority", name);
        request.tier_requested = true;
        request.tier = *tier;
      }
    } else if (key == "user" || key == "safety_identifier" || key == "prompt_cache_key") {
      if (!v.is_string()) {
        return Bad(std::format("{} must be a string", key), name);
      }
    } else if (key == "metadata") {
      if (!v.is_object()) {
        return Bad("metadata must be an object", name);
      }
    } else if (key == "parallel_tool_calls") {
      if (!v.is_bool()) {
        return Bad("parallel_tool_calls must be a boolean", name);
      }
    } else if (key == "store") {
      if (!v.is_bool() || v.boolean()) {
        return Bad("store must be false: nothing is stored", name);
      }
    } else if (key == "chat_template_kwargs") {
      if (literal != nullptr) {
        return Bad(
            "chat_template_kwargs belong to the chat route: literal completions render no "
            "template",
            name);
      }
      if (!v.is_object()) {
        return Bad("chat_template_kwargs must be an object", name);
      }
      std::string text;
      json::AppendValue(v, text);
      // The copy's parse tables and text, charged like the body's own parse.
      const std::uint64_t held = std::uint64_t{json::ParseWorkingBytes(text)} + text.size();
      if (memory != nullptr && !charge.Add(*memory, held)) {
        return std::unexpected(MemoryRefusal(*memory, held, "chat_template_kwargs"));
      }
      auto kwargs = chat::ParseTemplateKwargs(text, kMaxJsonDepth);
      if (!kwargs) {
        return Bad(kwargs.error(), name);
      }
      request.template_kwargs = std::move(*kwargs);
    }
  }
  if (!has_model) {
    const std::string_view fallback = DefaultModelScope::Current();
    if (!fallback.empty()) {
      request.model = std::string(fallback);
      has_model = true;
    } else {
      return Bad("model is required", "model");
    }
  }
  if (!reasoning_checks.empty()) {
    const std::string conv_scope =
        MakeConversationScope(resolve ? resolve(request.model) : request.model);
    const ReasoningSigContext sig_ctx{.principal_scope = principal_scope,
                                      .conversation_scope = conv_scope};
    for (const auto& check : reasoning_checks) {
      if (!VerifyReasoningBlock(sig_ctx, check.text, check.signature)) {
        return Bad("reasoning_details signature is invalid or bound to a different conversation",
                   "messages", "invalid_reasoning_signature");
      }
    }
  }
  if (literal != nullptr && !has_prompt) {
    if (decode) return Bad("tokens are required", "tokens");
    return Bad("prompt is required", "prompt");
  }
  if (literal == nullptr && !has_messages) {
    return Bad("messages is required", "messages");
  }
  if (max_tokens && max_completion_tokens && *max_tokens != *max_completion_tokens) {
    return Bad("max_tokens and max_completion_tokens differ; give one", "max_completion_tokens");
  }
  request.max_tokens = max_completion_tokens ? max_completion_tokens : max_tokens;
  if (literal == nullptr && top_logprobs && !want_logprobs) {
    // OpenAI's own rule: the count asks for nothing without logprobs.
    return Bad("top_logprobs requires logprobs to be true", "top_logprobs");
  }
  if (want_logprobs) request.chat_logprobs = top_logprobs.value_or(0);
  request.continue_assistant =
      literal == nullptr && request.messages.back().role == Role::kAssistant;
  if (continue_final && *continue_final != request.continue_assistant)
    return Bad("continue_final_message must match the final assistant role",
               "continue_final_message");
  if (generation_prompt && *generation_prompt == request.continue_assistant)
    return Bad("add_generation_prompt conflicts with the final role", "add_generation_prompt");
  if (!request.continue_assistant && literal == nullptr &&
      request.messages.back().role != Role::kUser && request.messages.back().role != Role::kTool) {
    return Bad("expected a user, tool result or assistant prefix", "messages");
  }
  if (request.continue_assistant && request.structured_output)
    return Bad("assistant continuation cannot use structured output", "messages",
               "incompatible_assistant_continuation");
  if (request.structured_output.has_value() && request.stop != nullptr) {
    return Bad("stop cannot be combined with structured output constraints", "stop",
               "incompatible_stop_with_structured_output");
  }
  auto tools = ParseTools(root, ignored, memory, charge);
  if (!tools) return std::unexpected(tools.error());
  request.tools = std::move(*tools);
  if (literal != nullptr && request.tools &&
      request.tools->request.choice().kind != chat::ToolChoiceKind::kNone)
    return Bad("tools are not supported by the literal completions route", "tools");
  return request;
}

}  // namespace

namespace {
thread_local std::string_view g_default_model;
}  // namespace

DefaultModelScope::DefaultModelScope(std::string_view model) : prev_(g_default_model) {
  g_default_model = model;
}

DefaultModelScope::~DefaultModelScope() { g_default_model = prev_; }

std::string_view DefaultModelScope::Current() { return g_default_model; }

std::expected<ChatRequest, Error> ParseInspectionRequest(std::string_view body, bool decode,
                                                         std::optional<CompletionRequest>& raw,
                                                         RequestMemory* memory,
                                                         std::string_view principal_scope,
                                                         const SignatureModelResolver& resolve) {
  auto parsed = ParseRequest(body, nullptr, memory, principal_scope, &raw, decode, resolve);
  if (parsed && parsed->stream) return Bad("inspection cannot stream", "stream");
  if (parsed && raw) {
    raw->options.model = parsed->model;
    raw->options.max_tokens = 0;
  }
  return parsed;
}

std::expected<ChatRequest, Error> ParseChatRequest(std::string_view body, RequestMemory* memory,
                                                   std::string_view principal_scope,
                                                   const SignatureModelResolver& resolve) {
  return ParseRequest(body, nullptr, memory, principal_scope, nullptr, false, resolve);
}

std::expected<CompletionRequest, Error> ParseCompletionRequest(std::string_view body,
                                                               RequestMemory* memory,
                                                               bool legacy_default) {
  CompletionRequest literal;
  auto options = ParseRequest(body, &literal, memory);
  if (!options) {
    return std::unexpected(options.error());
  }
  if (literal.suffix && !literal.prompt) {
    return Bad("suffix requires a string prompt", "suffix");
  }
  if (options->stream) {
    if (literal.prompt_logprobs) {
      return Bad("prompt_logprobs is supported with stream=false only", "prompt_logprobs");
    }
    if (literal.logprobs) {
      return Bad("logprobs is supported with stream=false only", "logprobs");
    }
    if (literal.echo) {
      return Bad("echo is supported with stream=false only", "echo");
    }
    if (literal.return_tokens_as_token_ids) {
      return Bad("return_tokens_as_token_ids is supported with stream=false only",
                 "return_tokens_as_token_ids");
    }
  }
  if (legacy_default && !options->max_tokens) {
    options->max_tokens = 16;  // legacy OpenAI completion default
  }
  literal.options = std::move(*options);
  return literal;
}

}  // namespace llmp::runtime::api
