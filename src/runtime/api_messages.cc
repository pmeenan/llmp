// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/media.h"
#include "chat/document_intake.h"
#include "chat/media_intake.h"
#include "grammar/schema_validator.h"
#include "runtime/api.h"
#include "runtime/api_files.h"
#include "runtime/pdf_extract.h"
#include "runtime/reasoning_sig.h"

namespace llmp::runtime::api {
namespace {

namespace json = base::json;
using detail::Bad;
using detail::Ignored;
using detail::ParseMaxTokens;
using detail::ParseStop;

void AppendJson(json::Value v, std::string& out) { json::AppendValue(v, out); }

bool IsStandaloneAttributionHeader(std::string_view text) {
  std::string_view s = text;
  while (!s.empty() &&
         (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '\t')) {
    s.remove_suffix(1);
  }
  if (!s.starts_with("x-anthropic-billing-header:")) {
    return false;
  }
  const auto nl = s.find('\n');
  if (nl == std::string_view::npos) {
    return true;
  }
  for (std::size_t i = nl + 1; i < s.size(); ++i) {
    const char c = s[i];
    if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
      return false;
    }
  }
  return true;
}

// Parses an Anthropic `image` content block (base64 source) with the same
// budget accounting and media validation for both user turns and tool_result.
std::expected<chat::ImagePart, Error> ParseImageBlock(const json::Value& block,
                                                      const std::string& at, RequestMemory* memory,
                                                      MemoryCharge& charge,
                                                      std::string_view charge_label) {
  auto source = block.find("source");
  if (!source || !source->is_object()) {
    return Bad(at + ".source must be an object", "messages");
  }
  auto stype = source->find("type");
  auto sdata = source->find("data");
  if (stype && stype->string() == "file") {
    auto id = source->find("file_id");
    if (!id || id->is_null() || (sdata && !sdata->is_null()))
      return Bad("expected image file_id", "messages");
    return FileImage(id->string(), charge);
  }
  if (!stype || !stype->is_string() || stype->string() != "base64" || !sdata ||
      !sdata->is_string() || sdata->string().empty()) {
    return Bad(at + ".source requires type 'base64' and nonempty data", "messages");
  }
  std::string default_mime = "image/png";
  if (auto smime = source->find("media_type");
      smime && smime->is_string() && !smime->string().empty()) {
    default_mime = std::string(smime->string());
  }
  const std::uint64_t b64_bound = ((sdata->string().size() * 3) / 4) + 64;
  if (memory != nullptr && !charge.Add(*memory, b64_bound)) {
    return std::unexpected(MemoryRefusal(*memory, b64_bound, charge_label));
  }
  auto parsed = chat::ParseMediaSource(sdata->string(), default_mime, 64ULL * 1024 * 1024, false);
  if (!parsed) {
    return Bad(std::format("{}.source: {}", at, parsed.error()), "messages");
  }
  std::string media_type = std::move(parsed->media_type);
  parsed = std::expected<chat::ParsedMediaSource, std::string>();
  return chat::ImagePart{.media_type = std::move(media_type),
                         .source = std::string(sdata->string())};
}

// An Anthropic `document` block (DocIn-1): its text, framed. Sources `text`,
// `base64`, `file` and `content` (text blocks) can carry plain text. PDFs
// from inline data or file IDs go through llmp-pdf page by page (DocIn-2b).
std::expected<std::vector<chat::DocumentPart>, Error> DocumentBlockParts(const json::Value& block,
                                                                         const std::string& at,
                                                                         RequestMemory* memory,
                                                                         MemoryCharge& charge,
                                                                         bool page_images) {
  constexpr std::uint64_t kMaxDocumentBytes = 256ULL * 1024 * 1024;
  const auto string_field = [&](const json::Value& obj, const char* key,
                                std::string_view& out) -> bool {
    auto v = obj.find(key);
    if (!v || v->is_null()) return true;
    if (!v->is_string()) return false;
    out = v->string();
    return true;
  };
  std::string_view title;
  std::string_view context;
  if (!string_field(block, "title", title) || !string_field(block, "context", context)) {
    return Bad(at + ".title and .context must be strings", "messages");
  }
  if (auto cit = block.find("citations"); cit && !cit->is_null()) {
    auto en = cit->is_object() ? cit->find("enabled") : std::nullopt;
    if (!en || !en->is_bool()) {
      return Bad(at + ".citations must be an object with a boolean enabled", "messages");
    }
    if (en->boolean()) {
      return Bad(at + ".citations are not supported yet: set enabled to false", "messages",
                 "unsupported_content_type");
    }
  }
  auto source = block.find("source");
  if (!source || !source->is_object()) {
    return Bad(at + ".source must be an object", "messages");
  }
  auto stype = source->find("type");
  if (!stype || !stype->is_string()) {
    return Bad(at + ".source.type must be a string", "messages");
  }
  chat::DocumentFields fields{.title = title, .context = context};
  if (!string_field(*source, "media_type", fields.media_type)) {
    return Bad(at + ".source.media_type must be a string", "messages");
  }
  const std::string_view kind = stype->string();
  std::string text_storage;
  std::string_view bytes;
  std::vector<std::uint8_t> decoded;
  if (kind == "file") {
    auto id = source->find("file_id");
    auto data = source->find("data");
    if (!id || id->is_null() || (data && !data->is_null()))
      return Bad("expected document file_id", "messages");
    return FileDocument(id->string(), memory, charge, fields, page_images);
  }
  if (kind == "text") {
    auto data = source->find("data");
    if (!data || !data->is_string()) {
      return Bad(at + ".source.data must be a string", "messages");
    }
    if (fields.media_type.empty()) fields.media_type = "text/plain";
    bytes = data->string();
  } else if (kind == "content") {
    auto content = source->find("content");
    if (content && content->is_string()) {
      bytes = content->string();
    } else if (content && content->is_array()) {
      for (std::size_t i = 0; i < content->size(); ++i) {
        const json::Value item = content->at(i);
        auto it = item.is_object() ? item.find("type") : std::nullopt;
        auto tx = item.is_object() ? item.find("text") : std::nullopt;
        if (!it || !it->is_string() || it->string() != "text" || !tx || !tx->is_string()) {
          return Bad(std::format("{}.source.content[{}] must be a text block", at, i), "messages",
                     "unsupported_content_type");
        }
        text_storage += tx->string();
      }
      bytes = text_storage;
    } else {
      return Bad(at + ".source.content must be a string or an array of text blocks", "messages");
    }
    fields.media_type = "text/plain";
  } else if (kind == "base64") {
    auto data = source->find("data");
    if (!data || !data->is_string() || data->string().empty()) {
      return Bad(at + ".source requires nonempty base64 data", "messages");
    }
    // The decoded bytes are charged once; the framed text is charged below
    // as the string it is (no multiple of either).
    const std::uint64_t bound = base::Base64DecodedByteBound(data->string());
    if (memory != nullptr && !charge.Add(*memory, bound)) {
      return std::unexpected(MemoryRefusal(*memory, bound, "document content block"));
    }
    auto bin = base::Base64Decode(data->string(), kMaxDocumentBytes);
    if (!bin) return Bad(std::format("{}.source: {}", at, bin.error()), "messages");
    decoded = std::move(*bin);
    bytes = std::string_view(reinterpret_cast<const char*>(decoded.data()), decoded.size());
    if (chat::IsPdfDocument(fields)) {
      auto framed = chat::ReadPdfDocument(
          fields, decoded,
          DerivePdfLimits(memory, decoded.size(), page_images && chat::PdfPageImagesWanted()));
      if (!framed) return PdfRefusal(framed.error(), at + ".source", "messages");
      return std::move(*framed);
    }
  } else {
    return Bad(
        std::format("{}.source.type '{}' is not supported: documents take 'text', 'file', 'base64' "
                    "or 'content' sources",
                    at, kind),
        "messages", "unsupported_content_type");
  }
  auto framed = chat::FrameTextDocument(fields, bytes);
  if (!framed)
    return Bad(std::format("{}: {}", at, framed.error()), "messages", "unsupported_content_type");
  std::vector<chat::DocumentPart> parts;
  parts.push_back({.text = std::move(*framed), .png = {}});
  return parts;
}

std::expected<std::shared_ptr<const ToolOptions>, Error> ParseAnthropicTools(
    const json::Value& root, Ignored& ignored, RequestMemory* memory, MemoryCharge& charge) {
  auto tools = root.find("tools");
  auto tool_choice = root.find("tool_choice");
  const auto present = [](const std::optional<json::Value>& v) { return v && !v->is_null(); };
  if (!present(tools) && !present(tool_choice)) {
    return std::shared_ptr<const ToolOptions>();
  }
  std::vector<chat::ToolDefinition> definitions;
  if (present(tools)) {
    if (!tools->is_array()) {
      return Bad("tools must be an array", "tools");
    }
    const std::uint64_t vec_bytes = tools->size() * sizeof(chat::ToolDefinition);
    if (memory != nullptr && !charge.Add(*memory, vec_bytes)) {
      return std::unexpected(MemoryRefusal(*memory, vec_bytes, "tool definitions"));
    }
    definitions.reserve(tools->size());
    for (std::size_t i = 0; i < tools->size(); ++i) {
      const json::Value item = tools->at(i);
      const std::string where = std::format("tools[{}]", i);
      if (!item.is_object()) {
        return Bad(where + " must be an object", "tools");
      }
      auto name = item.find("name");
      if (!name || !name->is_string() || name->string().empty()) {
        return Bad(where + ".name must be a nonempty string", "tools");
      }
      auto type = item.find("type");
      if (type && type->is_string() && type->string() != "custom") {
        return Bad(std::format("unsupported tool type '{}'", type->string()), "tools");
      }
      auto schema = item.find("input_schema");
      if (!schema || !schema->is_object()) {
        return Bad(where + ".input_schema must be an object", "tools");
      }
      auto desc = item.find("description");
      const std::uint64_t str_bytes =
          name->string().size() + (desc && desc->is_string() ? desc->string().size() : 0);
      if (memory != nullptr && !charge.Add(*memory, str_bytes)) {
        return std::unexpected(MemoryRefusal(*memory, str_bytes, "tool definitions"));
      }
      chat::ToolDefinition def;
      def.name = std::string(name->string());
      if (desc && desc->is_string()) {
        def.description = std::string(desc->string());
      }
      def.parameters_json.clear();
      AppendJson(*schema, def.parameters_json);
      if (auto strict = item.find("strict"); strict && !strict->is_null()) {
        if (!strict->is_bool()) {
          return Bad(where + ".strict must be a boolean", "tools");
        }
        def.strict = strict->boolean();
      }
      if (def.strict && !def.parameters_json.empty()) {
        auto validated = grammar::ValidateJsonSchema(def.parameters_json);
        if (!validated) {
          return Bad(std::format("{}.input_schema: {}", where, validated.error().message), "tools",
                     "unsupported_schema");
        }
        def.parameters_json = std::move(validated->canonical_json);
      }
      if (memory != nullptr && !charge.Add(*memory, def.parameters_json.capacity())) {
        return std::unexpected(
            MemoryRefusal(*memory, def.parameters_json.capacity(), "tool definitions"));
      }

      def.function_json = "{\"name\":";
      json::AppendQuoted(def.name, def.function_json);
      if (!def.description.empty()) {
        def.function_json += ",\"description\":";
        json::AppendQuoted(def.description, def.function_json);
      }
      def.function_json += ",\"parameters\":";
      def.function_json += def.parameters_json;
      if (def.strict) {
        def.function_json += ",\"strict\":true";
      }
      def.function_json += "}";
      if (memory != nullptr && !charge.Add(*memory, def.function_json.capacity())) {
        return std::unexpected(
            MemoryRefusal(*memory, def.function_json.capacity(), "tool definitions"));
      }

      for (std::size_t k = 0; k < item.size(); ++k) {
        const std::string_view kkey = item.key(k);
        if (kkey != "name" && kkey != "type" && kkey != "description" && kkey != "input_schema" &&
            kkey != "cache_control" && kkey != "strict") {
          ignored.Add("tools[].", kkey);
        }
      }
      definitions.push_back(std::move(def));
    }
  }

  chat::ToolChoice choice{
      definitions.empty() ? chat::ToolChoiceKind::kNone : chat::ToolChoiceKind::kAuto, {}};
  bool parallel_calls = true;
  if (present(tool_choice)) {
    if (!tool_choice->is_object()) {
      return Bad("tool_choice must be an object", "tool_choice");
    }
    auto type = tool_choice->find("type");
    if (!type || !type->is_string()) {
      return Bad("tool_choice.type must be a string", "tool_choice");
    }
    const std::string_view tstr = type->string();
    if (tstr == "auto") {
      choice.kind = chat::ToolChoiceKind::kAuto;
    } else if (tstr == "none") {
      choice.kind = chat::ToolChoiceKind::kNone;
    } else if (tstr == "any") {
      choice.kind = chat::ToolChoiceKind::kRequired;
    } else if (tstr == "tool") {
      choice.kind = chat::ToolChoiceKind::kNamed;
      auto name = tool_choice->find("name");
      if (!name || !name->is_string() || name->string().empty()) {
        return Bad("tool_choice with type 'tool' requires a nonempty name", "tool_choice");
      }
      choice.name = std::string(name->string());
    } else {
      return Bad(std::format("unsupported tool_choice type '{}'", tstr), "tool_choice");
    }

    auto disable_parallel = tool_choice->find("disable_parallel_tool_use");
    if (disable_parallel && disable_parallel->is_bool() && disable_parallel->boolean()) {
      parallel_calls = false;
    }
    for (std::size_t k = 0; k < tool_choice->size(); ++k) {
      const std::string_view kkey = tool_choice->key(k);
      if (kkey != "type" && kkey != "name" && kkey != "disable_parallel_tool_use") {
        ignored.Add("tool_choice.", kkey);
      }
    }
  }
  if (definitions.empty() && choice.kind == chat::ToolChoiceKind::kAuto) {
    choice.kind = chat::ToolChoiceKind::kNone;
  }

  const auto bound = chat::ToolRequestBytes(definitions);
  if (!bound || *bound > std::numeric_limits<std::uint64_t>::max() - sizeof(ToolOptions) -
                             choice.name.capacity()) {
    return Bad("tool definitions exceed addressable memory", "tools");
  }
  const std::uint64_t bytes = *bound + sizeof(ToolOptions) + choice.name.capacity();
  MemoryCharge owned;
  if (memory != nullptr && !owned.Add(*memory, bytes)) {
    return std::unexpected(MemoryRefusal(*memory, bytes, "normalized tool definitions"));
  }
  const json::Limits limits{.max_bytes = *bound,
                            .max_depth = kMaxJsonDepth,
                            .max_values = *bound,
                            .max_string_bytes = *bound};
  auto req = chat::ToolRequest::Create(definitions, std::move(choice), parallel_calls, limits);
  if (!req) {
    return Bad(req.error(), present(tools) ? "tools" : "tool_choice");
  }
  return std::make_shared<const ToolOptions>(ToolOptions{std::move(*req), std::move(owned)});
}

struct PendingThinkingCheck {
  std::string text;
  std::string signature;
};

}  // namespace

std::expected<ChatRequest, Error> ParseMessagesRequest(std::string_view body, RequestMemory* memory,
                                                       bool require_max_tokens,
                                                       std::string_view principal_scope,
                                                       std::string_view session_id,
                                                       const SignatureModelResolver& resolve) {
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
  ChatRequest request;
  Ignored ignored(request.ignored);
  bool has_model = false;
  bool has_messages = false;
  std::vector<std::string> system_texts;
  std::vector<Message> conv_messages;
  std::vector<PendingThinkingCheck> thinking_checks;

  constexpr std::array<std::string_view, 18> kMessagesKnown = {"model",
                                                               "max_tokens",
                                                               "system",
                                                               "messages",
                                                               "tools",
                                                               "tool_choice",
                                                               "temperature",
                                                               "top_p",
                                                               "top_k",
                                                               "stop_sequences",
                                                               "stream",
                                                               "thinking",
                                                               "context_management",
                                                               "output_config",
                                                               "metadata",
                                                               "cache_control",
                                                               "service_tier",
                                                               "container"};

  for (std::size_t k = 0; k < root.size(); ++k) {
    const std::string_view key = root.key(k);
    const json::Value v = root.member(k);
    const std::string name(key);

    if (key == "model") {
      if (!v.is_string() || v.string().empty() || v.string().size() > kMaxModelBytes) {
        return Bad(std::format("model must be a string of 1 to {} bytes", kMaxModelBytes), "model");
      }
      request.model = std::string(v.string());
      has_model = true;
    } else if (key == "max_tokens") {
      if (!v.is_null()) {
        auto n = ParseMaxTokens(v, key, 1);
        if (!n) return std::unexpected(n.error());
        request.max_tokens = *n;
      }
    } else if (key == "system") {
      if (v.is_string()) {
        system_texts.emplace_back(v.string());
      } else if (v.is_array()) {
        bool strip_first = false;
        if (v.size() > 0 && v.at(0).is_object()) {
          auto type = v.at(0).find("type");
          auto text = v.at(0).find("text");
          if (type && type->is_string() && type->string() == "text" && text && text->is_string()) {
            if (IsStandaloneAttributionHeader(text->string())) {
              strip_first = true;
            }
          }
        }
        for (std::size_t j = (strip_first ? 1 : 0); j < v.size(); ++j) {
          const json::Value item = v.at(j);
          if (!item.is_object()) {
            return Bad(std::format("system[{}] must be an object", j), "system");
          }
          auto type = item.find("type");
          if (!type || !type->is_string() || type->string() != "text") {
            return Bad(std::format("system[{}] must be a text block", j), "system");
          }
          auto text = item.find("text");
          if (!text || !text->is_string()) {
            return Bad(std::format("system[{}] text must be a string", j), "system");
          }
          for (std::size_t k2 = 0; k2 < item.size(); ++k2) {
            const std::string_view skey = item.key(k2);
            if (skey != "type" && skey != "text" && skey != "cache_control") {
              ignored.Add("system[].", skey);
            }
          }
          system_texts.emplace_back(text->string());
        }
      } else if (!v.is_null()) {
        return Bad("system must be a string or an array of text blocks", "system");
      }
    } else if (key == "messages") {
      has_messages = true;
      if (!v.is_array() || v.size() == 0) {
        return Bad("messages must be a nonempty array", "messages");
      }
      for (std::size_t i = 0; i < v.size(); ++i) {
        const json::Value item = v.at(i);
        const std::string at = std::format("messages[{}]", i);
        if (!item.is_object()) {
          return Bad(at + " must be an object", "messages");
        }
        auto role_val = item.find("role");
        if (!role_val || !role_val->is_string()) {
          return Bad(at + ".role must be a string", "messages");
        }
        const std::string_view rstr = role_val->string();
        if (rstr != "user" && rstr != "assistant") {
          return Bad(at + ".role must be 'user' or 'assistant'", "messages");
        }
        auto content_val = item.find("content");
        if (!content_val) {
          return Bad(at + ".content is required", "messages");
        }
        for (std::size_t k2 = 0; k2 < item.size(); ++k2) {
          const std::string_view mkey = item.key(k2);
          if (mkey != "role" && mkey != "content" && mkey != "cache_control") {
            ignored.Add("messages[].", mkey);
          }
        }

        if (content_val->is_string()) {
          if (rstr == "user") {
            conv_messages.push_back(
                Message{.role = Role::kUser,
                        .content = chat::Content(std::string(content_val->string())),
                        .reasoning = std::nullopt});
          } else {
            conv_messages.push_back(
                Message{.role = Role::kAssistant,
                        .content = chat::Content(std::string(content_val->string())),
                        .reasoning = std::nullopt});
          }
        } else if (content_val->is_array()) {
          if (rstr == "assistant") {
            std::vector<chat::MessagePart> parts;
            std::optional<std::string> msg_reasoning;
            for (std::size_t j = 0; j < content_val->size(); ++j) {
              const json::Value block = content_val->at(j);
              const std::string bat = std::format("{}.content[{}]", at, j);
              if (!block.is_object()) {
                return Bad(bat + " must be an object", "messages");
              }
              auto type = block.find("type");
              if (!type || !type->is_string()) {
                return Bad(bat + ".type must be a string", "messages");
              }
              const std::string_view btype = type->string();
              if (btype == "text") {
                auto text = block.find("text");
                if (!text || !text->is_string()) {
                  return Bad(bat + ".text must be a string", "messages");
                }
                parts.emplace_back(chat::TextPart{.text = std::string(text->string())});
              } else if (btype == "tool_use") {
                auto tid = block.find("id");
                if (!tid || !tid->is_string() || tid->string().empty()) {
                  return Bad(bat + ".id must be a nonempty string", "messages");
                }
                auto tname = block.find("name");
                if (!tname || !tname->is_string() || tname->string().empty()) {
                  return Bad(bat + ".name must be a nonempty string", "messages");
                }
                auto tinput = block.find("input");
                if (!tinput || !tinput->is_object()) {
                  return Bad(bat + ".input must be an object", "messages");
                }
                std::string input_json;
                AppendJson(*tinput, input_json);
                parts.emplace_back(chat::ToolUsePart{.id = std::string(tid->string()),
                                                     .name = std::string(tname->string()),
                                                     .input_json = std::move(input_json)});
              } else if (btype == "thinking") {
                auto thinking = block.find("thinking");
                if (!thinking || !thinking->is_string()) {
                  return Bad(bat + ".thinking must be a string", "messages");
                }
                std::string sig;
                if (auto s = block.find("signature"); s && !s->is_null()) {
                  if (!s->is_string()) {
                    return Bad(bat + ".signature must be a string", "messages");
                  }
                  sig = std::string(s->string());
                }
                thinking_checks.push_back(PendingThinkingCheck{
                    .text = std::string(thinking->string()), .signature = std::move(sig)});
                if (!msg_reasoning) {
                  msg_reasoning = std::string(thinking->string());
                } else {
                  *msg_reasoning += thinking->string();
                }
              } else if (btype == "redacted_thinking") {
                // Redacted thinking blocks are preserved/ignored without error.
              } else {
                return Bad(
                    std::format("unsupported content block type '{}' in assistant message", btype),
                    "messages");
              }
              for (std::size_t k2 = 0; k2 < block.size(); ++k2) {
                const std::string_view bkey = block.key(k2);
                if (bkey != "type" && bkey != "text" && bkey != "id" && bkey != "name" &&
                    bkey != "input" && bkey != "thinking" && bkey != "signature" &&
                    bkey != "data" && bkey != "cache_control") {
                  ignored.Add("messages[].content[].", bkey);
                }
              }
            }
            conv_messages.push_back(Message{.role = Role::kAssistant,
                                            .content = chat::Content(std::move(parts)),
                                            .reasoning = std::move(msg_reasoning)});
          } else {
            // role == "user"
            std::vector<chat::MessagePart> user_text_parts;
            std::vector<chat::MessagePart> deferred_tool_images;
            const auto attach_deferred_tool_images = [&] {
              if (!deferred_tool_images.empty()) {
                user_text_parts.insert(user_text_parts.end(),
                                       std::make_move_iterator(deferred_tool_images.begin()),
                                       std::make_move_iterator(deferred_tool_images.end()));
                deferred_tool_images.clear();
              }
            };
            const auto flush_user_texts = [&] {
              if (!user_text_parts.empty()) {
                conv_messages.push_back(
                    Message{.role = Role::kUser,
                            .content = chat::Content(std::move(user_text_parts)),
                            .reasoning = std::nullopt});
                user_text_parts.clear();
              }
            };
            for (std::size_t j = 0; j < content_val->size(); ++j) {
              const json::Value block = content_val->at(j);
              const std::string bat = std::format("{}.content[{}]", at, j);
              if (!block.is_object()) {
                return Bad(bat + " must be an object", "messages");
              }
              auto type = block.find("type");
              if (!type || !type->is_string()) {
                return Bad(bat + ".type must be a string", "messages");
              }
              const std::string_view btype = type->string();
              if (btype == "text") {
                attach_deferred_tool_images();
                auto text = block.find("text");
                if (!text || !text->is_string()) {
                  return Bad(bat + ".text must be a string", "messages");
                }
                user_text_parts.emplace_back(chat::TextPart{.text = std::string(text->string())});
              } else if (btype == "image") {
                attach_deferred_tool_images();
                auto img = ParseImageBlock(block, bat, memory, charge, "user image content block");
                if (!img) return std::unexpected(std::move(img.error()));
                user_text_parts.emplace_back(std::move(*img));
              } else if (btype == "document") {
                attach_deferred_tool_images();
                // DocIn-1: a plain-text document is framed text of this turn
                // (chat/document_intake.h); PDF and the rest refuse.
                // A PDF's pages are also images for a model that takes them
                // (DocIn-2c).
                auto parts = DocumentBlockParts(block, bat, memory, charge, true);
                if (!parts) return std::unexpected(std::move(parts.error()));
                if (auto added = AppendDocumentParts(std::move(*parts), user_text_parts, memory,
                                                     charge, "document text");
                    !added) {
                  return std::unexpected(std::move(added.error()));
                }
              } else if (btype == "tool_result") {
                flush_user_texts();
                auto tuid = block.find("tool_use_id");
                if (!tuid || !tuid->is_string() || tuid->string().empty()) {
                  return Bad(bat + ".tool_use_id must be a nonempty string", "messages");
                }
                bool is_error = false;
                auto is_err_val = block.find("is_error");
                if (is_err_val && is_err_val->is_bool()) {
                  is_error = is_err_val->boolean();
                }
                std::string res_text;
                auto res_content = block.find("content");
                if (res_content && !res_content->is_null()) {
                  if (res_content->is_string()) {
                    res_text = std::string(res_content->string());
                  } else if (res_content->is_array()) {
                    for (std::size_t k3 = 0; k3 < res_content->size(); ++k3) {
                      const json::Value rblock = res_content->at(k3);
                      if (!rblock.is_object()) {
                        return Bad(std::format("{}.content[{}] must be an object", bat, k3),
                                   "messages");
                      }
                      auto rtype = rblock.find("type");
                      if (!rtype || !rtype->is_string()) {
                        return Bad(std::format("{}.content[{}].type must be a string", bat, k3),
                                   "messages");
                      }
                      const std::string_view rt = rtype->string();
                      if (rt == "document") {
                        auto parts =
                            DocumentBlockParts(rblock, bat + ".content", memory, charge, false);
                        if (!parts) return std::unexpected(std::move(parts.error()));
                        for (const chat::DocumentPart& part : *parts) {
                          if (memory != nullptr && !charge.Add(*memory, part.text.size())) {
                            return std::unexpected(
                                MemoryRefusal(*memory, part.text.size(), "document text"));
                          }
                          res_text += part.text;
                        }
                      } else if (rt == "text") {
                        auto rtext = rblock.find("text");
                        if (!rtext || !rtext->is_string()) {
                          return Bad(std::format("{}.content[{}].text must be a string", bat, k3),
                                     "messages");
                        }
                        res_text += rtext->string();
                      } else if (rt == "image") {
                        auto img =
                            ParseImageBlock(rblock, std::format("{}.content[{}]", bat, k3), memory,
                                            charge, "tool_result image content block");
                        if (!img) return std::unexpected(std::move(img.error()));
                        deferred_tool_images.emplace_back(std::move(*img));
                      } else {
                        return Bad(
                            std::format("{}.content[{}]: unsupported content block type '{}' in "
                                        "tool_result",
                                        bat, k3, rt),
                            "messages");
                      }
                    }
                  } else {
                    return Bad(bat + ".content must be a string or an array of blocks", "messages");
                  }
                }
                conv_messages.push_back(
                    Message{.role = Role::kTool,
                            .content = chat::Content(std::vector<chat::MessagePart>{
                                chat::ToolResultPart{.tool_use_id = std::string(tuid->string()),
                                                     .text = std::move(res_text),
                                                     .is_error = is_error}}),
                            .reasoning = std::nullopt});
              } else if (btype == "tool_use") {
                return Bad("tool_use is not allowed in user messages", "messages");
              } else {
                return Bad(
                    std::format("unsupported content block type '{}' in user message", btype),
                    "messages");
              }
              for (std::size_t k2 = 0; k2 < block.size(); ++k2) {
                const std::string_view bkey = block.key(k2);
                if (bkey != "type" && bkey != "text" && bkey != "source" && bkey != "tool_use_id" &&
                    bkey != "content" && bkey != "is_error" && bkey != "cache_control" &&
                    !(btype == "document" &&
                      (bkey == "title" || bkey == "context" || bkey == "citations"))) {
                  ignored.Add("messages[].content[].", bkey);
                }
              }
            }
            attach_deferred_tool_images();
            flush_user_texts();
          }
        } else {
          return Bad(at + ".content must be a string or an array of blocks", "messages");
        }
      }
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
    } else if (key == "stop_sequences") {
      if (!v.is_null()) {
        auto stops = ParseStop(v, memory, charge);
        if (!stops) return std::unexpected(stops.error());
        request.stop = std::move(*stops);
      }
    } else if (key == "stream") {
      if (!v.is_bool()) {
        return Bad("stream must be a boolean", name);
      }
      request.stream = v.boolean();
    } else if (key == "thinking") {
      if (!v.is_object()) {
        return Bad("thinking must be an object", "thinking");
      }
      auto type = v.find("type");
      if (!type || !type->is_string()) {
        return Bad("thinking.type must be a string", "thinking");
      }
      const std::string_view ttype = type->string();
      if (ttype == "disabled") {
        request.enable_thinking = false;
      } else if (ttype == "enabled" || ttype == "adaptive") {
        request.enable_thinking = true;
        request.thinking_adaptive = (ttype == "adaptive");
        if (auto budget = v.find("budget_tokens"); budget && !budget->is_null()) {
          const auto bval = budget->int64();
          if (!budget->is_integer() || !bval || *bval < 1 ||
              std::cmp_greater(*bval, kMaxTokensCeiling)) {
            return Bad("thinking.budget_tokens must be a positive integer", "thinking");
          }
          request.thinking_budget_tokens = static_cast<std::uint32_t>(*bval);
        }
      } else {
        return Bad(std::format("unsupported thinking.type '{}'", ttype), "thinking");
      }
      if (auto display = v.find("display"); display && !display->is_null()) {
        if (!display->is_string()) {
          return Bad("thinking.display must be a string", "thinking");
        }
      }
      for (std::size_t j = 0; j < v.size(); ++j) {
        const std::string_view tkey = v.key(j);
        if (tkey != "type" && tkey != "budget_tokens" && tkey != "display") {
          ignored.Add("thinking.", tkey);
        }
      }
    } else if (key == "context_management") {
      if (!v.is_object()) {
        return Bad("context_management must be an object", "context_management");
      }
      bool valid = false;
      auto type = v.find("type");
      auto keep = v.find("keep");
      auto edits = v.find("edits");
      if (type && type->is_string() && type->string() == "clear_thinking_20251015" && keep &&
          keep->is_string() && keep->string() == "all" && !edits) {
        valid = true;
      } else if (edits && edits->is_array()) {
        valid = true;
        for (std::size_t ei = 0; ei < edits->size(); ++ei) {
          const json::Value edit = edits->at(ei);
          if (!edit.is_object()) {
            valid = false;
            break;
          }
          auto etype = edit.find("type");
          auto ekeep = edit.find("keep");
          if (!etype || !etype->is_string() || etype->string() != "clear_thinking_20251015" ||
              !ekeep || !ekeep->is_string() || ekeep->string() != "all") {
            valid = false;
            break;
          }
        }
      }
      if (!valid) {
        return Bad("context_management strategy is not supported", "context_management");
      }
    } else if (key == "output_config") {
      if (!v.is_object()) {
        return Bad("output_config must be an object", "output_config");
      }
      for (std::size_t j = 0; j < v.size(); ++j) {
        const std::string_view okey = v.key(j);
        const json::Value oval = v.member(j);
        if (okey == "effort") {
          if (!oval.is_string() || oval.string().empty()) {
            return Bad("output_config.effort must be a nonempty string", "output_config");
          }
          if (!chat::IsValidReasoningEffort(oval.string())) {
            return Bad(std::format("output_config.effort '{}' is not supported; expected one of "
                                   "none, minimal, low, medium, high, xhigh, max",
                                   oval.string()),
                       "output_config");
          }
          request.reasoning_effort = std::string(oval.string());
        } else if (okey == "format") {
          if (oval.is_null()) continue;
          if (!oval.is_object()) {
            return Bad("output_config.format must be an object", "output_config.format");
          }
          auto ftype = oval.find("type");
          if (!ftype || !ftype->is_string()) {
            return Bad("output_config.format.type must be a string", "output_config.format");
          }
          const std::string_view ft = ftype->string();
          if (ft == "text") {
            request.structured_output.reset();
          } else if (ft == "json_object") {
            request.structured_output =
                StructuredOutputSpec{.kind = ResponseFormatKind::kJsonObject};
          } else if (ft == "json_schema") {
            auto schema = oval.find("schema");
            if (!schema || !schema->is_object()) {
              return Bad("output_config.format.schema must be a JSON Schema object",
                         "output_config.format");
            }
            std::string raw_schema;
            AppendJson(*schema, raw_schema);
            auto validated = grammar::ValidateJsonSchema(raw_schema);
            if (!validated) {
              return Bad(std::format("output_config.format.schema: {}", validated.error().message),
                         "output_config.format", "unsupported_schema");
            }
            request.structured_output =
                StructuredOutputSpec{.kind = ResponseFormatKind::kJsonSchema,
                                     .canonical_schema_json = std::move(validated->canonical_json),
                                     .strict = true};
          } else {
            return Bad(std::format("output_config.format.type '{}' is not supported", ft),
                       "output_config.format");
          }
        } else {
          return Bad(std::format("output_config.{} is not supported", okey), "output_config");
        }
      }
    } else if (key == "tools" || key == "tool_choice" || key == "metadata" ||
               key == "cache_control" || key == "service_tier" || key == "container") {
      // tools/tool_choice are handled together below; the rest are recognized advisory fields.
    } else if (std::ranges::find(kMessagesKnown, key) == kMessagesKnown.end()) {
      ignored.Add({}, key);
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
  if (!thinking_checks.empty()) {
    const std::string conv_scope =
        MakeConversationScope(resolve ? resolve(request.model) : request.model, session_id);
    const ReasoningSigContext sig_ctx{.principal_scope = principal_scope,
                                      .conversation_scope = conv_scope};
    for (const auto& check : thinking_checks) {
      if (check.signature.empty() || !VerifyReasoningBlock(sig_ctx, check.text, check.signature)) {
        return Bad("thinking block signature is invalid or bound to a different conversation",
                   "messages", "invalid_thinking_signature");
      }
    }
  }
  if (require_max_tokens && !request.max_tokens) {
    return Bad("max_tokens is required", "max_tokens");
  }
  if (!has_messages || conv_messages.empty()) {
    return Bad("messages is required", "messages");
  }
  request.continue_assistant = conv_messages.back().role == Role::kAssistant;
  if (!request.continue_assistant && conv_messages.back().role != Role::kUser &&
      conv_messages.back().role != Role::kTool) {
    return Bad("expected a user, tool result or assistant prefix", "messages");
  }

  request.messages.reserve((system_texts.empty() ? 0 : 1) + conv_messages.size());
  if (!system_texts.empty()) {
    std::string joined_system = std::move(system_texts[0]);
    for (std::size_t i = 1; i < system_texts.size(); ++i) {
      joined_system += "\n\n";
      joined_system += system_texts[i];
    }
    request.messages.push_back(Message{.role = Role::kSystem,
                                       .content = chat::Content(std::move(joined_system)),
                                       .reasoning = std::nullopt});
  }
  for (auto& cm : conv_messages) {
    request.messages.push_back(std::move(cm));
  }

  if (request.continue_assistant && request.structured_output)
    return Bad("assistant continuation cannot use structured output", "messages",
               "incompatible_assistant_continuation");
  if (request.structured_output.has_value() && request.stop != nullptr) {
    return Bad("stop_sequences cannot be combined with structured output constraints",
               "stop_sequences", "incompatible_stop_with_structured_output");
  }

  auto tools = ParseAnthropicTools(root, ignored, memory, charge);
  if (!tools) return std::unexpected(tools.error());
  request.tools = std::move(*tools);

  return request;
}

}  // namespace llmp::runtime::api
