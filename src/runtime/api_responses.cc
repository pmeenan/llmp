// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/api_responses.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/check.h"
#include "base/json.h"
#include "chat/chat.h"
#include "chat/media_intake.h"
#include "chat/tool_calls.h"
#include "config/node_config.h"
#include "grammar/schema_validator.h"
#include "runtime/api_files.h"
#include "runtime/reasoning_sig.h"

namespace llmp::runtime::api {
namespace {

namespace json = base::json;
using detail::Bad;
using detail::Ignored;
using detail::ParseMaxTokens;
using detail::Quoted;

struct PendingReasoningCheck {
  std::string text;
  std::string signature;
};

std::expected<chat::ImagePart, Error> ParseInputImage(const json::Value& part,
                                                      const std::string& where,
                                                      RequestMemory* memory, MemoryCharge& charge) {
  std::string_view url_sv;
  chat::ImageDetail detail = chat::ImageDetail::kAuto;
  if (auto d = part.find("detail"); d && !d->is_null()) {
    const std::string_view val = d->is_string() ? d->string() : std::string_view();
    if (val == "low") {
      detail = chat::ImageDetail::kLow;
    } else if (val == "high") {
      detail = chat::ImageDetail::kHigh;
    } else if (val != "auto") {
      return Bad(std::format(R"({}.detail must be "auto", "low" or "high")", where),
                 where + ".detail");
    }
  }
  auto img = part.find("image_url");
  if (img && img->is_string()) {
    url_sv = img->string();
  } else if (img && img->is_object()) {
    if (auto u = img->find("url"); u && u->is_string()) {
      url_sv = u->string();
    }
    if (auto d = img->find("detail"); d && !d->is_null()) {
      const std::string_view val = d->is_string() ? d->string() : std::string_view();
      if (val == "low") {
        detail = chat::ImageDetail::kLow;
      } else if (val == "high") {
        detail = chat::ImageDetail::kHigh;
      } else if (val != "auto") {
        return Bad(std::format(R"({}.image_url.detail must be "auto", "low" or "high")", where),
                   where + ".image_url.detail");
      }
    }
  }
  if (auto id = part.find("file_id"); id && !id->is_null()) {
    if (img && !img->is_null()) return Bad("ambiguous file_id and image_url", where);
    return FileImage(id->string(), charge, detail);
  }
  if (url_sv.empty()) {
    return Bad(where + ".image_url is required for input_image", where + ".image_url");
  }
  const std::uint64_t b64_bound = ((url_sv.size() * 3) / 4) + 64;
  if (memory != nullptr && !charge.Add(*memory, b64_bound)) {
    return std::unexpected(MemoryRefusal(*memory, b64_bound, "input_image content part"));
  }
  auto parsed = chat::ParseMediaSource(url_sv, "image/png", 64ULL * 1024 * 1024, false);
  if (!parsed) {
    return Bad(std::format("{}.image_url: {}", where, parsed.error()), where + ".image_url");
  }
  std::string media_type = std::move(parsed->media_type);
  parsed = std::expected<chat::ParsedMediaSource, std::string>();
  return chat::ImagePart{
      .media_type = std::move(media_type), .source = std::string(url_sv), .detail = detail};
}

std::expected<chat::Content, Error> ParseMessageContent(const json::Value& content,
                                                        const std::string& at, Role role,
                                                        Ignored& ignored, RequestMemory* memory,
                                                        MemoryCharge& charge) {
  if (content.is_string()) {
    return chat::Content(std::string(content.string()));
  }
  if (!content.is_array()) {
    return Bad(at + ".content must be a string or an array of content parts", at + ".content");
  }
  const std::uint64_t parts_bytes = content.size() * sizeof(chat::MessagePart);
  if (memory != nullptr && !charge.Add(*memory, parts_bytes)) {
    return std::unexpected(MemoryRefusal(*memory, parts_bytes, "responses message parts"));
  }
  std::vector<chat::MessagePart> parts;
  parts.reserve(content.size());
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
    if (ptype == "input_text" || ptype == "output_text" || ptype == "text") {
      auto text = part.find("text");
      if (!text || !text->is_string()) {
        return Bad(where + ".text must be a string", where + ".text");
      }
      parts.emplace_back(chat::TextPart{.text = std::string(text->string())});
      for (std::size_t k = 0; k < part.size(); ++k) {
        const std::string_view key = part.key(k);
        if (key != "type" && key != "text" && key != "annotations") {
          ignored.Add("input[].content[].", key);
        }
      }
    } else if (ptype == "input_file") {
      auto id = part.find("file_id");
      auto data = part.find("file_data"), url = part.find("file_url");
      if (role != Role::kUser || !id || id->is_null() || (data && !data->is_null()) ||
          (url && !url->is_null()))
        return Bad("expected user input_file with file_id", where);
      auto docs = FileDocument(id->string(), memory, charge);
      if (!docs) return std::unexpected(docs.error());
      auto added = AppendDocumentParts(std::move(*docs), parts, memory, charge, "input_file");
      if (!added) return std::unexpected(added.error());
    } else if (ptype == "input_image") {
      if (role != Role::kUser) {
        return Bad(where + ": input_image is only supported in user messages", where + ".type",
                   "unsupported_content_type");
      }
      auto img = ParseInputImage(part, where, memory, charge);
      if (!img) return std::unexpected(std::move(img.error()));
      parts.emplace_back(std::move(*img));
      for (std::size_t k = 0; k < part.size(); ++k) {
        const std::string_view key = part.key(k);
        if (key != "type" && key != "image_url" && key != "file_id" && key != "detail") {
          ignored.Add("input[].content[].", key);
        }
      }
    } else {
      return Bad(std::format("{}.type '{}' is not supported", where, ptype), where + ".type",
                 "unsupported_content_type");
    }
  }
  return chat::Content(std::move(parts));
}

std::expected<std::shared_ptr<const ToolOptions>, Error> ParseResponsesTools(
    const json::Value& root, Ignored& ignored, RequestMemory* memory, MemoryCharge& charge) {
  auto tools = root.find("tools");
  auto tool_choice = root.find("tool_choice");
  auto parallel = root.find("parallel_tool_calls");
  const bool has_tools = tools && !tools->is_null();
  const bool has_choice = tool_choice && !tool_choice->is_null();
  const bool has_parallel = parallel && !parallel->is_null();
  if (!has_tools && !has_choice && !has_parallel) {
    return std::shared_ptr<const ToolOptions>();
  }

  std::vector<chat::ToolDefinition> definitions;
  if (has_tools) {
    if (!tools->is_array()) {
      return Bad("tools must be an array", "tools");
    }
    const auto parse_function_tool = [&](const json::Value& item,
                                         const std::string& where) -> std::expected<void, Error> {
      // Responses API uses flat function fields; also accept nested `function` if provided.
      json::Value fn = item;
      if (auto nested = item.find("function"); nested && nested->is_object()) {
        fn = *nested;
      }
      auto name = fn.find("name");
      if (!name || !name->is_string() || name->string().empty()) {
        return Bad(where + ".name must be a nonempty string", "tools");
      }
      chat::ToolDefinition def;
      def.name = std::string(name->string());
      for (std::size_t k = 0; k < fn.size(); ++k) {
        const std::string_view key = fn.key(k);
        const json::Value val = fn.member(k);
        if (key == "type" || key == "name") continue;
        if (key == "description") {
          if (!val.is_null()) {
            if (!val.is_string()) return Bad(where + ".description must be a string", "tools");
            def.description = std::string(val.string());
          }
        } else if (key == "parameters") {
          if (!val.is_null()) {
            if (!val.is_object()) return Bad(where + ".parameters must be an object", "tools");
            def.parameters_json.clear();
            json::AppendValue(val, def.parameters_json);
          }
        } else if (key == "strict") {
          if (!val.is_null()) {
            if (!val.is_bool()) return Bad(where + ".strict must be a boolean", "tools");
            def.strict = val.boolean();
          }
        } else {
          ignored.Add("tools[].", key);
        }
      }
      if (def.strict && !def.parameters_json.empty()) {
        auto validated = grammar::ValidateJsonSchema(def.parameters_json);
        if (!validated) {
          return Bad(std::format("{}.parameters: {}", where, validated.error().message), "tools",
                     "unsupported_schema");
        }
        def.parameters_json = std::move(validated->canonical_json);
      }
      // Build function_json for chat template rendering.
      def.function_json = "{\"name\":";
      json::AppendQuoted(def.name, def.function_json);
      if (!def.description.empty()) {
        def.function_json += ",\"description\":";
        json::AppendQuoted(def.description, def.function_json);
      }
      if (!def.parameters_json.empty()) {
        def.function_json += ",\"parameters\":";
        def.function_json += def.parameters_json;
      }
      if (def.strict) {
        def.function_json += ",\"strict\":true";
      }
      def.function_json += '}';
      const std::uint64_t def_bytes = def.name.capacity() + def.description.capacity() +
                                      def.parameters_json.capacity() + def.function_json.capacity();
      if (memory != nullptr && !charge.Add(*memory, def_bytes)) {
        return std::unexpected(MemoryRefusal(*memory, def_bytes, "responses tool definitions"));
      }
      definitions.push_back(std::move(def));
      return {};
    };

    std::size_t total_defs = 0;
    for (std::size_t i = 0; i < tools->size(); ++i) {
      const json::Value item = tools->at(i);
      if (!item.is_object()) continue;
      auto type = item.find("type");
      if (!type || !type->is_string()) continue;
      const std::string_view ttype = type->string();
      if (ttype == "function") {
        ++total_defs;
      } else if (ttype == "namespace") {
        if (auto ns_tools = item.find("tools"); ns_tools && ns_tools->is_array()) {
          total_defs += ns_tools->size();
        }
      }
    }
    const std::uint64_t vec_bytes = total_defs * sizeof(chat::ToolDefinition);
    if (memory != nullptr && !charge.Add(*memory, vec_bytes)) {
      return std::unexpected(MemoryRefusal(*memory, vec_bytes, "responses tool definitions"));
    }
    definitions.reserve(total_defs);
    for (std::size_t i = 0; i < tools->size(); ++i) {
      const json::Value item = tools->at(i);
      const std::string where = std::format("tools[{}]", i);
      if (!item.is_object()) {
        return Bad(where + " must be an object", "tools");
      }
      auto type = item.find("type");
      if (!type || !type->is_string()) {
        return Bad(where + ".type must be a string", "tools");
      }
      const std::string_view ttype = type->string();
      if (ttype == "function") {
        if (auto ok = parse_function_tool(item, where); !ok) {
          return std::unexpected(std::move(ok.error()));
        }
      } else if (ttype == "namespace") {
        auto ns_name = item.find("name");
        if (!ns_name || !ns_name->is_string() || ns_name->string().empty()) {
          return Bad(where + ".name must be a nonempty string", "tools");
        }
        if (auto ns_desc = item.find("description"); ns_desc && !ns_desc->is_null()) {
          if (!ns_desc->is_string()) {
            return Bad(where + ".description must be a string", "tools");
          }
        }
        auto ns_tools = item.find("tools");
        if (!ns_tools || !ns_tools->is_array()) {
          return Bad(where + ".tools must be an array", "tools");
        }
        for (std::size_t k = 0; k < item.size(); ++k) {
          const std::string_view nkey = item.key(k);
          if (nkey != "type" && nkey != "name" && nkey != "description" && nkey != "tools") {
            ignored.Add("tools[].", nkey);
          }
        }
        for (std::size_t j = 0; j < ns_tools->size(); ++j) {
          const json::Value sub = ns_tools->at(j);
          const std::string sub_where = std::format("{}.tools[{}]", where, j);
          if (!sub.is_object()) {
            return Bad(sub_where + " must be an object", "tools");
          }
          auto sub_type = sub.find("type");
          if (!sub_type || !sub_type->is_string()) {
            return Bad(sub_where + ".type must be a string", "tools");
          }
          if (sub_type->string() != "function") {
            return Bad(std::format("{}.type '{}' is not supported inside namespace; only function "
                                   "tools are supported",
                                   sub_where, sub_type->string()),
                       "tools", "unsupported_tool_type");
          }
          if (auto ok = parse_function_tool(sub, sub_where); !ok) {
            return std::unexpected(std::move(ok.error()));
          }
        }
      } else if (ttype == "web_search") {
        // Server-side built-in search tool (e.g. Codex includes it by default); degrade
        // gracefully by recording it in ignored rather than failing the whole request.
        ignored.Add("tools.", "web_search");
      } else {
        return Bad(std::format("{}.type '{}' is not supported; only function and namespace tools "
                               "are supported",
                               where, ttype),
                   "tools", "unsupported_tool_type");
      }
    }
  }

  chat::ToolChoice choice{
      definitions.empty() ? chat::ToolChoiceKind::kNone : chat::ToolChoiceKind::kAuto, {}};
  if (has_choice) {
    if (tool_choice->is_string()) {
      const std::string_view s = tool_choice->string();
      if (s == "auto") {
        choice.kind = chat::ToolChoiceKind::kAuto;
      } else if (s == "none") {
        choice.kind = chat::ToolChoiceKind::kNone;
      } else if (s == "required") {
        choice.kind = chat::ToolChoiceKind::kRequired;
      } else {
        return Bad("tool_choice must be auto, none, required or a named function", "tool_choice");
      }
    } else if (tool_choice->is_object()) {
      auto type = tool_choice->find("type");
      if (!type || !type->is_string() || type->string() != "function") {
        return Bad("tool_choice must select a function", "tool_choice");
      }
      auto name = tool_choice->find("name");
      if ((!name || !name->is_string()) && tool_choice->find("function") &&
          tool_choice->find("function")->is_object()) {
        name = tool_choice->find("function")->find("name");
      }
      if (!name || !name->is_string() || name->string().empty()) {
        return Bad("tool_choice with type 'function' requires a nonempty name", "tool_choice");
      }
      choice = chat::ToolChoice{chat::ToolChoiceKind::kNamed, std::string(name->string())};
    } else {
      return Bad("tool_choice must be a string or an object", "tool_choice");
    }
  }
  if (definitions.empty() && choice.kind == chat::ToolChoiceKind::kAuto) {
    choice.kind = chat::ToolChoiceKind::kNone;
  }
  if (has_parallel && !parallel->is_bool()) {
    return Bad("parallel_tool_calls must be a boolean", "parallel_tool_calls");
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
  auto req = chat::ToolRequest::Create(definitions, std::move(choice),
                                       !has_parallel || parallel->boolean(), limits);
  if (!req) {
    return Bad(req.error(), has_tools ? "tools" : "tool_choice");
  }
  return std::make_shared<const ToolOptions>(ToolOptions{std::move(*req), std::move(owned)});
}

std::expected<std::optional<StructuredOutputSpec>, Error> ParseTextFormat(
    const json::Value& text_obj, Ignored& ignored) {
  if (!text_obj.is_object()) {
    return Bad("text must be an object", "text");
  }
  std::optional<StructuredOutputSpec> spec;
  for (std::size_t i = 0; i < text_obj.size(); ++i) {
    const std::string_view key = text_obj.key(i);
    const json::Value val = text_obj.member(i);
    if (key != "format") {
      ignored.Add("text.", key);
      continue;
    }
    if (val.is_null()) continue;
    if (!val.is_object()) {
      return Bad("text.format must be an object", "text.format");
    }
    auto type = val.find("type");
    if (!type || !type->is_string()) {
      return Bad("text.format.type must be a string", "text.format");
    }
    const std::string_view ftype = type->string();
    for (auto field : {"regex", "choice", "grammar", "schema", "json", "json_object"}) {
      auto member = val.find(field);
      if (member && !member->is_null() && field != (ftype == "json_schema" ? "schema" : ftype))
        return Bad("conflicting constraints", "text.format");
    }
    if (ftype == "text") {
      spec.reset();
    } else if (ftype == "regex" || ftype == "choice" || ftype == "grammar") {
      auto field = val.find(ftype);
      if (!field) return Bad("missing constraint", "text.format");
      auto parsed = detail::ParseConstraint(ftype, *field);
      if (!parsed) return Bad(parsed.error().message, "text.format");
      spec = std::move(*parsed);
    } else if (ftype == "json_object") {
      spec = StructuredOutputSpec{.kind = ResponseFormatKind::kJsonObject};
    } else if (ftype == "json_schema") {
      auto schema = val.find("schema");
      if (!schema || !schema->is_object()) {
        return Bad("text.format.schema must be a JSON Schema object", "text.format");
      }
      std::string schema_name;
      if (auto n = val.find("name"); n && !n->is_null()) {
        if (!n->is_string() || n->string().empty()) {
          return Bad("text.format.name must be a nonempty string", "text.format");
        }
        schema_name = std::string(n->string());
      }
      bool strict = true;
      if (auto s = val.find("strict"); s && !s->is_null()) {
        if (!s->is_bool()) {
          return Bad("text.format.strict must be a boolean", "text.format");
        }
        strict = s->boolean();
      }
      std::string raw_schema;
      json::AppendValue(*schema, raw_schema);
      auto validated = grammar::ValidateJsonSchema(raw_schema);
      if (!validated) {
        return Bad(std::format("text.format.schema: {}", validated.error().message), "text.format",
                   "unsupported_schema");
      }
      spec = StructuredOutputSpec{.kind = ResponseFormatKind::kJsonSchema,
                                  .schema_name = std::move(schema_name),
                                  .canonical_schema_json = std::move(validated->canonical_json),
                                  .strict = strict};
    } else {
      return Bad(std::format("text.format.type '{}' is not supported", ftype), "text.format");
    }
  }
  return spec;
}

}  // namespace

std::expected<ChatRequest, Error> ParseResponsesRequest(std::string_view body,
                                                        RequestMemory* memory,
                                                        std::string_view principal_scope,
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

  ChatRequest request;
  Ignored ignored(request.ignored);
  bool has_model = false;
  bool has_input = false;
  std::optional<std::string> instructions;
  std::vector<Message> conv_messages;
  std::vector<PendingReasoningCheck> reasoning_checks;
  std::optional<std::string> pending_reasoning;

  const auto attach_tool_call = [&](chat::ToolUsePart call) {
    if (!conv_messages.empty() && conv_messages.back().role == Role::kAssistant) {
      if (auto* existing_parts = conv_messages.back().content.mutable_parts()) {
        existing_parts->emplace_back(std::move(call));
      } else {
        std::vector<chat::MessagePart> parts;
        if (auto* txt = conv_messages.back().content.mutable_text();
            txt && *txt && !(*txt)->empty()) {
          parts.emplace_back(chat::TextPart{.text = std::move(**txt)});
        }
        parts.emplace_back(std::move(call));
        conv_messages.back().content = chat::Content(std::move(parts));
      }
      if (pending_reasoning) {
        if (!conv_messages.back().reasoning) {
          conv_messages.back().reasoning = std::move(pending_reasoning);
        } else {
          *conv_messages.back().reasoning += *pending_reasoning;
        }
        pending_reasoning.reset();
      }
      return;
    }
    std::vector<chat::MessagePart> parts;
    parts.emplace_back(std::move(call));
    conv_messages.push_back(Message{.role = Role::kAssistant,
                                    .content = chat::Content(std::move(parts)),
                                    .reasoning = std::move(pending_reasoning)});
    pending_reasoning.reset();
  };

  for (std::size_t k = 0; k < root.size(); ++k) {
    const std::string_view key = root.key(k);
    const json::Value v = root.member(k);
    const std::string name(key);

    if (key == "store") {
      if (v.is_null()) continue;
      if (!v.is_bool() || v.boolean()) {
        return Bad("store must be false: this runtime operates statelessly and stores no responses",
                   "store", "unsupported_parameter");
      }
    } else if (key == "previous_response_id") {
      if (!v.is_null()) {
        return Bad(
            "previous_response_id is not supported: this runtime operates statelessly; "
            "send full conversation history in input",
            "previous_response_id", "unsupported_parameter");
      }
    } else if (key == "conversation") {
      if (!v.is_null()) {
        return Bad(
            "conversation is not supported: this runtime operates statelessly; "
            "send full conversation history in input",
            "conversation", "unsupported_parameter");
      }
    } else if (key == "background") {
      if (!v.is_null() && (!v.is_bool() || v.boolean())) {
        return Bad("background must be false: background jobs are not supported", "background",
                   "unsupported_parameter");
      }
    } else if (key == "truncation") {
      if (!v.is_null()) {
        if (!v.is_string() || v.string() != "disabled") {
          return Bad("truncation must be 'disabled'", "truncation", "unsupported_parameter");
        }
      }
    } else if (key == "model") {
      if (!v.is_string() || v.string().empty() || !ModelNameFits(v.string())) {
        return Bad(std::format("model must be a string of 1 to {} bytes", kMaxModelBytes), "model");
      }
      request.model = std::string(v.string());
      has_model = true;
    } else if (key == "instructions") {
      if (!v.is_null()) {
        if (!v.is_string()) {
          return Bad("instructions must be a string", "instructions");
        }
        instructions = std::string(v.string());
      }
    } else if (key == "input") {
      has_input = true;
      if (v.is_string()) {
        conv_messages.push_back(Message{.role = Role::kUser,
                                        .content = chat::Content(std::string(v.string())),
                                        .reasoning = std::nullopt});
      } else if (v.is_array() && v.size() > 0) {
        // Keep parallel results adjacent for tool-call association.
        std::vector<chat::MessagePart> images;
        const auto flush_images = [&]() -> std::expected<void, Error> {
          if (images.empty()) return {};
          if (memory && !charge.Add(*memory, sizeof(Message)))
            return std::unexpected(MemoryRefusal(*memory, sizeof(Message), "tool result images"));
          conv_messages.push_back(Message{.role = Role::kUser,
                                          .content = chat::Content(std::move(images)),
                                          .reasoning = std::nullopt});
          images.clear();
          return {};
        };
        for (std::size_t i = 0; i < v.size(); ++i) {
          const json::Value item = v.at(i);
          const std::string at = std::format("input[{}]", i);
          if (!item.is_object()) {
            return Bad(at + " must be an object", "input");
          }
          std::string_view itype = "message";
          if (auto t = item.find("type"); t && !t->is_null()) {
            if (!t->is_string()) return Bad(at + ".type must be a string", "input");
            itype = t->string();
          }
          if (itype != "function_call_output") {
            if (auto flushed = flush_images(); !flushed) return std::unexpected(flushed.error());
          }
          if (itype == "message") {
            auto role_val = item.find("role");
            if (!role_val || !role_val->is_string()) {
              return Bad(at + ".role must be a string", "input");
            }
            const std::string_view r = role_val->string();
            Role role = Role::kUser;
            if (r == "system" || r == "developer") {
              role = Role::kSystem;
            } else if (r == "user") {
              role = Role::kUser;
            } else if (r == "assistant") {
              role = Role::kAssistant;
            } else {
              return Bad(at + ".role must be system, developer, user or assistant", "input");
            }
            auto content_val = item.find("content");
            if (!content_val) {
              return Bad(at + ".content is required", "input");
            }
            auto content = ParseMessageContent(*content_val, at, role, ignored, memory, charge);
            if (!content) return std::unexpected(std::move(content.error()));
            std::optional<std::string> msg_reasoning;
            if (role == Role::kAssistant && pending_reasoning) {
              msg_reasoning = std::move(pending_reasoning);
            }
            pending_reasoning.reset();
            conv_messages.push_back(Message{.role = role,
                                            .content = std::move(*content),
                                            .reasoning = std::move(msg_reasoning)});
          } else if (itype == "function_call") {
            auto call_id = item.find("call_id");
            auto fn_name = item.find("name");
            auto args = item.find("arguments");
            if (!call_id || !call_id->is_string() || call_id->string().empty()) {
              return Bad(at + ".call_id must be a nonempty string", "input");
            }
            if (!fn_name || !fn_name->is_string() || fn_name->string().empty()) {
              return Bad(at + ".name must be a nonempty string", "input");
            }
            if (!args || !args->is_string()) {
              return Bad(at + ".arguments must be a JSON string", "input");
            }
            const std::size_t args_size = args->string().size();
            auto parsed_args = json::Parse(args->string(), {.max_bytes = args_size,
                                                            .max_depth = kMaxJsonDepth,
                                                            .max_values = args_size + 1,
                                                            .max_string_bytes = args_size + 1});
            if (!parsed_args || !parsed_args->root().is_object()) {
              return Bad(at + ".arguments must encode a JSON object", "input");
            }
            attach_tool_call(chat::ToolUsePart{.id = std::string(call_id->string()),
                                               .name = std::string(fn_name->string()),
                                               .input_json = std::string(args->string())});
          } else if (itype == "function_call_output") {
            auto call_id = item.find("call_id");
            auto output = item.find("output");
            if (!call_id || !call_id->is_string() || call_id->string().empty()) {
              return Bad(at + ".call_id must be a nonempty string", "input");
            }
            if (!output) {
              return Bad(at + ".output is required", "input");
            }
            std::string out_text;
            if (output->is_string()) {
              out_text = std::string(output->string());
            } else if (output->is_array()) {
              for (std::size_t j = 0; j < output->size(); ++j) {
                const json::Value p = output->at(j);
                if (p.is_object()) {
                  if (auto type = p.find("type"); type) {
                    const auto where = std::format("{}.output[{}]", at, j);
                    if (!type->is_string()) return Bad(where + ".type must be a string", "input");
                    if (type->string() == "input_image") {
                      if (memory && !charge.Add(*memory, 2 * sizeof(chat::MessagePart)))
                        return std::unexpected(
                            MemoryRefusal(*memory, 2 * sizeof(chat::MessagePart), "tool images"));
                      auto image = ParseInputImage(p, where, memory, charge);
                      if (!image) return std::unexpected(std::move(image.error()));
                      images.emplace_back(std::move(*image));
                      continue;
                    }
                    if (type->string() != "input_text" && type->string() != "text" &&
                        type->string() != "output_text")
                      return Bad(where + ".type is unsupported", "input");
                  }
                }
                auto pt = p.is_object() ? p.find("text") : std::nullopt;
                if (!pt || !pt->is_string()) {
                  return Bad(std::format("{}.output[{}] must be a text object", at, j), "input");
                }
                out_text += pt->string();
              }
            } else {
              return Bad(at + ".output must be a string or an array of text or image objects",
                         "input");
            }
            pending_reasoning.reset();
            conv_messages.push_back(Message{
                .role = Role::kTool,
                .content = chat::Content(std::vector<chat::MessagePart>{chat::ToolResultPart{
                    .tool_use_id = std::string(call_id->string()), .text = std::move(out_text)}}),
                .reasoning = std::nullopt});
          } else if (itype == "reasoning") {
            std::string rtext;
            if (auto summary = item.find("summary"); summary && summary->is_array()) {
              for (std::size_t j = 0; j < summary->size(); ++j) {
                const json::Value s = summary->at(j);
                if (s.is_object()) {
                  if (auto tx = s.find("text"); tx && tx->is_string()) {
                    rtext += tx->string();
                  }
                }
              }
            }
            if (auto content = item.find("content"); content && content->is_array()) {
              for (std::size_t j = 0; j < content->size(); ++j) {
                const json::Value c = content->at(j);
                if (c.is_object()) {
                  if (auto tx = c.find("text"); tx && tx->is_string()) {
                    rtext += tx->string();
                  }
                }
              }
            }
            if (auto tx = item.find("text"); tx && tx->is_string()) {
              rtext += tx->string();
            }
            std::string sig;
            if (auto s = item.find("signature"); s && !s->is_null()) {
              if (!s->is_string()) return Bad(at + ".signature must be a string", "input");
              sig = std::string(s->string());
            } else if (auto enc = item.find("encrypted_content"); enc && !enc->is_null()) {
              if (!enc->is_string()) {
                return Bad(at + ".encrypted_content must be a string", "input");
              }
              sig = std::string(enc->string());
            }
            if (!sig.empty()) {
              reasoning_checks.push_back(
                  PendingReasoningCheck{.text = rtext, .signature = std::move(sig)});
            }
            if (!rtext.empty()) {
              if (!pending_reasoning) {
                pending_reasoning = std::move(rtext);
              } else {
                *pending_reasoning += rtext;
              }
            }
          } else {
            return Bad(std::format("{}.type '{}' is not supported", at, itype), "input",
                       "unsupported_input_type");
          }
        }
        if (auto flushed = flush_images(); !flushed) return std::unexpected(flushed.error());
      } else {
        return Bad("input must be a string or a nonempty array of items", "input");
      }
    } else if (key == "max_output_tokens") {
      if (!v.is_null()) {
        auto n = ParseMaxTokens(v, key, 1);
        if (!n) return std::unexpected(n.error());
        request.max_tokens = *n;
      }
    } else if (detail::ModifierField(key)) {
      auto result = detail::ParseModifier(request, key, v);
      if (!result) return std::unexpected(result.error());
    } else if (key == "structured_outputs" && !v.is_null()) {
      if (!v.is_object()) return Bad("invalid structured outputs", name);
      for (std::size_t i = 0; i < v.size(); ++i) {
        if (v.member(i).is_null()) continue;
        const auto kind = v.key(i);
        if (request.structured_output || (kind != "regex" && kind != "choice" && kind != "grammar"))
          return Bad("invalid or conflicting structured outputs", name);
        auto parsed = detail::ParseConstraint(kind, v.member(i));
        if (!parsed) return std::unexpected(parsed.error());
        request.structured_output = std::move(*parsed);
      }
    } else if (key == "temperature") {
      if (!v.is_null()) {
        const std::optional<double> t = v.is_number() ? v.float64() : std::nullopt;
        if (!t || !std::isfinite(*t) || *t < 0 || *t > kMaxTemperature) {
          return Bad(std::format("temperature must be a number from 0 to {}", kMaxTemperature),
                     name);
        }
        request.temperature = *t;
        request.sent |= ChatRequest::kSentTemperature;
      }
    } else if (key == "top_p") {
      if (!v.is_null()) {
        const std::optional<double> p = v.is_number() ? v.float64() : std::nullopt;
        if (!p || !std::isfinite(*p) || *p <= 0 || *p > 1 || static_cast<float>(*p) <= 0.0F) {
          return Bad("top_p must be a number greater than 0 and at most 1", name);
        }
        request.top_p = *p;
        request.sent |= ChatRequest::kSentTopP;
      }
    } else if (key == "reasoning") {
      if (!v.is_null()) {
        if (!v.is_object()) {
          return Bad("reasoning must be an object", "reasoning");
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
          } else if (rkey == "summary") {
            if (!rval.is_string() || (rval.string() != "auto" && rval.string() != "concise" &&
                                      rval.string() != "detailed")) {
              return Bad("reasoning.summary must be auto, concise, or detailed",
                         "reasoning.summary");
            }
            request.reasoning_summary = std::string(rval.string());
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
          } else {
            ignored.Add("reasoning.", rkey);
          }
        }
      }
    } else if (key == "text") {
      if (!v.is_null()) {
        auto fmt = ParseTextFormat(v, ignored);
        if (!fmt) return std::unexpected(std::move(fmt.error()));
        if (*fmt && request.structured_output) return Bad("conflicting structured outputs", name);
        if (*fmt) request.structured_output = std::move(*fmt);
      }
    } else if (key == "stream") {
      if (!v.is_null()) {
        if (!v.is_bool()) return Bad("stream must be a boolean", "stream");
        request.stream = v.boolean();
      }
    } else if (key == "metadata" || key == "client_metadata") {
      if (!v.is_null() && !v.is_object()) {
        return Bad(std::format("{} must be an object", key), name);
      }
    } else if (key == "service_tier") {
      if (!v.is_null()) {
        const auto tier = v.is_string() ? ParseServiceTier(v.string()) : std::nullopt;
        if (!tier)
          return Bad("service_tier must be auto, default, flex, scale, fast or priority", name);
        request.tier_requested = true;
        request.tier = *tier;
      }
    } else if (key == "user" || key == "safety_identifier" || key == "prompt_cache_key") {
      if (!v.is_null() && !v.is_string()) {
        return Bad(std::format("{} must be a string", key), name);
      }
    } else if (key == "include") {
      if (!v.is_null() && !v.is_array()) {
        return Bad("include must be an array", "include");
      }
    } else if (key == "tools" || key == "tool_choice" || key == "parallel_tool_calls") {
      // Handled together after the loop.
    } else {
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
  if (!has_input || conv_messages.empty()) {
    return Bad("input is required", "input");
  }

  // Verify any signed reasoning input items against (principal_scope, model).
  const std::string conv_scope =
      MakeConversationScope(resolve ? resolve(request.model) : request.model);
  const ReasoningSigContext sig_ctx{.principal_scope = principal_scope,
                                    .conversation_scope = conv_scope};
  for (const auto& check : reasoning_checks) {
    if (!VerifyReasoningBlock(sig_ctx, check.text, check.signature)) {
      return Bad("reasoning block signature is invalid or bound to a different conversation",
                 "input", "invalid_reasoning_signature");
    }
  }

  if (conv_messages.back().role != Role::kUser && conv_messages.back().role != Role::kTool) {
    return Bad("the last input item must be a user message or a function_call_output", "input");
  }

  request.messages.reserve((instructions ? 1 : 0) + conv_messages.size());
  if (instructions) {
    request.messages.push_back(Message{.role = Role::kSystem,
                                       .content = chat::Content(std::move(*instructions)),
                                       .reasoning = std::nullopt});
  }
  for (auto& m : conv_messages) {
    request.messages.push_back(std::move(m));
  }

  if (request.structured_output.has_value() && request.stop != nullptr) {
    return Bad("stop cannot be combined with structured output constraints", "stop",
               "incompatible_stop_with_structured_output");
  }

  auto tools = ParseResponsesTools(root, ignored, memory, charge);
  if (!tools) return std::unexpected(std::move(tools.error()));
  request.tools = std::move(*tools);

  return request;
}

std::optional<std::size_t> ResponsesJsonBytes(std::string_view id, std::string_view model,
                                              std::string_view content,
                                              std::optional<std::string_view> reasoning,
                                              std::span<const chat::ToolUsePart> calls,
                                              std::optional<std::string_view> reasoning_signature) {
  std::size_t bytes = 1536;
  const auto quoted = [&](std::string_view value) {
    if (__builtin_add_overflow(bytes, std::size_t{2}, &bytes)) return false;
    for (const char ch : value) {
      const auto c = static_cast<unsigned char>(ch);
      const std::size_t width = [&]() -> std::size_t {
        if (c == '"' || c == '\\' || c == '\n' || c == '\r' || c == '\t' || c == '\b' || c == '\f')
          return 2;
        return c < 0x20 ? 6 : 1;
      }();
      if (__builtin_add_overflow(bytes, width, &bytes)) return false;
    }
    return true;
  };
  if (!quoted(id) || !quoted(model) || !quoted(content)) return std::nullopt;
  if (reasoning) {
    // Emitted in both output[] reasoning item (with rs_<id>_<idx>) and reasoning_details[].
    if (!quoted(id) || !quoted(*reasoning) || !quoted(*reasoning)) return std::nullopt;
    if (__builtin_add_overflow(bytes, std::size_t{512}, &bytes)) return std::nullopt;
  }
  if (!content.empty() || calls.empty()) {
    // Message output item id: msg_<id>_<idx>.
    if (!quoted(id) || __builtin_add_overflow(bytes, std::size_t{64}, &bytes)) return std::nullopt;
  }
  if (reasoning_signature) {
    if (!quoted(*reasoning_signature) || !quoted(*reasoning_signature)) return std::nullopt;
  }
  for (const auto& call : calls) {
    if (__builtin_add_overflow(bytes, std::size_t{256}, &bytes) || !quoted(id) ||
        !quoted(call.id) || !quoted(call.name) || !quoted(call.input_json)) {
      return std::nullopt;
    }
  }
  return bytes;
}

std::string ResponsesJson(std::string_view id, std::int64_t created, std::string_view model,
                          std::string_view content, std::optional<std::string_view> reasoning,
                          Finish finish, const Usage& usage,
                          std::span<const chat::ToolUsePart> calls,
                          std::optional<std::string_view> reasoning_signature) {
  const auto bound = ResponsesJsonBytes(id, model, content, reasoning, calls, reasoning_signature);
  if (!bound) {
    base::Check(false, "responses serialization exceeds addressable storage");
    return {};
  }
  const bool incomplete = finish == Finish::kLength;
  const std::string_view status = incomplete ? "incomplete" : "completed";
  std::string out;
  out.reserve(*bound + usage.llmp.size() + 32);
  out = "{\"id\":";
  json::AppendQuoted(id, out);
  out += std::format(R"(,"object":"response","created_at":{},"status":)", created);
  json::AppendQuoted(status, out);
  out += std::format(R"(,"service_tier":"{}")", TierName(usage.tier));
  out += ",\"error\":null,\"incomplete_details\":";
  if (incomplete) {
    out += R"({"reason":"max_output_tokens"})";
  } else {
    out += "null";
  }
  out += ",\"model\":";
  json::AppendQuoted(model, out);
  out += ",\"output\":[";
  bool first_item = true;
  std::size_t item_idx = 0;
  if (reasoning && !reasoning->empty()) {
    const std::string rs_id = std::format("rs_{}_{}", id, item_idx++);
    out += "{\"id\":";
    json::AppendQuoted(rs_id, out);
    out += R"(,"type":"reasoning","status":"completed","summary":[{"type":"summary_text","text":)";
    json::AppendQuoted(*reasoning, out);
    out += "}]";
    if (reasoning_signature && !reasoning_signature->empty()) {
      out += ",\"signature\":";
      json::AppendQuoted(*reasoning_signature, out);
    }
    out += '}';
    first_item = false;
  }
  if (!content.empty() || calls.empty()) {
    if (!first_item) out += ',';
    first_item = false;
    const std::string msg_id = std::format("msg_{}_{}", id, item_idx++);
    out += "{\"id\":";
    json::AppendQuoted(msg_id, out);
    out += R"(,"type":"message","status":)";
    json::AppendQuoted(status, out);
    out += R"(,"role":"assistant","content":[{"type":"output_text","text":)";
    json::AppendQuoted(content, out);
    out += R"(,"annotations":[]}]})";
  }
  for (const auto& call : calls) {
    if (!first_item) out += ',';
    first_item = false;
    const std::string fc_id = std::format("fc_{}_{}", id, item_idx++);
    out += "{\"id\":";
    json::AppendQuoted(fc_id, out);
    out += R"(,"type":"function_call","status":"completed","call_id":)";
    json::AppendQuoted(call.id, out);
    out += ",\"name\":";
    json::AppendQuoted(call.name, out);
    out += ",\"arguments\":";
    json::AppendQuoted(call.input_json, out);
    out += '}';
  }
  out += ']';
  if (reasoning && !reasoning->empty()) {
    out += R"(,"reasoning_details":[{"type":"reasoning.text","text":)";
    json::AppendQuoted(*reasoning, out);
    out += R"(,"format":"unknown","index":0)";
    if (reasoning_signature && !reasoning_signature->empty()) {
      out += ",\"signature\":";
      json::AppendQuoted(*reasoning_signature, out);
    }
    out += "}]";
  }
  const std::uint64_t total_tokens =
      std::uint64_t{usage.prompt_tokens} + std::uint64_t{usage.completion_tokens};
  out +=
      std::format(R"(,"usage":{{"input_tokens":{},"input_tokens_details":{{"cached_tokens":{}}},)"
                  R"("output_tokens":{},"output_tokens_details":{{"reasoning_tokens":{}}},)"
                  R"("total_tokens":{}}})",
                  usage.prompt_tokens, usage.cached_tokens, usage.completion_tokens,
                  usage.reasoning_tokens, total_tokens);
  out += '}';
  AppendLlmp(out, usage.llmp);
  base::Check(out.size() <= *bound + usage.llmp.size() + 32,
              "responses serialization exceeded its paid bound");
  return out;
}

}  // namespace llmp::runtime::api
