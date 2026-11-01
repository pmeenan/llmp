// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/api.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <expected>
#include <format>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "base/check.h"
#include "base/json.h"
#include "chat/media_intake.h"
#include "model/audio_pipeline.h"
#include "model/image_pipeline.h"

namespace llmp::runtime::api {
namespace {

namespace json = base::json;

// One entry of an unordered index of names (a node with its cached hash and a
// bucket, with allocator rounding).
constexpr std::uint64_t kNameIndexEntryBytes = 64;

std::unexpected<Error> Bad(std::string message, std::string param = {}, std::string code = {}) {
  return std::unexpected(Error{.status = 400,
                               .type = "invalid_request_error",
                               .message = std::move(message),
                               .param = std::move(param),
                               .code = std::move(code)});
}

std::string Quoted(std::string_view text) {
  std::string out;
  json::AppendQuoted(text, out);
  return out;
}

}  // namespace

bool PayParser(RequestMemory* memory, MemoryCharge& charge, std::uint64_t bytes) {
  if (memory == nullptr || bytes == 0) {
    return true;
  }
  return charge.Add(*memory, bytes);
}

Error MemoryLimitError(std::string message) {
  return Error{.status = 413,
               .type = "invalid_request_error",
               .message = std::move(message),
               .param = {},
               .code = "request_too_large"};
}

constexpr std::string_view kBase64Alphabet =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string Base64Encode(std::span<const std::uint8_t> data) {
  std::string out;
  out.reserve(((data.size() + 2) / 3) * 4);
  std::size_t i = 0;
  while (i + 2 < data.size()) {
    const std::uint32_t val = (static_cast<std::uint32_t>(data[i]) << 16) |
                              (static_cast<std::uint32_t>(data[i + 1]) << 8) |
                              static_cast<std::uint32_t>(data[i + 2]);
    out.push_back(kBase64Alphabet[(val >> 18) & 0x3F]);
    out.push_back(kBase64Alphabet[(val >> 12) & 0x3F]);
    out.push_back(kBase64Alphabet[(val >> 6) & 0x3F]);
    out.push_back(kBase64Alphabet[val & 0x3F]);
    i += 3;
  }
  if (i + 1 == data.size()) {
    const std::uint32_t val = static_cast<std::uint32_t>(data[i]) << 16;
    out.push_back(kBase64Alphabet[(val >> 18) & 0x3F]);
    out.push_back(kBase64Alphabet[(val >> 12) & 0x3F]);
    out.push_back('=');
    out.push_back('=');
  } else if (i + 2 == data.size()) {
    const std::uint32_t val = (static_cast<std::uint32_t>(data[i]) << 16) |
                              (static_cast<std::uint32_t>(data[i + 1]) << 8);
    out.push_back(kBase64Alphabet[(val >> 18) & 0x3F]);
    out.push_back(kBase64Alphabet[(val >> 12) & 0x3F]);
    out.push_back(kBase64Alphabet[(val >> 6) & 0x3F]);
    out.push_back('=');
  }
  return out;
}

std::optional<std::vector<std::uint8_t>> Base64Decode(std::string_view input) {
  if (input.starts_with("data:")) {
    const auto comma = input.find(',');
    if (comma != std::string_view::npos) {
      input.remove_prefix(comma + 1);
    }
  }
  std::string cleaned;
  cleaned.reserve(input.size());
  for (char ch : input) {
    if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n') {
      cleaned.push_back(ch);
    }
  }
  if (cleaned.empty()) {
    return std::vector<std::uint8_t>{};
  }
  if (cleaned.size() % 4 != 0) {
    return std::nullopt;
  }
  auto b64_val = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };

  std::vector<std::uint8_t> out;
  out.reserve((cleaned.size() / 4) * 3);
  for (std::size_t i = 0; i < cleaned.size(); i += 4) {
    char c0 = cleaned[i];
    char c1 = cleaned[i + 1];
    char c2 = cleaned[i + 2];
    char c3 = cleaned[i + 3];

    int v0 = b64_val(c0);
    int v1 = b64_val(c1);
    if (v0 < 0 || v1 < 0) return std::nullopt;
    if ((c2 == '=' || c3 == '=') && i + 4 != cleaned.size()) return std::nullopt;
    if (c2 == '=' && c3 != '=') return std::nullopt;

    int v2 = c2 == '=' ? 0 : b64_val(c2);
    int v3 = c3 == '=' ? 0 : b64_val(c3);
    if (v2 < 0 || v3 < 0) return std::nullopt;

    out.push_back(static_cast<std::uint8_t>((v0 << 2) | (v1 >> 4)));
    if (c2 != '=') {
      out.push_back(static_cast<std::uint8_t>(((v1 & 0x0F) << 4) | (v2 >> 2)));
      if (c3 != '=') {
        out.push_back(static_cast<std::uint8_t>(((v2 & 0x03) << 6) | v3));
      }
    }
  }
  return out;
}

namespace {

// A number that must equal `value` (a parameter accepted only at the
// value that means "off").
bool NumberIs(const json::Value& v, double value) {
  if (!v.is_number()) {
    return false;
  }
  const std::optional<double> x = v.float64();
  return x && *x == value;
}

// The unknown fields' names a request carries (ChatRequest::ignored).
class Ignored {
 public:
  explicit Ignored(std::vector<std::string>& names) : names_(names) {}

  void Add(std::string_view prefix, std::string_view key) {
    if (names_.size() >= kMaxIgnoredPerRequest) {
      return;
    }
    std::string name(prefix);
    name += key;
    if (name.size() > kMaxIgnoredNameBytes) {
      // Cut at a character: never inside a UTF-8 sequence (the parser
      // checked the key's encoding).
      std::size_t cut = kMaxIgnoredNameBytes;
      while (cut > 0 && (static_cast<unsigned char>(name[cut]) & 0xC0U) == 0x80U) {
        --cut;
      }
      name.resize(cut);
    }
    if (std::ranges::find(names_, name) == names_.end()) {
      names_.push_back(std::move(name));
    }
  }

 private:
  std::vector<std::string>& names_;
};

// A message's content: a string, or owned ordered text parts.
std::expected<chat::Content, Error> Content(const json::Value& content, const std::string& at,
                                            Ignored& ignored, RequestMemory* memory,
                                            MemoryCharge& charge) {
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
    if (type->string() != "text") {
      return Bad(
          std::format("{}.type is {}: this route takes text only", where, Quoted(type->string())),
          where + ".type", "unsupported_content_type");
    }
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
  }
  return chat::Content(std::move(text));
}

// Minimal JSON text that preserves number spellings, including values outside
// machine floating point; iterative (any nesting is safe on any stack).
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

std::expected<Message, Error> ParseMessage(const json::Value& m, std::size_t index,
                                           Ignored& ignored, RequestMemory* memory,
                                           MemoryCharge& charge) {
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
      auto text = Content(v, at, ignored, memory, charge);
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
    } else if (assistant && (key == "tool_calls" || key == "function_call")) {
      // Decode together below, independent of object-member order.
      continue;
    } else if (assistant && ((key == "annotations" && v.is_array()) ||
                             ((key == "refusal" || key == "audio") && v.is_null())))
      continue;
    else if (assistant && key == "refusal")
      return Bad(where + ": send a refusal as content", where);
    else if (assistant && key == "audio")
      return Bad(where + ": audio is not supported by this route", where);
    else
      ignored.Add("messages[].", key);
  }
  if (!assistant && !has_content) return Bad(at + ".content is required", at + ".content");
  if (out.role == Role::kTool) {
    if (const auto* parts = out.content.parts()) {
      for (const auto& part : *parts) result.text += std::get<chat::TextPart>(part).text;
    } else if (out.content.text())
      result.text = *out.content.text();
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
    const std::size_t count = has_modern ? modern->size() : (has_legacy ? 1 : 0);
    if (has_legacy && has_modern && count != 1)
      return Bad(at + " has conflicting tool_calls and function_call", at + ".function_call");
    if (!has_content && count == 0) return Bad(at + ".content is required", at + ".content");
    // Call-only assistant history may omit content. Preserve its absence,
    // exactly as explicit null, while validating every call below.
    null_content = null_content || !has_content;
    const auto* old = out.content.parts();
    const std::size_t text_count =
        old ? old->size() : (!null_content && out.content.text() ? 1 : 0);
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
      auto call =
          ParseCall(has_modern ? modern->at(i) : *legacy, !has_modern, where, ignored, memory);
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
        auto a = json::Parse(call->input_json), b = json::Parse(old_call->input_json);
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
      auto type = v.find("type"), function = v.find("function");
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
      auto type = definition.find("type"), function = definition.find("function");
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
      } else
        ignored.Add(legacy ? "functions[]." : "tools[].function.", key);
    }
    out.push_back(std::move(parsed));
  }
  return out;
}

std::expected<std::shared_ptr<const ToolOptions>, Error> ParseTools(json::Value root,
                                                                    Ignored& ignored,
                                                                    RequestMemory* memory,
                                                                    MemoryCharge& charge) {
  auto tools = root.find("tools"), functions = root.find("functions");
  auto modern_choice = root.find("tool_choice"), legacy_choice = root.find("function_call");
  auto parallel = root.find("parallel_tool_calls");
  const auto present = [](const std::optional<json::Value>& v) { return v && !v->is_null(); };
  if (!present(tools) && !present(functions) && !present(modern_choice) &&
      !present(legacy_choice) && !present(parallel))
    return std::shared_ptr<const ToolOptions>();
  std::vector<chat::ToolDefinition> definitions;
  if (present(tools) || present(functions)) {
    auto parsed = ParseDefinitions(present(tools) ? *tools : *functions, !present(tools), ignored,
                                   memory, charge);
    if (!parsed) return std::unexpected(parsed.error());
    definitions = std::move(*parsed);
  }
  if (present(tools) && present(functions)) {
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
      auto a = json::Parse(definition.parameters_json), b = json::Parse(other->parameters_json);
      if (!a || !b || !SameJson(a->root(), b->root()))
        return Bad("tools and functions conflict", "functions");
    }
  }
  chat::ToolChoice choice{
      definitions.empty() ? chat::ToolChoiceKind::kNone : chat::ToolChoiceKind::kAuto, {}};
  if (present(modern_choice) || present(legacy_choice)) {
    auto parsed = ParseToolChoice(present(modern_choice) ? *modern_choice : *legacy_choice,
                                  !present(modern_choice), ignored);
    if (!parsed) return std::unexpected(parsed.error());
    choice = std::move(*parsed);
  }
  if (present(modern_choice) && present(legacy_choice)) {
    auto parsed = ParseToolChoice(*legacy_choice, true, ignored);
    if (!parsed) return std::unexpected(parsed.error());
    if (choice.kind != parsed->kind || choice.name != parsed->name)
      return Bad("tool_choice and function_call conflict", "function_call");
  }
  // `auto` with nothing declared is no tools, as when nothing is sent (a
  // required or named choice still needs its definitions).
  if (definitions.empty() && choice.kind == chat::ToolChoiceKind::kAuto)
    choice.kind = chat::ToolChoiceKind::kNone;
  if (present(parallel) && !parallel->is_bool())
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
  auto request = chat::ToolRequest::Create(definitions, std::move(choice),
                                           !present(parallel) || parallel->boolean(), limits);
  if (!request)
    return Bad(request.error(),
               present(tools) ? "tools" : (present(functions) ? "functions" : "tool_choice"));
  return std::make_shared<const ToolOptions>(ToolOptions{std::move(*request), std::move(owned)});
}

// The stop strings, as one shared matcher. Any number and length: their
// bytes are the body's, and matching costs a few steps an output byte
// whatever they are (StopMatcher, D-102). The list and the matcher's tables
// are charged to `charge` (the parse's) as they are made.
std::expected<std::shared_ptr<const StopMatcher>, Error> ParseStop(const json::Value& v,
                                                                   RequestMemory* memory,
                                                                   MemoryCharge& charge) {
  std::vector<std::string_view> stops;
  const auto one = [&](const json::Value& s, const std::string& where) -> std::optional<Error> {
    if (!s.is_string()) {
      return Bad(where + " must be a string", where).error();
    }
    if (s.string().empty()) {
      return Bad(where + " must not be empty", where).error();
    }
    stops.push_back(s.string());  // the document's, which outlives the build
    return std::nullopt;
  };
  if (v.is_string()) {
    if (auto e = one(v, "stop")) {
      return std::unexpected(*e);
    }
  } else if (!v.is_array()) {
    return Bad("stop must be a string or an array of strings", "stop");
  } else {
    if (memory != nullptr && !charge.Add(*memory, v.size() * sizeof(std::string_view))) {
      return std::unexpected(MemoryRefusal(*memory, v.size() * sizeof(std::string_view), "stop"));
    }
    stops.reserve(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
      if (auto e = one(v.at(i), std::format("stop[{}]", i))) {
        return std::unexpected(*e);
      }
    }
  }
  if (stops.empty()) {
    return std::shared_ptr<const StopMatcher>();
  }
  // Its tables charged as they grow: a node a distinct prefix, so a
  // million copies of one stop string cost what one does.
  auto built = StopMatcher::Build(stops, memory, &charge);
  if (!built) {
    // What the request needed by then: more than the pool can never fit.
    return std::unexpected(MemoryRefusal(*memory, charge.bytes() + built.error(), "stop"));
  }
  return std::make_shared<const StopMatcher>(std::move(*built));
}

std::expected<std::uint32_t, Error> ParseMaxTokens(const json::Value& v, std::string_view name,
                                                   std::int64_t least = 1) {
  const std::optional<std::int64_t> n = v.int64();
  if (!v.is_integer() || !n || *n < least || std::cmp_greater(*n, kMaxTokensCeiling)) {
    return Bad(std::format("{} must be an integer from {} to {}", name, least, kMaxTokensCeiling),
               std::string(name));
  }
  return static_cast<std::uint32_t>(*n);
}

// The fields this route knows, whose null means their default.
constexpr std::array<std::string_view, 31> kKnown = {"max_tokens",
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
                                                     "logit_bias",
                                                     "modalities",
                                                     "audio",
                                                     "user",
                                                     "safety_identifier",
                                                     "prompt_cache_key",
                                                     "metadata",
                                                     "service_tier",
                                                     "parallel_tool_calls",
                                                     "store"};

std::expected<ChatRequest, Error> ParseRequest(std::string_view body, CompletionRequest* literal,
                                               RequestMemory* memory) {
  // The server bounds the body's bytes (its max_body, from memory). Every
  // value takes at least a byte, so a body's own size bounds its values and
  // strings: a token-ID prompt is one value a token. The parser's 32-bit
  // offsets bound a body (config::kMaxBodyCeiling); depth is its stack's.
  // The working set is charged before parsing: the document's tables and
  // strings, and the request built from them (its strings are the body's
  // at most; a prompt ID, four bytes, takes at least two of the body's).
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
  bool has_messages = false;
  bool has_prompt = false;
  std::optional<std::uint32_t> max_tokens;
  std::optional<std::uint32_t> max_completion_tokens;
  for (std::size_t k = 0; k < root.size(); ++k) {
    const std::string_view key = root.key(k);
    const json::Value v = root.member(k);
    const std::string name(key);
    if (key == "transforms" || key == "plugins") {
      // OpenRouter's, refused at the wire whatever their value (D-046).
      return Bad(std::format("{} is not supported: this is not a routing service", key), name);
    }
    if (key == "model") {
      if (!v.is_string() || v.string().empty() || v.string().size() > kMaxModelBytes) {
        return Bad(std::format("model must be a string of 1 to {} bytes", kMaxModelBytes), "model");
      }
      request.model = std::string(v.string());
      has_model = true;
    } else if (literal != nullptr && key == "prompt") {
      has_prompt = true;
      if (v.is_string()) {
        literal->prompt = std::string(v.string());  // its bytes are the body's
      } else if (v.is_array() && v.size() > 0) {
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
        return Bad("suffix insertion is not supported", name);
      }
    } else if (literal != nullptr && (key == "truncate_prompt_tokens" || key == "prompt_embeds" ||
                                      key == "allowed_token_ids" || key == "logprob_token_ids")) {
      if (!v.is_null()) {
        return Bad(
            name + " is not supported; no prompt truncation or distribution restriction is applied",
            name);
      }
    } else if (literal != nullptr && (key == "ignore_eos" || key == "use_beam_search")) {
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
      for (std::size_t i = 0; i < v.size(); ++i) {
        auto m = ParseMessage(v.at(i), i, ignored, memory, charge);
        if (!m) {
          return std::unexpected(m.error());
        }
        request.messages.push_back(std::move(*m));
      }
      has_messages = true;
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
      // The sampler takes a float: a value that rounds to 0 there would be
      // refused mid-generation, a node failure, so it is refused here.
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
      if (!NumberIs(v, 1)) {
        return Bad("n must be 1: this route returns one choice", name);
      }
    } else if (key == "presence_penalty" || key == "frequency_penalty") {
      if (!NumberIs(v, 0)) {
        return Bad(std::format("{} is not supported by this route yet; only 0 is accepted", key),
                   name);
      }
    } else if (key == "repetition_penalty") {
      if (!NumberIs(v, 1)) {
        return Bad("repetition_penalty is not supported by this route yet; only 1 is accepted",
                   name);
      }
    } else if (key == "logprobs") {
      if (!v.is_bool() || v.boolean()) {
        return Bad("logprobs are not supported by this route yet", name);
      }
    } else if (key == "top_logprobs") {
      if (!NumberIs(v, 0)) {
        return Bad("logprobs are not supported by this route yet", name);
      }
    } else if (key == "tools" || key == "functions" || key == "tool_choice" ||
               key == "function_call") {
      // Normalize the related modern and legacy fields together after parsing.
    } else if (key == "response_format") {
      auto type = v.is_object() && v.size() == 1 ? v.find("type") : std::nullopt;
      if (!type || !type->is_string() || type->string() != "text") {
        return Bad(
            "response_format must be {\"type\": \"text\"}: structured output is not "
            "supported by this route yet",
            name);
      }
    } else if (key == "logit_bias") {
      if (!v.is_object() || v.size() != 0) {
        return Bad("logit_bias is not supported by this route yet", name);
      }
    } else if (key == "modalities") {
      if (!v.is_array() || v.size() != 1 || !v.at(0).is_string() || v.at(0).string() != "text") {
        return Bad("modalities must be [\"text\"]", name);
      }
    } else if (key == "audio") {
      return Bad("audio output is not supported by this route", name);
    } else if (key == "user" || key == "safety_identifier" || key == "prompt_cache_key" ||
               key == "service_tier") {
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
    }
  }
  if (!has_model) {
    return Bad("model is required", "model");
  }
  if (literal != nullptr && !has_prompt) {
    return Bad("prompt is required", "prompt");
  }
  if (literal == nullptr && !has_messages) {
    return Bad("messages is required", "messages");
  }
  if (max_tokens && max_completion_tokens && *max_tokens != *max_completion_tokens) {
    return Bad("max_tokens and max_completion_tokens differ; give one", "max_completion_tokens");
  }
  request.max_tokens = max_completion_tokens ? max_completion_tokens : max_tokens;
  if (literal == nullptr && request.messages.back().role != Role::kUser &&
      request.messages.back().role != Role::kTool) {
    return Bad("the last message must be the user's or a tool result", "messages");
  }
  auto tools = ParseTools(root, ignored, memory, charge);
  if (!tools) return std::unexpected(tools.error());
  request.tools = std::move(*tools);
  if (literal != nullptr && request.tools &&
      request.tools->request.choice().kind != chat::ToolChoiceKind::kNone)
    return Bad("tools are not supported by the literal completions route", "tools");
  return request;
}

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

std::expected<std::shared_ptr<const ToolOptions>, Error> ParseAnthropicTools(
    const json::Value& root, Ignored& ignored, RequestMemory* memory, MemoryCharge& charge) {
  (void)charge;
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
      chat::ToolDefinition def;
      def.name = std::string(name->string());
      auto desc = item.find("description");
      if (desc && desc->is_string()) {
        def.description = std::string(desc->string());
      }
      def.parameters_json.clear();
      AppendJson(*schema, def.parameters_json);

      def.function_json = "{\"name\":";
      json::AppendQuoted(def.name, def.function_json);
      if (!def.description.empty()) {
        def.function_json += ",\"description\":";
        json::AppendQuoted(def.description, def.function_json);
      }
      def.function_json += ",\"parameters\":";
      def.function_json += def.parameters_json;
      def.function_json += "}";

      for (std::size_t k = 0; k < item.size(); ++k) {
        const std::string_view kkey = item.key(k);
        if (kkey != "name" && kkey != "type" && kkey != "description" && kkey != "input_schema" &&
            kkey != "cache_control") {
          ignored.Add("tools[].", kkey);
        }
      }
      definitions.push_back(std::move(def));
    }
  }

  chat::ToolChoice choice{.kind = chat::ToolChoiceKind::kAuto, .name = {}};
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

}  // namespace

Error MemoryRefusal(const RequestMemory& memory, std::uint64_t bytes, std::string_view what) {
  if (bytes > memory.capacity()) {
    return Error{
        .status = 413,
        .type = "invalid_request_error",
        .message = std::format("{} needs {} bytes of request memory, more than the node's {} "
                               "([client] request_memory_bytes)",
                               what, bytes, memory.capacity()),
        .param = {},
        .code = "request_too_large"};
  }
  return Error{
      .status = 503,
      .type = "server_error",
      .message = std::format("{} needs {} bytes of request memory, which other requests hold now "
                             "({} of {}; [client] request_memory_bytes); retry",
                             what, bytes, memory.used(), memory.capacity()),
      .param = {},
      .code = "request_memory_busy"};
}

std::uint64_t RequestBytes(const ChatRequest& request) {
  // ToolOptions owns its separate prepaid charge across all request copies.
  std::uint64_t bytes = sizeof(ChatRequest) + request.model.capacity();
  bytes += request.messages.capacity() * sizeof(Message);
  for (const Message& m : request.messages) {
    bytes += m.content.StorageBytes() + (m.reasoning ? m.reasoning->capacity() : 0);
  }
  if (request.reasoning_effort) {
    bytes += request.reasoning_effort->capacity();
  }
  bytes += request.ignored.capacity() * sizeof(std::string);
  for (const std::string& name : request.ignored) {
    bytes += name.capacity();
  }
  if (request.stop) {
    bytes += request.stop->bytes();
  }
  return bytes;
}

std::expected<std::shared_ptr<const PromptTokens>, Error> PromptTokens::Hold(
    std::vector<std::int32_t> tokens, RequestMemory& memory) {
  auto held = std::make_shared<PromptTokens>();
  const std::uint64_t bytes = sizeof(PromptTokens) + tokens.capacity() * sizeof(std::int32_t);
  if (!held->charge_.Add(memory, bytes)) {
    return std::unexpected(MemoryRefusal(memory, bytes, "the prepared prompt tokens"));
  }
  held->tokens_ = std::move(tokens);
  return held;
}

std::uint64_t RequestBytes(const CompletionRequest& request) {
  return RequestBytes(request.options) + (sizeof(CompletionRequest) - sizeof(ChatRequest)) +
         (request.prompt ? request.prompt->capacity() : 0) +
         (request.token_ids.capacity() * sizeof(std::int32_t));
}

std::uint64_t RequestBytes(const SystemOneRequest& request) {
  std::uint64_t bytes =
      sizeof(SystemOneRequest) + request.model.capacity() + request.state.capacity();
  bytes += request.questions.capacity() * sizeof(SystemOneQuestion);
  for (const SystemOneQuestion& q : request.questions) {
    bytes += q.id.capacity() + q.prompt.capacity();
    if (q.instructions) {
      bytes += q.instructions->capacity();
    }
    if (q.criteria) {
      bytes += q.criteria->capacity();
    }
    bytes += q.options.capacity() * sizeof(std::string);
    for (const std::string& opt : q.options) {
      bytes += opt.capacity();
    }
  }
  bytes += request.ignored.capacity() * sizeof(std::string);
  for (const std::string& name : request.ignored) {
    bytes += name.capacity();
  }
  return bytes;
}

std::uint64_t RequestBytes(const ImageGenerationRequest& request) {
  std::uint64_t bytes = sizeof(ImageGenerationRequest) + request.model.capacity() +
                        request.prompt.capacity() + request.size.capacity() +
                        request.response_format.capacity() + request.background.capacity();
  if (request.negative_prompt) {
    bytes += request.negative_prompt->capacity();
  }
  bytes += request.reference_images.capacity() * sizeof(std::vector<std::byte>);
  for (const auto& img : request.reference_images) {
    bytes += img.capacity() * sizeof(std::byte);
  }
  if (request.mask_image) {
    bytes += request.mask_image->capacity() * sizeof(std::byte);
  }
  bytes += request.ignored.capacity() * sizeof(std::string);
  for (const std::string& name : request.ignored) {
    bytes += name.capacity();
  }
  return bytes;
}

std::uint64_t RequestBytes(const AudioTranscriptionRequest& request) {
  std::uint64_t bytes = sizeof(AudioTranscriptionRequest) + request.model.capacity() +
                        request.audio_bytes.capacity() + request.response_format.capacity();
  if (request.language) {
    bytes += request.language->capacity();
  }
  if (request.prompt) {
    bytes += request.prompt->capacity();
  }
  for (const auto& w : request.windows) {
    bytes += sizeof(model::AudioWindow) + w.samples.capacity() * sizeof(float);
  }
  bytes += request.ignored.capacity() * sizeof(std::string);
  for (const std::string& name : request.ignored) {
    bytes += name.capacity();
  }
  return bytes;
}

std::uint64_t RequestBytes(const AudioSpeechRequest& request) {
  std::uint64_t bytes = sizeof(AudioSpeechRequest) + request.model.capacity() +
                        request.input.capacity() + request.voice.capacity() +
                        request.response_format.capacity();
  if (request.instructions) {
    bytes += request.instructions->capacity();
  }
  if (request.reference_audio) {
    bytes += request.reference_audio->capacity() * sizeof(std::byte);
  }
  bytes += request.ignored.capacity() * sizeof(std::string);
  for (const std::string& name : request.ignored) {
    bytes += name.capacity();
  }
  return bytes;
}

std::uint64_t RequestBytes(const VideoJobRequest& request) {
  std::uint64_t bytes = sizeof(VideoJobRequest) + request.model.capacity() +
                        request.prompt.capacity() + request.size.capacity();
  if (request.image) {
    bytes += request.image->capacity() * sizeof(std::byte);
  }
  bytes += request.ignored.capacity() * sizeof(std::string);
  for (const std::string& name : request.ignored) {
    bytes += name.capacity();
  }
  return bytes;
}

std::expected<ChatRequest, Error> ParseChatRequest(std::string_view body, RequestMemory* memory) {
  return ParseRequest(body, nullptr, memory);
}

std::expected<ChatRequest, Error> ParseMessagesRequest(std::string_view body, RequestMemory* memory,
                                                       bool require_max_tokens) {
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
  bool has_messages = false;
  std::vector<std::string> system_texts;
  std::vector<Message> conv_messages;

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
        system_texts.push_back(std::string(v.string()));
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
          system_texts.push_back(std::string(text->string()));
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
                parts.push_back(chat::TextPart{.text = std::string(text->string())});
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
                parts.push_back(chat::ToolUsePart{.id = std::string(tid->string()),
                                                  .name = std::string(tname->string()),
                                                  .input_json = std::move(input_json)});
              } else if (btype == "thinking" || btype == "redacted_thinking") {
                return Bad("thinking block signature is bound to a different conversation",
                           "messages");
              } else {
                return Bad(
                    std::format("unsupported content block type '{}' in assistant message", btype),
                    "messages");
              }
              for (std::size_t k2 = 0; k2 < block.size(); ++k2) {
                const std::string_view bkey = block.key(k2);
                if (bkey != "type" && bkey != "text" && bkey != "id" && bkey != "name" &&
                    bkey != "input" && bkey != "cache_control") {
                  ignored.Add("messages[].content[].", bkey);
                }
              }
            }
            conv_messages.push_back(Message{.role = Role::kAssistant,
                                            .content = chat::Content(std::move(parts)),
                                            .reasoning = std::nullopt});
          } else {
            // role == "user"
            std::vector<chat::MessagePart> user_text_parts;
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
                auto text = block.find("text");
                if (!text || !text->is_string()) {
                  return Bad(bat + ".text must be a string", "messages");
                }
                user_text_parts.push_back(chat::TextPart{.text = std::string(text->string())});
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
                      if (rblock.is_object()) {
                        auto rtype = rblock.find("type");
                        auto rtext = rblock.find("text");
                        if (rtype && rtype->is_string() && rtype->string() == "text" && rtext &&
                            rtext->is_string()) {
                          res_text += rtext->string();
                        }
                      }
                    }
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
                if (bkey != "type" && bkey != "text" && bkey != "tool_use_id" &&
                    bkey != "content" && bkey != "is_error" && bkey != "cache_control") {
                  ignored.Add("messages[].content[].", bkey);
                }
              }
            }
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
      if (v.is_object()) {
        auto type = v.find("type");
        if (type && type->is_string() && type->string() == "disabled") {
          continue;
        }
      }
      return Bad("thinking is not supported by this model", "thinking");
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
          request.reasoning_effort = std::string(oval.string());
        } else {
          return Bad(std::format("output_config.{} is not supported", okey), "output_config");
        }
      }
    } else if (key == "tools" || key == "tool_choice") {
      // Handled together below
    } else if (key == "metadata" || key == "cache_control" || key == "service_tier" ||
               key == "container") {
      // Recognized advisory fields; ignored
    } else if (std::ranges::find(kMessagesKnown, key) == kMessagesKnown.end()) {
      ignored.Add({}, key);
    }
  }

  if (!has_model) {
    return Bad("model is required", "model");
  }
  if (require_max_tokens && !request.max_tokens) {
    return Bad("max_tokens is required", "max_tokens");
  }
  if (!has_messages || conv_messages.empty()) {
    return Bad("messages is required", "messages");
  }
  if (conv_messages.back().role != Role::kUser && conv_messages.back().role != Role::kTool) {
    return Bad("the last message must be the user's or a tool result", "messages");
  }

  request.messages.reserve(system_texts.size() + conv_messages.size());
  for (auto& st : system_texts) {
    request.messages.push_back(Message{
        .role = Role::kSystem, .content = chat::Content(std::move(st)), .reasoning = std::nullopt});
  }
  for (auto& cm : conv_messages) {
    request.messages.push_back(std::move(cm));
  }

  auto tools = ParseAnthropicTools(root, ignored, memory, charge);
  if (!tools) return std::unexpected(tools.error());
  request.tools = std::move(*tools);

  return request;
}

std::expected<CompletionRequest, Error> ParseCompletionRequest(std::string_view body,
                                                               RequestMemory* memory) {
  CompletionRequest literal;
  auto options = ParseRequest(body, &literal, memory);
  if (!options) {
    return std::unexpected(options.error());
  }
  if (options->stream) {
    return Bad("literal completions currently support stream=false only", "stream");
  }
  if (!options->max_tokens) {
    options->max_tokens = 16;  // legacy OpenAI completion default
  }
  literal.options = std::move(*options);
  return literal;
}

std::expected<SystemOneRequest, Error> ParseSystemOneRequest(std::string_view body,
                                                             RequestMemory* memory) {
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
  SystemOneRequest request;
  Ignored ignored(request.ignored);
  bool has_model = false;
  bool has_state = false;
  std::optional<json::Value> questions_node;

  for (std::size_t k = 0; k < root.size(); ++k) {
    const std::string_view key = root.key(k);
    const json::Value v = root.member(k);
    if (key == "model") {
      if (!v.is_string() || v.string().empty() || v.string().size() > kMaxModelBytes) {
        return Bad(std::format("model must be a string of 1 to {} bytes", kMaxModelBytes), "model");
      }
      request.model = std::string(v.string());
      has_model = true;
    } else if (key == "state") {
      has_state = true;
      if (v.is_string()) {
        request.state = std::string(v.string());
      } else {
        json::AppendValue(v, request.state);
      }
    } else if (key == "questions") {
      questions_node = v;
    } else if (key == "stream") {
      if (!v.is_bool()) {
        return Bad("stream must be a boolean", "stream");
      }
      if (v.boolean()) {
        return Bad("streaming is not supported on /v1/systemone", "stream");
      }
    } else {
      ignored.Add("", key);
    }
  }

  if (!has_model) {
    return Bad("model is required", "model");
  }
  if (!has_state) {
    return Bad("state is required", "state");
  }
  if (!questions_node) {
    return Bad("questions is required", "questions");
  }
  if (!questions_node->is_object() && !questions_node->is_array()) {
    return Bad("questions must be an object or an array", "questions");
  }
  if (questions_node->size() == 0) {
    return Bad("questions must not be empty", "questions");
  }

  std::set<std::string> seen_ids;
  for (std::size_t i = 0; i < questions_node->size(); ++i) {
    std::string_view q_id_sv;
    json::Value q_val =
        questions_node->is_object() ? questions_node->member(i) : questions_node->at(i);
    if (questions_node->is_object()) {
      q_id_sv = questions_node->key(i);
    } else {
      if (!q_val.is_object()) {
        return Bad("question element must be an object", "questions");
      }
      auto id_node = q_val.find("id");
      if (!id_node || !id_node->is_string()) {
        return Bad("question id is required and must be a string", "questions");
      }
      q_id_sv = id_node->string();
    }

    if (q_id_sv.empty()) {
      return Bad("question id must not be empty", "questions");
    }
    std::string q_id(q_id_sv);
    if (!seen_ids.insert(q_id).second) {
      return Bad(std::format("duplicate question id: {}", q_id), "questions");
    }
    if (!q_val.is_object()) {
      return Bad("question must be an object", "questions");
    }

    SystemOneQuestion q;
    q.id = std::move(q_id);
    std::optional<std::string_view> type_sv;
    std::optional<json::Value> options_node;
    std::optional<json::Value> legend_node;

    for (std::size_t m = 0; m < q_val.size(); ++m) {
      const std::string_view key = q_val.key(m);
      const json::Value val = q_val.member(m);
      if (key == "id") {
        // already handled
      } else if (key == "type" || key == "kind") {
        if (!val.is_string()) {
          return Bad("question type must be a string", "type");
        }
        type_sv = val.string();
      } else if (key == "prompt" || key == "question" || key == "text") {
        if (!val.is_null() && !val.is_string()) {
          return Bad("question prompt must be a string", "questions");
        }
        if (val.is_string()) {
          q.prompt = std::string(val.string());
        }
      } else if (key == "instructions") {
        if (!val.is_null() && !val.is_string()) {
          return Bad("question instructions must be a string", "questions");
        }
        if (val.is_string()) {
          q.instructions = std::string(val.string());
        }
      } else if (key == "criteria") {
        if (!val.is_null() && !val.is_string()) {
          return Bad("question criteria must be a string", "questions");
        }
        if (val.is_string()) {
          q.criteria = std::string(val.string());
        }
      } else if (key == "options") {
        options_node = val;
      } else if (key == "legend") {
        legend_node = val;
      } else if (key == "levels") {
        if (val.is_integer()) {
          auto lvl = val.int64();
          if (lvl && *lvl >= 2 && *lvl <= 10) {
            q.levels = static_cast<std::uint32_t>(*lvl);
          } else {
            return Bad("levels must be an integer between 2 and 10", "levels");
          }
        } else {
          return Bad("levels must be an integer between 2 and 10", "levels");
        }
      } else {
        ignored.Add(std::format("questions.{}.", q.id), key);
      }
    }

    if (!type_sv || *type_sv == "noul" || *type_sv == "boolean" || *type_sv == "bool") {
      q.type = SystemOneQuestionType::kNoul;
    } else if (*type_sv == "choice" || *type_sv == "multiple_choice") {
      q.type = SystemOneQuestionType::kChoice;
    } else if (*type_sv == "score" || *type_sv == "scale" || *type_sv == "rating") {
      q.type = SystemOneQuestionType::kScore;
    } else {
      return Bad(std::format("unsupported question type: {}", *type_sv), "type");
    }

    if (q.type == SystemOneQuestionType::kNoul) {
      q.options = {"false", "true"};
    } else if (q.type == SystemOneQuestionType::kChoice) {
      if (!options_node || !options_node->is_array()) {
        return Bad("choice question requires an options array", "options");
      }
      const std::size_t num_opts = options_node->size();
      if (num_opts < 2 || num_opts > 255) {
        return Bad("choice options must have between 2 and 255 elements", "options");
      }
      std::set<std::string> seen_opts;
      for (std::size_t opt_idx = 0; opt_idx < num_opts; ++opt_idx) {
        const json::Value opt_val = options_node->at(opt_idx);
        if (!opt_val.is_string() || opt_val.string().empty()) {
          return Bad("choice options must be non-empty strings", "options");
        }
        std::string opt_str(opt_val.string());
        if (!seen_opts.insert(opt_str).second) {
          return Bad(std::format("duplicate choice option: {}", opt_str), "options");
        }
        q.options.push_back(std::move(opt_str));
      }
    } else if (q.type == SystemOneQuestionType::kScore) {
      const auto& list_node = legend_node ? legend_node : options_node;
      if (list_node) {
        if (!list_node->is_array()) {
          return Bad("score legend/options must be an array", "legend");
        }
        const std::size_t num_lvls = list_node->size();
        if (num_lvls < 2 || num_lvls > 10) {
          return Bad("score levels must be between 2 and 10", "legend");
        }
        if (q.levels && *q.levels != num_lvls) {
          return Bad("levels count must match legend/options array length", "levels");
        }
        q.levels = static_cast<std::uint32_t>(num_lvls);
        for (std::size_t lvl_idx = 0; lvl_idx < num_lvls; ++lvl_idx) {
          const json::Value lvl_val = list_node->at(lvl_idx);
          if (!lvl_val.is_string() || lvl_val.string().empty()) {
            return Bad("score legend/options elements must be non-empty strings", "legend");
          }
          q.options.push_back(std::string(lvl_val.string()));
        }
      } else if (q.levels) {
        for (std::uint32_t lvl = 1; lvl <= *q.levels; ++lvl) {
          q.options.push_back(std::to_string(lvl));
        }
      } else {
        return Bad("score question requires levels (2..10) or a legend/options array", "levels");
      }
    }

    request.questions.push_back(std::move(q));
  }

  return request;
}

SystemOneAnswer EvaluateSystemOneQuestion(const SystemOneQuestion& question,
                                          std::span<const double> option_logits) {
  SystemOneAnswer answer;
  answer.question_id = question.id;
  answer.type = question.type;
  const std::size_t n = option_logits.size();
  if (n == 0) {
    return answer;
  }

  double max_logit = -std::numeric_limits<double>::infinity();
  for (double x : option_logits) {
    if (x > max_logit) {
      max_logit = x;
    }
  }

  double sum_exp = 0.0;
  answer.probabilities.resize(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    const double e = std::exp(option_logits[i] - max_logit);
    answer.probabilities[i] = e;
    sum_exp += e;
  }

  if (sum_exp > 0.0 && std::isfinite(sum_exp)) {
    for (std::size_t i = 0; i < n; ++i) {
      answer.probabilities[i] /= sum_exp;
    }
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      answer.probabilities[i] = 1.0 / static_cast<double>(n);
    }
  }

  std::size_t best_idx = 0;
  double top_p = -1.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (answer.probabilities[i] > top_p) {
      top_p = answer.probabilities[i];
      best_idx = i;
    }
  }
  answer.top_probability = top_p;

  if (question.type == SystemOneQuestionType::kNoul) {
    const double p_true = (n >= 2) ? answer.probabilities[1] : answer.probabilities[0];
    answer.noul_true = (p_true >= 0.5);
    answer.confidence = std::clamp((answer.top_probability - 0.5) / 0.5, 0.0, 1.0);
  } else if (question.type == SystemOneQuestionType::kChoice) {
    if (best_idx < question.options.size()) {
      answer.choice_answer = question.options[best_idx];
    }
    if (n > 1) {
      const double unif = 1.0 / static_cast<double>(n);
      answer.confidence = std::clamp((answer.top_probability - unif) / (1.0 - unif), 0.0, 1.0);
    } else {
      answer.confidence = 1.0;
    }
  } else if (question.type == SystemOneQuestionType::kScore) {
    answer.legend = question.options;
    double mu = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      mu += static_cast<double>(i + 1) * answer.probabilities[i];
    }
    answer.score_value = mu;
    double mad = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      mad += answer.probabilities[i] * std::abs(static_cast<double>(i + 1) - mu);
    }
    if (n > 1) {
      const double max_mad = static_cast<double>(n - 1) / 2.0;
      answer.confidence = std::clamp(1.0 - (mad / max_mad), 0.0, 1.0);
    } else {
      answer.confidence = 1.0;
    }
  }

  return answer;
}

SystemOneRenderedPrompt RenderSystemOnePrompt(const SystemOneRequest& request) {
  SystemOneRenderedPrompt prompt;
  prompt.state_span.first = prompt.text.size();
  prompt.text += request.state;
  prompt.state_span.second = prompt.text.size();

  for (const SystemOneQuestion& q : request.questions) {
    prompt.text += "\n\nQuestion " + q.id + ": ";
    const std::size_t q_start = prompt.text.size();
    if (!q.prompt.empty()) {
      prompt.text += q.prompt;
    }
    if (q.instructions && !q.instructions->empty()) {
      if (prompt.text.size() > q_start) {
        prompt.text += "\n";
      }
      prompt.text += *q.instructions;
    }
    if (q.criteria && !q.criteria->empty()) {
      if (prompt.text.size() > q_start) {
        prompt.text += "\n";
      }
      prompt.text += *q.criteria;
    }
    if (prompt.text.size() == q_start) {
      prompt.text += q.id;
    }
    const std::size_t q_end = prompt.text.size();
    prompt.question_spans.push_back({q_start, q_end});

    std::vector<std::pair<std::size_t, std::size_t>> opt_spans;
    for (const std::string& opt : q.options) {
      prompt.text += "\nOption: ";
      const std::size_t opt_start = prompt.text.size();
      prompt.text += opt;
      const std::size_t opt_end = prompt.text.size();
      opt_spans.push_back({opt_start, opt_end});
    }
    prompt.option_spans.push_back(std::move(opt_spans));
  }

  return prompt;
}

std::string SystemOneJson(std::string_view id, std::string_view model,
                          const SystemOneResult& result) {
  std::string out;
  out.reserve(512 + result.answers.size() * 128);
  out += "{\"id\":";
  json::AppendQuoted(id, out);
  out += ",\"model\":";
  json::AppendQuoted(model, out);
  out += ",\"answers\":[";
  for (std::size_t i = 0; i < result.answers.size(); ++i) {
    if (i > 0) {
      out += ",";
    }
    const auto& ans = result.answers[i];
    out += "{\"id\":";
    json::AppendQuoted(ans.question_id, out);
    out += ",\"type\":";
    switch (ans.type) {
      case SystemOneQuestionType::kNoul:
        out += "\"noul\"";
        break;
      case SystemOneQuestionType::kChoice:
        out += "\"choice\"";
        break;
      case SystemOneQuestionType::kScore:
        out += "\"score\"";
        break;
    }
    out += std::format(",\"confidence\":{:.6f},\"top_probability\":{:.6f},\"probabilities\":[",
                       ans.confidence, ans.top_probability);
    for (std::size_t j = 0; j < ans.probabilities.size(); ++j) {
      if (j > 0) {
        out += ",";
      }
      out += std::format("{:.6f}", ans.probabilities[j]);
    }
    out += "]";
    if (ans.type == SystemOneQuestionType::kNoul) {
      const bool val = ans.noul_true.value_or(false);
      out += std::format(",\"value\":{},\"answer\":{}", val ? "true" : "false",
                         val ? "true" : "false");
    } else if (ans.type == SystemOneQuestionType::kChoice) {
      if (ans.choice_answer) {
        out += ",\"value\":";
        json::AppendQuoted(*ans.choice_answer, out);
        out += ",\"answer\":";
        json::AppendQuoted(*ans.choice_answer, out);
      }
    } else if (ans.type == SystemOneQuestionType::kScore) {
      if (ans.score_value) {
        out +=
            std::format(",\"value\":{:.4f},\"answer\":{:.4f}", *ans.score_value, *ans.score_value);
      }
      out += ",\"legend\":[";
      for (std::size_t j = 0; j < ans.legend.size(); ++j) {
        if (j > 0) {
          out += ",";
        }
        json::AppendQuoted(ans.legend[j], out);
      }
      out += "]";
    }
    out += "}";
  }
  out += "],\"usage\":";
  out += std::format(
      R"({{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}})",
      result.usage.prompt_tokens, result.usage.completion_tokens,
      std::uint64_t{result.usage.prompt_tokens} + std::uint64_t{result.usage.completion_tokens});
  out += "}";
  return out;
}

// ---------------------------------------------------------------- Media Generation (D-101, D-102)

std::expected<ImageGenerationRequest, Error> ParseImageGenerationRequest(
    std::string_view body, RequestMemory* memory, bool is_edit, std::uint32_t granule,
    std::uint32_t max_side, std::uint32_t max_pixels) {
  MemoryCharge parse_charge;
  if (!PayParser(memory, parse_charge, json::ParseWorkingBytes(body))) {
    return std::unexpected(MemoryLimitError());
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

  ImageGenerationRequest request;
  request.is_edit = is_edit;
  Ignored ignored(request.ignored);
  bool has_model = false;
  bool has_prompt = false;
  std::optional<json::Value> image_node;
  std::optional<json::Value> mask_node;

  for (std::size_t k = 0; k < root.size(); ++k) {
    const std::string_view key = root.key(k);
    const json::Value v = root.member(k);
    if (key == "model") {
      if (!v.is_string() || v.string().empty() || v.string().size() > kMaxModelBytes) {
        return Bad(std::format("model must be a string of 1 to {} bytes", kMaxModelBytes), "model");
      }
      request.model = std::string(v.string());
      has_model = true;
    } else if (key == "prompt") {
      if (!v.is_string() || v.string().empty()) {
        return Bad("prompt must be a non-empty string", "prompt");
      }
      request.prompt = std::string(v.string());
      has_prompt = true;
    } else if (key == "negative_prompt") {
      if (v.is_string()) {
        request.negative_prompt = std::string(v.string());
      }
    } else if (key == "size") {
      if (!v.is_string()) {
        return Bad("size must be a string", "size");
      }
      request.size = std::string(v.string());
    } else if (key == "n") {
      if (!v.is_integer()) {
        return Bad("n must be an integer", "n");
      }
      auto val = v.int64();
      if (!val || *val < 1 || *val > 16) {
        return Bad("n must be between 1 and 16", "n");
      }
      request.n = static_cast<std::uint32_t>(*val);
    } else if (key == "num_inference_steps" || key == "steps") {
      if (!v.is_integer()) {
        return Bad("num_inference_steps must be an integer", "num_inference_steps");
      }
      auto val = v.int64();
      if (!val || *val < 1 || *val > 200) {
        return Bad("num_inference_steps must be between 1 and 200", "num_inference_steps");
      }
      request.num_inference_steps = static_cast<std::uint32_t>(*val);
    } else if (key == "guidance_scale" || key == "true_cfg_scale" || key == "cfg_scale") {
      auto val = v.float64();
      if (!val || *val < 0.0) {
        return Bad("guidance_scale must be a non-negative number", "guidance_scale");
      }
      request.guidance_scale = static_cast<float>(*val);
    } else if (key == "seed") {
      if (v.is_integer()) {
        auto val = v.int64();
        if (val && *val >= 0) {
          request.seed = static_cast<std::uint64_t>(*val);
        }
      }
    } else if (key == "response_format") {
      if (!v.is_string()) {
        return Bad("response_format must be a string", "response_format");
      }
      if (v.string() == "url") {
        return Bad("url response_format is not supported; use b64_json", "response_format");
      }
      if (v.string() != "b64_json" && v.string() != "png") {
        return Bad("response_format must be 'b64_json' or 'png'", "response_format");
      }
      request.response_format = std::string(v.string());
    } else if (key == "background") {
      if (!v.is_string()) {
        return Bad("background must be a string", "background");
      }
      if (v.string() != "auto" && v.string() != "transparent" && v.string() != "opaque") {
        return Bad("background must be 'auto', 'transparent', or 'opaque'", "background");
      }
      request.background = std::string(v.string());
    } else if (key == "image") {
      image_node = v;
    } else if (key == "mask") {
      mask_node = v;
    } else {
      ignored.Add("", key);
    }
  }

  if (!has_model) {
    return Bad("model is required", "model");
  }
  if (!has_prompt) {
    return Bad("prompt is required", "prompt");
  }

  model::ImageSizeLimits size_limits{.granule = granule,
                                     .max_side = max_side,
                                     .max_pixels = max_pixels,
                                     .default_width = 1024,
                                     .default_height = 1024};
  auto adjusted = model::ParseAndAdjustImageSize(request.size, size_limits);
  if (!adjusted) {
    return Bad(std::format("invalid size '{}': {}", request.size, adjusted.error()), "size");
  }
  request.adjusted_width = adjusted->width;
  request.adjusted_height = adjusted->height;
  request.size_adjusted = adjusted->adjusted;
  request.size_adjustment_log = adjusted->log_message;

  if (is_edit) {
    if (!image_node.has_value()) {
      return Bad("image is required for image edit", "image");
    }
    const auto process_image =
        [&](std::string_view b64_str) -> std::expected<std::vector<std::byte>, Error> {
      const std::uint64_t b64_upper_bound = (b64_str.size() * 3) / 4 + 64;
      if (!PayParser(memory, parse_charge, b64_upper_bound)) {
        return std::unexpected(MemoryLimitError());
      }
      auto decoded = Base64Decode(b64_str);
      if (!decoded || decoded->empty()) {
        return Bad("image must be valid non-empty base64 or data-URI", "image");
      }
      auto info = model::InspectImageHeader(*decoded, 32ULL * 1024 * 1024, 4096ULL * 4096ULL);
      if (!info) {
        return Bad(std::format("invalid image: {}", info.error()), "image");
      }
      std::vector<std::byte> result(decoded->size());
      std::memcpy(result.data(), decoded->data(), decoded->size());
      return result;
    };

    if (image_node->is_string()) {
      auto res = process_image(image_node->string());
      if (!res) return std::unexpected(res.error());
      request.reference_images.push_back(std::move(*res));
    } else if (image_node->is_array()) {
      if (image_node->size() == 0) {
        return Bad("image array must not be empty", "image");
      }
      for (std::size_t i = 0; i < image_node->size(); ++i) {
        auto item = image_node->at(i);
        if (!item.is_string()) {
          return Bad("image array element must be a string", "image");
        }
        auto res = process_image(item.string());
        if (!res) return std::unexpected(res.error());
        request.reference_images.push_back(std::move(*res));
      }
    } else {
      return Bad("image must be a string or array of strings", "image");
    }

    if (mask_node.has_value() && !mask_node->is_null()) {
      if (!mask_node->is_string()) {
        return Bad("mask must be a string", "mask");
      }
      const std::uint64_t b64_upper_bound = (mask_node->string().size() * 3) / 4 + 64;
      if (!PayParser(memory, parse_charge, b64_upper_bound)) {
        return std::unexpected(MemoryLimitError());
      }
      auto decoded = Base64Decode(mask_node->string());
      if (!decoded || decoded->empty()) {
        return Bad("mask must be valid non-empty base64 or data-URI", "mask");
      }
      auto info = model::InspectImageHeader(*decoded, 32ULL * 1024 * 1024, 4096ULL * 4096ULL);
      if (!info) {
        return Bad(std::format("invalid mask: {}", info.error()), "mask");
      }
      std::vector<std::byte> result(decoded->size());
      std::memcpy(result.data(), decoded->data(), decoded->size());
      request.mask_image = std::move(result);
    }
  }

  if (!PayParser(memory, parse_charge, RequestBytes(request))) {
    return std::unexpected(MemoryLimitError());
  }
  return request;
}

std::expected<std::string, Error> EncodeImageAsBase64Png(std::span<const std::uint8_t> pixels,
                                                         std::uint32_t width, std::uint32_t height,
                                                         std::uint32_t channels) {
  auto encoded = model::EncodePng(pixels, channels, height, width);
  if (!encoded) {
    return std::unexpected(
        Error{.status = 500,
              .type = "server_error",
              .message = std::format("failed to encode PNG: {}", encoded.error()),
              .param = {},
              .code = "png_encode_failed"});
  }
  return Base64Encode(*encoded);
}

std::string FormatImageGenerationResponse(const ImageGenerationResult& result) {
  std::string out;
  out.reserve(256 + result.b64_images.size() * 1024);
  out += "{\"created\":";
  out += std::to_string(result.created);
  out += ",\"data\":[";
  for (std::size_t i = 0; i < result.b64_images.size(); ++i) {
    if (i > 0) out += ",";
    out += "{\"b64_json\":";
    json::AppendQuoted(result.b64_images[i], out);
    out += "}";
  }
  out += "]}";
  return out;
}

std::expected<ImageGenerationRequest, Error> ParseSdWebUiRequest(
    std::string_view body, RequestMemory* memory, bool is_img2img, std::string_view default_model,
    std::uint32_t granule, std::uint32_t max_side, std::uint32_t max_pixels) {
  MemoryCharge parse_charge;
  if (!PayParser(memory, parse_charge, json::ParseWorkingBytes(body))) {
    return std::unexpected(MemoryLimitError());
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

  ImageGenerationRequest request;
  request.is_edit = is_img2img;
  Ignored ignored(request.ignored);

  std::uint32_t width = 1024;
  std::uint32_t height = 1024;
  std::int64_t batch_size = 1;
  std::int64_t n_iter = 1;
  bool has_prompt = false;
  std::optional<json::Value> init_images_node;
  std::optional<json::Value> mask_node;
  std::string override_checkpoint;

  for (std::size_t k = 0; k < root.size(); ++k) {
    const std::string_view key = root.key(k);
    const json::Value v = root.member(k);
    if (key == "prompt") {
      if (!v.is_string() || v.string().empty()) {
        return Bad("prompt must be a non-empty string", "prompt");
      }
      request.prompt = std::string(v.string());
      has_prompt = true;
    } else if (key == "negative_prompt") {
      if (v.is_string()) {
        request.negative_prompt = std::string(v.string());
      }
    } else if (key == "width") {
      if (v.is_integer()) {
        auto val = v.int64();
        if (val && *val > 0) {
          width = static_cast<std::uint32_t>(std::min<std::int64_t>(*val, 65536));
        }
      }
    } else if (key == "height") {
      if (v.is_integer()) {
        auto val = v.int64();
        if (val && *val > 0) {
          height = static_cast<std::uint32_t>(std::min<std::int64_t>(*val, 65536));
        }
      }
    } else if (key == "steps") {
      if (v.is_integer()) {
        auto val = v.int64();
        if (val && *val >= 1 && *val <= 200) {
          request.num_inference_steps = static_cast<std::uint32_t>(*val);
        }
      }
    } else if (key == "cfg_scale") {
      auto val = v.float64();
      if (val && *val >= 0.0) {
        request.guidance_scale = static_cast<float>(*val);
      }
    } else if (key == "seed") {
      if (v.is_integer()) {
        auto val = v.int64();
        if (val) {
          if (*val == -1) {
            request.seed = std::nullopt;
          } else if (*val >= 0) {
            request.seed = static_cast<std::uint64_t>(*val);
          }
        }
      }
    } else if (key == "batch_size") {
      if (v.is_integer()) {
        auto val = v.int64();
        if (val && *val >= 1) batch_size = std::min<std::int64_t>(*val, 16);
      }
    } else if (key == "n_iter") {
      if (v.is_integer()) {
        auto val = v.int64();
        if (val && *val >= 1) n_iter = std::min<std::int64_t>(*val, 16);
      }
    } else if (key == "model") {
      if (v.is_string() && !v.string().empty()) {
        request.model = std::string(v.string());
      }
    } else if (key == "override_settings") {
      if (v.is_object()) {
        for (std::size_t j = 0; j < v.size(); ++j) {
          if (v.key(j) == "sd_model_checkpoint") {
            const json::Value val = v.member(j);
            if (val.is_string() && !val.string().empty()) {
              override_checkpoint = std::string(val.string());
            }
          }
        }
      }
    } else if (key == "init_images") {
      init_images_node = v;
    } else if (key == "mask") {
      mask_node = v;
    } else if (key == "denoising_strength") {
      auto val = v.float64();
      if (val) {
        if (*val < 0.0 || *val > 1.0) {
          return Bad("denoising_strength must be between 0.0 and 1.0", "denoising_strength");
        }
        request.denoising_strength = static_cast<float>(*val);
      }
    } else {
      ignored.Add("", key);
    }
  }

  if (!has_prompt) {
    return Bad("prompt is required", "prompt");
  }

  if (request.model.empty()) {
    if (!override_checkpoint.empty()) {
      request.model = override_checkpoint;
    } else if (!default_model.empty()) {
      request.model = std::string(default_model);
    }
  }
  if (request.model.empty()) {
    return Bad("model is required", "model");
  }

  request.n = static_cast<std::uint32_t>(std::clamp<std::int64_t>(batch_size * n_iter, 1, 16));

  const std::string size_str = std::format("{}x{}", width, height);
  model::ImageSizeLimits size_limits{.granule = granule,
                                     .max_side = max_side,
                                     .max_pixels = max_pixels,
                                     .default_width = 1024,
                                     .default_height = 1024};
  auto adjusted = model::ParseAndAdjustImageSize(size_str, size_limits);
  if (!adjusted) {
    return Bad(std::format("invalid size '{}': {}", size_str, adjusted.error()), "size");
  }
  request.size = size_str;
  request.adjusted_width = adjusted->width;
  request.adjusted_height = adjusted->height;
  request.size_adjusted = adjusted->adjusted;
  request.size_adjustment_log = adjusted->log_message;

  if (is_img2img) {
    if (!init_images_node.has_value() || !init_images_node->is_array() ||
        init_images_node->size() == 0) {
      return Bad("init_images must be a non-empty array", "init_images");
    }
    const auto process_image =
        [&](std::string_view b64_str) -> std::expected<std::vector<std::byte>, Error> {
      const std::uint64_t b64_upper_bound = (b64_str.size() * 3) / 4 + 64;
      if (!PayParser(memory, parse_charge, b64_upper_bound)) {
        return std::unexpected(MemoryLimitError());
      }
      auto parsed_media = chat::ParseMediaSource(b64_str, "image/png", 64ULL * 1024 * 1024, false);
      if (!parsed_media) {
        return Bad(std::format("invalid image media source: {}", parsed_media.error()),
                   "init_images");
      }
      auto info =
          model::InspectImageHeader(parsed_media->bytes, 32ULL * 1024 * 1024, 4096ULL * 4096ULL);
      if (!info) {
        return Bad(std::format("invalid image header: {}", info.error()), "init_images");
      }
      std::vector<std::byte> result(parsed_media->bytes.size());
      std::memcpy(result.data(), parsed_media->bytes.data(), parsed_media->bytes.size());
      return result;
    };

    for (std::size_t i = 0; i < init_images_node->size(); ++i) {
      auto item = init_images_node->at(i);
      if (!item.is_string() || item.string().empty()) {
        return Bad("init_images element must be a non-empty string", "init_images");
      }
      auto res = process_image(item.string());
      if (!res) return std::unexpected(res.error());
      request.reference_images.push_back(std::move(*res));
    }

    if (mask_node.has_value() && !mask_node->is_null()) {
      if (!mask_node->is_string() || mask_node->string().empty()) {
        return Bad("mask must be a non-empty string", "mask");
      }
      const std::uint64_t b64_upper_bound = (mask_node->string().size() * 3) / 4 + 64;
      if (!PayParser(memory, parse_charge, b64_upper_bound)) {
        return std::unexpected(MemoryLimitError());
      }
      auto parsed_media =
          chat::ParseMediaSource(mask_node->string(), "image/png", 64ULL * 1024 * 1024, false);
      if (!parsed_media) {
        return Bad(std::format("invalid mask media source: {}", parsed_media.error()), "mask");
      }
      auto info =
          model::InspectImageHeader(parsed_media->bytes, 32ULL * 1024 * 1024, 4096ULL * 4096ULL);
      if (!info) {
        return Bad(std::format("invalid mask header: {}", info.error()), "mask");
      }
      std::vector<std::byte> result(parsed_media->bytes.size());
      std::memcpy(result.data(), parsed_media->bytes.data(), parsed_media->bytes.size());
      request.mask_image = std::move(result);
    }
  }

  if (!PayParser(memory, parse_charge, RequestBytes(request))) {
    return std::unexpected(MemoryLimitError());
  }
  return request;
}

std::string FormatSdWebUiResponse(const ImageGenerationRequest& req,
                                  const ImageGenerationResult& res) {
  std::string params = "{\"prompt\":";
  json::AppendQuoted(req.prompt, params);
  params += ",\"negative_prompt\":";
  if (req.negative_prompt) {
    json::AppendQuoted(*req.negative_prompt, params);
  } else {
    params += "\"\"";
  }
  params += std::format(
      ",\"width\":{},\"height\":{},\"steps\":{},\"cfg_scale\":{:.1f},\"seed\":{},\"batch_size\":{}}"
      "}",
      res.width != 0 ? res.width : req.adjusted_width,
      res.height != 0 ? res.height : req.adjusted_height, req.num_inference_steps,
      req.guidance_scale, req.seed ? static_cast<std::int64_t>(*req.seed) : -1, req.n);

  std::string out = "{\"images\":[";
  for (std::size_t i = 0; i < res.b64_images.size(); ++i) {
    if (i > 0) out += ",";
    json::AppendQuoted(res.b64_images[i], out);
  }
  out += "],\"parameters\":";
  out += params;
  out += ",\"info\":";
  json::AppendQuoted(params, out);
  out += "}";
  return out;
}

std::expected<AudioSpeechRequest, Error> ParseAudioSpeechRequest(std::string_view body,
                                                                 RequestMemory* memory) {
  MemoryCharge parse_charge;
  if (!PayParser(memory, parse_charge, json::ParseWorkingBytes(body))) {
    return std::unexpected(MemoryLimitError());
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

  AudioSpeechRequest request;
  Ignored ignored(request.ignored);
  bool has_model = false;
  bool has_input = false;

  for (std::size_t k = 0; k < root.size(); ++k) {
    const std::string_view key = root.key(k);
    const json::Value v = root.member(k);
    if (key == "model") {
      if (!v.is_string() || v.string().empty() || v.string().size() > kMaxModelBytes) {
        return Bad(std::format("model must be a string of 1 to {} bytes", kMaxModelBytes), "model");
      }
      request.model = std::string(v.string());
      has_model = true;
    } else if (key == "input") {
      if (!v.is_string() || v.string().empty()) {
        return Bad("input must be a non-empty string", "input");
      }
      request.input = std::string(v.string());
      has_input = true;
    } else if (key == "voice") {
      if (!v.is_string() || v.string().empty()) {
        return Bad("voice must be a non-empty string", "voice");
      }
      request.voice = std::string(v.string());
    } else if (key == "instructions") {
      if (v.is_string()) {
        request.instructions = std::string(v.string());
      }
    } else if (key == "reference_audio") {
      if (v.is_string() && !v.string().empty()) {
        const std::uint64_t b64_upper_bound = (v.string().size() * 3) / 4 + 64;
        if (!PayParser(memory, parse_charge, b64_upper_bound)) {
          return std::unexpected(MemoryLimitError());
        }
        auto decoded = Base64Decode(v.string());
        if (!decoded || decoded->empty()) {
          return Bad("reference_audio must be valid base64 or data-URI", "reference_audio");
        }
        auto info = model::InspectWavHeader(*decoded, 64ULL * 1024 * 1024, 300.0);
        if (!info) {
          return Bad(std::format("invalid reference_audio: {}", info.error()), "reference_audio");
        }
        std::vector<std::byte> result(decoded->size());
        std::memcpy(result.data(), decoded->data(), decoded->size());
        request.reference_audio = std::move(result);
      }
    } else if (key == "response_format") {
      if (!v.is_string()) {
        return Bad("response_format must be a string", "response_format");
      }
      if (v.string() != "wav" && v.string() != "pcm") {
        return Bad("response_format must be 'wav' or 'pcm'", "response_format");
      }
      request.response_format = std::string(v.string());
    } else if (key == "speed") {
      auto val = v.float64();
      if (!val || *val < 0.25 || *val > 4.0) {
        return Bad("speed must be between 0.25 and 4.0", "speed");
      }
      request.speed = static_cast<float>(*val);
    } else if (key == "stream") {
      if (v.is_bool()) {
        request.stream = v.boolean();
      }
    } else {
      ignored.Add("", key);
    }
  }

  if (!has_model) {
    return Bad("model is required", "model");
  }
  if (!has_input) {
    return Bad("input is required", "input");
  }
  if (!PayParser(memory, parse_charge, RequestBytes(request))) {
    return std::unexpected(MemoryLimitError());
  }
  return request;
}

std::expected<std::vector<std::uint8_t>, Error> EncodeAudioSpeechWav(
    std::span<const float> samples_24khz, std::uint32_t sample_rate) {
  auto encoded = model::EncodeWavPcm16(samples_24khz, sample_rate, 1);
  if (!encoded) {
    return std::unexpected(
        Error{.status = 500,
              .type = "server_error",
              .message = std::format("failed to encode WAV: {}", encoded.error()),
              .param = {},
              .code = "wav_encode_failed"});
  }
  return *encoded;
}

namespace {

std::string FormatSrtTimestamp(double seconds) {
  auto total_ms = static_cast<std::int64_t>(std::round(seconds * 1000.0));
  if (total_ms < 0) total_ms = 0;
  int ms = static_cast<int>(total_ms % 1000);
  std::int64_t total_s = total_ms / 1000;
  int s = static_cast<int>(total_s % 60);
  std::int64_t total_m = total_s / 60;
  int m = static_cast<int>(total_m % 60);
  int h = static_cast<int>(total_m / 60);
  return std::format("{:02d}:{:02d}:{:02d},{:03d}", h, m, s, ms);
}

std::string FormatVttTimestamp(double seconds) {
  auto total_ms = static_cast<std::int64_t>(std::round(seconds * 1000.0));
  if (total_ms < 0) total_ms = 0;
  int ms = static_cast<int>(total_ms % 1000);
  std::int64_t total_s = total_ms / 1000;
  int s = static_cast<int>(total_s % 60);
  std::int64_t total_m = total_s / 60;
  int m = static_cast<int>(total_m % 60);
  int h = static_cast<int>(total_m / 60);
  return std::format("{:02d}:{:02d}:{:02d}.{:03d}", h, m, s, ms);
}

}  // namespace

std::pair<std::string, std::string> FormatAudioTranscriptionResponse(
    const AudioTranscriptionRequest& req, const AudioTranscriptionResult& res) {
  if (req.response_format == "text") {
    std::string text = res.text;
    if (!text.empty() && !text.ends_with('\n')) {
      text += '\n';
    }
    return {"text/plain", text};
  }
  if (req.response_format == "srt") {
    std::string srt;
    if (!res.segments.empty()) {
      for (std::size_t i = 0; i < res.segments.size(); ++i) {
        const auto& seg = res.segments[i];
        srt += std::format("{}\n{} --> {}\n{}\n\n", i + 1, FormatSrtTimestamp(seg.start),
                           FormatSrtTimestamp(seg.end), seg.text);
      }
    } else if (!res.text.empty()) {
      const double duration = res.duration > 0.0 ? res.duration : req.duration_seconds;
      srt = std::format("1\n00:00:00,000 --> {}\n{}\n\n", FormatSrtTimestamp(duration), res.text);
    }
    return {"text/plain", srt};
  }
  if (req.response_format == "vtt") {
    std::string vtt = "WEBVTT\n\n";
    if (!res.segments.empty()) {
      for (const auto& seg : res.segments) {
        vtt += std::format("{} --> {}\n{}\n\n", FormatVttTimestamp(seg.start),
                           FormatVttTimestamp(seg.end), seg.text);
      }
    } else if (!res.text.empty()) {
      const double duration = res.duration > 0.0 ? res.duration : req.duration_seconds;
      vtt += std::format("00:00:00.000 --> {}\n{}\n\n", FormatVttTimestamp(duration), res.text);
    }
    return {"text/vtt", vtt};
  }
  if (req.response_format == "verbose_json") {
    std::string body = "{\"task\":\"transcribe\",\"language\":";
    json::AppendQuoted(res.language.empty() ? "english" : res.language, body);
    const double duration = res.duration > 0.0 ? res.duration : req.duration_seconds;
    body += std::format(",\"duration\":{:.2f},\"text\":", duration);
    json::AppendQuoted(res.text, body);
    body += ",\"segments\":[";
    for (std::size_t i = 0; i < res.segments.size(); ++i) {
      if (i != 0) body += ',';
      const auto& seg = res.segments[i];
      body +=
          std::format("{{\"id\":{},\"seek\":{},\"start\":{:.2f},\"end\":{:.2f},\"text\":", seg.id,
                      seg.seek, seg.start, seg.end);
      json::AppendQuoted(seg.text, body);
      body += std::format(
          ",\"tokens\":[],\"temperature\":{:.1f},\"avg_logprob\":{:.4f},\"compression_ratio\":{:."
          "2f},\"no_speech_prob\":{:.4f}}}",
          seg.temperature, seg.avg_logprob, seg.compression_ratio, seg.no_speech_prob);
    }
    body += "]}";
    return {"application/json", body};
  }
  // Default: "json"
  std::string body = "{\"text\":";
  json::AppendQuoted(res.text, body);
  body += "}";
  return {"application/json", body};
}

std::expected<AudioTranscriptionRequest, Error> ParseAudioTranscriptionRequest(
    std::string_view body, RequestMemory* memory, std::string_view content_type) {
  MemoryCharge parse_charge;
  std::string model;
  std::vector<std::uint8_t> audio_bytes;
  std::optional<std::string> language;
  std::optional<std::string> prompt;
  std::string response_format = "json";
  double temperature = 0.0;
  bool stream = false;
  std::vector<std::string> ignored_fields;

  const auto trim = [](std::string_view s) -> std::string_view {
    while (!s.empty() &&
           (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
      s.remove_prefix(1);
    }
    while (!s.empty() &&
           (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
      s.remove_suffix(1);
    }
    return s;
  };

  if (content_type.find("multipart/form-data") != std::string_view::npos) {
    auto bpos = content_type.find("boundary=");
    if (bpos == std::string_view::npos) {
      return Bad("missing boundary in multipart/form-data", "content-type");
    }
    std::string_view boundary = trim(content_type.substr(bpos + 9));
    if (boundary.starts_with('"') && boundary.ends_with('"') && boundary.size() >= 2) {
      boundary = boundary.substr(1, boundary.size() - 2);
    }
    if (auto sc = boundary.find(';'); sc != std::string_view::npos) {
      boundary = boundary.substr(0, sc);
    }
    boundary = trim(boundary);
    if (boundary.empty()) {
      return Bad("empty boundary in multipart/form-data", "content-type");
    }

    const std::string delim = "--" + std::string(boundary);
    auto pos = body.find(delim);
    while (pos != std::string_view::npos) {
      pos += delim.size();
      if (pos >= body.size()) break;
      if (body.substr(pos, 2) == "--") break;  // end boundary
      if (body.substr(pos, 2) == "\r\n")
        pos += 2;
      else if (body[pos] == '\n')
        pos += 1;

      auto next_delim = body.find(delim, pos);
      if (next_delim == std::string_view::npos) break;

      std::string_view part = body.substr(pos, next_delim - pos);
      if (part.ends_with("\r\n"))
        part.remove_suffix(2);
      else if (part.ends_with("\n"))
        part.remove_suffix(1);

      std::string_view headers_part;
      std::string_view payload_part;
      if (auto sep = part.find("\r\n\r\n"); sep != std::string_view::npos) {
        headers_part = part.substr(0, sep);
        payload_part = part.substr(sep + 4);
      } else if (auto sep2 = part.find("\n\n"); sep2 != std::string_view::npos) {
        headers_part = part.substr(0, sep2);
        payload_part = part.substr(sep2 + 2);
      } else {
        pos = next_delim;
        continue;
      }

      std::string name;
      if (auto name_pos = headers_part.find("name=\""); name_pos != std::string_view::npos) {
        name_pos += 6;
        if (auto qend = headers_part.find('"', name_pos); qend != std::string_view::npos) {
          name = std::string(headers_part.substr(name_pos, qend - name_pos));
        }
      }

      if (name == "file") {
        if (!PayParser(memory, parse_charge, payload_part.size() + 64)) {
          return std::unexpected(MemoryLimitError());
        }
        audio_bytes.assign(
            reinterpret_cast<const std::uint8_t*>(payload_part.data()),
            reinterpret_cast<const std::uint8_t*>(payload_part.data() + payload_part.size()));
      } else if (name == "model") {
        model = std::string(trim(payload_part));
      } else if (name == "language") {
        language = std::string(trim(payload_part));
      } else if (name == "prompt") {
        prompt = std::string(trim(payload_part));
      } else if (name == "response_format") {
        response_format = std::string(trim(payload_part));
      } else if (name == "temperature") {
        auto trimmed = trim(payload_part);
        double val = 0.0;
        auto [ptr, ec] = std::from_chars(trimmed.data(), trimmed.data() + trimmed.size(), val);
        if (ec == std::errc()) {
          temperature = val;
        }
      } else if (name == "stream") {
        auto val = trim(payload_part);
        stream = (val == "true" || val == "1");
      } else if (!name.empty()) {
        ignored_fields.push_back(std::move(name));
      }

      pos = next_delim;
    }
  } else {
    // application/json
    if (!PayParser(memory, parse_charge, json::ParseWorkingBytes(body))) {
      return std::unexpected(MemoryLimitError());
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

    Ignored ignored(ignored_fields);
    std::optional<json::Value> file_node;

    for (std::size_t k = 0; k < root.size(); ++k) {
      const std::string_view key = root.key(k);
      const json::Value v = root.member(k);
      if (key == "model") {
        if (!v.is_string() || v.string().empty()) {
          return Bad("model must be a non-empty string", "model");
        }
        model = std::string(v.string());
      } else if (key == "file" || key == "audio") {
        file_node = v;
      } else if (key == "language") {
        if (v.is_string()) {
          language = std::string(v.string());
        }
      } else if (key == "prompt") {
        if (v.is_string()) {
          prompt = std::string(v.string());
        }
      } else if (key == "response_format") {
        if (v.is_string()) {
          response_format = std::string(v.string());
        }
      } else if (key == "temperature") {
        if (auto val = v.float64()) {
          temperature = *val;
        }
      } else if (key == "stream") {
        if (v.is_bool()) {
          stream = v.boolean();
        }
      } else {
        ignored.Add("", key);
      }
    }

    if (file_node.has_value() && file_node->is_string()) {
      const std::uint64_t b64_upper_bound = (file_node->string().size() * 3) / 4 + 64;
      if (!PayParser(memory, parse_charge, b64_upper_bound)) {
        return std::unexpected(MemoryLimitError());
      }
      auto parsed_media =
          chat::ParseMediaSource(file_node->string(), "audio/wav", 128ULL * 1024 * 1024, false);
      if (parsed_media && !parsed_media->bytes.empty()) {
        audio_bytes = std::move(parsed_media->bytes);
      } else if (auto decoded = Base64Decode(file_node->string()); decoded && !decoded->empty()) {
        audio_bytes = std::move(*decoded);
      }
    }
  }

  if (model.empty()) {
    return Bad("model is required", "model");
  }
  if (audio_bytes.empty()) {
    return Bad("audio file payload is missing or empty", "file");
  }

  if (response_format != "json" && response_format != "text" && response_format != "srt" &&
      response_format != "verbose_json" && response_format != "vtt") {
    return Bad("response_format must be one of: json, text, srt, verbose_json, vtt",
               "response_format");
  }

  auto inspect_res = model::InspectWavHeader(audio_bytes, 128ULL * 1024 * 1024, 7200.0);
  if (!inspect_res) {
    return std::unexpected(
        Error{.status = 400,
              .type = "invalid_request_error",
              .message = std::format("invalid WAV audio header: {}", inspect_res.error()),
              .param = "file",
              .code = "invalid_wav_header"});
  }

  const std::size_t wav_mem =
      static_cast<std::size_t>(inspect_res->num_frames) * sizeof(float) * 2 + 64 * 1024;
  if (!PayParser(memory, parse_charge, wav_mem)) {
    return std::unexpected(MemoryLimitError());
  }

  auto window_res = model::DecodeAndWindowWav(audio_bytes, {.window_seconds = 30.0});
  if (!window_res) {
    return std::unexpected(
        Error{.status = 400,
              .type = "invalid_request_error",
              .message = std::format("audio decode and windowing failed: {}", window_res.error()),
              .param = "file",
              .code = "audio_decode_failed"});
  }

  AudioTranscriptionRequest req;
  req.model = std::move(model);
  req.audio_bytes = std::move(audio_bytes);
  req.language = std::move(language);
  req.prompt = std::move(prompt);
  req.response_format = std::move(response_format);
  req.temperature = temperature;
  req.stream = stream;
  req.duration_seconds = inspect_res->duration_seconds();
  req.windows = std::move(*window_res);
  req.ignored = std::move(ignored_fields);

  if (!PayParser(memory, parse_charge, RequestBytes(req))) {
    return std::unexpected(MemoryLimitError());
  }
  return req;
}

std::expected<VideoJobRequest, Error> ParseVideoJobRequest(std::string_view body,
                                                           RequestMemory* memory) {
  MemoryCharge parse_charge;
  if (!PayParser(memory, parse_charge, json::ParseWorkingBytes(body))) {
    return std::unexpected(MemoryLimitError());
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

  VideoJobRequest request;
  Ignored ignored(request.ignored);
  bool has_model = false;
  bool has_prompt = false;
  bool has_explicit_num_frames = false;
  std::optional<double> seconds_val;

  for (std::size_t k = 0; k < root.size(); ++k) {
    const std::string_view key = root.key(k);
    const json::Value v = root.member(k);
    if (key == "model") {
      if (!v.is_string() || v.string().empty() || v.string().size() > kMaxModelBytes) {
        return Bad(std::format("model must be a string of 1 to {} bytes", kMaxModelBytes), "model");
      }
      request.model = std::string(v.string());
      has_model = true;
    } else if (key == "prompt") {
      if (!v.is_string() || v.string().empty()) {
        return Bad("prompt must be a non-empty string", "prompt");
      }
      request.prompt = std::string(v.string());
      has_prompt = true;
    } else if (key == "image") {
      if (v.is_string() && !v.string().empty()) {
        const std::uint64_t b64_upper_bound = (v.string().size() * 3) / 4 + 64;
        if (!PayParser(memory, parse_charge, b64_upper_bound)) {
          return std::unexpected(MemoryLimitError());
        }
        auto decoded = Base64Decode(v.string());
        if (!decoded || decoded->empty()) {
          return Bad("image must be valid base64 or data-URI", "image");
        }
        auto info = model::InspectImageHeader(*decoded, 32ULL * 1024 * 1024, 4096ULL * 4096ULL);
        if (!info) {
          return Bad(std::format("invalid image: {}", info.error()), "image");
        }
        std::vector<std::byte> result(decoded->size());
        std::memcpy(result.data(), decoded->data(), decoded->size());
        request.image = std::move(result);
      }
    } else if (key == "size") {
      if (!v.is_string()) {
        return Bad("size must be a string", "size");
      }
      request.size = std::string(v.string());
    } else if (key == "num_frames") {
      if (!v.is_integer()) {
        return Bad("num_frames must be an integer", "num_frames");
      }
      auto val = v.int64();
      if (!val || *val < 1 || *val > 241) {
        return Bad("num_frames must be between 1 and 241", "num_frames");
      }
      request.num_frames = static_cast<std::uint32_t>(*val);
      has_explicit_num_frames = true;
    } else if (key == "seconds" || key == "duration_seconds") {
      auto val = v.float64();
      if (!val || *val <= 0.0 || *val > 60.0) {
        return Bad("seconds must be a positive number up to 60.0", "seconds");
      }
      seconds_val = *val;
    } else if (key == "fps") {
      if (!v.is_integer()) {
        return Bad("fps must be an integer", "fps");
      }
      auto val = v.int64();
      if (!val || *val < 1 || *val > 60) {
        return Bad("fps must be between 1 and 60", "fps");
      }
      request.fps = static_cast<std::uint32_t>(*val);
    } else if (key == "num_inference_steps") {
      if (!v.is_integer()) {
        return Bad("num_inference_steps must be an integer", "num_inference_steps");
      }
      auto val = v.int64();
      if (!val || *val < 1 || *val > 200) {
        return Bad("num_inference_steps must be between 1 and 200", "num_inference_steps");
      }
      request.num_inference_steps = static_cast<std::uint32_t>(*val);
    } else if (key == "guidance_scale") {
      auto val = v.float64();
      if (!val || *val < 0.0) {
        return Bad("guidance_scale must be a non-negative number", "guidance_scale");
      }
      request.guidance_scale = static_cast<float>(*val);
    } else if (key == "seed") {
      if (v.is_integer()) {
        auto val = v.int64();
        if (val && *val >= 0) {
          request.seed = static_cast<std::uint64_t>(*val);
        }
      }
    } else {
      ignored.Add("", key);
    }
  }

  if (!has_model) {
    return Bad("model is required", "model");
  }
  if (!has_prompt) {
    return Bad("prompt is required", "prompt");
  }

  if (!has_explicit_num_frames && seconds_val.has_value()) {
    request.num_frames = static_cast<std::uint32_t>(std::clamp<std::int64_t>(
        std::llround(*seconds_val * static_cast<double>(request.fps)) + 1, 1, 241));
  }

  model::ImageSizeLimits size_limits{.granule = 16,
                                     .max_side = 2048,
                                     .max_pixels = 2048ULL * 2048ULL,
                                     .default_width = 832,
                                     .default_height = 480};
  auto adjusted = model::ParseAndAdjustImageSize(request.size, size_limits);
  if (!adjusted) {
    return Bad(std::format("invalid size '{}': {}", request.size, adjusted.error()), "size");
  }
  request.adjusted_width = adjusted->width;
  request.adjusted_height = adjusted->height;
  request.size_adjusted = adjusted->adjusted;

  if (!PayParser(memory, parse_charge, RequestBytes(request))) {
    return std::unexpected(MemoryLimitError());
  }
  return request;
}

std::string FormatVideoJobStatus(const VideoJobStatus& status) {
  std::string state_str;
  switch (status.state) {
    case VideoJobState::kQueued:
      state_str = "queued";
      break;
    case VideoJobState::kRunning:
      state_str = "running";
      break;
    case VideoJobState::kCompleted:
      state_str = "completed";
      break;
    case VideoJobState::kFailed:
      state_str = "failed";
      break;
    case VideoJobState::kExpired:
      state_str = "expired";
      break;
  }
  std::string out;
  out.reserve(256);
  out += "{\"id\":";
  json::AppendQuoted(status.id, out);
  out += ",\"model\":";
  json::AppendQuoted(status.model, out);
  out += ",\"status\":";
  json::AppendQuoted(state_str, out);
  out += ",\"created_at\":";
  out += std::to_string(status.created_at);
  out += ",\"expires_at\":";
  out += std::to_string(status.expires_at);
  out += ",\"width\":";
  out += std::to_string(status.width);
  out += ",\"height\":";
  out += std::to_string(status.height);
  out += ",\"num_frames\":";
  out += std::to_string(status.num_frames);
  out += ",\"fps\":";
  out += std::to_string(status.fps);
  out += ",\"content_available\":";
  out += status.content_available ? "true" : "false";
  if (!status.error_message.empty()) {
    out += ",\"error\":";
    json::AppendQuoted(status.error_message, out);
  }
  out += "}";
  return out;
}

std::expected<VideoJobStatus, Error> VideoJobStore::CreateJob(const VideoJobRequest& req,
                                                              std::int64_t now_epoch_s,
                                                              std::int64_t ttl_s) {
  const std::scoped_lock lock(mutex_);
  ExpireBeforeLocked(now_epoch_s);
  std::string id = std::format("video_{:016x}", next_id_++);
  VideoJobStatus status{
      .id = id,
      .model = req.model,
      .state = VideoJobState::kQueued,
      .created_at = now_epoch_s,
      .expires_at = now_epoch_s + ttl_s,
      .width = req.adjusted_width,
      .height = req.adjusted_height,
      .num_frames = req.num_frames,
      .fps = req.fps,
      .error_message = {},
      .content_available = false,
  };
  jobs_[id] = Entry{.status = status, .request = req, .content = std::nullopt};
  return status;
}

bool VideoJobStore::StartJob(std::string_view job_id, std::int64_t now_epoch_s) {
  const std::scoped_lock lock(mutex_);
  ExpireBeforeLocked(now_epoch_s);
  auto it = jobs_.find(std::string(job_id));
  if (it == jobs_.end() || it->second.status.state != VideoJobState::kQueued) {
    return false;
  }
  it->second.status.state = VideoJobState::kRunning;
  return true;
}

std::optional<VideoJobRequest> VideoJobStore::GetJobRequest(std::string_view job_id) const {
  const std::scoped_lock lock(mutex_);
  auto it = jobs_.find(std::string(job_id));
  if (it == jobs_.end()) {
    return std::nullopt;
  }
  return it->second.request;
}

bool VideoJobStore::CompleteJob(std::string_view job_id, std::vector<std::byte> mp4_bytes,
                                std::int64_t now_epoch_s) {
  const std::scoped_lock lock(mutex_);
  ExpireBeforeLocked(now_epoch_s);
  auto it = jobs_.find(std::string(job_id));
  if (it == jobs_.end() || it->second.status.state == VideoJobState::kExpired) {
    return false;
  }
  it->second.status.state = VideoJobState::kCompleted;
  it->second.status.content_available = true;
  it->second.content = std::move(mp4_bytes);
  return true;
}

bool VideoJobStore::FailJob(std::string_view job_id, std::string_view error_message,
                            std::int64_t now_epoch_s) {
  const std::scoped_lock lock(mutex_);
  ExpireBeforeLocked(now_epoch_s);
  auto it = jobs_.find(std::string(job_id));
  if (it == jobs_.end() || it->second.status.state == VideoJobState::kExpired) {
    return false;
  }
  it->second.status.state = VideoJobState::kFailed;
  it->second.status.error_message = std::string(error_message);
  it->second.status.content_available = false;
  it->second.content.reset();
  return true;
}

std::optional<VideoJobStatus> VideoJobStore::GetJob(std::string_view job_id,
                                                    std::int64_t now_epoch_s) {
  const std::scoped_lock lock(mutex_);
  ExpireBeforeLocked(now_epoch_s);
  auto it = jobs_.find(std::string(job_id));
  if (it == jobs_.end()) {
    return std::nullopt;
  }
  return it->second.status;
}

std::optional<std::vector<std::byte>> VideoJobStore::TakeJobContent(std::string_view job_id,
                                                                    std::int64_t now_epoch_s) {
  const std::scoped_lock lock(mutex_);
  ExpireBeforeLocked(now_epoch_s);
  auto it = jobs_.find(std::string(job_id));
  if (it == jobs_.end() || it->second.status.state == VideoJobState::kExpired) {
    return std::nullopt;
  }
  if (!it->second.content.has_value()) {
    return std::nullopt;
  }
  std::vector<std::byte> bytes = std::move(*it->second.content);
  it->second.content.reset();
  it->second.status.content_available = false;
  return bytes;
}

bool VideoJobStore::DeleteJob(std::string_view job_id) {
  const std::scoped_lock lock(mutex_);
  return jobs_.erase(std::string(job_id)) > 0;
}

void VideoJobStore::ExpireBeforeLocked(std::int64_t now_epoch_s) {
  for (auto& [_, entry] : jobs_) {
    if (entry.status.state != VideoJobState::kExpired && entry.status.expires_at <= now_epoch_s) {
      entry.status.state = VideoJobState::kExpired;
      entry.content.reset();
      entry.status.content_available = false;
    }
  }
}

// ---------------------------------------------------------------- IgnoredFields

std::vector<std::string> IgnoredFields::Record(const std::vector<std::string>& names,
                                               std::int64_t now) {
  std::vector<std::string> fresh;
  const std::scoped_lock lock(mutex_);
  for (const std::string& name : names) {
    auto it = names_.find(name);
    if (it == names_.end()) {
      if (names_.size() >= kMaxNames) {
        ++unrecorded_;
        continue;
      }
      it = names_.emplace(name, Entry{.count = 0, .first = now, .last = now}).first;
      fresh.push_back(name);
    }
    ++it->second.count;
    it->second.last = now;
  }
  return fresh;
}

std::string IgnoredFields::Json() const {
  const std::scoped_lock lock(mutex_);
  std::string data;
  for (const auto& [name, entry] : names_) {
    data +=
        std::format(R"({}{{"name":{},"count":{},"first_seen":{},"last_seen":{}}})",
                    data.empty() ? "" : ",", Quoted(name), entry.count, entry.first, entry.last);
  }
  return std::format(R"({{"object":"list","data":[{}],"unrecorded":{}}})", data, unrecorded_);
}

// ---------------------------------------------------------------- output

std::string ErrorJson(const Error& error) {
  return std::format(R"({{"error":{{"message":{},"type":{},"param":{},"code":{}}}}})",
                     Quoted(error.message), Quoted(error.type),
                     error.param.empty() ? "null" : Quoted(error.param),
                     error.code.empty() ? "null" : Quoted(error.code));
}

namespace {

std::string_view FinishName(Finish finish) {
  return finish == Finish::kStop ? "stop" : finish == Finish::kToolCalls ? "tool_calls" : "length";
}

std::string UsageJson(const Usage& u) {
  return std::format(R"({{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{},)"
                     R"("prompt_tokens_details":{{"cached_tokens":{}}}}})",
                     u.prompt_tokens, u.completion_tokens,
                     std::uint64_t{u.prompt_tokens} + std::uint64_t{u.completion_tokens},
                     u.cached_tokens);
}

}  // namespace

std::optional<std::size_t> CompletionJsonBytes(std::string_view id, std::string_view model,
                                               std::string_view content,
                                               std::optional<std::string_view> reasoning,
                                               std::span<const chat::ToolUsePart> calls,
                                               std::span<const std::string> images) {
  // Fixed keys, punctuation, bounded-width integer formatting and its temporary
  // usage string. The variable payload is counted with its actual escaping.
  std::size_t bytes = 1024;
  const auto quoted = [&](std::string_view value) {
    if (__builtin_add_overflow(bytes, std::size_t{2}, &bytes)) return false;
    for (const char ch : value) {
      const auto c = static_cast<unsigned char>(ch);
      const std::size_t width =
          c == '"' || c == '\\' || c == '\n' || c == '\r' || c == '\t' || c == '\b' || c == '\f' ? 2
          : c < 0x20                                                                             ? 6
                     : 1;
      if (__builtin_add_overflow(bytes, width, &bytes)) return false;
    }
    return true;
  };
  if (!quoted(id) || !quoted(model) || !quoted(content) || (reasoning && !quoted(*reasoning)))
    return std::nullopt;
  for (const auto& call : calls) {
    if (__builtin_add_overflow(bytes, std::size_t{128}, &bytes) || !quoted(call.id) ||
        !quoted(call.name) || !quoted(call.input_json))
      return std::nullopt;
  }
  for (const auto& img : images) {
    if (__builtin_add_overflow(bytes, std::size_t{128}, &bytes) || !quoted(img))
      return std::nullopt;
  }
  return bytes;
}

std::string CompletionJson(std::string_view id, std::int64_t created, std::string_view model,
                           std::string_view content, std::optional<std::string_view> reasoning,
                           Finish finish, const Usage& usage,
                           std::span<const chat::ToolUsePart> calls,
                           std::span<const std::string> images) {
  const auto bound = CompletionJsonBytes(id, model, content, reasoning, calls, images);
  base::Check(bound.has_value(), "completion serialization exceeds addressable storage");
  std::string out;
  out.reserve(*bound);
  out = "{\"id\":";
  json::AppendQuoted(id, out);
  out += std::format(",\"object\":\"chat.completion\",\"created\":{},\"model\":", created);
  json::AppendQuoted(model, out);
  out += ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
  // A reply of tool calls alone has no content (null, as OpenAI sends it);
  // the fixed allowance in CompletionJsonBytes covers the two extra bytes.
  if (content.empty() && !calls.empty())
    out += "null";
  else
    json::AppendQuoted(content, out);
  if (reasoning) {
    out += ",\"reasoning\":";
    json::AppendQuoted(*reasoning, out);
  }
  if (!calls.empty()) {
    out += ",\"tool_calls\":[";
    for (std::size_t i = 0; i < calls.size(); ++i) {
      if (i != 0) out += ',';
      out += "{\"id\":";
      json::AppendQuoted(calls[i].id, out);
      out += ",\"type\":\"function\",\"function\":{\"name\":";
      json::AppendQuoted(calls[i].name, out);
      out += ",\"arguments\":";
      json::AppendQuoted(calls[i].input_json, out);
      out += "}}";
    }
    out += ']';
  }
  if (!images.empty()) {
    out += ",\"images\":[";
    for (std::size_t i = 0; i < images.size(); ++i) {
      if (i != 0) out += ',';
      out += "{\"type\":\"image_url\",\"image_url\":{\"url\":";
      json::AppendQuoted(images[i], out);
      out += "}}";
    }
    out += ']';
  }
  out += "},\"logprobs\":null,\"finish_reason\":\"";
  out += FinishName(finish);
  out += "\"}],\"usage\":";
  out += UsageJson(usage);
  out += '}';
  base::Check(out.size() <= *bound, "completion serialization exceeded its paid bound");
  return out;
}

std::optional<std::size_t> MessageJsonBytes(std::string_view id, std::string_view model,
                                            std::string_view content,
                                            std::span<const chat::ToolUsePart> calls) {
  std::size_t bytes = 1024;
  const auto quoted = [&](std::string_view value) {
    if (__builtin_add_overflow(bytes, std::size_t{2}, &bytes)) return false;
    for (const char ch : value) {
      const auto c = static_cast<unsigned char>(ch);
      const std::size_t width =
          c == '"' || c == '\\' || c == '\n' || c == '\r' || c == '\t' || c == '\b' || c == '\f' ? 2
          : c < 0x20                                                                             ? 6
                     : 1;
      if (__builtin_add_overflow(bytes, width, &bytes)) return false;
    }
    return true;
  };
  if (!quoted(id) || !quoted(model) || !quoted(content)) return std::nullopt;
  for (const auto& call : calls) {
    if (__builtin_add_overflow(bytes, std::size_t{128}, &bytes) || !quoted(call.id) ||
        !quoted(call.name) || !quoted(call.input_json)) {
      return std::nullopt;
    }
  }
  return bytes;
}

std::string MessageJson(std::string_view id, std::string_view model, std::string_view content,
                        Finish finish, const Usage& usage,
                        std::span<const chat::ToolUsePart> calls) {
  const auto bound = MessageJsonBytes(id, model, content, calls);
  base::Check(bound.has_value(), "message serialization exceeds addressable storage");
  std::string out;
  out.reserve(*bound);
  out = "{\"id\":";
  json::AppendQuoted(id, out);
  out += ",\"type\":\"message\",\"role\":\"assistant\",\"model\":";
  json::AppendQuoted(model, out);
  out += ",\"content\":[";
  bool first_block = true;
  if (!content.empty()) {
    out += "{\"type\":\"text\",\"text\":";
    json::AppendQuoted(content, out);
    out += '}';
    first_block = false;
  }
  for (const auto& call : calls) {
    if (!first_block) out += ',';
    first_block = false;
    out += "{\"type\":\"tool_use\",\"id\":";
    json::AppendQuoted(call.id, out);
    out += ",\"name\":";
    json::AppendQuoted(call.name, out);
    out += ",\"input\":";
    if (call.input_json.empty()) {
      out += "{}";
    } else {
      out += call.input_json;
    }
    out += '}';
  }
  out += "],\"stop_reason\":";
  const std::string_view reason = (finish == Finish::kToolCalls || !calls.empty()) ? "tool_use"
                                  : finish == Finish::kLength                      ? "max_tokens"
                                                                                   : "end_turn";
  json::AppendQuoted(reason, out);
  out += ",\"stop_sequence\":null,\"usage\":";
  const std::uint64_t prompt_tokens = usage.prompt_tokens;
  const std::uint64_t cached_tokens = usage.cached_tokens;
  const std::uint64_t input_tokens =
      prompt_tokens >= cached_tokens ? prompt_tokens - cached_tokens : 0;
  out += std::format(
      R"({{"input_tokens":{},"cache_creation_input_tokens":0,"cache_read_input_tokens":{},"output_tokens":{}}})",
      input_tokens, cached_tokens, usage.completion_tokens);
  out += '}';
  base::Check(out.size() <= *bound, "message serialization exceeded its paid bound");
  return out;
}

std::expected<std::string, Error> LiteralCompletionJson(std::string_view id, std::int64_t created,
                                                        const CompletionRequest& request,
                                                        std::string_view content,
                                                        const LiteralResult& result, Finish finish,
                                                        const Usage& usage, std::size_t max_bytes) {
  std::size_t allowance = 1024;
  const auto charge = [&](std::size_t bytes) {
    if (allowance > max_bytes || bytes > max_bytes - allowance) {
      return false;
    }
    allowance += bytes;
    return true;
  };
  const auto charge_text = [&](std::string_view text) {
    return text.size() <= max_bytes / 6 && charge(6 * text.size());
  };
  // A row's top scores: those asked for, and the supplied token beside them.
  const std::size_t most_top =
      std::size_t{std::max(
          {request.logprobs.value_or(0), request.prompt_logprobs.value_or(0), std::uint32_t{1}})} +
      1;
  const auto charge_rows = [&](std::span<const TokenLogprob> rows) {
    for (const auto& row : rows) {
      if (!charge(kScoreRowBytes) || !charge_text(row.token) || row.top.size() > most_top ||
          (row.logprob && (!std::isfinite(*row.logprob) || *row.logprob > 0))) {
        return false;
      }
      for (const auto& score : row.top) {
        if (!charge(kTopScoreBytes) || !charge_text(score.token) || !std::isfinite(score.logprob) ||
            score.logprob > 0 || score.rank == 0) {
          return false;
        }
      }
    }
    return true;
  };
  if (!charge_text(content) || (request.echo && !charge_text(result.prompt_text)) ||
      (request.logprobs && !charge_rows(result.logprobs)) ||
      (request.prompt_logprobs && !charge_rows(result.prompt_logprobs))) {
    return std::unexpected(Error{.status = 413,
                                 .type = "invalid_request_error",
                                 .message = "completion scores exceed the finite bounded response",
                                 .param = "logprobs",
                                 .code = "response_too_large"});
  }
  const auto arrays = [&](std::span<const TokenLogprob> rows) {
    std::string tokens = "[";
    std::string scores = "[";
    std::string top = "[";
    std::string offsets = "[";
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto& row = rows[i];
      if (i != 0) {
        tokens += ',';
        scores += ',';
        top += ',';
        offsets += ',';
      }
      tokens += Quoted(row.token);
      scores += row.logprob ? std::format("{:.17g}", *row.logprob) : "null";
      offsets += std::to_string(row.text_offset);
      if (!row.logprob) {
        top += "null";
      } else {
        top += '{';
        // Different byte tokens may decode to the same replacement text.
        // Keep the highest score for a key so top-1/greedy remains correct;
        // return_tokens_as_token_ids avoids that representational collision.
        std::map<std::string, double> unique;
        for (std::size_t j = 0; j < row.top.size(); ++j) {
          const auto& score = row.top[j];
          if (j >= *request.logprobs && score.id != row.id) {
            continue;
          }
          const auto [at, inserted] = unique.try_emplace(score.token, score.logprob);
          if (!inserted) {
            at->second = std::max(at->second, score.logprob);
          }
        }
        bool first = true;
        for (const auto& [token, score] : unique) {
          if (!first) {
            top += ',';
          }
          first = false;
          top += Quoted(token) + ':' + std::format("{:.17g}", score);
        }
        top += '}';
      }
    }
    return "{\"tokens\":" + tokens + "],\"token_logprobs\":" + scores +
           "],\"top_logprobs\":" + top + "],\"text_offset\":" + offsets + "]}";
  };
  std::string text = request.echo ? result.prompt_text : std::string();
  text += content;
  std::string prompt_scores;
  if (request.prompt_logprobs) {
    prompt_scores = ",\"prompt_logprobs\":[";
    for (std::size_t i = 0; i < result.prompt_logprobs.size(); ++i) {
      if (i != 0) {
        prompt_scores += ',';
      }
      const auto& row = result.prompt_logprobs[i];
      if (!row.logprob) {
        prompt_scores += "null";
      } else {
        prompt_scores += '{';
        // vLLM's prompt scores are keyed by token ID, independently of the
        // legacy token text arrays. The supplied ID is always present.
        bool first = true;
        for (std::size_t j = 0; j < row.top.size(); ++j) {
          const auto& score = row.top[j];
          if (j >= *request.prompt_logprobs && score.id != row.id) {
            continue;
          }
          if (!first) {
            prompt_scores += ',';
          }
          first = false;
          prompt_scores += std::format(R"({}:{{"logprob":{:.17g},"rank":{},"decoded_token":{}}})",
                                       Quoted(std::to_string(score.id)), score.logprob, score.rank,
                                       Quoted(score.token));
        }
        prompt_scores += '}';
      }
    }
    prompt_scores += ']';
  }
  std::string body = std::format(
      R"({{"id":{},"object":"text_completion","created":{},"model":{},"choices":[{{"index":0,"text":{},"logprobs":{},"finish_reason":"{}"{}}}],"usage":{}}})",
      Quoted(id), created, Quoted(request.options.model), Quoted(text),
      request.logprobs ? arrays(result.logprobs) : "null", FinishName(finish), prompt_scores,
      UsageJson(usage));
  if (body.size() > max_bytes) {
    return std::unexpected(Error{.status = 413,
                                 .type = "invalid_request_error",
                                 .message = "completion exceeds the bounded response size",
                                 .param = "logprobs",
                                 .code = "response_too_large"});
  }
  return body;
}

std::string ChunkJson(std::string_view id, std::int64_t created, std::string_view model,
                      Delta delta, std::string_view text, Finish finish) {
  std::string body;
  switch (delta) {
    case Delta::kRole:
      body = R"({"role":"assistant","content":""})";
      break;
    case Delta::kReasoning:
      body = "{\"reasoning\":" + Quoted(text) + "}";
      break;
    case Delta::kContent:
      body = "{\"content\":" + Quoted(text) + "}";
      break;
    case Delta::kFinish:
      body = "{}";
      break;
  }
  return std::format(
      R"({{"id":{},"object":"chat.completion.chunk","created":{},"model":{},"choices":[{{)"
      R"("index":0,"delta":{},"logprobs":null,"finish_reason":{}}}]}})",
      Quoted(id), created, Quoted(model), body,
      delta == Delta::kFinish ? Quoted(FinishName(finish)) : std::string("null"));
}

std::string ImageChunkJson(std::string_view id, std::int64_t created, std::string_view model,
                           std::span<const std::string> images) {
  std::string images_json = "{\"images\":[";
  for (std::size_t i = 0; i < images.size(); ++i) {
    if (i != 0) images_json += ',';
    images_json += "{\"type\":\"image_url\",\"image_url\":{\"url\":";
    json::AppendQuoted(images[i], images_json);
    images_json += "}}";
  }
  images_json += "]}";

  return std::format(
      R"({{"id":{},"object":"chat.completion.chunk","created":{},"model":{},"choices":[{{)"
      R"("index":0,"delta":{},"logprobs":null,"finish_reason":null}}]}})",
      Quoted(id), created, Quoted(model), images_json);
}

std::string UsageChunkJson(std::string_view id, std::int64_t created, std::string_view model,
                           const Usage& usage) {
  return std::format(
      R"({{"id":{},"object":"chat.completion.chunk","created":{},"model":{},"choices":[],)"
      R"("usage":{}}})",
      Quoted(id), created, Quoted(model), UsageJson(usage));
}

std::string ModelJson(const ModelInfo& model, std::int64_t created) {
  return std::format(R"({{"id":{},"object":"model","created":{},"owned_by":"llmp"}})",
                     Quoted(model.name), created);
}

std::string ModelsJson(const std::vector<ModelInfo>& models, std::int64_t created) {
  std::string data;
  for (const ModelInfo& m : models) {
    data += (data.empty() ? "" : ",") + ModelJson(m, created);
  }
  return std::format(R"({{"object":"list","data":[{}]}})", data);
}

std::string AnthropicModelJson(const ModelInfo& model, std::int64_t created) {
  std::time_t t = static_cast<std::time_t>(created);
  std::tm tm{};
  gmtime_r(&t, &tm);
  char buf[32];
  const std::size_t n = std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
  const std::string_view rfc3339(buf, n);

  std::string out;
  out.reserve(256 + model.name.size() + model.display_name.size() + model.description.size());
  out = "{\"id\":";
  json::AppendQuoted(model.name, out);
  out += ",\"type\":\"model\",\"display_name\":";
  json::AppendQuoted(model.display_name.empty() ? model.name : model.display_name, out);
  if (!model.description.empty()) {
    out += ",\"description\":";
    json::AppendQuoted(model.description, out);
  }
  out += ",\"created_at\":";
  json::AppendQuoted(rfc3339, out);
  out += '}';
  return out;
}

std::string AnthropicModelsJson(const std::vector<ModelInfo>& models, std::int64_t created) {
  std::string data = "[";
  for (std::size_t i = 0; i < models.size(); ++i) {
    if (i != 0) data += ',';
    data += AnthropicModelJson(models[i], created);
  }
  data += ']';
  std::string first_id = "null";
  std::string last_id = "null";
  if (!models.empty()) {
    first_id.clear();
    json::AppendQuoted(models.front().name, first_id);
    last_id.clear();
    json::AppendQuoted(models.back().name, last_id);
  }
  return std::format(R"({{"data":{},"has_more":false,"first_id":{},"last_id":{}}})", data, first_id,
                     last_id);
}

std::string FormatSdModelsJson(std::span<const ModelInfo> models) {
  std::vector<const ModelInfo*> image_models;
  for (const auto& m : models) {
    if (m.image || (!m.chat && m.name != "whisper")) {
      image_models.push_back(&m);
    }
  }
  if (image_models.empty()) {
    for (const auto& m : models) {
      image_models.push_back(&m);
    }
  }
  std::string out = "[";
  for (std::size_t i = 0; i < image_models.size(); ++i) {
    if (i != 0) out += ',';
    const auto& m = *image_models[i];
    out += "{\"title\":";
    json::AppendQuoted(m.name, out);
    out += ",\"model_name\":";
    json::AppendQuoted(m.name, out);
    out += ",\"hash\":null,\"sha256\":null,\"filename\":";
    json::AppendQuoted(m.name, out);
    out += ",\"config\":null}";
  }
  out += ']';
  return out;
}

std::string FormatSdOptionsJson(std::string_view current_checkpoint) {
  std::string out = "{\"sd_model_checkpoint\":";
  json::AppendQuoted(current_checkpoint, out);
  out += "}";
  return out;
}

// ---------------------------------------------------------------- OutputText

OutputText::Out OutputText::Reasoning(std::string_view text) {
  if (stopped_) {
    return {};
  }
  had_reasoning_ = true;
  return {.reasoning = std::string(text), .content = {}};
}

// ---------------------------------------------------------------- StopMatcher

std::uint64_t StopMatcher::BuildBytes(std::size_t count, std::size_t bytes) {
  // A node a byte at most, and the root, its table grown by doubling (every
  // allocation charged as it is made); the breadth-first queue beside.
  static_cast<void>(count);
  return sizeof(StopMatcher) +
         ((std::uint64_t{bytes} + 1) * ((2 * sizeof(Node)) + sizeof(std::uint32_t)));
}

std::size_t StopMatcher::bytes() const {
  return sizeof(StopMatcher) + (nodes_.capacity() * sizeof(Node));
}

std::uint32_t StopMatcher::Child(std::uint32_t node, unsigned char byte) const {
  if (node == 0) {
    return root_[byte];
  }
  for (std::uint32_t c = nodes_[node].child; c != 0; c = nodes_[c].sibling) {
    if (nodes_[c].byte == byte) {
      return c;
    }
  }
  return 0;
}

std::uint32_t StopMatcher::Next(std::uint32_t state, unsigned char byte) const {
  for (;;) {
    const std::uint32_t c = Child(state, byte);
    if (c != 0 || state == 0) {
      return c;
    }
    state = nodes_[state].fail;
  }
}

StopMatcher StopMatcher::Build(std::span<const std::string_view> stops) {
  auto built = Build(stops, nullptr, nullptr);
  return built ? std::move(*built) : StopMatcher();  // uncharged: always built
}

std::expected<StopMatcher, std::uint64_t> StopMatcher::Build(
    std::span<const std::string_view> stops, RequestMemory* memory, MemoryCharge* charge) {
  // Each allocation charged before it is made: the table grows by doubling.
  const auto grow = [&](std::size_t bytes) {
    return memory == nullptr || charge == nullptr || charge->Add(*memory, bytes);
  };
  StopMatcher m;
  if (!grow(64 * sizeof(Node))) {
    return std::unexpected(std::uint64_t{64 * sizeof(Node)});
  }
  m.nodes_.reserve(64);
  m.nodes_.emplace_back();  // the root
  m.count_ = stops.size();
  for (std::string_view s : stops) {
    m.longest_ = std::max(m.longest_, s.size());
    std::uint32_t node = 0;
    for (const char ch : s) {
      const auto byte = static_cast<unsigned char>(ch);
      std::uint32_t next = m.Child(node, byte);
      if (next == 0) {
        if (m.nodes_.size() == m.nodes_.capacity()) {
          const std::size_t more = 2 * m.nodes_.capacity();
          if (!grow(more * sizeof(Node))) {
            return std::unexpected(std::uint64_t{more * sizeof(Node)});
          }
          m.nodes_.reserve(more);
        }
        next = static_cast<std::uint32_t>(m.nodes_.size());
        Node n;
        n.depth = m.nodes_[node].depth + 1;
        n.byte = byte;
        if (node == 0) {
          m.root_[byte] = next;
        } else {
          n.sibling = m.nodes_[node].child;
          m.nodes_[node].child = next;
        }
        m.nodes_.push_back(n);
      }
      node = next;
    }
    if (node != 0) {
      m.nodes_[node].out = m.nodes_[node].depth;  // a stop string ends here
    }
  }
  // Failure links breadth first, so a node's suffix (shallower) is linked
  // before it; `out` is a node's own stop string, else its suffix's.
  std::vector<std::uint32_t> queue;
  if (!grow(m.nodes_.size() * sizeof(std::uint32_t))) {
    return std::unexpected(std::uint64_t{m.nodes_.size() * sizeof(std::uint32_t)});
  }
  queue.reserve(m.nodes_.size());
  for (const std::uint32_t c : m.root_) {
    if (c != 0) {
      queue.push_back(c);  // fail = 0
    }
  }
  for (std::size_t head = 0; head < queue.size(); ++head) {
    const std::uint32_t u = queue[head];
    for (std::uint32_t v = m.nodes_[u].child; v != 0; v = m.nodes_[v].sibling) {
      const unsigned char byte = m.nodes_[v].byte;
      std::uint32_t f = m.nodes_[u].fail;
      std::uint32_t link = m.Child(f, byte);
      while (link == 0 && f != 0) {
        f = m.nodes_[f].fail;
        link = m.Child(f, byte);
      }
      m.nodes_[v].fail = link;
      if (m.nodes_[v].out == 0) {
        m.nodes_[v].out = m.nodes_[link].out;
      }
      queue.push_back(v);
    }
  }
  // Grown by doubling: the request holds the matcher as long as it lives,
  // so it is copied to an exact allocation (libstdc++'s shrink_to_fit does
  // nothing without exceptions, RE-044).
  if (m.nodes_.capacity() > m.nodes_.size()) {
    if (!grow(m.nodes_.size() * sizeof(Node))) {
      return std::unexpected(std::uint64_t{m.nodes_.size() * sizeof(Node)});
    }
    std::vector<Node>(m.nodes_.begin(), m.nodes_.end()).swap(m.nodes_);
  }
  return m;
}

// ---------------------------------------------------------------- OutputText

OutputText::OutputText(const std::vector<std::string>& stops) {
  std::vector<std::string_view> views;
  views.reserve(stops.size());
  for (const std::string& s : stops) {
    if (!s.empty()) {
      views.emplace_back(s);  // an empty one matches nowhere (the route refuses one)
    }
  }
  if (!views.empty()) {
    stops_ = std::make_shared<const StopMatcher>(StopMatcher::Build(views));
  }
}

OutputText::Out OutputText::Content(std::string_view text) {
  if (stopped_) {
    return {};
  }
  if (!content_started_ && had_reasoning_) {
    while (!text.empty() && (text.front() == '\n' || text.front() == ' ')) {
      text.remove_prefix(1);
    }
  }
  if (text.empty()) {
    return {};
  }
  content_started_ = true;
  if (!stops_) {
    return {.reasoning = {}, .content = std::string(text)};
  }
  const std::size_t fresh = held_.size();
  held_ += text;
  // The matcher reads the new bytes; the stop string that starts first,
  // among those the text so far holds, ends the answer before it. At each
  // byte the longest stop string ending there starts first, and the held
  // text always covers the matcher's depth, so a start is never before it.
  std::size_t first = std::string::npos;
  std::uint32_t state = state_;
  for (std::size_t i = fresh; i < held_.size(); ++i) {
    state = stops_->Next(state, static_cast<unsigned char>(held_[i]));
    if (const std::uint32_t matched = stops_->matched(state); matched != 0) {
      first = std::min<std::size_t>(first, i + 1 - matched);
    }
  }
  state_ = state;
  if (first != std::string::npos) {
    Out out{.reasoning = {}, .content = held_.substr(held_start_, first - held_start_)};
    held_.clear();
    held_start_ = 0;
    stopped_ = true;
    return out;
  }
  // Hold back the longest tail that begins some stop string.
  const std::size_t hold = stops_->depth(state);
  const std::size_t end = held_.size() - hold;
  Out out{.reasoning = {}, .content = held_.substr(held_start_, end - held_start_)};
  held_start_ = end;
  // Moving a long retained prefix after every small piece is quadratic.
  // Compact only once the consumed prefix is at least the retained tail;
  // each moved byte is then paid for by a byte already emitted.
  if (held_start_ >= hold) {
    held_.erase(0, held_start_);
    held_start_ = 0;
  }
  return out;
}

OutputText::Out OutputText::Boundary() {
  state_ = 0;
  return Finish();
}

OutputText::Out OutputText::Finish() {
  held_.erase(0, held_start_);
  held_start_ = 0;
  Out out{.reasoning = {}, .content = std::move(held_)};
  held_.clear();
  return out;
}

}  // namespace llmp::runtime::api
