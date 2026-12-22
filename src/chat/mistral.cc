// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Mistral Tekken v15 (n4-v6) chat renderer. Renders conversations directly
// from `tekken.json`'s control tokens and `model_settings_builder` contract
// without requiring `chat_template.jinja`.
//
// Wire layout (matching mistral-common v15):
//   <s>
//   [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]           (leading/system messages)
//   [AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]     (before model settings / first turn)
//   [MODEL_SETTINGS]{...}[/MODEL_SETTINGS]       (top-level keys sorted)
//   [INST]...[/INST]                             (user text; images refused until D3 grid)
//   [THINK]...[/THINK]<text>[TOOL_CALLS]<name>[ARGS]{...}</s>
//   [TOOL_RESULTS]...[/TOOL_RESULTS]
//
// Tool-call IDs remain in API history and are omitted from wire calls/results.

#include <algorithm>
#include <array>
#include <cstddef>
#include <expected>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "base/json.h"
#include "chat/chat.h"
#include "chat/writer.h"
#include "tokenizer/tekken.h"

namespace llmp::chat {
namespace {

constexpr std::string_view kBos = "<s>";
constexpr std::string_view kEos = "</s>";
constexpr std::string_view kSystemStart = "[SYSTEM_PROMPT]";
constexpr std::string_view kSystemEnd = "[/SYSTEM_PROMPT]";
constexpr std::string_view kToolsStart = "[AVAILABLE_TOOLS]";
constexpr std::string_view kToolsEnd = "[/AVAILABLE_TOOLS]";
constexpr std::string_view kSettingsStart = "[MODEL_SETTINGS]";
constexpr std::string_view kSettingsEnd = "[/MODEL_SETTINGS]";
constexpr std::string_view kInstStart = "[INST]";
constexpr std::string_view kInstEnd = "[/INST]";
constexpr std::string_view kToolCalls = "[TOOL_CALLS]";
constexpr std::string_view kArgs = "[ARGS]";
constexpr std::string_view kToolResultsStart = "[TOOL_RESULTS]";
constexpr std::string_view kToolResultsEnd = "[/TOOL_RESULTS]";
constexpr std::string_view kThinkStart = "[THINK]";
constexpr std::string_view kThinkEnd = "[/THINK]";

std::unexpected<Error> Fail(Rule rule, std::string_view reason, std::size_t item = kNoItem) {
  return std::unexpected(Error{rule, reason, item});
}

tokenizer::TekkenModelSettings DefaultMistralV15Settings() {
  return tokenizer::TekkenModelSettings{
      .default_reasoning_effort = "high",
      .reasoning_effort_accepts_none = true,
      .reasoning_efforts = {"low", "high", "max"},
      .has_json_schema = true,
      .json_schema_accepts_none = false,
  };
}

std::expected<std::string, Error> ResolveReasoningEffort(
    const Conversation& c, const tokenizer::TekkenModelSettings& settings) {
  if (c.reasoning_effort.has_value()) {
    const std::string_view effort = *c.reasoning_effort;
    if (effort == "none" || !settings.AllowsReasoningEffort(effort)) {
      return Fail(Rule::kInvalid, "unsupported reasoning_effort for Mistral Tekken v15");
    }
    return std::string(effort);
  }
  if (c.enable_thinking.has_value() && !*c.enable_thinking) {
    return Fail(Rule::kUnsupported,
                "Mistral Tekken v15 does not support disabling reasoning via 'none'");
  }
  // accepts_none: true means omitting reasoning_effort falls back to default.
  if (!settings.default_reasoning_effort.empty()) {
    return settings.default_reasoning_effort;
  }
  return std::string{};
}

// Writes `[MODEL_SETTINGS]{...}[/MODEL_SETTINGS]` with top-level keys sorted
// alphabetically (`json_schema` before `reasoning_effort`) while preserving
// property order inside any `json_schema` object via bounded Writer::Json.
void WriteModelSettings(Writer& w, std::string_view effort,
                        const std::optional<base::json::Value>& json_schema) {
  const bool has_effort = !effort.empty();
  const bool has_schema = json_schema.has_value();
  if (!has_effort && !has_schema) return;
  w.Special(kSettingsStart);
  w.Text("{");
  bool first = true;
  if (has_schema) {
    w.Text("\"json_schema\": ");
    w.Json(*json_schema);
    first = false;
  }
  if (has_effort) {
    if (!first) w.Text(", ");
    std::string quoted;
    base::json::AppendQuoted(effort, quoted);
    w.Text("\"reasoning_effort\": ");
    w.Text(quoted);
  }
  w.Text("}");
  w.Special(kSettingsEnd);
}

// Writes a tool JSON object into `w`, inserting `"description": ""` inside
// `"function"` when the tool schema omits a description (matching
// mistral-common v15).
void WriteMistralToolJson(Writer& w, const base::json::Value& tool) {
  if (!tool.is_object()) {
    w.Json(tool);
    return;
  }
  bool has_function_missing_desc = false;
  for (std::size_t i = 0; i < tool.size(); ++i) {
    if (tool.key(i) == "function" && tool.member(i).is_object()) {
      const auto fn = tool.member(i);
      bool has_desc = false;
      for (std::size_t j = 0; j < fn.size(); ++j) {
        if (fn.key(j) == "description") {
          has_desc = true;
          break;
        }
      }
      if (!has_desc) has_function_missing_desc = true;
      break;
    }
  }
  if (!has_function_missing_desc) {
    w.Json(tool);
    return;
  }
  w.Text("{");
  for (std::size_t i = 0; i < tool.size(); ++i) {
    if (i > 0) w.Text(", ");
    std::string quoted_key;
    base::json::AppendQuoted(tool.key(i), quoted_key);
    w.Text(quoted_key);
    w.Text(": ");
    if (tool.key(i) == "function" && tool.member(i).is_object()) {
      const auto fn = tool.member(i);
      w.Text("{");
      for (std::size_t j = 0; j < fn.size(); ++j) {
        if (j > 0) w.Text(", ");
        std::string fn_key;
        base::json::AppendQuoted(fn.key(j), fn_key);
        w.Text(fn_key);
        w.Text(": ");
        w.Json(fn.member(j));
      }
      if (fn.size() > 0) w.Text(", ");
      w.Text("\"description\": \"\"");
      w.Text("}");
    } else {
      w.Json(tool.member(i));
    }
  }
  w.Text("}");
}

std::expected<void, Error> WriteSystemContent(Writer& w, const Content& content,
                                              std::size_t index) {
  if (const auto* parts = content.parts()) {
    for (const MessagePart& part : *parts) {
      const auto* t = std::get_if<TextPart>(&part);
      if (!t) return Fail(Rule::kUnsupported, "non-text content in system message", index);
      w.Text(t->text);
    }
    return {};
  }
  if (const auto& text = content.text()) {
    w.Text(*text);
  }
  return {};
}

std::expected<void, Error> WriteUserContent(Writer& w, const Content& content, std::size_t index) {
  if (const auto* parts = content.parts()) {
    for (const MessagePart& part : *parts) {
      if (const auto* t = std::get_if<TextPart>(&part)) {
        w.Text(t->text);
      } else if (std::holds_alternative<ImagePart>(part)) {
        return Fail(Rule::kUnsupported,
                    "Mistral Tekken v15 image grid rendering requires vision preprocessing", index);
      } else if (std::holds_alternative<AudioPart>(part) ||
                 std::holds_alternative<VideoPart>(part)) {
        return Fail(Rule::kUnsupported, "Mistral Tekken v15 audio/video parts are not yet wired",
                    index);
      } else {
        return Fail(Rule::kInvalid, "unexpected structured part in user message", index);
      }
    }
    return {};
  }
  if (const auto& text = content.text()) {
    w.Text(*text);
  }
  return {};
}

std::expected<void, Error> WriteToolResultContent(Writer& w, const Content& content,
                                                  std::size_t index) {
  if (const auto* parts = content.parts()) {
    for (const MessagePart& part : *parts) {
      if (const auto* t = std::get_if<TextPart>(&part)) {
        w.Text(t->text);
      } else if (std::holds_alternative<ImagePart>(part)) {
        return Fail(Rule::kUnsupported,
                    "Mistral Tekken v15 image grid rendering requires vision preprocessing", index);
      } else {
        return Fail(Rule::kUnsupported, "unsupported part in tool result message", index);
      }
    }
    return {};
  }
  if (const auto& text = content.text()) {
    w.Text(*text);
  }
  return {};
}

}  // namespace

std::expected<Rendered, Error> RenderMistralV15(const Conversation& c,
                                                const tokenizer::TekkenModelSettings& settings) {
  if (c.messages.empty()) {
    return Fail(Rule::kInvalid, "no messages");
  }
  auto effort = ResolveReasoningEffort(c, settings);
  if (!effort) return std::unexpected(effort.error());

  // Optional `json_schema` template variable (passed via chat_template_kwargs).
  std::optional<base::json::Value> json_schema;
  for (const auto& [k, v] : c.template_variables.values) {
    if (k == "json_schema" && !v.is_null()) {
      if (!settings.has_json_schema) {
        return Fail(Rule::kInvalid, "model_settings does not accept json_schema");
      }
      if (!v.is_object()) {
        return Fail(Rule::kInvalid, "json_schema must be a JSON object");
      }
      json_schema = v;
    }
  }

  Writer w(c.max_render_bytes);
  w.Special(kBos);

  // Leading system messages stay in place as separate [SYSTEM_PROMPT] blocks
  // right before [AVAILABLE_TOOLS] / [MODEL_SETTINGS], preserving the exact
  // reference wire layout without hoisting later system messages forward.
  std::size_t cursor = 0;
  while (cursor < c.messages.size() && c.messages[cursor].role == Role::kSystem) {
    w.Special(kSystemStart);
    if (auto ok = WriteSystemContent(w, c.messages[cursor].content, cursor); !ok)
      return std::unexpected(ok.error());
    w.Special(kSystemEnd);
    ++cursor;
  }

  // Reference mistral-common v15 order: [AVAILABLE_TOOLS] before [MODEL_SETTINGS],
  // emitted even when no user message is present.
  if (!c.tools.empty()) {
    w.Special(kToolsStart);
    w.Text("[");
    for (std::size_t ti = 0; ti < c.tools.size(); ++ti) {
      if (ti > 0) w.Text(", ");
      WriteMistralToolJson(w, c.tools[ti]);
    }
    w.Text("]");
    w.Special(kToolsEnd);
  }
  WriteModelSettings(w, *effort, json_schema);

  for (std::size_t i = cursor; i < c.messages.size();) {
    const Message& m = c.messages[i];
    switch (m.role) {
      case Role::kSystem:
        if (i > 0 && c.messages[i - 1].role == Role::kAssistant) {
          return Fail(Rule::kUnsupported,
                      "Mistral Tekken v15 does not support a system message immediately after an "
                      "assistant turn",
                      i);
        }
        w.Special(kSystemStart);
        if (auto ok = WriteSystemContent(w, m.content, i); !ok) return std::unexpected(ok.error());
        w.Special(kSystemEnd);
        ++i;
        break;
      case Role::kUser: {
        // Merge consecutive user messages with `\n\n` inside a single [INST]...[/INST].
        w.Special(kInstStart);
        bool first_user = true;
        while (i < c.messages.size() && c.messages[i].role == Role::kUser) {
          if (!first_user) w.Text("\n\n");
          if (auto ok = WriteUserContent(w, c.messages[i].content, i); !ok)
            return std::unexpected(ok.error());
          first_user = false;
          ++i;
        }
        w.Special(kInstEnd);
        break;
      }
      case Role::kAssistant: {
        if (m.reasoning_content && !m.reasoning_content->empty()) {
          w.Special(kThinkStart);
          w.Text(*m.reasoning_content);
          w.Special(kThinkEnd);
        }
        if (const auto* parts = m.content.parts()) {
          for (const MessagePart& part : *parts) {
            if (const auto* t = std::get_if<TextPart>(&part)) {
              w.Text(t->text);
            } else {
              return Fail(Rule::kUnsupported, "unsupported structured part in assistant message",
                          i);
            }
          }
        } else if (m.content.text()) {
          w.Text(*m.content.text());
        }
        for (const ToolCall& tc : m.tool_calls) {
          w.Special(kToolCalls);
          w.Text(tc.name);
          w.Special(kArgs);
          if (tc.arguments.is_null()) {
            w.Text("{}");
          } else {
            w.Json(tc.arguments);
          }
        }
        w.Special(kEos);
        ++i;
        break;
      }
      case Role::kTool:
        w.Special(kToolResultsStart);
        if (auto ok = WriteToolResultContent(w, m.content, i); !ok)
          return std::unexpected(ok.error());
        w.Special(kToolResultsEnd);
        ++i;
        break;
    }
  }

  if (c.add_generation_prompt) {
    w.Mark(BoundaryKind::kGenerationPrompt);
  }
  return w.Finish();
}

std::expected<Rendered, Error> RenderMistralV15(const Conversation& c) {
  return RenderMistralV15(c, DefaultMistralV15Settings());
}

}  // namespace llmp::chat
