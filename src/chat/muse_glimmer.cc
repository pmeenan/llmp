// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Native esc()-clean serving renderer for Muse Glimmer 1.5 30B
// (chat_template.jinja SHA-256 ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3).
//
// Upstream's Jinja template applies `esc()` to rewrite `<|`, `<image>`, and
// `<video>` into `< |`, `< image>`, and `< video>` inside caller text and tool
// schemas to prevent delimiter spoofing. Because llmpalooza isolates untrusted
// spans via Writer::Text (unmarked) and EncodeMarked (literal tokenization of
// unmarked spans), this renderer omits `esc()` body mangling so code edits,
// HTML/Markdown, and tokenizer prompts survive intact, while preserving
// header newline sanitization and XML attribute escaping. The unmodified
// upstream template remains available through RenderInterpreted for
// reference-parity verification.

#include <algorithm>
#include <cstddef>
#include <expected>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "chat/chat.h"
#include "chat/pyjson.h"
#include "chat/writer.h"

namespace llmp::chat {
namespace {

constexpr std::string_view kBos = "<|begin_of_text|>";
constexpr std::string_view kStart = "<|start|>";
constexpr std::string_view kMessage = "<|message|>";
constexpr std::string_view kEom = "<|eom|>";
constexpr std::string_view kEot = "<|eot|>";
constexpr std::string_view kPatch = "<|patch|>";
constexpr std::string_view kVideo = "<|video|>";

constexpr std::string_view kIdentity =
    "You are an open source large language model trained by Meta Superintelligence Labs";
constexpr std::string_view kDefaultCutoff = "2026-02-28";
constexpr std::string_view kDefaultDeferredMode = "tool_name_and_description";

std::unexpected<Error> Fail(Rule rule, std::string_view reason, std::size_t item = kNoItem) {
  return std::unexpected(Error{rule, reason, item});
}

// Sanitize header values against CR/LF injection (matches upstream esc_header
// minus the unnecessary `<|`, `<image>`, `<video>` body mangling).
std::string EscHeader(std::string_view value) {
  std::string out;
  out.reserve(value.size());
  for (const char ch : value) {
    out.push_back((ch == '\r' || ch == '\n') ? ' ' : ch);
  }
  return out;
}

// Escape XML attribute values (matches upstream esc_attr minus esc()).
std::string EscAttr(std::string_view value) {
  const std::string header = EscHeader(value);
  std::string out;
  out.reserve(header.size());
  for (const char ch : header) {
    switch (ch) {
      case '&':
        out += "&amp;";
        break;
      case '"':
        out += "&quot;";
        break;
      case '\'':
        out += "&#39;";
        break;
      case '<':
        out += "&lt;";
        break;
      case '>':
        out += "&gt;";
        break;
      default:
        out.push_back(ch);
        break;
    }
  }
  return out;
}

void ReplaceAll(std::string& s, std::string_view from, std::string_view to) {
  std::size_t pos = 0;
  while ((pos = s.find(from, pos)) != std::string::npos) {
    s.replace(pos, from.size(), to);
    pos += to.size();
  }
}

std::string NormalizeReasoningPhrase(std::string_view text) {
  std::string out(text);
  ReplaceAll(out, "Reasoning effort", "Reasoning strength");
  ReplaceAll(out, "Reasoning Effort", "Reasoning Strength");
  ReplaceAll(out, "reasoning effort", "reasoning strength");
  ReplaceAll(out, "REASONING EFFORT", "REASONING STRENGTH");
  return out;
}

bool ContainsCaseInsensitive(std::string_view haystack, std::string_view needle) {
  if (needle.empty()) return true;
  if (haystack.size() < needle.size()) return false;
  for (std::size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
    bool match = true;
    for (std::size_t j = 0; j < needle.size(); ++j) {
      unsigned char a = static_cast<unsigned char>(haystack[i + j]);
      unsigned char b = static_cast<unsigned char>(needle[j]);
      if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a + ('a' - 'A'));
      if (b >= 'A' && b <= 'Z') b = static_cast<unsigned char>(b + ('a' - 'A'));
      if (a != b) {
        match = false;
        break;
      }
    }
    if (match) return true;
  }
  return false;
}

std::optional<std::string_view> StringVar(const Conversation& c, std::string_view name) {
  for (const auto& [k, v] : c.template_variables.values) {
    if (k == name && v.is_string()) return v.string();
  }
  return std::nullopt;
}

std::optional<int> EffortBudget(std::string_view effort) {
  if (effort == "low") return 8;
  if (effort == "medium") return 32;
  if (effort == "high") return 256;
  if (effort == "xhigh") return 512;
  return std::nullopt;
}

void WriteContentRaw(const Message& m, Writer& w, bool* wrote_any = nullptr) {
  if (const auto* parts = m.content.parts()) {
    for (const auto& part : *parts) {
      if (std::holds_alternative<ImagePart>(part)) {
        w.Special(kPatch);
        if (wrote_any != nullptr) *wrote_any = true;
      } else if (std::holds_alternative<VideoPart>(part)) {
        w.Special(kVideo);
        if (wrote_any != nullptr) *wrote_any = true;
      } else if (const auto* tp = std::get_if<TextPart>(&part);
                 tp != nullptr && !tp->text.empty()) {
        w.Text(tp->text);
        if (wrote_any != nullptr) *wrote_any = true;
      }
    }
    return;
  }
  if (const auto& text = m.content.text(); text && !text->empty()) {
    w.Text(*text);
    if (wrote_any != nullptr) *wrote_any = true;
  }
}

std::string ContentTextRaw(const Message& m) {
  if (const auto* parts = m.content.parts()) {
    std::string out;
    for (const auto& part : *parts) {
      if (const auto* tp = std::get_if<TextPart>(&part)) out += tp->text;
    }
    return out;
  }
  const auto& text = m.content.text();
  return text ? *text : std::string{};
}

bool HasVisibleContent(const Message& m) {
  if (const auto* parts = m.content.parts()) {
    for (const auto& part : *parts) {
      if (std::holds_alternative<ImagePart>(part) || std::holds_alternative<VideoPart>(part)) {
        return true;
      }
      if (const auto* tp = std::get_if<TextPart>(&part); tp != nullptr && !tp->text.empty()) {
        return true;
      }
    }
    return false;
  }
  const auto& text = m.content.text();
  return text && !text->empty();
}

void AppendJsonString(std::string_view s, std::string& out) { base::json::AppendQuoted(s, out); }

void AppendFnLine(std::string_view name, base::json::Value fn, bool deferred,
                  std::string_view deferred_mode, std::string& out) {
  std::string_view desc;
  if (const auto d = fn.find("description"); d && d->is_string()) desc = d->string();
  const auto p = fn.find("parameters");
  if (deferred) {
    std::string full_desc;
    if (deferred_mode != "tool_name_only") {
      full_desc.assign(desc);
      full_desc += ' ';
    }
    full_desc += "[deferred: use tool_search to load full schema]";
    out += "\n{\"name\": ";
    AppendJsonString(name, out);
    out += ", \"description\": ";
    AppendJsonString(full_desc, out);
    out += ", \"defer_loading\": true}";
    return;
  }
  std::string params;
  if (!p || !p->is_object() || p->size() == 0) {
    params = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
  } else {
    AppendPythonJson(*p, params);
    if (!p->find("additionalProperties") && !params.empty() && params.back() == '}') {
      params.pop_back();
      params += ", \"additionalProperties\": false}";
    }
  }
  out += "\n{\"name\": ";
  AppendJsonString(name, out);
  out += ", \"description\": ";
  AppendJsonString(desc, out);
  out += ", \"parameters\": ";
  out += params;
  out += '}';
}

std::string BuildToolDefs(const std::vector<base::json::Value>& tools,
                          std::string_view deferred_mode) {
  std::string out;
  out +=
      "In this environment you have access to a set of tools you can use to answer the user's "
      "question.\n\n"
      "You can invoke a function by writing a \"<atem:function_calls>\" block like the "
      "following:\n"
      "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
      "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
      "</atem:invoke>\n</atem:function_calls>\n\n"
      "String and scalar parameters should be specified as is, while lists and objects should "
      "use JSON format. Note that spaces for string values are not stripped. The output is not "
      "expected to be valid XML and is parsed with regular expressions.\n"
      "Here are the functions available in JSONSchema format:\n";
  std::string meta;
  std::string fns;
  bool loose = false;
  for (const auto& tool : tools) {
    if (!tool.is_object()) continue;
    const auto type_val = tool.find("type");
    if (type_val && type_val->is_string() && type_val->string() == "namespace") {
      const auto ns_def_v = tool.find("defer_loading");
      const bool ns_deferred = ns_def_v && ns_def_v->is_bool() && ns_def_v->boolean();
      std::string_view ns_name;
      if (const auto n = tool.find("name"); n && n->is_string()) ns_name = n->string();
      std::string_view ns_desc_raw;
      if (const auto d = tool.find("description"); d && d->is_string()) ns_desc_raw = d->string();
      std::string ns_desc(ns_desc_raw);
      if (ns_deferred) {
        if (deferred_mode == "tool_name_only") {
          ns_desc = "[deferred: use tool_search to load descriptions and schemas]";
        } else {
          if (!ns_desc.empty()) ns_desc += ' ';
          ns_desc += "[deferred: use tool_search to discover functions]";
        }
      }
      meta += "\n{\"name\": ";
      AppendJsonString(ns_name, meta);
      meta += ", \"description\": ";
      AppendJsonString(ns_desc, meta);
      meta += ns_deferred ? ", \"has_deferred_functions\": true}" : "}";
      const auto members = tool.find("tools");
      if (members && members->is_array()) {
        bool any_t = false;
        bool any_f = false;
        for (std::size_t i = 0; i < members->size(); ++i) {
          const auto m = members->at(i);
          const auto mfn = (m.is_object() && m.find("function")) ? *m.find("function") : m;
          const auto d = mfn.is_object() ? mfn.find("defer_loading") : std::nullopt;
          const bool explicitly_false = d && d->is_bool() && !d->boolean();
          any_t = any_t || !explicitly_false;
          any_f = any_f || explicitly_false;
        }
        for (std::size_t i = 0; i < members->size(); ++i) {
          const auto m = members->at(i);
          const auto mfn = (m.is_object() && m.find("function")) ? *m.find("function") : m;
          if (!mfn.is_object()) continue;
          const auto d = mfn.find("defer_loading");
          const bool explicitly_false = d && d->is_bool() && !d->boolean();
          const bool explicitly_true = d && d->is_bool() && d->boolean();
          const bool eager = any_t && any_f && explicitly_false;
          if (!ns_deferred || eager || deferred_mode == "tool_name_only") {
            std::string_view mname;
            if (const auto n = mfn.find("name"); n && n->is_string()) mname = n->string();
            const std::string full_name = std::string(ns_name) + "." + std::string(mname);
            AppendFnLine(full_name, mfn, ns_deferred ? !eager : explicitly_true, deferred_mode,
                         fns);
          }
        }
      }
      continue;
    }
    const auto fn = tool.find("function") ? *tool.find("function") : tool;
    if (!fn.is_object()) continue;
    if (!loose) {
      meta += "\n{\"name\": \"\", \"description\": \"\"}";
      loose = true;
    }
    std::string_view fname;
    if (const auto n = fn.find("name"); n && n->is_string()) fname = n->string();
    const auto d = fn.find("defer_loading");
    const bool deferred = d && d->is_bool() && d->boolean();
    AppendFnLine(fname, fn, deferred, deferred_mode, fns);
  }
  out += "// Tool metadata";
  out += meta;
  out += "\n// Function schemas";
  out += fns;
  out +=
      "\n\nHere are examples of how to call functions in the tool set. To make parallel tool "
      "calls, emit each call as its own message (one tool call per message) in consecutive "
      "messages, as shown below:\n"
      "(If the tool namespace is not specified, invoke the function directly as "
      "`example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
      "to=example_tool_name_1.example_function_name_1\n\n"
      "<atem:function_calls>\n"
      "<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
      "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
      "</atem:invoke>\n</atem:function_calls>\n\n"
      "to=example_tool_name_2.example_function_name_2\n\n"
      "<atem:function_calls>\n"
      "<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
      "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
      "that can span\n\"multiple\" lines\n</atem:parameter>\n"
      "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
      "</atem:invoke>\n</atem:function_calls>\n\n"
      "Tool Use Constraints:\n"
      "You can only invoke one tool call in a single message. To invoke multiple tools in "
      "parallel, emit them across separate messages in the same assistant turn, one per message.";
  return out;
}

std::string BuildValidRecipients(const std::vector<base::json::Value>& tools) {
  std::vector<std::string> recipients{"\"self\"", "\"commentary\""};
  std::string out =
      "Use the appropriate recipient for each message:\n\n"
      "- \"self\": private reasoning and tool planning.\n"
      "- \"commentary\": user-visible intermediate updates while the assistant will continue "
      "working, including messages sent to the user before or between tool calls.\n";
  if (!tools.empty()) {
    std::vector<std::string> names;
    bool have_first = false;
    for (const auto& tool : tools) {
      if (!tool.is_object()) continue;
      const auto type_val = tool.find("type");
      if (type_val && type_val->is_string() && type_val->string() == "namespace") {
        if (const auto n = tool.find("name"); n && n->is_string()) {
          names.push_back(std::string(n->string()) + ".*");
        }
      } else if (!have_first) {
        const auto fn = tool.find("function") ? *tool.find("function") : tool;
        if (fn.is_object()) {
          if (const auto n = fn.find("name"); n && n->is_string()) {
            have_first = true;
            names.push_back("[func_name] (e.g., " + std::string(n->string()) + ")");
          }
        }
      }
    }
    std::ranges::sort(names);
    const auto [first, last] = std::ranges::unique(names);
    names.erase(first, last);
    for (const auto& name : names) {
      recipients.push_back("\"" + EscHeader(name) + "\"");
    }
    out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
  }
  recipients.emplace_back("\"user\"");
  out +=
      "- \"user\": messages that end the assistant turn, such as a completed response or "
      "clarification question that waits for the user's reply; do not use for pre-tool updates "
      "or partial responses.\n\n# Valid recipients: ";
  for (std::size_t i = 0; i < recipients.size(); ++i) {
    if (i > 0) out += ", ";
    out += recipients[i];
  }
  out += '.';
  return out;
}

void WriteAtemCall(const ToolCall& tc, Writer& w) {
  w.Text("<atem:function_calls>\n<atem:invoke name=\"");
  w.Text(EscAttr(tc.name));
  w.Text("\">\n");
  if (tc.arguments.is_object()) {
    for (std::size_t i = 0; i < tc.arguments.size(); ++i) {
      const std::string_view key = tc.arguments.key(i);
      const base::json::Value val = tc.arguments.member(i);
      w.Text("<atem:parameter name=\"");
      w.Text(EscAttr(key));
      w.Text("\">");
      switch (val.kind()) {
        case base::json::Kind::kTrue:
          w.Text("true");
          break;
        case base::json::Kind::kFalse:
          w.Text("false");
          break;
        case base::json::Kind::kNull:
          w.Text("null");
          break;
        case base::json::Kind::kString:
          // Preserve literal `<|`, `<image>`, `<video>`, and whitespace.
          w.Text(val.string());
          break;
        case base::json::Kind::kNumber:
        case base::json::Kind::kArray:
        case base::json::Kind::kObject: {
          std::string serialized;
          AppendPythonJson(val, serialized);
          w.Text(serialized);
          break;
        }
      }
      w.Text("</atem:parameter>\n");
    }
  }
  w.Text("</atem:invoke>\n</atem:function_calls>");
}

std::string ResolveToolName(const Conversation& c, const Message& m, std::size_t index) {
  if (!m.tool_result_name.empty()) return m.tool_result_name;
  if (m.resolved_tool_call || m.implied_name_call) {
    const auto assoc = m.resolved_tool_call ? m.resolved_tool_call : m.implied_name_call;
    for (std::size_t k = index; k-- > 0;) {
      if (c.messages[k].role == Role::kAssistant && !c.messages[k].tool_calls.empty()) {
        if (*assoc < c.messages[k].tool_calls.size() &&
            !c.messages[k].tool_calls[*assoc].name.empty()) {
          return c.messages[k].tool_calls[*assoc].name;
        }
        break;
      }
    }
  }
  if (!m.tool_call_id.empty()) {
    std::string matched;
    for (const auto& msg : c.messages) {
      for (const auto& tc : msg.tool_calls) {
        if (tc.id == m.tool_call_id && !tc.name.empty()) matched = tc.name;
      }
    }
    return matched.empty() ? m.tool_call_id : matched;
  }
  return {};
}

}  // namespace

std::expected<Rendered, Error> RenderMuseGlimmer15(const Conversation& c) {
  return RenderMuseGlimmer15(c, std::nullopt);
}

std::expected<Rendered, Error> RenderMuseGlimmer15(const Conversation& c,
                                                   const std::optional<jinja::CivilTime>& now) {
  if (HasStructuredContent(c)) {
    auto projected = ProjectContent(c);
    if (!projected) return std::unexpected(projected.error());
    return RenderMuseGlimmer15(*projected, now);
  }
  for (const auto& [k, v] : c.template_variables.values) {
    (void)v;
    if (k == "response_format") {
      return Fail(Rule::kUnsupported, "response_format json_schema requires interpreted template");
    }
  }
  std::string_view effort =
      c.reasoning_effort ? std::string_view(*c.reasoning_effort) : std::string_view("xhigh");
  if (effort == "none") effort = "xhigh";
  const auto budget = EffortBudget(effort);
  if (!budget) {
    return Fail(Rule::kInvalid,
                "Unsupported reasoning_effort: expected one of low, medium, high, xhigh");
  }
  const std::string_view cutoff_date = StringVar(c, "cutoff_date").value_or(kDefaultCutoff);
  std::optional<std::string> current_date;
  if (const auto explicit_date = StringVar(c, "current_date"); explicit_date) {
    current_date = std::string(*explicit_date);
  } else if (now) {
    current_date = std::format("{:04d}-{:02d}-{:02d}", now->year, now->month, now->day);
  }
  const std::string_view deferred_mode =
      StringVar(c, "deferred_render_mode").value_or(kDefaultDeferredMode);

  Writer w(c.max_render_bytes);
  w.Special(kBos);

  std::size_t start_idx = 0;
  std::optional<std::string> instructions;
  if (!c.messages.empty() && c.messages[0].role == Role::kSystem) {
    const std::string raw = ContentTextRaw(c.messages[0]);
    if (!raw.empty()) instructions = NormalizeReasoningPhrase(raw);
    start_idx = 1;
  }

  std::vector<std::string> sys_parts;
  sys_parts.emplace_back(kIdentity);
  sys_parts.push_back("Knowledge cutoff: " + std::string(cutoff_date) + ".");
  if (current_date && !current_date->empty()) {
    sys_parts.push_back("Current date: " + std::string(*current_date) + ".");
  }
  if (instructions && !instructions->empty()) {
    sys_parts.push_back(*instructions);
  }
  if (!c.tools.empty()) {
    sys_parts.push_back(BuildToolDefs(c.tools, deferred_mode));
  }
  if (!instructions || !ContainsCaseInsensitive(*instructions, "reasoning strength:")) {
    sys_parts.push_back("Reasoning strength: " + std::to_string(*budget) + ".");
  }
  sys_parts.push_back(BuildValidRecipients(c.tools));

  w.Special(kStart);
  w.Text("system");
  w.Special(kMessage);
  for (std::size_t i = 0; i < sys_parts.size(); ++i) {
    if (i > 0) w.Text("\n\n");
    w.Text(sys_parts[i]);
  }
  w.Special(kEot);

  for (std::size_t i = start_idx; i < c.messages.size(); ++i) {
    const Message& m = c.messages[i];
    const bool same_next = (i + 1 < c.messages.size() && c.messages[i + 1].role == m.role);
    const std::string_view end_tok = same_next ? kEom : kEot;
    switch (m.role) {
      case Role::kSystem:
        w.Special(kStart);
        w.Text("system");
        w.Special(kMessage);
        WriteContentRaw(m, w);
        w.Special(kEot);
        break;
      case Role::kUser:
        w.Special(kStart);
        w.Text("user");
        w.Special(kMessage);
        WriteContentRaw(m, w);
        w.Special(kEot);
        break;
      case Role::kTool: {
        const std::string tname = ResolveToolName(c, m, i);
        if (tname.empty()) {
          return Fail(Rule::kInvalid, "tool message has no name and no matching tool_call_id", i);
        }
        w.Special(kStart);
        w.Text("tool ");
        w.Text(EscHeader(tname));
        w.Special(kMessage);
        w.Text("<tool_output name=\"");
        w.Text(EscAttr(tname));
        w.Text("\">\n");
        WriteContentRaw(m, w);
        w.Text("\n</tool_output>");
        w.Special(kEot);
        break;
      }
      case Role::kAssistant: {
        const bool has_reasoning = m.reasoning_content && !m.reasoning_content->empty();
        if (has_reasoning) {
          w.Special(kStart);
          w.Text("assistant to=self");
          w.Special(kMessage);
          w.Text(*m.reasoning_content);
          w.Special(kEom);
        }
        const bool has_body = HasVisibleContent(m);
        if (!m.tool_calls.empty()) {
          if (has_body) {
            w.Special(kStart);
            w.Text("assistant to=commentary");
            w.Special(kMessage);
            WriteContentRaw(m, w);
            w.Special(kEom);
          }
          for (std::size_t k = 0; k < m.tool_calls.size(); ++k) {
            const ToolCall& tc = m.tool_calls[k];
            if (!tc.arguments.is_object()) {
              return Fail(Rule::kInvalid,
                          "Muse Glimmer 1.5 requires tool_call.arguments to be a JSON object", i);
            }
            w.Special(kStart);
            w.Text("assistant to=");
            w.Text(EscHeader(tc.name));
            w.Special(kMessage);
            WriteAtemCall(tc, w);
            w.Special(k + 1 == m.tool_calls.size() ? end_tok : kEom);
          }
        } else if (has_body || !has_reasoning) {
          w.Special(kStart);
          w.Text("assistant to=user");
          w.Special(kMessage);
          WriteContentRaw(m, w);
          w.Special(kEot);
        }
        break;
      }
    }
  }

  if (c.add_generation_prompt) {
    w.Mark(BoundaryKind::kGenerationPrompt);
    w.Special(kStart);
    w.Text("assistant");
  }
  return w.Finish();
}

}  // namespace llmp::chat
