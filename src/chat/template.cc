// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Choosing how a model's chat template renders (chat.h): a native renderer
// by hash or by probe equivalence, else the template through the
// interpreter, with the control tokens its own text placed marked and the
// generation prompt's boundary found by rendering without it.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "chat/chat.h"
#include "chat/jinja.h"
#include "chat/tool_calls.h"
#include "tokenizer/tokenizer.h"

namespace llmp::chat {
namespace {

std::string_view RoleName(Role role) {
  switch (role) {
    case Role::kSystem:
      return "system";
    case Role::kUser:
      return "user";
    case Role::kAssistant:
      return "assistant";
    case Role::kTool:
      return "tool";
  }
  return "user";
}

// The variables transformers' apply_chat_template passes: OpenAI-shaped
// messages (tool call arguments as objects, as vLLM passes them), `tools`
// and `documents` (none when absent), add_generation_prompt, the special
// tokens' texts, and the template options the conversation sets
// (enable_thinking also as `thinking`, which DeepSeek's templates read).
std::vector<std::pair<std::string, jinja::Input>> Variables(const Conversation& c,
                                                            const TokenFacts& tokens,
                                                            bool add_generation_prompt,
                                                            bool name_only = false) {
  using jinja::Input;
  std::vector<Input> messages;
  messages.reserve(c.messages.size());
  std::size_t group = 0;
  const Message* calls_owner = nullptr;
  for (std::size_t mi = 0; mi < c.messages.size(); ++mi) {
    const Message& m = c.messages[mi];
    if (!m.tool_calls.empty()) {
      group = mi;
      calls_owner = &m;
    } else if (m.role != Role::kTool) {
      calls_owner = nullptr;
    }
    // Every key in a qualified renderer's local view is rewritten together,
    // so client-supplied IDs cannot collide with these transient name keys.
    const auto key = [&](std::string_view name) {
      return std::to_string(group) + ":" + std::string(name);
    };
    // A tool result's function name: its call's, else the client's, else the
    // one name its group's unclaimed calls share (ProjectContent resolved all
    // three; they never disagree). Repeated same-name calls share it; no
    // arbitrary occurrence is recorded in the conversation.
    std::string_view result_name;
    if (m.role == Role::kTool) {
      result_name = m.tool_result_name;
      if (calls_owner != nullptr) {
        const auto& owned = calls_owner->tool_calls;
        if (m.resolved_tool_call && *m.resolved_tool_call < owned.size())
          result_name = owned[*m.resolved_tool_call].name;
        if (result_name.empty() && m.implied_name_call && *m.implied_name_call < owned.size())
          result_name = owned[*m.implied_name_call].name;
      }
    }
    std::vector<std::pair<std::string, Input>> fields;
    fields.emplace_back("role", Input::String(RoleName(m.role)));
    if (const auto* parts = m.content.parts()) {
      std::vector<Input> items;
      items.reserve(parts->size());
      for (const MessagePart& part : *parts) {
        if (const auto* t = std::get_if<TextPart>(&part)) {
          items.push_back(
              Input::Map({{"type", Input::String("text")}, {"text", Input::String(t->text)}}));
        } else if (std::holds_alternative<ImagePart>(part)) {
          items.push_back(Input::Map({{"type", Input::String("image")}}));
        } else if (std::holds_alternative<AudioPart>(part)) {
          items.push_back(Input::Map({{"type", Input::String("audio")}}));
        } else if (std::holds_alternative<VideoPart>(part)) {
          items.push_back(Input::Map({{"type", Input::String("video")}}));
        }
      }
      fields.emplace_back("content", Input::List(std::move(items)));
    } else {
      fields.emplace_back("content",
                          m.content.text() ? Input::String(*m.content.text()) : Input::None());
    }
    if (name_only && m.role == Role::kTool && calls_owner != nullptr) {
      if (!result_name.empty())
        fields.emplace_back("tool_call_id", Input::String(key(result_name)));
    } else {
      if (!m.tool_call_id.empty())
        fields.emplace_back("tool_call_id", Input::String(m.tool_call_id));
      // The function's name only as the client sent it (a legacy function
      // message's): transformers passes the message as given (D-067).
      if (!m.tool_result_name.empty())
        fields.emplace_back("name", Input::String(m.tool_result_name));
    }
    if (m.reasoning_content) {
      fields.emplace_back("reasoning_content", Input::String(*m.reasoning_content));
    }
    if (!m.tool_calls.empty()) {
      std::vector<Input> calls;
      calls.reserve(m.tool_calls.size());
      for (const ToolCall& call : m.tool_calls) {
        std::vector<std::pair<std::string, Input>> call_fields;
        if (name_only)
          call_fields.emplace_back("id", Input::String(key(call.name)));
        else if (!call.id.empty())
          call_fields.emplace_back("id", Input::String(call.id));
        call_fields.emplace_back("type", Input::String("function"));
        call_fields.emplace_back("function",
                                 Input::Map({{"name", Input::String(call.name)},
                                             {"arguments", Input::Json(call.arguments)}}));
        calls.push_back(Input::Map(std::move(call_fields)));
      }
      fields.emplace_back("tool_calls", Input::List(std::move(calls)));
    }
    messages.push_back(Input::Map(std::move(fields)));
  }
  std::vector<std::pair<std::string, Input>> v;
  v.emplace_back("messages", Input::List(std::move(messages)));
  if (c.tools.empty()) {
    v.emplace_back("tools", Input::None());
  } else {
    std::vector<Input> tools;
    tools.reserve(c.tools.size());
    for (const base::json::Value& t : c.tools) {
      tools.push_back(Input::Json(t));
    }
    v.emplace_back("tools", Input::List(std::move(tools)));
  }
  v.emplace_back("documents", Input::None());
  v.emplace_back("add_generation_prompt", Input::Bool(add_generation_prompt));
  if (tokens.bos) {
    v.emplace_back("bos_token", Input::String(*tokens.bos, true));
  }
  if (tokens.eos) {
    v.emplace_back("eos_token", Input::String(*tokens.eos, true));
  }
  // A kwarg set as sent (the two thinking names disagreeing) replaces the
  // option's own spelling of that name.
  const auto sent = [&](std::string_view name) {
    return std::ranges::any_of(c.template_variables.values,
                               [&](const auto& kv) { return kv.first == name; });
  };
  if (c.enable_thinking) {
    if (!sent("enable_thinking"))
      v.emplace_back("enable_thinking", Input::Bool(*c.enable_thinking));
    if (!sent("thinking")) v.emplace_back("thinking", Input::Bool(*c.enable_thinking));
  }
  if (c.reasoning_effort) {
    v.emplace_back("reasoning_effort", Input::String(*c.reasoning_effort));
  }
  if (c.preserve_thinking) {
    v.emplace_back("preserve_thinking", Input::Bool(*c.preserve_thinking));
  }
  for (const auto& [name, value] : c.template_variables.values) {
    v.emplace_back(name, Input::Json(value));
  }
  return v;
}

Error FromJinja(const jinja::Error& e) {
  Rule rule = Rule::kUnsupported;
  if (e.code == jinja::Code::kRaised || e.code == jinja::Code::kRuntime) {
    rule = Rule::kInvalid;  // what Jinja2 itself raises
  }
  Error out{rule, e.reason, kNoItem, e.line};
  out.cancelled = e.code == jinja::Code::kCancelled;
  return out;
}

// The control tokens in the template's own text: leftmost, longest.
class SpecialScanner {
 public:
  explicit SpecialScanner(const std::vector<std::string>& control) {
    for (const std::string& t : control) {
      if (t.empty()) {
        continue;
      }
      texts_.insert(t);
      first_[static_cast<unsigned char>(t[0])] = true;
      if (std::ranges::find(lengths_, t.size()) == lengths_.end()) {
        lengths_.push_back(t.size());
      }
    }
    std::ranges::sort(lengths_, std::greater<>());
    for (const std::size_t n : lengths_) {
      per_start_ += 16 + n;
    }
  }

  // What Scan costs at most, as bytes: each position a control token may
  // start at hashes a candidate of every length (16 a lookup besides).
  std::uint64_t Cost(std::string_view text, std::size_t offset, std::size_t length) const {
    std::uint64_t starts = 0;
    for (std::size_t at = offset; at < offset + length; ++at) {
      starts += first_[static_cast<unsigned char>(text[at])] ? 1 : 0;
    }
    return length + (starts * per_start_);
  }

  enum class End : std::uint8_t { kDone, kCancelled, kBound };
  // kCancelled when `cancelled` (asked every jinja::kCancelWorkBytes of
  // Cost's measure, as the interpreter asks) said to stop; kBound before
  // `out` would hold more than `max_specials`.
  End Scan(std::string_view text, std::size_t offset, std::size_t length,
           std::vector<tokenizer::SpecialSpan>& out, std::size_t max_specials,
           const std::function<bool()>* cancelled, std::uint64_t& work) const {
    const std::size_t end = offset + length;
    std::uint64_t next_check = work + jinja::kCancelWorkBytes;
    for (std::size_t at = offset; at < end;) {
      if (cancelled != nullptr && work >= next_check) {
        next_check = work + jinja::kCancelWorkBytes;
        if (*cancelled && (*cancelled)()) {
          return End::kCancelled;
        }
      }
      ++work;
      std::size_t found = 0;
      if (first_[static_cast<unsigned char>(text[at])]) {
        work += per_start_;
        for (const std::size_t n : lengths_) {
          if (n <= end - at && texts_.contains(text.substr(at, n))) {
            found = n;
            break;
          }
        }
      }
      if (found != 0) {
        if (out.size() >= max_specials) {
          return End::kBound;
        }
        out.push_back({at, found});
        at += found;
      } else {
        ++at;
      }
    }
    return End::kDone;
  }

 private:
  std::unordered_set<std::string_view> texts_;
  std::array<bool, 256> first_{};
  std::vector<std::size_t> lengths_;
  std::uint64_t per_start_ = 0;
};

// A probe's bounds: a family's template renders a probe in thousands of
// steps and well under a megabyte of work; one that needs more is no
// family's. A template reaching either differs from the family at its
// first probe, so registration renders a hostile template a handful of
// times at these bounds, not hundreds of times at the full ones.
constexpr jinja::Budget kProbeBudget{.max_steps = 500'000, .max_work_bytes = 16U << 20U};

// The next probe's budget: kProbeBudget, within what is left of kProbePool
// after `spent`. Every probe of a registration draws on that one pool, so a
// template that passes probe after probe, each just under kProbeBudget,
// costs no more than the pool; none once it is spent.
std::optional<jinja::Budget> ProbeBudget(jinja::Usage& spent) {
  if (spent.steps >= kProbePool.steps || spent.work_bytes >= kProbePool.work_bytes) {
    return std::nullopt;
  }
  return jinja::Budget{
      .max_steps = std::min(kProbeBudget.max_steps, kProbePool.steps - spent.steps),
      .max_work_bytes =
          std::min(kProbeBudget.max_work_bytes, kProbePool.work_bytes - spent.work_bytes),
      .usage = &spent,
      .cancelled = nullptr,
      .max_live_bytes = 0,
      .max_output_bytes = 0};
}

// A fixed clock for probes: no family renderer reads one.
constexpr jinja::CivilTime kProbeTime{.year = 2026,
                                      .month = 1,
                                      .day = 1,
                                      .hour = 0,
                                      .minute = 0,
                                      .second = 0,
                                      .weekday = 4,
                                      .yearday = 0};

// ----------------------------------------------------------- probe corpus

constexpr std::string_view kWeatherTool =
    R"({"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}})";
constexpr std::string_view kSearchTool =
    R"({"type": "function", "function": {"name": "search", "description": "Search the web <fast> & \"exact\".", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}})";
constexpr std::string_view kArgsParis = R"({"city": "Paris", "days": 3, "unit": "celsius"})";
constexpr std::string_view kArgsTokyo =
    R"({"city": "東京", "days": 3, "extra": {"nested": [1, 2.5, null, true], "s": "a\nb"}})";
constexpr std::string_view kArgsOslo = R"({"city": "Oslo"})";
// Arguments a client sent as JSON that is not an object: a string holding
// an object, a plain string, a list.
constexpr std::string_view kArgsString = R"(" {\"city\": \"Oslo\"} ")";
constexpr std::string_view kArgsPlain = R"("Oslo, 3 days")";
constexpr std::string_view kArgsList = R"(["Oslo", 3])";
// A tool whose properties are named like schema keys.
constexpr std::string_view kSchemaKeysTool =
    R"({"type": "function", "function": {"name": "lookup", "description": "Look up.", "parameters": {"type": "object", "properties": {"type": {"type": "string"}, "description": {"type": "string", "description": "what"}, "city": {"type": "string"}}, "required": ["type"]}}})";

// The documents the probe conversations' JSON points into.
struct ProbeDocs {
  base::json::Document weather;
  base::json::Document search;
  base::json::Document paris;
  base::json::Document tokyo;
  base::json::Document oslo;
  base::json::Document string;
  base::json::Document plain;
  base::json::Document list;
  base::json::Document schema_keys;
};

std::optional<ProbeDocs> ParseProbeDocs() {
  auto weather = base::json::Parse(kWeatherTool);
  auto search = base::json::Parse(kSearchTool);
  auto paris = base::json::Parse(kArgsParis);
  auto tokyo = base::json::Parse(kArgsTokyo);
  auto oslo = base::json::Parse(kArgsOslo);
  auto string = base::json::Parse(kArgsString);
  auto plain = base::json::Parse(kArgsPlain);
  auto list = base::json::Parse(kArgsList);
  auto schema_keys = base::json::Parse(kSchemaKeysTool);
  if (!weather || !search || !paris || !tokyo || !oslo || !string || !plain || !list ||
      !schema_keys) {
    return std::nullopt;
  }
  return ProbeDocs{std::move(*weather), std::move(*search), std::move(*paris),
                   std::move(*tokyo),   std::move(*oslo),   std::move(*string),
                   std::move(*plain),   std::move(*list),   std::move(*schema_keys)};
}

Message M(Role role, std::optional<std::string> content,
          std::optional<std::string> reasoning = std::nullopt, std::vector<ToolCall> calls = {}) {
  return Message{role, std::move(content), std::move(reasoning), std::move(calls)};
}

// Conversations that exercise every part of the supported families'
// formats: roles and their orders, tools, tool calls and results,
// reasoning, empty and missing content, Unicode and whitespace, and tags in
// content. Each is probed with thinking unset, on and off.
std::vector<Conversation> ProbeConversations(const ProbeDocs& d) {
  using R = Role;
  std::vector<Conversation> out;
  const auto add = [&](std::vector<Message> messages, bool tools = false, bool prompt = true) {
    Conversation c;
    c.messages = std::move(messages);
    if (tools) {
      c.tools = {d.weather.root(), d.search.root()};
    }
    c.add_generation_prompt = prompt;
    out.push_back(std::move(c));
  };
  add({M(R::kUser, "What is 2+2?")});
  add({M(R::kSystem, "You are a helpful assistant."), M(R::kUser, "Hello!")});
  add({M(R::kSystem, "Be brief."), M(R::kUser, "Hi"),
       M(R::kAssistant, "Hello! How can I help?", "The user greets me."),
       M(R::kUser, "Capital of France?")});
  add({M(R::kUser, "Hi"), M(R::kAssistant, "Hello!", "Greeting.")}, false, false);
  add({M(R::kSystem, "You can call tools."), M(R::kUser, "Weather in Paris and Tokyo for 3 days?"),
       M(R::kAssistant, "", "I need two weather calls.",
         {{"get_weather", d.paris.root(), {}, {}}, {"get_weather", d.tokyo.root(), {}, {}}}),
       M(R::kTool, R"({"temp": 21, "sky": "sunny"})"), M(R::kTool, R"({"temp": 18.5})"),
       M(R::kAssistant, "Paris: 21°C. Tokyo: 18.5°C.", "Summarize both."),
       M(R::kUser, "Thanks! Any news on umbrellas?")},
      true);
  add({M(R::kUser, "Find news about tokenizers.")}, true);
  add({M(R::kSystem, ""), M(R::kUser, "Find news.")}, true);
  add({M(R::kSystem, "Tools allowed."), M(R::kUser, "Weather?"),
       M(R::kAssistant, "Let me check.", std::nullopt, {{"get_weather", d.oslo.root(), {}, {}}}),
       M(R::kTool, "cold")},
      true);
  add({M(R::kSystem, "Réponds en français. 用中文也可以。"),
       M(R::kUser, "Tiếng Việt 😀 👨‍👩‍👧 \t tabs and  spaces  ")});
  add({M(R::kSystem, "  \n system with spaces 　"), M(R::kUser, "\n\n  question?  \n\x1c")});
  add({M(R::kUser, "Explain <think> and </think> and <tool_call> tags.")});
  add({M(R::kUser, std::nullopt)});
  add({M(R::kSystem, "First."), M(R::kSystem, "Second."), M(R::kUser, "Go.")});
  add({M(R::kUser, "one"), M(R::kUser, "two")});
  add({M(R::kTool, "orphan"), M(R::kUser, "What was that?")});
  add({M(R::kUser, "Count."), M(R::kAssistant, "One.", "First."),
       M(R::kAssistant, "Two.", "Second."), M(R::kUser, "Go on.")});
  add({M(R::kUser, "Hi"), M(R::kSystem, "Late rule."), M(R::kAssistant, "Hello.", "Greet."),
       M(R::kUser, "Bye")});
  add({M(R::kUser, "Hi")}, false, false);
  add({M(R::kSystem, "Just a system.")});
  add({M(R::kUser, "Real question"), M(R::kUser, "<tool_response>\nresult\n</tool_response>")});
  add({M(R::kUser, "<tool_response>x</tool_response>")});
  add({M(R::kUser, "Hi"), M(R::kAssistant, "Hello!", " "), M(R::kUser, "Bye"),
       M(R::kAssistant, "Bye!", "farewell")},
      false, false);
  add({M(R::kAssistant, "Hello, I am ready.", "Opening."), M(R::kUser, "Hi")});
  return out;
}

// Conversations where the variants of a family's template part (Template's
// probe_variants; Gemma 4's), probed first, as they tell those variants
// apart: tool calls whose arguments are not an object, which a variant may
// render, ignore or refuse; a system message without content, which one
// prints as `None`; a property named like a schema key (`type`,
// `description`), which one always filters out; and whitespace content
// beside tool results, after which one closes the turn.
std::vector<Conversation> VariantConversations(const ProbeDocs& d) {
  using R = Role;
  std::vector<Conversation> out;
  for (const base::json::Document* args : {&d.string, &d.plain, &d.list}) {
    Conversation c;
    c.messages = {M(R::kUser, "Weather in Oslo?"),
                  M(R::kAssistant, "", std::nullopt, {{"get_weather", args->root(), {}, {}}}),
                  M(R::kTool, "cold"), M(R::kUser, "Thanks.")};
    c.tools = {d.weather.root()};
    out.push_back(std::move(c));
  }
  Conversation none;
  none.messages = {M(R::kSystem, std::nullopt), M(R::kUser, "Hi")};
  out.push_back(std::move(none));
  Conversation keys;
  keys.messages = {M(R::kUser, "Look it up.")};
  keys.tools = {d.schema_keys.root()};
  out.push_back(std::move(keys));
  Conversation blank;
  blank.messages = {M(R::kUser, "Weather in Oslo?"),
                    M(R::kAssistant, "  ", std::nullopt, {{"get_weather", d.oslo.root(), {}, {}}}),
                    M(R::kTool, "cold"), M(R::kUser, "Thanks.")};
  blank.tools = {d.weather.root()};
  out.push_back(std::move(blank));
  return out;
}

// One probe: the native renderer and the template agree, or both refuse,
// or the native renderer does not implement the case (no evidence).
enum class Verdict : std::uint8_t { kSame, kBothRefuse, kSkip, kDiffer };

Verdict Probe(const Template& native, const jinja::Template& program, const TokenFacts& tokens,
              const Conversation& c, jinja::Usage& spent) {
  // A conversation the native boundary cannot project says nothing of the
  // template: no evidence either way.
  auto projected = ProjectContent(c, native.supports_tools, /*media=*/false, /*audio=*/false,
                                  /*mixed=*/false, native.tool_calls == &GemmaToolCalls());
  if (!projected) return Verdict::kSkip;
  const auto& resolved = *projected;
  const auto mine = native.render(resolved);
  if (!mine && mine.error().rule == Rule::kUnsupported) {
    return Verdict::kSkip;
  }
  const auto budget = ProbeBudget(spent);
  if (!budget) {
    return Verdict::kDiffer;  // the pool is spent: no family's template costs that much
  }
  auto theirs = program.Render(
      Variables(resolved, tokens, c.add_generation_prompt, native.tool_association_name_only),
      kProbeTime, *budget);
  if (mine && theirs) {
    return mine->text == theirs->text ? Verdict::kSame : Verdict::kDiffer;
  }
  if (!mine && !theirs &&
      (theirs.error().code == jinja::Code::kRaised ||
       theirs.error().code == jinja::Code::kRuntime)) {
    return Verdict::kBothRefuse;
  }
  return Verdict::kDiffer;
}

// Interpreted templates whose turns end in more than one way, so the
// end-of-turn probe below cannot read their stops: each one's stop texts,
// pinned to its exact bytes (docs/tokenizer.md, "Stop tokens").
struct PinnedStops {
  std::string_view sha256;
  std::array<std::string_view, 3> tokens;
};
// Harmony (gpt-oss): a turn ends in <|return|> (a final answer) or
// <|call|> (a tool call), with <|endoftext|> beside them: the three
// generation_config.json eos_token_id lists (200002, 200012, 199999).
// <|end|> closes a channel inside a turn (the analysis channel before the
// final one) and is not a stop. a4c9919c...: openai/gpt-oss-120b@b5c939de
// chat_template.jinja, ggml-org/gpt-oss-120b-GGUF@238abdd2 and
// ggml-org/gpt-oss-20b-GGUF@ef9b12f2 tokenizer.chat_template.
// GLM-4.7-Flash: an assistant turn carries no end token of its own (the next
// role's header, <|user|> or <|observation|>, closes it), so the probe finds
// none. The model ends a turn with <|endoftext|>, or by starting the next
// header: <|user|> (an answer) or <|observation|> (a tool call awaiting its
// result). They are the GGUF's eos, eot and eom token IDs 154820, 154827 and
// 154829 (llama.cpp lists exactly these three as end-of-generation tokens).
// d63ad536...: unsloth/GLM-4.7-Flash-GGUF@0d32489e tokenizer.chat_template,
// byte for byte zai-org/GLM-4.7-Flash@7dd20894's chat_template.jinja.
// Command-R 7B (12-2024): an assistant turn ends <|END_RESPONSE|><|END_OF_TURN_TOKEN|> (or
// <|END_ACTION|><|END_OF_TURN_TOKEN|> for a tool call), two control tokens in a row, which the
// probe would join into one unfindable stop. The one stop is <|END_OF_TURN_TOKEN|>, the GGUF's
// eos_token_id 255001 (llama.cpp lists it as an end-of-generation token). 3732db8c...:
// bartowski/c4ai-command-r7b-12-2024-GGUF@bfc7a934 default tokenizer.chat_template.
constexpr std::array<PinnedStops, 4> kPinnedStops{{
    {"a4c9919cbbd4acdd51ccffe22da049264b1b73e59055fa58811a99efbd7c8146",
     {"<|return|>", "<|call|>", "<|endoftext|>"}},
    {"d63ad536c3c81880043e22ec7fd08db42b4d8fb7c89c7138bc562bfa25281375",
     {"<|endoftext|>", "<|user|>", "<|observation|>"}},
    {"2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4",
     {"<|endoftext|>", "<|user|>", "<|observation|>"}},
    {"3732db8c378e5817a7b03183b0d80baaebce13a59b3a947336fd70572ce94ef3", {"<|END_OF_TURN_TOKEN|>"}},
}};

const PinnedStops* PinnedStopsFor(std::string_view sha256) {
  for (const PinnedStops& p : kPinnedStops) {
    if (p.sha256 == sha256) return &p;
  }
  return nullptr;
}

// Detects an interpreted template that unconditionally opens `<think>` (or
// `<think>\n`) at the generation prompt without reading `enable_thinking` or
// `thinking` (e.g. GLM-5.3). Returns the matching closing tag (`"</think>"` or
// `"</think>\n"`) so `enable_thinking: false` and `reasoning_effort: "none"`
// can close the opened think block cleanly at render time.
std::string ProbeUnconditionalThinkOpen(const jinja::Template& program, const TokenFacts& tokens,
                                        jinja::Usage& spent) {
  const auto budget = ProbeBudget(spent);
  if (!budget) return {};
  Conversation with_prompt;
  with_prompt.messages = {M(Role::kUser, "PROBE-USER")};
  with_prompt.add_generation_prompt = true;
  auto r_with = RenderInterpreted(program, with_prompt, tokens, kProbeTime, *budget);
  if (!r_with) return {};

  const auto budget2 = ProbeBudget(spent);
  if (!budget2) return {};
  Conversation without_prompt = with_prompt;
  without_prompt.add_generation_prompt = false;
  auto r_without = RenderInterpreted(program, without_prompt, tokens, kProbeTime, *budget2);
  if (!r_without || !std::string_view(r_with->text).starts_with(r_without->text)) return {};

  const std::string_view suffix = std::string_view(r_with->text).substr(r_without->text.size());
  if (suffix.ends_with("<think>")) return "</think>";
  if (suffix.ends_with("<think>\n")) return "</think>\n";
  return {};
}

// The end-of-turn token an interpreted template places after an assistant
// message's content, if any.
std::optional<std::string> EndOfTurn(const jinja::Template& program, const TokenFacts& tokens,
                                     jinja::Usage& spent) {
  const auto budget = ProbeBudget(spent);
  if (!budget) {
    return std::nullopt;
  }
  constexpr std::string_view kProbe = "PROBE-ASSISTANT-CONTENT";
  Conversation c;
  c.messages = {M(Role::kUser, "PROBE-USER"), M(Role::kAssistant, std::string(kProbe))};
  c.add_generation_prompt = false;
  auto r = RenderInterpreted(program, c, tokens, kProbeTime, *budget);
  if (!r) {
    return std::nullopt;
  }
  const std::size_t at = r->text.rfind(kProbe);
  if (at == std::string::npos) {
    return std::nullopt;
  }
  std::string stop;
  std::string first;
  std::size_t next_offset = 0;
  for (const tokenizer::SpecialSpan& s : r->specials) {
    if (stop.empty()) {
      if (s.offset >= at + kProbe.size()) {
        stop = r->text.substr(s.offset, s.length);
        first = stop;
        next_offset = s.offset + s.length;
      }
    } else if (s.offset == next_offset) {
      stop.append(r->text.substr(s.offset, s.length));
      next_offset = s.offset + s.length;
    } else {
      break;
    }
  }
  if (stop.empty()) return std::nullopt;
  // Adjacent spans join into one stop only where the join is one control
  // token; two control tokens in a row (Inkling 2's
  // <|content_model_end_sampling|><|end_message|>) end the turn at the
  // first, the token the model samples.
  const auto control = [&](const std::string& s) {
    return std::ranges::contains(tokens.control, s) || (tokens.eos && *tokens.eos == s);
  };
  if (stop != first && !control(stop) && control(first)) return first;
  return stop;
}

}  // namespace

TokenFacts TokenFacts::From(const tokenizer::Tokenizer& tokenizer) {
  TokenFacts facts;
  if (const auto bos = tokenizer.bos()) {
    facts.bos = std::string(tokenizer.Text(*bos));
  }
  if (const auto eos = tokenizer.eos()) {
    facts.eos = std::string(tokenizer.Text(*eos));
  }
  for (std::size_t id = 0; id < tokenizer.size(); ++id) {
    const auto t = static_cast<tokenizer::TokenId>(id);
    if (tokenizer.Kind(t) == tokenizer::TokenKind::kControl && !tokenizer.Text(t).empty()) {
      facts.control.emplace_back(tokenizer.Text(t));
    }
  }
  return facts;
}

std::expected<Rendered, Error> RenderInterpretedImpl(
    const jinja::Template& program, const Conversation& conversation, const TokenFacts& tokens,
    const std::optional<jinja::CivilTime>& now, jinja::Budget budget,
    bool tool_association_name_only, bool keep_structured);

// Probed trusted control tokens emitted by an interpreted template for a
// `{"type": "image"}` part in a structured `message.content` list (e.g.
// Inkling 2's `<|message_user|><|content_image|><|unused_200054|><|end_message|>`).
// Returns empty if the template does not render structured image parts or emits
// non-control text in the inserted block.
std::vector<std::string> ProbeStructuredImage(const jinja::Template& program,
                                              const TokenFacts& tokens, jinja::Usage& spent) {
  const auto b1 = ProbeBudget(spent);
  if (!b1) return {};
  constexpr std::string_view kProbe = "PROBE-IMG-TEXT";
  Conversation c_text;
  c_text.messages = {
      Message{.role = Role::kUser,
              .content = Content(std::vector<MessagePart>{TextPart{std::string(kProbe)}})}};
  c_text.add_generation_prompt = false;
  auto r_text = RenderInterpretedImpl(program, c_text, tokens, kProbeTime, *b1, false, true);
  if (!r_text || r_text->text.find(kProbe) == std::string::npos) return {};

  const auto b2 = ProbeBudget(spent);
  if (!b2) return {};
  Conversation c_img;
  c_img.messages = {Message{
      .role = Role::kUser,
      .content = Content(std::vector<MessagePart>{
          ImagePart{"image/png", "data:image/png;base64,AA=="}, TextPart{std::string(kProbe)}})}};
  c_img.add_generation_prompt = false;
  auto r_img = RenderInterpretedImpl(program, c_img, tokens, kProbeTime, *b2, false, true);
  if (!r_img || r_img->text.find(kProbe) == std::string::npos) return {};
  if (r_img->text.size() <= r_text->text.size()) return {};

  std::size_t pfx = 0;
  while (pfx < r_text->text.size() && r_text->text[pfx] == r_img->text[pfx]) ++pfx;
  // Snap pfx back to the start of any control token it splits (e.g.
  // `<|content_text|>` vs `<|content_image|>` sharing `<|content_`).
  for (const auto& s : r_img->specials) {
    if (s.offset < pfx && pfx < s.offset + s.length) {
      pfx = s.offset;
      break;
    }
  }
  std::size_t sfx = 0;
  while (pfx + sfx < r_text->text.size() &&
         r_text->text[r_text->text.size() - 1 - sfx] == r_img->text[r_img->text.size() - 1 - sfx]) {
    ++sfx;
  }
  const std::size_t diff_begin = pfx;
  std::size_t diff_end = r_img->text.size() - sfx;
  for (const auto& s : r_img->specials) {
    if (s.offset < diff_end && diff_end < s.offset + s.length) {
      diff_end = s.offset + s.length;
      break;
    }
  }
  if (diff_end <= diff_begin) return {};
  // Require the entire inserted image block to be contiguous trusted control tokens.
  std::vector<std::string> emitted;
  std::size_t covered = diff_begin;
  for (const auto& s : r_img->specials) {
    if (s.offset + s.length <= diff_begin) continue;
    if (s.offset >= diff_end) break;
    if (s.offset != covered || s.offset + s.length > diff_end) return {};
    emitted.emplace_back(r_img->text, s.offset, s.length);
    covered = s.offset + s.length;
  }
  return covered == diff_end ? emitted : std::vector<std::string>{};
}

bool MatchesStructuredWrap(std::span<const std::string> tokens, std::string_view begin,
                           std::string_view end) {
  if (begin.empty() || end.empty() || tokens.size() < 2) return false;
  for (std::size_t i = 0; i + 1 < tokens.size(); ++i) {
    if (tokens[i] != begin) continue;
    if (tokens[i + 1] == end) return true;
    if (i + 2 < tokens.size() && tokens[i + 2] == end) return true;
  }
  return false;
}

std::expected<Rendered, Error> RenderInterpretedImpl(
    const jinja::Template& program, const Conversation& conversation, const TokenFacts& tokens,
    const std::optional<jinja::CivilTime>& now, jinja::Budget budget,
    bool tool_association_name_only, bool keep_structured) {
  // Direct interpretation preserves the pinned source template semantics.
  // Serving resolves legacy associations before reaching this boundary; only
  // structured parts need projection here unless the caller preserved them for
  // a structured-content template.
  if (!keep_structured && std::ranges::any_of(conversation.messages, [](const auto& message) {
        return message.content.parts() != nullptr;
      })) {
    auto projected = ProjectContent(conversation);
    if (!projected) {
      return std::unexpected(projected.error());
    }
    return RenderInterpretedImpl(program, *projected, tokens, now, budget,
                                 tool_association_name_only, false);
  }

  // The scan for control tokens is charged to the rendering's work: to a
  // probe's budget, when it has one (an ordinary rendering's work is not
  // capped, D-102; the scan is linear in its output).
  const std::uint64_t max_work = budget.max_work_bytes != 0
                                     ? budget.max_work_bytes
                                     : std::numeric_limits<std::uint64_t>::max();
  jinja::Usage own;
  jinja::Usage& used = budget.usage != nullptr ? *budget.usage : own;
  const jinja::Usage before = used;
  budget.usage = &used;
  auto rendered = program.Render(Variables(conversation, tokens, conversation.add_generation_prompt,
                                           tool_association_name_only),
                                 now, budget);
  if (!rendered) {
    return std::unexpected(FromJinja(rendered.error()));
  }
  const SpecialScanner scanner(tokens.control);
  for (const auto& [offset, length] : rendered->trusted) {
    used.work_bytes += scanner.Cost(rendered->text, offset, length);
  }
  if (used.work_bytes - before.work_bytes > max_work) {
    return std::unexpected(
        Error{.rule = Rule::kUnsupported,
              .reason = "the template built or scanned more bytes than its bound"});
  }
  // The specials are held with the text and its trusted ranges until the
  // ranges are released: all three within the output bound, as the
  // interpreter keeps the text and ranges (a template repeating a short
  // control token would otherwise hold several times its output in spans).
  std::size_t bound = program.limits().max_output_bytes;
  if (budget.max_output_bytes != 0) {
    bound = std::min(bound, budget.max_output_bytes);
  }
  const std::size_t held =
      rendered->text.size() + (rendered->trusted.size() * sizeof(jinja::TextRange));
  const std::size_t max_specials = (bound - std::min(bound, held)) / sizeof(tokenizer::SpecialSpan);
  Rendered out;
  std::uint64_t scanned = 0;
  for (const auto& [offset, length] : rendered->trusted) {
    const auto end = scanner.Scan(rendered->text, offset, length, out.specials, max_specials,
                                  budget.cancelled, scanned);
    if (end == SpecialScanner::End::kCancelled) {
      Error cancelled{.rule = Rule::kUnsupported,
                      .reason = "the rendering was cancelled: its request ended"};
      cancelled.cancelled = true;
      return std::unexpected(cancelled);
    }
    if (end == SpecialScanner::End::kBound) {
      return std::unexpected(FromJinja(jinja::Error{
          .code = jinja::Code::kLimit,
          .reason = "the rendering and its control tokens are longer than its bound"}));
    }
  }
  std::vector<jinja::TextRange>().swap(rendered->trusted);  // released before the next rendering
  out.text = std::move(rendered->text);
  out.boundaries = std::move(rendered->boundaries);
  return out;
}

std::expected<Rendered, Error> RenderInterpreted(const jinja::Template& program,
                                                 const Conversation& conversation,
                                                 const TokenFacts& tokens,
                                                 const std::optional<jinja::CivilTime>& now,
                                                 jinja::Budget budget,
                                                 bool tool_association_name_only) {
  return RenderInterpretedImpl(program, conversation, tokens, now, budget,
                               tool_association_name_only, false);
}

bool ProbeEquivalent(const Template& native, const jinja::Template& program,
                     const TokenFacts& tokens, jinja::Usage* spent) {
  jinja::Usage own;
  jinja::Usage& pool = spent != nullptr ? *spent : own;
  const auto docs = ParseProbeDocs();
  if (!docs) {
    return false;
  }
  // Each conversation with thinking unset, on and off; each accepted
  // reasoning effort with thinking unset and on; preserve_thinking off.
  std::size_t same = 0;
  const auto probe = [&](const Conversation& c) {
    const Verdict v = Probe(native, program, tokens, c, pool);
    same += v == Verdict::kSame ? 1 : 0;
    return v != Verdict::kDiffer;
  };
  constexpr std::array<std::optional<bool>, 3> kThinking = {std::nullopt, true, false};
  std::vector<Conversation> conversations;
  if (native.probe_variants) {
    conversations = VariantConversations(*docs);
  }
  for (Conversation& c : ProbeConversations(*docs)) {
    conversations.push_back(std::move(c));
  }
  for (Conversation& c : conversations) {
    for (const std::optional<bool> thinking : kThinking) {
      c.enable_thinking = thinking;
      if (!probe(c)) {
        return false;
      }
      if (thinking == false) {
        continue;
      }
      for (const std::string_view effort : native.probe_efforts) {
        c.reasoning_effort = std::string(effort);
        if (!probe(c)) {
          return false;
        }
      }
      c.reasoning_effort.reset();
      c.preserve_thinking = false;
      if (!probe(c)) {
        return false;
      }
      c.preserve_thinking.reset();
    }
  }
  return same >= 30;
}

std::expected<ChatTemplate, std::string> ChatTemplate::ForText(std::string_view template_text,
                                                               TokenFacts tokens,
                                                               const jinja::Limits& limits) {
  ChatTemplate t;
  t.sha256_ = base::ToHex(base::Sha256().Update(template_text).Finish());
  t.tool_calls_ = ToolCallsForTemplate(t.sha256_);
  t.tokens_ = std::move(tokens);
  t.max_bytes_ = limits.max_output_bytes;
  t.max_live_bytes_ = limits.max_live_bytes;
  jinja::Usage probes;  // what every probe of this registration used (ProbeBudget)
  auto program = jinja::Template::Parse(template_text, limits);
  if (program) {
    // Kept beside a native renderer too, for the cases it does not implement.
    t.program_ = std::make_unique<jinja::Template>(std::move(*program));
    t.reads_ = t.program_->ReadVariables();
  }
  if (const Template* native = FindTemplate(t.sha256_)) {
    t.how_ = How::kNativeByHash;
    t.native_ = native;
  } else {
    if (!t.program_) {
      return std::unexpected(std::format(
          "its chat template (SHA-256 {}) has no native renderer and the interpreter does not "
          "accept it: {}, so it has no chat turns (D-067)",
          t.sha256_, program.error().ToString()));
    }
    for (const Template& family : NativeTemplates()) {
      if (ProbeEquivalent(family, *t.program_, t.tokens_, &probes)) {
        t.how_ = How::kNativeByProbe;
        t.native_ = &family;
        break;
      }
    }
  }
  if (t.native_ != nullptr) {
    t.tool_calls_ = t.native_->tool_calls;
    for (const std::string_view s : t.native_->stop.tokens) {
      t.stop_.emplace_back(s);
    }
    return t;
  }
  t.how_ = How::kInterpreted;
  t.structured_image_tokens_ = ProbeStructuredImage(*t.program_, t.tokens_, probes);
  if (!t.ReadsVariable("enable_thinking") && !t.ReadsVariable("thinking")) {
    t.unconditional_think_close_ = ProbeUnconditionalThinkOpen(*t.program_, t.tokens_, probes);
  }
  if (const PinnedStops* pinned = PinnedStopsFor(t.sha256_)) {
    for (const std::string_view s : pinned->tokens) {
      if (!s.empty()) t.stop_.emplace_back(s);
    }
    return t;
  }
  if (auto eot = EndOfTurn(*t.program_, t.tokens_, probes)) {
    t.stop_.push_back(std::move(*eot));
  }
  return t;
}

std::expected<ChatTemplate, std::string> ChatTemplate::ForTekkenV15(
    const tokenizer::TekkenModelSettings& settings, TokenFacts tokens,
    const jinja::Limits& limits) {
  ChatTemplate t;
  t.how_ = How::kNativeByHash;
  t.sha256_ = "tekken-v15";
  t.tool_calls_ = &MistralToolCalls();
  t.tokens_ = std::move(tokens);
  t.stop_.emplace_back("</s>");
  t.max_bytes_ = limits.max_output_bytes;
  t.max_live_bytes_ = limits.max_live_bytes;
  t.tekken_settings_ = settings;
  // Keep reads_ sorted (ReadsVariable uses std::ranges::binary_search).
  if (settings.has_json_schema) {
    t.reads_.emplace_back("json_schema");
  }
  if (!settings.reasoning_efforts.empty()) {
    t.reads_.emplace_back("reasoning_effort");
  }
  return t;
}

std::expected<std::shared_ptr<const base::json::Document>, std::string> ParseTemplateKwargs(
    std::string_view text, std::size_t max_depth) {
  auto parsed = base::json::Parse(text, {.max_depth = max_depth});
  if (!parsed)
    return std::unexpected("chat_template_kwargs is not JSON: " + parsed.error().ToString());
  auto doc = std::make_shared<const base::json::Document>(std::move(*parsed));
  const base::json::Value root = doc->root();
  if (!root.is_object()) return std::unexpected("chat_template_kwargs must be an object");
  for (std::size_t i = 0; i < root.size(); ++i) {
    const std::string_view name = root.key(i);
    const base::json::Value value = root.member(i);
    const auto at = [&](std::string_view what) {
      return std::string("chat_template_kwargs.") + std::string(name) + " " + std::string(what);
    };
    if (name == "messages" || name == "tools" || name == "documents" ||
        name == "add_generation_prompt" || name == "bos_token" || name == "eos_token") {
      return std::unexpected(at("is set by the request itself, not by chat_template_kwargs"));
    }
    if (name == "thinking" || name == "enable_thinking" || name == "preserve_thinking") {
      if (!value.is_bool()) return std::unexpected(at("must be a boolean"));
    } else if (name == "reasoning_effort") {
      if (!value.is_string() || !IsValidReasoningEffort(value.string())) {
        return std::unexpected(at("must be one of none, minimal, low, medium, high, xhigh, max"));
      }
    }
  }
  return doc;
}

std::expected<std::shared_ptr<const base::json::Document>, std::string> CopyTemplateKwargs(
    base::json::Value object, std::size_t max_depth) {
  if (!object.is_object()) return std::unexpected("chat_template_kwargs must be an object");
  std::string text;
  base::json::AppendValue(object, text);
  return ParseTemplateKwargs(text, max_depth);
}

std::expected<void, TemplateKwargsError> ApplyTemplateKwargs(
    const ChatTemplate& tmpl, std::string_view defaults,
    const std::shared_ptr<const base::json::Document>& request,
    const std::function<bool(std::string_view)>& effort_ok, std::size_t max_depth,
    Conversation& conversation) {
  std::shared_ptr<const base::json::Document> configured;
  if (!defaults.empty()) {
    auto parsed = ParseTemplateKwargs(defaults, max_depth);
    if (!parsed) {  // checked when the model's settings were resolved
      return std::unexpected(TemplateKwargsError{
          "the model's chat_template_kwargs setting is invalid: " + parsed.error(), "", true});
    }
    configured = std::move(*parsed);
  }
  struct Entry {
    std::string name;
    base::json::Value value;
    bool configured;  // from the model's own setting, not the request
  };
  std::vector<Entry> merged;
  const auto add = [&](const std::shared_ptr<const base::json::Document>& doc, bool from_setting) {
    if (!doc) return;
    const base::json::Value root = doc->root();
    for (std::size_t i = 0; i < root.size(); ++i) {
      const std::string_view name = root.key(i);
      const auto at = std::ranges::find_if(merged, [&](const Entry& m) { return m.name == name; });
      if (at != merged.end()) {
        at->value = root.member(i);
        at->configured = from_setting;
      } else {
        merged.push_back({std::string(name), root.member(i), from_setting});
      }
    }
  };
  add(configured, true);
  add(request, false);
  bool from_setting = false;  // the entry being applied
  const auto refuse = [&](std::string message, std::string_view name) {
    // A default the model's own template cannot take is the model's fault.
    if (from_setting) message = "the model's chat_template_kwargs setting: " + message;
    return std::unexpected(
        TemplateKwargsError{std::move(message), std::string(name), from_setting});
  };
  std::optional<bool> thinking_seen;
  bool disagree = false;  // `thinking` and `enable_thinking` set to different values
  TemplateVariables variables;
  for (const auto& [name, value, configured_entry] : merged) {
    from_setting = configured_entry;
    const bool synthetic_thinking = tmpl.closes_unconditional_think() && name == "enable_thinking";
    if (!tmpl.ReadsVariable(name) && !synthetic_thinking) {
      return refuse(std::format("chat_template_kwargs.{} is not a variable this model's chat "
                                "template reads",
                                name),
                    name);
    }
    if (name == "enable_thinking" || name == "thinking") {
      if (thinking_seen && *thinking_seen != value.boolean()) {
        disagree = true;
      }
      thinking_seen = value.boolean();
      conversation.enable_thinking = value.boolean();
      variables.values.emplace_back(name, value);
    } else if (name == "preserve_thinking") {
      conversation.preserve_thinking = value.boolean();
    } else if (name == "reasoning_effort") {
      if (!effort_ok(value.string())) {
        return refuse(std::format("chat_template_kwargs.reasoning_effort '{}' is not supported by "
                                  "this model's chat template",
                                  value.string()),
                      name);
      }
      conversation.reasoning_effort = std::string(value.string());
    } else {
      variables.values.emplace_back(name, value);
    }
  }
  // The two options are one in the conversation's fields (a template reads
  // either), so each given alone, or both agreeing, is set there. Given
  // different values, a template that reads both (DeepSeek's: `thinking`
  // wins) is handed each as sent, as transformers does.
  if (!disagree) {
    std::erase_if(variables.values, [](const auto& v) {
      return v.first == "thinking" || v.first == "enable_thinking";
    });
  } else {
    // The effective value for the runtime's own checks: `thinking` wins.
    for (const auto& [name, value] : variables.values)
      if (name == "thinking") conversation.enable_thinking = value.boolean();
  }
  if (!variables.values.empty()) {
    if (configured) variables.documents.push_back(configured);
    if (request) variables.documents.push_back(request);
    conversation.template_variables = std::move(variables);
  }
  return {};
}

bool ChatTemplate::ReadsVariable(std::string_view name) const {
  return std::ranges::binary_search(reads_, name, std::less<>());
}

ChatTemplate::ChatTemplate(ChatTemplate&&) noexcept = default;
ChatTemplate& ChatTemplate::operator=(ChatTemplate&&) noexcept = default;
ChatTemplate::~ChatTemplate() = default;

std::string_view ChatTemplate::name() const {
  if (tekken_settings_.has_value()) return "mistral-tekken-v15";
  return native_ != nullptr ? native_->name : std::string_view("interpreted");
}

namespace {

// A vision model's rendering (Conversation::MediaRender): each image's
// marker (kMediaMarker, its projection) replaced by its control tokens,
// `begin`, its rows (`begin` again, a placeholder the prompt's injected rows
// replace) and `end`, each marked as a special; the template's specials and
// boundaries after it moved by what it added. Exactly one marker an image:
// a conversation whose own text holds the marker is refused.
std::expected<Rendered, Error> ExpandMedia(Rendered in, const Conversation::MediaRender& media) {
  // Static reasons only (Error::reason).
  const auto refuse = [](std::string_view reason) {
    return std::unexpected(Error{.rule = Rule::kUnsupported, .reason = reason});
  };
  if (media.end.empty() && media.part_wraps.empty())
    return refuse("the vision model names no text around an image");
  std::vector<std::size_t> markers;
  for (std::size_t at = in.text.find(kMediaMarker); at != std::string::npos;
       at = in.text.find(kMediaMarker, at + kMediaMarker.size()))
    markers.push_back(at);
  // Each marker's spans (one each, or the render's per-part counts) and
  // their first rows' index.
  std::vector<std::size_t> first_span(markers.size() + 1, 0);
  if (!media.spans.empty() && media.spans.size() != markers.size())
    return refuse(
        "the conversation's text holds the media marker <__media__> besides its media's own");
  for (std::size_t m = 0; m < markers.size(); ++m) {
    const std::size_t spans = media.spans.empty() ? 1 : media.spans[m];
    if (spans == 0) return refuse("a media part takes no spans");
    first_span[m + 1] = first_span[m] + spans;
  }
  if (first_span[markers.size()] != media.rows.size())
    return refuse(
        "the conversation's text holds the media marker <__media__> besides its media's own");
  if (!media.span_text.empty() && media.span_text.size() != media.rows.size())
    return refuse("a media rendering's span texts differ from its spans");
  if (!media.part_wraps.empty() && media.part_wraps.size() != markers.size())
    return refuse("a media rendering's wraps differ from its parts");
  // Part m's wrap: its own, or the rendering's.
  const auto wrap_of = [&](std::size_t m) {
    struct View {
      std::string_view begin, end;
      bool wrap_clip;
      bool wrap_outer;
      bool after;
      bool embedded_boundaries;
      std::string_view outer_begin, outer_end;
    };
    if (media.part_wraps.empty())
      return View{media.begin, media.end, media.wrap_clip, media.wrap_outer,
                  false,       false,     media.begin,     media.end};
    const auto& w = media.part_wraps[m];
    return View{w.begin,
                w.end,
                w.wrap_clip,
                w.wrap_outer,
                w.timestamp_after,
                w.embedded_boundaries,
                w.outer_begin.empty() ? w.begin : w.outer_begin,
                w.outer_end.empty() ? w.end : w.outer_end};
  };
  for (const std::size_t at : markers)
    for (const auto& special : in.specials)
      if (special.offset < at + kMediaMarker.size() && at < special.offset + special.length)
        return refuse("a media marker inside a control token");
  Rendered out;
  out.boundaries = std::move(in.boundaries);
  std::size_t added = 0;
  for (std::size_t part = 0; part < markers.size(); ++part) {
    const auto wrap = wrap_of(part);
    if (wrap.end.empty()) return refuse("the vision model names no text around an image");
    const std::string_view placeholder = wrap.begin.empty() ? wrap.end : wrap.begin;
    if (wrap.wrap_outer &&
        __builtin_add_overflow(added, wrap.outer_begin.size() + wrap.outer_end.size(), &added))
      return refuse("the images' rows overflow the rendering");
    const std::string_view part_placeholder =
        !media.placeholder.empty() ? std::string_view(media.placeholder) : placeholder;
    for (std::size_t m = first_span[part]; m < first_span[part + 1]; ++m) {
      const std::uint64_t rows = media.rows[m];
      if (rows == 0) return refuse("a media span takes no rows");
      const std::size_t before = media.span_text.empty() ? 0 : media.span_text[m].size();
      const std::size_t brk =
          (!media.row_break.empty() && m > first_span[part]) ? media.row_break.size() : 0;
      if (__builtin_add_overflow(
              added,
              wrap.begin.size() + (rows * part_placeholder.size()) + wrap.end.size() + before + brk,
              &added))
        return refuse("the images' rows overflow the rendering");
    }
  }
  out.text.reserve(in.text.size() + added);
  out.specials.reserve(in.specials.size() + added);
  std::size_t from = 0;
  std::size_t next_special = 0;
  // The template's specials before `end` (of the input), moved to the
  // output's offsets.
  const auto copy_specials = [&](std::size_t end) {
    while (next_special < in.specials.size() && in.specials[next_special].offset < end) {
      auto special = in.specials[next_special++];
      special.offset = special.offset - from + out.text.size();
      out.specials.push_back(special);
    }
  };
  std::vector<std::pair<std::size_t, std::size_t>> moved;  // (input offset, output offset)
  for (std::size_t m = 0; m < markers.size(); ++m) {
    const std::size_t at = markers[m];
    copy_specials(at);
    moved.emplace_back(from, out.text.size());
    out.text.append(in.text, from, at - from);
    const auto mark = [&](std::string_view text) {
      out.specials.push_back({.offset = out.text.size(), .length = text.size()});
      out.text.append(text);
    };
    // Each span (an image, an audio window) in its own wrap, or a clip's
    // windows back to back in one (MediaRender::wrap_clip, mtmd's).
    const auto wrap = wrap_of(m);
    const std::string_view raw_placeholder = wrap.begin.empty() ? wrap.end : wrap.begin;
    const std::string_view placeholder =
        !media.placeholder.empty() ? std::string_view(media.placeholder) : raw_placeholder;
    if (wrap.wrap_outer && !wrap.outer_begin.empty()) mark(wrap.outer_begin);
    for (std::size_t span = first_span[m]; span < first_span[m + 1]; ++span) {
      if (!wrap.after && !media.span_text.empty()) out.text.append(media.span_text[span]);
      if (!media.row_break.empty() && span > first_span[m]) mark(media.row_break);
      if (!wrap.embedded_boundaries && !wrap.begin.empty() &&
          (!wrap.wrap_clip || span == first_span[m]))
        mark(wrap.begin);
      out.media.push_back(out.specials.size());
      for (std::uint32_t r = 0; r < media.rows[span]; ++r) mark(placeholder);
      if (!wrap.embedded_boundaries && (!wrap.wrap_clip || span + 1 == first_span[m + 1]))
        mark(wrap.end);
      if (wrap.after && !media.span_text.empty()) out.text.append(media.span_text[span]);
    }
    if (wrap.wrap_outer) mark(wrap.outer_end);
    from = at + kMediaMarker.size();
  }
  copy_specials(in.text.size() + 1);
  moved.emplace_back(from, out.text.size());
  out.text.append(std::string_view{in.text}.substr(from));
  // A boundary at input offset o is at o plus what the images before it
  // added (none falls inside a marker: a marker is a message's own text).
  for (auto& boundary : out.boundaries) {
    std::size_t shift_from = 0;
    std::size_t shift_to = 0;
    for (const auto& [input, output] : moved)
      if (input <= boundary.offset) {
        shift_from = input;
        shift_to = output;
      }
    boundary.offset = boundary.offset - shift_from + shift_to;
  }
  return out;
}

// Expand trusted template-emitted image slots `[begin, (optional placeholder),
// end]` into `begin`, `rows` placeholder specials, and `end` for interpreted
// templates that render structured `{"type": "image"}` content lists directly.
// Because `in.specials` only contains trusted template control tokens, literal
// wrap tokens inside untrusted user text are never matched.
std::expected<Rendered, Error> ExpandStructuredMedia(Rendered in,
                                                     const Conversation::MediaRender& media) {
  const auto refuse = [](std::string_view reason) {
    return std::unexpected(Error{.rule = Rule::kUnsupported, .reason = reason});
  };
  if (media.begin.empty() || media.end.empty())
    return refuse("the vision model names no text around an image");
  const auto span_text = [&](const tokenizer::SpecialSpan& s) {
    return std::string_view(in.text).substr(s.offset, s.length);
  };
  struct Slot {
    std::size_t begin_idx = 0;
    std::size_t end_idx = 0;
  };
  std::vector<Slot> slots;
  for (std::size_t i = 0; i < in.specials.size();) {
    if (span_text(in.specials[i]) == media.begin) {
      const std::size_t after_begin = in.specials[i].offset + in.specials[i].length;
      if (i + 1 < in.specials.size() && in.specials[i + 1].offset == after_begin &&
          span_text(in.specials[i + 1]) == media.end) {
        slots.push_back({.begin_idx = i, .end_idx = i + 1});
        i += 2;
        continue;
      }
      if (i + 2 < in.specials.size() && in.specials[i + 1].offset == after_begin &&
          in.specials[i + 2].offset == in.specials[i + 1].offset + in.specials[i + 1].length &&
          span_text(in.specials[i + 2]) == media.end) {
        slots.push_back({.begin_idx = i, .end_idx = i + 2});
        i += 3;
        continue;
      }
    }
    ++i;
  }
  std::vector<std::size_t> first_span(slots.size() + 1, 0);
  if (!media.spans.empty() && media.spans.size() != slots.size())
    return refuse("structured image rendering count disagrees with media parts");
  for (std::size_t m = 0; m < slots.size(); ++m) {
    const std::size_t spans = media.spans.empty() ? 1 : media.spans[m];
    if (spans == 0) return refuse("a media part takes no spans");
    first_span[m + 1] = first_span[m] + spans;
  }
  if (first_span[slots.size()] != media.rows.size())
    return refuse("structured image rendering count disagrees with media spans");

  const std::string_view placeholder = media.begin;
  std::size_t added = 0;
  for (std::size_t m = 0; m < slots.size(); ++m) {
    for (std::size_t span = first_span[m]; span < first_span[m + 1]; ++span) {
      const std::uint64_t rows = media.rows[span];
      if (rows == 0) return refuse("a media span takes no rows");
      if (__builtin_add_overflow(added, rows * placeholder.size(), &added))
        return refuse("the images' rows overflow the rendering");
    }
  }
  Rendered out;
  out.boundaries = std::move(in.boundaries);
  out.text.reserve(in.text.size() + added);
  out.specials.reserve(in.specials.size() + added);
  std::size_t from = 0;
  std::size_t next_special = 0;
  const auto copy_specials_until = [&](std::size_t stop_idx) {
    while (next_special < stop_idx) {
      auto special = in.specials[next_special++];
      special.offset = special.offset - from + out.text.size();
      out.specials.push_back(special);
    }
  };
  const auto mark = [&](std::string_view text) {
    out.specials.push_back({.offset = out.text.size(), .length = text.size()});
    out.text.append(text);
  };
  std::vector<std::pair<std::size_t, std::size_t>> moved;
  for (std::size_t m = 0; m < slots.size(); ++m) {
    const auto& slot = slots[m];
    const std::size_t slot_begin_off = in.specials[slot.begin_idx].offset;
    const std::size_t slot_end_off =
        in.specials[slot.end_idx].offset + in.specials[slot.end_idx].length;
    copy_specials_until(slot.begin_idx);
    moved.emplace_back(from, out.text.size());
    out.text.append(in.text, from, slot_begin_off - from);
    mark(media.begin);
    for (std::size_t span = first_span[m]; span < first_span[m + 1]; ++span) {
      out.media.push_back(out.specials.size());
      for (std::uint32_t r = 0; r < media.rows[span]; ++r) mark(placeholder);
    }
    mark(media.end);
    from = slot_end_off;
    next_special = slot.end_idx + 1;
  }
  copy_specials_until(in.specials.size());
  moved.emplace_back(from, out.text.size());
  out.text.append(std::string_view{in.text}.substr(from));
  for (auto& boundary : out.boundaries) {
    std::size_t shift_from = 0;
    std::size_t shift_to = 0;
    for (const auto& [input, output] : moved)
      if (input <= boundary.offset) {
        shift_from = input;
        shift_to = output;
      }
    boundary.offset = boundary.offset - shift_from + shift_to;
  }
  return out;
}

std::expected<Rendered, Error> MaybeCloseUnconditionalThink(Rendered out,
                                                            const Conversation& conversation,
                                                            std::string_view close_text,
                                                            const TokenFacts& tokens,
                                                            std::size_t max_bytes) {
  if (close_text.empty() || !conversation.add_generation_prompt) return out;
  const bool disable_thinking =
      (conversation.enable_thinking && !*conversation.enable_thinking) ||
      (conversation.reasoning_effort && *conversation.reasoning_effort == "none");
  if (!disable_thinking) return out;
  const std::string_view open_text =
      close_text.ends_with('\n') ? std::string_view("<think>\n") : std::string_view("<think>");
  if (!std::string_view(out.text).ends_with(open_text)) return out;
  std::size_t bound = max_bytes;
  if (conversation.max_render_bytes != 0) bound = std::min(bound, conversation.max_render_bytes);
  if (bound != 0 && (close_text.size() > bound || out.text.size() > bound - close_text.size())) {
    return std::unexpected(FromJinja(
        jinja::Error{.code = jinja::Code::kLimit,
                     .reason = "the rendering and its control tokens are longer than its bound"}));
  }
  const std::size_t close_offset = out.text.size();
  out.text.append(close_text);
  constexpr std::string_view kCloseTag = "</think>";
  if (std::ranges::find(tokens.control, kCloseTag) != tokens.control.end()) {
    const std::size_t needed_specials = (out.specials.size() + 1) * sizeof(tokenizer::SpecialSpan);
    if (bound != 0 && (needed_specials > bound || out.text.size() > bound - needed_specials)) {
      return std::unexpected(FromJinja(jinja::Error{
          .code = jinja::Code::kLimit,
          .reason = "the rendering and its control tokens are longer than its bound"}));
    }
    out.specials.push_back({.offset = close_offset, .length = kCloseTag.size()});
  }
  return out;
}

}  // namespace

std::expected<Rendered, Error> ChatTemplate::Render(const Conversation& conversation,
                                                    const std::optional<jinja::CivilTime>& now,
                                                    const std::function<bool()>* cancelled) const {
  if (conversation.continue_assistant) {
    // Only renderers with an explicit open-turn path can guarantee the
    // prefix survives unchanged. Never fall back to a closed Jinja turn.
    if (!native_ || !native_->supports_continuation || !conversation.template_variables.empty() ||
        tekken_settings_)
      return std::unexpected(Error{.rule = Rule::kUnsupported,
                                   .reason = "template cannot continue an assistant prefix"});
    if (conversation.messages.empty() || conversation.messages.back().role != Role::kAssistant ||
        conversation.add_generation_prompt)
      return std::unexpected(
          Error{.rule = Rule::kInvalid, .reason = "expected an open assistant turn"});
    const auto& last = conversation.messages.back();
    if (!last.tool_calls.empty() ||
        (last.content.parts() == nullptr && (!last.content.text() || last.content.text()->empty())))
      return std::unexpected(Error{.rule = Rule::kInvalid,
                                   .reason = "assistant prefix requires text without tool calls"});
  }
  const bool extract_gemma_native_calls = (tool_calls() == &GemmaToolCalls());
  if (HasStructuredContent(conversation, extract_gemma_native_calls)) {
    auto projected = ProjectContent(
        conversation, native_ == nullptr || native_->supports_tools, conversation.media != nullptr,
        conversation.media != nullptr && conversation.media->audio,
        conversation.media != nullptr && conversation.media->mixed, extract_gemma_native_calls);
    if (!projected) {
      return std::unexpected(projected.error());
    }
    if (conversation.media != nullptr && program_ != nullptr &&
        (native_ == nullptr || !conversation.template_variables.empty()) &&
        !conversation.media->audio && !conversation.media->video && !conversation.media->mixed &&
        conversation.media->part_wraps.empty() && !conversation.media->wrap_outer &&
        conversation.media->span_text.empty() && !conversation.media->wrap_clip &&
        MatchesStructuredWrap(structured_image_tokens_, conversation.media->begin,
                              conversation.media->end)) {
      bool has_structured_images = false;
      for (std::size_t i = 0; i < projected->messages.size() && i < conversation.messages.size();
           ++i) {
        const auto* orig_parts = conversation.messages[i].content.parts();
        if (orig_parts == nullptr || !projected->messages[i].tool_calls.empty()) continue;
        if (std::ranges::any_of(*orig_parts, [](const MessagePart& p) {
              return std::holds_alternative<ImagePart>(p);
            })) {
          has_structured_images = true;
          break;
        }
      }
      if (has_structured_images) {
        Conversation structured = std::move(*projected);
        for (std::size_t i = 0; i < structured.messages.size() && i < conversation.messages.size();
             ++i) {
          const auto* orig_parts = conversation.messages[i].content.parts();
          if (orig_parts == nullptr || !structured.messages[i].tool_calls.empty()) continue;
          if (std::ranges::any_of(*orig_parts, [](const MessagePart& p) {
                return std::holds_alternative<ImagePart>(p);
              })) {
            structured.messages[i].content = conversation.messages[i].content;
          }
        }
        auto rendered = RenderInterpretedImpl(
            *program_, structured, tokens_, now,
            jinja::Budget{.max_steps = 0,
                          .max_work_bytes = 0,
                          .usage = nullptr,
                          .cancelled = cancelled,
                          .max_live_bytes = conversation.max_live_bytes,
                          .max_output_bytes = conversation.max_render_bytes},
            native_ != nullptr && native_->tool_association_name_only, /*keep_structured=*/true);
        if (!rendered) return rendered;
        auto expanded = ExpandStructuredMedia(std::move(*rendered), *conversation.media);
        if (!expanded) return expanded;
        return MaybeCloseUnconditionalThink(std::move(*expanded), conversation,
                                            unconditional_think_close_, tokens_, max_bytes_);
      }
    }
    auto rendered = Render(*projected, now, cancelled);
    if (!rendered || conversation.media == nullptr) return rendered;
    return ExpandMedia(std::move(*rendered), *conversation.media);
  }
  if (tekken_settings_.has_value()) {
    return RenderMistralV15(conversation, *tekken_settings_);
  }
  if (native_ != nullptr && !conversation.template_variables.empty()) {
    // Variables only the template reads (CTK): its own text renders them.
    if (!program_) {
      return std::unexpected(
          Error{.rule = Rule::kUnsupported,
                .reason = "chat_template_kwargs need the template's interpreter"});
    }
  } else if (native_ != nullptr) {
    auto rendered = native_->render_with_now != nullptr
                        ? native_->render_with_now(conversation, now)
                        : native_->render(conversation);
    // A case the native renderer does not implement is the template's to
    // render (or refuse), unless it reached the output bound, which the
    // interpreter shares.
    if (conversation.continue_assistant || rendered ||
        rendered.error().rule != Rule::kUnsupported || rendered.error().bound || !program_) {
      return rendered;
    }
  }
  auto rendered =
      RenderInterpreted(*program_, conversation, tokens_, now,
                        jinja::Budget{.max_steps = 0,
                                      .max_work_bytes = 0,
                                      .usage = nullptr,
                                      .cancelled = cancelled,
                                      .max_live_bytes = conversation.max_live_bytes,
                                      .max_output_bytes = conversation.max_render_bytes},
                        native_ != nullptr && native_->tool_association_name_only);
  if (!rendered) return rendered;
  return MaybeCloseUnconditionalThink(std::move(*rendered), conversation,
                                      unconditional_think_close_, tokens_, max_bytes_);
}

}  // namespace llmp::chat
