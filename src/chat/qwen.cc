// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Qwen3.8 Flash Next's chat format, as the NVFP4 checkpoint's
// chat_template.jinja (SHA-256 c3cf9e34...) renders it through Hugging Face
// transformers, and Qwen-Image 2.1's text-to-image prompt. Written from the
// format, not translated from the template (docs/tokenizer.md).

#include <algorithm>
#include <array>
#include <cstddef>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "chat/chat.h"
#include "chat/writer.h"
#include "tokenizer/tokenizer.h"

namespace llmp::chat {
namespace {

constexpr std::string_view kImStart = "<|im_start|>";
constexpr std::string_view kImEnd = "<|im_end|>";
constexpr std::string_view kThinkStart = "<think>";
constexpr std::string_view kThinkEnd = "</think>";
constexpr std::string_view kToolCall = "<tool_call>";
constexpr std::string_view kToolCallEnd = "</tool_call>";
constexpr std::string_view kToolResponse = "<tool_response>";
constexpr std::string_view kToolResponseEnd = "</tool_response>";

constexpr std::string_view kEffortXhigh =
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
    "assumptions, "
    "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the "
    "final "
    "answer.";
constexpr std::string_view kEffortLow =
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the "
    "conclusion without unnecessary elaboration.";

constexpr std::string_view kToolInstructions =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</"
    "parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can "
    "span\nmultiple "
    "lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block "
    "must be "
    "nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the "
    "function "
    "call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current "
    "knowledge and do not tell the user about function calls\n</IMPORTANT>";

std::unexpected<Error> Fail(Rule rule, std::string_view reason, std::size_t item = kNoItem) {
  return std::unexpected(Error{rule, reason, item});
}

std::string_view Content(const Message& m) {
  return PythonStrip(m.content.text() ? *m.content.text() : std::string_view());
}

// Where Unsloth's GGUF template (SHA-256 12827f24...) parts from the
// checkpoint's (docs/tokenizer.md).
struct Variant {
  bool merge_leading_systems = false;   // every leading system message, joined by \n
  bool high_is_xhigh = false;           // reasoning_effort `high` taken as `xhigh`
  bool require_query = true;            // no user query is an error, not the last message
  bool blank_string_arguments = false;  // blank string arguments render no parameters
};

std::expected<Rendered, Error> RenderQwen(const Conversation& c, const Variant& variant) {
  if (HasStructuredContent(c)) {
    auto projected = ProjectContent(c);
    if (!projected) {
      return std::unexpected(projected.error());
    }
    return RenderQwen(*projected, variant);
  }
  if (c.messages.empty()) {
    return Fail(Rule::kInvalid, "no messages");
  }
  std::string_view instructions;
  if (!c.enable_thinking || *c.enable_thinking) {
    std::string_view effort = c.reasoning_effort ? std::string_view(*c.reasoning_effort) : "xhigh";
    if (variant.high_is_xhigh && effort == "high") {
      effort = "xhigh";
    }
    if (effort == "xhigh") {
      instructions = kEffortXhigh;
    } else if (effort == "low") {
      instructions = kEffortLow;
    } else if (effort != "medium") {
      return Fail(Rule::kInvalid, "reasoning_effort other than xhigh, medium or low");
    }
  }
  const bool preserve = !c.preserve_thinking || *c.preserve_thinking;

  // The leading system messages the template takes as the system prompt.
  std::size_t systems = 0;
  std::string system;
  for (const Message& m : c.messages) {
    if (m.role != Role::kSystem || (systems == 1 && !variant.merge_leading_systems)) {
      break;
    }
    if (!m.tool_calls.empty() || m.reasoning_content) {
      return Fail(Rule::kUnsupported,
                  "tool calls or reasoning on a message that is not the assistant's", systems);
    }
    if (const std::string_view content = Content(m); !content.empty()) {
      if (!system.empty()) {
        system += '\n';
      }
      system += content;
    }
    ++systems;
  }

  Writer w(c.max_render_bytes);
  if (!c.tools.empty()) {
    w.Special(kImStart);
    w.Text("system\n");
    if (!instructions.empty()) {
      w.Text(instructions);
      w.Text("\n\n");
    }
    w.Text("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for (const base::json::Value tool : c.tools) {
      w.Text("\n");
      w.Json(tool);
    }
    w.Text("\n</tools>");
    w.TextWithTokens(kToolInstructions, {kToolCall, kToolCallEnd});
    if (!system.empty()) {
      w.Text("\n\n");
      w.Text(system);
    }
    w.Special(kImEnd);
    w.Text("\n");
  } else if (!system.empty() || !instructions.empty()) {
    w.Special(kImStart);
    w.Text("system\n");
    w.Text(instructions);
    if (!system.empty() && !instructions.empty()) {
      w.Text("\n\n");
    }
    w.Text(system);
    w.Special(kImEnd);
    w.Text("\n");
  }
  w.Mark(BoundaryKind::kPrefixEnd);

  // The last user query: the last user message that is not only a tool
  // response.
  std::optional<std::size_t> last_query;
  for (std::size_t i = c.messages.size(); i-- > 0;) {
    if (c.messages[i].role != Role::kUser) {
      continue;
    }
    const std::string_view content = Content(c.messages[i]);
    if (!(content.starts_with(kToolResponse) && content.ends_with(kToolResponseEnd))) {
      last_query = i;
      break;
    }
  }
  if (!last_query) {
    if (variant.require_query) {
      return Fail(Rule::kInvalid, "no user query in the messages");
    }
    last_query = c.messages.size() - 1;
  }

  for (std::size_t i = systems; i < c.messages.size(); ++i) {
    const Message& m = c.messages[i];
    const std::string_view content = Content(m);
    if (m.role != Role::kAssistant && (!m.tool_calls.empty() || m.reasoning_content)) {
      return Fail(Rule::kUnsupported,
                  "tool calls or reasoning on a message that is not the assistant's", i);
    }
    switch (m.role) {
      case Role::kSystem:
        return Fail(Rule::kInvalid, "a system message after the first", i);
      case Role::kUser:
        w.Special(kImStart);
        w.Text("user\n");
        w.Text(content);
        w.Special(kImEnd);
        w.Text("\n");
        break;
      case Role::kAssistant: {
        if (c.continue_assistant && i + 1 == c.messages.size())
          w.Mark(BoundaryKind::kGenerationPrompt);
        const std::string_view reasoning = PythonStrip(
            m.reasoning_content ? std::string_view(*m.reasoning_content) : std::string_view());
        w.Special(kImStart);
        w.Text("assistant\n");
        if (preserve || i > *last_query) {
          w.Special(kThinkStart);
          w.Text("\n");
          w.Text(reasoning);
          w.Text("\n");
          w.Special(kThinkEnd);
          w.Text("\n\n");
        }
        if (c.continue_assistant && i + 1 == c.messages.size()) {
          if (!m.content.text() || !m.tool_calls.empty())
            return Fail(Rule::kInvalid, "expected assistant text", i);
          w.Text(*m.content.text());
          return w.Finish();
        }
        w.Text(content);
        for (std::size_t k = 0; k < m.tool_calls.size(); ++k) {
          const ToolCall& call = m.tool_calls[k];
          const bool blank = variant.blank_string_arguments && call.arguments.is_string() &&
                             PythonStrip(call.arguments.string()).empty();
          if (!call.arguments.is_object() && !blank) {
            return Fail(Rule::kInvalid, "tool call arguments are not an object", i);
          }
          if (k != 0) {
            w.Text("\n");
          } else if (!content.empty()) {
            w.Text("\n\n");
          }
          w.Special(kToolCall);
          w.Text("\n<function=");
          w.Text(call.name);
          w.Text(">\n");
          for (std::size_t a = 0; !blank && a < call.arguments.size(); ++a) {
            const base::json::Value v = call.arguments.member(a);
            w.Text("<parameter=");
            w.Text(call.arguments.key(a));
            w.Text(">\n");
            if (v.is_string()) {
              w.Text(v.string());
            } else {
              w.Json(v);
            }
            w.Text("\n</parameter>\n");
          }
          w.Text("</function>\n");
          w.Special(kToolCallEnd);
        }
        w.Special(kImEnd);
        w.Text("\n");
        break;
      }
      case Role::kTool: {
        if (i > 0 && c.messages[i - 1].role != Role::kTool) {
          w.Special(kImStart);
          w.Text("user");
        }
        w.Text("\n");
        w.Special(kToolResponse);
        w.Text("\n");
        w.Text(content);
        w.Text("\n");
        w.Special(kToolResponseEnd);
        if (i + 1 == c.messages.size() || c.messages[i + 1].role != Role::kTool) {
          w.Special(kImEnd);
          w.Text("\n");
        }
        break;
      }
    }
    w.Mark(BoundaryKind::kMessageEnd);
  }
  if (c.add_generation_prompt) {
    w.Mark(BoundaryKind::kGenerationPrompt);
    w.Special(kImStart);
    w.Text("assistant\n");
    w.Special(kThinkStart);
    if (c.enable_thinking && !*c.enable_thinking) {
      w.Text("\n\n");
      w.Special(kThinkEnd);
      w.Text("\n\n");
    } else {
      w.Text("\n");
    }
  }
  return w.Finish();
}

}  // namespace

std::expected<Rendered, Error> RenderQwen38(const Conversation& c) { return RenderQwen(c, {}); }

std::expected<Rendered, Error> RenderQwen38Unsloth(const Conversation& c) {
  return RenderQwen(c, {.merge_leading_systems = true,
                        .high_is_xhigh = true,
                        .require_query = false,
                        .blank_string_arguments = true});
}

namespace {
constexpr std::string_view kImageSystem = "Comprehend and analyze the provided prompt.";
constexpr std::string_view kImageSystemRole = "system\n";
constexpr std::string_view kImageUserRole = "user\n";
constexpr std::string_view kImageAssistantRole = "assistant\n";
constexpr std::size_t kQwenImageFraming = (3 * kImStart.size()) + (2 * kImEnd.size()) +
                                          kImageSystemRole.size() + kImageUserRole.size() +
                                          kImageAssistantRole.size() + kImageSystem.size() + 2;
constexpr std::size_t kMingImageFraming = 256;
constexpr std::size_t kImageFraming =
    kQwenImageFraming > kMingImageFraming ? kQwenImageFraming : kMingImageFraming;
constexpr std::string_view kVisionStart = "<|vision_start|>";
constexpr std::string_view kImagePad = "<|image_pad|>";
constexpr std::string_view kVisionEnd = "<|vision_end|>";
// Per condition image: " <image10><|vision_start|><|image_pad|><|vision_end|>" (upper bound 64B).
constexpr std::size_t kImageTagBound = 64;
}  // namespace

std::uint64_t ImagePromptBytesBound(std::size_t n) {
  const auto input = std::max(n, std::size_t{1});
  return input > UINT64_MAX - kImageFraming ? UINT64_MAX : input + kImageFraming;
}

std::uint64_t ImageEditPromptBytesBound(std::size_t prompt_bytes, std::size_t image_count) {
  const auto base = ImagePromptBytesBound(prompt_bytes);
  if (base == UINT64_MAX) return UINT64_MAX;
  std::uint64_t extra = 0;
  if (__builtin_mul_overflow(std::uint64_t{image_count}, std::uint64_t{kImageTagBound}, &extra) ||
      __builtin_add_overflow(base, extra, &extra)) {
    return UINT64_MAX;
  }
  return extra;
}

std::expected<ImagePrompt, Error> RenderQwenImagePrompt(std::string_view prompt) {
  return RenderQwenImageEditPrompt(prompt, 0);
}

std::expected<ImagePrompt, Error> RenderQwenImageEditPrompt(std::string_view prompt,
                                                            std::size_t image_count) {
  const auto bound = ImageEditPromptBytesBound(prompt.size(), image_count);
  if (bound == UINT64_MAX || bound > SIZE_MAX)
    return Fail(Rule::kInvalid, "the image prompt's framing bound overflows");
  Writer w(static_cast<std::size_t>(bound));
  w.Special(kImStart);
  w.Text(kImageSystemRole);
  w.Text(kImageSystem);
  w.Special(kImEnd);
  w.Text("\n");
  w.Mark(BoundaryKind::kPrefixEnd);
  w.Special(kImStart);
  w.Text(kImageUserRole);
  for (std::size_t i = 0; i < image_count; ++i) {
    if (i > 0) w.Text(" ");
    w.Text("<image" + std::to_string(i + 1) + ">");
    w.Special(kVisionStart);
    w.Special(kImagePad);
    w.Special(kVisionEnd);
  }
  w.Text(prompt.empty() ? std::string_view(" ") : prompt);
  w.Special(kImEnd);
  w.Text("\n");
  w.Mark(BoundaryKind::kGenerationPrompt);
  w.Special(kImStart);
  w.Text(kImageAssistantRole);
  auto rendered = w.Finish();
  if (!rendered) return std::unexpected(rendered.error());
  return ImagePrompt{std::move(*rendered), 2};
}

namespace {

std::expected<ImagePrompt, Error> RenderMingImagePrompt(std::string_view prompt) {
  constexpr std::string_view kRoleOpen = "<role>";
  constexpr std::string_view kRoleClose = "</role>";
  constexpr std::string_view kRoleEnd = "<|role_end|>";
  constexpr std::string_view kMingSystem =
      "SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off";
  constexpr std::size_t kMingFraming = kRoleOpen.size() + kMingSystem.size() + kRoleEnd.size() +
                                       kRoleOpen.size() + 5 + kRoleClose.size() + kRoleEnd.size() +
                                       kRoleOpen.size() + 9 + kRoleClose.size() + 16;
  if (prompt.size() > SIZE_MAX - kMingFraming)
    return Fail(Rule::kInvalid, "the Ming image prompt's framing bound overflows");
  Writer w(prompt.size() + kMingFraming);
  w.Special(kRoleOpen);
  w.Text("SYSTEM");
  w.Special(kRoleClose);
  w.Text("你是一个友好的AI助手。\n\ndetailed thinking off");
  w.Special(kRoleEnd);
  w.Special(kRoleOpen);
  w.Text("HUMAN");
  w.Special(kRoleClose);
  w.Text(prompt);
  w.Special(kRoleEnd);
  w.Mark(BoundaryKind::kGenerationPrompt);
  w.Special(kRoleOpen);
  w.Text("ASSISTANT");
  w.Special(kRoleClose);
  auto rendered = w.Finish();
  if (!rendered) return std::unexpected(rendered.error());
  return ImagePrompt{std::move(*rendered), 0};
}

}  // namespace

std::expected<ImagePrompt, Error> RenderFlux2KleinPrompt(std::string_view prompt) {
  const auto bound = ImagePromptBytesBound(prompt.size());
  if (bound == UINT64_MAX || bound > SIZE_MAX)
    return Fail(Rule::kInvalid, "the image prompt's framing bound overflows");
  Writer w(static_cast<std::size_t>(bound));
  w.Special(kImStart);
  w.Text(kImageUserRole);
  w.Text(prompt);
  w.Special(kImEnd);
  w.Text("\n");
  w.Special(kImStart);
  w.Text(kImageAssistantRole);
  w.Special("<think>");
  w.Text("\n\n");
  w.Special("</think>");
  w.Text("\n\n");
  auto rendered = w.Finish();
  if (!rendered) return std::unexpected(rendered.error());
  return ImagePrompt{std::move(*rendered), 0};
}

std::expected<ImagePrompt, Error> RenderIdeogram4Prompt(std::string_view prompt) {
  const auto bound = ImagePromptBytesBound(prompt.size());
  if (bound == UINT64_MAX || bound > SIZE_MAX)
    return Fail(Rule::kInvalid, "the image prompt's framing bound overflows");
  Writer w(static_cast<std::size_t>(bound));
  w.Special(kImStart);
  w.Text(kImageUserRole);
  w.Text(prompt);
  w.Special(kImEnd);
  w.Text("\n");
  w.Special(kImStart);
  w.Text(kImageAssistantRole);
  auto rendered = w.Finish();
  if (!rendered) return std::unexpected(rendered.error());
  return ImagePrompt{std::move(*rendered), 0};
}

std::expected<ImagePrompt, Error> RenderLtx25Prompt(std::string_view prompt) {
  while (!prompt.empty() && (prompt.front() == ' ' || prompt.front() == '\t' ||
                             prompt.front() == '\n' || prompt.front() == '\r')) {
    prompt.remove_prefix(1);
  }
  while (!prompt.empty() && (prompt.back() == ' ' || prompt.back() == '\t' ||
                             prompt.back() == '\n' || prompt.back() == '\r')) {
    prompt.remove_suffix(1);
  }
  const auto bound = ImagePromptBytesBound(prompt.size());
  if (bound == UINT64_MAX || bound > SIZE_MAX)
    return Fail(Rule::kInvalid, "the video prompt's framing bound overflows");
  Writer w(static_cast<std::size_t>(bound));
  w.Text(prompt);
  auto rendered = w.Finish();
  if (!rendered) return std::unexpected(rendered.error());
  return ImagePrompt{std::move(*rendered), 0};
}

namespace {

std::expected<ImagePrompt, Error> RenderMiniMaxH3Prompt(std::string_view prompt) {
  const auto bound = ImagePromptBytesBound(prompt.size());
  if (bound == UINT64_MAX || bound > SIZE_MAX)
    return Fail(Rule::kInvalid, "the video prompt's framing bound overflows");
  Writer w(static_cast<std::size_t>(bound));
  w.Text(prompt);
  auto rendered = w.Finish();
  if (!rendered) return std::unexpected(rendered.error());
  return ImagePrompt{std::move(*rendered), 0};
}

}  // namespace

ImagePromptRenderer FindImagePromptRenderer(std::string_view name) {
  struct Entry {
    std::string_view name;
    ImagePromptRenderer render;
  };
  static constexpr std::array<Entry, 6> kRenderers{{{"qwen_image_2_1", &RenderQwenImagePrompt},
                                                    {"ming_image_0_1", &RenderMingImagePrompt},
                                                    {"flux2_klein", &RenderFlux2KleinPrompt},
                                                    {"ideogram_4", &RenderIdeogram4Prompt},
                                                    {"ltx_25", &RenderLtx25Prompt},
                                                    {"minimax_h3", &RenderMiniMaxH3Prompt}}};
  for (const auto& e : kRenderers)
    if (e.name == name) return e.render;
  return nullptr;
}

ImageEditPromptRenderer FindImageEditPromptRenderer(std::string_view name) {
  struct Entry {
    std::string_view name;
    ImageEditPromptRenderer render;
  };
  static constexpr std::array<Entry, 1> kRenderers{
      {{"qwen_image_2_1", &RenderQwenImageEditPrompt}}};
  for (const auto& e : kRenderers)
    if (e.name == name) return e.render;
  return nullptr;
}

}  // namespace llmp::chat
