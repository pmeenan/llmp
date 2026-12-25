// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime/service_request.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "base/check.h"
#include "base/json.h"
#include "base/report.h"
#include "base/sha256.h"
#include "base/work_pulse.h"
#include "chat/image_decode.h"
#include "chat/image_preprocess.h"
#include "chat/media_decode.h"
#include "chat/media_intake.h"
#include "chat/video_sample.h"
#include "grammar/tokenizer_adapter.h"
#include "platform/sockets.h"
#include "runtime/engine_vision.h"
#include "runtime/grammar_constraint.h"
#include "tokenizer/unicode.h"

namespace llmp::runtime::service_detail {
void Say(std::FILE* log, std::string_view text) {
  const std::string line = std::format("llmp-runtime: {}\n", base::Printable(text));
  (void)std::fwrite(line.data(), 1, line.size(), log);
  (void)std::fflush(log);
}

api::Error Failure(int status, std::string message, std::string code, std::string param) {
  return api::Error{.status = status,
                    .type = status >= 500 ? "server_error" : "invalid_request_error",
                    .message = std::move(message),
                    .param = std::move(param),
                    .code = std::move(code)};
}

std::optional<api::Error> FundHistory(MemoryCharge& charge, RequestMemory& memory,
                                      std::uint64_t held, bool granted) {
  if (held <= charge.bytes()) {
    return std::nullopt;
  }
  const std::uint64_t more = held - charge.bytes();
  if (charge.Add(memory, more, granted)) {
    return std::nullopt;
  }
  // The completed step already grew its vector. Keep it accounted until
  // retirement, and stop before another step. Callbacks cannot reclaim
  // native state in the middle of work.
  charge.Force(memory, more);
  return api::MemoryRefusal(memory, held, "the request token history");
}

std::optional<api::Error> FundToolOutput(ChatTools& tools, std::size_t open, bool granted) {
  constexpr std::uint64_t kStep = std::uint64_t{256} << 10U;  // fewer, larger growths
  if (tools.memory == nullptr) return std::nullopt;           // an unfunded direct owner (tests)
  const auto bound = chat::ToolOutputBytes(tools.format, open);
  if (!bound)
    return Failure(500, "the generated tool call exceeds addressable memory",
                   "tool_output_invalid");
  const std::uint64_t most = std::numeric_limits<std::uint64_t>::max();
  const std::uint64_t share = *bound > most - kStep ? *bound : (*bound + kStep - 1) / kStep * kStep;
  // The output's share is held beside the fixed part, never inside it.
  const std::uint64_t need = share > most - tools.fixed ? most : tools.fixed + share;
  if (need <= tools.charge.bytes()) return std::nullopt;
  const std::uint64_t more = need - tools.charge.bytes();
  // Only preparation between completed units may grow the backed grant.
  if (tools.charge.Add(*tools.memory, more, granted)) return std::nullopt;
  return api::MemoryRefusal(*tools.memory, need, "the generated tool call");
}

namespace {
// Client tool names reach the model's output grammar and, in named mode, a
// forced span: each must be text the tokenizer encodes as itself.
std::optional<api::Error> AdmitToolNames(const chat::ToolRequest& request,
                                         const tokenizer::Tokenizer& tokenizer) {
  const auto refuse = [](std::string message) {
    return Failure(400, std::move(message), "invalid_tool_name", "tools");
  };
  for (const auto name : request.ExposedNames()) {
    std::vector<char32_t> code_points;
    if (!tokenizer::unicode::DecodeUtf8(name, code_points))
      return refuse("tool names must be UTF-8");
    if (tokenizer.normalization() == tokenizer::Normalization::kNfc) {
      auto normalized = code_points;
      tokenizer::unicode::ToNfc(normalized);
      if (normalized != code_points) return refuse("tool names must be NFC for this model");
    }
    auto control = tokenizer.ContainsControlText(name);
    if (!control) return Failure(503, "tool name validation was cancelled", "request_ended");
    if (*control) return refuse("tool names cannot contain the model's control-token text");
  }
  return std::nullopt;
}
}  // namespace

std::uint64_t RandomSeed() {
  std::uint64_t seed = 0;
  if (!platform::FillRandom(std::as_writable_bytes(std::span(&seed, 1)))) {
    seed = static_cast<std::uint64_t>(Clock::now().time_since_epoch().count());
  }
  return seed;
}

std::optional<execution::SamplingParams> SamplingOf(const api::ChatRequest& request,
                                                    const Llm& model) {
  const api::SamplingDefaults s = request.Sampling(model.sampling_defaults());
  if (s.temperature <= 0) {
    return std::nullopt;
  }
  return execution::SamplingParams{.temperature = static_cast<float>(s.temperature),
                                   .top_k = s.top_k,
                                   .top_p = static_cast<float>(s.top_p),
                                   .min_p = static_cast<float>(s.min_p)};
}

api::Error ContextExceeded(std::uint32_t usable) {
  return Failure(400,
                 std::format("This model's maximum context length is {} tokens. However, your "
                             "messages resulted in more than {} tokens. Please reduce the length "
                             "of the messages.",
                             usable, usable),
                 "context_length_exceeded", "messages");
}

namespace {

struct TemplateProbeCache {
  std::mutex mu;
  std::unordered_map<std::string, bool> rewrite_later_system;
  std::unordered_map<std::string, bool> effort_supported;
  std::unordered_set<std::string> warned_effort;
};

TemplateProbeCache& ProbeCache() {
  static TemplateProbeCache cache;
  return cache;
}

void WarnUnsupportedEffortOnce(const Llm& model, std::string_view effort) {
  auto& cache = ProbeCache();
  const std::string key =
      std::format("{:p}:{}:{}", static_cast<const void*>(&model.tokenizer()), model.name(), effort);
  {
    const std::scoped_lock lock(cache.mu);
    if (!cache.warned_effort.insert(key).second) {
      return;
    }
    if (cache.warned_effort.size() > 256) {
      cache.warned_effort.clear();
      cache.warned_effort.insert(key);
    }
  }
  Say(stderr, std::format("{}: reasoning effort '{}' is not supported by this model's template "
                          "(ignored; logged once)",
                          model.name(), effort));
}

bool SupportsReasoningEffortCached(const Llm& model, std::string_view effort) {
  if (!chat::IsValidReasoningEffort(effort)) {
    return false;
  }
  auto& cache = ProbeCache();
  const std::string key =
      std::format("{:p}:{}:{}", static_cast<const void*>(&model.tokenizer()), model.name(), effort);
  {
    const std::scoped_lock lock(cache.mu);
    if (auto it = cache.effort_supported.find(key); it != cache.effort_supported.end()) {
      return it->second;
    }
  }
  const std::string alt_effort = (effort == "low") ? "high" : "low";
  auto probe_once = [&](const chat::Conversation& base_probe) {
    chat::Conversation effort_probe = base_probe;
    effort_probe.reasoning_effort = std::string(effort);
    auto baseline = model.RenderChat(base_probe);
    auto trial = model.RenderChat(effort_probe);
    if (trial && baseline && (*trial != *baseline)) {
      return true;
    }
    chat::Conversation alt_probe = base_probe;
    alt_probe.reasoning_effort = alt_effort;
    auto alt_trial = model.RenderChat(alt_probe);
    return trial && alt_trial && (*trial != *alt_trial);
  };
  chat::Conversation base_probe;
  model.Defaults(base_probe);
  base_probe.messages.push_back({.role = chat::Role::kUser, .content = chat::Content("hi")});
  bool supported = probe_once(base_probe);
  if (!supported) {
    chat::Conversation think_probe = base_probe;
    think_probe.enable_thinking = true;
    supported = probe_once(think_probe);
  }
  if (!supported) {
    base_probe.messages.insert(base_probe.messages.begin(),
                               {.role = chat::Role::kSystem, .content = chat::Content("sys")});
    supported = probe_once(base_probe);
    if (!supported) {
      base_probe.enable_thinking = true;
      supported = probe_once(base_probe);
    }
  }
  {
    const std::scoped_lock lock(cache.mu);
    if (cache.effort_supported.size() >= 256) {
      cache.effort_supported.clear();
    }
    cache.effort_supported[key] = supported;
  }
  return supported;
}

// chat_template_kwargs (CTK) on the conversation: chat::ApplyTemplateKwargs
// with this model's template, configured defaults and effort probe.
std::optional<api::Error> ApplyTemplateKwargsOf(const Llm& model, const api::ChatRequest& request,
                                                chat::Conversation& conversation) {
  const chat::ChatTemplate* tmpl = model.chat_template();
  if (tmpl == nullptr) {
    if (!request.template_kwargs) return std::nullopt;
    return Failure(400, "this model has no chat template, so chat_template_kwargs set nothing",
                   "unsupported_parameter", "chat_template_kwargs");
  }
  auto applied = chat::ApplyTemplateKwargs(
      *tmpl, model.settings().chat_template_kwargs.value, request.template_kwargs,
      [&](std::string_view effort) { return SupportsReasoningEffortCached(model, effort); },
      api::kMaxJsonDepth, conversation);
  if (applied) return std::nullopt;
  const chat::TemplateKwargsError& e = applied.error();
  if (e.internal) return Failure(500, e.message, "server_error", "chat_template_kwargs");
  return Failure(400, e.message, "unsupported_parameter", "chat_template_kwargs." + e.name);
}

// Probes whether `model`'s chat template rejects or silently drops a
// mid-conversation `Role::kSystem` message (e.g. templates that only inspect
// `messages[0].role == 'system'` or raise an exception on a later system turn).
// When the template natively renders a mid-conversation `Role::kSystem`
// message distinctly from the conversation without it, `PrepareChat` preserves
// the `Role::kSystem` turn as-is; only when the template refuses or drops it
// does `PrepareChat` rewrite mid-conversation `Role::kSystem` turns to
// `<system>\n...\n</system>` `Role::kUser` messages.
bool RewritesLaterSystemCached(const Llm& model) {
  auto& cache = ProbeCache();
  const std::string key =
      std::format("{:p}:{}", static_cast<const void*>(&model.tokenizer()), model.name());
  {
    const std::scoped_lock lock(cache.mu);
    if (auto it = cache.rewrite_later_system.find(key); it != cache.rewrite_later_system.end()) {
      return it->second;
    }
  }
  chat::Conversation with_sys_probe;
  model.Defaults(with_sys_probe);
  with_sys_probe.messages.push_back({.role = chat::Role::kSystem, .content = chat::Content("s0")});
  with_sys_probe.messages.push_back({.role = chat::Role::kUser, .content = chat::Content("u1")});
  with_sys_probe.messages.push_back(
      {.role = chat::Role::kSystem, .content = chat::Content("__llmp_sys_probe__")});
  with_sys_probe.messages.push_back({.role = chat::Role::kUser, .content = chat::Content("u2")});
  chat::Conversation stripped_probe = with_sys_probe;
  stripped_probe.messages.erase(stripped_probe.messages.begin() + 2);
  auto with_sys = model.RenderChat(with_sys_probe);
  auto without_sys = model.RenderChat(stripped_probe);
  const bool rewrite = !with_sys || (without_sys && *with_sys == *without_sys);
  {
    const std::scoped_lock lock(cache.mu);
    if (cache.rewrite_later_system.size() >= 256) {
      cache.rewrite_later_system.clear();
    }
    cache.rewrite_later_system[key] = rewrite;
  }
  return rewrite;
}

}  // namespace

// NOLINTNEXTLINE(readability-function-size)
std::expected<ChatPrompt, api::Error> PrepareChat(
    Llm& model, const api::ChatRequest& request, api::Exchange& exchange, RequestMemory& memory,
    config::MidConversationSystemPolicy mid_conversation_system_policy,
    std::string* rendered_prompt) {
  if (std::ranges::any_of(request.modifiers.bias, [&](auto entry) {
        return !execution::InVocabulary(entry.first, model.tokenizer().size());
      }))
    return std::unexpected(
        Failure(400, "token ID outside the model vocabulary", "invalid_logit_bias", "logit_bias"));
  if (request.structured_output.has_value() && request.stop != nullptr) {
    return std::unexpected(Failure(400,
                                   "stop cannot be combined with structured output constraints",
                                   "incompatible_stop_with_structured_output", "stop"));
  }
  if (auto strict_err = ValidateStrictToolChoice(request); strict_err) {
    return std::unexpected(std::move(*strict_err));
  }
  const std::uint32_t usable = model.usable_context();
  std::uint64_t text = 0;
  std::uint64_t storage = request.messages.size() * sizeof(chat::Message);
  bool structured = false;
  for (const api::Message& message : request.messages) {
    const std::uint64_t reasoning = message.reasoning ? message.reasoning->capacity() : 0;
    storage += message.content.StorageBytes() + reasoning;
    structured = structured || message.content.parts() != nullptr;
    text += message.content.PayloadBytes() + (message.reasoning ? message.reasoning->size() : 0);
  }
  // A transcription's turn (slice P4b) takes its model's own instruction
  // (its audio encoder's audio.input `transcribe`), before or after the
  // clip as the model states; a model that states none does not transcribe.
  const auto* transcriber = request.transcribe ? dynamic_cast<const VisionLlm*>(&model) : nullptr;
  if (request.transcribe) {
    if (transcriber == nullptr || transcriber->audio() == nullptr ||
        transcriber->audio()->audio_input.transcribe.empty())
      return std::unexpected(Failure(400, "this model states no transcription instruction",
                                     "invalid_model_type", "model"));
    const std::string& instruction = transcriber->audio()->audio_input.transcribe;
    text += instruction.size();
    storage += sizeof(chat::MessagePart) + instruction.size();
  }
  // Every declared tool renders whatever the choice, so the conversation's
  // prefix stays the same when a later turn changes it; sampling enforces
  // the choice (none refuses calls). None needs no tool format: without one
  // nothing renders and nothing is enforced.
  if (request.tools && request.tools->request.size() == 0 &&
      (request.tools->request.choice().kind == chat::ToolChoiceKind::kRequired ||
       request.tools->request.choice().kind == chat::ToolChoiceKind::kNamed)) {
    return std::unexpected(
        Failure(400, "required or named tool_choice requires at least one declared tool",
                "invalid_tool_choice", "tool_choice"));
  }
  const bool tools =
      request.tools && request.tools->request.size() != 0 &&
      (request.tools->request.choice().kind != chat::ToolChoiceKind::kNone || model.tool_format());
  if (tools && !model.tool_format())
    return std::unexpected(Failure(400, "this template has no verified generated tool-call format",
                                   "tools_unsupported", "tools"));
  if (tools) {
    MemoryCharge names;
    const auto scratch = model.tool_format()->arguments == chat::ToolArguments::kObjectNotation
                             ? request.tools->request.NameBytes()
                             : 0;
    if (!names.Add(memory, scratch))
      return std::unexpected(api::MemoryRefusal(memory, scratch, "validating tool names"));
    if (auto valid = request.tools->request.ValidateNames(*model.tool_format()); !valid)
      return std::unexpected(Failure(400, valid.error(), "invalid_tool_name", "tools"));
    if (auto refused = AdmitToolNames(request.tools->request, model.tokenizer()))
      return std::unexpected(std::move(*refused));
    const auto bytes = request.tools->request.TemplateBytes();
    if (bytes > model.render_bytes() || text > model.render_bytes() - bytes)
      return std::unexpected(ContextExceeded(usable));
    text += bytes;
    storage += bytes;  // template-tool handles and temporary projection
  }
  if (text > model.render_bytes()) {
    return std::unexpected(ContextExceeded(usable));
  }
  const RenderCharge render = model.RenderChargeFor(text, request.messages.size());
  MemoryCharge charge;
  if (!charge.Add(memory, storage + render.bytes)) {
    return std::unexpected(
        api::MemoryRefusal(memory, storage + render.bytes, "rendering the conversation"));
  }
  chat::Conversation conversation;
  conversation.continue_assistant = request.continue_assistant;
  conversation.add_generation_prompt = !request.continue_assistant;
  conversation.messages.reserve(request.messages.size());
  for (const api::Message& message : request.messages) {
    chat::Role role = chat::Role::kUser;
    if (message.role == api::Role::kSystem) {
      role = chat::Role::kSystem;
    } else if (message.role == api::Role::kAssistant) {
      role = chat::Role::kAssistant;
    } else if (message.role == api::Role::kTool) {
      role = chat::Role::kTool;
    }
    conversation.messages.push_back({.role = role,
                                     .content = message.content,
                                     .reasoning_content = message.reasoning,
                                     .tool_calls = {}});
  }
  if (transcriber != nullptr) {
    auto* parts = conversation.messages.empty()
                      ? nullptr
                      : conversation.messages.back().content.mutable_parts();
    const auto clip = parts == nullptr ? std::vector<chat::MessagePart>::iterator{}
                                       : std::ranges::find_if(*parts, [](const auto& p) {
                                           return std::holds_alternative<chat::AudioPart>(p);
                                         });
    if (parts == nullptr || clip == parts->end())
      return std::unexpected(
          Failure(400, "a transcription's turn holds no clip", "invalid_media", "file"));
    const auto& input = transcriber->audio()->audio_input;
    parts->insert(input.transcribe_before ? clip : std::next(clip),
                  chat::TextPart{.text = input.transcribe});
  }
  if (tools) conversation.tools = request.tools->request.TemplateTools();
  model.Defaults(conversation);
  // Before the request's own fields: those (a Messages `thinking`,
  // `output_config.effort`) beat the model's configured kwargs defaults.
  if (auto refused = ApplyTemplateKwargsOf(model, request, conversation)) {
    return std::unexpected(std::move(*refused));
  }
  if (request.enable_thinking.has_value()) {
    if (*request.enable_thinking && request.thinking_adaptive && !model.think_start().has_value()) {
      conversation.enable_thinking = false;
    } else {
      conversation.enable_thinking = request.enable_thinking;
    }
  }
  conversation.max_render_bytes = static_cast<std::size_t>(render.output);
  conversation.max_live_bytes = static_cast<std::size_t>(render.live);
  if (request.reasoning_effort) {
    if (SupportsReasoningEffortCached(model, *request.reasoning_effort)) {
      conversation.reasoning_effort = *request.reasoning_effort;
    } else {
      // Unmodified clients (e.g. Claude Code, Codex) routinely send an effort
      // hint even when targeting models whose template has no reasoning_effort
      // knob. Invalid effort values are still rejected with 400 at parse time;
      // degrade gracefully here by ignoring the unsupported hint and warning once.
      WarnUnsupportedEffortOnce(model, *request.reasoning_effort);
    }
  } else if (request.thinking_budget_tokens) {
    const std::string_view derived = [&]() -> std::string_view {
      if (*request.thinking_budget_tokens <= 2048) return "low";
      if (*request.thinking_budget_tokens <= 8192) return "medium";
      if (*request.thinking_budget_tokens <= 32768) return "high";
      return "xhigh";
    }();
    if (SupportsReasoningEffortCached(model, derived)) {
      conversation.reasoning_effort = std::string(derived);
    }
  }
  bool has_later_system = false;
  for (std::size_t i = 1; i < conversation.messages.size(); ++i) {
    if (conversation.messages[i].role == chat::Role::kSystem) {
      has_later_system = true;
      break;
    }
  }
  if (has_later_system && RewritesLaterSystemCached(model)) {
    if (mid_conversation_system_policy == config::MidConversationSystemPolicy::kRefuse) {
      return std::unexpected(
          api::Error{.status = 400,
                     .type = "invalid_request_error",
                     .message = "mid-conversation system messages are not supported by this "
                                "model's chat template (client.mid_conversation_system_policy = "
                                "\"refuse\")",
                     .param = "messages",
                     .code = "unsupported_mid_conversation_system"});
    }
    for (std::size_t i = 1; i < conversation.messages.size(); ++i) {
      if (conversation.messages[i].role == chat::Role::kSystem) {
        std::string text_val;
        if (const auto txt = conversation.messages[i].content.text()) {
          text_val = std::string(*txt);
        } else if (const auto* parts = conversation.messages[i].content.parts()) {
          for (const auto& part : *parts) {
            if (const auto* tp = std::get_if<chat::TextPart>(&part)) {
              text_val.append(tp->text);
            } else {
              return std::unexpected(
                  api::Error{.status = 400,
                             .type = "invalid_request_error",
                             .message = "system messages cannot contain non-text content parts",
                             .param = "messages",
                             .code = "unsupported_content_type"});
            }
          }
        }
        conversation.messages[i].role = chat::Role::kUser;
        conversation.messages[i].content =
            chat::Content(std::format("<system>\n{}\n</system>", text_val));
      }
    }
  }
  ChatPrompt result;
  if (request.prefix && request.prefix->prediction)
    result.prediction = request.prefix->prediction;
  else if (request.prediction) {
    std::uint64_t needed = 0;
    auto encoded = model.EncodeText(*request.prediction, &memory, &needed, false);
    if (!encoded && needed)
      return std::unexpected(api::MemoryRefusal(memory, needed, "tokenizing the prediction"));
    if (!encoded)
      return std::unexpected(api::Error{.status = 400,
                                        .type = "invalid_request_error",
                                        .message = encoded.error(),
                                        .param = "prediction",
                                        .code = "prediction_encoding"});
    encoded->charge.Reset();
    auto held = api::PromptTokens::Hold(std::move(encoded->tokens), memory);
    if (!held) return std::unexpected(held.error());
    result.prediction = std::move(*held);
    if (request.prefix) request.prefix->prediction = result.prediction;
  }
  // A vision LLM's images (D-129): validated and bounded from their headers
  // before the rendering, which places each one's rows (its encoder's rows
  // an image) between the encoder's wrap tokens.
  const auto* vision = dynamic_cast<const VisionLlm*>(&model);
  chat::Conversation::MediaRender media_render;
  std::vector<std::uint32_t> media_first;
  // Each image's fit as its conversation first gave it (VisionLlm's fit
  // memo): kept, never shrunk again by the context's fit.
  std::vector<bool> fit_kept;
  // An audio encoder's clips (P4): each its 30 s windows' spans, planned
  // from its header; the `llmp.audio` report of each.
  std::string audio_report;
  std::vector<std::shared_ptr<const AudioPlan>> audio_plans;
  // A model's encoders name the media kinds it takes (AUDIO-3: an image
  // encoder and an audio one may serve one model, a request's parts of both
  // kinds in prompt order); a part of a kind it has no encoder for is a 400.
  const VisionContract* image_contract = vision != nullptr ? vision->image() : nullptr;
  const VisionContract* audio_contract = vision != nullptr ? vision->audio() : nullptr;
  bool clips = false;
  bool images = false;
  if (vision != nullptr && chat::HasStructuredContent(conversation)) {
    for (const auto& msg : conversation.messages) {
      if (const auto* parts = msg.content.parts()) {
        for (const auto& p : *parts) {
          if (std::holds_alternative<chat::AudioPart>(p)) {
            if (audio_contract == nullptr)
              return std::unexpected(Failure(400,
                                             "this vision model takes images; audio content is "
                                             "not served",
                                             "unsupported_content_type", "messages"));
            clips = true;
            continue;
          }
          const bool video = std::holds_alternative<chat::VideoPart>(p);
          if (!video && !std::holds_alternative<chat::ImagePart>(p)) continue;
          if (image_contract == nullptr)
            return std::unexpected(Failure(400,
                                           "this model takes audio; image and video content is "
                                           "not served",
                                           "unsupported_content_type", "messages"));
          // Video as its encoder's frames (slice P5), where the model's
          // reference processor takes video.
          if (video && image_contract->video.frames == 0)
            return std::unexpected(Failure(400,
                                           "this vision model takes images; video content is "
                                           "not served",
                                           "unsupported_content_type", "messages"));
          // Decoded, sampled and fitted only once the family has passed G4.
          if (video && !image_contract->video.qualified)
            return std::unexpected(
                Failure(400, "video not yet qualified", "unsupported_content_type", "messages"));
          images = true;
        }
      }
    }
  }
  // Both kinds in one request: each part in its own kind's wrap.
  const bool mixed = clips && images;
  const std::function<bool()> intake_cancelled = [&exchange] {
    return !base::Pulse() || !exchange.Continue();
  };
  // A video's first-frame decode (its header's cropped size) is charged
  // while it runs; a charge the memory cannot take now is a memory refusal,
  // not a bad video.
  std::uint64_t refused_hold = 0;
  const std::function<std::shared_ptr<void>(std::uint64_t)> video_hold =
      [&memory, &refused_hold](std::uint64_t bytes) -> std::shared_ptr<void> {
    auto charge = std::make_shared<MemoryCharge>();
    if (!charge->Add(memory, bytes)) {
      refused_hold = bytes;
      return nullptr;
    }
    return charge;
  };
  if (clips || images) {
    const std::uint64_t avail =
        memory.capacity() > memory.used() ? memory.capacity() - memory.used() : 0;
    chat::MediaIntakeBounds bounds;
    if (images) {
      const auto& input = image_contract->input;
      // Each image costs its rows exactly (a fixed-resolution encoder's
      // every image; a dynamic one's its fitted size's), its pixels bounded
      // by what decoding it can hold (D-102), not by a patch-grid estimate
      // of the context.
      bounds = chat::DeriveFixedImageIntakeBounds(avail, usable, image_contract->rows);
      bounds.image_reduced_decode = image_contract->reduced_decode;
      if (input.align != 0) {
        bounds.image_rows = [vision, &input](std::uint32_t w, std::uint32_t h,
                                             chat::ImageDetail detail) {
          return vision->RowsOf(w, h, chat::DetailMostPixels(input, detail));
        };
        // A dynamic geometry's images are fitted to the context after the
        // rendering (P3a-3c), not refused for it here.
        bounds.context_tokens = 0;
      } else if (input.max_tiles_per_side != 0) {
        bounds.image_rows = [vision](std::uint32_t w, std::uint32_t h, chat::ImageDetail) {
          return vision->RowsOf(w, h, 0);
        };
      }
      // A video's frames: as large as a decode of them fits the request
      // memory now (VideoDecodePeakBytes grows with the pixels), its
      // frames' count the model's own sampling (below), not a token
      // estimate.
      {
        std::uint64_t lo = 0;
        std::uint64_t hi = std::uint64_t{65536} * 65536;
        while (lo < hi) {
          const std::uint64_t mid = lo + ((hi - lo + 1) / 2);
          const auto side = static_cast<std::uint32_t>(std::min<std::uint64_t>(
              65536, static_cast<std::uint64_t>(std::sqrt(static_cast<double>(mid)))));
          if (chat::media::VideoDecodePeakBytes(side, side) <= avail)
            lo = mid;
          else
            hi = mid - 1;
        }
        bounds.max_video_pixels = std::max<std::uint64_t>(lo, 1);
        bounds.max_video_frames = 0;
        bounds.tokens_per_video_frame = 0;
      }
      bounds.cancelled = &intake_cancelled;
      bounds.video_hold = &video_hold;
    } else {
      // Each clip costs its windows' rows exactly, in the rendered prompt
      // (checked against the context there): no estimate refuses it here.
      bounds = chat::DeriveMediaIntakeBounds(avail, usable, 0);
      bounds.context_tokens = 0;
    }
    if (clips) {
      // No fixed byte or duration cap (D-102): a clip's decoded bytes within
      // the memory that holds them, its decode's peak checked against what is
      // free below (and charged by FitMedia's `decode` when it runs), and its
      // windows' rows checked against the context once rendered.
      bounds.max_audio_bytes = std::max<std::uint64_t>(avail, 1);
      bounds.max_audio_duration_seconds = std::numeric_limits<double>::infinity();
      // Beside images, no estimate of a clip's rows refuses it either: the
      // rendering counts every part's exactly.
      bounds.context_tokens = 0;
      // The clips' bytes intake decodes (D-097): a data URI's at most 3/4
      // of its text, held with the prompt. A clip the request already holds
      // (a transcription's upload, charged with the request) is shared, not
      // copied, and costs nothing more here.
      std::uint64_t decoded = 0;
      for (const auto& msg : conversation.messages) {
        if (const auto* parts = msg.content.parts()) {
          for (const auto& p : *parts) {
            if (const auto* a = std::get_if<chat::AudioPart>(&p);
                a != nullptr && a->bytes == nullptr)
              decoded += ((a->source.size() / 4) * 3) + 3;
          }
        }
      }
      auto media_charge = std::make_shared<MemoryCharge>();
      if (!media_charge->Add(memory, decoded))
        return std::unexpected(api::MemoryRefusal(memory, decoded, "decoding the audio clips"));
      result.media_charge = std::move(media_charge);
    }
    auto validated = chat::InspectAndValidateChatMedia(conversation, bounds);
    if (!validated && refused_hold != 0)
      return std::unexpected(api::MemoryRefusal(memory, refused_hold, "decoding a video"));
    if (!validated)
      return std::unexpected(Failure(400, validated.error(), "invalid_media", "messages"));
    // Each image's decode planned from its header; a peak the request
    // memory cannot hold now is a memory refusal (503, or 413 past the
    // whole pool), not a bad image.
    for (const auto& item : *validated) {
      if (item.kind == chat::MediaKind::kVideo) {
        const std::uint64_t peak =
            chat::media::VideoDecodePeakBytes(std::max(item.width, item.video_stated_width),
                                              std::max(item.height, item.video_stated_height));
        if (peak > avail)
          return std::unexpected(api::MemoryRefusal(memory, peak, "decoding a video"));
        continue;
      }
      if (item.kind != chat::MediaKind::kImage) continue;
      auto plan = chat::PlanImageDecode(
          item.bytes,
          {.max_bytes = item.bytes.size(),
           .max_pixels = std::numeric_limits<std::uint64_t>::max(),
           .max_decode_bytes = std::numeric_limits<std::uint64_t>::max()},
          DecodeOptionsOf(*image_contract, item.width, item.height,
                          chat::DetailMostPixels(image_contract->input, item.detail), item.detail));
      if (!plan) return std::unexpected(Failure(400, plan.error(), "invalid_media", "messages"));
      if (plan->peak_bytes > avail)
        return std::unexpected(api::MemoryRefusal(memory, plan->peak_bytes, "decoding an image"));
    }
    // The wrap of the request's media: its one kind's, or with both each
    // part's own (part_wraps).
    const bool per_part_wraps =
        mixed ||
        (images && (image_contract->video.wrap_outer || image_contract->row_end_merge != 0));
    const VisionContract& wrap = images ? *image_contract : *audio_contract;
    media_render.block_separator = wrap.block_separator;
    media_render.begin = wrap.begin;
    media_render.end = wrap.end;
    media_render.audio = clips;
    media_render.mixed = mixed;
    if (!images) {
      media_render.wrap_clip = audio_contract->audio_input.wrap_clip;
    } else if (image_contract->input.max_tiles_per_side != 0 ||
               !image_contract->row_break.empty()) {
      media_render.wrap_clip = true;
    }
    if (images && !image_contract->row_break.empty()) {
      media_render.row_break = image_contract->row_break;
      media_render.placeholder = image_contract->placeholder;
    }
    for (auto& item : *validated) {
      if (item.kind == chat::MediaKind::kAudio) {
        const auto& mel = audio_contract->audio_input.mel;
        auto plan = PlanAudio(*audio_contract, item.bytes);
        if (!plan) return std::unexpected(Failure(400, plan.error(), "invalid_media", "messages"));
        // The decode's peak: its mono samples, the resampled ones and one
        // window's features.
        const std::uint64_t peak =
            ((plan->header.frames + plan->samples) * sizeof(float)) +
            ((std::uint64_t{audio_contract->audio_input.max_frames} * mel.bins) * sizeof(float));
        if (peak > avail)
          return std::unexpected(api::MemoryRefusal(memory, peak, "decoding an audio clip"));
        for (const auto& span : plan->spans) media_render.rows.push_back(span.rows);
        media_render.spans.push_back(static_cast<std::uint32_t>(plan->spans.size()));
        if (images) {
          // Beside images: a text slot for each window (none), its wrap,
          // and never refitted to the context (its rows are its own).
          media_render.span_text.resize(media_render.rows.size());
          fit_kept.push_back(true);
          if (per_part_wraps)
            media_render.part_wraps.push_back({.begin = audio_contract->begin,
                                               .end = audio_contract->end,
                                               .wrap_clip = audio_contract->audio_input.wrap_clip});
        }
        audio_report += (audio_report.empty() ? "" : ",") + AudioReport(*audio_contract, *plan);
        // A plan holds one small span record per 30 s window, in proportion
        // to the clip's decoded bytes already charged to media_charge
        // above: it adds no separate charge.
        audio_plans.push_back(std::make_shared<const AudioPlan>(std::move(*plan)));
        item.token_count = 0;
        item.estimated_tokens = 0;
        continue;
      }
      const auto& input = image_contract->input;
      if (per_part_wraps)
        media_render.part_wraps.push_back(
            {.begin = image_contract->begin,
             .end = image_contract->end,
             .wrap_clip = input.max_tiles_per_side != 0,
             .wrap_outer = item.kind == chat::MediaKind::kVideo && image_contract->video.wrap_outer,
             .timestamp_after = item.kind == chat::MediaKind::kVideo &&
                                image_contract->video.text == chat::VideoText::kSecondsAfter,
             .embedded_boundaries = image_contract->row_end_merge != 0,
             .outer_begin = image_contract->video_begin,
             .outer_end = image_contract->video_end});
      media_render.spans.push_back(1);
      if (item.kind == chat::MediaKind::kVideo) {
        // A video's sampled frames (slice P5), each one span of its
        // fitted frame's rows after its timestamp: the reference video
        // processor's sampling (chat::SampleVideo). Never refitted to
        // the context: a frame's size is the processor's own.
        // An earlier turn's video keeps the frames its conversation gave
        // it (the fit memo, as an image keeps its size; slice P5b), so
        // its rows, media keys and the conversation's state stay reusable.
        const auto kept = input.align != 0 && !item.latest_turn
                              ? vision->fit_memo()->Recall(item.context, vision->retention())
                              : std::nullopt;
        const auto most = kept ? static_cast<std::uint32_t>(std::clamp<std::uint64_t>(
                                     kept->most, 1, image_contract->video.frames))
                               : 0U;
        auto sampling = chat::SampleVideo(
            chat::VideoForDetail(image_contract->video, image_contract->input, item.detail),
            item.width, item.height, item.video_total_frames, item.video_fps, most);
        if (!sampling)
          return std::unexpected(Failure(400, sampling.error(), "invalid_media", "messages"));
        item.video_frames = sampling->sampled_frames;
        item.token_count = 0;
        item.estimated_tokens = 0;
        media_render.spans.back() = static_cast<std::uint32_t>(sampling->spans());
        for (std::size_t f = 0; f < sampling->spans(); ++f) {
          media_render.rows.push_back(sampling->rows);
          media_render.span_text.push_back(std::move(sampling->prefix[f]));
        }
        fit_kept.push_back(kept.has_value());
        media_render.video = true;
        continue;
      }
      media_render.span_text.emplace_back();
      // Its rows are the rendered prompt's own (counted as its tokens),
      // at its detail's limit (P3a-3c), or at the fit its conversation
      // gave it when an earlier turn sent it (the fit memo, keyed by the
      // conversation through that turn and the reply that followed it).
      item.fit_pixels = chat::DetailMostPixels(input, item.detail);
      const auto kept = input.align != 0 && !item.latest_turn
                            ? vision->fit_memo()->Recall(item.context, vision->retention())
                            : std::nullopt;
      if (kept) {
        item.fit_pixels = kept->most;
        item.fit_scale = kept->scale;
      }
      fit_kept.push_back(kept.has_value());
      if (input.max_tiles_per_side != 0) {
        auto tiles = chat::PlanTiles(item.width, item.height, input);
        if (!tiles)
          return std::unexpected(Failure(400, tiles.error(), "invalid_media", "messages"));
        media_render.spans.back() = tiles->tile_count;
        for (std::uint32_t t = 0; t < tiles->tile_count; ++t) {
          media_render.rows.push_back(image_contract->rows);
          if (t > 0) media_render.span_text.emplace_back();
        }
        item.token_count = 0;
        item.estimated_tokens = 0;
        continue;
      }
      if (!image_contract->row_break.empty()) {
        auto grid = EncoderGridOf(*image_contract, item.width, item.height, item.fit_pixels);
        if (!grid) return std::unexpected(Failure(400, grid.error(), "invalid_media", "messages"));
        if (grid->width == 0 || grid->height == 0)
          return std::unexpected(
              Failure(400, "row-broken image encoder requires a non-empty dynamic grid",
                      "invalid_media", "messages"));
        media_render.spans.back() = grid->height;
        for (std::uint32_t y = 0; y < grid->height; ++y) {
          media_render.rows.push_back(grid->width);
          if (y > 0) media_render.span_text.emplace_back();
        }
        item.token_count = 0;
        item.estimated_tokens = 0;
        continue;
      }
      auto rows = vision->RowsOf(item.width, item.height, item.fit_pixels);
      if (!rows) return std::unexpected(Failure(400, rows.error(), "invalid_media", "messages"));
      item.token_count = 0;
      item.estimated_tokens = 0;
      media_render.rows.push_back(*rows);
    }
    conversation.validated_media = std::move(*validated);
    conversation.media = &media_render;
  }
  // Charge after system rewrites and media setup so the projected content
  // includes the encoder's block separators.
  MemoryCharge projected;
  if (structured || chat::HasStructuredContent(conversation, /*extract_gemma_native_calls=*/true)) {
    const std::uint64_t bound = chat::ProjectionStorageBytes(conversation);
    if (bound > std::numeric_limits<std::size_t>::max() || !projected.Add(memory, bound))
      return std::unexpected(api::MemoryRefusal(memory, bound, "projecting the conversation"));
    conversation.max_projection_bytes = static_cast<std::size_t>(bound);
  }
  // Each check beats the driver's pulse (a long rendering or tokenization
  // is progress, not a hang), and stops it when a confirmed hang's rung 1
  // asks the CPU work under way to stop (D-102).
  base::WorkPulse* pulse = base::ThreadPulse();
  const std::uint64_t cancels = pulse != nullptr ? pulse->cancels() : 0;
  const std::function<bool()> cancelled = [&exchange] {
    return !base::Pulse() || !exchange.Continue();
  };
  ChatRenderFailure failure = ChatRenderFailure::kOther;
  std::uint64_t needed = 0;
  const auto render_chat = [&] {
    media_first.clear();
    failure = ChatRenderFailure::kOther;
    return model.RenderChat(conversation, &result.stable_boundary,
                            {.max_tokens = usable,
                             .cancelled = &cancelled,
                             .memory = &memory,
                             .memory_needed = &needed,
                             .reasoning = &result.reasoning,
                             .may_reason = &result.may_reason,
                             .prefix_boundary = &result.prefix_boundary,
                             .media = conversation.media != nullptr ? &media_first : nullptr,
                             .rendered_prompt = rendered_prompt},
                            &failure);
  };
  auto rendered = render_chat();
  if (conversation.media != nullptr && images && image_contract->input.align != 0) {
    // Fitted to the context (P3a-3c; docs/runtime-serving.md, "Images
    // fitted to the context"): when the media's rows leave the completion
    // no room, the media new in this request (its latest turn's, and any an
    // earlier turn sent that the fit memo does not hold) give way: first
    // the new videos' frames (fewer frames spread over the same stream, as
    // the processor's num_frames would spread them, each frame keeping the
    // processor's size; slice P5b), down to one frame each; then the new
    // images are scaled down together, their aspect kept, as far as the
    // encoder's least size. Media an earlier turn sent keep the fit it gave
    // them (their rows, their media keys and the conversation's state stay
    // reusable, and the model sees what it answered about); past that, the
    // context overflows as any other prompt does.
    const std::uint64_t reserve = request.max_tokens.value_or(1);
    const auto rows_now = [&] {
      std::uint64_t sum = 0;
      for (const std::uint32_t r : media_render.rows) sum += r;
      return sum;
    };
    auto& items = conversation.validated_media;
    // Item i's first span (a video's frames take several, slice P5).
    std::vector<std::size_t> span_of(items.size() + 1, 0);
    const auto respan = [&] {
      for (std::size_t i = 0; i < items.size(); ++i)
        span_of[i + 1] = span_of[i] + (i < media_render.spans.size() ? media_render.spans[i] : 1);
    };
    respan();
    std::vector<std::size_t> fresh;  // the new images and videos, by index
    std::vector<std::size_t> fresh_videos;
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (i >= fit_kept.size() || fit_kept[i]) continue;
      if (items[i].kind == chat::MediaKind::kVideo)
        fresh_videos.push_back(i);
      else
        fresh.push_back(i);
    }
    const auto still_over = [&] {
      return (!rendered && failure == ChatRenderFailure::kTooLong) ||
             (rendered && rendered->size() + reserve > usable);
    };
    if (still_over() && !fresh_videos.empty()) {
      // The spans, rows and texts again, each new video sampled at most
      // `most` frames (a kept video at its own).
      const auto resample = [&](std::uint32_t most) -> std::optional<api::Error> {
        chat::Conversation::MediaRender next = media_render;
        next.spans.clear();
        next.rows.clear();
        next.span_text.clear();
        for (std::size_t i = 0; i < items.size(); ++i) {
          auto& item = items[i];
          if (item.kind != chat::MediaKind::kVideo) {
            // An image's one span, or a clip's windows, as they are.
            next.spans.push_back(static_cast<std::uint32_t>(span_of[i + 1] - span_of[i]));
            for (std::size_t span = span_of[i]; span < span_of[i + 1]; ++span) {
              next.rows.push_back(media_render.rows[span]);
              next.span_text.push_back(media_render.span_text[span]);
            }
            continue;
          }
          const bool is_fresh = std::ranges::find(fresh_videos, i) != fresh_videos.end();
          auto sampling = chat::SampleVideo(
              chat::VideoForDetail(image_contract->video, image_contract->input, item.detail),
              item.width, item.height, item.video_total_frames, item.video_fps,
              is_fresh ? most : item.video_frames);
          if (!sampling) return Failure(400, sampling.error(), "invalid_media", "messages");
          item.video_frames = sampling->sampled_frames;
          next.spans.push_back(static_cast<std::uint32_t>(sampling->spans()));
          for (std::size_t f = 0; f < sampling->spans(); ++f) {
            next.rows.push_back(sampling->rows);
            next.span_text.push_back(std::move(sampling->prefix[f]));
          }
        }
        media_render = std::move(next);
        respan();
        rendered = render_chat();
        return std::nullopt;
      };
      // The most frames that fit: binary search over 1..max(fresh video frames),
      // with a step-down fallback in case SmartResizeVideo's per-frame pixel
      // share causes a non-monotonic bump at a boundary.
      std::uint32_t hi = 1;
      for (const std::size_t idx : fresh_videos)
        hi = std::max(hi, std::min(items[idx].video_frames, image_contract->video.frames));
      std::uint32_t lo = 1;
      while (lo < hi) {
        const std::uint32_t mid = lo + ((hi - lo + 1) / 2);
        if (auto refused = resample(mid)) return std::unexpected(*refused);
        if (still_over())
          hi = mid - 1;
        else
          lo = mid;
      }
      if (auto refused = resample(lo)) return std::unexpected(*refused);
      const std::uint32_t step = std::max<std::uint32_t>(1, image_contract->video.temporal_patch);
      while (still_over() && lo > 1) {
        lo = lo > step ? lo - step : 1;
        if (auto refused = resample(lo)) return std::unexpected(*refused);
      }
    }
    if (still_over() && !fresh.empty()) {
      std::vector<chat::FittedSize> sources;
      std::vector<std::uint64_t> most;
      for (const std::size_t i : fresh) {
        sources.push_back({.width = items[i].width, .height = items[i].height});
        most.push_back(items[i].fit_pixels);
      }
      const auto& input = image_contract->input;
      const bool has_row_break = !image_contract->row_break.empty();
      const auto rows_at = [vision, image_contract, has_row_break](
                               std::uint32_t w, std::uint32_t h,
                               std::uint64_t limit) -> std::expected<std::uint32_t, std::string> {
        if (!has_row_break) return vision->RowsOf(w, h, limit);
        auto grid = EncoderGridOf(*image_contract, w, h, limit);
        if (!grid) return std::unexpected(grid.error());
        if (grid->width == 0 || grid->height == 0)
          return std::unexpected("row-broken image encoder requires a non-empty dynamic grid");
        const std::uint64_t total =
            (std::uint64_t{grid->width} * grid->height) + (grid->height - 1U);
        if (total > UINT32_MAX) return std::unexpected("row-broken image token count overflows");
        return static_cast<std::uint32_t>(total);
      };
      // Rebuild `media_render.spans`, `rows`, and `span_text` for any changed
      // fresh row-broken images (mirroring `fresh_videos`'s `resample`).
      const auto rebuild_fresh_images =
          [&](const std::vector<std::uint64_t>& limits) -> std::optional<api::Error> {
        chat::Conversation::MediaRender next = media_render;
        next.spans.clear();
        next.rows.clear();
        next.span_text.clear();
        for (std::size_t i = 0; i < items.size(); ++i) {
          const auto fit_at = std::ranges::find(fresh, i);
          if (fit_at == fresh.end() || items[i].kind != chat::MediaKind::kImage) {
            next.spans.push_back(static_cast<std::uint32_t>(span_of[i + 1] - span_of[i]));
            for (std::size_t span = span_of[i]; span < span_of[i + 1]; ++span) {
              next.rows.push_back(media_render.rows[span]);
              next.span_text.push_back(media_render.span_text[span]);
            }
            continue;
          }
          const std::size_t k = static_cast<std::size_t>(fit_at - fresh.begin());
          if (has_row_break) {
            auto grid = EncoderGridOf(*image_contract, items[i].width, items[i].height, limits[k]);
            if (!grid) return Failure(400, grid.error(), "invalid_media", "messages");
            if (grid->width == 0 || grid->height == 0)
              return Failure(400, "row-broken image encoder requires a non-empty dynamic grid",
                             "invalid_media", "messages");
            next.spans.push_back(grid->height);
            const std::string first_text = span_of[i] < media_render.span_text.size()
                                               ? media_render.span_text[span_of[i]]
                                               : std::string{};
            for (std::uint32_t y = 0; y < grid->height; ++y) {
              next.rows.push_back(grid->width);
              next.span_text.push_back(y == 0 ? first_text : std::string{});
            }
          } else {
            auto rows = vision->RowsOf(items[i].width, items[i].height, limits[k]);
            if (!rows) return Failure(400, rows.error(), "invalid_media", "messages");
            next.spans.push_back(1U);
            next.rows.push_back(*rows);
            next.span_text.push_back(span_of[i] < media_render.span_text.size()
                                         ? media_render.span_text[span_of[i]]
                                         : std::string{});
          }
        }
        media_render = std::move(next);
        respan();
        return std::nullopt;
      };
      if (!rendered) {
        // Its text's tokens, from a rendering at each new image's least
        // rows.
        const std::vector<std::uint64_t> min_limits(fresh.size(), input.min_pixels);
        if (auto refused = rebuild_fresh_images(min_limits)) return std::unexpected(*refused);
        rendered = render_chat();
      }
      if (rendered) {
        // What the new images may not take: the text, the completion, and
        // every other medium's rows (a kept image's, every video's frames).
        // For row-broken images, `rows_at` counts `[IMG_BREAK]` tokens too,
        // so exclude the fresh images' currently rendered break tokens from
        // `text_tokens`.
        std::uint64_t kept_rows = 0;
        std::uint64_t fresh_breaks = 0;
        for (std::size_t i = 0; i < items.size(); ++i) {
          const std::size_t spans_i = span_of[i + 1] - span_of[i];
          if (std::ranges::find(fresh, i) == fresh.end()) {
            for (std::size_t span = span_of[i]; span < span_of[i + 1]; ++span)
              kept_rows += media_render.rows[span];
          } else if (has_row_break && items[i].kind == chat::MediaKind::kImage && spans_i > 1) {
            fresh_breaks += spans_i - 1;
          }
        }
        const std::uint64_t text_tokens =
            rendered->size() - std::min<std::uint64_t>(rendered->size(), rows_now() + fresh_breaks);
        const std::uint64_t taken = text_tokens + kept_rows + reserve;
        const std::uint64_t budget = usable > taken ? usable - taken : 0;
        auto fit = chat::FitImagesToRows(input, sources, most, budget, rows_at);
        if (!fit)
          return std::unexpected(
              Failure(400,
                      std::format("This model's maximum context length is {} tokens; its new "
                                  "images do not fit in what the text, the completion and the "
                                  "conversation's other media leave: {}",
                                  usable, fit.error()),
                      "context_length_exceeded", "messages"));
        for (std::size_t k = 0; k < fresh.size(); ++k) {
          auto& item = items[fresh[k]];
          item.fit_pixels = fit->most[k];
          item.fit_scale = fit->scale;
        }
        if (auto refused = rebuild_fresh_images(fit->most)) return std::unexpected(*refused);
        rendered = render_chat();
      }
    }
  }
  if (!rendered && failure == ChatRenderFailure::kTooLong) {
    return std::unexpected(ContextExceeded(usable));
  }
  if (!rendered && failure == ChatRenderFailure::kMemory) {
    return std::unexpected(api::MemoryRefusal(memory, needed, "tokenizing the conversation"));
  }
  if (!rendered && failure == ChatRenderFailure::kCancelled && pulse != nullptr &&
      pulse->cancels() != cancels) {
    // Stopped by the hang ladder (rung 1): the work stops here, so the
    // next request's is not asked to stop too.
    pulse->Clear();
    return std::unexpected(Failure(
        503, "the conversation's rendering made no progress and was cancelled: retry the request",
        "backend_hung"));
  }
  if (!rendered && failure == ChatRenderFailure::kCancelled) {
    // The exchange answers for why (the client gone, the runtime stopping).
    return std::unexpected(Failure(exchange.timed_out() ? 504 : 503,
                                   exchange.timed_out()
                                       ? "the request timed out while its conversation was rendered"
                                       : "the request ended while its conversation was rendered",
                                   exchange.timed_out() ? "request_timeout" : "request_ended"));
  }
  if (!rendered) {
    return std::unexpected(
        Failure(400, "the conversation cannot be rendered: " + rendered.error(), {}, "messages"));
  }
  if (conversation.media != nullptr) {
    // Each image's rows in the tokens: exactly its encoder's rows, each the
    // placeholder (its begin token), between its wrap tokens: its part's
    // own (MediaRender::part_wraps) where a request mixes kinds.
    struct SpanWrap {
      bool embedded_boundaries = false;
      std::optional<std::int32_t> begin, end;
      bool wrap_clip = false;
      std::size_t part = 0;
    };
    std::vector<SpanWrap> span_wraps;
    span_wraps.reserve(media_render.rows.size());
    {
      const std::size_t parts = media_render.part_wraps.empty() ? media_render.spans.size()
                                                                : media_render.part_wraps.size();
      for (std::size_t part = 0; part < std::max<std::size_t>(parts, 1); ++part) {
        const bool own = !media_render.part_wraps.empty();
        const auto& w =
            own ? media_render.part_wraps[part] : chat::Conversation::MediaRender::Wrap{};
        const std::string& begin_str = own ? w.begin : media_render.begin;
        const std::string& end_str = own ? w.end : media_render.end;
        const SpanWrap wrap{.embedded_boundaries = own && w.embedded_boundaries,
                            .begin = begin_str.empty() ? std::optional<std::int32_t>{}
                                                       : model.tokenizer().Find(begin_str),
                            .end = model.tokenizer().Find(end_str),
                            .wrap_clip = own ? w.wrap_clip : media_render.wrap_clip,
                            .part = part};
        if (!begin_str.empty() && !wrap.begin)
          return std::unexpected(
              Failure(500, "the vision model's image wrap tokens are not its vocabulary's"));
        const std::size_t count = [&]() -> std::size_t {
          if (media_render.spans.empty()) {
            return media_render.part_wraps.empty() ? media_render.rows.size() : 1;
          }
          return part < media_render.spans.size() ? media_render.spans[part] : 0;
        }();
        for (std::size_t k = 0; k < count; ++k) span_wraps.push_back(wrap);
      }
    }
    const std::optional<std::int32_t> row_break_id =
        media_render.row_break.empty() ? std::optional<std::int32_t>{}
                                       : model.tokenizer().Find(media_render.row_break);
    const std::optional<std::int32_t> placeholder_id =
        media_render.placeholder.empty() ? std::optional<std::int32_t>{}
                                         : model.tokenizer().Find(media_render.placeholder);
    if ((!media_render.row_break.empty() && !row_break_id) ||
        (!media_render.placeholder.empty() && !placeholder_id))
      return std::unexpected(
          Failure(500, "the vision model's image wrap tokens are not its vocabulary's"));
    if (media_first.size() != media_render.rows.size() ||
        span_wraps.size() != media_render.rows.size() ||
        std::ranges::any_of(span_wraps, [](const SpanWrap& w) { return !w.end; }))
      return std::unexpected(
          Failure(500, "the vision model's image wrap tokens are not its vocabulary's"));
    for (std::size_t i = 0; i < media_first.size(); ++i) {
      const std::uint64_t first = media_first[i];
      const std::uint64_t rows = media_render.rows[i];
      const auto& begin = span_wraps[i].begin;
      const auto& end = span_wraps[i].end;
      const std::int32_t placeholder = placeholder_id.value_or(begin.value_or(*end));
      // In one wrap around a clip (MediaRender::wrap_clip), a window's rows
      // may run straight into the next window's (or be separated by a single
      // `row_break` control token for 2-D merged image grids).
      const std::uint64_t gap = row_break_id ? 1ULL : 0ULL;
      const bool prev_adjoins = span_wraps[i].wrap_clip && i > 0 &&
                                span_wraps[i - 1].part == span_wraps[i].part &&
                                media_first[i - 1] + media_render.rows[i - 1] + gap == first &&
                                (!row_break_id || (*rendered)[first - 1] == *row_break_id);
      const bool next_adjoins = span_wraps[i].wrap_clip && i + 1 < media_first.size() &&
                                span_wraps[i + 1].part == span_wraps[i].part &&
                                media_first[i + 1] == first + rows + gap &&
                                (!row_break_id || (first + rows < rendered->size() &&
                                                   (*rendered)[first + rows] == *row_break_id));
      const bool begin_ok =
          !begin || prev_adjoins || (first > 0 && (*rendered)[first - 1] == *begin);
      if (first + rows > rendered->size() ||
          (!span_wraps[i].embedded_boundaries &&
           (first + rows == rendered->size() || !begin_ok ||
            ((*rendered)[first + rows] != *end && !next_adjoins))) ||
          !std::all_of(rendered->begin() + static_cast<std::ptrdiff_t>(first),
                       rendered->begin() + static_cast<std::ptrdiff_t>(first + rows),
                       [&](std::int32_t id) { return id == placeholder; }))
        return std::unexpected(
            Failure(500, "an image's rows did not render between its wrap tokens"));
      // A turn boundary inside an image's rows would split them.
      for (std::uint32_t* boundary : {&result.stable_boundary, &result.prefix_boundary})
        if (*boundary > first && *boundary < first + rows)
          *boundary = static_cast<std::uint32_t>(first);
    }
    result.media_first = std::move(media_first);
    // What each image was fitted to, for the response's `llmp` object
    // (P3a-3c; docs/client-api-baseline.md): its source and fitted sizes,
    // its rows, the detail it asked for and the context's scale.
    if (clips && !images) {
      // Each clip as decoded, resampled and split (the `llmp.audio` report).
      result.media_fit = "\"audio\":[" + audio_report + "]";
      result.audio_plans = std::move(audio_plans);
    } else if (images) {
      // Each new image's fit, kept for its conversation's later turns once
      // the reply is known (the route calls remember_fits with its digest):
      // a latest-turn image's under FitMemoKey of its prefix, that reply and
      // its own ordinal and digest, so a regenerated or diverging reply is
      // its own entry and each image of the turn has its own; an earlier
      // turn's image the memo lacked, under its key as it stands.
      if (image_contract->input.align != 0) {
        struct Pending {
          std::array<std::uint8_t, 32> context;
          bool latest;
          std::uint32_t ordinal;
          std::array<std::uint8_t, 32> digest;
          FitMemo::Fit fit;
        };
        std::vector<Pending> pending;
        for (std::size_t i = 0; i < conversation.validated_media.size(); ++i) {
          const auto& item = conversation.validated_media[i];
          if (i < fit_kept.size() && !fit_kept[i])
            pending.push_back(
                {.context = item.context,
                 .latest = item.latest_turn,
                 .ordinal = item.ordinal,
                 .digest = item.digest,
                 .fit = item.kind == chat::MediaKind::kVideo
                            ? FitMemo::Fit{.most = item.video_frames, .scale = 1.0}
                            : FitMemo::Fit{.most = item.fit_pixels, .scale = item.fit_scale}});
        }
        if (!pending.empty())
          result.remember_fits = [memo = vision->fit_memo(), retention = vision->retention(),
                                  pending = std::move(pending)](
                                     const std::array<std::uint8_t, 32>& reply,
                                     const std::shared_ptr<RequestMemory>& pool) {
            for (const Pending& p : pending)
              memo->Remember(
                  p.latest ? chat::FitMemoKey(p.context, reply, p.ordinal, p.digest) : p.context,
                  p.fit, retention, pool);
          };
      }
      result.media_fit = "\"images\":[";
      std::string videos;
      std::size_t span = 0;
      std::size_t image = 0;
      for (std::size_t i = 0; i < conversation.validated_media.size(); ++i) {
        const auto& item = conversation.validated_media[i];
        if (item.kind == chat::MediaKind::kAudio) {
          // A clip beside the images: its windows' spans (reported in
          // `llmp.audio`, below).
          span += i < media_render.spans.size() ? media_render.spans[i] : 0;
          continue;
        }
        constexpr std::array<std::string_view, 3> kDetail{"auto", "low", "high"};
        if (item.kind == chat::MediaKind::kVideo) {
          // Each video as sampled (slice P5): its stream, the frames taken
          // (the applied rate: frames over the stream's duration), their size.
          auto sampling = chat::SampleVideo(
              chat::VideoForDetail(image_contract->video, image_contract->input, item.detail),
              item.width, item.height, item.video_total_frames, item.video_fps, item.video_frames);
          if (!sampling)
            return std::unexpected(Failure(400, sampling.error(), "invalid_media", "messages"));
          const auto sampled = sampling->sampled_frames;
          std::string indices;
          for (std::size_t k = 0; k < sampled && k < sampling->indices.size(); ++k)
            indices += std::format("{}{}", indices.empty() ? "" : ",", sampling->indices[k]);
          const double applied = item.duration_seconds > 0
                                     ? static_cast<double>(sampled) / item.duration_seconds
                                     : 0.0;
          videos += std::format(
              R"({}{{"source":[{},{}],"frames":{},"fps":{:.6g},"seconds":{:.6g},"sampled":{},)"
              R"("applied_fps":{:.6g},"indices":[{}],"fitted":[{},{}],"rows":{},"kept":{},)"
              R"("detail":"{}","fps_from_timestamps":{}}})",
              videos.empty() ? "" : ",", item.width, item.height, item.video_total_frames,
              item.video_fps, item.duration_seconds, sampled, applied, indices,
              sampling->frame.width, sampling->frame.height, sampling->rows,
              i < fit_kept.size() && fit_kept[i] ? "true" : "false",
              kDetail[static_cast<std::size_t>(item.detail)],
              item.video_fps_from_timestamps ? "true" : "false");
          span += sampling->spans();
          continue;
        }
        auto fitted =
            chat::FitSizeOf(item.width, item.height,
                            ImageFit(*image_contract, item.width, item.height, item.fit_pixels));
        if (!fitted)
          return std::unexpected(Failure(400, fitted.error(), "invalid_media", "messages"));
        const std::uint32_t item_spans =
            i < media_render.spans.size() && media_render.spans[i] > 0 ? media_render.spans[i] : 1U;
        std::uint64_t item_rows = 0;
        for (std::uint32_t t = 0; t < item_spans && span + t < media_render.rows.size(); ++t)
          item_rows += media_render.rows[span + t];
        result.media_fit += std::format(
            R"({}{{"source":[{},{}],"fitted":[{},{}],"rows":{},"detail":"{}","scale":{:.6g},)"
            R"("kept":{}}})",
            image++ == 0 ? "" : ",", item.width, item.height, fitted->width, fitted->height,
            item_rows, kDetail[static_cast<std::size_t>(item.detail)], item.fit_scale,
            i < fit_kept.size() && fit_kept[i] ? "true" : "false");
        span += item_spans;
      }
      result.media_fit += "]";
      if (!videos.empty()) result.media_fit += ",\"videos\":[" + videos + "]";
      // Clips beside the images (AUDIO-3): the `llmp.audio` report too.
      if (clips) {
        result.media_fit += ",\"audio\":[" + audio_report + "]";
        result.audio_plans = std::move(audio_plans);
      }
    }
  }
  if (conversation.media == nullptr) {
    bool has_media = false;
    for (const auto& msg : conversation.messages) {
      if (const auto* parts = msg.content.parts()) {
        for (const auto& p : *parts) {
          if (std::holds_alternative<chat::ImagePart>(p) ||
              std::holds_alternative<chat::AudioPart>(p) ||
              std::holds_alternative<chat::VideoPart>(p)) {
            has_media = true;
            break;
          }
        }
      }
      if (has_media) break;
    }
    if (has_media) {
      const std::uint64_t avail =
          memory.capacity() > memory.used() ? memory.capacity() - memory.used() : 0;
      const auto media_bounds = chat::DeriveMediaIntakeBounds(avail, usable, 0);
      auto validated = chat::InspectAndValidateChatMedia(conversation, media_bounds);
      if (!validated) {
        return std::unexpected(Failure(400, validated.error(), "invalid_media", "messages"));
      }
      conversation.validated_media = std::move(*validated);
      for (auto& item : conversation.validated_media) {
        if (item.token_count == 0) item.token_count = item.estimated_tokens;
      }
    }
  }
  if (!conversation.validated_media.empty()) {
    result.validated_media = std::move(conversation.validated_media);
  }
  // A prompt's media are part of its reuse identity through its tokens: a
  // media model's rows hold each item's key (Llm::MediaKey), and a model
  // without a media renderer refuses media at rendering, above. No caller
  // identity enters it: shared prefixes are node-wide (D-055, 2026-11-13).
  // Media fitting or a template's dynamic values can change tokens. Share
  // only identical renderings, keeping tools and grammar state branch-local.
  if (request.prefix && request.prefix->tokens && request.prefix->tokens->values() == *rendered) {
    result.token_storage = request.prefix->tokens;
  } else {
    auto held = api::PromptTokens::Hold(std::move(*rendered), memory);
    if (!held) {
      return std::unexpected(held.error());
    }
    result.token_storage = std::move(*held);
    if (request.prefix) request.prefix->tokens = result.token_storage;
  }
  const auto prompt = static_cast<std::uint32_t>(result.tokens().size());
  std::uint64_t total_media_tokens = 0;
  for (const auto& item : result.validated_media) {
    const std::uint64_t item_tokens =
        std::max<std::uint64_t>(item.token_count, item.estimated_tokens);
    if (__builtin_add_overflow(total_media_tokens, item_tokens, &total_media_tokens)) {
      return std::unexpected(ContextExceeded(usable));
    }
  }
  std::uint64_t total_prompt_tokens = prompt;
  if (__builtin_add_overflow(total_prompt_tokens, total_media_tokens, &total_prompt_tokens)) {
    return std::unexpected(ContextExceeded(usable));
  }
  if (total_prompt_tokens >= usable) {
    return std::unexpected(
        Failure(400,
                std::format("This model's maximum context length is {} tokens. However, your "
                            "messages resulted in {} tokens. Please reduce the length of the "
                            "messages.",
                            usable, total_prompt_tokens),
                "context_length_exceeded", "messages"));
  }
  result.max_tokens =
      request.max_tokens.value_or(static_cast<std::uint32_t>(usable - total_prompt_tokens));
  if (total_prompt_tokens + result.max_tokens > usable) {
    return std::unexpected(
        Failure(400,
                std::format("This model's maximum context length is {} tokens. However, you "
                            "requested {} tokens ({} in the messages, {} in the completion). "
                            "Please reduce the length of the messages or completion.",
                            usable, total_prompt_tokens + result.max_tokens, total_prompt_tokens,
                            result.max_tokens),
                "context_length_exceeded", "messages"));
  }
  if (!tools && model.think_start() && model.think_end()) {
    const auto marker = std::ranges::find_if(
        result.tokens().rbegin(), result.tokens().rend(), [&](std::int32_t token) {
          return token == *model.think_start() || token == *model.think_end();
        });
    result.reasoning = marker != result.tokens().rend() && *marker == *model.think_start();
  }
  // Output batches and decoder carry survive accepted-and-paused callbacks,
  // independently of whether this request declares tools.
  MemoryCharge output_charge;
  // Tool planning already funds the same constrained_logits_ row.
  const auto modifier_bytes = !tools && request.modifiers.active()
                                  ? std::uint64_t{model.tokenizer().size()} * sizeof(float)
                                  : 0;
  const std::uint64_t output_bytes = modifier_bytes + sizeof(ChatOutput::State) +
                                     sizeof(ChatOutputMemory) + 128 +
                                     (model.tokenizer().longest_token_bytes() * 4);
  if (!output_charge.Add(memory, output_bytes))
    return std::unexpected(
        api::MemoryRefusal(memory, output_bytes, "the generated output continuation"));
  result.output_charge = std::make_shared<ChatOutputMemory>();
  result.output_charge->memory = &memory;
  result.output_charge->fixed = std::move(output_charge);
  if (request.chat_logprobs && (tools || chat::NoToolsReasoningFormat(model.tool_format()))) {
    // A tool constraint forces tokens no row scored, and a channel format's
    // header tokens are consumed by its parser, so no token's text is its
    // answer's alone: refused, never invented (T6a-4).
    return std::unexpected(
        Failure(400,
                tools ? "logprobs are not supported together with tools on this route yet"
                      : "logprobs are not supported for this model's channel format yet",
                "logprobs_unsupported", "logprobs"));
  }
  if (tools) {
    const auto& format = *model.tool_format();
    const auto kind = request.tools->request.choice().kind;
    if ((kind == chat::ToolChoiceKind::kRequired || kind == chat::ToolChoiceKind::kNamed) &&
        format.arguments == chat::ToolArguments::kJsonEnvelope && !format.bare_envelope)
      return std::unexpected(Failure(400, "this format has no verified tool-name constraint",
                                     "tool_choice_unsupported", "tool_choice"));
    // Raw generated bytes are bounded by the token allowance; this is a
    // consistency bound only. Memory follows the output's actual bytes
    // (FundToolOutput), never max_tokens.
    std::size_t generated = 0;
    if (__builtin_mul_overflow(std::size_t{result.max_tokens},
                               model.tokenizer().longest_token_bytes(), &generated) ||
        generated > std::numeric_limits<std::size_t>::max() / 16)
      return std::unexpected(
          Failure(400, "generated tool output exceeds addressable bytes", {}, "max_tokens"));
    // The constrained row's scratch, the forced-span planner and the empty
    // output state; nothing here scales with max_tokens.
    const auto planner = model.tokenizer().ForcedSpanBytes(
        model.tokenizer().longest_token_bytes() + (request.tools->request.NameBytes() * 6) +
        format.block_begin.size() + format.call_begin.size() + format.name_end.size() +
        format.name_key.size() + 8);
    const auto open = chat::ToolOutputBytes(format, 0);
    std::uint64_t bytes = 0;
    if (!open ||
        __builtin_add_overflow(std::uint64_t{model.tokenizer().size()} * sizeof(float),
                               std::uint64_t{*open}, &bytes) ||
        __builtin_add_overflow(bytes, planner, &bytes) ||
        __builtin_add_overflow(bytes, sizeof(ChatTools) + sizeof(ChatOutput::State), &bytes))
      return std::unexpected(Failure(400, "tool planning exceeds addressable bytes", {}, "tools"));
    MemoryCharge paid;
    if (!paid.Add(memory, bytes))
      return std::unexpected(api::MemoryRefusal(memory, bytes, "the generated tool-call state"));
    auto owner = std::make_shared<ChatTools>();
    owner->charge = std::move(paid);
    owner->memory = &memory;
    owner->fixed = bytes - *open;
    owner->options = request.tools;
    owner->format = format;
    owner->limits = {.max_bytes = generated,
                     .max_depth = api::kMaxJsonDepth,
                     .max_values = generated + 64,
                     .max_string_bytes = generated};
    const auto stops = model.StopTokens();
    std::vector<std::int32_t> terminals(stops.begin(), stops.end());
    const auto extra = model.ChatStops();
    owner->sampling = std::make_shared<chat::ToolSampling>(
        model.tokenizer(), format, request.tools->request, owner->limits, result.reasoning,
        terminals, extra, result.may_reason, model.tool_spelling());
    owner->sampling->Budget(result.max_tokens, usable - prompt);
    result.tools = std::move(owner);
  } else if (chat::NoToolsReasoningFormat(model.tool_format()) != nullptr) {
    // No tools, and a format whose reasoning is a channel the route splits
    // (ToolCallFormat::channel_reasoning, harmony's analysis channel alone):
    // the same interpreter splits reasoning from the answer and consumes the
    // format's headers, with tool calls refused (tool_choice none) and
    // sampling unconstrained. Every other format keeps the plain path.
    const auto& format = *model.tool_format();
    std::size_t generated = 0;
    if (__builtin_mul_overflow(std::size_t{result.max_tokens},
                               model.tokenizer().longest_token_bytes(), &generated) ||
        generated > std::numeric_limits<std::size_t>::max() / 16)
      return std::unexpected(
          Failure(400, "generated output exceeds addressable bytes", {}, "max_tokens"));
    const base::json::Limits limits{.max_bytes = generated,
                                    .max_depth = api::kMaxJsonDepth,
                                    .max_values = generated + 64,
                                    .max_string_bytes = generated};
    auto none = chat::ToolRequest::Create(
        {}, chat::ToolChoice{.kind = chat::ToolChoiceKind::kNone, .name = {}}, false, limits);
    if (!none) return std::unexpected(Failure(500, none.error(), "reasoning_unsupported", {}));
    const auto open = chat::ToolOutputBytes(format, 0);
    std::uint64_t bytes = 0;
    if (!open ||
        __builtin_add_overflow(
            std::uint64_t{*open},
            sizeof(ChatTools) + sizeof(api::ToolOptions) + sizeof(ChatOutput::State), &bytes))
      return std::unexpected(
          Failure(400, "reasoning output exceeds addressable bytes", {}, "max_tokens"));
    MemoryCharge paid;
    if (!paid.Add(memory, bytes))
      return std::unexpected(api::MemoryRefusal(memory, bytes, "the reasoning output state"));
    auto options = std::make_shared<api::ToolOptions>();
    options->request = std::move(*none);
    auto owner = std::make_shared<ChatTools>();
    owner->charge = std::move(paid);
    owner->memory = &memory;
    owner->fixed = bytes - *open;
    owner->options = std::move(options);
    owner->format = format;
    owner->limits = limits;
    result.tools = std::move(owner);
  }
  if (auto spec = BuildGrammarSpec(request); spec.has_value()) {
    if (request.continue_assistant)
      return std::unexpected(Failure(400, "assistant continuation cannot use a grammar",
                                     "incompatible_assistant_continuation",
                                     request.structured_output ? "response_format" : "tools"));
    auto vocab = model.GrammarVocabulary();
    if (!vocab) {
      return std::unexpected(Failure(500, vocab.error().message, "grammar_error", {}));
    }
    auto handle = SharedGrammarCompiler().CompileAsync(*vocab, *spec);
    auto compiled = handle.Wait();
    if (!compiled) {
      const auto code = compiled.error().code;
      if (code == grammar::ErrorCode::kCompileFailed ||
          code == grammar::ErrorCode::kInvalidVocabulary ||
          code == grammar::ErrorCode::kCancelled) {
        return std::unexpected(Failure(500, compiled.error().message, "grammar_error", {}));
      }
      const std::string param =
          spec->kind == grammar::GrammarKind::kStrictToolArguments ? "tools" : "response_format";
      return std::unexpected(Failure(400, compiled.error().message, "unsupported_schema", param));
    }
    // kStrictToolArguments compiles a bare JSON-object grammar; when an
    // envelope-based ToolSampling mask is active, attach the compiled schema
    // to ChatTools so ChatOutput::Send validates every parsed tool call's
    // arguments before forwarding them to the client (never silently skipping
    // strict enforcement). Otherwise constrain token generation directly.
    const bool tool_envelope_active = result.tools != nullptr && result.tools->sampling != nullptr;
    if (spec->kind == grammar::GrammarKind::kStrictToolArguments && tool_envelope_active) {
      result.tools->strict_arguments_grammar =
          std::make_shared<const grammar::CompiledGrammarHandle>(compiled->Clone());
    } else {
      const std::string_view marker = (result.reasoning || result.may_reason)
                                          ? model.reasoning_end_marker()
                                          : std::string_view{};
      auto constraint = GrammarConstraint::Create(*compiled, BuildMatcherOptions(request, marker));
      if (!constraint) {
        return std::unexpected(Failure(500, constraint.error(), "grammar_error", {}));
      }
      result.grammar = std::make_shared<GrammarConstraint>(std::move(*constraint));
    }
  }
  return result;
}

bool ChatOutput::Text(std::string_view text) {
  const bool go = state_->thinking ? exchange_.Reasoning(text) : exchange_.Content(text);
  state_->any_content = state_->any_content || !state_->thinking;
  return go;
}

chat::ToolInterpreter::Flow ChatOutput::Send(chat::ToolEvent event) {
  bool go = true;
  if (const auto* text = std::get_if<chat::TextPart>(&event)) {
    go = Text(text->text);
  } else if (const auto* call = std::get_if<chat::ToolUsePart>(&event)) {
    if (state_->tools && state_->tools->strict_arguments_grammar &&
        !ValidateStrictToolArguments(*state_->tools->strict_arguments_grammar, call->input_json)) {
      state_->error = Failure(500, "generated tool call arguments violated the strict schema",
                              "tool_output_invalid");
      state_->sink_cancelled = true;
      return chat::ToolInterpreter::Flow::kCancel;
    }
    go = exchange_.ToolCall(*call);
  } else if (std::holds_alternative<chat::ToolReasoningBegin>(event)) {
    state_->thinking = true;  // the model opened reasoning itself
  } else {
    state_->thinking = false;
    go = exchange_.Reasoning({});
  }
  // The sink accepted the event even when the resulting buffered output pauses
  // it. This outcome must not poison the parser like a stop/disconnect does.
  if (exchange_.Yielding() || exchange_.Paused()) return chat::ToolInterpreter::Flow::kPause;
  if (!go) state_->sink_cancelled = true;
  return go ? chat::ToolInterpreter::Flow::kContinue : chat::ToolInterpreter::Flow::kCancel;
}

bool ChatOutput::Scored(std::expected<api::TokenLogprob, api::Error> row) {
  if (!row) {
    state_->error = std::move(row.error());
    return false;
  }
  if (row->top.size() > state_->score_top) row->top.resize(state_->score_top);
  state_->scored.push_back(std::move(*row));
  return true;
}

std::optional<api::TokenLogprob> ChatOutput::TakeScore(std::int32_t token) {
  if (state_->scored.empty()) return std::nullopt;
  if (state_->scored.front().id != token) {
    // Scores arrive in token order; a gap would attach the wrong score to
    // every later token, so the request fails instead.
    state_->error = Failure(500, "a generated token's score is out of order", "internal_error");
    return std::nullopt;
  }
  auto score = std::move(state_->scored.front());
  state_->scored.pop_front();
  return score;
}

void ChatOutput::ScoreInto(GenerateOptions& options, std::uint32_t top, std::size_t limit) {
  if (!state_->rows) {
    state_->score_top = top;
    state_->rows.emplace(model_.tokenizer(), false, true, 0, state_->score_budget, limit);
    state_->rows->KeepBytes();
  }
  options.on_logits = [this, top](std::int32_t id, std::span<const float> row) {
    return Scored(state_->rows->Add(id, row, top)) && exchange_.Continue();
  };
  if (top <= execution::kSampleTopMost) {
    // A plain step may score its row on the device instead (T6a-3).
    options.on_scores = [this](std::int32_t id, const execution::TokenScores& scores) {
      return Scored(state_->rows->AddScores(id, scores)) && exchange_.Continue();
    };
    options.score_top = top;
  }
}

bool ChatOutput::pending() const {
  return state_->consumed < state_->unread.size() || (state_->parser && state_->parser->paused()) ||
         (state_->finishing && !state_->finished);
}

bool ChatOutput::ReserveUnread(std::size_t capacity, bool granted) {
  if (capacity <= state_->unread.capacity()) return true;
  const auto owner = state_->output_charge;
  if (!owner) {  // direct, unfunded module tests
    state_->unread.reserve(capacity);
    return true;
  }
  const auto most = std::numeric_limits<std::uint64_t>::max();
  const std::uint64_t bytes =
      capacity > most / sizeof(std::int32_t) ? most : capacity * sizeof(std::int32_t);
  MemoryCharge replacement;
  // Both capacities coexist during replacement. A callback cannot reclaim
  // native state in the middle of the model unit that produced this batch.
  if (capacity > most / sizeof(std::int32_t) || !replacement.Add(*owner->memory, bytes, granted)) {
    state_->error = api::MemoryRefusal(*owner->memory, bytes, "the generated output continuation");
    return false;
  }
  std::vector<std::int32_t> unread;
  unread.reserve(capacity);
  base::Check(unread.capacity() == capacity, "output vector exceeded its funded capacity");
  unread.insert(unread.end(), state_->unread.begin(), state_->unread.end());
  state_->unread.swap(unread);
  std::vector<std::int32_t>().swap(unread);
  owner->unread = std::move(replacement);
  return true;
}

bool ChatOutput::PrepareUnit(std::uint32_t tokens) {
  if (state_->error || state_->finished) return false;
  if (tokens > state_->unread.max_size() - state_->unread.size()) {
    state_->error = Failure(500, "generated output exceeds addressable memory", "output_too_large");
    return false;
  }
  if (!ReserveUnread(state_->unread.size() + tokens, false)) return false;
  if (state_->tools) {
    const auto longest = model_.tokenizer().longest_token_bytes();
    std::size_t incoming = 0;
    std::size_t open = 0;
    // Invalid input bytes can each decode to a three-byte replacement. Include
    // the decoder's held UTF-8 tail beside this unit's new bytes.
    if (!state_->parser) {
      state_->error = Failure(500, "tool parser is uninitialized", "tool_output_invalid");
      return false;
    }
    if (__builtin_mul_overflow(std::size_t{tokens} + 4, longest, &incoming) ||
        __builtin_mul_overflow(incoming, std::size_t{3}, &incoming) ||
        __builtin_add_overflow(state_->parser->buffered(), incoming, &open)) {
      state_->error =
          Failure(500, "generated tool output exceeds addressable memory", "tool_output_invalid");
      return false;
    }
    if (auto refused = FundToolOutput(*state_->tools, open, false)) {
      state_->error = std::move(refused);
      return false;
    }
  }
  return true;
}

bool ChatOutput::Push(std::span<const std::int32_t> fresh) {
  if (state_->error || state_->finished) return false;
  // Fund before draining: a refused new batch has no token/output effects.
  if (fresh.size() > state_->unread.max_size() - state_->unread.size()) {
    state_->error = Failure(500, "generated output exceeds addressable memory", "output_too_large");
    return false;
  }
  if (pending() && !ReserveUnread(state_->unread.size() + fresh.size())) return false;
  // Before another causal unit the adapters must drain any accepted suffix.
  if (pending()) {
    if (!exchange_.Yielding() && !exchange_.Paused() && !Drain() && !exchange_.Yielding() &&
        !exchange_.Paused())
      return false;
    if (exchange_.Yielding() || pending()) {
      if (fresh.size() > state_->unread.max_size() - state_->unread.size() ||
          !ReserveUnread(state_->unread.size() + fresh.size()))
        return false;
      state_->unread.insert(state_->unread.end(), fresh.begin(), fresh.end());
      return !exchange_.Yielding() && exchange_.Paused();
    }
  }
  if (!ReserveUnread(fresh.size())) return false;
  state_->unread.assign(fresh.begin(), fresh.end());
  state_->consumed = 0;
  if (state_->defer_drain) {
    state_->deferred_drain = !fresh.empty();
    return true;
  }
  const bool drained = Drain();
  return drained || (!exchange_.Yielding() && exchange_.Paused());
}

bool ChatOutput::Drain() {
  state_->deferred_drain = false;
  if (state_->error || exchange_.Stopped()) return false;
  const auto sink = [this](chat::ToolEvent event) { return Send(std::move(event)); };
  const auto checked = [&](chat::ToolStatus status) {
    if (!status && !state_->sink_cancelled && !exchange_.Stopped() && !exchange_.Yielding() &&
        !exchange_.Paused())
      state_->error =
          Failure(500, "the generated tool call could not be interpreted: " + status.error(),
                  "tool_output_invalid");
    return status.has_value();
  };
  if (state_->parser && state_->parser->paused()) {
    if (!checked(state_->parser->Resume(sink))) return false;
    if (state_->parser->paused()) return false;
    if (state_->parser->ended()) {
      state_->finished = true;
      return !state_->error;
    }
  }
  while (state_->consumed < state_->unread.size()) {
    const auto token = state_->unread[state_->consumed++];
    std::string piece;
    auto score = TakeScore(token);
    if (state_->error) return false;
    if (state_->tools) {
      // A reasoning-only parser (no tools declared) has no sampler.
      const bool kept =
          state_->tools->sampling
              ? state_->tools->sampling->Preserves(token)
              : chat::ToolSampling::Preserves(state_->tools->format, model_.tokenizer(), token);
      if (model_.tokenizer().Kind(token) == tokenizer::TokenKind::kControl && !kept) continue;
      if (auto decoded = state_->decoder.Push(token, piece); !decoded) {
        state_->error = Failure(500, "generated token could not be decoded", "tool_output_invalid");
        return false;
      }
      if (!state_->parser) {
        state_->error = Failure(500, "tool parser is uninitialized", "tool_output_invalid");
        return false;
      }
      if (auto refused =
              FundToolOutput(*state_->tools, state_->parser->buffered() + piece.size())) {
        state_->error = std::move(refused);
        return false;
      }
      if (!checked(state_->parser->Push(piece, sink)) || state_->parser->paused()) return false;
    } else {
      if (state_->thinking && model_.think_end() && token == *model_.think_end()) {
        state_->decoder.Finish(piece);
        if (!Text(piece)) return false;
        state_->thinking = false;
      } else if (!state_->thinking && !state_->any_content && model_.think_start() &&
                 token == *model_.think_start()) {
        state_->thinking = true;
      } else {
        std::ignore = state_->decoder.Push(token, piece);
        if (!state_->thinking && score) {
          // The answer's token: its score goes with the text it made (none
          // yet when it only began a UTF-8 sequence).
          score->text_bytes = piece.size();
          std::vector<api::TokenLogprob> scores;
          scores.push_back(std::move(*score));
          state_->any_content = state_->any_content || !piece.empty();
          if (!exchange_.Content(piece, std::move(scores))) return false;
        } else if (!piece.empty() && !Text(piece)) {
          return false;
        }
      }
    }
    if (exchange_.Yielding() || exchange_.Paused()) return false;
  }
  state_->unread.clear();
  state_->consumed = 0;
  if (state_->finishing && !state_->finished) return Finish(*state_->finishing);
  return exchange_.Continue();
}

bool ChatOutput::Finish(bool stopped) {
  if (state_->finished) return !state_->error;
  state_->finishing = stopped;
  if (state_->consumed < state_->unread.size() || (state_->parser && state_->parser->paused()))
    return Drain();
  if (exchange_.Stopped()) {
    state_->finished = true;
    return true;
  }
  const auto sink = [this](chat::ToolEvent event) { return Send(std::move(event)); };
  std::string rest;
  if (!state_->decoder_finished) {
    state_->decoder_finished = true;
    state_->decoder.Finish(rest);
  }
  if (state_->parser) {
    if (!rest.empty()) {
      if (auto refused = FundToolOutput(*state_->tools, state_->parser->buffered() + rest.size())) {
        state_->error = std::move(refused);
        state_->finished = true;
        return false;
      }
    }
    auto status = rest.empty() ? chat::ToolStatus{} : state_->parser->Push(rest, sink);
    if (status && !state_->parser->paused())
      status = state_->parser->Finish(stopped ? chat::ToolFinish::kStop : chat::ToolFinish::kLength,
                                      sink);
    if (!status && !state_->sink_cancelled && !exchange_.Stopped())
      state_->error =
          Failure(500, "the generated tool call could not be interpreted: " + status.error(),
                  "tool_output_invalid");
    if (state_->parser->paused()) return false;
  } else if (!rest.empty() && !Text(rest)) {
    return false;
  }
  state_->finished = true;
  return !state_->error;
}

bool FinishOrCarry(ChatOutput& output, bool complete, bool stopped, bool yielding) {
  if (yielding && !complete) return true;
  (void)output.Finish(stopped);
  return yielding && !output.error() && !output.done();
}

std::expected<std::shared_ptr<ChatResume>, api::Error> KeepContinuation(
    const ChatPrompt& prompt, const Generation& generation, const GenerateOptions& options,
    std::shared_ptr<ChatOutput::State> output, std::uint32_t reused, RequestMemory& memory,
    Llm::Branch* branch, std::shared_ptr<api::LiteralOutput> literal) {
  // Charge both copies before constructing them. The immutable prompt
  // itself is shared with the continuation and already owns its charge.
  const std::uint64_t ids = prompt.tokens().size() + generation.tokens.size() +
                            (generation.tokens.empty() ? 0 : generation.tokens.size() - 1);
  MemoryCharge charge;
  const std::uint64_t bytes = sizeof(ChatResume) + (ids * sizeof(std::int32_t));
  if (!charge.Add(memory, bytes)) {
    return std::unexpected(api::MemoryRefusal(memory, bytes, "the request continuation"));
  }
  return std::make_shared<ChatResume>(prompt, generation, options, std::move(output), reused,
                                      std::move(charge), branch, std::move(literal));
}

std::optional<api::Error> FitChatImages(const VisionLlm& model, const ChatPrompt& rendered,
                                        RequestMemory& memory, std::vector<VisionImage>& images,
                                        std::vector<std::vector<float>>& rows,
                                        std::vector<Llm::PromptMedia>& media, MemoryCharge& charge,
                                        const std::function<bool()>& cancelled) {
  auto plan = PlanChatImages(model, rendered, memory);
  if (!plan) return plan.error();
  // What its media hold on the host while it runs: each image's fitted
  // pixels and its rows, each audio window's features and rows, and beside
  // them the largest decode's own peak while they decode (bounded below).
  const bool only_audio =
      !plan->items.empty() && std::ranges::all_of(plan->items, [](const auto* item) {
        return item->kind == chat::MediaKind::kAudio;
      });
  if (!charge.Add(memory, plan->held))
    return api::MemoryRefusal(memory, plan->held,
                              only_audio ? "the request's audio" : "the request's images");
  MemoryCharge decode;
  if (!decode.Add(memory, plan->peak)) {
    const std::string_view what = [&]() -> std::string_view {
      if (plan->videos != 0) return "decoding a video";
      return only_audio ? "decoding audio" : "decoding an image";
    }();
    return api::MemoryRefusal(memory, plan->peak, what);
  }
  return FitPlannedImages(model, rendered, *plan, images, rows, media, cancelled);
}

std::expected<MediaFitPlan, api::Error> PlanChatImages(const VisionLlm& model,
                                                       const ChatPrompt& rendered,
                                                       RequestMemory& memory) {
  // Images, videos as their sampled frames (slice P5) and audio clips as
  // their windows (P4), in order: each image one span, each frame one, each
  // window one. Each kind is its own encoder's (a part of a kind the model
  // has no encoder for was refused when the prompt was prepared).
  const VisionContract* image = model.image();
  const VisionContract* audio = model.audio();
  MediaFitPlan plan;
  plan.samplings.resize(rendered.validated_media.size());
  plan.decodes.resize(rendered.validated_media.size());
  plan.clips.resize(rendered.validated_media.size());
  std::size_t spans = 0;
  std::size_t clip = 0;
  for (std::size_t v = 0; v < rendered.validated_media.size(); ++v) {
    const auto& item = rendered.validated_media[v];
    if (item.kind == chat::MediaKind::kAudio) {
      if (audio == nullptr)
        return std::unexpected(
            Failure(400, "this model takes no audio", "unsupported_content_type", "messages"));
      // The clip's plan, made once with its prompt (PrepareChat).
      if (clip >= rendered.audio_plans.size() || rendered.audio_plans[clip] == nullptr)
        return std::unexpected(Failure(500, "an audio clip reached its fit without its plan"));
      const AudioPlan* clip_plan = rendered.audio_plans[clip++].get();
      // Its windows' features and rows, and its decode's peak.
      for (const auto& span : clip_plan->spans) {
        const std::uint64_t each = ((std::uint64_t{span.frames} * audio->audio_input.mel.bins) +
                                    (std::uint64_t{span.rows} * audio->width)) *
                                   sizeof(float);
        if (__builtin_add_overflow(plan.held, each, &plan.held))
          return std::unexpected(api::MemoryRefusal(memory, plan.held, "the request's audio"));
      }
      spans += clip_plan->spans.size();
      plan.decodes[plan.items.size()] = {.peak = (clip_plan->header.frames + clip_plan->samples) *
                                                 sizeof(float)};
      plan.peak = std::max(plan.peak, plan.decodes[plan.items.size()].peak);
      plan.clips[plan.items.size()] = clip_plan;
      plan.items.push_back(&item);
      continue;
    }
    if (item.kind != chat::MediaKind::kVideo && item.kind != chat::MediaKind::kImage) continue;
    if (image == nullptr)
      return std::unexpected(
          Failure(400, "this model takes no images", "unsupported_content_type", "messages"));
    const auto& contract = *image;
    if (item.kind == chat::MediaKind::kVideo) {
      auto sampling = chat::SampleVideo(
          chat::VideoForDetail(contract.video, contract.input, item.detail), item.width,
          item.height, item.video_total_frames, item.video_fps, item.video_frames);
      if (!sampling)
        return std::unexpected(Failure(400, sampling.error(), "invalid_media", "messages"));
      const std::uint64_t pixels = std::uint64_t{sampling->frame.width} * sampling->frame.height;
      const std::uint64_t temporal = std::max<std::uint64_t>(1, sampling->temporal_patch);
      std::uint64_t each =
          ((pixels * 3 * temporal) + (std::uint64_t{sampling->rows} * contract.row_values())) *
          sizeof(float);
      if (__builtin_mul_overflow(each, sampling->spans(), &each) ||
          __builtin_add_overflow(plan.held, each, &plan.held))
        return std::unexpected(api::MemoryRefusal(memory, plan.held, "the request's videos"));
      spans += sampling->spans();
      // Its decode's peak (the decoder's frames and state) while it decodes.
      plan.decodes[plan.items.size()] = {.peak = chat::media::VideoDecodePeakBytes(
                                             std::max(item.width, item.video_stated_width),
                                             std::max(item.height, item.video_stated_height))};
      plan.peak = std::max(plan.peak, plan.decodes[plan.items.size()].peak);
      plan.samplings[plan.items.size()] = std::move(*sampling);
      plan.items.push_back(&item);
      ++plan.videos;
      continue;
    }
    std::uint32_t item_spans = 1;
    std::uint64_t each = 0;
    std::uint64_t tile_rgb_peak = 0;
    if (contract.input.max_tiles_per_side != 0) {
      auto tiles = chat::PlanTiles(item.width, item.height, contract.input);
      if (!tiles) return std::unexpected(Failure(400, tiles.error(), "invalid_media", "messages"));
      item_spans = tiles->tile_count;
      const std::uint64_t pixels = std::uint64_t{contract.input.width} * contract.input.height;
      const std::uint64_t per_tile =
          ((pixels * 3) + (std::uint64_t{contract.rows} * contract.row_values())) * sizeof(float);
      if (__builtin_mul_overflow(per_tile, item_spans, &each))
        return std::unexpected(api::MemoryRefusal(memory, plan.held, "the request's images"));
      // Transient RGB buffers live during TileImage: tile_count crops plus the
      // refined canvas when sliced (overview is moved into the crops vector).
      std::uint64_t tile_rgb = 0;
      std::uint64_t crops_rgb = 0;
      std::uint64_t refined_rgb = 0;
      if (__builtin_mul_overflow(pixels, std::uint64_t{3}, &tile_rgb) ||
          __builtin_mul_overflow(tile_rgb, item_spans, &crops_rgb))
        return std::unexpected(api::MemoryRefusal(memory, plan.held, "the request's images"));
      if (tiles->grid_x > 0 && tiles->grid_y > 0) {
        std::uint64_t refined_px = 0;
        if (__builtin_mul_overflow(std::uint64_t{tiles->refined.width},
                                   std::uint64_t{tiles->refined.height}, &refined_px) ||
            __builtin_mul_overflow(refined_px, std::uint64_t{3}, &refined_rgb))
          return std::unexpected(api::MemoryRefusal(memory, plan.held, "the request's images"));
      }
      if (__builtin_add_overflow(crops_rgb, refined_rgb, &tile_rgb_peak))
        return std::unexpected(api::MemoryRefusal(memory, plan.held, "the request's images"));
    } else {
      auto fitted = chat::FitSizeOf(item.width, item.height,
                                    ImageFit(contract, item.width, item.height, item.fit_pixels));
      auto image_rows = model.RowsOf(item.width, item.height, item.fit_pixels);
      if (!fitted || !image_rows)
        return std::unexpected(Failure(400, !fitted ? fitted.error() : image_rows.error(),
                                       "invalid_media", "messages"));
      const std::uint64_t pixels = std::uint64_t{fitted->width} * fitted->height;
      each = ((pixels * 3) + (std::uint64_t{*image_rows} * contract.row_values())) * sizeof(float);
      if (!contract.row_break.empty()) {
        auto grid = EncoderGridOf(contract, item.width, item.height, item.fit_pixels);
        if (!grid || grid->width == 0 || grid->height == 0)
          return std::unexpected(
              Failure(400, grid ? "row-broken image requires non-empty grid" : grid.error(),
                      "invalid_media", "messages"));
        item_spans = grid->height;
      }
    }
    if (__builtin_add_overflow(plan.held, each, &plan.held))
      return std::unexpected(api::MemoryRefusal(memory, plan.held, "the request's images"));
    // Its decode planned from the header (chat/image_decode.h), and its
    // whole peak charged to the request memory while it decodes and fits
    // (refused, as any other charge, when it does not fit: 503, or 413 past
    // the whole pool), so no concurrent grant overcommits it.
    auto decode = chat::PlanImageDecode(
        item.bytes,
        {.max_bytes = item.bytes.size(),
         .max_pixels = std::numeric_limits<std::uint64_t>::max(),
         .max_decode_bytes = std::numeric_limits<std::uint64_t>::max()},
        DecodeOptionsOf(contract, item.width, item.height, item.fit_pixels, item.detail));
    if (!decode)
      return std::unexpected(Failure(400,
                                     std::format("image {}: {}", plan.items.size(), decode.error()),
                                     "invalid_media", "messages"));
    std::uint64_t decode_peak = decode->peak_bytes;
    if (__builtin_add_overflow(decode_peak, tile_rgb_peak, &decode_peak))
      return std::unexpected(api::MemoryRefusal(memory, plan.held, "the request's images"));
    plan.decodes[plan.items.size()] = {.peak = decode_peak,
                                       .pixels = std::uint64_t{decode->width} * decode->height};
    plan.peak = std::max(plan.peak, decode_peak);
    spans += item_spans;
    plan.items.push_back(&item);
  }
  plan.samplings.resize(plan.items.size());
  plan.decodes.resize(plan.items.size());
  plan.clips.resize(plan.items.size());
  if (spans != rendered.media_first.size())
    return std::unexpected(Failure(500, "the request's media and their rows' positions differ"));
  plan.spans = spans;
  return plan;
}

std::optional<api::Error> FitPlannedImages(const VisionLlm& model, const ChatPrompt& rendered,
                                           const MediaFitPlan& plan,
                                           std::vector<VisionImage>& images,
                                           std::vector<std::vector<float>>& rows,
                                           std::vector<Llm::PromptMedia>& media,
                                           const std::function<bool()>& cancelled) {
  const auto& items = plan.items;
  images.clear();
  rows.clear();
  media.clear();
  images.reserve(plan.spans);
  rows.reserve(plan.spans);
  media.reserve(plan.spans);
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (items[i]->kind == chat::MediaKind::kAudio) {
      // An audio clip's windows, each one span of its own, decoded,
      // resampled and featured on the host (VisionLlm::FitAudio).
      if (plan.clips[i] == nullptr) return Failure(500, "an audio clip has no plan");
      auto windows =
          model.FitAudio(items[i]->bytes, *plan.clips[i], cancelled ? &cancelled : nullptr);
      if (!windows) return Failure(400, windows.error(), "invalid_media", "messages");
      for (auto& window : *windows) {
        rows.emplace_back(std::size_t{window.rows} * model.contract(window.encoder).width, 0.0F);
        images.push_back(std::move(window));
      }
      continue;
    }
    if (items[i]->kind == chat::MediaKind::kVideo) {
      auto frames =
          model.FitVideo(items[i]->bytes, items[i]->width, items[i]->height,
                         items[i]->video_stated_width, items[i]->video_stated_height,
                         plan.samplings[i], cancelled ? &cancelled : nullptr, items[i]->detail);
      if (!frames)
        return Failure(400, std::format("video {}: {}", i, frames.error()), "invalid_media",
                       "messages");
      for (auto& frame : *frames) {
        rows.emplace_back(std::size_t{frame.rows} * model.contract(frame.encoder).row_values(),
                          0.0F);
        images.push_back(std::move(frame));
      }
      continue;
    }
    if (model.image() != nullptr && model.image()->input.max_tiles_per_side != 0) {
      auto tiles = model.FitTiles(items[i]->bytes,
                                  {.max_bytes = items[i]->bytes.size(),
                                   .max_pixels = plan.decodes[i].pixels,
                                   .max_decode_bytes = plan.decodes[i].peak},
                                  cancelled ? &cancelled : nullptr, items[i]->detail);
      if (!tiles)
        return Failure(400, std::format("image {}: {}", i, tiles.error()), "invalid_media",
                       "messages");
      for (auto& tile : *tiles) {
        rows.emplace_back(std::size_t{tile.rows} * model.contract(tile.encoder).row_values(), 0.0F);
        images.push_back(std::move(tile));
      }
      continue;
    }
    auto fitted =
        model.Fit(items[i]->bytes,
                  {.max_bytes = items[i]->bytes.size(),
                   .max_pixels = plan.decodes[i].pixels,
                   .max_decode_bytes = plan.decodes[i].peak},
                  items[i]->fit_pixels, cancelled ? &cancelled : nullptr, items[i]->detail);
    if (!fitted)
      return Failure(400, std::format("image {}: {}", i, fitted.error()), "invalid_media",
                     "messages");
    const auto& ic = model.contract(fitted->encoder);
    if (!ic.row_break.empty() && fitted->grid_w > 0 && fitted->grid_h > 0) {
      for (std::uint32_t y = 0; y < fitted->grid_h; ++y)
        rows.emplace_back(std::size_t{fitted->grid_w} * ic.row_values(), 0.0F);
    } else {
      rows.emplace_back(std::size_t{fitted->rows} * ic.row_values(), 0.0F);
    }
    images.push_back(std::move(*fitted));
  }
  std::size_t span_at = 0;
  for (std::size_t i = 0; i < images.size(); ++i) {
    const auto& ic = model.contract(images[i].encoder);
    const bool row_broken = !ic.row_break.empty() && images[i].grid_w > 0 && images[i].grid_h > 0;
    const std::uint32_t count = row_broken ? images[i].grid_h : 1U;
    const std::uint32_t span_rows = row_broken ? images[i].grid_w : images[i].rows;
    if (span_at + count > rendered.media_first.size() || span_at + count > rows.size())
      return Failure(500, "the request's frames and their rows' positions differ");
    for (std::uint32_t y = 0; y < count; ++y) {
      media.push_back({.first = rendered.media_first[span_at],
                       .rows = span_rows,
                       .values = rows[span_at],
                       .digest = row_broken ? MediaRowDigest(images[i].digest, y, images[i].grid_h)
                                            : images[i].digest,
                       .bidirectional = ic.spans != VisionSpans::kNone,
                       .grid_w = images[i].grid_w,
                       .grid_h = row_broken ? 1U : images[i].grid_h,
                       .sequential = ic.audio});
      ++span_at;
    }
  }
  if (span_at != rendered.media_first.size())
    return Failure(500, "the request's frames and their rows' positions differ");
  return std::nullopt;
}

namespace {
// The keys of a span of `rows` rows at `first` (Llm::MediaKeysOf: the keys
// belong to the span's full identity, its row count included), the rows past
// the prompt's end dropped.
void KeyRows(const base::Sha256Digest& digest, std::uint32_t rows, std::uint32_t first,
             std::vector<std::int32_t>& out) {
  std::vector<std::int32_t> keys(rows);
  Llm::MediaKeysOf(digest, keys);
  for (std::uint32_t r = 0; r < rows && first + r < out.size(); ++r) out[first + r] = keys[r];
}
}  // namespace

std::vector<std::int32_t> KeyedPromptTokens(const VisionLlm& model, const ChatPrompt& rendered,
                                            std::span<const std::int32_t> tokens) {
  std::vector<std::int32_t> out(tokens.begin(), tokens.end());
  std::size_t image = 0;
  std::size_t clip = 0;
  // Nothing from the span at `image` on is compared (an unreachable media
  // item, once intake has planned and fitted it): no state past it is
  // reused. Never keyed by its placeholders, which two media would share.
  const auto stop = [&] {
    out.resize(image < rendered.media_first.size()
                   ? std::min<std::size_t>(rendered.media_first[image], out.size())
                   : out.size());
    return out;
  };
  const VisionContract* contract = model.image();
  for (const auto& item : rendered.validated_media) {
    if (item.kind == chat::MediaKind::kAudio) {
      // Each audio window's rows keyed by its span's digest (PlanAudio).
      const auto* plan =
          clip < rendered.audio_plans.size() ? rendered.audio_plans[clip++].get() : nullptr;
      if (plan == nullptr) return stop();
      for (const auto& span : plan->spans) {
        if (image >= rendered.media_first.size()) return out;
        const std::uint32_t first = rendered.media_first[image++];
        KeyRows(span.digest, span.rows, first, out);
      }
      continue;
    }
    if (item.kind != chat::MediaKind::kVideo && item.kind != chat::MediaKind::kImage) continue;
    if (contract == nullptr) return stop();
    if (item.kind == chat::MediaKind::kVideo) {
      // Each sampled span's rows by its frame(s)' digest (slice P5 / P5c).
      auto sampling = chat::SampleVideo(
          chat::VideoForDetail(contract->video, contract->input, item.detail), item.width,
          item.height, item.video_total_frames, item.video_fps, item.video_frames);
      if (!sampling) return stop();
      const auto content = chat::VisualDigest(item.bytes, item.detail, false);
      const std::size_t temporal = std::max<std::size_t>(1, sampling->temporal_patch);
      for (std::size_t s = 0; s < sampling->spans(); ++s) {
        if (image >= rendered.media_first.size()) return out;
        const auto digest = VideoSpanDigest(
            *contract, content, contract->spans != VisionSpans::kNone,
            std::span(sampling->indices).subspan(s * temporal, temporal), sampling->frame);
        const std::uint32_t first = rendered.media_first[image++];
        KeyRows(digest, sampling->rows, first, out);
      }
      continue;
    }
    if (image >= rendered.media_first.size()) break;
    const auto fitted = chat::FitSizeOf(
        item.width, item.height, ImageFit(*contract, item.width, item.height, item.fit_pixels));
    const auto digest = MediaDigest(*contract, item.bytes, contract->spans != VisionSpans::kNone,
                                    fitted.value_or(chat::FittedSize{}), item.detail);
    // Its rows: the fixed geometry's, or its fitted size's (a dynamic one).
    if (!contract->row_break.empty()) {
      auto grid = EncoderGridOf(*contract, item.width, item.height, item.fit_pixels);
      if (!grid || grid->width == 0 || grid->height == 0) return stop();
      for (std::uint32_t y = 0; y < grid->height; ++y) {
        if (image >= rendered.media_first.size()) return stop();
        const std::uint32_t first = rendered.media_first[image++];
        KeyRows(MediaRowDigest(digest, y, grid->height), grid->width, first, out);
      }
      continue;
    }
    const auto rows = model.RowsOf(item.width, item.height, item.fit_pixels);
    if (!rows) return stop();
    const std::uint32_t first = rendered.media_first[image++];
    KeyRows(digest, *rows, first, out);
  }
  return out;
}

std::optional<std::string> AssignEncodedMedia(std::span<const std::vector<float>> encoded,
                                              std::span<const VisionImage> images,
                                              std::span<std::vector<float>> media_rows) {
  if (encoded.size() != images.size()) return std::string("the encoder returned another batch");
  std::size_t row_at = 0;
  for (std::size_t i = 0; i < encoded.size(); ++i) {
    const auto& enc = encoded[i];
    if (row_at >= media_rows.size()) return std::string("the encoder returned another batch");
    if (media_rows[row_at].size() == enc.size()) {
      std::ranges::copy(enc, media_rows[row_at++].begin());
      continue;
    }
    const std::uint32_t gh = images[i].grid_h;
    if (gh == 0 || images[i].grid_w == 0 || row_at + gh > media_rows.size())
      return std::string("the encoder returned another batch");
    std::size_t offset = 0;
    for (std::uint32_t y = 0; y < gh; ++y) {
      auto& dst = media_rows[row_at++];
      if (offset + dst.size() > enc.size())
        return std::string("the encoder returned another batch");
      std::copy_n(enc.data() + offset, dst.size(), dst.begin());
      offset += dst.size();
    }
    if (offset != enc.size()) return std::string("the encoder returned another batch");
  }
  if (row_at != media_rows.size()) return std::string("the encoder returned another batch");
  return std::nullopt;
}

}  // namespace llmp::runtime::service_detail
