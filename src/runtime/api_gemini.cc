// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/api_gemini.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "chat/media_intake.h"

namespace llmp::runtime::api {
namespace {

namespace json = base::json;
using detail::Bad;
using detail::Ignored;
using detail::ParseMaxTokens;
using detail::ParseStop;
using detail::Quoted;

std::string_view GrpcStatus(int http_status) {
  switch (http_status) {
    case 400:
    case 415:
      return "INVALID_ARGUMENT";
    case 401:
      return "UNAUTHENTICATED";
    case 403:
      return "PERMISSION_DENIED";
    case 404:
      return "NOT_FOUND";
    case 405:
    case 501:
      return "UNIMPLEMENTED";
    case 409:
      return "ABORTED";
    case 413:
    case 429:
      return "RESOURCE_EXHAUSTED";
    case 503:
      return "UNAVAILABLE";
    case 504:
      return "DEADLINE_EXCEEDED";
    default:
      return http_status >= 500 ? "INTERNAL" : "INVALID_ARGUMENT";
  }
}

std::string_view GeminiFinishReason(Finish finish) {
  if (finish == Finish::kLength) return "MAX_TOKENS";
  return "STOP";
}

// Finds either camelCase or snake_case member on a JSON object.
std::optional<json::Value> FindEither(const json::Value& obj, std::string_view camel,
                                      std::string_view snake) {
  if (auto v = obj.find(camel)) return v;
  if (!snake.empty() && snake != camel) {
    if (auto v = obj.find(snake)) return v;
  }
  return std::nullopt;
}

std::expected<std::string, Error> ExtractSystemText(const json::Value& v, std::string_view param) {
  if (v.is_string()) {
    return std::string(v.string());
  }
  if (!v.is_object()) {
    return Bad(std::format("{} must be a Content object or string", param), std::string(param));
  }
  const auto parts = v.find("parts");
  if (!parts || !parts->is_array()) {
    return Bad(std::format("{}.parts must be an array", param), std::string(param));
  }
  std::string text;
  for (std::size_t i = 0; i < parts->size(); ++i) {
    const json::Value part = parts->at(i);
    if (!part.is_object()) {
      return Bad(std::format("{}.parts[{}] must be an object", param, i), std::string(param));
    }
    const auto t = part.find("text");
    if (!t || !t->is_string()) {
      return Bad(std::format("{}.parts[{}] must contain a text string", param, i),
                 std::string(param));
    }
    if (const auto thought = part.find("thought"); thought && !thought->is_null()) {
      if (!thought->is_bool()) {
        return Bad(std::format("{}.parts[{}].thought must be a boolean", param, i),
                   std::string(param));
      }
      if (thought->boolean()) {
        return Bad(std::format("{}.parts[{}].thought is only allowed on 'model' turns", param, i),
                   std::string(param));
      }
    }
    if (!text.empty()) text += '\n';
    text += t->string();
  }
  return text;
}

std::expected<void, Error> ParseGenerationConfig(const json::Value& cfg, ChatRequest& request,
                                                 Ignored& ignored, RequestMemory* memory,
                                                 MemoryCharge& charge) {
  if (!cfg.is_object()) {
    return Bad("generationConfig must be an object", "generationConfig");
  }
  for (std::size_t k = 0; k < cfg.size(); ++k) {
    const std::string_view key = cfg.key(k);
    const json::Value v = cfg.member(k);
    if (v.is_null()) continue;
    if (key == "temperature") {
      const auto t = v.is_number() ? v.float64() : std::nullopt;
      if (!t || !std::isfinite(*t) || *t < 0 || *t > kMaxTemperature) {
        return Bad(std::format("generationConfig.temperature must be in [0, {}]", kMaxTemperature),
                   "generationConfig.temperature");
      }
      request.temperature = *t;
      request.sent |= ChatRequest::kSentTemperature;
    } else if (key == "topP" || key == "top_p") {
      const auto p = v.is_number() ? v.float64() : std::nullopt;
      if (!p || !std::isfinite(*p) || *p <= 0 || *p > 1) {
        return Bad("generationConfig.topP must be in (0, 1]", "generationConfig.topP");
      }
      request.top_p = *p;
      request.sent |= ChatRequest::kSentTopP;
    } else if (key == "topK" || key == "top_k") {
      const auto tk = v.int64();
      if (!v.is_integer() || !tk || *tk < 0 || *tk > kMaxTopK) {
        return Bad("generationConfig.topK must be a nonnegative integer", "generationConfig.topK");
      }
      request.top_k = static_cast<std::uint32_t>(*tk);
      request.sent |= ChatRequest::kSentTopK;
    } else if (key == "maxOutputTokens" || key == "max_output_tokens") {
      auto n = ParseMaxTokens(v, "generationConfig.maxOutputTokens", 1);
      if (!n) return std::unexpected(n.error());
      request.max_tokens = *n;
    } else if (key == "stopSequences" || key == "stop_sequences") {
      auto stop = ParseStop(v, memory, charge);
      if (!stop) return std::unexpected(stop.error());
      request.stop = std::move(*stop);
    } else if (key == "candidateCount" || key == "candidate_count") {
      const auto c = v.int64();
      if (!v.is_integer() || !c || *c != 1) {
        return Bad("generationConfig.candidateCount must be 1", "generationConfig.candidateCount");
      }
    } else if (key == "seed") {
      const auto s = v.int64();
      if (!v.is_integer() || !s || *s < 0) {
        return Bad("generationConfig.seed must be a nonnegative integer", "generationConfig.seed");
      }
      request.seed = static_cast<std::uint64_t>(*s);
    } else if (key == "responseMimeType" || key == "response_mime_type") {
      if (!v.is_string()) {
        return Bad("generationConfig.responseMimeType must be a string",
                   "generationConfig.responseMimeType");
      }
      const std::string_view mime = v.string();
      if (mime != "text/plain" && mime != "image/png" && mime != "image/jpeg" &&
          mime != "image/webp") {
        return Bad(std::format("generationConfig.responseMimeType '{}' is not supported by this "
                               "route yet: structured output is not supported",
                               mime),
                   "generationConfig.responseMimeType", "unsupported_parameter");
      }
    } else if (key == "responseSchema" || key == "response_schema") {
      return Bad("generationConfig.responseSchema is not supported by this route yet",
                 "generationConfig.responseSchema", "unsupported_parameter");
    } else if (key == "responseModalities" || key == "response_modalities") {
      if (!v.is_array()) {
        return Bad("generationConfig.responseModalities must be an array",
                   "generationConfig.responseModalities");
      }
    } else {
      ignored.Add("generationConfig.", key);
    }
  }
  return {};
}

std::expected<std::shared_ptr<const ToolOptions>, Error> ParseGeminiTools(const json::Value& root,
                                                                          RequestMemory* memory,
                                                                          MemoryCharge& charge) {
  const auto tools_val = root.find("tools");
  const auto tool_cfg_val = FindEither(root, "toolConfig", "tool_config");
  if ((!tools_val || tools_val->is_null()) && (!tool_cfg_val || tool_cfg_val->is_null())) {
    return nullptr;
  }

  std::vector<chat::ToolDefinition> defs;
  if (tools_val && !tools_val->is_null()) {
    if (!tools_val->is_array()) {
      return Bad("tools must be an array", "tools");
    }
    for (std::size_t i = 0; i < tools_val->size(); ++i) {
      const json::Value entry = tools_val->at(i);
      if (!entry.is_object()) {
        return Bad(std::format("tools[{}] must be an object", i), "tools");
      }
      for (std::size_t k = 0; k < entry.size(); ++k) {
        const std::string_view key = entry.key(k);
        if (key != "functionDeclarations" && key != "function_declarations") {
          return Bad(std::format("tools[{}].{} is not supported: only functionDeclarations are "
                                 "supported",
                                 i, key),
                     "tools", "unsupported_tool_type");
        }
      }
      const auto decls = FindEither(entry, "functionDeclarations", "function_declarations");
      if (!decls || decls->is_null()) continue;
      if (!decls->is_array()) {
        return Bad(std::format("tools[{}].functionDeclarations must be an array", i), "tools");
      }
      for (std::size_t j = 0; j < decls->size(); ++j) {
        const json::Value fn = decls->at(j);
        if (!fn.is_object()) {
          return Bad(std::format("tools[{}].functionDeclarations[{}] must be an object", i, j),
                     "tools");
        }
        const auto name = fn.find("name");
        if (!name || !name->is_string() || name->string().empty()) {
          return Bad(std::format(
                         "tools[{}].functionDeclarations[{}].name must be a nonempty string", i, j),
                     "tools");
        }
        chat::ToolDefinition def;
        def.name = std::string(name->string());
        if (const auto desc = fn.find("description"); desc && !desc->is_null()) {
          if (!desc->is_string()) {
            return Bad(std::format(
                           "tools[{}].functionDeclarations[{}].description must be a string", i, j),
                       "tools");
          }
          def.description = std::string(desc->string());
        }
        if (const auto params = fn.find("parameters"); params && !params->is_null()) {
          if (!params->is_object()) {
            return Bad(std::format(
                           "tools[{}].functionDeclarations[{}].parameters must be an object", i, j),
                       "tools");
          }
          def.parameters_json.clear();
          json::AppendValue(*params, def.parameters_json);
        }
        defs.push_back(std::move(def));
      }
    }
  }

  chat::ToolChoice choice{.kind = chat::ToolChoiceKind::kAuto, .name = {}};
  if (tool_cfg_val && !tool_cfg_val->is_null()) {
    if (!tool_cfg_val->is_object()) {
      return Bad("toolConfig must be an object", "toolConfig");
    }
    if (const auto fcc =
            FindEither(*tool_cfg_val, "functionCallingConfig", "function_calling_config");
        fcc && !fcc->is_null()) {
      if (!fcc->is_object()) {
        return Bad("toolConfig.functionCallingConfig must be an object", "toolConfig");
      }
      if (const auto mode = fcc->find("mode"); mode && !mode->is_null()) {
        if (!mode->is_string()) {
          return Bad("toolConfig.functionCallingConfig.mode must be a string", "toolConfig");
        }
        const std::string_view m = mode->string();
        if (m == "AUTO" || m == "MODE_UNSPECIFIED") {
          choice.kind = chat::ToolChoiceKind::kAuto;
        } else if (m == "NONE") {
          choice.kind = chat::ToolChoiceKind::kNone;
        } else if (m == "ANY") {
          choice.kind = chat::ToolChoiceKind::kRequired;
        } else {
          return Bad(std::format("unsupported toolConfig.functionCallingConfig.mode '{}'", m),
                     "toolConfig");
        }
      }
      if (const auto allowed = FindEither(*fcc, "allowedFunctionNames", "allowed_function_names");
          allowed && !allowed->is_null()) {
        if (!allowed->is_array()) {
          return Bad("toolConfig.functionCallingConfig.allowedFunctionNames must be an array",
                     "toolConfig");
        }
        std::vector<std::string> names;
        names.reserve(allowed->size());
        for (std::size_t i = 0; i < allowed->size(); ++i) {
          if (!allowed->at(i).is_string() || allowed->at(i).string().empty()) {
            return Bad("allowedFunctionNames entries must be nonempty strings", "toolConfig");
          }
          names.emplace_back(allowed->at(i).string());
        }
        if (names.empty() && choice.kind == chat::ToolChoiceKind::kRequired) {
          return Bad("allowedFunctionNames must not be empty when mode is ANY", "toolConfig");
        }
        if (names.size() == 1 && choice.kind == chat::ToolChoiceKind::kRequired) {
          choice.kind = chat::ToolChoiceKind::kNamed;
          choice.name = names[0];
        } else if (!names.empty()) {
          std::erase_if(defs, [&](const chat::ToolDefinition& d) {
            return std::ranges::find(names, d.name) == names.end();
          });
          if (defs.empty()) {
            return Bad("allowedFunctionNames matched no declared function", "toolConfig");
          }
        }
      }
    }
  }

  if (defs.empty()) {
    return nullptr;
  }

  const auto tool_bytes = chat::ToolRequestBytes(defs);
  if (!tool_bytes) {
    return Bad("tool definitions exceed addressable memory", "tools");
  }
  MemoryCharge tool_charge;
  if (memory != nullptr && !tool_charge.Add(*memory, *tool_bytes)) {
    return std::unexpected(MemoryRefusal(*memory, *tool_bytes, "the tool definitions"));
  }
  const std::size_t max_bytes =
      memory != nullptr ? static_cast<std::size_t>(memory->capacity()) : (*tool_bytes + 4096);
  auto created = chat::ToolRequest::Create(defs, std::move(choice), /*parallel=*/true,
                                           {.max_bytes = max_bytes, .max_depth = kMaxJsonDepth});
  if (!created) {
    return Bad(created.error(), "tools");
  }
  auto opts = std::make_shared<ToolOptions>(
      ToolOptions{.request = std::move(*created), .charge = std::move(tool_charge)});
  (void)charge;
  return opts;
}

void AppendUsageMetadata(const Usage& usage, std::string& out) {
  out += std::format(R"("usageMetadata":{{"promptTokenCount":{},"candidatesTokenCount":{},)"
                     R"("totalTokenCount":{})",
                     usage.prompt_tokens, usage.completion_tokens,
                     std::uint64_t{usage.prompt_tokens} + std::uint64_t{usage.completion_tokens});
  if (usage.cached_tokens > 0) {
    out += std::format(R"(,"cachedContentTokenCount":{})", usage.cached_tokens);
  }
  out += '}';
}

void AppendFunctionCallPart(std::string_view name, std::string_view args_json, std::string& out) {
  out += R"({"functionCall":{"name":)";
  json::AppendQuoted(name, out);
  out += R"(,"args":)";
  if (args_json.empty()) {
    out += "{}";
  } else {
    const json::Limits limits{.max_bytes = args_json.size(), .max_depth = kMaxJsonDepth};
    if (auto doc = json::Parse(args_json, limits); doc && doc->root().is_object()) {
      json::AppendValue(doc->root(), out);
    } else {
      out += "{}";
    }
  }
  out += "}}";
}

int HexDigit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

std::optional<std::string> DecodeGeminiModelSegment(std::string_view raw) {
  if (raw.empty()) return std::nullopt;
  std::string out;
  out.reserve(raw.size());
  for (std::size_t i = 0; i < raw.size(); ++i) {
    unsigned char ch = static_cast<unsigned char>(raw[i]);
    if (ch == '%') {
      if (i + 2 >= raw.size()) return std::nullopt;
      const int hi = HexDigit(raw[i + 1]);
      const int lo = HexDigit(raw[i + 2]);
      if (hi < 0 || lo < 0) return std::nullopt;
      ch = static_cast<unsigned char>((hi << 4) | lo);
      i += 2;
    }
    if (ch < 0x20 || ch == 0x7f) return std::nullopt;
    out.push_back(static_cast<char>(ch));
  }
  if (out.empty() || out.size() > kMaxModelBytes) return std::nullopt;
  return out;
}

std::string NormalizeMimeType(std::string_view raw) {
  std::string_view base = raw.substr(0, raw.find(';'));
  while (!base.empty() && (base.front() == ' ' || base.front() == '\t')) base.remove_prefix(1);
  while (!base.empty() && (base.back() == ' ' || base.back() == '\t')) base.remove_suffix(1);
  std::string out;
  out.reserve(base.size());
  for (const char c : base) {
    out.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
  }
  return out;
}

bool StartsWithAsciiCaseInsensitive(std::string_view s, std::string_view prefix) {
  if (s.size() < prefix.size()) return false;
  for (std::size_t i = 0; i < prefix.size(); ++i) {
    const char a = (s[i] >= 'A' && s[i] <= 'Z') ? static_cast<char>(s[i] - 'A' + 'a') : s[i];
    const char b = (prefix[i] >= 'A' && prefix[i] <= 'Z') ? static_cast<char>(prefix[i] - 'A' + 'a')
                                                          : prefix[i];
    if (a != b) return false;
  }
  return true;
}

}  // namespace

std::optional<GeminiPathMatch> MatchGeminiPath(std::string_view path) {
  constexpr std::string_view kModels = "/v1beta/models";
  if (path == kModels) {
    return GeminiPathMatch{.endpoint = GeminiEndpoint::kListModels, .model = {}};
  }
  constexpr std::string_view kPrefix = "/v1beta/models/";
  if (!path.starts_with(kPrefix)) {
    return std::nullopt;
  }
  const std::string_view rest = path.substr(kPrefix.size());
  if (rest.empty() || rest.contains('/')) {
    return std::nullopt;
  }
  const std::size_t colon = rest.rfind(':');
  if (colon == std::string_view::npos) {
    auto decoded = DecodeGeminiModelSegment(rest);
    if (!decoded) return std::nullopt;
    return GeminiPathMatch{.endpoint = GeminiEndpoint::kGetModel, .model = std::move(*decoded)};
  }
  const std::string_view raw_model = rest.substr(0, colon);
  const std::string_view action = rest.substr(colon + 1);
  auto decoded = DecodeGeminiModelSegment(raw_model);
  if (!decoded) {
    return std::nullopt;
  }
  if (action == "generateContent") {
    return GeminiPathMatch{.endpoint = GeminiEndpoint::kGenerateContent,
                           .model = std::move(*decoded)};
  }
  if (action == "streamGenerateContent") {
    return GeminiPathMatch{.endpoint = GeminiEndpoint::kStreamGenerateContent,
                           .model = std::move(*decoded)};
  }
  if (action == "countTokens") {
    return GeminiPathMatch{.endpoint = GeminiEndpoint::kCountTokens, .model = std::move(*decoded)};
  }
  return std::nullopt;
}

std::optional<Error> ValidateGeminiStreamQuery(std::string_view target) {
  const std::size_t q = target.find('?');
  if (q == std::string_view::npos) {
    return std::nullopt;
  }
  std::string_view query = target.substr(q + 1);
  while (!query.empty()) {
    const std::size_t amp = query.find('&');
    const std::string_view pair = amp == std::string_view::npos ? query : query.substr(0, amp);
    const std::size_t eq = pair.find('=');
    const std::string_view key = eq == std::string_view::npos ? pair : pair.substr(0, eq);
    const std::string_view val =
        eq == std::string_view::npos ? std::string_view{} : pair.substr(eq + 1);
    if (key == "alt" && val != "sse") {
      return Error{.status = 400,
                   .type = "invalid_request_error",
                   .message = std::format("unsupported alt='{}' on streamGenerateContent; use "
                                          "alt=sse",
                                          val),
                   .param = "alt",
                   .code = "unsupported_parameter"};
    }
    if (amp == std::string_view::npos) break;
    query.remove_prefix(amp + 1);
  }
  return std::nullopt;
}

std::string GeminiErrorJson(const Error& error) {
  return std::format(R"({{"error":{{"code":{},"message":{},"status":{}}}}})", error.status,
                     Quoted(error.message), Quoted(GrpcStatus(error.status)));
}

std::string GeminiModelJson(const ModelInfo& model) {
  const std::string full_name = std::format("models/{}", model.name);
  const std::string_view display = model.display_name.empty()
                                       ? std::string_view(model.name)
                                       : std::string_view(model.display_name);
  const std::uint32_t input_limit = model.context;
  const std::uint32_t output_limit = model.context;
  std::string methods = "[";
  if (model.chat) {
    methods += R"("generateContent","streamGenerateContent","countTokens")";
  } else if (model.image) {
    methods += R"("generateContent","streamGenerateContent")";
  }
  methods += ']';
  return std::format(
      R"({{"name":{},"version":"1","displayName":{},"description":{},)"
      R"("inputTokenLimit":{},"outputTokenLimit":{},"supportedGenerationMethods":{}}})",
      Quoted(full_name), Quoted(display), Quoted(model.description), input_limit, output_limit,
      methods);
}

std::string GeminiModelsJson(std::span<const ModelInfo> models) {
  std::string out = R"({"models":[)";
  for (std::size_t i = 0; i < models.size(); ++i) {
    if (i != 0) out += ',';
    out += GeminiModelJson(models[i]);
  }
  out += "]}";
  return out;
}

std::expected<ChatRequest, Error> ParseGeminiRequest(std::string_view model, std::string_view body,
                                                     RequestMemory* memory, bool stream,
                                                     bool count_tokens) {
  if (model.empty() || model.size() > kMaxModelBytes) {
    return Bad(std::format("model must be a string of 1 to {} bytes", kMaxModelBytes), "model");
  }
  MemoryCharge charge;
  if (auto refused = detail::ChargeParser(memory, charge, json::ParseWorkingBytes(body),
                                          "parsing the Gemini request")) {
    return std::unexpected(std::move(*refused));
  }
  const json::Limits limits{.max_bytes = body.size(), .max_depth = kMaxJsonDepth};
  auto doc = json::Parse(body, limits);
  if (!doc) {
    return Bad(std::format("invalid JSON body: {}", doc.error().reason));
  }
  json::Value root = doc->root();
  if (!root.is_object()) {
    return Bad("request body must be a JSON object");
  }
  // `:countTokens` also accepts a nested `generateContentRequest` wrapper.
  if (count_tokens) {
    if (const auto wrapped = FindEither(root, "generateContentRequest", "generate_content_request");
        wrapped && wrapped->is_object()) {
      root = *wrapped;
    }
  }

  ChatRequest request;
  request.model = std::string(model);
  request.stream = stream && !count_tokens;
  Ignored ignored(request.ignored);

  // 1. systemInstruction
  if (const auto sys = FindEither(root, "systemInstruction", "system_instruction");
      sys && !sys->is_null()) {
    auto sys_text = ExtractSystemText(*sys, "systemInstruction");
    if (!sys_text) return std::unexpected(sys_text.error());
    if (!sys_text->empty()) {
      request.messages.push_back(Message{.role = Role::kSystem,
                                         .content = chat::Content(std::move(*sys_text)),
                                         .reasoning = std::nullopt});
    }
  }

  // 2. contents
  const auto contents = root.find("contents");
  if (!contents || !contents->is_array() || contents->size() == 0) {
    return Bad("contents must be a non-empty array", "contents");
  }
  // Track synthetic/explicit tool call IDs so `functionResponse` links to its `functionCall`.
  std::vector<std::pair<std::string, std::string>> pending_calls;  // (name, id)
  std::uint64_t call_seq = 0;

  for (std::size_t i = 0; i < contents->size(); ++i) {
    const json::Value item = contents->at(i);
    if (!item.is_object()) {
      return Bad(std::format("contents[{}] must be an object", i), "contents");
    }
    Role role = Role::kUser;
    if (const auto r = item.find("role"); r && !r->is_null()) {
      if (!r->is_string()) {
        return Bad(std::format("contents[{}].role must be a string", i), "contents");
      }
      const std::string_view rv = r->string();
      if (rv == "user") {
        role = Role::kUser;
      } else if (rv == "model") {
        role = Role::kAssistant;
      } else if (rv == "function" || rv == "tool") {
        role = Role::kTool;
      } else {
        return Bad(
            std::format("contents[{}].role '{}' is invalid; expected 'user' or 'model'", i, rv),
            "contents");
      }
    }
    const auto parts = item.find("parts");
    if (!parts || !parts->is_array() || parts->size() == 0) {
      return Bad(std::format("contents[{}].parts must be a non-empty array", i), "contents");
    }

    std::vector<chat::MessagePart> msg_parts;
    std::vector<Message> tool_result_msgs;
    std::optional<std::string> msg_reasoning;
    for (std::size_t j = 0; j < parts->size(); ++j) {
      const json::Value part = parts->at(j);
      if (!part.is_object()) {
        return Bad(std::format("contents[{}].parts[{}] must be an object", i, j), "contents");
      }
      const std::string at = std::format("contents[{}].parts[{}]", i, j);
      if (const auto text = part.find("text"); text && !text->is_null()) {
        if (!text->is_string()) {
          return Bad(at + ".text must be a string", "contents");
        }
        bool is_thought = false;
        if (const auto thought = part.find("thought"); thought && !thought->is_null()) {
          if (!thought->is_bool()) {
            return Bad(at + ".thought must be a boolean", "contents");
          }
          is_thought = thought->boolean();
        }
        if (is_thought) {
          if (role != Role::kAssistant) {
            return Bad(at + ".thought is only allowed on 'model' turns", "contents");
          }
          if (!msg_reasoning) {
            msg_reasoning = std::string(text->string());
          } else {
            *msg_reasoning += text->string();
          }
        } else {
          msg_parts.emplace_back(chat::TextPart{.text = std::string(text->string())});
        }
      } else if (const auto inline_data = FindEither(part, "inlineData", "inline_data");
                 inline_data && !inline_data->is_null()) {
        if (!inline_data->is_object()) {
          return Bad(at + ".inlineData must be an object", "contents");
        }
        const auto mime_v = FindEither(*inline_data, "mimeType", "mime_type");
        const auto data_v = inline_data->find("data");
        if (!mime_v || !mime_v->is_string() || mime_v->string().empty() || !data_v ||
            !data_v->is_string() || data_v->string().empty()) {
          return Bad(at + ".inlineData requires nonempty mimeType and data", "contents");
        }
        const std::string mime = NormalizeMimeType(mime_v->string());
        if (!mime.starts_with("image/") && !mime.starts_with("audio/")) {
          return Bad(
              std::format("{}.inlineData.mimeType '{}' is not supported", at, mime_v->string()),
              "contents", "unsupported_content_type");
        }
        std::string_view data = data_v->string();
        while (!data.empty() && (data.front() == ' ' || data.front() == '\t' ||
                                 data.front() == '\r' || data.front() == '\n')) {
          data.remove_prefix(1);
        }
        if (StartsWithAsciiCaseInsensitive(data, "data:")) {
          return Bad(at + ".inlineData.data must be raw base64, not a data URI", "contents");
        }
        const std::uint64_t b64_bound = ((data.size() * 3) / 4) + 64;
        if (memory != nullptr && !charge.Add(*memory, b64_bound)) {
          return std::unexpected(MemoryRefusal(*memory, b64_bound, "Gemini inlineData"));
        }
        auto parsed = chat::ParseMediaSource(data, mime, 64ULL * 1024 * 1024, false);
        if (!parsed) {
          return Bad(std::format("{}.inlineData: {}", at, parsed.error()), "contents");
        }
        std::string media_type = std::move(parsed->media_type);
        if (media_type.starts_with("image/")) {
          parsed = std::expected<chat::ParsedMediaSource, std::string>();
          msg_parts.emplace_back(
              chat::ImagePart{.media_type = std::move(media_type), .source = std::string(data)});
        } else if (media_type.starts_with("audio/")) {
          msg_parts.emplace_back(chat::AudioPart{
              .media_type = std::move(media_type),
              .source = {},
              .bytes =
                  std::make_shared<const std::vector<std::uint8_t>>(std::move(parsed->bytes))});
        } else {
          return Bad(std::format("{}.inlineData.mimeType '{}' is not supported", at, media_type),
                     "contents", "unsupported_content_type");
        }
      } else if (const auto fc = FindEither(part, "functionCall", "function_call");
                 fc && !fc->is_null()) {
        if (role != Role::kAssistant) {
          return Bad(at + ".functionCall is only allowed on 'model' turns", "contents");
        }
        if (!fc->is_object()) {
          return Bad(at + ".functionCall must be an object", "contents");
        }
        const auto name = fc->find("name");
        if (!name || !name->is_string() || name->string().empty()) {
          return Bad(at + ".functionCall.name must be a nonempty string", "contents");
        }
        std::string call_id;
        if (const auto id = fc->find("id"); id && id->is_string() && !id->string().empty()) {
          call_id = std::string(id->string());
        } else {
          call_id = std::format("call_gemini_{}", ++call_seq);
        }
        std::string args_json = "{}";
        if (const auto args = fc->find("args"); args && !args->is_null()) {
          if (!args->is_object()) {
            return Bad(at + ".functionCall.args must be an object", "contents");
          }
          args_json.clear();
          json::AppendValue(*args, args_json);
        }
        pending_calls.emplace_back(std::string(name->string()), call_id);
        msg_parts.emplace_back(chat::ToolUsePart{.id = std::move(call_id),
                                                 .name = std::string(name->string()),
                                                 .input_json = std::move(args_json)});
      } else if (const auto fr = FindEither(part, "functionResponse", "function_response");
                 fr && !fr->is_null()) {
        if (role == Role::kAssistant) {
          return Bad(at + ".functionResponse is not allowed on 'model' turns", "contents");
        }
        if (!fr->is_object()) {
          return Bad(at + ".functionResponse must be an object", "contents");
        }
        const auto name = fr->find("name");
        const auto resp = fr->find("response");
        if (!name || !name->is_string() || name->string().empty()) {
          return Bad(at + ".functionResponse.name must be a nonempty string", "contents");
        }
        if (!resp || resp->is_null()) {
          return Bad(at + ".functionResponse.response is required", "contents");
        }
        std::string call_id;
        if (const auto id = fr->find("id"); id && id->is_string() && !id->string().empty()) {
          call_id = std::string(id->string());
        } else {
          for (auto it = pending_calls.begin(); it != pending_calls.end(); ++it) {
            if (it->first == name->string()) {
              call_id = it->second;
              pending_calls.erase(it);
              break;
            }
          }
          if (call_id.empty()) {
            call_id = std::format("call_gemini_{}", ++call_seq);
          }
        }
        std::string resp_json;
        if (resp->is_string()) {
          resp_json = std::string(resp->string());
        } else {
          json::AppendValue(*resp, resp_json);
        }
        std::vector<chat::MessagePart> tr_parts;
        tr_parts.emplace_back(chat::ToolResultPart{
            .tool_use_id = std::move(call_id), .text = std::move(resp_json), .is_error = false});
        tool_result_msgs.push_back(Message{.role = Role::kTool,
                                           .content = chat::Content(std::move(tr_parts)),
                                           .reasoning = std::nullopt});
      } else if (FindEither(part, "fileData", "file_data") ||
                 FindEither(part, "executableCode", "executable_code") ||
                 FindEither(part, "codeExecutionResult", "code_execution_result")) {
        return Bad(at + " uses an unsupported Gemini part type", "contents",
                   "unsupported_content_type");
      } else {
        return Bad(at + " must contain text, inlineData, functionCall, or functionResponse",
                   "contents");
      }
    }

    for (auto& tm : tool_result_msgs) {
      request.messages.push_back(std::move(tm));
    }
    if (!msg_parts.empty() || msg_reasoning.has_value()) {
      if (msg_parts.empty()) {
        request.messages.push_back(Message{.role = role,
                                           .content = chat::Content(std::string{}),
                                           .reasoning = std::move(msg_reasoning)});
      } else if (msg_parts.size() == 1 && std::holds_alternative<chat::TextPart>(msg_parts[0])) {
        request.messages.push_back(Message{
            .role = role,
            .content = chat::Content(std::move(std::get<chat::TextPart>(msg_parts[0]).text)),
            .reasoning = std::move(msg_reasoning)});
      } else {
        request.messages.push_back(Message{.role = role,
                                           .content = chat::Content(std::move(msg_parts)),
                                           .reasoning = std::move(msg_reasoning)});
      }
    }
  }

  // 3. generationConfig
  if (const auto cfg = FindEither(root, "generationConfig", "generation_config");
      cfg && !cfg->is_null()) {
    if (auto ok = ParseGenerationConfig(*cfg, request, ignored, memory, charge); !ok) {
      return std::unexpected(ok.error());
    }
  }

  // 4. tools and toolConfig
  auto tools = ParseGeminiTools(root, memory, charge);
  if (!tools) return std::unexpected(tools.error());
  request.tools = std::move(*tools);

  // 5. Reject unsupported hosted-cache / unknown top-level fields.
  for (std::size_t k = 0; k < root.size(); ++k) {
    const std::string_view key = root.key(k);
    const json::Value v = root.member(k);
    if (key == "cachedContent" || key == "cached_content") {
      if (!v.is_null()) {
        return Bad("cachedContent is not supported: no hosted cache", "cachedContent",
                   "unsupported_parameter");
      }
    } else if (key != "contents" && key != "systemInstruction" && key != "system_instruction" &&
               key != "generationConfig" && key != "generation_config" && key != "tools" &&
               key != "toolConfig" && key != "tool_config" && key != "safetySettings" &&
               key != "safety_settings" && key != "model") {
      ignored.Add({}, key);
    }
  }

  return request;
}

std::optional<std::size_t> GeminiGenerateJsonBytes(std::string_view model, std::string_view content,
                                                   std::optional<std::string_view> reasoning,
                                                   std::span<const chat::ToolUsePart> calls) {
  std::size_t bytes = 512;
  const auto add_quoted = [&](std::string_view s) {
    std::size_t q = 0;
    if (__builtin_mul_overflow(s.size(), std::size_t{6}, &q)) return false;
    return !__builtin_add_overflow(bytes, q + 32, &bytes);
  };
  if (!add_quoted(model) || !add_quoted(content)) return std::nullopt;
  if (reasoning && !add_quoted(*reasoning)) return std::nullopt;
  for (const auto& call : calls) {
    if (!add_quoted(call.name)) return std::nullopt;
    if (__builtin_add_overflow(bytes, call.input_json.size() + 64, &bytes)) return std::nullopt;
  }
  return bytes;
}

std::string GeminiGenerateJson(std::string_view model, std::string_view content, Finish finish,
                               const Usage& usage, std::span<const chat::ToolUsePart> calls,
                               std::optional<std::string_view> reasoning) {
  std::string out;
  out.reserve(content.size() + model.size() + 256);
  out += R"({"candidates":[{"content":{"role":"model","parts":[)";
  bool first = true;
  if (reasoning && !reasoning->empty()) {
    out += R"({"thought":true,"text":)";
    json::AppendQuoted(*reasoning, out);
    out += '}';
    first = false;
  }
  if (!content.empty() || (calls.empty() && first)) {
    if (!first) out += ',';
    out += R"({"text":)";
    json::AppendQuoted(content, out);
    out += '}';
    first = false;
  }
  for (const auto& call : calls) {
    if (!first) out += ',';
    AppendFunctionCallPart(call.name, call.input_json, out);
    first = false;
  }
  out += std::format(R"(]}},"finishReason":{},"index":0}}],)", Quoted(GeminiFinishReason(finish)));
  AppendUsageMetadata(usage, out);
  out += R"(,"modelVersion":)";
  json::AppendQuoted(model, out);
  out += '}';
  return out;
}

std::string GeminiGenerateImageJson(std::string_view model,
                                    std::span<const std::string> b64_png_images) {
  std::size_t reserve = model.size() + 256;
  for (const auto& img : b64_png_images) reserve += img.size() + 64;
  std::string out;
  out.reserve(reserve);
  out += R"({"candidates":[{"content":{"role":"model","parts":[)";
  for (std::size_t i = 0; i < b64_png_images.size(); ++i) {
    if (i != 0) out += ',';
    out += R"({"inlineData":{"mimeType":"image/png","data":)";
    json::AppendQuoted(b64_png_images[i], out);
    out += "}}";
  }
  out += R"(]},"finishReason":"STOP","index":0}],"modelVersion":)";
  json::AppendQuoted(model, out);
  out += '}';
  return out;
}

std::string GeminiCountTokensJson(std::uint32_t total_tokens) {
  return std::format(R"({{"totalTokens":{}}})", total_tokens);
}

std::string GeminiStreamTextChunkJson(std::string_view text, bool is_thought) {
  std::string out;
  out.reserve(text.size() + 128);
  out += R"({"candidates":[{"content":{"role":"model","parts":[{)";
  if (is_thought) {
    out += R"("thought":true,)";
  }
  out += R"("text":)";
  json::AppendQuoted(text, out);
  out += R"(}]},"index":0}]})";
  return out;
}

std::string GeminiStreamFunctionCallChunkJson(std::string_view name, std::string_view args_json) {
  std::string out;
  out.reserve(name.size() + args_json.size() + 128);
  out += R"({"candidates":[{"content":{"role":"model","parts":[)";
  AppendFunctionCallPart(name, args_json, out);
  out += R"(]},"index":0}]})";
  return out;
}

std::string GeminiStreamFinishChunkJson(std::string_view model, Finish finish, const Usage& usage) {
  std::string out;
  out.reserve(model.size() + 256);
  out += std::format(
      R"({{"candidates":[{{"content":{{"role":"model","parts":[]}},"finishReason":{},"index":0}}],)",
      Quoted(GeminiFinishReason(finish)));
  AppendUsageMetadata(usage, out);
  out += R"(,"modelVersion":)";
  json::AppendQuoted(model, out);
  out += '}';
  return out;
}

}  // namespace llmp::runtime::api
