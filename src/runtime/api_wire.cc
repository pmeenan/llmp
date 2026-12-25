// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime/api_wire.h"

#include <openssl/evp.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>

#include "base/json.h"

namespace llmp::runtime::api {
namespace {
namespace json = base::json;
using detail::Bad;
using detail::Quoted;
std::optional<std::int64_t> Duration(json::Value v) {
  auto s = v.is_string() ? v.string() : v.number();
  if (s.empty()) return {};
  double total = 0;
  const bool negative = s.front() == '-';
  if (negative) s.remove_prefix(1);
  if (s.empty()) return {};
  while (!s.empty()) {
    double n = 0;
    auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (ec != std::errc{} || !std::isfinite(n) || n < 0) return {};
    s.remove_prefix(static_cast<std::size_t>(end - s.data()));
    double scale = 1;
    if (!s.empty()) {
      if (s.starts_with("ms")) {
        scale = 0.001;
        s.remove_prefix(2);
      } else {
        if (s.front() == 'm')
          scale = 60;
        else if (s.front() == 'h')
          scale = 3600;
        else if (s.front() != 's')
          return {};
        s.remove_prefix(1);
      }
    }
    total += scale * n;
    if (total > 253402300799.0) return {};
  }
  return negative && total > 0 ? -1 : static_cast<std::int64_t>(std::ceil(total));
}
bool AppendOllamaMessage(std::string& out, json::Value m, bool generate) {
  if (!m.is_object()) return false;
  if (!generate) {
    for (std::size_t i = 0; i < m.size(); ++i) {
      auto key = m.key(i);
      if (key != "role" && key != "content" && key != "images" && key != "tool_calls" &&
          key != "tool_call_id" && key != "name" && key != "tool_name" && key != "thinking" &&
          !m.member(i).is_null())
        return false;
    }
  }
  auto content = m.find(generate ? "prompt" : "content");
  auto role = m.find("role");
  const auto calls = m.find("tool_calls");
  if (content && content->is_null()) content.reset();
  if ((!content && (generate || !calls || !calls->is_array() || !calls->size())) ||
      (content && !content->is_string()) || (!generate && (!role || !role->is_string())))
    return false;
  out += R"({"role":)";
  out += generate ? "\"user\"" : Quoted(role->string());
  out += R"(,"content":)";
  if (auto images = m.find("images");
      images && !images->is_null() && (!images->is_array() || images->size())) {
    if (!images->is_array() || !content) return false;
    out += R"([{"type":"text","text":)" + Quoted(content->string()) + "}";
    for (std::size_t i = 0; i < images->size(); ++i) {
      auto b = images->at(i).string();
      if (b.empty()) return false;
      std::string_view mime = b.starts_with("iVBOR")   ? "png"
                              : b.starts_with("UklGR") ? "webp"
                              : b.starts_with("R0lG")  ? "gif"
                                                       : "jpeg";
      out += R"(,{"type":"image_url","image_url":{"url":"data:image/)";
      out += mime;
      out += ";base64,";
      if (b.find_first_not_of(
              "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=") !=
          std::string_view::npos)
        return false;
      out += b;
      out += "\"}}";
    }
    out += "]";
  } else if (content)
    json::AppendValue(*content, out);
  else
    out += "null";
  if (!generate) {
    if (calls && !calls->is_null()) {
      if (!calls->is_array()) return false;
      out += R"(,"tool_calls":[)";
      for (std::size_t i = 0; i < calls->size(); ++i) {
        auto call = calls->at(i);
        if (!call.is_object()) return false;
        auto fn = call.find("function");
        if (!fn || !fn->is_object()) return false;
        auto name = fn->find("name"), args = fn->find("arguments");
        if (!name || !name->is_string() || !args || !args->is_object()) return false;
        if (i) out += ",";
        out += R"({"type":"function")";
        if (auto id = call.find("id")) {
          out += R"(,"id":)";
          json::AppendValue(*id, out);
        }
        std::string arguments;
        json::AppendValue(*args, arguments);
        out += R"(,"function":{"name":)" + Quoted(name->string()) + R"(,"arguments":)" +
               Quoted(arguments) + "}}";
      }
      out += "]";
    }
    for (std::string_view key : {"tool_call_id", "name", "tool_name", "thinking"}) {
      if (key == "tool_name" && m.find("name") && !m.find("name")->is_null()) continue;
      if (auto item = m.find(key); item && !item->is_null()) {
        out += "," +
               Quoted(key == "tool_name"  ? "name"
                      : key == "thinking" ? "reasoning_content"
                                          : key) +
               ":";
        json::AppendValue(*item, out);
      }
    }
  }
  out += "}";
  return true;
}
}  // namespace

std::expected<WireRequest, Error> NormalizeInterrogate(std::string_view body,
                                                       std::string_view model,
                                                       RequestMemory& memory,
                                                       MemoryCharge& charge) {
  auto bytes = json::ParseWorkingBytes(body) + body.size() * 3 + 1024;
  if (!charge.Add(memory, bytes))
    return std::unexpected(MemoryRefusal(memory, bytes, "interrogate"));
  auto doc = json::Parse(body);
  auto img = doc ? doc->root().find("image") : std::nullopt;
  if (!img || img->string().empty()) return Bad("missing image");
  std::string url(img->string());
  if (!url.starts_with("data:")) url = "data:image/png;base64," + url;
  WireRequest result;
  result.json = std::format(
      R"({{"model":{},"messages":[{{"role":"user","content":[{{"type":"text","text":"Describe this image."}},{{"type":"image_url","image_url":{{"url":{}}}}}]}}]}})",
      detail::Quoted(model), detail::Quoted(url));
  return result;
}
std::expected<WireRequest, Error> NormalizeWire(std::string_view body, Ollama mode,
                                                RequestMemory& memory, MemoryCharge& charge) {
  // Reserve the first parse, quoted strings (including escaped function
  // arguments), and the per-value wrappers for image and tool arrays. The
  // downstream parser charges its own working set independently.
  const auto cost = json::ParseWorkingBytes(body);
  MemoryCharge parse_charge;
  if (!parse_charge.Add(memory, cost))
    return std::unexpected(MemoryRefusal(memory, cost, "normalizing the request"));
  auto doc = json::Parse(body, {.max_bytes = body.size(),
                                .max_depth = kMaxJsonDepth,
                                .max_values = body.size() + 1,
                                .max_string_bytes = body.size() + 1});
  if (!doc || !doc->root().is_object()) return Bad("expected a JSON object");
  auto root = doc->root();
  // Image bytes are copied once into a preallocated output string.
  std::size_t images_bytes = 0;
  auto count_images = [&](json::Value message) {
    if (!message.is_object()) return;
    if (auto images = message.find("images"); images && images->is_array())
      for (std::size_t i = 0; i < images->size(); ++i)
        images_bytes += images->at(i).string().size();
  };
  if (mode == Ollama::kGenerate) count_images(root);
  if (mode == Ollama::kChat) {
    if (auto msgs = root.find("messages"); msgs && msgs->is_array())
      for (std::size_t i = 0; i < msgs->size(); ++i) count_images(msgs->at(i));
  }
  const auto wrappers = json::MaxValues(body) * 96 + 1024;
  const auto output_cost = images_bytes + (body.size() - images_bytes) * 8 + wrappers;
  if (!charge.Add(memory, output_cost))
    return std::unexpected(MemoryRefusal(memory, cost + output_cost, "normalizing the request"));
  WireRequest result;
  if (images_bytes) result.json.reserve(output_cost);
  auto& out = result.json;
  out = "{";
  auto field = [&](std::string_view key, json::Value v) {
    if (out.size() > 1) out += ",";
    out += Quoted(key) + ":";
    json::AppendValue(v, out);
  };
  if (mode == Ollama::kNone) {
    auto type = root.find("type");
    if (!type || type->string() != "response.create") return Bad("expected response.create");
    out += "\"stream\":true";
    for (std::size_t i = 0; i < root.size(); ++i) {
      auto key = root.key(i);
      if (key != "type" && key != "stream") field(key, root.member(i));
    }
    out += "}";
    return result;
  }
  auto allowed = [](std::string_view key, std::initializer_list<std::string_view> keys) {
    return std::ranges::find(keys, key) != keys.end();
  };
  for (std::size_t i = 0; i < root.size(); ++i) {
    auto key = root.key(i);
    if (root.member(i).is_null() || allowed(key, {"model", "keep_alive", "options"})) continue;
    if (mode == Ollama::kEmbed && allowed(key, {"input", "dimensions", "truncate"})) continue;
    if (mode != Ollama::kEmbed && allowed(key, {"stream", "format", "think"})) continue;
    if (mode == Ollama::kChat && allowed(key, {"messages", "tools"})) continue;
    if (mode == Ollama::kGenerate && allowed(key, {"prompt", "raw", "system", "images"})) continue;
    return Bad("unsupported Ollama field", std::string(key));
  }
  auto model = root.find("model");
  if (!model || model->string().empty()) return Bad("model is required");
  field("model", *model);
  if (auto keep = root.find("keep_alive"); keep && !keep->is_null()) {
    result.keep_seconds = Duration(*keep);
    if (!result.keep_seconds) return Bad("invalid keep_alive duration");
    if (*result.keep_seconds < 0)
      return Bad("negative keep_alive would require an indefinite residency pin", "keep_alive");
  }
  if (mode == Ollama::kEmbed) {
    if (auto t = root.find("truncate"); t && !t->is_null() && (!t->is_bool() || !t->boolean()))
      return Bad("truncate must be true", "truncate");
    if (auto v = root.find("options"); v && !v->is_null() && (!v->is_object() || v->size()))
      return Bad("embedding options are unsupported", "options");
    auto input = root.find("input");
    if (!input) return Bad("input is required");
    field("input", *input);
    if (auto d = root.find("dimensions")) field("dimensions", *d);
    out += "}";
    return result;
  }
  if (auto stream = root.find("stream"); stream && !stream->is_null())
    field("stream", *stream);
  else
    out += ",\"stream\":true";
  if (auto think = root.find("think"); think && !think->is_null()) {
    if (!think->is_bool() && !think->is_string())
      return Bad("think must be boolean or effort", "think");
    field(think->is_bool() ? "enable_thinking" : "reasoning_effort", *think);
  }
  if (auto opts = root.find("options"); opts && !opts->is_null()) {
    if (!opts->is_object()) return Bad("options must be an object");
    for (std::size_t i = 0; i < opts->size(); ++i) {
      auto key = opts->key(i);
      if (!allowed(key,
                   {"temperature", "top_p", "top_k", "seed", "stop", "presence_penalty",
                    "frequency_penalty", "repeat_penalty", "num_predict", "min_p", "typical_p"}))
        return Bad("unsupported Ollama option", std::string(key));
      if (auto v = opts->find(key); v && !v->is_null()) {
        auto name = std::string_view(key);
        if (name == "num_predict" && (v->int64() == -1 || v->int64() == -2)) continue;
        if (name == "seed" && v->int64() == -1) continue;
        field(name == "num_predict"      ? "max_tokens"
              : name == "repeat_penalty" ? "repetition_penalty"
                                         : key,
              *v);
      }
    }
  }
  if (auto format = root.find("format"); format && !format->is_null()) {
    if (format->is_object()) {
      out += R"(,"response_format":{"type":"json_schema","json_schema":{"name":"output","schema":)";
      json::AppendValue(*format, out);
      out += "}}";
    } else if (format->string() == "json")
      out += R"(,"response_format":{"type":"json_object"})";
    else if (!format->is_string() || !format->string().empty())
      return Bad("format must be json or a schema");
  }
  if (mode == Ollama::kChat) {
    if (auto tools = root.find("tools"); tools && !tools->is_null()) field("tools", *tools);
    auto msgs = root.find("messages");
    if (!msgs || !msgs->is_array()) return Bad("messages must be an array");
    out += ",\"messages\":[";
    for (std::size_t i = 0; i < msgs->size(); ++i) {
      if (i) out += ",";
      if (!AppendOllamaMessage(out, msgs->at(i), false)) return Bad("invalid message or images");
    }
    out += "]";
  } else {
    auto raw = root.find("raw");
    if (raw && raw->is_null()) raw.reset();
    if (raw && !raw->is_bool()) return Bad("raw must be a boolean");
    auto system = root.find("system");
    if (system && (system->is_null() || (system->is_string() && system->string().empty())))
      system.reset();
    if (system && !system->is_string()) return Bad("system must be a string");
    if (raw && raw->boolean()) {
      auto prompt = root.find("prompt");
      auto images = root.find("images");
      if (!prompt || !prompt->is_string() || system ||
          (images && !images->is_null() && (!images->is_array() || images->size())))
        return Bad("raw requires a literal prompt without system or images");
      field("prompt", *prompt);
      result.literal = true;
    } else {
      out += ",\"messages\":[";
      if (system) out += R"({"role":"system","content":)" + Quoted(system->string()) + "},";
      if (!AppendOllamaMessage(out, root, true)) return Bad("invalid prompt or images");
      out += "]";
    }
  }
  out += "}";
  return result;
}

std::string WebSocketAccept(std::string_view key) {
  if (key.size() != 24 || !key.ends_with("==")) return {};
  unsigned char decoded[18]{};
  unsigned char encoded[29]{};
  if (EVP_DecodeBlock(decoded, reinterpret_cast<const unsigned char*>(key.data()), 24) != 18)
    return {};
  EVP_EncodeBlock(encoded, decoded, 16);
  if (key != reinterpret_cast<const char*>(encoded)) return {};
  std::string challenge(key);
  challenge += "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
  unsigned char digest[EVP_MAX_MD_SIZE]{};
  unsigned int size = 0;
  if (EVP_Digest(challenge.data(), challenge.size(), digest, &size, EVP_sha1(), nullptr) != 1 ||
      size != 20)
    return {};
  EVP_EncodeBlock(encoded, digest, 20);
  return reinterpret_cast<const char*>(encoded);
}

std::string WebSocketHeader(unsigned opcode, std::size_t n) {
  std::string out;
  out += static_cast<char>(128U | opcode);
  if (n < 126)
    out += static_cast<char>(n);
  else {
    out += static_cast<char>(n <= 65535 ? 126 : 127);
    for (int shift = n <= 65535 ? 8 : 56; shift >= 0; shift -= 8)
      out += static_cast<char>(n >> shift);
  }
  return out;
}
std::string WebSocketFrame(unsigned opcode, std::string_view bytes) {
  auto frame = WebSocketHeader(opcode, bytes.size());
  frame += bytes;
  return frame;
}
}  // namespace llmp::runtime::api
