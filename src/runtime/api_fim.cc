// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/api_fim.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "base/json.h"

namespace llmp::runtime::api {
namespace {

namespace json = base::json;
using detail::Bad;
using detail::Ignored;
using detail::ParseMaxTokens;
using detail::ParseStop;
using detail::Quoted;

constexpr std::uint32_t kDefaultFimMaxTokens = 256;

}  // namespace

std::expected<CompletionRequest, Error> ParseFimCompletionRequest(std::string_view body,
                                                                  RequestMemory* memory) {
  MemoryCharge charge;
  if (auto refused = detail::ChargeParser(memory, charge, json::ParseWorkingBytes(body),
                                          "parsing the FIM request")) {
    return std::unexpected(std::move(*refused));
  }
  const json::Limits limits{.max_bytes = body.size(), .max_depth = kMaxJsonDepth};
  auto doc = json::Parse(body, limits);
  if (!doc) {
    return Bad(std::format("invalid JSON body: {}", doc.error().reason));
  }
  const json::Value root = doc->root();
  if (!root.is_object()) {
    return Bad("request body must be a JSON object");
  }

  CompletionRequest req;
  req.fim_required = true;
  req.suffix = std::string();
  Ignored ignored(req.options.ignored);
  bool has_model = false;
  bool has_prompt = false;
  std::optional<std::uint32_t> min_tokens;

  for (std::size_t k = 0; k < root.size(); ++k) {
    const std::string_view key = root.key(k);
    const json::Value v = root.member(k);
    const std::string name(key);
    if (key == "model") {
      if (!v.is_string() || v.string().empty() || v.string().size() > kMaxModelBytes) {
        return Bad(std::format("model must be a string of 1 to {} bytes", kMaxModelBytes), "model");
      }
      req.options.model = std::string(v.string());
      has_model = true;
    } else if (key == "prompt") {
      if (!v.is_string()) {
        return Bad("prompt must be a string", "prompt");
      }
      req.prompt = std::string(v.string());
      has_prompt = true;
    } else if (key == "suffix") {
      if (!v.is_null()) {
        if (!v.is_string()) {
          return Bad("suffix must be a string", "suffix");
        }
        req.suffix = std::string(v.string());
      }
    } else if (key == "max_tokens") {
      if (!v.is_null()) {
        auto n = ParseMaxTokens(v, key, 1);
        if (!n) return std::unexpected(n.error());
        req.options.max_tokens = *n;
      }
    } else if (key == "min_tokens") {
      if (!v.is_null()) {
        const auto n = v.int64();
        if (!v.is_integer() || !n || *n < 0 || *n > kMaxTokensCeiling) {
          return Bad("min_tokens must be a nonnegative integer", "min_tokens");
        }
        min_tokens = static_cast<std::uint32_t>(*n);
      }
    } else if (key == "temperature") {
      if (!v.is_null()) {
        const auto t = v.is_number() ? v.float64() : std::nullopt;
        if (!t || !std::isfinite(*t) || *t < 0 || *t > kMaxTemperature) {
          return Bad(std::format("temperature must be a number from 0 to {}", kMaxTemperature),
                     name);
        }
        req.options.temperature = *t;
        req.options.sent |= ChatRequest::kSentTemperature;
      }
    } else if (key == "top_p") {
      if (!v.is_null()) {
        const auto p = v.is_number() ? v.float64() : std::nullopt;
        if (!p || !std::isfinite(*p) || *p <= 0 || *p > 1) {
          return Bad("top_p must be a number in (0, 1]", name);
        }
        req.options.top_p = *p;
        req.options.sent |= ChatRequest::kSentTopP;
      }
    } else if (key == "stop") {
      if (!v.is_null()) {
        auto stop = ParseStop(v, memory, charge);
        if (!stop) return std::unexpected(stop.error());
        req.options.stop = std::move(*stop);
      }
    } else if (key == "stream") {
      if (!v.is_null()) {
        if (!v.is_bool()) return Bad("stream must be a boolean", name);
        req.options.stream = v.boolean();
      }
    } else if (key == "stream_options") {
      if (!v.is_null()) {
        if (!v.is_object()) return Bad("stream_options must be an object", name);
        for (std::size_t j = 0; j < v.size(); ++j) {
          if (v.key(j) == "include_usage") {
            const json::Value iu = v.member(j);
            if (!iu.is_null()) {
              if (!iu.is_bool()) return Bad("stream_options.include_usage must be a boolean", name);
              req.options.include_usage = iu.boolean();
            }
          } else {
            ignored.Add("stream_options.", v.key(j));
          }
        }
      }
    } else if (key == "seed" || key == "random_seed") {
      if (!v.is_null()) {
        const auto s = v.int64();
        if (!v.is_integer() || !s || *s < 0) {
          return Bad(name + " must be a nonnegative integer", name);
        }
        req.options.seed = static_cast<std::uint64_t>(*s);
      }
    } else {
      ignored.Add({}, key);
    }
  }

  if (!has_model) {
    const std::string_view fallback = DefaultModelScope::Current();
    if (!fallback.empty()) {
      req.options.model = std::string(fallback);
      has_model = true;
    } else {
      return Bad("model is required", "model");
    }
  }
  if (!has_prompt) {
    return Bad("prompt is required", "prompt");
  }
  if (!req.options.max_tokens) {
    req.options.max_tokens = kDefaultFimMaxTokens;
  }
  if (min_tokens && *min_tokens > *req.options.max_tokens) {
    return Bad("min_tokens must not exceed max_tokens", "min_tokens");
  }
  return req;
}

std::expected<CompletionRequest, Error> ParseInfillRequest(std::string_view body,
                                                           std::string_view default_model,
                                                           RequestMemory* memory) {
  MemoryCharge charge;
  if (auto refused = detail::ChargeParser(memory, charge, json::ParseWorkingBytes(body),
                                          "parsing the infill request")) {
    return std::unexpected(std::move(*refused));
  }
  const json::Limits limits{.max_bytes = body.size(), .max_depth = kMaxJsonDepth};
  auto doc = json::Parse(body, limits);
  if (!doc) {
    return Bad(std::format("invalid JSON body: {}", doc.error().reason));
  }
  const json::Value root = doc->root();
  if (!root.is_object()) {
    return Bad("request body must be a JSON object");
  }

  CompletionRequest req;
  req.fim_required = true;
  req.prompt = std::string();
  req.suffix = std::string();
  Ignored ignored(req.options.ignored);
  std::optional<std::string> input_prefix;
  std::optional<std::string> raw_prompt;

  for (std::size_t k = 0; k < root.size(); ++k) {
    const std::string_view key = root.key(k);
    const json::Value v = root.member(k);
    const std::string name(key);
    if (key == "model") {
      if (!v.is_null()) {
        if (!v.is_string() || v.string().empty() || v.string().size() > kMaxModelBytes) {
          return Bad(std::format("model must be a string of 1 to {} bytes", kMaxModelBytes),
                     "model");
        }
        req.options.model = std::string(v.string());
      }
    } else if (key == "input_prefix") {
      if (!v.is_null()) {
        if (!v.is_string()) return Bad("input_prefix must be a string", name);
        input_prefix = std::string(v.string());
      }
    } else if (key == "input_suffix") {
      if (!v.is_null()) {
        if (!v.is_string()) return Bad("input_suffix must be a string", name);
        req.suffix = std::string(v.string());
      }
    } else if (key == "prompt") {
      if (!v.is_null()) {
        if (!v.is_string()) return Bad("prompt must be a string", name);
        raw_prompt = std::string(v.string());
      }
    } else if (key == "input_extra") {
      if (!v.is_null()) {
        if (!v.is_array()) return Bad("input_extra must be an array", name);
        const std::uint64_t extra_bytes =
            static_cast<std::uint64_t>(v.size()) * sizeof(chat::FimExtraFile);
        if (memory != nullptr && !charge.Add(*memory, extra_bytes)) {
          return std::unexpected(MemoryRefusal(*memory, extra_bytes, "infill input_extra"));
        }
        req.extra_files.reserve(v.size());
        for (std::size_t i = 0; i < v.size(); ++i) {
          const json::Value item = v.at(i);
          if (!item.is_object()) {
            return Bad(std::format("input_extra[{}] must be an object", i), name);
          }
          chat::FimExtraFile file;
          if (const auto fn = item.find("filename"); fn && !fn->is_null()) {
            if (!fn->is_string()) {
              return Bad(std::format("input_extra[{}].filename must be a string", i), name);
            }
            file.filename = std::string(fn->string());
          }
          if (const auto tx = item.find("text"); tx && !tx->is_null()) {
            if (!tx->is_string()) {
              return Bad(std::format("input_extra[{}].text must be a string", i), name);
            }
            file.text = std::string(tx->string());
          }
          req.extra_files.push_back(std::move(file));
        }
      }
    } else if (key == "n_predict" || key == "max_tokens") {
      if (!v.is_null()) {
        const auto n = v.int64();
        if (!v.is_integer() || !n || *n < -1 || *n > kMaxTokensCeiling) {
          return Bad(name + " must be an integer >= -1", name);
        }
        if (*n >= 0) {
          req.options.max_tokens = static_cast<std::uint32_t>(*n);
        }
      }
    } else if (key == "temperature") {
      if (!v.is_null()) {
        const auto t = v.is_number() ? v.float64() : std::nullopt;
        if (!t || !std::isfinite(*t) || *t < 0 || *t > kMaxTemperature) {
          return Bad(std::format("temperature must be a number from 0 to {}", kMaxTemperature),
                     name);
        }
        req.options.temperature = *t;
        req.options.sent |= ChatRequest::kSentTemperature;
      }
    } else if (key == "top_p") {
      if (!v.is_null()) {
        const auto p = v.is_number() ? v.float64() : std::nullopt;
        if (!p || !std::isfinite(*p) || *p <= 0 || *p > 1) {
          return Bad("top_p must be a number in (0, 1]", name);
        }
        req.options.top_p = *p;
        req.options.sent |= ChatRequest::kSentTopP;
      }
    } else if (key == "top_k") {
      if (!v.is_null()) {
        const auto k_val = v.int64();
        if (!v.is_integer() || !k_val || *k_val < -1 || *k_val > kMaxTopK) {
          return Bad("top_k must be an integer >= -1", name);
        }
        req.options.top_k = *k_val <= 0 ? 0U : static_cast<std::uint32_t>(*k_val);
        req.options.sent |= ChatRequest::kSentTopK;
      }
    } else if (key == "min_p") {
      if (!v.is_null()) {
        const auto mp = v.is_number() ? v.float64() : std::nullopt;
        if (!mp || !std::isfinite(*mp) || *mp < 0 || *mp > 1) {
          return Bad("min_p must be a number in [0, 1]", name);
        }
        req.options.min_p = *mp;
        req.options.sent |= ChatRequest::kSentMinP;
      }
    } else if (key == "stop") {
      if (!v.is_null()) {
        auto stop = ParseStop(v, memory, charge);
        if (!stop) return std::unexpected(stop.error());
        req.options.stop = std::move(*stop);
      }
    } else if (key == "stream") {
      if (!v.is_null()) {
        if (!v.is_bool()) return Bad("stream must be a boolean", name);
        req.options.stream = v.boolean();
      }
    } else if (key == "seed") {
      if (!v.is_null()) {
        const auto s = v.int64();
        if (!v.is_integer() || !s || *s < -1) {
          return Bad("seed must be an integer >= -1", name);
        }
        if (*s >= 0) {
          req.options.seed = static_cast<std::uint64_t>(*s);
        }
      }
    } else {
      ignored.Add({}, key);
    }
  }

  if (req.options.model.empty()) {
    if (!default_model.empty()) {
      req.options.model = std::string(default_model);
    } else {
      return Bad("model is required (no default FIM-capable model configured)", "model");
    }
  }
  if (input_prefix) {
    req.prompt = std::move(*input_prefix);
    if (raw_prompt && !raw_prompt->empty()) {
      *req.prompt += *raw_prompt;
    }
  } else if (raw_prompt) {
    req.prompt = std::move(*raw_prompt);
  }
  if (!req.options.max_tokens) {
    req.options.max_tokens = kDefaultFimMaxTokens;
  }
  return req;
}

std::string InfillJson(std::string_view model, std::string_view content, Finish finish,
                       const Usage& usage, std::optional<std::string_view> stop_sequence) {
  const bool stopped_word =
      finish == Finish::kStopSequence || (finish == Finish::kStop && stop_sequence.has_value());
  const bool stopped_limit = finish == Finish::kLength;
  const bool stopped_eos = !stopped_word && !stopped_limit;
  std::string out;
  out.reserve(content.size() + model.size() + 256);
  out += "{\"content\":";
  json::AppendQuoted(content, out);
  out += ",\"model\":";
  json::AppendQuoted(model, out);
  out += std::format(
      R"(,"stop":true,"stopped_eos":{},"stopped_limit":{},"stopped_word":{},"stopping_word":{})",
      stopped_eos ? "true" : "false", stopped_limit ? "true" : "false",
      stopped_word ? "true" : "false",
      stop_sequence ? Quoted(*stop_sequence) : std::string("\"\""));
  out += std::format(R"(,"tokens_predicted":{},"tokens_evaluated":{},"truncated":false}})",
                     usage.completion_tokens, usage.prompt_tokens);
  return out;
}

std::string InfillChunkJson(std::string_view content, bool stop, const Usage* usage, Finish finish,
                            std::optional<std::string_view> stop_sequence) {
  std::string out;
  out.reserve(content.size() + 256);
  out += "{\"content\":";
  json::AppendQuoted(content, out);
  out += std::format(R"(,"stop":{})", stop ? "true" : "false");
  if (stop) {
    const bool stopped_word =
        finish == Finish::kStopSequence || (finish == Finish::kStop && stop_sequence.has_value());
    const bool stopped_limit = finish == Finish::kLength;
    const bool stopped_eos = !stopped_word && !stopped_limit;
    out +=
        std::format(R"(,"stopped_eos":{},"stopped_limit":{},"stopped_word":{},"stopping_word":{})",
                    stopped_eos ? "true" : "false", stopped_limit ? "true" : "false",
                    stopped_word ? "true" : "false",
                    stop_sequence ? Quoted(*stop_sequence) : std::string("\"\""));
    if (usage != nullptr) {
      out += std::format(R"(,"tokens_predicted":{},"tokens_evaluated":{},"truncated":false)",
                         usage->completion_tokens, usage->prompt_tokens);
    }
  }
  out += '}';
  return out;
}

}  // namespace llmp::runtime::api
