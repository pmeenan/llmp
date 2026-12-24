// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "runtime/api.h"

namespace llmp::runtime::api {
namespace {

namespace json = base::json;
using detail::Bad;
using detail::ChargeParser;
using detail::Ignored;
using detail::Quoted;

constexpr std::string_view kBase64Alphabet =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string EncodeBase64Float32(std::span<const float> values) {
  const std::size_t nbytes = values.size() * sizeof(float);
  std::string out;
  out.reserve(((nbytes + 2) / 3) * 4);
  const auto byte_at = [&](std::size_t idx) -> std::uint8_t {
    const auto bits = std::bit_cast<std::uint32_t>(values[idx / 4]);
    return static_cast<std::uint8_t>((bits >> ((idx % 4) * 8U)) & 0xFFU);
  };
  for (std::size_t i = 0; i < nbytes; i += 3) {
    const std::uint32_t b0 = byte_at(i);
    const std::uint32_t b1 = (i + 1 < nbytes) ? byte_at(i + 1) : 0U;
    const std::uint32_t b2 = (i + 2 < nbytes) ? byte_at(i + 2) : 0U;
    const std::uint32_t triple = (b0 << 16U) | (b1 << 8U) | b2;
    out.push_back(kBase64Alphabet[(triple >> 18U) & 0x3FU]);
    out.push_back(kBase64Alphabet[(triple >> 12U) & 0x3FU]);
    out.push_back((i + 1 < nbytes) ? kBase64Alphabet[(triple >> 6U) & 0x3FU] : '=');
    out.push_back((i + 2 < nbytes) ? kBase64Alphabet[triple & 0x3FU] : '=');
  }
  return out;
}

}  // namespace

std::expected<EmbeddingRequest, Error> ParseEmbeddingRequest(std::string_view body,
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

  EmbeddingRequest request;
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
      if (has_input) {
        return Bad("duplicate input field", "input");
      }
      has_input = true;
      if (v.is_string()) {
        if (auto err = ChargeParser(memory, charge, sizeof(std::string) + v.string().size(),
                                    "embedding input")) {
          return std::unexpected(*err);
        }
        request.inputs.emplace_back(v.string());
      } else if (v.is_array()) {
        if (v.size() == 0) {
          return Bad("input array must not be empty", "input");
        }
        if (v.size() > std::numeric_limits<std::uint64_t>::max() / sizeof(std::string)) {
          return Bad("input array is too large", "input");
        }
        if (auto err = ChargeParser(memory, charge,
                                    static_cast<std::uint64_t>(v.size()) * sizeof(std::string),
                                    "embedding input array")) {
          return std::unexpected(*err);
        }
        request.inputs.reserve(v.size());
        for (std::size_t i = 0; i < v.size(); ++i) {
          const json::Value item = v.at(i);
          if (!item.is_string()) {
            return Bad(std::format("input[{}] must be a string", i), "input");
          }
          if (auto err = ChargeParser(memory, charge, item.string().size(), "embedding input")) {
            return std::unexpected(*err);
          }
          request.inputs.emplace_back(item.string());
        }
      } else {
        return Bad("input must be a string or a non-empty array of strings", "input");
      }
    } else if (key == "encoding_format") {
      if (v.is_null()) continue;
      if (!v.is_string()) {
        return Bad(R"(encoding_format must be "float" or "base64")", "encoding_format");
      }
      if (v.string() == "float") {
        request.encoding_format = EmbeddingFormat::kFloat;
      } else if (v.string() == "base64") {
        request.encoding_format = EmbeddingFormat::kBase64;
      } else {
        return Bad(R"(encoding_format must be "float" or "base64")", "encoding_format");
      }
    } else if (key == "dimensions") {
      if (v.is_null()) continue;
      const auto n = v.int64();
      if (!n || *n < 1 || std::cmp_greater(*n, std::numeric_limits<std::uint32_t>::max())) {
        return Bad("dimensions must be a positive integer", "dimensions");
      }
      request.dimensions = static_cast<std::uint32_t>(*n);
    } else if (key == "user") {
      if (!v.is_null() && !v.is_string()) {
        return Bad("user must be a string", "user");
      }
    } else {
      ignored.Add("", key);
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
  if (!has_input || request.inputs.empty()) {
    return Bad("input is required", "input");
  }
  return request;
}

std::uint64_t RequestBytes(const EmbeddingRequest& request) {
  std::uint64_t bytes = sizeof(EmbeddingRequest) + request.model.capacity();
  bytes += request.inputs.capacity() * sizeof(std::string);
  for (const std::string& s : request.inputs) bytes += s.capacity();
  bytes += request.ignored.capacity() * sizeof(std::string);
  for (const std::string& s : request.ignored) bytes += s.capacity();
  return bytes;
}

std::expected<std::string, Error> EmbeddingJson(std::string_view model,
                                                const EmbeddingRequest& request,
                                                const EmbeddingResult& result) {
  for (const auto& vec : result.embeddings) {
    for (const float v : vec) {
      if (!std::isfinite(v)) {
        return std::unexpected(Error{.status = 500,
                                     .type = "server_error",
                                     .message = "embedding output contains non-finite values",
                                     .param = {},
                                     .code = "server_error"});
      }
    }
  }
  std::string out;
  out.reserve(128 + (result.embeddings.size() * 256));
  out += request.ollama ? R"({"embeddings":[)" : R"({"object":"list","data":[)";
  for (std::size_t i = 0; i < result.embeddings.size(); ++i) {
    if (i > 0) out += ',';
    if (!request.ollama) {
      out += R"({"object":"embedding","index":)";
      out += std::to_string(i);
      out += ",\"embedding\":";
    }
    if (request.encoding_format == EmbeddingFormat::kBase64) {
      out += Quoted(EncodeBase64Float32(result.embeddings[i]));
    } else {
      out += '[';
      for (std::size_t j = 0; j < result.embeddings[i].size(); ++j) {
        if (j > 0) out += ',';
        out += std::format("{:.8g}", result.embeddings[i][j]);
      }
      out += ']';
    }
    if (!request.ollama) out += '}';
  }
  out += "],\"model\":";
  out += Quoted(model);
  if (request.ollama)
    return out + R"(,"prompt_eval_count":)" + std::to_string(result.prompt_tokens) + "}";
  out += R"(,"usage":{"prompt_tokens":)";
  out += std::to_string(result.prompt_tokens);
  out += ",\"total_tokens\":";
  out += std::to_string(result.prompt_tokens);
  out += "}}";
  return out;
}

}  // namespace llmp::runtime::api
