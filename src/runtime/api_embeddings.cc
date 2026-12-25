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
#include <numeric>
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

std::expected<json::Document, Error> TextBody(std::string_view body, RequestMemory* memory,
                                              MemoryCharge& charge) {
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

  return std::move(*document);
}

std::expected<std::vector<std::string>, Error> Texts(
    json::Value v, std::string_view field, RequestMemory* memory, MemoryCharge& charge, bool single,
    bool objects, bool allow_empty = false, std::vector<EmbeddingInputKind>* kinds = nullptr) {
  const bool scalar = single && (v.is_string() || (kinds && v.is_object()));
  if (!scalar && (!v.is_array() || v.size() == 0))
    return Bad(std::format("{} must contain at least one text", field), std::string(field));
  const auto count = scalar ? std::size_t{1} : v.size();
  if (auto e = ChargeParser(memory, charge, count * sizeof(std::string), "text array"))
    return std::unexpected(*e);
  std::vector<std::string> texts;
  texts.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    auto item = scalar ? v : v.at(i);
    if (kinds && item.is_object()) {
      // Each Cohere input corresponds to one output. Combining multiple
      // parts into one vector requires a joint encoder.
      std::string_view key;
      if (field == "inputs" && !single && item.size() == 1 && item.key(0) == "content") {
        auto parts = item.member(0);
        if (!parts.is_array() || parts.size() != 1 || !parts.at(0).is_object())
          return Bad("expected one content part per embedding", "inputs");
        auto part = parts.at(0);
        auto type = part.find("type");
        if (!type || !type->is_string() || part.size() != 2)
          return Bad("expected a typed embedding part", "inputs");
        key = type->string();
        auto value = part.find(key);
        if (!value) return Bad("embedding part does not match type", "inputs");
        item = *value;
      } else {
        if (item.size() != 1) return Bad("expected one of text, image_url or file_id", "input");
        key = item.key(0);
        item = item.member(0);
      }
      if (key != "text") {
        if (key != "image_url" && key != "file_id")
          return Bad("unknown embedding input kind", "input");
        if (key == "image_url" && item.is_object()) {
          const auto url = item.find("url");
          const auto detail = item.find("detail");
          if (!url || item.size() != (detail ? 2U : 1U) || (detail && !detail->is_string()))
            return Bad("image_url expects url and optional string detail", "input");
          item = *url;
        }
        if (!item.is_string() || item.string().empty())
          return Bad("image reference must be a non-empty string", "input");
        if (kinds->empty()) {
          if (auto e =
                  ChargeParser(memory, charge, count * sizeof(EmbeddingInputKind), "input kinds"))
            return std::unexpected(*e);
          kinds->resize(count, EmbeddingInputKind::kText);
        }
        (*kinds)[i] =
            key == "image_url" ? EmbeddingInputKind::kImageUrl : EmbeddingInputKind::kFileId;
      }
    }
    if (objects && item.is_object() && item.size() == 1 && item.key(0) == "text")
      item = item.member(0);
    if (!item.is_string() || (!allow_empty && item.string().empty()))
      return Bad(
          std::format("{}[{}] must be a {}string", field, i, allow_empty ? "" : "non-empty "),
          std::string(field));
    if (auto e = ChargeParser(memory, charge, item.string().size(), "text input"))
      return std::unexpected(*e);
    texts.emplace_back(item.string());
  }
  return texts;
}

std::expected<Truncation, Error> TeiDirection(json::Value v) {
  if (!v.is_string()) return Bad("truncation_direction must be a string", "truncation_direction");
  if (v.string() == "Left" || v.string() == "left") return Truncation::kStart;
  if (v.string() == "Right" || v.string() == "right") return Truncation::kEnd;
  return Bad("expected Left or Right", "truncation_direction");
}

std::string CohereMeta(std::string_view unit, std::uint64_t count) {
  return R"(,"meta":{"api_version":{"version":"2"},"billed_units":{)" + Quoted(unit) + ":" +
         std::to_string(count) + "}}}";
}

std::unexpected<Error> InvalidOutput() {
  return std::unexpected(Error{.status = 500,
                               .type = "server_error",
                               .message = "invalid backend output",
                               .param = {},
                               .code = "server_error"});
}

std::uint64_t TextBytes(const std::vector<std::string>& texts) {
  std::uint64_t bytes = texts.capacity() * sizeof(std::string);
  for (const auto& text : texts) bytes += text.capacity();
  return bytes;
}

}  // namespace

std::expected<RerankRequest, Error> ParseRerankRequest(std::string_view body, RequestMemory& memory,
                                                       TextProtocol protocol) {
  MemoryCharge charge;
  auto doc = TextBody(body, &memory, charge);
  if (!doc) return std::unexpected(doc.error());
  auto root = doc->root();
  RerankRequest r;
  r.protocol = protocol;
  const bool tei = protocol == TextProtocol::kTei;
  const bool v1 = protocol == TextProtocol::kOpenAI;
  bool truncate = !v1;
  auto direction = Truncation::kEnd;
  if (tei) r.model = DefaultModelScope::Current();
  for (std::size_t i = 0; i < root.size(); ++i) {
    auto key = root.key(i);
    auto v = root.member(i);
    if (v.is_null() &&
        ((tei && (key == "model" || key == "return_text" || key == "raw_scores" ||
                  key == "truncate" || key == "truncation_direction")) ||
         (!tei && (key == "top_n" || key == "return_documents")) || (v1 && key == "user")))
      continue;
    if (key == "model") {
      if (!v.is_string() || v.string().empty() || v.string().size() > kMaxModelBytes)
        return Bad("model must be a non-empty string within the model name limit", "model");
      r.model = v.string();
    } else if (key == "query") {
      if (!v.is_string() || v.string().empty())
        return Bad("query must be a non-empty string", "query");
      if (auto e = ChargeParser(&memory, charge, v.string().size(), "query"))
        return std::unexpected(*e);
      r.query = v.string();
    } else if (key == (tei ? "texts" : "documents")) {
      if (!r.documents.empty()) return Bad("duplicate document list", std::string(key));
      auto texts = Texts(v, key, &memory, charge, v1, v1);
      if (!texts) return std::unexpected(texts.error());
      r.documents = std::move(*texts);
    } else if (!tei && key == "top_n") {
      auto n = v.int64();
      if (!n || *n < 0 || (!v1 && *n == 0))
        return Bad(v1 ? "top_n must be a nonnegative integer" : "top_n must be a positive integer",
                   "top_n");
      if (*n == 0) {
        r.top_n.reset();
        continue;
      }
      r.top_n = static_cast<std::size_t>(*n);
    } else if (key == (tei ? "return_text" : "return_documents")) {
      if (!v.is_bool()) return Bad("expected boolean", std::string(key));
      r.return_documents = v.boolean();
    } else if (tei && (key == "raw_scores" || key == "truncate")) {
      if (!v.is_bool()) return Bad("expected boolean", std::string(key));
      if (key == "raw_scores")
        r.raw_scores = v.boolean();
      else
        truncate = v.boolean();
    } else if (tei && key == "truncation_direction") {
      auto parsed = TeiDirection(v);
      if (!parsed) return std::unexpected(parsed.error());
      direction = *parsed;
    } else if (v1 && key == "user") {
      if (!v.is_string()) return Bad("user must be a string", "user");
    } else {
      return Bad("unsupported rerank option", std::string(key));
    }
  }
  r.truncate = truncate ? direction : Truncation::kNone;
  if (r.model.empty()) return Bad("specify a reranking model", "model");
  if (r.query.empty()) return Bad("query is required", "query");
  if (r.documents.empty()) return Bad("documents are required", tei ? "texts" : "documents");
  return r;
}

std::expected<ModerationRequest, Error> ParseModerationRequest(std::string_view body,
                                                               RequestMemory& memory) {
  MemoryCharge charge;
  auto doc = TextBody(body, &memory, charge);
  if (!doc) return std::unexpected(doc.error());
  auto root = doc->root();
  ModerationRequest r;
  r.model = DefaultModelScope::Current();
  for (std::size_t i = 0; i < root.size(); ++i) {
    auto key = root.key(i);
    auto v = root.member(i);
    if (key == "model" && v.is_null()) continue;
    if (key == "model") {
      if (!v.is_string() || v.string().empty() || v.string().size() > kMaxModelBytes)
        return Bad("model must be a non-empty string within the model name limit", "model");
      r.model = v.string();
    } else if (key == "input") {
      if (!r.inputs.empty()) return Bad("duplicate input", "input");
      auto texts = Texts(v, key, &memory, charge, true, false);
      if (!texts) return std::unexpected(texts.error());
      r.inputs = std::move(*texts);
    } else {
      return Bad("unsupported moderation option", std::string(key));
    }
  }
  if (r.model.empty()) return Bad("specify a moderation model", "model");
  if (r.inputs.empty()) return Bad("input is required", "input");
  return r;
}

std::uint64_t RequestBytes(const RerankRequest& r) {
  return sizeof(r) + r.model.capacity() + r.query.capacity() + TextBytes(r.documents);
}
std::uint64_t RequestBytes(const ModerationRequest& r) {
  return sizeof(r) + r.model.capacity() + TextBytes(r.inputs);
}

std::expected<std::string, Error> RerankJson(std::string_view id, const RerankRequest& r,
                                             const RerankResult& result) {
  const auto& scores = result.scores;
  if (scores.size() != r.documents.size() ||
      !std::ranges::all_of(scores, [](float s) { return std::isfinite(s); }))
    return InvalidOutput();
  std::vector<std::size_t> order(scores.size());
  std::ranges::iota(order, 0);
  const auto count = std::min(order.size(), r.top_n.value_or(order.size()));
  std::partial_sort(
      order.begin(), order.begin() + static_cast<std::ptrdiff_t>(count), order.end(),
      [&](auto a, auto b) { return scores[a] == scores[b] ? a < b : scores[a] > scores[b]; });
  const bool tei = r.protocol == TextProtocol::kTei;
  std::string out;
  if (!tei) {
    out = R"({"id":)" + Quoted(id);
    if (r.protocol == TextProtocol::kOpenAI) out += R"(,"model":)" + Quoted(r.model);
    out += R"(,"results":)";
  }
  out += '[';
  for (std::size_t j = 0; j < count; ++j) {
    auto i = order[j];
    if (j) out += ',';
    out += std::format(R"({{"index":{},"{}":{})", i, tei ? "score" : "relevance_score", scores[i]);
    if (r.return_documents) {
      if (tei)
        out += R"(,"text":)" + Quoted(r.documents[i]);
      else
        out += R"(,"document":{"text":)" + Quoted(r.documents[i]) + "}";
    }
    out += '}';
  }
  out += ']';
  if (tei) return out;
  if (r.protocol == TextProtocol::kCohere)
    return out + CohereMeta("search_units", result.search_units);
  return out + std::format(R"(,"usage":{{"prompt_tokens":{},"total_tokens":{}}}}})",
                           result.prompt_tokens, result.prompt_tokens);
}

std::expected<std::string, Error> ModerationJson(std::string_view id, const ModerationRequest& r,
                                                 const ModerationResult& result) {
  if (result.results.size() != r.inputs.size()) return InvalidOutput();
  std::string out = R"({"id":)" + Quoted(id) + R"(,"model":)" + Quoted(r.model) + R"(,"results":[)";
  for (const auto& verdict : result.results) {
    if (verdict.categories.empty()) return InvalidOutput();
    if (out.back() != '[') out += ',';
    out += std::format(R"({{"flagged":{},"categories":{{)", verdict.flagged);
    std::string scores;
    for (const auto& [name, c] : verdict.categories) {
      if (name.empty() || !std::isfinite(c.score) || c.score < 0 || c.score > 1)
        return InvalidOutput();
      if (!scores.empty()) {
        out += ',';
        scores += ',';
      }
      out += Quoted(name) + ":" + std::format("{}", c.flagged);
      scores += Quoted(name) + ":" + std::format("{}", c.score);
    }
    out += R"(},"category_scores":{)" + scores + "}}";
  }
  return out + "]}";
}

std::expected<EmbeddingRequest, Error> ParseEmbeddingRequest(std::string_view body,
                                                             RequestMemory* memory,
                                                             TextProtocol protocol) {
  MemoryCharge charge;
  auto document = TextBody(body, memory, charge);
  if (!document) return std::unexpected(document.error());
  auto root = document->root();
  const bool tei = protocol == TextProtocol::kTei;
  const bool cohere = protocol == TextProtocol::kCohere;
  const char* field = tei ? "inputs" : "input";
  if (cohere) field = "texts";
  EmbeddingRequest request;
  request.protocol = protocol;
  Ignored ignored(request.ignored);
  bool truncate = true;
  auto direction = Truncation::kEnd;
  if (cohere) request.truncate = Truncation::kEnd;
  bool has_model = false;
  bool has_input = false;

  for (std::size_t k = 0; k < root.size(); ++k) {
    const std::string_view key = root.key(k);
    const json::Value v = root.member(k);
    if (v.is_null() &&
        ((tei && (key == "model" || key == "normalize" || key == "truncate" ||
                  key == "truncation_direction" || key == "prompt_name" || key == "dimensions")) ||
         (cohere && (key == "truncate" || key == "input_type" || key == "embedding_types" ||
                     key == "output_dimension"))))
      continue;
    if (key == "model") {
      if (!v.is_string() || v.string().empty() || v.string().size() > kMaxModelBytes) {
        return Bad(std::format("model must be a string of 1 to {} bytes", kMaxModelBytes), "model");
      }
      request.model = std::string(v.string());
      has_model = true;
    } else if (key == field || (cohere && (key == "inputs" || key == "images"))) {
      if (has_input) return Bad("duplicate input", field);
      has_input = true;
      auto texts = Texts(v, key, memory, charge, !cohere, false, !tei && !cohere,
                         cohere && key != "inputs" ? nullptr : &request.input_kinds);
      if (!texts) return std::unexpected(texts.error());
      request.inputs = std::move(*texts);
      if (cohere && key == "images") {
        if (auto e =
                ChargeParser(memory, charge, request.inputs.size() * sizeof(EmbeddingInputKind),
                             "image input kinds"))
          return std::unexpected(*e);
        request.input_kinds.assign(request.inputs.size(), EmbeddingInputKind::kImageUrl);
      }
    } else if (tei && (key == "normalize" || key == "truncate")) {
      if (!v.is_bool()) return Bad("expected boolean", std::string(key));
      if (key == "normalize")
        request.normalize = v.boolean();
      else
        truncate = v.boolean();
    } else if (tei && key == "truncation_direction") {
      auto parsed = TeiDirection(v);
      if (!parsed) return std::unexpected(parsed.error());
      direction = *parsed;
    } else if (tei && key == "prompt_name") {
      if (!v.is_string()) return Bad("prompt_name must be a string", "prompt_name");
      return Bad("named prompts are unsupported", "prompt_name");
    } else if (cohere && key == "truncate") {
      if (!v.is_string()) return Bad("truncate must be a string", "truncate");
      if (v.string() == "START")
        request.truncate = Truncation::kStart;
      else if (v.string() == "END")
        request.truncate = Truncation::kEnd;
      else if (v.string() == "NONE")
        request.truncate = Truncation::kNone;
      else
        return Bad("invalid truncate", "truncate");
    } else if (cohere && key == "input_type") {
      if (!v.is_string()) return Bad("input_type must be a string", "input_type");
      if (v.string() != "search_query" && v.string() != "search_document" &&
          v.string() != "classification" && v.string() != "clustering" && v.string() != "image")
        return Bad("invalid input_type", "input_type");
      request.input_type = v.string();
      ignored.Add("", key);
    } else if (cohere && key == "embedding_types") {
      if (!v.is_array())
        return Bad("embedding_types must be an array of strings", "embedding_types");
      for (std::size_t i = 0; i < v.size(); ++i)
        if (!v.at(i).is_string())
          return Bad("embedding_types must be an array of strings", "embedding_types");
      if (v.size() != 1 || v.at(0).string() != "float")
        return Bad("only float embeddings are supported", "embedding_types");
    } else if (key == (cohere ? "output_dimension" : "dimensions")) {
      if (v.is_null()) continue;
      const auto n = v.int64();
      if (!n || *n < 1 || std::cmp_greater(*n, std::numeric_limits<std::uint32_t>::max())) {
        return Bad(std::format("{} must be a positive integer", key), std::string(key));
      }
      request.dimensions = static_cast<std::uint32_t>(*n);
    } else if (tei || cohere) {
      return Bad("unsupported embedding option", std::string(key));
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
    } else if (key == "user") {
      if (!v.is_null() && !v.is_string()) {
        return Bad("user must be a string", "user");
      }
    } else {
      ignored.Add("", key);
    }
  }

  if (tei) request.truncate = truncate ? direction : Truncation::kNone;
  if (!has_model && cohere) return Bad("model is required", "model");
  if (!has_model) {
    const std::string_view fallback = DefaultModelScope::Current();
    if (!fallback.empty()) {
      request.model = std::string(fallback);
    } else {
      return Bad("model is required", "model");
    }
  }
  if (!has_input || request.inputs.empty()) {
    return Bad(std::format("{} is required", field), field);
  }
  return request;
}

std::uint64_t RequestBytes(const EmbeddingRequest& request) {
  return sizeof(request) + request.model.capacity() + request.input_type.capacity() +
         (request.input_kinds.capacity() * sizeof(EmbeddingInputKind)) + TextBytes(request.inputs) +
         TextBytes(request.ignored);
}

std::expected<std::string, Error> EmbeddingJson(std::string_view model,
                                                const EmbeddingRequest& request,
                                                const EmbeddingResult& result, std::string_view id,
                                                RequestMemory* memory,
                                                MemoryCharge* serialization) {
  if (result.embeddings.size() != request.inputs.size()) return InvalidOutput();
  const bool openai = request.protocol == TextProtocol::kOpenAI && !request.ollama;
  const auto width = result.row_width;
  if (width && (!openai || request.encoding_format != EmbeddingFormat::kFloat))
    return InvalidOutput();
  for (const auto& vec : result.embeddings) {
    if (width && (vec.empty() || vec.size() % width != 0)) return InvalidOutput();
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
  if (width) {
    // Eight significant digits, sign, decimal point, exponent, comma and row delimiters.
    std::size_t bytes = 0;
    const auto add = [&](std::size_t count, std::size_t unit) {
      std::size_t part = 0;
      return !__builtin_mul_overflow(count, unit, &part) &&
             !__builtin_add_overflow(bytes, part, &bytes);
    };
    if (!add(1, 256) || !add(model.size(), 6) || !add(result.embeddings.size(), 80) ||
        !std::ranges::all_of(result.embeddings, [&](const auto& v) { return add(v.size(), 20); }) ||
        bytes >= out.max_size() ||
        (memory && (!serialization || !serialization->Add(*memory, bytes + 1))))
      return std::unexpected(Error{.status = 503,
                                   .type = "server_error",
                                   .message = "embedding response exceeds request memory",
                                   .param = {},
                                   .code = "request_memory_busy"});
    out.reserve(bytes);
  } else {
    out.reserve(128 + (result.embeddings.size() * 256));
  }
  if (request.protocol == TextProtocol::kTei)
    out += '[';
  else if (request.protocol == TextProtocol::kCohere)
    out = R"({"id":)" + Quoted(id) + R"(,"embeddings":{"float":[)";
  else
    out += request.ollama ? R"({"embeddings":[)" : R"({"object":"list","data":[)";
  for (std::size_t i = 0; i < result.embeddings.size(); ++i) {
    if (i > 0) out += ',';
    if (openai) {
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
        if (width && j % width == 0) out += '[';
        out += std::format("{:.8g}", result.embeddings[i][j]);
        if (width && (j + 1) % width == 0) out += ']';
      }
      out += ']';
    }
    if (openai) out += '}';
  }
  if (request.protocol == TextProtocol::kTei) return out + "]";
  if (request.protocol == TextProtocol::kCohere) {
    if (!request.input_kinds.empty())
      return out + "]}" + CohereMeta("input_tokens", result.prompt_tokens);
    out += R"(]},"texts":[)";
    for (const auto& text : request.inputs) {
      if (out.back() != '[') out += ',';
      out += Quoted(text);
    }
    return out + "]" + CohereMeta("input_tokens", result.prompt_tokens);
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
