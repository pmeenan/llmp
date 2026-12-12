// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Google Gemini `v1beta` HTTP API parser, router helper, and serializer
// (D-101; docs/client-api-baseline.md):
// - `GET /v1beta/models`
// - `GET /v1beta/models/{model}`
// - `POST /v1beta/models/{model}:generateContent`
// - `POST /v1beta/models/{model}:streamGenerateContent?alt=sse`
// - `POST /v1beta/models/{model}:countTokens`

#ifndef LLMP_RUNTIME_API_GEMINI_H_
#define LLMP_RUNTIME_API_GEMINI_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "runtime/api.h"

namespace llmp::runtime::api {

enum class GeminiEndpoint : std::uint8_t {
  kListModels,
  kGetModel,
  kGenerateContent,
  kStreamGenerateContent,
  kCountTokens,
};

struct GeminiPathMatch {
  GeminiEndpoint endpoint = GeminiEndpoint::kListModels;
  std::string model;
};

// Matches `/v1beta/models`, `/v1beta/models/{model}`, and
// `/v1beta/models/{model}:{generateContent|streamGenerateContent|countTokens}`.
std::optional<GeminiPathMatch> MatchGeminiPath(std::string_view path);

// Validates query parameters for `:streamGenerateContent` (accepts `alt=sse` or
// omitted `alt`, refuses other `alt` values with 400).
std::optional<Error> ValidateGeminiStreamQuery(std::string_view target);

// Formats a Gemini-shaped error envelope:
// `{"error":{"code":<http_status>,"message":...,"status":"<GRPC_STATUS>"}}`.
std::string GeminiErrorJson(const Error& error);

// Formats Gemini `v1beta` model metadata objects.
std::string GeminiModelJson(const ModelInfo& model);
std::string GeminiModelsJson(std::span<const ModelInfo> models);

// Parses `:generateContent`, `:streamGenerateContent`, and `:countTokens`
// request bodies into the shared `ChatRequest`.
std::expected<ChatRequest, Error> ParseGeminiRequest(std::string_view model, std::string_view body,
                                                     RequestMemory* memory = nullptr,
                                                     bool stream = false,
                                                     bool count_tokens = false);

// Conservative serialized byte bound for `GeminiGenerateJson`.
std::optional<std::size_t> GeminiGenerateJsonBytes(
    std::string_view model, std::string_view content,
    std::optional<std::string_view> reasoning = std::nullopt,
    std::span<const chat::ToolUsePart> calls = {});

// Formats a non-streaming Gemini `GenerateContentResponse` for text/tool turns.
std::string GeminiGenerateJson(std::string_view model, std::string_view content, Finish finish,
                               const Usage& usage,
                               std::span<const chat::ToolUsePart> calls = {},
                               std::optional<std::string_view> reasoning = std::nullopt);

// Formats a Gemini `GenerateContentResponse` carrying `inlineData` PNG image parts.
std::string GeminiGenerateImageJson(std::string_view model,
                                    std::span<const std::string> b64_png_images);

// Formats a `:countTokens` response (`{"totalTokens":N}`).
std::string GeminiCountTokensJson(std::uint32_t total_tokens);

// Formats SSE chunks for `:streamGenerateContent?alt=sse`.
std::string GeminiStreamTextChunkJson(std::string_view text, bool is_thought = false);
std::string GeminiStreamFunctionCallChunkJson(std::string_view name, std::string_view args_json);
std::string GeminiStreamFinishChunkJson(std::string_view model, Finish finish, const Usage& usage);

}  // namespace llmp::runtime::api

#endif  // LLMP_RUNTIME_API_GEMINI_H_
