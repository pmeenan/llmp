// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// OpenAI Responses API (`POST /v1/responses`, D-040, D-047; slice M5-05):
// stateless request parsing and non-streaming `response` object serialization.

#ifndef LLMP_RUNTIME_API_RESPONSES_H_
#define LLMP_RUNTIME_API_RESPONSES_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "chat/tool_calls.h"
#include "runtime/api.h"
#include "runtime/intake_limits.h"

namespace llmp::runtime::api {

// Parses a stateless POST /v1/responses request body into a normalized ChatRequest.
// Rejects store: true, non-boolean store, non-null previous_response_id, and
// non-null conversation with protocol-shaped 400 errors before admission (D-047).
std::expected<ChatRequest, Error> ParseResponsesRequest(std::string_view body,
                                                        RequestMemory* memory = nullptr,
                                                        std::string_view principal_scope = {},
                                                        const SignatureModelResolver& resolve = {});

// Conservative byte bound for ResponsesJson serialization (for RequestMemory accounting).
std::optional<std::size_t> ResponsesJsonBytes(
    std::string_view id, std::string_view model, std::string_view content,
    std::optional<std::string_view> reasoning = std::nullopt,
    std::span<const chat::ToolUsePart> calls = {},
    std::optional<std::string_view> reasoning_signature = std::nullopt);

// Serializes a non-streaming OpenAI Responses API `response` object.
std::string ResponsesJson(std::string_view id, std::int64_t created, std::string_view model,
                          std::string_view content, std::optional<std::string_view> reasoning,
                          Finish finish, const Usage& usage,
                          std::span<const chat::ToolUsePart> calls = {},
                          std::optional<std::string_view> reasoning_signature = std::nullopt);

}  // namespace llmp::runtime::api

#endif  // LLMP_RUNTIME_API_RESPONSES_H_
