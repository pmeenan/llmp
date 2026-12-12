// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Fill-in-the-middle (FIM) HTTP API parsers and serializers (D-101):
// - Mistral `POST /v1/fim/completions`
// - llama.cpp `POST /infill`
// - OpenAI `POST /v1/completions` streaming chunk formatting for FIM

#ifndef LLMP_RUNTIME_API_FIM_H_
#define LLMP_RUNTIME_API_FIM_H_

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>

#include "runtime/api.h"

namespace llmp::runtime::api {

// Parses Mistral `POST /v1/fim/completions` JSON body.
std::expected<CompletionRequest, Error> ParseFimCompletionRequest(std::string_view body,
                                                                  RequestMemory* memory = nullptr);

// Parses llama.cpp `POST /infill` JSON body. `default_model` is used when the
// request omits `model` (as llama.cpp clients frequently do).
std::expected<CompletionRequest, Error> ParseInfillRequest(std::string_view body,
                                                           std::string_view default_model = {},
                                                           RequestMemory* memory = nullptr);

// Serializes a non-streaming llama.cpp `/infill` JSON response.
std::string InfillJson(std::string_view model, std::string_view content, Finish finish,
                       const Usage& usage,
                       std::optional<std::string_view> stop_sequence = std::nullopt);

// Serializes one llama.cpp `/infill` SSE chunk JSON object.
std::string InfillChunkJson(std::string_view content, bool stop, const Usage* usage = nullptr,
                            Finish finish = Finish::kStop,
                            std::optional<std::string_view> stop_sequence = std::nullopt);

}  // namespace llmp::runtime::api

#endif  // LLMP_RUNTIME_API_FIM_H_
