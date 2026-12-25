// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_RUNTIME_API_WIRE_H_
#define LLMP_RUNTIME_API_WIRE_H_

#include "runtime/api.h"
#include "runtime/request_breakdown.h"

namespace llmp::runtime::api {
enum class Ollama { kNone, kChat, kGenerate, kEmbed };
struct WireRequest {
  std::string json;
  bool literal = false;
  std::optional<std::int64_t> keep_seconds;
};
std::expected<WireRequest, Error> NormalizeInterrogate(std::string_view body,
                                                       std::string_view model,
                                                       RequestMemory& memory, MemoryCharge& charge);
std::expected<WireRequest, Error> NormalizeWire(std::string_view body, Ollama mode,
                                                RequestMemory& memory, MemoryCharge& charge);
std::string OllamaReply(bool generate, std::string_view model, std::int64_t created,
                        std::string_view text, std::string_view reasoning,
                        std::span<const chat::ToolUsePart> tools, std::optional<Finish> finish,
                        const Usage& usage, const RequestBreakdown::Report& durations);
std::string WebSocketAccept(std::string_view key);
std::string WebSocketHeader(unsigned opcode, std::size_t size);
std::string WebSocketFrame(unsigned opcode, std::string_view bytes);
}  // namespace llmp::runtime::api
#endif
