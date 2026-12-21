// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Built-in terminal chat client (`llmp chat`) with streaming SSE output and
// multi-turn `llmp-continuation` reuse.

#ifndef LLMP_CLI_CHAT_CMD_H_
#define LLMP_CLI_CHAT_CMD_H_

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace llmp::cli {

struct SseChatDelta {
  std::string content;
  std::string reasoning;
  std::string finish_reason;
  std::string error;
  std::uint64_t prompt_tokens = 0;
  std::uint64_t completion_tokens = 0;
  bool has_usage = false;
  bool has_error = false;
  bool overflow = false;
  bool done = false;
};

// Incremental Server-Sent Events parser for OpenAI-compatible
// `/v1/chat/completions` streaming responses.
struct SseChatParser {
  static constexpr std::size_t kMaxBufferBytes = std::size_t{4} << 20U;  // 4 MiB

  std::string buffer;
  bool overflowed = false;

  void Feed(std::string_view chunk, const std::function<void(const SseChatDelta&)>& on_delta);
  void Finish(const std::function<void(const SseChatDelta&)>& on_delta);
};

// `llmp chat [model] [-p/--prompt TEXT] [--system TEXT] [--endpoint URL]
//            [--api-key KEY] [--ca-cert PATH] [--max-tokens N]
//            [--temperature F] [--no-stream] [--json] [--help]`
int RunChat(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_CHAT_CMD_H_
