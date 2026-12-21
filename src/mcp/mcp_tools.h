// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// MCP protocol dispatch, live capability instructions, tool schemas &
// annotations, resource handlers, and stateful conversation mapping for
// `llmp-mcp` (M3.11 Step 7).

#ifndef LLMP_MCP_MCP_TOOLS_H_
#define LLMP_MCP_MCP_TOOLS_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mcp/artifact_handles.h"
#include "mcp/skill_doc.h"

namespace llmp::mcp {

enum class AuthScope : std::uint8_t {
  kAnonymous = 0,
  kInference = 1,
  kAdmin = 2,
};

// Parses X-Llmp-Auth-Scope header value. Unknown/missing values map strictly
// to kAnonymous (fail-closed).
AuthScope ParseAuthScope(std::string_view header_value);
std::string_view AuthScopeName(AuthScope scope);

struct UpstreamRequest {
  std::string method = "GET";
  std::string path;
  std::string content_type;
  std::string body;
  std::vector<std::pair<std::string, std::string>> headers;
  bool stream_sse = false;
  // Invoked per SSE "data: ..." payload when stream_sse is true.
  std::function<void(std::string_view line)> on_sse_line;
};

struct UpstreamResponse {
  int status = 0;
  std::string body;
  // Lowercased header names -> values.
  std::unordered_map<std::string, std::string> headers;

  std::string_view FindHeader(std::string_view lower_name) const;
};

using UpstreamTransportFn =
    std::function<std::expected<UpstreamResponse, std::string>(const UpstreamRequest& req)>;

using ProgressFn =
    std::function<void(double progress, std::optional<double> total, std::string_view message)>;

struct LiveCapabilities {
  std::vector<SkillModelSummary> models;
  bool has_chat = false;
  bool has_vision = false;
  bool has_audio_in = false;
  bool has_video_in = false;
  bool has_pdf = false;
  bool has_image_gen = false;
  bool has_video_gen = false;
  bool has_tts = false;
  bool has_stt = false;
  bool has_embedding = false;
  bool has_decision = false;
  bool fetched_ok = false;
};

struct ConversationRecord {
  std::string model;
  std::string continuation_handle;
  std::string messages_json;  // JSON array of prior turn messages
};

// Thread-safe per-MCP-session state mapping agent `conversation_id`s to
// llmp continuation handles and message history for KV-cache reuse.
class ConversationState {
 public:
  std::optional<ConversationRecord> Lookup(std::string_view session_id,
                                           std::string_view conversation_id);
  void Store(std::string_view session_id, std::string_view conversation_id,
             ConversationRecord record);
  std::optional<std::string> RemoveConversation(std::string_view session_id,
                                                std::string_view conversation_id);
  std::optional<std::string> FindByContinuationHandle(std::string_view session_id,
                                                      std::string_view handle);
  std::vector<std::string> CloseSession(std::string_view session_id);

 private:
  static std::string Key(std::string_view session_id, std::string_view conversation_id);

  std::mutex mutex_;
  std::unordered_map<std::string, ConversationRecord> records_;
};

struct McpToolContext {
  std::string public_base_url = "http://127.0.0.1:8114";
  std::string version = "0.1.0";
  std::string session_id;
  AuthScope auth_scope = AuthScope::kAnonymous;
  std::string authorization_header;
  std::string x_api_key_header;
  ArtifactStore* artifacts = nullptr;
  ConversationState* conversations = nullptr;
  UpstreamTransportFn transport;
  ProgressFn progress;
  // Generated media payloads larger than this threshold are returned solely
  // as artifact handles (+ summary) rather than inline base64.
  std::size_t inline_media_max_bytes = std::size_t{128} << 10U;
};

// Parses GET /v1/models JSON into live modality capabilities.
LiveCapabilities ParseCapabilitiesFromModelsJson(std::string_view models_json);

// Builds concise, live-capability-aware MCP initialize `instructions`.
std::string BuildInitializeInstructions(const LiveCapabilities& caps, AuthScope scope);

// Builds the `llmp://guide` markdown resource.
std::string BuildGuideMarkdown(const LiveCapabilities& caps, const McpToolContext& ctx);

// Builds `tools/list` result JSON with rich schemas and MCP annotations.
// Hides destructive admin tools (remove_model) unless scope == kAdmin.
std::string BuildToolsListJson(AuthScope scope);

// Handles a single JSON-RPC 2.0 MCP message. Returns std::nullopt for
// notifications that require no response.
std::optional<std::string> HandleMcpMessage(std::string_view body, const McpToolContext& ctx);

}  // namespace llmp::mcp

#endif  // LLMP_MCP_MCP_TOOLS_H_
