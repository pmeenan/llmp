// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <arpa/inet.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <expected>
#include <format>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "base/media.h"
#include "mcp/artifact_handles.h"
#include "mcp/client_snippets.h"
#include "mcp/mcp_server.h"
#include "mcp/mcp_tools.h"
#include "mcp/skill_doc.h"

namespace {

using ::testing::HasSubstr;
using ::testing::Not;

constexpr std::string_view kSampleModelsJson = R"({
  "object": "list",
  "data": [
    {
      "id": "gemma-4-e4b",
      "context_length": 131072,
      "architecture": {"input_modalities": ["text", "image", "audio"], "output_modalities": ["text"]},
      "capabilities": {"reasoning": true, "vision": true}
    },
    {
      "id": "nemotron-decision-8b",
      "kind": "decision",
      "capabilities": {"decision": true}
    },
    {
      "id": "embedding-gemma-2",
      "kind": "embedding",
      "capabilities": {"embedding": true}
    },
    {
      "id": "kokoro-tts",
      "kind": "speech",
      "capabilities": {"voices": ["alloy", "nova"]}
    },
    {
      "id": "flux-image",
      "kind": "image_generation"
    }
  ]
})";

std::string RawHttpExchange(std::uint16_t port, std::string_view raw_req) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return {};
  sockaddr_in sin{};
  sin.sin_family = AF_INET;
  sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  sin.sin_port = htons(port);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&sin), sizeof(sin)) != 0) {
    ::close(fd);
    return {};
  }
  std::size_t sent = 0;
  while (sent < raw_req.size()) {
    const ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
    if (n <= 0) break;
    sent += static_cast<std::size_t>(n);
  }
  std::string out;
  std::array<char, 4096> buf{};
  while (true) {
    const ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
    if (n <= 0) break;
    out.append(buf.data(), static_cast<std::size_t>(n));
  }
  ::close(fd);
  return out;
}

TEST(McpAuthScope, FailClosedParsing) {
  EXPECT_EQ(llmp::mcp::ParseAuthScope("admin"), llmp::mcp::AuthScope::kAdmin);
  EXPECT_EQ(llmp::mcp::ParseAuthScope("  ADMIN "), llmp::mcp::AuthScope::kAdmin);
  EXPECT_EQ(llmp::mcp::ParseAuthScope("inference"), llmp::mcp::AuthScope::kInference);
  EXPECT_EQ(llmp::mcp::ParseAuthScope("anonymous"), llmp::mcp::AuthScope::kAnonymous);
  EXPECT_EQ(llmp::mcp::ParseAuthScope(""), llmp::mcp::AuthScope::kAnonymous);
  EXPECT_EQ(llmp::mcp::ParseAuthScope("superuser"), llmp::mcp::AuthScope::kAnonymous);
}

TEST(McpArtifacts, BoundedTtlEvictionAndSlicing) {
  auto now = std::chrono::steady_clock::now();
  llmp::mcp::ArtifactStore store(
      llmp::mcp::ArtifactLimits{
          .max_total_bytes = 20,
          .max_entry_bytes = 12,
          .max_entries = 3,
          .ttl = std::chrono::seconds(10),
          .default_chunk_bytes = 4,
      },
      [&] { return now; });

  const std::vector<std::uint8_t> d1 = {1, 2, 3, 4, 5, 6, 7, 8};
  auto m1 = store.Put(d1, "image/png", "one.png");
  ASSERT_TRUE(m1.has_value()) << m1.error();
  EXPECT_TRUE(llmp::mcp::IsArtifactHandleRef(m1->handle));
  EXPECT_TRUE(llmp::mcp::IsArtifactHandleRef("llmp-artifact://" + m1->handle));
  EXPECT_FALSE(llmp::mcp::IsArtifactHandleRef("art_not_valid"));

  // Oversize entry rejected
  const std::vector<std::uint8_t> too_big(13, 0xAA);
  EXPECT_FALSE(store.Put(too_big, "application/octet-stream").has_value());

  // Bounded slicing
  auto s0 = store.GetSlice(m1->handle, 0, 100);  // capped at default_chunk_bytes=4
  ASSERT_TRUE(s0.has_value());
  EXPECT_EQ(s0->bytes.size(), 4U);
  EXPECT_TRUE(s0->has_more);
  EXPECT_EQ(s0->next_offset, 4U);

  auto s1 = store.GetSlice(m1->handle, 4, 4);
  ASSERT_TRUE(s1.has_value());
  EXPECT_EQ(s1->bytes.size(), 4U);
  EXPECT_FALSE(s1->has_more);

  // Byte-budget eviction (8 + 8 + 8 > 20 -> evicts oldest)
  auto m2 = store.Put(d1, "image/png", "two.png");
  auto m3 = store.Put(d1, "image/png", "three.png");
  ASSERT_TRUE(m2.has_value());
  ASSERT_TRUE(m3.has_value());
  EXPECT_FALSE(store.GetFull(m1->handle).has_value());
  EXPECT_TRUE(store.GetFull(m2->handle).has_value());
  EXPECT_TRUE(store.GetFull(m3->handle).has_value());
  EXPECT_GE(store.Stats().evicted_count, 1U);

  // ResolveMediaRef handles art_..., data:, and raw base64
  auto resolved = llmp::mcp::ResolveMediaRef(m2->handle, &store);
  ASSERT_TRUE(resolved.has_value());
  EXPECT_TRUE(resolved->from_handle);
  EXPECT_THAT(resolved->data_or_uri, HasSubstr("data:image/png;base64,"));

  // TTL expiry
  now += std::chrono::seconds(11);
  EXPECT_FALSE(store.GetFull(m2->handle).has_value());
  EXPECT_EQ(store.Stats().entry_count, 0U);
}

TEST(McpTools, InitializeInstructionsAndResources) {
  llmp::mcp::ArtifactStore artifacts;
  llmp::mcp::ConversationState convs;
  llmp::mcp::McpToolContext ctx;
  ctx.public_base_url = "https://spark.tail.ts.net";
  ctx.version = "0.1.0";
  ctx.session_id = "s1";
  ctx.auth_scope = llmp::mcp::AuthScope::kInference;
  ctx.artifacts = &artifacts;
  ctx.conversations = &convs;
  ctx.transport = [&](const llmp::mcp::UpstreamRequest& req)
      -> std::expected<llmp::mcp::UpstreamResponse, std::string> {
    if (req.path == "/v1/models") {
      return llmp::mcp::UpstreamResponse{
          .status = 200, .body = std::string(kSampleModelsJson), .headers = {}};
    }
    if (req.path == "/llmp/v1/status") {
      return llmp::mcp::UpstreamResponse{
          .status = 200, .body = R"({"resident_models":["gemma-4-e4b"]})", .headers = {}};
    }
    return std::unexpected("unexpected path: " + req.path);
  };

  auto init = llmp::mcp::HandleMcpMessage(
      R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}})",
      ctx);
  ASSERT_TRUE(init.has_value());
  auto doc = llmp::base::json::Parse(*init);
  ASSERT_TRUE(doc.has_value());
  const std::string_view instr = doc->root().find("result")->find("instructions")->string();
  EXPECT_THAT(instr, HasSubstr("5 installed model(s)"));
  EXPECT_THAT(instr, HasSubstr("conversation_id"));
  EXPECT_THAT(instr, HasSubstr("close_continuation"));
  EXPECT_THAT(instr, HasSubstr("decision"));
  EXPECT_THAT(instr, HasSubstr("embedding"));
  EXPECT_THAT(instr, Not(HasSubstr("remove_model")));

  auto res_list = llmp::mcp::HandleMcpMessage(
      R"({"jsonrpc":"2.0","id":2,"method":"resources/list"})", ctx);
  ASSERT_TRUE(res_list.has_value());
  EXPECT_THAT(*res_list, HasSubstr("llmp://models"));
  EXPECT_THAT(*res_list, HasSubstr("llmp://status"));
  EXPECT_THAT(*res_list, HasSubstr("llmp://guide"));

  auto guide = llmp::mcp::HandleMcpMessage(
      R"({"jsonrpc":"2.0","id":3,"method":"resources/read","params":{"uri":"llmp://guide"}})", ctx);
  ASSERT_TRUE(guide.has_value());
  EXPECT_THAT(*guide, HasSubstr("spark.tail.ts.net"));
  EXPECT_THAT(*guide, HasSubstr("Decision (SystemOne)"));

  auto status = llmp::mcp::HandleMcpMessage(
      R"({"jsonrpc":"2.0","id":4,"method":"resources/read","params":{"uri":"llmp://status"}})",
      ctx);
  ASSERT_TRUE(status.has_value());
  EXPECT_THAT(*status, HasSubstr("resident_models"));
}

TEST(McpTools, ToolsListAnnotationsAndAdminGating) {
  llmp::mcp::McpToolContext anon_ctx;
  anon_ctx.auth_scope = llmp::mcp::AuthScope::kAnonymous;
  llmp::mcp::McpToolContext inf_ctx;
  inf_ctx.auth_scope = llmp::mcp::AuthScope::kInference;
  bool delete_called = false;
  llmp::mcp::McpToolContext admin_ctx;
  admin_ctx.auth_scope = llmp::mcp::AuthScope::kAdmin;
  admin_ctx.transport = [&](const llmp::mcp::UpstreamRequest& req)
      -> std::expected<llmp::mcp::UpstreamResponse, std::string> {
    if (req.method == "DELETE" && req.path == "/llmp/v1/models/old-model") {
      delete_called = true;
      return llmp::mcp::UpstreamResponse{
          .status = 200, .body = R"({"deleted":true})", .headers = {}};
    }
    return std::unexpected("unexpected");
  };

  auto anon_list = llmp::mcp::HandleMcpMessage(
      R"({"jsonrpc":"2.0","id":1,"method":"tools/list"})", anon_ctx);
  auto inf_list = llmp::mcp::HandleMcpMessage(
      R"({"jsonrpc":"2.0","id":1,"method":"tools/list"})", inf_ctx);
  auto admin_list = llmp::mcp::HandleMcpMessage(
      R"({"jsonrpc":"2.0","id":1,"method":"tools/list"})", admin_ctx);

  ASSERT_TRUE(anon_list.has_value());
  ASSERT_TRUE(inf_list.has_value());
  ASSERT_TRUE(admin_list.has_value());

  EXPECT_THAT(*anon_list, Not(HasSubstr(R"("name":"remove_model")")));
  EXPECT_THAT(*inf_list, Not(HasSubstr(R"("name":"remove_model")")));
  EXPECT_THAT(*admin_list, HasSubstr(R"("name":"remove_model")"));
  EXPECT_THAT(*admin_list, HasSubstr(R"("readOnlyHint":true)"));
  EXPECT_THAT(*admin_list, HasSubstr(R"("destructiveHint":true)"));
  EXPECT_THAT(*admin_list, HasSubstr(R"("idempotentHint":true)"));

  // Non-admin calls are refused with -32602
  const std::string rm_req =
      R"({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"remove_model","arguments":{"model":"old-model"}}})";
  EXPECT_THAT(*llmp::mcp::HandleMcpMessage(rm_req, anon_ctx), HasSubstr(R"("code":-32602)"));
  EXPECT_THAT(*llmp::mcp::HandleMcpMessage(rm_req, inf_ctx), HasSubstr(R"("code":-32602)"));
  EXPECT_FALSE(delete_called);

  // Admin call succeeds
  auto rm_ok = llmp::mcp::HandleMcpMessage(rm_req, admin_ctx);
  ASSERT_TRUE(rm_ok.has_value());
  EXPECT_TRUE(delete_called);
  EXPECT_THAT(*rm_ok, HasSubstr(R"("isError":false)"));
}

TEST(McpTools, AskModelStatefulConversationAndCloseContinuation) {
  llmp::mcp::ArtifactStore artifacts;
  llmp::mcp::ConversationState convs;
  const std::vector<std::uint8_t> img = {0x89, 0x50, 0x4E, 0x47};
  auto art = artifacts.Put(img, "image/png", "cat.png");
  ASSERT_TRUE(art.has_value());

  int turn = 0;
  std::string last_body;
  std::string last_cont_sent;
  bool close_called = false;

  llmp::mcp::McpToolContext ctx;
  ctx.session_id = "sess-1";
  ctx.auth_scope = llmp::mcp::AuthScope::kInference;
  ctx.artifacts = &artifacts;
  ctx.conversations = &convs;
  ctx.transport = [&](const llmp::mcp::UpstreamRequest& req)
      -> std::expected<llmp::mcp::UpstreamResponse, std::string> {
    if (req.path == "/v1/chat/completions") {
      ++turn;
      last_body = req.body;
      last_cont_sent.clear();
      for (const auto& [k, v] : req.headers) {
        if (k == "llmp-continuation") last_cont_sent = v;
      }
      return llmp::mcp::UpstreamResponse{
          .status = 200,
          .body =
              R"({"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"{\"ok\":true}","reasoning_content":"thought"}}],"usage":{"prompt_tokens":10,"completion_tokens":4}})",
          .headers = {{"llmp-continuation", "cont_abc123"}},
      };
    }
    if (req.path == "/llmp/v1/continuations/close") {
      close_called = true;
      EXPECT_THAT(req.body, HasSubstr("cont_abc123"));
      return llmp::mcp::UpstreamResponse{
          .status = 200, .body = R"({"closed":true})", .headers = {}};
    }
    return std::unexpected("unexpected: " + req.path);
  };

  // Turn 1 with artifact handle + json_schema + reasoning_effort
  const std::string t1 = std::format(
      R"({{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"ask_model","arguments":{{"model":"gemma-4-e4b","conversation_id":"conv-1","system":"Be brief","reasoning_effort":"medium","json_schema":{{"type":"object"}},"messages":[{{"role":"user","content":[{{"type":"text","text":"See?"}},{{"type":"image","artifact":"{}"}}]}}]}}}}}})",
      art->handle);
  auto r1 = llmp::mcp::HandleMcpMessage(t1, ctx);
  ASSERT_TRUE(r1.has_value());
  EXPECT_THAT(*r1, HasSubstr(R"("isError":false)"));
  EXPECT_THAT(*r1, HasSubstr("thought"));
  EXPECT_THAT(*r1, HasSubstr("cont_abc123"));
  EXPECT_THAT(last_body, HasSubstr("data:image/png;base64,"));
  EXPECT_THAT(last_body, HasSubstr(R"("reasoning_effort":"medium")"));
  EXPECT_THAT(last_body, HasSubstr(R"("type":"json_schema")"));

  // Turn 2 reuses conversation_id and forwards llmp-continuation
  const std::string t2 =
      R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"ask_model","arguments":{"model":"gemma-4-e4b","conversation_id":"conv-1","prompt":"Follow up"}}})";
  auto r2 = llmp::mcp::HandleMcpMessage(t2, ctx);
  ASSERT_TRUE(r2.has_value());
  EXPECT_EQ(turn, 2);
  EXPECT_EQ(last_cont_sent, "cont_abc123");

  // Close continuation resolves handle from conversation_id
  const std::string close_req =
      R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"close_continuation","arguments":{"conversation_id":"conv-1"}}})";
  auto rc = llmp::mcp::HandleMcpMessage(close_req, ctx);
  ASSERT_TRUE(rc.has_value());
  EXPECT_TRUE(close_called);
}

TEST(McpTools, DecideEmbedLargeArtifactAndCancelVideo) {
  llmp::mcp::ArtifactStore artifacts;
  std::string captured_path;
  std::string captured_method;
  std::string captured_body;
  const std::vector<std::uint8_t> big_png(256, 0x42);

  llmp::mcp::McpToolContext ctx;
  ctx.auth_scope = llmp::mcp::AuthScope::kInference;
  ctx.artifacts = &artifacts;
  ctx.inline_media_max_bytes = 64;  // force handle-only response
  ctx.transport = [&](const llmp::mcp::UpstreamRequest& req)
      -> std::expected<llmp::mcp::UpstreamResponse, std::string> {
    captured_method = req.method;
    captured_path = req.path;
    captured_body = req.body;
    if (req.path == "/v1/systemone") {
      return llmp::mcp::UpstreamResponse{
          .status = 200, .body = R"({"answers":["yes"]})", .headers = {}};
    }
    if (req.path == "/v1/embeddings") {
      return llmp::mcp::UpstreamResponse{
          .status = 200, .body = R"({"data":[{"embedding":[0.1,0.2]}]})", .headers = {}};
    }
    if (req.path == "/v1/images/generations") {
      const std::string b64 = llmp::base::Base64Encode(big_png);
      return llmp::mcp::UpstreamResponse{
          .status = 200,
          .body = std::format(R"({{"data":[{{"b64_json":"{}"}}]}})", b64),
          .headers = {}};
    }
    if (req.method == "DELETE" && req.path == "/v1/videos/vid_99") {
      return llmp::mcp::UpstreamResponse{
          .status = 200, .body = R"({"status":"cancelled"})", .headers = {}};
    }
    return std::unexpected("unexpected: " + req.path);
  };

  auto dec = llmp::mcp::HandleMcpMessage(
      R"({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"decide","arguments":{"model":"nemotron-decision-8b","state":"ok","questions":["proceed?"],"decision_attention_layout":"packed"}}})",
      ctx);
  ASSERT_TRUE(dec.has_value());
  EXPECT_EQ(captured_path, "/v1/systemone");
  EXPECT_THAT(captured_body, HasSubstr(R"("decision_attention_layout":"packed")"));

  auto emb = llmp::mcp::HandleMcpMessage(
      R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"embed","arguments":{"model":"embedding-gemma-2","input":["hello"]}}})",
      ctx);
  ASSERT_TRUE(emb.has_value());
  EXPECT_EQ(captured_path, "/v1/embeddings");

  auto img = llmp::mcp::HandleMcpMessage(
      R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"generate_image","arguments":{"prompt":"big"}}})",
      ctx);
  ASSERT_TRUE(img.has_value());
  // Large payload should NOT be echoed inline as type:image
  EXPECT_THAT(*img, Not(HasSubstr(R"("type":"image")")));
  EXPECT_THAT(*img, HasSubstr("artifact_handle"));

  auto cancel = llmp::mcp::HandleMcpMessage(
      R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"cancel_video","arguments":{"id":"vid_99"}}})",
      ctx);
  ASSERT_TRUE(cancel.has_value());
  EXPECT_EQ(captured_method, "DELETE");
  EXPECT_THAT(*cancel, HasSubstr("cancelled"));
}

TEST(McpServer, LoopbackStreamableHttpHeadersSseAndSessionDelete) {
  std::string seen_auth;
  std::string seen_xkey;
  bool seen_close = false;

  llmp::mcp::McpServerOptions server_opts;
  server_opts.listen_host = "127.0.0.1";
  server_opts.listen_port = 0;
  server_opts.upstream_url = "http://127.0.0.1:8114";
  server_opts.public_base_url = "https://spark.ts.net";
  server_opts.transport = [&](const llmp::mcp::UpstreamRequest& req)
      -> std::expected<llmp::mcp::UpstreamResponse, std::string> {
    for (const auto& [k, v] : req.headers) {
      if (k == "Authorization") seen_auth = v;
      if (k == "X-Api-Key") seen_xkey = v;
    }
    if (req.path == "/v1/models") {
      return llmp::mcp::UpstreamResponse{
          .status = 200, .body = std::string(kSampleModelsJson), .headers = {}};
    }
    if (req.path == "/v1/chat/completions") {
      if (req.stream_sse && req.on_sse_line) {
        req.on_sse_line(R"({"choices":[{"delta":{"content":"hi "}}]})");
        req.on_sse_line(R"({"choices":[{"delta":{"content":"there"},"finish_reason":"stop"}]})");
        req.on_sse_line("[DONE]");
      }
      return llmp::mcp::UpstreamResponse{
          .status = 200,
          .body = "",
          .headers = {{"llmp-continuation", "cont_sse_1"}},
      };
    }
    if (req.path == "/llmp/v1/continuations/close") {
      seen_close = true;
      return llmp::mcp::UpstreamResponse{
          .status = 200, .body = R"({"closed":true})", .headers = {}};
    }
    return std::unexpected("unexpected: " + req.path);
  };
  llmp::mcp::McpServer server(std::move(server_opts));
  ASSERT_TRUE(server.Start().has_value());
  const std::uint16_t port = server.bound_port();
  ASSERT_GT(port, 0);

  // Healthz
  const std::string hz = RawHttpExchange(
      port, "GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
  EXPECT_THAT(hz, HasSubstr("200 OK"));

  // Initialize captures Mcp-Session-Id & forwards Authorization + X-Api-Key
  const std::string init_body = R"({"jsonrpc":"2.0","id":1,"method":"initialize"})";
  const std::string init_resp = RawHttpExchange(
      port, std::format("POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                        "Content-Type: application/json\r\n"
                        "Authorization: Bearer tok_test\r\n"
                        "X-Api-Key: xk_test\r\n"
                        "X-Llmp-Auth-Scope: inference\r\n"
                        "Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                        init_body.size(), init_body));
  EXPECT_THAT(init_resp, HasSubstr("Mcp-Session-Id: mcp_"));
  EXPECT_EQ(seen_auth, "Bearer tok_test");
  EXPECT_EQ(seen_xkey, "xk_test");

  const std::size_t sid_pos = init_resp.find("Mcp-Session-Id: ");
  ASSERT_NE(sid_pos, std::string::npos);
  const std::size_t sid_end = init_resp.find("\r\n", sid_pos);
  const std::string sid = init_resp.substr(sid_pos + 16, sid_end - (sid_pos + 16));

  // SSE streaming ask_model with progressToken
  const std::string ask_body =
      R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"ask_model","_meta":{"progressToken":"p1"},"arguments":{"model":"gemma-4-e4b","conversation_id":"c1","prompt":"hello"}}})";
  const std::string sse_resp = RawHttpExchange(
      port, std::format("POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                        "Content-Type: application/json\r\n"
                        "Accept: text/event-stream\r\n"
                        "Mcp-Session-Id: {}\r\n"
                        "X-Llmp-Auth-Scope: inference\r\n"
                        "Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                        sid, ask_body.size(), ask_body));
  EXPECT_THAT(sse_resp, HasSubstr("Content-Type: text/event-stream"));
  EXPECT_THAT(sse_resp, HasSubstr("notifications/progress"));
  EXPECT_THAT(sse_resp, HasSubstr("hi there"));

  // DELETE /mcp closes session and releases continuation handle
  const std::string del_resp = RawHttpExchange(
      port, std::format("DELETE /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                        "Mcp-Session-Id: {}\r\nConnection: close\r\n\r\n",
                        sid));
  EXPECT_THAT(del_resp, HasSubstr("204 No Content"));
  EXPECT_TRUE(seen_close);

  server.Stop();
}

TEST(ClientDocs, SnippetsSkillDocAndZeroSecretGuarantee) {
  llmp::mcp::ClientSnippetOptions opts{
      .base_url = "https://spark.example.ts.net:8443/",
      .default_model = "gemma-4-e4b",
      .chat_models = {"gemma-4-e4b", "qwen3"},
      .auth_required = true,
      .auth_env_var = "LLMP_API_KEY",
      .mcp_server_name = "llmp",
  };

  for (std::string_view client : llmp::mcp::SupportedSnippetClients()) {
    auto snip = llmp::mcp::GenerateClientSnippet(client, opts);
    ASSERT_TRUE(snip.has_value()) << client << ": " << snip.error();
    EXPECT_THAT(snip->mcp_url, HasSubstr("https://spark.example.ts.net:8443/mcp"));
    EXPECT_FALSE(snip->cli_commands.empty());
    EXPECT_THAT(snip->ToJson(), Not(HasSubstr("sk-")));
  }

  auto cc = llmp::mcp::GenerateClientSnippet("claude-code", opts);
  ASSERT_TRUE(cc.has_value());
  EXPECT_THAT(cc->cli_commands[0], HasSubstr("claude mcp add --transport http"));
  EXPECT_THAT(cc->config_content, HasSubstr("CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY"));
  EXPECT_THAT(cc->config_content, HasSubstr("CLAUDE_CODE_GATEWAY_HINT_HEADERS"));
  EXPECT_THAT(cc->config_content, HasSubstr("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"));
  EXPECT_THAT(cc->config_content, HasSubstr("ANTHROPIC_DEFAULT_HAIKU_MODEL"));
  EXPECT_THAT(cc->config_content, HasSubstr("claude-local-gemma-4-e4b"));

  auto agy = llmp::mcp::GenerateClientSnippet("antigravity", opts);
  ASSERT_TRUE(agy.has_value());
  EXPECT_THAT(agy->sdk_snippet, HasSubstr("LocalOpenAIAgentConfig"));
  EXPECT_THAT(agy->config_path, HasSubstr("mcp_config.json"));

  auto all_skills = llmp::mcp::GenerateSkillInstallCommands("all", opts);
  ASSERT_TRUE(all_skills.has_value());
  EXPECT_EQ(all_skills->size(), 7U);
  for (const auto& t : *all_skills) {
    EXPECT_THAT(t.posix_command, HasSubstr("curl -fsSL"));
    EXPECT_THAT(t.posix_command, HasSubstr("$LLMP_API_KEY"));
    EXPECT_THAT(t.powershell_command, HasSubstr("Invoke-WebRequest"));
    EXPECT_THAT(t.powershell_command, HasSubstr("$env:LLMP_API_KEY"));
  }

  llmp::mcp::SkillDocOptions sdoc_opts;
  sdoc_opts.base_url = "https://spark.example.ts.net:8443";
  sdoc_opts.version = "0.1.0";
  sdoc_opts.auth_required = true;
  sdoc_opts.auth_env_var = "LLMP_API_KEY";
  sdoc_opts.has_mcp = true;
  sdoc_opts.models = {{.id = "gemma-4-e4b",
                       .modalities = {"chat", "vision"},
                       .context_window = 131072,
                       .reasoning = true,
                       .voices = {}}};
  const std::string md = llmp::mcp::GenerateSkillMarkdown(sdoc_opts);
  EXPECT_THAT(md, HasSubstr("name: llmpalooza"));
  EXPECT_THAT(md, HasSubstr("/v1/chat/completions"));
  EXPECT_THAT(md, HasSubstr("/v1/systemone"));
  EXPECT_THAT(md, HasSubstr("/v1/embeddings"));
  EXPECT_THAT(md, HasSubstr("/llmp/v1/continuations/close"));
  EXPECT_THAT(md, HasSubstr("$LLMP_API_KEY"));
}

TEST(McpServer, TrimOwsStripsCrlfAndSpaces) {
  EXPECT_EQ(llmp::mcp::TrimOws("  cont_123\r\n"), "cont_123");
  EXPECT_EQ(llmp::mcp::TrimOws("\t value \n"), "value");
  EXPECT_EQ(llmp::mcp::TrimOws("\r\n\t "), "");
}

TEST(McpServer, RejectsNonLoopbackListenAddress) {
  EXPECT_TRUE(llmp::mcp::ParseListenAddress("127.0.0.1:8116").has_value());
  EXPECT_TRUE(llmp::mcp::ParseListenAddress("[::1]:8116").has_value());
  EXPECT_TRUE(llmp::mcp::ParseListenAddress("localhost:8116").has_value());
  EXPECT_FALSE(llmp::mcp::ParseListenAddress("0.0.0.0:8116").has_value());
  EXPECT_FALSE(llmp::mcp::ParseListenAddress("[::]:8116").has_value());
  EXPECT_FALSE(llmp::mcp::ParseListenAddress("192.168.1.5:8116").has_value());
}

TEST(McpServer, ChunkedOverflowUnknownSessionAndControlChars) {
  llmp::mcp::McpServerOptions server_opts;
  server_opts.listen_host = "127.0.0.1";
  server_opts.listen_port = 0;
  server_opts.upstream_url = "http://127.0.0.1:8114";
  int turn = 0;
  std::string last_cont_header;
  server_opts.transport = [&](const llmp::mcp::UpstreamRequest& req)
      -> std::expected<llmp::mcp::UpstreamResponse, std::string> {
    if (req.path == "/v1/chat/completions") {
      ++turn;
      last_cont_header.clear();
      for (const auto& [k, v] : req.headers) {
        if (k == "llmp-continuation") last_cont_header = v;
      }
      return llmp::mcp::UpstreamResponse{
          .status = 200,
          .body = R"({"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"ok"}}]})",
          .headers = {{"llmp-continuation", std::format("cont_{}", turn)}},
      };
    }
    return llmp::mcp::UpstreamResponse{.status = 200, .body = "{}", .headers = {}};
  };

  llmp::mcp::McpServer server(std::move(server_opts));
  ASSERT_TRUE(server.Start().has_value());
  const std::uint16_t port = server.bound_port();
  ASSERT_GT(port, 0);

  // Crafted chunk size that would overflow (csz + 2) if unchecked.
  const std::string overflow_resp = RawHttpExchange(
      port,
      "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n"
      "Transfer-Encoding: chunked\r\n"
      "Connection: close\r\n\r\n"
      "ffffffffffffffff\r\n{}\r\n0\r\n\r\n");
  EXPECT_THAT(overflow_resp, HasSubstr("413"));

  // Unknown Mcp-Session-Id on non-initialize POST returns 404.
  const std::string ping_body = R"({"jsonrpc":"2.0","id":1,"method":"ping"})";
  const std::string unknown_resp = RawHttpExchange(
      port,
      std::format("POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                  "Content-Type: application/json\r\n"
                  "Mcp-Session-Id: mcp_does_not_exist\r\n"
                  "Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                  ping_body.size(), ping_body));
  EXPECT_THAT(unknown_resp, HasSubstr("404 Not Found"));

  // Control characters in Mcp-Session-Id rejected with 400.
  const std::string bad_sid_resp = RawHttpExchange(
      port,
      std::format("POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                  "Content-Type: application/json\r\n"
                  "Mcp-Session-Id: mcp_bad\x01id\r\n"
                  "Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                  ping_body.size(), ping_body));
  EXPECT_THAT(bad_sid_resp, HasSubstr("400 Bad Request"));

  // Sessionless requests do not share conversation state via an empty session id.
  const std::string ask_body =
      R"({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"ask_model","arguments":{"model":"m1","conversation_id":"shared","prompt":"hi"}}})";
  const std::string req_raw =
      std::format("POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                  "Content-Type: application/json\r\n"
                  "Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                  ask_body.size(), ask_body);
  (void)RawHttpExchange(port, req_raw);
  EXPECT_EQ(last_cont_header, "");
  (void)RawHttpExchange(port, req_raw);
  EXPECT_EQ(last_cont_header, "");
  EXPECT_EQ(turn, 2);

  server.Stop();
}

TEST(McpTools, WarmModelSendsConversationHandle) {
  std::string captured_body;
  llmp::mcp::McpToolContext ctx;
  ctx.auth_scope = llmp::mcp::AuthScope::kInference;
  ctx.transport = [&](const llmp::mcp::UpstreamRequest& req)
      -> std::expected<llmp::mcp::UpstreamResponse, std::string> {
    if (req.path == "/llmp/v1/warm") {
      captured_body = req.body;
      return llmp::mcp::UpstreamResponse{
          .status = 202, .body = R"({"job_id":"w1"})", .headers = {}};
    }
    return std::unexpected("unexpected: " + req.path);
  };

  auto r1 = llmp::mcp::HandleMcpMessage(
      R"({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"warm_model","arguments":{"model":"gemma-4-e4b","handle":"cont_legacy"}}})",
      ctx);
  ASSERT_TRUE(r1.has_value());
  EXPECT_THAT(captured_body, HasSubstr(R"("conversation_handle":"cont_legacy")"));
  EXPECT_THAT(captured_body, Not(HasSubstr(R"("handle":)")));

  auto r2 = llmp::mcp::HandleMcpMessage(
      R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"warm_model","arguments":{"model":"gemma-4-e4b","conversation_handle":"cont_new"}}})",
      ctx);
  ASSERT_TRUE(r2.has_value());
  EXPECT_THAT(captured_body, HasSubstr(R"("conversation_handle":"cont_new")"));
}

TEST(McpTools, StreamingAskModelAccumulatesToolCallsAndPropagatesErrors) {
  llmp::mcp::McpToolContext tc_ctx;
  tc_ctx.auth_scope = llmp::mcp::AuthScope::kInference;
  tc_ctx.progress = [](double, std::optional<double>, std::string_view) {};
  tc_ctx.transport = [](const llmp::mcp::UpstreamRequest& req)
      -> std::expected<llmp::mcp::UpstreamResponse, std::string> {
    if (req.stream_sse && req.on_sse_line) {
      req.on_sse_line(
          R"({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_time","arguments":"{\"tz\":"}}]}}]})");
      req.on_sse_line(
          R"({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"UTC\"}"}}]},"finish_reason":"tool_calls"}]})");
      req.on_sse_line("[DONE]");
    }
    return llmp::mcp::UpstreamResponse{.status = 200, .body = "", .headers = {}};
  };

  auto tc_resp = llmp::mcp::HandleMcpMessage(
      R"({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"ask_model","arguments":{"model":"m1","prompt":"time?"}}})",
      tc_ctx);
  ASSERT_TRUE(tc_resp.has_value());
  auto tc_doc = llmp::base::json::Parse(*tc_resp);
  ASSERT_TRUE(tc_doc.has_value()) << *tc_resp;
  EXPECT_THAT(*tc_resp, HasSubstr(R"("isError":false)"));
  EXPECT_THAT(*tc_resp, HasSubstr("call_1"));
  EXPECT_THAT(*tc_resp, HasSubstr("get_time"));
  EXPECT_THAT(*tc_resp, HasSubstr(R"(\"UTC\")"));
  EXPECT_THAT(*tc_resp, HasSubstr(R"("finish_reason":"tool_calls")"));

  llmp::mcp::McpToolContext err_ctx;
  err_ctx.auth_scope = llmp::mcp::AuthScope::kInference;
  err_ctx.progress = [](double, std::optional<double>, std::string_view) {};
  err_ctx.transport = [](const llmp::mcp::UpstreamRequest& req)
      -> std::expected<llmp::mcp::UpstreamResponse, std::string> {
    if (req.stream_sse && req.on_sse_line) {
      req.on_sse_line(R"({"choices":[{"delta":{"content":"partial"}}]})");
      req.on_sse_line(R"({"error":{"message":"context overflow","code":"context_length"}})");
    }
    return llmp::mcp::UpstreamResponse{.status = 200, .body = "", .headers = {}};
  };

  auto err_resp = llmp::mcp::HandleMcpMessage(
      R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"ask_model","arguments":{"model":"m1","prompt":"hi"}}})",
      err_ctx);
  ASSERT_TRUE(err_resp.has_value());
  EXPECT_THAT(*err_resp, HasSubstr(R"("isError":true)"));
  EXPECT_THAT(*err_resp, HasSubstr("context overflow"));
}

TEST(McpTools, TranscribeAudioEscapesPlainTextFormats) {
  llmp::mcp::McpToolContext ctx;
  ctx.auth_scope = llmp::mcp::AuthScope::kInference;
  ctx.transport = [](const llmp::mcp::UpstreamRequest&)
      -> std::expected<llmp::mcp::UpstreamResponse, std::string> {
    return llmp::mcp::UpstreamResponse{
        .status = 200,
        .body = "1\n00:00:00,000 --> 00:00:01,000\nHello \"world\"\n",
        .headers = {},
    };
  };

  auto resp = llmp::mcp::HandleMcpMessage(
      R"({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"transcribe_audio","arguments":{"file":"AAAA","response_format":"srt"}}})",
      ctx);
  ASSERT_TRUE(resp.has_value());
  auto doc = llmp::base::json::Parse(*resp);
  ASSERT_TRUE(doc.has_value()) << "invalid JSON: " << *resp;
  auto sc = doc->root().find("result")->find("structuredContent");
  ASSERT_TRUE(sc.has_value() && sc->is_object());
  ASSERT_TRUE(sc->find("text").has_value());
  EXPECT_THAT(sc->find("text")->string(), HasSubstr("Hello \"world\""));
}

}  // namespace
