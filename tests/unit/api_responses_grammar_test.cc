// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <arpa/inet.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "base/json.h"
#include "base/surface_versions.h"
#include "chat/media_intake.h"
#include "grammar/compiler.h"
#include "grammar/matcher.h"
#include "grammar/tokenizer_adapter.h"
#include "runtime/api.h"
#include "runtime/api_responses.h"
#include "runtime/api_server.h"
#include "runtime/grammar_constraint.h"
#include "runtime/reasoning_sig.h"
#include "runtime/stream_encoder.h"

namespace llmp::runtime {
namespace {

using ::testing::HasSubstr;
using ::testing::Not;
namespace json = base::json;

// Minimal valid 1x1 PNG encoded as base64 data URI.
constexpr std::string_view kTinyPngDataUri =
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

// ---------------------------------------------------------------------------
// 1. OpenAI Responses API Parsing & Stateless Validation (D-047)
// ---------------------------------------------------------------------------

TEST(ResponsesApi, StatelessValidationRejectsStoreAndContinuations) {
  // store: true -> 400
  auto r_store_true = api::ParseResponsesRequest(R"({
    "model": "m", "input": "hello", "store": true
  })");
  ASSERT_FALSE(r_store_true.has_value());
  EXPECT_EQ(r_store_true.error().status, 400);
  EXPECT_EQ(r_store_true.error().param, "store");

  // non-boolean store -> 400
  auto r_store_str = api::ParseResponsesRequest(R"({
    "model": "m", "input": "hello", "store": "false"
  })");
  ASSERT_FALSE(r_store_str.has_value());
  EXPECT_EQ(r_store_str.error().status, 400);
  EXPECT_EQ(r_store_str.error().param, "store");

  // previous_response_id -> 400
  auto r_prev = api::ParseResponsesRequest(R"({
    "model": "m", "input": "hello", "previous_response_id": "resp_123"
  })");
  ASSERT_FALSE(r_prev.has_value());
  EXPECT_EQ(r_prev.error().status, 400);
  EXPECT_EQ(r_prev.error().param, "previous_response_id");

  // conversation -> 400
  auto r_conv = api::ParseResponsesRequest(R"({
    "model": "m", "input": "hello", "conversation": "conv_456"
  })");
  ASSERT_FALSE(r_conv.has_value());
  EXPECT_EQ(r_conv.error().status, 400);
  EXPECT_EQ(r_conv.error().param, "conversation");

  // store: false or omitted -> OK
  auto r_ok_false = api::ParseResponsesRequest(R"({
    "model": "m", "input": "hello", "store": false
  })");
  ASSERT_TRUE(r_ok_false.has_value()) << r_ok_false.error().message;
  EXPECT_EQ(r_ok_false->model, "m");

  auto r_ok_omitted = api::ParseResponsesRequest(R"({
    "model": "m", "input": "hello"
  })");
  ASSERT_TRUE(r_ok_omitted.has_value()) << r_ok_omitted.error().message;
}

TEST(ResponsesApi, ToolImagesRemainAdjacentToResultsAndKeepTheirFitOnReplay) {
  const auto body = [](std::string_view image, std::string_view tail) {
    return std::format(
        R"({{"model":"m","input":[{{"role":"user","content":"look"}},{{"type":"function_call","call_id":"a","name":"read","arguments":"{{}}"}},{{"type":"function_call","call_id":"b","name":"read","arguments":"{{}}"}},{{"type":"function_call_output","call_id":"a","output":[{{"type":"input_text","text":"caption"}},{}]}},{{"type":"function_call_output","call_id":"b","output":"ok"}}{}]}})",
        image, tail);
  };
  const auto image = std::format(
      R"({{"type":"input_image","image_url":{{"url":"{}","detail":"high"}}}})", kTinyPngDataUri);
  chat::ValidatedMediaItem first;
  for (auto tail :
       {"", R"(,{"role":"assistant","content":"seen"},{"role":"user","content":"again"})"}) {
    auto parsed = api::ParseResponsesRequest(body(image, tail));
    ASSERT_TRUE(parsed) << parsed.error().message;
    ASSERT_GE(parsed->messages.size(), 5U);
    EXPECT_EQ(parsed->messages[2].role, api::Role::kTool);
    EXPECT_EQ(parsed->messages[3].role, api::Role::kTool);
    EXPECT_EQ(parsed->messages[4].role, api::Role::kUser);
    ASSERT_NE(parsed->messages[4].content.parts(), nullptr);
    EXPECT_EQ(std::get<chat::ImagePart>(parsed->messages[4].content.parts()->at(0)).detail,
              chat::ImageDetail::kHigh);
    chat::Conversation c;
    for (const auto& m : parsed->messages) {
      const auto role = m.role == api::Role::kUser        ? chat::Role::kUser
                        : m.role == api::Role::kAssistant ? chat::Role::kAssistant
                                                          : chat::Role::kTool;
      c.messages.push_back({role, m.content, m.reasoning, {}});
    }
    auto bounds = chat::DeriveMediaIntakeBounds(1ULL << 30, 8192);
    auto items = chat::InspectAndValidateChatMedia(c, bounds);
    ASSERT_TRUE(items) << items.error();
    ASSERT_EQ(items->size(), 1U);
    if (*tail == 0) {
      first = items->front();
      EXPECT_TRUE(first.latest_turn);
    } else {
      EXPECT_FALSE(items->front().latest_turn);
      EXPECT_EQ(items->front().context,
                chat::FitMemoKey(first.context, chat::ReplyDigest{}.Text("seen").Finish(),
                                 first.ordinal, first.digest));
    }
    bounds.max_image_bytes = 1;
    EXPECT_FALSE(chat::InspectAndValidateChatMedia(c, bounds));
  }
  for (auto invalid : {R"({"type":"input_image","image_url":"https://example.org/i.png"})",
                       R"({"type":"input_image","image_url":"data:image/png;base64,!!!"})",
                       R"({"type":"input_image","detail":"bad","image_url":"AA=="})",
                       R"({"type":"input_image","text":"ignored"})"}) {
    auto bad = api::ParseResponsesRequest(body(invalid, ""));
    ASSERT_FALSE(bad);
    EXPECT_EQ(bad.error().status, 400);
  }
}

TEST(ResponsesApi, ParsesInstructionsToolsImagesAndFunctionHistory) {
  const std::string body = std::format(R"({{
    "model": "alpha",
    "instructions": "Be concise.",
    "input": [
      {{
        "type": "message",
        "role": "user",
        "content": [
          {{"type": "input_text", "text": "What is in this image?"}},
          {{"type": "input_image", "image_url": "{}", "detail": "low"}}
        ]
      }},
      {{
        "type": "function_call",
        "call_id": "call_weather_1",
        "name": "get_weather",
        "arguments": "{{\"city\":\"Paris\"}}"
      }},
      {{
        "type": "function_call_output",
        "call_id": "call_weather_1",
        "output": "Sunny, 22C"
      }}
    ],
    "tools": [
      {{
        "type": "function",
        "name": "get_weather",
        "description": "Lookup weather",
        "strict": true,
        "parameters": {{
          "type": "object",
          "properties": {{"city": {{"type": "string"}}}},
          "required": ["city"],
          "additionalProperties": false
        }}
      }}
    ],
    "tool_choice": {{"type": "function", "name": "get_weather"}},
    "parallel_tool_calls": false,
    "max_output_tokens": 256,
    "temperature": 0.25,
    "top_p": 0.9,
    "reasoning": {{"effort": "high", "summary": "concise"}},
    "metadata": {{"trace": "ok"}},
    "stream": true
  }})",
                                       kTinyPngDataUri);

  auto req = api::ParseResponsesRequest(body);
  ASSERT_TRUE(req.has_value()) << req.error().message;
  EXPECT_EQ(req->model, "alpha");
  EXPECT_EQ(req->max_tokens, std::optional<std::uint32_t>(256U));
  EXPECT_DOUBLE_EQ(req->temperature, 0.25);
  EXPECT_DOUBLE_EQ(req->top_p, 0.9);
  EXPECT_TRUE(req->stream);
  EXPECT_EQ(req->reasoning_effort, std::optional<std::string>("high"));
  EXPECT_EQ(req->reasoning_summary, std::optional<std::string>("concise"));
  ASSERT_EQ(req->messages.size(), 4U);  // system + user + assistant(call) + tool(output)
  EXPECT_EQ(req->messages[0].role, api::Role::kSystem);
  EXPECT_EQ(req->messages[1].role, api::Role::kUser);
  EXPECT_EQ(req->messages[2].role, api::Role::kAssistant);
  EXPECT_EQ(req->messages[3].role, api::Role::kTool);
  ASSERT_NE(req->tools, nullptr);
  EXPECT_EQ(req->tools->request.size(), 1U);
  EXPECT_TRUE(req->tools->request.TemplateTools()[0].find("function")->find("strict")->boolean());
  EXPECT_EQ(req->tools->request.choice().kind, chat::ToolChoiceKind::kNamed);
  EXPECT_EQ(req->tools->request.choice().name, "get_weather");
  EXPECT_FALSE(req->tools->request.parallel());
}

TEST(ResponsesApi, SerializesJsonWithDistinctItemAndCallIdsAndUsage) {
  const std::string conv_scope = api::MakeConversationScope("alpha");
  const std::string sig = api::SignReasoningBlock(
      api::ReasoningSigContext{.principal_scope = {}, .conversation_scope = conv_scope},
      "checking weather");
  const std::vector<chat::ToolUsePart> calls = {
      {.id = "call_1", .name = "get_weather", .input_json = R"({"city":"Paris"})"}};
  const api::Usage usage{.prompt_tokens = 20,
                         .completion_tokens = 12,
                         .cached_tokens = 5,
                         .cache_write_tokens = 15,
                         .reasoning_tokens = 4};
  const std::string json_str =
      api::ResponsesJson("resp_42", 1700000000, "alpha", "Checking...", "checking weather",
                         api::Finish::kToolCalls, usage, calls, sig);
  auto doc = json::Parse(json_str);
  ASSERT_TRUE(doc.has_value()) << json_str;
  const json::Value root = doc->root();
  EXPECT_EQ(root.find("id")->string(), "resp_42");
  EXPECT_EQ(root.find("object")->string(), "response");
  EXPECT_EQ(root.find("status")->string(), "completed");
  const json::Value output = *root.find("output");
  ASSERT_EQ(output.size(), 3U);
  EXPECT_EQ(output.at(0).find("type")->string(), "reasoning");
  EXPECT_EQ(output.at(0).find("signature")->string(), sig);
  EXPECT_EQ(output.at(1).find("type")->string(), "message");
  EXPECT_EQ(output.at(2).find("type")->string(), "function_call");
  EXPECT_EQ(output.at(2).find("call_id")->string(), "call_1");
  // Item id must be distinct from call_id (docs/client-api-baseline.md).
  EXPECT_NE(output.at(2).find("id")->string(), output.at(2).find("call_id")->string());
  // Usage breakdown
  const json::Value u = *root.find("usage");
  EXPECT_EQ(u.find("input_tokens")->int64(), 20);
  EXPECT_EQ(u.find("output_tokens")->int64(), 12);
  EXPECT_EQ(u.find("input_tokens_details")->find("cached_tokens")->int64(), 5);
  EXPECT_EQ(u.find("output_tokens_details")->find("reasoning_tokens")->int64(), 4);
  // OpenRouter-compatible reasoning_details
  const json::Value rd = *root.find("reasoning_details");
  ASSERT_EQ(rd.size(), 1U);
  EXPECT_EQ(rd.at(0).find("type")->string(), "reasoning.text");
  EXPECT_EQ(rd.at(0).find("format")->string(), "unknown");
  EXPECT_EQ(rd.at(0).find("signature")->string(), sig);
}

TEST(ResponsesApi, StreamsFullSseLifecycleAndFailEvent) {
  api::StreamEncoder enc(api::StreamRoute::kResponses);
  std::vector<std::string> events;
  const api::StreamEncoder::Sink sink = [&](std::string_view ev) { events.emplace_back(ev); };
  const api::StreamIdentity id{.id = "resp_stream_1", .model = "alpha", .created = 1700000001};
  const api::Usage usage{
      .prompt_tokens = 10, .completion_tokens = 8, .cached_tokens = 2, .reasoning_tokens = 3};

  ASSERT_TRUE(enc.Start(id, std::nullopt, sink));
  ASSERT_TRUE(enc.Text(id, api::StreamText::kReasoning, "think ", sink));
  ASSERT_TRUE(enc.Text(id, api::StreamText::kReasoning, "deeply", sink));
  ASSERT_TRUE(enc.Text(id, api::StreamText::kContent, "Hello ", sink));
  ASSERT_TRUE(enc.Text(id, api::StreamText::kContent, "world", sink));
  ASSERT_TRUE(enc.ToolStart(id, "call_abc", "lookup", sink));
  ASSERT_TRUE(enc.ToolInput(id, R"({"q":)", sink));
  ASSERT_TRUE(enc.ToolInput(id, R"("hi"})", sink));
  ASSERT_TRUE(enc.ToolEnd(sink));
  ASSERT_TRUE(enc.End(id, api::StreamStop::kToolUse, usage, false, sink));

  std::string joined;
  for (const auto& ev : events) joined += ev;
  EXPECT_THAT(joined, HasSubstr("event: response.created\n"));
  EXPECT_THAT(joined, HasSubstr("event: response.in_progress\n"));
  EXPECT_THAT(joined, HasSubstr("event: response.output_item.added\n"));
  EXPECT_THAT(joined, HasSubstr("event: response.content_part.added\n"));
  EXPECT_THAT(joined, HasSubstr("event: response.reasoning_summary_text.delta\n"));
  EXPECT_THAT(joined, HasSubstr("event: response.reasoning_summary_text.done\n"));
  EXPECT_THAT(joined, HasSubstr("event: response.output_text.delta\n"));
  EXPECT_THAT(joined, HasSubstr("event: response.output_text.done\n"));
  EXPECT_THAT(joined, HasSubstr("event: response.function_call_arguments.delta\n"));
  EXPECT_THAT(joined, HasSubstr("event: response.function_call_arguments.done\n"));
  EXPECT_THAT(joined, HasSubstr("event: response.content_part.done\n"));
  EXPECT_THAT(joined, HasSubstr("event: response.output_item.done\n"));
  EXPECT_THAT(joined, HasSubstr("event: response.completed\n"));
  // Responses SSE must NOT terminate with Chat Completions' [DONE].
  EXPECT_THAT(joined, Not(HasSubstr("data: [DONE]")));

  // Incomplete status on kLength
  api::StreamEncoder inc(api::StreamRoute::kResponses);
  std::string inc_out;
  const api::StreamEncoder::Sink inc_sink = [&](std::string_view ev) { inc_out += ev; };
  ASSERT_TRUE(inc.Start(id, std::nullopt, inc_sink));
  ASSERT_TRUE(inc.Text(id, api::StreamText::kContent, "cut", inc_sink));
  ASSERT_TRUE(inc.End(id, api::StreamStop::kLength, usage, false, inc_sink));
  EXPECT_THAT(inc_out, HasSubstr("event: response.incomplete\n"));
  EXPECT_THAT(inc_out, HasSubstr(R"("reason":"max_output_tokens")"));

  // Failed status on Fail()
  api::StreamEncoder failed(api::StreamRoute::kResponses);
  std::string fail_out;
  const api::StreamEncoder::Sink fail_sink = [&](std::string_view ev) { fail_out += ev; };
  ASSERT_TRUE(failed.Start(id, std::nullopt, fail_sink));
  failed.Fail(
      api::Error{
          .status = 500, .type = "server_error", .message = "boom", .param = {}, .code = "boom"},
      fail_sink);
  EXPECT_THAT(fail_out, HasSubstr("event: response.failed\n"));
  EXPECT_THAT(fail_out, HasSubstr(R"("status":"failed")"));
}

// ---------------------------------------------------------------------------
// 2. Protocol Reasoning Completeness & Signed Thinking Blocks (D-043/D-046/D-047)
// ---------------------------------------------------------------------------

TEST(ReasoningSignature, SignsAndVerifiesWithScopeBinding) {
  const std::string scope_a = api::MakeConversationScope("model-a", "sess-1");
  const std::string scope_b = api::MakeConversationScope("model-b", "sess-1");
  const api::ReasoningSigContext ctx_a{.principal_scope = "p1", .conversation_scope = scope_a};
  const api::ReasoningSigContext ctx_b{.principal_scope = "p1", .conversation_scope = scope_b};
  const api::ReasoningSigContext ctx_p2{.principal_scope = "p2", .conversation_scope = scope_a};

  const std::string sig = api::SignReasoningBlock(ctx_a, "step by step");
  EXPECT_THAT(sig, HasSubstr(std::format("llmp.rsig.v{}.", surface::kReasoningSignatureVersion)));
  EXPECT_TRUE(api::VerifyReasoningBlock(ctx_a, "step by step", sig));
  // Tampered content
  EXPECT_FALSE(api::VerifyReasoningBlock(ctx_a, "step by step!", sig));
  // Different model/conversation scope
  EXPECT_FALSE(api::VerifyReasoningBlock(ctx_b, "step by step", sig));
  // Different principal scope
  EXPECT_FALSE(api::VerifyReasoningBlock(ctx_p2, "step by step", sig));
  // Unknown version
  EXPECT_FALSE(api::VerifyReasoningBlock(ctx_a, "step by step", "llmp.rsig.v99." + sig.substr(13)));
  // Foreign/malformed signature
  EXPECT_FALSE(api::VerifyReasoningBlock(ctx_a, "step by step", "EqoBCgIYAhAA"));

  // Domain separation: ("a", "bc") vs ("ab", "c") must never collide.
  const std::string s_a_bc = api::MakeConversationScope("a", "bc");
  const std::string s_ab_c = api::MakeConversationScope("ab", "c");
  EXPECT_NE(s_a_bc, s_ab_c);
  const std::string sig_domain = api::SignReasoningBlock(
      api::ReasoningSigContext{.principal_scope = "a", .conversation_scope = "bc"}, "x");
  EXPECT_FALSE(api::VerifyReasoningBlock(
      api::ReasoningSigContext{.principal_scope = "ab", .conversation_scope = "c"}, "x",
      sig_domain));
}

TEST(ResponsesApi, LongIdSerializationRespectsByteBoundAndReasoningDoesNotLeak) {
  // Long id with control characters exercises ResponsesJsonBytes quoting bound.
  const std::string long_id(600, '\x01');
  const api::Usage usage{.prompt_tokens = 1, .completion_tokens = 1};
  const std::string json_str = api::ResponsesJson(long_id, 1700000000, "alpha", "ok", std::nullopt,
                                                  api::Finish::kStop, usage);
  auto doc = json::Parse(json_str);
  ASSERT_TRUE(doc.has_value());
  EXPECT_EQ(doc->root().find("id")->string(), long_id);

  // Reasoning item followed by a user message must not leak onto a later assistant message.
  auto req = api::ParseResponsesRequest(R"({
    "model": "alpha",
    "input": [
      {"type": "reasoning", "summary": [{"type": "summary_text", "text": "stray"}]},
      {"type": "message", "role": "user", "content": "q1"},
      {"type": "message", "role": "assistant", "content": "a1"},
      {"type": "message", "role": "user", "content": "q2"}
    ]
  })");
  ASSERT_TRUE(req.has_value()) << req.error().message;
  ASSERT_EQ(req->messages.size(), 3U);
  EXPECT_FALSE(req->messages[1].reasoning.has_value());

  // Messages strict: true tool with unsupported schema -> 400 unsupported_schema
  auto bad_msg_tool = api::ParseMessagesRequest(R"({
    "model": "m",
    "max_tokens": 32,
    "tools": [{
      "name": "f",
      "strict": true,
      "input_schema": {"type": "object", "patternProperties": {"^a": {"type": "string"}}}
    }],
    "messages": [{"role": "user", "content": "hi"}]
  })");
  ASSERT_FALSE(bad_msg_tool.has_value());
  EXPECT_EQ(bad_msg_tool.error().status, 400);
  EXPECT_EQ(bad_msg_tool.error().code, "unsupported_schema");
}

TEST(ReasoningProtocol, MessagesSignedThinkingAndBudgetNotIgnored) {
  const std::string conv_scope = api::MakeConversationScope("claude-local", "sess-42");
  const std::string valid_sig = api::SignReasoningBlock(
      api::ReasoningSigContext{.principal_scope = "p-scope", .conversation_scope = conv_scope},
      "let me think");

  // Valid signed thinking pass-back + budget_tokens NOT in ignored
  const std::string good_body = std::format(R"({{
    "model": "claude-local",
    "max_tokens": 200,
    "thinking": {{"type": "enabled", "budget_tokens": 512}},
    "messages": [
      {{"role": "user", "content": "hi"}},
      {{
        "role": "assistant",
        "content": [
          {{"type": "thinking", "thinking": "let me think", "signature": "{}"}},
          {{"type": "text", "text": "answer"}}
        ]
      }},
      {{"role": "user", "content": "next"}}
    ]
  }})",
                                            valid_sig);
  auto req = api::ParseMessagesRequest(good_body, nullptr, true, "p-scope", "sess-42");
  ASSERT_TRUE(req.has_value()) << req.error().message;
  EXPECT_EQ(req->thinking_budget_tokens, std::optional<std::uint32_t>(512U));
  EXPECT_TRUE(req->ignored.empty()) << "thinking.budget_tokens must not be recorded in ignored";

  // Cross-conversation rejection (different session_id)
  auto cross_sess = api::ParseMessagesRequest(good_body, nullptr, true, "p-scope", "sess-OTHER");
  ASSERT_FALSE(cross_sess.has_value());
  EXPECT_EQ(cross_sess.error().status, 400);
  EXPECT_THAT(cross_sess.error().message, HasSubstr("bound to a different conversation"));

  // Cross-principal rejection
  auto cross_principal =
      api::ParseMessagesRequest(good_body, nullptr, true, "other-principal", "sess-42");
  ASSERT_FALSE(cross_principal.has_value());
  EXPECT_EQ(cross_principal.error().status, 400);
  EXPECT_THAT(cross_principal.error().message, HasSubstr("bound to a different conversation"));

  // MessageJson emits signature and cache_creation_input_tokens
  const api::Usage u{
      .prompt_tokens = 30, .completion_tokens = 10, .cached_tokens = 10, .cache_write_tokens = 20};
  const std::string msg_json =
      api::MessageJson("msg_1", "claude-local", "answer", api::Finish::kStop, u, {}, "let me think",
                       std::nullopt, valid_sig);
  auto doc = json::Parse(msg_json);
  ASSERT_TRUE(doc.has_value()) << msg_json;
  EXPECT_EQ(doc->root().find("content")->at(0).find("signature")->string(), valid_sig);
  EXPECT_EQ(doc->root().find("usage")->find("cache_creation_input_tokens")->int64(), 20);
  EXPECT_EQ(doc->root().find("usage")->find("cache_read_input_tokens")->int64(), 10);
}

TEST(ReasoningProtocol, ChatReasoningRequestObjectAndDetailsPassBack) {
  const std::string conv_scope = api::MakeConversationScope("alpha");
  const std::string sig = api::SignReasoningBlock(
      api::ReasoningSigContext{.principal_scope = {}, .conversation_scope = conv_scope},
      "first thought");

  // OpenRouter reasoning request object + reasoning_details pass-back
  const std::string body = std::format(R"({{
    "model": "alpha",
    "reasoning": {{"effort": "medium", "max_tokens": 256, "exclude": true, "enabled": true}},
    "messages": [
      {{"role": "user", "content": "q1"}},
      {{
        "role": "assistant",
        "content": "a1",
        "reasoning_details": [
          {{"type": "reasoning.text", "text": "first thought", "format": "unknown", "signature": "{}"}}
        ]
      }},
      {{"role": "user", "content": "q2"}}
    ]
  }})",
                                       sig);
  auto req = api::ParseChatRequest(body);
  ASSERT_TRUE(req.has_value()) << req.error().message;
  EXPECT_EQ(req->reasoning_effort, std::optional<std::string>("medium"));
  EXPECT_EQ(req->thinking_budget_tokens, std::optional<std::uint32_t>(256U));
  EXPECT_TRUE(req->exclude_reasoning);
  EXPECT_EQ(req->enable_thinking, std::optional<bool>(true));
  ASSERT_EQ(req->messages.size(), 3U);
  EXPECT_EQ(req->messages[1].reasoning, std::optional<std::string>("first thought"));

  // Top-level reasoning_effort and enable_thinking
  auto top = api::ParseChatRequest(R"({
    "model": "alpha",
    "reasoning_effort": "low",
    "enable_thinking": false,
    "messages": [{"role": "user", "content": "hi"}]
  })");
  ASSERT_TRUE(top.has_value()) << top.error().message;
  EXPECT_EQ(top->reasoning_effort, std::optional<std::string>("low"));
  EXPECT_EQ(top->enable_thinking, std::optional<bool>(false));

  // Tampered reasoning_details signature -> 400
  const std::string tampered = R"({
    "model": "alpha",
    "messages": [
      {"role": "user", "content": "q1"},
      {
        "role": "assistant",
        "content": "a1",
        "reasoning_details": [
          {"type": "reasoning.text", "text": "tampered", "format": "unknown", "signature": "llmp.rsig.v1.0000000000000000000000000000000000000000000000000000000000000000"}
        ]
      },
      {"role": "user", "content": "q2"}
    ]
  })";
  auto bad = api::ParseChatRequest(tampered);
  ASSERT_FALSE(bad.has_value());
  EXPECT_EQ(bad.error().status, 400);
  EXPECT_THAT(bad.error().message, HasSubstr("bound to a different conversation"));

  // CompletionJson emits reasoning_details + prompt_tokens_details.cache_write_tokens
  const api::Usage u{
      .prompt_tokens = 15, .completion_tokens = 5, .cached_tokens = 5, .cache_write_tokens = 10};
  const std::string comp =
      api::CompletionJson("chatcmpl-1", 1700000000, "alpha", "hello", "first thought",
                          api::Finish::kStop, u, {}, {}, nullptr, sig);
  auto doc = json::Parse(comp);
  ASSERT_TRUE(doc.has_value()) << comp;
  const json::Value msg = *doc->root().find("choices")->at(0).find("message");
  EXPECT_EQ(msg.find("reasoning")->string(), "first thought");
  ASSERT_TRUE(msg.find("reasoning_details").has_value());
  EXPECT_EQ(msg.find("reasoning_details")->at(0).find("signature")->string(), sig);
  EXPECT_EQ(
      doc->root().find("usage")->find("prompt_tokens_details")->find("cache_write_tokens")->int64(),
      10);
}

// ---------------------------------------------------------------------------
// 3. Constrained Output Front-Door Parsing, Validation & xgrammar Execution
// ---------------------------------------------------------------------------

TEST(ConstrainedOutput, ParsesAllProtocolSpellingsAndRefusesUnsupportedSchemas) {
  // Chat Completions: response_format json_object
  auto rf_obj = api::ParseChatRequest(R"({
    "model": "m",
    "response_format": {"type": "json_object"},
    "messages": [{"role": "user", "content": "hi"}]
  })");
  ASSERT_TRUE(rf_obj.has_value()) << rf_obj.error().message;
  ASSERT_TRUE(rf_obj->structured_output.has_value());
  EXPECT_EQ(rf_obj->structured_output->kind, api::ResponseFormatKind::kJsonObject);

  // Chat Completions: response_format json_schema
  auto rf_schema = api::ParseChatRequest(R"({
    "model": "m",
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "person",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
          "required": ["name", "age"],
          "additionalProperties": false
        }
      }
    },
    "messages": [{"role": "user", "content": "hi"}]
  })");
  ASSERT_TRUE(rf_schema.has_value()) << rf_schema.error().message;
  ASSERT_TRUE(rf_schema->structured_output.has_value());
  EXPECT_EQ(rf_schema->structured_output->kind, api::ResponseFormatKind::kJsonSchema);
  EXPECT_EQ(rf_schema->structured_output->schema_name, "person");

  // Chat Completions: vLLM structured_outputs.json
  auto vllm_so = api::ParseChatRequest(R"({
    "model": "m",
    "structured_outputs": {
      "json": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    },
    "messages": [{"role": "user", "content": "hi"}]
  })");
  ASSERT_TRUE(vllm_so.has_value()) << vllm_so.error().message;
  ASSERT_TRUE(vllm_so->structured_output.has_value());
  EXPECT_EQ(vllm_so->structured_output->kind, api::ResponseFormatKind::kJsonSchema);

  // Anthropic Messages: output_config.format
  auto msg_so = api::ParseMessagesRequest(R"({
    "model": "m",
    "max_tokens": 64,
    "output_config": {
      "format": {
        "type": "json_schema",
        "schema": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
      }
    },
    "messages": [{"role": "user", "content": "hi"}]
  })");
  ASSERT_TRUE(msg_so.has_value()) << msg_so.error().message;
  ASSERT_TRUE(msg_so->structured_output.has_value());
  EXPECT_EQ(msg_so->structured_output->kind, api::ResponseFormatKind::kJsonSchema);

  // Responses: text.format json_schema
  auto resp_so = api::ParseResponsesRequest(R"({
    "model": "m",
    "input": "hi",
    "text": {
      "format": {
        "type": "json_schema",
        "name": "out",
        "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
      }
    }
  })");
  ASSERT_TRUE(resp_so.has_value()) << resp_so.error().message;
  ASSERT_TRUE(resp_so->structured_output.has_value());
  EXPECT_EQ(resp_so->structured_output->kind, api::ResponseFormatKind::kJsonSchema);

  // Refusal of unsupported schema construct (`not`) with 400 unsupported_schema on all routes
  auto bad_chat = api::ParseChatRequest(R"({
    "model": "m",
    "response_format": {
      "type": "json_schema",
      "json_schema": {"name": "bad", "schema": {"not": {"type": "string"}}}
    },
    "messages": [{"role": "user", "content": "hi"}]
  })");
  ASSERT_FALSE(bad_chat.has_value());
  EXPECT_EQ(bad_chat.error().status, 400);
  EXPECT_EQ(bad_chat.error().code, "unsupported_schema");

  auto bad_msg = api::ParseMessagesRequest(R"({
    "model": "m",
    "max_tokens": 32,
    "output_config": {
      "format": {"type": "json_schema", "schema": {"if": {"type": "string"}, "then": {"minLength": 1}}}
    },
    "messages": [{"role": "user", "content": "hi"}]
  })");
  ASSERT_FALSE(bad_msg.has_value());
  EXPECT_EQ(bad_msg.error().status, 400);
  EXPECT_EQ(bad_msg.error().code, "unsupported_schema");

  auto bad_resp = api::ParseResponsesRequest(R"({
    "model": "m",
    "input": "hi",
    "text": {
      "format": {"type": "json_schema", "name": "bad", "schema": {"$ref": "https://example.com/a.json"}}
    }
  })");
  ASSERT_FALSE(bad_resp.has_value());
  EXPECT_EQ(bad_resp.error().status, 400);
  EXPECT_EQ(bad_resp.error().code, "unsupported_schema");

  // Strict tool with unsupported schema -> 400 unsupported_schema
  auto bad_tool = api::ParseChatRequest(R"({
    "model": "m",
    "tools": [{
      "type": "function",
      "function": {
        "name": "f",
        "strict": true,
        "parameters": {"type": "object", "patternProperties": {"^a": {"type": "string"}}}
      }
    }],
    "messages": [{"role": "user", "content": "hi"}]
  })");
  ASSERT_FALSE(bad_tool.has_value());
  EXPECT_EQ(bad_tool.error().status, 400);
  EXPECT_EQ(bad_tool.error().code, "unsupported_schema");
}

TEST(ConstrainedOutput, ResponsesSkipsNullAndReportsFormatConflicts) {
  for (auto obj : {R"({})", R"({"choice":null})", R"({"choice":null,"regex":"a"})"}) {
    auto req = api::ParseResponsesRequest(
        std::format(R"({{"model":"m","input":"x","structured_outputs":{}}})", obj));
    ASSERT_TRUE(req);
    EXPECT_EQ(req->structured_output.has_value(), std::string_view(obj).contains("regex"));
  }
  for (auto obj :
       {R"({"type":"regex","regex":"a","choice":["b"]})", R"({"type":"regex","regex":"["})"}) {
    auto req = api::ParseResponsesRequest(
        std::format(R"({{"model":"m","input":"x","text":{{"format":{}}}}})", obj));
    ASSERT_FALSE(req);
    EXPECT_EQ(req.error().status, 400);
    EXPECT_EQ(req.error().param, "text.format");
  }
}

TEST(ConstrainedOutput, BoundedCompilationAndRegexStepping) {
  using Clock = std::chrono::steady_clock;
  grammar::RawVocabularySpec vspec;
  vspec.tokens = {"<eos>", "a", "b", ".", "1", " "};
  vspec.stop_token_ids = {0};
  auto vocab = grammar::VocabularyAdapter::FromRaw(vspec);
  ASSERT_TRUE(vocab);
  std::string optionals;
  for (int i = 0; i < 400; ++i) optionals += "a?";
  for (std::string pattern : {optionals, std::string(R"((\w+\s?)+\.)"), std::string(R"([\w.-]+)"),
                              std::string(R"([\d])"), std::string(R"(\S)"), std::string("(a|)")}) {
    SCOPED_TRACE(pattern);
    auto start = Clock::now();
    auto compiled = SharedGrammarCompiler().Compile(
        *vocab, {.kind = grammar::GrammarKind::kRegex, .schema_json = pattern});
    ASSERT_TRUE(compiled) << compiled.error().message;
    EXPECT_LT(Clock::now() - start, std::chrono::seconds(1));
    if (pattern != R"((\w+\s?)+\.)") continue;
    auto constraint = GrammarConstraint::Create(*compiled, {});
    ASSERT_TRUE(constraint);
    start = Clock::now();
    std::vector<float> row(vspec.tokens.size());
    for (int i = 0; i < 400; ++i) {
      row.assign(row.size(), 1);
      ASSERT_TRUE(constraint->MaskLogits(row));
      ASSERT_TRUE(std::isfinite(row[1]));
      ASSERT_TRUE(constraint->AcceptToken(1));
    }
    ASSERT_TRUE(constraint->AcceptToken(3));
    ASSERT_TRUE(constraint->AcceptToken(0));
    EXPECT_LT(Clock::now() - start, std::chrono::seconds(1));
  }
}

TEST(ConstrainedOutput, RejectsExpansionBeforeCompilation) {
  std::string optionals = "root ::= ";
  for (int i = 0; i < 8192; ++i) optionals += R"("a"? )";
  std::string chain = "root ::= r1\n";
  for (int i = 1; i < 254; ++i) chain += std::format("r{} ::= r{}?\n", i, i + 1);
  chain += R"(r254 ::= "a"?)";
  for (const auto& source : {optionals, chain, std::string(R"(root ::= ("x"{64}){64})"),
                             std::string(R"(root ::= [^\x00-\U0010ffff])")}) {
    std::string body = R"({"model":"m","input":"x","structured_outputs":{"grammar":)";
    base::json::AppendQuoted(source, body);
    const auto start = std::chrono::steady_clock::now();
    auto req = api::ParseResponsesRequest(body + "}}");
    ASSERT_FALSE(req);
    EXPECT_EQ(req.error().status, 400);
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(1));
  }
  EXPECT_TRUE(grammar::CheckedEbnf("root ::=\n (\"a\" |\n \"b\"\n )", false));
}

TEST(ConstrainedOutput, TextLanguagesMaskAndRollback) {
  grammar::RawVocabularySpec vspec;
  vspec.tokens = {"<eos>", "a", "b", "c", ".", "1"};
  vspec.stop_token_ids = {0};
  auto vocab = grammar::VocabularyAdapter::FromRaw(vspec);
  ASSERT_TRUE(vocab);
  for (auto field : {R"("regex":"^a[b-c]{1}$")", R"("choice":["ab","ac","a."])",
                     R"("grammar":"root ::= \"a\" tail\ntail ::= \"b\" | \"c\"")"}) {
    auto req = api::ParseChatRequest(std::format(
        R"({{"model":"m","messages":[{{"role":"user","content":"x"}}],"structured_outputs":{{{}}}}})",
        field));
    ASSERT_TRUE(req) << field;
    auto spec = BuildGrammarSpec(*req);
    ASSERT_TRUE(spec);
    auto compiled = SharedGrammarCompiler().CompileAsync(*vocab, *spec).Wait();
    ASSERT_TRUE(compiled) << compiled.error().message;
    auto constraint = GrammarConstraint::Create(*compiled, {});
    ASSERT_TRUE(constraint);
    std::vector<float> row(vspec.tokens.size(), 1);
    EXPECT_TRUE(constraint->MaskLogits(row));
    EXPECT_TRUE(std::isfinite(row[1]));
    EXPECT_FALSE(std::isfinite(row[2]));
    ASSERT_TRUE(constraint->AcceptToken(1));
    row.assign(row.size(), 1);
    EXPECT_TRUE(constraint->MaskLogits(row));
    EXPECT_TRUE(std::isfinite(row[2]));
    EXPECT_FALSE(std::isfinite(row[5]));
    EXPECT_EQ(std::isfinite(row[4]), std::string_view(field).starts_with("\"choice"));
    ASSERT_TRUE(constraint->AcceptToken(2));
    ASSERT_TRUE(constraint->Rollback(1));
    ASSERT_TRUE(constraint->AcceptToken(3));
    ASSERT_TRUE(constraint->AcceptToken(0));
  }
  auto response = api::ParseResponsesRequest(
      R"({"model":"m","input":"x","presence_penalty":1,"text":{"format":{"type":"regex","regex":"\\d+"}}})");
  ASSERT_TRUE(response);
  EXPECT_TRUE(response->modifiers.active());
  EXPECT_TRUE(BuildGrammarSpec(*response));
}

TEST(ConstrainedOutput, RejectsContinuationConflictsAndOversizedLanguages) {
  auto continuation = api::ParseChatRequest(
      R"({"model":"m","messages":[{"role":"user","content":"x"},{"role":"assistant","content":"a"}],"structured_outputs":{"regex":"a+"}})");
  ASSERT_FALSE(continuation);
  EXPECT_EQ(continuation.error().status, 400);
  EXPECT_EQ(continuation.error().code, "incompatible_assistant_continuation");
  auto conflict = api::ParseResponsesRequest(
      R"({"model":"m","input":"x","structured_outputs":{"choice":["a"]},"text":{"format":{"type":"json_object"}}})");
  ASSERT_FALSE(conflict);
  EXPECT_EQ(conflict.error().status, 400);
  EXPECT_FALSE(grammar::CheckedEbnf(std::string(4097, 'a'), true));
  EXPECT_FALSE(grammar::CheckedEbnf(std::string(262145, 'a'), false));
  EXPECT_TRUE(grammar::CheckedEbnf(R"(root ::= "a" root | "")", false));
}

TEST(ConstrainedOutput, InvalidTextLanguagesFailBeforeCompilation) {
  for (auto field : {R"("regex":"[")", R"("regex":"[z-a]")", R"("regex":"a{5,2}")",
                     R"("regex":"*a")", R"("choice":[])", R"("choice":[1])", R"("grammar":"bad")",
                     R"("grammar":"root ::= missing")", R"("grammar":"root ::= root")",
                     R"("grammar":"root ::= Token\nToken ::= \"a\"")", R"("grammar":"root ::= (")",
                     R"("grammar":"root ::= \"x\"","choice":["x"])"}) {
    auto req = api::ParseChatRequest(std::format(
        R"({{"model":"m","messages":[{{"role":"user","content":"x"}}],"structured_outputs":{{{}}}}})",
        field));
    ASSERT_FALSE(req) << field;
    EXPECT_EQ(req.error().status, 400);
  }
}

TEST(ConstrainedOutput, TriggerSequenceLeavesReasoningFreeThenEnforcesJsonSchema) {
  // Build a small raw vocabulary with ASCII chars + <think>, </think>, <eos>.
  grammar::RawVocabularySpec vspec;
  vspec.tokens = {"<eos>", "<think>", "</think>"};
  for (int c = 32; c < 127; ++c) {
    vspec.tokens.emplace_back(1, static_cast<char>(c));
  }
  vspec.stop_token_ids = {0};
  auto vocab = grammar::VocabularyAdapter::FromRaw(vspec);
  ASSERT_TRUE(vocab.has_value()) << vocab.error().message;

  auto req = api::ParseChatRequest(R"({
    "model": "m",
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "flag",
        "schema": {
          "type": "object",
          "properties": {"ok": {"type": "boolean"}},
          "required": ["ok"],
          "additionalProperties": false
        }
      }
    },
    "messages": [{"role": "user", "content": "hi"}]
  })");
  ASSERT_TRUE(req.has_value()) << req.error().message;

  auto spec = BuildGrammarSpec(*req);
  ASSERT_TRUE(spec.has_value());
  EXPECT_EQ(spec->kind, grammar::GrammarKind::kJsonSchema);

  auto handle = SharedGrammarCompiler().CompileAsync(*vocab, *spec);
  auto compiled = handle.Wait();
  ASSERT_TRUE(compiled.has_value()) << compiled.error().message;

  // Trigger sequence "</think>" keeps reasoning completely unconstrained.
  auto opts = BuildMatcherOptions(*req, "</think>");
  ASSERT_EQ(opts.trigger_sequence, std::optional<std::string>("</think>"));

  auto constraint = GrammarConstraint::Create(*compiled, std::move(opts));
  ASSERT_TRUE(constraint.has_value()) << constraint.error();
  EXPECT_FALSE(constraint->IsTriggered());

  const auto token_id = [&](std::string_view s) -> std::int32_t {
    for (std::size_t i = 0; i < vspec.tokens.size(); ++i) {
      if (vspec.tokens[i] == s) return static_cast<std::int32_t>(i);
    }
    return -1;
  };

  // Before "</think>", MaskLogits returns false and leaves arbitrary text tokens unmasked.
  std::vector<float> logits(vspec.tokens.size(), 1.0F);
  EXPECT_FALSE(constraint->MaskLogits(logits));
  for (float v : logits) EXPECT_FLOAT_EQ(v, 1.0F);

  // Accept "<think>", "a", "b", "</think>"
  EXPECT_TRUE(constraint->AcceptToken(token_id("<think>")));
  EXPECT_TRUE(constraint->AcceptToken(token_id("a")));
  EXPECT_TRUE(constraint->AcceptToken(token_id("b")));
  EXPECT_FALSE(constraint->IsTriggered());
  EXPECT_TRUE(constraint->AcceptToken(token_id("</think>")));
  EXPECT_TRUE(constraint->IsTriggered());

  // Now grammar masking is active: '{' is allowed, 'a' is masked to -infinity!
  logits.assign(vspec.tokens.size(), 1.0F);
  EXPECT_TRUE(constraint->MaskLogits(logits));
  EXPECT_TRUE(std::isfinite(logits[static_cast<std::size_t>(token_id("{"))]));
  EXPECT_EQ(logits[static_cast<std::size_t>(token_id("a"))],
            -std::numeric_limits<float>::infinity());

  // Walk through valid JSON: {"ok":true}
  for (char ch : std::string_view(R"({"ok":true})")) {
    const std::int32_t tid = token_id(std::string_view(&ch, 1));
    logits.assign(vspec.tokens.size(), 1.0F);
    EXPECT_TRUE(constraint->MaskLogits(logits));
    EXPECT_TRUE(std::isfinite(logits[static_cast<std::size_t>(tid)]))
        << "expected allowed char: " << ch;
    EXPECT_TRUE(constraint->AcceptToken(tid));
  }
  EXPECT_TRUE(constraint->IsCompleted());
}

TEST(ConstrainedOutput, StrictToolArgumentsGrammarEnforcesToolSchema) {
  auto req = api::ParseResponsesRequest(R"({
    "model": "m",
    "input": "get weather",
    "tools": [{
      "type": "function",
      "name": "get_weather",
      "strict": true,
      "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": false
      }
    }],
    "tool_choice": {"type": "function", "name": "get_weather"}
  })");
  ASSERT_TRUE(req.has_value()) << req.error().message;
  auto spec = BuildGrammarSpec(*req);
  ASSERT_TRUE(spec.has_value());
  EXPECT_EQ(spec->kind, grammar::GrammarKind::kStrictToolArguments);
}

// ---------------------------------------------------------------------------
// 4. End-to-End HTTP Round-Trip for POST /v1/responses on api::Server
// ---------------------------------------------------------------------------

class ResponsesFakeBackend final : public api::Backend {
 public:
  std::vector<api::ModelInfo> Models() const override {
    api::ModelInfo m;
    m.name = "alpha";
    m.chat = true;
    m.context = 4096;
    m.tools = true;
    m.thinking = true;
    return {m};
  }
  std::expected<api::Completion, api::Error> Complete(const api::ChatRequest& request,
                                                      api::Exchange& exchange) override {
    (void)request;
    if (!exchange.Admit({.prompt_tokens = 12, .max_tokens = 32, .swap_bytes = 0, .floors = {}})) {
      return api::Completion{};
    }
    if (!exchange.Reasoning("pondering")) return api::Completion{};
    if (!exchange.Content("hello from responses")) return api::Completion{};
    if (request.tools) {
      (void)exchange.ToolCall(
          chat::ToolUsePart{.id = "t1", .name = "ping", .input_json = R"({"x":1})"});
    }
    return api::Completion{
        .completion_tokens = 6, .cached_tokens = 4, .cache_write_tokens = 8, .stopped = true};
  }
};

std::string HttpExchange(std::uint16_t port, std::string_view raw_request) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  EXPECT_GE(fd, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  EXPECT_EQ(::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)), 0);
  std::size_t sent = 0;
  while (sent < raw_request.size()) {
    const ssize_t n = ::send(fd, raw_request.data() + sent, raw_request.size() - sent, 0);
    if (n <= 0) break;
    sent += static_cast<std::size_t>(n);
  }
  std::string resp;
  std::array<char, 4096> buf{};
  for (;;) {
    const ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
    if (n <= 0) break;
    resp.append(buf.data(), static_cast<std::size_t>(n));
  }
  ::close(fd);
  return resp;
}

TEST(ResponsesServer, ServesJsonSseAndStatelessErrorsOverHttp) {
  ResponsesFakeBackend backend;
  api::ServerOptions opts;
  opts.bind = {config::ClientEndpoint{.address = "127.0.0.1", .port = 0}};
  api::Server server(backend, std::move(opts));
  auto ports = server.Listen();
  ASSERT_TRUE(ports.has_value()) << ports.error();
  ASSERT_EQ(ports->size(), 1U);
  const std::uint16_t port = (*ports)[0];

  const int wake_fd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  ASSERT_GE(wake_fd, 0);
  std::thread runner([&] {
    (void)server.Run(wake_fd, [&] {
      std::uint64_t v = 0;
      return ::read(wake_fd, &v, sizeof(v)) > 0;
    });
  });

  const auto post = [&](std::string_view body) {
    return HttpExchange(port, std::format("POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                                          "Content-Type: application/json\r\nContent-Length: {}\r\n"
                                          "Connection: close\r\n\r\n{}",
                                          port, body.size(), body));
  };

  // 1. Non-streaming JSON response
  const std::string json_resp = post(R"({"model":"alpha","input":"hi","store":false})");
  EXPECT_THAT(json_resp, HasSubstr("HTTP/1.1 200 OK"));
  const auto sep = json_resp.find("\r\n\r\n");
  ASSERT_NE(sep, std::string::npos);
  auto doc = json::Parse(std::string_view(json_resp).substr(sep + 4));
  ASSERT_TRUE(doc.has_value()) << json_resp;
  EXPECT_EQ(doc->root().find("object")->string(), "response");
  EXPECT_EQ(doc->root().find("status")->string(), "completed");
  EXPECT_THAT(doc->root().find("id")->string(), HasSubstr("resp_"));

  // 2. Streaming SSE response
  const std::string sse_resp = post(R"({"model":"alpha","input":"hi","stream":true})");
  EXPECT_THAT(sse_resp, HasSubstr("HTTP/1.1 200 OK"));
  EXPECT_THAT(sse_resp, HasSubstr("text/event-stream"));
  EXPECT_THAT(sse_resp, HasSubstr("event: response.created"));
  EXPECT_THAT(sse_resp, HasSubstr("event: response.output_text.delta"));
  EXPECT_THAT(sse_resp, HasSubstr("event: response.completed"));

  // 3. Stateless refusal (store: true -> 400)
  const std::string err_resp = post(R"({"model":"alpha","input":"hi","store":true})");
  EXPECT_THAT(err_resp, HasSubstr("HTTP/1.1 400 Bad Request"));
  EXPECT_THAT(err_resp, HasSubstr(R"("param":"store")"));

  // 4. Codex 0.177.1 payload with client_metadata, namespace tools, and web_search -> 200 OK
  const std::string codex_resp = post(R"({
    "model": "alpha",
    "input": "hi",
    "store": false,
    "client_metadata": {"x-codex-turn-metadata": "t1"},
    "include": ["reasoning.encrypted_content"],
    "prompt_cache_key": "cache-1",
    "parallel_tool_calls": true,
    "tool_choice": "auto",
    "tools": [
      {"type": "function", "name": "shell", "parameters": {"type": "object", "properties": {}}},
      {
        "type": "namespace",
        "name": "mcp_fs",
        "tools": [
          {"type": "function", "name": "read_file", "description": "Read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": false}, "strict": true}
        ]
      },
      {"type": "web_search", "external_web_access": true}
    ]
  })");
  EXPECT_THAT(codex_resp, HasSubstr("HTTP/1.1 200 OK"));

  const std::uint64_t one = 1;
  EXPECT_EQ(::write(wake_fd, &one, sizeof(one)), static_cast<ssize_t>(sizeof(one)));
  runner.join();
  ::close(wake_fd);
}

class LongResponsesBackend final : public api::Backend {
 public:
  explicit LongResponsesBackend(std::shared_ptr<RequestMemory> memory)
      : memory_(std::move(memory)) {}

  void Configure(std::size_t chunks, std::size_t chunk_bytes, bool reasoning = false,
                 std::optional<chat::ToolUsePart> trailing_tool = std::nullopt) {
    chunks_ = chunks;
    chunk_bytes_ = chunk_bytes;
    reasoning_ = reasoning;
    trailing_tool_ = std::move(trailing_tool);
    chunks_sent_ = 0;
    tool_returned_ = false;
    peak_used_ = 0;
  }

  std::size_t chunks_sent() const { return chunks_sent_; }
  bool tool_returned() const { return tool_returned_; }
  std::uint64_t peak_used() const { return peak_used_; }

  std::vector<api::ModelInfo> Models() const override {
    api::ModelInfo m;
    m.name = "alpha";
    m.chat = true;
    m.tools = true;
    m.thinking = true;
    m.context = 65536;
    return {m};
  }

  std::expected<api::Completion, api::Error> Complete(const api::ChatRequest& request,
                                                      api::Exchange& exchange) override {
    (void)request;
    if (!exchange.Admit({.prompt_tokens = 8, .max_tokens = 4096, .swap_bytes = 0, .floors = {}})) {
      return api::Completion{};
    }
    const std::string piece(chunk_bytes_, 'a');
    for (std::size_t i = 0; i < chunks_; ++i) {
      const bool ok = reasoning_ ? exchange.Reasoning(piece) : exchange.Content(piece);
      if (!ok) {
        peak_used_ = std::max(peak_used_, memory_->used());
        return api::Completion{.completion_tokens = static_cast<std::uint32_t>(i),
                               .stopped = false};
      }
      ++chunks_sent_;
      peak_used_ = std::max(peak_used_, memory_->used());
    }
    if (trailing_tool_) {
      tool_returned_ = exchange.ToolCall(*trailing_tool_);
      peak_used_ = std::max(peak_used_, memory_->used());
      if (!tool_returned_) {
        return api::Completion{.completion_tokens = static_cast<std::uint32_t>(chunks_),
                               .stopped = false};
      }
    }
    return api::Completion{.completion_tokens = static_cast<std::uint32_t>(chunks_),
                           .stopped = true};
  }

 private:
  std::shared_ptr<RequestMemory> memory_;
  std::size_t chunks_ = 0;
  std::size_t chunk_bytes_ = 0;
  bool reasoning_ = false;
  std::optional<chat::ToolUsePart> trailing_tool_;
  std::size_t chunks_sent_ = 0;
  bool tool_returned_ = false;
  std::uint64_t peak_used_ = 0;
};

TEST(ResponsesServer, StreamingEnforcesRequestMemoryGrantWithFastReader) {
  constexpr std::uint64_t kGrant = 48U * 1024U;
  auto mem = std::make_shared<RequestMemory>(kGrant);
  LongResponsesBackend backend(mem);
  api::ServerOptions opts;
  opts.bind = {config::ClientEndpoint{.address = "127.0.0.1", .port = 0}};
  opts.intake.stream_buffer = 4096;
  opts.memory = mem;
  api::Server server(backend, std::move(opts));
  auto ports = server.Listen();
  ASSERT_TRUE(ports.has_value()) << ports.error();
  const std::uint16_t port = (*ports)[0];

  const int wake_fd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  ASSERT_GE(wake_fd, 0);
  std::thread runner([&] {
    (void)server.Run(wake_fd, [&] {
      std::uint64_t v = 0;
      return ::read(wake_fd, &v, sizeof(v)) > 0;
    });
  });

  const auto post_stream = [&]() {
    const std::string_view body = R"({"model":"alpha","input":"hi","stream":true})";
    return HttpExchange(port, std::format("POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                                          "Content-Type: application/json\r\nContent-Length: {}\r\n"
                                          "Connection: close\r\n\r\n{}",
                                          port, body.size(), body));
  };

  // 1. Completion peak enforcement: 16 KiB streams within the 48 KiB grant with a fast
  //    reader, but CloseBlock + response.completed serialization exceeds 48 KiB and must
  //    fail cleanly with response.failed without exceeding the grant.
  backend.Configure(/*chunks=*/64, /*chunk_bytes=*/256);
  const std::string peak_resp = post_stream();
  EXPECT_THAT(peak_resp, HasSubstr("HTTP/1.1 200 OK"));
  EXPECT_THAT(peak_resp, HasSubstr("event: response.output_text.delta"));
  EXPECT_THAT(peak_resp, HasSubstr("event: response.failed"));
  EXPECT_THAT(peak_resp, Not(HasSubstr("event: response.completed")));
  EXPECT_EQ(backend.chunks_sent(), 64U);
  EXPECT_LE(backend.peak_used(), kGrant);

  // 2. Mid-stream retained growth enforcement: 128 KiB stream stops early once
  //    StreamEncoder's retained active_text hits the 48 KiB grant.
  backend.Configure(/*chunks=*/256, /*chunk_bytes=*/512);
  const std::string long_resp = post_stream();
  EXPECT_THAT(long_resp, HasSubstr("HTTP/1.1 200 OK"));
  EXPECT_THAT(long_resp, HasSubstr("event: response.failed"));
  EXPECT_THAT(long_resp, Not(HasSubstr("event: response.completed")));
  EXPECT_LT(backend.chunks_sent(), 256U);
  EXPECT_LE(backend.peak_used(), kGrant);

  // 3. Small response fits comfortably within the 48 KiB grant and completes normally.
  backend.Configure(/*chunks=*/4, /*chunk_bytes=*/256);
  const std::string small_resp = post_stream();
  EXPECT_THAT(small_resp, HasSubstr("HTTP/1.1 200 OK"));
  EXPECT_THAT(small_resp, HasSubstr("event: response.completed"));
  EXPECT_THAT(small_resp, Not(HasSubstr("event: response.failed")));
  EXPECT_LE(backend.peak_used(), kGrant);

  // 4. Text-to-tool peak enforcement: 16 KiB of text followed by a tool call must fail
  //    cleanly with response.failed before emitting the tool call or exceeding 48 KiB.
  const chat::ToolUsePart tiny_tool{.id = "t1", .name = "f", .input_json = "{}"};
  backend.Configure(/*chunks=*/64, /*chunk_bytes=*/256, /*reasoning=*/false, tiny_tool);
  const std::string text_to_tool_resp = post_stream();
  EXPECT_THAT(text_to_tool_resp, HasSubstr("HTTP/1.1 200 OK"));
  EXPECT_THAT(text_to_tool_resp, HasSubstr("event: response.output_text.delta"));
  EXPECT_THAT(text_to_tool_resp, HasSubstr("event: response.failed"));
  EXPECT_THAT(text_to_tool_resp, Not(HasSubstr("event: response.completed")));
  EXPECT_THAT(text_to_tool_resp, Not(HasSubstr("function_call")));
  EXPECT_EQ(backend.chunks_sent(), 64U);
  EXPECT_FALSE(backend.tool_returned());
  EXPECT_LE(backend.peak_used(), kGrant);

  // 5. Reasoning-to-tool peak enforcement: 16 KiB of reasoning followed by a tool call
  //    must also fail cleanly with response.failed before emitting the tool call.
  backend.Configure(/*chunks=*/64, /*chunk_bytes=*/256, /*reasoning=*/true, tiny_tool);
  const std::string reasoning_to_tool_resp = post_stream();
  EXPECT_THAT(reasoning_to_tool_resp, HasSubstr("HTTP/1.1 200 OK"));
  EXPECT_THAT(reasoning_to_tool_resp, HasSubstr("event: response.reasoning_summary_text.delta"));
  EXPECT_THAT(reasoning_to_tool_resp, HasSubstr("event: response.failed"));
  EXPECT_THAT(reasoning_to_tool_resp, Not(HasSubstr("event: response.completed")));
  EXPECT_THAT(reasoning_to_tool_resp, Not(HasSubstr("function_call")));
  EXPECT_EQ(backend.chunks_sent(), 64U);
  EXPECT_FALSE(backend.tool_returned());
  EXPECT_LE(backend.peak_used(), kGrant);

  // 6. Small text-to-tool fits comfortably within the 48 KiB grant and completes normally.
  backend.Configure(/*chunks=*/4, /*chunk_bytes=*/256, /*reasoning=*/false, tiny_tool);
  const std::string small_tool_resp = post_stream();
  EXPECT_THAT(small_tool_resp, HasSubstr("HTTP/1.1 200 OK"));
  EXPECT_THAT(small_tool_resp, HasSubstr("event: response.output_text.done"));
  EXPECT_THAT(small_tool_resp, HasSubstr("event: response.function_call_arguments.done"));
  EXPECT_THAT(small_tool_resp, HasSubstr("event: response.completed"));
  EXPECT_THAT(small_tool_resp, Not(HasSubstr("event: response.failed")));
  EXPECT_TRUE(backend.tool_returned());
  EXPECT_LE(backend.peak_used(), kGrant);

  const std::uint64_t one = 1;
  EXPECT_EQ(::write(wake_fd, &one, sizeof(one)), static_cast<ssize_t>(sizeof(one)));
  runner.join();
  ::close(wake_fd);
  EXPECT_EQ(mem->used(), 0U);
}

TEST(ResponsesApi, CodexPayloadNamespaceToolsWebSearchAndMetadata) {
  const std::string body = R"({
    "model": "alpha",
    "client_metadata": {"x-codex-turn-metadata": "{\"turn_id\":\"1\"}"},
    "include": ["reasoning.encrypted_content"],
    "prompt_cache_key": "codex-session-42",
    "parallel_tool_calls": true,
    "reasoning": {"effort": "high", "summary": "auto"},
    "store": false,
    "stream": true,
    "tool_choice": "auto",
    "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
    "tools": [
      {
        "type": "function",
        "name": "exec_command",
        "description": "Run a shell command",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}
      },
      {
        "type": "namespace",
        "name": "workspace",
        "description": "Workspace helpers",
        "tools": [
          {
            "type": "function",
            "name": "read_file",
            "description": "Read a file",
            "strict": true,
            "parameters": {
              "type": "object",
              "properties": {"path": {"type": "string"}},
              "required": ["path"],
              "additionalProperties": false
            }
          },
          {
            "type": "function",
            "name": "list_dir",
            "description": "List directory",
            "parameters": {"type": "object", "properties": {}}
          }
        ]
      },
      {"type": "web_search", "external_web_access": true}
    ]
  })";

  auto req = api::ParseResponsesRequest(body);
  ASSERT_TRUE(req.has_value()) << req.error().message;
  ASSERT_NE(req->tools, nullptr);
  EXPECT_EQ(req->tools->request.size(), 3U);
  const auto names = req->tools->request.ExposedNames();
  ASSERT_EQ(names.size(), 3U);
  EXPECT_EQ(names[0], "exec_command");
  EXPECT_EQ(names[1], "read_file");
  EXPECT_EQ(names[2], "list_dir");
  EXPECT_TRUE(req->tools->request.TemplateTools()[1].find("function")->find("strict")->boolean());
  // web_search is recorded in ignored; client_metadata, include, prompt_cache_key are known.
  ASSERT_EQ(req->ignored.size(), 1U);
  EXPECT_EQ(req->ignored[0], "tools.web_search");

  // web_search alone degrades cleanly to no declared tools (choice becomes kNone).
  auto web_only = api::ParseResponsesRequest(R"({
    "model": "alpha",
    "input": "hi",
    "tools": [{"type": "web_search"}],
    "tool_choice": "auto"
  })");
  ASSERT_TRUE(web_only.has_value()) << web_only.error().message;
  ASSERT_NE(web_only->tools, nullptr);
  EXPECT_EQ(web_only->tools->request.size(), 0U);
  EXPECT_EQ(web_only->tools->request.choice().kind, chat::ToolChoiceKind::kNone);
  ASSERT_EQ(web_only->ignored.size(), 1U);
  EXPECT_EQ(web_only->ignored[0], "tools.web_search");

  // Unknown tool type still fails with 400.
  auto bad_type = api::ParseResponsesRequest(R"({
    "model": "alpha",
    "input": "hi",
    "tools": [{"type": "code_interpreter"}]
  })");
  ASSERT_FALSE(bad_type.has_value());
  EXPECT_EQ(bad_type.error().status, 400);
  EXPECT_EQ(bad_type.error().code, "unsupported_tool_type");

  // Unknown nested tool type inside namespace fails with 400.
  auto bad_ns_sub = api::ParseResponsesRequest(R"({
    "model": "alpha",
    "input": "hi",
    "tools": [{"type": "namespace", "name": "ns", "tools": [{"type": "web_search"}]}]
  })");
  ASSERT_FALSE(bad_ns_sub.has_value());
  EXPECT_EQ(bad_ns_sub.error().status, 400);
  EXPECT_EQ(bad_ns_sub.error().code, "unsupported_tool_type");

  // Duplicate tool name across top-level and namespace fails with 400.
  auto dup_ns = api::ParseResponsesRequest(R"({
    "model": "alpha",
    "input": "hi",
    "tools": [
      {"type": "function", "name": "dup", "parameters": {"type": "object"}},
      {"type": "namespace", "name": "ns", "tools": [
        {"type": "function", "name": "dup", "parameters": {"type": "object"}}
      ]}
    ]
  })");
  ASSERT_FALSE(dup_ns.has_value());
  EXPECT_EQ(dup_ns.error().status, 400);

  // Malformed client_metadata fails with 400.
  auto bad_meta = api::ParseResponsesRequest(R"({
    "model": "alpha",
    "input": "hi",
    "client_metadata": "not-an-object"
  })");
  ASSERT_FALSE(bad_meta.has_value());
  EXPECT_EQ(bad_meta.error().status, 400);
  EXPECT_EQ(bad_meta.error().param, "client_metadata");

  // Empty namespace.tools degrades to no tools (kNone); missing tools 400s.
  auto empty_ns = api::ParseResponsesRequest(R"({
    "model": "alpha",
    "input": "hi",
    "tools": [{"type": "namespace", "name": "empty", "tools": []}],
    "tool_choice": "auto"
  })");
  ASSERT_TRUE(empty_ns.has_value()) << empty_ns.error().message;
  ASSERT_NE(empty_ns->tools, nullptr);
  EXPECT_EQ(empty_ns->tools->request.size(), 0U);
  EXPECT_EQ(empty_ns->tools->request.choice().kind, chat::ToolChoiceKind::kNone);

  auto missing_ns_tools = api::ParseResponsesRequest(R"({
    "model": "alpha",
    "input": "hi",
    "tools": [{"type": "namespace", "name": "broken"}]
  })");
  ASSERT_FALSE(missing_ns_tools.has_value());
  EXPECT_EQ(missing_ns_tools.error().status, 400);

  // web_search alone with tool_choice="required" still refuses with 400.
  auto web_required = api::ParseResponsesRequest(R"({
    "model": "alpha",
    "input": "hi",
    "tools": [{"type": "web_search"}],
    "tool_choice": "required"
  })");
  ASSERT_FALSE(web_required.has_value());
  EXPECT_EQ(web_required.error().status, 400);

  // Namespace followed by a top-level function stays within RequestMemory budget.
  RequestMemory tight_mem(std::uint64_t{1} << 20U);
  auto ns_then_fn = api::ParseResponsesRequest(
      R"({
        "model": "alpha",
        "input": "hi",
        "tools": [
          {"type": "namespace", "name": "ns", "tools": [
            {"type": "function", "name": "a", "parameters": {"type": "object"}},
            {"type": "function", "name": "b", "parameters": {"type": "object"}}
          ]},
          {"type": "function", "name": "c", "parameters": {"type": "object"}}
        ]
      })",
      &tight_mem);
  ASSERT_TRUE(ns_then_fn.has_value()) << ns_then_fn.error().message;
  ASSERT_NE(ns_then_fn->tools, nullptr);
  EXPECT_EQ(ns_then_fn->tools->request.size(), 3U);
}

// ---------------------------------------------------------------------------
// P1-2: Persistent 0600 reasoning signing key across restarts (D-105)
// ---------------------------------------------------------------------------

TEST(ReasoningSig, PersistentKeyReloadAndMode0600) {
  namespace fs = std::filesystem;
  const fs::path temp_root =
      fs::path(::testing::TempDir()) /
      std::format("llmp-rsig-test-{}", static_cast<unsigned long>(::getpid()));
  std::error_code ec;
  fs::remove_all(temp_root, ec);
  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      api::SetReasoningSigningKey({});
      std::error_code ignore;
      fs::remove_all(dir, ignore);
    }
  } cleanup{temp_root};

  // First boot: creates `<spill>/conversations/.reasoning_sig_key` with mode 0600.
  auto init1 = api::InitPersistentReasoningSigningKey(temp_root);
  ASSERT_TRUE(init1.has_value()) << init1.error();

  const fs::path key_path = temp_root / "conversations" / api::kReasoningSigKeyFilename;
  ASSERT_TRUE(fs::is_regular_file(key_path));
  EXPECT_EQ(fs::file_size(key_path), 32U);
  struct stat st{};
  ASSERT_EQ(::stat(key_path.c_str(), &st), 0);
  EXPECT_EQ(st.st_mode & 0777U, 0600U);

  const std::string conv_scope = api::MakeConversationScope("qwen2", "sess-42");
  const api::ReasoningSigContext ctx{
      .principal_scope = "local",
      .conversation_scope = conv_scope,
  };
  const std::string sig = api::SignReasoningBlock(ctx, "chain-of-thought step 1");
  ASSERT_TRUE(api::VerifyReasoningBlock(ctx, "chain-of-thought step 1", sig));

  // Simulate process restart by reverting to the ephemeral secret: old signature fails.
  api::SetReasoningSigningKey({});
  EXPECT_FALSE(api::VerifyReasoningBlock(ctx, "chain-of-thought step 1", sig));

  // Reload persisted key from disk: original signature verifies again.
  auto init2 = api::InitPersistentReasoningSigningKey(temp_root);
  ASSERT_TRUE(init2.has_value()) << init2.error();
  EXPECT_TRUE(api::VerifyReasoningBlock(ctx, "chain-of-thought step 1", sig));
  EXPECT_EQ(api::SignReasoningBlock(ctx, "chain-of-thought step 1"), sig);
}

// ---------------------------------------------------------------------------
// P0-1: GrammarConstraint::PrepareNextBitmask() overlap & invalidation
// ---------------------------------------------------------------------------

TEST(GrammarConstraintTest, PrepareNextBitmaskOverlapsAndInvalidates) {
  grammar::RawVocabularySpec vspec;
  vspec.tokens = {
      "<eos>", "{", "}", "\"", ":", ",", " ", "answer", "count", "ok", "1", "2", "hello",
  };
  vspec.stop_token_ids = {0};
  auto vocab_info = grammar::VocabularyAdapter::FromRaw(vspec);
  ASSERT_TRUE(vocab_info.has_value()) << vocab_info.error().message;

  const grammar::GrammarSpec spec{
      .kind = grammar::GrammarKind::kJsonSchema,
      .schema_json = R"({
        "type": "object",
        "properties": {
          "answer": {"type": "string"},
          "count": {"type": "integer"}
        },
        "required": ["answer", "count"],
        "additionalProperties": false
      })",
      .strict_mode = true,
      .any_whitespace = true,
  };
  auto compiled = SharedGrammarCompiler().CompileAsync(*vocab_info, spec).Wait();
  ASSERT_TRUE(compiled.has_value()) << compiled.error().message;

  auto constraint = GrammarConstraint::Create(*compiled);
  ASSERT_TRUE(constraint.has_value()) << constraint.error();
  EXPECT_FALSE(constraint->bitmask_ready());

  // Pre-fill bitmask (simulating overlap while GPU step runs).
  EXPECT_TRUE(constraint->PrepareNextBitmask());
  EXPECT_TRUE(constraint->bitmask_ready());
  // Calling PrepareNextBitmask again is idempotent.
  EXPECT_TRUE(constraint->PrepareNextBitmask());
  EXPECT_TRUE(constraint->bitmask_ready());

  // MaskLogits reuses the pre-filled bitmask and masks disallowed tokens (e.g. "hello").
  std::vector<float> logits(vspec.tokens.size(), 1.0F);
  EXPECT_TRUE(constraint->MaskLogits(logits));
  EXPECT_TRUE(std::isfinite(logits[1]));    // "{" is allowed
  EXPECT_FALSE(std::isfinite(logits[12]));  // "hello" is masked to -inf

  // AcceptToken invalidates the cached bitmask.
  ASSERT_TRUE(constraint->AcceptToken(1));  // "{"
  EXPECT_FALSE(constraint->bitmask_ready());

  // Prepare again, then Rollback invalidates.
  EXPECT_TRUE(constraint->PrepareNextBitmask());
  EXPECT_TRUE(constraint->bitmask_ready());
  ASSERT_TRUE(constraint->Rollback(1).has_value());
  EXPECT_FALSE(constraint->bitmask_ready());

  // Prepare again, then Reset invalidates.
  EXPECT_TRUE(constraint->PrepareNextBitmask());
  EXPECT_TRUE(constraint->bitmask_ready());
  constraint->Reset();
  EXPECT_FALSE(constraint->bitmask_ready());
}

TEST(ConstrainedOutput, RejectsStopWithStructuredOutputAcrossApisAndModes) {
  // Chat Completions: response_format json_schema + stop (streaming and non-streaming).
  for (const bool stream : {false, true}) {
    const std::string body = std::format(R"({{
      "model": "alpha",
      "stream": {},
      "stop": "}}",
      "response_format": {{
        "type": "json_schema",
        "json_schema": {{
          "name": "num",
          "strict": true,
          "schema": {{
            "type": "object",
            "properties": {{"n": {{"type": "integer"}}}},
            "required": ["n"],
            "additionalProperties": false
          }}
        }}
      }},
      "messages": [{{"role": "user", "content": "hi"}}]
    }})",
                                         stream ? "true" : "false");
    auto parsed = api::ParseChatRequest(body);
    ASSERT_FALSE(parsed.has_value());
    EXPECT_EQ(parsed.error().status, 400);
    EXPECT_EQ(parsed.error().param, "stop");
    EXPECT_EQ(parsed.error().code, "incompatible_stop_with_structured_output");
  }

  // Chat Completions: empty stop array is a no-op and allowed with structured output.
  {
    auto parsed = api::ParseChatRequest(R"({
      "model": "alpha",
      "stop": [],
      "response_format": {"type": "json_object"},
      "messages": [{"role": "user", "content": "hi"}]
    })");
    ASSERT_TRUE(parsed.has_value()) << parsed.error().message;
    EXPECT_EQ(parsed->stop, nullptr);
  }

  // Messages: empty stop_sequences array is a no-op and allowed with structured output.
  {
    auto parsed = api::ParseMessagesRequest(R"({
      "model": "alpha",
      "max_tokens": 64,
      "stop_sequences": [],
      "output_config": {"format": {"type": "json_object"}},
      "messages": [{"role": "user", "content": "hi"}]
    })");
    ASSERT_TRUE(parsed.has_value()) << parsed.error().message;
    EXPECT_EQ(parsed->stop, nullptr);
  }

  // Chat Completions: response_format json_object + stop array.
  {
    auto parsed = api::ParseChatRequest(R"({
      "model": "alpha",
      "stop": ["}"],
      "response_format": {"type": "json_object"},
      "messages": [{"role": "user", "content": "hi"}]
    })");
    ASSERT_FALSE(parsed.has_value());
    EXPECT_EQ(parsed.error().status, 400);
    EXPECT_EQ(parsed.error().param, "stop");
    EXPECT_EQ(parsed.error().code, "incompatible_stop_with_structured_output");
  }

  // Chat Completions: structured_outputs.json + stop.
  {
    auto parsed = api::ParseChatRequest(R"({
      "model": "alpha",
      "stop": "}",
      "structured_outputs": {"json": {"type": "object", "properties": {"n": {"type": "integer"}}}},
      "messages": [{"role": "user", "content": "hi"}]
    })");
    ASSERT_FALSE(parsed.has_value());
    EXPECT_EQ(parsed.error().status, 400);
    EXPECT_EQ(parsed.error().param, "stop");
    EXPECT_EQ(parsed.error().code, "incompatible_stop_with_structured_output");
  }

  // Messages: output_config.format + stop_sequences (streaming and non-streaming).
  for (const bool stream : {false, true}) {
    const std::string body = std::format(R"({{
      "model": "alpha",
      "max_tokens": 64,
      "stream": {},
      "stop_sequences": ["}}"],
      "output_config": {{
        "format": {{
          "type": "json_schema",
          "schema": {{
            "type": "object",
            "properties": {{"n": {{"type": "integer"}}}},
            "required": ["n"],
            "additionalProperties": false
          }}
        }}
      }},
      "messages": [{{"role": "user", "content": "hi"}}]
    }})",
                                         stream ? "true" : "false");
    auto parsed = api::ParseMessagesRequest(body);
    ASSERT_FALSE(parsed.has_value());
    EXPECT_EQ(parsed.error().status, 400);
    EXPECT_EQ(parsed.error().param, "stop_sequences");
    EXPECT_EQ(parsed.error().code, "incompatible_stop_with_structured_output");
  }

  // End-to-end HTTP loopback check on api::Server: both streaming and non-streaming
  // return HTTP 400 with incompatible_stop_with_structured_output instead of 200 OK.
  ResponsesFakeBackend backend;
  api::ServerOptions opts;
  opts.bind = {config::ClientEndpoint{.address = "127.0.0.1", .port = 0}};
  api::Server server(backend, std::move(opts));
  auto ports = server.Listen();
  ASSERT_TRUE(ports.has_value()) << ports.error();
  ASSERT_EQ(ports->size(), 1U);
  const std::uint16_t port = (*ports)[0];

  const int wake_fd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  ASSERT_GE(wake_fd, 0);
  std::thread runner([&] {
    (void)server.Run(wake_fd, [&] {
      std::uint64_t v = 0;
      return ::read(wake_fd, &v, sizeof(v)) > 0;
    });
  });

  const auto post_to = [&](std::string_view path, std::string_view body) {
    return HttpExchange(port, std::format("POST {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                                          "Content-Type: application/json\r\nContent-Length: {}\r\n"
                                          "Connection: close\r\n\r\n{}",
                                          path, port, body.size(), body));
  };

  for (const bool stream : {false, true}) {
    const std::string chat_body = std::format(R"({{
      "model": "alpha",
      "stream": {},
      "stop": "}}",
      "response_format": {{"type": "json_object"}},
      "messages": [{{"role": "user", "content": "hi"}}]
    }})",
                                              stream ? "true" : "false");
    const std::string chat_resp = post_to("/v1/chat/completions", chat_body);
    EXPECT_THAT(chat_resp, HasSubstr("HTTP/1.1 400 Bad Request"));
    EXPECT_THAT(chat_resp, HasSubstr("incompatible_stop_with_structured_output"));

    const std::string msg_body = std::format(R"({{
      "model": "alpha",
      "max_tokens": 32,
      "stream": {},
      "stop_sequences": ["}}"],
      "output_config": {{"format": {{"type": "json_object"}}}},
      "messages": [{{"role": "user", "content": "hi"}}]
    }})",
                                             stream ? "true" : "false");
    const std::string msg_resp = post_to("/v1/messages", msg_body);
    EXPECT_THAT(msg_resp, HasSubstr("HTTP/1.1 400 Bad Request"));
    EXPECT_THAT(msg_resp, HasSubstr("invalid_request_error"));
    EXPECT_THAT(msg_resp,
                HasSubstr("stop_sequences cannot be combined with structured output constraints"));
  }

  const std::uint64_t one = 1;
  EXPECT_EQ(::write(wake_fd, &one, sizeof(one)), static_cast<ssize_t>(sizeof(one)));
  runner.join();
  ::close(wake_fd);
}

TEST(ConstrainedOutput, StrictToolChoiceValidationAndArgumentCheck) {
  // tool_choice: auto with strict: true tool is refused.
  {
    auto req = api::ParseChatRequest(R"({
      "model": "alpha",
      "tool_choice": "auto",
      "tools": [{
        "type": "function",
        "function": {
          "name": "get_weather",
          "strict": true,
          "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": false
          }
        }
      }],
      "messages": [{"role": "user", "content": "weather?"}]
    })");
    ASSERT_TRUE(req.has_value()) << req.error().message;
    auto err = ValidateStrictToolChoice(*req);
    ASSERT_TRUE(err.has_value());
    EXPECT_EQ(err->status, 400);
    EXPECT_EQ(err->code, "unsupported_strict_tool_choice");
    EXPECT_EQ(err->param, "tool_choice");
  }

  // tool_choice: required with multiple tools where one is strict: true is refused.
  {
    auto req = api::ParseChatRequest(R"({
      "model": "alpha",
      "tool_choice": "required",
      "tools": [
        {"type": "function", "function": {"name": "a", "strict": true, "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": false}}},
        {"type": "function", "function": {"name": "b", "parameters": {"type": "object", "properties": {}}}}
      ],
      "messages": [{"role": "user", "content": "hi"}]
    })");
    ASSERT_TRUE(req.has_value()) << req.error().message;
    auto err = ValidateStrictToolChoice(*req);
    ASSERT_TRUE(err.has_value());
    EXPECT_EQ(err->status, 400);
    EXPECT_EQ(err->code, "unsupported_strict_tool_choice");
  }

  // Named strict tool is accepted and ValidateStrictToolArguments blocks {}.
  {
    auto req = api::ParseChatRequest(R"({
      "model": "alpha",
      "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
      "tools": [{
        "type": "function",
        "function": {
          "name": "get_weather",
          "strict": true,
          "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": false
          }
        }
      }],
      "messages": [{"role": "user", "content": "weather?"}]
    })");
    ASSERT_TRUE(req.has_value()) << req.error().message;
    EXPECT_FALSE(ValidateStrictToolChoice(*req).has_value());
    auto spec = BuildGrammarSpec(*req);
    ASSERT_TRUE(spec.has_value());
    EXPECT_EQ(spec->kind, grammar::GrammarKind::kStrictToolArguments);

    grammar::RawVocabularySpec vspec;
    vspec.tokens = {"<eos>"};
    for (int c = 32; c < 127; ++c) {
      vspec.tokens.emplace_back(1, static_cast<char>(c));
    }
    vspec.stop_token_ids = {0};
    auto vocab = grammar::VocabularyAdapter::FromRaw(vspec);
    ASSERT_TRUE(vocab.has_value());
    auto compiled = SharedGrammarCompiler().Compile(*vocab, *spec);
    ASSERT_TRUE(compiled.has_value()) << compiled.error().message;

    EXPECT_FALSE(ValidateStrictToolArguments(*compiled, "{}"));
    EXPECT_FALSE(ValidateStrictToolArguments(*compiled, R"({"city":"Paris","extra":1})"));
    EXPECT_TRUE(ValidateStrictToolArguments(*compiled, R"({"city":"Paris"})"));
  }

  // Order-independent strict tool validation at top-level and nested objects,
  // plus rejection of unsupported sibling constraints alongside enum and allOf.
  {
    auto req = api::ParseChatRequest(R"({
      "model": "alpha",
      "tool_choice": {"type": "function", "function": {"name": "search"}},
      "tools": [{
        "type": "function",
        "function": {
          "name": "search",
          "strict": true,
          "parameters": {
            "type": "object",
            "properties": {
              "query": {"type": "string"},
              "limit": {"type": "integer", "minimum": 1},
              "range": {
                "type": "object",
                "properties": {
                  "start": {"type": "integer"},
                  "end": {"type": "integer"}
                },
                "required": ["start", "end"],
                "additionalProperties": false
              }
            },
            "required": ["query", "limit"],
            "additionalProperties": false
          }
        }
      }],
      "messages": [{"role": "user", "content": "search"}]
    })");
    ASSERT_TRUE(req.has_value()) << req.error().message;
    auto spec = BuildGrammarSpec(*req);
    ASSERT_TRUE(spec.has_value());

    grammar::RawVocabularySpec vspec;
    vspec.tokens = {"<eos>"};
    for (int c = 32; c < 127; ++c) {
      vspec.tokens.emplace_back(1, static_cast<char>(c));
    }
    vspec.stop_token_ids = {0};
    auto vocab = grammar::VocabularyAdapter::FromRaw(vspec);
    ASSERT_TRUE(vocab.has_value());
    auto compiled = SharedGrammarCompiler().Compile(*vocab, *spec);
    ASSERT_TRUE(compiled.has_value()) << compiled.error().message;

    // Both top-level orders and both nested orders must pass.
    EXPECT_TRUE(ValidateStrictToolArguments(*compiled, R"({"query":"Paris","limit":1})"));
    EXPECT_TRUE(ValidateStrictToolArguments(*compiled, R"({"limit":1,"query":"Paris"})"));
    EXPECT_TRUE(ValidateStrictToolArguments(
        *compiled, R"({"query":"Paris","limit":1,"range":{"start":1,"end":5}})"));
    EXPECT_TRUE(ValidateStrictToolArguments(
        *compiled, R"({"range":{"end":5,"start":1},"limit":1,"query":"Paris"})"));

    // Missing required, wrong type, and extra properties remain blocked.
    EXPECT_FALSE(ValidateStrictToolArguments(*compiled, R"({"query":"Paris"})"));
    EXPECT_FALSE(ValidateStrictToolArguments(*compiled, R"({"query":"Paris","limit":"one"})"));
    EXPECT_FALSE(
        ValidateStrictToolArguments(*compiled, R"({"query":"Paris","limit":1,"extra":true})"));
    EXPECT_FALSE(ValidateStrictToolArguments(
        *compiled, R"({"query":"Paris","limit":1,"range":{"start":1,"end":5,"x":0}})"));

    // Strict tool schemas with sibling constraints alongside enum or single-branch allOf
    // must be rejected at compile time (400 unsupported_schema).
    for (
        const std::string_view bad_params : {
            std::string_view(
                R"({"type":"object","properties":{"n":{"type":"integer","multipleOf":10,"enum":[3,10]}},"required":["n"],"additionalProperties":false})"),
            std::string_view(
                R"({"type":"object","properties":{"n":{"type":"integer","multipleOf":10,"allOf":[{"enum":[3,10]}]}},"required":["n"],"additionalProperties":false})"),
        }) {
      grammar::GrammarSpec bad_tool_spec{
          .kind = grammar::GrammarKind::kStrictToolArguments,
          .schema_json = std::string(bad_params),
          .strict_mode = true,
          .any_whitespace = true,
      };
      auto bad_compiled = SharedGrammarCompiler().Compile(*vocab, bad_tool_spec);
      ASSERT_FALSE(bad_compiled.has_value()) << bad_params;
      EXPECT_EQ(bad_compiled.error().code, grammar::ErrorCode::kUnsupportedSchema) << bad_params;

      grammar::GrammarSpec bad_json_spec{
          .kind = grammar::GrammarKind::kJsonSchema,
          .schema_json = std::string(bad_params),
          .strict_mode = true,
          .any_whitespace = true,
      };
      auto bad_json_compiled = SharedGrammarCompiler().Compile(*vocab, bad_json_spec);
      ASSERT_FALSE(bad_json_compiled.has_value()) << bad_params;
      EXPECT_EQ(bad_json_compiled.error().code, grammar::ErrorCode::kUnsupportedSchema)
          << bad_params;
    }

    // Strict structured responses must reject pattern+minLength and overlapping oneOf at admission.
    for (
        const std::string_view bad_schema : {
            std::string_view(
                R"({"type":"object","properties":{"s":{"type":"string","pattern":"^[a-z]+$","minLength":3}},"required":["s"],"additionalProperties":false})"),
            std::string_view(
                R"({"type":"object","properties":{"n":{"oneOf":[{"type":"integer","minimum":1},{"type":"integer","maximum":5}]}},"required":["n"],"additionalProperties":false})"),
        }) {
      const std::string body = std::format(R"({{
        "model": "alpha",
        "response_format": {{
          "type": "json_schema",
          "json_schema": {{"name": "strict_check", "strict": true, "schema": {}}}
        }},
        "messages": [{{"role": "user", "content": "hi"}}]
      }})",
                                           bad_schema);
      auto bad_req = api::ParseChatRequest(body);
      ASSERT_FALSE(bad_req.has_value()) << bad_schema;
      EXPECT_EQ(bad_req.error().status, 400) << bad_schema;
    }

    // Strict tool calls with prefix/suffix patterns (^https:// and [.]txt$) accept valid values.
    {
      auto pat_req = api::ParseChatRequest(R"({
        "model": "alpha",
        "tool_choice": {"type": "function", "function": {"name": "fetch_doc"}},
        "tools": [{
          "type": "function",
          "function": {
            "name": "fetch_doc",
            "strict": true,
            "parameters": {
              "type": "object",
              "properties": {
                "url": {"type": "string", "pattern": "^https://"},
                "filename": {"type": "string", "pattern": "[.]txt$"}
              },
              "required": ["url", "filename"],
              "additionalProperties": false
            }
          }
        }],
        "messages": [{"role": "user", "content": "fetch"}]
      })");
      ASSERT_TRUE(pat_req.has_value()) << pat_req.error().message;
      auto tool_spec = BuildGrammarSpec(*pat_req);
      ASSERT_TRUE(tool_spec.has_value());
      auto tool_compiled = SharedGrammarCompiler().Compile(*vocab, *tool_spec);
      ASSERT_TRUE(tool_compiled.has_value()) << tool_compiled.error().message;
      EXPECT_TRUE(ValidateStrictToolArguments(
          *tool_compiled, R"({"url":"https://example.com","filename":"report.txt"})"));
      EXPECT_FALSE(ValidateStrictToolArguments(
          *tool_compiled, R"({"url":"http://example.com","filename":"report.txt"})"));
      EXPECT_FALSE(ValidateStrictToolArguments(
          *tool_compiled, R"({"url":"https://example.com","filename":"report.txt.bak"})"));
    }

    // Strict tool calls with ^SELECT pattern must accept valid JSON-escaped newlines and quotes.
    {
      auto sql_req = api::ParseChatRequest(R"({
        "model": "alpha",
        "tool_choice": {"type": "function", "function": {"name": "run_sql"}},
        "tools": [{
          "type": "function",
          "function": {
            "name": "run_sql",
            "strict": true,
            "parameters": {
              "type": "object",
              "properties": {
                "sql": {"type": "string", "pattern": "^SELECT "}
              },
              "required": ["sql"],
              "additionalProperties": false
            }
          }
        }],
        "messages": [{"role": "user", "content": "query"}]
      })");
      ASSERT_TRUE(sql_req.has_value()) << sql_req.error().message;
      auto sql_spec = BuildGrammarSpec(*sql_req);
      ASSERT_TRUE(sql_spec.has_value());
      auto sql_compiled = SharedGrammarCompiler().Compile(*vocab, *sql_spec);
      ASSERT_TRUE(sql_compiled.has_value()) << sql_compiled.error().message;

      for (const std::string& ok_args : {
               std::string(R"({"sql":"SELECT * FROM users"})"),
               std::string(R"({"sql":"SELECT *\nFROM users"})"),
               std::string(R"({"sql":"SELECT \"city\" FROM areas"})"),
           }) {
        EXPECT_TRUE(ValidateStrictToolArguments(*sql_compiled, ok_args)) << ok_args;
        auto m = grammar::GrammarMatcher::Create(*sql_compiled);
        ASSERT_TRUE(m.has_value());
        EXPECT_TRUE(m->AcceptString(ok_args)) << ok_args;
        EXPECT_TRUE(m->AcceptToken(0)) << ok_args;
        EXPECT_TRUE(m->IsTerminated()) << ok_args;
      }
      EXPECT_FALSE(ValidateStrictToolArguments(*sql_compiled, R"({"sql":"DELETE FROM users"})"));
    }
  }
}

}  // namespace
}  // namespace llmp::runtime
