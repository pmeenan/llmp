// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The chat route (D-097 as amended 2026-09-28; runtime/api.h, http.h,
// binding.h, api_server.h): request parsing and every intake bound, the
// unknown fields' names, the output's stop strings and reasoning split,
// the JSON shapes, the bind resolution over fake interface lists and the
// Host and Origin guard, and the server end to end over real loopback
// sockets with a fake backend: routes, browser guards, HTTP bounds,
// timeouts, keep-alive, pipelining, idle connections, the queue,
// keepalive comments, slow clients, streaming and errors after the
// headers, and the progress watchdog and scaled deadlines (watchdog.h).

#include "runtime/api.h"

#include <arpa/inet.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <malloc.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/media.h"
#include "base/trace.h"
#include "catalog/catalog.h"
#include "chat/audio.h"
#include "chat/document_intake.h"
#include "chat/image_decode.h"
#include "chat/media_decode.h"
#include "chat/media_intake.h"
#include "config/node_config.h"
#include "model/image_pipeline.h"
#include "platform/interfaces.h"
#include "runtime/api_files.h"
#include "runtime/api_openapi.h"
#include "runtime/api_responses.h"
#include "runtime/api_server.h"
#include "runtime/api_server_internal.h"
#include "runtime/binding.h"
#include "runtime/completion_tokens.h"
#include "runtime/decision_record.h"
#include "runtime/fit_memo.h"
#include "runtime/hang_ladder.h"
#include "runtime/http.h"
#include "runtime/intake_limits.h"
#include "runtime/metrics.h"
#include "runtime/pdf_extract.h"
#include "runtime/retention_index.h"
#include "runtime/retention_release.h"
#include "runtime/warm_jobs.h"
#include "runtime/watchdog.h"
#include "spec/decision.h"
#include "spec/mappings/clef.h"
#include "support/audio_pipeline.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/unicode.h"

namespace {

namespace api = llmp::runtime::api;
namespace json = llmp::base::json;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::EndsWith;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::StartsWith;

// A body's parse result: the request, or the error's status and message.
std::expected<api::ChatRequest, api::Error> Parse(std::string_view body) {
  return api::ParseChatRequest(body);
}

std::string ErrorOf(std::string_view body) {
  auto r = Parse(body);
  if (r.has_value()) {
    return "(accepted)";
  }
  return std::format("{} {} [{}]", r.error().status, r.error().message, r.error().param);
}

// The member at `path` below `v`, which the test expects; a missing one
// fails the test and yields the last value found.
json::Value In(json::Value v, std::initializer_list<std::string_view> path) {
  for (const std::string_view name : path) {
    const std::optional<json::Value> found = v.find(name);
    if (!found.has_value()) {
      ADD_FAILURE() << "no member " << name;
      return v;
    }
    v = *found;
  }
  return v;
}

constexpr std::string_view kMinimal =
    R"({"model":"m","messages":[{"role":"user","content":"hi"}]})";

std::string WithField(std::string_view field) {
  return std::format(R"({{"model":"m","messages":[{{"role":"user","content":"hi"}}],{}}})", field);
}

// One literal response's most in the parsing and admission tests (the
// server's is its request memory's capacity).
constexpr std::size_t kResponse = std::size_t{64} << 20U;

TEST(ChatRequest, ModifiersValidateEveryField) {
  auto req = Parse(WithField(
      R"("presence_penalty":-2,"frequency_penalty":2,"repetition_penalty":0.5,"logit_bias":{"1":100,"0":-100},"typical_p":0.6,"dry_multiplier":1,"dry_base":2,"dry_allowed_length":3,"dry_penalty_last_n":8)"));
  ASSERT_TRUE(req);
  EXPECT_TRUE(req->modifiers.active());
  EXPECT_EQ(req->modifiers.bias.size(), 2U);
  EXPECT_EQ(req->modifiers.typical_p, 0.6);
  for (auto field :
       {R"("frequency_penalty":-2.01)", R"("typical_p":0)", R"("typical_p":1.01)",
        R"("dry_multiplier":-1)", R"("dry_base":0)", R"("dry_allowed_length":2.1)",
        R"("dry_penalty_last_n":-1)", R"("logit_bias":{"-1":1})", R"("logit_bias":{"2x":1})",
        R"("logit_bias":{"2147483648":1})", R"("logit_bias":{"1":1,"01":2})",
        R"("logit_bias":{"1":-101})", R"("logit_bias":{"1":1e999})"}) {
    auto bad = Parse(WithField(field));
    ASSERT_FALSE(bad) << field;
    EXPECT_EQ(bad.error().status, 400);
  }
}

TEST(ChatRequest, ReadsTheHonoredFields) {
  auto minimal = Parse(kMinimal);
  ASSERT_TRUE(minimal.has_value());
  EXPECT_EQ(minimal->model, "m");
  ASSERT_EQ(minimal->messages.size(), 1U);
  EXPECT_EQ(minimal->messages[0].content.text().value(), "hi");
  EXPECT_FALSE(minimal->max_tokens.has_value());
  EXPECT_EQ(minimal->temperature, 1.0);
  EXPECT_EQ(minimal->top_p, 1.0);
  EXPECT_FALSE(minimal->stream);

  auto full = Parse(R"({"model":"deepseek","messages":[
      {"role":"developer","content":"be brief"},
      {"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b","cache_control":{}}]},
      {"role":"assistant","content":"c","reasoning_content":"r","refusal":null,"annotations":[]},
      {"role":"user","content":"d","name":"pat"}],
    "max_completion_tokens":32,"temperature":0,"top_p":0.5,"seed":-1,"stop":["x","yz"],
    "stream":true,"stream_options":{"include_usage":true},"n":1,"presence_penalty":0,
    "logprobs":false,"tools":[],"tool_choice":"none","response_format":{"type":"text"},
    "user":"u","metadata":{"k":"v"},"store":false,"parallel_tool_calls":true,
    "prompt_cache_key":"p","frequency_penalty":null})");
  ASSERT_TRUE(full.has_value()) << full.error().message;
  EXPECT_EQ(full->messages[0].role, api::Role::kSystem);
  const auto* parts = full->messages[1].content.parts();
  ASSERT_NE(parts, nullptr);
  ASSERT_EQ(parts->size(), 2U);
  EXPECT_EQ(std::get<llmp::chat::TextPart>((*parts)[0]).text, "a");
  EXPECT_EQ(std::get<llmp::chat::TextPart>((*parts)[1]).text, "b");
  EXPECT_EQ(full->messages[2].role, api::Role::kAssistant);
  EXPECT_EQ(full->messages[2].reasoning, std::optional<std::string>("r"));
  EXPECT_EQ(full->max_tokens, std::optional<std::uint32_t>(32));
  EXPECT_EQ(full->temperature, 0.0);
  EXPECT_EQ(full->top_p, 0.5);
  EXPECT_EQ(full->seed, std::optional<std::uint64_t>(~std::uint64_t{0}));
  ASSERT_NE(full->stop, nullptr);
  EXPECT_EQ(full->stop->count(), 2U);
  EXPECT_EQ(full->stop->longest(), 2U);
  api::OutputText at_yz(full->stop);
  EXPECT_EQ(at_yz.Content("abyzc").content, "ab");
  EXPECT_TRUE(full->stream);
  EXPECT_TRUE(full->include_usage);
  auto one_stop = Parse(WithField(R"("stop":"end","max_tokens":5,"max_completion_tokens":5)"));
  ASSERT_TRUE(one_stop.has_value());
  ASSERT_NE(one_stop->stop, nullptr);
  EXPECT_EQ(one_stop->stop->count(), 1U);
  EXPECT_EQ(one_stop->stop->longest(), 3U);
  EXPECT_EQ(Parse(kMinimal)->stop, nullptr);
  EXPECT_EQ(one_stop->max_tokens, std::optional<std::uint32_t>(5));
}

// chat_template_kwargs (slice CTK): an object, its typed entries checked at
// parse; whether the model's template reads a name is checked when the
// request is prepared (service_request.cc).
TEST(ChatRequest, ChatTemplateKwargsAreTypedAtParse) {
  const auto ok = Parse(R"({"model":"m","messages":[{"role":"user","content":"x"}],
      "chat_template_kwargs":{"enable_thinking":false,"reasoning_effort":"low","anything":{"k":[1,"a"]}}})");
  ASSERT_TRUE(ok);
  ASSERT_NE(ok->template_kwargs, nullptr);
  EXPECT_EQ(ok->template_kwargs->root().size(), 3U);
  EXPECT_TRUE(ok->ignored.empty());
  EXPECT_THAT(ErrorOf(WithField(R"("chat_template_kwargs":[])")),
              HasSubstr("[chat_template_kwargs]"));
  EXPECT_THAT(ErrorOf(WithField(R"("chat_template_kwargs":{"enable_thinking":"no"})")),
              HasSubstr("chat_template_kwargs.enable_thinking must be a boolean"));
  EXPECT_THAT(ErrorOf(WithField(R"("chat_template_kwargs":{"reasoning_effort":"huge"})")),
              HasSubstr("reasoning_effort"));
  EXPECT_THAT(ErrorOf(WithField(R"("chat_template_kwargs":{"messages":[]})")),
              HasSubstr("set by the request itself"));
  const auto none = Parse(R"({"model":"m","messages":[{"role":"user","content":"x"}],
      "chat_template_kwargs":null})");
  ASSERT_TRUE(none);
  EXPECT_EQ(none->template_kwargs, nullptr);
}

TEST(ChatRequest, RefusesWhatItDoesNotHonor) {
  EXPECT_THAT(ErrorOf("{"), StartsWith("400 the body is not valid JSON"));
  EXPECT_THAT(ErrorOf("[]"), StartsWith("400 the body must be a JSON object"));
  EXPECT_THAT(ErrorOf(R"({"messages":[{"role":"user","content":"x"}]})"), HasSubstr("[model]"));
  EXPECT_THAT(ErrorOf(R"({"model":"m"})"), HasSubstr("[messages]"));
  // Known fields that ask for what the route does not do are refused, and
  // OpenRouter's transforms and plugins whatever their value (D-046).
  EXPECT_THAT(ErrorOf(WithField(R"("transforms":["middle-out"])")), HasSubstr("[transforms]"));
  EXPECT_THAT(ErrorOf(WithField(R"("transforms":null)")), HasSubstr("[transforms]"));
  EXPECT_THAT(ErrorOf(WithField(R"("plugins":[])")), HasSubstr("[plugins]"));
  EXPECT_THAT(ErrorOf(WithField(R"("n":17)")), HasSubstr("[n]"));
  // Chat logprobs (T6a-4): honored, in OpenAI's range, never alone.
  EXPECT_THAT(ErrorOf(WithField(R"("top_logprobs":2)")), HasSubstr("[top_logprobs]"));
  EXPECT_THAT(ErrorOf(WithField(R"("logprobs":false,"top_logprobs":2)")),
              HasSubstr("[top_logprobs]"));
  EXPECT_THAT(ErrorOf(WithField(R"("logprobs":true,"top_logprobs":21)")),
              HasSubstr("[top_logprobs]"));
  EXPECT_THAT(ErrorOf(WithField(R"("logprobs":true,"top_logprobs":-1)")),
              HasSubstr("[top_logprobs]"));
  EXPECT_THAT(ErrorOf(WithField(R"("logprobs":true,"top_logprobs":1.5)")),
              HasSubstr("[top_logprobs]"));
  EXPECT_THAT(ErrorOf(WithField(R"("logprobs":1)")), HasSubstr("[logprobs]"));
  EXPECT_THAT(ErrorOf(WithField(R"("presence_penalty":2.5)")), HasSubstr("[presence_penalty]"));
  EXPECT_THAT(ErrorOf(WithField(R"("repetition_penalty":0)")), HasSubstr("[repetition_penalty]"));
  EXPECT_THAT(ErrorOf(WithField(R"("tools":[{"type":"function"}])")), HasSubstr("[tools]"));
  EXPECT_THAT(ErrorOf(WithField(R"("tool_choice":"required")")), HasSubstr("[tool_choice]"));
  EXPECT_THAT(ErrorOf(WithField(R"("response_format":{"type":"xml"})")),
              HasSubstr("[response_format]"));
  EXPECT_THAT(ErrorOf(WithField(R"("logit_bias":{"1":101})")), HasSubstr("[logit_bias]"));
  EXPECT_THAT(ErrorOf(WithField(R"("modalities":["text","audio"])")), HasSubstr("[modalities]"));
  EXPECT_THAT(ErrorOf(WithField(R"("audio":{"voice":"x"})")), HasSubstr("[audio]"));
  EXPECT_THAT(ErrorOf(WithField(R"("store":true)")), HasSubstr("[store]"));
  EXPECT_THAT(ErrorOf(WithField(R"("stream":"yes")")), HasSubstr("[stream]"));
  EXPECT_THAT(ErrorOf(WithField(R"("stream_options":{"include_usage":1})")),
              HasSubstr("[stream_options.include_usage]"));
  EXPECT_THAT(ErrorOf(WithField(R"("max_tokens":4,"max_completion_tokens":5)")),
              HasSubstr("[max_completion_tokens]"));
  EXPECT_THAT(ErrorOf(WithField(R"("top_k":-2)")), HasSubstr("[top_k]"));
  EXPECT_THAT(ErrorOf(WithField(R"("top_k":2147483648)")), HasSubstr("[top_k]"));
  EXPECT_THAT(ErrorOf(WithField(R"("top_k":1.5)")), HasSubstr("[top_k]"));
  EXPECT_THAT(ErrorOf(WithField(R"("min_p":1.01)")), HasSubstr("[min_p]"));
  EXPECT_THAT(ErrorOf(WithField(R"("min_p":-0.1)")), HasSubstr("[min_p]"));
  // Messages.
  EXPECT_THAT(ErrorOf(R"({"model":"m","messages":[]})"), HasSubstr("[messages]"));
  EXPECT_TRUE(Parse(R"({"model":"m","messages":[{"role":"tool","content":"x"}]})"));
  // Shared conversation preparation validates result association.
  EXPECT_THAT(ErrorOf(R"({"model":"m","messages":[{"role":"robot","content":"x"}]})"),
              HasSubstr("[messages[0].role]"));
  EXPECT_THAT(
      ErrorOf(R"({"model":"m","messages":[{"role":"user","content":[{"type":"image_url"}]}]})"),
      HasSubstr("[messages[0].content[0].type]"));
  EXPECT_THAT(ErrorOf(R"({"model":"m","messages":[{"role":"user"}]})"),
              HasSubstr("[messages[0].content]"));
  EXPECT_THAT(
      ErrorOf(R"({"model":"m","messages":[{"role":"assistant","content":"x","tool_calls":[{}]}]})"),
      HasSubstr("[messages[0].tool_calls[0]]"));
  EXPECT_THAT(ErrorOf(R"({"model":"m","messages":[
                 {"role":"assistant","content":"x","function_call":{"name":"f"}},
                 {"role":"user","content":"y"}]})"),
              HasSubstr("[messages[0].function_call]"));
  EXPECT_THAT(ErrorOf(R"({"model":"m","messages":[
                 {"role":"assistant","content":"x","audio":{"id":"a"}},
                 {"role":"user","content":"y"}]})"),
              HasSubstr("[messages[0].audio]"));
  EXPECT_THAT(ErrorOf(R"({"model":"m","messages":[
                 {"role":"assistant","content":null,"refusal":"no"},
                 {"role":"user","content":"y"}]})"),
              HasSubstr("[messages[0].refusal]"));
  auto prefix = api::ParseChatRequest(
      R"({"model":"m","messages":[{"role":"user","content":"a"},{"role":"assistant","content":"b"}]})");
  ASSERT_TRUE(prefix);
  EXPECT_TRUE(prefix->continue_assistant);
}

TEST(ChatRequest, AssistantContinuationRejectsGrammarAndConflictingPromptFlags) {
  const auto parse = [](std::string_view fields) {
    return api::ParseChatRequest(
        std::string(
            R"({"model":"m","messages":[{"role":"user","content":"a"},{"role":"assistant","content":"b"}],)") +
        std::string(fields) + "}");
  };
  EXPECT_TRUE(parse(R"("continue_final_message":true,"add_generation_prompt":false)"));
  for (
      auto fields :
      {R"("continue_final_message":false)", R"("add_generation_prompt":true)",
       R"("response_format":{"type":"json_object"})",
       R"("response_format":{"type":"json_schema","json_schema":{"name":"obj","schema":{"type":"object"}}})"}) {
    auto result = parse(fields);
    ASSERT_FALSE(result) << fields;
    EXPECT_EQ(result.error().status, 400);
  }
}

// Unknown fields are ignored and their names (never their values) kept,
// each once, with their place; known ones are not.
TEST(ChatRequest, IgnoresUnknownFieldsByName) {
  auto r = Parse(R"({"model":"m","frobnicate":{"deep":[1,2]},"zeta":null,"reasoning_effort":"low",
      "messages":[
        {"role":"system","content":"s","x_note":1},
        {"role":"assistant","content":"a","function_call":null,"audio":null,"refusal":null,
         "tool_calls":[],"annotations":[],"x_note":2},
        {"role":"user","content":[{"type":"text","text":"u","x_part":true}],"x_note":3}],
      "stream_options":{"include_usage":true,"x_opt":"v"},
      "top_k":40,"min_p":0.05,"repetition_penalty":1,"user":"u","frobnicate2":1})");
  ASSERT_TRUE(r.has_value()) << r.error().message;
  EXPECT_THAT(r->ignored, ::testing::UnorderedElementsAre("frobnicate", "zeta", "messages[].x_note",
                                                          "messages[].content[].x_part",
                                                          "stream_options.x_opt", "frobnicate2"));
  EXPECT_EQ(r->reasoning_effort, std::optional<std::string>("low"));
  EXPECT_EQ(r->top_k, 40U);
  EXPECT_FLOAT_EQ(static_cast<float>(r->min_p), 0.05F);
  EXPECT_TRUE(r->include_usage);
  auto off = Parse(WithField(R"("top_k":-1,"min_p":0)"));
  ASSERT_TRUE(off.has_value());
  EXPECT_EQ(off->top_k, 0U);
  EXPECT_TRUE(Parse(kMinimal)->ignored.empty());
  // A long name is cut at a character; a request's names are bounded.
  const std::string long_name = std::string(62, 'a') + "\xC3\xA9\xC3\xA9";
  auto cut = Parse(WithField(std::format(R"("{}":1)", long_name)));
  ASSERT_TRUE(cut.has_value());
  EXPECT_THAT(cut->ignored, ElementsAre(std::string(62, 'a') + "\xC3\xA9"));
  std::string many;
  for (std::size_t i = 0; i < api::kMaxIgnoredPerRequest + 10; ++i) {
    many += std::format(R"({}"u{}":0)", i == 0 ? "" : ",", i);
  }
  auto bounded = Parse(WithField(many));
  ASSERT_TRUE(bounded.has_value());
  EXPECT_EQ(bounded->ignored.size(), api::kMaxIgnoredPerRequest);
}

TEST(IgnoredFields, CountsNamesUpToItsSize) {
  api::IgnoredFields table;
  EXPECT_THAT(table.Record({"a", "b"}, 100), ElementsAre("a", "b"));
  EXPECT_THAT(table.Record({"a", "c"}, 200), ElementsAre("c"));
  auto doc = json::Parse(table.Json());
  ASSERT_TRUE(doc.has_value()) << table.Json();
  const json::Value a = In(doc->root(), {"data"}).at(0);
  EXPECT_EQ(In(a, {"name"}).string(), "a");
  EXPECT_EQ(In(a, {"count"}).int64(), 2);
  EXPECT_EQ(In(a, {"first_seen"}).int64(), 100);
  EXPECT_EQ(In(a, {"last_seen"}).int64(), 200);
  for (std::size_t i = 0; i < api::IgnoredFields::kMaxNames + 5; ++i) {
    (void)table.Record({std::format("n{}", i)}, 300);
  }
  auto full = json::Parse(table.Json());
  ASSERT_TRUE(full.has_value());
  EXPECT_EQ(In(full->root(), {"data"}).size(), api::IgnoredFields::kMaxNames);
  EXPECT_EQ(In(full->root(), {"unrecorded"}).int64(), 8);  // 3 names were in before
  EXPECT_THAT(table.Record({"a"}, 400), IsEmpty());        // a known name is still counted
}

// Every numeric bound that remains, at its edge and one past it; and the
// counts and sizes D-102 removed, well past their old caps.
TEST(ChatRequest, EnforcesItsBounds) {
  // Messages: any number, any size (the body bounds their bytes, the
  // model's context their tokens); at least one.
  const auto messages = [](std::size_t n, std::size_t bytes) {
    std::string list;
    for (std::size_t i = 0; i < n; ++i) {
      list += std::format(R"({}{{"role":"user","content":"{}"}})", i == 0 ? "" : ",",
                          std::string(bytes, 'a'));
    }
    return std::format(R"({{"model":"m","messages":[{}]}})", list);
  };
  const auto many = Parse(messages(5000, 1));  // was at most 1,024
  ASSERT_TRUE(many.has_value());
  EXPECT_EQ(many->messages.size(), 5000U);
  const auto large = Parse(messages(1, (std::size_t{8} << 20U) + 1));  // was at most 8 MiB
  ASSERT_TRUE(large.has_value());
  EXPECT_EQ(large->messages[0].content.PayloadBytes(), (std::size_t{8} << 20U) + 1);
  EXPECT_THAT(ErrorOf(R"({"model":"m","messages":[]})"), HasSubstr("[messages]"));
  // Parts: any number, joined.
  const auto parts = [](std::size_t n, std::size_t bytes) {
    std::string list;
    for (std::size_t i = 0; i < n; ++i) {
      list += std::format(R"({}{{"type":"text","text":"{}"}})", i == 0 ? "" : ",",
                          std::string(bytes, 'a'));
    }
    return std::format(R"({{"model":"m","messages":[{{"role":"user","content":[{}]}}]}})", list);
  };
  const auto joined = Parse(parts(1000, 3));  // was at most 64
  ASSERT_TRUE(joined.has_value());
  EXPECT_EQ(joined->messages[0].content.PayloadBytes(), 3000U);
  const auto halves = Parse(parts(2, (std::size_t{4} << 20U) + 1));
  ASSERT_TRUE(halves.has_value());
  EXPECT_EQ(halves->messages[0].content.PayloadBytes(), (std::size_t{8} << 20U) + 2);
  // The model's name.
  EXPECT_TRUE(Parse(std::format(R"({{"model":"{}","messages":[{{"role":"user","content":"x"}}]}})",
                                std::string(api::kMaxModelBytes, 'm')))
                  .has_value());
  EXPECT_THAT(
      ErrorOf(std::format(R"({{"model":"{}","messages":[{{"role":"user","content":"x"}}]}})",
                          std::string(api::kMaxModelBytes + 1, 'm'))),
      HasSubstr("[model]"));
  EXPECT_THAT(ErrorOf(R"({"model":"","messages":[{"role":"user","content":"x"}]})"),
              HasSubstr("[model]"));
  // Tokens (the type's range at parse; the model's context decides),
  // temperature, top_p, seed.
  EXPECT_TRUE(Parse(WithField(R"("max_tokens":262144)")).has_value());
  EXPECT_TRUE(Parse(WithField(R"("max_tokens":1048577)")).has_value());
  EXPECT_TRUE(Parse(WithField(R"("max_tokens":4294967295)")).has_value());
  EXPECT_THAT(ErrorOf(WithField(R"("max_tokens":4294967296)")), HasSubstr("[max_tokens]"));
  EXPECT_TRUE(Parse(WithField(R"("max_completion_tokens":4294967295)")).has_value());
  EXPECT_THAT(ErrorOf(WithField(R"("max_completion_tokens":4294967296)")),
              HasSubstr("[max_completion_tokens]"));
  EXPECT_THAT(ErrorOf(WithField(R"("max_tokens":0)")), HasSubstr("[max_tokens]"));
  EXPECT_THAT(ErrorOf(WithField(R"("max_tokens":1.5)")), HasSubstr("[max_tokens]"));
  EXPECT_TRUE(Parse(WithField(R"("temperature":2)")).has_value());
  EXPECT_THAT(ErrorOf(WithField(R"("temperature":2.01)")), HasSubstr("[temperature]"));
  EXPECT_THAT(ErrorOf(WithField(R"("temperature":-0.1)")), HasSubstr("[temperature]"));
  EXPECT_THAT(ErrorOf(WithField(R"("temperature":1e999)")), HasSubstr("[temperature]"));
  EXPECT_TRUE(Parse(WithField(R"("top_p":1)")).has_value());
  EXPECT_THAT(ErrorOf(WithField(R"("top_p":0)")), HasSubstr("[top_p]"));
  EXPECT_THAT(ErrorOf(WithField(R"("top_p":1.0001)")), HasSubstr("[top_p]"));
  // A top_p the sampler's float rounds to 0 would fail mid-generation.
  EXPECT_THAT(ErrorOf(WithField(R"("top_p":1e-50)")), HasSubstr("[top_p]"));
  EXPECT_TRUE(Parse(WithField(R"("top_p":1e-30)")).has_value());
  EXPECT_THAT(ErrorOf(WithField(R"("seed":9223372036854775808)")), HasSubstr("[seed]"));
  EXPECT_THAT(ErrorOf(WithField(R"("seed":1.0)")), HasSubstr("[seed]"));
  // Stop strings: any number and length (was at most 4 of 128 bytes); not
  // empty, which would match everywhere.
  std::string stops;
  for (int i = 0; i < 100; ++i) {
    stops += std::format(R"({}"s{}")", i == 0 ? "" : ",", i);
  }
  const auto hundred = Parse(WithField(std::format(R"("stop":[{}])", stops)));
  ASSERT_TRUE(hundred.has_value());
  ASSERT_NE(hundred->stop, nullptr);
  EXPECT_EQ(hundred->stop->count(), 100U);
  const auto long_stop =
      Parse(WithField(std::format(R"("stop":"{}")", std::string(std::size_t{1} << 20U, 's'))));
  ASSERT_TRUE(long_stop.has_value());
  ASSERT_NE(long_stop->stop, nullptr);
  EXPECT_EQ(long_stop->stop->longest(), std::size_t{1} << 20U);
  EXPECT_THAT(ErrorOf(WithField(R"("stop":[""])")), HasSubstr("[stop[0]]"));
  EXPECT_THAT(ErrorOf(WithField(R"("stop":"")")), HasSubstr("[stop]"));
  // JSON depth: the parser's stack bound, now 64 deep (a request's own
  // nesting is 5; metadata may nest further).
  const auto nested = [](std::size_t depth) {
    // metadata is the top object's member (depth 2), its "a" the third level.
    std::string deep(depth - 2, '[');
    deep += std::string(depth - 2, ']');
    return WithField(std::format(R"("metadata":{{"a":{}}})", deep));
  };
  EXPECT_TRUE(Parse(nested(api::kMaxJsonDepth)).has_value());
  EXPECT_THAT(ErrorOf(nested(api::kMaxJsonDepth + 1)), HasSubstr("not valid JSON"));
}

TEST(HttpRequest, ChecksTheCodingBodyCeilingFromTheHead) {
  const auto head = [](std::size_t bytes) {
    return std::format(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
        "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        bytes);
  };
  // The server's body limit (from the request memory and the largest
  // context, or [client] max_body_bytes), here DeepSeek V4's at 300,000
  // tokens beside ~15 GiB of state room on a Spark.
  const std::size_t most =
      llmp::runtime::DeriveIntakeLimits(std::uint64_t{256} << 20U, std::uint64_t{15} << 30U,
                                        llmp::runtime::ContextBodyBytes(300'000, 128), {})
          .max_body;
  EXPECT_EQ(most, (std::size_t{300'000} * 768) + (std::size_t{1} << 20U));  // was 16 MiB
  auto request = llmp::runtime::http::ParseHead(head(most), {.max_body_bytes = most});
  ASSERT_TRUE(request.has_value()) << request.error().message;
  EXPECT_EQ(request->body_bytes, most);
  EXPECT_TRUE(request->body.empty());
  request = llmp::runtime::http::ParseHead(head(most + 1), {.max_body_bytes = most});
  ASSERT_FALSE(request.has_value());
  EXPECT_EQ(request.error().status, 413);
  EXPECT_THAT(request.error().message, HasSubstr("max_body_bytes"));
}

// Expect: 100-continue is honoured on HTTP/1.1 only: an HTTP/1.0 client
// knows no interim responses, so its expectation is ignored (RFC 9110,
// section 10.1.1); another expectation is refused on either.
TEST(HttpRequest, IgnoresAContinueExpectationFromHttp10) {
  const auto head = [](std::string_view version, std::string_view expect) {
    return std::format(
        "POST /v1/chat/completions {}\r\nHost: localhost\r\nContent-Type: application/json\r\n"
        "Expect: {}\r\nContent-Length: 2\r\n\r\n",
        version, expect);
  };
  auto request = llmp::runtime::http::ParseHead(head("HTTP/1.1", "100-continue"), {});
  ASSERT_TRUE(request.has_value()) << request.error().message;
  EXPECT_TRUE(request->expect_continue);
  request = llmp::runtime::http::ParseHead(head("HTTP/1.0", "100-continue"), {});
  ASSERT_TRUE(request.has_value()) << request.error().message;
  EXPECT_FALSE(request->expect_continue);
  for (const std::string_view version : {"HTTP/1.0", "HTTP/1.1"}) {
    request = llmp::runtime::http::ParseHead(head(version, "something-else"), {});
    ASSERT_FALSE(request.has_value()) << version;
    EXPECT_EQ(request.error().status, 417);
  }
}

TEST(ChatRequest, AcceptsLargeCodingTextWithinBoundedIntake) {
  // A 12 MiB coding prompt with doubled JSON escaping: a 24 MiB body, past
  // the old 16 MiB and 8 MiB caps. This checks the byte envelope; the
  // selected model checks token counts later.
  const std::string content(std::size_t{12} << 20U, '\\');
  auto request =
      Parse(std::format(R"({{"model":"m","messages":[{{"role":"user","content":"{}"}}]}})",
                        std::string(std::size_t{24} << 20U, '\\')));
  ASSERT_TRUE(request.has_value()) << request.error().message;
  ASSERT_EQ(request->messages.size(), 1U);
  EXPECT_EQ(request->messages.front().content.text().value(), content);
  // Only what the body itself holds bounds its values: a token-ID prompt is
  // one value a token, and a 1,048,576-token one parses (was 262,144
  // values at most).
  std::string ids;
  ids.reserve(std::size_t{8} << 20U);
  for (int i = 0; i < 1'048'576; ++i) {
    ids += std::format("{}{}", i == 0 ? "" : ",", (std::int64_t{i} * 7919) % 100000);
  }
  auto literal = api::ParseCompletionRequest(
      std::format(R"({{"model":"m","prompt":[{}],"max_tokens":0}})", ids));
  ASSERT_TRUE(literal.has_value()) << literal.error().message;
  EXPECT_EQ(literal->token_ids.size(), 1'048'576U);
}

TEST(ChatRequest, ReadsLogprobs) {
  EXPECT_FALSE(Parse(WithField(R"("logprobs":false)"))->chat_logprobs.has_value());
  EXPECT_FALSE(Parse(WithField(R"("logprobs":null,"top_logprobs":null)"))->chat_logprobs);
  EXPECT_EQ(Parse(WithField(R"("logprobs":true)"))->chat_logprobs, std::optional<std::uint32_t>(0));
  EXPECT_EQ(Parse(WithField(R"("logprobs":true,"top_logprobs":20)"))->chat_logprobs,
            std::optional<std::uint32_t>(20));
  EXPECT_EQ(Parse(WithField(R"("logprobs":true,"top_logprobs":null)"))->chat_logprobs,
            std::optional<std::uint32_t>(0));
  EXPECT_TRUE(api::ParseCompletionRequest(
      R"({"model":"m","prompt":"x","typical_p":1,"dry_multiplier":0})"));
  EXPECT_FALSE(api::ParseCompletionRequest(R"({"model":"m","prompt":"x","typical_p":0.5})"));
  EXPECT_FALSE(api::ParseCompletionRequest(R"({"model":"m","prompt":"x","dry_multiplier":1})"));
  // The literal route's top_logprobs: only the no-op zero.
  EXPECT_TRUE(api::ParseCompletionRequest(R"({"model":"m","prompt":"x","top_logprobs":0})"));
  EXPECT_FALSE(api::ParseCompletionRequest(R"({"model":"m","prompt":"x","top_logprobs":1})"));
}

api::TokenLogprob Scored(std::int32_t id, std::string_view token, std::size_t text_bytes,
                         double logprob = -0.5) {
  api::TokenLogprob row{.id = id, .token = std::string(token), .logprob = logprob, .top = {}};
  row.raw = std::string(token);
  row.text_bytes = text_bytes;
  row.top.push_back({.id = id,
                     .token = std::string(token),
                     .logprob = logprob,
                     .rank = 1,
                     .raw = std::string(token)});
  return row;
}

std::vector<std::string> Tokens(const api::OutputText::Out& out) {
  std::vector<std::string> names;
  for (const auto& score : out.scores) names.push_back(score.token);
  return names;
}

TEST(OutputText, ReleasesScoresWithTheirText) {
  api::OutputText plain(std::vector<std::string>{});
  auto first = plain.Content("ab", {Scored(1, "a", 1), Scored(2, "b", 1)});
  EXPECT_EQ(first.content, "ab");
  EXPECT_THAT(Tokens(first), ElementsAre("a", "b"));
  // A token that adds no text yet (a split UTF-8 sequence) waits for the one
  // that completes it and goes with it.
  auto partial = plain.Content({}, {Scored(3, "\xE2", 0)});
  EXPECT_TRUE(partial.scores.empty());
  auto done = plain.Content("\xE2\x82\xAC", {Scored(4, "\x82\xAC", 3)});
  EXPECT_THAT(Tokens(done), ElementsAre("\xE2", "\x82\xAC"));
  EXPECT_TRUE(plain.Finish().scores.empty());
}

TEST(OutputText, ScoresFollowStopStrings) {
  api::OutputText text(std::vector<std::string>{"STOP"});
  // "ST" may begin the stop string: held, and the tokens that start inside
  // the held tail with it; one that starts before it (" ST") goes out with
  // the text it began.
  auto one = text.Content("Hi ST", {Scored(1, "Hi", 2), Scored(3, " ST", 3)});
  EXPECT_EQ(one.content, "Hi ");
  EXPECT_THAT(Tokens(one), ElementsAre("Hi", " ST"));
  // The stop string ends the answer: the tokens after it are not the answer's.
  auto two = text.Content("OP and", {Scored(4, "OP", 2), Scored(5, " and", 4)});
  EXPECT_EQ(two.content, "");
  EXPECT_TRUE(two.scores.empty());
  EXPECT_TRUE(text.stopped());
  EXPECT_TRUE(text.Content("x", {Scored(6, "x", 1)}).scores.empty());
  EXPECT_TRUE(text.Finish().scores.empty());
  // A held tail that never completes is released at the end with its scores.
  api::OutputText tail(std::vector<std::string>{"STOP"});
  auto held = tail.Content("abST", {Scored(1, "ab", 2), Scored(2, "ST", 2)});
  EXPECT_THAT(Tokens(held), ElementsAre("ab"));
  EXPECT_THAT(Tokens(tail.Finish()), ElementsAre("ST"));
}

TEST(OutputText, DroppedLeadingWhitespaceTakesItsScoresAlong) {
  api::OutputText text(std::vector<std::string>{});
  (void)text.Reasoning("thinking");
  EXPECT_TRUE(text.Content("\n\n", {Scored(1, "\n\n", 2)}).scores.empty());
  auto out = text.Content("Hi", {Scored(2, "Hi", 2)});
  EXPECT_EQ(out.content, "Hi");
  EXPECT_THAT(Tokens(out), ElementsAre("Hi"));
}

TEST(ApiJson, ChatLogprobsShape) {
  auto row = Scored(7, "caf", 3, -0.25);
  row.raw = "caf\xC3";  // a split UTF-8 sequence's raw bytes: the text is replaced, the bytes kept
  row.token = "caf\xEF\xBF\xBD";
  row.top.push_back({.id = 8, .token = "x", .logprob = -2.0, .rank = 2, .raw = "x"});
  std::vector<api::TokenLogprob> rows;
  rows.push_back(std::move(row));
  const api::Usage usage{.prompt_tokens = 1, .completion_tokens = 1};
  const std::string body = api::CompletionJson("c", 1, "m", "caf", std::nullopt, api::Finish::kStop,
                                               usage, {}, {}, &rows);
  auto doc = json::Parse(body);
  ASSERT_TRUE(doc.has_value()) << body;
  const json::Value logprobs = In(doc->root(), {"choices"}).at(0).find("logprobs").value();
  const json::Value entry = In(logprobs, {"content"}).at(0);
  EXPECT_EQ(In(entry, {"token"}).string(), "caf\xEF\xBF\xBD");
  EXPECT_EQ(In(entry, {"logprob"}).float64(), -0.25);
  ASSERT_EQ(In(entry, {"bytes"}).size(), 4U);
  EXPECT_EQ(In(entry, {"bytes"}).at(3).int64(), 0xC3);
  ASSERT_EQ(In(entry, {"top_logprobs"}).size(), 2U);
  EXPECT_EQ(In(In(entry, {"top_logprobs"}).at(1), {"token"}).string(), "x");
  EXPECT_EQ(In(In(entry, {"top_logprobs"}).at(1), {"logprob"}).float64(), -2.0);
  EXPECT_TRUE(In(logprobs, {"refusal"}).is_null());
  // Asked for with nothing to score: an empty list, never null; not asked: null.
  const std::vector<api::TokenLogprob> none;
  auto empty = json::Parse(
      api::CompletionJson("c", 1, "m", "", std::nullopt, api::Finish::kStop, usage, {}, {}, &none));
  ASSERT_TRUE(empty.has_value());
  EXPECT_EQ(In(In(empty->root(), {"choices"}).at(0).find("logprobs").value(), {"content"}).size(),
            0U);
  auto off =
      json::Parse(api::CompletionJson("c", 1, "m", "x", std::nullopt, api::Finish::kStop, usage));
  ASSERT_TRUE(off.has_value());
  EXPECT_TRUE(In(off->root(), {"choices"}).at(0).find("logprobs").value().is_null());
  // A streamed delta carries its tokens' entries.
  std::string entries;
  api::AppendChatLogprobEntries(rows, entries);
  auto chunk = json::Parse(
      api::ChunkJson("i", 1, "m", api::Delta::kContent, "caf", api::Finish::kStop, entries));
  ASSERT_TRUE(chunk.has_value());
  EXPECT_EQ(In(In(chunk->root(), {"choices"}).at(0).find("logprobs").value(), {"content"}).size(),
            1U);
  auto plain = json::Parse(api::ChunkJson("i", 1, "m", api::Delta::kContent, "x"));
  ASSERT_TRUE(plain.has_value());
  EXPECT_TRUE(In(plain->root(), {"choices"}).at(0).find("logprobs").value().is_null());
}

TEST(OutputText, EndsAtAStopStringAcrossPieces) {
  api::OutputText text({"STOP", "\n\n"});
  EXPECT_EQ(text.Content("Hello ST").content, "Hello ");  // "ST" might begin STOP
  EXPECT_EQ(text.Content("ORM").content, "STORM");
  EXPECT_EQ(text.Content(" and\n").content, " and");
  EXPECT_EQ(text.Content("\nmore").content, "");
  EXPECT_TRUE(text.stopped());
  EXPECT_EQ(text.Content("ignored").content, "");
  EXPECT_EQ(text.Finish().content, "");
}

TEST(OutputText, FlushesWhatItHeldAtTheEnd) {
  api::OutputText text({"STOP"});
  EXPECT_EQ(text.Content("abcSTO").content, "abc");
  EXPECT_EQ(text.Finish().content, "STO");
  EXPECT_FALSE(text.stopped());
}

// Matching is incremental (D-102 removed the stop strings' count and
// length caps): self-overlapping stop strings split across pieces, the
// earliest of several, and a long one stay exact, with only what could
// still begin one held back.
TEST(OutputText, MatchesOverlappingAndLongStopsAcrossPieces) {
  api::OutputText overlap({"aab"});
  EXPECT_EQ(overlap.Content("xaa").content, "x");
  EXPECT_EQ(overlap.Content("a").content, "a");  // "aaa": "aa" may still begin it
  EXPECT_EQ(overlap.Content("bz").content, "");  // "aaab": the stop is "aab"
  EXPECT_TRUE(overlap.stopped());
  // The earliest start wins, whichever ends first.
  api::OutputText both({"bc", "abcd"});
  EXPECT_EQ(both.Content("xabcd").content, "x");
  EXPECT_TRUE(both.stopped());
  api::OutputText split({"bc", "abcd"});
  EXPECT_EQ(split.Content("xab").content, "x");
  EXPECT_EQ(split.Content("c").content, "a");  // "bc" ends the answer at once
  EXPECT_TRUE(split.stopped());
  // A long stop string, matched across many pieces; its prefixes are held.
  const std::string stop(100'000, 'q');
  api::OutputText long_stop({stop});
  std::string sent;
  for (int i = 0; i < 99'999; ++i) {
    sent += long_stop.Content("q").content;
  }
  EXPECT_EQ(sent, "");
  EXPECT_EQ(long_stop.Content("r").content, std::string(99'999, 'q') + "r");
  EXPECT_FALSE(long_stop.stopped());
  for (int i = 0; i < 100'000; ++i) {
    sent += long_stop.Content("q").content;
  }
  EXPECT_TRUE(long_stop.stopped());
  EXPECT_EQ(sent, "");
  // Many stop strings.
  std::vector<std::string> many;
  many.reserve(1000);
  for (int i = 0; i < 1000; ++i) {
    many.push_back(std::format("<{}>", i));
  }
  api::OutputText thousand(many);
  EXPECT_EQ(thousand.Content("abc <99").content, "abc ");
  EXPECT_EQ(thousand.Content("9> tail").content, "");
  EXPECT_TRUE(thousand.stopped());
}

TEST(OutputText, CompactsLongPrefixesAndCarriesOnlyTheUnconsumedTail) {
  const std::string prefix(4095, 'a');
  const std::string stop = prefix + 'b';
  api::OutputText text({stop});
  EXPECT_TRUE(text.Content(prefix).content.empty());
  // More than twice the retained prefix forces repeated compaction. Every
  // extra 'a' is emitted exactly once and the possible stop stays held.
  for (std::size_t i = 0; i < 2 * prefix.size() + 17; ++i) {
    EXPECT_EQ(text.Content("a").content, "a");
  }
  auto continued = text;  // a yielded response carries its offset too
  EXPECT_EQ(continued.Finish().content, prefix);
  EXPECT_TRUE(continued.Finish().content.empty());
  // Matching across pieces after compaction discards the retained stop,
  // together with all text that follows it in the same piece.
  EXPECT_TRUE(text.Content("b trailing").content.empty());
  EXPECT_TRUE(text.stopped());
  EXPECT_TRUE(text.Finish().content.empty());

  api::OutputText mismatch({stop});
  EXPECT_TRUE(mismatch.Content(prefix).content.empty());
  EXPECT_EQ(mismatch.Content("aaaaa").content, "aaaaa");
  EXPECT_EQ(mismatch.Content("x").content, prefix + 'x');
  EXPECT_TRUE(mismatch.Finish().content.empty());
}

TEST(OutputText, SplitsReasoningAndTrimsTheAnswersStart) {
  api::OutputText text({"x"});
  EXPECT_EQ(text.Reasoning("I think x").reasoning, "I think x");  // no stop in reasoning
  EXPECT_EQ(text.Content("\n\n").content, "");
  EXPECT_EQ(text.Content(" Paris").content, "Paris");
  EXPECT_EQ(text.Content("\n ok").content, "\n ok");
  api::OutputText plain(std::shared_ptr<const api::StopMatcher>{});
  EXPECT_EQ(plain.Content("\nkept").content, "\nkept");
  // A reasoning block that said nothing still trims the answer's start.
  api::OutputText empty(std::vector<std::string>{});
  EXPECT_EQ(empty.Reasoning({}).reasoning, "");
  EXPECT_EQ(empty.Content("\n\nParis").content, "Paris");
}

// The matcher against the plain definition, on random stop strings and
// pieces: the answer ends before the earliest-starting stop string the
// text holds, and what is sent before is the text less its longest tail
// that begins a stop string.
TEST(OutputText, MatchesThePlainDefinition) {
  std::mt19937 rng(102);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::uniform_int_distribution<int> letter(0, 2);
  std::uniform_int_distribution<int> length(1, 4);
  std::uniform_int_distribution<int> count(1, 5);
  std::uniform_int_distribution<int> piece(0, 6);
  const auto word = [&](int n) {
    std::string s;
    for (int i = 0; i < n; ++i) {
      s += static_cast<char>('a' + letter(rng));
    }
    return s;
  };
  for (int round = 0; round < 3000; ++round) {
    std::vector<std::string> stops;
    for (int n = count(rng); n > 0; --n) {
      stops.push_back(word(length(rng)));
    }
    api::OutputText text(stops);
    std::string all;
    std::string sent;
    for (int p = 0; p < 12 && !text.stopped(); ++p) {
      const std::string fresh = word(piece(rng));
      all += fresh;
      sent += text.Content(fresh).content;
      std::size_t first = std::string::npos;
      for (const std::string& s : stops) {
        first = std::min(first, all.find(s));
      }
      if (first != std::string::npos) {
        ASSERT_TRUE(text.stopped()) << all;
        ASSERT_EQ(sent, all.substr(0, first)) << all;
        break;
      }
      std::size_t hold = 0;
      for (const std::string& s : stops) {
        for (std::size_t k = std::min(s.size() - 1, all.size()); k > hold; --k) {
          if (all.ends_with(std::string_view(s).substr(0, k))) {
            hold = k;
            break;
          }
        }
      }
      ASSERT_FALSE(text.stopped()) << all;
      ASSERT_EQ(sent, all.substr(0, all.size() - hold)) << all;
    }
  }
}

// One matcher for any number of stop strings: shared prefixes and
// duplicates take no more room, its tables are at most what BuildBytes
// charges, and a request's matcher is shared by its output, not copied.
TEST(StopMatcher, BuildsWithinItsChargeAndIsShared) {
  std::vector<std::string_view> stops = {"abc", "abd", "abc", "b"};
  const auto m = api::StopMatcher::Build(stops);
  EXPECT_EQ(m.count(), 4U);
  EXPECT_EQ(m.longest(), 3U);
  EXPECT_LE(m.bytes(), api::StopMatcher::BuildBytes(4, 10));
  std::uint32_t state = 0;
  for (const char c : std::string_view("xab")) {
    state = m.Next(state, static_cast<unsigned char>(c));
  }
  EXPECT_EQ(m.matched(state), 1U);  // "b"
  EXPECT_EQ(m.depth(state), 2U);    // "ab" may begin "abc"
  // A million one-byte stop strings: a few hundred bytes of tables, and the
  // request's output shares the parse's matcher.
  std::string many;
  for (int i = 0; i < 1'000'000; ++i) {
    many += std::format(R"({}"{}")", i == 0 ? "" : ",", static_cast<char>('a' + (i % 26)));
  }
  const auto request = Parse(WithField(std::format(R"("stop":[{}])", many)));
  ASSERT_TRUE(request.has_value());
  ASSERT_NE(request->stop, nullptr);
  EXPECT_EQ(request->stop->count(), 1'000'000U);
  EXPECT_LT(request->stop->bytes(), std::size_t{4096});
  api::OutputText text(request->stop);
  EXPECT_EQ(request->stop.use_count(), 2);
  EXPECT_EQ(text.Content("XYZ q").content, "XYZ ");
}

// The parse's working set is charged to the request memory before the
// parse, and a request that cannot fit is refused: 413 past the whole
// pool, 503 while others hold it.
TEST(ChatRequest, ChargesItsParseToTheRequestMemory) {
  const std::string body = WithField(R"("stop":["x","y"])");
  llmp::runtime::RequestMemory roomy(std::uint64_t{64} << 20U);
  ASSERT_TRUE(api::ParseChatRequest(body, &roomy).has_value());
  EXPECT_EQ(roomy.used(), 0U);  // released once parsed
  llmp::runtime::RequestMemory tiny(64);
  auto refused = api::ParseChatRequest(body, &tiny);
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().status, 413);
  EXPECT_THAT(refused.error().message, HasSubstr("request_memory_bytes"));
  llmp::runtime::RequestMemory busy(std::uint64_t{1} << 20U);
  ASSERT_TRUE(busy.TryCharge(busy.capacity() - 16));
  auto later = api::ParseChatRequest(body, &busy);
  ASSERT_FALSE(later.has_value());
  EXPECT_EQ(later.error().status, 503);
  EXPECT_EQ(later.error().code, "request_memory_busy");
  busy.Release(busy.capacity() - 16);
  EXPECT_EQ(busy.used(), 0U);
}

TEST(ChatRequest, StructuredPartsAreOwnedAndCharged) {
  std::string body = R"({"model":"m","messages":[{"role":"assistant","content":null},
      {"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]})";
  auto parsed = Parse(body);
  ASSERT_TRUE(parsed);
  body.clear();
  EXPECT_EQ(parsed->messages[0].content.text(), std::optional<std::string>(""));
  const auto* parts = parsed->messages[1].content.parts();
  ASSERT_NE(parts, nullptr);
  ASSERT_EQ(parts->size(), 2U);
  EXPECT_EQ(std::get<llmp::chat::TextPart>((*parts)[1]).text, "b");
  EXPECT_GE(parsed->messages[1].content.StorageBytes(), 2 * sizeof(llmp::chat::MessagePart));
  const auto retained = api::RequestBytes(*parsed);
  parsed->messages[1].content = std::string("ab");
  EXPECT_GT(retained, api::RequestBytes(*parsed));
}

// Untrusted text: NUL and escapes pass through as text; ill-formed UTF-8
// is refused.
TEST(ChatRequest, TakesTextAsText) {
  auto nul = Parse(R"({"model":"m","messages":[{"role":"user","content":"a\u0000b"}]})");
  ASSERT_TRUE(nul.has_value());
  using namespace std::string_view_literals;
  EXPECT_EQ(nul->messages[0].content.text().value(), "a\0b"sv);
  EXPECT_THAT(ErrorOf("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"\xC3\"}]}"),
              HasSubstr("not valid JSON"));
  EXPECT_THAT(ErrorOf(R"({"model":"m","model":"n","messages":[{"role":"user","content":"x"}]})"),
              HasSubstr("not valid JSON"));  // a duplicate key
}

TEST(LiteralRequest, ReadsTextAndExactIdsWithBothScoringConventions) {
  auto text = api::ParseCompletionRequest(
      R"({"model":"m","prompt":"a\u0000é","echo":true,"logprobs":1,"max_tokens":1,"temperature":0})");
  ASSERT_TRUE(text.has_value());
  EXPECT_EQ(text->prompt, std::optional<std::string>(std::string("a\0é", 4)));
  EXPECT_TRUE(text->echo);
  EXPECT_EQ(text->logprobs, 1U);
  EXPECT_EQ(text->options.max_tokens, 1U);
  EXPECT_TRUE(text->options.messages.empty());
  auto ids = api::ParseCompletionRequest(
      R"({"model":"m","prompt":[3,0,2147483647],"max_tokens":0,"prompt_logprobs":0,"echo":false,"add_special_tokens":true,"return_tokens_as_token_ids":true})");
  ASSERT_TRUE(ids.has_value());
  EXPECT_FALSE(ids->prompt.has_value());
  EXPECT_THAT(ids->token_ids, ElementsAre(3, 0, 2147483647));
  EXPECT_EQ(ids->options.max_tokens, 0U);
  EXPECT_EQ(ids->prompt_logprobs, 0U);
  EXPECT_FALSE(ids->echo);
  EXPECT_TRUE(ids->return_tokens_as_token_ids);
  auto empty = api::ParseCompletionRequest(R"({"model":"m","prompt":""})");
  ASSERT_TRUE(empty.has_value());  // model BOS availability checked at admission
  EXPECT_EQ(empty->options.max_tokens, 16U);
}

TEST(LiteralRequest, RefusesMalformedIdsAndUnimplementedSemanticFields) {
  for (const std::string_view prompt : {"null", "[]", "[[]]", "[\"x\"]", "[true]", "[-1]", "[1.0]",
                                        "[2147483648]", "[[1],[2]]", R"(["a","b"])", "{}"}) {
    auto r = api::ParseCompletionRequest(std::format(R"({{"model":"m","prompt":{}}})", prompt));
    ASSERT_FALSE(r.has_value()) << prompt;
    EXPECT_EQ(r.error().param, "prompt");
  }
  for (const std::string_view field :
       {R"("logprobs":true)", R"("logprobs":-1)", R"("prompt_logprobs":4194305)", R"("echo":1)",
        R"("stream":true,"prompt_logprobs":1)", R"("best_of":2)", R"("suffix":123)",
        R"("truncate_prompt_tokens":1)", R"("allowed_token_ids":[1])", R"("ignore_eos":1)",
        R"("use_beam_search":true)", R"("min_tokens":1)", R"("skip_special_tokens":false)",
        R"("messages":[])", R"("max_tokens":-1)", R"("max_tokens":0,"max_completion_tokens":1)"}) {
    EXPECT_FALSE(
        api::ParseCompletionRequest(std::format(R"({{"model":"m","prompt":"x",{}}})", field))
            .has_value())
        << field;
  }
  // vLLM's ignore_eos: the reply runs to max_tokens past the model's stop tokens.
  const auto ignoring =
      api::ParseCompletionRequest(R"({"model":"m","prompt":"x","ignore_eos":true})");
  ASSERT_TRUE(ignoring.has_value());
  EXPECT_TRUE(ignoring->options.ignore_eos);
  EXPECT_FALSE(api::ParseCompletionRequest(R"({"model":"m","prompt":"x"})")->options.ignore_eos);
  EXPECT_FALSE(api::ParseCompletionRequest(R"({"model":"m"})").has_value());
  EXPECT_FALSE(
      api::ParseCompletionRequest(R"({"model":"m","prompt":"a","prompt":[1]})").has_value());
  EXPECT_FALSE(api::ParseCompletionRequest("{\"model\":\"m\",\"prompt\":\"\xC3\"}").has_value());
  EXPECT_FALSE(Parse(WithField(R"("max_tokens":0)")).has_value());
}

TEST(LiteralRequest, SharesTheIntakeAndUnknownNameBounds) {
  std::string body = R"({"model":"m","prompt":"x","unrecognized":{"secret":"not logged"}})";
  auto r = api::ParseCompletionRequest(body);
  ASSERT_TRUE(r.has_value());
  EXPECT_THAT(r->options.ignored, ElementsAre("unrecognized"));
  body.resize(std::size_t{20} << 20U, ' ');  // past the old 16 MiB: the server bounds bodies
  EXPECT_TRUE(api::ParseCompletionRequest(body).has_value());
  // A text prompt's bytes are the body's (was at most 8 MiB); the model's
  // context bounds its tokens at admission.
  const std::string long_prompt((std::size_t{8} << 20U) + 1, 'x');
  const auto taken =
      api::ParseCompletionRequest(std::format(R"({{"model":"m","prompt":"{}"}})", long_prompt));
  ASSERT_TRUE(taken.has_value());
  EXPECT_EQ(taken->prompt.value_or(std::string()).size(), long_prompt.size());
  // Top scores up to the largest vocabulary at parse (was 5).
  const auto top = api::ParseCompletionRequest(
      R"({"model":"m","prompt":"x","logprobs":4194304,"prompt_logprobs":20})");
  ASSERT_TRUE(top.has_value());
  EXPECT_EQ(top->logprobs, 4194304U);
  EXPECT_EQ(top->prompt_logprobs, 20U);
}

TEST(LiteralJson, EchoArraysAlignWithHarnessAndVllmSuppliedTokenScores) {
  auto request = api::ParseCompletionRequest(
      R"({"model":"m","prompt":[1,2],"echo":true,"max_tokens":1,"logprobs":1,"prompt_logprobs":1})");
  ASSERT_TRUE(request.has_value());
  const api::TokenLogprob first{
      .id = 1, .token = "é", .logprob = std::nullopt, .top = {}, .text_offset = 0};
  const api::TokenLogprob supplied{.id = 2,
                                   .token = "x",
                                   .logprob = -7,
                                   .top = {{.id = 3, .token = "y", .logprob = -0.1, .rank = 1},
                                           {.id = 2, .token = "x", .logprob = -7, .rank = 8}},
                                   .text_offset = 1};
  auto generated = supplied;
  generated.text_offset = 2;
  const api::LiteralResult rows{.prompt_text = "éx",
                                .logprobs = {first, supplied, generated},
                                .prompt_logprobs = {first, supplied}};
  auto body = api::LiteralCompletionJson("cmpl-1", 5, *request, "x", rows, api::Finish::kLength,
                                         {.prompt_tokens = 2, .completion_tokens = 1}, kResponse);
  ASSERT_TRUE(body.has_value());
  auto doc = json::Parse(*body);
  ASSERT_TRUE(doc.has_value()) << *body;
  EXPECT_EQ(In(doc->root(), {"object"}).string(), "text_completion");
  const auto choice = In(doc->root(), {"choices"}).at(0);
  EXPECT_EQ(In(choice, {"text"}).string(), "éxx");
  const auto scores = In(choice, {"logprobs"});
  for (const std::string_view key : {"tokens", "token_logprobs", "top_logprobs", "text_offset"}) {
    EXPECT_EQ(In(scores, {key}).size(), 3U);
  }
  EXPECT_TRUE(In(scores, {"token_logprobs"}).at(0).is_null());
  // lm_eval reads [ctxlen:-1]: only supplied continuation token x, even
  // when x is outside top-1; the final generated row is separate.
  EXPECT_EQ(In(scores, {"token_logprobs"}).at(1).float64(), -7);
  EXPECT_EQ(In(In(scores, {"top_logprobs"}).at(1), {"y"}).float64(), -0.1);
  EXPECT_EQ(In(scores, {"text_offset"}).at(1).int64(), 1);
  const auto prompt = In(choice, {"prompt_logprobs"});
  EXPECT_TRUE(prompt.at(0).is_null());
  EXPECT_EQ(In(prompt.at(1), {"2", "logprob"}).float64(), -7);
  EXPECT_EQ(In(prompt.at(1), {"2", "rank"}).int64(), 8);
}

// A literal completion's `llmp` object (its chat's execution report, M6
// P4b) rides its body as every other completion's does.
TEST(LiteralJson, CarriesTheLlmpObject) {
  auto request = api::ParseCompletionRequest(R"({"model":"m","prompt":[1,2],"max_tokens":1})");
  ASSERT_TRUE(request.has_value());
  api::Usage usage{.prompt_tokens = 2, .completion_tokens = 1};
  usage.llmp = R"("execution":{"concurrent":true,"time_sliced":false})";
  auto body = api::LiteralCompletionJson("cmpl-1", 5, *request, "x", {}, api::Finish::kLength,
                                         usage, kResponse);
  ASSERT_TRUE(body.has_value());
  auto doc = json::Parse(*body);
  ASSERT_TRUE(doc.has_value()) << *body;
  EXPECT_EQ(In(doc->root(), {"object"}).string(), "text_completion");
  EXPECT_TRUE(In(doc->root(), {"llmp", "execution", "concurrent"}).boolean()) << *body;
  EXPECT_FALSE(In(doc->root(), {"llmp", "execution", "time_sliced"}).boolean()) << *body;
}

TEST(LiteralJson, PureScoringDoesNotRequireEchoOrLegacyLogprobs) {
  auto request = api::ParseCompletionRequest(
      R"({"model":"m","prompt":[1,2],"max_tokens":0,"prompt_logprobs":0})");
  ASSERT_TRUE(request.has_value());
  const api::LiteralResult rows{
      .prompt_text = "AB",
      .logprobs = {},
      .prompt_logprobs = {
          {.id = 1, .token = "A", .logprob = std::nullopt, .top = {}, .text_offset = 0},
          {.id = 2,
           .token = "B",
           .logprob = -2,
           .top = {{.id = 2, .token = "B", .logprob = -2, .rank = 2}},
           .text_offset = 1}}};
  auto body = api::LiteralCompletionJson("cmpl-0", 1, *request, "", rows, api::Finish::kStop,
                                         {.prompt_tokens = 2}, kResponse);
  ASSERT_TRUE(body.has_value());
  auto doc = json::Parse(*body);
  ASSERT_TRUE(doc.has_value());
  const auto choice = In(doc->root(), {"choices"}).at(0);
  EXPECT_EQ(In(choice, {"text"}).string(), "");
  EXPECT_TRUE(In(choice, {"logprobs"}).is_null());
  EXPECT_EQ(In(choice, {"prompt_logprobs"}).size(), 2U);
  EXPECT_EQ(In(doc->root(), {"usage", "completion_tokens"}).int64(), 0);
}

TEST(LiteralJson, RefusesOversizedOrNonfiniteScoresBeforeSerialization) {
  api::CompletionRequest request;
  request.options.model = "m";
  request.prompt = "x";
  request.logprobs = 1;
  api::LiteralResult result;
  result.logprobs.push_back({.id = 1,
                             .token = "x",
                             .logprob = std::numeric_limits<double>::infinity(),
                             .top = {},
                             .text_offset = 0});
  EXPECT_FALSE(
      api::LiteralCompletionJson("c", 0, request, "", result, api::Finish::kStop, {}, kResponse)
          .has_value());
  result.logprobs.front().logprob = -1;
  result.logprobs.front().token.resize((kResponse / 6) + 1, 'x');
  EXPECT_FALSE(
      api::LiteralCompletionJson("c", 0, request, "", result, api::Finish::kStop, {}, kResponse)
          .has_value());
  // The bound is the server's (from memory): a larger one takes the row.
  EXPECT_TRUE(
      api::LiteralCompletionJson("c", 0, request, "", result, api::Finish::kStop, {}, 8 * kResponse)
          .has_value());

  // Tiny positive logprob rounding (<= 1e-5) clamps to 0.0 instead of failing with 413.
  api::LiteralResult tiny_pos;
  tiny_pos.logprobs.push_back({.id = 1,
                               .token = "x",
                               .logprob = 1e-7,
                               .top = {{.id = 1, .token = "x", .logprob = 1e-7, .rank = 1}},
                               .text_offset = 0});
  auto clamped =
      api::LiteralCompletionJson("c", 0, request, "x", tiny_pos, api::Finish::kStop, {}, kResponse);
  ASSERT_TRUE(clamped.has_value()) << clamped.error().message;
  auto doc = json::Parse(*clamped);
  ASSERT_TRUE(doc.has_value()) << *clamped;
  const auto lp =
      doc->root().find("choices")->at(0).find("logprobs")->find("token_logprobs")->at(0).float64();
  ASSERT_TRUE(lp.has_value());
  EXPECT_EQ(*lp, 0.0);

  // Larger positive logprobs (> 1e-5) are still refused.
  tiny_pos.logprobs.front().logprob = 0.01;
  EXPECT_FALSE(
      api::LiteralCompletionJson("c", 0, request, "x", tiny_pos, api::Finish::kStop, {}, kResponse)
          .has_value());
}

llmp::tokenizer::TokenizerSpec LiteralVocabulary(bool add_bos) {
  llmp::tokenizer::TokenizerSpec spec;
  char32_t next = 256;
  for (unsigned byte = 0; byte < 256; ++byte) {
    const bool printable =
        (byte >= 0x21 && byte <= 0x7E) || (byte >= 0xA1 && byte <= 0xAC) || byte >= 0xAE;
    std::string text;
    llmp::tokenizer::unicode::AppendUtf8(printable ? static_cast<char32_t>(byte) : next++, text);
    spec.tokens.push_back(std::move(text));
    spec.kinds.push_back(llmp::tokenizer::TokenKind::kNormal);
  }
  spec.tokens.emplace_back("<bos>");
  spec.tokens.emplace_back("<eos>");
  spec.tokens.emplace_back("unused");
  spec.kinds.push_back(llmp::tokenizer::TokenKind::kControl);
  spec.kinds.push_back(llmp::tokenizer::TokenKind::kControl);
  spec.kinds.push_back(llmp::tokenizer::TokenKind::kUnused);
  spec.bos = 256;
  spec.eos = 257;
  spec.add_bos = add_bos;
  return spec;
}

TEST(LiteralTokens, TextHonorsAddBosPolicyButIdsRemainExact) {
  auto with = llmp::tokenizer::Tokenizer::Create(LiteralVocabulary(true));
  auto without = llmp::tokenizer::Tokenizer::Create(LiteralVocabulary(false));
  ASSERT_TRUE(with.has_value());
  ASSERT_TRUE(without.has_value());
  auto request = api::ParseCompletionRequest(
      R"({"model":"m","prompt":"A","max_tokens":0,"echo":true,"logprobs":1})");
  ASSERT_TRUE(request.has_value());
  auto prepared = api::PrepareLiteralPrompt(*request, *with, 2, kResponse);
  ASSERT_TRUE(prepared.has_value());
  EXPECT_THAT(prepared->tokens, ElementsAre(256, 65));
  EXPECT_TRUE(prepared->added_bos);
  EXPECT_EQ(prepared->text, "A");
  prepared = api::PrepareLiteralPrompt(*request, *without, 2, kResponse);
  ASSERT_TRUE(prepared.has_value());
  EXPECT_THAT(prepared->tokens, ElementsAre(65));
  EXPECT_FALSE(prepared->added_bos);
  request->prompt = "<bos>A";
  prepared = api::PrepareLiteralPrompt(*request, *with, 4, kResponse);
  ASSERT_TRUE(prepared.has_value());
  EXPECT_THAT(prepared->tokens, ElementsAre(256, 65));
  EXPECT_FALSE(prepared->added_bos);
  request->prompt.reset();
  request->token_ids = {257, 65};
  prepared = api::PrepareLiteralPrompt(*request, *with, 2, kResponse);
  ASSERT_TRUE(prepared.has_value());
  EXPECT_THAT(prepared->tokens, ElementsAre(257, 65));  // supplied stop is not dropped
  EXPECT_FALSE(prepared->added_bos);
  request->options.max_tokens = 1;
  EXPECT_FALSE(api::PrepareLiteralPrompt(*request, *with, 2, kResponse).has_value());
  request->options.max_tokens = 0;
  request->token_ids = {258};
  EXPECT_FALSE(api::PrepareLiteralPrompt(*request, *with, 2, kResponse).has_value());
  request->token_ids = {259};
  EXPECT_FALSE(api::PrepareLiteralPrompt(*request, *with, 2, kResponse).has_value());
}

TEST(LiteralTokens, SourcePostprocessorDoesNotChangeLiteralBosOnlyPolicy) {
  auto spec = LiteralVocabulary(true);
  spec.has_post_processor = true;
  spec.post_processor = {.ids = {257, 257}, .prefix = {{0, 2}}, .suffix = {{0, 1}}};
  spec.add_eos = true;
  auto tokenizer = llmp::tokenizer::Tokenizer::Create(std::move(spec));
  ASSERT_TRUE(tokenizer);
  auto request = api::ParseCompletionRequest(R"({"model":"m","prompt":"A","max_tokens":0})");
  ASSERT_TRUE(request);
  auto prepared = api::PrepareLiteralPrompt(*request, *tokenizer, 2, kResponse);
  ASSERT_TRUE(prepared);
  EXPECT_THAT(prepared->tokens, ElementsAre(256, 65));
  request->prompt.reset();
  request->token_ids = {257, 65};
  prepared = api::PrepareLiteralPrompt(*request, *tokenizer, 2, kResponse);
  ASSERT_TRUE(prepared);
  EXPECT_THAT(prepared->tokens, ElementsAre(257, 65));
}

TEST(LiteralTokens, EmptyTextRequiresEnabledBosAndNormalizationIsExplicit) {
  auto with = llmp::tokenizer::Tokenizer::Create(LiteralVocabulary(true));
  auto spec = LiteralVocabulary(false);
  spec.normalization = llmp::tokenizer::Normalization::kNfc;
  auto normalized = llmp::tokenizer::Tokenizer::Create(std::move(spec));
  ASSERT_TRUE(with.has_value());
  ASSERT_TRUE(normalized.has_value());
  auto request = api::ParseCompletionRequest(
      R"({"model":"m","prompt":"","max_tokens":0,"prompt_logprobs":0})");
  ASSERT_TRUE(request.has_value());
  auto prepared = api::PrepareLiteralPrompt(*request, *with, 1, kResponse);
  ASSERT_TRUE(prepared.has_value());
  EXPECT_THAT(prepared->tokens, ElementsAre(256));
  EXPECT_FALSE(api::PrepareLiteralPrompt(*request, *normalized, 1, kResponse).has_value());
  request->add_special_tokens = false;
  EXPECT_FALSE(api::PrepareLiteralPrompt(*request, *with, 1, kResponse).has_value());
  request->prompt = "e\xCC\x81";
  auto refused = api::PrepareLiteralPrompt(*request, *normalized, 8, kResponse);
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().code, "tokenization_changes_text");
}

TEST(LiteralTokens, ByteTokensShareOffsetsAndFlushAtThePromptBoundary) {
  auto tokenizer = llmp::tokenizer::Tokenizer::Create(LiteralVocabulary(false));
  ASSERT_TRUE(tokenizer.has_value());
  std::size_t budget = 1024;
  api::LiteralRows rows(*tokenizer, false, true, 0, budget, kResponse);
  std::vector<float> logits(tokenizer->size(), 0);
  auto lead = rows.Add(0xC3, {}, 1, true);
  ASSERT_TRUE(lead.has_value());
  EXPECT_EQ(lead->text_offset, 0U);
  auto tail = rows.Add(0xA9, logits, 1);
  ASSERT_TRUE(tail.has_value());
  EXPECT_EQ(tail->text_offset, 0U);
  EXPECT_EQ(rows.offset(), 1U);  // é is one decoded character, not two byte tokens
  ASSERT_TRUE(rows.Add(0xE2, logits, 1).has_value());
  EXPECT_EQ(rows.offset(), 1U);
  rows.Finish();
  EXPECT_EQ(rows.offset(), 2U);  // trailing partial byte becomes U+FFFD
  api::LiteralRows generated(*tokenizer, true, false, rows.offset(), budget, kResponse);
  auto next = generated.Add(65, logits, 0);
  ASSERT_TRUE(next.has_value());
  EXPECT_EQ(next->text_offset, 2U);
  EXPECT_EQ(next->token, "token_id:65");
  EXPECT_EQ(generated.offset(), 3U);
  auto eos = generated.Add(257, logits, 0);
  ASSERT_TRUE(eos.has_value());
  EXPECT_EQ(eos->text_offset, 3U);
  EXPECT_EQ(generated.offset(), 3U);  // EOS has a score but no generated text
  budget = kResponse;
  EXPECT_FALSE(generated.Add(65, logits, 0).has_value());
  EXPECT_EQ(budget, kResponse);
  // Top scores up to the vocabulary (was 5), within the response's bytes.
  std::size_t fresh = 1024;
  api::LiteralRows wide(*tokenizer, true, false, 0, fresh, kResponse);
  auto all = wide.Add(65, logits, static_cast<std::uint32_t>(tokenizer->size()));
  ASSERT_TRUE(all.has_value());
  EXPECT_EQ(all->top.size(), tokenizer->size());  // every finite logit, the actual among them
  EXPECT_GT(fresh, 1024U + (tokenizer->size() * api::kTopScoreBytes));
  EXPECT_FALSE(wide.Add(65, logits, static_cast<std::uint32_t>(tokenizer->size() + 1)).has_value());
}

// RE-050: a head wider than the tokenizer scores its tokens alone. Padding
// rows past the vocabulary (here holding the row's highest logits) are never
// ranked and take no probability: the scores are those of the row cut at
// the tokenizer's size.
TEST(LiteralTokens, ScoresIgnoreHeadRowsPastTheTokenizer) {
  auto tokenizer = llmp::tokenizer::Tokenizer::Create(LiteralVocabulary(false));
  ASSERT_TRUE(tokenizer.has_value());
  const std::size_t vocabulary = tokenizer->size();
  std::vector<float> head(vocabulary + 64, 0.0F);
  head[65] = 2.0F;
  for (std::size_t i = vocabulary; i < head.size(); ++i) head[i] = 30.0F;
  const std::vector<float> cut(head.begin(),
                               head.begin() + static_cast<std::ptrdiff_t>(vocabulary));
  std::size_t wide_budget = 1024, cut_budget = 1024;
  api::LiteralRows wide(*tokenizer, true, false, 0, wide_budget, kResponse);
  api::LiteralRows reference(*tokenizer, true, false, 0, cut_budget, kResponse);
  auto scored = wide.Add(66, head, 4);
  auto expected = reference.Add(66, cut, 4);
  ASSERT_TRUE(scored.has_value());
  ASSERT_TRUE(expected.has_value());
  ASSERT_TRUE(scored->logprob.has_value());
  ASSERT_TRUE(expected->logprob.has_value());
  EXPECT_DOUBLE_EQ(*scored->logprob, *expected->logprob);
  ASSERT_GE(scored->top.size(), 4U);  // and the actual token, outside the top four
  ASSERT_EQ(scored->top.size(), expected->top.size());
  EXPECT_EQ(scored->top.front().id, 65);
  for (std::size_t i = 0; i < scored->top.size(); ++i) {
    EXPECT_LT(scored->top[i].id, static_cast<std::int32_t>(vocabulary));
    EXPECT_EQ(scored->top[i].id, expected->top[i].id);
    EXPECT_EQ(scored->top[i].token, expected->top[i].token);
    EXPECT_DOUBLE_EQ(scored->top[i].logprob, expected->top[i].logprob);
  }
}

TEST(LiteralTokens, RefusesScoreCountBeforeDecodingAndPreservesBpeIds) {
  auto spec = LiteralVocabulary(false);
  spec.tokens.emplace_back("ab");
  spec.kinds.push_back(llmp::tokenizer::TokenKind::kNormal);
  spec.merges.emplace_back("a", "b");
  auto tokenizer = llmp::tokenizer::Tokenizer::Create(std::move(spec));
  ASSERT_TRUE(tokenizer.has_value());
  auto request = api::ParseCompletionRequest(
      R"({"model":"m","prompt":"ab","max_tokens":0,"prompt_logprobs":1})");
  ASSERT_TRUE(request.has_value());
  auto merged = api::PrepareLiteralPrompt(*request, *tokenizer, 8, kResponse);
  ASSERT_TRUE(merged.has_value());
  EXPECT_THAT(merged->tokens, ElementsAre(259));
  request->prompt.reset();
  request->token_ids = {97, 98};  // client-specified continuation boundary stays separate
  auto exact = api::PrepareLiteralPrompt(*request, *tokenizer, 8, kResponse);
  ASSERT_TRUE(exact.has_value());
  EXPECT_THAT(exact->tokens, ElementsAre(97, 98));
  // Score rows are bounded by the context and, with their top scores, by
  // the response's bytes (D-102; was a fixed 131,072 rows): each prompt row
  // charges at least 2 × (256 + (top + 1) × 128) bytes before any work.
  const std::size_t per_row = 2 * (api::kScoreRowBytes + (2 * api::kTopScoreBytes));
  request->token_ids.assign(kResponse / per_row, 65);
  EXPECT_TRUE(api::PrepareLiteralPrompt(*request, *tokenizer, 1'048'576, kResponse).has_value());
  request->token_ids.push_back(65);
  auto refused = api::PrepareLiteralPrompt(*request, *tokenizer, 1'048'576, kResponse);
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().code, "score_limit_exceeded");
  EXPECT_TRUE(
      api::PrepareLiteralPrompt(*request, *tokenizer, 1'048'576, 2 * kResponse).has_value());
  // Top scores up to the model's vocabulary, which admission checks.
  request->token_ids = {65, 66};
  request->prompt_logprobs = static_cast<std::uint32_t>(tokenizer->size());
  EXPECT_TRUE(api::PrepareLiteralPrompt(*request, *tokenizer, 8, kResponse).has_value());
  request->prompt_logprobs = static_cast<std::uint32_t>(tokenizer->size() + 1);
  refused = api::PrepareLiteralPrompt(*request, *tokenizer, 8, kResponse);
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().param, "prompt_logprobs");
}

TEST(LiteralTokens, ContinuedOutputKeepsByteOffsetsRowsAndTheirMemoryCharge) {
  auto tokenizer = llmp::tokenizer::Tokenizer::Create(LiteralVocabulary(false));
  ASSERT_TRUE(tokenizer.has_value());
  auto request = api::ParseCompletionRequest(
      R"({"model":"alpha","prompt":[195,169,226],"max_tokens":3,"echo":true,
          "logprobs":0,"prompt_logprobs":1})");
  ASSERT_TRUE(request.has_value());
  auto prompt = api::PrepareLiteralPrompt(*request, *tokenizer, 16, kResponse);
  ASSERT_TRUE(prompt.has_value());
  llmp::runtime::RequestMemory memory(kResponse);
  auto output = api::LiteralOutput::Create(*request, *prompt, *tokenizer, memory);
  ASSERT_TRUE(output.has_value());
  const auto charged = memory.used();
  EXPECT_GT(charged, 1024U);
  auto continuation = *output;
  output->reset();
  EXPECT_EQ(memory.used(), charged);
  std::vector<float> row(tokenizer->size(), 0);
  ASSERT_TRUE(continuation->PromptRow(1, 169, row));
  ASSERT_TRUE(continuation->PromptRow(1, 169, row));  // replayed state adds no duplicate
  ASSERT_TRUE(continuation->PromptRow(2, 226, row));
  continuation->EndPrompt();
  std::string text;
  const auto send = [&](std::string_view piece) {
    text += piece;
    return true;
  };
  ASSERT_TRUE(continuation->GeneratedRow(195, row));
  ASSERT_TRUE(continuation->Push(std::array<std::int32_t, 1>{195}, send));
  EXPECT_TRUE(text.empty());
  auto resumed = continuation;
  continuation.reset();
  ASSERT_TRUE(resumed->GeneratedRow(169, row));
  ASSERT_TRUE(resumed->Push(std::array<std::int32_t, 1>{169}, send));
  ASSERT_TRUE(resumed->GeneratedRow(257, row));  // stop token has a row and no text
  ASSERT_TRUE(resumed->Finish(send));
  EXPECT_EQ(text, "é");
  auto result = resumed->TakeResult();
  EXPECT_EQ(memory.used(), 0U);
  EXPECT_EQ(result.prompt_text, "é�");
  ASSERT_EQ(result.prompt_logprobs.size(), 3U);
  EXPECT_FALSE(result.prompt_logprobs[0].logprob.has_value());
  ASSERT_EQ(result.logprobs.size(), 6U);
  EXPECT_EQ(result.logprobs[3].text_offset, 2U);
  EXPECT_EQ(result.logprobs[4].text_offset, 2U);
  EXPECT_EQ(result.logprobs[5].text_offset, 3U);
}

TEST(LiteralTokens, OutputRefusesUnfundedOrMissingRowsWithoutLeakingItsCharge) {
  auto tokenizer = llmp::tokenizer::Tokenizer::Create(LiteralVocabulary(false));
  ASSERT_TRUE(tokenizer.has_value());
  auto request = api::ParseCompletionRequest(
      R"({"model":"alpha","prompt":[65,66,67],"max_tokens":0,"prompt_logprobs":0})");
  ASSERT_TRUE(request.has_value());
  auto prompt = api::PrepareLiteralPrompt(*request, *tokenizer, 16, kResponse);
  ASSERT_TRUE(prompt.has_value());
  llmp::runtime::RequestMemory small(1024, kResponse);
  auto refused = api::LiteralOutput::Create(*request, *prompt, *tokenizer, small);
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().status, 503U);
  EXPECT_EQ(small.used(), 0U);
  prompt = api::PrepareLiteralPrompt(*request, *tokenizer, 16, kResponse);
  ASSERT_TRUE(prompt.has_value());
  llmp::runtime::RequestMemory memory(kResponse);
  auto output = api::LiteralOutput::Create(*request, *prompt, *tokenizer, memory);
  ASSERT_TRUE(output.has_value());
  std::vector<float> row(tokenizer->size(), 0);
  EXPECT_FALSE((*output)->PromptRow(2, 67, row));
  const auto& error = (*output)->error();
  if (error.has_value()) {
    EXPECT_EQ(error->code, "invalid_score_row");
  } else {
    ADD_FAILURE() << "the out-of-order score row has no error";
  }
  output->reset();
  EXPECT_EQ(memory.used(), 0U);
}

TEST(LiteralJson, ZeroTopCountKeepsActualTokenOnlyWhenOtherFormAskedForTopOne) {
  auto request = api::ParseCompletionRequest(
      R"({"model":"m","prompt":[1,2],"max_tokens":0,"echo":true,"logprobs":1,"prompt_logprobs":0})");
  ASSERT_TRUE(request.has_value());
  api::TokenLogprob row{.id = 2,
                        .token = "B",
                        .logprob = -2,
                        .top = {{.id = 3, .token = "C", .logprob = -0.1, .rank = 1},
                                {.id = 2, .token = "B", .logprob = -2, .rank = 2}},
                        .text_offset = 1};
  api::LiteralResult result{.prompt_text = "AB", .logprobs = {row}, .prompt_logprobs = {row}};
  auto body =
      api::LiteralCompletionJson("c", 0, *request, "", result, api::Finish::kStop, {}, kResponse);
  ASSERT_TRUE(body.has_value());
  auto doc = json::Parse(*body);
  ASSERT_TRUE(doc.has_value());
  const auto choice = In(doc->root(), {"choices"}).at(0);
  EXPECT_EQ(In(choice, {"logprobs", "top_logprobs"}).at(0).size(), 2U);
  EXPECT_EQ(In(choice, {"prompt_logprobs"}).at(0).size(), 1U);
  EXPECT_TRUE(In(choice, {"prompt_logprobs"}).at(0).find("2").has_value());
}

TEST(ApiJson, ShapesParseBack) {
  const api::Usage usage{.prompt_tokens = 7, .completion_tokens = 3, .cached_tokens = 2};
  const std::string completion = api::CompletionJson("chatcmpl-1", 5, "m", "a\"b", std::string("r"),
                                                     api::Finish::kLength, usage);
  auto doc = json::Parse(completion);
  ASSERT_TRUE(doc.has_value()) << completion;
  const json::Value choice = In(doc->root(), {"choices"}).at(0);
  EXPECT_EQ(In(choice, {"message", "content"}).string(), "a\"b");
  EXPECT_EQ(In(choice, {"message", "reasoning"}).string(), "r");
  EXPECT_EQ(In(choice, {"finish_reason"}).string(), "length");
  EXPECT_EQ(In(doc->root(), {"usage", "total_tokens"}).int64(), 10);
  EXPECT_EQ(In(doc->root(), {"usage", "prompt_tokens_details", "cached_tokens"}).int64(), 2);
  for (const std::string& chunk :
       {api::ChunkJson("i", 1, "m", api::Delta::kRole, {}),
        api::ChunkJson("i", 1, "m", api::Delta::kContent, "x\n"),
        api::ChunkJson("i", 1, "m", api::Delta::kFinish, {}, api::Finish::kStop),
        api::UsageChunkJson("i", 1, "m", usage), api::ModelsJson({{"a", true, 1}}, 1),
        api::ErrorJson({.status = 400, .type = "t", .message = "m", .param = {}, .code = "c"})}) {
    EXPECT_TRUE(json::Parse(chunk).has_value()) << chunk;
  }
  EXPECT_THAT(api::ChunkJson("i", 1, "m", api::Delta::kFinish, {}, api::Finish::kStop),
              HasSubstr(R"("delta":{},"logprobs":null,"finish_reason":"stop")"));
}

TEST(MessagesRequest, ParsesSimpleUserMessageAndOptions) {
  const std::string body = R"({
    "model": "claude-3-5-sonnet",
    "max_tokens": 1024,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 40,
    "stop_sequences": ["\n\nHuman:", "END"],
    "messages": [{"role": "user", "content": "Hello Claude"}]
  })";
  auto req = api::ParseMessagesRequest(body);
  ASSERT_TRUE(req.has_value()) << req.error().message;
  EXPECT_EQ(req->model, "claude-3-5-sonnet");
  EXPECT_EQ(req->max_tokens, 1024);
  EXPECT_DOUBLE_EQ(req->temperature, 0.7);
  EXPECT_DOUBLE_EQ(req->top_p, 0.9);
  EXPECT_EQ(req->top_k, 40U);
  ASSERT_EQ(req->messages.size(), 1U);
  EXPECT_EQ(req->messages[0].role, api::Role::kUser);
  EXPECT_EQ(req->messages[0].content.text().value(), "Hello Claude");
  ASSERT_NE(req->stop, nullptr);
  EXPECT_EQ(req->stop->count(), 2U);
  EXPECT_EQ(req->stop->longest(), 8U);
}

TEST(MessagesRequest, HandlesSystemStringAndBlocksWithAttributionStripping) {
  // 1. Simple system string
  const std::string str_body = R"({
    "model": "m",
    "max_tokens": 10,
    "system": "You are a coding assistant",
    "messages": [{"role": "user", "content": "hi"}]
  })";
  auto req1 = api::ParseMessagesRequest(str_body);
  ASSERT_TRUE(req1.has_value());
  ASSERT_EQ(req1->messages.size(), 2U);
  EXPECT_EQ(req1->messages[0].role, api::Role::kSystem);
  EXPECT_EQ(req1->messages[0].content.text().value(), "You are a coding assistant");
  EXPECT_EQ(req1->messages[1].role, api::Role::kUser);

  // 2. Standalone attribution block at index 0 is stripped
  const std::string attrib_body = R"({
    "model": "m",
    "max_tokens": 10,
    "system": [
      {"type": "text", "text": "x-anthropic-billing-header: cc-attribution-123\r\n"},
      {"type": "text", "text": "System prompt"}
    ],
    "messages": [{"role": "user", "content": "hi"}]
  })";
  auto req2 = api::ParseMessagesRequest(attrib_body);
  ASSERT_TRUE(req2.has_value());
  ASSERT_EQ(req2->messages.size(), 2U);
  EXPECT_EQ(req2->messages[0].role, api::Role::kSystem);
  EXPECT_EQ(req2->messages[0].content.text().value(), "System prompt");

  // 3. Merged attribution block (has non-whitespace text after newline) is retained
  const std::string merged_body = R"({
    "model": "m",
    "max_tokens": 10,
    "system": [
      {"type": "text", "text": "x-anthropic-billing-header: cc-123\nMerged instruction"}
    ],
    "messages": [{"role": "user", "content": "hi"}]
  })";
  auto req3 = api::ParseMessagesRequest(merged_body);
  ASSERT_TRUE(req3.has_value());
  ASSERT_EQ(req3->messages.size(), 2U);
  EXPECT_EQ(req3->messages[0].role, api::Role::kSystem);
  EXPECT_EQ(req3->messages[0].content.text().value(),
            "x-anthropic-billing-header: cc-123\nMerged instruction");

  // 4. Attribution block at index > 0 is retained and joined with prior system blocks (A4)
  const std::string later_body = R"({
    "model": "m",
    "max_tokens": 10,
    "system": [
      {"type": "text", "text": "First system prompt"},
      {"type": "text", "text": "x-anthropic-billing-header: cc-later\r\n"}
    ],
    "messages": [{"role": "user", "content": "hi"}]
  })";
  auto req4 = api::ParseMessagesRequest(later_body);
  ASSERT_TRUE(req4.has_value());
  ASSERT_EQ(req4->messages.size(), 2U);
  EXPECT_EQ(req4->messages[0].role, api::Role::kSystem);
  EXPECT_EQ(req4->messages[0].content.text().value(),
            "First system prompt\n\nx-anthropic-billing-header: cc-later\r\n");
}

TEST(MessagesRequest, ParsesToolsAndToolChoice) {
  const std::string body = R"({
    "model": "m",
    "max_tokens": 100,
    "tools": [{
      "name": "lookup",
      "description": "Look up an entry",
      "input_schema": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"]
      }
    }],
    "tool_choice": {"type": "tool", "name": "lookup"},
    "messages": [{"role": "user", "content": "find x"}]
  })";
  auto req = api::ParseMessagesRequest(body);
  ASSERT_TRUE(req.has_value()) << req.error().message;
  ASSERT_NE(req->tools, nullptr);
  EXPECT_EQ(req->tools->request.size(), 1U);
  EXPECT_EQ(req->tools->request.choice().kind, llmp::chat::ToolChoiceKind::kNamed);
  EXPECT_EQ(req->tools->request.choice().name, "lookup");
}

TEST(MessagesRequest, ParsesToolUseAndToolResultConversation) {
  const std::string body = R"({
    "model": "m",
    "max_tokens": 100,
    "messages": [
      {"role": "user", "content": "calculate 2+2"},
      {
        "role": "assistant",
        "content": [
          {"type": "text", "text": "Let me calculate that."},
          {"type": "tool_use", "id": "call_1", "name": "calc", "input": {"expr": "2+2"}}
        ]
      },
      {
        "role": "user",
        "content": [
          {"type": "tool_result", "tool_use_id": "call_1", "content": "4"}
        ]
      }
    ]
  })";
  auto req = api::ParseMessagesRequest(body);
  ASSERT_TRUE(req.has_value()) << req.error().message;
  ASSERT_EQ(req->messages.size(), 3U);
  EXPECT_EQ(req->messages[0].role, api::Role::kUser);
  EXPECT_EQ(req->messages[1].role, api::Role::kAssistant);
  EXPECT_EQ(req->messages[2].role, api::Role::kTool);
  const auto* parts = req->messages[2].content.parts();
  ASSERT_NE(parts, nullptr);
  ASSERT_EQ(parts->size(), 1U);
  EXPECT_EQ(std::get<llmp::chat::ToolResultPart>((*parts)[0]).tool_use_id, "call_1");
  EXPECT_EQ(std::get<llmp::chat::ToolResultPart>((*parts)[0]).text, "4");
}

TEST(MessagesRequest, RejectsAssistantThinkingBlocksWithBoundError) {
  const std::string bad_body = R"({
    "model": "m",
    "max_tokens": 100,
    "messages": [
      {"role": "user", "content": "hi"},
      {
        "role": "assistant",
        "content": [
          {"type": "thinking", "thinking": "pondering...", "signature": "sig123"},
          {"type": "text", "text": "hello"}
        ]
      },
      {"role": "user", "content": "again"}
    ]
  })";
  auto bad_req = api::ParseMessagesRequest(bad_body);
  ASSERT_FALSE(bad_req.has_value());
  EXPECT_EQ(bad_req.error().status, 400);
  EXPECT_THAT(bad_req.error().message, HasSubstr("bound to a different conversation"));

  const std::string conv_scope = api::MakeConversationScope("m");
  const std::string valid_sig = api::SignReasoningBlock(
      api::ReasoningSigContext{.principal_scope = {}, .conversation_scope = conv_scope},
      "pondering...");
  const std::string good_body = std::format(R"({{
    "model": "m",
    "max_tokens": 100,
    "messages": [
      {{"role": "user", "content": "hi"}},
      {{
        "role": "assistant",
        "content": [
          {{"type": "thinking", "thinking": "pondering...", "signature": "{}"}},
          {{"type": "text", "text": "hello"}}
        ]
      }},
      {{"role": "user", "content": "again"}}
    ]
  }})",
                                            valid_sig);
  auto req = api::ParseMessagesRequest(good_body);
  ASSERT_TRUE(req.has_value()) << req.error().message;
  ASSERT_EQ(req->messages.size(), 3U);
  ASSERT_TRUE(req->messages[1].reasoning.has_value());
  EXPECT_EQ(*req->messages[1].reasoning, "pondering...");
}

TEST(MessagesRequest, HandlesClaudeCodeDefaultFields) {
  // 1. thinking: {type: "disabled"} is accepted
  const std::string disabled_thinking = R"({
    "model": "m",
    "max_tokens": 10,
    "thinking": {"type": "disabled"},
    "messages": [{"role": "user", "content": "hi"}]
  })";
  auto dis = api::ParseMessagesRequest(disabled_thinking);
  ASSERT_TRUE(dis.has_value());
  EXPECT_EQ(dis->enable_thinking, std::optional<bool>(false));

  // 2. thinking enabled or budget is accepted and mapped to enable_thinking /
  // thinking_budget_tokens
  const std::string enabled_thinking = R"({
    "model": "m",
    "max_tokens": 10,
    "thinking": {"type": "enabled", "budget_tokens": 1024},
    "messages": [{"role": "user", "content": "hi"}]
  })";
  auto en = api::ParseMessagesRequest(enabled_thinking);
  ASSERT_TRUE(en.has_value()) << en.error().message;
  EXPECT_EQ(en->enable_thinking, std::optional<bool>(true));
  EXPECT_EQ(en->thinking_budget_tokens, std::optional<std::uint32_t>(1024U));

  // 3. context_management: clear_thinking_20251015 keep: all is accepted
  const std::string cm_ok = R"({
    "model": "m",
    "max_tokens": 10,
    "context_management": {
      "edits": [{"type": "clear_thinking_20251015", "keep": "all"}]
    },
    "messages": [{"role": "user", "content": "hi"}]
  })";
  EXPECT_TRUE(api::ParseMessagesRequest(cm_ok).has_value());

  // 4. context_management with other edits rejected
  const std::string cm_bad = R"({
    "model": "m",
    "max_tokens": 10,
    "context_management": {
      "edits": [{"type": "clear_thinking_20251015", "keep": "last"}]
    },
    "messages": [{"role": "user", "content": "hi"}]
  })";
  auto err2 = api::ParseMessagesRequest(cm_bad);
  ASSERT_FALSE(err2.has_value());
  EXPECT_EQ(err2.error().status, 400);
  EXPECT_THAT(err2.error().message, HasSubstr("context_management"));

  // 5. output_config.effort is mapped to reasoning_effort
  const std::string oc_ok = R"({
    "model": "m",
    "max_tokens": 10,
    "output_config": {"effort": "high"},
    "messages": [{"role": "user", "content": "hi"}]
  })";
  auto req_oc = api::ParseMessagesRequest(oc_ok);
  ASSERT_TRUE(req_oc.has_value());
  EXPECT_EQ(req_oc->reasoning_effort.value_or(""), "high");

  // 6. output_config with unsupported fields is rejected
  const std::string oc_bad = R"({
    "model": "m",
    "max_tokens": 10,
    "output_config": {"effort": "high", "extra": 1},
    "messages": [{"role": "user", "content": "hi"}]
  })";
  auto err3 = api::ParseMessagesRequest(oc_bad);
  ASSERT_FALSE(err3.has_value());
  EXPECT_EQ(err3.error().status, 400);
  EXPECT_THAT(err3.error().message, HasSubstr("output_config"));

  // 7. cache_control markers accepted as advisory
  const std::string cc_ok = R"({
    "model": "m",
    "max_tokens": 10,
    "system": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}],
    "messages": [
      {
        "role": "user",
        "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}],
        "cache_control": {"type": "ephemeral"}
      }
    ]
  })";
  EXPECT_TRUE(api::ParseMessagesRequest(cc_ok).has_value());

  // 8. Claude Code 2.1.341: thinking.display="omitted" is recognized (not ignored)
  //    alongside output_config.effort="high", while invalid effort still 400s.
  const std::string cc_21 = R"({
    "model": "m",
    "max_tokens": 64,
    "thinking": {"type": "adaptive", "display": "omitted"},
    "output_config": {"effort": "high"},
    "messages": [{"role": "user", "content": "hi"}]
  })";
  auto req_cc21 = api::ParseMessagesRequest(cc_21);
  ASSERT_TRUE(req_cc21.has_value()) << req_cc21.error().message;
  EXPECT_EQ(req_cc21->enable_thinking, std::optional<bool>(true));
  EXPECT_EQ(req_cc21->reasoning_effort, std::optional<std::string>("high"));
  EXPECT_TRUE(req_cc21->ignored.empty());

  auto bad_display = api::ParseMessagesRequest(R"({
    "model": "m",
    "max_tokens": 64,
    "thinking": {"type": "adaptive", "display": 123},
    "messages": [{"role": "user", "content": "hi"}]
  })");
  ASSERT_FALSE(bad_display.has_value());
  EXPECT_EQ(bad_display.error().status, 400);

  auto bad_effort = api::ParseMessagesRequest(R"({
    "model": "m",
    "max_tokens": 64,
    "output_config": {"effort": "bogus"},
    "messages": [{"role": "user", "content": "hi"}]
  })");
  ASSERT_FALSE(bad_effort.has_value());
  EXPECT_EQ(bad_effort.error().status, 400);
  EXPECT_THAT(bad_effort.error().message, HasSubstr("output_config.effort"));
}

TEST(MessagesRequest, EnforcesRoleSequenceAndLastMessage) {
  // The model renderer decides whether it can continue the prefix.
  const std::string last_asst = R"({
    "model": "m",
    "max_tokens": 10,
    "messages": [
      {"role": "user", "content": "hi"},
      {"role": "assistant", "content": "hello"}
    ]
  })";
  auto prefix = api::ParseMessagesRequest(last_asst);
  ASSERT_TRUE(prefix);
  EXPECT_TRUE(prefix->continue_assistant);

  // User turn with tool_use is rejected
  const std::string user_tool_use = R"({
    "model": "m",
    "max_tokens": 10,
    "messages": [
      {"role": "user", "content": [{"type": "tool_use", "id": "1", "name": "a", "input": {}}]}
    ]
  })";
  auto err2 = api::ParseMessagesRequest(user_tool_use);
  ASSERT_FALSE(err2.has_value());
  EXPECT_EQ(err2.error().status, 400);

  // require_max_tokens=false allows omitting max_tokens
  const std::string no_max_tokens = R"({
    "model": "m",
    "messages": [{"role": "user", "content": "hi"}]
  })";
  auto count_req = api::ParseMessagesRequest(no_max_tokens, nullptr, false);
  EXPECT_TRUE(count_req.has_value());
  auto chat_req = api::ParseMessagesRequest(no_max_tokens, nullptr, true);
  EXPECT_FALSE(chat_req.has_value());
}

TEST(MessageJson, FormatsEnvelopeWithTruthfulUsageAndToolCalls) {
  const api::Usage usage{.prompt_tokens = 50, .completion_tokens = 20, .cached_tokens = 15};
  const std::vector<llmp::chat::ToolUsePart> tools = {
      {.id = "call_1", .name = "search", .input_json = R"({"q":"abc"})"}};
  const std::string json = api::MessageJson("msg_123", "claude-3", "Here is your answer",
                                            api::Finish::kToolCalls, usage, tools);
  auto doc = json::Parse(json);
  ASSERT_TRUE(doc.has_value()) << json;
  EXPECT_EQ(In(doc->root(), {"id"}).string(), "msg_123");
  EXPECT_EQ(In(doc->root(), {"type"}).string(), "message");
  EXPECT_EQ(In(doc->root(), {"role"}).string(), "assistant");
  EXPECT_EQ(In(doc->root(), {"stop_reason"}).string(), "tool_use");

  // Verify truthful usage calculation
  EXPECT_EQ(In(doc->root(), {"usage", "input_tokens"}).int64(), 35);
  EXPECT_EQ(In(doc->root(), {"usage", "cache_creation_input_tokens"}).int64(), 0);
  EXPECT_EQ(In(doc->root(), {"usage", "cache_read_input_tokens"}).int64(), 15);
  EXPECT_EQ(In(doc->root(), {"usage", "output_tokens"}).int64(), 20);

  // Content array has text block followed by tool_use block
  const json::Value content = In(doc->root(), {"content"});
  ASSERT_EQ(content.size(), 2U);
  EXPECT_EQ(In(content.at(0), {"type"}).string(), "text");
  EXPECT_EQ(In(content.at(0), {"text"}).string(), "Here is your answer");
  EXPECT_EQ(In(content.at(1), {"type"}).string(), "tool_use");
  EXPECT_EQ(In(content.at(1), {"id"}).string(), "call_1");
  EXPECT_EQ(In(content.at(1), {"name"}).string(), "search");
  EXPECT_EQ(In(content.at(1), {"input", "q"}).string(), "abc");
}

// A served speech pipeline lists text in and audio out (P6a-2g).
TEST(ModelsJson, ASpeechModelListsAudioOut) {
  api::ModelInfo tts{.name = "tts", .chat = false};
  tts.speech = true;
  const std::string json = api::ModelJson(tts, 1);
  EXPECT_NE(json.find(R"("input_modalities":["text"],"output_modalities":["audio"])"),
            std::string::npos)
      << json;
  EXPECT_NE(json.find(R"("llmp":{"speech":true})"), std::string::npos) << json;
  tts.speech_sample_rate = 22050;
  tts.speech_voices = {"speaker"};
  const auto listed = api::ModelJson(tts, 1);
  EXPECT_NE(listed.find(R"("speech_sample_rate":22050)"), std::string::npos);
  EXPECT_NE(listed.find(R"("speech_voices":["speaker"])"), std::string::npos);
  tts.speech = false;
  EXPECT_EQ(api::ModelJson(tts, 1).find(R"("speech":true)"), std::string::npos);
}

TEST(ModelsJson, TokenEmbeddingsOnlyAdvertiseOpenAi) {
  api::ModelInfo model{.name = "retriever", .chat = false};
  model.embedding = true;
  model.token_embeddings = true;
  const auto json = api::ModelJson(model, 1);
  EXPECT_THAT(json, HasSubstr("/v1/embeddings"));
  EXPECT_FALSE(json.contains("/v2/embed"));
  EXPECT_FALSE(json.contains("/api/embed"));
  EXPECT_FALSE(api::OllamaTagsJson({model}, 1).contains("retriever"));
  EXPECT_FALSE(api::OllamaShowJson(model).contains(R"("embedding")"));
}

TEST(ModelsJson, EmbeddingImageInputRequiresVision) {
  api::ModelInfo model{.name = "retriever", .chat = false};
  model.embedding = true;
  EXPECT_THAT(api::ModelJson(model, 1), HasSubstr(R"("embedding_modalities":["text"])"));
  EXPECT_THAT(api::ModelJson(model, 1),
              HasSubstr(R"("input_modalities":["text"],"output_modalities":["embeddings"])"));
  model.vision = true;
  EXPECT_THAT(api::ModelJson(model, 1), HasSubstr(R"("embedding_modalities":["text","image"])"));
  EXPECT_THAT(
      api::ModelJson(model, 1),
      HasSubstr(R"("input_modalities":["text","image"],"output_modalities":["embeddings"])"));
  const std::array models{model};
  EXPECT_THAT(api::LlmpModelsJson(models, {}),
              HasSubstr(R"("input":["text","image"],"output":["embeddings"])"));
}

TEST(AnthropicModelsJson, ShapesParseBack) {
  const std::vector<api::ModelInfo> models = {{.name = "alpha",
                                               .chat = true,
                                               .context = 100,
                                               .render_bytes = 0,
                                               .display_name = "Alpha 1",
                                               .description = "Alpha model"},
                                              {.name = "beta",
                                               .chat = true,
                                               .context = 50,
                                               .render_bytes = 0,
                                               .display_name = {},
                                               .description = {}}};
  const std::string single = api::AnthropicModelJson(models[0], 12345);
  auto doc_single = json::Parse(single);
  ASSERT_TRUE(doc_single.has_value()) << single;
  EXPECT_EQ(In(doc_single->root(), {"id"}).string(), "alpha");
  EXPECT_EQ(In(doc_single->root(), {"type"}).string(), "model");
  EXPECT_EQ(In(doc_single->root(), {"display_name"}).string(), "Alpha 1");

  const std::string list = api::AnthropicModelsJson(models, 12345);
  auto doc_list = json::Parse(list);
  ASSERT_TRUE(doc_list.has_value()) << list;
  EXPECT_EQ(In(doc_list->root(), {"has_more"}).boolean(), false);
  EXPECT_EQ(In(doc_list->root(), {"first_id"}).string(), "alpha");
  EXPECT_EQ(In(doc_list->root(), {"last_id"}).string(), "beta");
  const json::Value data = In(doc_list->root(), {"data"});
  ASSERT_EQ(data.size(), 2U);
  EXPECT_EQ(In(data.at(0), {"id"}).string(), "alpha");
  EXPECT_EQ(In(data.at(1), {"id"}).string(), "beta");
}

TEST(SystemOneRequest, ReadsHonoredFieldsAndTypes) {
  const std::string body = R"({
    "model": "clef-flash",
    "state": "The system temperature is 85C with fan speed 100%.",
    "questions": {
      "q_overheat": {
        "type": "noul",
        "prompt": "Is the system overheating?",
        "instructions": "Consider 85C normal under load.",
        "criteria": "Threshold is 95C."
      },
      "q_mode": {
        "type": "choice",
        "prompt": "What action should be taken?",
        "options": ["throttle", "maintain", "reboot"]
      },
      "q_severity": {
        "type": "score",
        "prompt": "Rate severity 1 to 5.",
        "levels": 5,
        "legend": ["normal", "elevated", "high", "critical", "fatal"]
      }
    }
  })";
  auto parsed = api::ParseSystemOneRequest(body);
  ASSERT_TRUE(parsed.has_value()) << parsed.error().message;
  EXPECT_EQ(parsed->model, "clef-flash");
  EXPECT_EQ(parsed->state, "The system temperature is 85C with fan speed 100%.");
  ASSERT_EQ(parsed->questions.size(), 3U);

  EXPECT_EQ(parsed->questions[0].id, "q_overheat");
  EXPECT_EQ(parsed->questions[0].type, api::SystemOneQuestionType::kNoul);
  EXPECT_EQ(parsed->questions[0].prompt, "Is the system overheating?");
  EXPECT_EQ(parsed->questions[0].instructions, "Consider 85C normal under load.");
  EXPECT_EQ(parsed->questions[0].criteria, "Threshold is 95C.");
  EXPECT_THAT(parsed->questions[0].options, ::testing::ElementsAre("false", "true"));

  EXPECT_EQ(parsed->questions[1].id, "q_mode");
  EXPECT_EQ(parsed->questions[1].type, api::SystemOneQuestionType::kChoice);
  EXPECT_THAT(parsed->questions[1].options,
              ::testing::ElementsAre("throttle", "maintain", "reboot"));

  EXPECT_EQ(parsed->questions[2].id, "q_severity");
  EXPECT_EQ(parsed->questions[2].type, api::SystemOneQuestionType::kScore);
  EXPECT_EQ(parsed->questions[2].levels, 5U);
  EXPECT_THAT(parsed->questions[2].options,
              ::testing::ElementsAre("normal", "elevated", "high", "critical", "fatal"));

  // Verify JSON-object state is serialized to text
  const std::string json_state_body = R"({
    "model": "clef",
    "state": {"device": "gpu0", "temp_c": 85},
    "questions": [
      {"id": "q1", "type": "noul", "prompt": "Active?"}
    ]
  })";
  auto parsed_json_state = api::ParseSystemOneRequest(json_state_body);
  ASSERT_TRUE(parsed_json_state.has_value()) << parsed_json_state.error().message;
  EXPECT_EQ(parsed_json_state->state, R"({"device":"gpu0","temp_c":85})");
  EXPECT_EQ(parsed_json_state->questions[0].id, "q1");

  // Verify RequestBytes non-zero
  EXPECT_GT(api::RequestBytes(*parsed), 0U);
}

TEST(SystemOneRequest, AcceptsObjectAndArrayQuestionFormats) {
  const std::string array_body = R"({
    "model": "clef",
    "state": "input context",
    "questions": [
      {"id": "first", "type": "noul", "prompt": "First question?"},
      {"id": "second", "type": "choice", "prompt": "Second question?", "options": ["opt1", "opt2"]}
    ]
  })";
  auto parsed = api::ParseSystemOneRequest(array_body);
  ASSERT_TRUE(parsed.has_value()) << parsed.error().message;
  ASSERT_EQ(parsed->questions.size(), 2U);
  EXPECT_EQ(parsed->questions[0].id, "first");
  EXPECT_EQ(parsed->questions[1].id, "second");
}

TEST(SystemOneRequest, EnforcesBoundsAndRejectsInvalid) {
  // Missing model
  EXPECT_EQ(api::ParseSystemOneRequest(R"({"state": "x", "questions": {"q1": {}}})").error().param,
            "model");

  // Missing state
  EXPECT_EQ(api::ParseSystemOneRequest(R"({"model": "m", "questions": {"q1": {}}})").error().param,
            "state");

  // Missing questions
  EXPECT_EQ(api::ParseSystemOneRequest(R"({"model": "m", "state": "x"})").error().param,
            "questions");

  // Empty questions
  EXPECT_EQ(api::ParseSystemOneRequest(R"({"model": "m", "state": "x", "questions": {}})")
                .error()
                .message,
            "questions must not be empty");
  EXPECT_EQ(api::ParseSystemOneRequest(R"({"model": "m", "state": "x", "questions": []})")
                .error()
                .message,
            "questions must not be empty");

  // Duplicate question ID in array
  const std::string dup_id_body = R"({
    "model": "m",
    "state": "x",
    "questions": [
      {"id": "same", "type": "noul"},
      {"id": "same", "type": "noul"}
    ]
  })";
  EXPECT_THAT(api::ParseSystemOneRequest(dup_id_body).error().message,
              ::testing::HasSubstr("duplicate question id"));

  // Empty question ID
  const std::string empty_id_body = R"({
    "model": "m",
    "state": "x",
    "questions": [
      {"id": "", "type": "noul"}
    ]
  })";
  EXPECT_EQ(api::ParseSystemOneRequest(empty_id_body).error().param, "questions");

  // No count caps (D-102): one option or one level is a request shape;
  // none is refused.
  const std::string choice_single = R"({
    "model": "m", "state": "x",
    "questions": [{"id": "c1", "type": "choice", "options": ["only_one"]}]
  })";
  EXPECT_TRUE(api::ParseSystemOneRequest(choice_single).has_value());
  const std::string choice_none = R"({
    "model": "m", "state": "x",
    "questions": [{"id": "c1", "type": "choice", "options": []}]
  })";
  EXPECT_EQ(api::ParseSystemOneRequest(choice_none).error().param, "options");

  // Choice with duplicate options
  const std::string choice_dup = R"({
    "model": "m", "state": "x",
    "questions": [{"id": "c1", "type": "choice", "options": ["optA", "optA"]}]
  })";
  EXPECT_THAT(api::ParseSystemOneRequest(choice_dup).error().message,
              ::testing::HasSubstr("duplicate choice option"));

  // Levels: any positive count (11 is no longer refused), not zero.
  const std::string score_many = R"({
    "model": "m", "state": "x",
    "questions": [{"id": "s1", "type": "score", "levels": 11}]
  })";
  EXPECT_TRUE(api::ParseSystemOneRequest(score_many).has_value());
  const std::string score_zero = R"({
    "model": "m", "state": "x",
    "questions": [{"id": "s1", "type": "score", "levels": 0}]
  })";
  EXPECT_EQ(api::ParseSystemOneRequest(score_zero).error().param, "levels");

  // Score mismatched levels vs legend length
  const std::string score_mismatch = R"({
    "model": "m", "state": "x",
    "questions": [{"id": "s1", "type": "score", "levels": 3, "legend": ["a", "b"]}]
  })";
  EXPECT_THAT(api::ParseSystemOneRequest(score_mismatch).error().message,
              ::testing::HasSubstr("must match legend/options array length"));

  // Stream true refused with 400
  const std::string stream_true = R"({
    "model": "m", "state": "x", "stream": true,
    "questions": {"q1": {}}
  })";
  EXPECT_EQ(api::ParseSystemOneRequest(stream_true).error().status, 400);
}

TEST(SystemOneRequest, AcceptsMoreThan64Questions) {
  // D-102 removes Workers AI's 64-question cap; llmpalooza accepts >64 questions
  std::string body = R"({"model": "clef", "state": "batch state", "questions": [)";
  for (int i = 0; i < 70; ++i) {
    if (i > 0) body += ",";
    body += std::format(R"({{"id": "q_{}", "type": "noul", "prompt": "Question {}?"}})", i, i);
  }
  body += "]}";
  auto parsed = api::ParseSystemOneRequest(body);
  ASSERT_TRUE(parsed.has_value()) << parsed.error().message;
  EXPECT_EQ(parsed->questions.size(), 70U);
}

TEST(SystemOneRequest, IgnoresUnknownFields) {
  const std::string body = R"({
    "model": "clef",
    "state": "context",
    "extra_root_field": 123,
    "questions": {
      "q1": {
        "type": "noul",
        "custom_tag": "metadata"
      }
    }
  })";
  auto parsed = api::ParseSystemOneRequest(body);
  ASSERT_TRUE(parsed.has_value()) << parsed.error().message;
  EXPECT_THAT(parsed->ignored, ::testing::Contains("extra_root_field"));
  EXPECT_THAT(parsed->ignored, ::testing::Contains("questions.q1.custom_tag"));
}

// A decision record's images (slice P1c): upstream's `images`, as Jev and
// llama.cpp's /v1/systemone take them (base64 data URLs; raw base64 too),
// decoded at parse in order; remote URLs, non-image media and malformed
// entries are refused naming `images`; a non-empty `videos` is refused (P5),
// an empty one is no video.
TEST(SystemOneRequest, ReadsImagesAndRefusesRemoteAndVideos) {
  const std::array<std::uint8_t, 6> first{0x89, 'P', 'N', 'G', 1, 2};
  const std::array<std::uint8_t, 3> second{0xFF, 0xD8, 0xFF};
  const auto body = [](std::string_view images, std::string_view extra = {}) {
    return std::format(R"({{"model":"m","state":"x","questions":{{"q":{{"type":"noul"}}}},)"
                       R"("images":{}{}}})",
                       images, extra);
  };
  auto parsed = api::ParseSystemOneRequest(
      body(std::format(R"(["data:image/png;base64,{}","{}"])", api::Base64Encode(first),
                       api::Base64Encode(second)),
           R"(,"videos":[])"));
  ASSERT_TRUE(parsed) << parsed.error().message;
  ASSERT_EQ(parsed->images.size(), 2U);
  EXPECT_EQ(parsed->images[0].media_type, "image/png");
  EXPECT_EQ(parsed->images[0].bytes, std::vector<std::uint8_t>(first.begin(), first.end()));
  EXPECT_EQ(parsed->images[1].bytes, std::vector<std::uint8_t>(second.begin(), second.end()));
  EXPECT_TRUE(parsed->ignored.empty());
  EXPECT_GE(api::RequestBytes(*parsed), first.size() + second.size());
  for (const std::string_view bad :
       {R"("data:image/png;base64,AAAA")", R"(["https://example.com/a.png"])", R"([7])", R"([""])",
        R"(["data:audio/wav;base64,AAAA"])", R"(["data:image/png;base64,***"])"}) {
    auto refused = api::ParseSystemOneRequest(body(bad));
    ASSERT_FALSE(refused) << bad;
    EXPECT_EQ(refused.error().status, 400) << bad;
    EXPECT_EQ(refused.error().param, "images") << bad;
  }
  auto video =
      api::ParseSystemOneRequest(body("[]", R"(,"videos":["data:video/mp4;base64,AAAA"])"));
  ASSERT_FALSE(video);
  EXPECT_EQ(video.error().param, "videos");
  auto none = api::ParseSystemOneRequest(body("null"));
  ASSERT_TRUE(none) << none.error().message;
  EXPECT_TRUE(none->images.empty());
}

TEST(SystemOneEvaluation, NoulConfidenceAndProbabilities) {
  api::SystemOneQuestion q;
  q.id = "q1";
  q.type = api::SystemOneQuestionType::kNoul;
  q.options = {"false", "true"};

  // Uniform logits -> probabilities {0.5, 0.5}, confidence = 0.0, top_probability = 0.5
  std::vector<double> uniform_logits = {1.0, 1.0};
  auto ans_unif = api::EvaluateSystemOneQuestion(q, uniform_logits);
  EXPECT_NEAR(ans_unif.probabilities[0], 0.5, 1e-5);
  EXPECT_NEAR(ans_unif.probabilities[1], 0.5, 1e-5);
  EXPECT_NEAR(ans_unif.top_probability, 0.5, 1e-5);
  EXPECT_NEAR(ans_unif.confidence, 0.0, 1e-5);
  EXPECT_TRUE(ans_unif.noul_true.value());

  // Certain logits -> p_true ~ 1.0, confidence = 1.0, top_probability = 1.0
  std::vector<double> certain_logits = {-20.0, 20.0};
  auto ans_cert = api::EvaluateSystemOneQuestion(q, certain_logits);
  EXPECT_NEAR(ans_cert.probabilities[1], 1.0, 1e-5);
  EXPECT_NEAR(ans_cert.top_probability, 1.0, 1e-5);
  EXPECT_NEAR(ans_cert.confidence, 1.0, 1e-5);
  EXPECT_TRUE(ans_cert.noul_true.value());

  // False certain logits -> p_false ~ 1.0, confidence = 1.0
  std::vector<double> false_logits = {20.0, -20.0};
  auto ans_false = api::EvaluateSystemOneQuestion(q, false_logits);
  EXPECT_NEAR(ans_false.probabilities[0], 1.0, 1e-5);
  EXPECT_NEAR(ans_false.confidence, 1.0, 1e-5);
  EXPECT_FALSE(ans_false.noul_true.value());
}

TEST(SystemOneEvaluation, ChoiceConfidenceAndProbabilities) {
  api::SystemOneQuestion q;
  q.id = "q_choice";
  q.type = api::SystemOneQuestionType::kChoice;
  q.options = {"a", "b", "c", "d"};

  // 4 options uniform -> p = 0.25, confidence = 0.0
  std::vector<double> unif_logits = {2.0, 2.0, 2.0, 2.0};
  auto ans_unif = api::EvaluateSystemOneQuestion(q, unif_logits);
  EXPECT_NEAR(ans_unif.top_probability, 0.25, 1e-5);
  EXPECT_NEAR(ans_unif.confidence, 0.0, 1e-5);

  // 4 options certain on option 'b' (index 1) -> p = 1.0, confidence = 1.0, choice_answer = "b"
  std::vector<double> cert_logits = {-10.0, 20.0, -10.0, -10.0};
  auto ans_cert = api::EvaluateSystemOneQuestion(q, cert_logits);
  EXPECT_NEAR(ans_cert.top_probability, 1.0, 1e-5);
  EXPECT_NEAR(ans_cert.confidence, 1.0, 1e-5);
  ASSERT_TRUE(ans_cert.choice_answer.has_value());
  EXPECT_EQ(*ans_cert.choice_answer, "b");
}

TEST(SystemOneEvaluation, ScoreConfidenceAndExpectedValue) {
  api::SystemOneQuestion q;
  q.id = "q_score";
  q.type = api::SystemOneQuestionType::kScore;
  q.options = {"1", "2", "3"};
  q.levels = 3;

  // Uniform for 3 levels: mu = 2.0, mad = 2/3, max_mad = 1.0 -> confidence = 1/3 ~ 0.333333
  std::vector<double> unif_logits = {0.0, 0.0, 0.0};
  auto ans_unif = api::EvaluateSystemOneQuestion(q, unif_logits);
  ASSERT_TRUE(ans_unif.score_value.has_value());
  EXPECT_NEAR(*ans_unif.score_value, 2.0, 1e-5);
  EXPECT_NEAR(ans_unif.confidence, 1.0 / 3.0, 1e-5);

  // Bimodal extremes for 3 levels (p = {0.5, 0.0, 0.5}): mu = 2.0, mad = 1.0 -> confidence = 0.0
  std::vector<double> bimodal_logits = {100.0, -100.0, 100.0};
  auto ans_bimodal = api::EvaluateSystemOneQuestion(q, bimodal_logits);
  ASSERT_TRUE(ans_bimodal.score_value.has_value());
  EXPECT_NEAR(*ans_bimodal.score_value, 2.0, 1e-5);
  EXPECT_NEAR(ans_bimodal.confidence, 0.0, 1e-5);

  // Point mass on level 2 (index 1): mu = 2.0, mad = 0.0 -> confidence = 1.0
  std::vector<double> cert_logits = {-100.0, 100.0, -100.0};
  auto ans_cert = api::EvaluateSystemOneQuestion(q, cert_logits);
  ASSERT_TRUE(ans_cert.score_value.has_value());
  EXPECT_NEAR(*ans_cert.score_value, 2.0, 1e-5);
  EXPECT_NEAR(ans_cert.confidence, 1.0, 1e-5);
}

TEST(SystemOnePrompt, RendersSpansAndCanonicalText) {
  api::SystemOneRequest req;
  req.state = "system state payload";
  api::SystemOneQuestion q1;
  q1.id = "q1";
  q1.type = api::SystemOneQuestionType::kNoul;
  q1.prompt = "Is active?";
  q1.instructions = "Check flag";
  q1.criteria = "Must be 1";
  q1.options = {"false", "true"};
  req.questions.push_back(std::move(q1));

  api::SystemOneQuestion q2;
  q2.id = "q2";
  q2.type = api::SystemOneQuestionType::kChoice;
  q2.prompt = "Choose color";
  q2.options = {"red", "green", "blue"};
  req.questions.push_back(std::move(q2));

  auto rendered = api::RenderSystemOnePrompt(req);
  EXPECT_FALSE(rendered.text.empty());

  // State span
  EXPECT_EQ(rendered.text.substr(rendered.state_span.first,
                                 rendered.state_span.second - rendered.state_span.first),
            req.state);

  // Question spans
  ASSERT_EQ(rendered.question_spans.size(), 2U);
  std::string_view q1_text(rendered.text.data() + rendered.question_spans[0].first,
                           rendered.question_spans[0].second - rendered.question_spans[0].first);
  EXPECT_THAT(q1_text, ::testing::HasSubstr("Is active?"));
  EXPECT_THAT(q1_text, ::testing::HasSubstr("Check flag"));

  // Option spans
  ASSERT_EQ(rendered.option_spans.size(), 2U);
  ASSERT_EQ(rendered.option_spans[0].size(), 2U);
  EXPECT_EQ(
      rendered.text.substr(rendered.option_spans[0][0].first,
                           rendered.option_spans[0][0].second - rendered.option_spans[0][0].first),
      "false");
  EXPECT_EQ(
      rendered.text.substr(rendered.option_spans[0][1].first,
                           rendered.option_spans[0][1].second - rendered.option_spans[0][1].first),
      "true");

  ASSERT_EQ(rendered.option_spans[1].size(), 3U);
  EXPECT_EQ(
      rendered.text.substr(rendered.option_spans[1][0].first,
                           rendered.option_spans[1][0].second - rendered.option_spans[1][0].first),
      "red");
  EXPECT_EQ(
      rendered.text.substr(rendered.option_spans[1][2].first,
                           rendered.option_spans[1][2].second - rendered.option_spans[1][2].first),
      "blue");
}

TEST(ApiMediaRoutes, ImageGenerationRequestParsingAndAdjustment) {
  // Size adjustment tests
  const std::string body_1000x500 =
      R"({"model":"image-model","prompt":"a serene landscape","size":"1000x500"})";
  auto parsed_1000 = api::ParseImageGenerationRequest(body_1000x500);
  ASSERT_TRUE(parsed_1000.has_value()) << parsed_1000.error().message;
  EXPECT_EQ(parsed_1000->model, "image-model");
  EXPECT_EQ(parsed_1000->prompt, "a serene landscape");
  EXPECT_EQ(parsed_1000->adjusted_width, 992U);
  EXPECT_EQ(parsed_1000->adjusted_height, 496U);
  EXPECT_TRUE(parsed_1000->size_adjusted);
  EXPECT_FALSE(parsed_1000->size_adjustment_log.empty());

  const std::string body_4096 =
      R"({"model":"image-model","prompt":"high res scene","size":"4096x2048"})";
  auto parsed_4096 = api::ParseImageGenerationRequest(body_4096);
  ASSERT_TRUE(parsed_4096.has_value()) << parsed_4096.error().message;
  EXPECT_EQ(parsed_4096->adjusted_width, 2048U);
  EXPECT_EQ(parsed_4096->adjusted_height, 1024U);
  EXPECT_TRUE(parsed_4096->size_adjusted);

  // vLLM-Omni diffusion fields
  const std::string omni_body =
      R"({"model":"omni-model","prompt":"cat","negative_prompt":"blurry",)"
      R"("num_inference_steps":25,"true_cfg_scale":4.5,"seed":4242,)"
      R"("background":"opaque","response_format":"b64_json"})";
  auto parsed_omni = api::ParseImageGenerationRequest(omni_body);
  ASSERT_TRUE(parsed_omni.has_value()) << parsed_omni.error().message;
  EXPECT_EQ(parsed_omni->negative_prompt.value_or(""), "blurry");
  EXPECT_EQ(parsed_omni->num_inference_steps, 25U);
  EXPECT_FLOAT_EQ(parsed_omni->guidance_scale, 4.5f);
  ASSERT_TRUE(parsed_omni->seed.has_value());
  EXPECT_EQ(*parsed_omni->seed, 4242U);
  EXPECT_EQ(parsed_omni->background, "opaque");
  EXPECT_EQ(parsed_omni->response_format, "b64_json");

  // Unimplemented background=transparent and response_format=png must refuse honestly (D-128).
  auto transparent_req = api::ParseImageGenerationRequest(
      R"({"model":"omni-model","prompt":"cat","background":"transparent"})");
  ASSERT_FALSE(transparent_req.has_value());
  EXPECT_EQ(transparent_req.error().status, 400);
  auto png_req = api::ParseImageGenerationRequest(
      R"({"model":"omni-model","prompt":"cat","response_format":"png"})");
  ASSERT_FALSE(png_req.has_value());
  EXPECT_EQ(png_req.error().status, 400);

  // Ming-Image 4-channel RGBA PNG encoding and base64 round-trip header check
  std::vector<std::uint8_t> rgba_pixels(16 * 16 * 4, 128);
  for (std::size_t i = 0; i < 16 * 16; ++i) {
    rgba_pixels[i * 4 + 3] = 0;  // transparent alpha
  }
  auto b64_png = api::EncodeImageAsBase64Png(rgba_pixels, 16, 16, 4);
  ASSERT_TRUE(b64_png.has_value()) << b64_png.error().message;
  auto decoded_png = llmp::base::Base64Decode(*b64_png);
  ASSERT_TRUE(decoded_png.has_value());
  auto img_hdr = llmp::model::InspectImageHeader(*decoded_png, 1024 * 1024, 1024 * 1024);
  ASSERT_TRUE(img_hdr.has_value()) << img_hdr.error();
  EXPECT_EQ(img_hdr->width, 16U);
  EXPECT_EQ(img_hdr->height, 16U);
  EXPECT_EQ(img_hdr->channels, 4U);

  // FormatImageGenerationResponse
  api::ImageGenerationResult res;
  res.created = 1700000000;
  res.width = 992;
  res.height = 496;
  res.b64_images.push_back(*b64_png);
  std::string formatted = api::FormatImageGenerationResponse(res);
  auto doc = json::Parse(formatted);
  ASSERT_TRUE(doc.has_value());
  EXPECT_EQ(In(doc->root(), {"created"}).int64(), 1700000000);
  EXPECT_EQ(In(doc->root(), {"data"}).size(), 1U);
  EXPECT_EQ(In(In(doc->root(), {"data"}).at(0), {"b64_json"}).string(), *b64_png);

  // Refusal of malformed / non-positive size
  EXPECT_FALSE(api::ParseImageGenerationRequest(R"({"model":"m","prompt":"p","size":"invalid"})")
                   .has_value());
  EXPECT_FALSE(
      api::ParseImageGenerationRequest(R"({"model":"m","prompt":"p","size":"0x500"})").has_value());
  EXPECT_FALSE(api::ParseImageGenerationRequest(R"({"model":"m","prompt":"p","size":"-100x500"})")
                   .has_value());

  // Refusal of url response_format
  auto url_req =
      api::ParseImageGenerationRequest(R"({"model":"m","prompt":"p","response_format":"url"})");
  EXPECT_FALSE(url_req.has_value());
  EXPECT_EQ(url_req.error().param, "response_format");
}

TEST(ApiMediaRoutes, ImageEditRequestParsing) {
  // Create a minimal 16x16 reference PNG
  std::vector<std::uint8_t> rgb_pixels(16 * 16 * 3, 200);
  auto ref_png = llmp::model::EncodePng(rgb_pixels, 3, 16, 16);
  ASSERT_TRUE(ref_png.has_value()) << ref_png.error();
  std::string b64_ref = api::Base64Encode(*ref_png);

  std::vector<std::uint8_t> mask_pixels(16 * 16 * 3, 255);
  auto mask_png = llmp::model::EncodePng(mask_pixels, 3, 16, 16);
  ASSERT_TRUE(mask_png.has_value()) << mask_png.error();
  std::string b64_mask = api::Base64Encode(*mask_png);

  // Valid edit request with data-URI image and mask
  std::string valid_edit = std::format(
      R"({{"model":"edit-model","prompt":"remove background","image":"data:image/png;base64,{}","mask":"{}"}})",
      b64_ref, b64_mask);
  auto parsed = api::ParseImageGenerationRequest(valid_edit, /*is_edit=*/true);
  ASSERT_TRUE(parsed.has_value()) << parsed.error().message;
  EXPECT_TRUE(parsed->is_edit);
  ASSERT_EQ(parsed->reference_images.size(), 1U);
  EXPECT_EQ(parsed->reference_images[0].size(), ref_png->size());
  ASSERT_TRUE(parsed->mask_image.has_value());
  EXPECT_EQ(parsed->mask_image->size(), mask_png->size());

  // Array of images
  std::string multi_edit = std::format(
      R"({{"model":"edit-model","prompt":"combine","image":["{}","{}"]}})", b64_ref, b64_ref);
  auto multi_parsed = api::ParseImageGenerationRequest(multi_edit, /*is_edit=*/true);
  ASSERT_TRUE(multi_parsed.has_value()) << multi_parsed.error().message;
  EXPECT_EQ(multi_parsed->reference_images.size(), 2U);

  // Refusal when image is missing for edit
  auto missing_img =
      api::ParseImageGenerationRequest(R"({"model":"edit-model","prompt":"p"})", /*is_edit=*/true);
  EXPECT_FALSE(missing_img.has_value());
  EXPECT_EQ(missing_img.error().param, "image");

  // Refusal when image is invalid
  auto invalid_img = api::ParseImageGenerationRequest(
      R"({"model":"edit-model","prompt":"p","image":"not_an_image_data"})", /*is_edit=*/true);
  EXPECT_FALSE(invalid_img.has_value());
  EXPECT_EQ(invalid_img.error().param, "image");
}

TEST(ApiMediaRoutes, AudioSpeechRequestParsing) {
  // Create a minimal 24 kHz WAV clip
  std::vector<float> samples(24000, 0.0f);
  auto wav = llmp::base::EncodeWavPcm16(samples, 24000, 1);
  ASSERT_TRUE(wav.has_value()) << wav.error();
  std::string b64_wav = api::Base64Encode(*wav);

  std::string body =
      std::format(R"({{"model":"breeze-tts-2","input":"Hello world","voice":"custom",)"
                  R"("instructions":"speak softly with a warm tone",)"
                  R"("reference_audio":"{}","reference_text":"Hello there",)"
                  R"("speed":1.25,"response_format":"wav"}})",
                  b64_wav);
  auto parsed = api::ParseAudioSpeechRequest(body);
  ASSERT_TRUE(parsed.has_value()) << parsed.error().message;
  EXPECT_EQ(parsed->model, "breeze-tts-2");
  EXPECT_EQ(parsed->input, "Hello world");
  EXPECT_EQ(parsed->voice, "custom");
  ASSERT_TRUE(parsed->instructions.has_value());
  EXPECT_EQ(*parsed->instructions, "speak softly with a warm tone");
  ASSERT_TRUE(parsed->reference_audio.has_value());
  EXPECT_EQ(parsed->reference_audio->size(), wav->size());
  EXPECT_EQ(parsed->reference_text, "Hello there");
  EXPECT_TRUE(parsed->ignored.empty());
  EXPECT_FLOAT_EQ(parsed->speed, 1.25f);
  EXPECT_EQ(parsed->response_format, "wav");

  // EncodeAudioSpeechWav verification
  auto encoded_wav = api::EncodeAudioSpeechWav(samples, 24000);
  ASSERT_TRUE(encoded_wav.has_value()) << encoded_wav.error().message;
  auto wav_info = llmp::base::InspectWavHeader(*encoded_wav, 1024 * 1024, 10.0);
  ASSERT_TRUE(wav_info.has_value()) << wav_info.error();
  EXPECT_EQ(wav_info->sample_rate, 24000U);
  EXPECT_EQ(wav_info->channels, 1U);

  // Refusal of invalid reference audio WAV header
  auto invalid_audio = api::ParseAudioSpeechRequest(
      R"({"model":"m","input":"hi","reference_audio":"aW52YWxpZF93YXZfZGF0YQ=="})");
  EXPECT_FALSE(invalid_audio.has_value());
  EXPECT_EQ(invalid_audio.error().param, "reference_audio");

  // A transcript is the reference audio's: alone it is refused.
  auto text_alone =
      api::ParseAudioSpeechRequest(R"({"model":"m","input":"hi","reference_text":"words"})");
  ASSERT_FALSE(text_alone.has_value());
  EXPECT_EQ(text_alone.error().param, "reference_text");
  auto text_not_string =
      api::ParseAudioSpeechRequest(R"({"model":"m","input":"hi","reference_text":7})");
  ASSERT_FALSE(text_not_string.has_value());
  EXPECT_EQ(text_not_string.error().param, "reference_text");
  // A reference that is not a string is refused, never dropped; null is
  // absent.
  for (const std::string_view value : {"7", "{}", "[\"aGk=\"]", "true"}) {
    auto not_string = api::ParseAudioSpeechRequest(
        std::format(R"({{"model":"m","input":"hi","reference_audio":{}}})", value));
    ASSERT_FALSE(not_string.has_value()) << value;
    EXPECT_EQ(not_string.error().status, 400) << value;
    EXPECT_EQ(not_string.error().param, "reference_audio") << value;
    EXPECT_EQ(not_string.error().message, "reference_audio must be a base64 string") << value;
  }
  auto nulls = api::ParseAudioSpeechRequest(
      R"({"model":"m","input":"hi","reference_audio":null,"reference_text":null})");
  ASSERT_TRUE(nulls.has_value()) << nulls.error().message;
  EXPECT_FALSE(nulls->reference_audio.has_value());
  EXPECT_FALSE(nulls->reference_text.has_value());
  EXPECT_TRUE(nulls->ignored.empty());

  // Refusal of out-of-range speed
  auto bad_speed_low = api::ParseAudioSpeechRequest(R"({"model":"m","input":"hi","speed":0.1})");
  EXPECT_FALSE(bad_speed_low.has_value());
  EXPECT_EQ(bad_speed_low.error().param, "speed");

  auto bad_speed_high = api::ParseAudioSpeechRequest(R"({"model":"m","input":"hi","speed":5.0})");
  EXPECT_FALSE(bad_speed_high.has_value());
  EXPECT_EQ(bad_speed_high.error().param, "speed");
  // The extensions (P6a-2g): language, seed and the sampling.
  auto extended = api::ParseAudioSpeechRequest(
      R"({"model":"m","input":"hi","language":"English","seed":7,"temperature":0,)"
      R"("top_k":50,"top_p":0.9,"repetition_penalty":1.05})");
  ASSERT_TRUE(extended.has_value()) << extended.error().message;
  EXPECT_EQ(extended->language, "English");
  EXPECT_EQ(extended->seed, 7U);
  EXPECT_EQ(extended->temperature, 0.0F);
  EXPECT_EQ(extended->top_k, 50U);
  EXPECT_EQ(extended->top_p, 0.9F);
  EXPECT_EQ(extended->repetition_penalty, 1.05F);
  EXPECT_TRUE(extended->ignored.empty());
  for (const auto* bad :
       {R"({"model":"m","input":"hi","temperature":-1})", R"({"model":"m","input":"hi","top_p":0})",
        R"({"model":"m","input":"hi","repetition_penalty":0})",
        R"({"model":"m","input":"hi","top_k":-2})", R"({"model":"m","input":"hi","seed":-1})",
        R"({"model":"m","input":"hi","language":""})"}) {
    auto refused = api::ParseAudioSpeechRequest(bad);
    EXPECT_FALSE(refused.has_value()) << bad;
  }
}

// The smallest request memory `parse` succeeds in: the parse's peak charge.
template <typename Parse>
std::uint64_t PeakParseCharge(Parse parse) {
  std::uint64_t lo = 0;
  std::uint64_t hi = std::uint64_t{1} << 32U;
  while (lo + 1 < hi) {
    const std::uint64_t mid = lo + (hi - lo) / 2;
    llmp::runtime::RequestMemory memory(mid);
    if (parse(memory)) {
      hi = mid;
    } else {
      lo = mid;
    }
  }
  return hi;
}

// The reference clip is decoded once, into the request, and charged as the
// bytes it holds: no second copy and no WAV decode peak the route never
// performs (MediaAPI). The body is the client's (charged by the connection).
TEST(ApiMediaRoutes, AudioSpeechReferencePeakIsTheDecodedClip) {
  std::vector<float> samples(std::size_t{24000} * 10, 0.25f);  // 10 s, 24 kHz, mono
  auto wav = llmp::base::EncodeWavPcm16(samples, 24000, 1);
  ASSERT_TRUE(wav.has_value()) << wav.error();
  for (const std::string_view prefix : {"", "data:audio/wav;base64,"}) {
    const std::string body = std::format(R"({{"model":"m","input":"hi","reference_audio":"{}{}"}})",
                                         prefix, api::Base64Encode(*wav));
    const std::uint64_t peak = PeakParseCharge([&](llmp::runtime::RequestMemory& memory) {
      auto parsed = api::ParseAudioSpeechRequest(body, &memory);
      return parsed.has_value() && parsed->reference_audio &&
             parsed->reference_audio->size() == wav->size();
    });
    const std::uint64_t working = json::ParseWorkingBytes(body);
    std::printf(
        "speech reference: %zu-byte clip, %zu-byte body: peak charge %llu bytes "
        "(parse working set %llu)\n",
        wav->size(), body.size(), static_cast<unsigned long long>(peak),
        static_cast<unsigned long long>(working));
    // The working set, the clip once and the request's small fields.
    EXPECT_GE(peak, working + wav->size()) << prefix;
    EXPECT_LE(peak, working + wav->size() + 1024) << prefix;
  }
}

TEST(ApiMediaRoutes, AudioSpeechReferenceRefusesMalformedBase64) {
  std::vector<float> samples(240, 0.0f);
  auto wav = llmp::base::EncodeWavPcm16(samples, 24000, 1);
  ASSERT_TRUE(wav.has_value()) << wav.error();
  const std::string good = api::Base64Encode(*wav);
  // Not a multiple of 4.
  const std::string truncated_b64 = good.substr(0, good.size() - 1);
  // Valid base64 of a WAV cut short: its data chunk runs past the end.
  const std::string truncated_wav =
      api::Base64Encode(std::span<const std::uint8_t>(*wav).first(wav->size() - 64));
  // A header declaring a 4 GiB data chunk over a 44-byte file (0xFFFFFFFE:
  // 0xFFFFFFFF is the streaming writers' "to the end").
  std::vector<std::uint8_t> huge(wav->begin(), wav->begin() + 44);
  huge[40] = 0xFE;
  huge[41] = huge[42] = huge[43] = 0xFF;
  const std::string huge_b64 = api::Base64Encode(huge);
  for (const std::string& value :
       {std::string("!!!!"), std::string("QQ=A"), std::string("QUJD===="), truncated_b64,
        std::string("data:audio/wav;base64"), std::string("data:audio/wav;base64,"), truncated_wav,
        huge_b64, std::string("UklGRg==")}) {
    llmp::runtime::RequestMemory memory(std::uint64_t{64} << 20U);
    auto parsed = api::ParseAudioSpeechRequest(
        std::format(R"({{"model":"m","input":"hi","reference_audio":"{}"}})", value), &memory);
    ASSERT_FALSE(parsed.has_value()) << value.substr(0, 32);
    EXPECT_EQ(parsed.error().status, 400) << value.substr(0, 32);
    EXPECT_EQ(parsed.error().param, "reference_audio") << value.substr(0, 32);
    EXPECT_EQ(memory.used(), 0U);
  }
  // A clip larger than the memory is a memory refusal (413), before decoding.
  std::vector<float> long_clip(24000, 0.0f);
  auto long_wav = llmp::base::EncodeWavPcm16(long_clip, 24000, 1);
  ASSERT_TRUE(long_wav.has_value());
  const std::string body = std::format(R"({{"model":"m","input":"hi","reference_audio":"{}"}})",
                                       api::Base64Encode(*long_wav));
  llmp::runtime::RequestMemory small(json::ParseWorkingBytes(body) + 1024);
  auto refused = api::ParseAudioSpeechRequest(body, &small);
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().status, 413);
  EXPECT_EQ(small.used(), 0U);
}

// Every parser that takes base64 media (image edits and their mask, the
// WebUI's img2img init_images and mask, a video job's image) decodes each
// once, into the request, charged as exactly its decoded bytes: no second
// copy and no decode peak the route never performs (MediaAPI).
struct MediaFieldCase {
  std::string_view name;
  std::string_view param;  // the field a malformed value is refused at
  std::function<std::string(std::string_view image, std::string_view mask)> body;
  std::function<std::expected<std::uint64_t, api::Error>(std::string_view body,
                                                         llmp::runtime::RequestMemory* memory)>
      parse;  // the media bytes the request holds
};

std::vector<MediaFieldCase> MediaFieldCases() {
  const auto held = [](const api::ImageGenerationRequest& r) {
    std::uint64_t bytes = r.mask_image ? r.mask_image->size() : 0;
    for (const auto& image : r.reference_images) bytes += image.size();
    return bytes;
  };
  return {
      {.name = "image edit",
       .param = "image",
       .body =
           [](std::string_view image, std::string_view mask) {
             return std::format(R"({{"model":"m","prompt":"p","image":"{}","mask":"{}"}})", image,
                                mask);
           },
       .parse = [held](std::string_view body, llmp::runtime::RequestMemory* memory)
           -> std::expected<std::uint64_t, api::Error> {
         auto r = api::ParseImageGenerationRequest(body, memory, /*is_edit=*/true);
         if (!r) return std::unexpected(r.error());
         return held(*r);
       }},
      {.name = "image edit mask",
       .param = "mask",
       .body =
           [](std::string_view image, std::string_view mask) {
             return std::format(R"({{"model":"m","prompt":"p","image":"{}","mask":"{}"}})", mask,
                                image);
           },
       .parse = [held](std::string_view body, llmp::runtime::RequestMemory* memory)
           -> std::expected<std::uint64_t, api::Error> {
         auto r = api::ParseImageGenerationRequest(body, memory, /*is_edit=*/true);
         if (!r) return std::unexpected(r.error());
         return held(*r);
       }},
      {.name = "img2img",
       .param = "init_images",
       .body =
           [](std::string_view image, std::string_view mask) {
             return std::format(R"({{"prompt":"p","init_images":["{}"],"mask":"{}"}})", image,
                                mask);
           },
       .parse = [held](std::string_view body, llmp::runtime::RequestMemory* memory)
           -> std::expected<std::uint64_t, api::Error> {
         auto r = api::ParseSdWebUiRequest(body, memory, /*is_img2img=*/true, "m");
         if (!r) return std::unexpected(r.error());
         return held(*r);
       }},
      {.name = "img2img mask",
       .param = "mask",
       .body =
           [](std::string_view image, std::string_view mask) {
             return std::format(R"({{"prompt":"p","init_images":["{}"],"mask":"{}"}})", mask,
                                image);
           },
       .parse = [held](std::string_view body, llmp::runtime::RequestMemory* memory)
           -> std::expected<std::uint64_t, api::Error> {
         auto r = api::ParseSdWebUiRequest(body, memory, /*is_img2img=*/true, "m");
         if (!r) return std::unexpected(r.error());
         return held(*r);
       }},
      {.name = "video image",
       .param = "image",
       .body =
           [](std::string_view image, std::string_view /*mask*/) {
             return std::format(R"({{"model":"m","prompt":"p","image":"{}"}})", image);
           },
       .parse = [](std::string_view body, llmp::runtime::RequestMemory* memory)
           -> std::expected<std::uint64_t, api::Error> {
         auto r = api::ParseVideoJobRequest(body, memory);
         if (!r) return std::unexpected(r.error());
         return r->image ? r->image->size() : 0;
       }},
  };
}

TEST(ApiMediaRoutes, MediaFieldPeakIsTheDecodedMedia) {
  std::vector<std::uint8_t> pixels(std::size_t{256} * 256 * 3);
  for (std::size_t i = 0; i < pixels.size(); ++i) pixels[i] = static_cast<std::uint8_t>(i * 7);
  auto png = llmp::model::EncodePng(pixels, 3, 256, 256);
  ASSERT_TRUE(png.has_value()) << png.error();
  const std::string b64 = "data:image/png;base64," + api::Base64Encode(*png);
  for (const auto& c : MediaFieldCases()) {
    const std::string body = c.body(b64, b64);
    const auto solo = c.parse(body, nullptr);
    ASSERT_TRUE(solo.has_value()) << c.name << ": " << solo.error().message;
    const std::uint64_t media = *solo;
    const std::uint64_t peak = PeakParseCharge(
        [&](llmp::runtime::RequestMemory& memory) { return c.parse(body, &memory).has_value(); });
    const std::uint64_t working = json::ParseWorkingBytes(body);
    std::printf("%.*s: %llu media bytes, %zu-byte body: peak charge %llu (working set %llu)\n",
                static_cast<int>(c.name.size()), c.name.data(),
                static_cast<unsigned long long>(media), body.size(),
                static_cast<unsigned long long>(peak), static_cast<unsigned long long>(working));
    // The working set, the media once and the request's small fields.
    EXPECT_GE(peak, working + media) << c.name;
    EXPECT_LE(peak, working + media + 2048) << c.name;
  }
}

TEST(ApiMediaRoutes, MediaFieldsRefuseMalformedBase64) {
  std::vector<std::uint8_t> pixels(std::size_t{16} * 16 * 3, 100);
  auto png = llmp::model::EncodePng(pixels, 3, 16, 16);
  ASSERT_TRUE(png.has_value()) << png.error();
  const std::string good = api::Base64Encode(*png);
  const std::string signature_only = api::Base64Encode(std::span(*png).first(8));
  for (const auto& c : MediaFieldCases()) {
    for (const std::string& value :
         {std::string("!!!!"), std::string("QQ=A"), std::string("QUJD===="),
          good.substr(0, good.size() - 1), std::string("data:image/png;base64"),
          std::string("data:image/png;base64,"), std::string("data:image/png;utf8,AAAA"),
          std::string("https://example.com/a.png"), std::string("aGVsbG8="), signature_only}) {
      llmp::runtime::RequestMemory memory(std::uint64_t{64} << 20U);
      auto parsed = c.parse(c.body(value, good), &memory);
      ASSERT_FALSE(parsed.has_value()) << c.name << ": " << value.substr(0, 32);
      EXPECT_EQ(parsed.error().status, 400) << c.name << ": " << value.substr(0, 32);
      EXPECT_EQ(parsed.error().param, c.param) << c.name << ": " << value.substr(0, 32);
      EXPECT_EQ(memory.used(), 0U);
    }
    // Media larger than the memory is a memory refusal (413), before decoding.
    std::vector<std::uint8_t> big_pixels(std::size_t{128} * 128 * 3, 1);
    auto big = llmp::model::EncodePng(big_pixels, 3, 128, 128);
    ASSERT_TRUE(big.has_value());
    const std::string body = c.body(api::Base64Encode(*big), good);
    llmp::runtime::RequestMemory small(json::ParseWorkingBytes(body) + 4096);
    auto refused = c.parse(body, &small);
    ASSERT_FALSE(refused.has_value()) << c.name;
    EXPECT_EQ(refused.error().status, 413) << c.name;
    EXPECT_EQ(small.used(), 0U);
  }
}

TEST(ApiMediaRoutes, MediaParserMemoryRefusals) {
  // 1. Working bytes refusal (413) when RequestMemory cannot hold JSON parse working set
  llmp::runtime::RequestMemory tiny_memory(100, 100);
  auto res_img = api::ParseImageGenerationRequest(
      R"({"model":"image","prompt":"a large prompt text to exceed the tiny memory limit"})",
      &tiny_memory);
  EXPECT_FALSE(res_img.has_value());
  EXPECT_EQ(res_img.error().status, 413);
  EXPECT_EQ(res_img.error().code, "request_too_large");

  auto res_sd = api::ParseSdWebUiRequest(
      R"({"prompt":"a large prompt text to exceed the tiny memory limit"})", &tiny_memory);
  EXPECT_FALSE(res_sd.has_value());
  EXPECT_EQ(res_sd.error().status, 413);

  auto res_speech = api::ParseAudioSpeechRequest(
      R"({"model":"alpha","input":"speech input text exceeding tiny memory limit"})", &tiny_memory);
  EXPECT_FALSE(res_speech.has_value());
  EXPECT_EQ(res_speech.error().status, 413);

  auto res_video = api::ParseVideoJobRequest(
      R"({"model":"video","prompt":"video prompt text exceeding tiny memory limit"})",
      &tiny_memory);
  EXPECT_FALSE(res_video.has_value());
  EXPECT_EQ(res_video.error().status, 413);

  // 2. Base64 decoded bytes refusal before allocating vector
  llmp::runtime::RequestMemory b64_limit_memory(10000, 10000);
  std::string large_b64(20000, 'A');
  std::string img_body = std::format(R"({{"model":"m","prompt":"p","image":"{}"}})", large_b64);
  auto res_b64 = api::ParseImageGenerationRequest(img_body, &b64_limit_memory, /*is_edit=*/true);
  EXPECT_FALSE(res_b64.has_value());
  EXPECT_EQ(res_b64.error().status, 413);

  // 3. Audio transcription WAV sample footprint refusal
  // 1 sec of audio at 16 kHz = 16000 frames. Window buffer footprint requires ~192 KB.
  std::vector<float> pcm16(16000, 0.0f);
  auto wav_encoded = llmp::base::EncodeWavPcm16(pcm16, 16000, 1);
  ASSERT_TRUE(wav_encoded.has_value());
  std::string b64_wav = api::Base64Encode(*wav_encoded);

  // Not enough memory for the JSON working bytes and the base64 payload
  llmp::runtime::RequestMemory wav_limit_memory(40000, 40000);
  std::string trsc_body = std::format(R"({{"model":"whisper","file":"{}"}})", b64_wav);
  auto res_trsc = api::ParseAudioTranscriptionRequest(trsc_body, &wav_limit_memory);
  EXPECT_FALSE(res_trsc.has_value());
  EXPECT_EQ(res_trsc.error().status, 413);
  EXPECT_EQ(res_trsc.error().code, "request_too_large");
}

TEST(ApiMediaRoutes, VideoJobRequestDurationAndSecondsParsing) {
  // seconds and fps calculates num_frames = round(seconds * fps) + 1
  auto v1 = api::ParseVideoJobRequest(R"({"model":"wan2.1","prompt":"p","seconds":3.0,"fps":16})");
  ASSERT_TRUE(v1.has_value()) << v1.error().message;
  EXPECT_EQ(v1->fps, 16U);
  EXPECT_EQ(v1->num_frames, 49U);  // llround(3.0 * 16) + 1 = 49

  // duration_seconds alias
  auto v2 = api::ParseVideoJobRequest(
      R"({"model":"wan2.1","prompt":"p","duration_seconds":2.5,"fps":24})");
  ASSERT_TRUE(v2.has_value()) << v2.error().message;
  EXPECT_EQ(v2->fps, 24U);
  EXPECT_EQ(v2->num_frames, 61U);  // llround(2.5 * 24) + 1 = 61

  // Explicit num_frames overrides seconds
  auto v3 = api::ParseVideoJobRequest(
      R"({"model":"wan2.1","prompt":"p","num_frames":25,"seconds":5.0,"fps":16})");
  ASSERT_TRUE(v3.has_value()) << v3.error().message;
  EXPECT_EQ(v3->num_frames, 25U);

  // Invalid seconds ranges
  EXPECT_FALSE(api::ParseVideoJobRequest(R"({"model":"m","prompt":"p","seconds":0})").has_value());
  EXPECT_FALSE(
      api::ParseVideoJobRequest(R"({"model":"m","prompt":"p","seconds":-2.5})").has_value());
  EXPECT_FALSE(
      api::ParseVideoJobRequest(R"({"model":"m","prompt":"p","seconds":65.0})").has_value());
}

TEST(ApiMediaRoutes, VideoJobStoreLifecycle) {
  api::VideoJobStore store;
  api::VideoJobRequest req;
  req.model = "wan2.1";
  req.prompt = "timelapse of blooming flowers";
  req.size = "832x480";
  req.adjusted_width = 832;
  req.adjusted_height = 480;
  req.num_frames = 81;
  req.fps = 24;

  const std::int64_t t0 = 1000;
  auto created = store.CreateJob(req, t0, 100);
  ASSERT_TRUE(created.has_value()) << created.error().message;
  EXPECT_EQ(created->state, api::VideoJobState::kQueued);
  EXPECT_FALSE(created->content_available);
  EXPECT_EQ(created->expires_at, 0);
  const std::string job_id = created->id;

  // Polling queued status (even past t0 + 100, queued jobs do not expire before completion: A3)
  auto get_queued = store.GetJob(job_id, t0 + 150);
  ASSERT_TRUE(get_queued.has_value());
  EXPECT_EQ(get_queued->state, api::VideoJobState::kQueued);
  EXPECT_FALSE(get_queued->content_available);

  // Complete job with video payload
  std::vector<std::byte> mp4_payload(1024, std::byte{0x55});
  EXPECT_TRUE(store.CompleteJob(job_id, mp4_payload, t0 + 20));

  // Polling completed status
  auto get_completed = store.GetJob(job_id, t0 + 25);
  ASSERT_TRUE(get_completed.has_value());
  EXPECT_EQ(get_completed->state, api::VideoJobState::kCompleted);
  EXPECT_TRUE(get_completed->content_available);
  EXPECT_EQ(get_completed->expires_at, t0 + 120);

  // FormatVideoJobStatus
  std::string status_json = api::FormatVideoJobStatus(*get_completed);
  auto doc = json::Parse(status_json);
  ASSERT_TRUE(doc.has_value());
  EXPECT_EQ(In(doc->root(), {"status"}).string(), "completed");
  EXPECT_EQ(In(doc->root(), {"content_available"}).boolean(), true);

  // Multiple downloads work via GetContent until DeleteJob or TTL expiry
  auto fetched = store.GetContent(job_id, t0 + 30);
  ASSERT_TRUE(fetched.has_value());
  EXPECT_EQ(fetched->size(), 1024U);
  EXPECT_EQ((*fetched)[0], std::byte{0x55});

  auto second_fetch = store.GetContent(job_id, t0 + 32);
  ASSERT_TRUE(second_fetch.has_value());
  EXPECT_EQ(second_fetch->size(), 1024U);

  // Expiration test: expires_at is completed_at (t0 + 10) + ttl (50) = t0 + 60, and PruneExpired
  // erases expired terminal jobs (A3)
  auto exp_job = store.CreateJob(req, t0, 50);
  ASSERT_TRUE(exp_job.has_value());
  EXPECT_TRUE(store.CompleteJob(exp_job->id, mp4_payload, t0 + 10));
  // Advance to expiration (t0 + 60 >= t0 + 10 + 50): entry is pruned and erased
  auto get_expired = store.GetJob(exp_job->id, t0 + 60);
  EXPECT_FALSE(get_expired.has_value());
  EXPECT_FALSE(store.GetContent(exp_job->id, t0 + 60).has_value());

  // DeleteJob
  EXPECT_TRUE(store.DeleteJob(job_id));
  EXPECT_FALSE(store.GetJob(job_id, t0 + 70).has_value());
  EXPECT_FALSE(store.DeleteJob(job_id));
}

TEST(ApiHost, OnlyLoopbackNames) {
  for (const std::string_view ok : {"localhost", "localhost:8114", "127.0.0.1", "127.0.0.1:8114",
                                    "127.9.9.9:1", "[::1]", "[::1]:8114", "LocalHost:8114"}) {
    EXPECT_TRUE(api::IsLoopbackHost(ok)) << ok;
  }
  for (const std::string_view bad :
       {"", "example.com", "evil.localhost", "10.0.0.1:8114", "[::2]:8114", "[::1", "[::1]x",
        "localhost.:80", "localhost:", "localhost:80:80"}) {
    EXPECT_FALSE(api::IsLoopbackHost(bad)) << bad;
  }
}

// ---------------------------------------------------------------- binding

llmp::platform::InterfaceAddress Address(std::string_view interface, std::string_view text,
                                         bool loopback = false) {
  llmp::platform::InterfaceAddress a;
  a.interface = std::string(interface);
  a.ipv6 = text.contains(':');
  const std::string owned(text);
  EXPECT_EQ(::inet_pton(a.ipv6 ? AF_INET6 : AF_INET, owned.c_str(), a.bytes.data()), 1) << text;
  a.up = true;
  a.loopback = loopback;
  return a;
}

// spark-b's interfaces as `ip addr` showed them on 2026-09-28, shortened.
std::vector<llmp::platform::InterfaceAddress> SparkAddresses(bool tailscale = true) {
  std::vector<llmp::platform::InterfaceAddress> list = {
      Address("lo", "127.0.0.1", true),
      Address("lo", "::1", true),
      Address("enP7s7", "192.168.0.101"),
      Address("enP7s7", "fdd0:5b0c:6852:482c::1"),
      Address("enP7s7", "fe80::1864:c1f4:4501:7925"),
      Address("docker0", "172.17.0.1")};
  if (tailscale) {
    list.push_back(Address("tailscale0", "100.114.118.63"));
    list.push_back(Address("tailscale0", "fd7a:115c:a1e0::2e31:7640"));
    list.push_back(Address("tailscale0", "fe80::a007:23ed:e98f:b08e"));
  }
  return list;
}

// A resolver that knows the tailnet's names, as MagicDNS answers them.
std::optional<std::string> SparkReverse(const llmp::platform::InterfaceAddress& a) {
  const std::string text = a.Text();
  if (text == "100.114.118.63" || text == "fd7a:115c:a1e0::2e31:7640") {
    return "spark-b.coati-puffin.ts.net";
  }
  if (text == "192.168.0.101") {
    return "spark-56f5.lan";
  }
  return std::nullopt;
}

std::vector<std::string> Endpoints(const api::Listening& l) {
  std::vector<std::string> out;
  out.reserve(l.endpoints.size());
  for (const auto& e : l.endpoints) {
    out.push_back(e.ipv6 ? std::format("[{}]:{}", e.address, e.port)
                         : std::format("{}:{}", e.address, e.port));
  }
  return out;
}

llmp::config::ClientConfig Bind(const std::vector<std::string_view>& entries) {
  llmp::config::ClientConfig client;
  client.bind.clear();
  for (const std::string_view e : entries) {
    auto entry = llmp::config::ParseBindEntry(e);
    EXPECT_TRUE(entry.has_value()) << e;
    client.bind.push_back(entry.value_or(llmp::config::BindEntry{}));
  }
  return client;
}

TEST(Binding, TheDefaultServesLoopbackAndTheTailnet) {
  const api::Listening l = api::ResolveListening(llmp::config::ClientConfig{}, SparkAddresses(),
                                                 "spark-56f5", SparkReverse);
  EXPECT_THAT(Endpoints(l), ElementsAre("127.0.0.1:8114", "[::1]:8114", "100.114.118.63:8114",
                                        "[fd7a:115c:a1e0::2e31:7640]:8114"));
  EXPECT_THAT(l.unauthenticated, IsEmpty());
  EXPECT_THAT(l.notes, ElementsAre(HasSubstr("spark-b.coati-puffin.ts.net")));
  api::HostGuard hosts = l.hosts;
  for (const std::string_view ok :
       {"spark-b.coati-puffin.ts.net", "spark-b.coati-puffin.ts.net:8114", "Spark-B:8114",
        "spark-56f5", "100.114.118.63:8114", "[fd7a:115c:a1e0::2e31:7640]:8114", "localhost"}) {
    EXPECT_TRUE(hosts.AllowsHost(ok)) << ok;
  }
  for (const std::string_view bad :
       {"evil.coati-puffin.ts.net", "spark-b.coati-puffin.ts.net.", "coati-puffin.ts.net",
        "192.168.0.101:8114", "spark-56f5.lan", "100.114.118.64", "evil.example", "[fe80::1]"}) {
    EXPECT_FALSE(hosts.AllowsHost(bad)) << bad;
  }
}

TEST(Binding, WithoutTailscaleItServesLoopbackOnly) {
  auto addresses = SparkAddresses(false);
  // No ::1 either: an IPv6-less host.
  std::erase_if(addresses, [](const auto& a) { return a.ipv6; });
  const api::Listening l =
      api::ResolveListening(llmp::config::ClientConfig{}, addresses, "spark-56f5", SparkReverse);
  EXPECT_THAT(Endpoints(l), ElementsAre("127.0.0.1:8114"));
  EXPECT_THAT(l.notes, ElementsAre(HasSubstr("no tailnet interface found")));
  EXPECT_THAT(l.unauthenticated, IsEmpty());
}

// 100.64.0.0/10 is also carriers' shared address space: only Tailscale's
// interface makes it the tailnet.
TEST(Binding, ACarriersSharedAddressIsNotTheTailnet) {
  std::vector<llmp::platform::InterfaceAddress> addresses = {Address("lo", "127.0.0.1", true),
                                                             Address("wwan0", "100.72.1.2")};
  api::Listening l = api::ResolveListening(Bind({"tailscale"}), addresses, "h", nullptr);
  EXPECT_THAT(Endpoints(l), IsEmpty());
  // Tailscale's IPv6 range marks a renamed tunnel as the tailnet.
  addresses.push_back(Address("ts9", "100.100.1.2"));
  addresses.push_back(Address("ts9", "fd7a:115c:a1e0::9"));
  l = api::ResolveListening(Bind({"tailscale"}), addresses, "h", nullptr);
  EXPECT_THAT(Endpoints(l), ElementsAre("100.100.1.2:8114", "[fd7a:115c:a1e0::9]:8114"));
  EXPECT_THAT(l.notes, ElementsAre(HasSubstr("MagicDNS name is unknown")));
}

TEST(Binding, ExplicitAddressesAreUnauthenticatedUnlessLoopbackOrTailnet) {
  // A wildcard: every address of its family passes the Host check, it
  // covers loopback's on the same port, and the start log says it is
  // served without authentication.
  api::Listening l = api::ResolveListening(Bind({"loopback", "0.0.0.0", "tailscale"}),
                                           SparkAddresses(), "spark-56f5", SparkReverse);
  EXPECT_THAT(Endpoints(l),
              ElementsAre("[::1]:8114", "0.0.0.0:8114", "[fd7a:115c:a1e0::2e31:7640]:8114"));
  ASSERT_THAT(l.unauthenticated, ElementsAre(HasSubstr("serving without authentication")));
  EXPECT_THAT(l.unauthenticated[0], HasSubstr("0.0.0.0:8114"));
  EXPECT_TRUE(l.hosts.AllowsHost("192.168.0.101:8114"));
  EXPECT_TRUE(l.hosts.AllowsHost("172.17.0.1"));
  EXPECT_TRUE(l.hosts.AllowsHost("spark-56f5.lan"));
  EXPECT_TRUE(l.hosts.AllowsHost("spark-b"));
  EXPECT_FALSE(l.hosts.AllowsHost("[fdd0:5b0c:6852:482c::1]"));  // IPv6 is not wildcarded
  // A LAN address is said to be unauthenticated; a tailnet or loopback
  // address is not; a port of its own is kept, and [client] port fills in
  // the rest.
  llmp::config::ClientConfig client =
      Bind({"192.168.0.101:9000", "100.114.118.63", "127.0.0.2:9001", "[::]:9002"});
  client.port = 9100;
  l = api::ResolveListening(client, SparkAddresses(), "spark-56f5", SparkReverse);
  EXPECT_THAT(Endpoints(l), ElementsAre("192.168.0.101:9000", "100.114.118.63:9100",
                                        "127.0.0.2:9001", "[::]:9002"));
  EXPECT_THAT(
      l.unauthenticated,
      ElementsAre(HasSubstr("on 192.168.0.101:9000, which is neither loopback nor the tailnet"),
                  HasSubstr("on [::]:9002 (every IPv6 interface)")));
  EXPECT_TRUE(l.hosts.AllowsHost("spark-56f5.lan:9000"));
  EXPECT_TRUE(l.hosts.AllowsHost("[fdd0:5b0c:6852:482c::1]:9002"));
  EXPECT_FALSE(l.hosts.AllowsHost("[fe80::1864:c1f4:4501:7925]"));  // link-local
  EXPECT_TRUE(l.hosts.AllowsHost("spark-b.coati-puffin.ts.net"));   // the tailnet address's
  // A tailnet address is named only under ts.net, bound by "tailscale" or
  // by its address: a resolver's other name for it is not trusted.
  const auto spoofed = [](const llmp::platform::InterfaceAddress& a) {
    return api::InTailnetRange(a) ? std::optional<std::string>("evil.example") : SparkReverse(a);
  };
  for (const std::string_view entry : {"100.114.118.63", "tailscale"}) {
    l = api::ResolveListening(Bind({entry}), SparkAddresses(), "spark-56f5", spoofed);
    EXPECT_FALSE(l.hosts.AllowsHost("evil.example")) << entry;
    EXPECT_FALSE(l.hosts.AllowsHost("evil")) << entry;
    EXPECT_TRUE(l.hosts.AllowsHost("100.114.118.63:8114")) << entry;
  }
  // Reverse lookups are bounded.
  std::size_t lookups = 0;
  std::vector<llmp::platform::InterfaceAddress> many = {Address("lo", "127.0.0.1", true)};
  for (int i = 1; i <= 40; ++i) {
    many.push_back(Address("eth0", std::format("10.0.0.{}", i)));
  }
  (void)api::ResolveListening(Bind({"0.0.0.0"}), many, "h",
                              [&](const llmp::platform::InterfaceAddress&) {
                                ++lookups;
                                return std::optional<std::string>();
                              });
  EXPECT_EQ(lookups, api::kMaxReverseLookups);
}

TEST(Binding, OriginsMustBeTheNodeOnItsPort) {
  api::HostGuard hosts;
  hosts.AddName("spark-b.coati-puffin.ts.net");
  hosts.AddPort(8114);
  EXPECT_TRUE(hosts.AllowsOrigin("http://spark-b.coati-puffin.ts.net:8114"));
  EXPECT_TRUE(hosts.AllowsOrigin("HTTP://localhost:8114"));
  EXPECT_TRUE(hosts.AllowsOrigin("http://[::1]:8114"));
  // A scheme alone ("http", "https") once read past its end: the process
  // aborted.
  for (const std::string_view bad :
       {"http://spark-b.coati-puffin.ts.net", "https://spark-b.coati-puffin.ts.net:3000",
        "http://evil.example:8114", "null", "file://", "http://localhost:8114/",
        "ftp://localhost:8114", "http://127.0.0.1:3000", "http", "https", "HTTP", "http:", "http:/",
        "http://", "", "://localhost:8114"}) {
    EXPECT_FALSE(hosts.AllowsOrigin(bad)) << bad;
  }
  hosts.AddPort(443);
  EXPECT_TRUE(hosts.AllowsOrigin("https://spark-b.coati-puffin.ts.net"));
}

TEST(ApiServerTest, PeerIsLoopbackIdentifiesLoopbackAddresses) {
  sockaddr_storage ss{};

  // IPv4 127.0.0.1
  auto* in4 = reinterpret_cast<sockaddr_in*>(&ss);
  in4->sin_family = AF_INET;
  ASSERT_EQ(::inet_pton(AF_INET, "127.0.0.1", &in4->sin_addr), 1);
  EXPECT_TRUE(llmp::runtime::api::server_detail::PeerIsLoopback(ss));

  // IPv4 127.42.0.1
  ASSERT_EQ(::inet_pton(AF_INET, "127.42.0.1", &in4->sin_addr), 1);
  EXPECT_TRUE(llmp::runtime::api::server_detail::PeerIsLoopback(ss));

  // IPv4 non-loopback 192.168.1.100
  ASSERT_EQ(::inet_pton(AF_INET, "192.168.1.100", &in4->sin_addr), 1);
  EXPECT_FALSE(llmp::runtime::api::server_detail::PeerIsLoopback(ss));

  // IPv6 ::1
  std::memset(&ss, 0, sizeof ss);
  auto* in6 = reinterpret_cast<sockaddr_in6*>(&ss);
  in6->sin6_family = AF_INET6;
  ASSERT_EQ(::inet_pton(AF_INET6, "::1", &in6->sin6_addr), 1);
  EXPECT_TRUE(llmp::runtime::api::server_detail::PeerIsLoopback(ss));

  // IPv6 non-loopback 2001:db8::1
  ASSERT_EQ(::inet_pton(AF_INET6, "2001:db8::1", &in6->sin6_addr), 1);
  EXPECT_FALSE(llmp::runtime::api::server_detail::PeerIsLoopback(ss));

  // IPv4-mapped IPv6 loopback ::ffff:127.0.0.1
  std::memset(&ss, 0, sizeof ss);
  in6->sin6_family = AF_INET6;
  ASSERT_EQ(::inet_pton(AF_INET6, "::ffff:127.0.0.1", &in6->sin6_addr), 1);
  EXPECT_TRUE(llmp::runtime::api::server_detail::PeerIsLoopback(ss));

  // IPv4-mapped IPv6 non-loopback ::ffff:192.168.1.1
  std::memset(&ss, 0, sizeof ss);
  in6->sin6_family = AF_INET6;
  ASSERT_EQ(::inet_pton(AF_INET6, "::ffff:192.168.1.1", &in6->sin6_addr), 1);
  EXPECT_FALSE(llmp::runtime::api::server_detail::PeerIsLoopback(ss));
}

// ---------------------------------------------------------------- the server

// Runs requests as the test directs: "block" waits for release, making
// progress; "hang" waits for release making none (a hung unit), then asks
// to go on; "slow" makes progress every 50 ms for 1.5 s; "wide" runs one
// prefill chunk of 100 rows (1 s at the default floor) in 1 s without a
// beat; "fail" fails before admission, "late" after it; "pour" answers 8
// MiB a KiB at a time unless told to stop; "big" answers 16 MiB at once;
// otherwise, and after
// "slow" and "wide", reasoning, then the last message's content echoed in
// two pieces. Each is admitted with `admission`.
namespace rt = llmp::runtime;
namespace cat = llmp::catalog;

// The release machine behind the wire (D-148), kept as the node backend
// keeps it, by the driver alone: B1's ledger and index, and a catalog whose
// resident live-state block each continuation entry claims (R2).
struct FakeRetention {
  std::mutex mutex;  // the driver's; tests read under it
  cat::Catalog catalog;
  cat::DomainId domain = catalog.AddDomain("spark");
  rt::RetentionIndex index = *rt::RetentionIndex::Create({});
  rt::ReleaseLedger ledger = *rt::ReleaseLedger::Create();
  rt::PrefixDomain prefix{.artifact_id = "alpha", .plan_id = "plan-1", .conditioning = {}};
  std::map<rt::EntryId, cat::ExtentId> blocks;  // each published entry's block
  std::vector<rt::EntryId> published;           // in order

  // A chat's tokens: each message's role, then its text's bytes.
  static std::vector<std::int32_t> Tokens(const api::ChatRequest& request) {
    std::vector<std::int32_t> tokens;
    for (const auto& m : request.messages) {
      tokens.push_back(m.role == api::Role::kAssistant ? 1001 : 1000);
      for (const char ch : m.content.text().value_or("")) {
        tokens.push_back(static_cast<unsigned char>(ch));
      }
    }
    return tokens;
  }
  // Requests tracked from their arrival (Backend::Arrived) while their
  // queued requests live, by their Arrival; what the driver applied, in
  // order ("arrive", "close"). Under `mutex`.
  struct Arrived {
    rt::RequestId id = 0;
    std::weak_ptr<const api::Arrival> owner;
  };
  std::map<const void*, Arrived> arrivals;
  std::vector<std::string> events;
  unsigned from_arrival = 0;  // admissions that took their arrival's record
  void DropDead() {
    std::erase_if(arrivals, [&](const auto& item) {
      if (!item.second.owner.expired()) return false;
      ledger.Drop(item.second.id);
      return true;
    });
  }
  std::optional<rt::Affinity> AffinityOf(std::string_view session, std::string_view agent) {
    if (session.empty()) return std::nullopt;
    return ledger.HashAffinity(
        session, agent.empty() ? std::nullopt : std::optional<std::string_view>(agent));
  }
  // A turn of `request` admitted from its arrival's record (`arrival`) or,
  // without one, tracked now: its id and handle.
  std::pair<rt::RequestId, std::optional<std::string>> Admit(const api::ChatRequest& request,
                                                             const api::Arrival* arrival) {
    const std::scoped_lock lock(mutex);
    DropDead();
    const auto now = rt::RetentionClock::now();
    rt::RequestId id = 0;
    if (const auto it = arrival != nullptr ? arrivals.find(arrival) : arrivals.end();
        it != arrivals.end()) {
      id = it->second.id;
      arrivals.erase(it);
      ++from_arrival;
      EXPECT_TRUE(ledger.Render(id, prefix, Tokens(request)).has_value());
    } else {
      rt::Enqueued enqueued = ledger.Enqueue(
          index,
          rt::TrackedRequest{
              .domain = prefix,
              .scope = request.principal_scope,
              .tokens = Tokens(request),
              .affinity = AffinityOf(request.claude_session_id, request.claude_agent_id),
              .mode = request.retain,
              .context_compacted = request.context_compacted,
          },
          now);
      Ended(enqueued.ended);
      id = enqueued.id;
    }
    auto admitted = ledger.Admit(index, id, now);
    EXPECT_TRUE(admitted.has_value());
    return {id, admitted ? admitted->handle : std::nullopt};
  }
  // A turn of `request` that answered "ok" retires, publishing its
  // continuation unless withheld.
  void Finish(rt::RequestId id, const api::ChatRequest& request) {
    std::vector<std::int32_t> tokens = Tokens(request);
    const std::size_t input_end = tokens.size();
    tokens.insert(tokens.end(), {1001, std::int32_t{'o'}, std::int32_t{'k'}});
    const std::scoped_lock lock(mutex);
    const auto [block, state] = Claimed();
    auto retired = ledger.Retire(
        index, id,
        rt::Continuation{.publication = {.tokens = tokens, .restore = {}, .state = state},
                         .input_end = input_end},
        rt::RetentionClock::now());
    EXPECT_TRUE(retired.has_value());
    if (retired && retired->entry) {
      blocks[*retired->entry] = block;
      published.push_back(*retired->entry);
    } else {
      EXPECT_TRUE(catalog.DropClaim(cat::ClaimFromHandle(state)));  // withheld
    }
    if (retired) Ended(retired->ended);
  }
  std::size_t Tracked() {
    const std::scoped_lock lock(mutex);
    DropDead();
    return ledger.size();
  }
  std::vector<std::string> Events() {
    const std::scoped_lock lock(mutex);
    return events;
  }

  // Ended entries drop their claims; their blocks stay as they are.
  void Ended(std::span<const rt::EndedEntry> ended) {
    for (const rt::EndedEntry& entry : ended) {
      if (entry.state != 0) EXPECT_TRUE(catalog.DropClaim(cat::ClaimFromHandle(entry.state)));
    }
  }
  // A resident live-state block, claimed: its claim's handle.
  std::pair<cat::ExtentId, rt::StateHandle> Claimed() {
    const cat::ExtentId block = *catalog.AddExtent({.domain = domain,
                                                    .memory_class = cat::MemoryClass::kLiveState,
                                                    .recovery = cat::Recovery::kPreserve,
                                                    .size = llmp::base::Bytes(2U << 20U),
                                                    .content = {}});
    const auto ticket = *catalog.BeginLoad(block, llmp::base::Bytes(1U << 30U));
    EXPECT_TRUE(catalog.CompleteLoad(ticket));
    const std::vector<cat::ExtentId> one{block};
    const cat::ClaimId claim = *catalog.AddClaim(*catalog.ClosureOfExtents(one));
    return {block, cat::ClaimHandle(claim)};
  }
  rt::RetentionLookup Look(const std::vector<std::int32_t>& tokens, std::string_view scope = {}) {
    const std::scoped_lock lock(mutex);
    return index.Lookup(
        rt::RetentionQuery{
            .domain = prefix, .scope = scope, .tokens = tokens, .refreshes_continuation = false},
        rt::RetentionClock::now());
  }
  cat::ExtentView Block(rt::EntryId entry) {
    const std::scoped_lock lock(mutex);
    return *catalog.Describe(blocks.at(entry));
  }
  // Whether reclaim could take the entry's block now: an eviction with
  // write-back (live state is kPreserve) may begin; it is cancelled at once.
  bool Reclaimable(rt::EntryId entry) {
    const std::scoped_lock lock(mutex);
    auto ticket = catalog.BeginEvict(blocks.at(entry), /*write_back=*/true);
    if (!ticket) return false;
    EXPECT_TRUE(catalog.CancelEvict(*ticket));
    return true;
  }
};

class FakeBackend final : public api::Backend {
 public:
  std::atomic<api::ServiceTier> asr_tier{api::ServiceTier::kInteractive},
      speech_tier{api::ServiceTier::kInteractive};
  std::mutex pins_mutex;
  std::vector<std::string> pins;
  void SetRealtimePinnedModels(std::vector<std::string> models) override {
    const std::scoped_lock lock(pins_mutex);
    pins = std::move(models);
  }
  std::vector<std::string> Pins() {
    const std::scoped_lock lock(pins_mutex);
    return pins;
  }
  std::atomic<bool> saw_partial{false}, saw_no_retain{false};
  std::vector<api::ServiceTier> tiers;
  std::atomic<bool> saw_background{false}, recalled{false};
  rt::FitMemo file_memo;
  // The node's diagnostics (M6 D1): the query asked last and the priorities
  // the driver gave it, as the body.
  std::expected<std::string, api::Error> Diagnose(
      std::string_view query, std::string_view body,
      std::span<const rt::ModelPriority> priorities) override {
    std::string out = std::format(R"({{"query":"{}","body":"{}")", query, body.size());
    for (const rt::ModelPriority& p : priorities) {
      out += std::format(R"(,"{}":"{}/{}")", p.alias, p.background ? "background" : "interactive",
                         p.configured_background ? "background" : "interactive");
    }
    return out + "}";
  }
  // Set before the server starts: chats run through the release machine.
  std::unique_ptr<FakeRetention> retention;
  std::atomic<unsigned> closes{0};
  void Arrived(const std::shared_ptr<const api::Arrival>& arrival) override {
    ++arrivals;
    // Tracked as the node's backend tracks them: every chat, admitted from
    // this record on either path (M6 B2c).
    if (!retention) return;
    const std::scoped_lock lock(retention->mutex);
    retention->DropDead();
    rt::Enqueued arrived = retention->ledger.Arrive(
        retention->index,
        rt::ArrivingRequest{
            .scope = arrival->scope,
            .affinity = retention->AffinityOf(arrival->claude_session_id, arrival->claude_agent_id),
            .mode = arrival->retain,
            .context_compacted = arrival->context_compacted},
        rt::RetentionClock::now());
    retention->Ended(arrived.ended);
    retention->arrivals[arrival.get()] = {.id = arrived.id, .owner = arrival};
    retention->events.emplace_back("arrive");
  }
  std::atomic<unsigned> arrivals{0};
  std::atomic<bool> hold_count_tokens{false};
  void CloseContinuation(std::string_view scope, std::string_view handle) override {
    ++closes;
    if (!retention) return;
    const std::scoped_lock lock(retention->mutex);
    retention->events.emplace_back("close");
    retention->Ended(
        retention->ledger.Close(retention->index, scope, handle, rt::RetentionClock::now()));
  }
  // One turn on the serial path, as the node's backend runs it (M6 B2c):
  // admitted from the record its arrival made (Exchange::arrival) or, when
  // it was not tracked, tracked now (applying a compaction signal), with its
  // lineage handle; answered "ok" and retired, publishing its continuation.
  std::expected<api::Completion, api::Error> CompleteRetained(const api::ChatRequest& request,
                                                              api::Exchange& exchange) {
    FakeRetention& r = *retention;
    api::Exchange::Admission admitted = admission;
    auto [id, handle] = r.Admit(request, exchange.arrival());
    admitted.continuation = std::move(handle);
    if (!exchange.Admit(admitted) || !exchange.Content("ok")) {
      const std::scoped_lock lock(r.mutex);
      r.ledger.Drop(id);
      return api::Completion{};
    }
    r.Finish(id, request);
    return api::Completion{.completion_tokens = 1, .cached_tokens = 0, .stopped = true};
  }

  std::optional<std::vector<api::ModelInfo>> custom_models;
  std::vector<api::ModelInfo> Models() const override {
    if (custom_models) return *custom_models;
    return {{.name = "alpha",
             .chat = true,
             .context = 100,
             .render_bytes = 0,
             .display_name = "Alpha Model",
             .description = "A fast test model",
             .audio = true,
             .speech = true,
             .speech_voices = {"af_heart"},
             .speech_sample_rate = 24000,
             .decision = true},
            {.name = "image",
             .chat = false,
             .context = 0,
             .render_bytes = 0,
             .display_name = {},
             .description = {},
             .image = true,
             .video = true},
            {.name = "whisper",
             .chat = false,
             .context = 0,
             .render_bytes = 0,
             .display_name = {},
             .description = {},
             .image = false,
             .audio = true,
             .transcription = true,
             .translation = true,
             .word_times = true,
             .segment_times = true},
            {.name = "canvas",
             .chat = false,
             .context = 0,
             .render_bytes = 0,
             .display_name = {},
             .description = {},
             .image = false},
            {.name = "tiny",
             .chat = true,
             .context = 16,
             .render_bytes = 128,
             .display_name = {},
             .description = {},
             .decision = true},
            {.name = "plain",
             .chat = true,
             .context = 100,
             .render_bytes = 0,
             .display_name = {},
             .description = {}},
            {.name = "emb-gemma2",
             .chat = false,
             .context = 2048,
             .render_bytes = 0,
             .display_name = {},
             .description = {},
             .embedding = true}};
  }
  std::size_t PendingRegistrations() const override { return pending_registrations.load(); }
  static std::expected<llmp::chat::Rendered, api::Error> Render(const api::ChatRequest& request) {
    namespace chat = llmp::chat;
    chat::Conversation c;
    c.continue_assistant = request.continue_assistant;
    c.add_generation_prompt = !c.continue_assistant;
    for (const auto& m : request.messages)
      c.messages.push_back({m.role == api::Role::kUser ? chat::Role::kUser : chat::Role::kAssistant,
                            m.content,
                            m.reasoning,
                            {}});
    auto rendered = request.model == "plain"
                        ? chat::ChatTemplate::ForText("{{ messages[0].content }}", {})->Render(c)
                        : chat::RenderGemma3(c);
    if (!rendered) return api::detail::Bad(std::string(rendered.error().reason), "messages");
    return std::move(*rendered);
  }
  std::expected<std::string, api::Error> InspectTokens(const api::ChatRequest& request,
                                                       const api::CompletionRequest* raw,
                                                       bool decode) override {
    auto spec = LiteralVocabulary(true);
    for (auto marker : {"<start_of_turn>", "<end_of_turn>"}) {
      spec.tokens.emplace_back(marker);
      spec.kinds.push_back(llmp::tokenizer::TokenKind::kControl);
    }
    auto tok = llmp::tokenizer::Tokenizer::Create(std::move(spec));
    rt::RequestMemory inspection_memory(1 << 22);
    if (raw) return api::InspectPrompt(*tok, 100, inspection_memory, raw, decode, {}, {}, false);
    auto rendered = Render(request);
    if (!rendered) return std::unexpected(rendered.error());
    std::vector<std::int32_t> ids;
    if (!tok->EncodeMarked(rendered->text, rendered->specials, {}, ids))
      return api::detail::Bad("encoding failed");
    return api::InspectPrompt(*tok, 100, inspection_memory, nullptr, false, ids, rendered->text,
                              request.add_special_tokens);
  }
  std::expected<std::uint32_t, api::Error> CountTokens(const api::ChatRequest& request) override {
    ++count_tokens_calls;
    // Holds the parse thread (the bodies parsed off it wait behind) while set.
    while (hold_count_tokens.load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    count_tokens_thread.store(std::this_thread::get_id());
    count_tokens_had_pulse.store(llmp::base::ThreadPulse() != nullptr);
    if (request.model == "fail") {
      return std::unexpected(api::Error{.status = 400,
                                        .type = "invalid_request_error",
                                        .message = "counting failed",
                                        .param = "messages",
                                        .code = "count_failed"});
    }
    std::uint32_t tokens = 0;
    for (const auto& m : request.messages) {
      tokens += static_cast<std::uint32_t>(m.content.PayloadBytes());
    }
    return tokens;
  }
  std::expected<api::Completion, api::Error> Complete(const api::ChatRequest& request,
                                                      api::Exchange& exchange) override {
    tiers.push_back(request.tier);
    if (request.tier == api::ServiceTier::kBackground) saw_background = true;
    if (request.retain == llmp::runtime::RetainMode::kNoRetain) saw_no_retain = true;
    for (const auto& m : request.messages)
      if (m.role == api::Role::kAssistant && !m.content.parts() && m.content.text() == "partial")
        saw_partial = true;
    if (custom_models && !custom_models->empty() && custom_models->front().vision &&
        !request.messages.empty() && request.messages.front().content.parts()) {
      llmp::chat::Conversation conv;
      for (const auto& m : request.messages)
        conv.messages.push_back(
            {m.role == api::Role::kUser ? llmp::chat::Role::kUser : llmp::chat::Role::kAssistant,
             m.content,
             m.reasoning,
             {}});
      auto items = llmp::chat::InspectAndValidateChatMedia(
          conv, llmp::chat::DeriveMediaIntakeBounds(1ULL << 30, 8192));
      if (items && items->size() == 1) {
        const auto& item = items->front();
        auto hour = std::chrono::hours(1);
        if (item.latest_turn)
          file_memo.Remember(
              llmp::chat::FitMemoKey(item.context, llmp::chat::ReplyDigest{}.Text("parts").Finish(),
                                     item.ordinal, item.digest),
              {.most = 100}, hour, nullptr);
        else
          recalled = file_memo.Recall(item.context, hour).has_value();
      }
    }
    const std::string text = request.messages.back().content.parts() != nullptr
                                 ? std::string("parts")
                                 : request.messages.back().content.text().value_or("");
    if (request.continue_assistant && text != "remember") {
      auto rendered = Render(request);
      if (!rendered) return std::unexpected(rendered.error());
      if (exchange.Admit(admission)) (void)exchange.Content("continued");
      return api::Completion{.completion_tokens = 1, .cached_tokens = 0, .stopped = true};
    }
    ++chat_calls;
    const OpenRequest open(*this);
    if (retention) return CompleteRetained(request, exchange);
    if (text == "retry-batch" && chat_calls.load() == 1) {
      return std::unexpected(api::Error{.status = 429,
                                        .type = "rate_limit_error",
                                        .message = "queue full",
                                        .param = {},
                                        .code = "queue_full"});
    }
    if (text == "fail") {
      return std::unexpected(api::Error{.status = 400,
                                        .type = "invalid_request_error",
                                        .message = "too long",
                                        .param = "messages",
                                        .code = "context_length_exceeded"});
    }
    if (!exchange.Admit(admission)) {
      return api::Completion{};
    }
    if (text == "late") {
      return std::unexpected(api::Error{
          .status = 500, .type = "server_error", .message = "failed", .param = {}, .code = {}});
    }
    if (text == "block-error") {
      started.store(true);
      while (!release.load() && exchange.Continue())
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      return std::unexpected(api::Error{.status = 400,
                                        .type = "invalid_request_error",
                                        .message = "bad item",
                                        .param = {},
                                        .code = {}});
    }
    if (text == "realtime-block") (void)exchange.Content("partial");
    if (text == "block" || text == "blocknext" || text == "realtime-block") {
      started.store(true);
      while (!release.load()) {
        // "blocknext": each poll a decode unit (Next), as a serial decode's.
        if (!exchange.Continue() ||
            (text == "blocknext" && !exchange.Next(llmp::runtime::Phase::kDecode, 0))) {
          cancelled.store(true);
          return api::Completion{.completion_tokens = 1, .cached_tokens = 0, .stopped = false};
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    }
    if (text == "hangwait") {
      // A unit hung inside a node wait (engine/paged_node.h): the wait polls
      // the ladder, cancels its request at rung 1, and the cancellation
      // drains (the node's count moves); the request fails alone.
      started.store(true);
      ladder->BeginWait();
      while (ladder->rung() != llmp::runtime::HangLadder::Rung::kCancel) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      ++*activity;
      ladder->EndWait();
      return std::unexpected(api::Error{.status = 503,
                                        .type = "server_error",
                                        .message = "the work hung and was cancelled",
                                        .param = {},
                                        .code = "backend_hung"});
    }
    if (text == "hang") {
      started.store(true);
      while (!release.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      if (!exchange.Continue()) {
        cancelled.store(true);
        return api::Completion{.completion_tokens = 1, .cached_tokens = 0, .stopped = false};
      }
    }
    if (text == "slow") {
      for (int i = 0; i < 30; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        if (!exchange.Next(llmp::runtime::Phase::kPrefill, 1)) {
          cancelled.store(true);
          return api::Completion{};
        }
      }
    }
    if (text == "wide") {
      if (!exchange.Next(llmp::runtime::Phase::kPrefill, 100)) {
        cancelled.store(true);
        return api::Completion{};
      }
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    if (text == "rt-limit" && request.max_tokens == 1) {
      (void)exchange.Content("one");
      return api::Completion{.completion_tokens = 1, .cached_tokens = 0, .stopped = false};
    }
    if (text == "remember" || text == "rt-tool") {
      // A vision request's new images' fits, remembered by the route under
      // the reply it delivered (P3a-3c; runtime::FitMemo).
      (void)exchange.Content("Hel");
      (void)exchange.Content("lo");
      (void)exchange.ToolCall({.id = {}, .name = "read", .input_json = R"({"filePath":"a"})"});
      if (text == "rt-tool") {
        started = true;
        while (!release.load() && exchange.Continue())
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      api::Completion done{.completion_tokens = 3, .cached_tokens = 0, .stopped = true};
      done.remember_fits = [this](const std::array<std::uint8_t, 32>& reply,
                                  const std::shared_ptr<llmp::runtime::RequestMemory>& pool) {
        const std::scoped_lock lock(remembered_mutex);
        remembered.push_back(reply);
        remembered_pool = pool.get();
      };
      return done;
    }
    if (text == "tool-then-stop") {
      // A call, then a stop string matched in the text after it.
      (void)exchange.ToolCall({.id = {}, .name = "read", .input_json = R"({"filePath":"a"})"});
      (void)exchange.Content("xabc");
      return api::Completion{.completion_tokens = 6, .cached_tokens = 0, .stopped = false};
    }
    if (text == "tool-answer" || text == "tool-stop" || text == "tool-length") {
      (void)exchange.Reasoning("read first");
      (void)exchange.Content(text == "tool-stop" ? "xabc" : "ab");
      // Even an already accepted batch cannot emit a later call after a stop.
      (void)exchange.ToolCall(
          {.id = {}, .name = "read", .input_json = R"({"filePath":"marker.txt","text":"abc"})"});
      (void)exchange.Content("c");
      return api::Completion{
          .completion_tokens = 12, .cached_tokens = 2, .stopped = text != "tool-length"};
    }
    if (text == "big") {
      (void)exchange.Content(std::string(std::size_t{16} << 20U, 'y'));
      return api::Completion{.completion_tokens = 1, .cached_tokens = 0, .stopped = true};
    }
    if (text == "pour") {
      started.store(true);
      return Pour(exchange, 0);
    }
    if (text == "held") {
      // Tokens committed whose text is held back (a tool call's, a stop
      // string's): `/metrics` times them all the same.
      exchange.Generated();
      exchange.Generated();
      return api::Completion{.completion_tokens = 2, .cached_tokens = 0, .stopped = true};
    }
    exchange.Generated();  // each unit's tokens, as the node backend reports them
    (void)exchange.Reasoning("hmm");
    const std::size_t half = text.size() / 2;
    exchange.Generated();
    const bool go = exchange.Content(text.substr(0, half)) && exchange.Content(text.substr(half));
    api::PredictionUsage counts;
    if (request.prediction) {
      const std::vector<std::int32_t> proposed(request.prediction->begin(),
                                               request.prediction->end());
      const std::vector<std::int32_t> actual(text.begin(), text.end());
      counts = api::VerifyPrediction(proposed, actual);
    }
    return api::Completion{
        .prediction = counts, .completion_tokens = go ? 4U : 3U, .cached_tokens = 2, .stopped = go};
  }

  // A request that yielded its place continues pouring where it stopped.
  std::expected<api::Completion, api::Error> Resume(const api::ChatRequest& request,
                                                    api::Exchange& exchange,
                                                    const api::Yielded& from) override {
    (void)request;
    ++resumes;
    if (!exchange.Admit(admission)) {
      return api::Completion{};
    }
    return Pour(exchange, static_cast<const Poured&>(from).pieces);
  }

  // What a pour that yielded its place continues from.
  struct Poured final : api::Yielded {
    explicit Poured(int done) : pieces(done) {}
    int pieces = 0;
  };

  // 8 MiB of answer in 1 KiB steps from piece `from`: a reader that stops
  // gets backpressure, and the steps wait for it, or yield their place.
  api::Completion Pour(api::Exchange& exchange, int from) {
    const std::string piece(1024, 'x');
    for (int i = from; i < kPourPieces; ++i) {
      if (!exchange.Content(piece)) {
        if (exchange.Yielding()) {
          ++yields;
          return api::Completion{.completion_tokens = static_cast<std::uint32_t>(i + 1),
                                 .cached_tokens = 0,
                                 .stopped = false,
                                 .literal = {},
                                 .yielded = std::make_shared<Poured>(i + 1)};
        }
        cancelled.store(true);
        return api::Completion{.completion_tokens = 1, .cached_tokens = 0, .stopped = false};
      }
    }
    poured.store(true);
    return api::Completion{.completion_tokens = 1, .cached_tokens = 0, .stopped = true};
  }

  std::expected<api::Completion, api::Error> Complete(const api::CompletionRequest& request,
                                                      api::Exchange& exchange) override {
    literal_limit.store(request.options.max_tokens.value_or(0));
    ++literal_calls;
    if (std::ranges::any_of(request.token_ids, [](std::int32_t id) { return id >= 10; })) {
      return std::unexpected(api::Error{.status = 400,
                                        .type = "invalid_request_error",
                                        .message = "outside vocabulary",
                                        .param = "prompt",
                                        .code = "invalid_token_id"});
    }
    const auto prompt = static_cast<std::uint32_t>(request.prompt ? request.prompt->size()
                                                                  : request.token_ids.size());
    const auto max_tokens = request.options.max_tokens.value_or(16);
    if (!exchange.Admit(
            {.prompt_tokens = prompt, .max_tokens = max_tokens, .swap_bytes = 0, .floors = {}})) {
      return api::Completion{};
    }
    if (request.prompt == "block") {
      started.store(true);
      while (!release.load()) {
        if (!exchange.Next(llmp::runtime::Phase::kPrefill, 1)) {
          cancelled.store(true);
          return api::Completion{};
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    }
    api::Completion result;
    result.literal.prompt_text = request.prompt.value_or(std::string(prompt, 'A'));
    if (request.prompt == "huge") {
      result.literal.prompt_text.assign(std::size_t{4} << 20U, 'x');
    }
    for (std::uint32_t i = 0; i < prompt; ++i) {
      api::TokenLogprob row{
          .id = 1, .token = "A", .logprob = std::nullopt, .top = {}, .text_offset = i};
      if (i != 0) {
        row.logprob = -2;
        row.top = {{.id = 2, .token = "B", .logprob = -0.1, .rank = 1},
                   {.id = 1, .token = "A", .logprob = -2, .rank = 2}};
      }
      if (request.echo && request.logprobs) {
        result.literal.logprobs.push_back(row);
      }
      if (request.prompt_logprobs) {
        result.literal.prompt_logprobs.push_back(std::move(row));
      }
    }
    if (max_tokens != 0) {
      (void)exchange.Content("B");
      result.completion_tokens = 1;
      if (request.logprobs) {
        result.literal.logprobs.push_back(
            {.id = 2,
             .token = "B",
             .logprob = -0.1,
             .top = {{.id = 2, .token = "B", .logprob = -0.1, .rank = 1}},
             .text_offset = request.echo ? prompt : 0});
      }
    }
    result.stopped = max_tokens == 0;
    return result;
  }

  std::size_t DecisionBatchCapacity(std::string_view model) override {
    (void)model;
    return decision_capacity.load();
  }
  // Records each batch's size; the first may wait for release_decide.
  std::vector<std::expected<api::SystemOneResult, api::Error>> DecideBatch(
      std::span<const api::SystemOneRequest* const> requests,
      std::span<api::Exchange* const> exchanges) override {
    {
      const std::scoped_lock lock(batch_mutex);
      decision_batches.push_back(requests.size());
    }
    decide_entered.store(true);
    while (hold_decide.load() && !release_decide.load())
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return api::Backend::DecideBatch(requests, exchanges);
  }
  std::atomic<std::size_t> decision_capacity{1};
  std::atomic<bool> hold_decide{false}, release_decide{false}, decide_entered{false};
  std::mutex batch_mutex;
  std::vector<std::size_t> decision_batches;

  std::atomic<bool> hold_retrieval{false}, retrieval_entered{false};
  std::atomic<std::size_t> rank_batch{0}, moderation_batch{0};
  std::size_t RerankBatchCapacity(std::string_view) override { return 4; }
  std::size_t ModerationBatchCapacity(std::string_view) override { return 4; }
  std::vector<std::expected<api::RerankResult, api::Error>> RerankBatch(
      std::span<const api::RerankRequest* const> requests,
      std::span<api::Exchange* const> exchanges) override {
    rank_batch = requests.size();
    retrieval_entered = true;
    while (hold_retrieval.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return api::Backend::RerankBatch(requests, exchanges);
  }
  std::vector<std::expected<api::ModerationResult, api::Error>> ModerateBatch(
      std::span<const api::ModerationRequest* const> requests,
      std::span<api::Exchange* const> exchanges) override {
    moderation_batch = requests.size();
    return api::Backend::ModerateBatch(requests, exchanges);
  }
  std::expected<api::RerankResult, api::Error> Rerank(const api::RerankRequest& r,
                                                      api::Exchange& exchange) override {
    EXPECT_TRUE(exchange.Continue());
    if (r.model == "absent") return api::Backend::Rerank(r, exchange);
    api::RerankResult result;
    result.prompt_tokens = 7;
    result.search_units = 1;
    for (const auto& text : r.documents)
      result.scores.push_back(text == "hit" ? (r.raw_scores ? 2.F : 1.F)
                                            : (r.raw_scores ? -1.F : 0.F));
    return result;
  }
  std::expected<api::ModerationResult, api::Error> Moderate(const api::ModerationRequest& r,
                                                            api::Exchange& exchange) override {
    EXPECT_TRUE(exchange.Continue());
    if (r.model == "absent") return api::Backend::Moderate(r, exchange);
    api::ModerationResult result;
    for (const auto& text : r.inputs) {
      const bool flag = text == "flag";
      result.results.push_back(
          {.flagged = flag, .categories = {{"test", {flag, flag ? 1.F : 0.F}}}});
    }
    return result;
  }
  std::size_t EmbeddingBatchCapacity(std::string_view model) override {
    (void)model;
    return embedding_capacity.load();
  }
  std::vector<std::expected<api::EmbeddingResult, api::Error>> EmbedBatch(
      std::span<const api::EmbeddingRequest* const> requests,
      std::span<api::Exchange* const> exchanges) override {
    {
      const std::scoped_lock lock(batch_mutex);
      embedding_batches.push_back(requests.size());
    }
    embed_entered.store(true);
    while (hold_embed.load() && !release_embed.load())
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return api::Backend::EmbedBatch(requests, exchanges);
  }
  std::expected<api::EmbeddingResult, api::Error> Embed(const api::EmbeddingRequest& request,
                                                        api::Exchange& exchange) override {
    (void)exchange;
    ++embed_calls;
    const std::uint32_t dim = request.dimensions.value_or(4);
    api::EmbeddingResult result;
    result.model = request.model;
    result.prompt_tokens = static_cast<std::uint32_t>(request.inputs.size() * 3);
    for (std::size_t i = 0; i < request.inputs.size(); ++i) {
      std::vector<float> vec(dim, 0.0F);
      vec[0] = request.normalize ? 1.0F : 2.0F;
      result.embeddings.push_back(std::move(vec));
    }
    return result;
  }
  std::atomic<std::size_t> embedding_capacity{1};
  std::atomic<std::size_t> embed_calls{0};
  std::atomic<bool> hold_embed{false}, release_embed{false}, embed_entered{false};
  std::vector<std::size_t> embedding_batches;

  std::expected<api::SystemOneResult, api::Error> Decide(const api::SystemOneRequest& request,
                                                         api::Exchange& exchange) override {
    (void)exchange;
    ++decide_calls;
    if (request.model == "fail") {
      return std::unexpected(api::Error{.status = 500,
                                        .type = "server_error",
                                        .message = "decision failed",
                                        .param = {},
                                        .code = {}});
    }
    api::SystemOneResult result;
    result.model = request.model;
    result.usage = api::Usage{.prompt_tokens = 42, .completion_tokens = 0, .cached_tokens = 0};
    for (const auto& q : request.questions) {
      if (q.type == api::SystemOneQuestionType::kNoul) {
        std::vector<double> logits = {0.1, 0.9};
        result.answers.push_back(api::EvaluateSystemOneQuestion(q, logits));
      } else if (q.type == api::SystemOneQuestionType::kChoice) {
        std::vector<double> logits(q.options.size(), 1.0);
        if (!logits.empty()) {
          logits[0] = 5.0;
        }
        result.answers.push_back(api::EvaluateSystemOneQuestion(q, logits));
      } else if (q.type == api::SystemOneQuestionType::kScore) {
        std::vector<double> logits(q.options.size(), 2.0);
        result.answers.push_back(api::EvaluateSystemOneQuestion(q, logits));
      }
    }
    return result;
  }

  std::expected<api::ImageGenerationResult, api::Error> GenerateImages(
      const api::ImageGenerationRequest& request, api::Exchange& exchange) override {
    if (request.prompt == "block") {
      exchange.ImageWave(0, std::min(request.n, 2U));
      (void)exchange.Next(rt::Phase::kDecode, 1);
      while (!release.load() && exchange.Continue())
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      return std::unexpected(api::Error{
          .status = 499, .type = "cancelled", .message = "interrupted", .param = {}, .code = {}});
    }
    ++generate_images_calls;
    last_image_prompt = request.prompt;
    last_image_steps = request.num_inference_steps;
    last_image_guidance = request.guidance_scale;
    last_image_seed = request.seed;
    last_image_denoising = request.denoising_strength;
    if (request.model == "fail") {
      return std::unexpected(api::Error{.status = 500,
                                        .type = "server_error",
                                        .message = "image generation failed",
                                        .param = {},
                                        .code = {}});
    }
    api::ImageGenerationResult res;
    res.created = 1234567890;
    res.width = request.adjusted_width;
    res.height = request.adjusted_height;
    res.size_adjusted = request.size_adjusted;
    res.size_adjustment_log = request.size_adjustment_log;
    for (std::uint32_t i = 0; i < request.n; ++i) {
      res.b64_images.push_back("fake_b64_image_data");
    }
    return res;
  }

  std::size_t TranscriptionBatchCapacity(std::string_view model) override {
    (void)model;
    return transcription_capacity.load();
  }
  std::vector<std::expected<api::AudioTranscriptionResult, api::Error>> TranscribeAudioBatch(
      std::span<const api::AudioTranscriptionRequest* const> requests,
      std::span<api::Exchange* const> exchanges) override {
    {
      const std::scoped_lock lock(batch_mutex);
      transcription_batches.push_back(requests.size());
    }
    transcribe_entered.store(true);
    while (hold_transcribe.load() && !release_transcribe.load())
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return api::Backend::TranscribeAudioBatch(requests, exchanges);
  }
  std::atomic<std::size_t> transcription_capacity{1};
  std::atomic<bool> hold_transcribe{false}, release_transcribe{false}, transcribe_entered{false};
  std::vector<std::size_t> transcription_batches;

  std::expected<api::AudioTranscriptionResult, api::Error> TranscribeAudio(
      const api::AudioTranscriptionRequest& request, api::Exchange& exchange) override {
    while (hold_transcribe.load() && !release_transcribe.load() && exchange.Continue())
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    translated.store(request.translate);
    asr_tier = request.tier;
    ++transcribe_audio_calls;
    last_transcription_duration = request.duration_seconds;
    if (request.model == "fail") {
      return std::unexpected(api::Error{.status = 500,
                                        .type = "server_error",
                                        .message = "transcription failed",
                                        .param = {},
                                        .code = {}});
    }
    std::vector<llmp::test_support::AudioWindow> decoded_windows;
    const std::vector<llmp::test_support::AudioWindow>* windows = &decoded_windows;
    if (request.audio != nullptr && !request.audio->empty()) {
      if (!llmp::chat::media::SniffAudio(*request.audio).empty()) {
        auto clip = llmp::chat::DecodeAudio(*request.audio);
        if (!clip)
          return std::unexpected(api::Error{.status = 400,
                                            .type = "invalid_request_error",
                                            .message = clip.error(),
                                            .param = "file",
                                            .code = "audio_decode_failed"});
        decoded_windows.push_back(
            {.duration_seconds = static_cast<double>(clip->header.frames) / clip->header.rate,
             .samples = std::move(clip->mono)});
      } else {
        auto win_res =
            llmp::test_support::DecodeAndWindowWav(*request.audio, {.window_seconds = 30.0});
        if (!win_res) {
          return std::unexpected(api::Error{.status = 400,
                                            .type = "invalid_request_error",
                                            .message = win_res.error(),
                                            .param = "file",
                                            .code = "audio_decode_failed"});
        }
        decoded_windows = std::move(*win_res);
      }
      windows = &decoded_windows;
    }
    last_transcription_windows = windows->size();
    api::AudioTranscriptionResult res;
    res.text = "Hello world transcribing audio";
    if (request.word_times) res.words.push_back({.word = "Hello", .start = 0.025, .end = 0.2});
    if (request.stream) {
      if (request.prompt == "fail after delta") {
        (void)exchange.TranscriptDelta("partial");
        return std::unexpected(api::Error{.status = 500,
                                          .type = "server_error",
                                          .message = "decoder interrupted",
                                          .param = {},
                                          .code = "decode_failed"});
      }
      if (!exchange.TranscriptDelta("Hello ") ||
          !exchange.TranscriptDelta("world transcribing audio"))
        cancelled.store(true);
    }
    res.language = request.language.value_or("english");
    res.duration = request.duration_seconds;
    if (windows->empty()) {
      api::AudioSegment seg;
      seg.id = 0;
      seg.start = 0.0;
      seg.end = request.duration_seconds > 0.0 ? request.duration_seconds : 1.0;
      seg.text = "Hello world transcribing audio";
      res.segments.push_back(seg);
    } else {
      for (const auto& win : *windows) {
        api::AudioSegment seg;
        seg.id = static_cast<std::uint32_t>(win.window_index);
        seg.start = win.start_seconds;
        seg.end = win.start_seconds + win.duration_seconds;
        seg.text = "Hello world transcribing audio";
        res.segments.push_back(seg);
      }
    }
    return res;
  }

  std::size_t SpeechBatchCapacity(std::string_view /*model*/) override {
    return speech_batch_capacity;
  }

  std::vector<std::expected<std::vector<std::uint8_t>, api::Error>> SynthesizeSpeechBatch(
      std::span<const api::AudioSpeechRequest* const> requests,
      std::span<api::Exchange* const> exchanges) override {
    {
      const std::scoped_lock lock(speech_batches_mutex);
      speech_batch_sizes.push_back(requests.size());
    }
    std::vector<std::expected<std::vector<std::uint8_t>, api::Error>> out;
    out.reserve(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i) {
      out.push_back(SynthesizeSpeech(*requests[i], *exchanges[i]));
    }
    return out;
  }

  std::expected<std::vector<std::uint8_t>, api::Error> SynthesizeSpeech(
      const api::AudioSpeechRequest& request, api::Exchange& exchange) override {
    speech_tier = request.tier;
    ++synthesize_speech_calls;
    if (request.input.starts_with("rt-") && request.voice != "af_heart")
      return std::unexpected(api::Error{.status = 400,
                                        .type = "invalid_request_error",
                                        .message = "unknown voice",
                                        .param = {},
                                        .code = {}});
    if (request.SpeechText() == "realtime-tts-block") {
      while (!release.load() && exchange.Continue())
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      cancelled.store(!release.load());
    }
    if (request.SpeechText() == "empty.") return std::vector<std::uint8_t>{};
    if (request.model == "fail" || request.SpeechText() == "fail-second") {
      return std::unexpected(api::Error{.status = 500,
                                        .type = "server_error",
                                        .message = "speech synthesis failed",
                                        .param = {},
                                        .code = {}});
    }
    if (request.SpeechText() == "codec" || request.SpeechText() == "codec.") {
      auto encoded = llmp::chat::media::EncodeAudio(std::vector<float>(6000, 0.1F), 24000,
                                                    request.response_format, {}, request.stream);
      if (!encoded)
        return std::unexpected(api::Error{.status = 500,
                                          .type = "server_error",
                                          .message = encoded.error(),
                                          .param = {},
                                          .code = {}});
      return std::move(*encoded);
    }
    const auto text = request.SpeechText();
    if (text == "pour" || text == "pour." || text == "rt-pour")
      return std::vector<std::uint8_t>(16U * 1024 * 1024, 0x42);
    return std::vector<std::uint8_t>(text == "blocks" ? 32774U : 64U, 0x42);
  }

  std::atomic<bool> translated = false;
  std::size_t speech_batch_capacity = 1;
  std::mutex speech_batches_mutex;
  std::vector<std::size_t> speech_batch_sizes;

  std::expected<std::vector<std::byte>, api::Error> GenerateVideo(
      const api::VideoJobRequest& request, api::Exchange& exchange) override {
    (void)exchange;
    {
      const std::scoped_lock lock(video_mutex);
      last_video_prompt = request.prompt;
      last_video_seed = request.seed;
      last_video_width = request.adjusted_width;
      last_video_height = request.adjusted_height;
      last_video_frames = request.num_frames;
      last_video_fps = request.fps;
    }
    generate_video_calls.fetch_add(1, std::memory_order_release);
    if (video_should_cancel.load(std::memory_order_acquire)) {
      return std::unexpected(api::Error{.status = 499,
                                        .type = "cancelled",
                                        .message = "video generation cancelled",
                                        .param = {},
                                        .code = "cancelled"});
    }
    if (video_should_fail.load(std::memory_order_acquire) || request.model == "fail") {
      return std::unexpected(api::Error{.status = 500,
                                        .type = "server_error",
                                        .message = "video generation failed",
                                        .param = {},
                                        .code = "video_failed"});
    }
    return std::vector<std::byte>{std::byte{'M'}, std::byte{'P'}, std::byte{'4'}, std::byte{0}};
  }

  std::mutex video_mutex;
  std::atomic<std::uint32_t> generate_video_calls{0};
  std::optional<std::string> last_video_prompt;
  std::optional<std::uint64_t> last_video_seed;
  std::uint32_t last_video_width = 0;
  std::uint32_t last_video_height = 0;
  std::uint32_t last_video_frames = 0;
  std::uint32_t last_video_fps = 0;
  std::atomic<bool> video_should_fail{false};
  std::atomic<bool> video_should_cancel{false};

  // Set before the server starts.
  api::Exchange::Admission admission{
      .prompt_tokens = 10, .max_tokens = 1000, .swap_bytes = 0, .floors = {}};
  std::mutex remembered_mutex;
  std::vector<std::array<std::uint8_t, 32>> remembered;  // remember_fits' replies
  const llmp::runtime::RequestMemory* remembered_pool = nullptr;
  std::atomic<bool> started{false};
  std::atomic<bool> release{false};
  std::atomic<bool> cancelled{false};
  std::atomic<std::size_t> pending_registrations{0};  // PendingRegistrations' answer
  // Explicit warm jobs (M6 W2): `warm_steps` steps wait, each 10 ms long;
  // whether one ever ran while a request was open, and the yields told.
  std::atomic<int> warm_steps{0};
  std::atomic<int> warm_ran{0};
  std::atomic<int> warm_yields{0};
  std::atomic<int> open_requests{0};
  std::atomic<bool> warm_beside_request{false};
  // A step that fails the backend (a warm read hung past its drain): it
  // turns unhealthy with `warm_failure`.
  std::atomic<bool> warm_fails{false};
  std::atomic<bool> failed{false};
  static constexpr std::string_view warm_failure = "m's hung warm read did not drain";
  std::optional<std::chrono::milliseconds> WarmDue() override {
    if (warm_steps.load() <= 0) return std::nullopt;
    return std::chrono::milliseconds{0};
  }
  void WarmStep() override {
    if (open_requests.load() != 0) warm_beside_request.store(true);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    --warm_steps;
    ++warm_ran;
    if (warm_fails.load()) failed.store(true);
  }
  bool healthy() const override { return !failed.load(); }
  std::string failure() const override {
    return failed.load() ? std::string(warm_failure) : std::string();
  }
  void WarmYielded() override {
    if (warm_steps.load() > 0) ++warm_yields;
  }
  struct OpenRequest {
    explicit OpenRequest(FakeBackend& b) : backend(b) { ++backend.open_requests; }
    OpenRequest(const OpenRequest&) = delete;
    OpenRequest& operator=(const OpenRequest&) = delete;
    OpenRequest(OpenRequest&&) = delete;
    OpenRequest& operator=(OpenRequest&&) = delete;
    ~OpenRequest() { --backend.open_requests; }
    FakeBackend& backend;
  };
  // `/metrics` (D-044): as the node backend does, the backend registers its
  // LLM aliases and writes its own values before each publication.
  void SampleMetrics(llmp::runtime::metrics::Metrics& metrics) override {
    metrics.Register("alpha");
    metrics.Find("alpha")->resident = resident;
    ++metrics_samples;
  }
  std::atomic<bool> resident{false};
  std::atomic<std::int64_t> preferred_until{0};
  void PreferResident(std::string_view, std::int64_t until) override { preferred_until = until; }
  std::map<std::string, std::uint64_t> ResidentWeights() override {
    if (resident) return {{"alpha", 12345}};
    return {};
  }
  std::atomic<std::uint64_t> metrics_samples{0};
  std::atomic<bool> poured{false};
  static constexpr int kPourPieces = 8192;
  std::atomic<unsigned> literal_calls{0}, literal_limit{0};
  std::atomic<unsigned> chat_calls{0};
  std::atomic<unsigned> count_tokens_calls{0};
  std::atomic<std::thread::id> count_tokens_thread{};
  std::atomic<bool> count_tokens_had_pulse{false};
  std::atomic<unsigned> decide_calls{0};
  std::atomic<unsigned> generate_images_calls{0};
  std::atomic<unsigned> synthesize_speech_calls{0};
  std::atomic<unsigned> transcribe_audio_calls{0};
  std::size_t last_transcription_windows{0};
  double last_transcription_duration{0.0};
  std::string last_image_prompt;
  std::uint32_t last_image_steps{0};
  float last_image_guidance{0.0f};
  std::optional<std::uint64_t> last_image_seed;
  float last_image_denoising{0.0f};
  std::atomic<unsigned> yields{0};
  std::atomic<unsigned> resumes{0};
  std::atomic<bool> fail_release_working_set{false};
  std::string release_failure = "busy";
  std::string last_release_reason;
  std::string release_evicted_model = "alpha";

  std::function<void()> on_release;  // set before the release is asked for
  std::expected<api::ReleaseReport, std::string> ReleaseWorkingSet(
      std::string_view reason = "manual") override {
    last_release_reason = std::string(reason);
    if (on_release) on_release();
    if (fail_release_working_set.load()) {
      return std::unexpected(release_failure);
    }
    return api::ReleaseReport{
        .evicted_model = release_evicted_model,
        .evicted_models = {release_evicted_model, "beta"},
        .spilled_bytes = 1048576,
        .reclaimed_bytes = 2097152,
        .released_backings = 8,
    };
  }
  // "hangwait"'s ladder and the node's progress count it moves.
  llmp::runtime::HangLadder* ladder = nullptr;
  std::atomic<std::uint64_t>* activity = nullptr;
  api::CooperativeBackend* cooperative() override { return cooperative_backend; }

  // A request memory this backend grows, as the node's does (Maintain on
  // the driver: Settle through a grower that grants while `grants`).
  std::shared_ptr<llmp::runtime::RequestMemory> memory;
  std::atomic<bool> grants{true};
  std::atomic<std::uint64_t> granted{0};
  void Maintain() override {
    if (memory == nullptr) {
      return;
    }
    if (driver_ != std::this_thread::get_id()) {
      driver_ = std::this_thread::get_id();
      memory->SetDriver(
          std::this_thread::get_id(),
          [this](std::uint64_t to) {
            if (to > granted.load() && !grants.load()) {
              return false;
            }
            granted.store(to);
            return true;
          },
          std::uint64_t{1} << 20U, std::chrono::milliseconds(300));
    }
    memory->Settle();
  }

  api::CooperativeBackend* cooperative_backend = nullptr;

  // The driver's idle time (WhileIdle, M6 P5's deferred prewarm): while
  // `idle_waits`, held until `arrived` says work came (bounded), counted.
  std::atomic<bool> idle_waits{false};
  std::atomic<int> idle_calls{0};
  std::atomic<int> idle_arrivals{0};
  void WhileIdle(const std::function<bool()>& arrived) override {
    // SetUp can start the driver before the test enables idle work. Only
    // publish readiness when this invocation will actually wait for arrival.
    if (!idle_waits.load()) return;
    ++idle_calls;
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (idle_waits.load() && std::chrono::steady_clock::now() < until) {
      if (arrived()) {
        ++idle_arrivals;
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

 private:
  std::thread::id driver_;  // the driver's
};

// Native-unit boundaries are explicit gates. Tests can block a wave or its
// retirement while the transport continues to observe channels and health.
class FakeCooperative final : public api::CooperativeBackend {
 public:
  class Job final : public Work {
   public:
    Job(FakeCooperative& backend, const Request& request, api::Exchange& into)
        : owner(backend),
          request(request),
          exchange(into),
          limit(request.options.max_tokens.value_or(4)) {
      ++owner.live;
    }
    Job(const Job&) = delete;
    Job& operator=(const Job&) = delete;
    Job(Job&&) = delete;
    Job& operator=(Job&&) = delete;
    ~Job() override {
      if (!retired) {
        owner.early_destruction.store(true);
      }
      ++owner.destroyed;
      --owner.live;
    }
    bool terminal() const override { return cancelled || yielding || ticks >= limit; }
    void Cancel() override {
      yielding = false;
      if (!cancelled) {
        cancelled = true;
        ++owner.cancelled;
      }
    }
    bool Yield() override {
      if (ticks == 0 || ticks >= limit || cancelled) {
        return false;
      }
      yielding = true;
      return true;
    }
    bool YieldForSwitch() override {
      if (request.options.model == "tiny") {
        ++owner.tiny_switch_attempts;
        if (!owner.tiny_switchable.load()) return false;
      }
      return Yield();
    }
    FakeCooperative& owner;
    const Request& request;  // borrows the descriptor itself through retirement
    api::Exchange& exchange;
    std::uint32_t limit = 0;
    std::uint32_t ticks = 0;
    bool cancelled = false;
    bool yielding = false;
    bool retired = false;
    std::optional<rt::RequestId> retained;  // its release ledger record (M6 B2b)
  };
  // What a job that yielded its place continues from.
  struct Ticked final : api::Yielded {
    explicit Ticked(std::uint32_t done) : ticks(done) {}
    std::uint32_t ticks = 0;
  };

  bool Supports(const Request& request) const override {
    return (request.options.model == "alpha" ||
            (second_model.load() && request.options.model == "tiny")) &&
           (request.literal == nullptr || literal_enabled.load()) &&
           (request.literal != nullptr ||
            request.options.messages.back().content.text().value() != "serial");
  }
  std::expected<std::unique_ptr<Work>, api::Error> Start(const Request& request,
                                                         api::Exchange& exchange) override {
    if (live.load() >= capacity.load()) {
      ++capacity_deferrals;
      return std::unique_ptr<Work>{};  // No owner, Admit, output or borrowed descriptor.
    }
    if (request.literal == nullptr &&
        request.options.messages.back().content.text().value() == "bad") {
      ++rejections;
      return std::unexpected(api::Error{.status = 400,
                                        .type = "invalid_request_error",
                                        .message = "injected request refusal",
                                        .param = "messages",
                                        .code = {}});
    }
    if (request.literal == nullptr &&
        request.options.messages.back().content.text().value() == "defer") {
      ++deferrals;
      return std::unique_ptr<Work>{};
    }
    if (request.literal == nullptr &&
        request.options.messages.back().content.text().value() == "later") {
      later_after_serial.store(serial_calls != nullptr && serial_calls->load() != 0);
    }
    if (request.options.candidates > 1) {
      EXPECT_TRUE(request.options.prefix);
      EXPECT_EQ(request.options.seed, 42U + request.options.choice);
      if (!prefix) prefix = request.options.prefix;
      EXPECT_EQ(prefix, request.options.prefix);
    }
    auto work = std::make_unique<Job>(*this, request, exchange);
    // With the release machine, a fresh chat is admitted as the node's
    // backend admits it: from its arrival's record when it was tracked.
    std::optional<std::string> handle;
    if (retention != nullptr && request.literal == nullptr && request.resume == nullptr) {
      auto [id, issued] = retention->Admit(request.options, request.arrival);
      work->retained = id;
      handle = std::move(issued);
    }
    if (request.resume != nullptr) {
      work->ticks = static_cast<const Ticked&>(*request.resume).ticks;
      ++resumed;
      if (resumed.load() == 1 && serial_calls != nullptr) {
        first_resume_serial_calls.store(serial_calls->load());
        started_at_first_resume.store(started.load());
        tiny_started_at_first_resume.store(tiny_started.load());
        tiny_ticks_at_first_resume.store(tiny_retired_ticks.load());
      }
    }
    if (!exchange.Admit({.prompt_tokens = request.literal != nullptr ? 4U : 10U,
                         .max_tokens = work->limit,
                         .swap_bytes = 0,
                         .floors = {.prefill = 1000, .decode = 1000},
                         .continuation = std::move(handle)})) {
      work->Cancel();
    }
    ++started;
    if (request.options.model == "tiny") {
      ++tiny_started;
    }
    {
      const std::scoped_lock lock(start_log_mutex);
      tiers.push_back(request.options.tier);
      start_log.push_back(request.options.model + (request.resume != nullptr ? "+" : ""));
    }
    return std::unique_ptr<Work>(std::move(work));
  }
  // Concurrent cohorts (M6 P4b): "tiny" joins the running work as a lane.
  bool Concurrent(std::string_view model) const override {
    return concurrent_tiny.load() && model == "tiny";
  }
  std::expected<Unit, std::string> NextUnit(std::span<Work* const> work) override {
    if (std::ranges::any_of(work, [&](Work* item) {
          return static_cast<Job&>(*item).request.options.model !=
                 static_cast<Job&>(*work.front()).request.options.model;
        }))
      ++mixed_units;
    unsigned expected_first = 0;
    first_wave_size.compare_exchange_strong(expected_first, static_cast<unsigned>(work.size()));
    if (work.size() > peak.load()) {
      peak.store(static_cast<unsigned>(work.size()));
    }
    if (static_cast<Job&>(*work.front()).request.options.model == "tiny" &&
        work.size() > tiny_peak.load()) {
      tiny_peak.store(static_cast<unsigned>(work.size()));
    }
    // A member whose client is behind waits (backpressure); when all do,
    // the server waits for one to read.
    if (std::ranges::all_of(
            work, [](Work* item) { return static_cast<Job&>(*item).exchange.Paused(); })) {
      ++paused_units;
      return Unit{.phase = llmp::runtime::Phase::kPaused, .expected_seconds = 0};
    }
    // A tiny cohort's units make its model resident (M6 P4's per-stream
    // `loading`), as the node's backend's swap unit does.
    if (swap_tiny.load() && static_cast<Job&>(*work.front()).request.options.model == "tiny") {
      return Unit{.phase = llmp::runtime::Phase::kSwap, .expected_seconds = 1};
    }
    return Unit{.phase = llmp::runtime::Phase::kDecode, .expected_seconds = 0};
  }
  std::expected<void, std::string> Advance(std::span<Work* const> work) override {
    const auto began = std::chrono::steady_clock::now();
    const unsigned now = rejections.load();
    const unsigned since_last = now - previous_rejections_;
    previous_rejections_ = now;
    if (since_last > rejections_between_units.load()) {
      rejections_between_units.store(since_last);
    }
    ++advances;
    const bool second = static_cast<Job&>(*work.front()).request.options.model == "tiny";
    if (second) {
      substitute_entered.store(true);
    }
    while ((pause_units.load() && !release.load()) ||
           (second && pause_substitute.load() && !release_substitute.load())) {
      for (Work* item : work) {
        auto& job = static_cast<Job&>(*item);
        (void)job.exchange.Continue();  // channel polling must not defeat the watchdog
        ++polls;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (fail_unit.load()) {
      return std::unexpected("injected native completion failure");
    }
    // A breakdown (M6 S2), as the node's backend reports one: a unit of a
    // model other than the last unit's is its swap (paging), any other the
    // compute of the members it ticks, each of whose first ticks commits
    // a token.
    const bool account = account_units.load();
    const std::string& model = static_cast<Job&>(*work.front()).request.options.model;
    const bool swap_unit = account && model != last_unit_model_;
    if (account) last_unit_model_ = model;
    const double unit_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    for (Work* item : work) {
      auto& job = static_cast<Job&>(*item);
      if ((job.request.options.model != "alpha" &&
           !(second_model.load() && job.request.options.model == "tiny")) ||
          job.request.options.max_tokens.value_or(4) != job.limit) {
        return std::unexpected("the borrowed request changed during native work");
      }
      if (job.terminal()) {
        continue;
      }
      if (job.exchange.Paused()) {
        ++paused_skips;  // left out of this unit, as the node's backend leaves it
        continue;
      }
      if (swap_unit) {
        job.exchange.Paged({.seconds = unit_seconds, .read_bytes = 1U << 20U, .swap = true});
        continue;  // a swap unit ticks no one
      }
      if (account) {
        job.exchange.Generated();
        job.exchange.Computed(unit_seconds);
      }
      const bool pour = job.request.literal == nullptr &&
                        job.request.options.messages.back().content.text().value() == "pour";
      if (!job.exchange.Content(pour ? std::string(8192, 'x') : std::string("x"))) {
        job.Cancel();
      }
      ++job.ticks;
    }
    return {};
  }
  Retirement Retire(Work& work) override {
    auto& job = static_cast<Job&>(work);
    retirement_entered.store(true);
    while (pause_retirement.load() && !release_retirement.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    api::Completion result{
        .completion_tokens = job.ticks, .cached_tokens = 0, .stopped = job.ticks >= job.limit};
    if (job.yielding) {
      result.yielded = std::make_shared<Ticked>(job.ticks);
      ++yielded;
      if (job.request.literal != nullptr && disable_literal_after_yield.load()) {
        literal_enabled.store(false);
      }
    }
    if (job.request.literal != nullptr) {
      result.literal.prompt_text = job.request.literal->prompt.value_or("");
      if (job.request.literal->prompt == "huge") {
        result.literal.prompt_text.assign(std::size_t{4} << 20U, 'x');
      }
    }
    if (job.request.options.model == "tiny") tiny_retired_ticks.store(job.ticks);
    if (job.retained) {
      if (job.cancelled || job.yielding) {
        const std::scoped_lock lock(retention->mutex);
        retention->ledger.Drop(*job.retained);
      } else {
        retention->Finish(*job.retained, job.request.options);
      }
    }
    job.retired = true;
    ++retired;
    return {.result = std::move(result), .references_retired = true};
  }

  std::shared_ptr<api::CandidatePrefix> prefix;
  std::atomic<unsigned> started{0}, advances{0}, peak{0}, polls{0}, live{0};
  std::atomic<unsigned> paused_units{0}, paused_skips{0}, yielded{0}, resumed{0};
  std::atomic<unsigned> first_resume_serial_calls{0};
  std::atomic<unsigned> started_at_first_resume{0};
  std::atomic<unsigned> first_wave_size{0};
  std::atomic<unsigned> tiny_peak{0}, tiny_switch_attempts{0}, tiny_started{0};
  std::atomic<unsigned> tiny_started_at_first_resume{0};
  std::atomic<unsigned> tiny_retired_ticks{0}, tiny_ticks_at_first_resume{0};
  std::atomic<bool> tiny_switchable{true};
  std::atomic<bool> second_model{false}, pause_substitute{false}, swap_tiny{false};
  std::atomic<bool> concurrent_tiny{false};
  std::atomic<unsigned> mixed_units{0};  // units whose work spans both models
  // Every started work's model, in order ("+": a continuation's).
  std::vector<api::ServiceTier> tiers;
  std::mutex start_log_mutex;
  std::vector<std::string> start_log;
  std::vector<std::string> StartLog() {
    const std::scoped_lock lock(start_log_mutex);
    return start_log;
  }
  std::atomic<bool> literal_enabled{true}, disable_literal_after_yield{false};
  std::atomic<bool> substitute_entered{false}, release_substitute{false};
  // The model's request slots (Start defers past them).
  std::atomic<unsigned> capacity{4}, capacity_deferrals{0};
  std::atomic<unsigned> cancelled{0}, retired{0}, destroyed{0}, deferrals{0};
  std::atomic<unsigned> rejections{0}, rejections_between_units{0};
  std::atomic<bool> pause_units{false}, release{false}, fail_unit{false};
  std::atomic<bool> pause_retirement{false}, release_retirement{false};
  std::atomic<bool> retirement_entered{false}, early_destruction{false};
  std::atomic<bool> later_after_serial{false};
  const std::atomic<unsigned>* serial_calls = nullptr;
  std::atomic<bool> account_units{false};  // reports a breakdown's parts (M6 S2)
  FakeRetention* retention = nullptr;      // set before the server: chats run the ledger

 private:
  unsigned previous_rejections_ = 0;  // driver-owned
  std::string last_unit_model_;       // driver-owned
};

// A client socket's reads, with a timeout: false at the end or on none.
bool Recv(int fd, std::string& into) {
  std::array<char, 16384> buf{};
  const ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
  if (n <= 0) {
    return false;
  }
  into.append(buf.data(), static_cast<std::size_t>(n));
  return true;
}

// A whole read's deadline. The socket's receive timeout bounds only silence,
// and a stream's keepalives are never silent: a read waiting for something
// that never comes fails here instead of hanging the binary.
constexpr auto kReadDeadline = std::chrono::seconds(180);

// Recv, until `deadline`.
bool RecvBy(int fd, std::string& into, std::chrono::steady_clock::time_point deadline) {
  if (std::chrono::steady_clock::now() > deadline) {
    ADD_FAILURE() << "a read ran past its deadline; the last bytes: "
                  << into.substr(into.size() - std::min<std::size_t>(into.size(), 300));
    return false;
  }
  return Recv(fd, into);
}

std::size_t Number(std::string_view text, int base) {
  std::size_t n = 0;
  (void)std::from_chars(text.data(), text.data() + text.size(), n, base);
  return n;
}

// One response from a connection that may persist: its head and its body,
// decoded (by Content-Length, chunks, or to the close); what follows stays
// in `pending`. What a connection sent before closing, if no head.
std::string ReadResponse(int fd, std::string& pending) {
  const auto deadline = std::chrono::steady_clock::now() + kReadDeadline;
  std::size_t head_end = 0;
  while ((head_end = pending.find("\r\n\r\n")) == std::string::npos) {
    if (!RecvBy(fd, pending, deadline)) {
      return std::exchange(pending, {});
    }
  }
  head_end += 4;
  const std::string head = pending.substr(0, head_end);
  std::string body;
  std::size_t used = 0;
  if (const std::size_t field = head.find("Content-Length: "); field != std::string::npos) {
    const std::size_t length = Number(std::string_view(head).substr(field + 16), 10);
    while (pending.size() < head_end + length && RecvBy(fd, pending, deadline)) {
    }
    body = pending.substr(head_end, length);
    used = std::min(pending.size(), head_end + length);
  } else if (head.contains("Transfer-Encoding: chunked\r\n")) {
    std::size_t at = head_end;
    for (;;) {
      std::size_t eol = 0;
      while ((eol = pending.find("\r\n", at)) == std::string::npos) {
        if (!RecvBy(fd, pending, deadline)) {
          pending.clear();
          return head + body;
        }
      }
      const std::size_t size = Number(std::string_view(pending).substr(at, eol - at), 16);
      if (size == 0) {
        while (pending.size() < eol + 4 && RecvBy(fd, pending, deadline)) {
        }
        used = std::min(pending.size(), eol + 4);
        break;
      }
      while (pending.size() < eol + 2 + size + 2 && RecvBy(fd, pending, deadline)) {
      }
      body += pending.substr(eol + 2, size);
      at = eol + 2 + size + 2;
      if (pending.size() < at) {
        pending.clear();
        return head + body;
      }
    }
  } else {
    while (RecvBy(fd, pending, deadline)) {
    }
    body = pending.substr(head_end);
    used = pending.size();
  }
  pending.erase(0, used);
  return head + body;
}

// Reads until `needle` has arrived (or the connection ends); all of it.
std::string ReadUntil(int fd, std::string& pending, std::string_view needle) {
  const auto deadline = std::chrono::steady_clock::now() + kReadDeadline;
  while (!pending.contains(needle) && RecvBy(fd, pending, deadline)) {
  }
  return pending;
}

// The answer's bytes in a stream's content deltas (each a run of 'x').
std::size_t ContentBytes(std::string_view stream) {
  constexpr std::string_view kField = R"("content":")";
  std::size_t bytes = 0;
  for (std::size_t at = stream.find(kField); at != std::string_view::npos;
       at = stream.find(kField, at)) {
    at += kField.size();
    const std::size_t end = stream.find('"', at);
    bytes += (end == std::string_view::npos ? stream.size() : end) - at;
  }
  return bytes;
}

// Whether the server has closed the connection (after what it sent).
bool Closed(int fd) {
  std::string ignored;
  while (Recv(fd, ignored)) {
  }
  const ssize_t n = ::recv(fd, ignored.data(), 0, MSG_DONTWAIT);
  return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK);
}

class ServerTest : public ::testing::Test {
 protected:
  void SetUp() override { Start({}); }

  void Start(const api::ServerOptions& overrides) {
    api::ServerOptions options = overrides;
    options.bind = {{.address = "127.0.0.1", .ipv6 = false, .port = 0}};
    server_.emplace(backend_, options);
    auto ports = server_->Listen();
    ASSERT_TRUE(ports.has_value()) << ports.error();
    port_ = ports->front();
    wake_ = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    returned_.store(false);
    thread_ = std::jthread([this] {
      result_ = server_->Run(wake_, [this] {
        std::uint64_t n = 0;
        (void)!::read(wake_, &n, sizeof n);
        return true;
      });
      returned_.store(true);
    });
  }

  void TearDown() override { Stop(); }

  void Stop() {
    if (thread_.joinable()) {
      backend_.release.store(true);
      if (cooperative_) {
        cooperative_->release.store(true);
        cooperative_->release_substitute.store(true);
        cooperative_->release_retirement.store(true);
      }
      const std::uint64_t one = 1;
      (void)!::write(wake_, &one, sizeof one);
      thread_.join();
      (void)::close(wake_);
    }
  }

  void StartCooperative(const api::ServerOptions& options = {}) {
    Stop();
    cooperative_ = std::make_unique<FakeCooperative>();
    cooperative_->serial_calls = &backend_.chat_calls;
    backend_.cooperative_backend = cooperative_.get();
    Start(options);
  }

  static bool WaitFor(const std::function<bool()>& predicate) {
    for (int i = 0; i < 2000; ++i) {
      if (predicate()) {
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return predicate();
  }

  // A connection, with a receive timeout.
  int Open(int receive_buffer = 0) const {
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
      ADD_FAILURE() << "socket: " << errno;
      return fd;
    }
    if (receive_buffer > 0) {
      (void)::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &receive_buffer, sizeof receive_buffer);
    }
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_port = htons(port_);
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): the sockets API
    EXPECT_EQ(::connect(fd, reinterpret_cast<const sockaddr*>(&to), sizeof to), 0);
    timeval tv{.tv_sec = 20, .tv_usec = 0};
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    return fd;
  }

  // A connection that has sent `bytes`.
  int Connect(std::string_view bytes) const {
    const int fd = Open();
    EXPECT_TRUE(llmp::runtime::http::WriteAll(fd, bytes));
    return fd;
  }

  // One request's response on a connection of its own.
  std::string Exchange(std::string_view bytes) const {
    const int fd = Connect(bytes);
    std::string pending;
    std::string response = ReadResponse(fd, pending);
    (void)::close(fd);
    return response;
  }

  static std::string Post(std::string_view body, std::string_view extra = "") {
    return std::format(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: "
        "application/json\r\n{}Content-Length: {}\r\n\r\n{}",
        extra, body.size(), body);
  }

  static std::string Literal(std::string_view body) {
    return std::format(
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.size(), body);
  }

  static std::string PostMessages(std::string_view body, std::string_view extra = "") {
    return std::format(
        "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: "
        "application/json\r\n{}Content-Length: {}\r\n\r\n{}",
        extra, body.size(), body);
  }

  static std::string PostCountTokens(std::string_view body, std::string_view extra = "") {
    return std::format(
        "POST /v1/messages/count_tokens HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: "
        "application/json\r\n{}Content-Length: {}\r\n\r\n{}",
        extra, body.size(), body);
  }

  static std::string PostSystemOne(std::string_view body, std::string_view extra = "") {
    return std::format(
        "POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: "
        "application/json\r\n{}Content-Length: {}\r\n\r\n{}",
        extra, body.size(), body);
  }

  static std::string PostPath(std::string_view path, std::string_view body,
                              std::string_view extra = "") {
    return std::format(
        "POST {} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: "
        "application/json\r\n{}Content-Length: {}\r\n\r\n{}",
        path, extra, body.size(), body);
  }

  static std::string PostMultipart(std::string_view path, std::string_view boundary,
                                   std::string_view body, std::string_view extra = "") {
    return std::format(
        "POST {} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: "
        "multipart/form-data; boundary={}\r\n{}Content-Length: {}\r\n\r\n{}",
        path, boundary, extra, body.size(), body);
  }

  static std::string Chat(std::string_view text, std::string_view fields = "",
                          std::string_view model = "alpha") {
    return std::format(R"({{"model":"{}","messages":[{{"role":"user","content":"{}"}}]{}}})", model,
                       text, fields);
  }

  static std::string BodyOf(const std::string& response) {
    const std::size_t at = response.find("\r\n\r\n");
    return at == std::string::npos ? std::string() : response.substr(at + 4);
  }

  // The backend's health as the server sees it (a failure without a server).
  llmp::runtime::Health BackendHealth() const {
    if (!server_.has_value()) {
      ADD_FAILURE() << "no server";
      return {};
    }
    return server_->health();
  }

  std::string Get(std::string path, std::string extra = "") const {
    return Exchange("GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n" + extra + "\r\n");
  }
  std::string Upload(std::string_view data, std::string_view purpose = "user_data",
                     std::string_view extra = "") const {
    return Exchange(PostMultipart(
        "/v1/files", "b",
        std::format("--b\r\nContent-Disposition: form-data; "
                    "name=\"purpose\"\r\n\r\n{}\r\n--b\r\nContent-Disposition: form-data; "
                    "name=\"file\"; filename=\"a.txt\"\r\n\r\n{}\r\n--b--\r\n",
                    purpose, data),
        extra));
  }
  static std::string FieldOf(std::string raw, std::string_view name) {
    auto doc = json::Parse(BodyOf(raw));
    auto field = doc ? doc->root().find(name) : std::nullopt;
    if (!field) {
      ADD_FAILURE() << raw;
      return {};
    }
    return std::string(field->string());
  }
  std::string BatchPost(std::string input, std::string endpoint = "/v1/chat/completions",
                        std::string window = "24h") const {
    return Exchange(PostPath(
        "/v1/batches",
        std::format(
            R"({{"input_file_id":"{}","completion_window":"{}","endpoint":"{}","metadata":{{"name":"example"}}}})",
            input, window, endpoint)));
  }
  void WaitStarted() const {
    for (int i = 0; i < 2000 && !backend_.started.load(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    ASSERT_TRUE(backend_.started.load());
  }

  // `/metrics`' registry (ServerOptions::metrics): before the server, so
  // it outlives any server a failed assertion leaves running.
  llmp::runtime::metrics::Metrics metrics_{"9.9.9"};
  FakeBackend backend_;
  std::unique_ptr<FakeCooperative> cooperative_;
  std::optional<api::Server> server_;
  std::uint16_t port_ = 0;
  int wake_ = -1;
  std::expected<void, std::string> result_;
  std::atomic<bool> returned_{false};  // Run returned (on its own or stopped)
  std::jthread thread_;
};

TEST_F(ServerTest, WaitForRetainsAnObservedTransientCondition) {
  int observations = 0;
  // A paused driver can resume before a second observation. Seeing the
  // requested phase once satisfies this helper's wait.
  EXPECT_TRUE(WaitFor([&] { return ++observations == 1; }));
  EXPECT_EQ(observations, 1);
}

std::string RoutedPost(std::string_view path, std::string_view body) {
  return std::format(
      "POST {} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: "
      "{}\r\n\r\n{}",
      path, body.size(), body);
}

TEST(Inspection, RawAndChatUseInferenceParsingAndLiteralTokenIds) {
  auto tokenizer = llmp::tokenizer::Tokenizer::Create(LiteralVocabulary(true));
  ASSERT_TRUE(tokenizer);
  rt::RequestMemory pool(1 << 22);
  std::optional<api::CompletionRequest> raw;
  for (auto special : {"true", "false"}) {
    auto body =
        std::format(R"({{"model":"m","prompt":"ü <bos>","add_special_tokens":{}}})", special);
    auto request = api::ParseInspectionRequest(body, false, raw, &pool);
    ASSERT_TRUE(request && raw);
    auto inference = api::ParseCompletionRequest(body, &pool);
    ASSERT_TRUE(inference);
    auto expected = api::PrepareLiteralPrompt(*inference, *tokenizer, 100, pool.capacity(), &pool);
    ASSERT_TRUE(expected);
    auto result = api::InspectPrompt(*tokenizer, 100, pool, &*raw, false, {}, {}, false);
    ASSERT_TRUE(result);
    auto doc = json::Parse(*result);
    ASSERT_TRUE(doc);
    auto tokens = In(doc->root(), {"tokens"});
    ASSERT_EQ(tokens.size(), expected->tokens.size());
    for (std::size_t i = 0; i < tokens.size(); ++i)
      EXPECT_EQ(tokens.at(i).int64(), expected->tokens[i]);
  }
  constexpr auto chat_body = R"({"model":"m","messages":[{"role":"user","content":"hi"}]})";
  auto chat_request = api::ParseInspectionRequest(chat_body, false, raw, &pool);
  ASSERT_TRUE(chat_request && !raw);
  EXPECT_FALSE(chat_request->continue_assistant);
  EXPECT_FALSE(chat_request->add_special_tokens);
  EXPECT_EQ(chat_request->messages.front().content.text(), "hi");
}

TEST_F(ServerTest, InspectionScreensHostAndBodyBeforeParsing) {
  for (auto path : {"/tokenize", "/detokenize"}) {
    EXPECT_THAT(Exchange(std::format("POST {} HTTP/1.1\r\nHost: evil.example\r\nContent-Type: "
                                     "application/json\r\nContent-Length: 0\r\n\r\n",
                                     path)),
                StartsWith("HTTP/1.1 403 "));
    EXPECT_THAT(Exchange(std::format("POST {} HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
                                     "application/json\r\nContent-Length: {}\r\n\r\n",
                                     path, api::ServerOptions{}.intake.max_body + 1)),
                StartsWith("HTTP/1.1 413 "));
  }
}

TEST_F(ServerTest, InspectionUsesLiteralBosPolicyAndRejectsInvalidTokens) {
  auto raw = Exchange(RoutedPost("/tokenize", R"({"model":"alpha","prompt":"Hi"})"));
  ASSERT_THAT(raw, StartsWith("HTTP/1.1 200")) << raw;
  EXPECT_THAT(raw, HasSubstr(R"("tokens":[256,72,105])"));
  EXPECT_THAT(raw, HasSubstr(R"("count":3)"));
  EXPECT_THAT(raw, HasSubstr(R"("max_model_len":100)"));
  EXPECT_THAT(raw, HasSubstr(R"("bos_token_id":256)"));
  EXPECT_THAT(Exchange(RoutedPost("/tokenize",
                                  R"({"model":"alpha","prompt":"Hi","add_special_tokens":false})")),
              HasSubstr(R"("tokens":[72,105])"));
  EXPECT_EQ(BodyOf(Exchange(RoutedPost("/detokenize", R"({"model":"alpha","tokens":[72,105]})"))),
            R"({"prompt":"Hi"})");
  for (auto tokens : {"[-1]", "[1.2]", "[258]", "[999]", "true"}) {
    EXPECT_THAT(Exchange(RoutedPost("/detokenize",
                                    std::format(R"({{"model":"alpha","tokens":{}}})", tokens))),
                StartsWith("HTTP/1.1 400"));
  }
  EXPECT_THAT(Exchange(RoutedPost("/tokenize", R"({"model":"missing","prompt":"abc"})")),
              StartsWith("HTTP/1.1 404"));
  EXPECT_THAT(
      Exchange(RoutedPost("/tokenize", R"({"model":"alpha","prompt":"abc","messages":[]})")),
      StartsWith("HTTP/1.1 400"));
}

TEST_F(ServerTest, ChatInspectionAndContinuation) {
  constexpr auto body =
      R"({"model":"alpha","max_tokens":4,"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"B "}]})";
  auto raw = Exchange(RoutedPost("/tokenize", body));
  ASSERT_THAT(raw, StartsWith("HTTP/1.1 200")) << raw;
  EXPECT_THAT(
      raw, HasSubstr(
               R"("prompt":"<bos><start_of_turn>user\na<end_of_turn>\n<start_of_turn>model\nB ")"));
  EXPECT_THAT(
      raw,
      HasSubstr(
          R"("tokens":[256,259,117,115,101,114,10,97,260,10,259,109,111,100,101,108,10,66,32])"));
  for (auto path : {"/v1/chat/completions", "/v1/messages"}) {
    auto good = Exchange(RoutedPost(path, body));
    EXPECT_THAT(good, StartsWith("HTTP/1.1 200")) << good;
    EXPECT_THAT(good, HasSubstr("continued"));
    std::string bad(body);
    bad.replace(bad.find("alpha"), 5, "plain");
    auto refused = Exchange(RoutedPost(path, bad));
    EXPECT_THAT(refused, StartsWith("HTTP/1.1 400")) << refused;
    EXPECT_THAT(refused, HasSubstr("cannot continue"));
  }
}

constexpr std::string_view kWsHandshake =
    "GET /v1/responses HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: "
    "keep-alive, Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: "
    "dGhlIHNhbXBsZSBub25jZQ==\r\n";

std::string ClientFrame(unsigned op, std::string_view text, bool final = true) {
  std::string frame;
  frame += static_cast<char>((final ? 128U : 0U) | op);
  if (text.size() < 126)
    frame += static_cast<char>(128U | text.size());
  else {
    frame += static_cast<char>(text.size() > 65535 ? 255 : 254);
    for (int shift = text.size() > 65535 ? 56 : 8; shift >= 0; shift -= 8)
      frame += static_cast<char>(text.size() >> shift);
  }
  frame += "mask";
  for (std::size_t i = 0; i < text.size(); ++i) frame += static_cast<char>(text[i] ^ "mask"[i % 4]);
  return frame;
}
std::string ReadFrame(int fd, unsigned op) {
  auto read = [&](std::size_t n) {
    std::string out(n, '\0');
    if (n) EXPECT_EQ(::recv(fd, out.data(), n, MSG_WAITALL), static_cast<ssize_t>(n));
    return out;
  };
  auto header = read(2);
  EXPECT_EQ(static_cast<unsigned char>(header[0]), 128U | op);
  std::size_t n = static_cast<unsigned char>(header[1]);
  EXPECT_LT(n, 128U);
  if (n == 126) {
    auto ext = read(2);
    n = static_cast<unsigned char>(ext[0]) * 256U + static_cast<unsigned char>(ext[1]);
  }
  return read(n);
}

std::string RealtimeHandshake(std::string model = "alpha", std::string extra = {}) {
  auto request = std::string(kWsHandshake);
  request.replace(4, 13, "/v1/realtime?model=" + model);
  return request + extra + "\r\n";
}
std::string RealtimeOpen(int fd) {
  timeval timeout{3, 0};
  EXPECT_EQ(::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)), 0);
  std::string head;
  char byte = 0;
  while (!head.ends_with("\r\n\r\n") && ::recv(fd, &byte, 1, 0) == 1) head += byte;
  EXPECT_THAT(head, StartsWith("HTTP/1.1 101"));
  if (!head.starts_with("HTTP/1.1 101")) return head;
  auto created = ReadFrame(fd, 1);
  EXPECT_THAT(created, AllOf(HasSubstr("session.created"), HasSubstr(R"("turn_detection":null)"),
                             HasSubstr("pcm16")));
  return head;
}
void RealtimeSend(int fd, std::string_view json) {
  ASSERT_TRUE(llmp::runtime::http::WriteAll(fd, ClientFrame(1, json)));
}
void RealtimeUser(int fd, std::string_view text) {
  RealtimeSend(
      fd,
      R"({"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":)" +
          api::detail::Quoted(text) + R"(}]}})");
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("conversation.item.created"));
}
std::string RealtimeRead(int fd) {
  std::string events;
  for (int i = 0; i < 32; ++i) {
    auto event = ReadFrame(fd, 1);
    events += event + "\n";
    EXPECT_TRUE(llmp::base::json::Parse(event).has_value()) << event;
    if (event.contains("response.done") || event.contains(R"("type":"error")") || event.empty())
      break;
  }
  return events;
}
std::string RealtimeResponse(int fd, std::string_view modalities = R"(["text"])") {
  RealtimeSend(fd, R"({"type":"response.create","response":{"modalities":)" +
                       std::string(modalities) + "}}");
  return RealtimeRead(fd);
}
TEST_F(ServerTest, RealtimeConnectionsShareModelsUntilLastClose) {
  const int first = Connect(RealtimeHandshake("tiny"));
  RealtimeOpen(first);
  EXPECT_THAT(backend_.Pins(), ::testing::ElementsAre("alpha", "tiny", "whisper"));
  const int second = Connect(RealtimeHandshake("plain"));
  RealtimeOpen(second);
  EXPECT_THAT(backend_.Pins(), ::testing::ElementsAre("alpha", "plain", "tiny", "whisper"));
  (void)::close(first);
  ASSERT_TRUE(WaitFor([&] { return backend_.Pins().size() == 3; }));
  EXPECT_THAT(backend_.Pins(), ::testing::ElementsAre("alpha", "plain", "whisper"));
  RealtimeSend(second, R"({"type":"session.update","session":{"modalities":["text"]}})");
  EXPECT_THAT(ReadFrame(second, 1), HasSubstr("session.updated"));
  EXPECT_THAT(backend_.Pins(), ::testing::ElementsAre("plain", "whisper"));
  ASSERT_TRUE(llmp::runtime::http::WriteAll(second, ClientFrame(8, "")));
  EXPECT_TRUE(WaitFor([&] { return backend_.Pins().empty(); }));
  (void)::close(second);
  const int last = Connect(RealtimeHandshake());
  RealtimeOpen(last);
  Stop();
  EXPECT_TRUE(backend_.Pins().empty());
  (void)::close(last);
}

TEST_F(ServerTest, RealtimeBeatsQueuedPriorityDespiteBackgroundCeiling) {
  Stop();
  api::ServerOptions options;
  options.background_models = {"tiny"};
  backend_.release = false;
  Start(options);
  const int first = Connect(Post(Chat("block")));
  ASSERT_TRUE(WaitFor([&] { return backend_.started.load(); }));
  const int priority = Connect(Post(Chat("hi", R"(,"service_tier":"priority")")));
  ASSERT_TRUE(WaitFor([&] { return server_->coalesce_state().queued == 1; }));
  const int live = Connect(RealtimeHandshake("tiny"));
  RealtimeOpen(live);
  RealtimeUser(live, "hello");
  RealtimeSend(live, R"({"type":"response.create","response":{"modalities":["text"]}})");
  ASSERT_TRUE(WaitFor([&] { return server_->coalesce_state().queued == 2; }));
  backend_.release = true;
  EXPECT_THAT(RealtimeRead(live), HasSubstr("response.done"));
  for (int fd : {first, priority}) {
    std::string pending;
    EXPECT_THAT(ReadResponse(fd, pending), StartsWith("HTTP/1.1 200"));
    (void)::close(fd);
  }
  (void)::close(live);
  Stop();
  using enum api::ServiceTier;
  EXPECT_THAT(backend_.tiers, ::testing::ElementsAre(kInteractive, kRealtime, kPriority));
}

TEST_F(ServerTest, RealtimeSessionAndText) {
  EXPECT_THAT(Get("/llmp/v1/discovery"), HasSubstr("GET /v1/realtime"));
  EXPECT_THAT(Get("/openapi.json"), HasSubstr("/v1/realtime"));
  int fd = Connect(RealtimeHandshake());
  RealtimeOpen(fd);
  for (auto field : {R"("modalities":["image"])", R"("turn_detection":{"type":"server_vad"})",
                     R"("temperature":-1)", R"("tools":[{}])", R"("output_audio_format":"mp3")",
                     R"("input_audio_format":"amr")", R"("voice":42)", R"("voice":"alloy")",
                     R"("max_response_output_tokens":0)", R"("tool_choice":"maybe")",
                     R"("instructions":true)"}) {
    RealtimeSend(
        fd, R"({"type":"session.update","event_id":"bad","session":{)" + std::string(field) + "}}");
    EXPECT_THAT(ReadFrame(fd, 1), AllOf(HasSubstr("error"), HasSubstr("bad")));
  }
  RealtimeSend(
      fd,
      R"({"type":"session.update","session":{"modalities":["text"],"instructions":"Answer briefly","voice":"af_heart","input_audio_transcription":null,"max_response_output_tokens":32,"temperature":0.8,"turn_detection":null}})");
  EXPECT_THAT(ReadFrame(fd, 1), AllOf(HasSubstr("session.updated"), HasSubstr("Answer briefly")));
  for (auto text : {"one", "two"}) {
    RealtimeUser(fd, text);
    EXPECT_THAT(
        RealtimeResponse(fd),
        AllOf(HasSubstr("response.created"), HasSubstr("response.output_item.added"),
              HasSubstr("response.output_text.delta"), HasSubstr("response.output_text.done"),
              HasSubstr("response.output_item.done"), HasSubstr("response.done"),
              HasSubstr("response.content_part.added"), HasSubstr("response.content_part.done"),
              HasSubstr("usage")));
  }
  (void)::close(fd);
}
TEST_F(ServerTest, RealtimeToolResult) {
  int fd = Connect(RealtimeHandshake());
  RealtimeOpen(fd);
  RealtimeSend(
      fd,
      R"({"type":"session.update","session":{"tools":[{"type":"function","name":"read","parameters":{"type":"object","properties":{"filePath":{"type":"string"}}}}],"tool_choice":"auto"}})");
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("session.updated"));
  RealtimeUser(fd, "rt-tool");
  RealtimeSend(fd, R"({"type":"response.create","response":{"modalities":["text"]}})");
  std::string events;
  for (int i = 0; i < 16 && !events.contains("response.function_call_arguments.done"); ++i)
    events += ReadFrame(fd, 1);
  ASSERT_THAT(events, AllOf(HasSubstr("response.function_call_arguments.delta"),
                            HasSubstr("response.function_call_arguments.done")));
  auto start = events.find(R"("call_id":")");
  ASSERT_NE(start, std::string::npos);
  start += 11;
  auto id = events.substr(start, events.find('"', start) - start);
  RealtimeSend(
      fd,
      R"({"type":"conversation.item.create","item":{"type":"function_call_output","call_id":")" +
          id + R"(","output":"read result"}})");
  RealtimeSend(fd, R"({"type":"unknown"})");
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("response.output_item.done"));
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("invalid_event"));
  backend_.release = true;
  EXPECT_THAT(RealtimeRead(fd), HasSubstr("response.done"));
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("conversation.item.created"));
  RealtimeSend(
      fd,
      R"({"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"bad","output":"bad"}})");
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("invalid_call_id"));
  EXPECT_THAT(RealtimeResponse(fd), HasSubstr("response.done"));
  (void)::close(fd);
}
TEST_F(ServerTest, RealtimeVadRequiresModel) {
  int fd = Connect(RealtimeHandshake());
  RealtimeOpen(fd);
  RealtimeSend(
      fd,
      R"({"type":"session.update","session":{"turn_detection":{"type":"server_vad","threshold":1.1}}})");
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("invalid_event"));
  RealtimeSend(fd,
               R"({"type":"session.update","session":{"turn_detection":{"type":"server_vad"}}})");
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("vad_model_unavailable"));
  (void)::close(fd);
}

// Split across frame boundaries. Include 500 ms of leading silence
// and 1.5 s of trailing silence around one second of speech.
void SendVadSpeech(int fd) {
  std::ifstream input(LLMP_VAD_CLIP, std::ios::binary);
  input.seekg(44);
  std::vector<std::uint8_t> pcm(48000 * 3);
  ASSERT_TRUE(input.read(reinterpret_cast<char*>(pcm.data() + 24000), 48000));
  auto append = [&](std::span<const std::uint8_t> bytes) {
    RealtimeSend(fd, R"({"type":"input_audio_buffer.append","audio":")" +
                         llmp::base::Base64Encode(bytes) + R"("})");
  };
  for (std::size_t pos = 0; pos < pcm.size(); pos += 6000)
    append(std::span(pcm).subspan(pos, 6000));
}

void AppendVad(int fd, std::span<const std::uint8_t> pcm) {
  RealtimeSend(fd, R"({"type":"input_audio_buffer.append","audio":")" +
                       llmp::base::Base64Encode(pcm) + R"("})");
}

TEST_F(ServerTest, RealtimeVadYieldsAndClearCancelsLargeAppend) {
  const auto* path = std::getenv("LLMP_VAD_MODEL");  // NOLINT(concurrency-mt-unsafe)
  if (!path) GTEST_SKIP() << "Set LLMP_VAD_MODEL to Silero v5.1.2";
  Stop();
  api::ServerOptions options;
  options.vad_model = path;
  options.intake.max_body = 4 * 1024 * 1024;
  Start(options);
  int fd = Connect(RealtimeHandshake());
  RealtimeOpen(fd);
  RealtimeSend(
      fd,
      R"({"type":"session.update","session":{"turn_detection":{"type":"server_vad","threshold":0}}})");
  ASSERT_THAT(ReadFrame(fd, 1), HasSubstr("session.updated"));
  // The session update is a sentinel for reaching the end of the first append.
  AppendVad(fd, std::vector<std::uint8_t>(2 * 1024 * 1024));
  RealtimeSend(fd, R"({"type":"session.update","session":{"instructions":"sentinel"}})");
  ASSERT_THAT(ReadFrame(fd, 1), HasSubstr("speech_started"));
  EXPECT_THAT(Exchange("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 200 "));
  RealtimeSend(fd, R"({"type":"input_audio_buffer.clear"})");
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("input_audio_buffer.cleared"));
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("sentinel"));
  (void)::close(fd);
}

TEST_F(ServerTest, RealtimeVadForceCommitAndPartialUpdate) {
  const auto* path = std::getenv("LLMP_VAD_MODEL");  // NOLINT(concurrency-mt-unsafe)
  if (!path) GTEST_SKIP() << "Set LLMP_VAD_MODEL to Silero v5.1.2";
  Stop();
  api::ServerOptions options;
  options.vad_model = path;
  options.intake.max_body = 6144;
  Start(options);
  int fd = Connect(RealtimeHandshake());
  RealtimeOpen(fd);
  RealtimeSend(
      fd,
      R"({"type":"session.update","session":{"turn_detection":{"type":"server_vad","prefix_padding_ms":128}}})");
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("invalid_prefix_padding"));
  RealtimeSend(
      fd,
      R"({"type":"session.update","session":{"turn_detection":{"type":"server_vad","threshold":0,"prefix_padding_ms":0,"create_response":false}}})");
  ASSERT_THAT(ReadFrame(fd, 1), HasSubstr("session.updated"));
  RealtimeSend(
      fd, R"({"type":"session.update","session":{"turn_detection":{"silence_duration_ms":64}}})");
  ASSERT_THAT(ReadFrame(fd, 1),
              AllOf(HasSubstr("session.updated"), HasSubstr(R"("create_response":false)")));
  for (int i = 0; i < 2; ++i) {
    AppendVad(fd, std::vector<std::uint8_t>(4000));
    AppendVad(fd, std::vector<std::uint8_t>(2144));
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("speech_started"));
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("speech_stopped"));
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("input_audio_buffer.committed"));
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("conversation.item.created"));
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("input_audio_transcription.completed"));
  }
  RealtimeSend(fd, R"({"type":"response.create","response":{"turn_detection":null}})");
  EXPECT_THAT(RealtimeRead(fd), HasSubstr("response.created"));
  (void)::close(fd);
}

TEST(AudioUpload, CompressedInspectionHonorsCancellationAndMemoryPressure) {
  if (!llmp::chat::media::Available()) GTEST_SKIP() << "requires the media module";
  auto file = llmp::chat::media::EncodeAudio(std::vector<float>(24000, 0.1F), 24000, "flac");
  ASSERT_TRUE(file);
  const auto upload =
      std::string(
          "--xx\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper\r\n"
          "--xx\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.flac\"\r\n\r\n") +
      std::string(file->begin(), file->end()) + "\r\n--xx--\r\n";
  constexpr std::string_view kMultipart = "multipart/form-data; boundary=xx";
  llmp::runtime::RequestMemory pool(256 * 1024);
  ASSERT_TRUE(pool.TryCharge(224 * 1024));
  auto busy = api::ParseAudioTranscriptionRequest(upload, &pool, kMultipart);
  ASSERT_FALSE(busy);
  EXPECT_EQ(busy.error().status, 503);
  EXPECT_EQ(busy.error().code, "request_memory_busy");
  pool.Release(224 * 1024);
  const std::function<bool()> cancelled = [] { return true; };
  auto stopped = api::ParseAudioTranscriptionRequest(upload, &pool, kMultipart, &cancelled);
  ASSERT_FALSE(stopped);
  EXPECT_EQ(stopped.error().status, 499);
  auto ok = api::ParseAudioTranscriptionRequest(upload, &pool, kMultipart);
  ASSERT_TRUE(ok);
  EXPECT_DOUBLE_EQ(ok->duration_seconds, 1.);
  EXPECT_EQ(pool.used(), 0U);
}

TEST_F(ServerTest, RealtimeCompressedAudio) {
  int fd = Connect(RealtimeHandshake());
  RealtimeOpen(fd);
  RealtimeSend(fd, R"({"type":"session.update","session":{"input_audio_format":"flac"}})");
  if (!llmp::chat::media::Available()) {
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("error"));
  } else {
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr(R"("input_audio_format":"flac")"));
    RealtimeSend(fd, R"({"type":"input_audio_buffer.append","audio":"T2dnUw=="})");
    RealtimeSend(fd, R"({"type":"input_audio_buffer.commit"})");
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("invalid_audio_buffer"));
    RealtimeSend(fd, R"({"type":"input_audio_buffer.clear"})");
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("input_audio_buffer.cleared"));
    auto file = llmp::chat::media::EncodeAudio(std::vector<float>(2400, 0.1F), 24000, "flac");
    ASSERT_TRUE(file);
    auto bytes = std::span(*file);
    for (auto part : {bytes.first(3), bytes.subspan(3)})
      RealtimeSend(fd, R"({"type":"input_audio_buffer.append","audio":")" +
                           api::Base64Encode(part) + R"("})");
    RealtimeSend(fd, R"({"type":"input_audio_buffer.commit"})");
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("input_audio_buffer.committed"));
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("conversation.item.created"));
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("input_audio_transcription.completed"));
  }
  (void)::close(fd);
}

TEST_F(ServerTest, RealtimeVadSupersedesAutomaticResponse) {
  const auto* path = std::getenv("LLMP_VAD_MODEL");  // NOLINT(concurrency-mt-unsafe)
  if (!path) GTEST_SKIP() << "Set LLMP_VAD_MODEL to Silero v5.1.2";
  Stop();
  api::ServerOptions options;
  options.vad_model = path;
  Start(options);
  std::vector<std::uint8_t> pcm(144000);
  std::ifstream input(LLMP_VAD_CLIP, std::ios::binary);
  input.seekg(44);
  ASSERT_TRUE(input.read(reinterpret_cast<char*>(pcm.data() + 24000), 48000));
  auto both = pcm;
  both.insert(both.end(), pcm.begin(), pcm.end());
  for (bool during_asr : {false, true}) {
    int fd = Connect(RealtimeHandshake());
    RealtimeOpen(fd);
    RealtimeSend(fd,
                 R"({"type":"session.update","session":{"turn_detection":{"type":"server_vad"}}})");
    ASSERT_THAT(ReadFrame(fd, 1), HasSubstr("session.updated"));
    backend_.hold_transcribe = during_asr;
    backend_.release_transcribe = false;
    AppendVad(fd, during_asr ? pcm : both);
    std::string events;
    for (int i = 0; i < 8; ++i) {
      auto event = ReadFrame(fd, 1);
      events += event;
      if (during_asr && event.contains("input_audio_buffer.committed")) AppendVad(fd, pcm);
      if (during_asr && event.contains("speech_started") && events.contains("committed")) {
        backend_.release_transcribe = true;
        break;
      }
      if (!during_asr && event.contains("input_audio_buffer.committed")) break;
    }
    backend_.release_transcribe = true;
    events += RealtimeRead(fd);
    EXPECT_NE(events.find("input_audio_transcription.completed"),
              events.rfind("input_audio_transcription.completed"));
    EXPECT_LT(events.rfind("input_audio_transcription.completed"), events.find("response.created"));
    EXPECT_THAT(events, HasSubstr("response.done"));
    (void)::close(fd);
  }
}

TEST_F(ServerTest, RealtimeVadTranscriptionOnly) {
  auto* path = std::getenv("LLMP_VAD_MODEL");  // NOLINT(concurrency-mt-unsafe)
  if (!path) GTEST_SKIP() << "Set LLMP_VAD_MODEL to Silero v5.1.2";
  Stop();
  api::ServerOptions options;
  options.vad_model = path;
  Start(options);
  int fd = Connect(RealtimeHandshake());
  RealtimeOpen(fd);
  RealtimeSend(
      fd,
      R"({"type":"session.update","session":{"turn_detection":{"type":"server_vad","create_response":false,"interrupt_response":false}}})");
  ASSERT_THAT(ReadFrame(fd, 1), HasSubstr("session.updated"));
  SendVadSpeech(fd);
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("speech_started"));
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("speech_stopped"));
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("input_audio_buffer.committed"));
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("conversation.item.created"));
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("input_audio_transcription.completed"));
  RealtimeSend(fd, R"({"type":"input_audio_buffer.clear"})");
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("input_audio_buffer.cleared"));
  (void)::close(fd);
}

TEST_F(ServerTest, RealtimeVadBargeInAndAutomaticTurn) {
  auto* path = std::getenv("LLMP_VAD_MODEL");  // NOLINT(concurrency-mt-unsafe)
  if (!path) GTEST_SKIP() << "Set LLMP_VAD_MODEL to Silero v5.1.2";
  Stop();
  backend_.release = false;
  api::ServerOptions options;
  options.vad_model = path;
  Start(options);
  int fd = Connect(RealtimeHandshake());
  RealtimeOpen(fd);
  RealtimeSend(
      fd,
      R"({"type":"session.update","session":{"turn_detection":{"type":"server_vad","prefix_padding_ms":64,"threshold":0.5,"silence_duration_ms":320,"interrupt_response":true,"create_response":true}}})");
  ASSERT_THAT(ReadFrame(fd, 1), HasSubstr("session.updated"));
  RealtimeUser(fd, "realtime-block");
  RealtimeSend(fd, R"({"type":"response.create"})");
  for (int i = 0; i < 5; ++i) ASSERT_FALSE(ReadFrame(fd, 1).empty());
  WaitStarted();
  SendVadSpeech(fd);
  auto first = ReadFrame(fd, 1);
  auto second = ReadFrame(fd, 1);
  EXPECT_THAT(first + second, AllOf(HasSubstr("speech_started"), HasSubstr("cancelled")));
  EXPECT_TRUE(WaitFor([&] { return backend_.cancelled.load(); }));
  auto started = llmp::base::json::Parse(first.contains("speech_started") ? first : second);
  ASSERT_TRUE(started);
  auto id = std::string(In(started->root(), {"item_id"}).string());
  ASSERT_FALSE(id.empty());
  auto begin = In(started->root(), {"audio_start_ms"}).uint64();
  ASSERT_TRUE(begin);
  EXPECT_GE(*begin, 400U);

  auto stop = ReadFrame(fd, 1);
  EXPECT_THAT(stop, AllOf(HasSubstr("speech_stopped"), HasSubstr(id)));
  auto stopped = llmp::base::json::Parse(stop);
  ASSERT_TRUE(stopped);
  auto end = In(stopped->root(), {"audio_end_ms"}).uint64();
  ASSERT_TRUE(end);
  EXPECT_THAT(ReadFrame(fd, 1), AllOf(HasSubstr("input_audio_buffer.committed"), HasSubstr(id)));
  EXPECT_THAT(RealtimeRead(fd), AllOf(HasSubstr("input_audio_transcription.completed"),
                                      HasSubstr("response.created"), HasSubstr("response.done")));
  (void)::close(fd);
  Stop();
  EXPECT_EQ(backend_.transcribe_audio_calls.load(), 1);
  EXPECT_DOUBLE_EQ(backend_.last_transcription_duration, static_cast<double>(*end - *begin) / 1000);
}
TEST_F(ServerTest, RealtimeComposedAudio) {
  int fd = Connect(RealtimeHandshake());
  RealtimeOpen(fd);
  RealtimeSend(fd, R"({"type":"input_audio_buffer.append","audio":"AQ=="})");
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("invalid_audio_buffer"));
  RealtimeSend(fd, R"({"type":"input_audio_buffer.append","audio":"AAAAAA=="})");
  RealtimeSend(fd, R"({"type":"input_audio_buffer.clear"})");
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("input_audio_buffer.cleared"));
  RealtimeSend(fd, R"({"type":"input_audio_buffer.commit"})");
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("commit_empty"));
  for (int i = 0; i < 2; ++i)
    RealtimeSend(
        fd, R"({"type":"input_audio_buffer.append","audio":")" + std::string(3200, 'A') + R"("})");
  RealtimeSend(fd, R"({"type":"input_audio_buffer.commit"})");
  RealtimeSend(fd, R"({"type":"response.create"})");
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("input_audio_buffer.committed"));
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("conversation.item.created"));
  EXPECT_THAT(ReadFrame(fd, 1),
              AllOf(HasSubstr("conversation.item.input_audio_transcription.completed"),
                    HasSubstr("Hello world transcribing audio")));
  EXPECT_THAT(RealtimeRead(fd),
              AllOf(HasSubstr("response.output_audio_transcript.delta"),
                    HasSubstr("response.output_audio_transcript.done"),
                    HasSubstr("response.output_audio.delta"), HasSubstr("QkJC"),
                    HasSubstr("response.output_audio.done"), HasSubstr("response.done")));
  EXPECT_EQ(backend_.synthesize_speech_calls.load(), 1);
  EXPECT_EQ(backend_.transcribe_audio_calls.load(), 1);
  EXPECT_EQ(backend_.asr_tier.load(), api::ServiceTier::kRealtime);
  EXPECT_EQ(backend_.speech_tier.load(), api::ServiceTier::kRealtime);
  (void)::close(fd);
}
TEST_F(ServerTest, ConfiguredAliasReplaysSignedReasoning) {
  Stop();
  backend_.custom_models = {{.name = "alpha"}, {.name = "beta"}};
  api::ServerOptions options;
  options.model_aliases = {{"alias", "alpha"}};
  Start(options);
  for (std::string_view path : {"/v1/chat/completions", "/v1/messages", "/v1/responses"}) {
    SCOPED_TRACE(path);
    const bool responses = path == "/v1/responses";
    const bool messages = path == "/v1/messages";
    const auto first = Exchange(PostPath(
        path,
        responses
            ? R"({"model":"alias","input":"hi"})"
            : R"({"model":"alias","max_tokens":64,"messages":[{"role":"user","content":"hi"}]})"));
    const std::string marker = R"("signature":")";
    const auto pos = first.find(marker);
    ASSERT_NE(pos, std::string::npos) << first;
    const auto begin = pos + marker.size();
    const auto signature = first.substr(begin, first.find('"', begin) - begin);
    ASSERT_FALSE(signature.empty());
    for (std::string_view model : {"alias", "alpha", "beta"}) {
      auto body = std::format(R"({{"model":"{}",)", model);
      if (responses) {
        body += R"("input":[{"type":"reasoning","text":"hmm","signature":")" + signature +
                R"("},{"role":"assistant","content":"hi"},{"role":"user","content":"next"}]})";
      } else {
        body +=
            R"("max_tokens":64,"messages":[{"role":"user","content":"hi"},{"role":"assistant",)";
        body +=
            messages
                ? R"("content":[{"type":"thinking","thinking":"hmm","signature":")" + signature +
                      R"("},{"type":"text","text":"hi"}])"
                : R"("content":"hi","reasoning_details":[{"type":"reasoning.text","text":"hmm","signature":")" +
                      signature + R"("}])";
        body += R"(},{"role":"user","content":"next"}]})";
      }
      const auto replay = Exchange(PostPath(path, body));
      EXPECT_THAT(replay, StartsWith(model == "beta" ? "HTTP/1.1 400" : "HTTP/1.1 200")) << replay;
    }
  }
}

TEST_F(ServerTest, RealtimeAbsentAudioAndAlias) {
  Stop();
  backend_.custom_models = {{.name = "alpha"}};
  api::ServerOptions options;
  options.model_aliases = {{"alias", "alpha"}};
  Start(options);
  int fd = Connect(RealtimeHandshake("%61lias"));
  RealtimeOpen(fd);
  EXPECT_THAT(backend_.Pins(), ::testing::ElementsAre("alpha"));
  RealtimeSend(fd, R"({"type":"input_audio_buffer.append","audio":"AAAAAA=="})");
  RealtimeSend(fd, R"({"type":"input_audio_buffer.commit"})");
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("audio_transcription_unavailable"));
  RealtimeUser(fd, "hello");
  EXPECT_THAT(RealtimeResponse(fd, R"(["audio"])"), HasSubstr("audio_output_unavailable"));
  EXPECT_THAT(RealtimeResponse(fd), HasSubstr("response.done"));
  (void)::close(fd);
}
TEST_F(ServerTest, RealtimeBargeInAndDisconnect) {
  int fd = Connect(RealtimeHandshake());
  RealtimeOpen(fd);
  for (bool disconnect : {false, true}) {
    backend_.started.store(false);
    backend_.cancelled.store(false);
    RealtimeUser(fd, "realtime-block");
    RealtimeSend(fd, R"({"type":"response.create"})");
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("response.created"));
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("response.output_item.added"));
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("conversation.item.created"));
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("response.content_part.added"));
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("response.output_audio_transcript.delta"));
    WaitStarted();
    if (disconnect) {
      (void)::close(fd);
      EXPECT_TRUE(WaitFor(
          [&] { return backend_.cancelled.load() && server_->request_memory().used() == 0; }));
      break;
    }
    RealtimeSend(fd, R"({"type":"response.create"})");
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("conversation_already_has_active_response"));
    EXPECT_FALSE(backend_.cancelled.load());
    RealtimeSend(fd, R"({"type":"response.cancel"})");
    EXPECT_THAT(ReadFrame(fd, 1), AllOf(HasSubstr("response.done"), HasSubstr("cancelled")));
    EXPECT_TRUE(WaitFor([&] { return backend_.cancelled.load(); }));
    RealtimeUser(fd, "after");
    EXPECT_THAT(RealtimeResponse(fd), HasSubstr("response.done"));
    EXPECT_TRUE(backend_.saw_partial.load());
  }
}
TEST_F(ServerTest, RealtimeInterruptsSpeech) {
  int fd = Connect(RealtimeHandshake());
  RealtimeOpen(fd);
  RealtimeUser(fd, "realtime-tts-block");
  RealtimeSend(fd, R"({"type":"response.create","response":{"modalities":["audio"]}})");
  for (auto type :
       {"response.created", "response.output_item.added", "conversation.item.created",
        "response.content_part.added", "response.output_audio_transcript.delta",
        "response.output_audio_transcript.delta", "response.output_audio_transcript.done"})
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr(type));
  ASSERT_TRUE(WaitFor([&] { return backend_.synthesize_speech_calls.load() == 1; }));
  RealtimeSend(fd, R"({"type":"response.cancel"})");
  EXPECT_THAT(ReadFrame(fd, 1), AllOf(HasSubstr("response.done"), HasSubstr("cancelled")));
  EXPECT_TRUE(WaitFor([&] { return backend_.cancelled.load(); }));
  RealtimeUser(fd, "after speech");
  EXPECT_THAT(RealtimeResponse(fd), HasSubstr("response.done"));
  (void)::close(fd);
}
TEST_F(ServerTest, RealtimeBufferBoundAndRecovery) {
  Stop();
  api::ServerOptions options;
  options.intake.max_body = 4096;
  Start(options);
  int fd = Connect(RealtimeHandshake());
  RealtimeOpen(fd);
  auto append =
      R"({"type":"input_audio_buffer.append","audio":")" + std::string(3200, 'A') + R"("})";
  RealtimeSend(fd, append);
  RealtimeSend(fd, append);
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("invalid_audio_buffer"));
  RealtimeSend(fd, R"({"type":"input_audio_buffer.clear"})");
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("input_audio_buffer.cleared"));
  (void)::close(fd);
  EXPECT_TRUE(WaitFor([&] { return server_->request_memory().used() == 0; }));
}
TEST_F(ServerTest, RealtimeBetaHistoryAndControls) {
  EXPECT_THAT(Exchange(RoutedPost("/v1/realtime", "{}")),
              AllOf(StartsWith("HTTP/1.1 405"), HasSubstr("Allow: GET")));
  int fd = Connect(
      RealtimeHandshake("default",
                        "Sec-WebSocket-Protocol: realtime, openai-beta.realtime-v1\r\nllmp-retain: "
                        "none\r\nllmp-request-class: background\r\n"));
  RealtimeOpen(fd);
  RealtimeUser(fd, "rt-audio");
  auto events = RealtimeResponse(fd, R"(["audio"])");
  EXPECT_THAT(events,
              AllOf(HasSubstr("response.audio.delta"), HasSubstr("response.audio_transcript.done"),
                    Not(HasSubstr("response.output_audio"))));
  EXPECT_FALSE(backend_.saw_background.load());
  EXPECT_TRUE(backend_.saw_no_retain.load());
  auto start = events.find("item_");
  ASSERT_NE(start, std::string::npos);
  auto id = events.substr(start, events.find('"', start) - start);
  RealtimeSend(
      fd, R"({"type":"conversation.item.truncate","content_index":0,"audio_end_ms":1,"item_id":")" +
              id + R"("})");
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("conversation.item.truncated"));
  RealtimeSend(fd, R"({"type":"conversation.item.delete","item_id":")" + id + R"("})");
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("conversation.item.deleted"));
  RealtimeUser(fd, "rt-limit");
  RealtimeSend(
      fd, R"({"type":"response.create","response":{"modalities":["text"],"max_output_tokens":1}})");
  EXPECT_THAT(RealtimeRead(fd),
              AllOf(HasSubstr("response.text.delta"), HasSubstr(R"("status":"incomplete")"),
                    HasSubstr(R"("reason":"max_output_tokens")")));
  (void)::close(fd);
}
TEST_F(ServerTest, RealtimeSlowSpeechReader) {
  Stop();
  api::ServerOptions options;
  options.yield_after = std::chrono::milliseconds(10);
  Start(options);
  int fd = Connect(RealtimeHandshake());
  RealtimeOpen(fd);
  RealtimeUser(fd, "rt-pour");
  RealtimeSend(fd, R"({"type":"response.create"})");
  ASSERT_TRUE(WaitFor([&] { return backend_.synthesize_speech_calls.load() == 1; }));
  EXPECT_THAT(Exchange(Post(Chat("other"))), StartsWith("HTTP/1.1 200"));
  std::string last;
  for (int i = 0; i < 1500; ++i) {
    last = ReadFrame(fd, 1);
    if (last.empty() || last.contains("response.done") || last.contains("Generation interrupted"))
      break;
  }
  EXPECT_THAT(last, AllOf(HasSubstr("response.done"), HasSubstr(R"("status":"completed")")));
  (void)::close(fd);
}
TEST_F(ServerTest, RealtimeIncompatibleRate) {
  Stop();
  backend_.custom_models = {{.name = "alpha",
                             .speech = true,
                             .speech_voices = {"af_heart"},
                             .speech_sample_rate = 16000}};
  Start({});
  int fd = Connect(RealtimeHandshake());
  RealtimeOpen(fd);
  RealtimeUser(fd, "hello");
  EXPECT_THAT(RealtimeResponse(fd, R"(["audio"])"), HasSubstr("audio_output_unavailable"));
  EXPECT_EQ(backend_.synthesize_speech_calls.load(), 0);
  (void)::close(fd);
}
TEST_F(ServerTest, RealtimeWatchdog) {
  Stop();
  backend_.release = false;
  api::ServerOptions options;
  options.stall = std::chrono::milliseconds(300);
  options.stall_fails = true;
  Start(options);
  int fd = Connect(RealtimeHandshake());
  RealtimeOpen(fd);
  RealtimeUser(fd, "hang");
  RealtimeSend(fd, R"({"type":"response.create"})");
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("response.created"));
  EXPECT_THAT(ReadFrame(fd, 1), AllOf(HasSubstr("error"), HasSubstr("evt_")));
  EXPECT_THAT(ReadFrame(fd, 1), AllOf(HasSubstr("response.done"), HasSubstr("failed")));
  backend_.release = true;
  (void)::close(fd);
}
TEST_F(ServerTest, RealtimeGuards) {
  EXPECT_THAT(Exchange(RealtimeHandshake("missing")), StartsWith("HTTP/1.1 404"));
  EXPECT_THAT(Exchange(RealtimeHandshake("")), StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(Exchange(RealtimeHandshake("alpha", "Origin: https://evil.invalid\r\n")),
              StartsWith("HTTP/1.1 403"));
  EXPECT_THAT(Exchange(RealtimeHandshake("alpha", "Sec-Fetch-Site: cross-site\r\n")),
              StartsWith("HTTP/1.1 403"));
  auto bad = RealtimeHandshake();
  bad.replace(bad.find("localhost"), 9, "evil.invalid");
  EXPECT_THAT(Exchange(bad), StartsWith("HTTP/1.1 403"));
  Stop();
  api::ServerOptions options;
  options.api_keys = {"secret"};
  Start(options);
  EXPECT_THAT(Exchange(RealtimeHandshake()), StartsWith("HTTP/1.1 401"));
  for (auto auth : {"Authorization: Bearer secret\r\nSec-WebSocket-Protocol: realtime\r\n",
                    "Sec-WebSocket-Protocol: realtime, openai-insecure-api-key.secret, "
                    "openai-beta.realtime-v1\r\n"}) {
    int fd = Connect(RealtimeHandshake("alpha", auth));
    EXPECT_THAT(RealtimeOpen(fd),
                AllOf(HasSubstr("Sec-WebSocket-Protocol: realtime\r\n"), Not(HasSubstr("secret"))));
    (void)::close(fd);
  }
}

TEST_F(ServerTest, WebSocketIdlePingsExpiryAndDrain) {
  Stop();
  api::ServerOptions opts;
  opts.idle_timeout = std::chrono::milliseconds(300);
  opts.request_inactivity = std::chrono::milliseconds(30);
  Start(opts);
  for (bool drain : {false, true}) {
    const int fd = Connect(std::string(kWsHandshake) + "\r\n");
    std::string buf;
    ASSERT_THAT(ReadUntil(fd, buf, "\r\n\r\n"), HasSubstr("101 Switching"));
    EXPECT_EQ(ReadFrame(fd, 9), "");
    ASSERT_TRUE(llmp::runtime::http::WriteAll(fd, ClientFrame(10, "")));
    EXPECT_EQ(ReadFrame(fd, 9), "");
    if (drain) Stop();
    EXPECT_EQ(ReadFrame(fd, 8), "\x03\xe9");
    (void)::close(fd);
  }
}
TEST_F(ServerTest, WebSocketVersionAndConnectionTokens) {
  auto wrong = std::string(kWsHandshake);
  wrong.replace(wrong.find("13"), 2, "12");
  EXPECT_THAT(Exchange(wrong + "\r\n"), AllOf(StartsWith("HTTP/1.1 426 Upgrade Required"),
                                              HasSubstr("Sec-WebSocket-Version: 13")));
  EXPECT_THAT(Exchange("PUT /v1/responses HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              HasSubstr("Allow: GET, POST"));
  auto multi = std::string(kWsHandshake);
  multi.replace(multi.find(", Upgrade"), 9, "\r\nConnection: Upgrade");
  const int fd = Connect(multi + "\r\n");
  std::string buf;
  ASSERT_THAT(ReadUntil(fd, buf, "\r\n\r\n"), HasSubstr("101 Switching"));
  ASSERT_TRUE(llmp::runtime::http::WriteAll(fd, ClientFrame(1, "{}")));
  EXPECT_THAT(ReadFrame(fd, 1),
              AllOf(HasSubstr(R"("type":"invalid_request_error")"), HasSubstr(R"("code":")")));
  (void)::close(fd);
}
TEST_F(ServerTest, WebSocketGrowthAndContinuationFlood) {
  Stop();
  constexpr std::uint64_t mib = 1 << 20;
  backend_.memory = std::make_shared<rt::RequestMemory>(mib, 64 * mib);
  backend_.granted = mib;
  api::ServerOptions opts;
  opts.intake.request_floor = mib;
  opts.intake.request_capacity = 64 * mib;
  opts.intake.max_body = mib + mib / 2;
  opts.memory = backend_.memory;
  opts.max_connections = 2;
  Start(opts);
  ASSERT_TRUE(WaitFor([&] { return backend_.memory->grows(); }));
  const int fd = Connect(std::string(kWsHandshake) + "\r\n");
  std::string buf;
  ASSERT_THAT(ReadUntil(fd, buf, "\r\n\r\n"), HasSubstr("101 Switching"));
  std::string data = ClientFrame(1, std::string(opts.intake.max_body, ' '), false);
  for (int i = 0; i < 30000; ++i) data += ClientFrame(0, "", false);
  data += ClientFrame(9, "ok");
  ASSERT_TRUE(llmp::runtime::http::WriteAll(fd, data));
  EXPECT_THAT(Exchange("GET /api/version HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 200"));
  EXPECT_EQ(ReadFrame(fd, 10), "ok");
  EXPECT_GT(backend_.granted.load(), mib);
  EXPECT_LE(backend_.memory->used(), opts.intake.max_body);
  ASSERT_TRUE(llmp::runtime::http::WriteAll(fd, ClientFrame(8, "\x03\xe8")));
  EXPECT_EQ(ReadFrame(fd, 8), "\x03\xe8");
  EXPECT_EQ(backend_.memory->used(), 0U);
  (void)::close(fd);
}
TEST_F(ServerTest, WebSocketEvictionSendsGoingAway) {
  Stop();
  api::ServerOptions opts;
  opts.max_connections = 1;
  Start(opts);
  const int fd = Connect(std::string(kWsHandshake) + "\r\n");
  std::string buf;
  ASSERT_THAT(ReadUntil(fd, buf, "\r\n\r\n"), HasSubstr("101 Switching"));
  EXPECT_THAT(Exchange("GET /api/version HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 200"));
  EXPECT_EQ(ReadFrame(fd, 8), "\x03\xe9");
  (void)::close(fd);
}

TEST_F(ServerTest, WebSocketResponsesPersistentTurns) {
  const int fd = Connect(std::string(kWsHandshake) + "\r\n");
  std::string buf;
  ASSERT_THAT(ReadUntil(fd, buf, "\r\n\r\n"), HasSubstr("101 Switching Protocols"));
  EXPECT_THAT(buf, HasSubstr("Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo="));
  ASSERT_TRUE(llmp::runtime::http::WriteAll(fd, ClientFrame(1, "{}")));
  EXPECT_THAT(ReadFrame(fd, 1), HasSubstr(R"("type":"error")"));
  for (auto input : {"one", "two"}) {
    const auto body = std::format(
        R"({{"type":"response.create","model":"alpha","service_tier":"priority","input":"{}"}})",
        input);
    ASSERT_TRUE(llmp::runtime::http::WriteAll(fd, ClientFrame(1, body.substr(0, 4), false) +
                                                      ClientFrame(9, "hello") +
                                                      ClientFrame(0, body.substr(4))));
    EXPECT_EQ(ReadFrame(fd, 10), "hello");
    EXPECT_THAT(ReadFrame(fd, 1), HasSubstr("response.created"));
    bool delta = false, done = false;
    for (int i = 0; i < 32 && !done; ++i) {
      auto event = ReadFrame(fd, 1);
      ASSERT_THAT(event, StartsWith("{")) << event;
      delta |= event.contains("response.output_text.delta");
      done = event.contains("response.completed");
      if (done) EXPECT_THAT(event, HasSubstr(R"("service_tier":"priority")"));
    }
    EXPECT_TRUE(delta);
    EXPECT_TRUE(done);
  }
  ASSERT_TRUE(llmp::runtime::http::WriteAll(fd, ClientFrame(8, "\x03\xe8")));
  EXPECT_EQ(ReadFrame(fd, 8), "\x03\xe8");
  (void)::close(fd);
}
TEST_F(ServerTest, WebSocketRejectsMalformedUnauthorizedAndCrossOrigin) {
  EXPECT_THAT(
      Exchange("GET /v1/responses HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n\r\n"),
      StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(Exchange(std::string(kWsHandshake) + "Origin: https://evil.invalid\r\n\r\n"),
              StartsWith("HTTP/1.1 403"));
  Stop();
  api::ServerOptions opts;
  opts.api_keys = {"secret"};
  Start(opts);
  EXPECT_THAT(Exchange(std::string(kWsHandshake) + "\r\n"), StartsWith("HTTP/1.1 401"));
  EXPECT_THAT(Exchange(PostPath("/api/chat", "{}")),
              AllOf(StartsWith("HTTP/1.1 401"), HasSubstr(R"({"error":")")));
}
TEST_F(ServerTest, WebSocketFrameBoundsAndMask) {
  for (bool oversized : {true, false}) {
    const int fd = Connect(std::string(kWsHandshake) + "\r\n");
    std::string buf;
    ASSERT_THAT(ReadUntil(fd, buf, "\r\n\r\n"), HasSubstr("101 Switching Protocols"));
    ASSERT_TRUE(llmp::runtime::http::WriteAll(
        fd, oversized ? "\x81\xff\x7f\xff\xff\xff\xff\xff\xff\xff" : "\x81\x02{}"));
    EXPECT_EQ(ReadFrame(fd, 8), oversized ? "\x03\xf1" : "\x03\xea");
    (void)::close(fd);
  }
}
TEST_F(ServerTest, WebSocketDisconnectCancelsAndReleases) {
  const int fd = Connect(std::string(kWsHandshake) + "\r\n");
  std::string buf;
  ASSERT_THAT(ReadUntil(fd, buf, "\r\n\r\n"), HasSubstr("101 Switching Protocols"));
  ASSERT_TRUE(llmp::runtime::http::WriteAll(
      fd, ClientFrame(1, R"({"type":"response.create","model":"alpha","input":"block"})")));
  WaitStarted();
  (void)::close(fd);
  EXPECT_TRUE(
      WaitFor([&] { return backend_.cancelled.load() && server_->request_memory().used() == 0; }));
}
TEST_F(ServerTest, WebSocketCloseCancelsPausedGeneration) {
  Stop();
  api::ServerOptions options;
  options.intake.stream_buffer = std::size_t{64} << 10U;
  Start(options);
  backend_.release.store(false);
  const int fd = Open(4096);
  ASSERT_TRUE(llmp::runtime::http::WriteAll(fd, std::string(kWsHandshake) + "\r\n"));
  std::string buf;
  ASSERT_THAT(ReadUntil(fd, buf, "\r\n\r\n"), HasSubstr("101 Switching Protocols"));
  ASSERT_TRUE(llmp::runtime::http::WriteAll(
      fd, ClientFrame(1, R"({"type":"response.create","model":"alpha","input":"pour"})")));
  ASSERT_TRUE(WaitFor([&] { return BackendHealth().phase == rt::Phase::kPaused; }));
  EXPECT_FALSE(backend_.poured.load());
  ASSERT_TRUE(llmp::runtime::http::WriteAll(fd, ClientFrame(8, "")));
  EXPECT_TRUE(WaitFor([&] { return backend_.cancelled.load(); }));
  (void)::close(fd);
  EXPECT_TRUE(WaitFor([&] { return server_->request_memory().used() == 0; }));
}

TEST(OllamaWire, NormalizationIsChargedAndUsesChatParser) {
  rt::RequestMemory pool(1024 * 1024);
  {
    rt::MemoryCharge charge;
    auto input = api::NormalizeWire(
        R"({"model":"alpha","prompt":"hi","keep_alive":"2m30s","format":{"type":"object"},"options":{"num_predict":13,"repeat_penalty":1.3,"seed":42,"top_k":3}})",
        api::Ollama::kGenerate, pool, charge);
    ASSERT_TRUE(input.has_value());
    EXPECT_EQ(input->keep_seconds, 150);
    EXPECT_GT(pool.used(), input->json.size());
    auto parsed = api::ParseChatRequest(input->json, &pool);
    ASSERT_TRUE(parsed.has_value()) << parsed.error().message;
    EXPECT_TRUE(parsed->stream);
    EXPECT_EQ(parsed->seed, 42U);
    EXPECT_EQ(parsed->top_k, 3U);
    EXPECT_EQ(parsed->max_tokens, 13U);
    EXPECT_DOUBLE_EQ(parsed->modifiers.repetition_penalty, 1.3);
    ASSERT_TRUE(parsed->structured_output);
    EXPECT_EQ(parsed->structured_output->kind, api::ResponseFormatKind::kJsonSchema);
  }
  EXPECT_EQ(pool.used(), 0U);
  rt::RequestMemory tiny(64);
  rt::MemoryCharge charge;
  EXPECT_FALSE(api::NormalizeWire("{}", api::Ollama::kChat, tiny, charge));
  EXPECT_EQ(tiny.used(), 0U);
}

TEST(OllamaWire, ImageChargeCountsBase64Once) {
  const std::string body =
      R"({"model":"vision","prompt":"hi","images":[")" + std::string(100000, 'A') + R"("]})";
  rt::RequestMemory pool(json::ParseWorkingBytes(body) + body.size() + 4096);
  rt::MemoryCharge charge;
  auto wire = api::NormalizeWire(body, api::Ollama::kGenerate, pool, charge);
  ASSERT_TRUE(wire.has_value());
  EXPECT_LE(charge.bytes(), body.size() + 4096);
}

TEST(OllamaWire, ControlsToolsAndRawContext) {
  rt::RequestMemory pool(kResponse);
  rt::MemoryCharge charge;
  auto wire = api::NormalizeWire(
      R"({"model":"alpha","think":false,"options":{"min_p":0.2,"typical_p":0.9},"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":null,"tool_calls":[{"function":{"name":"read","arguments":{}}}]},{"role":"tool","name":"read","tool_name":"read","content":"yes"}]})",
      api::Ollama::kChat, pool, charge);
  ASSERT_TRUE(wire.has_value());
  auto chat = api::ParseChatRequest(wire->json, &pool);
  ASSERT_TRUE(chat.has_value()) << chat.error().message << wire->json;
  EXPECT_EQ(chat->enable_thinking, false);
  EXPECT_DOUBLE_EQ(chat->min_p, 0.2);
  EXPECT_DOUBLE_EQ(chat->modifiers.typical_p, 0.9);
  auto tokenizer = llmp::tokenizer::Tokenizer::Create(LiteralVocabulary(true));
  ASSERT_TRUE(tokenizer.has_value());
  auto raw = api::ParseCompletionRequest(R"({"model":"alpha","prompt":"A"})", &pool, false);
  ASSERT_TRUE(raw.has_value());
  auto prompt = api::PrepareLiteralPrompt(*raw, *tokenizer, 128, kResponse);
  ASSERT_TRUE(prompt.has_value());
  EXPECT_EQ(prompt->max_tokens, 126U);
}
TEST_F(ServerTest, OllamaRawLimitsAliasesAndUnsupportedOptions) {
  Stop();
  api::ServerOptions opts;
  opts.model_aliases = {{"fast", "alpha"}};
  Start(opts);
  for (auto options : {"{}", R"({"num_predict":-1})", R"({"num_predict":-2})"}) {
    auto reply = Exchange(PostPath(
        "/api/generate",
        std::format(
            R"({{"model":"fast","prompt":"hi","system":"","images":[],"raw":true,"stream":false,"options":{}}})",
            options)));
    ASSERT_THAT(reply, HasSubstr(R"("model":"fast")")) << reply;
    EXPECT_EQ(backend_.literal_limit.load(), 0U);
    for (auto field : {"total_duration", "load_duration", "prompt_eval_duration", "eval_duration"})
      EXPECT_THAT(reply, HasSubstr(field));
  }
  EXPECT_THAT(Exchange(PostPath("/v1/completions", R"({"model":"alpha","prompt":"hi"})")),
              StartsWith("HTTP/1.1 200"));
  EXPECT_EQ(backend_.literal_limit.load(), 16U);
  for (auto field : {R"("suffix":"x")", R"("template":"x")", R"("options":{"num_ctx":3})",
                     R"("options":{"mirostat":1})", R"("logprobs":true)", R"("unknown":42)"})
    EXPECT_THAT(Exchange(PostPath("/api/generate",
                                  std::format(R"({{"model":"alpha","prompt":"hi",{}}})", field))),
                StartsWith("HTTP/1.1 400"));
  for (auto field : {R"("truncate":false)", R"("options":{"num_ctx":1})"})
    EXPECT_THAT(
        Exchange(PostPath("/api/embed",
                          std::format(R"({{"model":"emb-gemma2","input":"hi",{}}})", field))),
        StartsWith("HTTP/1.1 400"));
  for (auto field : {R"("system":null,"raw":null)", R"("raw":true,"images":null,"system":null)",
                     R"("system":"","think":"low")"})
    EXPECT_THAT(Exchange(PostPath("/api/generate",
                                  std::format(R"({{"model":"fast","prompt":"hi",{}}})", field))),
                HasSubstr(R"("model":"fast")"));
}
TEST_F(ServerTest, OllamaHeadRefusals) {
  for (auto path : {"/api/generate", "/api/chat", "/api/embed"}) {
    for (auto size : {std::uint64_t{10}, api::ServerOptions{}.intake.max_body + 1}) {
      auto reply =
          Exchange(std::format("POST {} HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
                               "text/plain\r\nContent-Length: {}\r\n\r\n",
                               path, size));
      EXPECT_THAT(BodyOf(reply), StartsWith(R"({"error":")")) << reply;
    }
  }
}

TEST_F(ServerTest, OllamaChatToolsAndVision) {
  auto tools = Exchange(PostPath(
      "/api/chat",
      R"({"model":"alpha","messages":[{"role":"user","content":"remember"}],"tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"filePath":{"type":"string"}}}}}]})"));
  EXPECT_THAT(tools, HasSubstr(R"("arguments":{"filePath":"a"})")) << tools;
  auto images = R"("messages":[{"role":"user","content":"hi","images":["iVBORw0KGgo="]}])";
  auto unsupported =
      Exchange(PostPath("/api/chat", std::string(R"({"model":"plain",)") + images + "}"));
  EXPECT_THAT(unsupported, StartsWith("HTTP/1.1 400")) << unsupported;
  Stop();
  api::ModelInfo model;
  model.name = "vision";
  model.vision = true;
  model.context = 100;
  backend_.custom_models = {model};
  Start({});
  auto supported = Exchange(
      PostPath("/api/chat", std::string(R"({"model":"vision","stream":false,)") + images + "}"));
  EXPECT_THAT(supported, HasSubstr(R"("content":"parts")")) << supported;
}

TEST_F(ServerTest, OllamaChatGenerateAndOptions) {
  for (bool chat : {true, false}) {
    std::string path = chat ? "/api/chat" : "/api/generate";
    std::string request = chat ? R"({"model":"alpha","messages":[{"role":"user","content":"hi"}])"
                               : R"({"model":"alpha","system":"help","prompt":"hi")";
    auto stream = Exchange(PostPath(path, request + "}"));
    EXPECT_THAT(stream, HasSubstr("application/x-ndjson")) << stream;
    EXPECT_THAT(stream, HasSubstr(R"("done":false)"));
    EXPECT_THAT(stream, HasSubstr(R"("done":true)"));
    EXPECT_THAT(stream, Not(HasSubstr("data: ")));
    auto single = Exchange(PostPath(
        path,
        request +
            R"(,"stream":false,"keep_alive":"1h30m","options":{"temperature":0.5,"num_predict":5,"seed":1,"repeat_penalty":1.1,"top_k":4,"top_p":0.9,"stop":["abc"],"frequency_penalty":0.3,"presence_penalty":0.2}})"));
    EXPECT_THAT(single, StartsWith("HTTP/1.1 200")) << single;
    EXPECT_THAT(single, HasSubstr(chat ? "\"message\"" : "\"response\""));
    EXPECT_THAT(single, HasSubstr("\"eval_count\""));
    EXPECT_THAT(Exchange(PostPath(path, request + R"(,"keep_alive":-1})")),
                StartsWith("HTTP/1.1 400"));
    EXPECT_THAT(Exchange(PostPath(path, request + R"(,"keep_alive":0})")),
                StartsWith("HTTP/1.1 200"));
    EXPECT_THAT(Exchange(PostPath(path, request + R"(,"keep_alive":"later"})")),
                StartsWith("HTTP/1.1 400"));
  }
  auto raw = Exchange(
      PostPath("/api/generate", R"({"model":"alpha","prompt":"hi","raw":true,"stream":false})"));
  EXPECT_THAT(raw, HasSubstr("\"response\"")) << raw;
}
TEST_F(ServerTest, OllamaImagesAndEmbeddings) {
  for (auto images : {R"(["AA=="])", R"(["?"])", R"("bad")"}) {
    auto reply = Exchange(PostPath(
        "/api/generate", std::format(R"({{"model":"plain","prompt":"hi","images":{}}})", images)));
    EXPECT_THAT(reply, StartsWith("HTTP/1.1 400")) << reply;
  }
  for (auto input : {R"("abc")", R"(["a","b"])"}) {
    auto reply = Exchange(
        PostPath("/api/embed", std::format(R"({{"model":"emb-gemma2","input":{}}})", input)));
    EXPECT_THAT(reply, HasSubstr("\"embeddings\":[[")) << reply;
    EXPECT_THAT(reply, HasSubstr("\"model\":\"emb-gemma2\""));
    if (input[0] == '[') EXPECT_THAT(reply, HasSubstr("],["));
  }
  EXPECT_THAT(Exchange(PostPath("/api/embed", R"({"model":"alpha","input":"hi"})")),
              StartsWith("HTTP/1.1 400"));
}
TEST_F(ServerTest, OllamaPsUsesPublishedResidency) {
  Stop();
  api::ServerOptions opts;
  opts.metrics = &metrics_;
  backend_.resident = true;
  Start(opts);
  auto result = Exchange(PostPath(
      "/api/generate", R"({"model":"alpha","prompt":"hi","keep_alive":"5m","stream":false})"));
  ASSERT_THAT(result, StartsWith("HTTP/1.1 200")) << result;
  auto ps = Exchange("GET /api/ps HTTP/1.1\r\nHost: localhost\r\n\r\n");
  EXPECT_THAT(ps, HasSubstr("\"name\":\"alpha\"")) << ps;
  EXPECT_THAT(ps, HasSubstr("\"expires_at\":\""));
  EXPECT_THAT(ps, Not(HasSubstr("\"name\":\"plain\"")));
  EXPECT_THAT(ps, HasSubstr("\"size_vram\":12345"));
  auto hint = [&](int seconds) {
    EXPECT_THAT(Exchange(PostPath(
                    "/api/generate",
                    std::format(R"({{"model":"alpha","prompt":"hi","keep_alive":{}}})", seconds))),
                StartsWith("HTTP/1.1 200"));
  };
  auto list = [&] { return Exchange("GET /api/ps HTTP/1.1\r\nHost: localhost\r\n\r\n"); };
  auto first = backend_.preferred_until.load();
  hint(60);
  EXPECT_LT(backend_.preferred_until.load(), first);
  hint(0);
  EXPECT_EQ(backend_.preferred_until.load(), 0);
  EXPECT_THAT(list(), HasSubstr("\"expires_at\":null"));
  hint(1);
  ASSERT_TRUE(WaitFor([&] { return std::time(nullptr) >= backend_.preferred_until.load(); }));
  EXPECT_THAT(list(), HasSubstr("\"expires_at\":null"));
  hint(60);
  backend_.resident = false;
  EXPECT_THAT(list(), Not(HasSubstr("\"name\":\"alpha\"")));
  backend_.resident = true;
  EXPECT_THAT(list(), HasSubstr("\"expires_at\":null"));
}

TEST_F(ServerTest, ResponsesToolImageRequiresVision) {
  auto raw = Exchange(RoutedPost(
      "/v1/responses",
      R"({"model":"plain","input":[{"type":"function_call","name":"read","arguments":"{}","call_id":"a"},{"type":"function_call_output","call_id":"a","output":[{"type":"input_image","image_url":"data:image/png;base64,AA=="}]}]})"));
  EXPECT_THAT(raw, StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(raw, HasSubstr("unsupported_content_type"));
}

TEST_F(ServerTest, PredictionUsageAndValidation) {
  for (auto field : {R"(,"n":0)", R"(,"n":17)", R"(,"n":1.5)",
                     R"(,"prediction":{"type":"audio","content":"bad"})",
                     R"(,"prediction":{"type":"content","content":[{"type":"image","url":"bad"}]})",
                     R"(,"prediction":{"type":"content","content":[{"type":"text"}]})",
                     R"(,"prediction":{"type":"content","content":12})"}) {
    EXPECT_THAT(Exchange(Post(Chat("abcd", field))), StartsWith("HTTP/1.1 400 ")) << field;
  }
  auto response = Exchange(Post(Chat(
      "abcd",
      R"(,"prediction":{"type":"content","content":[{"type":"text","text":"ab"},{"type":"text","text":"Xd!"}]})")));
  auto doc = json::Parse(BodyOf(response));
  ASSERT_TRUE(doc) << response;
  auto root = doc->root();
  EXPECT_EQ(In(In(root, {"choices"}).at(0), {"message", "content"}).string(), "abcd");
  auto usage = In(root, {"usage", "completion_tokens_details"});
  EXPECT_EQ(In(usage, {"accepted_prediction_tokens"}).int64(), 3);
  EXPECT_EQ(In(usage, {"rejected_prediction_tokens"}).int64(), 2);
  response = Exchange(Post(Chat(
      "abcd",
      R"(,"stream":true,"stream_options":{"include_usage":true},"prediction":{"type":"content","content":"abcd"})")));
  EXPECT_THAT(response, HasSubstr(R"("accepted_prediction_tokens":4)"));
  EXPECT_THAT(response, HasSubstr(R"("rejected_prediction_tokens":0)"));
}
TEST_F(ServerTest, CandidateChoices) {
  for (int n : {2, 3}) {
    auto response = Exchange(Post(Chat(
        "abcd", std::format(R"(,"n":{},"prediction":{{"type":"content","content":"ab"}})", n))));
    auto doc = json::Parse(BodyOf(response));
    ASSERT_TRUE(doc) << response;
    auto root = doc->root();
    const auto choices = In(root, {"choices"});
    ASSERT_EQ(choices.size(), static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
      EXPECT_EQ(In(choices.at(static_cast<std::size_t>(i)), {"index"}).int64(), i);
    EXPECT_EQ(In(root, {"usage", "prompt_tokens"}).int64(), 10);
    EXPECT_EQ(In(root, {"usage", "completion_tokens"}).int64(), 4 * n);
    EXPECT_EQ(
        In(root, {"usage", "completion_tokens_details", "accepted_prediction_tokens"}).int64(),
        2 * n);
  }
}
TEST_F(ServerTest, CandidateCohortStreams) {
  for (int n : {2, 3}) {
    StartCooperative();
    auto response = Exchange(Post(Chat(
        "abcd",
        std::format(
            R"(,"n":{},"temperature":1,"seed":42,"stream":true,"stream_options":{{"include_usage":true}})",
            n))));
    EXPECT_EQ(cooperative_->peak.load(), static_cast<unsigned>(n)) << response;
    for (int i = 0; i < n; ++i)
      EXPECT_THAT(response, HasSubstr(std::format(R"("index":{},"delta":)", i)));
    EXPECT_THAT(response, HasSubstr(std::format(R"("completion_tokens":{})", 4 * n)));
    EXPECT_THAT(response, HasSubstr("[DONE]"));
    EXPECT_EQ(response.find("[DONE]"), response.rfind("[DONE]"));
  }
}
TEST_F(ServerTest, AdmittedCandidatesShareTheQueueDeadline) {
  api::ServerOptions options;
  options.queue_wait = std::chrono::milliseconds(100);
  StartCooperative(options);
  cooperative_->capacity.store(1);
  const auto response = Exchange(Post(Chat("long", R"(,"n":2,"seed":42,"max_tokens":30)")));
  EXPECT_THAT(response, StartsWith("HTTP/1.1 200 "));
  EXPECT_THAT(response, HasSubstr(R"("index":1)"));
  EXPECT_GT(cooperative_->capacity_deferrals.load(), 0U);
}

TEST_F(ServerTest, PausedCandidatesResumeOrDisconnectTogether) {
  for (bool disconnect : {false, true}) {
    api::ServerOptions options;
    options.metrics = &metrics_;
    options.intake.stream_buffer = std::size_t{64} << 10U;
    options.yield_after = std::chrono::milliseconds(100);
    StartCooperative(options);
    cooperative_->capacity.store(2);
    const int slow = Open(4096);
    ASSERT_TRUE(llmp::runtime::http::WriteAll(
        slow, Post(Chat("pour", R"(,"n":2,"seed":42,"stream":true,"max_tokens":400)"))));
    ASSERT_TRUE(WaitFor([&] { return cooperative_->paused_units.load() != 0; }));
    EXPECT_THAT(Exchange(Post(Chat("short"))), StartsWith("HTTP/1.1 200 "));
    ASSERT_EQ(cooperative_->yielded.load(), 2U);
    const auto waiting = [&](int count) {
      return Exchange("GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n")
          .contains(std::format(R"(vllm:num_requests_waiting{{model_name="alpha"}} {}.0)", count));
    };
    ASSERT_TRUE(WaitFor([&] { return waiting(2); }));
    if (!disconnect) {
      std::string streamed;
      ReadUntil(slow, streamed, "data: [DONE]\n\n");
      EXPECT_THAT(streamed, HasSubstr("data: [DONE]"));
      EXPECT_EQ(ContentBytes(streamed), std::size_t{2} * 400 * 8192);
    }
    (void)::close(slow);
    ASSERT_TRUE(WaitFor([&] { return waiting(0); }));
  }
}

TEST(ApiJson, AgentPresets) {
  std::vector<api::ModelInfo> models = {{.name = "one",
                                         .chat = true,
                                         .context = 8192,
                                         .render_bytes = 0,
                                         .display_name = {},
                                         .description = {},
                                         .vision = true,
                                         .thinking = true},
                                        {.name = "embed",
                                         .chat = false,
                                         .context = 512,
                                         .render_bytes = 0,
                                         .display_name = {},
                                         .description = {},
                                         .embedding = true}};
  for (auto client : {"pi", "hermes"}) {
    auto result = api::ClientConfigJson(client, "http://localhost:8080", models, true);
    ASSERT_TRUE(result);
    auto doc = json::Parse(*result);
    ASSERT_TRUE(doc) << *result;
    auto config = In(doc->root(), {"config"});
    if (std::string_view(client) == "pi") {
      EXPECT_EQ(In(doc->root(), {"config_path"}).string(), "~/.pi/agent/models.json");
      auto provider = In(config, {"providers", "llmp"});
      EXPECT_EQ(In(provider, {"apiKey"}).string(), "$LLMP_API_KEY");
      EXPECT_EQ(In(provider, {"baseUrl"}).string(), "http://localhost:8080/v1");
      auto entries = In(provider, {"models"});
      ASSERT_EQ(entries.size(), 1U);
      auto model = entries.at(0);
      EXPECT_EQ(In(model, {"id"}).string(), "one");
      EXPECT_EQ(In(model, {"contextWindow"}).int64(), 8192);
      EXPECT_EQ(In(model, {"input"}).at(1).string(), "image");
      EXPECT_TRUE(In(model, {"reasoning"}).boolean());
      EXPECT_FALSE(In(model, {"compat", "supportsStore"}).boolean());
    } else {
      EXPECT_EQ(In(doc->root(), {"config_path"}).string(), "~/.hermes/config.yaml");
      EXPECT_EQ(In(config, {"model", "key_env"}).string(), "LLMP_API_KEY");
      EXPECT_EQ(In(config, {"model", "default"}).string(), "one");
      EXPECT_EQ(In(config, {"model", "context_length"}).int64(), 8192);
      EXPECT_EQ(In(config, {"model", "base_url"}).string(), "http://localhost:8080/v1");
      EXPECT_EQ(In(config, {"auxiliary", "vision", "model"}).string(), "one");
      EXPECT_EQ(In(config, {"embeddings", "openai", "model"}).string(), "embed");
      EXPECT_FALSE(config.find("rerank"));
    }
  }
}
TEST_F(ServerTest, AnswersAChatCompletion) {
  const std::string response = Exchange(Post(Chat("Hello world")));
  EXPECT_THAT(response, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(response, HasSubstr("Content-Type: application/json\r\n"));
  EXPECT_THAT(response, HasSubstr("Connection: keep-alive\r\nKeep-Alive: timeout=60\r\n"));
  auto doc = json::Parse(BodyOf(response));
  ASSERT_TRUE(doc.has_value()) << response;
  const json::Value root = doc->root();
  EXPECT_THAT(std::string(In(root, {"id"}).string()), StartsWith("chatcmpl-"));
  EXPECT_EQ(In(root, {"model"}).string(), "alpha");
  const json::Value message = In(In(root, {"choices"}).at(0), {"message"});
  EXPECT_EQ(In(message, {"content"}).string(), "Hello world");
  EXPECT_EQ(In(message, {"reasoning"}).string(), "hmm");
  EXPECT_EQ(In(In(root, {"choices"}).at(0), {"finish_reason"}).string(), "stop");
  EXPECT_EQ(In(root, {"usage", "prompt_tokens"}).int64(), 10);
  EXPECT_EQ(In(root, {"usage", "completion_tokens"}).int64(), 4);
}

TEST_F(ServerTest, ServesLegacyEchoAndVllmPureScoringOnTheLiteralRoute) {
  auto response = Exchange(
      Literal(R"({"model":"alpha","prompt":[1,2],"max_tokens":1,"echo":true,"logprobs":1})"));
  EXPECT_THAT(response, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(response, HasSubstr("llmp-inference-version: 1\r\n"));
  auto doc = json::Parse(BodyOf(response));
  ASSERT_TRUE(doc.has_value());
  EXPECT_THAT(std::string(In(doc->root(), {"id"}).string()), StartsWith("cmpl-"));
  EXPECT_EQ(In(doc->root(), {"object"}).string(), "text_completion");
  const auto choice = In(doc->root(), {"choices"}).at(0);
  EXPECT_EQ(In(choice, {"text"}).string(), "AAB");
  EXPECT_EQ(In(choice, {"logprobs", "token_logprobs"}).size(), 3U);
  response = Exchange(Literal(
      R"({"model":"alpha","prompt":[1,2],"max_tokens":0,"echo":false,"prompt_logprobs":0})"));
  doc = json::Parse(BodyOf(response));
  ASSERT_TRUE(doc.has_value());
  const auto scored = In(doc->root(), {"choices"}).at(0);
  EXPECT_EQ(In(scored, {"text"}).string(), "");
  EXPECT_TRUE(In(scored, {"logprobs"}).is_null());
  EXPECT_EQ(In(scored, {"prompt_logprobs"}).size(), 2U);
  EXPECT_EQ(In(doc->root(), {"usage", "completion_tokens"}).int64(), 0);
  EXPECT_EQ(In(scored, {"finish_reason"}).string(), "stop");
  EXPECT_EQ(backend_.literal_calls, 2U);
}

TEST_F(ServerTest, LiteralParserRefusesBeforeBackendAndAdmissionChecksVocabulary) {
  for (const std::string_view body :
       {R"({"model":"alpha","prompt":[-1]})", R"({"model":"alpha","prompt":[true]})",
        R"({"model":"alpha","prompt":[[1]]})",
        R"({"model":"alpha","prompt":"x","stream":true,"prompt_logprobs":1})",
        R"({"model":"image","prompt":"x"})"}) {
    EXPECT_THAT(Exchange(Literal(body)), StartsWith("HTTP/1.1 400 "));
  }
  EXPECT_EQ(backend_.literal_calls, 0U);
  EXPECT_THAT(Exchange(Literal(R"({"model":"alpha","prompt":[10]})")),
              AllOf(StartsWith("HTTP/1.1 400 "), HasSubstr("invalid_token_id")));
  EXPECT_EQ(backend_.literal_calls, 1U);
}

TEST_F(ServerTest, LiteralScoringStopsWhenTheClientDisconnects) {
  const int fd =
      Connect(Literal(R"({"model":"alpha","prompt":"block","max_tokens":0,"prompt_logprobs":1})"));
  WaitStarted();
  linger reset{.l_onoff = 1, .l_linger = 0};
  (void)::setsockopt(fd, SOL_SOCKET, SO_LINGER, &reset, sizeof reset);
  (void)::close(fd);
  for (int i = 0; i < 2000 && !backend_.cancelled.load(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_TRUE(backend_.cancelled.load());
}

TEST_F(ServerTest, LiteralResponseBudgetFollowsSlowBuffersThroughSendAndDrop) {
  constexpr std::string_view body =
      R"({"model":"alpha","prompt":"huge","max_tokens":0,"echo":true})";
  auto request = api::ParseCompletionRequest(body);
  ASSERT_TRUE(request.has_value());
  // Measure the allocator's charge for this exact response shape rather
  // than assuming a particular string growth factor in the test.
  api::LiteralResult large;
  large.prompt_text.assign(std::size_t{4} << 20U, 'x');
  auto serialized =
      api::LiteralCompletionJson("cmpl-000000000000000000000000", 1000000000, *request, "", large,
                                 api::Finish::kStop, {.prompt_tokens = 4}, kResponse);
  ASSERT_TRUE(serialized.has_value());
  // The completed body is charged to the request memory by its allocation
  // until the socket has taken it. Others hold all of a 64 MiB pool but one
  // such body and a half (a response may take up to the pool, its text
  // figured six bytes a byte).
  api::ServerOptions options;
  options.intake.request_capacity = kResponse;
  options.memory = std::make_shared<llmp::runtime::RequestMemory>(kResponse);
  const std::uint64_t others = kResponse - (serialized->capacity() + (serialized->capacity() / 2));
  ASSERT_TRUE(options.memory->TryCharge(others));
  Stop();
  Start(options);
  if (!server_.has_value()) {
    ADD_FAILURE() << "the response-budget server did not start";
    return;
  }
  auto& server = *server_;
  llmp::runtime::http::Fd slow(Open(4096));
  ASSERT_TRUE(llmp::runtime::http::WriteAll(slow.get(), Literal(body)));
  const auto wait_for_charge = [&](bool charged) {
    const auto held = [&] { return server.response_bytes() >= others + serialized->capacity(); };
    for (int i = 0; i < 1000 && held() != charged; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return held() == charged;
  };
  ASSERT_TRUE(wait_for_charge(true));
  EXPECT_LE(server.response_bytes(), kResponse);
  llmp::runtime::http::Fd second(Open(4096));
  ASSERT_TRUE(llmp::runtime::http::WriteAll(second.get(), Literal(body)));
  std::string pending;
  EXPECT_THAT(ReadResponse(second.get(), pending),
              AllOf(StartsWith("HTTP/1.1 503 "), HasSubstr("request_memory_busy")));
  EXPECT_LE(server.response_bytes(), kResponse);
  // A reset releases a partially sent allocation, allowing the next large
  // response; draining that response releases its charge as well.
  linger reset{.l_onoff = 1, .l_linger = 0};
  (void)::setsockopt(slow.get(), SOL_SOCKET, SO_LINGER, &reset, sizeof reset);
  slow = llmp::runtime::http::Fd();
  ASSERT_TRUE(wait_for_charge(false));
  EXPECT_THAT(Exchange(Literal(body)), StartsWith("HTTP/1.1 200 "));
  ASSERT_TRUE(WaitFor([&] { return server.response_bytes() == others; }));
  Stop();
  options.memory->Release(others);
}

TEST_F(ServerTest, StreamsChunksThenDone) {
  const std::string response = Exchange(
      Post(Chat("Hello world", R"(,"stream":true,"stream_options":{"include_usage":true})")));
  EXPECT_THAT(response, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(response, HasSubstr("Content-Type: text/event-stream\r\n"));
  EXPECT_THAT(response, HasSubstr("Transfer-Encoding: chunked\r\n"));
  const std::string body = BodyOf(response);
  EXPECT_THAT(body, StartsWith("data: {"));
  EXPECT_THAT(body, HasSubstr(R"("delta":{"role":"assistant","content":""})"));
  EXPECT_THAT(body, HasSubstr(R"("delta":{"reasoning":"hmm"})"));
  EXPECT_THAT(body, HasSubstr(R"("delta":{"content":"Hello"})"));
  EXPECT_THAT(body, HasSubstr(R"("delta":{"content":" world"})"));
  EXPECT_THAT(body, HasSubstr(R"("finish_reason":"stop")"));
  EXPECT_THAT(body, HasSubstr(R"("choices":[],"usage":{"prompt_tokens":10)"));
  EXPECT_TRUE(body.ends_with("data: [DONE]\n\n")) << body;
  // HTTP/1.0 has no chunks: the stream ends with the connection.
  const std::string old = Exchange(
      std::format("POST /v1/chat/completions HTTP/1.0\r\nHost: localhost\r\nContent-Type: "
                  "application/json\r\nContent-Length: {}\r\n\r\n{}",
                  Chat("Hi", R"(,"stream":true)").size(), Chat("Hi", R"(,"stream":true)")));
  EXPECT_THAT(old, AllOf(HasSubstr("Connection: close\r\n"), Not(HasSubstr("chunked"))));
  EXPECT_TRUE(BodyOf(old).ends_with("data: [DONE]\n\n")) << old;
}

TEST_F(ServerTest, StopStringsEndTheAnswer) {
  const std::string response = Exchange(Post(Chat("Hello world", R"(,"stop":"lo w")")));
  auto doc = json::Parse(BodyOf(response));
  ASSERT_TRUE(doc.has_value()) << response;
  const json::Value choice = In(doc->root(), {"choices"}).at(0);
  EXPECT_EQ(In(choice, {"message", "content"}).string(), "Hel");
  EXPECT_EQ(In(choice, {"finish_reason"}).string(), "stop");
}

TEST_F(ServerTest, ToolCallsUseTheSameNormalizedWholeCallInJsonAndStreaming) {
  const auto response = Exchange(Post(Chat("tool-answer", R"(,"stop":"abc")")));
  auto doc = json::Parse(BodyOf(response));
  ASSERT_TRUE(doc) << response;
  const auto choice = In(doc->root(), {"choices"}).at(0);
  const auto message = In(choice, {"message"});
  EXPECT_EQ(In(message, {"content"}).string(), "abc");
  EXPECT_EQ(In(message, {"reasoning"}).string(), "read first");
  EXPECT_EQ(In(choice, {"finish_reason"}).string(), "tool_calls");
  const auto call = In(message, {"tool_calls"}).at(0);
  EXPECT_THAT(std::string(In(call, {"id"}).string()), StartsWith("call_"));
  EXPECT_EQ(In(call, {"function", "name"}).string(), "read");
  EXPECT_EQ(In(call, {"function", "arguments"}).string(),
            R"({"filePath":"marker.txt","text":"abc"})");
  EXPECT_EQ(In(doc->root(), {"usage", "completion_tokens"}).int64(), 12);
  const auto stream = BodyOf(Exchange(Post(Chat(
      "tool-answer", R"(,"stop":"abc","stream":true,"stream_options":{"include_usage":true})"))));
  EXPECT_THAT(stream, HasSubstr(R"("name":"read")"));
  EXPECT_THAT(stream, HasSubstr(R"("finish_reason":"tool_calls")"));
  EXPECT_THAT(stream, HasSubstr(R"("completion_tokens":12)"));
  EXPECT_TRUE(stream.ends_with("data: [DONE]\n\n"));
}
// A completion's new images' fits are remembered under the reply the client
// received (its text and tool calls, as it will replay them), once it has
// it, streamed or not (P3a-3c; docs/runtime-serving.md).
TEST_F(ServerTest, ImageFitsAreRememberedUnderTheDeliveredReply) {
  const auto expected =
      llmp::chat::ReplyDigest{}.Text("Hello").ToolCall("read", R"({"filePath": "a"})").Finish();
  for (const bool stream : {false, true}) {
    SCOPED_TRACE(stream);
    const auto body = BodyOf(Exchange(Post(Chat("remember", stream ? R"(,"stream":true)" : ""))));
    EXPECT_THAT(body, HasSubstr("read"));
    const std::scoped_lock lock(backend_.remembered_mutex);
    ASSERT_EQ(backend_.remembered.size(), 1U);
    EXPECT_EQ(backend_.remembered[0], expected);
    EXPECT_NE(backend_.remembered_pool, nullptr);
    backend_.remembered.clear();
  }
}

TEST_F(ServerTest, AssistantContinuationFitIsRecalledOnFullReplyReplay) {
  namespace chat = llmp::chat;
  using llmp::runtime::FitMemo;
  const auto png = llmp::model::EncodePng(std::vector<std::uint8_t>(3 * 64 * 64), 3, 64, 64);
  ASSERT_TRUE(png);
  chat::Conversation c;
  c.messages.push_back({.role = chat::Role::kUser,
                        .content = std::vector<chat::MessagePart>{chat::ImagePart{
                            .media_type = "image/png",
                            .source = "data:image/png;base64," + api::Base64Encode(*png)}}});
  c.messages.push_back({.role = chat::Role::kAssistant, .content = "remember"});
  c.continue_assistant = true;
  const auto bounds = chat::DeriveMediaIntakeBounds(1ULL << 30, 8192);
  auto items = chat::InspectAndValidateChatMedia(c, bounds);
  ASSERT_TRUE(items);
  ASSERT_EQ(items->size(), 1U);
  const auto& image = items->front();
  ASSERT_TRUE(image.latest_turn);
  const auto body = BodyOf(Exchange(Post(
      R"({"model":"alpha","messages":[{"role":"user","content":"look"},{"role":"assistant","content":"remember"}]})")));
  ASSERT_THAT(body, HasSubstr("read"));
  FitMemo memo;
  const auto hour = std::chrono::hours(1);
  {
    const std::scoped_lock lock(backend_.remembered_mutex);
    ASSERT_EQ(backend_.remembered.size(), 1U);
    memo.Remember(
        chat::FitMemoKey(image.context, backend_.remembered.front(), image.ordinal, image.digest),
        {.most = 100, .scale = 0.5}, hour, nullptr);
  }
  c.continue_assistant = false;
  c.messages.back().content = std::vector<chat::MessagePart>{
      chat::TextPart{"rememberHello"}, chat::ToolUsePart{"a", "read", R"({"filePath":"a"})"}};
  c.messages.push_back({.role = chat::Role::kUser, .content = "again"});
  auto replay = chat::InspectAndValidateChatMedia(c, bounds);
  ASSERT_TRUE(replay);
  ASSERT_EQ(replay->size(), 1U);
  EXPECT_FALSE(replay->front().latest_turn);
  EXPECT_TRUE(memo.Recall(replay->front().context, hour));
}

TEST_F(ServerTest, AStopStringAfterAToolCallStillFinishesWithToolCalls) {
  for (const bool stream : {false, true}) {
    SCOPED_TRACE(stream);
    const auto body = BodyOf(Exchange(Post(
        Chat("tool-then-stop", stream ? R"(,"stop":"abc","stream":true)" : R"(,"stop":"abc")"))));
    if (stream) {
      EXPECT_THAT(body, HasSubstr(R"("finish_reason":"tool_calls")"));
      EXPECT_THAT(body, Not(HasSubstr(R"("finish_reason":"stop")")));
      continue;
    }
    auto doc = json::Parse(body);
    ASSERT_TRUE(doc) << body;
    const auto choice = In(doc->root(), {"choices"}).at(0);
    EXPECT_EQ(In(choice, {"finish_reason"}).string(), "tool_calls");
    EXPECT_EQ(In(choice, {"message", "content"}).string(), "x");
    EXPECT_EQ(In(In(choice, {"message", "tool_calls"}).at(0), {"function", "name"}).string(),
              "read");
  }
}

TEST_F(ServerTest, ExplicitTextStopAndLengthOverrideToolFinishReason) {
  for (const auto name : {"tool-stop", "tool-length"}) {
    auto response = Exchange(Post(Chat(name, R"(,"stop":"abc")")));
    auto doc = json::Parse(BodyOf(response));
    ASSERT_TRUE(doc) << response;
    const auto choice = In(doc->root(), {"choices"}).at(0);
    EXPECT_EQ(In(choice, {"finish_reason"}).string(),
              std::string_view(name) == "tool-stop" ? "stop" : "length");
    if (std::string_view(name) == "tool-stop") {
      EXPECT_EQ(In(choice, {"message", "content"}).string(), "x");
      EXPECT_FALSE(In(choice, {"message"}).find("tool_calls"));
    }
  }
}

TEST_F(ServerTest, ListsModels) {
  const std::string list = Exchange("GET /v1/models HTTP/1.1\r\nHost: localhost:8114\r\n\r\n");
  EXPECT_THAT(list, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(BodyOf(list), HasSubstr(R"({"object":"list","data":[{"id":"alpha")"));
  EXPECT_THAT(Exchange("GET /v1/models/image HTTP/1.1\r\nHost: [::1]\r\n\r\n"),
              HasSubstr(R"({"id":"image","object":"model")"));
  EXPECT_THAT(Exchange("GET /v1/models/beta HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"),
              AllOf(StartsWith("HTTP/1.1 404 "), HasSubstr("model_not_found")));
}

TEST_F(ServerTest, RefusesBeforeAnyWork) {
  // Model problems: unknown, or not a chat model; and the backend's own
  // refusal before admission.
  EXPECT_THAT(Exchange(Post(Chat("x", "", "beta"))),
              AllOf(StartsWith("HTTP/1.1 404 "), HasSubstr(R"("code":"model_not_found")")));
  EXPECT_THAT(Exchange(Post(Chat("x", "", "whisper"))),
              AllOf(StartsWith("HTTP/1.1 400 "), HasSubstr(R"("code":"model_not_supported")")));
  EXPECT_THAT(Exchange(Post(Chat("fail"))),
              AllOf(StartsWith("HTTP/1.1 400 "), HasSubstr("context_length_exceeded")));
  EXPECT_THAT(Exchange(Post(Chat("x", R"(,"temperature":3)"))),
              AllOf(StartsWith("HTTP/1.1 400 "), HasSubstr(R"("param":"temperature")")));
  // Routes and methods.
  EXPECT_THAT(Exchange("GET /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              AllOf(StartsWith("HTTP/1.1 405 "), HasSubstr("Allow: POST\r\n")));
  EXPECT_THAT(Exchange("GET /v1/other HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 404 "));
  // Browser guards.
  EXPECT_THAT(Exchange("GET /v1/models HTTP/1.1\r\nHost: evil.example\r\n\r\n"),
              StartsWith("HTTP/1.1 403 "));
  EXPECT_THAT(Exchange("GET /v1/models HTTP/1.1\r\n\r\n"), StartsWith("HTTP/1.1 403 "));
  EXPECT_THAT(Exchange(Post(Chat("x"), "Origin: http://127.0.0.1:3000\r\n")),
              StartsWith("HTTP/1.1 403 "));
  EXPECT_THAT(Exchange(Post(Chat("x"), "Origin: null\r\n")), StartsWith("HTTP/1.1 403 "));
  EXPECT_THAT(Exchange(Post(Chat("x"), "Sec-Fetch-Site: cross-site\r\n")),
              StartsWith("HTTP/1.1 403 "));
  EXPECT_THAT(Exchange(Post(Chat("x"), "Sec-Fetch-Site: same-site\r\n")),
              StartsWith("HTTP/1.1 403 "));
  EXPECT_THAT(Exchange(std::format("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                                   "Content-Type: text/plain\r\nContent-Length: {}\r\n\r\n{}",
                                   Chat("x").size(), Chat("x"))),
              StartsWith("HTTP/1.1 415 "));
  // The same origin (a page this listener served) passes.
  EXPECT_THAT(Exchange(Post(Chat("x"), std::format("Origin: http://127.0.0.1:{}\r\n", port_))),
              StartsWith("HTTP/1.1 200 "));
}

TEST_F(ServerTest, BoundsTheHttpRequest) {
  // The body's size, before it is read: the server's, from memory or
  // [client] max_body_bytes (here the nominal host's 64 MiB).
  EXPECT_THAT(Exchange(std::format("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                                   "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                                   api::ServerOptions{}.intake.max_body + 1)),
              AllOf(StartsWith("HTTP/1.1 413 "), HasSubstr("max_body_bytes")));
  // The head's size and header count.
  EXPECT_THAT(Exchange(std::format("GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX: {}\r\n\r\n",
                                   std::string(api::kMaxHeaderBytes, 'x'))),
              StartsWith("HTTP/1.1 413 "));
  std::string many = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n";
  for (std::size_t i = 0; i < api::kMaxHeaders; ++i) {
    many += std::format("X-{}: y\r\n", i);
  }
  EXPECT_THAT(Exchange(many + "\r\n"), StartsWith("HTTP/1.1 413 "));
  // The target's length.
  EXPECT_THAT(Exchange(std::format("GET /{} HTTP/1.1\r\nHost: localhost\r\n\r\n",
                                   std::string(api::kMaxTargetBytes, 'a'))),
              StartsWith("HTTP/1.1 414 "));
  // Framing: chunked bodies, a missing length, bare LF, folding, versions.
  EXPECT_THAT(Exchange("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n"),
              StartsWith("HTTP/1.1 501 "));
  EXPECT_THAT(Exchange("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 411 "));
  EXPECT_THAT(Exchange("GET /v1/models HTTP/1.1\nHost: localhost\n\n\r\n\r\n"),
              StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(Exchange("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n folded\r\n\r\n"),
              StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(Exchange("GET /v1/models HTTP/2.0\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 505 "));
  EXPECT_THAT(Exchange("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Length: 1\r\nContent-Length: 2\r\n\r\nx"),
              StartsWith("HTTP/1.1 400 "));
  // Content-Length's forms: only decimal digits, at most 18 of them.
  for (const std::string_view bad :
       {"+5", "-1", "5, 5", "0x5", "5 5", "", "99999999999999999999"}) {
    EXPECT_THAT(Exchange(std::format("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                                     "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                                     bad)),
                StartsWith("HTTP/1.1 400 "))
        << bad;
  }
  // A length and a chunked encoding together (smuggling's shape).
  EXPECT_THAT(Exchange("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"),
              StartsWith("HTTP/1.1 501 "));
  // Two Hosts, and a control byte in a value.
  EXPECT_THAT(Exchange("GET /v1/models HTTP/1.1\r\nHost: localhost\r\nHost: evil.example\r\n\r\n"),
              StartsWith("HTTP/1.1 400 "));
  using namespace std::string_view_literals;
  EXPECT_THAT(Exchange("GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX: a\0b\r\n\r\n"sv),
              StartsWith("HTTP/1.1 400 "));
  // A refusal of the head closes the connection: where the next request
  // would begin is unknown.
  EXPECT_THAT(Exchange("GET /v1/models HTTP/2.0\r\nHost: localhost\r\n\r\n"),
              HasSubstr("Connection: close\r\n"));
  // Expect: 100-continue is answered before the body.
  const std::string body = Chat("Hi there");
  const int fd = Connect(std::format(
      "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
      "Expect: 100-continue\r\nContent-Length: {}\r\n\r\n",
      body.size()));
  std::array<char, 64> interim{};
  const ssize_t got = ::recv(fd, interim.data(), interim.size(), 0);
  ASSERT_GT(got, 0);
  EXPECT_EQ(std::string_view(interim.data(), static_cast<std::size_t>(got)),
            "HTTP/1.1 100 Continue\r\n\r\n");
  EXPECT_TRUE(llmp::runtime::http::WriteAll(fd, body));
  std::string pending;
  EXPECT_THAT(ReadResponse(fd, pending), StartsWith("HTTP/1.1 200 OK"));
  (void)::close(fd);
}

// A request's head is checked (Host, Origin, route, method, media type)
// before any of its body is read or charged, and before it is asked to
// continue: refused at once, the connection closing, since its body was
// not read.
TEST_F(ServerTest, ChecksTheHeadBeforeTheBody) {
  const auto head = [](std::string_view line, std::string_view headers) {
    return std::format("{}\r\n{}Expect: 100-continue\r\nContent-Length: {}\r\n\r\n", line, headers,
                       std::size_t{1} << 20U);
  };
  struct Case {
    std::string bytes;
    std::string_view status;
  };
  const std::string json = "Content-Type: application/json\r\n";
  const std::array<Case, 6> cases{{
      {head("POST /v1/chat/completions HTTP/1.1", "Host: evil.example\r\n" + json), "403"},
      {head("POST /v1/chat/completions HTTP/1.1",
            "Host: localhost\r\nOrigin: http://evil.example\r\n" + json),
       "403"},
      {head("POST /v1/other HTTP/1.1", "Host: localhost\r\n" + json), "404"},
      {head("PUT /v1/chat/completions HTTP/1.1", "Host: localhost\r\n" + json), "405"},
      {head("POST /v1/models HTTP/1.1", "Host: localhost\r\n" + json), "405"},
      {head("POST /v1/completions HTTP/1.1", "Host: localhost\r\nContent-Type: text/plain\r\n"),
       "415"},
  }};
  for (const Case& c : cases) {
    const int fd = Connect(c.bytes);
    std::string pending;
    const std::string response = ReadResponse(fd, pending);
    EXPECT_THAT(response, AllOf(StartsWith(std::format("HTTP/1.1 {} ", c.status)),
                                HasSubstr("Connection: close\r\n"), Not(HasSubstr("100 Continue"))))
        << c.bytes;
    EXPECT_TRUE(Closed(fd)) << c.bytes;
    (void)::close(fd);
  }
  ASSERT_TRUE(WaitFor([&] { return server_->response_bytes() == 0; }));
  // A refused request whose (empty) body is whole keeps its connection.
  const int fd = Open();
  std::string pending;
  ASSERT_TRUE(
      llmp::runtime::http::WriteAll(fd, "GET /v1/nothing HTTP/1.1\r\nHost: localhost\r\n\r\n"));
  EXPECT_THAT(ReadResponse(fd, pending),
              AllOf(StartsWith("HTTP/1.1 404 "), HasSubstr("Connection: keep-alive")));
  ASSERT_TRUE(llmp::runtime::http::WriteAll(fd, Post(Chat("One"))));
  EXPECT_THAT(ReadResponse(fd, pending), AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr("One")));
  (void)::close(fd);
}

// An HTTP/1.0 request's Expect: 100-continue is ignored: no interim
// response, the body read as it comes.
TEST_F(ServerTest, AnHttp10ExpectationIsIgnored) {
  const std::string body = Chat("Hi there");
  const int fd = Connect(std::format(
      "POST /v1/chat/completions HTTP/1.0\r\nHost: localhost\r\nContent-Type: application/json\r\n"
      "Expect: 100-continue\r\nContent-Length: {}\r\n\r\n",
      body.size()));
  pollfd ready{.fd = fd, .events = POLLIN, .revents = 0};
  EXPECT_EQ(::poll(&ready, 1, 200), 0);  // nothing sent before the body
  ASSERT_TRUE(llmp::runtime::http::WriteAll(fd, body));
  std::string pending;
  EXPECT_THAT(ReadResponse(fd, pending), StartsWith("HTTP/1.1 200 OK"));
  (void)::close(fd);
}

// Bodies follow memory (D-102): past the old 16 MiB a request is served
// (the nominal pool's 64 MiB body here). A body is charged to the request
// memory as it arrives, not as declared: one that declares much and sends
// little holds little; once arriving bodies fill the pool, another is
// refused (503, naming the key) until they are gone.
TEST_F(ServerTest, BodiesFollowMemoryAndAreChargedAsTheyArrive) {
  const std::string text(std::size_t{20} << 20U, 'z');
  const std::string response = Exchange(Post(Chat(text)));
  EXPECT_THAT(response, StartsWith("HTTP/1.1 200 OK"));
  EXPECT_GT(response.size(), text.size());
  Stop();
  constexpr std::size_t kKiB = 1024;
  api::ServerOptions options;
  options.intake.request_capacity = 3584 * kKiB;
  options.intake.max_body = 1024 * kKiB;
  Start(options);
  if (!server_.has_value()) {
    ADD_FAILURE() << "the request-memory server did not start";
    return;
  }
  auto& server = *server_;
  const auto head = [](std::size_t bytes) {
    return std::format(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
        "application/json\r\nContent-Length: {}\r\n\r\n",
        bytes);
  };
  // Declared 1 MiB, one byte sent: each holds the buffer its head arrived
  // in and the next read's room (64 KiB and the head), not the declared
  // megabyte.
  std::array<int, 3> arriving{};
  for (int& fd : arriving) {
    fd = Connect(head(1024 * kKiB) + "{");
  }
  ASSERT_TRUE(WaitFor([&] { return server.response_bytes() != 0; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_LE(server.response_bytes(), std::size_t{3} * 65 * kKiB);
  EXPECT_THAT(Exchange(Post(Chat("small"))), StartsWith("HTTP/1.1 200 OK"));
  // Most of them sent: they hold 3 MiB of the pool's 3.5, and a 600 KiB
  // body cannot arrive beside them.
  for (const int fd : arriving) {
    ASSERT_TRUE(llmp::runtime::http::WriteAll(fd, std::string(900 * kKiB, ' ')));
  }
  ASSERT_TRUE(WaitFor([&] { return server.response_bytes() >= std::size_t{3} * 1024 * kKiB; }));
  const std::string large(600 * kKiB, 'z');
  EXPECT_THAT(Exchange(Post(Chat(large))),
              AllOf(StartsWith("HTTP/1.1 503 "), HasSubstr("request_memory_bytes"),
                    HasSubstr("Retry-After: 10\r\n")));
  for (const int fd : arriving) {
    (void)::close(fd);
  }
  ASSERT_TRUE(WaitFor([&] { return server.response_bytes() == 0; }));
  EXPECT_THAT(Exchange(Post(Chat(large))), StartsWith("HTTP/1.1 200 OK"));
  EXPECT_THAT(Exchange(Post(Chat(std::string(1024 * kKiB, 'z')))),
              AllOf(StartsWith("HTTP/1.1 413 "), HasSubstr("max_body_bytes")));
}

// The request memory grows past its floor as the driver grants it: a body
// that does not fit waits, unread, until the driver grows the memory
// (Maintain), then is served; one the driver cannot grant is refused (503,
// to retry), not left waiting.
TEST_F(ServerTest, ABodyWaitsForTheDriverToGrowTheRequestMemory) {
  Stop();
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  backend_.memory = std::make_shared<llmp::runtime::RequestMemory>(kMiB, 64 * kMiB);
  backend_.granted.store(kMiB);
  api::ServerOptions options;
  options.intake.request_floor = kMiB;
  options.intake.request_capacity = 64 * kMiB;
  options.intake.max_body = 16 * kMiB;
  options.memory = backend_.memory;
  Start(options);
  // The driver takes up the request memory at its first Maintain.
  ASSERT_TRUE(WaitFor([&] { return backend_.memory->grows(); }));
  const std::string text(std::size_t{6} << 20U, 'w');
  EXPECT_THAT(Exchange(Post(Chat(text))), StartsWith("HTTP/1.1 200 OK"));
  EXPECT_GT(backend_.granted.load(), 6 * kMiB);  // grown for it
  // Given back once it is done.
  ASSERT_TRUE(WaitFor([&] { return backend_.memory->grant() <= 2 * kMiB; }));
  backend_.grants.store(false);
  // Refused mid-body: the rest of the body may not be taken.
  const int refused = Open();
  (void)llmp::runtime::http::WriteAll(refused, Post(Chat(text)));
  std::string pending;
  EXPECT_THAT(ReadResponse(refused, pending),
              AllOf(StartsWith("HTTP/1.1 503 "), HasSubstr("request_memory_bytes")));
  (void)::close(refused);
  backend_.grants.store(true);
  EXPECT_THAT(Exchange(Post(Chat(text))), StartsWith("HTTP/1.1 200 OK"));
  Stop();
}

// While idle the driver lends the backend its time (WhileIdle: M6 P5's
// deferred prewarm), and work arriving ends it: the request is served.
TEST_F(ServerTest, IdleWorkStopsForAnArrivingRequest) {
  backend_.idle_waits.store(true);
  ASSERT_TRUE(WaitFor([&] { return backend_.idle_calls.load() > 0; }));
  EXPECT_THAT(Exchange(Post(Chat("hello"))), StartsWith("HTTP/1.1 200 OK"));
  EXPECT_GE(backend_.idle_arrivals.load(), 1);
  backend_.idle_waits.store(false);
}

// A shutdown (the caller's wake) stops idle work too, not only arrivals: the
// fake's idle work would otherwise hold the stop for its 10 s.
TEST_F(ServerTest, IdleWorkStopsForTheCallersWake) {
  backend_.idle_waits.store(true);
  ASSERT_TRUE(WaitFor([&] { return backend_.idle_calls.load() > 0; }));
  const auto started = std::chrono::steady_clock::now();
  Stop();
  EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::seconds(5));
  EXPECT_GE(backend_.idle_arrivals.load(), 1);
  backend_.idle_waits.store(false);
}

// The request memory grows while the driver is busy too: between a serial
// request's steps, and while it waits for a stuck reader; and a parse
// waiting for growth does not hold up the bodies behind it.
class GrowingServerTest : public ServerTest {
 protected:
  static constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  void StartGrowing(std::uint64_t floor, const std::function<void(api::ServerOptions&)>& more) {
    Stop();
    backend_.release.store(false);  // Stop released the first server's backend
    backend_.memory = std::make_shared<llmp::runtime::RequestMemory>(floor, 256 * kMiB);
    backend_.granted.store(floor);
    api::ServerOptions options;
    options.intake.request_floor = floor;
    options.intake.request_capacity = 256 * kMiB;
    options.intake.max_body = 16 * kMiB;
    options.memory = backend_.memory;
    if (more) {
      more(options);
    }
    Start(options);
    ASSERT_TRUE(WaitFor([&] { return backend_.memory->grows(); }));
  }
};

TEST_F(GrowingServerTest, ABodyIsGrantedBetweenASerialRequestsSteps) {
  StartGrowing(kMiB, {});
  const int running = Connect(Post(Chat("block")));  // serial, polling Continue
  WaitStarted();
  const std::string text(std::size_t{6} << 20U, 'w');
  const int waiting = Connect(Post(Chat(text)));
  // Granted while "block" runs (it never returns to Maintain): parsed and
  // queued behind it.
  EXPECT_TRUE(WaitFor([&] { return backend_.granted.load() > 6 * kMiB; }));
  backend_.release.store(true);
  for (const int fd : {running, waiting}) {
    std::string pending;
    EXPECT_THAT(ReadResponse(fd, pending), StartsWith("HTTP/1.1 200 "));
    (void)::close(fd);
  }
}

TEST_F(GrowingServerTest, ABodyIsGrantedWhileTheDriverWaitsForAReader) {
  StartGrowing(kMiB, [](api::ServerOptions& o) {
    o.intake.stream_buffer = std::uint64_t{64} << 10U;
    o.yield_after = std::chrono::milliseconds(200);
  });
  const int pour = Open(4096);
  ASSERT_TRUE(llmp::runtime::http::WriteAll(pour, Post(Chat("pour", R"(,"stream":true)"))));
  WaitStarted();
  ASSERT_TRUE(WaitFor([&] { return BackendHealth().phase == llmp::runtime::Phase::kPaused; }));
  // The reader never reads; the driver waits for it, and grants the body
  // meanwhile; queued, the body has the stream yield its place.
  const std::string text(std::size_t{6} << 20U, 'w');
  EXPECT_THAT(Exchange(Post(Chat(text))), StartsWith("HTTP/1.1 200 OK"));
  EXPECT_GE(backend_.yields.load(), 1U);
  std::string streamed;
  ReadUntil(pour, streamed, "data: [DONE]\n\n");
  EXPECT_EQ(ContentBytes(streamed), std::size_t{FakeBackend::kPourPieces} * 1024);
  (void)::close(pour);
}

TEST_F(GrowingServerTest, AParseWaitingForGrowthHoldsUpNoOther) {
  StartGrowing(8 * kMiB, {});
  // "hang" holds the driver without a step: nothing settles meanwhile.
  const int running = Connect(Post(Chat("hang")));
  WaitStarted();
  // Its body fits the floor; its parse's working set does not: it waits.
  const std::string text(std::size_t{2} << 20U, 'w');
  const int waiting = Connect(Post(Chat(text)));
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  // A large body behind it is parsed (and answered) meanwhile.
  const std::string other(std::size_t{100} << 10U, 'o');
  EXPECT_THAT(Exchange(Post(Chat(other, "", "nope"))),
              AllOf(StartsWith("HTTP/1.1 404 "), HasSubstr("model_not_found")));
  backend_.release.store(true);  // the driver settles again: the parse goes on
  for (const int fd : {running, waiting}) {
    std::string pending;
    EXPECT_THAT(ReadResponse(fd, pending), StartsWith("HTTP/1.1 200 "));
    (void)::close(fd);
  }
}

TEST_F(GrowingServerTest, HalfClosedStreamWaitsForParserMemoryBeforeValidation) {
  StartGrowing(8 * kMiB, {});
  const int running = Connect(Post(Chat("hang")));
  WaitStarted();
  const std::string text(2 * kMiB, 'w');
  const int waiting = Connect(Post(Chat(text, R"(,"stream":true)", "missing")));
  ASSERT_EQ(::shutdown(waiting, SHUT_WR), 0);
  std::string response;
  ReadUntil(waiting, response, "\r\n\r\n");
  EXPECT_EQ(response, "HTTP/1.1 102 Processing\r\n\r\n");
  EXPECT_EQ(backend_.granted.load(), 8 * kMiB);  // parser still awaits growth
  backend_.release.store(true);
  response.clear();
  EXPECT_THAT(ReadResponse(waiting, response),
              AllOf(StartsWith("HTTP/1.1 404 "), HasSubstr("model_not_found")));
  (void)::close(waiting);
  response.clear();
  EXPECT_THAT(ReadResponse(running, response), StartsWith("HTTP/1.1 200 "));
  (void)::close(running);
}

// A parse waiting for growth whose client left is given up at once, not
// when the memory grows: its body's charge goes back while the driver is
// still held.
TEST_F(GrowingServerTest, AWaitingParseWhoseClientLeftFreesItsBody) {
  StartGrowing(8 * kMiB, {});
  const int running = Connect(Post(Chat("hang")));
  WaitStarted();
  const std::uint64_t before = backend_.memory->used();
  const std::string text(std::size_t{2} << 20U, 'w');
  const int leaving = Connect(Post(Chat(text)));
  ASSERT_TRUE(WaitFor([&] { return backend_.memory->used() >= before + 2 * kMiB; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(200));  // its parse waits
  (void)::close(leaving);
  EXPECT_TRUE(WaitFor([&] { return backend_.memory->used() < before + kMiB; }));
  backend_.release.store(true);
  std::string pending;
  EXPECT_THAT(ReadResponse(running, pending), StartsWith("HTTP/1.1 200 "));
  (void)::close(running);
}

// A body that arrived whole with its head, pipelined bytes behind it, and
// then waited for the driver to grow the request memory is served once the
// memory grows (the bytes it still owed were none, not a wrapped count that
// left it waiting for more until its inactivity timeout).
TEST_F(GrowingServerTest, AWholeBodyWithPipelinedBytesIsServedAfterItsMemoryWait) {
  StartGrowing(std::uint64_t{4} << 10U,
               [](api::ServerOptions& o) { o.request_inactivity = std::chrono::seconds(2); });
  const std::string body = Chat(std::string(std::size_t{8} << 10U, 'w'));
  // One write, read with its head (within the head's 16 KiB read): more than
  // the 4 KiB floor, so it waits for growth.
  const int fd = Connect(Post(body) + "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
  std::string pending;
  EXPECT_THAT(ReadResponse(fd, pending),
              AllOf(StartsWith("HTTP/1.1 200 OK"), HasSubstr("Connection: close\r\n")));
  EXPECT_GT(backend_.granted.load(), std::uint64_t{4} << 10U);  // it waited for growth
  EXPECT_TRUE(Closed(fd));  // the pipelined request is not served
  (void)::close(fd);
}

// Expect: 100-continue is answered once, even when the body then waits
// part-way for the driver to grow the request memory.
TEST_F(GrowingServerTest, AContinueIsAnsweredOnceThoughTheBodyWaits) {
  StartGrowing(kMiB, {});
  const std::string body = Chat(std::string(std::size_t{6} << 20U, 'w'));
  const int fd = Connect(std::format(
      "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
      "Expect: 100-continue\r\nContent-Length: {}\r\n\r\n",
      body.size()));
  std::string pending;
  ReadUntil(fd, pending, "\r\n\r\n");
  EXPECT_EQ(pending, "HTTP/1.1 100 Continue\r\n\r\n");
  pending.clear();
  ASSERT_TRUE(llmp::runtime::http::WriteAll(fd, body));
  ReadUntil(fd, pending, "\r\n\r\n");
  EXPECT_THAT(pending, StartsWith("HTTP/1.1 200 OK"));
  EXPECT_GT(backend_.granted.load(), 6 * kMiB);  // the body waited for growth
  (void)::close(fd);
}

// A prompt that cannot fit the model's context is refused before it is
// queued: text longer than the model's render bound, or more token IDs
// than its context.
TEST_F(ServerTest, APromptThatCannotFitIsRefusedBeforeItIsQueued) {
  const std::string response = Exchange(Post(Chat(std::string(200, 'z'), "", "tiny")));
  EXPECT_THAT(response, AllOf(StartsWith("HTTP/1.1 400 "), HasSubstr("context_length_exceeded")));
  EXPECT_EQ(backend_.chat_calls.load(), 0U);
  EXPECT_THAT(Exchange(Post(Chat(std::string(100, 'z'), "", "tiny"))), StartsWith("HTTP/1.1 200 "));
  std::string ids;
  for (int i = 0; i < 17; ++i) {
    ids += std::format("{}{}", i == 0 ? "" : ",", 1);
  }
  EXPECT_THAT(
      Exchange(Literal(std::format(R"({{"model":"tiny","prompt":[{}],"max_tokens":0}})", ids))),
      AllOf(StartsWith("HTTP/1.1 400 "), HasSubstr("context_length_exceeded")));
  EXPECT_EQ(backend_.literal_calls.load(), 0U);
}

// A stream reserves nothing while it waits: its unread output is charged as
// it grows and released as the socket takes it, so many streams fit a
// small request memory (each used to hold two stream buffers from the
// moment it was queued).
TEST_F(ServerTest, ManyStreamsFitASmallRequestMemory) {
  Stop();
  constexpr std::size_t kMiB = std::size_t{1} << 20U;
  api::ServerOptions options;
  options.intake.request_capacity = 2 * kMiB;
  options.intake.stream_buffer = kMiB;
  options.intake.max_body = std::uint64_t{64} << 10U;
  Start(options);
  if (!server_.has_value()) {
    ADD_FAILURE() << "no server";
    return;
  }
  auto& server = *server_;
  std::array<int, 48> streams{};
  for (int& fd : streams) {
    fd = Connect(Post(Chat("Hello there", R"(,"stream":true)")));
  }
  for (const int fd : streams) {
    std::string pending;
    const std::string response = ReadResponse(fd, pending);
    EXPECT_THAT(response, AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr("data: [DONE]")));
    (void)::close(fd);
  }
  ASSERT_TRUE(WaitFor([&] { return server.response_bytes() == 0; }));
}

// Queued requests may hold all but the driver's headroom (a quarter) of
// the request memory: past it a new one is refused (503), so the request
// the driver takes up never fails for room it waited for.
TEST_F(ServerTest, QueuedRequestsLeaveTheDriverItsHeadroom) {
  Stop();
  constexpr std::size_t kKiB = 1024;
  api::ServerOptions options;
  options.intake.request_capacity = 4096 * kKiB;
  options.intake.max_body = 1024 * kKiB;
  backend_.release.store(false);  // Stop released the first server's backend
  Start(options);
  const int running = Connect(Post(Chat("block")));
  WaitStarted();
  // Each queued request holds about 200 KiB (its text, parsed): fifteen
  // hold 3,000 KiB of the 3,072 the queue may, and a parse still fits.
  const std::string text(200 * kKiB, 'q');
  std::array<int, 15> queued{};
  for (int& fd : queued) {
    fd = Connect(Post(Chat(text)));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  const std::string refused = Exchange(Post(Chat(text)));
  EXPECT_THAT(refused, AllOf(StartsWith("HTTP/1.1 503 "), HasSubstr("headroom"),
                             HasSubstr("request_memory_busy")));
  backend_.release.store(true);
  for (const int fd : queued) {
    std::string pending;
    EXPECT_THAT(ReadResponse(fd, pending), StartsWith("HTTP/1.1 200 "));
    (void)::close(fd);
  }
  std::string pending;
  EXPECT_THAT(ReadResponse(running, pending), StartsWith("HTTP/1.1 200 "));
  (void)::close(running);
}

// Several requests on one connection, refusals included; Connection:
// close and HTTP/1.0 end it.
TEST_F(ServerTest, KeepsAConnectionAlive) {
  const int fd = Open();
  std::string pending;
  const auto send = [&](const std::string& bytes) {
    EXPECT_TRUE(llmp::runtime::http::WriteAll(fd, bytes));
    return ReadResponse(fd, pending);
  };
  EXPECT_THAT(send(Post(Chat("One"))), AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr("One")));
  const std::string stream = send(Post(Chat("Two", R"(,"stream":true)")));
  EXPECT_THAT(stream, AllOf(HasSubstr(R"("content":"wo")"), HasSubstr("Connection: keep-alive")));
  EXPECT_TRUE(stream.ends_with("data: [DONE]\n\n")) << stream;
  EXPECT_THAT(send("GET /v1/nothing HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              AllOf(StartsWith("HTTP/1.1 404 "), HasSubstr("Connection: keep-alive")));
  EXPECT_THAT(send(Post(Chat("x", R"(,"n":17)"))), StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(send("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 200 "));
  EXPECT_THAT(send(Post(Chat("Three"))), HasSubstr("Three"));
  EXPECT_THAT(send("GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr("Connection: close\r\n")));
  EXPECT_TRUE(Closed(fd));
  (void)::close(fd);
  const int old = Open();
  EXPECT_TRUE(llmp::runtime::http::WriteAll(
      old, "GET /v1/models HTTP/1.0\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n"));
  std::string old_pending;
  EXPECT_THAT(ReadResponse(old, old_pending), HasSubstr("Connection: keep-alive\r\n"));
  EXPECT_TRUE(
      llmp::runtime::http::WriteAll(old, "GET /v1/models HTTP/1.0\r\nHost: localhost\r\n\r\n"));
  EXPECT_THAT(ReadResponse(old, old_pending), HasSubstr("Connection: close\r\n"));
  EXPECT_TRUE(Closed(old));
  (void)::close(old);
}

// A request sent before the previous response ended is not served: that
// response says Connection: close, and the connection closes after it.
TEST_F(ServerTest, RefusesPipelinedRequests) {
  const int both = Connect(Post(Chat("One")) + Post(Chat("Two")));
  std::string pending;
  EXPECT_THAT(ReadResponse(both, pending), AllOf(StartsWith("HTTP/1.1 200 OK"), HasSubstr("One"),
                                                 HasSubstr("Connection: close\r\n")));
  EXPECT_TRUE(Closed(both));
  EXPECT_THAT(pending, Not(HasSubstr("Two")));
  (void)::close(both);
  // The second arrives while the first runs.
  Stop();
  backend_.release.store(false);
  Start({});
  const int later = Connect(Post(Chat("block")));
  WaitStarted();
  EXPECT_TRUE(llmp::runtime::http::WriteAll(later, Post(Chat("Two"))));
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  backend_.release.store(true);
  std::string rest;
  EXPECT_THAT(ReadResponse(later, rest),
              AllOf(StartsWith("HTTP/1.1 200 OK"), HasSubstr("Connection: close\r\n")));
  EXPECT_TRUE(Closed(later));
  EXPECT_THAT(rest, Not(HasSubstr("Two")));
  (void)::close(later);
}

// A request's head or body that sends nothing for request_inactivity gets
// a 408 (an inactivity timeout, D-102, not one from its first byte): a
// slow one that keeps sending is served however long it takes.
TEST_F(ServerTest, TimesOutAnInactiveRequestNotASlowOne) {
  Stop();
  api::ServerOptions options;
  options.request_inactivity = std::chrono::milliseconds(300);
  options.idle_timeout = std::chrono::milliseconds(300);
  Start(options);
  EXPECT_THAT(Exchange("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n"),
              AllOf(StartsWith("HTTP/1.1 408 "), HasSubstr("Connection: close"),
                    HasSubstr("request_inactivity_seconds")));
  EXPECT_THAT(
      Exchange(std::format("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                           "Content-Type: application/json\r\nContent-Length: 50\r\n\r\n{{")),
      StartsWith("HTTP/1.1 408 "));
  // A trickle: a piece every 100 ms, 1.5 s in all (five times the
  // inactivity time, past the old 10 s and 30 s from the first byte in
  // proportion), head and body.
  const std::string whole = Post(Chat("trickled"));
  const int slow = Open();
  const auto started = std::chrono::steady_clock::now();
  const std::size_t piece = (whole.size() / 15) + 1;
  for (std::size_t at = 0; at < whole.size(); at += piece) {
    EXPECT_TRUE(llmp::runtime::http::WriteAll(slow, std::string_view(whole).substr(at, piece)));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  std::string trickled;
  EXPECT_THAT(ReadResponse(slow, trickled),
              AllOf(StartsWith("HTTP/1.1 200 OK"), HasSubstr("trickled")));
  EXPECT_GE(std::chrono::steady_clock::now() - started, std::chrono::milliseconds(1400));
  (void)::close(slow);
  // A connection that sends nothing is closed, once idle, without a
  // response; so is one kept alive after a response.
  EXPECT_EQ(Exchange(""), "");
  const int kept = Connect("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
  std::string pending;
  EXPECT_THAT(ReadResponse(kept, pending), StartsWith("HTTP/1.1 200 "));
  EXPECT_TRUE(Closed(kept));
  (void)::close(kept);
}

// Many idle connections are held; at the limit the oldest idle one makes
// room for a new one.
TEST_F(ServerTest, HoldsManyIdleConnections) {
  std::vector<int> idle;
  idle.reserve(200);
  for (int i = 0; i < 200; ++i) {
    idle.push_back(Open());
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_THAT(Exchange(Post(Chat("still here"))), HasSubstr("still here"));
  // Each idle one still works.
  EXPECT_TRUE(llmp::runtime::http::WriteAll(idle[150],
                                            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"));
  std::string pending;
  EXPECT_THAT(ReadResponse(idle[150], pending), StartsWith("HTTP/1.1 200 "));
  for (const int fd : idle) {
    (void)::close(fd);
  }
  Stop();
  api::ServerOptions options;
  options.max_connections = 8;
  Start(options);
  idle.clear();
  for (int i = 0; i < 8; ++i) {
    idle.push_back(Open());
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_THAT(Exchange("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 200 "));
  EXPECT_TRUE(Closed(idle[0]));
  for (const int fd : idle) {
    (void)::close(fd);
  }
}

TEST_F(ServerTest, QueuesThenRefusesConcurrentRequests) {
  Stop();
  backend_.release.store(false);
  api::ServerOptions options;
  options.max_queued = 1;
  Start(options);
  const int running = Connect(Post(Chat("block")));
  WaitStarted();
  const int queued = Connect(Post(Chat("second")));
  std::this_thread::sleep_for(std::chrono::milliseconds(200));  // the I/O thread queues it
  const std::string refused = Exchange(Post(Chat("third")));
  EXPECT_THAT(refused, StartsWith("HTTP/1.1 429 "));
  EXPECT_THAT(refused, HasSubstr("Retry-After: 10\r\n"));
  EXPECT_THAT(refused, HasSubstr("x-should-retry: true\r\n"));
  EXPECT_THAT(refused, HasSubstr("rate_limit_error"));
  backend_.release.store(true);
  std::string a;
  std::string b;
  EXPECT_THAT(ReadResponse(running, a), StartsWith("HTTP/1.1 200 OK"));
  EXPECT_THAT(ReadResponse(queued, b), AllOf(StartsWith("HTTP/1.1 200 OK"), HasSubstr("second")));
  (void)::close(running);
  (void)::close(queued);
}

// By default the queue has no count and no wait limit (D-102): a hundred
// requests (past the old 64) wait behind a long one, the non-streaming
// among them past the old 120 s in proportion, and every one is served.
TEST_F(ServerTest, TheQueueHasNoCountOrWaitByDefault) {
  Stop();
  backend_.release.store(false);
  api::ServerOptions options;
  options.keepalive = std::chrono::seconds(30);
  Start(options);
  const int running = Connect(Post(Chat("block")));
  WaitStarted();
  std::vector<int> waiting;
  waiting.reserve(100);
  for (int i = 0; i < 100; ++i) {
    waiting.push_back(Connect(Post(Chat(std::format("w{}", i)))));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));
  backend_.release.store(true);
  std::string pending;
  EXPECT_THAT(ReadResponse(running, pending), StartsWith("HTTP/1.1 200 OK"));
  for (int i = 0; i < 100; ++i) {
    std::string mine;
    EXPECT_THAT(ReadResponse(waiting[static_cast<std::size_t>(i)], mine),
                AllOf(StartsWith("HTTP/1.1 200 OK"), HasSubstr(std::format("w{}", i))))
        << i;
  }
  (void)::close(running);
  for (const int fd : waiting) {
    (void)::close(fd);
  }
}

// A stream that waits its turn starts once it has waited a keepalive
// interval, and then hears `: keepalive` until its tokens come; so does
// one whose model is busy before its first token. A non-streaming request
// whose queue wait runs out gets a 429; a stream waits past it.
TEST_F(ServerTest, KeepsStreamsAliveWhileTheyWait) {
  Stop();
  backend_.release.store(false);
  api::ServerOptions options;
  options.keepalive = std::chrono::milliseconds(100);
  Start(options);
  const int running = Connect(Post(Chat("block")));
  WaitStarted();
  const int waiting = Connect(Post(Chat("second", R"(,"stream":true,"service_tier":"priority")")));
  std::string early;
  const std::string heard = ReadUntil(waiting, early, ": keepalive\n\n");
  EXPECT_THAT(heard, AllOf(StartsWith("HTTP/1.1 200 OK"), HasSubstr("text/event-stream"),
                           HasSubstr(R"("delta":{"role":"assistant","content":""})"),
                           HasSubstr(": keepalive\n\n"), Not(HasSubstr("second"))));
  EXPECT_THAT(heard, HasSubstr(R"("service_tier":"priority")"));
  backend_.release.store(true);
  std::string pending;
  EXPECT_THAT(ReadResponse(running, pending), StartsWith("HTTP/1.1 200 OK"));
  const std::string rest = ReadUntil(waiting, early, "data: [DONE]\n\n");
  EXPECT_THAT(rest, AllOf(HasSubstr(R"("delta":{"content":"sec"})"),
                          HasSubstr(R"("delta":{"content":"ond"})")));
  EXPECT_EQ(rest.find("\"role\":\"assistant\""), rest.rfind("\"role\":\"assistant\""));  // once
  // A running stream hears keepalives before its first token.
  backend_.started.store(false);
  backend_.release.store(false);
  const int busy = Connect(Post(Chat("block", R"(,"stream":true)")));
  std::string busy_pending;
  EXPECT_THAT(ReadUntil(busy, busy_pending, ": keepalive\n\n"), HasSubstr(": keepalive\n\n"));
  backend_.release.store(true);
  EXPECT_THAT(ReadUntil(busy, busy_pending, "data: [DONE]\n\n"), HasSubstr("data: [DONE]"));
  for (const int fd : {running, waiting, busy}) {
    (void)::close(fd);
  }
  // The queue wait runs out for a non-streaming request (a 429); a stream,
  // held by keepalives, waits past it for its turn.
  Stop();
  backend_.started.store(false);
  backend_.release.store(false);
  options.queue_wait = std::chrono::milliseconds(400);
  Start(options);
  const int blocker = Connect(Post(Chat("block")));
  WaitStarted();
  const int streamed = Connect(Post(Chat("s", R"(,"stream":true)")));
  const int plain = Connect(Post(Chat("p")));
  std::string s;
  std::string p;
  EXPECT_THAT(ReadResponse(plain, p),
              AllOf(StartsWith("HTTP/1.1 429 "), HasSubstr("Retry-After: 10\r\n")));
  EXPECT_THAT(ReadUntil(streamed, s, ": keepalive\n\n"), StartsWith("HTTP/1.1 200 OK"));
  std::this_thread::sleep_for(std::chrono::milliseconds(400));  // twice the queue's wait
  backend_.release.store(true);
  std::string b;
  EXPECT_THAT(ReadResponse(blocker, b), StartsWith("HTTP/1.1 200 OK"));
  EXPECT_THAT(ReadUntil(streamed, s, "data: [DONE]\n\n"),
              AllOf(HasSubstr(R"("delta":{"content":"s"})"), Not(HasSubstr("rate_limit_error")),
                    HasSubstr("data: [DONE]")));
  for (const int fd : {blocker, streamed, plain}) {
    (void)::close(fd);
  }
}

// A client's own queue bound (`llmp-max-queue-wait`, D-042) applies to
// streams too: one still queued when it runs out ends with the protocol's
// in-stream error if its head went out (it never ran: nothing is cut
// short), or gets a 429 if not; a non-streaming request gets the 429. A
// stream without the header waits its turn.
TEST_F(ServerTest, AClientsMaxQueueWaitEndsAStreamThatNeverStarted) {
  Stop();
  backend_.release.store(false);
  api::ServerOptions options;
  options.keepalive = std::chrono::milliseconds(100);
  Start(options);
  const int blocker = Connect(Post(Chat("block")));
  WaitStarted();
  constexpr std::string_view kBound = "llmp-max-queue-wait: 1\r\n";
  const int bounded = Connect(Post(Chat("b", R"(,"stream":true)"), kBound));
  const int plain = Connect(Post(Chat("p"), kBound));
  const int patient = Connect(Post(Chat("w", R"(,"stream":true)")));
  std::string b;
  std::string p;
  std::string w;
  EXPECT_THAT(ReadUntil(bounded, b, ": keepalive\n\n"), StartsWith("HTTP/1.1 200 OK"));
  EXPECT_THAT(ReadUntil(bounded, b, "\r\n0\r\n\r\n"),
              AllOf(HasSubstr("rate_limit_error"), HasSubstr("llmp-max-queue-wait"),
                    Not(HasSubstr("data: [DONE]"))));
  EXPECT_THAT(ReadResponse(plain, p),
              AllOf(StartsWith("HTTP/1.1 429 "), HasSubstr("Retry-After: 10\r\n"),
                    HasSubstr("llmp-max-queue-wait")));
  backend_.release.store(true);
  std::string done;
  EXPECT_THAT(ReadResponse(blocker, done), StartsWith("HTTP/1.1 200 OK"));
  EXPECT_THAT(ReadUntil(patient, w, "data: [DONE]\n\n"),
              AllOf(HasSubstr(R"("delta":{"content":"w"})"), Not(HasSubstr("rate_limit_error"))));
  for (const int fd : {blocker, bounded, plain, patient}) {
    (void)::close(fd);
  }
  // A bound shorter than the keepalive interval: the stream is refused
  // before its head, with the 429.
  Stop();
  backend_.started.store(false);
  backend_.release.store(false);
  options.keepalive = std::chrono::seconds(30);
  Start(options);
  const int again = Connect(Post(Chat("block")));
  WaitStarted();
  const int early = Connect(Post(Chat("e", R"(,"stream":true)"), kBound));
  std::string e;
  EXPECT_THAT(ReadResponse(early, e),
              AllOf(StartsWith("HTTP/1.1 429 "), HasSubstr("x-should-retry: true\r\n")));
  backend_.release.store(true);
  EXPECT_THAT(ReadResponse(again, done), StartsWith("HTTP/1.1 200 OK"));
  (void)::close(again);
  (void)::close(early);
}

// Progress events (D-042) for a stream that asks (`llmp-progress: true`):
// SSE comments, one at each change of its state: its place in the queue,
// then running. A stream that did not ask hears only keepalives.
TEST_F(ServerTest, ProgressEventsFollowAStreamThroughTheQueue) {
  Stop();
  backend_.release.store(false);
  api::ServerOptions options;
  options.keepalive = std::chrono::milliseconds(100);
  Start(options);
  constexpr std::string_view kProgress = "llmp-progress: true\r\n";
  // Running, its model busy before its first token.
  const int blocker = Connect(Post(Chat("block", R"(,"stream":true)"), kProgress));
  WaitStarted();
  std::string b;
  EXPECT_THAT(ReadUntil(blocker, b, ": llmp-progress {\"state\":\"running\"}\n\n"),
              AllOf(StartsWith("HTTP/1.1 200 OK"), Not(HasSubstr("\"state\":\"queued\""))));
  const int first = Connect(Post(Chat("f", R"(,"stream":true)"), kProgress));
  std::string f;
  EXPECT_THAT(ReadUntil(first, f, R"(: llmp-progress {"state":"queued","position":1})"),
              HasSubstr(R"(: llmp-progress {"state":"queued","position":1})"
                        "\n\n"));
  const int second = Connect(Post(Chat("s", R"(,"stream":true)"), kProgress));
  const int quiet = Connect(Post(Chat("q", R"(,"stream":true)")));
  std::string s;
  std::string q;
  EXPECT_THAT(ReadUntil(second, s, R"(: llmp-progress {"state":"queued","position":2})"),
              HasSubstr(R"("position":2)"));
  EXPECT_THAT(ReadUntil(quiet, q, ": keepalive\n\n"), Not(HasSubstr("llmp-progress")));
  std::this_thread::sleep_for(std::chrono::milliseconds(300));  // keepalives, no repeats
  backend_.release.store(true);
  EXPECT_THAT(ReadUntil(blocker, b, "data: [DONE]\n\n"), HasSubstr("data: [DONE]"));
  EXPECT_THAT(ReadUntil(first, f, "data: [DONE]\n\n"), HasSubstr(R"("delta":{"content":"f"})"));
  EXPECT_THAT(ReadUntil(second, s, "data: [DONE]\n\n"), HasSubstr(R"("delta":{"content":"s"})"));
  EXPECT_THAT(ReadUntil(quiet, q, "data: [DONE]\n\n"), Not(HasSubstr("llmp-progress")));
  // A state is sent once, not again at each keepalive; a later place in
  // the queue only after an earlier one.
  EXPECT_EQ(f.find(R"("position":1)"), f.rfind(R"("position":1)"));
  EXPECT_EQ(s.find(R"("position":2)"), s.rfind(R"("position":2)"));
  if (const std::size_t up = s.find(R"("position":1)"); up != std::string::npos) {
    EXPECT_LT(s.find(R"("position":2)"), up);
  }
  for (const int fd : {blocker, first, second, quiet}) {
    (void)::close(fd);
  }
}

// The request-control headers (D-042) are screened like `llmp-retain`: a
// value outside their spelling, or one sent twice, is a 400 before any work.
TEST_F(ServerTest, RequestControlHeadersAreScreened) {
  for (const std::string_view bad :
       {"llmp-request-class: urgent\r\n",
        "llmp-request-class: background\r\nllmp-request-class: background\r\n",
        "llmp-max-queue-wait: 0\r\n", "llmp-max-queue-wait: 1.5\r\n",
        "llmp-max-queue-wait: 2592001\r\n", "llmp-max-queue-wait: -3\r\n",
        "llmp-progress: yes\r\n"}) {
    const std::string refused = Exchange(Post(Chat("x"), bad));
    EXPECT_THAT(refused, StartsWith("HTTP/1.1 400 ")) << bad;
    EXPECT_THAT(BodyOf(refused), AllOf(HasSubstr("invalid_header"), HasSubstr("llmp-"))) << bad;
  }
  for (const std::string_view good :
       {"llmp-request-class: interactive\r\n", "llmp-max-queue-wait: 2592000\r\n",
        "llmp-progress: false\r\n"}) {
    EXPECT_THAT(Exchange(Post(Chat("x"), good)), StartsWith("HTTP/1.1 200 ")) << good;
  }
}

// A client that stalls mid-request, or stops reading its response, holds
// up nobody else's connection. One that stops reading a stream gets
// backpressure (D-102): its request pauses at a completed step, the
// watchdog sees a pause rather than a stall, and when it reads again the
// whole answer arrives; nothing is dropped. A whole response nobody reads
// is held for its client, not cut off.
TEST_F(ServerTest, SlowReadersGetBackpressureNotACutOff) {
  Stop();
  api::ServerOptions options;
  options.intake.stream_buffer = std::size_t{64} << 10U;
  options.stall = std::chrono::milliseconds(200);
  options.write_inactivity = std::nullopt;  // explicitly disable default D-050 cut-off
  Start(options);
  const int stalled = Connect("POST /v1/chat/completions HTTP/1.1\r\nHost: loc");
  const auto t0 = std::chrono::steady_clock::now();
  EXPECT_THAT(Exchange(Post(Chat("quick"))), HasSubstr("quick"));
  EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(2));
  // A stream nobody reads for a while: its steps wait for the reader.
  const int pour = Open(4096);
  EXPECT_TRUE(llmp::runtime::http::WriteAll(pour, Post(Chat("pour", R"(,"stream":true)"))));
  WaitStarted();
  ASSERT_TRUE(WaitFor([&] { return BackendHealth().phase == llmp::runtime::Phase::kPaused; }));
  EXPECT_THAT(Exchange("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 200 "));
  std::this_thread::sleep_for(std::chrono::milliseconds(800));  // four stall times
  EXPECT_TRUE(BackendHealth().healthy);
  EXPECT_EQ(BackendHealth().stalls, 0U);  // a pause is not a stall
  EXPECT_FALSE(backend_.poured.load());
  EXPECT_FALSE(backend_.cancelled.load());
  // It reads again: every byte of the answer arrives, then [DONE].
  std::string streamed;
  ReadUntil(pour, streamed, "data: [DONE]\n\n");
  EXPECT_TRUE(backend_.poured.load());
  EXPECT_FALSE(backend_.cancelled.load());
  EXPECT_GE(static_cast<std::size_t>(std::ranges::count(streamed, 'x')),
            std::size_t{FakeBackend::kPourPieces} * 1024);
  EXPECT_THAT(Exchange(Post(Chat("after"))), HasSubstr("after"));
  // A whole response nobody reads: held for its client (no write cut-off
  // by default) while others are served, and whole when it reads.
  const int big = Open(4096);
  EXPECT_TRUE(llmp::runtime::http::WriteAll(big, Post(Chat("big"))));
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));
  EXPECT_THAT(Exchange(Post(Chat("still"))), HasSubstr("still"));
  std::string pending;
  const std::string response = ReadResponse(big, pending);
  EXPECT_THAT(response, StartsWith("HTTP/1.1 200 OK"));
  EXPECT_GE(response.size(), std::size_t{16} << 20U);
  for (const int fd : {stalled, pour, big}) {
    (void)::close(fd);
  }
}

// With [client] write_inactivity_seconds set, a client that takes nothing
// for that long is dropped as before, and its generation ends.
TEST_F(ServerTest, AConfiguredWriteInactivityDropsAReaderThatStops) {
  Stop();
  api::ServerOptions options;
  options.intake.stream_buffer = std::size_t{64} << 10U;
  options.write_inactivity = std::chrono::milliseconds(300);
  Start(options);
  const int pour = Open(4096);
  EXPECT_TRUE(llmp::runtime::http::WriteAll(pour, Post(Chat("pour", R"(,"stream":true)"))));
  WaitStarted();
  ASSERT_TRUE(WaitFor([&] { return backend_.cancelled.load(); }));
  EXPECT_FALSE(backend_.poured.load());
  EXPECT_THAT(Exchange(Post(Chat("after"))), HasSubstr("after"));
  const int big = Open(4096);
  EXPECT_TRUE(llmp::runtime::http::WriteAll(big, Post(Chat("big"))));
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));
  std::string got;
  while (Recv(big, got)) {
  }
  EXPECT_LT(got.size(), std::size_t{16} << 20U);  // dropped, not finished
  (void)::close(pour);
  (void)::close(big);
}

// An unknown field is ignored and counted by name on a loopback-only
// route; its name is logged once, its value never.
TEST_F(ServerTest, IgnoresUnknownFieldsAndCountsThem) {
  Stop();
  std::FILE* log = std::tmpfile();
  if (log == nullptr) {
    ADD_FAILURE() << "no temporary file";
    return;
  }
  api::ServerOptions options;
  options.log = log;
  Start(options);
  EXPECT_THAT(Exchange(Post(Chat("one", R"(,"frobnicate":"secret-value-1")"))),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr("one")));
  EXPECT_THAT(Exchange(Post(Chat("two", R"(,"frobnicate":{"a":"secret-value-2"})"))),
              StartsWith("HTTP/1.1 200 "));
  const std::string table =
      BodyOf(Exchange("GET /llmp/v1/ignored-fields HTTP/1.1\r\nHost: localhost\r\n\r\n"));
  // No early return from here until the log is closed.
  auto doc = json::Parse(table);
  EXPECT_TRUE(doc.has_value()) << table;
  if (doc.has_value()) {
    const json::Value data = In(doc->root(), {"data"});
    EXPECT_EQ(data.size(), 1U);
    if (data.size() == 1) {
      EXPECT_EQ(In(data.at(0), {"name"}).string(), "frobnicate");
      EXPECT_EQ(In(data.at(0), {"count"}).int64(), 2);
    }
  }
  EXPECT_THAT(Exchange("POST /llmp/v1/ignored-fields HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Length: 0\r\n\r\n"),
              StartsWith("HTTP/1.1 405 "));
  Stop();
  (void)std::fflush(log);
  EXPECT_EQ(std::fseek(log, 0, SEEK_SET), 0);
  std::string text;
  std::array<char, 4096> buf{};
  for (std::size_t n = 0; (n = std::fread(buf.data(), 1, buf.size(), log)) > 0;) {
    text.append(buf.data(), n);
  }
  (void)std::fclose(log);
  const std::string line = "an unknown request field is ignored: frobnicate";
  EXPECT_NE(text.find(line), std::string::npos) << text;
  EXPECT_EQ(text.find(line), text.rfind(line));
  EXPECT_THAT(text, Not(HasSubstr("secret-value")));
}

TEST_F(ServerTest, MemoryReleaseEndpoint) {
  // GET is refused with 405 Method Not Allowed and Allow: POST header.
  const std::string get =
      Exchange("GET /llmp/v1/memory/release HTTP/1.1\r\nHost: localhost\r\n\r\n");
  EXPECT_THAT(get, StartsWith("HTTP/1.1 405 "));
  EXPECT_THAT(get, HasSubstr("Allow: POST"));

  // Loopback POST succeeds and calls backend with reason "http".
  const std::string post = Exchange(
      "POST /llmp/v1/memory/release HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
  EXPECT_THAT(post, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(backend_.last_release_reason, "http");
  auto doc = json::Parse(BodyOf(post));
  ASSERT_TRUE(doc.has_value()) << post;
  EXPECT_EQ(In(doc->root(), {"evicted_model"}).string(), "alpha");
  // Every model that went out (co-resident placements, M6 P4).
  ASSERT_EQ(In(doc->root(), {"evicted_models"}).size(), 2U);
  EXPECT_EQ(In(doc->root(), {"evicted_models"}).at(0).string(), "alpha");
  EXPECT_EQ(In(doc->root(), {"evicted_models"}).at(1).string(), "beta");
  EXPECT_EQ(In(doc->root(), {"spilled_bytes"}).int64(), 1048576);
  EXPECT_EQ(In(doc->root(), {"reclaimed_bytes"}).int64(), 2097152);
  EXPECT_EQ(In(doc->root(), {"released_backings"}).int64(), 8);

  // Quotes and control characters in evicted_model are JSON-escaped.
  backend_.release_evicted_model = "alpha\"\\beta\n";
  const std::string escaped_post = Exchange(
      "POST /llmp/v1/memory/release HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
  EXPECT_THAT(escaped_post, StartsWith("HTTP/1.1 200 OK\r\n"));
  auto escaped_doc = json::Parse(BodyOf(escaped_post));
  ASSERT_TRUE(escaped_doc.has_value()) << escaped_post;
  EXPECT_EQ(In(escaped_doc->root(), {"evicted_model"}).string(), "alpha\"\\beta\n");
  EXPECT_EQ(In(escaped_doc->root(), {"evicted_models"}).at(0).string(), "alpha\"\\beta\n");
  backend_.release_evicted_model = "alpha";

  // When backend returns error (e.g. busy with requests), 409 is returned.
  backend_.fail_release_working_set.store(true);
  const std::string busy = Exchange(
      "POST /llmp/v1/memory/release HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
  EXPECT_THAT(busy, StartsWith("HTTP/1.1 409 "));
  EXPECT_THAT(busy, HasSubstr("conflict_error"));
  EXPECT_THAT(busy, HasSubstr("busy"));

  // Any other failure is the runtime's own: a 500, never a conflict.
  backend_.release_failure = "evicting alpha: the provider refused an unmap";
  const std::string failed = Exchange(
      "POST /llmp/v1/memory/release HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
  EXPECT_THAT(failed, StartsWith("HTTP/1.1 500 "));
  EXPECT_THAT(failed, HasSubstr("release_failed"));
  EXPECT_THAT(failed, HasSubstr("refused an unmap"));
  backend_.release_failure = "busy";

  // While a request runs, a release is not refused: it waits for the
  // driver's next idle point, then answers (two together, with one report).
  backend_.fail_release_working_set.store(false);
  backend_.release.store(false);
  const int fd = Connect(Post(Chat("block")));
  WaitStarted();
  constexpr std::string_view kRelease =
      "POST /llmp/v1/memory/release HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n";
  const int waiting = Connect(kRelease);
  const int also = Connect(kRelease);
  std::array<pollfd, 2> unanswered{{{.fd = waiting, .events = POLLIN, .revents = 0},
                                    {.fd = also, .events = POLLIN, .revents = 0}}};
  EXPECT_EQ(::poll(unanswered.data(), unanswered.size(), 200), 0);
  std::atomic<unsigned> releases{0};
  backend_.on_release = [&] { ++releases; };
  backend_.release.store(true);
  std::string ignored;
  EXPECT_THAT(ReadResponse(fd, ignored), StartsWith("HTTP/1.1 200 "));
  for (const int answered : {waiting, also}) {
    ignored.clear();
    const std::string released = ReadResponse(answered, ignored);
    EXPECT_THAT(released, StartsWith("HTTP/1.1 200 OK\r\n"));
    EXPECT_THAT(released, HasSubstr(R"("released_backings":8)"));
    (void)::close(answered);
  }
  EXPECT_EQ(releases.load(), 1U);
  backend_.on_release = nullptr;
  (void)::close(fd);
}

// A release that arrives while a cohort runs holds nothing back (the
// starvation bound comes first): a later request still joins the cohort, and
// the release runs where the cohort ends with nothing left to start.
TEST_F(ServerTest, AReleaseWaitsForTheCohortWhichKeepsAdmitting) {
  StartCooperative();
  cooperative_->pause_units.store(true);
  std::atomic<unsigned> started_at_release{99};
  backend_.on_release = [&] { started_at_release.store(cooperative_->started.load()); };
  const int first = Connect(Post(Chat("a", R"(,"max_tokens":3)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  const int release = Connect(
      "POST /llmp/v1/memory/release HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
  const int second = Connect(Post(Chat("b", R"(,"max_tokens":3)")));
  pollfd unanswered{.fd = release, .events = POLLIN, .revents = 0};
  EXPECT_EQ(::poll(&unanswered, 1, 200), 0);  // the cohort's unit still runs
  cooperative_->release.store(true);
  std::string pending;
  for (const int fd : {first, second}) {
    pending.clear();
    EXPECT_THAT(ReadResponse(fd, pending), StartsWith("HTTP/1.1 200 "));
    (void)::close(fd);
  }
  pending.clear();
  EXPECT_THAT(ReadResponse(release, pending), StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(started_at_release.load(), 2U);
  EXPECT_EQ(cooperative_->peak.load(), 2U);  // the second joined the first's cohort
  (void)::close(release);
  backend_.on_release = nullptr;
}

// A release waits at most for the running turn's end: there, its members
// still running, it is answered 409 and they go on, never paused or
// cancelled for it.
TEST_F(ServerTest, AReleaseIsAnsweredBusyAtTheTurnsEndWhileTheCohortGoesOn) {
  api::ServerOptions options;
  options.switching.quantum = std::chrono::milliseconds(50);
  StartCooperative(options);
  std::atomic<unsigned> asked{0};
  backend_.on_release = [&] { ++asked; };
  const int first = Connect(Post(Chat("long", R"(,"max_tokens":300)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  const int release = Connect(
      "POST /llmp/v1/memory/release HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
  std::string pending;
  const std::string busy = ReadResponse(release, pending);
  EXPECT_THAT(busy, StartsWith("HTTP/1.1 409 "));
  EXPECT_THAT(busy, HasSubstr("busy"));
  EXPECT_EQ(cooperative_->retired.load(), 0U);  // answered while the request still ran
  pending.clear();
  EXPECT_THAT(ReadResponse(first, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":300)")));
  EXPECT_EQ(asked.load(), 0U);
  EXPECT_EQ(cooperative_->yielded.load(), 0U);
  EXPECT_EQ(cooperative_->cancelled.load(), 0U);
  (void)::close(release);
  (void)::close(first);
  backend_.on_release = nullptr;
}

// Nor does a release suspend model rotation: another model's request still
// runs at the turn's end, the paused member resuming after it, and the
// release is answered 409 there.
TEST_F(ServerTest, AReleaseDoesNotSuspendModelRotation) {
  api::ServerOptions options;
  options.switching.quantum = std::chrono::milliseconds(50);
  StartCooperative(options);
  std::atomic<unsigned> asked{0};
  backend_.on_release = [&] { ++asked; };
  const int first = Connect(Post(Chat("long", R"(,"max_tokens":80)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  const int release = Connect(
      "POST /llmp/v1/memory/release HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
  EXPECT_THAT(Exchange(Post(Chat("substitute", "", "tiny"))),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr("substitute")));
  std::string pending;
  EXPECT_THAT(ReadResponse(release, pending), StartsWith("HTTP/1.1 409 "));
  pending.clear();
  EXPECT_THAT(ReadResponse(first, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":80)")));
  EXPECT_EQ(cooperative_->yielded.load(), 1U);
  EXPECT_EQ(cooperative_->resumed.load(), 1U);
  EXPECT_EQ(asked.load(), 0U);
  (void)::close(release);
  (void)::close(first);
  backend_.on_release = nullptr;
}

// Where the running work ends with a queued request that would start, the
// release is answered 409 without being run: queued work is not held back
// for it.
TEST_F(ServerTest, AReleaseWithQueuedWorkAtTheEndIsBusy) {
  std::atomic<unsigned> asked{0};
  backend_.on_release = [&] { ++asked; };
  backend_.release.store(false);
  const int running = Connect(Post(Chat("block")));
  WaitStarted();
  const int release = Connect(
      "POST /llmp/v1/memory/release HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
  const int queued = Connect(Post(Chat("after")));
  pollfd unanswered{.fd = release, .events = POLLIN, .revents = 0};
  EXPECT_EQ(::poll(&unanswered, 1, 200), 0);  // the running request goes on
  backend_.release.store(true);
  std::string pending;
  EXPECT_THAT(ReadResponse(release, pending), StartsWith("HTTP/1.1 409 "));
  for (const int fd : {running, queued}) {
    pending.clear();
    EXPECT_THAT(ReadResponse(fd, pending), StartsWith("HTTP/1.1 200 "));
    (void)::close(fd);
  }
  EXPECT_EQ(asked.load(), 0U);
  (void)::close(release);
  backend_.on_release = nullptr;
}

// A release whose client left before the cohort's end is answered to no
// one: it never runs (and, as any release, held no request back).
TEST_F(ServerTest, AReleaseWhoseClientLeftNeverRuns) {
  StartCooperative();
  cooperative_->pause_units.store(true);
  std::atomic<unsigned> asked{0};
  backend_.on_release = [&] { ++asked; };
  const int first = Connect(Post(Chat("a", R"(,"max_tokens":20)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  const int release = Connect(
      "POST /llmp/v1/memory/release HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  (void)::close(release);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  const int second = Connect(Post(Chat("b", R"(,"max_tokens":3)")));
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  cooperative_->release.store(true);
  std::string answer;
  for (const int fd : {first, second}) {
    answer.clear();
    EXPECT_THAT(ReadResponse(fd, answer), StartsWith("HTTP/1.1 200 "));
    (void)::close(fd);
  }
  EXPECT_EQ(cooperative_->peak.load(), 2U);  // the second joined the first's cohort
  EXPECT_EQ(asked.load(), 0U);
  backend_.on_release = nullptr;
}

// The node's other names, as the resolution gives them (the tailnet's
// here), pass the Host and Origin guards; others do not.
TEST_F(ServerTest, AcceptsTheNodesNames) {
  Stop();
  api::ServerOptions options;
  options.hosts.AddName("spark-b.coati-puffin.ts.net");
  options.hosts.AddName("spark-b");
  std::array<std::uint8_t, 16> tailnet{100, 114, 118, 63};
  options.hosts.AddAddress(false, tailnet);
  Start(options);
  const auto get = [&](std::string_view host, std::string_view extra = "") {
    return Exchange(std::format("GET /v1/models HTTP/1.1\r\nHost: {}\r\n{}\r\n", host, extra));
  };
  for (const std::string_view ok :
       {"spark-b.coati-puffin.ts.net:8114", "SPARK-B", "100.114.118.63:8114", "localhost"}) {
    EXPECT_THAT(get(ok), StartsWith("HTTP/1.1 200 ")) << ok;
  }
  for (const std::string_view bad : {"evil.coati-puffin.ts.net", "spark-b.coati-puffin.ts.net.",
                                     "100.114.118.64", "[fd7a:115c:a1e0::1]"}) {
    EXPECT_THAT(get(bad), StartsWith("HTTP/1.1 403 ")) << bad;
  }
  EXPECT_THAT(
      get("spark-b", std::format("Origin: http://spark-b.coati-puffin.ts.net:{}\r\n", port_)),
      StartsWith("HTTP/1.1 200 "));
  EXPECT_THAT(get("spark-b", "Origin: http://spark-b.coati-puffin.ts.net:3000\r\n"),
              StartsWith("HTTP/1.1 403 "));
  EXPECT_THAT(get("spark-b", std::format("Origin: http://evil.example:{}\r\n", port_)),
              StartsWith("HTTP/1.1 403 "));
  // A bare scheme once aborted the process; it is a 403, and the route
  // goes on serving.
  for (const std::string_view origin : {"http", "https", "null"}) {
    EXPECT_THAT(get("localhost", std::format("Origin: {}\r\n", origin)),
                StartsWith("HTTP/1.1 403 "))
        << origin;
  }
  EXPECT_THAT(get("localhost"), StartsWith("HTTP/1.1 200 "));
}

TEST_F(ServerTest, AFailureAfterTheHeadersEndsTheStreamWithoutDone) {
  const std::string response = Exchange(Post(Chat("late", R"(,"stream":true)")));
  EXPECT_THAT(response, StartsWith("HTTP/1.1 200 OK"));
  EXPECT_THAT(response, HasSubstr(R"(data: {"error":{"message":"failed")"));
  EXPECT_THAT(response, Not(HasSubstr("[DONE]")));
  EXPECT_THAT(Exchange(Post(Chat("late"))), StartsWith("HTTP/1.1 500 "));
}

TEST_F(ServerTest, AClientThatLeavesCancelsItsGeneration) {
  backend_.release.store(false);
  const int fd = Connect(Post(Chat("block")));
  WaitStarted();
  (void)::close(fd);
  for (int i = 0; i < 400 && !backend_.cancelled.load(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_TRUE(backend_.cancelled.load());
  // The server goes on serving.
  EXPECT_THAT(Exchange(Post(Chat("after"))), StartsWith("HTTP/1.1 200 OK"));
  // A client leaving is not the backend stalling (the watchdog, watchdog.h).
  EXPECT_TRUE(BackendHealth().healthy);
  EXPECT_EQ(BackendHealth().stalls, 0U);
}

// A connection kept alive after its request keeps none of the request's
// or the response's bytes allocated: the accounting sees a body arrive,
// and then nothing large on connections that sit idle.
TEST_F(ServerTest, IdleConnectionsKeepNoLargeBuffers) {
  const std::string text(std::size_t{900} << 10U, 'a');  // a bounded message
  const std::string whole = Post(Chat(text));
  if (!server_.has_value()) {
    ADD_FAILURE() << "no server";
    return;
  }
  const api::Server& server = *server_;
  const auto wait_for = [&](const auto& done) {
    for (int i = 0; i < 400 && !done(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return done();
  };
  // Half a body: the buffer it arrives in grows with it (never past the
  // whole), held, counted and charged to the request memory.
  const int first = Connect(std::string_view(whole).substr(0, whole.size() / 2));
  EXPECT_TRUE(wait_for([&] {
    return server.held_bytes() >= whole.size() / 2 && server.response_bytes() >= whole.size() / 2;
  })) << server.held_bytes();
  EXPECT_LE(server.response_bytes(), whole.size());
  EXPECT_TRUE(
      llmp::runtime::http::WriteAll(first, std::string_view(whole).substr(whole.size() / 2)));
  std::vector<int> kept{first};
  for (int i = 0; i < 8; ++i) {
    if (i > 0) {
      kept.push_back(Connect(whole));
    }
    std::string pending;
    const std::string response = ReadResponse(kept.back(), pending);
    EXPECT_THAT(response,
                AllOf(StartsWith("HTTP/1.1 200 OK"), HasSubstr("Connection: keep-alive")));
    EXPECT_GT(response.size(), text.size());  // the answer echoes it
  }
  // Nine requests of about 1 MiB each, answered at about 1 MiB each: the
  // connections, all still open, hold at most a small buffer each way.
  const std::size_t bound = kept.size() * 2 * api::kKeptBufferBytes;
  EXPECT_TRUE(wait_for([&] { return server.held_bytes() <= bound; })) << server.held_bytes();
  // Each still serves.
  EXPECT_TRUE(
      llmp::runtime::http::WriteAll(kept[3], "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"));
  std::string pending;
  EXPECT_THAT(ReadResponse(kept[3], pending), StartsWith("HTTP/1.1 200 "));
  for (const int fd : kept) {
    (void)::close(fd);
  }
}

// A client that shuts its sending side after a whole request still gets
// its response (after an interim 102 when it half-closed first, and only
// when not streaming), then the connection closes; the generation is not
// cancelled. A shutdown before the request is whole is a disconnect: no
// response.
TEST_F(ServerTest, AHalfClosedClientGetsItsResponse) {
  constexpr std::string_view kInterim = "HTTP/1.1 102 Processing\r\n\r\n";
  const auto half = [&](const std::string& bytes, bool strip = true) {
    const int fd = Connect(bytes);
    EXPECT_EQ(::shutdown(fd, SHUT_WR), 0);
    std::string all;
    while (Recv(fd, all)) {
    }
    // The server closed the connection (nothing more can arrive), rather
    // than the receive timing out on a connection it kept open.
    char byte = 0;
    const ssize_t last = ::recv(fd, &byte, 1, MSG_DONTWAIT);
    EXPECT_FALSE(last < 0 && errno == EAGAIN) << "the connection was kept open after a half-close";
    (void)::close(fd);
    if (strip && all.starts_with(kInterim)) {
      all.erase(0, kInterim.size());  // sent when the shutdown was seen first
    }
    return all;
  };
  // The reviewer's case: a whole POST, then SHUT_WR, then read. The server
  // learns of the shutdown only when its I/O thread sees it, which may come
  // after the backend made the response (a race the client starts): then
  // no interim response came and the head says keep-alive, true when it
  // was made. Seen first, the interim response comes and the head says
  // close. Either way the response is whole and the connection then closes
  // (`half` reads to the end), since nothing more can arrive.
  const std::string raw = half(Post(Chat("Hello world")), false);
  const bool seen_first = raw.starts_with(kInterim);
  const std::string plain = seen_first ? raw.substr(kInterim.size()) : raw;
  EXPECT_THAT(plain,
              AllOf(StartsWith("HTTP/1.1 200 OK\r\n"),
                    HasSubstr(seen_first ? "Connection: close\r\n" : "Connection: keep-alive\r\n"),
                    HasSubstr(R"("content":"Hello world")")));
  // A stream is never sent a 1xx: its probe is its own start.
  const std::string streamed = half(Post(Chat("Hello world", R"(,"stream":true)")), false);
  EXPECT_THAT(streamed, AllOf(StartsWith("HTTP/1.1 200 OK\r\n"), HasSubstr(R"("content":"Hello")"),
                              HasSubstr("data: [DONE]\n\n")));
  EXPECT_TRUE(streamed.ends_with("0\r\n\r\n")) << streamed;
  EXPECT_THAT(half("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 200 OK\r\n"));
  // Before the request is whole: nobody to answer.
  EXPECT_EQ(half("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
                 "application/json\r\nContent-Length: 50\r\n\r\n{"),
            "");
  EXPECT_EQ(half("GET /v1/models HTTP/1.1\r\nHost: loc"), "");
  // A generation under way when the client half-closes: the interim
  // response comes at once, the generation goes on, the answer follows.
  backend_.release.store(false);
  const int fd = Connect(Post(Chat("block")));
  WaitStarted();
  ASSERT_EQ(::shutdown(fd, SHUT_WR), 0);
  std::string got;
  EXPECT_THAT(ReadUntil(fd, got, "\r\n\r\n"), StartsWith(kInterim));
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_FALSE(backend_.cancelled.load());
  backend_.release.store(true);
  while (Recv(fd, got)) {
  }
  (void)::close(fd);
  EXPECT_FALSE(backend_.cancelled.load());
  EXPECT_THAT(got.substr(std::min(got.size(), kInterim.size())),
              AllOf(StartsWith("HTTP/1.1 200 OK\r\n"), HasSubstr("Connection: close\r\n"),
                    HasSubstr(R"("content":"block")")));
}

// Bodies at the off-thread threshold and above can half-close before the
// parser returns. Stream preference is published only after route validation;
// an interim probe while parsing must not commit a successful SSE response.
TEST_F(ServerTest, LargeHalfClosedStreamsValidateBeforeSendingTheirStart) {
  constexpr std::string_view kInterim = "HTTP/1.1 102 Processing\r\n\r\n";
  for (const bool literal : {false, true}) {
    for (const auto model : {"alpha", "missing", "tiny"}) {
      SCOPED_TRACE(std::format("literal={} model={}", literal, model));
      const std::string content(100 * 1024, 'v');
      const std::string body =
          literal ? std::format(R"({{"model":"{}","prompt":"{}","stream":true}})", model, content)
                  : Chat(content, R"(,"stream":true)", model);
      const int fd = Connect(literal ? Literal(body) : Post(body));
      ASSERT_EQ(::shutdown(fd, SHUT_WR), 0);
      std::string response;
      while (Recv(fd, response)) {
      }
      (void)::close(fd);
      if (response.starts_with(kInterim)) response.erase(0, kInterim.size());
      if (std::string_view(model) == "alpha") {
        EXPECT_THAT(response, AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("model":"alpha")"),
                                    HasSubstr("data: [DONE]")));
        EXPECT_THAT(response, ::testing::Not(HasSubstr(R"("model":"")")));
      } else {
        EXPECT_THAT(response, StartsWith(std::string_view(model) == "missing" ? "HTTP/1.1 404 "
                                                                              : "HTTP/1.1 400 "));
        EXPECT_THAT(response, ::testing::Not(HasSubstr("text/event-stream")));
      }
    }
  }
}

// A client that closes entirely while a stream waits for its first token
// is told apart from a half-close by the probe, and its generation ends.
TEST_F(ServerTest, AStreamsClientThatLeavesCancelsItsGeneration) {
  backend_.release.store(false);
  const int fd = Connect(Post(Chat("block", R"(,"stream":true)")));
  WaitStarted();
  std::string head;
  EXPECT_THAT(ReadUntil(fd, head, "\n\n"), StartsWith("HTTP/1.1 200 OK"));  // admitted
  (void)::close(fd);
  for (int i = 0; i < 400 && !backend_.cancelled.load(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_TRUE(backend_.cancelled.load());
  EXPECT_THAT(Exchange(Post(Chat("after"))), StartsWith("HTTP/1.1 200 OK"));
  EXPECT_TRUE(BackendHealth().healthy);
  EXPECT_EQ(BackendHealth().stalls, 0U);
}

// A queued stream whose client half-closes starts at once (headers and
// role chunk, no 1xx, well before `keepalive`) and is answered after its
// turn. A queued request whose client closes entirely leaves the queue
// (the probe draws a reset), streaming or not: its place is free.
TEST_F(ServerTest, QueuedRequestsTellAHalfCloseFromALeave) {
  Stop();
  backend_.release.store(false);
  api::ServerOptions options;
  options.max_queued = 1;
  options.keepalive = std::chrono::seconds(30);
  Start(options);
  const int running = Connect(Post(Chat("block")));
  WaitStarted();
  const int waiting = Connect(Post(Chat("second", R"(,"stream":true)")));
  std::this_thread::sleep_for(std::chrono::milliseconds(100));  // the I/O thread queues it
  ASSERT_EQ(::shutdown(waiting, SHUT_WR), 0);
  std::string early;
  EXPECT_THAT(ReadUntil(waiting, early, "\n\n"),
              AllOf(StartsWith("HTTP/1.1 200 OK\r\n"), HasSubstr("Connection: close\r\n"),
                    HasSubstr(R"("delta":{"role":"assistant","content":""})")));
  backend_.release.store(true);
  std::string pending;
  EXPECT_THAT(ReadResponse(running, pending), StartsWith("HTTP/1.1 200 OK"));
  EXPECT_THAT(ReadUntil(waiting, early, "data: [DONE]\n\n"), HasSubstr(R"("content":"ond")"));
  (void)::close(running);
  (void)::close(waiting);

  for (const bool stream : {true, false}) {
    backend_.release.store(false);
    backend_.started.store(false);
    const int busy = Connect(Post(Chat("block")));
    WaitStarted();
    const int leaving =
        Connect(Post(Chat("second", stream ? R"(,"stream":true)" : std::string_view{})));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    (void)::close(leaving);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    // The queue's one place is free again.
    const int next = Connect(Post(Chat("third")));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    backend_.release.store(true);
    std::string a;
    std::string b;
    EXPECT_THAT(ReadResponse(busy, a), StartsWith("HTTP/1.1 200 OK")) << stream;
    EXPECT_THAT(ReadResponse(next, b), AllOf(StartsWith("HTTP/1.1 200 OK"), HasSubstr("third")))
        << stream;
    (void)::close(busy);
    (void)::close(next);
  }
}

// A request that makes progress runs as long as it needs: here 1.5 s,
// 7.5 times the stall time (as 15 minutes would be to the default's 120 s,
// past the old fixed 600 s deadline), streaming or not; and one unit that
// declares its size (a 100-row chunk: 1 s at the floor, allowed 3.2 s) is
// not cut short by the stall time alone.
TEST_F(ServerTest, AProgressingRequestOutlivesTheStallTime) {
  Stop();
  api::ServerOptions options;
  options.stall = std::chrono::milliseconds(200);
  Start(options);
  const auto started = std::chrono::steady_clock::now();
  const std::string plain = Exchange(Post(Chat("slow")));
  EXPECT_GE(std::chrono::steady_clock::now() - started, std::chrono::milliseconds(1500));
  EXPECT_THAT(plain, AllOf(StartsWith("HTTP/1.1 200 OK"), HasSubstr(R"("content":"slow")")));
  const std::string streamed = Exchange(Post(Chat("slow", R"(,"stream":true)")));
  EXPECT_THAT(streamed, AllOf(StartsWith("HTTP/1.1 200 OK"), HasSubstr("data: [DONE]")));
  EXPECT_THAT(Exchange(Post(Chat("wide"))),
              AllOf(StartsWith("HTTP/1.1 200 OK"), HasSubstr(R"("content":"wide")")));
  const llmp::runtime::Health health = BackendHealth();
  EXPECT_TRUE(health.healthy);
  EXPECT_EQ(health.stalls, 0U);
  EXPECT_FALSE(backend_.cancelled.load());
}

// By default a stall is reported, not acted on (D-102): the backend is
// unhealthy (the log, health, on_health) until it moves again, while the
// hung request, what is queued and what arrives all go on and are served
// once it does.
TEST_F(ServerTest, AStallIsReportedWithoutFailingRequests) {
  Stop();
  backend_.release.store(false);
  api::ServerOptions options;
  options.stall = std::chrono::milliseconds(300);
  struct Reports {
    std::atomic<int> unhealthy{0};
    std::atomic<int> healthy{0};
  };
  const auto reports = std::make_shared<Reports>();
  options.on_health = [reports](const llmp::runtime::Health& health) {
    (health.healthy ? reports->healthy : reports->unhealthy).fetch_add(1);
  };
  Start(options);
  const int hung = Connect(Post(Chat("hang")));
  WaitStarted();
  ASSERT_TRUE(WaitFor([&] { return !BackendHealth().healthy; }));
  EXPECT_EQ(BackendHealth().stalls, 1U);
  EXPECT_EQ(reports->unhealthy.load(), 1);
  // Arriving while it is unhealthy: queued, not refused.
  const int queued = Connect(Post(Chat("queued")));
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  EXPECT_FALSE(backend_.cancelled.load());  // the hung request was not ended
  backend_.release.store(true);
  std::string a;
  std::string b;
  EXPECT_THAT(ReadResponse(hung, a), AllOf(StartsWith("HTTP/1.1 200 OK"), HasSubstr("hang")));
  EXPECT_THAT(ReadResponse(queued, b), AllOf(StartsWith("HTTP/1.1 200 OK"), HasSubstr("queued")));
  EXPECT_FALSE(backend_.cancelled.load());
  ASSERT_TRUE(WaitFor([&] { return BackendHealth().healthy; }));
  EXPECT_GE(reports->healthy.load(), 1);
  (void)::close(hung);
  (void)::close(queued);
  Stop();  // before `reports`' last user goes
}

// D-145: /healthz is liveness (the I/O thread answers, even with the driver
// hung) and /readyz is readiness (503 while models are pending registration
// or the backend is stalled). While the backend hangs, both still answer.
TEST_F(ServerTest, ProbesAnswerWhileTheDriverHangsAndReportStalls) {
  Stop();
  backend_.release.store(false);
  api::ServerOptions options;
  options.stall = std::chrono::milliseconds(300);
  Start(options);
  const std::string ready = Exchange("GET /readyz HTTP/1.1\r\nHost: localhost\r\n\r\n");
  EXPECT_THAT(ready, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(BodyOf(ready), R"({"status":"ok"})");
  const int hung = Connect(Post(Chat("hang")));
  WaitStarted();
  // Busy but not yet stalled: alive and ready.
  EXPECT_THAT(Exchange("GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 200 OK\r\n"));
  ASSERT_TRUE(WaitFor([&] { return !BackendHealth().healthy; }));
  const std::string live = Exchange("GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n");
  EXPECT_THAT(live, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(BodyOf(live), R"({"status":"ok"})");
  const std::string stalled = Exchange("GET /readyz HTTP/1.1\r\nHost: localhost\r\n\r\n");
  EXPECT_THAT(stalled, StartsWith("HTTP/1.1 503 "));
  EXPECT_EQ(BodyOf(stalled), R"({"status":"not_ready","reason":"stalled"})");
  backend_.release.store(true);
  std::string a;
  EXPECT_THAT(ReadResponse(hung, a), StartsWith("HTTP/1.1 200 OK"));
  ASSERT_TRUE(WaitFor([&] { return BackendHealth().healthy; }));
  EXPECT_THAT(Exchange("GET /readyz HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 200 OK\r\n"));
  (void)::close(hung);
}

// With [client] stall_action = "fail" (stall_fails), a backend that makes
// no progress for the stall time trips the watchdog while it is still
// hung: the request ends (a 504 before the headers, an in-stream error
// after, without [DONE]), what is queued and what arrives gets a 503, and
// the backend is unhealthy until the unit it hung in returns; its
// generation then ends at that step, as a client's leaving ends it, and
// the service serves on.
TEST_F(ServerTest, AStalledBackendTripsTheWatchdog) {
  Stop();
  backend_.release.store(false);
  api::ServerOptions options;
  options.stall = std::chrono::milliseconds(500);
  options.stall_fails = true;
  struct Reports {
    std::atomic<int> unhealthy{0};
    std::atomic<int> healthy{0};
  };
  const auto reports = std::make_shared<Reports>();
  options.on_health = [reports](const llmp::runtime::Health& health) {
    (health.healthy ? reports->healthy : reports->unhealthy).fetch_add(1);
  };
  Start(options);
  const auto started = std::chrono::steady_clock::now();
  const int hung = Connect(Post(Chat("hang")));
  WaitStarted();
  const int queued = Connect(Post(Chat("queued")));
  std::string a;
  std::string b;
  EXPECT_THAT(ReadResponse(hung, a),
              AllOf(StartsWith("HTTP/1.1 504 "), HasSubstr("backend_stalled")));
  EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::seconds(10));
  EXPECT_THAT(ReadResponse(queued, b),
              AllOf(StartsWith("HTTP/1.1 503 "), HasSubstr("Retry-After: 10\r\n"),
                    HasSubstr("backend_unresponsive")));
  const llmp::runtime::Health health = BackendHealth();
  EXPECT_FALSE(health.healthy);
  EXPECT_EQ(health.stalls, 1U);
  EXPECT_EQ(health.phase, llmp::runtime::Phase::kStarting);  // where it hung
  EXPECT_EQ(reports->unhealthy.load(), 1);
  EXPECT_THAT(Exchange(Post(Chat("refused"))),
              AllOf(StartsWith("HTTP/1.1 503 "), HasSubstr("backend_unresponsive")));
  // A continuation close (D-148) is refused alike, never left waiting.
  EXPECT_THAT(Exchange(PostPath("/llmp/v1/continuations/close", R"({"handle":"00"})")),
              AllOf(StartsWith("HTTP/1.1 503 "), HasSubstr("backend_unresponsive")));
  EXPECT_FALSE(backend_.cancelled.load());  // still hung

  const auto recover = [&] {
    backend_.release.store(true);
    for (int i = 0; i < 2000 && !(backend_.cancelled.load() && BackendHealth().healthy); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_TRUE(backend_.cancelled.load());  // ended at its next step
    EXPECT_TRUE(BackendHealth().healthy);
  };
  recover();
  EXPECT_GE(reports->healthy.load(), 1);
  EXPECT_THAT(Exchange(Post(Chat("after"))), StartsWith("HTTP/1.1 200 OK"));

  // A stream that stalls after its headers ends with an in-stream error.
  backend_.started.store(false);
  backend_.release.store(false);
  backend_.cancelled.store(false);
  const int streamed = Connect(Post(Chat("hang", R"(,"stream":true)")));
  WaitStarted();
  std::string s;
  const std::string heard = ReadResponse(streamed, s);
  EXPECT_THAT(heard, AllOf(StartsWith("HTTP/1.1 200 OK"),
                           HasSubstr(R"("delta":{"role":"assistant","content":""})"),
                           HasSubstr(R"(data: {"error":)"), HasSubstr("backend_stalled"),
                           Not(HasSubstr("[DONE]"))));
  EXPECT_EQ(BackendHealth().stalls, 2U);
  recover();
  EXPECT_THAT(Exchange(Post(Chat("again"))), StartsWith("HTTP/1.1 200 OK"));
  for (const int fd : {hung, queued, streamed}) {
    (void)::close(fd);
  }
  Stop();  // before `reports`' last user goes
}

// By default no request has a deadline (D-102): a non-streaming request
// whose work would have had a 0.53 s scaled deadline runs its 1.5 s to the
// end, as does a stream.
TEST_F(ServerTest, NoRequestHasADeadlineByDefault) {
  Stop();
  backend_.release.store(false);
  backend_.admission.max_tokens = 100;
  backend_.admission.floors = {.prefill = 1000, .decode = 1000};
  api::ServerOptions options;
  options.stall = std::chrono::milliseconds(200);
  Start(options);
  const int fd = Connect(Post(Chat("block")));
  WaitStarted();
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));
  backend_.release.store(true);
  std::string pending;
  EXPECT_THAT(ReadResponse(fd, pending),
              AllOf(StartsWith("HTTP/1.1 200 OK"), HasSubstr(R"("content":"block")")));
  EXPECT_FALSE(backend_.cancelled.load());
  (void)::close(fd);
}

// With [client] deadline_cap_seconds set, a non-streaming request's
// deadline is its work at the model's floors (watchdog.h ScaledDeadline),
// at most the cap; a stream has none and runs past it while it makes
// progress.
TEST_F(ServerTest, OnlyANonStreamingRequestHasAConfiguredDeadline) {
  Stop();
  backend_.release.store(false);
  // 10 prompt tokens and 100 to generate at 1,000 tokens a second: 0.11 s,
  // three times over, plus the stall time: 0.53 s.
  backend_.admission.max_tokens = 100;
  backend_.admission.floors = {.prefill = 1000, .decode = 1000};
  api::ServerOptions options;
  options.stall = std::chrono::milliseconds(200);
  options.deadline_cap = std::chrono::hours(4);
  Start(options);
  auto started = std::chrono::steady_clock::now();
  const std::string scaled = Exchange(Post(Chat("block")));
  auto took = std::chrono::steady_clock::now() - started;
  EXPECT_THAT(scaled, AllOf(StartsWith("HTTP/1.1 504 "), HasSubstr("deadline")));
  EXPECT_GE(took, std::chrono::milliseconds(530));
  EXPECT_LT(took, std::chrono::seconds(5));
  EXPECT_TRUE(backend_.cancelled.load());
  EXPECT_TRUE(BackendHealth().healthy);  // a deadline is not a stall

  // The same work as a stream runs until it is done, well past that.
  backend_.started.store(false);
  backend_.cancelled.store(false);
  const int fd = Connect(Post(Chat("block", R"(,"stream":true)")));
  WaitStarted();
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));
  backend_.release.store(true);
  std::string pending;
  EXPECT_THAT(ReadUntil(fd, pending, "data: [DONE]\n\n"),
              AllOf(StartsWith("HTTP/1.1 200 OK"), HasSubstr("data: [DONE]")));
  EXPECT_FALSE(backend_.cancelled.load());
  (void)::close(fd);

  // The cap bounds the scaled deadline.
  Stop();
  backend_.started.store(false);
  backend_.release.store(false);
  backend_.cancelled.store(false);
  backend_.admission.max_tokens = 1000;
  backend_.admission.floors = {};
  options.stall = std::chrono::seconds(10);
  options.deadline_cap = std::chrono::milliseconds(300);
  Start(options);
  started = std::chrono::steady_clock::now();
  EXPECT_THAT(Exchange(Post(Chat("block"))), StartsWith("HTTP/1.1 504 "));
  took = std::chrono::steady_clock::now() - started;
  EXPECT_GE(took, std::chrono::milliseconds(300));
  EXPECT_LT(took, std::chrono::seconds(5));
  EXPECT_TRUE(backend_.cancelled.load());
  EXPECT_THAT(Exchange(Post(Chat("after"))), StartsWith("HTTP/1.1 200 OK"));
}

TEST_F(ServerTest, StoppingEndsARunningRequest) {
  backend_.release.store(false);
  const int fd = Connect(Post(Chat("block")));
  WaitStarted();
  const int queued = Connect(Post(Chat("queued")));
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  const std::uint64_t one = 1;
  (void)!::write(wake_, &one, sizeof one);
  std::string a;
  std::string b;
  EXPECT_THAT(ReadResponse(fd, a),
              AllOf(StartsWith("HTTP/1.1 503 "), HasSubstr("Connection: close\r\n")));
  EXPECT_THAT(ReadResponse(queued, b),
              AllOf(StartsWith("HTTP/1.1 503 "), HasSubstr("Retry-After: 10\r\n")));
  thread_.join();
  (void)::close(wake_);
  (void)::close(fd);
  (void)::close(queued);
  EXPECT_TRUE(result_.has_value());
}

TEST_F(ServerTest, CooperativeRequestsJoinAnExistingDecodeAndStayBounded) {
  StartCooperative();
  // A model of six request slots: more than four run at once, never more
  // than six.
  cooperative_->capacity.store(6);
  cooperative_->pause_units.store(true);
  const int first = Connect(Post(Chat("long", R"(,"max_tokens":12)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  std::array<int, 7> later{};
  for (int& fd : later) {
    fd = Connect(Post(Chat("short", R"(,"max_tokens":4)")));
  }
  // All connections are handled while one backend unit remains in flight.
  EXPECT_THAT(Exchange("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"),
              StartsWith("HTTP/1.1 200 "));
  cooperative_->release.store(true);
  ASSERT_TRUE(WaitFor([&] { return cooperative_->peak.load() == 6; }));
  EXPECT_EQ(cooperative_->peak.load(), 6U);
  std::string pending;
  for (const int fd : later) {
    EXPECT_THAT(ReadResponse(fd, pending),
                AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("content":"xxxx")")));
    (void)::close(fd);
  }
  EXPECT_THAT(ReadResponse(first, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":12)")));
  (void)::close(first);
  ASSERT_TRUE(WaitFor([&] { return cooperative_->destroyed.load() == 8; }));
  EXPECT_EQ(cooperative_->retired.load(), 8U);
  EXPECT_EQ(backend_.chat_calls.load(), 0U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

TEST_F(ServerTest, CooperativeLiteralAndChatRequestsShareADecodeAndKeepTheirResponses) {
  StartCooperative();
  cooperative_->capacity.store(2);
  cooperative_->pause_units.store(true);
  const int literal =
      Connect(Literal(R"({"model":"alpha","prompt":"raw","max_tokens":12,"echo":true})"));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  const int chat = Connect(Post(Chat("short", R"(,"max_tokens":4)")));
  EXPECT_THAT(Exchange("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"),
              StartsWith("HTTP/1.1 200 "));
  cooperative_->release.store(true);
  ASSERT_TRUE(WaitFor([&] { return cooperative_->peak.load() == 2; }));
  std::string pending;
  EXPECT_THAT(ReadResponse(chat, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("content":"xxxx")")));
  EXPECT_THAT(ReadResponse(literal, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":12)"),
                    HasSubstr(R"("text":"rawxxxxxxxxxxxx")")));
  (void)::close(chat);
  (void)::close(literal);
  EXPECT_EQ(backend_.chat_calls.load(), 0U);
  EXPECT_EQ(backend_.literal_calls.load(), 0U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

TEST_F(ServerTest, ALiteralAndChatCohortResumeAfterAModelSwitch) {
  api::ServerOptions options;
  options.switching.quantum = std::chrono::milliseconds(50);
  StartCooperative(options);
  cooperative_->capacity.store(2);
  const int literal =
      Connect(Literal(R"({"model":"alpha","prompt":"raw","max_tokens":80,"echo":true})"));
  const int chat = Connect(Post(Chat("long", R"(,"max_tokens":80)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->started.load() == 2; }));
  EXPECT_THAT(Exchange(Post(Chat("substitute", "", "tiny"))), StartsWith("HTTP/1.1 200 "));
  EXPECT_EQ(cooperative_->yielded.load(), 2U);
  ASSERT_TRUE(WaitFor([&] { return cooperative_->resumed.load() == 2; }));
  std::string pending;
  EXPECT_THAT(ReadResponse(literal, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":80)"),
                    HasSubstr(R"("text":"raw)" + std::string(80, 'x') + "\"")));
  EXPECT_THAT(ReadResponse(chat, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":80)"),
                    HasSubstr(R"("content":")" + std::string(80, 'x') + "\"")));
  (void)::close(literal);
  (void)::close(chat);
  EXPECT_EQ(backend_.literal_calls.load(), 0U);
  EXPECT_EQ(cooperative_->cancelled.load(), 0U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

// A request's breakdown (M6 S2): the request set aside for another model's
// turn and the one that ran meanwhile each trace their parts (queue,
// paging, first-token compute, compute, pauses) and the remainder, which
// add up to the request's wall time, the remainder never negative.
TEST_F(ServerTest, EachRequestsBreakdownAddsUpToItsWallTime) {
  namespace trace = llmp::base::trace;
  api::ServerOptions options;
  options.switching.quantum = std::chrono::milliseconds(50);
  StartCooperative(options);
  cooperative_->second_model.store(true);
  cooperative_->account_units.store(true);
  ASSERT_TRUE(trace::Process().Start(std::size_t{1} << 14U));
  const int original = Connect(Post(Chat("long", R"(,"max_tokens":30)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  EXPECT_THAT(Exchange(Post(Chat("substitute", "", "tiny"))), StartsWith("HTTP/1.1 200 "));
  std::string pending;
  EXPECT_THAT(ReadResponse(original, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":30)")));
  (void)::close(original);
  // The driver traces a request after its response: one more request it
  // answers proves both traced.
  EXPECT_THAT(Exchange(Post(Chat("after", R"(,"max_tokens":1)"))), StartsWith("HTTP/1.1 200 "));
  const auto capture = trace::Process().Stop();
  ASSERT_TRUE(capture.has_value());
  EXPECT_GE(cooperative_->yielded.load(), 1U);

  const auto arg = [](const trace::Event& event, std::string_view key) {
    for (const trace::Arg& a : event.args)
      if (a.key == key) return a.value;
    ADD_FAILURE() << "no " << key;
    return std::uint64_t{0};
  };
  std::map<std::string, const trace::Event*> breakdown;
  std::map<std::string, const trace::Event*> paged;
  for (const trace::Event& event : capture->events) {
    if (event.track != trace::Track::kRequest) continue;
    const std::string model(event.model_text());
    if (event.name == "breakdown" && !breakdown.contains(model)) breakdown[model] = &event;
    if (event.name == "paged" && !paged.contains(model)) paged[model] = &event;
  }
  ASSERT_TRUE(breakdown.contains("alpha") && breakdown.contains("tiny"));
  ASSERT_TRUE(paged.contains("alpha") && paged.contains("tiny"));
  for (const auto& [model, event] : breakdown) {
    std::uint64_t sum = 0;
    for (const std::string_view part :
         {"queue_us", "paging_us", "first_token_us", "compute_us", "paused_us", "other_us"})
      sum += arg(*event, part);
    const std::uint64_t wall = event->duration_ns / 1000;
    // Each part truncated to a microsecond; a negative remainder (a part
    // counted twice) would trace as 0 and the parts pass the wall.
    EXPECT_LE(sum, wall + 1) << model;
    EXPECT_GE(sum + 8, wall) << model;
    EXPECT_LE(arg(*event, "other_us"), wall / 2) << model << ": the parts cover most of it";
    EXPECT_GT(arg(*event, "first_token_us"), 0U) << model;
    EXPECT_EQ(arg(*paged.at(model), "read_bytes"), arg(*event, "swaps") << 20U) << model;
    EXPECT_GT(arg(*paged.at(model), "ttft_us"), 0U) << model;
  }
  // The original ran first (its model swapped in), was set aside for the
  // substitute and swapped in again to finish.
  const trace::Event& a = *breakdown.at("alpha");
  EXPECT_GE(arg(a, "swaps"), 2U);
  EXPECT_GE(arg(a, "pauses"), 1U);
  EXPECT_GT(arg(a, "paused_us"), 0U);
  EXPECT_GT(arg(a, "compute_us"), 0U);
  // The substitute waited in the queue for the original's turn, then for
  // its own model's swap.
  const trace::Event& t = *breakdown.at("tiny");
  EXPECT_EQ(arg(t, "swaps"), 1U);
  EXPECT_EQ(arg(t, "pauses"), 0U);
  EXPECT_GT(arg(t, "queue_us"), 0U);
  EXPECT_GT(arg(t, "paging_us"), 0U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

// Priority-aware switching (D-069) at the executor, a request's class its
// client's hint: an interactive request for another model pauses a
// background cohort after the minimum run, long before the quantum.
constexpr std::string_view kAuxiliary = "x-claude-code-request-class: auxiliary\r\n";
TEST_F(ServerTest, OpenAiServiceTierReportsAdmissionForEveryEnvelope) {
  for (bool capped : {false, true}) {
    Stop();
    api::ServerOptions options;
    if (capped) options.background_models = {"alpha"};
    Start(options);
    for (bool responses : {false, true}) {
      auto send = [&](std::string fields) {
        if (responses)
          return Exchange(
              PostPath("/v1/responses", R"({"model":"alpha","input":"hi")" + fields + "}"));
        return Exchange(Post(Chat("hi", fields)));
      };
      for (const auto& [tier, actual] : std::map<std::string, std::string>{{"", "default"},
                                                                           {"auto", "default"},
                                                                           {"default", "default"},
                                                                           {"scale", "priority"},
                                                                           {"priority", "priority"},
                                                                           {"flex", "flex"}}) {
        for (bool stream : {false, true}) {
          auto fields = std::format(R"(,"stream":{})", stream);
          if (!tier.empty()) fields += R"(,"service_tier":")" + tier + "\"";
          auto reply = send(fields);
          ASSERT_THAT(reply, StartsWith("HTTP/1.1 200")) << reply;
          const auto expected = std::format(R"("service_tier":"{}")", capped ? "flex" : actual);
          std::size_t count = 0;
          for (auto at = reply.find("\"service_tier\""); at != std::string::npos;
               at = reply.find("\"service_tier\"", at + 1)) {
            EXPECT_EQ(reply.substr(at, expected.size()), expected) << reply;
            ++count;
          }
          EXPECT_GE(count, stream ? 2U : 1U) << reply;
        }
      }
      EXPECT_THAT(
          send(R"(,"service_tier":null)"),
          AllOf(StartsWith("HTTP/1.1 200"),
                HasSubstr(capped ? R"("service_tier":"flex")" : R"("service_tier":"default")")));
      for (const auto* invalid : {R"("realtime")", R"("fast")", R"("other")", "false", "123"})
        EXPECT_THAT(send(std::string(R"(,"service_tier":)") + invalid), StartsWith("HTTP/1.1 400"));
    }
  }
}

TEST_F(ServerTest, ServiceTierOrdersFreshRequestsAndCohortJoins) {
  for (bool cohort : {false, true}) {
    if (cohort) {
      StartCooperative();
      cooperative_->pause_units = true;
    }
    const int first = Connect(Post(Chat(cohort ? "first" : "block")));
    ASSERT_TRUE(WaitFor(
        [&] { return cohort ? cooperative_->advances.load() != 0 : backend_.started.load(); }));
    std::vector<int> sockets{first};
    for (auto tier : {"flex", "default", "priority"}) {
      sockets.push_back(Connect(Post(Chat("hi", std::format(R"(,"service_tier":"{}")", tier)))));
      ASSERT_TRUE(WaitFor([&] { return server_->coalesce_state().queued == sockets.size() - 1; }));
    }
    if (cohort)
      cooperative_->release = true;
    else
      backend_.release = true;
    for (int fd : sockets) {
      std::string pending;
      EXPECT_THAT(ReadResponse(fd, pending), StartsWith("HTTP/1.1 200"));
      (void)::close(fd);
    }
    Stop();
    using enum api::ServiceTier;
    EXPECT_THAT(cohort ? cooperative_->tiers : backend_.tiers,
                ::testing::ElementsAre(kInteractive, kPriority, kInteractive, kBackground));
    if (cohort) EXPECT_GT(cooperative_->peak.load(), 1U);
  }
}

TEST(ChatRequest, VisualDetailSurvivesUrlsAndFiles) {
  using namespace llmp::chat;
  api::FileReader files = [](std::string_view id,
                             rt::MemoryCharge&) -> std::expected<api::Upload, api::Error> {
    return api::Upload{"", "", id == "image" ? std::string("\x89PNG\r\n\x1a\n") : "video bytes"};
  };
  api::FileScope scope(files);
  for (bool responses : {false, true})
    for (bool video : {false, true}) {
      const std::string kind = video ? "video" : "image";
      const std::string type = responses ? "input_" + kind : kind + "_url";
      auto parse = [&](std::string source) {
        auto message =
            std::format(R"({{"role":"user","content":[{{"type":"{}",{}}}]}})", type, source);
        auto body = std::format(R"({{"model":"alpha","{}":[{}]}})",
                                responses ? "input" : "messages", message);
        return responses ? api::ParseResponsesRequest(body) : api::ParseChatRequest(body);
      };
      for (auto source :
           {std::format(R"("detail":null,"{}_url":{{"url":"AA==","detail":"low"}})", kind),
            std::format(R"("{}_url":"AA==","detail":"low")", kind),
            std::format(R"("{}_url":{{"file_id":"{}","detail":"low"}})", kind, kind),
            std::format(R"("file_id":"{}","detail":"low")", kind)}) {
        auto req = parse(source);
        ASSERT_TRUE(req) << req.error().message;
        auto& part = req->messages.front().content.parts()->front();
        EXPECT_EQ(video ? std::get<VideoPart>(part).detail : std::get<ImagePart>(part).detail,
                  ImageDetail::kLow);
      }
      for (auto source : {std::format(R"("{}_url":{{"url":"AA==","detail":null}})", kind),
                          std::format(R"("{}_url":{{"file_id":null}},"file_id":"{}","detail":null)",
                                      kind, kind)}) {
        auto req = parse(source);
        ASSERT_TRUE(req) << req.error().message;
        const auto& part = req->messages.front().content.parts()->front();
        EXPECT_EQ(video ? std::get<VideoPart>(part).detail : std::get<ImagePart>(part).detail,
                  ImageDetail::kAuto);
      }
      for (auto invalid : {R"("tiny")", "0"}) {
        for (auto source : {std::format(R"("{}_url":{{"url":"AA==","detail":{}}})", kind, invalid),
                            std::format(R"("file_id":"{}","detail":{})", kind, invalid)}) {
          auto req = parse(source);
          ASSERT_FALSE(req);
          EXPECT_EQ(req.error().status, 400);
        }
      }
    }
}

TEST(ChatRequest, ToolResultImagePreservesDetail) {
  auto req = api::ParseResponsesRequest(R"({"model":"alpha","input":[
    {"type":"function_call","name":"read","arguments":"{}","call_id":"a"},
    {"type":"function_call_output","call_id":"a","output":[
    {"type":"input_image","image_url":{"url":"data:image/png;base64,AA==","detail":"low"}}]}]})");
  ASSERT_TRUE(req) << req.error().message;
  const auto* parts = req->messages.back().content.parts();
  ASSERT_NE(parts, nullptr);
  ASSERT_FALSE(parts->empty());
  ASSERT_TRUE(std::holds_alternative<llmp::chat::ImagePart>(parts->front()));
  EXPECT_EQ(std::get<llmp::chat::ImagePart>(parts->front()).detail, llmp::chat::ImageDetail::kLow);
}

TEST_F(ServerTest, RealtimePausesRunningHttpPriorityBeforeTheQuantum) {
  api::ServerOptions options;
  options.switching = {.quantum = std::chrono::seconds(30)};
  StartCooperative(options);
  const int live = Connect(RealtimeHandshake("tiny"));
  RealtimeOpen(live);
  RealtimeUser(live, "hello");
  const int priority =
      Connect(Post(Chat("long", R"(,"max_tokens":300,"service_tier":"priority")")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  EXPECT_THAT(RealtimeResponse(live), HasSubstr("response.done"));
  EXPECT_EQ(cooperative_->yielded.load(), 1U);
  std::string pending;
  EXPECT_THAT(ReadResponse(priority, pending), HasSubstr(R"("completion_tokens":300)"));
  (void)::close(priority);
  (void)::close(live);
}

TEST_F(ServerTest, RealtimePausesSameModelFlexBeforeTheQuantum) {
  api::ServerOptions options;
  options.switching = {.quantum = std::chrono::seconds(30)};
  StartCooperative(options);
  const int live = Connect(RealtimeHandshake("alpha"));
  RealtimeOpen(live);
  RealtimeUser(live, "hello");
  const int flex = Connect(Post(Chat("long", R"(,"max_tokens":300,"service_tier":"flex")")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  EXPECT_THAT(RealtimeResponse(live), HasSubstr("response.done"));
  EXPECT_EQ(cooperative_->yielded.load(), 1U);
  EXPECT_LT(cooperative_->advances.load(), 300U);
  std::string pending;
  EXPECT_THAT(ReadResponse(flex, pending), HasSubstr(R"("completion_tokens":300)"));
  (void)::close(flex);
  (void)::close(live);
}

TEST_F(ServerTest, PriorityPausesInteractiveBeforeTheQuantum) {
  api::ServerOptions options;
  options.switching = {.quantum = std::chrono::seconds(30)};
  StartCooperative(options);
  const int interactive = Connect(Post(Chat("long", R"(,"max_tokens":300)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  EXPECT_THAT(Exchange(Post(Chat("substitute", R"(,"service_tier":"priority")", "tiny"))),
              StartsWith("HTTP/1.1 200 "));
  EXPECT_EQ(cooperative_->yielded.load(), 1U);
  std::string pending;
  EXPECT_THAT(ReadResponse(interactive, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":300)")));
  (void)::close(interactive);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

TEST_F(ServerTest, AnInteractiveRequestPausesABackgroundCohortBeforeTheQuantum) {
  api::ServerOptions options;
  options.switching = {.quantum = std::chrono::seconds(30)};
  StartCooperative(options);
  const int background = Connect(Post(Chat("long", R"(,"max_tokens":300)"), kAuxiliary));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  EXPECT_THAT(Exchange(Post(Chat("substitute", "", "tiny"))), StartsWith("HTTP/1.1 200 "));
  EXPECT_EQ(cooperative_->yielded.load(), 1U);
  std::string pending;
  EXPECT_THAT(ReadResponse(background, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":300)")));
  (void)::close(background);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

// `llmp-request-class: background` (D-042) marks a request background as
// Claude Code's auxiliary hint does; a model whose `max_request_class` is
// background (D-069) caps every request's class, an interactive hint too.
TEST_F(ServerTest, TheRequestClassHeaderAndAModelsCapMakeABackgroundCohort) {
  for (const bool capped : {false, true}) {
    api::ServerOptions options;
    options.switching = {.quantum = std::chrono::seconds(30)};
    if (capped) {
      options.background_models = {"alpha"};
    }
    Stop();
    StartCooperative(options);
    const int background = Connect(
        Post(Chat("long", R"(,"max_tokens":300)"), capped ? "llmp-request-class: interactive\r\n"
                                                          : "llmp-request-class: background\r\n"));
    ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
    EXPECT_THAT(Exchange(Post(Chat("substitute", "", "tiny"))), StartsWith("HTTP/1.1 200 "));
    EXPECT_EQ(cooperative_->yielded.load(), 1U) << capped;
    std::string pending;
    EXPECT_THAT(ReadResponse(background, pending),
                AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":300)")));
    (void)::close(background);
    EXPECT_FALSE(cooperative_->early_destruction.load());
  }
}

// A stream set aside at a completed unit for another model's turn reports
// `paused` (llmp-progress, D-042) until it resumes, then finishes whole.
TEST_F(ServerTest, ProgressEventsReportAPauseForAnotherModel) {
  api::ServerOptions options;
  options.switching = {.quantum = std::chrono::milliseconds(50)};
  options.keepalive = std::chrono::milliseconds(50);
  StartCooperative(options);
  const int original =
      Connect(Post(Chat("long", R"(,"stream":true,"max_tokens":300)"), "llmp-progress: true\r\n"));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  backend_.release.store(false);  // the substitute (served serially) holds its turn
  const int substitute = Connect(Post(Chat("block", "", "tiny")));
  std::string received;
  EXPECT_THAT(ReadUntil(original, received, R"(: llmp-progress {"state":"paused"})"),
              HasSubstr(R"(: llmp-progress {"state":"paused"})"));
  backend_.release.store(true);
  std::string pending;
  EXPECT_THAT(ReadResponse(substitute, pending), StartsWith("HTTP/1.1 200 "));
  EXPECT_THAT(ReadUntil(original, received, "data: [DONE]\n\n"), HasSubstr("data: [DONE]"));
  EXPECT_EQ(ContentBytes(received), 300U);
  (void)::close(original);
  (void)::close(substitute);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

// `llmp-request-class: interactive` wins over Claude Code's auxiliary hint
// for scheduling: the request pauses an interactive cohort at the quantum,
// as an interactive one does, where an auxiliary one waits (below).
TEST_F(ServerTest, TheRequestClassHeaderWinsOverTheAuxiliaryHint) {
  api::ServerOptions options;
  options.switching = {.quantum = std::chrono::milliseconds(50)};
  StartCooperative(options);
  const int cohort = Connect(Post(Chat("long", R"(,"max_tokens":300)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  EXPECT_THAT(Exchange(Post(Chat("substitute", "", "tiny"),
                            std::string(kAuxiliary) + "llmp-request-class: interactive\r\n")),
              StartsWith("HTTP/1.1 200 "));
  EXPECT_EQ(cooperative_->yielded.load(), 1U);
  std::string pending;
  EXPECT_THAT(ReadResponse(cohort, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":300)")));
  (void)::close(cohort);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

// ... and a background one waits for an interactive cohort past the quantum
// (no starvation bound set here).
TEST_F(ServerTest, ABackgroundRequestWaitsForAnInteractiveCohort) {
  api::ServerOptions options;
  options.switching = {.quantum = std::chrono::milliseconds(50)};
  StartCooperative(options);
  const int interactive = Connect(Post(Chat("long", R"(,"max_tokens":40)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  EXPECT_THAT(Exchange(Post(Chat("substitute", "", "tiny"), kAuxiliary)),
              StartsWith("HTTP/1.1 200 "));
  EXPECT_EQ(cooperative_->yielded.load(), 0U);  // it ran after the cohort, never paused it
  std::string pending;
  EXPECT_THAT(ReadResponse(interactive, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":40)")));
  (void)::close(interactive);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

// The pause cap (max_switch_pauses) at the executor: a request set aside
// once for a switch is not set aside again; a later other-model request
// waits for it to finish.
TEST_F(ServerTest, ARequestAtItsPauseCapRunsOnPastTheQuantum) {
  api::ServerOptions options;
  options.switching = {.quantum = std::chrono::milliseconds(50), .pause_cap = 1};
  StartCooperative(options);
  const int original = Connect(Post(Chat("long", R"(,"max_tokens":300)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  EXPECT_THAT(Exchange(Post(Chat("first", "", "tiny"))), StartsWith("HTTP/1.1 200 "));
  EXPECT_EQ(cooperative_->yielded.load(), 1U);
  ASSERT_TRUE(WaitFor([&] { return cooperative_->resumed.load() != 0; }));
  EXPECT_THAT(Exchange(Post(Chat("second", "", "tiny"))), StartsWith("HTTP/1.1 200 "));
  EXPECT_EQ(cooperative_->yielded.load(), 1U);  // at its cap: never paused again
  std::string pending;
  EXPECT_THAT(ReadResponse(original, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":300)")));
  (void)::close(original);
  EXPECT_EQ(cooperative_->cancelled.load(), 0U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

// A cohort pauses as a unit: with one member at its cap, its fresh peer is
// not set aside alone (where a departing competitor would strand it).
TEST_F(ServerTest, ACohortWithAMemberAtItsPauseCapIsNotSplit) {
  api::ServerOptions options;
  options.switching = {.quantum = std::chrono::milliseconds(50), .pause_cap = 1};
  StartCooperative(options);
  cooperative_->capacity.store(2);
  const int capped = Connect(Post(Chat("long", R"(,"max_tokens":300)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  EXPECT_THAT(Exchange(Post(Chat("first", "", "tiny"))), StartsWith("HTTP/1.1 200 "));
  ASSERT_EQ(cooperative_->yielded.load(), 1U);
  ASSERT_TRUE(WaitFor([&] { return cooperative_->resumed.load() != 0; }));
  const int fresh = Connect(Post(Chat("fresh", R"(,"max_tokens":150)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->peak.load() == 2U; }));
  const int competitor = Connect(Post(Chat("competitor", "", "tiny")));
  std::this_thread::sleep_for(std::chrono::milliseconds(300));  // past the quantum
  EXPECT_EQ(cooperative_->yielded.load(), 1U);                  // neither member set aside
  (void)::close(competitor);
  std::string pending;
  EXPECT_THAT(ReadResponse(fresh, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":150)")));
  pending.clear();
  EXPECT_THAT(ReadResponse(capped, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":300)")));
  for (const int client : {capped, fresh}) {
    (void)::close(client);
  }
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

// ... until the waiter reaches the starvation bound, which wins over the
// cap (rule 11): there the capped request pauses like any other.
TEST_F(ServerTest, TheStarvationBoundPausesARequestAtItsPauseCap) {
  api::ServerOptions options;
  options.switching = {.quantum = std::chrono::milliseconds(50),
                       .pause_cap = 1,
                       .starvation_bound = std::chrono::milliseconds(300)};
  StartCooperative(options);
  const int original = Connect(Post(Chat("long", R"(,"max_tokens":300)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  EXPECT_THAT(Exchange(Post(Chat("first", "", "tiny"))), StartsWith("HTTP/1.1 200 "));
  EXPECT_EQ(cooperative_->yielded.load(), 1U);
  ASSERT_TRUE(WaitFor([&] { return cooperative_->resumed.load() != 0; }));
  EXPECT_THAT(Exchange(Post(Chat("second", "", "tiny"))), StartsWith("HTTP/1.1 200 "));
  EXPECT_EQ(cooperative_->yielded.load(), 2U);  // paused again, at the bound
  std::string pending;
  EXPECT_THAT(ReadResponse(original, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":300)")));
  (void)::close(original);
  EXPECT_EQ(cooperative_->cancelled.load(), 0U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

// A model's own switching rules ([models.<name>]) govern its cohorts: here
// run-to-completion with no starvation bound, whatever the node's quantum.
TEST_F(ServerTest, AModelsOwnSwitchingRulesGovernItsCohort) {
  api::ServerOptions options;
  options.switching = {.quantum = std::chrono::milliseconds(50)};
  options.model_switching.insert_or_assign(
      "alpha", llmp::scheduler::SwitchingRules<std::chrono::steady_clock::duration>{
                   .policy = llmp::scheduler::SwitchingPolicy::kRunToCompletion,
                   .quantum = std::chrono::milliseconds(50)});
  StartCooperative(options);
  const int original = Connect(Post(Chat("long", R"(,"max_tokens":40)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  EXPECT_THAT(Exchange(Post(Chat("substitute", "", "tiny"))), StartsWith("HTTP/1.1 200 "));
  EXPECT_EQ(cooperative_->yielded.load(), 0U);
  std::string pending;
  EXPECT_THAT(ReadResponse(original, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":40)")));
  (void)::close(original);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

// A different model's request that reached the queue's head and left
// again neither keeps the cohort draining nor pauses it: a later request for
// the cohort's model joins it while the first still runs.
TEST_F(ServerTest, ADepartedOtherModelHeadLetsTheCohortRefill) {
  api::ServerOptions options;
  options.switching.quantum = std::chrono::seconds(30);  // no switch in this test
  StartCooperative(options);
  cooperative_->capacity.store(2);
  const int first = Connect(Post(Chat("long", R"(,"max_tokens":300)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  const int other = Connect(Post(Chat("other", R"(,"other_head":true)", "tiny")));
  ASSERT_TRUE(WaitFor([&] {
    return BodyOf(Exchange("GET /llmp/v1/ignored-fields HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"))
        .contains("other_head");
  }));
  // Passes that saw it at the head.
  const unsigned seen = cooperative_->advances.load();
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() >= seen + 3; }));
  (void)::close(other);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));  // it leaves the queue
  const int joining = Connect(Post(Chat("short", R"(,"max_tokens":4)")));
  std::string pending;
  EXPECT_THAT(ReadResponse(joining, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("content":"xxxx")")));
  (void)::close(joining);
  EXPECT_EQ(cooperative_->peak.load(), 2U);  // it joined the running cohort
  EXPECT_EQ(cooperative_->yielded.load(), 0U);
  EXPECT_THAT(ReadResponse(first, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":300)")));
  (void)::close(first);
  EXPECT_EQ(backend_.chat_calls.load(), 0U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

TEST_F(ServerTest, LiteralFallbackRefusesAnUnsupportedContinuationInsteadOfRestarting) {
  api::ServerOptions options;
  options.switching.quantum = std::chrono::milliseconds(50);
  StartCooperative(options);
  cooperative_->disable_literal_after_yield.store(true);
  const int literal = Connect(Literal(R"({"model":"alpha","prompt":"raw","max_tokens":80})"));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  EXPECT_THAT(Exchange(Post(Chat("substitute", "", "tiny"))), StartsWith("HTTP/1.1 200 "));
  std::string pending;
  EXPECT_THAT(ReadResponse(literal, pending),
              AllOf(StartsWith("HTTP/1.1 500 "), HasSubstr("cannot continue")));
  (void)::close(literal);
  EXPECT_EQ(cooperative_->yielded.load(), 1U);
  EXPECT_EQ(backend_.literal_calls.load(), 0U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

TEST_F(ServerTest, CooperativeCapacityDefersThenRefillsWithoutSerialFallback) {
  StartCooperative();
  cooperative_->capacity.store(2);
  cooperative_->pause_units.store(true);
  const int first = Connect(Post(Chat("long", R"(,"max_tokens":12)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  const int second = Connect(Post(Chat("short", R"(,"max_tokens":4,"capacity_second":true)")));
  const int third = Connect(Post(Chat("short", R"(,"max_tokens":4,"capacity_third":true)")));
  // Authenticate both pending requests before completing the blocked unit.
  ASSERT_TRUE(WaitFor([&] {
    const auto ignored =
        Exchange("GET /llmp/v1/ignored-fields HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    return ignored.contains("capacity_second") && ignored.contains("capacity_third");
  }));
  cooperative_->release.store(true);
  std::string pending;
  for (const int fd : {second, third}) {
    EXPECT_THAT(ReadResponse(fd, pending),
                AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("content":"xxxx")")));
    (void)::close(fd);
  }
  EXPECT_THAT(ReadResponse(first, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":12)")));
  (void)::close(first);
  ASSERT_TRUE(WaitFor([&] { return cooperative_->destroyed.load() == 3; }));
  EXPECT_EQ(cooperative_->peak.load(), 2U);
  EXPECT_GT(cooperative_->capacity_deferrals.load(), 0U);
  EXPECT_EQ(cooperative_->started.load(), 3U);
  EXPECT_EQ(cooperative_->retired.load(), 3U);
  EXPECT_EQ(backend_.chat_calls.load(), 0U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

TEST_F(ServerTest, CooperativeCancellationAndHalfCloseBelongToOneRequest) {
  StartCooperative();
  const int leaving = Connect(Post(Chat("long", R"(,"stream":true,"max_tokens":40)")));
  std::string pending;
  ASSERT_THAT(ReadUntil(leaving, pending, "data: "), StartsWith("HTTP/1.1 200 "));
  const int half = Connect(Post(Chat("half", R"(,"max_tokens":8)")));
  EXPECT_EQ(::shutdown(half, SHUT_WR), 0);
  ASSERT_TRUE(WaitFor([&] { return cooperative_->peak.load() == 2; }));
  linger reset{.l_onoff = 1, .l_linger = 0};
  (void)::setsockopt(leaving, SOL_SOCKET, SO_LINGER, &reset, sizeof reset);
  (void)::close(leaving);
  pending.clear();
  const std::string response = ReadUntil(half, pending, R"("finish_reason")");
  EXPECT_THAT(response, AllOf(HasSubstr("HTTP/1.1 200 OK"), HasSubstr(R"("content":"xxxxxxxx")")));
  (void)::close(half);
  ASSERT_TRUE(WaitFor([&] { return cooperative_->destroyed.load() == 2; }));
  EXPECT_EQ(cooperative_->cancelled.load(), 1U);
  EXPECT_TRUE(BackendHealth().healthy);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

// A slow client does not hold up others (D-102): a paused stream that keeps
// queued requests waiting yields its place at its completed step, and
// continues where it stopped once taken up again, every byte once.
TEST_F(ServerTest, APausedStreamYieldsItsPlaceOnTheSerialPath) {
  Stop();
  api::ServerOptions options;
  options.intake.stream_buffer = std::size_t{64} << 10U;
  options.yield_after = std::chrono::milliseconds(200);
  options.metrics = &metrics_;  // llmp_request_yields_total (D-044)
  Start(options);
  const int pour = Open(4096);
  ASSERT_TRUE(llmp::runtime::http::WriteAll(pour, Post(Chat("pour", R"(,"stream":true)"))));
  WaitStarted();
  ASSERT_TRUE(WaitFor([&] { return BackendHealth().phase == llmp::runtime::Phase::kPaused; }));
  const auto t0 = std::chrono::steady_clock::now();
  EXPECT_THAT(Exchange(Post(Chat("queued"))),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr("queued")));
  EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(5));
  EXPECT_GE(backend_.yields.load(), 1U);
  EXPECT_TRUE(WaitFor([&] { return metrics_.Latest()->node.request_yields == 1; }));
  EXPECT_FALSE(backend_.poured.load());
  // Parked while its client does not read: not taken up only to yield
  // again; once it reads, it continues.
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  EXPECT_EQ(backend_.resumes.load(), 0U);
  EXPECT_EQ(backend_.yields.load(), 1U);
  std::string streamed;
  ReadUntil(pour, streamed, "data: [DONE]\n\n");
  EXPECT_EQ(backend_.resumes.load(), 1U);
  EXPECT_TRUE(backend_.poured.load());
  EXPECT_FALSE(backend_.cancelled.load());
  EXPECT_EQ(ContentBytes(streamed), std::size_t{FakeBackend::kPourPieces} * 1024);
  (void)::close(pour);
}

// The same in a cohort that must drain for another model's request (a
// pending switch): the paused member yields its place, the other model's
// request runs, and the member continues after it.
TEST_F(ServerTest, ACohortsPausedReaderYieldsToAPendingSwitch) {
  api::ServerOptions options;
  options.intake.stream_buffer = std::size_t{64} << 10U;
  options.yield_after = std::chrono::milliseconds(200);
  StartCooperative(options);
  const int slow = Open(4096);
  ASSERT_TRUE(llmp::runtime::http::WriteAll(
      slow, Post(Chat("pour", R"(,"stream":true,"max_tokens":2000)"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->paused_units.load() != 0; }));
  // "serial" is not the cohort's (Supports): the cohort drains for it.
  EXPECT_THAT(Exchange(Post(Chat("serial"))),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr("serial")));
  EXPECT_EQ(cooperative_->yielded.load(), 1U);
  // Parked while its client does not read: its model is not taken up for
  // it only for it to yield again.
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  EXPECT_EQ(cooperative_->resumed.load(), 0U);
  EXPECT_EQ(cooperative_->yielded.load(), 1U);
  std::string streamed;
  ReadUntil(slow, streamed, "data: [DONE]\n\n");
  EXPECT_EQ(cooperative_->resumed.load(), 1U);
  EXPECT_EQ(ContentBytes(streamed), std::size_t{2000} * 8192);
  (void)::close(slow);
  EXPECT_EQ(cooperative_->cancelled.load(), 0U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

// A client's queue bound (`llmp-max-queue-wait`, D-042) refuses only work
// that never started: a stream that ran, yielded its place to a switch and
// was parked past its bound is queued again and finishes whole.
TEST_F(ServerTest, AStartedRequestIsNeverRefusedForItsQueueWait) {
  api::ServerOptions options;
  options.intake.stream_buffer = std::size_t{64} << 10U;
  options.yield_after = std::chrono::milliseconds(200);
  StartCooperative(options);
  const int slow = Open(4096);
  ASSERT_TRUE(llmp::runtime::http::WriteAll(
      slow,
      Post(Chat("pour", R"(,"stream":true,"max_tokens":2000)"), "llmp-max-queue-wait: 1\r\n")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->paused_units.load() != 0; }));
  EXPECT_THAT(Exchange(Post(Chat("serial"))), StartsWith("HTTP/1.1 200 "));
  EXPECT_EQ(cooperative_->yielded.load(), 1U);
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));  // past its bound
  std::string streamed;
  ReadUntil(slow, streamed, "data: [DONE]\n\n");
  EXPECT_EQ(cooperative_->resumed.load(), 1U);
  EXPECT_THAT(streamed, AllOf(HasSubstr("data: [DONE]"), Not(HasSubstr("rate_limit_error"))));
  EXPECT_EQ(ContentBytes(streamed), std::size_t{2000} * 8192);
  (void)::close(slow);
  EXPECT_EQ(cooperative_->cancelled.load(), 0U);
}

// A pending release is not a waiter a paused reader yields its place to:
// its continuation would keep the state the release waits for. The cohort
// waits for its reader, and the release is answered once it finishes.
TEST_F(ServerTest, APausedReaderDoesNotYieldItsPlaceToARelease) {
  api::ServerOptions options;
  options.intake.stream_buffer = std::size_t{64} << 10U;
  options.yield_after = std::chrono::milliseconds(100);
  StartCooperative(options);
  const int slow = Open(4096);
  ASSERT_TRUE(llmp::runtime::http::WriteAll(
      slow, Post(Chat("pour", R"(,"stream":true,"max_tokens":2000)"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->paused_units.load() != 0; }));
  const int release = Connect(
      "POST /llmp/v1/memory/release HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
  pollfd unanswered{.fd = release, .events = POLLIN, .revents = 0};
  EXPECT_EQ(::poll(&unanswered, 1, 600), 0);  // several yield_after periods
  EXPECT_EQ(cooperative_->yielded.load(), 0U);
  std::string streamed;
  ReadUntil(slow, streamed, "data: [DONE]\n\n");
  EXPECT_EQ(ContentBytes(streamed), std::size_t{2000} * 8192);
  std::string answer;
  EXPECT_THAT(ReadResponse(release, answer), StartsWith("HTTP/1.1 200 OK\r\n"));
  (void)::close(release);
  (void)::close(slow);
  EXPECT_EQ(cooperative_->yielded.load(), 0U);
}

// A release the backend finds busy only because of a continuation parked
// until its client reads is answered 409: it does not wait on a client
// (which may never read), every cohort draining meanwhile.
TEST_F(ServerTest, AReleaseBusyOnlyWithAParkedReaderIsAConflict) {
  api::ServerOptions options;
  options.intake.stream_buffer = std::size_t{64} << 10U;
  options.yield_after = std::chrono::milliseconds(200);
  StartCooperative(options);
  backend_.fail_release_working_set.store(true);  // "busy": the parked state
  const int slow = Open(4096);
  ASSERT_TRUE(llmp::runtime::http::WriteAll(
      slow, Post(Chat("pour", R"(,"stream":true,"max_tokens":2000)"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->paused_units.load() != 0; }));
  EXPECT_THAT(Exchange(Post(Chat("serial"))),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr("serial")));
  ASSERT_EQ(cooperative_->yielded.load(), 1U);  // parked, its client not reading
  const std::string busy = Exchange(
      "POST /llmp/v1/memory/release HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
  EXPECT_THAT(busy, StartsWith("HTTP/1.1 409 "));
  EXPECT_THAT(busy, HasSubstr("busy"));
  EXPECT_EQ(cooperative_->resumed.load(), 0U);
  backend_.fail_release_working_set.store(false);
  std::string streamed;
  ReadUntil(slow, streamed, "data: [DONE]\n\n");
  EXPECT_EQ(ContentBytes(streamed), std::size_t{2000} * 8192);
  (void)::close(slow);
  EXPECT_EQ(cooperative_->cancelled.load(), 0U);
}

// Nor does it wait on fresh requests: a cohort that admits them as they
// come is not held back for it, and where it ends with only the parked
// reader's state left, the release is answered 409 at once.
TEST_F(ServerTest, AReleaseBusyWithAParkedReaderDoesNotWaitOnFreshRequests) {
  api::ServerOptions options;
  options.intake.stream_buffer = std::size_t{64} << 10U;
  options.yield_after = std::chrono::milliseconds(200);
  StartCooperative(options);
  backend_.fail_release_working_set.store(true);  // "busy": the parked state
  const int slow = Open(4096);
  ASSERT_TRUE(llmp::runtime::http::WriteAll(
      slow, Post(Chat("pour", R"(,"stream":true,"max_tokens":2000)"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->paused_units.load() != 0; }));
  EXPECT_THAT(Exchange(Post(Chat("serial"))),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr("serial")));
  ASSERT_EQ(cooperative_->yielded.load(), 1U);  // parked, its client not reading
  cooperative_->pause_units.store(true);
  std::atomic<unsigned> asked{0}, started_when_asked{99};
  backend_.on_release = [&] {
    ++asked;
    started_when_asked.store(cooperative_->started.load());
  };
  const unsigned before = cooperative_->started.load();
  const int first = Connect(Post(Chat("a", R"(,"max_tokens":3)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->started.load() == before + 1; }));
  const int release = Connect(
      "POST /llmp/v1/memory/release HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
  const int second = Connect(Post(Chat("b", R"(,"max_tokens":3)")));
  pollfd unanswered{.fd = release, .events = POLLIN, .revents = 0};
  EXPECT_EQ(::poll(&unanswered, 1, 200), 0);  // the first's unit still runs
  cooperative_->release.store(true);
  std::string answer;
  for (const int fd : {first, second}) {
    answer.clear();
    EXPECT_THAT(ReadResponse(fd, answer), StartsWith("HTTP/1.1 200 "));
    (void)::close(fd);
  }
  answer.clear();
  EXPECT_THAT(ReadResponse(release, answer), StartsWith("HTTP/1.1 409 "));
  EXPECT_EQ(asked.load(), 1U);
  EXPECT_EQ(started_when_asked.load(), before + 2);  // the second joined the first
  (void)::close(release);
  backend_.on_release = nullptr;
  backend_.fail_release_working_set.store(false);
  cooperative_->pause_units.store(false);
  std::string streamed;
  ReadUntil(slow, streamed, "data: [DONE]\n\n");
  EXPECT_EQ(ContentBytes(streamed), std::size_t{2000} * 8192);
  (void)::close(slow);
}

// And in a full cohort: a same-model request the cohort cannot take waits
// only until the paused member yields its place.
TEST_F(ServerTest, AFullCohortsPausedReaderYieldsItsPlace) {
  api::ServerOptions options;
  options.intake.stream_buffer = std::size_t{64} << 10U;
  options.yield_after = std::chrono::milliseconds(200);
  StartCooperative(options);
  cooperative_->capacity.store(1);
  const int slow = Open(4096);
  ASSERT_TRUE(llmp::runtime::http::WriteAll(
      slow, Post(Chat("pour", R"(,"stream":true,"max_tokens":2000)"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->paused_units.load() != 0; }));
  const std::string fast = Exchange(Post(Chat("short", R"(,"max_tokens":20)")));
  EXPECT_THAT(fast, AllOf(StartsWith("HTTP/1.1 200 "),
                          HasSubstr(R"("content":")" + std::string(20, 'x') + "\"")));
  EXPECT_GE(cooperative_->yielded.load(), 1U);
  std::string streamed;
  ReadUntil(slow, streamed, "data: [DONE]\n\n");
  EXPECT_EQ(ContentBytes(streamed), std::size_t{2000} * 8192);
  (void)::close(slow);
  EXPECT_EQ(cooperative_->cancelled.load(), 0U);
}

// A full cohort's active readers do not make another model wait for all
// responses to finish. The substitute runs alone, then every paused
// member continues without duplicated output or usage.
TEST_F(ServerTest, APendingModelPausesAFullCohortAndResumesEveryMember) {
  api::ServerOptions options;
  options.switching.quantum = std::chrono::milliseconds(50);
  StartCooperative(options);
  cooperative_->capacity.store(2);
  std::array<int, 2> clients{Open(), Open()};
  for (const int client : clients) {
    ASSERT_TRUE(llmp::runtime::http::WriteAll(client, Post(Chat("long", R"(,"max_tokens":80)"))));
  }
  ASSERT_TRUE(WaitFor([&] { return cooperative_->started.load() == 2; }));
  EXPECT_THAT(Exchange(Post(Chat("substitute", "", "tiny"))),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr("substitute")));
  EXPECT_EQ(cooperative_->yielded.load(), 2U);
  EXPECT_TRUE(WaitFor([&] { return cooperative_->resumed.load() == 2; }));
  for (const int client : clients) {
    std::string pending;
    const std::string response = ReadResponse(client, pending);
    EXPECT_THAT(response, AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":80)"),
                                HasSubstr(R"("content":")" + std::string(80, 'x') + "\"")));
    (void)::close(client);
  }
  EXPECT_EQ(cooperative_->cancelled.load(), 0U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

TEST_F(ServerTest, APausedCohortResumesAheadOfLaterModelArrivals) {
  api::ServerOptions options;
  options.switching.quantum = std::chrono::milliseconds(50);
  StartCooperative(options);
  const int original = Open();
  ASSERT_TRUE(llmp::runtime::http::WriteAll(original, Post(Chat("long", R"(,"max_tokens":80)"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  const int substitute = Open();
  ASSERT_TRUE(llmp::runtime::http::WriteAll(substitute, Post(Chat("slow", "", "tiny"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->yielded.load() == 1; }));
  const int later = Open();
  ASSERT_TRUE(llmp::runtime::http::WriteAll(later, Post(Chat("later", "", "tiny"))));
  std::string pending;
  EXPECT_THAT(ReadResponse(substitute, pending), StartsWith("HTTP/1.1 200 "));
  EXPECT_TRUE(WaitFor([&] { return cooperative_->resumed.load() != 0; }));
  EXPECT_EQ(cooperative_->first_resume_serial_calls.load(), 1U);
  pending.clear();
  EXPECT_THAT(ReadResponse(later, pending), StartsWith("HTTP/1.1 200 "));
  pending.clear();
  EXPECT_THAT(ReadResponse(original, pending), HasSubstr(R"("completion_tokens":80)"));
  for (const int client : {original, substitute, later}) {
    (void)::close(client);
  }
  EXPECT_EQ(cooperative_->cancelled.load(), 0U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

TEST_F(ServerTest, AnAdmittedModelPausedRequestDoesNotExpireInTheInitialQueue) {
  api::ServerOptions options;
  options.switching.quantum = std::chrono::milliseconds(200);
  options.queue_wait = std::chrono::milliseconds(100);
  StartCooperative(options);
  const int original = Open();
  ASSERT_TRUE(llmp::runtime::http::WriteAll(original, Post(Chat("long", R"(,"max_tokens":80)"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  // Wait until the running turn is eligible so this substitute itself is
  // taken up within the initial queue-wait cap.
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() >= 20; }));
  EXPECT_THAT(Exchange(Post(Chat("slow", "", "tiny"))), StartsWith("HTTP/1.1 200 "));
  std::string pending;
  EXPECT_THAT(ReadResponse(original, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":80)")));
  (void)::close(original);
  EXPECT_EQ(cooperative_->yielded.load(), 1U);
  EXPECT_EQ(cooperative_->resumed.load(), 1U);
}

TEST_F(ServerTest, ASubstituteRefusalStillResumesThePausedRequest) {
  api::ServerOptions options;
  options.switching.quantum = std::chrono::milliseconds(50);
  StartCooperative(options);
  const int original = Open();
  ASSERT_TRUE(llmp::runtime::http::WriteAll(original, Post(Chat("long", R"(,"max_tokens":80)"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  EXPECT_THAT(Exchange(Post(Chat("fail", "", "tiny"))), StartsWith("HTTP/1.1 400 "));
  std::string pending;
  EXPECT_THAT(ReadResponse(original, pending), HasSubstr(R"("completion_tokens":80)"));
  (void)::close(original);
  EXPECT_EQ(cooperative_->yielded.load(), 1U);
  EXPECT_EQ(cooperative_->resumed.load(), 1U);
  EXPECT_EQ(cooperative_->cancelled.load(), 0U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

TEST_F(ServerTest, ADepartedSubstituteRestoresOriginalsBeforeAFreshLiteralRequest) {
  api::ServerOptions options;
  options.switching.quantum = std::chrono::milliseconds(50);
  options.queue_wait = std::chrono::milliseconds(200);
  StartCooperative(options);
  cooperative_->capacity.store(1);
  cooperative_->pause_retirement.store(true);
  const int original = Connect(Literal(R"({"model":"alpha","prompt":"raw","max_tokens":12})"));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  const int substitute = Connect(Post(Chat("substitute", "", "tiny")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->retirement_entered.load(); }));
  std::string pending;
  // Its 429 proves that the different-model head has left the queue
  // while the original's retirement still holds the driver.
  EXPECT_THAT(ReadResponse(substitute, pending), StartsWith("HTTP/1.1 429 "));
  const int later = Connect(Literal(R"({"model":"alpha","prompt":"later","max_tokens":2})"));
  EXPECT_THAT(Exchange("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"),
              StartsWith("HTTP/1.1 200 "));
  cooperative_->release_retirement.store(true);
  EXPECT_THAT(ReadResponse(original, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":12)")));
  EXPECT_THAT(ReadResponse(later, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":2)")));
  for (const int fd : {original, substitute, later}) {
    (void)::close(fd);
  }
  EXPECT_EQ(cooperative_->resumed.load(), 1U);
  EXPECT_EQ(cooperative_->started_at_first_resume.load(), 1U);
  EXPECT_EQ(backend_.literal_calls.load(), 0U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

TEST_F(ServerTest, AFilledSameModelSlotDoesNotPauseTheRunningResponse) {
  api::ServerOptions options;
  options.switching.quantum = std::chrono::milliseconds(10);
  StartCooperative(options);
  cooperative_->capacity.store(1);
  const int original = Open();
  ASSERT_TRUE(llmp::runtime::http::WriteAll(original, Post(Chat("long", R"(,"max_tokens":30)"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  EXPECT_THAT(Exchange(Post(Chat("same", R"(,"max_tokens":2)"))),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("content":"xx")")));
  std::string pending;
  EXPECT_THAT(ReadResponse(original, pending), HasSubstr(R"("completion_tokens":30)"));
  (void)::close(original);
  EXPECT_EQ(cooperative_->yielded.load(), 0U);
  EXPECT_EQ(cooperative_->resumed.load(), 0U);
}

TEST_F(ServerTest, AClientLeavingDuringASubstituteDropsItsContinuation) {
  api::ServerOptions options;
  options.switching.quantum = std::chrono::milliseconds(50);
  StartCooperative(options);
  const int original = Open();
  ASSERT_TRUE(llmp::runtime::http::WriteAll(
      original, Post(Chat("long", R"(,"stream":true,"max_tokens":80)"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  const int substitute = Open();
  ASSERT_TRUE(llmp::runtime::http::WriteAll(substitute, Post(Chat("slow", "", "tiny"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->yielded.load() == 1; }));
  linger reset{.l_onoff = 1, .l_linger = 0};
  ASSERT_EQ(::setsockopt(original, SOL_SOCKET, SO_LINGER, &reset, sizeof reset), 0);
  (void)::close(original);
  std::string pending;
  EXPECT_THAT(ReadResponse(substitute, pending), StartsWith("HTTP/1.1 200 "));
  (void)::close(substitute);
  EXPECT_THAT(Exchange(Post(Chat("after", R"(,"max_tokens":2)"))),
              HasSubstr(R"("completion_tokens":2)"));
  EXPECT_EQ(cooperative_->resumed.load(), 0U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

// Progress events while another model is made resident (M6 P4): only the
// streams of the model being loaded hear `loading`; a stream of the model
// set aside for it never does.
TEST_F(ServerTest, LoadingProgressIsOnlyForTheModelBeingLoaded) {
  api::ServerOptions options;
  options.switching.quantum = std::chrono::milliseconds(50);
  options.keepalive = std::chrono::milliseconds(20);
  StartCooperative(options);
  cooperative_->second_model.store(true);
  cooperative_->swap_tiny.store(true);
  cooperative_->pause_units.store(true);
  cooperative_->pause_substitute.store(true);
  constexpr std::string_view kProgress = "llmp-progress: true\r\n";
  const int original = Connect(Post(Chat("long", R"(,"stream":true,"max_tokens":80)"), kProgress));
  std::string o;
  ReadUntil(original, o, R"(: llmp-progress {"state":"running"})");
  ASSERT_THAT(o, HasSubstr(R"({"state":"running"})"));
  const int loading =
      Connect(Post(Chat("substitute", R"(,"stream":true,"max_tokens":4)", "tiny"), kProgress));
  std::string l;
  ReadUntil(loading, l, R"(: llmp-progress {"state":"queued")");
  cooperative_->release.store(true);
  ASSERT_TRUE(WaitFor([&] { return cooperative_->substitute_entered.load(); }));
  ReadUntil(loading, l, R"(: llmp-progress {"state":"loading"})");
  EXPECT_THAT(l, HasSubstr(R"({"state":"loading"})"));
  std::this_thread::sleep_for(std::chrono::milliseconds(100));  // sweeps while tiny loads
  cooperative_->release_substitute.store(true);
  ReadUntil(loading, l, "data: [DONE]\n\n");
  ReadUntil(original, o, "data: [DONE]\n\n");
  EXPECT_THAT(o, Not(HasSubstr(R"("state":"loading")")));
  (void)::close(original);
  (void)::close(loading);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

// Concurrent cohorts (M6 P4b): a request for a model the backend runs as
// a lane beside the running cohort (CooperativeBackend::Concurrent) joins
// the running work: no turn ends for it, nothing yields for a switch, and
// both models' requests finish in the same driver loop.
TEST_F(ServerTest, ARequestForAConcurrentModelJoinsTheRunningCohort) {
  api::ServerOptions options;
  options.switching.quantum = std::chrono::milliseconds(50);
  options.keepalive = std::chrono::milliseconds(20);
  StartCooperative(options);
  cooperative_->second_model.store(true);
  cooperative_->concurrent_tiny.store(true);
  cooperative_->pause_units.store(true);
  const int original = Open();
  ASSERT_TRUE(llmp::runtime::http::WriteAll(original, Post(Chat("long", R"(,"max_tokens":40)"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->polls.load() != 0; }));
  const int joining = Open();
  ASSERT_TRUE(llmp::runtime::http::WriteAll(
      joining, Post(Chat("joining", R"(,"stream":true,"max_tokens":20)", "tiny"))));
  std::string received;
  ReadUntil(joining, received, ": keepalive");
  ASSERT_THAT(received, HasSubstr(": keepalive"));
  // Past the running cohort's quantum, it still joins rather than waits.
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  cooperative_->release.store(true);
  ReadUntil(joining, received, "data: [DONE]\n\n");
  EXPECT_EQ(ContentBytes(received), 20U);
  std::string pending;
  EXPECT_THAT(ReadResponse(original, pending), HasSubstr(R"("completion_tokens":40)"));
  EXPECT_GT(cooperative_->mixed_units.load(), 0U);
  EXPECT_EQ(cooperative_->tiny_switch_attempts.load(), 0U);
  EXPECT_EQ(cooperative_->yielded.load(), 0U);
  EXPECT_EQ(cooperative_->resumed.load(), 0U);
  (void)::close(original);
  (void)::close(joining);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

// Concurrent cohorts paused together (M6 P4b): two lanes (alpha, tiny)
// yield for a third model's request, and a fresh tiny request that queued
// while tiny's slots were held is no substitute: it runs only after tiny's
// own continuation took its slot back.
TEST_F(ServerTest, LanesPausedTogetherKeepTheirSlotsFromAFreshRequestOfEither) {
  api::ServerOptions options;
  options.switching.quantum = std::chrono::milliseconds(50);
  options.keepalive = std::chrono::milliseconds(20);
  StartCooperative(options);
  cooperative_->second_model.store(true);
  cooperative_->concurrent_tiny.store(true);
  cooperative_->pause_units.store(true);
  const int original = Open();
  ASSERT_TRUE(llmp::runtime::http::WriteAll(original, Post(Chat("long", R"(,"max_tokens":80)"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->polls.load() != 0; }));
  const int held = Open();
  ASSERT_TRUE(llmp::runtime::http::WriteAll(
      held, Post(Chat("held", R"(,"stream":true,"max_tokens":60)", "tiny"))));
  std::string held_received;
  ReadUntil(held, held_received, ": keepalive");
  ASSERT_THAT(held_received, HasSubstr(": keepalive"));
  cooperative_->release.store(true);
  ASSERT_TRUE(WaitFor([&] { return cooperative_->mixed_units.load() != 0; }));
  // Both lanes' slots are taken: a fresh tiny request waits at the head.
  cooperative_->capacity.store(2);
  const int fresh = Open();
  ASSERT_TRUE(llmp::runtime::http::WriteAll(
      fresh, Post(Chat("fresh", R"(,"stream":true,"max_tokens":4)", "tiny"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->capacity_deferrals.load() != 0; }));
  // Another model's request (served serially): both lanes pause for it.
  const int other = Open();
  ASSERT_TRUE(llmp::runtime::http::WriteAll(other, Post(Chat("other", "", "plain"))));
  std::string pending;
  EXPECT_THAT(ReadResponse(other, pending), StartsWith("HTTP/1.1 200 "));
  EXPECT_THAT(ReadResponse(original, pending), HasSubstr(R"("completion_tokens":80)"));
  ReadUntil(held, held_received, "data: [DONE]\n\n");
  EXPECT_EQ(ContentBytes(held_received), 60U);
  std::string fresh_received;
  ReadUntil(fresh, fresh_received, "data: [DONE]\n\n");
  EXPECT_EQ(ContentBytes(fresh_received), 4U);
  EXPECT_GE(cooperative_->yielded.load(), 2U);
  const auto log = cooperative_->StartLog();
  const auto resumed = std::ranges::find(log, "tiny+");
  ASSERT_NE(resumed, log.end()) << "tiny's continuation never resumed";
  // tiny's starts: the held request, its continuation, then the fresh one.
  EXPECT_EQ(std::ranges::count(log.begin(), resumed, std::string("tiny")), 1)
      << "a fresh tiny request took tiny's held slot before its continuation";
  EXPECT_EQ(std::ranges::count(resumed, log.end(), std::string("tiny")), 1);
  for (const int fd : {original, held, fresh, other}) (void)::close(fd);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

TEST_F(ServerTest, ASubstituteCohortBatchesReadyPeersAndYieldsBeforeCompletion) {
  api::ServerOptions options;
  options.switching.quantum = std::chrono::milliseconds(50);
  options.keepalive = std::chrono::milliseconds(20);
  StartCooperative(options);
  cooperative_->second_model.store(true);
  cooperative_->pause_units.store(true);
  cooperative_->pause_substitute.store(true);
  const int original = Open();
  ASSERT_TRUE(llmp::runtime::http::WriteAll(original, Post(Chat("long", R"(,"max_tokens":80)"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->polls.load() != 0; }));
  std::array<int, 2> substitutes{Open(), Open()};
  std::array<std::string, 2> received;
  for (std::size_t i = 0; i < substitutes.size(); ++i) {
    ASSERT_TRUE(llmp::runtime::http::WriteAll(
        substitutes[i], Post(Chat("substitute", R"(,"stream":true,"max_tokens":20)", "tiny"))));
    // A queued keepalive proves each peer is ready before admission.
    ReadUntil(substitutes[i], received[i], ": keepalive");
    ASSERT_THAT(received[i], HasSubstr(": keepalive"));
  }
  cooperative_->release.store(true);
  ASSERT_TRUE(WaitFor([&] { return cooperative_->substitute_entered.load(); }));
  ASSERT_EQ(cooperative_->tiny_peak.load(), 2U);
  const int later = Open();
  ASSERT_TRUE(llmp::runtime::http::WriteAll(
      later, Post(Chat("later", R"(,"stream":true,"max_tokens":20)", "tiny"))));
  std::string later_received;
  ReadUntil(later, later_received, ": keepalive");
  ASSERT_THAT(later_received, HasSubstr(": keepalive"));
  cooperative_->release_substitute.store(true);
  for (std::size_t i = 0; i < substitutes.size(); ++i) {
    ReadUntil(substitutes[i], received[i], "data: [DONE]\n\n");
    EXPECT_EQ(ContentBytes(received[i]), 20U);
    (void)::close(substitutes[i]);
  }
  ASSERT_TRUE(WaitFor([&] { return cooperative_->resumed.load() != 0; }));
  // Original resumes before the later tiny request can form another turn.
  EXPECT_EQ(cooperative_->tiny_started_at_first_resume.load(), 2U);
  EXPECT_GT(cooperative_->tiny_ticks_at_first_resume.load(), 0U);
  EXPECT_LT(cooperative_->tiny_ticks_at_first_resume.load(), 20U);
  EXPECT_GT(cooperative_->tiny_switch_attempts.load(), 0U);
  std::string pending;
  EXPECT_THAT(ReadResponse(original, pending), HasSubstr(R"("completion_tokens":80)"));
  ReadUntil(later, later_received, "data: [DONE]\n\n");
  EXPECT_EQ(ContentBytes(later_received), 20U);
  (void)::close(original);
  (void)::close(later);
  EXPECT_GT(cooperative_->tiny_switch_attempts.load(), 0U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

TEST_F(ServerTest, ASubstituteWithoutModelYieldStillYieldsItsReaderToSuspendedMembers) {
  api::ServerOptions options;
  options.switching.quantum = std::chrono::milliseconds(50);
  options.yield_after = std::chrono::milliseconds(50);
  options.intake.stream_buffer = std::size_t{64} << 10U;
  StartCooperative(options);
  cooperative_->second_model.store(true);
  // Some work cannot yet pause for a model switch; reader backpressure
  // must still park it while the public queue is empty.
  cooperative_->tiny_switchable.store(false);
  const int original = Open();
  ASSERT_TRUE(llmp::runtime::http::WriteAll(original, Post(Chat("long", R"(,"max_tokens":80)"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  const int slow = Open(4096);
  ASSERT_TRUE(llmp::runtime::http::WriteAll(
      slow, Post(Chat("pour", R"(,"stream":true,"max_tokens":2000)", "tiny"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->paused_units.load() != 0; }));
  std::string pending;
  EXPECT_THAT(ReadResponse(original, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":80)")));
  EXPECT_EQ(cooperative_->resumed.load(), 1U);  // only the original; tiny is parked
  EXPECT_EQ(cooperative_->yielded.load(), 2U);  // one model pause, one reader yield
  (void)::close(original);
  linger reset{.l_onoff = 1, .l_linger = 0};
  ASSERT_EQ(::setsockopt(slow, SOL_SOCKET, SO_LINGER, &reset, sizeof reset), 0);
  (void)::close(slow);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

// D-102's hang recovery: work under way with nothing moving at all (no
// beat, no backend activity) for `hang`, past its unit's allowance, is a
// confirmed hang; with the driver outside any node wait no cancellation
// reaches it, so the ladder's last resort runs (rung 3), once; activity
// (the node's progress) keeps a long unit from being one.
TEST_F(ServerTest, AConfirmedHangIsToldOnceAndActivityIsProgress) {
  Stop();
  std::atomic<int> hangs{0};
  std::atomic<std::uint64_t> activity{0};
  std::atomic<bool> moving{true};
  api::ServerOptions options;
  options.hang = std::chrono::milliseconds(400);
  options.stall = std::chrono::milliseconds(100);  // the unit's allowance
  options.activity = [&activity] { return activity.load(); };
  options.on_hang = [&hangs](const std::string& why) {
    EXPECT_THAT(why, HasSubstr("hang_seconds"));
    ++hangs;
  };
  backend_.release.store(false);  // Stop released the first server's backend
  Start(options);
  std::jthread mover([&](const std::stop_token& stop) {
    while (!stop.stop_requested()) {
      if (moving.load()) {
        ++activity;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  });
  const int fd = Connect(Post(Chat("hang")));
  WaitStarted();
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));
  EXPECT_EQ(hangs.load(), 0);  // its unit is long, but pages move
  moving.store(false);
  EXPECT_TRUE(WaitFor([&] { return hangs.load() == 1; }));
  backend_.release.store(true);
  std::string pending;
  EXPECT_THAT(ReadResponse(fd, pending), StartsWith("HTTP/1.1 200 "));
  (void)::close(fd);
  std::this_thread::sleep_for(std::chrono::milliseconds(600));
  EXPECT_EQ(hangs.load(), 1);  // once, and never while idle
  Stop();                      // before what the options borrow goes
}

// Rung 1 through the chat route: a unit hung in a node wait is cancelled
// once the ladder confirms it; the cancellation drains, the request fails
// alone, the ladder watches again and the next request is served. No last
// resort runs.
TEST_F(ServerTest, AHungNodeWaitIsCancelledAndTheRouteGoesOn) {
  Stop();
  std::atomic<std::uint64_t> activity{0};
  std::atomic<int> restarts{0};
  llmp::runtime::HangLadder ladder(std::chrono::milliseconds(400),
                                   std::chrono::steady_clock::now());
  ladder.set_last_resort([&restarts](const std::string& /*why*/) { ++restarts; });
  api::ServerOptions options;
  options.ladder = &ladder;
  options.activity = [&activity] { return activity.load(); };
  options.stall = std::chrono::milliseconds(100);
  backend_.ladder = &ladder;
  backend_.activity = &activity;
  backend_.release.store(false);
  Start(options);
  const std::string failed = Exchange(Post(Chat("hangwait")));
  EXPECT_THAT(failed, AllOf(StartsWith("HTTP/1.1 503 "), HasSubstr("backend_hung")));
  EXPECT_EQ(ladder.cancels(), 1U);
  EXPECT_TRUE(WaitFor([&] { return ladder.drained() == 1; }));
  EXPECT_EQ(ladder.rung(), llmp::runtime::HangLadder::Rung::kWatching);
  EXPECT_THAT(Exchange(Post(Chat("hello"))), StartsWith("HTTP/1.1 200 "));
  EXPECT_EQ(restarts.load(), 0);
  Stop();  // before what the options borrow goes
  backend_.ladder = nullptr;
  backend_.activity = nullptr;
}

// Backpressure in a cohort (D-102): a stream whose client stops reading is
// left out of the units while the others go on; with every member waiting
// for its client, the server waits for one to read (a kPaused unit), and
// the watchdog sees a pause. The paused stream completes, whole, once read.
TEST_F(ServerTest, CooperativeBackpressurePausesOnlyTheSlowReader) {
  api::ServerOptions options;
  options.intake.stream_buffer = std::size_t{64} << 10U;
  options.stall = std::chrono::milliseconds(200);
  StartCooperative(options);
  const int slow = Open(4096);
  ASSERT_TRUE(llmp::runtime::http::WriteAll(
      slow, Post(Chat("pour", R"(,"stream":true,"max_tokens":2000)"))));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->paused_units.load() != 0; }));
  EXPECT_TRUE(WaitFor([&] { return BackendHealth().phase == llmp::runtime::Phase::kPaused; }));
  // Another request joins and finishes while the slow one waits.
  const std::string fast = Exchange(Post(Chat("short", R"(,"max_tokens":20)")));
  EXPECT_THAT(fast, AllOf(StartsWith("HTTP/1.1 200 "),
                          HasSubstr(R"("content":")" + std::string(20, 'x') + "\"")));
  EXPECT_GT(cooperative_->paused_skips.load(), 0U);
  std::this_thread::sleep_for(std::chrono::milliseconds(600));  // three stall times
  EXPECT_TRUE(BackendHealth().healthy);
  EXPECT_EQ(BackendHealth().stalls, 0U);
  // The slow reader reads: the rest arrives, then [DONE].
  std::string streamed;
  ReadUntil(slow, streamed, "data: [DONE]\n\n");
  EXPECT_GE(static_cast<std::size_t>(std::ranges::count(streamed, 'x')), std::size_t{2000} * 8192);
  (void)::close(slow);
  ASSERT_TRUE(WaitFor([&] { return cooperative_->destroyed.load() == 2; }));
  EXPECT_EQ(cooperative_->cancelled.load(), 0U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

TEST(PromptTokens, ChargeFollowsTheLastSharedOwner) {
  llmp::runtime::RequestMemory memory(4096);
  std::vector<std::int32_t> tokens(100, 42);
  tokens.reserve(200);
  const auto bytes = sizeof(api::PromptTokens) + tokens.capacity() * sizeof(std::int32_t);
  auto first = api::PromptTokens::Hold(std::move(tokens), memory);
  ASSERT_TRUE(first.has_value());
  EXPECT_EQ(memory.used(), bytes);
  auto continuation = *first;
  first->reset();
  EXPECT_EQ(memory.used(), bytes);
  EXPECT_EQ(continuation->values(), std::vector<std::int32_t>(100, 42));
  continuation.reset();
  EXPECT_EQ(memory.used(), 0U);
  auto refused = api::PromptTokens::Hold(std::vector<std::int32_t>(2048), memory);
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().status, 413);
  EXPECT_EQ(memory.used(), 0U);
}

TEST_F(ServerTest, KeepalivesDoNotGrowAPausedReadersOutput) {
  api::ServerOptions options;
  options.intake.stream_buffer = std::size_t{64} << 10U;
  options.keepalive = std::chrono::milliseconds(1);
  StartCooperative(options);
  const int slow = Open(4096);
  ASSERT_TRUE(llmp::runtime::http::WriteAll(
      slow, Post(Chat("pour", R"(,"stream":true,"max_tokens":2000)"))));
  ASSERT_TRUE(WaitFor([&] { return BackendHealth().phase == llmp::runtime::Phase::kPaused; }));
  // Generation stops for good only once the socket and the kernel's
  // buffers behind it take no more. How much they take, and when, is the
  // host's: on WSL2 the first zero-window probe (TCP's 200 ms minimum
  // timeout after the window closed) drains another ~46 KB about 100 ms
  // into the pause, and eight more advances run before it pauses for good
  // (F31, RE-128). So wait, polling, until a window past that probe
  // (500 ms, 500 keepalive intervals) sees no advance and no drain; the
  // stream must still be paused then (not finished), and stay so while
  // more intervals pass with no reader. Comments must not grow the
  // pending buffer.
  using Clock = std::chrono::steady_clock;
  unsigned advances = cooperative_->advances.load();
  std::size_t pending = server_->output_bytes();
  Clock::time_point quiet_since = Clock::now();
  ASSERT_TRUE(WaitFor([&] {
    const unsigned now_advances = cooperative_->advances.load();
    const std::size_t now_pending = server_->output_bytes();
    if (now_advances != advances || now_pending < pending) quiet_since = Clock::now();
    advances = now_advances;
    pending = now_pending;
    return Clock::now() - quiet_since >= std::chrono::milliseconds(500);
  }));
  ASSERT_EQ(BackendHealth().phase, llmp::runtime::Phase::kPaused);
  ASSERT_GT(pending, options.intake.stream_buffer);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_EQ(cooperative_->advances.load(), advances);
  EXPECT_EQ(BackendHealth().phase, llmp::runtime::Phase::kPaused);
  EXPECT_LE(server_->output_bytes(), pending);
  (void)::close(slow);
  ASSERT_TRUE(WaitFor([&] { return cooperative_->destroyed.load() == 1; }));
}

TEST_F(ServerTest, CooperativeDeadlinesDoNotEndAnotherRequestsStream) {
  api::ServerOptions options;
  options.deadline_cap = std::chrono::milliseconds(100);
  options.stall = std::chrono::seconds(2);
  StartCooperative(options);
  const int timed = Connect(Post(Chat("timed", R"(,"max_tokens":100)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  const int streamed = Connect(Post(Chat("stream", R"(,"stream":true,"max_tokens":30)")));
  std::string pending;
  EXPECT_THAT(ReadResponse(timed, pending),
              AllOf(StartsWith("HTTP/1.1 504 "), HasSubstr("deadline")));
  pending.clear();
  EXPECT_THAT(ReadResponse(streamed, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr("data: [DONE]")));
  for (const int fd : {timed, streamed}) {
    (void)::close(fd);
  }
  ASSERT_TRUE(WaitFor([&] { return cooperative_->destroyed.load() == 2; }));
  EXPECT_EQ(cooperative_->cancelled.load(), 1U);
  EXPECT_EQ(BackendHealth().stalls, 0U);
}

TEST_F(ServerTest, CooperativeCohortDrainsBeforeSerialFallbackAndLaterRefill) {
  StartCooperative();
  cooperative_->pause_units.store(true);
  const int first = Connect(Post(Chat("long", R"(,"max_tokens":10)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  const int serial = Connect(Post(Chat("serial", R"(,"cooperative_fifo_marker":true)")));
  // The diagnostic route authenticates that this whole request was parsed
  // before a later eligible one is sent; the driver is still blocked.
  ASSERT_TRUE(WaitFor([&] {
    return Exchange("GET /llmp/v1/ignored-fields HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .contains("cooperative_fifo_marker");
  }));
  const int later = Connect(Post(Chat("later", R"(,"max_tokens":4)")));
  cooperative_->release.store(true);
  std::string pending;
  for (const int fd : {first, serial, later}) {
    EXPECT_THAT(ReadResponse(fd, pending), StartsWith("HTTP/1.1 200 "));
    (void)::close(fd);
  }
  EXPECT_TRUE(cooperative_->later_after_serial.load());
  EXPECT_EQ(cooperative_->peak.load(), 1U);
  EXPECT_EQ(backend_.chat_calls.load(), 1U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
  EXPECT_THAT(Exchange(Post(Chat("defer"))),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("content":"defer")")));
  EXPECT_EQ(cooperative_->deferrals.load(), 1U);
  EXPECT_EQ(backend_.chat_calls.load(), 2U);
}

TEST_F(ServerTest, CooperativeChannelPollingCannotHideAGlobalStall) {
  api::ServerOptions options;
  options.stall = std::chrono::milliseconds(200);
  options.stall_fails = true;
  StartCooperative(options);
  const int first = Connect(Post(Chat("long", R"(,"max_tokens":100)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  const int second = Connect(Post(Chat("long", R"(,"max_tokens":100)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->peak.load() == 2; }));
  cooperative_->pause_units.store(true);
  ASSERT_TRUE(WaitFor([&] { return cooperative_->polls.load() != 0; }));
  const int queued = Connect(Post(Chat("serial")));
  std::string pending;
  for (const int fd : {first, second}) {
    EXPECT_THAT(ReadResponse(fd, pending),
                AllOf(StartsWith("HTTP/1.1 504 "), HasSubstr("backend_stalled")));
    (void)::close(fd);
  }
  EXPECT_THAT(ReadResponse(queued, pending),
              AllOf(StartsWith("HTTP/1.1 503 "), HasSubstr("backend_unresponsive")));
  (void)::close(queued);
  EXPECT_FALSE(BackendHealth().healthy);
  EXPECT_EQ(cooperative_->destroyed.load(), 0U);
  cooperative_->release.store(true);
  ASSERT_TRUE(
      WaitFor([&] { return cooperative_->destroyed.load() == 2 && BackendHealth().healthy; }));
  EXPECT_EQ(cooperative_->cancelled.load(), 2U);
  EXPECT_THAT(Exchange(Post(Chat("serial"))), StartsWith("HTTP/1.1 200 "));
}

TEST_F(ServerTest, CooperativeFaultKeepsBorrowedFramesUntilRetirementCompletes) {
  StartCooperative();
  cooperative_->fail_unit.store(true);
  cooperative_->pause_retirement.store(true);
  const int fd = Connect(Post(Chat("fault", R"(,"max_tokens":4)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->retirement_entered.load(); }));
  EXPECT_EQ(cooperative_->live.load(), 1U);
  EXPECT_EQ(cooperative_->retired.load(), 0U);
  EXPECT_EQ(cooperative_->destroyed.load(), 0U);
  cooperative_->release_retirement.store(true);
  std::string pending;
  EXPECT_THAT(ReadResponse(fd, pending),
              AllOf(StartsWith("HTTP/1.1 500 "), HasSubstr("backend_failed")));
  (void)::close(fd);
  Stop();
  EXPECT_FALSE(result_.has_value());
  EXPECT_EQ(cooperative_->retired.load(), 1U);
  EXPECT_EQ(cooperative_->destroyed.load(), 1U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

TEST_F(ServerTest, CooperativeLiteralResponsesShareTheSocketBufferBudget) {
  constexpr std::string_view body =
      R"({"model":"alpha","prompt":"huge","max_tokens":0,"echo":true})";
  api::ServerOptions options;
  auto request = api::ParseCompletionRequest(body);
  ASSERT_TRUE(request.has_value());
  api::LiteralResult large;
  large.prompt_text.assign(std::size_t{4} << 20U, 'x');
  auto serialized =
      api::LiteralCompletionJson("cmpl-000000000000000000000000", 1000000000, *request, "", large,
                                 api::Finish::kStop, {.prompt_tokens = 4}, kResponse);
  ASSERT_TRUE(serialized.has_value());
  options.intake.request_capacity = kResponse;
  options.memory = std::make_shared<llmp::runtime::RequestMemory>(kResponse);
  const std::uint64_t others = kResponse - (serialized->capacity() + (serialized->capacity() / 2));
  ASSERT_TRUE(options.memory->TryCharge(others));
  StartCooperative(options);
  if (!server_.has_value()) {
    ADD_FAILURE() << "the cooperative response-budget server did not start";
    return;
  }
  auto& server = *server_;
  llmp::runtime::http::Fd slow(Open(4096));
  ASSERT_TRUE(llmp::runtime::http::WriteAll(slow.get(), Literal(body)));
  ASSERT_TRUE(WaitFor([&] { return server.response_bytes() >= others + serialized->capacity(); }));
  EXPECT_LE(server.response_bytes(), kResponse);
  EXPECT_THAT(Exchange(Literal(body)),
              AllOf(StartsWith("HTTP/1.1 503 "), HasSubstr("request_memory_busy")));
  EXPECT_LE(server.response_bytes(), kResponse);
  linger reset{.l_onoff = 1, .l_linger = 0};
  (void)::setsockopt(slow.get(), SOL_SOCKET, SO_LINGER, &reset, sizeof reset);
  slow = llmp::runtime::http::Fd();
  ASSERT_TRUE(WaitFor([&] { return server.response_bytes() == others; }));
  EXPECT_THAT(Exchange(Literal(body)), StartsWith("HTTP/1.1 200 "));
  ASSERT_TRUE(WaitFor([&] { return server.response_bytes() == others; }));
  EXPECT_FALSE(cooperative_->early_destruction.load());
  Stop();
  options.memory->Release(others);
}

TEST_F(ServerTest, CooperativeShutdownRetiresEveryActiveRequest) {
  StartCooperative();
  const int first = Connect(Post(Chat("long", R"(,"max_tokens":100)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  const int second = Connect(Post(Chat("long", R"(,"max_tokens":100)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->peak.load() == 2; }));
  const std::uint64_t one = 1;
  (void)!::write(wake_, &one, sizeof one);
  std::string pending;
  for (const int fd : {first, second}) {
    EXPECT_THAT(ReadResponse(fd, pending),
                AllOf(StartsWith("HTTP/1.1 503 "), HasSubstr("Connection: close\r\n")));
    (void)::close(fd);
  }
  Stop();
  EXPECT_TRUE(result_.has_value());
  EXPECT_EQ(cooperative_->retired.load(), 2U);
  EXPECT_EQ(cooperative_->destroyed.load(), 2U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

TEST_F(ServerTest, CooperativeRefusedIntakeCannotStarveAnExistingDecode) {
  StartCooperative();
  cooperative_->pause_units.store(true);
  const int first = Connect(Post(Chat("long", R"(,"max_tokens":20)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  std::array<int, 16> rejected{};
  for (int& fd : rejected) {
    fd = Connect(Post(Chat("bad")));
  }
  cooperative_->release.store(true);
  std::string pending;
  for (const int fd : rejected) {
    EXPECT_THAT(ReadResponse(fd, pending), StartsWith("HTTP/1.1 400 "));
    (void)::close(fd);
  }
  EXPECT_THAT(ReadResponse(first, pending),
              AllOf(StartsWith("HTTP/1.1 200 "), HasSubstr(R"("completion_tokens":20)")));
  (void)::close(first);
  EXPECT_EQ(cooperative_->rejections.load(), rejected.size());
  EXPECT_LE(cooperative_->rejections_between_units.load(), api::kMaxActiveRequests);
  EXPECT_EQ(backend_.chat_calls.load(), 0U);
  EXPECT_FALSE(cooperative_->early_destruction.load());
}

TEST_F(ServerTest, AnswersAnAnthropicMessage) {
  const std::string body = R"({
    "model": "alpha",
    "max_tokens": 16,
    "messages": [{"role": "user", "content": "Hello"}]
  })";
  const std::string raw = Exchange(PostMessages(body));
  EXPECT_THAT(raw, StartsWith("HTTP/1.1 200 "));
  EXPECT_THAT(raw, HasSubstr("llmp-inference-version:"));
  const std::string json_body = BodyOf(raw);
  auto doc = json::Parse(json_body);
  ASSERT_TRUE(doc.has_value()) << json_body;
  EXPECT_EQ(In(doc->root(), {"id"}).string().substr(0, 4), "msg_");
  EXPECT_EQ(In(doc->root(), {"type"}).string(), "message");
  EXPECT_EQ(In(doc->root(), {"role"}).string(), "assistant");
  EXPECT_EQ(In(doc->root(), {"stop_reason"}).string(), "end_turn");
  ASSERT_EQ(In(doc->root(), {"content"}).size(), 2U);
  EXPECT_EQ(In(doc->root(), {"content"}).at(0).find("type")->string(), "thinking");
  EXPECT_EQ(In(doc->root(), {"content"}).at(0).find("thinking")->string(), "hmm");
  EXPECT_EQ(In(doc->root(), {"content"}).at(1).find("text")->string(), "Hello");
}

TEST_F(ServerTest, StreamsAnAnthropicMessage) {
  const std::string body = R"({
    "model": "alpha",
    "max_tokens": 16,
    "stream": true,
    "messages": [{"role": "user", "content": "Hi"}]
  })";
  const std::string raw = Exchange(PostMessages(body));
  EXPECT_THAT(raw, StartsWith("HTTP/1.1 200 "));
  EXPECT_THAT(raw, HasSubstr("Content-Type: text/event-stream"));
  EXPECT_THAT(raw, HasSubstr("event: message_start"));
  EXPECT_THAT(raw, HasSubstr("event: content_block_start"));
  EXPECT_THAT(raw, HasSubstr("event: content_block_delta"));
  EXPECT_THAT(raw, HasSubstr("text_delta"));
  EXPECT_THAT(raw, HasSubstr("event: content_block_stop"));
  EXPECT_THAT(raw, HasSubstr("event: message_delta"));
  EXPECT_THAT(raw, HasSubstr("event: message_stop"));
}

TEST_F(ServerTest, CountsTokensOnMessagesRoute) {
  const std::string body = R"({
    "model": "alpha",
    "messages": [{"role": "user", "content": "Count me"}]
  })";
  const std::string raw = Exchange(PostCountTokens(body));
  EXPECT_THAT(raw, StartsWith("HTTP/1.1 200 "));
  const std::string json_body = BodyOf(raw);
  auto doc = json::Parse(json_body);
  ASSERT_TRUE(doc.has_value()) << json_body;
  EXPECT_EQ(In(doc->root(), {"input_tokens"}).int64(), 8);
  EXPECT_EQ(backend_.chat_calls.load(), 0U);
  EXPECT_EQ(backend_.count_tokens_calls.load(), 1U);
}

TEST_F(ServerTest, ServesAnthropicModelsShapeWhenRequested) {
  // GET /v1/models with anthropic-version header
  std::string pending;
  int fd = Connect(
      "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nanthropic-version: 2023-06-01\r\n\r\n");
  std::string response = ReadResponse(fd, pending);
  (void)::close(fd);
  EXPECT_THAT(response, StartsWith("HTTP/1.1 200 "));
  std::string body = BodyOf(response);
  auto doc = json::Parse(body);
  ASSERT_TRUE(doc.has_value()) << body;
  EXPECT_TRUE(doc->root().find("data").has_value());
  EXPECT_TRUE(doc->root().find("has_more").has_value());
  EXPECT_EQ(In(doc->root(), {"data"}).at(0).find("display_name")->string(), "Alpha Model");

  // GET /v1/models/alpha with x-api-key header
  fd = Connect("GET /v1/models/alpha HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: test\r\n\r\n");
  response = ReadResponse(fd, pending);
  (void)::close(fd);
  EXPECT_THAT(response, StartsWith("HTTP/1.1 200 "));
  body = BodyOf(response);
  auto doc_model = json::Parse(body);
  ASSERT_TRUE(doc_model.has_value()) << body;
  EXPECT_EQ(In(doc_model->root(), {"type"}).string(), "model");
  EXPECT_EQ(In(doc_model->root(), {"id"}).string(), "alpha");
  EXPECT_EQ(In(doc_model->root(), {"display_name"}).string(), "Alpha Model");
}

TEST_F(ServerTest, AnthropicErrorsFormattedWithEnvelope) {
  // Refusal on /v1/messages returns Anthropic error shape
  const std::string body = R"({
    "model": "nonexistent",
    "max_tokens": 10,
    "messages": [{"role": "user", "content": "hi"}]
  })";
  const std::string raw = Exchange(PostMessages(body));
  EXPECT_THAT(raw, StartsWith("HTTP/1.1 404 "));
  const std::string json_body = BodyOf(raw);
  auto doc = json::Parse(json_body);
  ASSERT_TRUE(doc.has_value()) << json_body;
  EXPECT_EQ(In(doc->root(), {"type"}).string(), "error");
  EXPECT_EQ(In(doc->root(), {"error", "type"}).string(), "not_found_error");

  // Empty anthropic-version returns 400
  const std::string empty_ver = Exchange(PostMessages(body, "anthropic-version: \r\n"));
  EXPECT_THAT(empty_ver, StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(BodyOf(empty_ver), HasSubstr("anthropic-version header must not be empty"));
}

TEST_F(ServerTest, AnswersASystemOneDecision) {
  const std::string body = R"({
    "model": "alpha",
    "state": "The user is asking about order #12345.",
    "questions": {
      "q_refund": {
        "type": "noul",
        "prompt": "Is this a refund request?"
      },
      "q_topic": {
        "type": "choice",
        "prompt": "Topic category?",
        "options": ["billing", "technical", "general"]
      },
      "q_priority": {
        "type": "score",
        "prompt": "Priority level 1 to 3",
        "criteria": ["low", "normal", "high"]
      }
    }
  })";

  const std::string raw = Exchange(PostSystemOne(body));
  EXPECT_THAT(raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(raw, HasSubstr("Content-Type: application/json\r\n"));
  const std::string json_body = BodyOf(raw);
  auto doc = json::Parse(json_body);
  ASSERT_TRUE(doc.has_value()) << json_body;
  // TypeSafe's SystemOneResponse: answers keyed by question, usage in
  // input and output tokens.
  EXPECT_EQ(In(doc->root(), {"model"}).string(), "alpha");
  const json::Value answers = In(doc->root(), {"answers"});
  ASSERT_EQ(answers.size(), 3U);
  EXPECT_EQ(In(answers, {"q_refund", "type"}).string(), "noul");
  EXPECT_TRUE(In(answers, {"q_refund", "noul"}).is_number());
  EXPECT_EQ(In(answers, {"q_topic", "type"}).string(), "choice");
  EXPECT_TRUE(In(answers, {"q_topic", "choice"}).is_string());
  EXPECT_EQ(In(answers, {"q_topic", "probabilities"}).size(), 3U);
  EXPECT_EQ(In(answers, {"q_priority", "type"}).string(), "score");
  EXPECT_EQ(In(answers, {"q_priority", "legend"}).size(), 3U);
  EXPECT_EQ(In(doc->root(), {"usage", "input_tokens"}).int64().value_or(0), 42);
  EXPECT_EQ(backend_.decide_calls.load(), 1U);
}

TEST_F(ServerTest, SystemOneRefusesContextLengthExceeded) {
  // tiny model has render_bytes = 128
  std::string long_state(300, 'x');
  const std::string body = std::format(R"({{
    "model": "tiny",
    "state": "{}",
    "questions": {{"q1": {{"type": "noul", "prompt": "check"}}}}
  }})",
                                       long_state);

  const std::string raw = Exchange(PostSystemOne(body));
  EXPECT_THAT(raw, StartsWith("HTTP/1.1 400 "));
  const std::string json_body = BodyOf(raw);
  auto doc = json::Parse(json_body);
  ASSERT_TRUE(doc.has_value()) << json_body;
  EXPECT_EQ(In(doc->root(), {"error", "code"}).string(), "context_length_exceeded");
  EXPECT_EQ(In(doc->root(), {"error", "param"}).string(), "state");
}

TEST_F(ServerTest, ServesImageGenerationsAndEdits) {
  // POST /v1/images/generations
  const std::string gen_body =
      R"({"model":"image","prompt":"a futuristic city","size":"1000x500"})";
  const std::string gen_raw = Exchange(PostPath("/v1/images/generations", gen_body));
  EXPECT_THAT(gen_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(gen_raw, HasSubstr("Content-Type: application/json\r\n"));
  const std::string gen_json = BodyOf(gen_raw);
  auto gen_doc = json::Parse(gen_json);
  ASSERT_TRUE(gen_doc.has_value()) << gen_json;
  EXPECT_EQ(In(gen_doc->root(), {"created"}).int64(), 1234567890);
  EXPECT_EQ(In(gen_doc->root(), {"data"}).size(), 1U);
  EXPECT_EQ(backend_.generate_images_calls.load(), 1U);

  // POST /v1/images/edits
  std::vector<std::uint8_t> rgb_pixels(16 * 16 * 3, 100);
  auto png = llmp::model::EncodePng(rgb_pixels, 3, 16, 16);
  ASSERT_TRUE(png.has_value());
  std::string b64_img = api::Base64Encode(*png);
  const std::string edit_body =
      std::format(R"({{"model":"image","prompt":"add neon lights","image":"{}"}})", b64_img);
  const std::string edit_raw = Exchange(PostPath("/v1/images/edits", edit_body));
  EXPECT_THAT(edit_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(backend_.generate_images_calls.load(), 2U);
}

TEST(ApiMediaRoutes, StretchMaintainsToneAndChangesDuration) {
  std::vector<float> tone(16000);
  for (std::size_t i = 0; i < tone.size(); ++i)
    tone[i] = std::sin(6.2831853F * 440.F * static_cast<float>(i) / 16000.F);
  for (float speed : {0.25F, 0.75F, 1.5F, 4.F}) {
    auto result = api::StretchSpeech(tone, 16000, speed);
    ASSERT_TRUE(result);
    const auto& samples = *result;
    ASSERT_NEAR(static_cast<double>(samples.size()), 16000. / speed, 1.);
    int cycles = 0;
    for (std::size_t i = 1; i < samples.size(); ++i)
      if (samples[i - 1] < 0 && samples[i] >= 0) ++cycles;
    EXPECT_NEAR(cycles * 16000. / static_cast<double>(samples.size()), 440., 8.);
  }
  auto cancelled = api::StretchSpeech(tone, 16000, 2.F, [] { return false; });
  ASSERT_FALSE(cancelled);
  EXPECT_EQ(cancelled.error().status, 499);
}
TEST(ApiMediaRoutes, ShortAndInvalidSpeech) {
  auto empty = api::StretchSpeech({}, 16000, 4.F);
  ASSERT_TRUE(empty);
  EXPECT_TRUE(empty->empty());
  std::vector<float> clip{0.5F};
  auto one = api::StretchSpeech(clip, 16000, 4.F);
  ASSERT_TRUE(one);
  EXPECT_EQ(*one, clip);
  clip = {0, 0.25F, 0.5F, 0.75F, 1};
  for (float speed : {0.5F, 2.F}) {
    auto result = api::StretchSpeech(clip, 16000, speed);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->front(), 0);
    EXPECT_EQ(result->back(), 1);
  }
  clip.back() = std::numeric_limits<float>::quiet_NaN();
  auto bad = api::StretchSpeech(clip, 16000, 4.F);
  ASSERT_FALSE(bad);
  EXPECT_EQ(bad.error().status, 500);
}
TEST_F(ServerTest, SpeechSpeedAndStreaming) {
  EXPECT_THAT(
      Exchange(PostPath("/v1/audio/speech",
                        R"({"model":"alpha","input":"test","stream":null,"stream_format":null})")),
      StartsWith("HTTP/1.1 200"));
  auto blocks =
      Exchange(PostPath("/v1/audio/speech", R"({"model":"alpha","input":"blocks","stream":true})"));
  EXPECT_THAT(blocks, HasSubstr("Transfer-Encoding: chunked"));
  EXPECT_EQ(BodyOf(blocks), std::string(32774, 'B'));
  for (auto value : {"null", "0.25", "4.0", "1.5"}) {
    auto body = std::format(
        R"({{"model":"alpha","input":"test","speed":{},"stream":true,"stream_format":"audio","response_format":"pcm"}})",
        value);
    auto parsed = api::ParseAudioSpeechRequest(body);
    ASSERT_TRUE(parsed);
    if (std::string_view(value) == "null") EXPECT_EQ(parsed->speed, 1.F);
    auto raw = Exchange(PostPath("/v1/audio/speech", body));
    EXPECT_THAT(raw, AllOf(StartsWith("HTTP/1.1 200"), HasSubstr("Transfer-Encoding: chunked"),
                           HasSubstr("audio/pcm")));
    EXPECT_EQ(BodyOf(raw), std::string(64, 'B'));
  }
  for (auto value : {"0.249", "4.01", "true", R"("1")", "[]"}) {
    EXPECT_THAT(
        Exchange(PostPath("/v1/audio/speech",
                          std::format(R"({{"model":"alpha","input":"test","speed":{}}})", value))),
        StartsWith("HTTP/1.1 400"));
  }
}
TEST(ApiMediaRoutes, SentenceBoundariesPreserveDecimalsAndUtf8) {
  api::AudioSpeechRequest request;
  request.input = "It costs 3.14.  Next?! 中文。終わり！";
  request.stream = true;
  for (const std::string_view format : {"pcm", "mp3", "ogg", "opus", "aac", "wav", "flac", "m4a"}) {
    auto part = request;
    part.response_format = format;
    part.NextSentence();
    if (part.response_format == "wav" || part.response_format == "flac" ||
        part.response_format == "m4a") {
      EXPECT_EQ(part.SpeechText(), request.input);
    } else {
      EXPECT_EQ(part.SpeechText(), "It costs 3.14.");
      for (const std::string_view sentence : {"Next?!", "中文。", "終わり！"}) {
        ASSERT_TRUE(part.MoreSpeech());
        part.NextSentence();
        EXPECT_EQ(part.SpeechText(), sentence);
      }
    }
    EXPECT_FALSE(part.MoreSpeech());
  }
}

TEST(ApiMediaRoutes, SpeechSentenceBoundariesAndSeed) {
  const auto check = [](std::string_view text, std::initializer_list<std::string_view> parts) {
    SCOPED_TRACE(text);
    api::AudioSpeechRequest request;
    request.input = text;
    request.stream = true;
    request.response_format = "pcm";
    std::optional<std::uint64_t> seed;
    for (auto part : parts) {
      request.NextSentence();
      EXPECT_EQ(request.SpeechText(), part);
      if (parts.size() > 1) {
        ASSERT_TRUE(request.seed);
        if (!seed) seed = request.seed;
        EXPECT_EQ(request.seed, seed);
      }
    }
    EXPECT_FALSE(request.MoreSpeech());
  };
  check("本当！？はい。", {"本当！？", "はい。"});
  check("「終わり。」次。", {"「終わり。」", "次。"});
  check("そう。。。でも", {"そう。。。", "でも"});
  check("終…』）”’次", {"終…』）”’", "次"});
  check("Intro.\n---\nBody text.", {"Intro.", "---\nBody text."});
  check("The quick brown\nfox jumps", {"The quick brown\nfox jumps"});
  check("Hello\n\"World\"", {"Hello\n\"World\""});
  check("Hello\n\n\"World\"", {"Hello", "\"World\""});
  check("Hello\r\n\r\nWorld", {"Hello", "World"});
  check("---\n\nHello.\n\n👍\n\nBye. ”", {"---\n\nHello.", "👍\n\nBye. ”"});
  check("Hello. 👍", {"Hello. 👍"});
  check("Hello. ”. Bye.", {"Hello.", "”. Bye."});
  constexpr std::string_view sentence = "Dr. Smith met J. K. Rowling at 5 p.m. on Main St. today.";
  check(sentence, {sentence});
  check("1. Mr. vs. Mrs. Smith. 2. Ms. Green.", {"1. Mr. vs. Mrs. Smith.", "2. Ms. Green."});
  check("Prof. Li, e.g. here, i.e. now. Next.", {"Prof. Li, e.g. here, i.e. now.", "Next."});
  api::AudioSpeechRequest request;
  request.input = "First. Last.";
  request.stream = true;
  request.response_format = "pcm";
  request.seed = 0;
  request.NextSentence();
  request.NextSentence();
  EXPECT_EQ(request.seed, 0U);
}

TEST_F(ServerTest, SpeechEmptyIntermediateWaveformContinues) {
  const auto raw = Exchange(PostPath(
      "/v1/audio/speech",
      R"({"model":"alpha","input":"empty. Next.","response_format":"pcm","stream":true})"));
  EXPECT_EQ(BodyOf(raw), std::string(64, 'B'));
  EXPECT_EQ(backend_.synthesize_speech_calls.load(), 2U);
  EXPECT_TRUE(WaitFor([&] { return server_->request_memory().used() == 0; }));
}

TEST_F(ServerTest, SpeechSecondSentenceFailureClosesIncompleteStream) {
  const int fd = Connect(PostPath(
      "/v1/audio/speech",
      R"({"model":"alpha","input":"First. fail-second","response_format":"pcm","stream":true})"));
  std::string raw;
  while (Recv(fd, raw)) {
  }
  (void)::close(fd);
  EXPECT_THAT(raw, StartsWith("HTTP/1.1 200"));
  EXPECT_TRUE(raw.ends_with("40\r\n" + std::string(64, 'B') + "\r\n"));
  EXPECT_EQ(backend_.synthesize_speech_calls.load(), 2U);
  EXPECT_TRUE(WaitFor([&] { return server_->request_memory().used() == 0; }));
}

TEST_F(ServerTest, SpeechRequeuedSentenceSurvivesQueueDeadline) {
  // Stall the first waveform until a different request occupies the driver.
  backend_.release = false;
  const int fd = Connect(
      PostPath("/v1/audio/speech",
               R"({"model":"alpha","input":"pour. Next.","response_format":"pcm","stream":true})",
               "llmp-max-queue-wait: 1\r\n"));
  std::string buf;
  EXPECT_THAT(ReadUntil(fd, buf, "BBBB"), HasSubstr("audio/pcm"));
  const int blocker = Connect(Post(Chat("block")));
  WaitStarted();
  constexpr std::size_t bytes = 16U * 1024 * 1024;
  while (buf.size() < bytes && Recv(fd, buf)) {
  }
  EXPECT_GE(buf.size(), bytes);
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));
  backend_.release = true;
  EXPECT_EQ(BodyOf(ReadResponse(fd, buf)).size(), bytes + 64);
  EXPECT_EQ(backend_.synthesize_speech_calls.load(), 2U);
  (void)::close(blocker);
  (void)::close(fd);
  EXPECT_TRUE(WaitFor([&] { return server_->request_memory().used() == 0; }));
}

TEST_F(ServerTest, StreamedMp3JoinsFramesWithoutFileHeaders) {
  if (!llmp::chat::media::Available()) GTEST_SKIP() << "requires the media module";
  const auto raw = Exchange(PostPath(
      "/v1/audio/speech",
      R"({"model":"alpha","input":"codec. codec","response_format":"mp3","stream":true})"));
  ASSERT_THAT(raw, StartsWith("HTTP/1.1 200"));
  EXPECT_EQ(backend_.synthesize_speech_calls.load(), 2U);
  auto body = BodyOf(raw);
  ASSERT_GT(body.size(), 8U);
  EXPECT_TRUE(body.starts_with("\xff\xf3"));
  EXPECT_EQ(body.substr(0, body.size() / 2), body.substr(body.size() / 2));
}

TEST_F(ServerTest, SpeechFirstSentenceArrivesBeforeSecondFinishes) {
  backend_.release = false;
  const int fd = Connect(PostPath(
      "/v1/audio/speech",
      R"({"model":"alpha","input":"First. realtime-tts-block","response_format":"pcm","stream":true})"));
  std::string buf;
  EXPECT_THAT(ReadUntil(fd, buf, "BBBB"), AllOf(HasSubstr("audio/pcm"), HasSubstr("BBBB")));
  EXPECT_TRUE(WaitFor([&] { return backend_.synthesize_speech_calls.load() == 2; }));
  EXPECT_FALSE(buf.ends_with("0\r\n\r\n"));
  backend_.release = true;
  EXPECT_EQ(BodyOf(ReadResponse(fd, buf)), std::string(128, 'B'));
  (void)::close(fd);
}

TEST_F(ServerTest, StalledSpeechReaderDoesNotBlockQueuedInference) {
  const int fd = Connect(
      PostPath("/v1/audio/speech",
               R"({"model":"alpha","input":"pour. Next.","response_format":"pcm","stream":true})"));
  std::string buf;
  EXPECT_THAT(ReadUntil(fd, buf, "BBBB"), HasSubstr("audio/pcm"));
  EXPECT_GE(server_->request_memory().used(), 16U * 1024 * 1024);
  EXPECT_THAT(Exchange(Post(Chat("next"))), StartsWith("HTTP/1.1 200"));
  (void)::close(fd);
  EXPECT_TRUE(WaitFor([&] { return server_->request_memory().used() == 0; }));
}
TEST(ApiMediaRoutes, TimedCuesAndNoInventedWords) {
  api::AudioTranscriptionRequest req;
  api::AudioTranscriptionResult res;
  res.segments.resize(2);
  res.segments[0].text = "first";
  res.segments[0].end = 0.125;
  res.segments[1].text = "second";
  res.segments[1].start = 3661.234;
  res.segments[1].end = 3662.9996;
  req.response_format = "srt";
  EXPECT_EQ(
      api::FormatAudioTranscriptionResponse(req, res).second,
      "1\n00:00:00,000 --> 00:00:00,125\nfirst\n\n2\n01:01:01,234 --> 01:01:03,000\nsecond\n\n");
  req.response_format = "vtt";
  EXPECT_EQ(api::FormatAudioTranscriptionResponse(req, res).second,
            "WEBVTT\n\n00:00:00.000 --> 00:00:00.125\nfirst\n\n01:01:01.234 --> "
            "01:01:03.000\nsecond\n\n");
  res.segments[0].text = "  \t";
  res.segments[1].start = std::numeric_limits<double>::infinity();
  res.segments[1].end = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(api::FormatAudioTranscriptionResponse(req, res).second,
            "WEBVTT\n\n00:00:00.000 --> 00:00:00.000\nsecond\n\n");
  req.response_format = "srt";
  EXPECT_EQ(api::FormatAudioTranscriptionResponse(req, res).second,
            "1\n00:00:00,000 --> 00:00:00,000\nsecond\n\n");
  res.segments[1].text = "";
  res.text = "fallback";
  for (auto format : {"srt", "vtt"}) {
    req.response_format = format;
    EXPECT_THAT(api::FormatAudioTranscriptionResponse(req, res).second, HasSubstr("fallback"));
  }
  req.response_format = "verbose_json";
  req.word_times = true;
  EXPECT_THAT(api::FormatAudioTranscriptionResponse(req, res).second,
              AllOf(HasSubstr(R"("words":[])"), Not(HasSubstr("segments"))));
}
TEST_F(ServerTest, TranscriptionCapabilitiesGateRoutesAndDiscovery) {
  Stop();
  backend_.custom_models = {{.name = "whisper-large-v3-turbo",
                             .chat = false,
                             .transcription = true,
                             .segment_times = true},
                            {.name = "audio-chat", .audio = true, .transcription = true}};
  Start({});
  auto wav = llmp::base::EncodeWavPcm16(std::vector<float>(1600, 0.1F), 16000, 1);
  ASSERT_TRUE(wav);
  auto body = std::string(
                  "--xx\r\nContent-Disposition: form-data; "
                  "name=\"model\"\r\n\r\nwhisper-large-v3-turbo\r\n--xx\r\nContent-Disposition: "
                  "form-data; name=\"file\"; filename=\"sample.wav\"\r\n\r\n") +
              std::string(reinterpret_cast<const char*>(wav->data()), wav->size()) +
              "\r\n--xx--\r\n";
  EXPECT_THAT(Exchange(PostMultipart("/v1/audio/translations", "xx", body)),
              AllOf(StartsWith("HTTP/1.1 400"), HasSubstr("invalid_model_type")));
  for (auto path : {"/openapi.json", "/v1/models", "/llmp/v1/discovery"})
    EXPECT_THAT(Get(path), Not(HasSubstr("/v1/audio/translations")));
  for (auto granularity : {"word", "segment"}) {
    auto request = std::format(
        R"({{"model":"{}","file":"data:audio/wav;base64,{}","response_format":"verbose_json","timestamp_granularities":["{}"]}})",
        std::string_view(granularity) == "word" ? "whisper-large-v3-turbo" : "audio-chat",
        api::Base64Encode(*wav), granularity);
    EXPECT_THAT(Exchange(PostPath("/v1/audio/transcriptions", request)),
                AllOf(StartsWith("HTTP/1.1 400"), HasSubstr("unsupported_parameter"),
                      HasSubstr("timestamp_granularities")));
  }
  EXPECT_EQ(backend_.transcribe_audio_calls.load(), 0U);
}
TEST_F(ServerTest, AudioTranslationAndTranscriptionStreams) {
  auto wav = llmp::base::EncodeWavPcm16(std::vector<float>(16000, 0.1F), 16000, 1);
  ASSERT_TRUE(wav);
  auto field = [](std::string_view key, std::string_view value) {
    return std::format("--xx\r\nContent-Disposition: form-data; name=\"{}\"\r\n\r\n{}\r\n", key,
                       value);
  };
  auto post = [&](std::string_view path, std::string_view format, std::string extra = "") {
    return PostMultipart(path, "xx",
                         field("model", "whisper") + field("response_format", format) + extra +
                             "--xx\r\nContent-Disposition: form-data; name=\"file\"; "
                             "filename=\"sample.wav\"\r\n\r\n" +
                             std::string(reinterpret_cast<const char*>(wav->data()), wav->size()) +
                             "\r\n--xx--\r\n");
  };
  const std::string tr = "/v1/audio/translations", stt = "/v1/audio/transcriptions";
  for (auto format : {"json", "text", "srt", "vtt", "verbose_json"}) {
    auto raw = Exchange(post(tr, format));
    EXPECT_THAT(raw, AllOf(StartsWith("HTTP/1.1 200"), HasSubstr("Hello world")));
    EXPECT_TRUE(backend_.translated.load());
    if (std::string_view(format) == "verbose_json")
      EXPECT_THAT(raw, HasSubstr(R"("task":"translate")"));
  }
  EXPECT_THAT(Exchange(post(tr, "json", field("language", "fr"))),
              AllOf(StartsWith("HTTP/1.1 400"), HasSubstr(R"("param":"language")")));
  auto timed = Exchange(post(
      stt, "verbose_json",
      field("timestamp_granularities[]", "word") + field("timestamp_granularities", "segment")));
  EXPECT_FALSE(backend_.translated.load());
  EXPECT_THAT(timed, AllOf(HasSubstr(R"("segments":[{)"),
                           HasSubstr(R"("words":[{"word":"Hello","start":0.025)")));
  EXPECT_THAT(Exchange(post(stt, "verbose_json", field("timestamp_granularities[]", "letter"))),
              StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(Exchange(post(tr, "json", field("stream", "null") + field("stream_format", "null"))),
              StartsWith("HTTP/1.1 200"));
  auto failed =
      Exchange(post(stt, "json", field("stream", "true") + field("prompt", "fail after delta")));
  EXPECT_THAT(failed, AllOf(HasSubstr("partial"), HasSubstr("event: error"),
                            HasSubstr("decoder interrupted"), HasSubstr("decode_failed"),
                            Not(HasSubstr("transcript.text.done"))));
  auto events = Exchange(post(stt, "json", field("stream", "true")));
  EXPECT_THAT(
      events,
      AllOf(HasSubstr("text/event-stream"),
            HasSubstr(R"("type":"transcript.text.delta","delta":"Hello ")"),
            HasSubstr(R"("delta":"world transcribing audio")"),
            HasSubstr(R"("type":"transcript.text.done","text":"Hello world transcribing audio")")));
  EXPECT_THAT(Get("/llmp/v1/discovery"), HasSubstr("POST /v1/audio/translations"));
  auto spec = BodyOf(Get("/openapi.json"));
  ASSERT_TRUE(json::Parse(spec));
  EXPECT_THAT(spec, HasSubstr("/v1/audio/translations"));
  auto origin = post(tr, "json");
  origin.insert(origin.find("Host:"), "Origin: https://evil.example\r\n");
  EXPECT_THAT(Exchange(origin), StartsWith("HTTP/1.1 403"));
  auto bad = post(tr, "json");
  bad.replace(bad.find("127.0.0.1"), 9, "evil.example");
  EXPECT_THAT(Exchange(bad), StartsWith("HTTP/1.1 403"));
  Stop();
  api::ServerOptions opts;
  opts.api_keys = {"secret"};
  Start(opts);
  EXPECT_THAT(Exchange(post(tr, "json")), StartsWith("HTTP/1.1 401"));
}
TEST_F(ServerTest, CompressedSpeechFormats) {
  auto post = [&](std::string_view format, bool stream) {
    return Exchange(PostPath(
        "/v1/audio/speech",
        std::format(R"({{"model":"alpha","input":"codec","response_format":"{}","stream":{}}})",
                    format, stream)));
  };
  EXPECT_THAT(post("unknown", true), StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(Get("/llmp/v1/discovery"), HasSubstr(std::string(api::SpeechFormatsJson())));
  EXPECT_THAT(Get("/openapi.json"), HasSubstr(std::string(api::SpeechFormatsJson())));
  for (const auto& [format, mime, magic] : std::array{
           std::array{"mp3", "audio/mpeg", "ID3"}, std::array{"flac", "audio/flac", "fLaC"},
           std::array{"opus", "audio/ogg", "OggS"}, std::array{"ogg", "audio/ogg", "OggS"},
           std::array{"aac", "audio/aac", "\xff\xf1"}, std::array{"m4a", "audio/mp4", "ftyp"}}) {
    SCOPED_TRACE(format);
    for (bool stream : {false, true}) {
      const auto raw = post(format, stream);
      if (!llmp::chat::media::Available()) {
        EXPECT_THAT(raw, StartsWith("HTTP/1.1 400"));
        continue;
      }
      ASSERT_THAT(raw, StartsWith("HTTP/1.1 200"));
      EXPECT_THAT(raw, HasSubstr(std::format("Content-Type: {}\r\n", mime)));
      EXPECT_EQ(raw.contains("Transfer-Encoding: chunked"), stream);
      auto body = BodyOf(raw);
      ASSERT_GT(body.size(), 8U);
      EXPECT_TRUE(
          std::string_view(body)
              .substr(std::string_view(format) == "m4a" ? 4 : 0)
              .starts_with(stream && std::string_view(format) == "mp3" ? "\xff\xf3" : magic));
      if (!stream) {
        auto upload =
            std::string(
                "--xx\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper\r\n"
                "--xx\r\nContent-Disposition: form-data; name=\"file\"; "
                "filename=\"clip\"\r\n\r\n") +
            body + "\r\n--xx--\r\n";
        for (auto route : {"/v1/audio/transcriptions", "/v1/audio/translations"})
          EXPECT_THAT(Exchange(PostMultipart(route, "xx", upload)), StartsWith("HTTP/1.1 200"));
      }
    }
  }
}

TEST_F(ServerTest, ServesAudioSpeechSynthesis) {
  const std::string speech_body =
      R"({"model":"alpha","input":"Good morning","voice":"alloy","response_format":"wav"})";
  const std::string raw = Exchange(PostPath("/v1/audio/speech", speech_body));
  EXPECT_THAT(raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(raw, HasSubstr("Content-Type: audio/wav\r\n"));
  EXPECT_EQ(BodyOf(raw).size(), 64U);
  EXPECT_EQ(backend_.synthesize_speech_calls.load(), 1U);
}

TEST_F(ServerTest, SpeechCoalescesConcurrentLargePayloadRequests) {
  Stop();
  backend_.speech_batch_capacity = 4;
  api::ServerOptions options;
  // Far past the test's own steps: the wait ends when both are queued.
  options.speech_coalesce_window = std::chrono::seconds(10);
  Start(options);

  // Build a >64 KiB /v1/audio/speech payload with base64 reference_audio so it
  // takes the off-thread ParseLoop path, matching qwen3-tts-12hz-1.7b-base.
  std::vector<float> ref_samples(48000, 0.05f);  // 2s @ 24kHz -> ~96 KiB WAV -> ~128 KiB base64
  auto wav = llmp::base::EncodeWavPcm16(ref_samples, 24000, 1);
  ASSERT_TRUE(wav.has_value());
  const std::string b64_ref = api::Base64Encode(*wav);
  const std::string speech_body = std::format(
      R"({{"model":"alpha","input":"Good morning","voice":"alloy","response_format":"wav","reference_audio":"{}"}})",
      b64_ref);
  ASSERT_GT(speech_body.size(), api::kParseOffThreadBytes);
  const std::string req = PostPath("/v1/audio/speech", speech_body);

  // Open two connections and deliver their headers + first half of bodies
  // concurrently, then finish request 1 slightly before request 2.
  const std::size_t split = req.find("\r\n\r\n") + 4 + 256;
  const int fd1 = Connect(std::string_view(req).substr(0, split));
  const int fd2 = Connect(std::string_view(req).substr(0, split));
  ASSERT_GE(fd1, 0);
  ASSERT_GE(fd2, 0);
  ASSERT_TRUE(WaitFor([&] { return server_->coalesce_state().speech == 2; }));

  EXPECT_TRUE(llmp::runtime::http::WriteAll(fd1, std::string_view(req).substr(split)));
  EXPECT_TRUE(llmp::runtime::http::WriteAll(fd2, std::string_view(req).substr(split)));

  std::string pending1, pending2;
  const std::string raw1 = ReadResponse(fd1, pending1);
  const std::string raw2 = ReadResponse(fd2, pending2);
  (void)::close(fd1);
  (void)::close(fd2);

  EXPECT_THAT(raw1, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(raw2, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(backend_.synthesize_speech_calls.load(), 2U);
  {
    const std::scoped_lock lock(backend_.speech_batches_mutex);
    ASSERT_EQ(backend_.speech_batch_sizes.size(), 1U);
    EXPECT_EQ(backend_.speech_batch_sizes[0], 2U);
  }
}

TEST_F(ServerTest, SpeechSingleRequestDoesNotWaitForCoalesceWindow) {
  Stop();
  backend_.speech_batch_capacity = 4;
  api::ServerOptions options;
  options.speech_coalesce_window = std::chrono::milliseconds(500);
  Start(options);

  std::vector<float> ref_samples(48000, 0.05f);
  auto wav = llmp::base::EncodeWavPcm16(ref_samples, 24000, 1);
  ASSERT_TRUE(wav.has_value());
  const std::string speech_body = std::format(
      R"({{"model":"alpha","input":"Single request","voice":"alloy","response_format":"wav","reference_audio":"{}"}})",
      api::Base64Encode(*wav));
  const std::string req = PostPath("/v1/audio/speech", speech_body);

  const std::string raw = Exchange(req);

  EXPECT_THAT(raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(server_->coalesce_state().armed, 0U) << "C1 request waited for speech_coalesce_window";
  {
    const std::scoped_lock lock(backend_.speech_batches_mutex);
    ASSERT_EQ(backend_.speech_batch_sizes.size(), 1U);
    EXPECT_EQ(backend_.speech_batch_sizes[0], 1U);
  }
}

TEST_F(ServerTest, SpeechCoalesceCapsWaitOnSlowPeer) {
  Stop();
  backend_.speech_batch_capacity = 4;
  api::ServerOptions options;
  options.speech_coalesce_window = std::chrono::milliseconds(40);
  Start(options);

  const std::string speech_body =
      R"({"model":"alpha","input":"Fast request","voice":"alloy","response_format":"wav"})";
  const std::string req = PostPath("/v1/audio/speech", speech_body);
  const std::size_t split = req.find("\r\n\r\n") + 4 + 10;

  // Open a stalled peer that sends headers + partial body and stops.
  const int stalled_fd = Connect(std::string_view(req).substr(0, split));
  ASSERT_GE(stalled_fd, 0);
  ASSERT_TRUE(WaitFor([&] { return server_->coalesce_state().speech == 1; }));

  const std::string raw = Exchange(req);
  // Answered with the peer still in flight: one window, ended by its deadline.
  const auto state = server_->coalesce_state();
  (void)::close(stalled_fd);

  EXPECT_THAT(raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(state.speech, 1U);
  EXPECT_EQ(state.armed, 1U);
  EXPECT_EQ(state.expired, 1U);
  {
    const std::scoped_lock lock(backend_.speech_batches_mutex);
    ASSERT_EQ(backend_.speech_batch_sizes.size(), 1U);
    EXPECT_EQ(backend_.speech_batch_sizes[0], 1U);
  }
}

TEST_F(ServerTest, CooperativeSingleRequestDoesNotWaitForCoalesceWindow) {
  api::ServerOptions options;
  options.coop_coalesce_window = std::chrono::milliseconds(500);
  StartCooperative(options);

  const std::string raw = Exchange(Post(Chat("hello", R"(,"max_tokens":4)")));

  EXPECT_THAT(raw, StartsWith("HTTP/1.1 200 "));
  EXPECT_EQ(server_->coalesce_state().armed, 0U) << "C1 request waited for coop_coalesce_window";
  EXPECT_EQ(cooperative_->first_wave_size.load(), 1U);
}

TEST_F(ServerTest, CooperativeCoalescesConcurrentRequestsIntoOnePrefillWave) {
  api::ServerOptions options;
  // Far past the test's own steps: the wait ends as the peers are queued.
  options.coop_coalesce_window = std::chrono::seconds(10);
  StartCooperative(options);
  cooperative_->capacity.store(4);

  // Mix /v1/chat/completions and /v1/completions so both cooperative routes
  // are covered. Deliver headers + partial bodies concurrently, then finish
  // request 0 slightly ahead of requests 1..3 so request 0 enters
  // ServeCooperative while peers are still in-flight.
  const std::array<std::string, 4> reqs = {
      Post(Chat("alpha-0", R"(,"max_tokens":4)")),
      Post(Chat("alpha-1", R"(,"max_tokens":4)")),
      Literal(R"({"model":"alpha","prompt":"alpha-2","max_tokens":4})"),
      Literal(R"({"model":"alpha","prompt":"alpha-3","max_tokens":4})"),
  };
  std::array<int, 4> fds{};
  std::array<std::size_t, 4> splits{};
  for (std::size_t i = 0; i < reqs.size(); ++i) {
    splits[i] = reqs[i].find("\r\n\r\n") + 4 + 16;
    fds[i] = Connect(std::string_view(reqs[i]).substr(0, splits[i]));
    ASSERT_GE(fds[i], 0);
  }
  ASSERT_TRUE(WaitFor([&] { return server_->coalesce_state().cooperative == 4; }));

  EXPECT_TRUE(llmp::runtime::http::WriteAll(fds[0], std::string_view(reqs[0]).substr(splits[0])));
  for (std::size_t i = 1; i < reqs.size(); ++i) {
    EXPECT_TRUE(llmp::runtime::http::WriteAll(fds[i], std::string_view(reqs[i]).substr(splits[i])));
  }

  for (const int fd : fds) {
    std::string pending;
    EXPECT_THAT(ReadResponse(fd, pending), StartsWith("HTTP/1.1 200 "));
    (void)::close(fd);
  }
  EXPECT_EQ(cooperative_->first_wave_size.load(), 4U);
  EXPECT_EQ(cooperative_->peak.load(), 4U);
}

TEST_F(ServerTest, CooperativeCoalesceReleasesOnErrorAndDisconnect) {
  api::ServerOptions options;
  options.coop_coalesce_window = std::chrono::milliseconds(500);
  StartCooperative(options);

  // 1) Disconnected peer mid-body must decrement coop_inflight_ via Drop().
  const std::string req = Post(Chat("hello", R"(,"max_tokens":4)"));
  const std::size_t split = req.find("\r\n\r\n") + 4 + 16;
  const int dropped_fd = Connect(std::string_view(req).substr(0, split));
  ASSERT_GE(dropped_fd, 0);
  ASSERT_TRUE(WaitFor([&] { return server_->coalesce_state().cooperative == 1; }));
  (void)::close(dropped_fd);
  ASSERT_TRUE(WaitFor([&] { return server_->coalesce_state().cooperative == 0; }));

  // 2) Malformed JSON peer must decrement coop_inflight_ via Refuse()/Parse dtor.
  const std::string bad_raw = Exchange(PostPath("/v1/chat/completions", "{not-json"));
  EXPECT_THAT(bad_raw, StartsWith("HTTP/1.1 400 "));

  ASSERT_TRUE(WaitFor([&] {
    const auto state = server_->coalesce_state();
    return state.cooperative == 0 && state.reading_head == 0;
  }));

  // 3) Subsequent C1 request arms no window: nothing is left to wait for.
  const std::string ok_raw = Exchange(req);
  EXPECT_THAT(ok_raw, StartsWith("HTTP/1.1 200 "));
  EXPECT_EQ(server_->coalesce_state().armed, 0U);
}

TEST_F(ServerTest, CooperativeActiveDecodeWavesAreNotStalledBySlowUnrelatedHttpConnection) {
  api::ServerOptions options;
  options.coop_coalesce_window = std::chrono::milliseconds(50);
  StartCooperative(options);

  // Keep an unrelated slow HTTP connection stuck reading its request head so
  // `reading_head_ > 0` for the entire duration of active generation.
  const int slow_fd = Connect("GET /health HTTP/1.1\r\n");
  ASSERT_GE(slow_fd, 0);
  ASSERT_TRUE(WaitFor([&] { return server_->coalesce_state().reading_head == 1; }));

  // A 12-token generation runs 12+ cooperative decode waves, the slow head
  // unfinished throughout. Coalescing belongs to the initial arrival pass, so
  // one window is armed, not one a wave.
  const std::string raw = Exchange(Post(Chat("hello", R"(,"max_tokens":12)")));
  const auto state = server_->coalesce_state();

  (void)::close(slow_fd);
  EXPECT_THAT(raw, StartsWith("HTTP/1.1 200 "));
  EXPECT_EQ(state.reading_head, 1U);
  EXPECT_EQ(state.armed, 1U)
      << "unrelated slow HTTP connection must not stall every active decode wave";
}

// The pipeline routes refuse a model that is not that pipeline in OnParsed,
// with 400, before the request is queued or the backend is called.
TEST_F(ServerTest, PipelineRoutesRefuseOtherModelsBeforeQueueing) {
  const std::string speech_raw = Exchange(
      PostPath("/v1/audio/speech", R"({"model":"image","input":"Good morning","voice":"alloy"})"));
  EXPECT_THAT(speech_raw, StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(speech_raw, HasSubstr(R"("code":"invalid_model_type")"));
  EXPECT_EQ(backend_.synthesize_speech_calls.load(), 0U);

  std::vector<float> samples(1600, 0.05f);
  auto wav = llmp::base::EncodeWavPcm16(samples, 16000, 1);
  ASSERT_TRUE(wav.has_value());
  const std::string transcription_raw =
      Exchange(PostPath("/v1/audio/transcriptions",
                        std::format(R"({{"model":"alpha","file":"data:audio/wav;base64,{}"}})",
                                    api::Base64Encode(*wav))));
  EXPECT_THAT(transcription_raw, StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(transcription_raw, HasSubstr(R"("code":"invalid_model_type")"));
  EXPECT_EQ(backend_.transcribe_audio_calls.load(), 0U);

  const std::string decision_raw = Exchange(PostSystemOne(
      R"({"model":"plain","state":"a","questions":{"q1":{"type":"noul","prompt":"check"}}})"));
  EXPECT_THAT(decision_raw, StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(decision_raw, HasSubstr(R"("code":"invalid_model_type")"));
  EXPECT_EQ(backend_.decide_calls.load(), 0U);
}

TEST_F(ServerTest, VideoJobLifecycleRoutes) {
  // POST /v1/videos targeting a non-video chat model is refused immediately in OnParsed with 400.
  const std::string non_video_body =
      R"({"model":"alpha","prompt":"flowing river","size":"832x480","num_frames":81,"fps":24})";
  const std::string non_video_raw = Exchange(PostPath("/v1/videos", non_video_body));
  EXPECT_THAT(non_video_raw, StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(non_video_raw, HasSubstr("invalid_model_type"));
  EXPECT_EQ(backend_.generate_video_calls.load(), 0U);

  // POST /v1/chat/completions with an image_url part targeting a non-multimodal model is refused
  // immediately with 400 before queuing or running backend completion.
  const std::string chat_media_body =
      R"({"model":"alpha","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}]})";
  const std::string chat_media_raw = Exchange(Post(chat_media_body));
  EXPECT_THAT(chat_media_raw, StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(chat_media_raw, HasSubstr("image content requires a multimodal renderer"));
  EXPECT_EQ(backend_.chat_calls.load(), 0U);

  // Media parts sent to an image-generation model through chat are refused with 400 and
  // txt2img is not run.
  const unsigned image_calls_before = backend_.generate_images_calls.load();
  const std::string chat_image_media =
      R"({"model":"image","messages":[{"role":"user","content":[{"type":"text","text":"draw"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}]})";
  const std::string chat_image_raw = Exchange(Post(chat_image_media));
  EXPECT_THAT(chat_image_raw, StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(chat_image_raw, HasSubstr("unsupported_content_type"));
  EXPECT_EQ(backend_.generate_images_calls.load(), image_calls_before);

  // POST /v1/videos
  const std::string create_body =
      R"({"model":"image","prompt":"flowing river","size":"832x480","num_frames":81,"fps":24,"seed":42})";
  const std::string create_raw = Exchange(PostPath("/v1/videos", create_body));
  EXPECT_THAT(create_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  const std::string create_json = BodyOf(create_raw);
  auto create_doc = json::Parse(create_json);
  ASSERT_TRUE(create_doc.has_value()) << create_json;
  std::string job_id = std::string(In(create_doc->root(), {"id"}).string());
  EXPECT_THAT(job_id, StartsWith("video_"));
  EXPECT_EQ(In(create_doc->root(), {"status"}).string(), "queued");
  EXPECT_EQ(In(create_doc->root(), {"content_available"}).boolean(), false);

  // Wait for background execution to complete GenerateVideo
  for (int i = 0; i < 200; ++i) {
    auto st = server_->video_jobs().GetJob(job_id, std::time(nullptr));
    if (st && st->state == api::VideoJobState::kCompleted) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_EQ(backend_.generate_video_calls.load(std::memory_order_acquire), 1U);
  {
    const std::scoped_lock lock(backend_.video_mutex);
    EXPECT_EQ(backend_.last_video_prompt.value_or(""), "flowing river");
    EXPECT_EQ(backend_.last_video_seed.value_or(0), 42U);
    EXPECT_EQ(backend_.last_video_width, 832U);
    EXPECT_EQ(backend_.last_video_height, 480U);
    EXPECT_EQ(backend_.last_video_frames, 81U);
    EXPECT_EQ(backend_.last_video_fps, 24U);
  }

  // GET /v1/videos/{id} (completed by backend execution)
  const std::string get_completed_raw =
      Exchange(std::format("GET /v1/videos/{} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", job_id));
  EXPECT_THAT(get_completed_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  auto completed_doc = json::Parse(BodyOf(get_completed_raw));
  ASSERT_TRUE(completed_doc.has_value());
  EXPECT_EQ(In(completed_doc->root(), {"status"}).string(), "completed");
  EXPECT_EQ(In(completed_doc->root(), {"content_available"}).boolean(), true);

  // GET /v1/videos/{id}/content (first fetch succeeds)
  const std::string content_raw = Exchange(
      std::format("GET /v1/videos/{}/content HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", job_id));
  EXPECT_THAT(content_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(content_raw, HasSubstr("Content-Type: video/mp4\r\n"));
  EXPECT_EQ(BodyOf(content_raw), std::string("\x4d\x50\x34\x00", 4));

  // GET /v1/videos/{id}/content (second fetch also succeeds until deleted or expired: A15)
  const std::string second_content_raw = Exchange(
      std::format("GET /v1/videos/{}/content HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", job_id));
  EXPECT_THAT(second_content_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(BodyOf(second_content_raw), std::string("\x4d\x50\x34\x00", 4));

  // DELETE /v1/videos/{id}
  const std::string delete_raw =
      Exchange(std::format("DELETE /v1/videos/{} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", job_id));
  EXPECT_THAT(delete_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  auto delete_doc = json::Parse(BodyOf(delete_raw));
  ASSERT_TRUE(delete_doc.has_value());
  EXPECT_EQ(In(delete_doc->root(), {"deleted"}).boolean(), true);

  // GET /v1/videos/{id} after DELETE returns 404
  const std::string get_deleted_raw =
      Exchange(std::format("GET /v1/videos/{} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", job_id));
  EXPECT_THAT(get_deleted_raw, StartsWith("HTTP/1.1 404 "));

  // Failure path: backend GenerateVideo returns error
  backend_.video_should_fail = true;
  const std::string fail_body = R"({"model":"image","prompt":"stormy sea"})";
  const std::string fail_raw = Exchange(PostPath("/v1/videos", fail_body));
  EXPECT_THAT(fail_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  auto fail_doc = json::Parse(BodyOf(fail_raw));
  ASSERT_TRUE(fail_doc.has_value());
  std::string fail_job_id = std::string(In(fail_doc->root(), {"id"}).string());

  for (int i = 0; i < 200; ++i) {
    auto st = server_->video_jobs().GetJob(fail_job_id, std::time(nullptr));
    if (st && st->state == api::VideoJobState::kFailed) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  auto fail_status = server_->video_jobs().GetJob(fail_job_id, std::time(nullptr));
  ASSERT_TRUE(fail_status.has_value());
  EXPECT_EQ(fail_status->state, api::VideoJobState::kFailed);
  EXPECT_EQ(fail_status->error_message, "video generation failed");

  // Cancellation path: backend GenerateVideo returns 499 -> job transitions to kCancelled
  backend_.video_should_fail = false;
  backend_.video_should_cancel = true;
  const std::string cancel_raw = Exchange(PostPath("/v1/videos", fail_body));
  EXPECT_THAT(cancel_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  auto cancel_doc = json::Parse(BodyOf(cancel_raw));
  ASSERT_TRUE(cancel_doc.has_value());
  std::string cancel_job_id = std::string(In(cancel_doc->root(), {"id"}).string());
  for (int i = 0; i < 200; ++i) {
    auto st = server_->video_jobs().GetJob(cancel_job_id, std::time(nullptr));
    if (st && st->state == api::VideoJobState::kCancelled) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  auto cancel_status = server_->video_jobs().GetJob(cancel_job_id, std::time(nullptr));
  ASSERT_TRUE(cancel_status.has_value());
  EXPECT_EQ(cancel_status->state, api::VideoJobState::kCancelled);
  backend_.video_should_cancel = false;
}

TEST_F(ServerTest, VideoJobSpillsMp4ToDiskAndServesOverHttp) {
  const auto spill_dir =
      std::filesystem::temp_directory_path() / std::format("llmp-http-video-spill-{}", ::getpid());
  std::error_code ec;
  std::filesystem::remove_all(spill_dir, ec);
  server_->video_jobs().set_spill_dir(spill_dir);
  server_->video_jobs().set_spill_budget_bytes(1ULL << 20U);

  const std::string create_body =
      R"({"model":"image","prompt":"spinning red cube","size":"384x256","num_frames":22,"fps":24,"seed":42})";
  const std::string create_raw = Exchange(PostPath("/v1/videos", create_body));
  ASSERT_THAT(create_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  auto create_doc = json::Parse(BodyOf(create_raw));
  ASSERT_TRUE(create_doc.has_value());
  const std::string job_id = std::string(In(create_doc->root(), {"id"}).string());

  for (int i = 0; i < 200; ++i) {
    auto st = server_->video_jobs().GetJob(job_id, std::time(nullptr));
    if (st && st->state == api::VideoJobState::kCompleted) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  const auto spill_file = spill_dir / (job_id + ".mp4");
  EXPECT_TRUE(std::filesystem::exists(spill_file));
  EXPECT_EQ(server_->video_jobs().spilled_bytes(), 4U);

  const std::string content_raw = Exchange(
      std::format("GET /v1/videos/{}/content HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", job_id));
  EXPECT_THAT(content_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(content_raw, HasSubstr("Content-Type: video/mp4\r\n"));
  EXPECT_EQ(BodyOf(content_raw), std::string("\x4d\x50\x34\x00", 4));

  const std::string delete_raw =
      Exchange(std::format("DELETE /v1/videos/{} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", job_id));
  EXPECT_THAT(delete_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_FALSE(std::filesystem::exists(spill_file));
  EXPECT_EQ(server_->video_jobs().spilled_bytes(), 0U);
  std::filesystem::remove_all(spill_dir, ec);
}

TEST_F(ServerTest, FilesLifecycleQuotaAndGuards) {
  Stop();
  api::ServerOptions opts;
  opts.max_file_bytes = 5;
  opts.max_files_bytes = 7;
  opts.max_files = 2;
  Start(opts);
  EXPECT_THAT(Exchange(PostMultipart("/v1/files", "b", "invalid")), StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(Upload("123456"), StartsWith("HTTP/1.1 413"));
  auto id = FieldOf(Upload("hello"), "id");
  ASSERT_TRUE(id.starts_with("file-"));
  EXPECT_EQ(BodyOf(Get("/v1/files/" + id + "/content")), "hello");
  EXPECT_THAT(Get("/v1/files/" + id), HasSubstr("a.txt"));
  EXPECT_THAT(Upload("abc"), StartsWith("HTTP/1.1 507"));
  auto second = FieldOf(Upload("hi"), "id");
  EXPECT_THAT(Upload(""), StartsWith("HTTP/1.1 507"));
  EXPECT_THAT(Get("/v1/files?purpose=user_data&order=asc&limit=1"),
              HasSubstr(R"("has_more":true)"));
  EXPECT_EQ(FieldOf(Get("/v1/files?order=asc&after=" + id), "first_id"), second);
  EXPECT_THAT(Get("/v1/files?purpose=batch"), HasSubstr(R"("data":[])"));
  EXPECT_THAT(Get("/v1/files?limit=0"), StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(Get("/v1/files/../../etc/passwd"), StartsWith("HTTP/1.1 404"));
  EXPECT_THAT(Exchange("DELETE /v1/files/" + id + " HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"),
              HasSubstr(R"("deleted":true)"));
  EXPECT_THAT(Get("/v1/files/" + id), StartsWith("HTTP/1.1 404"));
  EXPECT_THAT(
      Exchange(Post(std::format(
          R"({{"model":"alpha","messages":[{{"role":"user","content":[{{"type":"file","file":{{"file_id":"{}"}}}}]}}]}})",
          id))),
      StartsWith("HTTP/1.1 404"));
  EXPECT_THAT(Exchange("GET /v1/files HTTP/1.1\r\nHost: bad.example\r\n\r\n"),
              StartsWith("HTTP/1.1 403"));
  EXPECT_THAT(Get("/v1/batches", "Origin: https://bad.example\r\n"), StartsWith("HTTP/1.1 403"));
  Stop();
  opts.api_keys = {"one", "two"};
  Start(opts);
  EXPECT_THAT(Upload("abc"), StartsWith("HTTP/1.1 401"));
  EXPECT_THAT(Get("/v1/batches"), StartsWith("HTTP/1.1 401"));
  auto private_id = FieldOf(Upload("abc", "user_data", "Authorization: Bearer one\r\n"), "id");
  EXPECT_THAT(Get("/v1/files/" + private_id, "Authorization: Bearer two\r\n"),
              StartsWith("HTTP/1.1 404"));
}
TEST_F(ServerTest, FilesDocumentsAndMissingReferences) {
  auto id = FieldOf(Upload("hello"), "id");
  for (auto path : {"/v1/chat/completions", "/v1/responses", "/v1/messages"}) {
    std::string route(path);
    std::string content =
        route == "/v1/messages"
            ? R"({"type":"document","source":{"type":"file","file_id":"ID","data":null}})"
        : route == "/v1/responses"
            ? R"({"type":"input_file","file_id":"ID","file_data":null,"file_url":null})"
            : R"({"type":"file","file":{"file_id":"ID","file_data":null}})";
    auto send = [&](std::string key) {
      auto part = content;
      part.replace(part.find("ID"), 2, key);
      return Exchange(PostPath(
          path,
          std::format(
              R"({{"model":"alpha","max_tokens":12,"{}":[{{"role":"user","content":[{}]}}]}})",
              route == "/v1/responses" ? "input" : "messages", part)));
    };
    auto result = send(id);
    EXPECT_THAT(result, StartsWith("HTTP/1.1 200")) << result;
    EXPECT_THAT(send("file-missing"), StartsWith("HTTP/1.1 404"));
  }
}
TEST_F(ServerTest, FilesImageReplayAndInterrogation) {
  EXPECT_THAT(Exchange(PostPath("/sdapi/v1/interrogate", "{}")), StartsWith("HTTP/1.1 503"));
  Stop();
  auto models = backend_.Models();
  models.front().vision = true;
  backend_.custom_models = models;
  Start({});
  auto png = llmp::model::EncodePng(std::vector<std::uint8_t>(3 * 64 * 64), 3, 64, 64);
  ASSERT_TRUE(png);
  auto id = FieldOf(
      Upload(std::string_view(reinterpret_cast<const char*>(png->data()), png->size()), "vision"),
      "id");
  auto image = [&](std::string key) {
    return std::format(
        R"({{"type":"image_url","detail":null,"image_url":{{"file_id":{},"detail":null}}}})",
        api::detail::Quoted(key));
  };
  auto send = [&](std::string key, std::string extra = "") {
    return Exchange(
        Post(std::format(R"({{"model":"alpha","messages":[{{"role":"user","content":[{}]}}{}]}})",
                         image(key), extra)));
  };
  EXPECT_THAT(send(FieldOf(Upload("hello"), "id")), StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(send(id), StartsWith("HTTP/1.1 200"));
  EXPECT_THAT(
      send(id, R"(,{"role":"assistant","content":"parts"},{"role":"user","content":"again"})"),
      StartsWith("HTTP/1.1 200"));
  EXPECT_TRUE(backend_.recalled.load());
  auto response = Exchange(PostPath(
      "/v1/responses",
      std::format(
          R"({{"model":"alpha","input":[{{"role":"user","content":[{{"type":"input_image","file_id":"{}","image_url":{{"file_id":null}},"detail":null}}]}}]}})",
          id)));
  EXPECT_THAT(response, StartsWith("HTTP/1.1 200")) << response;
  EXPECT_THAT(
      Exchange(PostMessages(std::format(
          R"({{"model":"alpha","max_tokens":12,"messages":[{{"role":"user","content":[{{"type":"image","source":{{"type":"file","file_id":"{}"}}}}]}}]}})",
          id))),
      StartsWith("HTTP/1.1 200"));
  auto caption = Exchange(PostPath("/sdapi/v1/interrogate",
                                   std::format(R"({{"image":"{}"}})", api::Base64Encode(*png))));
  EXPECT_THAT(caption, HasSubstr(R"("caption":"parts")")) << caption;
}
TEST_F(ServerTest, BatchResultsAndValidation) {
  auto line = [](std::string text) {
    return std::format(
               R"({{"custom_id":"{}","method":"POST","url":"/v1/chat/completions","body":{}}})",
               text, Chat(text, R"(,"service_tier":"priority")")) +
           "\n";
  };
  auto input = FieldOf(Upload(line("ok") + line("fail") + "\r\n  \n", "batch"), "id");
  auto created = BatchPost(input);
  auto id = FieldOf(created, "id");
  ASSERT_FALSE(id.empty()) << created;
  auto get = [&] { return Get("/v1/batches/" + id); };
  ASSERT_TRUE(WaitFor([&] { return FieldOf(get(), "status") == "completed"; })) << get();
  auto result = get();
  EXPECT_THAT(result, HasSubstr(R"("total":2,"completed":1,"failed":1)"));
  EXPECT_TRUE(backend_.saw_background.load());
  EXPECT_THAT(Get("/v1/batches"), HasSubstr(id));
  EXPECT_THAT(Get("/v1/files/" + FieldOf(result, "output_file_id") + "/content"),
              AllOf(HasSubstr(R"("custom_id":"ok")"), HasSubstr(R"("service_tier":"flex")")));
  EXPECT_THAT(Get("/v1/files/" + FieldOf(result, "error_file_id") + "/content"),
              HasSubstr("context_length_exceeded"));
  EXPECT_THAT(BatchPost(input, "/v1/files"), StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(BatchPost(input, "/v1/chat/completions", "2h"), StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(BatchPost(FieldOf(Upload("bad", "batch"), "id")), StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(BatchPost(FieldOf(Upload(line("a")), "id")), StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(BatchPost("file-unknown"), StartsWith("HTTP/1.1 404"));
}
TEST_F(ServerTest, LocalRoutesAndQuotedFilename) {
  auto discovery = Get("/llmp/v1/discovery");
  for (auto route :
       {"POST /v1/files", "GET /v1/files/{id}/content", "POST /v1/batches",
        "GET /sdapi/v1/progress", "POST /sdapi/v1/interrupt", "POST /sdapi/v1/interrogate",
        "GET /sdapi/v1/samplers", "GET /sdapi/v1/schedulers"})
    EXPECT_THAT(discovery, HasSubstr(route));
  EXPECT_THAT(Exchange(PostPath("/v1/files", "{}")), StartsWith("HTTP/1.1 415"));
  EXPECT_THAT(Exchange("DELETE /v1/files/x/content HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              AllOf(StartsWith("HTTP/1.1 405"), HasSubstr("Allow: GET\r\n")));
  EXPECT_EQ(
      FieldOf(Exchange(PostMultipart(
                  "/v1/files", "b",
                  "--b\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nuser_data\r\n"
                  "--b\r\nContent-Disposition: form-data; filename=\"a;b.txt\"; "
                  "name=\"file\"\r\n\r\nx\r\n--b--\r\n")),
              "filename"),
      "a;b.txt");
  EXPECT_THAT(
      Exchange(Post(
          R"({"model":"alpha","messages":[{"role":"user","content":[{"type":"file","file":{"file_id":null,"file_data":"aGVsbG8=","filename":"a.txt"}}]}]})")),
      StartsWith("HTTP/1.1 200"));
}
TEST_F(ServerTest, BatchReservesOutputSlotsAndProtectsOtherPrincipals) {
  Stop();
  api::ServerOptions opts;
  opts.max_files = 1;
  opts.max_batches = 1;
  Start(opts);
  const std::string line =
      R"({"custom_id":"a","method":"POST","url":"/v1/chat/completions","body":{"model":"alpha","messages":[{"role":"user","content":"ok"}]}})";
  EXPECT_THAT(BatchPost(FieldOf(Upload(line, "batch"), "id")), StartsWith("HTTP/1.1 507"));
  Stop();
  opts.max_files = 8;
  opts.api_keys = {"one", "two"};
  Start(opts);
  auto submit = [&](std::string key) {
    auto id = FieldOf(Upload(line, "batch", key), "id");
    return Exchange(PostPath(
        "/v1/batches",
        std::format(
            R"({{"input_file_id":"{}","completion_window":"24h","endpoint":"/v1/chat/completions"}})",
            id),
        key));
  };
  std::string one = "Authorization: Bearer one\r\n";
  auto path = "/v1/batches/" + FieldOf(submit(one), "id");
  ASSERT_TRUE(WaitFor([&] { return FieldOf(Get(path, one), "status") == "completed"; }));
  EXPECT_THAT(submit("Authorization: Bearer two\r\n"), StartsWith("HTTP/1.1 507"));
  EXPECT_EQ(FieldOf(Get(path, one), "status"), "completed");
}
TEST_F(ServerTest, BatchRetriesBusyItemAndDefersResultUnderMemoryPressure) {
  auto input = FieldOf(
      Upload(
          R"({"custom_id":"a","method":"POST","url":"/v1/chat/completions","body":{"model":"alpha","messages":[{"role":"user","content":"retry-batch"}]}}
{"custom_id":"b","method":"POST","url":"/v1/chat/completions","body":{"model":"alpha","messages":[{"role":"user","content":"block-error"}]}})",
          "batch"),
      "id");
  auto path = "/v1/batches/" + FieldOf(BatchPost(input), "id");
  WaitStarted();
  EXPECT_EQ(backend_.chat_calls.load(), 3U);
  rt::MemoryCharge pressure;
  auto& pool = server_->request_memory();
  pressure.Force(pool, pool.grant());
  backend_.release.store(true);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  pressure.Reset();
  ASSERT_TRUE(WaitFor([&] { return FieldOf(Get(path), "status") == "completed"; })) << Get(path);
  EXPECT_THAT(Get(path), HasSubstr(R"("completed":1,"failed":1)"));
  EXPECT_EQ(backend_.chat_calls.load(), 3U);
}
TEST_F(ServerTest, BatchDoesNotDrainInteractiveCohort) {
  api::ServerOptions options;
  options.keepalive = std::chrono::milliseconds(50);
  StartCooperative(options);
  cooperative_->pause_units.store(true);
  auto input = FieldOf(
      Upload(
          R"({"custom_id":"a","method":"POST","url":"/v1/chat/completions","body":{"model":"tiny","messages":[{"role":"user","content":"other"}]}})",
          "batch"),
      "id");
  int first = Connect(Post(Chat("a", R"(,"max_tokens":10)")));
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  auto path = "/v1/batches/" + FieldOf(BatchPost(input), "id");
  // Round-trip the same worker to let the synthetic request reach the FIFO.
  EXPECT_THAT(Get(path), HasSubstr("in_progress"));
  int second = Connect(Post(Chat("b", R"(,"stream":true)"), "llmp-progress: true\r\n"));
  std::string data;
  EXPECT_THAT(ReadUntil(second, data, R"("position":1)"), HasSubstr(R"("position":1)"));
  cooperative_->release.store(true);
  EXPECT_THAT(ReadUntil(second, data, "data: [DONE]"), HasSubstr("data: [DONE]"));
  EXPECT_EQ(cooperative_->peak.load(), 2U);
  (void)::close(first);
  (void)::close(second);
}
TEST_F(ServerTest, SdInterruptCancelsQueuedGeneration) {
  int blocker = Connect(Post(Chat("block")));
  WaitStarted();
  int image = Connect(PostPath("/sdapi/v1/txt2img", R"({"prompt":"queued"})"));
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_THAT(Exchange(PostPath("/sdapi/v1/interrupt", "{}")), StartsWith("HTTP/1.1 200"));
  std::string pending;
  EXPECT_THAT(ReadResponse(image, pending), HasSubstr("interrupted"));
  EXPECT_EQ(backend_.generate_images_calls.load(), 0U);
  backend_.release.store(true);
  (void)::close(image);
  (void)::close(blocker);
}
TEST_F(ServerTest, BatchYieldsToInteractive) {
  api::ServerOptions options;
  options.switching = {.quantum = std::chrono::seconds(30)};
  StartCooperative(options);
  auto input = FieldOf(
      Upload(
          R"({"custom_id":"a","method":"POST","url":"/v1/chat/completions","body":{"model":"alpha","messages":[{"role":"user","content":"long"}],"max_tokens":300}})",
          "batch"),
      "id");
  auto path = "/v1/batches/" + FieldOf(BatchPost(input), "id");
  ASSERT_TRUE(WaitFor([&] { return cooperative_->advances.load() != 0; }));
  EXPECT_THAT(Exchange(Post(Chat("substitute", "", "tiny"))), StartsWith("HTTP/1.1 200 "));
  EXPECT_EQ(cooperative_->yielded.load(), 1U);
  EXPECT_TRUE(WaitFor([&] { return FieldOf(Get(path), "status") == "completed"; }));
}
TEST_F(ServerTest, BatchLimitsAndShutdown) {
  Stop();
  api::ServerOptions options;
  options.max_batches = 1;
  options.max_batch_items = 1;
  backend_.release.store(false);
  Start(options);
  std::string line =
      R"({"custom_id":"a","method":"POST","url":"/v1/chat/completions","body":{"model":"alpha","messages":[{"role":"user","content":"block"}]}})";
  EXPECT_THAT(BatchPost(FieldOf(Upload(line + "\n" + line, "batch"), "id")),
              StartsWith("HTTP/1.1 413"));
  auto input = FieldOf(Upload(line, "batch"), "id");
  ASSERT_THAT(BatchPost(input), StartsWith("HTTP/1.1 200"));
  WaitStarted();
  EXPECT_THAT(BatchPost(input), StartsWith("HTTP/1.1 507"));
  Stop();
  EXPECT_TRUE(returned_.load());
  EXPECT_EQ(server_->response_bytes(), 0U);
}
TEST_F(ServerTest, BatchOtherEndpoints) {
  for (auto endpoint : {"/v1/responses", "/v1/embeddings"}) {
    auto body = std::string_view(endpoint) == "/v1/responses"
                    ? R"({"model":"alpha","input":"hi"})"
                    : R"({"model":"emb-gemma2","input":"hi"})";
    auto line =
        std::format(R"({{"custom_id":"a","method":"POST","url":"{}","body":{}}})", endpoint, body);
    auto path =
        "/v1/batches/" + FieldOf(BatchPost(FieldOf(Upload(line, "batch"), "id"), endpoint), "id");
    ASSERT_TRUE(WaitFor([&] { return FieldOf(Get(path), "status") == "completed"; }));
    EXPECT_THAT(Get(path), HasSubstr(R"("completed":1)")) << Get(path);
  }
}
TEST_F(ServerTest, BatchCancellation) {
  auto input = FieldOf(
      Upload(
          R"({"custom_id":"a","method":"POST","url":"/v1/chat/completions","body":{"model":"alpha","messages":[{"role":"user","content":"block"}]}})",
          "batch"),
      "id");
  auto path = "/v1/batches/" + FieldOf(BatchPost(input), "id");
  WaitStarted();
  auto queued = "/v1/batches/" + FieldOf(BatchPost(input), "id");
  EXPECT_THAT(Exchange(PostPath(queued + "/cancel", "{}")), HasSubstr("cancelling"));
  EXPECT_TRUE(WaitFor([&] { return FieldOf(Get(queued), "status") == "cancelled"; }));
  EXPECT_FALSE(backend_.cancelled.load());
  EXPECT_THAT(Exchange(PostPath(path + "/cancel", "{}")), HasSubstr("cancelling"));
  EXPECT_TRUE(WaitFor(
      [&] { return backend_.cancelled.load() && FieldOf(Get(path), "status") == "cancelled"; }));
  EXPECT_THAT(Exchange(Post(Chat("interactive"))), StartsWith("HTTP/1.1 200"));
}
TEST_F(ServerTest, SdProgressAndInterrupt) {
  EXPECT_THAT(Get("/openapi.json"), HasSubstr("/v1/batches/{id}/cancel"));
  EXPECT_THAT(Get("/sdapi/v1/samplers"), HasSubstr("Default"));
  EXPECT_THAT(Get("/sdapi/v1/schedulers"), HasSubstr("Automatic"));
  EXPECT_THAT(Get("/sdapi/v1/progress"), HasSubstr(R"("job_count":0)"));
  int fd =
      Connect(PostPath("/sdapi/v1/txt2img", R"({"prompt":"block","steps":10,"batch_size":4})"));
  ASSERT_TRUE(WaitFor([&] { return Get("/sdapi/v1/progress").contains(R"("progress":0.05)"); }));
  EXPECT_THAT(Exchange(PostPath("/sdapi/v1/interrupt", "{}")), StartsWith("HTTP/1.1 200"));
  std::string pending;
  EXPECT_THAT(ReadResponse(fd, pending), HasSubstr("interrupted"));
  (void)::close(fd);
  EXPECT_THAT(Get("/sdapi/v1/progress"), HasSubstr(R"("sampling_step":0)"));
}
TEST_F(ServerTest, StableDiffusionWebUiRoutes) {
  // GET /sdapi/v1/sd-models
  const std::string models_raw =
      Exchange("GET /sdapi/v1/sd-models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
  EXPECT_THAT(models_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(models_raw, HasSubstr("Content-Type: application/json\r\n"));
  auto models_doc = json::Parse(BodyOf(models_raw));
  ASSERT_TRUE(models_doc.has_value());
  ASSERT_GE(models_doc->root().size(), 1U);
  EXPECT_EQ(In(models_doc->root().at(0), {"title"}).string(), "image");
  EXPECT_EQ(In(models_doc->root().at(0), {"model_name"}).string(), "image");

  // GET /sdapi/v1/options (initial checkpoint defaults to first non-chat model: "image")
  const std::string opts_raw =
      Exchange("GET /sdapi/v1/options HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
  EXPECT_THAT(opts_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  auto opts_doc = json::Parse(BodyOf(opts_raw));
  ASSERT_TRUE(opts_doc.has_value());
  EXPECT_EQ(In(opts_doc->root(), {"sd_model_checkpoint"}).string(), "image");

  // POST /sdapi/v1/options (set checkpoint to "canvas", a non-chat, non-audio model)
  const std::string set_opts_raw =
      Exchange(PostPath("/sdapi/v1/options", R"({"sd_model_checkpoint":"canvas"})"));
  EXPECT_THAT(set_opts_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(BodyOf(set_opts_raw), "{}");

  const std::string opts2_raw =
      Exchange("GET /sdapi/v1/options HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
  auto opts2_doc = json::Parse(BodyOf(opts2_raw));
  ASSERT_TRUE(opts2_doc.has_value());
  EXPECT_EQ(In(opts2_doc->root(), {"sd_model_checkpoint"}).string(), "canvas");

  // Reset checkpoint back to "image" for subsequent requests
  Exchange(PostPath("/sdapi/v1/options", R"({"sd_model_checkpoint":"image"})"));

  // POST /sdapi/v1/txt2img
  const std::string txt2img_body =
      R"({"prompt":"a sunset over mountains","negative_prompt":"clouds","width":512,"height":512,"steps":25,"cfg_scale":7.5,"seed":42,"batch_size":2,"n_iter":1})";
  const std::string txt2img_raw = Exchange(PostPath("/sdapi/v1/txt2img", txt2img_body));
  EXPECT_THAT(txt2img_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(txt2img_raw, HasSubstr("Content-Type: application/json\r\n"));
  auto txt2img_doc = json::Parse(BodyOf(txt2img_raw));
  ASSERT_TRUE(txt2img_doc.has_value());
  EXPECT_EQ(In(txt2img_doc->root(), {"images"}).size(), 2U);
  EXPECT_EQ(In(txt2img_doc->root(), {"images"}).at(0).string(), "fake_b64_image_data");
  EXPECT_EQ(In(txt2img_doc->root(), {"parameters", "prompt"}).string(), "a sunset over mountains");
  EXPECT_EQ(In(txt2img_doc->root(), {"parameters", "negative_prompt"}).string(), "clouds");
  EXPECT_EQ(In(txt2img_doc->root(), {"parameters", "width"}).int64(), 512);
  EXPECT_EQ(In(txt2img_doc->root(), {"parameters", "height"}).int64(), 512);
  EXPECT_EQ(In(txt2img_doc->root(), {"parameters", "steps"}).int64(), 25);
  EXPECT_NEAR(In(txt2img_doc->root(), {"parameters", "cfg_scale"}).float64().value(), 1.0, 0.01);
  EXPECT_EQ(In(txt2img_doc->root(), {"parameters", "ignored"}).at(0).string(), "cfg_scale");
  EXPECT_EQ(In(txt2img_doc->root(), {"parameters", "seed"}).int64(), 42);
  EXPECT_FALSE(In(txt2img_doc->root(), {"info"}).string().empty());
  EXPECT_EQ(backend_.generate_images_calls.load(), 1U);
  EXPECT_EQ(backend_.last_image_prompt, "a sunset over mountains");
  EXPECT_EQ(backend_.last_image_steps, 25U);
  EXPECT_NEAR(backend_.last_image_guidance, 7.5f, 0.01f);
  EXPECT_EQ(backend_.last_image_seed, 42U);

  // POST /sdapi/v1/img2img (valid)
  std::vector<std::uint8_t> rgb_pixels(16 * 16 * 3, 128);
  auto png = llmp::model::EncodePng(rgb_pixels, 3, 16, 16);
  ASSERT_TRUE(png.has_value());
  std::string b64_png = api::Base64Encode(*png);
  const std::string img2img_body = std::format(
      R"({{"init_images":["{}"],"prompt":"watercolor style","denoising_strength":0.65,"width":512,"height":512}})",
      b64_png);
  const std::string img2img_raw = Exchange(PostPath("/sdapi/v1/img2img", img2img_body));
  EXPECT_THAT(img2img_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  auto img2img_doc = json::Parse(BodyOf(img2img_raw));
  ASSERT_TRUE(img2img_doc.has_value());
  EXPECT_EQ(In(img2img_doc->root(), {"images"}).size(), 1U);
  EXPECT_NEAR(backend_.last_image_denoising, 0.65f, 0.01f);

  // POST /sdapi/v1/img2img (missing init_images -> 400 Bad Request)
  const std::string bad_img2img_raw =
      Exchange(PostPath("/sdapi/v1/img2img", R"({"prompt":"watercolor style"})"));
  EXPECT_THAT(bad_img2img_raw, StartsWith("HTTP/1.1 400 "));

  // POST /sdapi/v1/img2img (invalid/corrupted init_image -> 400 Bad Request)
  const std::string corrupt_img2img_raw = Exchange(PostPath(
      "/sdapi/v1/img2img", R"({"init_images":["dGhpcyBpcyBub3QgYW4gaW1hZ2U="],"prompt":"test"})"));
  EXPECT_THAT(corrupt_img2img_raw, StartsWith("HTTP/1.1 400 "));
}

TEST_F(ServerTest, ChatCompletionsImageModelNonStreamingAndStreaming) {
  // Non-streaming chat completions targeting image model ("image")
  const std::string chat_body =
      R"({"model":"image","messages":[{"role":"user","content":"paint a cyberpunk city"}]})";
  const std::string chat_raw = Exchange(PostPath("/v1/chat/completions", chat_body));
  EXPECT_THAT(chat_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(chat_raw, HasSubstr("Content-Type: application/json\r\n"));
  auto chat_doc = json::Parse(BodyOf(chat_raw));
  ASSERT_TRUE(chat_doc.has_value());
  EXPECT_EQ(In(chat_doc->root(), {"choices"}).size(), 1U);
  EXPECT_EQ(In(In(chat_doc->root(), {"choices"}).at(0), {"finish_reason"}).string(), "stop");
  auto images = In(In(chat_doc->root(), {"choices"}).at(0), {"message", "images"});
  ASSERT_TRUE(images.is_array());
  ASSERT_EQ(images.size(), 1U);
  EXPECT_EQ(In(images.at(0), {"type"}).string(), "image_url");
  EXPECT_EQ(In(images.at(0), {"image_url", "url"}).string(),
            "data:image/png;base64,fake_b64_image_data");
  EXPECT_EQ(backend_.last_image_prompt, "paint a cyberpunk city");

  // Streaming chat completions targeting image model
  const std::string stream_body =
      R"({"model":"image","stream":true,"messages":[{"role":"user","content":"paint an aurora"}]})";
  const std::string stream_raw = Exchange(PostPath("/v1/chat/completions", stream_body));
  EXPECT_THAT(stream_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(stream_raw, HasSubstr("Content-Type: text/event-stream\r\n"));
  EXPECT_THAT(stream_raw, HasSubstr(R"("role":"assistant")"));
  EXPECT_THAT(stream_raw, HasSubstr(R"("url":"data:image/png;base64,fake_b64_image_data")"));
  EXPECT_THAT(stream_raw, HasSubstr(R"("finish_reason":"stop")"));
  EXPECT_THAT(stream_raw, HasSubstr("data: [DONE]\n\n"));
  EXPECT_EQ(backend_.last_image_prompt, "paint an aurora");

  // Empty prompt error -> 400 Bad Request
  const std::string empty_body = R"({"model":"image","messages":[{"role":"user","content":""}]})";
  const std::string empty_raw = Exchange(PostPath("/v1/chat/completions", empty_body));
  EXPECT_THAT(empty_raw, StartsWith("HTTP/1.1 400 "));
}

TEST_F(ServerTest, AudioTranscriptionsRoutesAndWindowing) {
  // Generate 1-second 16kHz mono audio
  std::vector<float> samples_1s(16000, 0.05f);
  auto wav_1s = llmp::base::EncodeWavPcm16(samples_1s, 16000, 1);
  ASSERT_TRUE(wav_1s.has_value());
  std::string b64_wav_1s = api::Base64Encode(*wav_1s);
  std::string data_uri_1s = "data:audio/wav;base64," + b64_wav_1s;

  // JSON request with default response_format ("json")
  const std::string json_body =
      std::format(R"({{"model":"whisper","file":"{}","response_format":"json"}})", data_uri_1s);
  const std::string json_raw = Exchange(PostPath("/v1/audio/transcriptions", json_body));
  EXPECT_THAT(json_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(json_raw, HasSubstr("Content-Type: application/json\r\n"));
  auto json_doc = json::Parse(BodyOf(json_raw));
  ASSERT_TRUE(json_doc.has_value());
  EXPECT_EQ(In(json_doc->root(), {"text"}).string(), "Hello world transcribing audio");
  EXPECT_EQ(backend_.transcribe_audio_calls.load(), 1U);
  EXPECT_EQ(backend_.last_transcription_windows, 1U);
  EXPECT_NEAR(backend_.last_transcription_duration, 1.0, 0.05);

  // Multipart/form-data request with response_format "verbose_json"
  const std::string boundary = "----WebKitFormBoundaryAudioTest12345";
  std::string multipart_body;
  multipart_body.append(std::format(
      "--{}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper\r\n", boundary));
  multipart_body.append(std::format(
      "--{}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n",
      boundary));
  multipart_body.append(std::format(
      "--{}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n", boundary));
  multipart_body.append(
      std::format("--{}\r\nContent-Disposition: form-data; name=\"file\"; "
                  "filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
                  boundary));
  multipart_body.append(reinterpret_cast<const char*>(wav_1s->data()), wav_1s->size());
  multipart_body.append(std::format("\r\n--{}--\r\n", boundary));

  const std::string mp_raw =
      Exchange(PostMultipart("/v1/audio/transcriptions", boundary, multipart_body));
  EXPECT_THAT(mp_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(mp_raw, HasSubstr("Content-Type: application/json\r\n"));
  auto mp_doc = json::Parse(BodyOf(mp_raw));
  ASSERT_TRUE(mp_doc.has_value());
  EXPECT_EQ(In(mp_doc->root(), {"task"}).string(), "transcribe");
  EXPECT_EQ(In(mp_doc->root(), {"language"}).string(), "en");
  EXPECT_EQ(In(mp_doc->root(), {"text"}).string(), "Hello world transcribing audio");
  EXPECT_NEAR(In(mp_doc->root(), {"duration"}).float64().value(), 1.0, 0.05);
  ASSERT_GE(In(mp_doc->root(), {"segments"}).size(), 1U);
  EXPECT_EQ(backend_.transcribe_audio_calls.load(), 2U);

  // Text response format
  const std::string text_body =
      std::format(R"({{"model":"whisper","file":"{}","response_format":"text"}})", data_uri_1s);
  const std::string text_raw = Exchange(PostPath("/v1/audio/transcriptions", text_body));
  EXPECT_THAT(text_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(text_raw, HasSubstr("Content-Type: text/plain\r\n"));
  EXPECT_EQ(BodyOf(text_raw), "Hello world transcribing audio\n");

  // SRT response format
  const std::string srt_body =
      std::format(R"({{"model":"whisper","file":"{}","response_format":"srt"}})", data_uri_1s);
  const std::string srt_raw = Exchange(PostPath("/v1/audio/transcriptions", srt_body));
  EXPECT_THAT(srt_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(srt_raw, HasSubstr("Content-Type: text/plain\r\n"));
  EXPECT_THAT(BodyOf(srt_raw),
              HasSubstr("00:00:00,000 --> 00:00:01,000\nHello world transcribing audio\n"));

  // VTT response format
  const std::string vtt_body =
      std::format(R"({{"model":"whisper","file":"{}","response_format":"vtt"}})", data_uri_1s);
  const std::string vtt_raw = Exchange(PostPath("/v1/audio/transcriptions", vtt_body));
  EXPECT_THAT(vtt_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(vtt_raw, HasSubstr("Content-Type: text/vtt\r\n"));
  EXPECT_THAT(BodyOf(vtt_raw), StartsWith("WEBVTT\n\n"));
  EXPECT_THAT(BodyOf(vtt_raw),
              HasSubstr("00:00:00.000 --> 00:00:01.000\nHello world transcribing audio\n"));

  // Invalid WAV header -> 400 Bad Request (invalid_wav_header)
  const std::string bad_wav_body =
      R"({"model":"whisper","file":"data:audio/wav;base64,bm90IGEgd2F2IGZpbGU="})";
  const std::string bad_wav_raw = Exchange(PostPath("/v1/audio/transcriptions", bad_wav_body));
  EXPECT_THAT(bad_wav_raw, StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(bad_wav_raw, HasSubstr("invalid_wav_header"));

  // > 30-second audio: verify 30s windowing split into 2 windows (30s and 5s)
  std::vector<float> samples_35s(16000 * 35, 0.02f);
  auto wav_35s = llmp::base::EncodeWavPcm16(samples_35s, 16000, 1);
  ASSERT_TRUE(wav_35s.has_value());
  std::string data_uri_35s = "data:audio/wav;base64," + api::Base64Encode(*wav_35s);
  const std::string win_body = std::format(
      R"({{"model":"whisper","file":"{}","response_format":"verbose_json"}})", data_uri_35s);
  const std::string win_raw = Exchange(PostPath("/v1/audio/transcriptions", win_body));
  EXPECT_THAT(win_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(backend_.last_transcription_windows, 2U);
  EXPECT_NEAR(backend_.last_transcription_duration, 35.0, 0.05);
  auto win_doc = json::Parse(BodyOf(win_raw));
  ASSERT_TRUE(win_doc.has_value());
  EXPECT_EQ(In(win_doc->root(), {"segments"}).size(), 2U);
  EXPECT_NEAR(In(In(win_doc->root(), {"segments"}).at(0), {"start"}).float64().value(), 0.0, 0.01);
  EXPECT_NEAR(In(In(win_doc->root(), {"segments"}).at(0), {"end"}).float64().value(), 30.0, 0.01);
  EXPECT_NEAR(In(In(win_doc->root(), {"segments"}).at(1), {"start"}).float64().value(), 30.0, 0.01);
  EXPECT_NEAR(In(In(win_doc->root(), {"segments"}).at(1), {"end"}).float64().value(), 35.0, 0.01);
}

TEST_F(ServerTest, AudioTranscriptionsBatchConcurrentRequests) {
  backend_.transcription_capacity.store(4);
  backend_.hold_transcribe.store(true);

  std::vector<float> samples_1s(16000, 0.05f);
  auto wav_1s = llmp::base::EncodeWavPcm16(samples_1s, 16000, 1);
  ASSERT_TRUE(wav_1s.has_value());
  const std::string body = std::format(
      R"({{"model":"whisper","file":"data:audio/wav;base64,{}","response_format":"json"}})",
      api::Base64Encode(*wav_1s));

  std::string raw_a, raw_b, raw_c;
  std::thread t_a([&] { raw_a = Exchange(PostPath("/v1/audio/transcriptions", body)); });
  while (!backend_.transcribe_entered.load())
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  std::thread t_b([&] { raw_b = Exchange(PostPath("/v1/audio/transcriptions", body)); });
  std::thread t_c([&] { raw_c = Exchange(PostPath("/v1/audio/transcriptions", body)); });
  // Wait briefly so t_b and t_c queue behind the in-flight first batch.
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  backend_.release_transcribe.store(true);
  t_a.join();
  t_b.join();
  t_c.join();

  EXPECT_THAT(raw_a, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(raw_b, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(raw_c, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(backend_.transcribe_audio_calls.load(), 3U);
  const std::scoped_lock lock(backend_.batch_mutex);
  ASSERT_GE(backend_.transcription_batches.size(), 2U);
  EXPECT_EQ(backend_.transcription_batches[0], 1U);
  EXPECT_EQ(backend_.transcription_batches[1], 2U);
}

TEST_F(ServerTest, MediaParserRefusalsPeakPrechargeAndVideoCancellation) {
  // 1. Multipart WAV peak precharge refuses when node budget cannot cover peak PCM + mono float
  std::vector<float> samples_1s(16000, 0.05f);
  auto wav_1s = llmp::base::EncodeWavPcm16(samples_1s, 16000, 1);
  ASSERT_TRUE(wav_1s.has_value());
  const std::string boundary = "----WebKitFormBoundaryPeakTest";
  std::string mp_body;
  mp_body.append(std::format(
      "--{}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper\r\n", boundary));
  mp_body.append(
      std::format("--{}\r\nContent-Disposition: form-data; name=\"file\"; "
                  "filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
                  boundary));
  mp_body.append(reinterpret_cast<const char*>(wav_1s->data()), wav_1s->size());
  mp_body.append(std::format("\r\n--{}--\r\n", boundary));

  // Capacity of 512 KiB (> peak WAV decode ~192 KiB), but grant floor is 16 KiB -> 503 busy
  llmp::runtime::RequestMemory tight_budget(/*floor=*/16384, /*capacity=*/512 * 1024);
  auto mp_refused = api::ParseAudioTranscriptionRequest(
      mp_body, &tight_budget, std::format("multipart/form-data; boundary={}", boundary));
  ASSERT_FALSE(mp_refused.has_value());
  EXPECT_EQ(mp_refused.error().status, 503);
  EXPECT_EQ(mp_refused.error().code, "request_memory_busy");
  EXPECT_EQ(tight_budget.used(), 0U);

  // Sufficient budget succeeds; the parser inspects the header and decodes no samples.
  llmp::runtime::RequestMemory ample_budget(/*floor=*/16ULL << 20U, /*capacity=*/64ULL << 20U);
  auto mp_ok = api::ParseAudioTranscriptionRequest(
      mp_body, &ample_budget, std::format("multipart/form-data; boundary={}", boundary));
  ASSERT_TRUE(mp_ok.has_value());
  EXPECT_NEAR(mp_ok->duration_seconds, 1.0, 0.05);
  EXPECT_EQ(ample_budget.used(), 0U);

  // 2. Per-request capacity exceeded returns 413, whereas node budget temporarily busy returns 503
  {
    std::string data_uri_1s = "data:audio/wav;base64," + api::Base64Encode(*wav_1s);
    const std::string json_body = std::format(R"({{"model":"whisper","file":"{}"}})", data_uri_1s);

    llmp::runtime::RequestMemory cap_exceeded(/*floor=*/4096, /*capacity=*/4096);
    auto cap_res = api::ParseAudioTranscriptionRequest(json_body, &cap_exceeded);
    ASSERT_FALSE(cap_res.has_value());
    EXPECT_EQ(cap_res.error().status, 413);

    llmp::runtime::RequestMemory busy_budget(/*floor=*/512 * 1024, /*capacity=*/512 * 1024);
    ASSERT_TRUE(busy_budget.TryCharge(500 * 1024));
    auto busy_res = api::ParseAudioTranscriptionRequest(json_body, &busy_budget);
    ASSERT_FALSE(busy_res.has_value());
    EXPECT_EQ(busy_res.error().status, 503);
    EXPECT_EQ(busy_res.error().code, "request_memory_busy");
    busy_budget.Release(500 * 1024);
  }

  // 3. VideoJobStore shares FundedRequest ownership during execution and releases full request
  // (prompt + image) on completion, failure, or expiry.
  {
    llmp::runtime::RequestMemory job_pool(/*floor=*/16ULL << 20U, /*capacity=*/64ULL << 20U);
    api::VideoJobStore store;
    api::VideoJobRequest req;
    req.model = "image";
    req.prompt = std::string(2048, 'p');
    req.image = std::vector<std::uint8_t>(4096, 0x7F);
    const std::uint64_t req_bytes = api::RequestBytes(req);
    llmp::runtime::MemoryCharge charge;
    ASSERT_TRUE(charge.Add(job_pool, req_bytes));
    const std::int64_t now = 1700000000;
    auto created = store.CreateJob(req, now, 3600, std::move(charge));
    ASSERT_TRUE(created.has_value());
    // The entry's own bookkeeping is charged beside the request.
    const std::uint64_t meta = job_pool.used() - req_bytes;
    EXPECT_GT(meta, 0U);

    // GetJobRequest returns a shared_ptr aliasing FundedRequest without duplicating memory
    auto exec_req = store.GetJobRequest(created->id);
    ASSERT_NE(exec_req, nullptr);
    EXPECT_EQ(exec_req->prompt.size(), 2048U);
    ASSERT_TRUE(exec_req->image.has_value());
    EXPECT_EQ(exec_req->image->size(), 4096U);
    EXPECT_EQ(job_pool.used(), req_bytes + meta);

    // CompleteJob releases store's reference to FundedRequest and charges output MP4 bytes;
    // while exec_req is still alive on the execution thread, its req_bytes charge stays funded!
    // Moving mp4 into CompleteJob transfers the underlying vector buffer without allocating a
    // second copy.
    std::vector<std::byte> mp4(512, std::byte{0x42});
    const std::byte* original_mp4_ptr = mp4.data();
    const std::size_t mp4_size = mp4.size();
    ASSERT_TRUE(store.CompleteJob(created->id, std::move(mp4), now + 1, &job_pool));
    EXPECT_EQ(store.GetJobRequest(created->id), nullptr);
    EXPECT_EQ(job_pool.used(), req_bytes + mp4_size + meta);

    // Dropping exec_req releases the FundedRequest (prompt + image) and its charge
    exec_req.reset();
    EXPECT_EQ(job_pool.used(), mp4_size + meta);

    // GetContent shares funded ownership of the MP4 payload with zero copy so the charge
    // stays live until both the job entry and any in-flight HTTP response release it
    auto taken = store.GetContent(created->id, now + 1);
    ASSERT_TRUE(taken.has_value());
    EXPECT_EQ(taken->size(), mp4_size);
    EXPECT_EQ(taken->data(), original_mp4_ptr);
    EXPECT_EQ(job_pool.used(), mp4_size + meta);
    EXPECT_TRUE(store.DeleteJob(created->id));
    EXPECT_EQ(job_pool.used(), mp4_size);
    taken.reset();
    EXPECT_EQ(job_pool.used(), 0U);

    // Create a second job: DeleteJob while execution holds exec_req2 keeps req_bytes funded until
    // exec_req2 is released
    llmp::runtime::MemoryCharge charge2;
    ASSERT_TRUE(charge2.Add(job_pool, req_bytes));
    auto created2 = store.CreateJob(req, now + 2, 3600, std::move(charge2));
    ASSERT_TRUE(created2.has_value());
    auto exec_req2 = store.GetJobRequest(created2->id);
    ASSERT_NE(exec_req2, nullptr);
    EXPECT_TRUE(store.DeleteJob(created2->id));
    EXPECT_FALSE(store.GetJob(created2->id, now + 3).has_value());
    EXPECT_EQ(job_pool.used(), req_bytes);  // the entry's metadata went with it
    exec_req2.reset();
    EXPECT_EQ(job_pool.used(), 0U);

    // Create a third job: queued jobs do not expire while waiting, and once terminal, TTL expiry
    // prunes the job record and releases its charge.
    llmp::runtime::MemoryCharge charge3;
    ASSERT_TRUE(charge3.Add(job_pool, req_bytes));
    auto created3 = store.CreateJob(req, now + 10, /*ttl_s=*/60, std::move(charge3));
    ASSERT_TRUE(created3.has_value());
    EXPECT_EQ(job_pool.used(), req_bytes + meta);
    auto still_queued = store.GetJob(created3->id, now + 100);
    ASSERT_TRUE(still_queued.has_value());
    EXPECT_EQ(still_queued->state, api::VideoJobState::kQueued);
    EXPECT_EQ(job_pool.used(), req_bytes + meta);
    ASSERT_TRUE(store.FailJob(created3->id, "terminal", now + 100));
    EXPECT_EQ(store.GetJobRequest(created3->id), nullptr);
    // The request is released; the failed entry's metadata and error text stay charged.
    EXPECT_EQ(job_pool.used(), meta + std::string_view("terminal").size());
    EXPECT_FALSE(store.GetJob(created3->id, now + 161).has_value());

    // Create a fourth job: empty output vector with substantial reserved capacity (1 MiB) is
    // rejected and its backing is released without retaining uncharged capacity
    llmp::runtime::MemoryCharge charge4;
    ASSERT_TRUE(charge4.Add(job_pool, req_bytes));
    auto created4 = store.CreateJob(req, now + 110, 3600, std::move(charge4));
    ASSERT_TRUE(created4.has_value());
    std::vector<std::byte> empty_reserved;
    empty_reserved.reserve(1ULL << 20U);
    ASSERT_EQ(empty_reserved.size(), 0U);
    ASSERT_GE(empty_reserved.capacity(), 1ULL << 20U);
    EXPECT_FALSE(store.CompleteJob(created4->id, std::move(empty_reserved), now + 111, &job_pool));
    auto failed_empty = store.GetJob(created4->id, now + 111);
    ASSERT_TRUE(failed_empty.has_value());
    EXPECT_EQ(failed_empty->state, api::VideoJobState::kFailed);
    EXPECT_FALSE(failed_empty->content_available);
    EXPECT_FALSE(store.GetContent(created4->id, now + 111).has_value());
    EXPECT_EQ(job_pool.used(), meta + failed_empty->error_message.size());
  }

  // 3b. Retained MP4s cannot push the request memory past its capacity: a result that
  // cannot be funded fails the job with a recorded error and holds nothing.
  {
    llmp::runtime::RequestMemory tight(/*floor=*/1ULL << 20U, /*capacity=*/1ULL << 20U);
    api::VideoJobStore store;
    api::VideoJobRequest req;
    req.model = "v";
    req.prompt = "p";
    llmp::runtime::MemoryCharge charge;
    ASSERT_TRUE(charge.Add(tight, api::RequestBytes(req)));
    auto created = store.CreateJob(req, 100, 3600, std::move(charge));
    ASSERT_TRUE(created.has_value());
    EXPECT_GT(store.QueuedRequestBytes(), 0U);
    std::vector<std::byte> big(2ULL << 20U, std::byte{1});
    EXPECT_FALSE(store.CompleteJob(created->id, std::move(big), 101, &tight));
    auto status = store.GetJob(created->id, 101);
    ASSERT_TRUE(status.has_value());
    EXPECT_EQ(status->state, api::VideoJobState::kFailed);
    EXPECT_FALSE(status->content_available);
    EXPECT_FALSE(status->error_message.empty());
    EXPECT_EQ(store.QueuedRequestBytes(), 0U);
    EXPECT_LE(tight.used(), tight.capacity());
    EXPECT_FALSE(store.GetContent(created->id, 101).has_value());
    // The failed job holds only its metadata and error text, so a chat request is
    // still admitted beside it.
    auto chat_request = Parse(R"({"model":"m","messages":[{"role":"user","content":"hi"}]})");
    ASSERT_TRUE(chat_request.has_value());
    llmp::runtime::MemoryCharge chat_charge;
    EXPECT_TRUE(chat_charge.Add(tight, api::RequestBytes(*chat_request)));
    chat_charge.Reset();

    // A large request's own bytes fund its result: once the executor and the store
    // drop the request, an MP4 that fits only in their place completes. A running
    // job's request is not counted as queued.
    api::VideoJobRequest large;
    large.model = "v";
    large.prompt.assign(std::size_t{600} << 10U, 'x');
    llmp::runtime::MemoryCharge large_charge;
    ASSERT_TRUE(large_charge.Add(tight, api::RequestBytes(large)));
    auto created_large = store.CreateJob(std::move(large), 102, 3600, std::move(large_charge));
    ASSERT_TRUE(created_large.has_value());
    EXPECT_GE(store.QueuedRequestBytes(), std::uint64_t{600} << 10U);
    ASSERT_TRUE(store.StartJob(created_large->id, 102));
    EXPECT_EQ(store.QueuedRequestBytes(), 0U);
    std::vector<std::byte> fits(std::size_t{600} << 10U, std::byte{2});
    EXPECT_TRUE(store.CompleteJob(created_large->id, std::move(fits), 103, &tight));
    EXPECT_LE(tight.used(), tight.capacity());
    EXPECT_TRUE(store.GetContent(created_large->id, 103).has_value());
  }

  // 4. Overlapping JSON document + RequestBytes allocations are funded additively (never max)
  {
    const std::string large_prompt(65536, 'a');
    const std::string image_json =
        std::format(R"({{"model":"image","prompt":"{}"}})", large_prompt);
    const std::uint64_t parse_bytes = json::ParseWorkingBytes(image_json);
    llmp::runtime::RequestMemory probe_mem(/*floor=*/16ULL << 20U, /*capacity=*/64ULL << 20U);
    auto ok_req = api::ParseImageGenerationRequest(image_json, &probe_mem);
    ASSERT_TRUE(ok_req.has_value());
    const std::uint64_t req_bytes = api::RequestBytes(*ok_req);

    // Budget larger than max(parse_bytes, req_bytes) alone, but smaller than parse_bytes +
    // req_bytes: must be refused because `document` and `request` are simultaneously live during
    // parsing!
    const std::uint64_t underfunded_cap = std::max(parse_bytes, req_bytes) + 4096;
    ASSERT_LT(underfunded_cap, parse_bytes + req_bytes);
    llmp::runtime::RequestMemory underfunded(/*floor=*/underfunded_cap,
                                             /*capacity=*/underfunded_cap);
    auto refused_img = api::ParseImageGenerationRequest(image_json, &underfunded);
    ASSERT_FALSE(refused_img.has_value());
    EXPECT_EQ(refused_img.error().status, 413);
    EXPECT_EQ(underfunded.used(), 0U);

    // Same additive overlap check for ParseSystemOneRequest
    const std::string sys1_json = std::format(
        R"({{"model":"alpha","state":"{}","questions":{{"q1":{{"type":"noul","prompt":"ok"}}}}}})",
        large_prompt);
    const std::uint64_t sys1_parse = json::ParseWorkingBytes(sys1_json);
    auto ok_sys1 = api::ParseSystemOneRequest(sys1_json, &probe_mem);
    ASSERT_TRUE(ok_sys1.has_value());
    const std::uint64_t sys1_req = api::RequestBytes(*ok_sys1);
    const std::uint64_t sys1_underfunded_cap = std::max(sys1_parse, sys1_req) + 4096;
    ASSERT_LT(sys1_underfunded_cap, sys1_parse + sys1_req);
    llmp::runtime::RequestMemory sys1_underfunded(/*floor=*/sys1_underfunded_cap,
                                                  /*capacity=*/sys1_underfunded_cap);
    auto refused_sys1 = api::ParseSystemOneRequest(sys1_json, &sys1_underfunded);
    ASSERT_FALSE(refused_sys1.has_value());
    EXPECT_EQ(refused_sys1.error().status, 413);
    EXPECT_EQ(sys1_underfunded.used(), 0U);
  }
}

TEST_F(ServerTest, CountTokensExecutesWithoutDispatcherSlotWhileDriverIsOccupied) {
  // Occupy the single dispatcher slot with a blocking chat completion request.
  const int blocked_fd =
      Connect(Post(R"({"model":"alpha","messages":[{"role":"user","content":"block"}]})"));
  ASSERT_TRUE(WaitFor([this] { return backend_.started.load(); }));

  // While the dispatcher slot is held, /v1/messages/count_tokens must still
  // succeed immediately without queuing for a dispatcher cohort slot, and must
  // run on the parse worker thread with a ThreadPulse rather than the I/O thread (R1-N7).
  const std::string count_resp = Exchange(
      PostCountTokens(R"({"model":"alpha","messages":[{"role":"user","content":"hello world"}]})"));
  EXPECT_THAT(count_resp, HasSubstr("HTTP/1.1 200 OK"));
  EXPECT_THAT(count_resp, HasSubstr(R"({"input_tokens":11})"));
  EXPECT_EQ(backend_.count_tokens_calls.load(), 1U);
  EXPECT_TRUE(backend_.count_tokens_had_pulse.load());

  backend_.release.store(true);
  std::string pending;
  (void)ReadResponse(blocked_fd, pending);
  (void)::close(blocked_fd);
}

TEST(ApiFixes, ToolChoiceEffortClefAndVideoJobs) {
  // 1. A14 & A16: Anthropic /v1/messages rejects tool_choice=any/tool without tools,
  //    and accepts output_config.effort="max".
  auto bad_tc = api::ParseMessagesRequest(
      R"({"model":"alpha","max_tokens":16,"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"hi"}]})");
  ASSERT_FALSE(bad_tc.has_value());
  EXPECT_EQ(bad_tc.error().status, 400);

  auto max_effort = api::ParseMessagesRequest(
      R"({"model":"alpha","max_tokens":16,"output_config":{"effort":"max"},"messages":[{"role":"user","content":"hi"}]})");
  ASSERT_TRUE(max_effort.has_value()) << max_effort.error().message;
  EXPECT_EQ(max_effort->reasoning_effort, "max");

  // 2. B-10: ParseSystemOneRequest rejects > 128 options.
  std::string many_opts =
      R"({"model":"alpha","state":"s","questions":{"q1":{"type":"choice","prompt":"p","options":{)";
  for (int i = 0; i < 129; ++i) {
    if (i > 0) many_opts += ",";
    many_opts += std::format(R"("o{}":"desc")", i);
  }
  many_opts += "}}}}";
  auto bad_sys1 = api::ParseSystemOneRequest(many_opts);
  ASSERT_FALSE(bad_sys1.has_value());
  EXPECT_EQ(bad_sys1.error().status, 400);

  // 3. B-11 / S1 P2-2: VideoJobStore defaults to max_stored_jobs=0 (unlimited count, bounded by
  //    RequestMemory and retention TTL, D-102) and never evicts unexpired terminal jobs before
  //    expires_at.
  {
    api::VideoJobStore default_store;
    EXPECT_EQ(default_store.max_stored_jobs(), 0U);
    api::VideoJobRequest vreq{};
    vreq.model = "image";
    vreq.prompt = "p";
    std::string first_id;
    for (int i = 0; i < 260; ++i) {
      auto created = default_store.CreateJob(vreq, 100 + i, 3600);
      ASSERT_TRUE(created.has_value());
      if (i == 0) first_id = created->id;
      ASSERT_TRUE(default_store.CompleteJob(created->id, {std::byte{0x01}}, 100 + i));
    }
    // Unexpired completed jobs past 256 are never evicted before expires_at.
    EXPECT_TRUE(default_store.GetJob(first_id, 500).has_value());

    api::VideoJobStore store;
    store.set_max_stored_jobs(2);
    auto a1 = store.CreateJob(vreq, 100, 60);
    auto a2 = store.CreateJob(vreq, 101, 60);
    ASSERT_TRUE(a1.has_value());
    ASSERT_TRUE(a2.has_value());
    ASSERT_TRUE(store.CompleteJob(a1->id, {std::byte{0x01}}, 100));
    // Unexpired completed job a1 is not evicted at t=102 (before expires_at=160).
    auto a3 = store.CreateJob(vreq, 102, 60);
    EXPECT_FALSE(a3.has_value());
    EXPECT_TRUE(store.GetJob(a1->id, 102).has_value());
    // Once a1 expires at t=161, a new job succeeds.
    auto a4 = store.CreateJob(vreq, 161, 60);
    EXPECT_TRUE(a4.has_value());
  }

  // 4. R1 A3: VideoJobStore expires_at == 0 while queued/running, starts countdown only
  //    upon transition to terminal state, and respects configurable retention.
  {
    api::VideoJobStore store;
    store.set_retention_seconds(120);
    EXPECT_EQ(store.retention_seconds(), 120);
    api::VideoJobRequest vreq{};
    vreq.model = "image";
    vreq.prompt = "p";
    auto queued = store.CreateJob(vreq, 1000);
    ASSERT_TRUE(queued.has_value());
    EXPECT_EQ(queued->expires_at, 0);
    EXPECT_TRUE(store.StartJob(queued->id, 1500));
    auto running_status = store.GetJob(queued->id, 5000);
    ASSERT_TRUE(running_status.has_value());
    EXPECT_EQ(running_status->expires_at, 0);
    EXPECT_TRUE(store.CompleteJob(queued->id, {std::byte{0x00}, std::byte{0x01}}, 6000));
    auto completed_status = store.GetJob(queued->id, 6010);
    ASSERT_TRUE(completed_status.has_value());
    EXPECT_EQ(completed_status->expires_at, 6120);
    EXPECT_FALSE(store.GetJob(queued->id, 6121).has_value());
  }

  // 5. R1 A7, A12, V1-M1: SD-WebUI parameter validation and effective cfg_scale reporting;
  //    Multipart missing header terminator and JSON audio ParseMediaSource error surfacing.
  {
    auto bad_sd_steps =
        api::ParseSdWebUiRequest(R"({"prompt":"p","steps":500})", nullptr, false, "image");
    EXPECT_FALSE(bad_sd_steps.has_value());
    auto bad_sd_batch =
        api::ParseSdWebUiRequest(R"({"prompt":"p","batch_size":32})", nullptr, false, "image");
    EXPECT_FALSE(bad_sd_batch.has_value());
    auto sd_cfg =
        api::ParseSdWebUiRequest(R"({"prompt":"p","cfg_scale":7.0})", nullptr, false, "image");
    ASSERT_TRUE(sd_cfg.has_value()) << sd_cfg.error().message;
    EXPECT_THAT(sd_cfg->ignored, ::testing::Contains("cfg_scale"));
    api::ImageGenerationResult sd_res{};
    sd_res.b64_images = {"AAAA"};
    const std::string sd_json = api::FormatSdWebUiResponse(*sd_cfg, sd_res);
    EXPECT_THAT(sd_json, HasSubstr(R"("cfg_scale":1.0)"));
    EXPECT_THAT(sd_json, HasSubstr(R"("ignored":["cfg_scale"])"));
    EXPECT_THAT(sd_json, ::testing::Not(HasSubstr("all_seeds")));
    sd_res.b64_images = {"AAAA", "BBBB"};
    sd_res.seeds = {7, 8};
    EXPECT_THAT(api::FormatSdWebUiResponse(*sd_cfg, sd_res), HasSubstr(R"("all_seeds":[7,8])"));

    auto bad_mp = api::ParseAudioTranscriptionRequest(
        "--b\r\nContent-Disposition: form-data; name=\"model\"\r\nno-double-crlf\r\n--b--\r\n",
        nullptr, "multipart/form-data; boundary=b");
    ASSERT_FALSE(bad_mp.has_value());
    EXPECT_EQ(bad_mp.error().status, 400);

    auto bad_json_audio = api::ParseAudioTranscriptionRequest(
        R"({"model":"whisper","file":"https://example.com/remote.wav"})", nullptr,
        "application/json");
    ASSERT_FALSE(bad_json_audio.has_value());
    EXPECT_EQ(bad_json_audio.error().status, 400);
    EXPECT_THAT(bad_json_audio.error().message, HasSubstr("remote media URLs are not permitted"));

    auto bad_video_seconds = api::ParseVideoJobRequest(
        R"({"model":"video","prompt":"p","fps":24,"seconds":20})", nullptr);
    ASSERT_FALSE(bad_video_seconds.has_value());
    EXPECT_EQ(bad_video_seconds.error().status, 400);
    EXPECT_EQ(bad_video_seconds.error().param, std::optional<std::string>{"seconds"});
  }
}

}  // namespace

// The decision record's state rendering is upstream's json.dumps(value,
// ensure_ascii=False, separators=(",", ":"), sort_keys=True); the expected
// text is CPython 3's own output for this document (computed outside the
// test, by `python3 -c 'import json; ...'`).
TEST(DecisionRecord, RendersJsonAsPythonJsonDumps) {
  const std::string input =
      R"({"b": 1, "a": [1.5, 1e+20, 0.0001, 1e-05, 1.2345678901234568e+17, -0.0, 2.5e-07, true, )"
      R"(null, "é\n\"\\\u0001"], "A": {"z": {}, "y": []}, "n": 0})";
  auto doc = json::Parse(input);
  ASSERT_TRUE(doc);
  EXPECT_EQ(llmp::runtime::RenderPythonJson(doc->root()),
            "{\"A\":{\"y\":[],\"z\":{}},\"a\":[1.5,1e+20,0.0001,1e-05,1.2345678901234568e+17,-0.0,"
            "2.5e-07,true,null,\"\xc3\xa9\\n\\\"\\\\\\u0001\"],\"b\":1,\"n\":0}");

  // Overflowing float literal must not abort in PythonFloat.
  auto inf_doc = json::Parse(R"({"x": 1e999, "y": -1e999})");
  ASSERT_TRUE(inf_doc);
  EXPECT_EQ(llmp::runtime::RenderPythonJson(inf_doc->root()), R"({"x":Infinity,"y":-Infinity})");
}

TEST(DecisionRecord, RejectsNonFiniteSystemOneNumbersAndHandlesSingleChoiceConfidence) {
  // Non-finite numbers in state, instructions, or criteria return 400 instead of aborting.
  auto bad_state = api::ParseSystemOneRequest(
      R"({"model":"m","state":{"x":1e999},"questions":{"q":{"type":"noul"}}})");
  ASSERT_FALSE(bad_state.has_value());
  EXPECT_EQ(bad_state.error().status, 400);
  EXPECT_EQ(bad_state.error().param, "state");

  auto bad_inst = api::ParseSystemOneRequest(
      R"({"model":"m","state":"ok","questions":{"q":{"type":"noul","instructions":{"k":1e999}}}})");
  ASSERT_FALSE(bad_inst.has_value());
  EXPECT_EQ(bad_inst.error().status, 400);
  EXPECT_EQ(bad_inst.error().param, "instructions");

  auto bad_crit = api::ParseSystemOneRequest(
      R"({"model":"m","state":"ok","questions":{"q":{"type":"choice","criteria":{"a":{"v":1e999}}}}})");
  ASSERT_FALSE(bad_crit.has_value());
  EXPECT_EQ(bad_crit.error().status, 400);
  EXPECT_EQ(bad_crit.error().param, "criteria");

  // 1-option choice question must produce finite confidence (1.0) and valid JSON.
  auto single_choice = api::ParseSystemOneRequest(
      R"({"model":"m","state":"ok","questions":[{"id":"c1","type":"choice","options":["only"]}]})");
  ASSERT_TRUE(single_choice.has_value()) << single_choice.error().message;
  llmp::runtime::DecisionRecord record;
  record.tokens = {1, 2, 3};
  record.option_ids = {{"only"}};
  const std::array<double, 1> logits{2.5};
  const api::SystemOneResult res = llmp::runtime::DecisionAnswers(*single_choice, record, logits);
  ASSERT_EQ(res.answers.size(), 1U);
  EXPECT_TRUE(std::isfinite(res.answers[0].confidence));
  EXPECT_DOUBLE_EQ(res.answers[0].confidence, 1.0);
  const std::string json_out = llmp::runtime::DecisionJson("m", *single_choice, res);
  auto parsed_out = json::Parse(json_out);
  ASSERT_TRUE(parsed_out.has_value()) << json_out;
}

// A decision record's options as upstream's question_options makes them:
// noul true then false with its defaults, choice by key (a choice named
// alone has no description), score by level; a score of levels alone (no
// descriptions) is refused rather than given invented labels.
TEST(DecisionRecord, OptionsFollowUpstreamAndRefuseLevelsOnlyScores) {
  const auto* form =
      llmp::spec::DecisionTemplateOf(llmp::spec::mappings::kClefDecisionArchitecture);
  ASSERT_NE(form, nullptr);
  const auto parse = [](std::string_view question) {
    auto r =
        api::ParseSystemOneRequest(std::string(R"({"model":"m","state":"x","questions":{"q":)") +
                                   std::string(question) + "}}");
    EXPECT_TRUE(r.has_value());
    return std::move(r->questions.at(0));
  };
  auto noul = llmp::runtime::DecisionOptions(*form, parse(R"({"type":"noul"})"));
  ASSERT_TRUE(noul);
  ASSERT_EQ(noul->size(), 2U);
  EXPECT_EQ((*noul)[0].first, "true");
  EXPECT_EQ((*noul)[0].second, "\"The proposition is true or the answer is yes.\"");
  auto array =
      llmp::runtime::DecisionOptions(*form, parse(R"({"type":"choice","options":["b","a"]})"));
  ASSERT_TRUE(array);
  EXPECT_EQ((*array)[0].first, "a");
  EXPECT_FALSE((*array)[0].second.has_value());  // named alone: no description
  auto named = llmp::runtime::DecisionOptions(
      *form, parse(R"({"type":"choice","criteria":{"x":null,"w":{"k":1}}})"));
  ASSERT_TRUE(named);
  EXPECT_EQ((*named)[0].first, "w");
  EXPECT_EQ((*named)[0].second, "{\"k\":1}");
  EXPECT_FALSE((*named)[1].second.has_value());
  auto levels = llmp::runtime::DecisionOptions(*form, parse(R"({"type":"score","levels":5})"));
  ASSERT_FALSE(levels);
  EXPECT_EQ(levels.error().status, 400);
  auto score =
      llmp::runtime::DecisionOptions(*form, parse(R"({"type":"score","criteria":["low","high"]})"));
  ASSERT_TRUE(score);
  EXPECT_EQ((*score)[1].first, "1");
  EXPECT_EQ((*score)[1].second, "\"high\"");

  // Clef-Omni template: 64,000 max_length and per-image trailing newline.
  const auto* omni_form =
      llmp::spec::DecisionTemplateOf(llmp::spec::mappings::kClefOmniDecisionArchitecture);
  ASSERT_NE(omni_form, nullptr);
  EXPECT_EQ(omni_form->max_length, 64000U);
  EXPECT_TRUE(omni_form->media_after_each);
  EXPECT_EQ(omni_form->audio_begin, "<|audio_start|>");
  EXPECT_EQ(omni_form->audio_end, "<|audio_end|>");
  EXPECT_EQ(omni_form->audio_after, "\n");
  EXPECT_TRUE(form->audio_begin.empty());

  // /v1/systemone parses base64 audio data URLs and refuses malformed/non-audio items.
  auto audio_empty = api::ParseSystemOneRequest(
      R"({"model":"m","state":"x","audio":[],"questions":{"q":{"type":"noul"}}})");
  EXPECT_TRUE(audio_empty.has_value());
  EXPECT_TRUE(audio_empty->audio.empty());
  auto audio_null = api::ParseSystemOneRequest(
      R"({"model":"m","state":"x","audio":null,"questions":{"q":{"type":"noul"}}})");
  EXPECT_TRUE(audio_null.has_value());
  auto audio_present = api::ParseSystemOneRequest(
      R"({"model":"m","state":"x","audio":["data:audio/wav;base64,AAAA"],"questions":{"q":{"type":"noul"}}})");
  ASSERT_TRUE(audio_present.has_value());
  ASSERT_EQ(audio_present->audio.size(), 1U);
  EXPECT_EQ(audio_present->audio[0].media_type, "audio/wav");
  EXPECT_EQ(audio_present->audio[0].bytes.size(), 3U);
  auto audio_bad = api::ParseSystemOneRequest(
      R"({"model":"m","state":"x","audio":["data:image/png;base64,AAAA"],"questions":{"q":{"type":"noul"}}})");
  ASSERT_FALSE(audio_bad.has_value());
  EXPECT_EQ(audio_bad.error().status, 400);
  EXPECT_EQ(audio_bad.error().param, "audio");
}

// Decisions to one model queued behind a running one join it as one batch
// (rule 11): with a capacity of 4, the first runs alone (the others arrive
// while it holds), then the three queued ones run as one DecideBatch, each
// answered with its own result.
TEST_F(ServerTest, QueuedSystemOneDecisionsToOneModelRunAsOneBatch) {
  backend_.decision_capacity.store(4);
  backend_.hold_decide.store(true);
  const std::string body = R"({"model":"alpha","state":"x","questions":{"q":{"type":"noul"}}})";
  std::vector<std::string> raws(4);
  std::vector<std::thread> clients;
  clients.emplace_back([&] { raws[0] = Exchange(PostSystemOne(body)); });
  while (!backend_.decide_entered.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  for (std::size_t i = 1; i < 4; ++i)
    clients.emplace_back([&, i] { raws[i] = Exchange(PostSystemOne(body)); });
  // Time for the three to be parsed and queued behind the held batch.
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  backend_.release_decide.store(true);
  for (auto& client : clients) client.join();
  for (const auto& raw : raws) EXPECT_THAT(raw, StartsWith("HTTP/1.1 200 OK\r\n")) << raw;
  const std::scoped_lock lock(backend_.batch_mutex);
  EXPECT_EQ(backend_.decision_batches, (std::vector<std::size_t>{1, 3}));
  EXPECT_EQ(backend_.decide_calls.load(), 4U);
}

TEST_F(ServerTest, SystemOneCoalescesConcurrentRequestsIntoOneBatch) {
  Stop();
  backend_.decision_capacity.store(4);
  api::ServerOptions options;
  // Far past the test's own steps: the wait ends when the batch is full.
  options.systemone_coalesce_window = std::chrono::seconds(10);
  Start(options);

  const std::string body = R"({"model":"alpha","state":"x","questions":{"q":{"type":"noul"}}})";
  const std::string req = PostSystemOne(body);
  const std::size_t split = req.find("\r\n\r\n") + 4 + 12;

  std::array<int, 4> fds{-1, -1, -1, -1};
  for (int& fd : fds) {
    fd = Connect(std::string_view(req).substr(0, split));
    ASSERT_GE(fd, 0);
  }
  ASSERT_TRUE(WaitFor([&] { return server_->coalesce_state().systemone == 4; }));

  for (int fd : fds) {
    EXPECT_TRUE(llmp::runtime::http::WriteAll(fd, std::string_view(req).substr(split)));
  }

  for (int fd : fds) {
    std::string pending;
    const std::string raw = ReadResponse(fd, pending);
    (void)::close(fd);
    EXPECT_THAT(raw, StartsWith("HTTP/1.1 200 OK\r\n")) << raw;
  }

  const std::scoped_lock lock(backend_.batch_mutex);
  EXPECT_EQ(backend_.decision_batches, (std::vector<std::size_t>{4}));
  EXPECT_EQ(backend_.decide_calls.load(), 4U);
}

TEST_F(ServerTest, SystemOneSingleRequestDoesNotWaitForCoalesceWindow) {
  Stop();
  backend_.decision_capacity.store(4);
  api::ServerOptions options;
  options.systemone_coalesce_window = std::chrono::milliseconds(500);
  Start(options);

  const std::string body = R"({"model":"alpha","state":"x","questions":{"q":{"type":"noul"}}})";
  const std::string raw = Exchange(PostSystemOne(body));

  EXPECT_THAT(raw, StartsWith("HTTP/1.1 200 OK\r\n")) << raw;
  EXPECT_EQ(server_->coalesce_state().armed, 0U)
      << "C1 request waited for systemone_coalesce_window";
  const std::scoped_lock lock(backend_.batch_mutex);
  EXPECT_EQ(backend_.decision_batches, (std::vector<std::size_t>{1}));
}

TEST_F(ServerTest, RetrievalBatchesByOperation) {
  Stop();
  backend_.custom_models = {{.name = "both", .chat = false, .rerank = true, .moderation = true}};
  Start({});
  const auto rank = PostPath(
      "/v1/rerank", R"({"model":"both","query":"q","documents":"hit","top_n":0,"user":"u"})");
  const auto guard = PostPath("/v1/moderations", R"({"model":"both","input":"flag"})");
  backend_.hold_retrieval = true;
  std::array<std::string, 5> responses;
  std::vector<std::thread> clients;
  clients.emplace_back([&] { responses[0] = Exchange(rank); });
  EXPECT_TRUE(WaitFor([&] { return backend_.retrieval_entered.load(); }));
  for (std::size_t i = 1; i < responses.size(); ++i)
    clients.emplace_back([&, i] { responses[i] = Exchange(i % 2 ? guard : rank); });
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  backend_.hold_retrieval = false;
  for (auto& client : clients) client.join();
  for (std::size_t i = 0; i < responses.size(); ++i)
    EXPECT_THAT(responses[i], HasSubstr(i % 2 ? R"("flagged":true)" : R"("relevance_score":1)"));
  EXPECT_EQ(backend_.rank_batch.load(), 2U);
  EXPECT_EQ(backend_.moderation_batch.load(), 2U);
}

TEST(ApiRetrieval, OptionalNullsAndTruncation) {
  rt::RequestMemory memory(1U << 20U);
  api::DefaultModelScope scope("m");
  using enum api::TextProtocol;
  auto v1 = api::ParseRerankRequest(
      R"({"model":"m","query":"q","documents":"x","top_n":null,"return_documents":null,"user":null})",
      memory, kOpenAI);
  ASSERT_TRUE(v1);
  EXPECT_FALSE(v1->top_n);
  auto v2 = api::ParseRerankRequest(
      R"({"model":"m","query":"q","documents":["x"],"top_n":null,"return_documents":null})", memory,
      kCohere);
  ASSERT_TRUE(v2);
  EXPECT_EQ(v2->truncate, api::Truncation::kEnd);
  auto rank = api::ParseRerankRequest(
      R"({"model":null,"query":"q","texts":["x"],"return_text":null,"raw_scores":null,"truncate":null,"truncation_direction":null})",
      memory, kTei);
  ASSERT_TRUE(rank);
  EXPECT_EQ(rank->truncate, api::Truncation::kEnd);
  EXPECT_TRUE(api::ParseModerationRequest(R"({"input":"x","model":null})", memory));
  auto tei = api::ParseEmbeddingRequest(
      R"({"inputs":"x","model":null,"truncate":null,"normalize":null,"truncation_direction":null,"dimensions":null,"prompt_name":null})",
      &memory, kTei);
  ASSERT_TRUE(tei);
  EXPECT_EQ(tei->truncate, api::Truncation::kEnd);
  auto co = api::ParseEmbeddingRequest(
      R"({"model":"m","texts":["x"],"input_type":null,"embedding_types":null,"truncate":null,"output_dimension":null})",
      &memory, kCohere);
  ASSERT_TRUE(co);
  EXPECT_EQ(co->truncate, api::Truncation::kEnd);
  EXPECT_TRUE(co->ignored.empty());
  co = api::ParseEmbeddingRequest(
      R"({"model":"m","texts":["x"],"truncate":"NONE","output_dimension":2})", &memory, kCohere);
  ASSERT_TRUE(co);
  EXPECT_EQ(co->truncate, api::Truncation::kNone);
  EXPECT_EQ(co->dimensions, 2U);
  for (std::string_view side : {"Left", "left", "Right", "right"}) {
    const auto mode =
        side == "Left" || side == "left" ? api::Truncation::kStart : api::Truncation::kEnd;
    rank = api::ParseRerankRequest(
        std::format(R"({{"query":"q","texts":["a"],"truncation_direction":"{}","truncate":true}})",
                    side),
        memory, kTei);
    ASSERT_TRUE(rank);
    EXPECT_EQ(rank->truncate, mode);
    tei = api::ParseEmbeddingRequest(
        std::format(
            R"({{"inputs":"x","dimensions":3,"truncate":true,"truncation_direction":"{}"}})", side),
        &memory, kTei);
    ASSERT_TRUE(tei);
    EXPECT_EQ(tei->truncate, mode);
    EXPECT_EQ(tei->dimensions, 3U);
  }
}

TEST(ApiRetrieval, ValidationIdentifiesFields) {
  rt::RequestMemory memory(1U << 20U);
  auto bad = api::ParseEmbeddingRequest(R"({"model":"m","input":["ok",2]})");
  ASSERT_FALSE(bad);
  EXPECT_EQ(bad.error().param, "input");
  EXPECT_THAT(bad.error().message, HasSubstr("input[1]"));
  bad = api::ParseEmbeddingRequest(R"({"inputs":"x","normalize":1})", &memory,
                                   api::TextProtocol::kTei);
  ASSERT_FALSE(bad);
  EXPECT_THAT(bad.error().message, HasSubstr("boolean"));
  EXPECT_FALSE(api::ParseModerationRequest(R"({"model":"m","input":"x","input":"y"})", memory));
  EXPECT_FALSE(
      api::ParseRerankRequest(R"({"model":"m","query":"x","documents":"x","documents":"y"})",
                              memory, api::TextProtocol::kOpenAI));
  EXPECT_FALSE(api::ParseRerankRequest(R"({"model":"m","query":"x","texts":["x"],"texts":["y"]})",
                                       memory, api::TextProtocol::kTei));
}

TEST_F(ServerTest, RetrievalRejectsWrongClassifier) {
  Stop();
  backend_.custom_models = {{.name = "rank", .chat = false, .rerank = true},
                            {.name = "guard", .chat = false, .moderation = true}};
  Start({});
  EXPECT_THAT(Exchange(PostPath("/v1/moderations", R"({"model":"rank","input":"q"})")),
              HasSubstr("400 Bad Request"));
  EXPECT_THAT(
      Exchange(PostPath("/v1/rerank", R"({"model":"guard","query":"q","documents":["d"]})")),
      HasSubstr("400 Bad Request"));
}

TEST_F(ServerTest, RetrievalReranksAllProtocols) {
  Stop();
  backend_.custom_models = {{.name = "rank", .chat = false, .rerank = true}};
  Start({});
  auto v1 = BodyOf(Exchange(PostPath(
      "/v1/rerank",
      R"({"model":"rank","query":"q","documents":["a",{"text":"hit"},"hit"],"top_n":2,"return_documents":true})")));
  ASSERT_TRUE(llmp::base::json::Parse(v1)) << v1;
  EXPECT_THAT(
      v1,
      HasSubstr(
          R"("model":"rank","results":[{"index":1,"relevance_score":1,"document":{"text":"hit"}},{"index":2,"relevance_score":1,"document":{"text":"hit"}}])"));
  EXPECT_THAT(v1, HasSubstr(R"("total_tokens":7)"));
  auto v2 = BodyOf(Exchange(
      PostPath("/v2/rerank", R"({"model":"rank","query":"q","documents":["a","hit"],"top_n":1})")));
  ASSERT_TRUE(llmp::base::json::Parse(v2)) << v2;
  EXPECT_THAT(v2, HasSubstr(R"("results":[{"index":1,"relevance_score":1}])"));
  EXPECT_THAT(v2, HasSubstr(R"("api_version":{"version":"2"},"billed_units":{"search_units":1})"));
  EXPECT_EQ(
      BodyOf(Exchange(PostPath(
          "/rerank",
          R"({"query":"q","texts":["a","hit"],"return_text":true,"raw_scores":true,"truncate":true})"))),
      R"([{"index":1,"score":2,"text":"hit"},{"index":0,"score":-1,"text":"a"}])");
  EXPECT_EQ(BodyOf(Exchange(PostPath("/rerank", R"({"model":"rank","query":"q","texts":["a"]})"))),
            R"([{"index":0,"score":0}])");
  for (auto body : {R"({"model":"rank","query":"","documents":["x"]})",
                    R"({"model":"rank","query":"q","documents":[]})",
                    R"({"model":"rank","query":"q","documents":[{"text":1}]})",
                    R"({"model":"rank","query":"q","documents":["x"],"top_n":-1})",
                    R"({"model":"rank","query":"q","documents":["x"],"rank_fields":[]})",
                    R"({"model":"rank","query":"q","documents":["x"],"max_chunks_per_doc":1})"}) {
    EXPECT_THAT(Exchange(PostPath("/v1/rerank", body)), StartsWith("HTTP/1.1 400")) << body;
  }
}

TEST(EmbeddingInputTest, StructuredItemsKeepOrderAndRejectAmbiguousReferences) {
  auto r = api::ParseEmbeddingRequest(
      R"({"model":"m","input":["a",{"image_url":{"detail":"low","url":"data:image/png;base64,AAAA"}},{"file_id":"f"},{"text":"b"}]})");
  ASSERT_TRUE(r);
  using Kind = api::EmbeddingInputKind;
  EXPECT_EQ(r->inputs, (std::vector<std::string>{"a", "data:image/png;base64,AAAA", "f", "b"}));
  EXPECT_EQ(r->input_kinds,
            (std::vector<Kind>{Kind::kText, Kind::kImageUrl, Kind::kFileId, Kind::kText}));
  EXPECT_FALSE(api::ParseEmbeddingRequest(R"({"model":"m","input":{"file_id":"a","text":"b"}})"));
  EXPECT_FALSE(api::ParseEmbeddingRequest(R"({"model":"m","input":{"file_id":""}})"));
  EXPECT_FALSE(api::ParseEmbeddingRequest(R"({"model":"m","input":{"image_url":{"url":42}}})"));
  for (auto protocol : {api::TextProtocol::kTei, api::TextProtocol::kCohere}) {
    auto mixed = api::ParseEmbeddingRequest(
        R"({"model":"m","inputs":["a",{"image_url":"data:image/png;base64,AAAA"},{"file_id":"f"}]})",
        nullptr, protocol);
    ASSERT_TRUE(mixed);
    EXPECT_EQ(mixed->input_kinds, (std::vector<Kind>{Kind::kText, Kind::kImageUrl, Kind::kFileId}));
  }
}

TEST_F(ServerTest, EmbeddingFileResolution) {
  Stop();
  backend_.custom_models = {{.name = "dense", .chat = false, .embedding = true, .vision = true}};
  Start({});
  auto png = llmp::model::EncodePng(std::vector<std::uint8_t>(std::size_t{3} * 64 * 64), 3, 64, 64);
  ASSERT_TRUE(png);
  auto id = FieldOf(
      Upload(std::string_view(reinterpret_cast<const char*>(png->data()), png->size()), "vision"),
      "id");
  auto send = [&](std::string_view path, std::string_view field, std::string_view file) {
    return Exchange(PostPath(
        std::string(path),
        std::format(R"({{"model":"dense","{}":["query",{{"file_id":"{}"}}]}})", field, file)));
  };
  EXPECT_THAT(send("/v1/embeddings", "input", id), StartsWith("HTTP/1.1 200"));
  EXPECT_THAT(send("/embed", "inputs", id), StartsWith("HTTP/1.1 200"));
  auto reply = send("/v2/embed", "inputs", id);
  EXPECT_THAT(reply, StartsWith("HTTP/1.1 200"));
  EXPECT_THAT(reply, Not(HasSubstr("data:image")));
  EXPECT_THAT(send("/v1/embeddings", "input", FieldOf(Upload("hello"), "id")),
              StartsWith("HTTP/1.1 400"));
}
TEST_F(ServerTest, TextOnlyEmbeddingRejectsMixedImagesBeforeDispatch) {
  const auto response = Exchange(PostPath(
      "/v1/embeddings", R"({"model":"emb-gemma2","input":["text",{"file_id":"file-1"}]})"));
  EXPECT_THAT(response, StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(response, HasSubstr("unsupported_modality"));
  const auto text =
      Exchange(PostPath("/v1/embeddings", R"({"model":"emb-gemma2","input":{"text":"hello"}})"));
  EXPECT_THAT(text, StartsWith("HTTP/1.1 200"));
}

TEST_F(ServerTest, SingleVectorRoutesSkipTokenEmbeddingDefault) {
  Stop();
  backend_.custom_models = {
      {.name = "rows", .chat = false, .embedding = true, .token_embeddings = true},
      {.name = "dense", .chat = false, .embedding = true}};
  api::ServerOptions options;
  options.default_model = "rows";
  Start(options);
  EXPECT_THAT(Exchange(PostPath("/embed", R"({"inputs":"x"})")), StartsWith("HTTP/1.1 200"));
  EXPECT_THAT(Exchange(PostPath("/v2/embed", R"({"model":"default","texts":["x"]})")),
              StartsWith("HTTP/1.1 200"));
  // Ollama requires a model and echoes the caller's alias in the response.
  EXPECT_THAT(Exchange(PostPath("/api/embed", R"({"model":"default","input":"x"})")),
              StartsWith("HTTP/1.1 200"));
  EXPECT_THAT(Exchange(PostPath("/api/embed", R"({"model":"rows","input":"x"})")),
              StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(Exchange(PostPath("/v1/embeddings", R"({"input":"x"})")),
              HasSubstr(R"("model":"rows")"));
}

TEST_F(ServerTest, RetrievalEmbeddings) {
  EXPECT_EQ(
      BodyOf(Exchange(PostPath("/embed", R"({"inputs":"x","normalize":false,"truncate":true})"))),
      "[[2,0,0,0]]");
  EXPECT_EQ(BodyOf(Exchange(PostPath("/embed", R"({"model":"emb-gemma2","inputs":["x","y"]})"))),
            "[[1,0,0,0],[1,0,0,0]]");
  auto body = BodyOf(Exchange(PostPath(
      "/v2/embed",
      R"({"model":"emb-gemma2","texts":["x","y"],"embedding_types":["float"],"input_type":"search_query","truncate":"START"})")));
  ASSERT_TRUE(llmp::base::json::Parse(body)) << body;
  EXPECT_THAT(body, HasSubstr(R"("embeddings":{"float":[[1,0,0,0],[1,0,0,0]]},"texts":["x","y"])"));
  EXPECT_THAT(body,
              HasSubstr(R"("api_version":{"version":"2"},"billed_units":{"input_tokens":6})"));
  EXPECT_THAT(Exchange(PostPath(
                  "/v2/embed",
                  R"({"model":"emb-gemma2","texts":["x"],"embedding_types":["float","int8"]})")),
              StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(Exchange("GET /llmp/v1/ignored-fields HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              HasSubstr("input_type"));
  EXPECT_THAT(Exchange(PostPath("/embed", R"({"inputs":[]})")), StartsWith("HTTP/1.1 400"));
  EXPECT_EQ(backend_.embed_calls.load(), 3U);
}

TEST_F(ServerTest, RetrievalModerationAndDefaults) {
  EXPECT_THAT(Exchange(PostPath("/v1/moderations", R"({"input":"x"})")),
              StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(Exchange(PostPath("/rerank", R"({"query":"q","texts":["x"]})")),
              StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(Exchange(PostPath("/v1/moderations", R"({"model":"alpha","input":"x"})")),
              HasSubstr("invalid_model_type"));
  for (auto path : {"/v1/rerank", "/v2/rerank"})
    EXPECT_THAT(Exchange(PostPath(path, R"({"model":"alpha","query":"q","documents":["x"]})")),
                HasSubstr("invalid_model_type"));
  Stop();
  backend_.custom_models = {{.name = "guard", .chat = false, .moderation = true},
                            {.name = "rank", .chat = false, .rerank = true},
                            {.name = "rank2", .chat = false, .rerank = true}};
  Start({});
  EXPECT_THAT(Exchange(PostPath("/rerank", R"({"query":"q","texts":["x"]})")),
              StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(Exchange(PostPath("/v1/moderations", R"({"input":"x"})")),
              HasSubstr(R"("model":"guard","results":[{"flagged":false)"));
  auto body =
      BodyOf(Exchange(PostPath("/v1/moderations", R"({"model":"guard","input":["x","flag"]})")));
  ASSERT_TRUE(llmp::base::json::Parse(body)) << body;
  EXPECT_THAT(
      body,
      HasSubstr(
          R"("results":[{"flagged":false,"categories":{"test":false},"category_scores":{"test":0}},{"flagged":true,"categories":{"test":true},"category_scores":{"test":1}}])"));
  for (auto invalid : {R"({"input":""})", R"({"input":[]})", R"({"input":[1]})"})
    EXPECT_THAT(Exchange(PostPath("/v1/moderations", invalid)), StartsWith("HTTP/1.1 400"));
  Stop();
  api::ServerOptions opts;
  opts.default_model = "rank2";
  Start(opts);
  EXPECT_THAT(Exchange(PostPath("/rerank", R"({"query":"q","texts":["x"]})")),
              StartsWith("HTTP/1.1 200"));
}

TEST_F(ServerTest, RetrievalUnimplementedBackendRefuses) {
  Stop();
  backend_.custom_models = {{.name = "absent", .chat = false, .rerank = true, .moderation = true}};
  Start({});
  EXPECT_THAT(Exchange(PostPath("/rerank", R"({"query":"q","texts":["x"]})")),
              StartsWith("HTTP/1.1 400"));
  EXPECT_THAT(Exchange(PostPath("/v1/moderations", R"({"input":"x"})")),
              StartsWith("HTTP/1.1 400"));
}

TEST_F(ServerTest, RetrievalGuardsAndDiscovery) {
  Stop();
  backend_.custom_models = {{.name = "guard", .chat = false, .moderation = true},
                            {.name = "rank", .chat = false, .rerank = true},
                            {.name = "embed", .chat = false, .embedding = true}};
  api::ServerOptions opts;
  opts.api_keys = {"secret"};
  Start(opts);
  const std::string auth = "Authorization: Bearer secret\r\n";
  auto models = BodyOf(Get("/v1/models", auth));
  auto discovery = BodyOf(Get("/llmp/v1/discovery", auth));
  EXPECT_THAT(models, HasSubstr(R"("moderation":true)"));
  EXPECT_THAT(models, HasSubstr(R"("rerank":true)"));
  EXPECT_THAT(discovery, HasSubstr(R"("rerank":true,"moderation":true)"));
  for (auto path :
       {"/v1/rerank", "/v2/rerank", "/rerank", "/v1/moderations", "/embed", "/v2/embed"}) {
    SCOPED_TRACE(path);
    EXPECT_THAT(models, HasSubstr(std::format("\"{}\"", path)));
    EXPECT_THAT(discovery, HasSubstr(std::format("\"POST {}\"", path)));
    for (auto spec : {"/openapi.json", "/llmp/v1/openapi.json"}) {
      auto doc = llmp::base::json::Parse(BodyOf(Get(spec, auth)), {.max_depth = 64});
      ASSERT_TRUE(doc);
      ASSERT_TRUE(doc->root().find("paths")->find(path));
      EXPECT_TRUE(doc->root().find("paths")->find(path)->find("post"));
    }
    EXPECT_THAT(Exchange(PostPath(path, "{}")), StartsWith("HTTP/1.1 401"));
    auto req = PostPath(path, "{}", auth);
    req.replace(req.find("127.0.0.1"), 9, "evil.example");
    EXPECT_THAT(Exchange(req), StartsWith("HTTP/1.1 403"));
    for (auto header : {"Origin: https://evil.example\r\n", "Sec-Fetch-Site: cross-site\r\n"})
      EXPECT_THAT(Exchange(PostPath(path, "{}", auth + header)), StartsWith("HTTP/1.1 403"));
  }
}

TEST(ApiRetrieval, ForwardsBackendOptions) {
  rt::RequestMemory memory(1U << 20U);
  auto rank = api::ParseRerankRequest(
      R"({"model":"rank","query":"q","texts":["a"],"truncate":true,"raw_scores":true})", memory,
      api::TextProtocol::kTei);
  ASSERT_TRUE(rank);
  EXPECT_EQ(rank->truncate, api::Truncation::kEnd);
  EXPECT_TRUE(rank->raw_scores);
  auto embed = api::ParseEmbeddingRequest(
      R"({"model":"embed","texts":["x"],"truncate":"START","input_type":"search_query"})", &memory,
      api::TextProtocol::kCohere);
  ASSERT_TRUE(embed);
  EXPECT_EQ(embed->truncate, api::Truncation::kStart);
  EXPECT_EQ(embed->input_type, "search_query");
  EXPECT_EQ(embed->ignored, (std::vector<std::string>{"input_type"}));
}

TEST(ApiRetrieval, RejectsInvalidBackendOutputsAndChargesRequests) {
  rt::RequestMemory memory(1);
  EXPECT_EQ(api::ParseModerationRequest(R"({"input":"x"})", memory).error().status, 413);
  EXPECT_EQ(
      api::ParseRerankRequest(R"({"query":"x","texts":["y"]})", memory, api::TextProtocol::kTei)
          .error()
          .status,
      413);
  api::RerankRequest req;
  req.documents = {"a"};
  EXPECT_FALSE(api::RerankJson("id", req, {}));
  EXPECT_FALSE(api::RerankJson("id", req,
                               {.charge = {}, .scores = {std::numeric_limits<float>::infinity()}}));
  api::ModerationRequest mod;
  mod.inputs = {"x"};
  EXPECT_FALSE(api::ModerationJson("id", mod, {}));
  EXPECT_FALSE(api::ModerationJson(
      "id", mod,
      {.charge = {}, .results = {{.flagged = false, .categories = {{"test", {false, -1.F}}}}}}));
}

TEST_F(ServerTest, EmbeddingsRouteServesFloatBase64DimensionsBatchesAndRefusesWrongModel) {
  // Single string, float format.
  const std::string single =
      Exchange(PostPath("/v1/embeddings", R"({"model":"emb-gemma2","input":"hello world"})"));
  EXPECT_THAT(single, StartsWith("HTTP/1.1 200 OK\r\n")) << single;
  EXPECT_THAT(single, HasSubstr(R"("object":"list")"));
  EXPECT_THAT(single, HasSubstr(R"("object":"embedding")"));
  EXPECT_THAT(single, HasSubstr(R"("prompt_tokens":3)"));

  // Array + base64 + Matryoshka dimensions.
  const std::string b64 = Exchange(PostPath(
      "/v1/embeddings",
      R"({"model":"emb-gemma2","input":["a","b"],"encoding_format":"base64","dimensions":2})"));
  EXPECT_THAT(b64, StartsWith("HTTP/1.1 200 OK\r\n")) << b64;
  EXPECT_THAT(b64, HasSubstr(R"("index":1)"));
  EXPECT_THAT(b64, HasSubstr(R"("prompt_tokens":6)"));

  // Chat model sent to /v1/embeddings -> 400 invalid_model_type.
  const std::string wrong_on_emb =
      Exchange(PostPath("/v1/embeddings", R"({"model":"alpha","input":"hi"})"));
  EXPECT_THAT(wrong_on_emb, StartsWith("HTTP/1.1 400 Bad Request\r\n")) << wrong_on_emb;
  EXPECT_THAT(wrong_on_emb, HasSubstr("invalid_model_type"));

  // Embedding model sent to /v1/chat/completions -> 400 model_not_supported.
  const std::string emb_on_chat =
      Exchange(PostPath("/v1/chat/completions",
                        R"({"model":"emb-gemma2","messages":[{"role":"user","content":"hi"}]})"));
  EXPECT_THAT(emb_on_chat, StartsWith("HTTP/1.1 400 Bad Request\r\n")) << emb_on_chat;
  EXPECT_THAT(emb_on_chat, HasSubstr("model_not_supported"));

  // Unknown model -> 404.
  const std::string unknown =
      Exchange(PostPath("/v1/embeddings", R"({"model":"no-such","input":"hi"})"));
  EXPECT_THAT(unknown, StartsWith("HTTP/1.1 404 Not Found\r\n")) << unknown;

  // Concurrent requests with mixed Matryoshka dimensions batch via EmbedBatch,
  // and each client receives its own requested embedding width.
  {
    const std::scoped_lock lock(backend_.batch_mutex);
    backend_.embedding_batches.clear();
  }
  backend_.embed_calls.store(0);
  backend_.embedding_capacity.store(4);
  backend_.embed_entered.store(false);
  backend_.release_embed.store(false);
  backend_.hold_embed.store(true);
  const std::array<std::string, 4> bodies = {
      R"({"model":"emb-gemma2","input":"concurrent","dimensions":2})",
      R"({"model":"emb-gemma2","input":"concurrent","dimensions":3})",
      R"({"model":"emb-gemma2","input":"concurrent"})",
      R"({"model":"emb-gemma2","input":"concurrent","dimensions":1})",
  };
  const std::array<std::size_t, 4> expected_dims = {2, 3, 4, 1};
  std::vector<std::string> raws(4);
  std::vector<std::thread> clients;
  clients.emplace_back([&] { raws[0] = Exchange(PostPath("/v1/embeddings", bodies[0])); });
  while (!backend_.embed_entered.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  for (std::size_t i = 1; i < 4; ++i)
    clients.emplace_back([&, i] { raws[i] = Exchange(PostPath("/v1/embeddings", bodies[i])); });
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  backend_.release_embed.store(true);
  for (auto& client : clients) client.join();
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_THAT(raws[i], StartsWith("HTTP/1.1 200 OK\r\n")) << raws[i];
    const auto sep = raws[i].find("\r\n\r\n");
    ASSERT_NE(sep, std::string::npos);
    auto doc = llmp::base::json::Parse(raws[i].substr(sep + 4));
    ASSERT_TRUE(doc.has_value()) << raws[i];
    EXPECT_EQ(doc->root().find("data")->at(0).find("embedding")->size(), expected_dims[i]);
  }
  const std::scoped_lock lock(backend_.batch_mutex);
  EXPECT_EQ(backend_.embedding_batches, (std::vector<std::size_t>{1, 3}));
  EXPECT_EQ(backend_.embed_calls.load(), 4U);
}

// OpenAI's image_url.detail (P3a-3c): auto, low or high, carried on the
// image part; anything else is refused naming the field. Absent: auto.
TEST(ApiParse, ImageDetailIsParsedOrRefused) {
  const auto with = [](std::string_view detail) {
    return std::format(
        R"({{"model":"m","messages":[{{"role":"user","content":[{{"type":"image_url",)"
        R"("image_url":{{"url":"data:image/png;base64,iVBORw0KGgo="{}}}}}]}}]}})",
        detail);
  };
  const auto detail_of = [&](std::string_view detail) {
    auto parsed = Parse(with(detail));
    EXPECT_TRUE(parsed.has_value());
    if (!parsed) return llmp::chat::ImageDetail::kAuto;
    const auto* parts = parsed->messages.at(0).content.parts();
    EXPECT_NE(parts, nullptr);
    if (parts == nullptr) return llmp::chat::ImageDetail::kAuto;
    const auto* image = std::get_if<llmp::chat::ImagePart>(&parts->at(0));
    EXPECT_NE(image, nullptr);
    return image != nullptr ? image->detail : llmp::chat::ImageDetail::kAuto;
  };
  EXPECT_EQ(detail_of(""), llmp::chat::ImageDetail::kAuto);
  EXPECT_EQ(detail_of(R"(,"detail":"auto")"), llmp::chat::ImageDetail::kAuto);
  EXPECT_EQ(detail_of(R"(,"detail":"low")"), llmp::chat::ImageDetail::kLow);
  EXPECT_EQ(detail_of(R"(,"detail":"high")"), llmp::chat::ImageDetail::kHigh);
  EXPECT_THAT(ErrorOf(with(R"(,"detail":"medium")")),
              HasSubstr("[messages[0].content[0].image_url.detail]"));
  EXPECT_THAT(ErrorOf(with(R"(,"detail":3)")),
              HasSubstr("[messages[0].content[0].image_url.detail]"));
}

// The `llmp` extension object (D-062; P3a-3c's image fit) is the
// responses' last key, on both protocols, and absent when empty.
TEST(ApiOutput, TheLlmpObjectRidesTheResponse) {
  api::Usage usage{.prompt_tokens = 3, .completion_tokens = 1, .cached_tokens = 0};
  const auto plain = api::CompletionJson("c", 1, "m", "x", std::nullopt, api::Finish::kStop, usage);
  EXPECT_EQ(plain.find("\"llmp\""), std::string::npos);
  usage.llmp = R"("images":[{"source":[4032,3024],"fitted":[912,672],"rows":266,)"
               R"("detail":"auto","scale":0.5}])";
  for (const auto& body :
       {api::CompletionJson("c", 1, "m", "x", std::nullopt, api::Finish::kStop, usage),
        api::MessageJson("c", "m", "x", api::Finish::kStop, usage)}) {
    auto parsed = llmp::base::json::Parse(body);
    ASSERT_TRUE(parsed.has_value()) << body;
    auto images = parsed->root().find("llmp");
    ASSERT_TRUE(images.has_value()) << body;
    const auto first = images->find("images")->at(0);
    EXPECT_EQ(*first.find("rows")->int64(), 266);
    EXPECT_EQ(*first.find("scale")->float64(), 0.5);
  }
  std::string chunk = R"({"a":1})";
  api::AppendLlmp(chunk, "");
  EXPECT_EQ(chunk, R"({"a":1})");
  api::AppendLlmp(chunk, R"("images":[])");
  EXPECT_EQ(chunk, R"({"a":1,"llmp":{"images":[]}})");
}

// The fit memo (P3a-3c): entries by their full key (two diverging
// conversations' keys differ, so neither overwrites the other), dropped
// past the retention, and charged to the node's request memory while held.
TEST(FitMemo, KeepsEachKeysFitChargedToTheRequestMemory) {
  using llmp::runtime::FitMemo;
  auto pool = std::make_shared<llmp::runtime::RequestMemory>(std::uint64_t{1} << 20U);
  const auto now = FitMemo::Clock::now();
  const auto hour = std::chrono::hours(1);
  FitMemo::Key a{}, b{};
  a[0] = 1;
  b[0] = 2;
  {
    FitMemo memo;
    memo.Remember(a, {.most = 100, .scale = 0.5}, hour, pool, now);
    memo.Remember(b, {.most = 200, .scale = 1.0}, hour, pool, now);
    EXPECT_EQ(memo.size(), 2U);
    EXPECT_EQ(memo.charged(), 2 * FitMemo::kEntryBytes);
    EXPECT_EQ(pool->used(), 2 * FitMemo::kEntryBytes);
    ASSERT_TRUE(memo.Recall(a, hour, now).has_value());
    EXPECT_EQ(memo.Recall(a, hour, now)->most, 100U);
    EXPECT_EQ(memo.Recall(b, hour, now)->most, 200U);
    // The same key again (a regenerated reply with the same digest): the
    // latest fit, one entry.
    memo.Remember(a, {.most = 300, .scale = 0.25}, hour, pool, now);
    EXPECT_EQ(memo.Recall(a, hour, now)->most, 300U);
    EXPECT_EQ(pool->used(), 2 * FitMemo::kEntryBytes);
    // Past the retention: dropped, and its charge released.
    EXPECT_FALSE(memo.Recall(b, hour, now + 2 * hour).has_value());
    EXPECT_EQ(memo.size(), 1U);
    EXPECT_EQ(pool->used(), FitMemo::kEntryBytes);
  }
  EXPECT_EQ(pool->used(), 0U);  // the memo's end releases the rest
}

// /v1/audio/transcriptions (slice P4b): what it cannot do is refused, not
// ignored; verbose_json states a language only as the client sent it; and
// the request becomes one chat turn sharing the clip's bytes.
TEST(AudioTranscriptionRouteTest, ValidatesStreamFormatAndTimestampsAndStatesNoLanguageOfItsOwn) {
  auto wav = llmp::base::EncodeWavPcm16(std::vector<float>(1600, 0.1F), 16000, 1);
  ASSERT_TRUE(wav.has_value()) << wav.error();
  const std::string uri = "data:audio/wav;base64," + api::Base64Encode(*wav);
  for (const std::string extra :
       {R"("stream":true,"response_format":"text")", R"("timestamp_granularities":["word"])"}) {
    SCOPED_TRACE(extra);
    auto refused = api::ParseAudioTranscriptionRequest(
        std::format(R"({{"model":"m","file":"{}",{}}})", uri, extra));
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().status, 400);
    EXPECT_EQ(refused.error().code, "unsupported_parameter");
  }
  auto parsed = api::ParseAudioTranscriptionRequest(std::format(
      R"({{"model":"m","file":"{}","prompt":"names: Ada","temperature":0.5,"stream":null,"stream_format":null}})",
      uri));
  ASSERT_TRUE(parsed.has_value()) << parsed.error().message;
  ASSERT_NE(parsed->audio, nullptr);
  EXPECT_EQ(*parsed->audio, *wav);
  api::AudioTranscriptionRequest verbose = *parsed;
  verbose.response_format = "verbose_json";
  api::AudioTranscriptionResult result;
  result.text = "hi";
  result.duration = 0.1;
  const auto [type, body] = api::FormatAudioTranscriptionResponse(verbose, result);
  EXPECT_EQ(type, "application/json");
  EXPECT_NE(body.find(R"("language":null)"), std::string::npos) << body;
  verbose.language = "en";
  result.language = "en";
  const auto [type_en, body_en] = api::FormatAudioTranscriptionResponse(verbose, result);
  EXPECT_NE(body_en.find(R"("language":"en")"), std::string::npos) << body_en;
  const auto chat = api::TranscriptionChat(*parsed);
  EXPECT_TRUE(chat.transcribe);
  EXPECT_EQ(chat.temperature, 0.5);
  EXPECT_EQ(chat.enable_thinking, false);
  ASSERT_EQ(chat.messages.size(), 1U);
  const auto* parts = chat.messages[0].content.parts();
  ASSERT_NE(parts, nullptr);
  ASSERT_EQ(parts->size(), 2U);  // the client's prompt, then the clip
  EXPECT_EQ(std::get<llmp::chat::TextPart>((*parts)[0]).text, "names: Ada");
  const auto& clip = std::get<llmp::chat::AudioPart>((*parts)[1]);
  EXPECT_EQ(clip.bytes.get(), parsed->audio.get()) << "the clip is shared, not copied";
  EXPECT_TRUE(clip.source.empty());
  EXPECT_EQ(api::TranscriptText(" \n hello there \t\n"), "hello there");
}

// DocIn-1: plain-text documents become framed text of their turn; everything
// else a document block or file part can hold refuses with a reason.
namespace {

template <typename Messages>
std::string FirstUserText(const Messages& messages) {
  const auto* parts = messages.at(0).content.parts();
  if (parts == nullptr) return {};
  std::string out;
  for (const auto& p : *parts) {
    if (const auto* t = std::get_if<llmp::chat::TextPart>(&p)) out += t->text;
  }
  return out;
}

constexpr const char* kHelloB64 = "SGVsbG8sIHdvcmxkIQ==";  // "Hello, world!"

}  // namespace

TEST(DocumentIntake, FramesTextAndRefusesTheRest) {
  using llmp::chat::FrameTextDocument;
  auto framed =
      FrameTextDocument({.media_type = "text/plain; charset=utf-8", .title = "t", .context = "c"},
                        "\xEF\xBB\xBF"
                        "abc");
  ASSERT_TRUE(framed.has_value());
  EXPECT_EQ(*framed,
            "<document>\n<source>t</source>\n<context>c</context>\n<document_content>\nabc\n"
            "</document_content>\n</document>");
  // The extension decides when the declared type is generic.
  EXPECT_TRUE(
      FrameTextDocument({.media_type = "application/octet-stream", .filename = "a.PY"}, "x=1\n"));
  EXPECT_THAT(FrameTextDocument({.media_type = "application/pdf"}, "%PDF-1.7").error(),
              HasSubstr("base64 source"));
  EXPECT_THAT(FrameTextDocument({.media_type = "text/html"}, "<p>").error(),
              HasSubstr("not supported"));
  EXPECT_THAT(FrameTextDocument({.media_type = "image/png"}, "x").error(),
              HasSubstr("not supported"));
  EXPECT_THAT(FrameTextDocument({.media_type = "text/plain"},
                                "a\xFF"
                                "b")
                  .error(),
              HasSubstr("UTF-8"));
  EXPECT_THAT(FrameTextDocument({.media_type = "text/plain"}, std::string_view("a\0b", 3)).error(),
              HasSubstr("NUL"));
}

TEST(MessagesRequest, ReadsTextDocumentBlocks) {
  const auto parse = [](std::string_view block) {
    return api::ParseMessagesRequest(std::format(
        R"({{"model":"m","max_tokens":8,"messages":[{{"role":"user","content":[{},{{"type":"text","text":"Q"}}]}}]}})",
        block));
  };
  auto text = parse(
      R"({"type":"document","title":"T","source":{"type":"text","media_type":"text/plain","data":"Hello, world!"}})");
  ASSERT_TRUE(text.has_value()) << text.error().message;
  const std::string expected =
      "<document>\n<source>T</source>\n<document_content>\nHello, "
      "world!\n</document_content>\n</document>";
  EXPECT_EQ(FirstUserText(text->messages), expected + "Q");
  auto b64 = parse(std::format(
      R"({{"type":"document","title":"T","source":{{"type":"base64","media_type":"text/plain","data":"{}"}}}})",
      kHelloB64));
  ASSERT_TRUE(b64.has_value()) << b64.error().message;
  EXPECT_EQ(FirstUserText(b64->messages), expected + "Q");
  auto content = parse(
      R"({"type":"document","title":"T","source":{"type":"content","content":[{"type":"text","text":"Hello, "},{"type":"text","text":"world!"}]}})");
  ASSERT_TRUE(content.has_value()) << content.error().message;
  EXPECT_EQ(FirstUserText(content->messages), expected + "Q");
  auto cit_off = parse(
      R"({"type":"document","citations":{"enabled":false},"source":{"type":"text","media_type":"text/plain","data":"x"}})");
  EXPECT_TRUE(cit_off.has_value());

  const auto refusal = [&](std::string_view block) {
    auto r = parse(block);
    EXPECT_FALSE(r.has_value()) << block;
    return r.has_value() ? std::string() : r.error().message;
  };
  EXPECT_THAT(
      refusal(std::format(
          R"({{"type":"document","source":{{"type":"base64","media_type":"application/pdf","data":"{}"}}}})",
          kHelloB64)),
      HasSubstr("PDF"));
  EXPECT_THAT(refusal(R"({"type":"document","title":5,"source":{"type":"text","data":"x"}})"),
              HasSubstr("strings"));
  EXPECT_THAT(
      refusal(R"({"type":"document","citations":true,"source":{"type":"text","data":"x"}})"),
      HasSubstr("citations"));
  EXPECT_THAT(
      refusal(
          R"({"type":"document","source":{"type":"text","media_type":"text/plain; charset=iso-8859-1","data":"x"}})"),
      HasSubstr("charset"));
  EXPECT_THAT(refusal(R"({"type":"document","source":{"type":"url","url":"https://x/a.pdf"}})"),
              HasSubstr("not supported"));
  EXPECT_THAT(refusal(R"({"type":"document","source":{"type":"file","file_id":"f"}})"),
              HasSubstr("not supported"));
  EXPECT_THAT(
      refusal(
          R"({"type":"document","citations":{"enabled":true},"source":{"type":"text","media_type":"text/plain","data":"x"}})"),
      HasSubstr("citations"));
  EXPECT_THAT(
      refusal(
          R"({"type":"document","source":{"type":"base64","media_type":"text/plain","data":"/w=="}})"),
      HasSubstr("UTF-8"));
}

TEST(ChatRequest, ReadsTextFileParts) {
  const auto parse = [](std::string_view file) {
    return Parse(std::format(
        R"({{"model":"m","messages":[{{"role":"user","content":[{{"type":"file","file":{}}},{{"type":"text","text":"Q"}}]}}]}})",
        file));
  };
  auto ok = parse(
      std::format(R"({{"filename":"a.txt","file_data":"data:text/plain;base64,{}"}})", kHelloB64));
  ASSERT_TRUE(ok.has_value()) << ok.error().message;
  EXPECT_EQ(FirstUserText(ok->messages),
            "<document>\n<source>a.txt</source>\n<document_content>\nHello, world!\n"
            "</document_content>\n</document>Q");
  // Raw base64 with a code file's extension.
  auto code = parse(std::format(R"({{"filename":"a.py","file_data":"{}"}})", kHelloB64));
  EXPECT_TRUE(code.has_value());
  const auto refused = [&](std::string file) {
    auto r = parse(file);
    EXPECT_FALSE(r.has_value()) << file;
    return r.has_value() ? std::string() : r.error().message;
  };
  EXPECT_THAT(refused(R"({"file_id":"file-1"})"), HasSubstr("file_id"));
  EXPECT_THAT(refused(R"({"filename":"a.txt","file_data":"data:text/plain,QUJD"})"),
              HasSubstr("base64"));
  EXPECT_TRUE(parse(
      std::format(R"({{"filename":"a.txt","file_data":"data:text/plain;charset=utf-8;base64,{}"}})",
                  kHelloB64)));
  EXPECT_THAT(
      refused(std::format(R"({{"filename":"a.pdf","file_data":"data:application/pdf;base64,{}"}})",
                          kHelloB64)),
      HasSubstr("PDF"));
  EXPECT_THAT(refused(std::format(R"({{"file_data":"data:image/png;base64,{}"}})", kHelloB64)),
              HasSubstr("not supported"));
  EXPECT_THAT(refused(R"({"filename":"a.txt"})"), HasSubstr("file_data"));
}

// DocIn-2b: PDF text inputs. A fake extractor stands for llmp-pdf; the real
// one runs in the gate (tools/reference/pdf_golden.sh) and the fuzz.
class FakePdfExtractor final : public llmp::chat::PdfExtractor {
 public:
  std::expected<llmp::chat::PdfRead, llmp::chat::PdfFailure> Extract(
      std::span<const std::uint8_t> pdf, const llmp::chat::PdfLimits& limits) const override {
    last_limits = limits;
    last_size = pdf.size();
    ++calls;
    if (!result || limits.render_dpi == 0) {
      if (!result) return result;
      return llmp::chat::PdfRead{.pages = result->pages, .images = {}};
    }
    return result;  // drawn pages, as asked
  }
  // What the extractor "draws" when asked to (each page's PNG: a signature and a marker).
  static std::vector<std::uint8_t> FakePng(char marker) {
    return {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n', static_cast<std::uint8_t>(marker)};
  }
  std::expected<llmp::chat::PdfRead, llmp::chat::PdfFailure> result =
      llmp::chat::PdfRead{.pages = {"First page.\n", "", "Third page"},
                          .images = {FakePng('1'), FakePng('2'), FakePng('3')}};
  mutable llmp::chat::PdfLimits last_limits;
  mutable std::size_t last_size = 0;
  mutable int calls = 0;
};

class PdfExtractorScope {
 public:
  explicit PdfExtractorScope(std::shared_ptr<const llmp::chat::PdfExtractor> e) {
    llmp::chat::RegisterPdfExtractor(std::move(e));
  }
  ~PdfExtractorScope() { llmp::chat::RegisterPdfExtractor(nullptr); }
};

TEST(PdfIntake, ParsesTheExtractorsProtocolStrictly) {
  using llmp::chat::ParsePdfOutput;
  auto ok = ParsePdfOutput("llmp-pdf 2\npage 1 3\nabc\npage 2 0\n\nend 2\n");
  ASSERT_TRUE(ok.has_value()) << ok.error();
  EXPECT_EQ(ok->pages, (llmp::chat::PdfPages{"abc", ""}));
  EXPECT_TRUE(ok->images.empty());
  // Drawn pages: an image record after each page's, all or none, a PNG each.
  const std::string png = "\x89PNG\r\n\x1A\nxy";
  auto drawn = ParsePdfOutput("llmp-pdf 2\npage 1 1\na\nimage 1 10\n" + png +
                              "\npage 2 0\n\nimage 2 10\n" + png + "\nend 2\n");
  ASSERT_TRUE(drawn.has_value()) << drawn.error();
  EXPECT_EQ(drawn->images.size(), 2u);
  EXPECT_EQ(drawn->images[1].size(), 10u);
  EXPECT_FALSE(ParsePdfOutput("llmp-pdf 2\npage 1 1\na\nimage 1 10\n" + png +
                              "\npage 2 0\n\nend 2\n"));  // the second is not drawn
  EXPECT_FALSE(ParsePdfOutput("llmp-pdf 2\npage 1 1\na\npage 2 0\n\nimage 2 10\n" + png +
                              "\nend 2\n"));  // the first was not drawn
  EXPECT_FALSE(ParsePdfOutput("llmp-pdf 2\npage 1 1\na\nimage 2 10\n" + png + "\nend 1\n"));
  EXPECT_FALSE(ParsePdfOutput("llmp-pdf 2\npage 1 1\na\nimage 1 4\nnope\nend 1\n"));  // no PNG
  EXPECT_FALSE(ParsePdfOutput("llmp-pdf 2\npage 1 1\na\nimage 1 99\n" + png + "\nend 1\n"));
  EXPECT_TRUE(ParsePdfOutput("llmp-pdf 2\nend 0\n").has_value());
  EXPECT_FALSE(ParsePdfOutput("").has_value());
  EXPECT_FALSE(ParsePdfOutput("llmp-pdf 1\nend 0\n").has_value());          // the old protocol
  EXPECT_FALSE(ParsePdfOutput("llmp-pdf 2\npage 1 3\nabc\n").has_value());  // no end
  EXPECT_FALSE(ParsePdfOutput("llmp-pdf 2\npage 1 3\nabc\nend 2\n").has_value());   // count
  EXPECT_FALSE(ParsePdfOutput("llmp-pdf 2\npage 2 3\nabc\nend 1\n").has_value());   // order
  EXPECT_FALSE(ParsePdfOutput("llmp-pdf 2\npage 1 9\nabc\nend 1\n").has_value());   // length
  EXPECT_FALSE(ParsePdfOutput("llmp-pdf 2\npage 1 3\nabcX\nend 1\n").has_value());  // no newline
  EXPECT_FALSE(ParsePdfOutput("llmp-pdf 2\nend 0\ntrailing").has_value());
  EXPECT_FALSE(ParsePdfOutput("llmp-pdf 2\npage 1 2\n\xFF\xFF\nend 1\n").has_value());  // UTF-8
  EXPECT_FALSE(ParsePdfOutput(std::string("llmp-pdf 2\npage 1 1\n\0\nend 1\n", 27)).has_value());
  EXPECT_FALSE(ParsePdfOutput("llmp-pdf 2\npage 99999999999999999999 1\nx\nend 1\n").has_value());
}

TEST(PdfIntake, MapsExitStatusesAndFramesPages) {
  using Kind = llmp::chat::PdfFailure::Kind;
  EXPECT_EQ(llmp::chat::PdfExitFailure(2, 0, "").kind, Kind::kBad);
  EXPECT_EQ(llmp::chat::PdfExitFailure(3, 0, "too big\n").kind, Kind::kLimit);
  EXPECT_EQ(llmp::chat::PdfExitFailure(4, 0, "").kind, Kind::kEncrypted);
  EXPECT_EQ(llmp::chat::PdfExitFailure(-1, 6, "").kind,
            Kind::kLimit);  // a signal: the memory bound
  EXPECT_EQ(llmp::chat::PdfExitFailure(-1, 11, "").kind, Kind::kFailed);  // a crash is not a limit
  EXPECT_EQ(llmp::chat::PdfExitFailure(5, 0, "no landlock").kind, Kind::kFailed);
  EXPECT_EQ(llmp::chat::PdfExitFailure(6, 0, "").kind, Kind::kFailed);
  auto framed =
      llmp::chat::FramePdfDocument({.title = "T", .context = "c"}, {"One\n", "  ", "Two"});
  ASSERT_TRUE(framed.has_value());
  EXPECT_EQ(
      *framed,
      "<document>\n<source>T, page 1 of 3</source>\n<context>c</context>\n<document_content>\n"
      "One\n</document_content>\n</document>\n<document>\n<source>T, page 3 of 3</source>\n"
      "<context>c</context>\n<document_content>\nTwo\n</document_content>\n</document>");
  // Drawn pages: each page's text frame, then its image; a page without text
  // is its image alone, and a PDF without any text is its images (no refusal).
  const llmp::chat::PdfRead drawn{.pages = {"One", " "},
                                  .images = {{0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n', 'a'},
                                             {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n', 'b'}}};
  auto parts = llmp::chat::FramePdfParts({.title = "T"}, drawn);
  ASSERT_TRUE(parts.has_value());
  ASSERT_EQ(parts->size(), 3u);
  EXPECT_THAT((*parts)[0].text, HasSubstr("<source>T, page 1 of 2</source>"));
  EXPECT_TRUE((*parts)[0].png.empty());
  EXPECT_TRUE((*parts)[1].text.empty());
  EXPECT_EQ((*parts)[1].png.back(), 'a');
  EXPECT_EQ((*parts)[2].png.back(), 'b');
  auto image_only =
      llmp::chat::FramePdfParts({}, llmp::chat::PdfRead{.pages = {"", ""}, .images = drawn.images});
  ASSERT_TRUE(image_only.has_value());
  EXPECT_EQ(image_only->size(), 2u);
  auto no_images = llmp::chat::FramePdfParts({.title = "T", .context = "c"},
                                             {.pages = {"One\n", "  ", "Two"}, .images = {}});
  ASSERT_TRUE(no_images.has_value());
  ASSERT_EQ(no_images->size(), 1u);
  EXPECT_EQ(no_images->front().text, *framed);
  auto none = llmp::chat::FramePdfDocument({}, {"", " \n"});
  ASSERT_FALSE(none.has_value());
  EXPECT_EQ(none.error().kind, Kind::kNoText);
  EXPECT_THAT(none.error().message, HasSubstr("no text layer"));
  EXPECT_TRUE(
      llmp::chat::IsPdfDocument({.media_type = "application/octet-stream", .filename = "A.PDF"}));
  EXPECT_FALSE(llmp::chat::IsPdfDocument({.media_type = "text/plain", .filename = "a.pdf"}));
}

TEST(MessagesRequest, ReadsPdfDocumentBlocks) {
  const auto fake = std::make_shared<FakePdfExtractor>();
  const PdfExtractorScope scope(fake);
  const auto parse = [](std::string_view source) {
    return api::ParseMessagesRequest(std::format(
        R"({{"model":"m","max_tokens":8,"messages":[{{"role":"user","content":[{{"type":"document","title":"T","source":{}}},{{"type":"text","text":"Q"}}]}}]}})",
        source));
  };
  const std::string pdf_source =
      std::format(R"({{"type":"base64","media_type":"application/pdf","data":"{}"}})", kHelloB64);
  auto ok = parse(pdf_source);
  ASSERT_TRUE(ok.has_value()) << ok.error().message;
  EXPECT_EQ(FirstUserText(ok->messages),
            "<document>\n<source>T, page 1 of 3</source>\n<document_content>\nFirst page.\n"
            "</document_content>\n</document>\n<document>\n<source>T, page 3 of 3</source>\n"
            "<document_content>\nThird page\n</document_content>\n</document>Q");
  EXPECT_EQ(fake->last_size, 13u);
  EXPECT_GT(fake->last_limits.max_input, 0u);
  EXPECT_GT(fake->last_limits.max_pages, 0u);
  EXPECT_GT(fake->last_limits.max_output, 0u);
  EXPECT_GT(fake->last_limits.max_memory, 0u);

  using Kind = llmp::chat::PdfFailure::Kind;
  const auto fails = [&](Kind kind, std::string message, int status, std::string_view code) {
    fake->result = std::unexpected(llmp::chat::PdfFailure{kind, std::move(message)});
    auto r = parse(pdf_source);
    EXPECT_FALSE(r.has_value());
    if (r.has_value()) return std::string();
    EXPECT_EQ(r.error().status, status);
    EXPECT_EQ(r.error().code, code);
    return r.error().message;
  };
  EXPECT_THAT(fails(Kind::kEncrypted, "the PDF is encrypted", 400, "unsupported_content_type"),
              HasSubstr("encrypted"));
  EXPECT_THAT(fails(Kind::kBad, "the PDF cannot be read", 400, "unsupported_content_type"),
              HasSubstr("cannot be read"));
  EXPECT_THAT(fails(Kind::kLimit, "too large", 413, "request_too_large"), HasSubstr("too large"));
  fails(Kind::kFailed, "broke", 500, "pdf_extractor_failed");
  fake->result = llmp::chat::PdfRead{.pages = {"", ""}, .images = {}};
  auto notext = parse(pdf_source);
  ASSERT_FALSE(notext.has_value());
  EXPECT_THAT(notext.error().message, HasSubstr("no text layer"));
  EXPECT_THAT(notext.error().message, HasSubstr("OCR"));
}

// DocIn-2c: a model that takes images is given each PDF page as an image after
// the page's text; any other model keeps the text alone.
TEST(MessagesRequest, GivesAVisionModelPdfPagesAsImages) {
  const auto fake = std::make_shared<FakePdfExtractor>();
  const PdfExtractorScope scope(fake);
  const std::function<bool(std::string_view)> takes = [](std::string_view m) { return m == "v"; };
  const llmp::chat::PdfImageScope images(&takes);
  const auto parse = [&](std::string_view model) {
    return api::ParseMessagesRequest(std::format(
        R"({{"model":"{}","max_tokens":8,"messages":[{{"role":"user","content":[{{"type":"document","title":"T","source":{{"type":"base64","media_type":"application/pdf","data":"{}"}}}},{{"type":"text","text":"Q"}}]}}]}})",
        model, kHelloB64));
  };
  const auto parts_of = [](const api::ChatRequest& r) {
    std::string kinds;
    for (const auto& p : *r.messages.front().content.parts()) {
      kinds += std::holds_alternative<llmp::chat::ImagePart>(p) ? 'I' : 'T';
    }
    return kinds;
  };
  auto vision = parse("v");
  ASSERT_TRUE(vision.has_value()) << vision.error().message;
  EXPECT_GT(fake->last_limits.render_dpi, 0u);
  EXPECT_GT(fake->last_limits.max_image_pixels, 0u);
  EXPECT_GT(fake->last_limits.max_image_output, 0u);
  // page 1 text, its image, page 2's image (no text), page 3 text, image, then "Q"
  EXPECT_EQ(parts_of(*vision), "TIITIT");
  const auto& first = *vision->messages.front().content.parts();
  const auto* image = std::get_if<llmp::chat::ImagePart>(&first[1]);
  ASSERT_NE(image, nullptr);
  EXPECT_EQ(image->media_type, "image/png");
  EXPECT_EQ(image->source, llmp::base::Base64Encode(FakePdfExtractor::FakePng('1')));
  // A text-only model: no drawing asked for, one text part.
  auto text_only = parse("t");
  ASSERT_TRUE(text_only.has_value()) << text_only.error().message;
  EXPECT_EQ(fake->last_limits.render_dpi, 0u);
  EXPECT_EQ(parts_of(*text_only), "TT");
  // A PDF without a text layer: a vision model gets the page images, a text
  // model the refusal (no OCR).
  fake->result = llmp::chat::PdfRead{
      .pages = {"", ""},
      .images = {FakePdfExtractor::FakePng('a'), FakePdfExtractor::FakePng('b')}};
  auto scan = parse("v");
  ASSERT_TRUE(scan.has_value()) << scan.error().message;
  EXPECT_EQ(parts_of(*scan), "IIT");
  auto scan_text = parse("t");
  ASSERT_FALSE(scan_text.has_value());
  EXPECT_THAT(scan_text.error().message, HasSubstr("no text layer"));
}

TEST(ChatRequest, GivesAVisionModelPdfFilePagesAsImages) {
  const auto fake = std::make_shared<FakePdfExtractor>();
  const PdfExtractorScope scope(fake);
  const std::function<bool(std::string_view)> takes = [](std::string_view m) { return m == "v"; };
  const llmp::chat::PdfImageScope images(&takes);
  // The model comes after the messages in the body: still decides.
  auto ok = Parse(std::format(
      R"({{"messages":[{{"role":"user","content":[{{"type":"file","file":{{"filename":"a.pdf","file_data":"data:application/pdf;base64,{}"}}}},{{"type":"text","text":"Q"}}]}}],"model":"v"}})",
      kHelloB64));
  ASSERT_TRUE(ok.has_value()) << ok.error().message;
  std::size_t image_parts = 0;
  for (const auto& p : *ok->messages.front().content.parts()) {
    image_parts += std::holds_alternative<llmp::chat::ImagePart>(p) ? 1 : 0;
  }
  EXPECT_EQ(image_parts, 3u);
  EXPECT_GT(fake->last_limits.render_dpi, 0u);
}

TEST(MessagesRequest, RefusesPdfWithoutTheModule) {
  llmp::chat::RegisterPdfExtractor(nullptr);
  auto r = api::ParseMessagesRequest(std::format(
      R"({{"model":"m","max_tokens":8,"messages":[{{"role":"user","content":[{{"type":"document","source":{{"type":"base64","media_type":"application/pdf","data":"{}"}}}}]}}]}})",
      kHelloB64));
  ASSERT_FALSE(r.has_value());
  EXPECT_THAT(r.error().message, HasSubstr("llmp-pdf"));
  EXPECT_THAT(r.error().message, HasSubstr("not available"));
}

TEST(ChatRequest, ReadsPdfFilePartsInUserMessagesOnly) {
  const auto fake = std::make_shared<FakePdfExtractor>();
  const PdfExtractorScope scope(fake);
  const auto user_file = std::format(
      R"({{"type":"file","file":{{"filename":"a.pdf","file_data":"data:application/pdf;base64,{}"}}}})",
      kHelloB64);
  auto ok = Parse(std::format(
      R"({{"model":"m","messages":[{{"role":"user","content":[{},{{"type":"text","text":"Q"}}]}}]}})",
      user_file));
  ASSERT_TRUE(ok.has_value()) << ok.error().message;
  EXPECT_THAT(FirstUserText(ok->messages), HasSubstr("<source>a.pdf, page 1 of 3</source>"));
  EXPECT_EQ(fake->calls, 1);
  // The generic type with a .pdf name is a PDF too.
  EXPECT_TRUE(Parse(std::format(
      R"({{"model":"m","messages":[{{"role":"user","content":[{{"type":"file","file":{{"filename":"a.pdf","file_data":"{}"}}}}]}}]}})",
      kHelloB64)));
  EXPECT_EQ(fake->calls, 2);
  // A file part anywhere but a user's message is refused, before any extraction.
  for (const char* role : {"assistant", "system", "developer"}) {
    auto r = Parse(std::format(
        R"({{"model":"m","messages":[{{"role":"{}","content":[{}]}},{{"role":"user","content":"Q"}}]}})",
        role, user_file));
    ASSERT_FALSE(r.has_value()) << role;
    EXPECT_THAT(r.error().message, HasSubstr("only read in user messages"));
  }
  auto tool = Parse(std::format(
      R"({{"model":"m","messages":[{{"role":"user","content":"Q"}},{{"role":"tool","tool_call_id":"c","content":[{}]}}]}})",
      user_file));
  EXPECT_FALSE(tool.has_value());
  EXPECT_EQ(fake->calls, 2);
}

// The real llmp-pdf through the routes (LLMP_PDF_PROGRAM, set by CTest when
// the pdf module is built): fixtures from tests/unit/data/pdf.
class RealPdf : public ::testing::Test {
 protected:
  void SetUp() override {
    const char* program = std::getenv("LLMP_PDF_PROGRAM");
    const char* data = std::getenv("LLMP_TEST_DATA");
    if (program == nullptr || data == nullptr) GTEST_SKIP() << "the pdf module is not built";
    data_ = std::filesystem::path(data) / "pdf";
    llmp::chat::RegisterPdfExtractor(llmp::runtime::MakeProcessPdfExtractor(program));
  }
  void TearDown() override { llmp::chat::RegisterPdfExtractor(nullptr); }
  std::string Body(const char* name) const {
    std::ifstream in(data_ / name, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const auto encoded = llmp::base::Base64Encode(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
    return std::format(
        R"({{"model":"m","max_tokens":8,"messages":[{{"role":"user","content":[{{"type":"document","title":"d","source":{{"type":"base64","media_type":"application/pdf","data":"{}"}}}}]}}]}})",
        encoded);
  }
  std::filesystem::path data_;
};

TEST_F(RealPdf, ReadsTextAndRefusesEncryptedImageOnlyAndDamagedFiles) {
  (void)std::signal(SIGPIPE, SIG_IGN);
  auto ok = api::ParseMessagesRequest(Body("multipage.pdf"));
  ASSERT_TRUE(ok.has_value()) << ok.error().message;
  EXPECT_THAT(FirstUserText(ok->messages), HasSubstr("<source>d, page 6 of 6</source>"));
  auto lig = api::ParseMessagesRequest(Body("ligatures.pdf"));
  ASSERT_TRUE(lig.has_value()) << lig.error().message;
  const auto refused = [&](const char* name, std::string_view what) {
    auto r = api::ParseMessagesRequest(Body(name));
    EXPECT_FALSE(r.has_value()) << name;
    if (r.has_value()) return;
    EXPECT_EQ(r.error().status, 400) << name;
    EXPECT_THAT(r.error().message, HasSubstr(what)) << name;
  };
  refused("encrypted.pdf", "encrypted");
  refused("notext.pdf", "no text layer");
  refused("corrupt.pdf", "cannot be read");
}

TEST_F(RealPdf, DrawsPagesForAModelThatTakesImages) {
  (void)std::signal(SIGPIPE, SIG_IGN);
  const std::function<bool(std::string_view)> takes = [](std::string_view) { return true; };
  const llmp::chat::PdfImageScope images(&takes);
  const auto page_images = [](const api::ChatRequest& r) {
    std::vector<llmp::chat::RgbImage> out;
    for (const auto& p : *r.messages.front().content.parts()) {
      const auto* image = std::get_if<llmp::chat::ImagePart>(&p);
      if (image == nullptr) continue;
      auto bytes = llmp::base::Base64Decode(image->source, 64ULL << 20);
      EXPECT_TRUE(bytes.has_value());
      if (!bytes) continue;
      // The image intake's own decoder (stb_image) reads it.
      auto png = llmp::chat::DecodeImage(
          *bytes,
          {.max_bytes = 64ULL << 20, .max_pixels = 33554432ULL, .max_decode_bytes = 1ULL << 30});
      EXPECT_TRUE(png.has_value()) << (png ? "" : png.error());
      if (png) out.push_back(std::move(*png));
    }
    return out;
  };
  auto multi = api::ParseMessagesRequest(Body("multipage.pdf"));
  ASSERT_TRUE(multi.has_value()) << multi.error().message;
  EXPECT_THAT(FirstUserText(multi->messages), HasSubstr("<source>d, page 6 of 6</source>"));
  const auto drawn = page_images(*multi);
  ASSERT_EQ(drawn.size(), 6u);
  for (const auto& image : drawn) {
    // A US Letter or A4 page at 144 dpi: about 1,224 by 1,584 or 1,191 by 1,684.
    EXPECT_GT(image.width, 1000u);
    EXPECT_LT(image.width, 1400u);
    EXPECT_GT(image.height, 1400u);
    EXPECT_LT(image.height, 1800u);
    // Ink on white: not blank and not all dark.
    std::size_t dark = 0;
    for (std::size_t i = 0; i < image.rgb.size(); i += 3) dark += image.rgb[i] < 128 ? 1 : 0;
    EXPECT_GT(dark, 100u);
    EXPECT_LT(dark, image.rgb.size() / 3 / 4);
  }
  // A page of pictures alone (no text layer) is its image, not a refusal.
  auto scan = api::ParseMessagesRequest(Body("notext.pdf"));
  ASSERT_TRUE(scan.has_value()) << scan.error().message;
  EXPECT_EQ(page_images(*scan).size(), 1u);
}

TEST_F(RealPdf, ACancelledRequestEndsTheExtractor) {
  (void)std::signal(SIGPIPE, SIG_IGN);
  const std::function<bool()> gone = [] { return true; };
  const llmp::chat::PdfCancelScope scope(&gone);
  auto r = api::ParseMessagesRequest(Body("multipage.pdf"));
  // The extractor may finish before its first poll; if it was cancelled the
  // refusal says so, and either way no child is left.
  if (!r.has_value()) EXPECT_EQ(r.error().code, "request_cancelled");
  EXPECT_EQ(::waitpid(-1, nullptr, WNOHANG), -1);
  EXPECT_EQ(errno, ECHILD);
}

TEST_F(RealPdf, ABoundPassedIsALimitNotAHang) {
  const auto program = std::getenv("LLMP_PDF_PROGRAM");
  const auto extractor = llmp::runtime::MakeProcessPdfExtractor(program);
  std::ifstream in(data_ / "multipage.pdf", std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const std::span<const std::uint8_t> pdf(reinterpret_cast<const std::uint8_t*>(bytes.data()),
                                          bytes.size());
  using Kind = llmp::chat::PdfFailure::Kind;
  const auto limit = [&](llmp::chat::PdfLimits limits) {
    auto r = extractor->Extract(pdf, limits);
    EXPECT_FALSE(r.has_value());
    return r.has_value() ? Kind::kFailed : r.error().kind;
  };
  EXPECT_EQ(
      limit({.max_input = 100, .max_pages = 100, .max_output = 1 << 20, .max_memory = 1 << 30}),
      Kind::kLimit);
  EXPECT_EQ(limit({.max_input = bytes.size(),
                   .max_pages = 2,
                   .max_output = 1 << 20,
                   .max_memory = 1 << 30}),
            Kind::kLimit);
  EXPECT_EQ(
      limit(
          {.max_input = bytes.size(), .max_pages = 100, .max_output = 100, .max_memory = 1 << 30}),
      Kind::kLimit);
  // The drawn pages' bytes are bounded too.
  EXPECT_EQ(limit({.max_input = bytes.size(),
                   .max_pages = 100,
                   .max_output = 1 << 20,
                   .max_memory = 1 << 30,
                   .render_dpi = 144,
                   .max_image_pixels = 1 << 22,
                   .max_image_output = 100}),
            Kind::kLimit);
  // An address space too small for PDFium to start ends the process by a signal or a failure.
  const Kind starved = limit(
      {.max_input = bytes.size(), .max_pages = 100, .max_output = 1 << 20, .max_memory = 1 << 20});
  EXPECT_TRUE(starved == Kind::kLimit || starved == Kind::kFailed);
}

TEST(MessagesRequest, ToolResultDocumentIsFramedNotDropped) {
  auto req = api::ParseMessagesRequest(
      R"({"model":"m","max_tokens":8,"messages":[{"role":"user","content":"q"},
      {"role":"assistant","content":[{"type":"tool_use","id":"c","name":"f","input":{}}]},
      {"role":"user","content":[{"type":"tool_result","tool_use_id":"c","content":[
        {"type":"document","source":{"type":"text","data":"DOC"}}]}]}]})");
  ASSERT_TRUE(req.has_value()) << req.error().message;
  bool found = false;
  for (const auto& m : req->messages) {
    if (const auto* parts = m.content.parts()) {
      for (const auto& p : *parts) {
        if (const auto* r = std::get_if<llmp::chat::ToolResultPart>(&p)) {
          found = r->text.find("DOC") != std::string::npos;
        }
      }
    }
  }
  EXPECT_TRUE(found);
}

TEST(ApiMediaRoutes, QwenImageEditPromptRendererAndSdImg2ImgIgnoredDenoisingStrength) {
  auto p0 = llmp::chat::RenderQwenImageEditPrompt("a teapot", 0);
  auto t2i = llmp::chat::RenderQwenImagePrompt("a teapot");
  ASSERT_TRUE(p0.has_value());
  ASSERT_TRUE(t2i.has_value());
  EXPECT_EQ(p0->rendered.text, t2i->rendered.text);

  auto p1 = llmp::chat::RenderQwenImageEditPrompt("change red to blue", 1);
  ASSERT_TRUE(p1.has_value());
  EXPECT_NE(p1->rendered.text.find(
                "<image1><|vision_start|><|image_pad|><|vision_end|>change red to blue"),
            std::string::npos);
  EXPECT_EQ(p1->drop_span, 2U);

  auto p2 = llmp::chat::RenderQwenImageEditPrompt("combine them", 2);
  ASSERT_TRUE(p2.has_value());
  EXPECT_NE(
      p2->rendered.text.find("<image1><|vision_start|><|image_pad|><|vision_end|> "
                             "<image2><|vision_start|><|image_pad|><|vision_end|>combine them"),
      std::string::npos);

  std::vector<std::uint8_t> rgb(16 * 16 * 3, 200);
  auto png = llmp::model::EncodePng(rgb, 3, 16, 16);
  ASSERT_TRUE(png.has_value());
  const std::string body = std::format(
      R"({{"init_images":["{}"],"prompt":"edit","denoising_strength":0.65,"width":256,"height":256}})",
      api::Base64Encode(*png));
  auto parsed = api::ParseSdWebUiRequest(body, nullptr, /*is_img2img=*/true, "image");
  ASSERT_TRUE(parsed.has_value()) << parsed.error().message;
  EXPECT_NEAR(parsed->denoising_strength, 0.65f, 1e-4f);
  EXPECT_NE(std::ranges::find(parsed->ignored, "denoising_strength"), parsed->ignored.end());
}

TEST(ApiMediaRoutes, Unsigned64BitSeedsRoundTripAboveInt64Max) {
  constexpr std::uint64_t kHighSeed = (std::uint64_t{1} << 63U) + 4242U;
  // OpenAI /v1/images/generations
  {
    const std::string body =
        std::format(R"({{"model":"image","prompt":"a fox","n":3,"seed":{}}})", kHighSeed);
    auto req = api::ParseImageGenerationRequest(body, nullptr, /*is_edit=*/false);
    ASSERT_TRUE(req.has_value()) << req.error().message;
    ASSERT_TRUE(req->seed.has_value());
    EXPECT_EQ(*req->seed, kHighSeed);
  }
  // SD WebUI /sdapi/v1/txt2img: high unsigned seed + -1 random sentinel
  {
    const std::string body =
        std::format(R"({{"prompt":"a fox","batch_size":2,"seed":{}}})", kHighSeed);
    auto req = api::ParseSdWebUiRequest(body, nullptr, /*is_img2img=*/false, "image");
    ASSERT_TRUE(req.has_value()) << req.error().message;
    ASSERT_TRUE(req->seed.has_value());
    EXPECT_EQ(*req->seed, kHighSeed);

    api::ImageGenerationResult res;
    res.b64_images = {"AA==", "BB=="};
    res.seed = kHighSeed;
    res.seeds = {kHighSeed, kHighSeed + 1U};
    res.width = 512;
    res.height = 512;
    const std::string formatted = api::FormatSdWebUiResponse(*req, res);
    EXPECT_NE(formatted.find(std::format(R"("seed":{})", kHighSeed)), std::string::npos);
    EXPECT_NE(formatted.find(std::format(R"("all_seeds":[{},{}])", kHighSeed, kHighSeed + 1U)),
              std::string::npos);
  }
  {
    auto req = api::ParseSdWebUiRequest(R"({"prompt":"a fox","seed":-1})", nullptr,
                                        /*is_img2img=*/false, "image");
    ASSERT_TRUE(req.has_value()) << req.error().message;
    EXPECT_FALSE(req->seed.has_value());
  }
}

TEST(MessagesRequest, ToolResultImageDecodedAndUnknownBlockReturns400) {
  auto img_res = api::ParseMessagesRequest(
      R"({"model":"m","max_tokens":8,"messages":[{"role":"user","content":"q"},
      {"role":"assistant","content":[
        {"type":"tool_use","id":"c1","name":"read","input":{}},
        {"type":"tool_use","id":"c2","name":"stat","input":{}}]},
      {"role":"user","content":[
        {"type":"tool_result","tool_use_id":"c1","content":[
          {"type":"text","text":"caption"},
          {"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgo="}}]},
        {"type":"tool_result","tool_use_id":"c2","content":"ok"},
        {"type":"text","text":"describe it"}]}]})");
  ASSERT_TRUE(img_res.has_value()) << img_res.error().message;
  // User("q"), Assistant(2 tool_use), Tool(c1), Tool(c2), User(ImagePart + TextPart).
  // Both Tool messages stay contiguous before the deferred image + user text turn.
  ASSERT_EQ(img_res->messages.size(), 5U);
  EXPECT_EQ(img_res->messages[2].role, api::Role::kTool);
  EXPECT_EQ(img_res->messages[3].role, api::Role::kTool);
  EXPECT_EQ(img_res->messages[4].role, api::Role::kUser);
  const auto* t1_parts = img_res->messages[2].content.parts();
  ASSERT_NE(t1_parts, nullptr);
  ASSERT_EQ(t1_parts->size(), 1U);
  EXPECT_EQ(std::get<llmp::chat::ToolResultPart>((*t1_parts)[0]).tool_use_id, "c1");
  EXPECT_EQ(std::get<llmp::chat::ToolResultPart>((*t1_parts)[0]).text, "caption");
  const auto* u_parts = img_res->messages[4].content.parts();
  ASSERT_NE(u_parts, nullptr);
  ASSERT_EQ(u_parts->size(), 2U);
  ASSERT_TRUE(std::holds_alternative<llmp::chat::ImagePart>((*u_parts)[0]));
  const auto& img = std::get<llmp::chat::ImagePart>((*u_parts)[0]);
  EXPECT_EQ(img.media_type, "image/png");
  EXPECT_EQ(img.source, "iVBORw0KGgo=");
  ASSERT_TRUE(std::holds_alternative<llmp::chat::TextPart>((*u_parts)[1]));
  EXPECT_EQ(std::get<llmp::chat::TextPart>((*u_parts)[1]).text, "describe it");

  // Invalid base64 source inside tool_result returns 400.
  auto bad_img = api::ParseMessagesRequest(
      R"({"model":"m","max_tokens":8,"messages":[{"role":"user","content":"q"},
      {"role":"assistant","content":[{"type":"tool_use","id":"c","name":"f","input":{}}]},
      {"role":"user","content":[{"type":"tool_result","tool_use_id":"c","content":[
        {"type":"image","source":{"type":"url","url":"https://example.com/a.png"}}]}]}]})");
  ASSERT_FALSE(bad_img.has_value());
  EXPECT_EQ(bad_img.error().status, 400);

  // Image inside tool_result is charged against request memory identically to user images.
  const std::string big_b64(4096, 'A');
  const std::string big_body =
      R"({"model":"m","max_tokens":8,"messages":[{"role":"user","content":"q"},)"
      R"({"role":"assistant","content":[{"type":"tool_use","id":"c","name":"f","input":{}}]},)"
      R"({"role":"user","content":[{"type":"tool_result","tool_use_id":"c","content":[)"
      R"({"type":"image","source":{"type":"base64","media_type":"image/png","data":")" +
      big_b64 + R"("}}]}]}]})";
  llmp::runtime::RequestMemory tight(1024);
  auto oom = api::ParseMessagesRequest(big_body, &tight);
  ASSERT_FALSE(oom.has_value());
  EXPECT_EQ(oom.error().status, 413);

  auto unknown_res = api::ParseMessagesRequest(
      R"({"model":"m","max_tokens":8,"messages":[{"role":"user","content":"q"},
      {"role":"assistant","content":[{"type":"tool_use","id":"c","name":"f","input":{}}]},
      {"role":"user","content":[{"type":"tool_result","tool_use_id":"c","content":[
        {"type":"audio","data":"AAAA"}]}]}]})");
  ASSERT_FALSE(unknown_res.has_value());
  EXPECT_EQ(unknown_res.error().status, 400);
  EXPECT_THAT(unknown_res.error().message, HasSubstr("unsupported content block type 'audio'"));
}

TEST(ApiMediaRoutes, VideoGuidanceScaleRefusedWhenNonDefault) {
  auto bad_high = api::ParseVideoJobRequest(
      R"({"model":"minimax-h3","prompt":"ocean waves","guidance_scale":7.5})");
  ASSERT_FALSE(bad_high.has_value());
  EXPECT_EQ(bad_high.error().status, 400);
  EXPECT_EQ(bad_high.error().param, "guidance_scale");

  auto bad_six = api::ParseVideoJobRequest(
      R"({"model":"ltx-2.5","prompt":"ocean waves","guidance_scale":6.0})");
  ASSERT_FALSE(bad_six.has_value());
  EXPECT_EQ(bad_six.error().status, 400);
  EXPECT_EQ(bad_six.error().param, "guidance_scale");

  auto ok_unit = api::ParseVideoJobRequest(
      R"({"model":"minimax-h3","prompt":"ocean waves","guidance_scale":1.0})");
  ASSERT_TRUE(ok_unit.has_value()) << ok_unit.error().message;
  EXPECT_FLOAT_EQ(ok_unit->guidance_scale, 1.0f);

  auto ok_omitted = api::ParseVideoJobRequest(R"({"model":"minimax-h3","prompt":"ocean waves"})");
  ASSERT_TRUE(ok_omitted.has_value()) << ok_omitted.error().message;
}

TEST(ApiMediaRoutes, VideoSpillOversizedMp4DoesNotDisplaceHealthyJobs) {
  const auto spill_dir = std::filesystem::temp_directory_path() /
                         std::format("llmp-video-oversized-test-{}", static_cast<long>(::getpid()));
  std::error_code ec;
  std::filesystem::remove_all(spill_dir, ec);

  api::VideoJobStore store;
  store.set_spill_dir(spill_dir);
  store.set_spill_budget_bytes(1024);

  auto make_job = [&](std::string_view prompt) {
    api::VideoJobRequest req;
    req.model = "video";
    req.prompt = std::string(prompt);
    auto created = store.CreateJob(std::move(req), /*now_epoch_s=*/1000);
    EXPECT_TRUE(created.has_value());
    return created ? created->id : std::string{};
  };

  const std::string j1 = make_job("first");
  const std::string j2 = make_job("second");
  const std::string j3 = make_job("oversized");
  ASSERT_TRUE(store.StartJob(j1, 1001));
  ASSERT_TRUE(store.StartJob(j2, 1002));
  ASSERT_TRUE(store.StartJob(j3, 1003));

  std::vector<std::byte> mp4_1(512, std::byte{0x11});
  std::vector<std::byte> mp4_2(512, std::byte{0x22});
  ASSERT_TRUE(store.CompleteJob(j1, mp4_1, 1004));
  ASSERT_TRUE(store.CompleteJob(j2, mp4_2, 1005));
  EXPECT_EQ(store.spilled_bytes(), 1024U);

  // Oversized video (2048 > 1024 budget) must fail without evicting j1 or j2.
  std::vector<std::byte> mp4_big(2048, std::byte{0x33});
  EXPECT_FALSE(store.CompleteJob(j3, std::move(mp4_big), 1006));
  EXPECT_EQ(store.spilled_bytes(), 1024U);

  auto s3 = store.GetJob(j3, 1006);
  ASSERT_TRUE(s3.has_value());
  EXPECT_EQ(s3->state, api::VideoJobState::kFailed);
  EXPECT_FALSE(s3->content_available);
  EXPECT_THAT(s3->error_message, HasSubstr("exceeds video spill budget"));

  auto s1 = store.GetJob(j1, 1006);
  auto s2 = store.GetJob(j2, 1006);
  ASSERT_TRUE(s1.has_value());
  ASSERT_TRUE(s2.has_value());
  EXPECT_EQ(s1->state, api::VideoJobState::kCompleted);
  EXPECT_EQ(s2->state, api::VideoJobState::kCompleted);
  EXPECT_TRUE(s1->content_available);
  EXPECT_TRUE(s2->content_available);

  auto c1 = store.GetContent(j1, 1006);
  auto c2 = store.GetContent(j2, 1006);
  ASSERT_TRUE(c1.has_value());
  ASSERT_TRUE(c2.has_value());
  EXPECT_EQ(c1->size(), 512U);
  EXPECT_EQ(c2->size(), 512U);
  EXPECT_EQ((*c1)[0], std::byte{0x11});
  EXPECT_EQ((*c2)[0], std::byte{0x22});

  std::filesystem::remove_all(spill_dir, ec);
}

TEST(ApiMediaRoutes, MultipartTranscriptionPreservesEmbeddedBoundaryBytes) {
  // Construct a valid 16 kHz mono WAV whose PCM sample data contains raw
  // boundary bytes ("--mybound", "\r\n--myboundX", "--mybound--") without
  // RFC 2046 CRLF-framed delimiter lines.
  std::vector<float> pcm(4000, 0.0f);
  auto wav = llmp::base::EncodeWavPcm16(pcm, 16000, 1);
  ASSERT_TRUE(wav.has_value());

  const std::string boundary = "mybound";
  const std::string embedded = "--mybound\r\n--myboundXYZ--mybound--extra";
  ASSERT_GT(wav->size(), 44U + embedded.size() + 16U);
  std::memcpy(wav->data() + 64U, embedded.data(), embedded.size());

  std::string mp_body;
  mp_body += "--" + boundary + "\r\n";
  mp_body += "Content-Disposition: form-data; name=\"model\"\r\n\r\n";
  mp_body += "whisper\r\n";
  mp_body += "--" + boundary + "\r\n";
  mp_body += "Content-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n";
  mp_body += "Content-Type: audio/wav\r\n\r\n";
  mp_body.append(reinterpret_cast<const char*>(wav->data()), wav->size());
  mp_body += "\r\n--" + boundary + "--\r\n";

  auto parsed = api::ParseAudioTranscriptionRequest(mp_body, nullptr,
                                                    "multipart/form-data; boundary=" + boundary);
  ASSERT_TRUE(parsed.has_value()) << parsed.error().message;
  ASSERT_NE(parsed->audio, nullptr);
  ASSERT_EQ(parsed->audio->size(), wav->size());
  EXPECT_EQ(*parsed->audio, *wav);
}

TEST_F(ServerTest, SpilledVideoDownloadRunsOffEventLoopAndServesConcurrentTraffic) {
  // Non-default guidance_scale is refused immediately with 400 on POST /v1/videos.
  const std::string bad_gs = Exchange(
      PostPath("/v1/videos", R"({"model":"image","prompt":"river","guidance_scale":7.5})"));
  EXPECT_THAT(bad_gs, StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(bad_gs, HasSubstr("guidance_scale"));

  // Missing video content returns 404 via the async load path.
  const std::string missing =
      Exchange("GET /v1/videos/video_does_not_exist/content HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
  EXPECT_THAT(missing, StartsWith("HTTP/1.1 404 "));

  // Create a video job and verify concurrent GET /v1/models succeeds alongside
  // GET /v1/videos/{id}/content.
  const std::string create_raw = Exchange(PostPath(
      "/v1/videos", R"({"model":"image","prompt":"river","size":"832x480","num_frames":9})"));
  ASSERT_THAT(create_raw, StartsWith("HTTP/1.1 200 OK\r\n"));
  auto create_doc = json::Parse(BodyOf(create_raw));
  ASSERT_TRUE(create_doc.has_value());
  const std::string job_id(In(create_doc->root(), {"id"}).string());

  for (int i = 0; i < 100 && backend_.generate_video_calls.load() == 0U; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_GE(backend_.generate_video_calls.load(), 1U);

  std::string content_resp;
  std::string models_resp;
  std::thread t_content([&] {
    content_resp = Exchange(
        std::format("GET /v1/videos/{}/content HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", job_id));
  });
  std::thread t_models(
      [&] { models_resp = Exchange("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"); });
  t_content.join();
  t_models.join();

  EXPECT_THAT(content_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(content_resp, HasSubstr("Content-Type: video/mp4\r\n"));
  EXPECT_EQ(BodyOf(content_resp), std::string("\x4d\x50\x34\x00", 4));
  EXPECT_THAT(models_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
}

TEST(ApiMediaRoutes, VideoJobIdsAreUnpredictableUniqueAndValid) {
  api::VideoJobStore store(/*max_stored_jobs=*/0);
  std::set<std::string> seen;
  std::vector<std::string> ids;
  ids.reserve(64);
  for (int i = 0; i < 64; ++i) {
    api::VideoJobRequest req;
    req.model = "video";
    req.prompt = "waves";
    req.adjusted_width = 832;
    req.adjusted_height = 480;
    req.num_frames = 9;
    req.fps = 24;
    auto created = store.CreateJob(std::move(req), 1000);
    ASSERT_TRUE(created.has_value()) << created.error().message;
    const std::string& id = created->id;
    EXPECT_TRUE(api::IsValidVideoJobId(id)) << id;
    EXPECT_TRUE(id.starts_with("video_")) << id;
    EXPECT_EQ(id.size(), 38U) << id;
    for (std::size_t k = 6; k < id.size(); ++k) {
      const char ch = id[k];
      EXPECT_TRUE((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f')) << id;
    }
    EXPECT_NE(id, "video_0000000000000001");
    EXPECT_TRUE(seen.insert(id).second) << "duplicate video job id: " << id;
    ids.push_back(id);
  }
  // Verify IDs are not sequential (+1 increments).
  int sequential_pairs = 0;
  for (std::size_t i = 1; i < ids.size(); ++i) {
    const std::uint64_t prev_lo = std::stoull(ids[i - 1].substr(22), nullptr, 16);
    const std::uint64_t curr_lo = std::stoull(ids[i].substr(22), nullptr, 16);
    if (curr_lo == prev_lo + 1) {
      ++sequential_pairs;
    }
  }
  EXPECT_EQ(sequential_pairs, 0);
}

TEST_F(ServerTest, BlockingPdfParseDoesNotStallCountTokensOrNonPdfParse) {
  class BlockingPdfExtractor final : public llmp::chat::PdfExtractor {
   public:
    std::expected<llmp::chat::PdfRead, llmp::chat::PdfFailure> Extract(
        std::span<const std::uint8_t> /*pdf*/,
        const llmp::chat::PdfLimits& /*limits*/) const override {
      entered.store(true);
      while (!release.load()) {
        if (llmp::chat::PdfCancelRequested()) {
          return std::unexpected(llmp::chat::PdfFailure{
              .kind = llmp::chat::PdfFailure::Kind::kCancelled, .message = "cancelled"});
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      return llmp::chat::PdfRead{.pages = {"extracted page"}, .images = {}};
    }
    mutable std::atomic<bool> entered{false};
    std::atomic<bool> release{false};
  };

  const auto extractor = std::make_shared<BlockingPdfExtractor>();
  const PdfExtractorScope scope(extractor);

  // Send a /v1/messages request carrying a PDF document; it enters the
  // dedicated PDF parse pool and blocks inside BlockingPdfExtractor::Extract.
  const std::string pdf_body =
      R"({"model":"alpha","max_tokens":16,"messages":[{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0xLjQK"}}]}]})";
  std::string pdf_resp;
  std::jthread pdf_thread([&] { pdf_resp = Exchange(PostPath("/v1/messages", pdf_body)); });
  struct ReleaseGuard {
    std::shared_ptr<BlockingPdfExtractor> ext;
    ~ReleaseGuard() { ext->release.store(true); }
  } const release_guard{extractor};

  ASSERT_TRUE(WaitFor([&] { return extractor->entered.load(); }));

  // 1. /v1/messages/count_tokens runs on the general parse thread and must not
  //    be stalled by the blocked PDF parse worker.
  const std::string count_resp = Exchange(
      PostCountTokens(R"({"model":"alpha","messages":[{"role":"user","content":"hello world"}]})"));
  EXPECT_THAT(count_resp, HasSubstr("HTTP/1.1 200 OK"));
  EXPECT_THAT(count_resp, HasSubstr(R"({"input_tokens":11})"));

  // 2. A large non-PDF body (>= kParseOffThreadBytes) also runs on the general
  //    parse thread and must complete while the PDF parse worker is still blocked.
  std::string large_body = R"({"model":"alpha","messages":[{"role":"user","content":")";
  large_body.append(70U * 1024U, 'a');
  large_body += R"("}]})";
  const std::string large_resp = Exchange(Post(large_body));
  EXPECT_THAT(large_resp, StartsWith("HTTP/1.1 200 OK\r\n"));

  // Release the blocked PDF extraction and verify the PDF request completes cleanly.
  extractor->release.store(true);
  pdf_thread.join();
  EXPECT_THAT(pdf_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
}

TEST_F(ServerTest, PdfParseQueueFullReturns503AndRecovers) {
  Stop();
  api::ServerOptions options;
  options.pdf_parse_workers = 1;
  options.pdf_parse_queue_limit = 1;
  Start(options);

  class BlockingPdfExtractor final : public llmp::chat::PdfExtractor {
   public:
    std::expected<llmp::chat::PdfRead, llmp::chat::PdfFailure> Extract(
        std::span<const std::uint8_t> /*pdf*/,
        const llmp::chat::PdfLimits& /*limits*/) const override {
      entered.fetch_add(1);
      while (!release.load()) {
        if (llmp::chat::PdfCancelRequested()) {
          return std::unexpected(llmp::chat::PdfFailure{
              .kind = llmp::chat::PdfFailure::Kind::kCancelled, .message = "cancelled"});
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      return llmp::chat::PdfRead{.pages = {"extracted page"}, .images = {}};
    }
    mutable std::atomic<int> entered{0};
    std::atomic<bool> release{false};
  };

  const auto extractor = std::make_shared<BlockingPdfExtractor>();
  const PdfExtractorScope scope(extractor);
  struct ReleaseGuard {
    std::shared_ptr<BlockingPdfExtractor> ext;
    ~ReleaseGuard() { ext->release.store(true); }
  } const release_guard{extractor};

  const std::string pdf_body =
      R"({"model":"alpha","max_tokens":16,"messages":[{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0xLjQK"}}]}]})";

  // 1. Occupy the single PDF parse worker.
  std::string first_resp;
  std::jthread first_thread([&] { first_resp = Exchange(PostPath("/v1/messages", pdf_body)); });
  ASSERT_TRUE(WaitFor([&] { return extractor->entered.load() >= 1; }));

  // 2. Fill the 1-slot PDF parse queue.
  std::string second_resp;
  std::jthread second_thread([&] { second_resp = Exchange(PostPath("/v1/messages", pdf_body)); });
  // Give the I/O loop a moment to enqueue the second request before the third arrives.
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // 3. A third PDF request exceeds pdf_parse_queue_limit=1 and gets 503 immediately.
  const std::string busy_resp = Exchange(PostPath("/v1/messages", pdf_body));
  EXPECT_THAT(busy_resp, StartsWith("HTTP/1.1 503 "));
  const std::size_t first_ra = busy_resp.find("Retry-After:");
  ASSERT_NE(first_ra, std::string::npos);
  EXPECT_EQ(busy_resp.find("Retry-After:", first_ra + 1), std::string::npos)
      << "duplicate Retry-After header: " << busy_resp;
  EXPECT_THAT(busy_resp, HasSubstr("too many PDF documents are being parsed"));

  // 4. Release the blocked worker; both earlier PDF requests complete cleanly.
  extractor->release.store(true);
  first_thread.join();
  second_thread.join();
  EXPECT_THAT(first_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(second_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
}

// M5-04: Inference API-key authentication (D-045) and CORS preflight / headers.
TEST_F(ServerTest, InferenceAuthAndCorsPreflight) {
  Stop();
  api::ServerOptions options;
  options.api_keys = {"sk-primary-key", "sk-secondary-key"};
  options.hosts.AddCorsOrigin("https://console.example");
  Start(options);

  for (auto path : {"/tokenize", "/detokenize"}) {
    EXPECT_THAT(Exchange(RoutedPost(path, "{}")), StartsWith("HTTP/1.1 401 "));
    const auto options_request = std::format(
        "OPTIONS {} HTTP/1.1\r\nHost: localhost\r\nOrigin: https://console.example\r\n\r\n", path);
    EXPECT_THAT(Exchange(options_request), StartsWith("HTTP/1.1 204 "));
  }

  // Missing API key -> 401 with WWW-Authenticate: Bearer.
  const std::string no_auth = Exchange(Post(Chat("hi")));
  EXPECT_THAT(no_auth, StartsWith("HTTP/1.1 401 "));
  EXPECT_THAT(no_auth, HasSubstr("WWW-Authenticate: Bearer\r\n"));

  // Wrong API key -> 401.
  const std::string bad_auth = Exchange(Post(Chat("hi"), "Authorization: Bearer sk-wrong\r\n"));
  EXPECT_THAT(bad_auth, StartsWith("HTTP/1.1 401 "));

  // Valid Bearer token -> 200.
  const std::string ok_bearer =
      Exchange(Post(Chat("hi"), "Authorization: Bearer sk-primary-key\r\n"));
  EXPECT_THAT(ok_bearer, StartsWith("HTTP/1.1 200 OK\r\n"));

  // Valid x-api-key -> 200.
  const std::string ok_xkey = Exchange(Post(Chat("hi"), "x-api-key: sk-secondary-key\r\n"));
  EXPECT_THAT(ok_xkey, StartsWith("HTTP/1.1 200 OK\r\n"));

  // Matching dual headers -> 200.
  const std::string ok_dual = Exchange(
      Post(Chat("hi"), "Authorization: Bearer sk-primary-key\r\nx-api-key: sk-primary-key\r\n"));
  EXPECT_THAT(ok_dual, StartsWith("HTTP/1.1 200 OK\r\n"));

  // Mismatched dual headers -> 401.
  const std::string bad_dual = Exchange(
      Post(Chat("hi"), "Authorization: Bearer sk-primary-key\r\nx-api-key: sk-secondary-key\r\n"));
  EXPECT_THAT(bad_dual, StartsWith("HTTP/1.1 401 "));

  // Unauthenticated liveness & discovery routes remain accessible.
  EXPECT_THAT(Exchange("GET / HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(Exchange("GET /api/version HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(Exchange("GET /llmp/v1/discovery HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 200 OK\r\n"));

  // CORS preflight OPTIONS requires no credentials and returns 204 + CORS headers.
  const std::string preflight = Exchange(
      "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
      "Origin: https://console.example\r\nSec-Fetch-Site: cross-site\r\n\r\n");
  EXPECT_THAT(preflight, StartsWith("HTTP/1.1 204 No Content\r\n"));
  EXPECT_THAT(preflight, HasSubstr("Access-Control-Allow-Origin: https://console.example\r\n"));
  EXPECT_THAT(preflight, HasSubstr("Access-Control-Allow-Methods: "));
  EXPECT_THAT(preflight, HasSubstr("Access-Control-Allow-Headers: "));
  EXPECT_THAT(preflight, HasSubstr("Access-Control-Max-Age: 600\r\n"));

  // Allowed cross-origin POST emits Access-Control-Allow-Origin and Vary: Origin.
  const std::string cors_post =
      Exchange(Post(Chat("cors-ok"),
                    "Authorization: Bearer sk-primary-key\r\nOrigin: https://console.example\r\n"
                    "Sec-Fetch-Site: cross-site\r\n"));
  EXPECT_THAT(cors_post, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(cors_post, HasSubstr("Access-Control-Allow-Origin: https://console.example\r\n"));
  EXPECT_THAT(cors_post, HasSubstr("Vary: Origin\r\n"));

  // Disallowed origin is refused with 403.
  const std::string bad_origin = Exchange(
      "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
      "Origin: https://evil.example\r\n\r\n");
  EXPECT_THAT(bad_origin, StartsWith("HTTP/1.1 403 "));

  // Wildcard "*" is honored on loopback binding with auth configured (D-045).
  Stop();
  api::ServerOptions wild_opts;
  wild_opts.api_keys = {"sk-wild"};
  wild_opts.hosts.AddCorsOrigin("*");
  Start(wild_opts);
  const std::string wild_resp = Exchange(
      "OPTIONS /v1/models HTTP/1.1\r\nHost: localhost\r\nOrigin: https://any.example\r\n\r\n");
  EXPECT_THAT(wild_resp, StartsWith("HTTP/1.1 204 No Content\r\n"));
  EXPECT_THAT(wild_resp, HasSubstr("Access-Control-Allow-Origin: *\r\n"));
}

// D-145: the probes answer without credentials (like `/`), GET or HEAD only,
// behind the Host guard, with fixed bodies that name no model; /readyz is
// 503 while the lifecycle registry has models pending registration.
TEST_F(ServerTest, ProbesNeedNoCredentialsAndTrackPendingRegistration) {
  Stop();
  api::ServerOptions options;
  options.api_keys = {"sk-probe"};
  Start(options);
  // A HEAD answer's Content-Length names a body never sent: read the head
  // alone (and whatever came with it), not ReadResponse's body.
  const auto head_only = [&](std::string_view path) {
    const int fd = Connect(std::format("HEAD {} HTTP/1.1\r\nHost: localhost\r\n\r\n", path));
    std::string got;
    while (!got.contains("\r\n\r\n") && Recv(fd, got)) {
    }
    (void)::close(fd);
    return got;
  };
  const std::string live = Exchange("GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n");
  EXPECT_THAT(live, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(live, HasSubstr("Content-Type: application/json\r\n"));
  EXPECT_EQ(BodyOf(live), R"({"status":"ok"})");
  const std::string live_head = head_only("/healthz");
  EXPECT_THAT(live_head, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(live_head, HasSubstr("Content-Length: 15\r\n"));
  EXPECT_THAT(live_head, EndsWith("\r\n\r\n"));  // no body
  EXPECT_THAT(Exchange("GET /readyz HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 200 OK\r\n"));

  backend_.pending_registrations.store(3);
  const std::string pending = Exchange("GET /readyz HTTP/1.1\r\nHost: localhost\r\n\r\n");
  EXPECT_THAT(pending, StartsWith("HTTP/1.1 503 "));
  EXPECT_EQ(BodyOf(pending), R"({"status":"not_ready","reason":"registering"})");
  const std::string pending_head = head_only("/readyz");
  EXPECT_THAT(pending_head, StartsWith("HTTP/1.1 503 "));
  EXPECT_THAT(pending_head, EndsWith("\r\n\r\n"));  // no body
  // Liveness does not depend on registration.
  EXPECT_THAT(Exchange("GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 200 OK\r\n"));
  backend_.pending_registrations.store(0);
  EXPECT_THAT(Exchange("GET /readyz HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 200 OK\r\n"));

  // Methods: GET and HEAD only, a 405 (not a 401) as on `/`.
  for (const std::string_view path : {"/healthz", "/readyz"}) {
    const std::string post =
        Exchange(std::format("POST {} HTTP/1.1\r\nHost: localhost\r\n"
                             "Content-Length: 0\r\n\r\n",
                             path));
    EXPECT_THAT(post, StartsWith("HTTP/1.1 405 ")) << path;
    EXPECT_THAT(post, HasSubstr("Allow: GET, HEAD\r\n")) << path;
  }
  // The browser guards still apply: a foreign Host is refused.
  EXPECT_THAT(Exchange("GET /readyz HTTP/1.1\r\nHost: evil.example\r\n\r\n"),
              StartsWith("HTTP/1.1 403 "));
  // Neighbouring paths are not probes: they need the key.
  EXPECT_THAT(Exchange("GET /healthz/x HTTP/1.1\r\nHost: localhost\r\n\r\n"),
              StartsWith("HTTP/1.1 401 "));
}

// D-044: GET /metrics on the chat listener renders the driver's last
// published snapshot as Prometheus 0.0.4 text, behind the key when one is
// set (unlike the probes); a request counts as running once taken up, and
// its first committed tokens are its time to first token.
TEST_F(ServerTest, MetricsServeThePublishedSnapshotBehindTheKey) {
  Stop();
  api::ServerOptions options;
  options.api_keys = {"sk-metrics"};
  options.metrics = &metrics_;
  Start(options);
  backend_.release.store(false);  // Stop released the first server's backend
  constexpr std::string_view kKey = "Authorization: Bearer sk-metrics\r\n";
  const auto scrape = [&](std::string_view extra) {
    return Exchange(std::format("GET /metrics HTTP/1.1\r\nHost: localhost\r\n{}\r\n", extra));
  };
  EXPECT_THAT(scrape(""), StartsWith("HTTP/1.1 401 "));
  // The idle driver publishes too: the backend's aliases appear.
  ASSERT_TRUE(WaitFor([&] { return backend_.metrics_samples.load() > 0; }));
  const auto body = [&] { return BodyOf(scrape(kKey)); };
  ASSERT_TRUE(WaitFor([&] { return body().contains(R"(model_name="alpha")"); }));
  const std::string idle = scrape(kKey);
  EXPECT_THAT(idle, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(idle, HasSubstr("Content-Type: text/plain; version=0.0.4; charset=utf-8\r\n"));
  EXPECT_THAT(BodyOf(idle), HasSubstr(R"(llmp_build_info{version="9.9.9"} 1.0)"));
  EXPECT_THAT(BodyOf(idle), HasSubstr(R"(vllm:num_requests_running{model_name="alpha"} 0.0)"));

  // Taken up (published at its admission), it runs, and one queued behind
  // it waits (published at the running one's units); done, neither does.
  // Each request's first unit of tokens is its time to first token, its
  // later ones inter-token latencies.
  const int running = Connect(Post(Chat("blocknext"), kKey));
  WaitStarted();
  EXPECT_TRUE(WaitFor(
      [&] { return body().contains(R"(vllm:num_requests_running{model_name="alpha"} 1.0)"); }));
  const int queued = Connect(Post(Chat("Hello world"), kKey));
  EXPECT_TRUE(WaitFor(
      [&] { return body().contains(R"(vllm:num_requests_waiting{model_name="alpha"} 1.0)"); }));
  backend_.release.store(true);
  std::string pending;
  EXPECT_THAT(ReadResponse(running, pending), StartsWith("HTTP/1.1 200 "));
  (void)::close(running);
  pending.clear();
  EXPECT_THAT(ReadResponse(queued, pending), StartsWith("HTTP/1.1 200 "));
  (void)::close(queued);
  EXPECT_TRUE(WaitFor([&] {
    const std::string text = body();
    return text.contains(R"(vllm:num_requests_running{model_name="alpha"} 0.0)") &&
           text.contains(R"(vllm:num_requests_waiting{model_name="alpha"} 0.0)") &&
           text.contains(R"(vllm:time_to_first_token_seconds_count{model_name="alpha"} 2.0)") &&
           text.contains(R"(vllm:inter_token_latency_seconds_count{model_name="alpha"} 2.0)");
  }));
  // Tokens whose text is held back still time: its first is a TTFT though
  // no output was sent yet.
  EXPECT_THAT(Exchange(Post(Chat("held"), kKey)), StartsWith("HTTP/1.1 200 "));
  EXPECT_TRUE(WaitFor([&] {
    const std::string text = body();
    return text.contains(R"(vllm:time_to_first_token_seconds_count{model_name="alpha"} 3.0)") &&
           text.contains(R"(vllm:inter_token_latency_seconds_count{model_name="alpha"} 3.0)");
  }));
  EXPECT_THAT(body(), Not(HasSubstr("Hello")));  // counts only (D-014)

  // GET only; HEAD and POST are not scrapes.
  const std::string post =
      Exchange(std::format("POST /metrics HTTP/1.1\r\nHost: localhost\r\n{}"
                           "Content-Length: 0\r\n\r\n",
                           kKey));
  EXPECT_THAT(post, StartsWith("HTTP/1.1 405 "));
  EXPECT_THAT(post, HasSubstr("Allow: GET\r\n"));
  Stop();

  // Without a registry the route is not served.
  Start({});
  EXPECT_THAT(scrape(""), StartsWith("HTTP/1.1 404 "));
}

// M5-04: D-046 /v1/models metadata, Anthropic ?limit pagination, llmp-artifact-id,
// D-041 /llmp/v1/discovery, and read-only Ollama discovery routes.
TEST_F(ServerTest, ModelsMetadataDiscoveryAndOllamaRoutes) {
  Stop();
  api::ModelInfo m1;
  m1.name = "alpha";
  m1.display_name = "Alpha 8B";
  m1.description = "Alpha test model";
  m1.context = 32768;
  m1.max_completion_tokens = 8192;
  m1.artifact_id = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
  m1.architecture = "qwen3";
  m1.tokenizer = "BPE";
  m1.instruct_type = "chatml";
  m1.hugging_face_id = "Qwen/Qwen3-8B";
  m1.format = "llmp";
  m1.parameter_size = "8B";
  m1.quantization = "Q4_K_M";
  m1.size_bytes = 5'000'000'000ULL;
  m1.tools = true;
  m1.thinking = true;
  m1.has_default_parameters = true;
  api::ModelInfo m2;
  m2.name = "beta";
  m2.context = 8192;
  backend_.custom_models = {m1, m2};
  Start({});

  // D-046 OpenAI /v1/models metadata (pricing/uptime omitted).
  const std::string models_resp = Exchange("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
  EXPECT_THAT(models_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
  const std::string models_body = BodyOf(models_resp);
  EXPECT_THAT(models_body, HasSubstr(R"("context_length":32768)"));
  EXPECT_THAT(models_body, HasSubstr(R"("tokenizer":"BPE")"));
  EXPECT_THAT(models_body, HasSubstr(R"("instruct_type":"chatml")"));
  EXPECT_THAT(models_body, HasSubstr(R"("max_completion_tokens":8192)"));
  EXPECT_THAT(models_body, HasSubstr(R"("supported_parameters":[)"));
  EXPECT_THAT(models_body, HasSubstr(R"("default_parameters":{)"));
  EXPECT_THAT(models_body, HasSubstr(R"("per_request_limits":null)"));
  EXPECT_THAT(models_body, HasSubstr(R"("hugging_face_id":"Qwen/Qwen3-8B")"));
  EXPECT_THAT(models_body, HasSubstr(R"("display_name":"Alpha 8B")"));
  EXPECT_THAT(models_body, HasSubstr(R"("description":"Alpha test model")"));
  EXPECT_THAT(models_body, HasSubstr(R"("tools":true,"thinking":true)"));
  EXPECT_THAT(models_body, Not(HasSubstr(R"("pricing")")));

  // Anthropic ?limit=1 pagination on GET /v1/models.
  const std::string anth_page = Exchange(
      "GET /v1/models?limit=1 HTTP/1.1\r\nHost: localhost\r\nanthropic-version: "
      "2023-06-01\r\n\r\n");
  EXPECT_THAT(anth_page, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(BodyOf(anth_page), HasSubstr(R"("has_more":true)"));
  EXPECT_THAT(BodyOf(anth_page), HasSubstr(R"("first_id":"alpha","last_id":"alpha")"));
  EXPECT_THAT(Exchange("GET /v1/models?limit=0 HTTP/1.1\r\nHost: localhost\r\n"
                       "anthropic-version: 2023-06-01\r\n\r\n"),
              StartsWith("HTTP/1.1 400 "));

  // llmp-artifact-id response header on model inference.
  const std::string inf = Exchange(Post(Chat("hello")));
  EXPECT_THAT(inf, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(inf, HasSubstr("llmp-artifact-id: " + m1.artifact_id + "\r\n"));

  // D-041 native discovery document.
  const std::string disc = Exchange("GET /llmp/v1/discovery HTTP/1.1\r\nHost: localhost\r\n\r\n");
  EXPECT_THAT(disc, StartsWith("HTTP/1.1 200 OK\r\n"));
  const std::string disc_body = BodyOf(disc);
  EXPECT_THAT(disc_body, HasSubstr(R"("object":"llmp.discovery")"));
  EXPECT_THAT(disc_body, HasSubstr(R"("api_versions":{"inference":1)"));
  EXPECT_THAT(
      disc_body,
      HasSubstr(
          R"("protocols":["openai","anthropic","ollama_discovery","ollama","llmp","tei","cohere"])"));
  EXPECT_THAT(disc_body, HasSubstr(R"("model_count":2)"));
  for (const char* route : {"GET /healthz", "HEAD /healthz", "GET /readyz", "HEAD /readyz",
                            "POST /llmp/v1/continuations/close"}) {
    EXPECT_THAT(disc_body, HasSubstr(std::format(R"("{}")", route))) << route;
  }

  // Read-only discovery root (Markdown by default; JSON/HTML via Accept or ?format=).
  const std::string root_get = Exchange("GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
  EXPECT_THAT(root_get, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(root_get, HasSubstr("text/markdown"));
  EXPECT_THAT(BodyOf(root_get), HasSubstr("llmpalooza"));
  EXPECT_THAT(BodyOf(root_get), HasSubstr("/llmp/v1/openapi.json"));
  const std::string root_head =
      Exchange("HEAD / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
  EXPECT_THAT(root_head, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(root_head, HasSubstr(std::format("Content-Length: {}\r\n", BodyOf(root_get).size())));
  EXPECT_TRUE(BodyOf(root_head).empty());

  const std::string ver = Exchange("GET /api/version HTTP/1.1\r\nHost: localhost\r\n\r\n");
  EXPECT_THAT(ver, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(BodyOf(ver), HasSubstr(R"({"version":")"));

  const std::string tags = Exchange("GET /api/tags HTTP/1.1\r\nHost: localhost\r\n\r\n");
  EXPECT_THAT(tags, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(BodyOf(tags), HasSubstr(R"("name":"alpha")"));
  EXPECT_THAT(BodyOf(tags), HasSubstr(R"("quantization_level":"Q4_K_M")"));
  EXPECT_THAT(BodyOf(tags), HasSubstr(R"("size":5000000000)"));

  const std::string show_ok = Exchange(PostPath("/api/show", R"({"model":"alpha"})"));
  EXPECT_THAT(show_ok, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(BodyOf(show_ok), HasSubstr(R"("capabilities":["completion","tools","thinking"])"));
  EXPECT_THAT(BodyOf(show_ok), HasSubstr(R"("qwen3.context_length":32768)"));
  EXPECT_THAT(BodyOf(show_ok), Not(HasSubstr("modelfile")));

  const std::string show_404 = Exchange(PostPath("/api/show", R"({"model":"missing"})"));
  EXPECT_THAT(show_404, StartsWith("HTTP/1.1 404 "));
  EXPECT_THAT(BodyOf(show_404), HasSubstr("model 'missing' not found"));
}

// M5-04: Anthropic headers, prompt-too-long wording, and /v1/completions streaming.
TEST_F(ServerTest, AnthropicHeadersAndCompletionsStreaming) {
  const std::string msg_body =
      R"({"model":"alpha","max_tokens":16,"messages":[{"role":"user","content":"hello"}]})";
  // Invalid anthropic-version -> 400 in Anthropic error shape.
  const std::string bad_ver =
      Exchange(PostPath("/v1/messages", msg_body, "anthropic-version: not-a-date\r\n"));
  EXPECT_THAT(bad_ver, StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(BodyOf(bad_ver), HasSubstr(R"("type":"error")"));

  // Invalid empty token in anthropic-beta -> 400.
  const std::string bad_beta = Exchange(PostPath(
      "/v1/messages", msg_body, "anthropic-version: 2023-06-01\r\nanthropic-beta: a,,b\r\n"));
  EXPECT_THAT(bad_beta, StartsWith("HTTP/1.1 400 "));

  // Valid Claude Code headers + ?beta=true query succeed.
  const std::string ok_claude = Exchange(
      PostPath("/v1/messages?beta=true", msg_body,
               "anthropic-version: 2023-06-01\r\n"
               "anthropic-beta: prompt-caching-2024-07-31, interleaved-thinking-2025-05-14\r\n"
               "x-claude-code-request-class: auxiliary\r\n"
               "x-claude-code-context-compacted: true\r\n"
               "x-claude-code-session-id: sess-1\r\n"
               "x-claude-code-agent-id: agent-1\r\n"));
  EXPECT_THAT(ok_claude, StartsWith("HTTP/1.1 200 OK\r\n"));

  // Context exhaustion on /v1/messages includes "prompt is too long".
  Stop();
  api::ModelInfo tight;
  tight.name = "alpha";
  tight.context = 100;
  tight.render_bytes = 32;
  backend_.custom_models = {tight};
  Start({});
  const std::string too_long = Exchange(PostPath(
      "/v1/messages", R"({"model":"alpha","max_tokens":16,"messages":[{"role":"user","content":")" +
                          std::string(64, 'a') + R"("}]})"));
  EXPECT_THAT(too_long, StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(BodyOf(too_long), HasSubstr("prompt is too long"));

  // POST /v1/completions with stream=true streams text_completion chunks + usage + [DONE].
  Stop();
  backend_.custom_models = {api::ModelInfo{.name = "alpha"}};
  Start({});
  const std::string cmpl_stream = Exchange(PostPath(
      "/v1/completions",
      R"({"model":"alpha","prompt":"hello","max_tokens":16,"stream":true,"stream_options":{"include_usage":true}})"));
  EXPECT_THAT(cmpl_stream, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(cmpl_stream, HasSubstr("Content-Type: text/event-stream\r\n"));
  EXPECT_THAT(cmpl_stream, HasSubstr(R"("object":"text_completion")"));
  EXPECT_THAT(cmpl_stream, HasSubstr(R"("finish_reason":"length")"));
  EXPECT_THAT(cmpl_stream, HasSubstr(R"("usage":)"));
  EXPECT_THAT(cmpl_stream, HasSubstr("data: [DONE]\n\n"));
}

// M5-04 / D-050: Fill HTTP intake, parse, server queue, active execution slot,
// and stream output buffer simultaneously, then cancel and verify clean drain.
TEST_F(ServerTest, EveryQueueFullAtOnceDrainsCleanlyOnCancel) {
  Stop();
  api::ServerOptions options;
  options.max_queued = 2;
  options.max_connections = 8;
  options.intake.stream_buffer = std::size_t{64} << 10U;
  options.write_inactivity = std::chrono::milliseconds(500);
  Start(options);

  // 1. Fill the active slot and its output buffer with a slow reader.
  const int active = Open(4096);
  EXPECT_TRUE(llmp::runtime::http::WriteAll(active, Post(Chat("pour", R"(,"stream":true)"))));
  WaitStarted();
  ASSERT_TRUE(WaitFor([&] { return BackendHealth().phase == llmp::runtime::Phase::kPaused; }));

  // 2. Fill the server request queue (max_queued = 2).
  const int q1 = Open();
  const int q2 = Open();
  EXPECT_TRUE(llmp::runtime::http::WriteAll(q1, Post(Chat("q1"))));
  EXPECT_TRUE(llmp::runtime::http::WriteAll(q2, Post(Chat("q2"))));
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // 3. A 3rd queued arrival hits max_queued and receives 429 immediately.
  const std::string overflow = Exchange(Post(Chat("q3")));
  EXPECT_THAT(overflow, StartsWith("HTTP/1.1 429 "));

  // 4. Submit a large body (>= kParseOffThreadBytes) to exercise the off-thread parser too.
  const int large_fd = Open();
  const std::string large_body =
      std::format(R"({{"model":"alpha","messages":[{{"role":"user","content":"{}"}}]}})",
                  std::string(70000, 'z'));
  EXPECT_TRUE(llmp::runtime::http::WriteAll(large_fd, Post(large_body)));

  // 5. Cancel by closing all client sockets simultaneously.
  for (const int fd : {active, q1, q2, large_fd}) {
    (void)::close(fd);
  }
  ASSERT_TRUE(WaitFor([&] { return backend_.cancelled.load(); }));
  // Server remains healthy and drains all memory charges back to zero.
  EXPECT_THAT(Exchange(Post(Chat("recovered"))), HasSubstr("recovered"));
  ASSERT_TRUE(WaitFor([&] { return server_->request_memory().used() == 0; }));
}

// Adversarial review regression tests for M5-04 front-door hardening.
TEST_F(ServerTest, AdversarialFrontDoorHardening) {
  Stop();
  api::ModelInfo injected;
  injected.name = "alpha";
  injected.artifact_id = "bad\r\nX-Injected: pwned";
  backend_.custom_models = {injected};
  api::ServerOptions options;
  options.api_keys = {"sk-secret-1"};
  options.hosts.AddCorsOrigin("*");
  Start(options);

  // 1. /llmp/v1/memory/release and /llmp/v1/ignored-fields require auth when api_keys is set.
  EXPECT_THAT(Exchange("POST /llmp/v1/memory/release HTTP/1.1\r\nHost: localhost\r\n"
                       "Origin: https://evil.example\r\nContent-Length: 0\r\n\r\n"),
              StartsWith("HTTP/1.1 401 "));
  EXPECT_THAT(Exchange("GET /llmp/v1/ignored-fields HTTP/1.1\r\nHost: localhost\r\n"
                       "Origin: https://evil.example\r\n\r\n"),
              StartsWith("HTTP/1.1 401 "));

  // 2. Duplicate Authorization, x-api-key, and Origin headers are rejected.
  EXPECT_THAT(Exchange("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n"
                       "Authorization: Bearer sk-secret-1\r\n"
                       "Authorization: Bearer bogus\r\n\r\n"),
              StartsWith("HTTP/1.1 401 "));
  EXPECT_THAT(Exchange("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n"
                       "x-api-key: sk-secret-1\r\n"
                       "x-api-key: bogus\r\n\r\n"),
              StartsWith("HTTP/1.1 401 "));
  const std::string dup_origin = Exchange(
      "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n"
      "Authorization: Bearer sk-secret-1\r\n"
      "Origin: https://good.example\r\n"
      "Origin: https://evil.example\r\n\r\n");
  EXPECT_THAT(dup_origin, StartsWith("HTTP/1.1 403 "));
  EXPECT_THAT(dup_origin, Not(HasSubstr("Access-Control-Allow-Origin")));

  // 3. Malformed Origin with path does not match wildcard CORS.
  EXPECT_THAT(Exchange("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n"
                       "Authorization: Bearer sk-secret-1\r\n"
                       "Origin: https://evil.example/path\r\n\r\n"),
              StartsWith("HTTP/1.1 403 "));

  // 4. llmp-artifact-id with CRLF is sanitized (never injected into response headers).
  const std::string inf = Exchange(
      PostPath("/v1/chat/completions", Chat("hi"), "Authorization: Bearer sk-secret-1\r\n"));
  EXPECT_THAT(inf, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(inf, Not(HasSubstr("X-Injected:")));
  EXPECT_THAT(inf, Not(HasSubstr("llmp-artifact-id:")));

  // 5. Trailing comma / empty anthropic-beta and impossible anthropic-version dates are rejected.
  const std::string msg_body =
      R"({"model":"alpha","max_tokens":16,"messages":[{"role":"user","content":"hi"}]})";
  EXPECT_THAT(Exchange(PostPath("/v1/messages", msg_body,
                                "Authorization: Bearer sk-secret-1\r\n"
                                "anthropic-version: 2023-13-45\r\n")),
              StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(Exchange(PostPath("/v1/messages", msg_body,
                                "Authorization: Bearer sk-secret-1\r\n"
                                "anthropic-version: 2023-06-01\r\n"
                                "anthropic-beta: prompt-caching-2024-07-31,\r\n")),
              StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(Exchange(PostPath("/v1/messages", msg_body,
                                "Authorization: Bearer sk-secret-1\r\n"
                                "anthropic-version: 2023-06-01\r\n"
                                "anthropic-beta: \r\n")),
              StartsWith("HTTP/1.1 400 "));

  // 6. /v1/completions with stream=true explicitly rejects echo, logprobs, and
  // return_tokens_as_token_ids.
  EXPECT_THAT(Exchange(PostPath("/v1/completions",
                                R"({"model":"alpha","prompt":"hi","stream":true,"echo":true})",
                                "Authorization: Bearer sk-secret-1\r\n")),
              StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(Exchange(PostPath("/v1/completions",
                                R"({"model":"alpha","prompt":"hi","stream":true,"logprobs":1})",
                                "Authorization: Bearer sk-secret-1\r\n")),
              StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(
      Exchange(PostPath(
          "/v1/completions",
          R"({"model":"alpha","prompt":"hi","stream":true,"return_tokens_as_token_ids":true})",
          "Authorization: Bearer sk-secret-1\r\n")),
      StartsWith("HTTP/1.1 400 "));
}

TEST(ResponsesStreamEncoder, PeakLiveSerializationBytesStayWithinAdmittedGrant) {
  constexpr std::uint64_t kGrant = 48U * 1024U;
  const api::StreamIdentity identity{
      .id = "resp_mem_1",
      .model = "alpha",
      .created = 1700000000,
      .principal_scope = "user",
      .session_id = "sess",
  };
  const std::string delta(256, 'a');

  auto append_chunk = [](std::string& dst, std::string_view data) {
    if (data.empty()) return;
    std::array<char, 24> prefix{};
    auto [ptr, ec] =
        std::to_chars(prefix.data(), prefix.data() + prefix.size() - 2, data.size(), 16);
    ASSERT_EQ(ec, std::errc{});
    *ptr++ = '\r';
    *ptr++ = '\n';
    dst.append(prefix.data(), static_cast<std::size_t>(ptr - prefix.data()));
    dst.append(data);
    dst.append("\r\n");
  };

  // 1. ToolCall after 16 x 256B text deltas under a 48 KiB grant.
  {
    const std::size_t heap_base = ::mallinfo2().uordblks;
    api::StreamEncoder encoder(api::StreamRoute::kResponses);
    std::string out;
    auto noop_sink = [](std::string_view) {};
    ASSERT_TRUE(encoder.Start(identity, std::nullopt, noop_sink).has_value());
    for (int i = 0; i < 16; ++i) {
      ASSERT_TRUE(encoder.Text(identity, api::StreamText::kContent, delta, noop_sink).has_value());
    }

    const std::uint64_t retained_before = encoder.RetainedBytes();
    const std::string call_id = std::format("call_{}_0", identity.id);
    const std::string_view tool_name = "f";
    const std::string_view tool_args = "{}";
    const std::uint64_t payload = tool_name.size() + tool_args.size();
    const std::uint64_t id_len = identity.id.size() + identity.model.size() + 32;
    const std::uint64_t wire = 2048 + (payload * 24) + (id_len * 48);
    const auto est = encoder.EstimateToolStartMemory(call_id, tool_name);
    const std::uint64_t needed_out = out.size() + wire + est.output_bytes;
    const std::uint64_t old_cap = needed_out > out.capacity() ? out.capacity() : 0;
    const std::uint64_t tool_retained = (payload * 6) + id_len + 256;
    const std::uint64_t admitted = retained_before + needed_out + est.retained_delta +
                                   tool_retained + est.scratch_bytes + wire + old_cap;
    ASSERT_LE(admitted, kGrant);

    std::uint64_t peak_tracked = retained_before;
    std::uint64_t peak_heap = 0;
    const auto sample = [&](std::uint64_t extra_live) {
      peak_tracked = std::max<std::uint64_t>(peak_tracked,
                                             encoder.RetainedBytes() + out.capacity() + extra_live);
      const std::size_t now = ::mallinfo2().uordblks;
      if (now > heap_base) {
        peak_heap = std::max<std::uint64_t>(peak_heap, now - heap_base);
      }
    };

    out.reserve(static_cast<std::size_t>(needed_out));
    const std::size_t reserved_cap = out.capacity();
    sample(0);
    auto tracked_sink = [&](std::string_view event) {
      sample(event.size());
      append_chunk(out, event);
      sample(event.size());
    };
    ASSERT_TRUE(encoder.ToolStart(identity, call_id, tool_name, tracked_sink).has_value());
    sample(0);
    ASSERT_TRUE(encoder.ToolInput(identity, tool_args, tracked_sink).has_value());
    sample(0);
    ASSERT_TRUE(encoder.ToolEnd(tracked_sink).has_value());
    sample(0);

    EXPECT_EQ(out.capacity(), reserved_cap) << "output buffer reallocated past needed_out";
    EXPECT_LE(out.size(), needed_out);
    EXPECT_LE(peak_tracked, admitted);
    EXPECT_LE(peak_tracked, kGrant);
    EXPECT_LE(peak_heap, admitted);
    EXPECT_LE(peak_heap, kGrant);
    EXPECT_THAT(out, HasSubstr("event: response.output_text.done\n"));
    EXPECT_THAT(out, HasSubstr("event: response.function_call_arguments.done\n"));
  }

  // 2. Direct End() after 16 x 256B text deltas under a 48 KiB grant (with llmp metadata).
  {
    const std::size_t heap_base = ::mallinfo2().uordblks;
    api::StreamEncoder encoder(api::StreamRoute::kResponses);
    std::string out;
    auto noop_sink = [](std::string_view) {};
    ASSERT_TRUE(encoder.Start(identity, std::nullopt, noop_sink).has_value());
    for (int i = 0; i < 16; ++i) {
      ASSERT_TRUE(encoder.Text(identity, api::StreamText::kContent, delta, noop_sink).has_value());
    }

    api::Usage usage;
    usage.prompt_tokens = 12;
    usage.completion_tokens = 16;
    usage.llmp = R"("media_fit":"ok")";

    const std::uint64_t retained_before = encoder.RetainedBytes();
    const auto est = encoder.EstimateEndMemory(identity, usage);
    const std::uint64_t needed_out = out.size() + est.output_bytes;
    const std::uint64_t old_cap = needed_out > out.capacity() ? out.capacity() : 0;
    const std::uint64_t admitted =
        retained_before + needed_out + est.retained_delta + est.scratch_bytes + old_cap;
    ASSERT_LE(admitted, kGrant);

    std::uint64_t peak_tracked = retained_before;
    std::uint64_t peak_heap = 0;
    std::string completed_event_json;
    const auto sample = [&](std::uint64_t extra_live) {
      peak_tracked = std::max<std::uint64_t>(peak_tracked,
                                             encoder.RetainedBytes() + out.capacity() + extra_live);
      const std::size_t now = ::mallinfo2().uordblks;
      if (now > heap_base) {
        peak_heap = std::max<std::uint64_t>(peak_heap, now - heap_base);
      }
    };

    out.reserve(static_cast<std::size_t>(needed_out));
    const std::size_t reserved_cap = out.capacity();
    sample(0);
    auto tracked_sink = [&](std::string_view event) {
      sample(event.size());
      append_chunk(out, event);
      sample(event.size());
      if (event.starts_with("event: response.completed\ndata: ")) {
        const std::size_t prefix = std::string_view("event: response.completed\ndata: ").size();
        completed_event_json = std::string(event.substr(prefix, event.size() - prefix - 2));
      }
    };
    ASSERT_TRUE(
        encoder.End(identity, api::StreamStop::kStop, usage, true, tracked_sink).has_value());
    out.append("0\r\n\r\n");
    sample(0);

    EXPECT_EQ(out.capacity(), reserved_cap) << "output buffer reallocated past needed_out";
    EXPECT_LE(out.size(), needed_out);
    EXPECT_LE(peak_tracked, admitted);
    EXPECT_LE(peak_tracked, kGrant);
    EXPECT_LE(peak_heap, admitted);
    EXPECT_LE(peak_heap, kGrant);

    const auto parsed = json::Parse(completed_event_json);
    ASSERT_TRUE(parsed.has_value()) << parsed.error().ToString();
    const auto resp = parsed->root().find("response");
    ASSERT_TRUE(resp.has_value());
    ASSERT_TRUE(resp->find("llmp").has_value());
    const auto output = resp->find("output");
    ASSERT_TRUE(output.has_value());
    EXPECT_EQ(output->size(), 1U);
  }
}

TEST(ResponsesStreamEncoder, QueuedOutputGrowthAndFinishStayWithinFundedGrant) {
  const api::StreamIdentity identity{
      .id = "resp_0123456789abcdef01234567",
      .model = "alpha",
      .created = 1700000000,
      .principal_scope = "user",
      .session_id = "sess",
  };
  constexpr std::string_view kDelta = "aaaa";

  // Warm glibc's per-thread tcache bins for <= 1 KiB SSE strings before
  // sampling mallinfo2().uordblks; otherwise, when CTest runs this test in
  // isolation, freed temporary strings from Start() and delta 0 stay counted
  // in uordblks as tcache fill rather than live allocations.
  {
    api::StreamEncoder warmup(api::StreamRoute::kResponses);
    auto noop_sink = [](std::string_view) {};
    ASSERT_TRUE(warmup.Start(identity, std::nullopt, noop_sink).has_value());
    ASSERT_TRUE(warmup.Text(identity, api::StreamText::kContent, kDelta, noop_sink).has_value());
    ASSERT_TRUE(warmup.Text(identity, api::StreamText::kContent, kDelta, noop_sink).has_value());
    ASSERT_TRUE(
        warmup.End(identity, api::StreamStop::kStop, api::Usage{}, true, noop_sink).has_value());
  }

  auto run_queued = [&](int queued_deltas, bool finish_after) {
    const std::size_t heap_base = ::mallinfo2().uordblks;
    api::StreamEncoder encoder(api::StreamRoute::kResponses);
    api::server_detail::OutputQueue out;
    auto noop_sink = [](std::string_view) {};
    ASSERT_TRUE(encoder.Start(identity, std::nullopt, noop_sink).has_value());

    // Queue `queued_deltas` four-byte deltas as HTTP chunks in OutputQueue,
    // funding each step the same way Server::Stream::EmitLocked does.
    for (int i = 0; i < queued_deltas; ++i) {
      const auto est = encoder.EstimateTextMemory(api::StreamText::kContent, kDelta);
      ASSERT_GT(est.output_bytes, 0U);
      const std::uint64_t out_growth = out.GrowthBytes(est.output_bytes);
      const std::uint64_t admitted = encoder.RetainedBytes() + out.capacity() + out_growth +
                                     est.retained_delta + est.scratch_bytes;

      std::uint64_t peak_tracked = encoder.RetainedBytes() + out.capacity();
      std::uint64_t peak_heap = 0;
      const auto sample = [&](std::uint64_t extra_live) {
        peak_tracked = std::max<std::uint64_t>(
            peak_tracked, encoder.RetainedBytes() + out.capacity() + extra_live);
        const std::size_t now = ::mallinfo2().uordblks;
        if (now > heap_base) {
          peak_heap = std::max<std::uint64_t>(peak_heap, now - heap_base);
        }
      };

      out.ReserveNext(static_cast<std::size_t>(est.output_bytes));
      const std::size_t cap_after_reserve = out.capacity();
      sample(0);
      auto tracked_sink = [&](std::string_view event) {
        sample(event.size());
        out.AppendChunked(event);
        sample(event.size());
      };
      ASSERT_TRUE(
          encoder.Text(identity, api::StreamText::kContent, kDelta, tracked_sink).has_value());
      sample(0);
      ASSERT_EQ(out.capacity(), cap_after_reserve)
          << "delta " << i << " reallocated past ReserveNext";
      ASSERT_LE(peak_tracked, admitted) << "delta " << i << " exceeded tracked grant";
      ASSERT_LE(peak_heap, admitted) << "delta " << i << " exceeded heap grant";
    }

    const std::size_t queued_bytes_before = out.size();
    const std::size_t queued_cap_before = out.capacity();
    ASSERT_GT(queued_bytes_before, 25000U);

    if (!finish_after) {
      // (a) Append deltas until at least one forces a new chunk allocation
      // while >30 KiB is already queued, verifying no 2x doubling spike.
      bool grew_chunk = false;
      for (int extra = 0; extra < 32; ++extra) {
        const auto est = encoder.EstimateTextMemory(api::StreamText::kContent, kDelta);
        ASSERT_GT(est.output_bytes, 0U);
        const std::uint64_t out_growth = out.GrowthBytes(est.output_bytes);
        const std::uint64_t cap_before = out.capacity();
        const std::uint64_t admitted = encoder.RetainedBytes() + cap_before + out_growth +
                                       est.retained_delta + est.scratch_bytes;

        std::uint64_t peak_tracked = encoder.RetainedBytes() + cap_before;
        std::uint64_t peak_heap = 0;
        const auto sample = [&](std::uint64_t extra_live) {
          peak_tracked = std::max<std::uint64_t>(
              peak_tracked, encoder.RetainedBytes() + out.capacity() + extra_live);
          const std::size_t now = ::mallinfo2().uordblks;
          if (now > heap_base) {
            peak_heap = std::max<std::uint64_t>(peak_heap, now - heap_base);
          }
        };

        out.ReserveNext(static_cast<std::size_t>(est.output_bytes));
        const std::size_t cap_after_reserve = out.capacity();
        if (out_growth > 0) {
          grew_chunk = true;
          EXPECT_EQ(cap_after_reserve - cap_before, out_growth);
          EXPECT_LT(cap_after_reserve, cap_before * 2U)
              << "queued output must grow by one chunk, not double";
        }
        sample(0);
        auto tracked_sink = [&](std::string_view event) {
          sample(event.size());
          out.AppendChunked(event);
          sample(event.size());
        };
        ASSERT_TRUE(
            encoder.Text(identity, api::StreamText::kContent, kDelta, tracked_sink).has_value());
        sample(0);
        EXPECT_EQ(out.capacity(), cap_after_reserve);
        EXPECT_LE(peak_tracked, admitted);
        EXPECT_LE(peak_heap, admitted);
        if (grew_chunk) break;
      }
      EXPECT_TRUE(grew_chunk);
    } else {
      // (b) Finish the stream while 130 deltas are still queued.
      api::Usage usage;
      usage.prompt_tokens = 12;
      usage.completion_tokens = static_cast<std::uint32_t>(queued_deltas);

      const auto est = encoder.EstimateEndMemory(identity, usage);
      const std::uint64_t out_growth = out.GrowthBytes(est.output_bytes);
      const std::uint64_t admitted = encoder.RetainedBytes() + queued_cap_before + out_growth +
                                     est.retained_delta + est.scratch_bytes;

      std::uint64_t peak_tracked = encoder.RetainedBytes() + queued_cap_before;
      std::uint64_t peak_heap = 0;
      const std::size_t heap_before_finish = ::mallinfo2().uordblks;
      const auto sample = [&](std::uint64_t extra_live) {
        peak_tracked = std::max<std::uint64_t>(
            peak_tracked, encoder.RetainedBytes() + out.capacity() + extra_live);
        const std::size_t now = ::mallinfo2().uordblks;
        if (now > heap_base) {
          peak_heap = std::max<std::uint64_t>(peak_heap, now - heap_base);
        }
      };

      out.ReserveNext(static_cast<std::size_t>(est.output_bytes));
      const std::size_t heap_after_reserve = ::mallinfo2().uordblks;
      const std::size_t cap_after_reserve = out.capacity();
      EXPECT_LT(cap_after_reserve, queued_cap_before * 2U)
          << "finish must not double already-queued output";
      if (heap_after_reserve > heap_before_finish) {
        EXPECT_LE(heap_after_reserve - heap_before_finish, out_growth)
            << "ReserveNext must allocate only the new chunk, never old+new";
      }
      sample(0);
      auto tracked_sink = [&](std::string_view event) {
        sample(event.size());
        out.AppendChunked(event);
        sample(event.size());
      };
      ASSERT_TRUE(
          encoder.End(identity, api::StreamStop::kStop, usage, true, tracked_sink).has_value());
      const std::size_t heap_after_end = ::mallinfo2().uordblks;
      out.Append("0\r\n\r\n");
      sample(0);

      EXPECT_EQ(out.capacity(), cap_after_reserve) << "finish output reallocated past ReserveNext";
      EXPECT_EQ(encoder.RetainedBytes(), 0U);
      EXPECT_LE(peak_tracked, admitted);
      // glibc's mallinfo2().uordblks counts freed <=1 KiB buffers retained in
      // per-thread tcache bins. Since encoder.RetainedBytes() == 0 and out did
      // not grow after ReserveNext, any excess in heap_after_end over
      // heap_after_reserve is freed tcache memory, not live allocations.
      const std::uint64_t tcache_freed =
          heap_after_end > heap_after_reserve ? heap_after_end - heap_after_reserve : 0;
      const std::uint64_t live_peak_heap = peak_heap > tcache_freed ? peak_heap - tcache_freed : 0;
      EXPECT_LE(live_peak_heap, admitted);

      const std::string wire = out.Flatten();
      EXPECT_THAT(wire, HasSubstr("event: response.completed\n"));
      EXPECT_TRUE(wire.ends_with("0\r\n\r\n"));
    }

    // Drain chunk-by-chunk as Server::Flush does and verify clean emptiness.
    std::size_t drained = 0;
    while (!out.empty()) {
      ASSERT_FALSE(out.front().empty());
      drained += out.front().size();
      out.PopFront();
    }
    EXPECT_GT(drained, queued_bytes_before);
    EXPECT_EQ(out.size(), 0U);
    EXPECT_EQ(out.capacity(), 0U);
  };

  // Exact round-4 scenarios:
  // 1) Finish after 130 four-byte "aaaa" deltas queued.
  run_queued(/*queued_deltas=*/130, /*finish_after=*/true);
  // 2) Append more deltas (forcing chunk growth) after 150 four-byte "aaaa" deltas queued.
  run_queued(/*queued_deltas=*/150, /*finish_after=*/false);
}

// ------------------------------------------------- continuation release (D-148)

namespace {

class ReleaseWireTest : public ServerTest {
 protected:
  void SetUp() override {}  // each test starts its server with the release machine

  void StartRetained(const api::ServerOptions& options = {}) {
    backend_.retention = std::make_unique<FakeRetention>();
    Start(options);
  }
  // On the cooperative path, chats admitted as the node's backend admits
  // them: from the record their arrival made (M6 B2b).
  void StartQueued(const api::ServerOptions& options = {}) {
    Stop();
    backend_.retention = std::make_unique<FakeRetention>();
    cooperative_ = std::make_unique<FakeCooperative>();
    cooperative_->serial_calls = &backend_.chat_calls;
    cooperative_->retention = backend_.retention.get();
    backend_.cooperative_backend = cooperative_.get();
    Start(options);
  }
  // Holds the driver inside a unit of a running request "x1" until
  // Release; requests sent meanwhile wait queued.
  int HoldDriver() {
    cooperative_->pause_units.store(true);
    cooperative_->release.store(false);
    const int fd = Connect(Post(Turns({"x1"})));
    EXPECT_TRUE(WaitFor([&] { return cooperative_->advances.load() > 0; }));
    return fd;
  }
  // Sends `bytes` and gives the I/O thread time to queue it.
  int Queue(std::string_view bytes) const {
    const int fd = Connect(bytes);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    return fd;
  }
  // Whether a lookup of the conversation's next turn continues a published
  // entry of it (another conversation's shared first token is no match).
  bool Continues(std::initializer_list<std::string_view> texts) {
    const rt::RetentionLookup lookup = Look(texts);
    return lookup.hit.has_value() && lookup.hit->continues;
  }
  std::size_t PublishedCount() {
    const std::scoped_lock lock(backend_.retention->mutex);
    return backend_.retention->published.size();
  }
  std::string Read(int fd) const {
    std::string pending;
    std::string response = ReadResponse(fd, pending);
    (void)::close(fd);
    return response;
  }

  // The value of a response head's header `name` (lowercase as sent), or "".
  static std::string HeaderOf(const std::string& response, std::string_view name) {
    const std::string head = response.substr(0, response.find("\r\n\r\n"));
    const std::string key = std::format("\r\n{}: ", name);
    const std::size_t at = head.find(key);
    if (at == std::string::npos) return {};
    const std::size_t from = at + key.size();
    return head.substr(from, head.find("\r\n", from) - from);
  }

  // A conversation's chat body: user and assistant turns, alternating.
  static std::string Turns(std::initializer_list<std::string_view> texts,
                           std::string_view fields = "") {
    std::string messages;
    bool user = true;
    for (const std::string_view text : texts) {
      if (!messages.empty()) messages += ',';
      messages +=
          std::format(R"({{"role":"{}","content":"{}"}})", user ? "user" : "assistant", text);
      user = !user;
    }
    return std::format(R"({{"model":"alpha","messages":[{}]{}}})", messages, fields);
  }

  // The tokens the fake renders for `texts` (FakeRetention::Tokens), with
  // the reply the turn ended with when `replied`.
  static std::vector<std::int32_t> TokensOf(std::initializer_list<std::string_view> texts,
                                            bool replied) {
    std::vector<std::int32_t> tokens;
    bool user = true;
    for (const std::string_view text : texts) {
      tokens.push_back(user ? 1000 : 1001);
      for (const char ch : text) tokens.push_back(static_cast<unsigned char>(ch));
      user = !user;
    }
    if (replied) {
      tokens.insert(tokens.end(), {1001, std::int32_t{'o'}, std::int32_t{'k'}});
    }
    return tokens;
  }

  static std::string Close(std::string_view handle, std::string_view extra = "") {
    return PostPath("/llmp/v1/continuations/close", std::format(R"({{"handle":"{}"}})", handle),
                    extra);
  }

  // A lookup of the conversation's next turn: `texts`, the reply, more.
  rt::RetentionLookup Look(std::initializer_list<std::string_view> texts,
                           std::string_view scope = {}) {
    std::vector<std::int32_t> tokens = TokensOf(texts, true);
    tokens.push_back(1000);
    tokens.push_back('z');
    return backend_.retention->Look(tokens, scope);
  }
  // Whether the conversation's published entry is held: its claim keeps
  // its block from eviction.
  void ExpectReleasedButResident(rt::EntryId entry) {
    const cat::ExtentView block = backend_.retention->Block(entry);
    EXPECT_EQ(block.state, cat::ExtentState::kResident);  // release is not eviction (D-007)
    EXPECT_EQ(block.claims, 0U);
    EXPECT_TRUE(backend_.retention->Reclaimable(entry));  // eligible for reclaim now
  }
  void ExpectHeld(rt::EntryId entry) {
    const cat::ExtentView block = backend_.retention->Block(entry);
    EXPECT_EQ(block.state, cat::ExtentState::kResident);
    EXPECT_EQ(block.claims, 1U);
    EXPECT_FALSE(backend_.retention->Reclaimable(entry));
  }
  rt::EntryId Published(std::size_t i) {
    const std::scoped_lock lock(backend_.retention->mutex);
    return backend_.retention->published.at(i);
  }
};

bool IsHandle(const std::string& handle) {
  return handle.size() == 48 && std::ranges::all_of(handle, [](char ch) {
           return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f');
         });
}

}  // namespace

// The management API's node queries (M6 D1) reach the driver between
// units and come back: a priority (a model's request class ceiling) is the
// driver's to apply, null the configuration's again; the rest are the
// backend's, told the ceilings in force.
TEST_F(ServerTest, NodeQueriesAreAnsweredByTheDriverAndAPrioritySetsTheCeiling) {
  Stop();
  api::ServerOptions options;
  options.background_models = {"alpha"};
  Start(options);
  auto status = server_->AskNode("status", "");
  ASSERT_TRUE(status) << status.error().message;
  EXPECT_THAT(*status, HasSubstr(R"("query":"status")"));
  EXPECT_THAT(*status, HasSubstr(R"("alpha":"background/background")"));
  auto set = server_->AskNode("priority", R"({"model":"alpha","max_request_class":"interactive"})");
  ASSERT_TRUE(set) << set.error().message;
  EXPECT_EQ(*set,
            "{\"model\":\"alpha\",\"max_request_class\":\"interactive\","
            "\"configured_max_request_class\":\"background\"}\n");
  status = server_->AskNode("what-if", R"({"model":"alpha"})");
  ASSERT_TRUE(status);
  EXPECT_THAT(*status, HasSubstr(R"("alpha":"interactive/background")"));
  EXPECT_THAT(*status, HasSubstr(R"("body":"17")"));
  set = server_->AskNode("priority", R"({"model":"image","max_request_class":"background"})");
  ASSERT_TRUE(set);
  set = server_->AskNode("priority", R"({"model":"alpha","max_request_class":null})");
  ASSERT_TRUE(set);
  status = server_->AskNode("status", "");
  ASSERT_TRUE(status);
  EXPECT_THAT(*status, HasSubstr(R"("alpha":"background/background")"));
  EXPECT_THAT(*status, HasSubstr(R"("image":"background/interactive")"));
  // Refusals: no such model, a bad ceiling, an unknown or missing field.
  const auto refused = [&](std::string_view body) {
    auto r = server_->AskNode("priority", body);
    return r ? 200 : r.error().status;
  };
  EXPECT_EQ(refused(R"({"model":"nobody","max_request_class":null})"), 404);
  EXPECT_EQ(refused(R"({"model":"alpha","max_request_class":"urgent"})"), 400);
  EXPECT_EQ(refused(R"({"model":"alpha","max_request_class":null,"x":1})"), 400);
  EXPECT_EQ(refused(R"({"model":"alpha"})"), 400);
  EXPECT_EQ(refused("[]"), 400);
  // Once the runtime stops (or its node queries close), a query is
  // refused, never left waiting.
  server_->CloseNodeQueries();
  auto closed = server_->AskNode("status", "");
  ASSERT_FALSE(closed);
  EXPECT_EQ(closed.error().status, 503);
  Stop();
  auto late = server_->AskNode("status", "");
  ASSERT_FALSE(late);
  EXPECT_EQ(late.error().status, 503);
}

// No time cap (D-102): queries asked while a unit holds the driver wait
// for its end, then are answered in order, each seeing the ones before it
// (a status behind a priority in the same batch reports the new ceiling).
TEST_F(ServerTest, NodeQueriesWaitForTheUnitAndAnswerInOrder) {
  Stop();
  backend_.release.store(false);
  api::ServerOptions options;
  options.background_models = {"alpha"};
  Start(options);
  const int hung = Connect(Post(Chat("hang")));
  WaitStarted();
  std::expected<std::string, api::Error> set = std::unexpected(api::Error{});
  std::expected<std::string, api::Error> status = std::unexpected(api::Error{});
  std::thread first([&] {
    set = server_->AskNode("priority", R"({"model":"alpha","max_request_class":"interactive"})");
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  std::thread second([&] { status = server_->AskNode("status", ""); });
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  backend_.release.store(true);
  first.join();
  second.join();
  ASSERT_TRUE(set) << set.error().message;
  ASSERT_TRUE(status) << status.error().message;
  EXPECT_THAT(*status, HasSubstr(R"("alpha":"interactive/background")"));
  std::string response;
  EXPECT_THAT(ReadResponse(hung, response), StartsWith("HTTP/1.1 200 OK"));
  (void)::close(hung);
}

// With stall_fails, a stall refuses the node queries waiting (503, as the
// requests queued) and never runs a refused mutation; while the backend is
// unhealthy a new query is refused at once.
TEST_F(ServerTest, AStallRefusesWaitingNodeQueriesAndNeverRunsThem) {
  Stop();
  backend_.release.store(false);
  api::ServerOptions options;
  options.stall = std::chrono::milliseconds(500);
  options.stall_fails = true;
  options.background_models = {"alpha"};
  Start(options);
  const int hung = Connect(Post(Chat("hang")));
  WaitStarted();
  auto set = server_->AskNode("priority", R"({"model":"alpha","max_request_class":"interactive"})");
  ASSERT_FALSE(set);
  EXPECT_EQ(set.error().status, 503);
  EXPECT_FALSE(BackendHealth().healthy);
  auto status = server_->AskNode("status", "");
  ASSERT_FALSE(status);
  EXPECT_EQ(status.error().status, 503);
  backend_.release.store(true);
  ASSERT_TRUE(WaitFor([&] { return BackendHealth().healthy; }));
  status = server_->AskNode("status", "");
  ASSERT_TRUE(status) << status.error().message;
  EXPECT_THAT(*status, HasSubstr(R"("alpha":"background/background")"));  // never applied
  std::string response;
  (void)ReadResponse(hung, response);
  (void)::close(hung);
  Stop();
}

// Explicit warm jobs (M6 W2, D-041): the idle driver steps a ready job
// back to back; a request is taken before the next step (it waits at most
// for the one under way, and the job is told it yielded); no step runs while
// a request is open, however long it runs; the steps resume once it is
// answered.
TEST_F(ServerTest, WarmStepsRunOnlyWhileIdleAndYieldToRequests) {
  backend_.warm_steps.store(1000000);
  ASSERT_TRUE(WaitFor([&] { return backend_.warm_ran.load() >= 3; }));
  EXPECT_THAT(Exchange(Post(Chat("Hello world"))), StartsWith("HTTP/1.1 200 OK"));
  EXPECT_GE(backend_.warm_yields.load(), 1);
  const int hung = Connect(Post(Chat("hang")));
  WaitStarted();
  const int before = backend_.warm_ran.load();
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_EQ(backend_.warm_ran.load(), before) << "a step ran while a request was open";
  backend_.release.store(true);
  std::string response;
  EXPECT_THAT(ReadResponse(hung, response), StartsWith("HTTP/1.1 200 OK"));
  (void)::close(hung);
  ASSERT_TRUE(WaitFor([&] { return backend_.warm_ran.load() >= before + 3; }));
  EXPECT_FALSE(backend_.warm_beside_request.load());
  backend_.warm_steps.store(0);
  // Its routes are the backend's (Diagnose).
  auto listed = server_->AskNode("warm-jobs", "");
  ASSERT_TRUE(listed) << listed.error().message;
  EXPECT_THAT(*listed, HasSubstr(R"("query":"warm-jobs")"));
}

// A warm step that leaves the backend unhealthy (its read hung past the
// drain, a fatal device error) ends Run with the backend's failure, as a
// request's does, though the driver is idle and no request ever comes.
TEST_F(ServerTest, AWarmStepThatFailsTheBackendEndsRun) {
  backend_.warm_fails.store(true);
  backend_.warm_steps.store(1000000);
  ASSERT_TRUE(WaitFor([&] { return returned_.load(); })) << "Run kept going on a failed backend";
  EXPECT_EQ(backend_.warm_ran.load(), 1);
  ASSERT_FALSE(result_.has_value());
  EXPECT_EQ(result_.error(), FakeBackend::warm_failure);
}

// Unmodified clients: a backend that issues no handle sends no header.
TEST_F(ServerTest, NoContinuationHeaderWithoutAHandle) {
  const std::string response = Exchange(Post(Chat("Hello world")));
  EXPECT_THAT(response, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(response, Not(HasSubstr("llmp-continuation")));
}

// The handle is returned in `llmp-continuation` on JSON (with the outcome)
// and SSE (at admission) alike; a later turn of the lineage gets the same
// handle, another conversation another.
TEST_F(ReleaseWireTest, TheHandleRoundTripsOnJsonAndStreams) {
  StartRetained();
  const std::string first = Exchange(Post(Turns({"a1"})));
  EXPECT_THAT(first, StartsWith("HTTP/1.1 200 OK\r\n"));
  const std::string handle = HeaderOf(first, "llmp-continuation");
  EXPECT_TRUE(IsHandle(handle)) << first;
  const std::string next = Exchange(Post(Turns({"a1", "ok", "a2"}, R"(,"stream":true)")));
  EXPECT_THAT(next, HasSubstr("Content-Type: text/event-stream\r\n"));
  EXPECT_EQ(HeaderOf(next, "llmp-continuation"), handle);
  const std::string other = HeaderOf(Exchange(Post(Turns({"b1"}))), "llmp-continuation");
  EXPECT_TRUE(IsHandle(other));
  EXPECT_NE(other, handle);
  // The same conversation under another API key is another lineage.
  const std::string keyed =
      HeaderOf(Exchange(Post(Turns({"a1"}), "Authorization: Bearer k2\r\n")), "llmp-continuation");
  EXPECT_TRUE(IsHandle(keyed));
  EXPECT_NE(keyed, handle);
}

// Close releases the lineage's entries (a later lookup misses as
// "released") and makes their state eligible for reclaim without evicting
// it; a repeated close answers alike. The next turn starts a new lineage.
TEST_F(ReleaseWireTest, CloseReleasesWithoutEvicting) {
  StartRetained();
  const std::string handle = HeaderOf(Exchange(Post(Turns({"a1"}))), "llmp-continuation");
  ASSERT_TRUE(IsHandle(handle));
  ASSERT_TRUE(Look({"a1"}).hit.has_value());
  const rt::EntryId entry = Published(0);
  ExpectHeld(entry);

  const std::string closed = Exchange(Close(handle));
  EXPECT_THAT(closed, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(BodyOf(closed), R"({"status":"ok"})");
  EXPECT_EQ(backend_.closes.load(), 1U);
  const rt::RetentionLookup after = Look({"a1"});
  EXPECT_FALSE(after.hit.has_value());
  EXPECT_EQ(after.reason, rt::MissReason::kReleased);
  ExpectReleasedButResident(entry);

  EXPECT_EQ(BodyOf(Exchange(Close(handle))), R"({"status":"ok"})");  // idempotent
  const std::string again =
      HeaderOf(Exchange(Post(Turns({"a1", "ok", "a2"}))), "llmp-continuation");
  EXPECT_TRUE(IsHandle(again));
  EXPECT_NE(again, handle);
}

// Forged, malformed, unknown and foreign handles get the same answer and
// change nothing; a malformed body or method is refused before any work.
TEST_F(ReleaseWireTest, ForgedUnknownAndForeignHandlesChangeNothing) {
  StartRetained();
  const std::string key1 = "Authorization: Bearer k1\r\n";
  const std::string handle = HeaderOf(Exchange(Post(Turns({"a1"}), key1)), "llmp-continuation");
  ASSERT_TRUE(IsHandle(handle));
  const std::string scope = api::PrincipalScopeForApiKey("k1");
  std::string forged = handle;
  forged[0] = forged[0] == '0' ? '1' : '0';
  for (const std::string& attempt : {forged, std::string("zz"), std::string(), std::string(48, 'f'),
                                     std::string(4000 - 20, 'a')}) {
    const std::string answer = Exchange(Close(attempt, key1));
    EXPECT_THAT(answer, StartsWith("HTTP/1.1 200 OK\r\n")) << attempt;
    EXPECT_EQ(BodyOf(answer), R"({"status":"ok"})");
  }
  // The right handle under another key (scope), or none.
  EXPECT_EQ(BodyOf(Exchange(Close(handle, "Authorization: Bearer k2\r\n"))), R"({"status":"ok"})");
  EXPECT_EQ(BodyOf(Exchange(Close(handle))), R"({"status":"ok"})");
  EXPECT_TRUE(Look({"a1"}, scope).hit.has_value());
  ExpectHeld(Published(0));

  EXPECT_THAT(Exchange(PostPath("/llmp/v1/continuations/close", R"({"handle":7})")),
              StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(Exchange(PostPath("/llmp/v1/continuations/close", "[]")),
              StartsWith("HTTP/1.1 400 "));
  const std::string body = std::format(R"({{"handle":"{}"}})", handle);
  EXPECT_THAT(Exchange(std::format("POST /llmp/v1/continuations/close HTTP/1.1\r\nHost: "
                                   "127.0.0.1\r\nContent-Type: text/plain\r\nContent-Length: "
                                   "{}\r\n\r\n{}",
                                   body.size(), body)),
              StartsWith("HTTP/1.1 415 "));
  EXPECT_THAT(Exchange("GET /llmp/v1/continuations/close HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"),
              AllOf(StartsWith("HTTP/1.1 405 "), HasSubstr("Allow: POST\r\n")));
  EXPECT_THAT(Exchange(Close(std::string(5000, 'a'))), StartsWith("HTTP/1.1 413 "));
  EXPECT_TRUE(Look({"a1"}, scope).hit.has_value());
}

// With [client] API keys, a close needs one like every inference route, and
// it closes only what that key's requests were issued.
TEST_F(ReleaseWireTest, CloseFollowsTheApiKeys) {
  api::ServerOptions options;
  options.api_keys = {"k1", "k2"};
  StartRetained(options);
  const std::string key1 = "Authorization: Bearer k1\r\n";
  const std::string handle = HeaderOf(Exchange(Post(Turns({"a1"}), key1)), "llmp-continuation");
  ASSERT_TRUE(IsHandle(handle));
  EXPECT_THAT(Exchange(Close(handle)), StartsWith("HTTP/1.1 401 "));
  EXPECT_THAT(Exchange(Close(handle, "Authorization: Bearer nope\r\n")),
              StartsWith("HTTP/1.1 401 "));
  EXPECT_EQ(BodyOf(Exchange(Close(handle, "x-api-key: k2\r\n"))), R"({"status":"ok"})");
  const std::string scope = api::PrincipalScopeForApiKey("k1");
  EXPECT_TRUE(Look({"a1"}, scope).hit.has_value());
  EXPECT_EQ(BodyOf(Exchange(Close(handle, "x-api-key: k1\r\n"))), R"({"status":"ok"})");
  EXPECT_EQ(Look({"a1"}, scope).reason, rt::MissReason::kReleased);
  ExpectReleasedButResident(Published(0));
}

// Claude Code's compaction signal releases the continuations of its
// session (and agent: an absent agent matches only absent) within the
// caller's scope, and leaves other sessions' and agents' alone.
TEST_F(ReleaseWireTest, ContextCompactedReleasesThatSessionsContinuations) {
  StartRetained();
  const std::string s1 = "x-claude-code-session-id: s1\r\n";
  ASSERT_TRUE(IsHandle(HeaderOf(Exchange(Post(Turns({"a1"}), s1)), "llmp-continuation")));
  ASSERT_TRUE(IsHandle(HeaderOf(Exchange(Post(Turns({"b1"}), "x-claude-code-session-id: s2\r\n")),
                                "llmp-continuation")));
  ASSERT_TRUE(
      IsHandle(HeaderOf(Exchange(Post(Turns({"c1"}), s1 + "x-claude-code-agent-id: agent-7\r\n")),
                        "llmp-continuation")));
  const std::string compacted =
      Exchange(Post(Turns({"summary"}), s1 + "x-claude-code-context-compacted: true\r\n"));
  EXPECT_THAT(compacted, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_TRUE(IsHandle(HeaderOf(compacted, "llmp-continuation")));  // it starts afresh
  EXPECT_EQ(Look({"a1"}).reason, rt::MissReason::kReleased);
  ExpectReleasedButResident(Published(0));
  EXPECT_TRUE(Look({"b1"}).hit.has_value());
  ExpectHeld(Published(1));
  EXPECT_TRUE(Look({"c1"}).hit.has_value());
  ExpectHeld(Published(2));
  EXPECT_TRUE(Look({"summary"}).hit.has_value());
}

// `llmp-retain: none` (and Claude Code's auxiliary class) keeps nothing of
// its own; `final` keeps nothing and releases the tip it continued. Neither
// is issued a handle. Any other value, or the header twice, is a 400.
TEST_F(ReleaseWireTest, RetainHeaderAndAuxiliaryRequests) {
  StartRetained();
  const std::string none = Exchange(Post(Turns({"n1"}), "llmp-retain: none\r\n"));
  EXPECT_THAT(none, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(HeaderOf(none, "llmp-continuation"), "");
  EXPECT_FALSE(Look({"n1"}).hit.has_value());
  const std::string aux =
      Exchange(Post(Turns({"x1"}), "x-claude-code-request-class: auxiliary\r\n"));
  EXPECT_EQ(HeaderOf(aux, "llmp-continuation"), "");
  EXPECT_FALSE(Look({"x1"}).hit.has_value());
  // `llmp-request-class: interactive` changes its class, not its retention:
  // it keeps auxiliary's no-retain default.
  const std::string promoted = Exchange(Post(Turns({"i1"}),
                                             "x-claude-code-request-class: auxiliary\r\n"
                                             "llmp-request-class: interactive\r\n"));
  EXPECT_THAT(promoted, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(HeaderOf(promoted, "llmp-continuation"), "");
  EXPECT_FALSE(Look({"i1"}).hit.has_value());

  ASSERT_TRUE(IsHandle(HeaderOf(Exchange(Post(Turns({"a1"}))), "llmp-continuation")));
  const std::string last = Exchange(Post(Turns({"a1", "ok", "a2"}), "llmp-retain: final\r\n"));
  EXPECT_THAT(last, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(HeaderOf(last, "llmp-continuation"), "");
  EXPECT_EQ(Look({"a1"}).reason, rt::MissReason::kReleased);
  ExpectReleasedButResident(Published(0));
  EXPECT_FALSE(Look({"a1", "ok", "a2"}).hit.has_value());

  for (const std::string_view bad :
       {"llmp-retain: forever\r\n", "llmp-retain: final\r\nllmp-retain: final\r\n"}) {
    const std::string refused = Exchange(Post(Turns({"q"}), bad));
    EXPECT_THAT(refused, StartsWith("HTTP/1.1 400 ")) << bad;
    EXPECT_THAT(BodyOf(refused), HasSubstr("invalid_header"));
  }
  // `llmp-request-class` sets the scheduling class alone: a background
  // request keeps its continuation (D-042).
  EXPECT_TRUE(IsHandle(HeaderOf(Exchange(Post(Turns({"g1"}), "llmp-request-class: background\r\n")),
                                "llmp-continuation")));
}

// M6 B2b: a close covers the turns of its conversation still queued when
// it arrived, here waiting for a request slot behind a running request, on
// every chat-shaped route: each is admitted from the record its arrival
// made, gets no handle and publishes nothing; the close is answered between
// units. A turn queued the same way but not covered keeps its lineage's
// handle.
TEST_F(ReleaseWireTest, ACloseCoversTurnsQueuedForASlot) {
  StartQueued();
  cooperative_->capacity.store(1);  // one request slot: the rest wait for it
  const std::string handle = HeaderOf(Exchange(Post(Turns({"a1"}))), "llmp-continuation");
  ASSERT_TRUE(IsHandle(handle));
  const std::string other = HeaderOf(Exchange(Post(Turns({"b1"}))), "llmp-continuation");
  ASSERT_TRUE(IsHandle(other));

  const int running = HoldDriver();
  const int chat = Queue(Post(Turns({"a1", "ok", "a2"}, R"(,"stream":true)")));
  const int messages = Queue(
      PostMessages(R"({"model":"alpha","max_tokens":4,"messages":[{"role":"user","content":"a1"},)"
                   R"({"role":"assistant","content":"ok"},{"role":"user","content":"a3"}]})"));
  const int responses = Queue(PostPath(
      "/v1/responses", R"({"model":"alpha","input":[{"role":"user","content":"a1"},)"
                       R"({"role":"assistant","content":"ok"},{"role":"user","content":"a4"}]})"));
  const int gemini = Queue(PostPath(
      "/v1beta/models/alpha:generateContent",
      R"({"contents":[{"role":"user","parts":[{"text":"a1"}]},)"
      R"({"role":"model","parts":[{"text":"ok"}]},{"role":"user","parts":[{"text":"a5"}]}]})"));
  const int kept = Queue(Post(Turns({"b1", "ok", "b2"})));
  const int close = Queue(Close(handle));
  cooperative_->release.store(true);

  EXPECT_EQ(BodyOf(Read(close)), R"({"status":"ok"})");
  EXPECT_THAT(Read(running), StartsWith("HTTP/1.1 200 OK\r\n"));
  for (const int fd : {chat, messages, responses, gemini}) {
    const std::string response = Read(fd);
    EXPECT_THAT(response, StartsWith("HTTP/1.1 200 OK\r\n"));
    EXPECT_EQ(HeaderOf(response, "llmp-continuation"), "") << "a covered queued turn";
  }
  EXPECT_EQ(HeaderOf(Read(kept), "llmp-continuation"), other) << "its lineage's handle";
  // Applied in arrival order: the six queued requests, then the close.
  const std::vector<std::string> events = backend_.retention->Events();
  ASSERT_GE(events.size(), 7U);
  EXPECT_EQ(std::vector<std::string>(events.end() - 7, events.end()),
            (std::vector<std::string>{"arrive", "arrive", "arrive", "arrive", "arrive", "arrive",
                                      "close"}));
  EXPECT_EQ(Look({"a1"}).reason, rt::MissReason::kReleased);
  EXPECT_FALSE(Continues({"a1", "ok", "a2"})) << "nothing recreated the conversation";
  EXPECT_FALSE(Continues({"a1", "ok", "a3"}));
  EXPECT_FALSE(Continues({"a1", "ok", "a4"}));
  EXPECT_FALSE(Continues({"a1", "ok", "a5"}));
  EXPECT_TRUE(Continues({"b1", "ok", "b2"}));
  EXPECT_EQ(PublishedCount(), 4U) << "a1, b1, x1 and b2 only";
  ExpectReleasedButResident(Published(0));
  {
    const std::scoped_lock lock(backend_.retention->mutex);
    EXPECT_EQ(backend_.retention->from_arrival, 8U) << "every turn admitted from its arrival";
  }
  EXPECT_EQ(backend_.retention->Tracked(), 0U);
}

// A close covers a turn queued for another model's turn to end (a swap)
// the same way; a request that arrives after the close is a new
// conversation.
TEST_F(ReleaseWireTest, ACloseCoversATurnQueuedForASwap) {
  StartQueued();
  cooperative_->second_model.store(true);
  const auto tiny = [](std::initializer_list<std::string_view> texts) {
    std::string body = Turns(texts);
    body.replace(body.find("alpha"), 5, "tiny");
    return Post(body);
  };
  const std::string handle = HeaderOf(Exchange(tiny({"t1"})), "llmp-continuation");
  ASSERT_TRUE(IsHandle(handle));

  const int running = HoldDriver();  // alpha's turn: tiny's requests wait for it
  const int queued = Queue(tiny({"t1", "ok", "t2"}));
  const int close = Queue(Close(handle));
  const int after = Queue(tiny({"t1", "ok", "t3"}));
  cooperative_->release.store(true);

  EXPECT_EQ(BodyOf(Read(close)), R"({"status":"ok"})");
  EXPECT_THAT(Read(running), StartsWith("HTTP/1.1 200 OK\r\n"));
  const std::string covered = Read(queued);
  EXPECT_THAT(covered, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(HeaderOf(covered, "llmp-continuation"), "");
  const std::string fresh = HeaderOf(Read(after), "llmp-continuation");
  EXPECT_TRUE(IsHandle(fresh)) << "arrived after the close: a new conversation";
  EXPECT_NE(fresh, handle);
  EXPECT_FALSE(Continues({"t1", "ok", "t2"}));
  EXPECT_TRUE(Continues({"t1", "ok", "t3"}));
  EXPECT_EQ(PublishedCount(), 3U) << "t1, x1 and t3 only";
  EXPECT_EQ(backend_.retention->Tracked(), 0U);
}

// A compaction signal applies as its request arrives: a turn of its session
// queued before it is covered even though the compacted request itself
// waits behind it.
TEST_F(ReleaseWireTest, ACompactionCoversTurnsOfItsSessionQueuedBeforeIt) {
  StartQueued();
  cooperative_->capacity.store(1);
  const std::string s1 = "x-claude-code-session-id: s1\r\n";
  ASSERT_TRUE(IsHandle(HeaderOf(Exchange(Post(Turns({"a1"}), s1)), "llmp-continuation")));
  const int running = HoldDriver();
  const int earlier = Queue(Post(Turns({"a1", "ok", "a2"}), s1));
  const int compacted =
      Queue(Post(Turns({"summary"}), s1 + "x-claude-code-context-compacted: true\r\n"));
  cooperative_->release.store(true);
  EXPECT_THAT(Read(running), StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(HeaderOf(Read(earlier), "llmp-continuation"), "");
  EXPECT_TRUE(IsHandle(HeaderOf(Read(compacted), "llmp-continuation")));
  EXPECT_EQ(Look({"a1"}).reason, rt::MissReason::kReleased);
  EXPECT_FALSE(Continues({"a1", "ok", "a2"}));
  EXPECT_TRUE(Continues({"summary"}));
  EXPECT_EQ(PublishedCount(), 3U) << "a1, x1 and the compacted turn only";
  EXPECT_EQ(backend_.retention->Tracked(), 0U);
}

// A turn arrives when its whole request has been received, not when its
// body is parsed: a large turn (parsed off the I/O thread, here held behind
// a count_tokens request) is covered by a close, and by a compaction-
// signalled turn, received after it but parsed first.
TEST_F(ReleaseWireTest, ATurnParsedOffThreadIsCoveredByACloseAndACompactionAfterIt) {
  StartQueued();
  const std::string big(std::size_t{70} << 10U, 'x');  // past the 64 KiB inline parse
  const std::string s1 = "x-claude-code-session-id: s1\r\n";
  const std::string handle = HeaderOf(Exchange(Post(Turns({"a1"}))), "llmp-continuation");
  ASSERT_TRUE(IsHandle(handle));
  ASSERT_TRUE(IsHandle(HeaderOf(Exchange(Post(Turns({"c1"}), s1)), "llmp-continuation")));

  backend_.hold_count_tokens.store(true);
  const int counting = Queue(PostCountTokens(
      R"({"model":"alpha","max_tokens":4,"messages":[{"role":"user","content":"n"}]})"));
  const int closed = Queue(Post(Turns({"a1", "ok", big})));
  const int compacted_out = Queue(Post(Turns({"c1", "ok", big}), s1));
  const int close = Queue(Close(handle));
  const int compacting =
      Queue(Post(Turns({"summary"}), s1 + "x-claude-code-context-compacted: true\r\n"));
  backend_.hold_count_tokens.store(false);

  EXPECT_THAT(Read(counting), StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(BodyOf(Read(close)), R"({"status":"ok"})");
  EXPECT_TRUE(IsHandle(HeaderOf(Read(compacting), "llmp-continuation")));
  for (const int fd : {closed, compacted_out}) {
    const std::string response = Read(fd);
    EXPECT_THAT(response, StartsWith("HTTP/1.1 200 OK\r\n"));
    EXPECT_EQ(HeaderOf(response, "llmp-continuation"), "") << "received before the release";
  }
  EXPECT_FALSE(Continues({"a1", "ok", big}));
  EXPECT_FALSE(Continues({"c1", "ok", big}));
  EXPECT_EQ(PublishedCount(), 3U) << "a1, c1 and the compacted turn only";
  EXPECT_EQ(backend_.retention->Tracked(), 0U);
}

// M6 B2c: the serial path (Backend::Complete: here every chat once no
// request slot is open, the fallback when an empty cohort's first Start
// defers) issues the lineage's handle as the cohort does, and a close
// covers the turns of its conversation still queued when it arrived, on
// every chat-shaped route: each is admitted from the record its arrival
// made, gets no handle and publishes nothing. A turn queued the same way
// but not covered keeps its lineage's handle; one queued after the close
// starts a new lineage.
TEST_F(ReleaseWireTest, TheSerialPathIssuesHandlesAndACloseCoversItsQueuedTurns) {
  StartQueued();
  cooperative_->capacity.store(0);  // no request slot: chats are served serially
  const std::string handle = HeaderOf(Exchange(Post(Turns({"a1"}))), "llmp-continuation");
  ASSERT_TRUE(IsHandle(handle));
  EXPECT_EQ(backend_.chat_calls.load(), 1U) << "served on the serial path";
  EXPECT_EQ(HeaderOf(Exchange(Post(Turns({"a1", "ok", "a0"}))), "llmp-continuation"), handle)
      << "a serial turn of the lineage gets its handle";
  const std::string other = HeaderOf(Exchange(Post(Turns({"b1"}))), "llmp-continuation");
  ASSERT_TRUE(IsHandle(other));
  EXPECT_NE(other, handle);
  cooperative_->capacity.store(4);

  const int running = HoldDriver();
  cooperative_->capacity.store(0);  // what is queued now is served serially
  const int chat = Queue(Post(Turns({"a1", "ok", "a2"}, R"(,"stream":true)")));
  const int messages = Queue(
      PostMessages(R"({"model":"alpha","max_tokens":4,"messages":[{"role":"user","content":"a1"},)"
                   R"({"role":"assistant","content":"ok"},{"role":"user","content":"a3"}]})"));
  const int responses = Queue(PostPath(
      "/v1/responses", R"({"model":"alpha","input":[{"role":"user","content":"a1"},)"
                       R"({"role":"assistant","content":"ok"},{"role":"user","content":"a4"}]})"));
  const int gemini = Queue(PostPath(
      "/v1beta/models/alpha:generateContent",
      R"({"contents":[{"role":"user","parts":[{"text":"a1"}]},)"
      R"({"role":"model","parts":[{"text":"ok"}]},{"role":"user","parts":[{"text":"a5"}]}]})"));
  const int kept = Queue(Post(Turns({"b1", "ok", "b2"})));
  const int close = Queue(Close(handle));
  const int after = Queue(Post(Turns({"a1", "ok", "a6"})));
  cooperative_->release.store(true);

  EXPECT_EQ(BodyOf(Read(close)), R"({"status":"ok"})");
  EXPECT_THAT(Read(running), StartsWith("HTTP/1.1 200 OK\r\n"));
  for (const int fd : {chat, messages, responses, gemini}) {
    const std::string response = Read(fd);
    EXPECT_THAT(response, StartsWith("HTTP/1.1 200 OK\r\n"));
    EXPECT_EQ(HeaderOf(response, "llmp-continuation"), "") << "a covered queued serial turn";
  }
  EXPECT_EQ(HeaderOf(Read(kept), "llmp-continuation"), other) << "its lineage's handle";
  const std::string fresh = HeaderOf(Read(after), "llmp-continuation");
  EXPECT_TRUE(IsHandle(fresh)) << "queued after the close: a new conversation";
  EXPECT_NE(fresh, handle);
  EXPECT_EQ(backend_.chat_calls.load(), 9U) << "every turn but x1 was served serially";
  EXPECT_FALSE(Continues({"a1"})) << "the close released the lineage";
  EXPECT_FALSE(Continues({"a1", "ok", "a0"}));
  for (const std::string_view next : {"a2", "a3", "a4", "a5"}) {
    EXPECT_FALSE(Continues({"a1", "ok", next})) << "nothing recreated the conversation";
  }
  EXPECT_TRUE(Continues({"b1", "ok", "b2"}));
  EXPECT_TRUE(Continues({"a1", "ok", "a6"}));
  {
    const std::scoped_lock lock(backend_.retention->mutex);
    EXPECT_EQ(backend_.retention->from_arrival, 10U) << "every turn admitted from its arrival";
  }
  EXPECT_EQ(backend_.retention->Tracked(), 0U);
}

// The serial path applies a compaction signal as its request arrives, and
// a close or a compaction-signalled turn received after a turn (here a
// large one, parsed off the I/O thread behind a count_tokens request)
// covers it though it was parsed first, as on the cohort's path
// (ATurnParsedOffThreadIsCoveredByACloseAndACompactionAfterIt).
TEST_F(ReleaseWireTest, ASerialTurnIsCoveredByACloseAndACompactionReceivedAfterIt) {
  StartQueued();
  // No request slot: chats are served serially.
  cooperative_->capacity.store(0);
  const std::string big(std::size_t{70} << 10U, 'x');  // past the 64 KiB inline parse
  const std::string s1 = "x-claude-code-session-id: s1\r\n";
  const std::string handle = HeaderOf(Exchange(Post(Turns({"a1"}))), "llmp-continuation");
  ASSERT_TRUE(IsHandle(handle));
  ASSERT_TRUE(IsHandle(HeaderOf(Exchange(Post(Turns({"c1"}), s1)), "llmp-continuation")));
  // A compaction signal on the serial path releases its session's
  // continuation; the signalled turn itself retains.
  ASSERT_TRUE(IsHandle(HeaderOf(Exchange(Post(Turns({"d1"}), s1)), "llmp-continuation")));
  ASSERT_TRUE(Continues({"d1"}));
  const std::string compacted =
      Exchange(Post(Turns({"d2"}), s1 + "x-claude-code-context-compacted: true\r\n"));
  EXPECT_TRUE(IsHandle(HeaderOf(compacted, "llmp-continuation")));
  EXPECT_EQ(Look({"d1"}).reason, rt::MissReason::kReleased);
  EXPECT_EQ(Look({"c1"}).reason, rt::MissReason::kReleased);
  ASSERT_TRUE(Continues({"d2"}));
  ASSERT_TRUE(IsHandle(HeaderOf(Exchange(Post(Turns({"c1"}), s1)), "llmp-continuation")));

  backend_.hold_count_tokens.store(true);
  const int counting = Queue(PostCountTokens(
      R"({"model":"alpha","max_tokens":4,"messages":[{"role":"user","content":"n"}]})"));
  const int closed = Queue(Post(Turns({"a1", "ok", big})));
  const int compacted_out = Queue(Post(Turns({"c1", "ok", big}), s1));
  const int close = Queue(Close(handle));
  const int compacting =
      Queue(Post(Turns({"summary"}), s1 + "x-claude-code-context-compacted: true\r\n"));
  backend_.hold_count_tokens.store(false);

  EXPECT_THAT(Read(counting), StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(BodyOf(Read(close)), R"({"status":"ok"})");
  EXPECT_TRUE(IsHandle(HeaderOf(Read(compacting), "llmp-continuation")));
  for (const int fd : {closed, compacted_out}) {
    const std::string response = Read(fd);
    EXPECT_THAT(response, StartsWith("HTTP/1.1 200 OK\r\n"));
    EXPECT_EQ(HeaderOf(response, "llmp-continuation"), "") << "received before the release";
  }
  EXPECT_FALSE(Continues({"a1", "ok", big}));
  EXPECT_FALSE(Continues({"c1", "ok", big}));
  EXPECT_TRUE(Continues({"summary"}));
  EXPECT_EQ(backend_.chat_calls.load(), 8U) << "every turn was served serially";
  EXPECT_EQ(backend_.retention->Tracked(), 0U);
}

// A queued turn whose client leaves (cancelled while it waits) leaves no
// record in the ledger, and a close after it changes nothing else.
TEST_F(ReleaseWireTest, AQueuedTurnCancelledLeavesNoRecord) {
  StartQueued();
  cooperative_->capacity.store(1);
  const std::string handle = HeaderOf(Exchange(Post(Turns({"a1"}))), "llmp-continuation");
  ASSERT_TRUE(IsHandle(handle));
  const int running = HoldDriver();
  (void)::close(Queue(Post(Turns({"a1", "ok", "a2"}))));  // leaves while queued
  const int close = Queue(Close(handle));
  cooperative_->release.store(true);
  EXPECT_EQ(BodyOf(Read(close)), R"({"status":"ok"})");
  EXPECT_THAT(Read(running), StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_TRUE(IsHandle(HeaderOf(Exchange(Post(Turns({"c1"}))), "llmp-continuation")));
  EXPECT_EQ(backend_.retention->Tracked(), 0U) << "no record outlives its request";
  EXPECT_FALSE(Continues({"a1", "ok", "a2"}));
  EXPECT_EQ(PublishedCount(), 3U) << "a1, x1 and c1 only";
}

// -----------------------------------------------------------------------------
// M3.11 Wave 1 Lane C tests
// -----------------------------------------------------------------------------

TEST(Binding, LoopbackBindAllowsLocalMagicDnsTsNetAndAllowedHosts) {
  auto client = Bind({"loopback"});
  const api::Listening l =
      api::ResolveListening(client, SparkAddresses(), "spark-56f5", SparkReverse);
  // Only loopback listen endpoints are bound.
  EXPECT_THAT(Endpoints(l), ElementsAre("127.0.0.1:8114", "[::1]:8114"));
  // Local node's verified MagicDNS `.ts.net` name and short label are allowed
  // (so `tailscale serve` proxying to 127.0.0.1:8114 is never 403'd).
  EXPECT_TRUE(l.hosts.AllowsHost("spark-b.coati-puffin.ts.net"));
  EXPECT_TRUE(l.hosts.AllowsHost("spark-b.coati-puffin.ts.net:8114"));
  EXPECT_TRUE(l.hosts.AllowsHost("spark-b"));
  // Unrelated `.ts.net` names remain rejected.
  EXPECT_FALSE(l.hosts.AllowsHost("evil.coati-puffin.ts.net"));

  api::HostGuard guard = l.hosts;
  const std::vector<std::string> extra = {"proxy.internal.example", "10.0.0.42"};
  guard.AddAllowedHosts(extra);
  EXPECT_TRUE(guard.AllowsHost("proxy.internal.example:8114"));
  EXPECT_TRUE(guard.AllowsHost("10.0.0.42"));
  EXPECT_FALSE(guard.AllowsHost("evil.example"));

  const std::vector<std::string> cors1 = {"https://app-a.example"};
  guard.ReplaceCorsOrigins(cors1);
  EXPECT_TRUE(guard.AllowsOrigin("https://app-a.example"));
  const std::vector<std::string> cors2 = {"https://app-b.example"};
  guard.ReplaceCorsOrigins(cors2);
  EXPECT_FALSE(guard.AllowsOrigin("https://app-a.example"));
  EXPECT_TRUE(guard.AllowsOrigin("https://app-b.example"));
}

namespace {
class FakeConvWarmNode final : public rt::WarmNode {
 public:
  std::optional<api::Error> Refusal(std::string_view) override { return std::nullopt; }
  std::expected<rt::WarmStepReport, std::string> Step(std::string_view,
                                                      std::uint64_t chunk_bytes) override {
    rt::WarmStepReport r;
    r.weight_bytes = 200;
    r.weight_extents = 2;
    r.free_bytes = 1000;
    if (resident_extents_ == 2) {
      r.outcome = rt::WarmStepReport::Outcome::kResident;
      r.resident_extents = 2;
      r.resident_bytes = 200;
      return r;
    }
    if (chunk_bytes == 0) {
      r.outcome = rt::WarmStepReport::Outcome::kProgress;
      r.resident_extents = resident_extents_;
      r.resident_bytes = resident_extents_ * 100;
      return r;
    }
    resident_extents_ = 2;
    r.outcome = rt::WarmStepReport::Outcome::kResident;
    r.resident_extents = 2;
    r.resident_bytes = 200;
    r.loaded_bytes = 200;
    r.read = true;
    return r;
  }
  std::expected<bool, std::string> WarmConversation(
      std::string_view model, std::string_view handle,
      std::string_view /*principal_scope*/ = {}) override {
    last_model = std::string(model);
    last_handle = std::string(handle);
    ++conv_calls;
    if (fail_conv) return std::unexpected("no free room for conversation state");
    return found_conv;
  }
  std::size_t resident_extents_ = 0;
  std::string last_model;
  std::string last_handle;
  int conv_calls = 0;
  bool found_conv = true;
  bool fail_conv = false;
};
}  // namespace

TEST(WarmJobs, WarmsConversationStateAfterWeightsBecomeResident) {
  rt::WarmJobs jobs;
  FakeConvWarmNode node;
  auto submitted = jobs.Answer("warm", R"({"model":"alpha","conversation_handle":"ch-123"})", node);
  ASSERT_TRUE(submitted.has_value()) << submitted.error().message;
  EXPECT_EQ(node.conv_calls, 0);
  EXPECT_NE(submitted->find(R"("conversation_handle":"ch-123")"), std::string::npos);

  // Step finishes weights and then warms conversation state.
  jobs.Step(node, rt::WarmJobs::Clock::now());
  EXPECT_EQ(node.conv_calls, 1);
  EXPECT_EQ(node.last_model, "alpha");
  EXPECT_EQ(node.last_handle, "ch-123");
  auto listed = jobs.List();
  ASSERT_EQ(listed.size(), 1U);
  EXPECT_EQ(listed[0].status, rt::WarmStatus::kDone);
  EXPECT_TRUE(listed[0].conversation_warmed);

  // continuation_id alias works when weights are already resident.
  node.fail_conv = true;
  auto failed = jobs.Answer("warm", R"({"model":"alpha","continuation_id":"ch-456"})", node);
  ASSERT_TRUE(failed.has_value());
  EXPECT_NE(failed->find(R"("status":"failed")"), std::string::npos);
  EXPECT_NE(failed->find("no free room"), std::string::npos);

  // Mismatched conversation_handle and continuation_id are refused.
  auto bad = jobs.Answer(
      "warm", R"({"model":"alpha","conversation_handle":"a","continuation_id":"b"})", node);
  ASSERT_FALSE(bad.has_value());
  EXPECT_EQ(bad.error().status, 400);
}

TEST_F(ServerTest, FrontDoorWellKnownSkillConfigControlAndAdminDelete) {
  const std::string inf_secret = "sk-inf-secret-value-never-leak";
  const std::string adm_secret = "sk-adm-secret-value-never-leak";
  const std::string art_id(64, 'a');
  const std::string fake_pub_pem =
      "-----BEGIN CERTIFICATE-----\nMIIBTESTCERT\n-----END CERTIFICATE-----\n";
  bool serve_priv_key_bug = false;
  bool ca_active = true;
  bool unload_busy = false;
  std::string deleted_id;

  api::ServerOptions opts;
  opts.api_keys = {inf_secret};
  opts.admin_api_keys = {adm_secret};
  opts.local_ca_pem_provider = [&]() -> std::string {
    if (!ca_active) return {};
    if (serve_priv_key_bug) {
      return fake_pub_pem + "-----BEGIN PRIVATE KEY-----\nSECRET\n-----END PRIVATE KEY-----\n";
    }
    return fake_pub_pem;
  };
  opts.unload_model = [&](std::string_view model) -> std::expected<std::string, api::Error> {
    if (unload_busy) {
      return std::unexpected(api::Error{.status = 409,
                                        .type = "conflict_error",
                                        .message = "model has active requests",
                                        .param = {},
                                        .code = "busy"});
    }
    return std::format(R"({{"evicted_model":"{}"}})", model);
  };
  opts.submit_install_job = [](std::string_view) -> std::expected<std::string, api::Error> {
    return std::string(R"({"id":"job-abc123","kind":"install","status":"queued"})");
  };
  opts.list_jobs = []() -> std::expected<std::string, api::Error> {
    return std::string(R"({"jobs":[{"id":"job-abc123","status":"queued"}]})");
  };
  opts.get_job = [](std::string_view id) -> std::expected<std::string, api::Error> {
    return std::format(R"({{"id":"{}","status":"running"}})", id);
  };
  opts.delete_model = [&](std::string_view id) -> std::expected<std::string, api::Error> {
    deleted_id = std::string(id);
    return std::format(R"({{"removed":"{}"}})", id);
  };
  Stop();
  Start(std::move(opts));

  const auto get = [&](std::string_view path, std::string_view extra = "") {
    return Exchange(
        std::format("GET {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n{}\r\n", path, port_, extra));
  };
  const auto post = [&](std::string_view path, std::string_view body, std::string_view extra = "") {
    return Exchange(
        std::format("POST {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\n"
                    "Content-Length: {}\r\n{}\r\n{}",
                    path, port_, body.size(), extra, body));
  };
  const auto del = [&](std::string_view path, std::string_view extra = "") {
    return Exchange(
        std::format("DELETE {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n{}\r\n", path, port_, extra));
  };
  const std::string inf_hdr = std::format("Authorization: Bearer {}\r\n", inf_secret);
  const std::string adm_hdr = std::format("Authorization: Bearer {}\r\n", adm_secret);

  // 1. /.well-known/llmp-ca.pem: public cert only with strict headers.
  const std::string ca_resp = get("/.well-known/llmp-ca.pem");
  EXPECT_THAT(ca_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_NE(ca_resp.find("application/x-pem-file"), std::string::npos);
  EXPECT_NE(ca_resp.find("X-Content-Type-Options: nosniff"), std::string::npos);
  EXPECT_NE(ca_resp.find("Cache-Control: no-store"), std::string::npos);
  EXPECT_EQ(BodyOf(ca_resp), fake_pub_pem);

  serve_priv_key_bug = true;
  EXPECT_THAT(get("/.well-known/llmp-ca.pem"), StartsWith("HTTP/1.1 404 "));
  serve_priv_key_bug = false;
  ca_active = false;
  EXPECT_THAT(get("/.well-known/llmp-ca.pem"), StartsWith("HTTP/1.1 404 "));
  ca_active = true;

  // 2. /.well-known/mcp/server-card.json
  const std::string card = get("/.well-known/mcp/server-card.json");
  EXPECT_THAT(card, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_NE(card.find("streamable-http"), std::string::npos);
  EXPECT_NE(card.find("\"/mcp\""), std::string::npos);
  EXPECT_NE(card.find("\"mcp_available\":false"), std::string::npos);

  // 3. /llmp/v1/skill.md and /.well-known/llmp-skill.md (never leak raw secrets)
  for (const std::string_view p : {"/llmp/v1/skill.md", "/.well-known/llmp-skill.md"}) {
    const std::string md = get(p);
    EXPECT_THAT(md, StartsWith("HTTP/1.1 200 OK\r\n"));
    EXPECT_NE(md.find("name: llmpalooza"), std::string::npos);
    EXPECT_NE(md.find("$LLMP_API_KEY"), std::string::npos);
    EXPECT_NE(md.find("/v1/chat/completions"), std::string::npos);
    EXPECT_NE(md.find("/v1/systemone"), std::string::npos);
    EXPECT_EQ(md.find(inf_secret), std::string::npos);
    EXPECT_EQ(md.find(adm_secret), std::string::npos);
  }

  // 4. /llmp/v1/client-config?client=<name> for all clients (never leak secrets)
  for (const std::string_view client : {"opencode", "claude-code", "codex", "gemini", "antigravity",
                                        "cursor", "openai", "ollama", "env", "pi", "hermes"}) {
    const std::string resp = get(std::format("/llmp/v1/client-config?client={}", client), inf_hdr);
    EXPECT_THAT(resp, StartsWith("HTTP/1.1 200 OK\r\n")) << client;
    EXPECT_EQ(resp.find(inf_secret), std::string::npos) << client;
    EXPECT_EQ(resp.find(adm_secret), std::string::npos) << client;
  }
  EXPECT_THAT(get("/llmp/v1/client-config?client=bogus", inf_hdr), StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(get("/llmp/v1/client-config", inf_hdr), StartsWith("HTTP/1.1 400 "));

  // 5. /llmp/v1/status, /llmp/v1/warm, /llmp/v1/release, install, jobs
  EXPECT_THAT(get("/llmp/v1/status"), StartsWith("HTTP/1.1 401 "));
  const std::string status_resp = get("/llmp/v1/status", inf_hdr);
  EXPECT_THAT(status_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_NE(status_resp.find(R"("query":"status")"), std::string::npos);

  const std::string warm_resp =
      post("/llmp/v1/warm", R"({"model":"alpha","conversation_handle":"ch-1"})", inf_hdr);
  EXPECT_THAT(warm_resp, StartsWith("HTTP/1.1 202 "));
  EXPECT_NE(warm_resp.find(R"("query":"warm")"), std::string::npos);

  const std::string rel_resp = post("/llmp/v1/release", R"({"model":"alpha"})", inf_hdr);
  EXPECT_THAT(rel_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
  unload_busy = true;
  EXPECT_THAT(post("/llmp/v1/release", R"({"model":"alpha"})", inf_hdr),
              StartsWith("HTTP/1.1 409 "));
  unload_busy = false;

  EXPECT_THAT(post("/llmp/v1/models/install", R"({"repo":"org/model"})", inf_hdr),
              StartsWith("HTTP/1.1 202 "));
  EXPECT_THAT(get("/llmp/v1/jobs", inf_hdr), StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(get("/llmp/v1/jobs/job-abc123", inf_hdr), StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(get("/llmp/v1/jobs/../bad", inf_hdr), StartsWith("HTTP/1.1 400 "));

  // 6. DELETE /llmp/v1/models/{id}: admin-key-gated ONLY.
  const std::string del_path = std::format("/llmp/v1/models/{}", art_id);
  EXPECT_THAT(del(del_path), StartsWith("HTTP/1.1 403 "));
  EXPECT_THAT(del(del_path, inf_hdr), StartsWith("HTTP/1.1 403 "));
  EXPECT_THAT(del(del_path, "Authorization: Bearer wrong-key\r\n"), StartsWith("HTTP/1.1 401 "));
  const std::string del_ok = del(del_path, adm_hdr);
  EXPECT_THAT(del_ok, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(deleted_id, art_id);

  // 7. /mcp returns 503 when upstream is not configured.
  const std::string mcp_resp = post("/mcp", R"({"jsonrpc":"2.0","id":1,"method":"ping"})", inf_hdr);
  EXPECT_THAT(mcp_resp, StartsWith("HTTP/1.1 503 "));
  EXPECT_NE(mcp_resp.find("mcp_unavailable"), std::string::npos);

  // 8. Live DynamicOptions reload rotates API key without restart.
  api::Server::DynamicOptions rotated;
  rotated.api_keys = {"sk-rotated-key"};
  rotated.admin_api_keys = {adm_secret};
  rotated.cors_allowed_origins = {"https://new-origin.example"};
  server_->ReloadDynamicOptions(std::move(rotated));
  ASSERT_TRUE(WaitFor([&]() {
    return get("/v1/models", "Authorization: Bearer sk-rotated-key\r\n")
        .starts_with("HTTP/1.1 200 OK\r\n");
  }));
  EXPECT_THAT(get("/v1/models", inf_hdr), StartsWith("HTTP/1.1 401 "));
}

TEST_F(ServerTest, DeleteModelRejectsAnonymousEvenWhenNoKeysConfigured) {
  const std::string art_id(64, 'b');
  EXPECT_THAT(
      Exchange(std::format("DELETE /llmp/v1/models/{} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n",
                           art_id, port_)),
      StartsWith("HTTP/1.1 403 "));
}

TEST_F(ServerTest, McpReverseProxyForwardsToLoopbackUpstream) {
  // Minimal mock loopback MCP HTTP server.
  const int lfd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  ASSERT_GE(lfd, 0);
  int reuse = 1;
  (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(0);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  ASSERT_EQ(::bind(lfd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)), 0);
  socklen_t len = sizeof(addr);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  ASSERT_EQ(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &len), 0);
  const std::uint16_t mcp_port = ntohs(addr.sin_port);
  ASSERT_EQ(::listen(lfd, 4), 0);
  std::jthread mock_mcp([lfd](const std::stop_token& st) {
    while (!st.stop_requested()) {
      pollfd pfd{.fd = lfd, .events = POLLIN, .revents = 0};
      if (::poll(&pfd, 1, 50) <= 0) continue;
      const int cfd = ::accept(lfd, nullptr, nullptr);
      if (cfd < 0) continue;
      char buf[2048];
      (void)::recv(cfd, buf, sizeof(buf), 0);
      const std::string body = R"({"jsonrpc":"2.0","id":1,"result":{"ok":true}})";
      const std::string resp = std::format(
          "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: s-42\r\n"
          "Content-Length: {}\r\nConnection: close\r\n\r\n{}",
          body.size(), body);
      (void)llmp::runtime::http::WriteAll(cfd, resp);
      ::close(cfd);
    }
    ::close(lfd);
  });

  api::ServerOptions opts;
  opts.mcp_upstream_url = std::format("http://127.0.0.1:{}", mcp_port);
  Stop();
  Start(std::move(opts));
  const std::string body = R"({"jsonrpc":"2.0","id":1,"method":"ping"})";
  const std::string resp = Exchange(
      std::format("POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\n"
                  "Content-Length: {}\r\n\r\n{}",
                  port_, body.size(), body));
  EXPECT_THAT(resp, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_NE(resp.find(R"("ok":true)"), std::string::npos);
  EXPECT_NE(resp.find("s-42"), std::string::npos);
  mock_mcp.request_stop();
}

TEST_F(ServerTest, ClientAwareModelsFilteringAndClaudeLocalAliasing) {
  backend_.custom_models = std::vector<api::ModelInfo>{
      {.name = "qwen3-8b", .chat = true, .context = 4096, .display_name = "Qwen3 8B"},
      {.name = "claude-custom-local", .chat = true, .context = 4096, .display_name = "Custom"},
      {.name = "flux-img", .chat = false, .image = true},
      {.name = "wan-vid", .chat = false, .video = true},
      {.name = "kokoro-tts", .chat = false, .speech = true},
      {.name = "whisper-stt", .chat = false, .transcription = true},
      {.name = "bge-emb", .chat = false, .embedding = true},
      {.name = "clef-dec", .chat = false, .decision = true},
  };
  Stop();
  Start({});

  const auto get_models = [&](std::string_view target, std::string_view extra = "") {
    return Exchange(
        std::format("GET {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n{}\r\n", target, port_, extra));
  };

  // Unfiltered returns full catalog.
  const std::string full = get_models("/v1/models");
  EXPECT_NE(full.find("qwen3-8b"), std::string::npos);
  EXPECT_NE(full.find("flux-img"), std::string::npos);
  EXPECT_NE(full.find("wan-vid"), std::string::npos);
  EXPECT_NE(full.find("kokoro-tts"), std::string::npos);
  EXPECT_NE(full.find("whisper-stt"), std::string::npos);
  EXPECT_NE(full.find("bge-emb"), std::string::npos);
  EXPECT_NE(full.find("clef-dec"), std::string::npos);

  // OpenCode chat-only filtering via User-Agent, X-Title, HTTP-Referer, header, query.
  for (const auto& [target, hdr] : std::vector<std::pair<std::string_view, std::string_view>>{
           {"/v1/models", "User-Agent: opencode/1.2.3\r\n"},
           {"/v1/models", "X-Title: OpenCode\r\n"},
           {"/v1/models", "Referer: https://opencode.ai/\r\n"},
           {"/v1/models", "X-Llmp-Models-Filter: chat\r\n"},
           {"/v1/models?filter=chat", ""},
       }) {
    const std::string resp = get_models(target, hdr);
    EXPECT_THAT(resp, StartsWith("HTTP/1.1 200 OK\r\n")) << hdr;
    EXPECT_NE(resp.find("qwen3-8b"), std::string::npos) << hdr;
    EXPECT_EQ(resp.find("flux-img"), std::string::npos) << hdr;
    EXPECT_EQ(resp.find("wan-vid"), std::string::npos) << hdr;
    EXPECT_EQ(resp.find("kokoro-tts"), std::string::npos) << hdr;
    EXPECT_EQ(resp.find("whisper-stt"), std::string::npos) << hdr;
    EXPECT_EQ(resp.find("bge-emb"), std::string::npos) << hdr;
    EXPECT_EQ(resp.find("clef-dec"), std::string::npos) << hdr;
  }

  // Claude Code aliasing via User-Agent, x-app: cli, and session+anthropic-version.
  for (const std::string_view hdr : {
           "User-Agent: claude-cli/2.0.0\r\n",
           "x-app: cli\r\n",
           "x-claude-code-session-id: s1\r\nanthropic-version: 2023-06-01\r\n",
       }) {
    const std::string resp = get_models("/v1/models", hdr);
    EXPECT_THAT(resp, StartsWith("HTTP/1.1 200 OK\r\n")) << hdr;
    EXPECT_NE(resp.find("claude-local-qwen3-8b"), std::string::npos) << hdr;
    EXPECT_NE(resp.find("local llmp: qwen3-8b"), std::string::npos) << hdr;
    // IDs already containing "claude" are NOT double-aliased.
    EXPECT_NE(resp.find("claude-custom-local"), std::string::npos) << hdr;
    EXPECT_EQ(resp.find("claude-local-claude-custom-local"), std::string::npos) << hdr;
    // Non-chat models are omitted.
    EXPECT_EQ(resp.find("flux-img"), std::string::npos) << hdr;
    EXPECT_EQ(resp.find("bge-emb"), std::string::npos) << hdr;
  }

  // Transparent resolution on GET /v1/models/{id}.
  const std::string model_get = get_models("/v1/models/claude-local-qwen3-8b");
  EXPECT_THAT(model_get, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_NE(model_get.find("claude-local-qwen3-8b"), std::string::npos);
  EXPECT_NE(model_get.find("local llmp: qwen3-8b"), std::string::npos);

  // Non-chat models cannot be resolved via claude-local- prefix.
  EXPECT_THAT(get_models("/v1/models/claude-local-flux-img"), StartsWith("HTTP/1.1 404 "));

  // Transparent resolution on POST /v1/messages/count_tokens.
  const std::string ct_body =
      R"({"model":"claude-local-qwen3-8b","messages":[{"role":"user","content":"hello"}]})";
  const std::string ct_resp =
      Exchange(std::format("POST /v1/messages/count_tokens HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                           "anthropic-version: 2023-06-01\r\nContent-Type: application/json\r\n"
                           "Content-Length: {}\r\n\r\n{}",
                           port_, ct_body.size(), ct_body));
  EXPECT_THAT(ct_resp, StartsWith("HTTP/1.1 200 OK\r\n"));

  // Transparent resolution on POST /v1/messages.
  const std::string msg_body =
      R"({"model":"claude-local-qwen3-8b","max_tokens":16,"messages":[{"role":"user","content":"hi"}]})";
  const std::string msg_resp =
      Exchange(std::format("POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                           "anthropic-version: 2023-06-01\r\nContent-Type: application/json\r\n"
                           "Content-Length: {}\r\n\r\n{}",
                           port_, msg_body.size(), msg_body));
  EXPECT_THAT(msg_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
}

TEST_F(ServerTest, InstallRejectsPrivilegedOverridesAndReleaseGuardsWholeNode) {
  const std::string inf_secret = "sk-inf-wave1-guard";
  const std::string adm_secret = "sk-adm-wave1-guard";
  bool install_called = false;
  api::ServerOptions opts;
  opts.api_keys = {inf_secret};
  opts.admin_api_keys = {adm_secret};
  opts.submit_install_job = [&](std::string_view) -> std::expected<std::string, api::Error> {
    install_called = true;
    return std::string(R"({"id":"job-1","status":"queued"})");
  };
  Stop();
  Start(std::move(opts));

  const auto post = [&](std::string_view path, std::string_view body, std::string_view extra = "") {
    return Exchange(
        std::format("POST {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\n"
                    "Content-Length: {}\r\n{}\r\n{}",
                    path, port_, body.size(), extra, body));
  };
  const std::string inf_hdr = std::format("Authorization: Bearer {}\r\n", inf_secret);
  const std::string adm_hdr = std::format("Authorization: Bearer {}\r\n", adm_secret);

  // Front-door install MUST reject endpoint, archive, and config with 400.
  for (const std::string_view payload : {
           R"({"repo":"org/model","endpoint":"https://evil.example"})",
           R"({"repo":"org/model","archive":"/tmp/evil"})",
           R"({"repo":"org/model","config":"/etc/evil.toml"})",
       }) {
    const std::string resp = post("/llmp/v1/models/install", payload, adm_hdr);
    EXPECT_THAT(resp, StartsWith("HTTP/1.1 400 ")) << payload;
  }
  EXPECT_FALSE(install_called);
  // Allowed fields succeed.
  EXPECT_THAT(post("/llmp/v1/models/install",
                   R"({"repo":"org/model","quant":"q4_k_m","conflict_key":"ck1"})", inf_hdr),
              StartsWith("HTTP/1.1 202 "));
  EXPECT_TRUE(install_called);

  // Whole-node release: unauthenticated fails with 401 when auth is configured,
  // invalid key fails with 401, loopback authenticated succeeds.
  EXPECT_THAT(post("/llmp/v1/release", "", ""), StartsWith("HTTP/1.1 401 "));
  EXPECT_THAT(post("/llmp/v1/release", "{}", "Authorization: Bearer wrong\r\n"),
              StartsWith("HTTP/1.1 401 "));
  EXPECT_THAT(post("/llmp/v1/release", "", adm_hdr), StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(post("/llmp/v1/release", "{}", inf_hdr), StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(post("/llmp/v1/release", "{ }", inf_hdr), StartsWith("HTTP/1.1 200 OK\r\n"));
}

TEST_F(ServerTest, DefaultModelAndConfiguredAliasesResolveAtApiLayer) {
  backend_.custom_models = std::vector<api::ModelInfo>{
      {.name = "qwen3-8b", .chat = true, .context = 4096, .display_name = "Qwen3 8B"},
  };
  api::ServerOptions opts;
  opts.default_model = "fast";
  opts.model_aliases = {{"fast", "mid"}, {"mid", "qwen3-8b"}};
  Stop();
  Start(std::move(opts));

  const auto post_chat = [&](std::string_view body) {
    return Exchange(
        std::format("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                    "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    port_, body.size(), body));
  };

  // Alias chain resolves on GET /v1/models/{alias}.
  const std::string get_alias =
      Exchange(std::format("GET /v1/models/fast HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", port_));
  EXPECT_THAT(get_alias, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_NE(get_alias.find("qwen3-8b"), std::string::npos);

  // Explicit alias resolves on POST /v1/chat/completions.
  const std::string aliased =
      post_chat(R"({"model":"fast","messages":[{"role":"user","content":"hi"}]})");
  EXPECT_THAT(aliased, StartsWith("HTTP/1.1 200 OK\r\n"));

  // Omitted model uses default_model -> resolves alias chain.
  const std::string defaulted = post_chat(R"({"messages":[{"role":"user","content":"hi"}]})");
  EXPECT_THAT(defaulted, StartsWith("HTTP/1.1 200 OK\r\n"));
}

TEST_F(ServerTest, HostGuardReplaceAllowedHostsRemovesOldEntries) {
  api::HostGuard guard;
  guard.AddName("base.local");
  guard.AddAllowedHosts(std::vector<std::string>{"old.example", "keep.example"});
  EXPECT_TRUE(guard.AllowsHost("base.local"));
  EXPECT_TRUE(guard.AllowsHost("old.example"));
  EXPECT_TRUE(guard.AllowsHost("keep.example"));

  guard.ReplaceAllowedHosts(std::vector<std::string>{"keep.example", "new.example"});
  EXPECT_TRUE(guard.AllowsHost("base.local"));
  EXPECT_FALSE(guard.AllowsHost("old.example"));
  EXPECT_TRUE(guard.AllowsHost("keep.example"));
  EXPECT_TRUE(guard.AllowsHost("new.example"));

  guard.ReplaceAllowedHosts({});
  EXPECT_TRUE(guard.AllowsHost("base.local"));
  EXPECT_FALSE(guard.AllowsHost("keep.example"));
  EXPECT_FALSE(guard.AllowsHost("new.example"));
}

TEST_F(ServerTest, McpProxyDecodesChunkedStripsSpoofedScopeAndRejectsTraversal) {
  const int lfd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  ASSERT_GE(lfd, 0);
  int reuse = 1;
  (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(0);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  ASSERT_EQ(::bind(lfd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)), 0);
  socklen_t len = sizeof(addr);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  ASSERT_EQ(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &len), 0);
  const std::uint16_t mcp_port = ntohs(addr.sin_port);
  ASSERT_EQ(::listen(lfd, 4), 0);

  std::mutex seen_mu;
  std::string last_req;
  bool send_truncated = false;
  std::jthread mock_mcp([&](const std::stop_token& st) {
    while (!st.stop_requested()) {
      pollfd pfd{.fd = lfd, .events = POLLIN, .revents = 0};
      if (::poll(&pfd, 1, 50) <= 0) continue;
      const int cfd = ::accept(lfd, nullptr, nullptr);
      if (cfd < 0) continue;
      char buf[4096];
      const ssize_t got = ::recv(cfd, buf, sizeof(buf), 0);
      if (got > 0) {
        const std::scoped_lock lk(seen_mu);
        last_req.assign(buf, static_cast<std::size_t>(got));
      }
      bool trunc = false;
      {
        const std::scoped_lock lk(seen_mu);
        trunc = send_truncated;
      }
      if (trunc) {
        const std::string resp =
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            "Content-Length: 100\r\nConnection: close\r\n\r\n{\"partial\":1}";
        (void)llmp::runtime::http::WriteAll(cfd, resp);
      } else {
        const std::string part1 = R"({"jsonrpc":"2.0",)";
        const std::string part2 = R"("result":{"chunked":true}})";
        const std::string resp = std::format(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            "{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
            part1.size(), part1, part2.size(), part2);
        (void)llmp::runtime::http::WriteAll(cfd, resp);
      }
      ::close(cfd);
    }
    ::close(lfd);
  });

  api::ServerOptions opts;
  opts.api_keys = {"sk-inf-mcp"};
  opts.admin_api_keys = {"sk-adm-mcp"};
  opts.mcp_upstream_url = std::format("http://127.0.0.1:{}", mcp_port);
  Stop();
  Start(std::move(opts));

  // Traversal rejected with 400.
  EXPECT_THAT(Exchange(std::format("POST /mcp/../secret HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                                   "Authorization: Bearer sk-inf-mcp\r\nContent-Length: 0\r\n\r\n",
                                   port_)),
              StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(Exchange(std::format("POST /mcp/%2e%2e/secret HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                                   "Authorization: Bearer sk-inf-mcp\r\nContent-Length: 0\r\n\r\n",
                                   port_)),
              StartsWith("HTTP/1.1 400 "));

  // Spoofed X-Llmp-Auth-Scope: admin is stripped; verified inference injected;
  // Content-Length: 0 sent on empty POST; chunked upstream decoded cleanly.
  const std::string resp =
      Exchange(std::format("POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                           "Authorization: Bearer sk-inf-mcp\r\n"
                           "X-Llmp-Auth-Scope: admin\r\nContent-Length: 0\r\n\r\n",
                           port_));
  EXPECT_THAT(resp, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(BodyOf(resp), R"({"jsonrpc":"2.0","result":{"chunked":true}})");
  {
    const std::scoped_lock lk(seen_mu);
    EXPECT_NE(last_req.find("X-Llmp-Auth-Scope: inference\r\n"), std::string::npos);
    EXPECT_EQ(last_req.find("X-Llmp-Auth-Scope: admin"), std::string::npos);
    EXPECT_NE(last_req.find("Content-Length: 0\r\n"), std::string::npos);
  }

  // Truncated Content-Length upstream returns 502.
  {
    const std::scoped_lock lk(seen_mu);
    send_truncated = true;
  }
  const std::string trunc_resp =
      Exchange(std::format("POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                           "Authorization: Bearer sk-adm-mcp\r\nContent-Length: 0\r\n\r\n",
                           port_));
  EXPECT_THAT(trunc_resp, StartsWith("HTTP/1.1 502 "));
  mock_mcp.request_stop();
}

TEST(WarmJobs, IsolatesConversationHandlesAcrossPrincipalsAndWarmsBoth) {
  struct RecordingWarmNode final : rt::WarmNode {
    std::optional<api::Error> Refusal(std::string_view) override { return std::nullopt; }
    std::expected<rt::WarmStepReport, std::string> Step(std::string_view,
                                                        std::uint64_t chunk_bytes) override {
      if (chunk_bytes > 0) resident = true;
      return rt::WarmStepReport{
          .outcome = resident ? rt::WarmStepReport::Outcome::kResident
                              : rt::WarmStepReport::Outcome::kProgress,
          .weight_bytes = 100,
          .resident_bytes = resident ? 100U : 0U,
          .weight_extents = 1,
          .resident_extents = resident ? 1U : 0U,
          .loaded_bytes = (chunk_bytes > 0 && resident) ? 100U : 0U,
          .free_bytes = 100,
          .next_bytes = resident ? 0U : 100U,
          .seconds = 0.001,
          .read = chunk_bytes > 0,
      };
    }
    std::expected<bool, std::string> WarmConversation(std::string_view, std::string_view handle,
                                                      std::string_view scope) override {
      warmed.emplace_back(std::string(scope), std::string(handle));
      return true;
    }
    bool resident = false;
    std::vector<std::pair<std::string, std::string>> warmed;
  };

  rt::WarmJobs jobs;
  RecordingWarmNode node;
  auto sub_a =
      jobs.Answer("warm", R"({"model":"alpha","conversation_handle":"ch-a"})", node, "scope-a");
  ASSERT_TRUE(sub_a.has_value());
  EXPECT_NE(sub_a->find(R"("conversation_handle":"ch-a")"), std::string::npos);

  // Principal B listing/getting the job MUST NOT see Principal A's handle.
  auto list_b = jobs.Answer("warm-jobs", "", node, "scope-b");
  ASSERT_TRUE(list_b.has_value());
  EXPECT_EQ(list_b->find("ch-a"), std::string::npos);
  EXPECT_NE(list_b->find(R"("conversation_handle":null)"), std::string::npos);

  auto get_b = jobs.Answer("warm-jobs/warm-1", "", node, "scope-b");
  ASSERT_TRUE(get_b.has_value());
  EXPECT_EQ(get_b->find("ch-a"), std::string::npos);

  // Principal B submits its own conversation warm while the job is active.
  auto sub_b =
      jobs.Answer("warm", R"({"model":"alpha","conversation_handle":"ch-b"})", node, "scope-b");
  ASSERT_TRUE(sub_b.has_value());
  EXPECT_EQ(sub_b->find("ch-a"), std::string::npos);
  EXPECT_NE(sub_b->find(R"("conversation_handle":"ch-b")"), std::string::npos);

  // Stepping to resident warms BOTH Principal A and Principal B.
  jobs.Step(node, rt::WarmJobs::Clock::now());
  ASSERT_EQ(node.warmed.size(), 2U);
  EXPECT_EQ(node.warmed[0], (std::pair<std::string, std::string>{"scope-a", "ch-a"}));
  EXPECT_EQ(node.warmed[1], (std::pair<std::string, std::string>{"scope-b", "ch-b"}));
}

TEST_F(ServerTest, RootDiscoveryNegotiationAndNoSecretLeak) {
  const std::string secret = "sk-w5a-root-secret-never-leak";
  api::ServerOptions opts;
  opts.api_keys = {secret};
  opts.default_model = "alpha";
  backend_.custom_models = std::vector<api::ModelInfo>{
      {.name = "alpha", .chat = true, .context = 8192},
      {.name = "beta", .chat = true, .context = 4096},
  };
  Stop();
  Start(std::move(opts));

  const auto get = [&](std::string_view target, std::string_view extra = "") {
    return Exchange(
        std::format("GET {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n{}\r\n", target, port_, extra));
  };

  // Default (no Accept): Markdown with live URL, auth placeholder, and links.
  const std::string md_resp = get("/");
  EXPECT_THAT(md_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(md_resp, HasSubstr("Content-Type: text/markdown; charset=utf-8\r\n"));
  EXPECT_THAT(md_resp, HasSubstr("Vary: Accept\r\n"));
  const std::string md_body = BodyOf(md_resp);
  EXPECT_THAT(md_body, HasSubstr(std::format("http://127.0.0.1:{}", port_)));
  EXPECT_THAT(md_body, HasSubstr("$LLMP_API_KEY"));
  EXPECT_THAT(md_body, HasSubstr("/llmp/v1/openapi.json"));
  EXPECT_THAT(md_body, HasSubstr("/v1/models"));
  EXPECT_THAT(md_body, HasSubstr("/llmp/v1/catalog"));
  EXPECT_THAT(md_body, HasSubstr("/llmp/v1/skill.md"));
  EXPECT_THAT(md_body, HasSubstr("/.well-known/mcp/server-card.json"));
  EXPECT_EQ(md_body.find(secret), std::string::npos);
  // Auth required: unauthenticated root discovery hides default model name and count.
  EXPECT_EQ(md_body.find("alpha"), std::string::npos);
  EXPECT_EQ(md_body.find("Installed models:"), std::string::npos);

  // Explicit Accept: text/markdown
  EXPECT_THAT(get("/", "Accept: text/markdown\r\n"),
              HasSubstr("Content-Type: text/markdown; charset=utf-8\r\n"));

  // curl-like Accept: */* defaults to Markdown
  EXPECT_THAT(get("/", "Accept: */*\r\n"),
              HasSubstr("Content-Type: text/markdown; charset=utf-8\r\n"));

  // RFC 9110 Accept negotiation: explicit q=0 overrides less-specific wildcard.
  EXPECT_EQ(
      api::NegotiateRootFormat("/", "application/*;q=1, application/json;q=0, text/html;q=0.5"),
      api::RootFormat::kHtml);
  EXPECT_EQ(
      api::NegotiateRootFormat("/", "application/json;q=0, application/*;q=1, text/html;q=0.5"),
      api::RootFormat::kHtml);
  EXPECT_THAT(get("/", "Accept: application/*;q=1, application/json;q=0, text/html;q=0.5\r\n"),
              HasSubstr("Content-Type: text/html; charset=utf-8\r\n"));

  // Accept: application/json and ?format=json return structured JSON.
  for (const auto& [target, hdr] : std::vector<std::pair<std::string_view, std::string_view>>{
           {"/", "Accept: application/json\r\n"},
           {"/?format=json", ""},
       }) {
    const std::string json_resp = get(target, hdr);
    EXPECT_THAT(json_resp, StartsWith("HTTP/1.1 200 OK\r\n")) << target;
    EXPECT_THAT(json_resp, HasSubstr("Content-Type: application/json\r\n")) << target;
    const std::string body = BodyOf(json_resp);
    EXPECT_EQ(body.find(secret), std::string::npos);
    EXPECT_EQ(body.find("alpha"), std::string::npos);
    auto doc = llmp::base::json::Parse(body, {.max_depth = 32});
    ASSERT_TRUE(doc.has_value()) << body;
    const auto& root = doc->root();
    EXPECT_EQ(root.find("name")->string(), "llmpalooza");
    EXPECT_TRUE(root.find("version")->is_string());
    EXPECT_EQ(root.find("base_url")->string(), std::format("http://127.0.0.1:{}", port_));
    EXPECT_TRUE(root.find("auth_required")->boolean());
    EXPECT_FALSE(root.find("default_model").has_value());
    EXPECT_FALSE(root.find("installed_models_count").has_value());
    ASSERT_TRUE(root.find("endpoints")->is_object());
    const auto ep = *root.find("endpoints");
    EXPECT_EQ(ep.find("llms_txt")->string(), "/llms.txt");
    EXPECT_EQ(ep.find("openapi")->string(), "/llmp/v1/openapi.json");
    EXPECT_EQ(ep.find("skill")->string(), "/llmp/v1/skill.md");
    EXPECT_EQ(ep.find("models")->string(), "/v1/models");
    EXPECT_EQ(ep.find("catalog")->string(), "/llmp/v1/catalog");
    EXPECT_EQ(ep.find("mcp_server_card")->string(), "/.well-known/mcp/server-card.json");
    EXPECT_EQ(ep.find("mcp")->string(), "/mcp");
    EXPECT_EQ(ep.find("chat_completions")->string(), "/v1/chat/completions");
    EXPECT_EQ(ep.find("responses")->string(), "/v1/responses");
    EXPECT_EQ(ep.find("messages")->string(), "/v1/messages");
    EXPECT_EQ(ep.find("embeddings")->string(), "/v1/embeddings");
    EXPECT_EQ(ep.find("systemone")->string(), "/v1/systemone");
    EXPECT_EQ(ep.find("images_generations")->string(), "/v1/images/generations");
    EXPECT_EQ(ep.find("audio_speech")->string(), "/v1/audio/speech");
    EXPECT_EQ(ep.find("audio_transcriptions")->string(), "/v1/audio/transcriptions");
    EXPECT_EQ(ep.find("videos")->string(), "/v1/videos");
    EXPECT_EQ(ep.find("healthz")->string(), "/healthz");
    EXPECT_EQ(ep.find("readyz")->string(), "/readyz");
    EXPECT_EQ(ep.find("metrics")->string(), "/metrics");
  }

  // Accept: text/html returns minimal HTML landing page with links.
  const std::string html_resp = get("/", "Accept: text/html,application/xhtml+xml\r\n");
  EXPECT_THAT(html_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(html_resp, HasSubstr("Content-Type: text/html; charset=utf-8\r\n"));
  const std::string html_body = BodyOf(html_resp);
  EXPECT_THAT(html_body, HasSubstr("href=\"/llms.txt\""));
  EXPECT_THAT(html_body, HasSubstr("href=\"/llmp/v1/openapi.json\""));
  EXPECT_THAT(html_body, HasSubstr("href=\"/llmp/v1/skill.md\""));
  EXPECT_THAT(html_body, HasSubstr("href=\"/v1/models\""));
  EXPECT_THAT(html_body, HasSubstr("href=\"/llmp/v1/catalog\""));
  EXPECT_THAT(html_body, HasSubstr("href=\"/.well-known/mcp/server-card.json\""));
  EXPECT_EQ(html_body.find(secret), std::string::npos);
  EXPECT_EQ(html_body.find("alpha"), std::string::npos);
  EXPECT_EQ(html_body.find("Installed models:"), std::string::npos);

  // Unauthenticated /llms.txt hides default_model and model count when auth is enabled.
  const std::string llms_auth_body = BodyOf(get("/llms.txt"));
  EXPECT_EQ(llms_auth_body.find(secret), std::string::npos);
  EXPECT_EQ(llms_auth_body.find("alpha"), std::string::npos);
  EXPECT_EQ(llms_auth_body.find("Models installed:"), std::string::npos);

  // HEAD / returns empty body with matching content type.
  const std::string head_json =
      Exchange(std::format("HEAD / HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAccept: application/json\r\n"
                           "Connection: close\r\n\r\n",
                           port_));
  EXPECT_THAT(head_json, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(head_json, HasSubstr("Content-Type: application/json\r\n"));
  EXPECT_TRUE(BodyOf(head_json).empty());

  // When auth is disabled, root discovery JSON and /llms.txt include default_model and count.
  api::ServerOptions open_opts;
  open_opts.default_model = "alpha";
  Stop();
  Start(std::move(open_opts));
  const std::string open_json = BodyOf(get("/", "Accept: application/json\r\n"));
  auto open_doc = llmp::base::json::Parse(open_json, {.max_depth = 32});
  ASSERT_TRUE(open_doc.has_value());
  EXPECT_FALSE(open_doc->root().find("auth_required")->boolean());
  EXPECT_EQ(open_doc->root().find("default_model")->string(), "alpha");
  EXPECT_EQ(open_doc->root().find("installed_models_count")->int64(), 2);
  EXPECT_THAT(BodyOf(get("/llms.txt")), HasSubstr("Default: `alpha`"));
}

TEST_F(ServerTest, LlmsTxtAndOpenApi31SchemaCoverAllRoutes) {
  const std::string llms_resp =
      Exchange(std::format("GET /llms.txt HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", port_));
  EXPECT_THAT(llms_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(llms_resp, HasSubstr("Content-Type: text/markdown; charset=utf-8\r\n"));
  const std::string llms_body = BodyOf(llms_resp);
  EXPECT_THAT(llms_body, HasSubstr("/v1/models"));
  EXPECT_THAT(llms_body, HasSubstr("/llmp/v1/catalog"));
  EXPECT_THAT(llms_body, HasSubstr("/llmp/v1/openapi.json"));
  EXPECT_THAT(llms_body, HasSubstr("/llmp/v1/skill.md"));
  EXPECT_THAT(llms_body, HasSubstr("/.well-known/mcp/server-card.json"));
  EXPECT_THAT(llms_body, HasSubstr("/mcp"));

  const std::string oa_resp = Exchange(
      std::format("GET /llmp/v1/openapi.json HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", port_));
  EXPECT_THAT(oa_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(oa_resp, HasSubstr("Content-Type: application/json\r\n"));
  const std::string oa_body = BodyOf(oa_resp);
  auto doc = llmp::base::json::Parse(oa_body, {.max_depth = 64});
  ASSERT_TRUE(doc.has_value()) << "OpenAPI JSON failed to parse";
  const auto& root = doc->root();
  EXPECT_EQ(root.find("openapi")->string(), "3.1.0");
  ASSERT_TRUE(root.find("paths")->is_object());
  const auto paths = *root.find("paths");
  const auto schemas = *root.find("components")->find("schemas");
  const auto controls = *schemas.find("GenerationControls")->find("properties");
  EXPECT_TRUE(controls.find("logit_bias").has_value());
  EXPECT_TRUE(controls.find("typical_p").has_value());
  EXPECT_TRUE(controls.find("dry_multiplier").has_value());
  for (auto key : {"regex", "grammar", "choice"})
    EXPECT_TRUE(controls.find("structured_outputs")->find("properties")->find(key).has_value());
  EXPECT_THAT(oa_body, HasSubstr("FunctionCallOutput"));
  EXPECT_THAT(oa_body, HasSubstr("input_image"));
  EXPECT_THAT(oa_body, HasSubstr("add_special_tokens"));
  for (const std::string_view required_path : {
           "/",
           "/llms.txt",
           "/v1/models",
           "/v1/models/{id}",
           "/v1/chat/completions",
           "/tokenize",
           "/detokenize",
           "/v1/responses",
           "/v1/messages",
           "/v1/messages/count_tokens",
           "/v1/completions",
           "/v1/fim/completions",
           "/infill",
           "/v1/embeddings",
           "/v1/systemone",
           "/v1/images/generations",
           "/v1/images/edits",
           "/v1/files",
           "/v1/files/{id}",
           "/v1/files/{id}/content",
           "/v1/batches",
           "/v1/batches/{id}",
           "/v1/batches/{id}/cancel",
           "/sdapi/v1/samplers",
           "/sdapi/v1/schedulers",
           "/sdapi/v1/progress",
           "/sdapi/v1/interrogate",
           "/sdapi/v1/interrupt",
           "/sdapi/v1/txt2img",
           "/sdapi/v1/img2img",
           "/v1/audio/speech",
           "/v1/audio/transcriptions",
           "/v1/videos",
           "/v1/videos/{id}",
           "/v1/videos/{id}/content",
           "/v1beta/models",
           "/v1beta/models/{model}:generateContent",
           "/v1beta/models/{model}:countTokens",
           "/api/tags",
           "/api/show",
           "/api/version",
           "/llmp/v1/catalog",
           "/llmp/v1/catalog/{id}",
           "/llmp/v1/models",
           "/llmp/v1/models/{id}",
           "/llmp/v1/archive",
           "/llmp/v1/archive/{repo}",
           "/llmp/v1/status",
           "/llmp/v1/warm",
           "/llmp/v1/release",
           "/llmp/v1/continuations/close",
           "/llmp/v1/memory/release",
           "/llmp/v1/models/install",
           "/llmp/v1/jobs",
           "/llmp/v1/jobs/{id}",
           "/llmp/v1/skill.md",
           "/llmp/v1/client-config",
           "/.well-known/mcp/server-card.json",
           "/.well-known/llmp-ca.pem",
           "/mcp",
           "/healthz",
           "/readyz",
           "/metrics",
       }) {
    EXPECT_TRUE(paths.find(required_path).has_value()) << "Missing path: " << required_path;
  }
  const auto sysone_q = root.find("components")
                            ->find("schemas")
                            ->find("SystemOneRequest")
                            ->find("properties")
                            ->find("questions");
  ASSERT_TRUE(sysone_q.has_value());
  ASSERT_TRUE(sysone_q->find("oneOf") && sysone_q->find("oneOf")->is_array());
  EXPECT_EQ(sysone_q->find("oneOf")->size(), 2U);
  EXPECT_THAT(oa_body, HasSubstr("\\\"model\\\": \\\"default\\\""));
}

TEST_F(ServerTest, CatalogEndpointCrossReferencesInstalledModels) {
  backend_.custom_models = std::vector<api::ModelInfo>{
      {.name = "clef-flash", .chat = false, .decision = true},
      {.name = "my-custom-dec",
       .chat = false,
       .source_repo = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
       .decision = true},
  };
  api::ServerOptions opts;
  opts.api_keys = {"sk-cat-key"};
  Stop();
  Start(std::move(opts));

  // Catalog obeys optional auth gate like /v1/models.
  EXPECT_THAT(
      Exchange(std::format("GET /llmp/v1/catalog HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", port_)),
      StartsWith("HTTP/1.1 401 "));

  const std::string resp =
      Exchange(std::format("GET /llmp/v1/catalog HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                           "Authorization: Bearer sk-cat-key\r\n\r\n",
                           port_));
  EXPECT_THAT(resp, StartsWith("HTTP/1.1 200 OK\r\n"));
  auto doc = llmp::base::json::Parse(BodyOf(resp), {.max_depth = 32});
  ASSERT_TRUE(doc.has_value());
  const auto data = doc->root().find("data");
  ASSERT_TRUE(data && data->is_array() && data->size() > 10);
  bool saw_clef_installed = false;
  bool saw_nemotron_installed = false;
  bool saw_uninstalled = false;
  for (std::size_t i = 0; i < data->size(); ++i) {
    const auto e = data->at(i);
    const std::string_view sn = e.find("short_name")->string();
    const std::string_view hf = e.find("huggingface_url")->string();
    EXPECT_THAT(std::string(hf), StartsWith("https://huggingface.co/"));
    if (sn == "clef-flash") {
      saw_clef_installed = e.find("installed")->boolean();
    } else if (sn == "nemotron-3.5-decision-8b-nvfp4") {
      saw_nemotron_installed = e.find("installed")->boolean();
    } else if (sn == "flux.2-klein-9b") {
      saw_uninstalled = !e.find("installed")->boolean();
    }
  }
  EXPECT_TRUE(saw_clef_installed);
  EXPECT_TRUE(saw_nemotron_installed);
  EXPECT_TRUE(saw_uninstalled);
}

TEST_F(ServerTest, EnrichedModelsAndModelByIdMetadata) {
  EXPECT_EQ(api::HuggingFaceUrlForRepo("nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"),
            "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4");
  EXPECT_TRUE(api::HuggingFaceUrlForRepo("invalid-single-segment").empty());
  EXPECT_TRUE(api::HuggingFaceUrlForRepo("org/repo/extra").empty());
  EXPECT_TRUE(api::HuggingFaceUrlForRepo("../evil").empty());

  api::ModelInfo dec;
  dec.name = "nemotron-3.5-decision-8b-nvfp4";
  dec.chat = false;
  dec.decision = true;
  dec.context = 8192;
  dec.max_slots = 4;
  api::ModelInfo chat;
  chat.name = "qwen4-35b-a3b-q4_k_m";
  chat.chat = true;
  chat.context = 32768;
  chat.max_slots = 8;
  chat.tools = true;
  chat.thinking = true;
  chat.vision = true;
  chat.fim = true;
  backend_.custom_models = {dec, chat};

  api::ServerOptions opts;
  opts.default_model = "fast";
  opts.model_aliases = {{"fast", "qwen4-35b-a3b-q4_k_m"}};
  Stop();
  Start(std::move(opts));

  const std::string list_resp =
      Exchange(std::format("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", port_));
  EXPECT_THAT(list_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
  auto list_doc = llmp::base::json::Parse(BodyOf(list_resp), {.max_depth = 32});
  ASSERT_TRUE(list_doc.has_value());
  const auto data = list_doc->root().find("data");
  ASSERT_TRUE(data && data->is_array() && data->size() == 2);

  const auto dec_obj = data->at(0);
  EXPECT_FALSE(dec_obj.find("default")->boolean());
  EXPECT_EQ(dec_obj.find("max_slots")->int64(), 4);
  EXPECT_EQ(dec_obj.find("source_repo")->string(), "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4");
  EXPECT_EQ(dec_obj.find("huggingface_url")->string(),
            "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4");
  EXPECT_EQ(dec_obj.find("format")->string(), "nvfp4");
  ASSERT_TRUE(dec_obj.find("capabilities")->is_object());
  ASSERT_TRUE(dec_obj.find("capabilities")->find("decision_layouts")->is_array());
  EXPECT_EQ(dec_obj.find("capabilities")->find("decision_layouts")->size(), 3U);

  const auto chat_obj = data->at(1);
  EXPECT_TRUE(chat_obj.find("default")->boolean());
  EXPECT_EQ(chat_obj.find("max_slots")->int64(), 8);
  ASSERT_TRUE(chat_obj.find("aliases")->is_array());
  ASSERT_EQ(chat_obj.find("aliases")->size(), 1U);
  EXPECT_EQ(chat_obj.find("aliases")->at(0).string(), "fast");
  EXPECT_EQ(chat_obj.find("huggingface_url")->string(),
            "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF");
  const auto caps = *chat_obj.find("capabilities");
  EXPECT_TRUE(caps.find("streaming")->boolean());
  EXPECT_TRUE(caps.find("tools")->boolean());
  EXPECT_TRUE(caps.find("reasoning")->boolean());
  EXPECT_TRUE(caps.find("json_schema")->boolean());
  EXPECT_TRUE(caps.find("vision")->boolean());
  EXPECT_TRUE(caps.find("fim")->boolean());
  ASSERT_TRUE(caps.find("endpoints")->is_array());
  ASSERT_TRUE(chat_obj.find("supported_parameters")->is_array());

  // GET /v1/models/default resolves to the configured default model.
  const std::string def_resp =
      Exchange(std::format("GET /v1/models/default HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", port_));
  EXPECT_THAT(def_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
  auto def_doc = llmp::base::json::Parse(BodyOf(def_resp), {.max_depth = 32});
  ASSERT_TRUE(def_doc.has_value());
  EXPECT_EQ(def_doc->root().find("id")->string(), "qwen4-35b-a3b-q4_k_m");
  EXPECT_TRUE(def_doc->root().find("default")->boolean());
}

TEST_F(ServerTest, DefaultModelResolvesConfiguredAndFallsBackPerRoute) {
  const auto post = [&](std::string_view path, std::string_view body) {
    return Exchange(
        std::format("POST {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\n"
                    "Content-Length: {}\r\n\r\n{}",
                    path, port_, body.size(), body));
  };

  // Case 1: client.default_model configured (chasing alias chain).
  backend_.custom_models = std::vector<api::ModelInfo>{
      {.name = "chat-a", .chat = true, .context = 4096},
      {.name = "emb-a", .chat = false, .embedding = true},
      {.name = "dec-a", .chat = false, .decision = true},
  };
  api::ServerOptions opts;
  opts.default_model = "primary";
  opts.model_aliases = {{"primary", "chat-a"}};
  Stop();
  Start(std::move(opts));
  EXPECT_THAT(post("/v1/chat/completions",
                   R"({"model":"default","messages":[{"role":"user","content":"hi"}]})"),
              StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(post("/v1/responses", R"({"model":"default","input":"hi"})"),
              StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(
      post("/v1/messages",
           R"({"model":"default","max_tokens":16,"messages":[{"role":"user","content":"hi"}]})"),
      StartsWith("HTTP/1.1 200 OK\r\n"));
  // Incompatible default_model (chat-a) falls back to the first compatible model per route.
  EXPECT_THAT(post("/v1/embeddings", R"({"model":"default","input":["hello"]})"),
              StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(post("/v1/embeddings", R"({"input":["hello"]})"), StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(
      post(
          "/v1/systemone",
          R"({"model":"default","state":"sky is blue","questions":[{"id":"q1","type":"noul","prompt":"blue?"}]})"),
      StartsWith("HTTP/1.1 200 OK\r\n"));

  // Case 2: client.default_model UNSET -> falls back to first compatible model per route.
  backend_.custom_models = std::vector<api::ModelInfo>{
      {.name = "chat-only", .chat = true, .context = 4096},
      {.name = "emb-only", .chat = false, .embedding = true},
      {.name = "dec-only", .chat = false, .decision = true},
      {.name = "img-only", .chat = false, .image = true},
      {.name = "tts-only", .chat = false, .speech = true},
  };
  Stop();
  Start({});
  EXPECT_THAT(post("/v1/chat/completions",
                   R"({"model":"default","messages":[{"role":"user","content":"hi"}]})"),
              StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(post("/v1/embeddings", R"({"model":"default","input":["hello"]})"),
              StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(
      post(
          "/v1/systemone",
          R"({"model":"default","state":"sky is blue","questions":[{"id":"q1","type":"noul","prompt":"blue?"}]})"),
      StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(post("/v1/images/generations", R"({"model":"default","prompt":"a lighthouse"})"),
              StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(post("/v1/audio/speech", R"({"model":"default","input":"hello world"})"),
              StartsWith("HTTP/1.1 200 OK\r\n"));
  // No video model installed -> clean 404.
  EXPECT_THAT(post("/v1/videos", R"({"model":"default","prompt":"waves"})"),
              StartsWith("HTTP/1.1 404 "));
  // Omitted model also falls back cleanly to compatible model when unset.
  EXPECT_THAT(post("/v1/embeddings", R"({"input":["hello"]})"), StartsWith("HTTP/1.1 200 OK\r\n"));
}

TEST_F(ServerTest, InventoryCatalogDetailAndArchiveDiscovery) {
  namespace fs = std::filesystem;
  const fs::path tmp =
      fs::temp_directory_path() / std::format("llmp-w5a-test-{}", static_cast<long>(::getpid()));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  const fs::path store_dir = tmp / "store";
  const fs::path archive_dir = tmp / "archive";

  const std::string art_a = std::string(60, 'a') + "0001";
  const std::string art_b = std::string(60, 'a') + "0002";
  const std::string art_active(64, 'c');
  const std::string sha_qwen(64, '1');
  const std::string sha_match(64, '2');
  const std::string sha_other(64, '3');

  // Seed store_dir with two imported artifacts sharing prefix "aaa...a000".
  fs::create_directories(store_dir / art_a);
  fs::create_directories(store_dir / art_b);
  {
    std::ofstream f(store_dir / art_a / "manifest.json");
    f << std::format(
        R"({{"format":"llmp-artifact","format_version":1,"model":{{"architecture":"qwen4_moe","container":"gguf"}},"source":[{{"name":"Qwen4-35B-A3B-Q4_K_M.gguf","bytes":21000000,"sha256":"{}"}}],"files":[{{"bytes":12345}}]}})",
        sha_qwen);
  }
  {
    std::ofstream f(store_dir / art_b / "manifest.json");
    f << std::format(
        R"({{"format":"llmp-artifact","format_version":1,"model":{{"architecture":"gemma4","container":"safetensors"}},"source":[{{"name":"model.safetensors","bytes":6789,"sha256":"{}"}}],"files":[{{"bytes":6789}}]}})",
        sha_match);
  }

  // Case 1: unmounted/missing archive dir returns 200 OK with available: false.
  api::ServerOptions opts;
  opts.api_keys = {"sk-inv-key"};
  opts.admin_api_keys = {"sk-inv-admin"};
  opts.store_dir = store_dir;
  opts.archive_dir = archive_dir;  // does not exist yet
  opts.default_model = "fast";
  opts.model_aliases = {{"fast", "qwen4-35b-a3b-q4_k_m"}};
  backend_.custom_models = std::vector<api::ModelInfo>{
      {.name = "qwen4-35b-a3b-q4_k_m",
       .chat = true,
       .context = 32768,
       .artifact_id = art_active,
       .architecture = "qwen4_moe",
       .size_bytes = 99999},
  };
  Stop();
  Start(std::move(opts));

  const std::string auth = "Authorization: Bearer sk-inv-key\r\n";
  const auto get = [&](std::string_view target, std::string_view extra = "") {
    return Exchange(
        std::format("GET {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n{}\r\n", target, port_, extra));
  };

  // Auth gate enforced on new endpoints; DELETE remains strictly admin-only.
  EXPECT_THAT(get("/llmp/v1/models"), StartsWith("HTTP/1.1 401 "));
  EXPECT_THAT(get("/llmp/v1/catalog/clef-flash"), StartsWith("HTTP/1.1 401 "));
  EXPECT_THAT(get("/llmp/v1/archive"), StartsWith("HTTP/1.1 401 "));
  EXPECT_THAT(Exchange(std::format("DELETE /llmp/v1/models/{} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                                   "{}\r\n",
                                   art_a, port_, auth)),
              StartsWith("HTTP/1.1 403 "));

  // GET /llmp/v1/models returns active + imported artifacts.
  const std::string inv_resp = get("/llmp/v1/models", auth);
  EXPECT_THAT(inv_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
  auto inv_doc = llmp::base::json::Parse(BodyOf(inv_resp), {.max_depth = 32});
  ASSERT_TRUE(inv_doc.has_value());
  const auto inv_data = inv_doc->root().find("data");
  ASSERT_TRUE(inv_data && inv_data->is_array() && inv_data->size() == 3);
  EXPECT_EQ(inv_data->at(0).find("status")->string(), "active");
  EXPECT_EQ(inv_data->at(0).find("alias")->string(), "qwen4-35b-a3b-q4_k_m");
  EXPECT_TRUE(inv_data->at(0).find("default")->boolean());
  EXPECT_FALSE(inv_data->at(0).find("resident").has_value());
  EXPECT_TRUE(inv_data->at(0).find("capabilities").has_value());
  EXPECT_EQ(inv_data->at(1).find("status")->string(), "imported");
  EXPECT_EQ(inv_data->at(1).find("artifact_id")->string(), art_a);
  EXPECT_EQ(inv_data->at(1).find("bytes")->int64(), 12345);
  EXPECT_FALSE(inv_data->at(1).find("resident").has_value());
  EXPECT_FALSE(inv_data->at(1).find("capabilities").has_value());
  EXPECT_EQ(inv_data->at(2).find("artifact_id")->string(), art_b);
  EXPECT_FALSE(inv_data->at(2).find("capabilities").has_value());

  // GET /llmp/v1/models/{id}: default, alias, URL-encoded id, exact artifact, unique prefix,
  // ambiguous prefix.
  {
    const std::string def_resp = get("/llmp/v1/models/default", auth);
    EXPECT_THAT(def_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
    auto ddoc = llmp::base::json::Parse(BodyOf(def_resp), {.max_depth = 32});
    ASSERT_TRUE(ddoc.has_value());
    EXPECT_EQ(ddoc->root().find("alias")->string(), "qwen4-35b-a3b-q4_k_m");
    EXPECT_TRUE(ddoc->root().find("default")->boolean());
  }
  EXPECT_THAT(get("/llmp/v1/models/fast", auth), StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(get("/llmp/v1/models/qwen4%2D35b%2Da3b%2Dq4_k_m", auth),
              StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(get(std::format("/llmp/v1/models/{}", art_a), auth),
              StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(get(std::format("/llmp/v1/models/{}", art_active.substr(0, 8)), auth),
              StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(get(std::format("/llmp/v1/models/{}", std::string(60, 'a')), auth),
              StartsWith("HTTP/1.1 409 "));
  EXPECT_THAT(get("/llmp/v1/models/nonexistent-id", auth), StartsWith("HTTP/1.1 404 "));

  // Unmounted archive returns 200 OK with available: false and omits server host path.
  const std::string arch_unavail = get("/llmp/v1/archive", auth);
  EXPECT_THAT(arch_unavail, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(BodyOf(arch_unavail), HasSubstr(R"("available":false)"));
  EXPECT_THAT(BodyOf(arch_unavail), HasSubstr(R"("data":[])"));
  EXPECT_EQ(BodyOf(arch_unavail).find("archive_dir"), std::string::npos);

  // Case 2: populate checkpoint archive and verify list, detail, ?repo=, and catalog/{id}.
  const std::string commit = "0123456789abcdef0123456789abcdef01234567";
  const fs::path rev_dir = archive_dir / "hf" / "unsloth" / ("Qwen4-35B-A3B-GGUF@" + commit);
  const fs::path incomplete_dir = archive_dir / "hf" / "Cloudflare" / ("clef-flash@" + commit);
  const fs::path match_dir = archive_dir / "hf" / "org1" / ("ModelA@" + commit);
  const fs::path other_dir = archive_dir / "hf" / "org2" / ("ModelB@" + commit);
  fs::create_directories(rev_dir);
  fs::create_directories(incomplete_dir);  // missing llmp-archive.json -> must be skipped
  fs::create_directories(match_dir);
  fs::create_directories(other_dir);
  {
    std::ofstream f(archive_dir / "llmp-archive-root.json");
    f << R"({"format":"llmp-archive-root","format_version":1})";
  }
  {
    std::ofstream f(rev_dir / "llmp-archive.json");
    f << std::format(
        R"({{"format":"llmp-archive-checkpoint","format_version":1,"origin":"hf",)"
        R"("repo":"unsloth/Qwen4-35B-A3B-GGUF","commit":"{}",)"
        R"("updated":"2026-12-21T00:00:00Z",)"
        R"("hub":{{"license":"apache-2.0","pipeline_tag":"text-generation","gated":false,"base_models":[{{"repo":"Qwen/Qwen4-35B-A3B"}}]}},)"
        R"("files":[{{"path":"Qwen4-35B-A3B-Q4_K_M.gguf","size":21000000,"present":true,"sha256":"{}"}}],)"
        R"("variants":[{{"id":"Q4_K_M","role":"weights","present":true,"bytes":21000000,"detected":{{"container":"gguf","scheme":"gguf:Q4_K_M"}}}}]}})",
        commit, sha_qwen);
  }
  {
    std::ofstream f(match_dir / "llmp-archive.json");
    f << std::format(
        R"({{"format":"llmp-archive-checkpoint","format_version":1,"origin":"hf",)"
        R"("repo":"org1/ModelA","commit":"{}",)"
        R"("files":[{{"path":"model.safetensors","size":6789,"present":true,"sha256":"{}"}}]}})",
        commit, sha_match);
  }
  {
    std::ofstream f(other_dir / "llmp-archive.json");
    f << std::format(
        R"({{"format":"llmp-archive-checkpoint","format_version":1,"origin":"hf",)"
        R"("repo":"org2/ModelB","commit":"{}",)"
        R"("files":[{{"path":"model.safetensors","size":6789,"present":true,"sha256":"{}"}}]}})",
        commit, sha_other);
  }

  const std::string arch_list = get("/llmp/v1/archive", auth);
  EXPECT_THAT(arch_list, StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_EQ(BodyOf(arch_list).find("archive_dir"), std::string::npos);
  auto arch_doc = llmp::base::json::Parse(BodyOf(arch_list), {.max_depth = 32});
  ASSERT_TRUE(arch_doc.has_value());
  EXPECT_TRUE(arch_doc->root().find("available")->boolean());
  const auto arch_data = arch_doc->root().find("data");
  ASSERT_TRUE(arch_data && arch_data->is_array() && arch_data->size() == 3);
  bool saw_qwen = false;
  bool saw_match = false;
  bool saw_other = false;
  for (std::size_t i = 0; i < arch_data->size(); ++i) {
    const auto item = arch_data->at(i);
    const std::string_view repo = item.find("repo")->string();
    EXPECT_NE(repo, "Cloudflare/clef-flash");
    if (repo == "unsloth/Qwen4-35B-A3B-GGUF") {
      saw_qwen = true;
      EXPECT_EQ(item.find("id")->string(), "unsloth/Qwen4-35B-A3B-GGUF@" + commit);
      EXPECT_EQ(item.find("huggingface_url")->string(),
                "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF");
      EXPECT_EQ(item.find("total_bytes")->int64(), 21000000);
      EXPECT_EQ(item.find("files_count")->int64(), 1);
      EXPECT_TRUE(item.find("imported")->boolean());
      ASSERT_EQ(item.find("active_aliases")->size(), 1U);
      EXPECT_EQ(item.find("active_aliases")->at(0).string(), "qwen4-35b-a3b-q4_k_m");
      ASSERT_EQ(item.find("artifact_ids")->size(),
                2U);  // both art_a (by sha256+bytes) and art_active!
    } else if (repo == "org1/ModelA") {
      saw_match = true;
      EXPECT_TRUE(item.find("imported")->boolean());
      ASSERT_EQ(item.find("artifact_ids")->size(), 1U);
      EXPECT_EQ(item.find("artifact_ids")->at(0).string(), art_b);
    } else if (repo == "org2/ModelB") {
      saw_other = true;
      EXPECT_FALSE(item.find("imported")->boolean());
      EXPECT_EQ(item.find("artifact_ids")->size(), 0U);
    }
  }
  EXPECT_TRUE(saw_qwen);
  EXPECT_TRUE(saw_match);
  EXPECT_TRUE(saw_other);

  // Detail via path (with and without @commit) and ?repo= query param.
  for (const std::string_view target : {
           std::string_view("/llmp/v1/archive/unsloth/Qwen4-35B-A3B-GGUF"),
           std::string_view("/llmp/v1/archive?repo=unsloth/Qwen4-35B-A3B-GGUF"),
           std::string_view("/llmp/v1/archive?repo=unsloth%2FQwen4-35B-A3B-GGUF"),
       }) {
    const std::string det = get(target, auth);
    EXPECT_THAT(det, StartsWith("HTTP/1.1 200 OK\r\n")) << target;
    auto ddoc = llmp::base::json::Parse(BodyOf(det), {.max_depth = 32});
    ASSERT_TRUE(ddoc.has_value()) << target;
    ASSERT_TRUE(ddoc->root().find("variants")->is_array());
    ASSERT_EQ(ddoc->root().find("variants")->size(), 1U);
    ASSERT_TRUE(ddoc->root().find("files")->is_array());
    ASSERT_EQ(ddoc->root().find("files")->size(), 1U);
  }
  EXPECT_THAT(get(std::format("/llmp/v1/archive/unsloth/Qwen4-35B-A3B-GGUF@{}", commit), auth),
              StartsWith("HTTP/1.1 200 OK\r\n"));
  EXPECT_THAT(get("/llmp/v1/archive/../secret", auth), StartsWith("HTTP/1.1 400 "));
  EXPECT_THAT(get("/llmp/v1/archive/missing/repo", auth), StartsWith("HTTP/1.1 404 "));

  // GET /llmp/v1/catalog/{id} reports both installed and archived.
  const std::string cat_det = get("/llmp/v1/catalog/qwen4-35b-a3b-q4_k_m", auth);
  EXPECT_THAT(cat_det, StartsWith("HTTP/1.1 200 OK\r\n"));
  auto cdoc = llmp::base::json::Parse(BodyOf(cat_det), {.max_depth = 32});
  ASSERT_TRUE(cdoc.has_value());
  EXPECT_TRUE(cdoc->root().find("installed")->boolean());
  EXPECT_TRUE(cdoc->root().find("archived")->boolean());
  EXPECT_EQ(cdoc->root().find("huggingface_url")->string(),
            "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF");
  ASSERT_TRUE(cdoc->root().find("capabilities")->is_object());
  ASSERT_TRUE(cdoc->root().find("variants")->is_array());
  // Incomplete archive dir (missing llmp-archive.json) is not reported as archived,
  // and catalog sizes match real checkpoints.
  {
    const std::string clef_resp = get("/llmp/v1/catalog/clef-flash", auth);
    EXPECT_THAT(clef_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
    auto cfdoc = llmp::base::json::Parse(BodyOf(clef_resp), {.max_depth = 32});
    ASSERT_TRUE(cfdoc.has_value());
    EXPECT_FALSE(cfdoc->root().find("archived")->boolean());
    EXPECT_EQ(cfdoc->root().find("approx_gib")->number(), "17.8");

    const std::string omni_resp = get("/llmp/v1/catalog/clef-omni", auth);
    EXPECT_THAT(omni_resp, StartsWith("HTTP/1.1 200 OK\r\n"));
    auto codoc = llmp::base::json::Parse(BodyOf(omni_resp), {.max_depth = 32});
    ASSERT_TRUE(codoc.has_value());
    EXPECT_EQ(codoc->root().find("approx_gib")->number(), "65.9");
  }
  EXPECT_THAT(get("/llmp/v1/catalog/does-not-exist", auth), StartsWith("HTTP/1.1 404 "));

  fs::remove_all(tmp, ec);
}
