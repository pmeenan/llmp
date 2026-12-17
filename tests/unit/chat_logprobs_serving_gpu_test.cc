// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// T6a-4: Chat Completions `logprobs` (label `models`; functional, not timing).
// A small served model answers one chat request and a literal completion of
// the same rendered prompt tokens, greedy, on both of the node backend's
// paths (the serial one and the cooperative one the server drives). The
// invariants (docs/experiments/m35-t6a-device-sampling/prereg-chat-logprobs.json,
// third amendment): with one-row prefill chunks (one composition on both
// routes) chat equals the literal route within T6a-3's 3e-5; over servers with
// prefill chunks default, 1 and 8, every chat arm lies within twice the
// literal route's own spread across its arms (its generation and its
// teacher-forced scoring of the same tokens on each), plus 3e-5, of every
// literal arm (none is an independent truth: a regression tripwire across
// compositions, not a quality claim; the literal route clears its branch and
// prefills fresh, and each arm's reuse is printed); the entries' raw bytes
// concatenate to the answer's text exactly (a token that splits a UTF-8
// sequence keeps its bytes); the top lists have the asked count; a request
// with tools is refused. RE-107: two fresh servers at one fixed composition
// score a two-turn conversation, the second turn reusing the first's state,
// bit for bit.

#include <gtest/gtest.h>
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "base/json.h"
#include "expected_error.h"
#include "runtime/service_backend.h"
#include "runtime/serving.h"
#include "v1_frozen.h"

namespace {

namespace rt = llmp::runtime;
namespace api = llmp::runtime::api;
namespace cfg = llmp::config;
namespace fs = std::filesystem;
namespace json = llmp::base::json;

// T6a-3's bound for the device's scores against the host's: the same record,
// the same kernel, so the two routes agree far inside it.
constexpr double kBound = 3e-5;

class CaptureExchange final : public api::Exchange {
 public:
  std::string content, reasoning;
  std::vector<api::TokenLogprob> scores;
  bool Admit(const Admission&) override { return true; }
  bool Next(rt::Phase, std::uint64_t) override { return true; }
  bool Reasoning(std::string_view text) override {
    reasoning.append(text);
    return true;
  }
  bool Content(std::string_view text) override {
    content.append(text);
    return true;
  }
  bool Content(std::string_view text, std::vector<api::TokenLogprob>&& rows) override {
    content.append(text);
    for (auto& row : rows) scores.push_back(std::move(row));
    return true;
  }
  bool Continue() override { return true; }
};

class ChatLogprobsServingGpu : public ::testing::TestWithParam<const char*> {
 protected:
  cfg::NodeConfig config;
  cfg::RuntimeRoles roles;
  rt::ServingOptions options;
  fs::path scratch;
  std::FILE* log = nullptr;
  std::unique_ptr<rt::Server> server;
  std::shared_ptr<rt::RequestMemory> memory;
  rt::Llm* llm = nullptr;
  // The prefill chunk the current server runs (0: the model's default) and
  // how many servers the test started.
  std::uint32_t chunk = 0;
  // No startup kernel race (--no-autotune): with a set prefill chunk (no
  // drafts, Start), the server's composition is fixed (RE-107).
  bool pinned = false;
  int starts = 0;
  long log_read = 0;

  // One arm's scores of one prompt's answer: the token ids and their logprobs.
  struct Arm {
    std::vector<std::int32_t> ids;
    std::vector<double> values;
  };
  // One prompt's arms across the test's compositions.
  struct Sample {
    std::vector<Arm> chat, literal;
  };

  // Every chat arm must lie within twice the literal route's own spread across
  // its arms (plus T6a-3's device bound) of every literal arm, on the id
  // prefix every arm of the prompt shares: a spread taken over the test's
  // prompts, since one short prompt's can be a chance zero.
  static void ExpectWithinSpread(const char* name, const std::vector<Sample>& samples) {
    double spread = 0, distance = 0;
    for (const auto& sample : samples) {
      std::size_t common = SIZE_MAX;
      const auto& base = sample.literal.front().ids;
      for (const auto* arms : {&sample.chat, &sample.literal})
        for (const auto& arm : *arms) {
          std::size_t n = 0;
          while (n < arm.ids.size() && n < base.size() && arm.ids[n] == base[n]) ++n;
          common = std::min(common, n);
        }
      ASSERT_GE(common, 1U);
      const auto far = [&](const Arm& a, const Arm& b) {
        double most = 0;
        for (std::size_t i = 0; i < common; ++i) {
          const double d = std::abs(a.values[i] - b.values[i]);
          if (!std::isfinite(d)) return std::nan("");
          most = std::max(most, d);
        }
        return most;
      };
      for (std::size_t a = 0; a < sample.literal.size(); ++a)
        for (std::size_t b = a + 1; b < sample.literal.size(); ++b) {
          const double d = far(sample.literal[a], sample.literal[b]);
          ASSERT_TRUE(std::isfinite(d));
          spread = std::max(spread, d);
        }
      for (const auto& mine : sample.chat)
        for (const auto& theirs : sample.literal) {
          const double d = far(mine, theirs);
          ASSERT_TRUE(std::isfinite(d));
          distance = std::max(distance, d);
        }
    }
    std::printf("[%s] literal spread %.3g, chat distance %.3g, allowed %.3g\n", name, spread,
                distance, (2 * spread) + kBound);
    EXPECT_LE(distance, (2 * spread) + kBound);
  }

  // Each prompt on servers with prefill chunks default, 1 and 8.
  void Run(bool cooperative, const std::vector<std::pair<std::string_view, std::uint32_t>>& cases) {
    std::vector<Sample> samples(cases.size());
    for (const std::uint32_t rows : {0U, 1U, 8U}) {
      if (rows != chunk) Restart(rows);
      if (HasFatalFailure()) return;
      for (std::size_t i = 0; i < cases.size(); ++i) {
        Compare(cooperative, cases[i].first, cases[i].second, samples[i]);
        if (HasFatalFailure()) return;
      }
    }
    ExpectWithinSpread(GetParam(), samples);
  }

  void Start() {
    const auto id = llmp::test_support::V1IdNamed(GetParam());
    ASSERT_TRUE(id) << "no published v1 " << GetParam() << " in " << llmp::test_support::V1Store();
    ++starts;
    roles.installed = llmp::test_support::V1Store();
    roles.spill = scratch / std::format("spill-{}", starts);
    roles.state = scratch / std::format("state-{}", starts);
    for (const auto& path : {roles.spill, roles.state}) {
      ASSERT_TRUE(fs::create_directory(path));
      ASSERT_EQ(chmod(path.c_str(), 0700), 0);
    }
    config.models.clear();
    cfg::ModelEntry entry;
    entry.name = "m";
    entry.artifact = *id;
    entry.overrides["context"] = std::int64_t{4096};
    entry.overrides["max_slots"] = std::int64_t{2};
    if (chunk != 0) {
      entry.overrides["prefill_chunk"] = std::int64_t{chunk};
      // A drafter's or history copy's verify takes rows a narrow chunk's
      // stages do not hold (startup refuses it); greedy decode is the same
      // tokens without either.
      entry.overrides["speculation"] = false;
      entry.overrides["history_rows"] = std::int64_t{0};
    }
    options.autotune = !pinned;
    config.models.push_back(std::move(entry));
    server = std::make_unique<rt::Server>(config, roles, options, log);
    const auto started = server->Start(false);
    ASSERT_TRUE(started) << (started ? "" : started.error());
    llm = dynamic_cast<rt::Llm*>(server->Find("m"));
    ASSERT_NE(llm, nullptr);
  }

  void Stop() {
    llm = nullptr;
    if (!server) return;
    const auto down = server->TearDown();
    EXPECT_TRUE(down) << llmp::test_support::Failed(down).value_or("");
    server.reset();
  }

  void Restart(std::uint32_t rows) {
    Stop();
    chunk = rows;
    Start();
  }

  void SetUp() override {
    LLMP_SKIP_UNLESS_PUBLISHED(GetParam());
    std::error_code error;
    // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
    const char* base = std::getenv("LLMP_TEST_SCRATCH");
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    fs::create_directories(root, error);
    std::string name = (root / "chat-logprobs-XXXXXX").string();
    ASSERT_NE(mkdtemp(name.data()), nullptr);
    scratch = name;
    log = std::tmpfile();
    ASSERT_NE(log, nullptr);
    Start();
    if (HasFatalFailure()) return;
    memory = std::make_shared<rt::RequestMemory>(rt::kRequestMemoryFloor);
  }
  void TearDown() override {
    Stop();
    if (log != nullptr) (void)std::fclose(log);
    std::error_code error;
    if (!scratch.empty()) fs::remove_all(scratch, error);
  }

  static api::ChatRequest Chat(std::string_view user, std::uint32_t top, std::uint32_t tokens) {
    std::string quoted;
    json::AppendQuoted(user, quoted);
    auto request = api::ParseChatRequest(
        std::format(R"({{"model":"m","messages":[{{"role":"user","content":{}}}],)"
                    R"("max_tokens":{},"temperature":0,"logprobs":true,"top_logprobs":{}}})",
                    quoted, tokens, top));
    EXPECT_TRUE(request) << (request ? "" : request.error().message);
    return request ? std::move(*request) : api::ChatRequest{};
  }

  // One request to its end on the cooperative path, as the server drives it.
  template <typename Request>
  std::expected<api::Completion, api::Error> Cooperative(rt::service_detail::NodeBackend& backend,
                                                         const Request& request,
                                                         CaptureExchange& exchange) {
    api::CooperativeBackend::Request start{.options = [&]() -> const api::ChatRequest& {
      if constexpr (std::is_same_v<Request, api::CompletionRequest>)
        return request.options;
      else
        return request;
    }()};
    if constexpr (std::is_same_v<Request, api::CompletionRequest>) start.literal = &request;
    auto started = backend.Start(start, exchange);
    if (!started) return std::unexpected(started.error());
    if (!*started)
      return std::unexpected(api::Error{
          .status = 503, .type = "server_error", .message = "deferred", .param = "", .code = ""});
    auto work = std::move(*started);
    while (!work->terminal()) {
      const std::array<api::CooperativeBackend::Work*, 1> owners{work.get()};
      const auto unit = backend.NextUnit(owners);
      if (!unit) {
        ADD_FAILURE() << unit.error();
        break;
      }
      const auto advanced = backend.Advance(owners);
      if (!advanced) {
        ADD_FAILURE() << advanced.error();
        break;
      }
    }
    auto retired = backend.Retire(*work);
    if (!retired.references_retired) std::abort();
    return std::move(retired.result);
  }

  // The reuse the requests since the last call took ("keeps K of N prompt
  // tokens (kind)" lines of the server's log), joined, for the record.
  std::string Reused() {
    std::string text, kept;
    (void)std::fflush(log);
    (void)std::fseek(log, log_read, SEEK_SET);
    for (int c = std::fgetc(log); c != EOF; c = std::fgetc(log))
      text.push_back(static_cast<char>(c));
    log_read = std::ftell(log);
    for (std::size_t at = 0; at < text.size();) {
      const std::size_t end = std::min(text.find('\n', at), text.size());
      const std::string_view line(text.data() + at, end - at);
      if (const auto keeps = line.find(" keeps "); keeps != std::string_view::npos)
        kept += std::format("{}[{}]", kept.empty() ? "" : " ", line.substr(keeps + 7));
      at = end + 1;
    }
    return kept;
  }

  // Chat against literal, one path, one composition; the arms go to `sample`.
  void Compare(bool cooperative, std::string_view user, std::uint32_t top, Sample& sample) {
    SCOPED_TRACE(std::format("{} path, top {}, prefill chunk {}, prompt '{}'",
                             cooperative ? "cooperative" : "serial", top, chunk, user));
    rt::service_detail::NodeBackend backend(*server, config, memory, log);
    (void)Reused();
    constexpr std::uint32_t kTokens = 12;
    const auto chat = Chat(user, top, kTokens);
    CaptureExchange probe;
    auto prompt = rt::service_detail::PrepareChat(*llm, chat, probe, *memory);
    ASSERT_TRUE(prompt) << prompt.error().message;
    CaptureExchange chat_out;
    auto chat_done =
        cooperative ? Cooperative(backend, chat, chat_out) : backend.Complete(chat, chat_out);
    ASSERT_TRUE(chat_done) << chat_done.error().message;
    backend.AfterResponse();
    const std::string chat_reuse = Reused();
    ASSERT_FALSE(chat_out.scores.empty());
    EXPECT_TRUE(chat_out.reasoning.empty());

    api::CompletionRequest literal;
    literal.options.model = "m";
    literal.options.max_tokens = kTokens;
    literal.options.temperature = 0;
    literal.options.sent = api::ChatRequest::kSentTemperature;
    literal.token_ids = prompt->tokens();
    literal.logprobs = top;
    CaptureExchange literal_out;
    auto literal_done = cooperative ? Cooperative(backend, literal, literal_out)
                                    : backend.Complete(literal, literal_out);
    ASSERT_TRUE(literal_done) << literal_done.error().message;
    backend.AfterResponse();
    const std::string literal_reuse = Reused();
    // The literal route also scores the stop token the chat route leaves out.
    const auto& rows = literal_done->literal.logprobs;
    ASSERT_GE(rows.size(), 1U);
    // A third arm on the same context: the literal route's prompt scoring of
    // the prompt followed by the tokens chat generated (teacher forced).
    std::vector<std::int32_t> forced = prompt->tokens();
    for (const auto& mine : chat_out.scores) forced.push_back(mine.id);
    api::CompletionRequest scoring;
    scoring.options.model = "m";
    scoring.options.max_tokens = 0;
    scoring.token_ids = forced;
    scoring.prompt_logprobs = top;
    CaptureExchange scoring_out;
    auto scoring_done = cooperative ? Cooperative(backend, scoring, scoring_out)
                                    : backend.Complete(scoring, scoring_out);
    ASSERT_TRUE(scoring_done) << scoring_done.error().message;
    backend.AfterResponse();
    const std::string teacher_reuse = Reused();
    const auto& teacher = scoring_done->literal.prompt_logprobs;
    ASSERT_EQ(teacher.size(), forced.size());

    // The three arms run the same token ids from position 0 through different
    // compositions (the chat prompt prefills in chunks split at its stable
    // boundary, the literal prompt whole, the teacher-forced one as scoring
    // rows), so their values differ by that arithmetic, not by the route
    // (rule 11). With one-row chunks the routes' compositions are one, and
    // chat must equal the literal route's generation exactly (within T6a-3's
    // bound) up to the first near-tie flip.
    const std::size_t prompt_size = prompt->tokens().size();
    Arm chat_arm, literal_arm, teacher_arm;
    for (const auto& mine : chat_out.scores) {
      ASSERT_TRUE(mine.logprob);
      const auto& t = teacher[prompt_size + chat_arm.ids.size()];
      ASSERT_TRUE(t.logprob);
      chat_arm.ids.push_back(mine.id);
      chat_arm.values.push_back(*mine.logprob);
      teacher_arm.ids.push_back(mine.id);
      teacher_arm.values.push_back(*t.logprob);
    }
    for (const auto& row : rows) {
      ASSERT_TRUE(row.logprob);
      literal_arm.ids.push_back(row.id);
      literal_arm.values.push_back(*row.logprob);
    }
    std::size_t common = 0;
    double chat_literal = 0;
    while (common < chat_arm.ids.size() && common < literal_arm.ids.size() &&
           chat_arm.ids[common] == literal_arm.ids[common]) {
      chat_literal =
          std::max(chat_literal, std::abs(chat_arm.values[common] - literal_arm.values[common]));
      ++common;
    }
    ASSERT_GE(common, 1U);
    std::printf(
        "[%s] %s top %u chunk %u: prompt %zu tokens (stable boundary %u, prefix boundary %u), "
        "%zu of %zu tokens common, chat/literal %.3g; reuse chat %s, literal %s, teacher %s\n",
        GetParam(), cooperative ? "cooperative" : "serial", top, chunk, prompt_size,
        prompt->stable_boundary, prompt->prefix_boundary, common, chat_arm.ids.size(), chat_literal,
        chat_reuse.c_str(), literal_reuse.c_str(), teacher_reuse.c_str());
    if (chunk == 1) {
      EXPECT_EQ(common, chat_arm.ids.size());
      EXPECT_LE(chat_literal, kBound);
    }
    sample.chat.push_back(std::move(chat_arm));
    sample.literal.push_back(std::move(literal_arm));
    sample.literal.push_back(std::move(teacher_arm));

    std::string joined;
    for (std::size_t i = 0; i < chat_out.scores.size(); ++i) {
      const auto& mine = chat_out.scores[i];
      SCOPED_TRACE(std::format("token {}", i));
      ASSERT_TRUE(mine.logprob);
      EXPECT_TRUE(std::isfinite(*mine.logprob));
      EXPECT_LE(*mine.logprob, 1e-9);
      ASSERT_EQ(mine.top.size(), top);
      // Greedy takes the most likely token: its own score is the top one's.
      if (top > 0) {
        EXPECT_EQ(mine.top[0].id, mine.id);
        EXPECT_NEAR(*mine.logprob, mine.top[0].logprob, kBound);
        for (std::size_t j = 1; j < top; ++j)
          EXPECT_LE(mine.top[j].logprob, mine.top[j - 1].logprob);
      }
      for (const auto& entry : mine.top) EXPECT_FALSE(entry.raw.empty() && !entry.token.empty());
      joined += mine.raw;
    }
    // The raw bytes are the answer's text exactly (no stop string, no
    // dropped whitespace here: the tokens are the whole answer).
    EXPECT_EQ(joined, chat_out.content);

    // The non-streaming body parses back to the same entries.
    const api::Usage usage{.prompt_tokens = 1, .completion_tokens = 1};
    const std::string body =
        api::CompletionJson("c", 1, "m", chat_out.content, std::nullopt, api::Finish::kStop, usage,
                            {}, {}, &chat_out.scores);
    auto doc = json::Parse(body);
    ASSERT_TRUE(doc.has_value()) << body;
    const auto entries =
        doc->root().find("choices")->at(0).find("logprobs")->find("content").value();
    ASSERT_EQ(entries.size(), chat_out.scores.size());
    std::string bytes;
    for (std::size_t i = 0; i < entries.size(); ++i) {
      const auto list = entries.at(i).find("bytes").value();
      for (std::size_t b = 0; b < list.size(); ++b)
        bytes.push_back(static_cast<char>(*list.at(b).int64()));
      EXPECT_EQ(entries.at(i).find("top_logprobs")->size(), top);
    }
    EXPECT_EQ(bytes, chat_out.content);
  }
};

TEST_P(ChatLogprobsServingGpu, SerialRouteEqualsTheLiteralRoutesRows) {
  Run(false, {{"Name three fruits, one per line.", 3},
              {"Write the word cafe with an accent, then 日本語 and a heart emoji.", 5}});
}

TEST_P(ChatLogprobsServingGpu, CooperativeRouteEqualsTheLiteralRoutesRows) {
  Run(true, {{"Name three fruits, one per line.", 3},
             {"Write the word cafe with an accent, then 日本語 and a heart emoji.", 5}});
}

TEST_P(ChatLogprobsServingGpu, NoTopListsAndTheDeviceMostAreServed) {
  Run(false, {{"Say hello.", 0}, {"Say hello.", 20}});
}

TEST_P(ChatLogprobsServingGpu, ToolsAreRefusedNotScoredWithForcedTokens) {
  auto request = api::ParseChatRequest(
      R"({"model":"m","messages":[{"role":"user","content":"hi"}],"logprobs":true,)"
      R"("tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]})");
  ASSERT_TRUE(request) << request.error().message;
  CaptureExchange exchange;
  auto prompt = rt::service_detail::PrepareChat(*llm, *request, exchange, *memory);
  ASSERT_FALSE(prompt);
  EXPECT_EQ(prompt.error().status, 400);
  EXPECT_EQ(prompt.error().param, "logprobs");
}

// RE-107: two fresh servers (fresh state directories, as fresh processes
// have) at one fixed composition answer the same conversation with the same
// bits: a prompt of over 2,048 tokens prefilled in one chunk, greedy decode, then a
// second turn that keeps the first's history and prefills only its new rows.
// Reproducibility at a fixed composition is an invariant (AGENTS.md rule 11),
// so this check is exact. The composition is fixed by pinning the runtime's
// timed choices: the startup kernel race (its winners differ between
// processes), history-copy drafts (a step's rows follow measured verify
// costs, and verify rows are not one-row decode's bits without exact_verify,
// D-092) and the adaptive prefill chunk. Left on, the first two moved the
// logits while the greedy tokens held.
TEST_P(ChatLogprobsServingGpu, FreshServersAtAFixedCompositionScoreBitForBit) {
  constexpr std::uint32_t kTop = 20, kTokens = 48;
  std::string records;
  for (int i = 0; i < 100; ++i)
    records += std::format("Record {}: sensor S{} read {} units at {:02}:00, status {}.\n", i,
                           i % 7, (i * 37) % 1000, i % 24, i % 3 == 0 ? "ok" : "check");
  const auto message = [](std::string_view role, std::string_view text) {
    std::string quoted;
    json::AppendQuoted(text, quoted);
    return std::format(R"({{"role":"{}","content":{}}})", role, quoted);
  };
  const auto request = [&](const std::string& messages) {
    auto parsed = api::ParseChatRequest(std::format(
        R"({{"model":"m","messages":[{}],"max_tokens":{},"temperature":0,"logprobs":true,)"
        R"("top_logprobs":{}}})",
        messages, kTokens, kTop));
    EXPECT_TRUE(parsed) << (parsed ? "" : parsed.error().message);
    return parsed ? std::move(*parsed) : api::ChatRequest{};
  };
  struct Turn {
    std::vector<api::TokenLogprob> scores;
    std::uint32_t cached = 0;
  };
  std::array<std::array<Turn, 2>, 2> runs;
  pinned = true;
  for (auto& run : runs) {
    Restart(4096);
    if (HasFatalFailure()) return;
    rt::service_detail::NodeBackend backend(*server, config, memory, log);
    std::string messages =
        message("user", records + "\nList the first ten records exactly as written.");
    for (std::size_t t = 0; t < run.size(); ++t) {
      SCOPED_TRACE(std::format("server {}, turn {}", starts, t));
      CaptureExchange out;
      auto done = backend.Complete(request(messages), out);
      ASSERT_TRUE(done) << done.error().message;
      backend.AfterResponse();
      ASSERT_FALSE(out.scores.empty());
      run[t] = {.scores = std::move(out.scores), .cached = done->cached_tokens};
      messages += "," + message("assistant", out.content) + "," +
                  message("user", "Now list records 40 to 45 exactly as written.");
    }
    std::printf("[%s] server %d: turns keep %u and %u prompt tokens, answer %zu and %zu tokens\n",
                GetParam(), starts, run[0].cached, run[1].cached, run[0].scores.size(),
                run[1].scores.size());
    // The second turn kept the first's state: only its new rows ran.
    EXPECT_GT(run[1].cached, 2000U);
  }
  for (std::size_t t = 0; t < runs[0].size(); ++t) {
    SCOPED_TRACE(std::format("turn {}", t));
    EXPECT_EQ(runs[0][t].cached, runs[1][t].cached);
    const auto& a = runs[0][t].scores;
    const auto& b = runs[1][t].scores;
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      SCOPED_TRACE(std::format("token {}", i));
      ASSERT_EQ(a[i].id, b[i].id);
      ASSERT_TRUE(a[i].logprob && b[i].logprob);
      EXPECT_EQ(*a[i].logprob, *b[i].logprob);
      ASSERT_EQ(a[i].top.size(), kTop);
      ASSERT_EQ(b[i].top.size(), kTop);
      for (std::size_t j = 0; j < kTop; ++j) {
        EXPECT_EQ(a[i].top[j].id, b[i].top[j].id) << "rank " << j;
        EXPECT_EQ(a[i].top[j].logprob, b[i].top[j].logprob) << "rank " << j;
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Formats, ChatLogprobsServingGpu,
                         ::testing::Values("qwen2-fp16", "llama32-1b-q8_0", "qwen2-exl3-4.0"),
                         [](const auto& info) {
                           std::string name = info.param;
                           std::ranges::replace_if(
                               name,
                               [](char c) { return !std::isalnum(static_cast<unsigned char>(c)); },
                               '_');
                           return name;
                         });

}  // namespace
