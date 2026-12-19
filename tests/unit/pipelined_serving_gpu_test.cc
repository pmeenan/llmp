// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The pipelined decode step through the serving cohort (M6 F48; label
// `models`, functional, not timing): one Llama 3.2 1B artifact, its chat
// requests driven by the node backend's cooperative path as the chat route
// drives them, with history copies off (`history_rows` 0), so every decode
// unit is a plain one. A greedy request without stop strings, alone (C1) or
// beside others (C4), leaves each decode step's successor in flight while
// the driver returns between units: the runner claims a pipelined step for
// nearly every decode step (ModelRunner::pipelined_hits), and the output is
// the one the same request makes without pipelining (a stop string that
// never matches turns it off, service_cohort.cc). With history copies on
// (the default) a plain wave does not pipeline (Llm::RunPlain's
// `!speculative_`; docs/experiments/pipelined-decode-serving, RE-129).

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "expected_error.h"
#include "runtime/service_backend.h"
#include "runtime/serving.h"
#include "v1_frozen.h"

namespace {

namespace rt = llmp::runtime;
namespace api = llmp::runtime::api;
namespace cfg = llmp::config;
namespace fs = std::filesystem;
using Work = api::CooperativeBackend::Work;

class TextExchange final : public api::Exchange {
 public:
  std::string text;
  bool Admit(const Admission&) override { return true; }
  bool Next(rt::Phase, std::uint64_t) override { return true; }
  bool Reasoning(std::string_view piece) override {
    text.append(piece);
    return true;
  }
  bool Content(std::string_view piece) override {
    text.append(piece);
    return true;
  }
  bool Continue() override { return true; }
};

struct Turn {
  api::ChatRequest request;
  TextExchange exchange;
  std::unique_ptr<Work> work;
  std::expected<api::Completion, api::Error> result = std::unexpected(api::Error{});
  bool done = false;
};

constexpr int kTokens = 64;

class PipelinedServingGpu : public ::testing::Test {
 protected:
  void SetUp() override {
    // Either Llama 3.2 1B artifact; skipped when the store holds neither
    // (models are not pinned on every host).
    const fs::path store = llmp::test_support::V1Store();
    std::error_code error;
    std::optional<std::string> id;
    for (const char* name : {"llama32-1b-q4_k_m", "llama32-1b-q8_0"}) {
      if (auto named = llmp::test_support::V1IdNamed(name);
          named && fs::is_directory(store / *named, error)) {
        id = std::move(named);
        break;
      }
    }
    if (!id) GTEST_SKIP() << "no staged Llama 3.2 1B v1 artifact in " << store;
    // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
    const char* base = std::getenv("LLMP_TEST_SCRATCH");
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    fs::create_directories(root, error);
    std::string name = (root / "pipelined-serving-XXXXXX").string();
    ASSERT_NE(mkdtemp(name.data()), nullptr);
    scratch_ = name;
    log_ = std::tmpfile();
    ASSERT_NE(log_, nullptr);
    roles_.installed = store;
    roles_.spill = scratch_ / "spill";
    roles_.state = scratch_ / "state";
    for (const auto& path : {roles_.spill, roles_.state}) {
      ASSERT_TRUE(fs::create_directory(path));
      ASSERT_EQ(chmod(path.c_str(), 0700), 0);
    }
    cfg::ModelEntry entry;
    entry.name = "m";
    entry.artifact = *id;
    entry.overrides["context"] = std::int64_t{4096};
    entry.overrides["max_slots"] = std::int64_t{4};
    entry.overrides["history_rows"] = std::int64_t{0};  // every decode unit plain
    config_.models.push_back(std::move(entry));
    server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_);
    const auto started = server_->Start(false);
    ASSERT_TRUE(started) << (started ? "" : started.error());
    llm_ = dynamic_cast<rt::Llm*>(server_->Find("m"));
    ASSERT_NE(llm_, nullptr);
    ASSERT_FALSE(llm_->speculative());
    memory_ = std::make_shared<rt::RequestMemory>(rt::kRequestMemoryFloor);
    backend_ = std::make_unique<rt::service_detail::NodeBackend>(*server_, config_, memory_, log_);
  }
  void TearDown() override {
    backend_.reset();
    if (server_) {
      const auto down = server_->TearDown();
      EXPECT_TRUE(down) << llmp::test_support::Failed(down).value_or("");
      server_.reset();
    }
    if (log_ != nullptr) (void)std::fclose(log_);
    std::error_code error;
    if (!scratch_.empty()) fs::remove_all(scratch_, error);
  }

  // A new server and backend in place of the running ones: no conversation
  // state retained from an earlier run.
  void Restart() {
    backend_.reset();
    llm_ = nullptr;
    const auto down = server_->TearDown();
    // Gone before the next server opens the same spill and state paths, and
    // not torn down again by TearDown if the assertion fails.
    server_.reset();
    ASSERT_TRUE(down) << llmp::test_support::Failed(down).value_or("");
    server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_);
    const auto started = server_->Start(false);
    ASSERT_TRUE(started) << (started ? "" : started.error());
    llm_ = dynamic_cast<rt::Llm*>(server_->Find("m"));
    ASSERT_NE(llm_, nullptr);
    backend_ = std::make_unique<rt::service_detail::NodeBackend>(*server_, config_, memory_, log_);
  }

  // `c` greedy requests together through the route's loop (admission FIFO,
  // retirement, then one unit over every live member, as
  // Server::ServeCooperative runs it); `stop`, if not empty, a stop string
  // each request carries. Each request's text, in order.
  std::vector<std::string> Serve(int c, std::string_view stop = {}) {
    std::vector<std::unique_ptr<Turn>> turns;
    std::vector<std::size_t> waiting;
    for (int i = 0; i < c; ++i) {
      turns.push_back(std::make_unique<Turn>());
      auto request = api::ParseChatRequest(std::format(
          R"({{"model":"m","messages":[{{"role":"user","content":"Write a long story about )"
          R"(a lighthouse keeper, version {}."}}],"max_tokens":{},"temperature":0{}}})",
          i, kTokens, stop.empty() ? std::string() : std::format(R"(,"stop":["{}"])", stop)));
      EXPECT_TRUE(request) << request.error().message;
      if (!request) return {};
      turns.back()->request = std::move(*request);
      waiting.push_back(static_cast<std::size_t>(i));
    }
    for (int units = 0;; ++units) {
      EXPECT_LT(units, 4000) << "the cohort did not finish";
      if (units >= 4000) return {};
      for (auto& turn : turns) {
        if (turn->done || turn->work == nullptr || !turn->work->terminal()) continue;
        auto retired = backend_->Retire(*turn->work);
        if (!retired.references_retired) std::abort();
        turn->result = std::move(retired.result);
        turn->done = true;
        backend_->AfterResponse();
      }
      while (!waiting.empty()) {
        Turn& turn = *turns[waiting.front()];
        auto begun = backend_->Start({.options = turn.request}, turn.exchange);
        EXPECT_TRUE(begun) << begun.error().message;
        if (!begun || *begun == nullptr) break;
        turn.work = std::move(*begun);
        waiting.erase(waiting.begin());
      }
      std::vector<Work*> live;
      for (const auto& turn : turns)
        if (!turn->done && turn->work != nullptr) live.push_back(turn->work.get());
      if (live.empty()) break;
      const auto unit = backend_->NextUnit(live);
      EXPECT_TRUE(unit) << unit.error();
      if (!unit) return {};
      const auto advanced = backend_->Advance(live);
      EXPECT_TRUE(advanced) << advanced.error();
      if (!advanced) return {};
    }
    std::vector<std::string> texts;
    for (const auto& turn : turns) {
      EXPECT_TRUE(turn->result) << turn->result.error().message;
      // Each request decodes to its bound, so every step after the first is
      // one the pipeline could claim.
      if (turn->result) EXPECT_EQ(turn->result->completion_tokens, std::uint32_t{kTokens});
      // Each prompt computed whole: a prompt reusing another run's retained
      // state runs its last rows alone, another composition (not bit-exact).
      if (turn->result) EXPECT_EQ(turn->result->cached_tokens, 0U);
      texts.push_back(turn->exchange.text);
    }
    return texts;
  }

  std::uint64_t Hits() const { return llm_->runner().pipelined_hits(); }

  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  fs::path scratch_;
  std::FILE* log_ = nullptr;
  std::unique_ptr<rt::Server> server_;
  rt::Llm* llm_ = nullptr;
  std::shared_ptr<rt::RequestMemory> memory_;
  std::unique_ptr<rt::service_detail::NodeBackend> backend_;
};

// C1 and C4: the decode steps claim the steps left in flight across the
// driver's units (all but the bootstrap and the last, with one token left),
// and each output is its unpipelined one.
TEST_F(PipelinedServingGpu, PlainDecodePipelinesThroughTheCohortAsUnpipelined) {
  for (const int c : {1, 4}) {
    SCOPED_TRACE(std::format("C{}", c));
    // A stop string that never matches turns the pipelined step off. Each
    // run on a new server: the same prompts again would reuse the first
    // run's retained conversations (M6 R4), another composition.
    Restart();
    const std::uint64_t before_off = Hits();
    const auto off = Serve(c, "~~never~~");
    EXPECT_EQ(Hits(), before_off);
    Restart();
    const std::uint64_t before = Hits();
    const auto on = Serve(c);
    // One claim a wave: kTokens - 1 decode steps, less the bootstrap and the
    // last (measured on GB10: 126 of 127 at 128 tokens, C1 and C4).
    EXPECT_GE(Hits() - before, std::uint64_t{kTokens - 4});
    ASSERT_EQ(on.size(), off.size());
    for (std::size_t i = 0; i < on.size(); ++i) {
      EXPECT_FALSE(on[i].empty());
      EXPECT_EQ(on[i], off[i]) << "request " << i;
    }
  }
}

}  // namespace
