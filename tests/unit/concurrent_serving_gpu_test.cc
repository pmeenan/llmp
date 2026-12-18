// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Concurrent cohorts on real weights (M6 P4b, D-144; label `models`,
// functional, not timing): two published Qwen2.5 0.5B artifacts (FP16 and
// EXL3 4.0 bpw) that fit together on one server, the node backend's
// cooperative path driving both models' chat requests in one set of works,
// as the chat route does once both are active. Each model's cohort is its
// own lane on its own workspace: the lanes' units interleave, each request
// reports that it ran concurrently, and each model's greedy output is the
// one its request makes alone (the same composition per model, so the same
// result: no cross-request or cross-model leak). A lane that ends (a
// cancellation mid-cohort) lets its model's idle state go to the reclaim
// order while the other lane runs on to its reference.

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <memory>
#include <set>
#include <span>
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
  std::uint64_t admitted_swap_bytes = 0;  // Admission::swap_bytes
  std::uint64_t swap_unit_bytes = 0;      // a kSwap unit's allowance (Next)
  bool Admit(const Admission& admission) override {
    admitted_swap_bytes = admission.swap_bytes;
    return true;
  }
  bool Next(rt::Phase phase, std::uint64_t bytes) override {
    if (phase == rt::Phase::kSwap) swap_unit_bytes = bytes;
    return true;
  }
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

// One request in flight: its parsed request (borrowed by its work until
// retirement), its exchange, its work and its result.
struct Turn {
  api::ChatRequest request;
  TextExchange exchange;
  std::unique_ptr<Work> work;
  std::expected<api::Completion, api::Error> result = std::unexpected(api::Error{});
  bool done = false;
};

class ConcurrentServingGpu : public ::testing::Test {
 protected:
  void SetUp() override {
    LLMP_SKIP_UNLESS_PUBLISHED("qwen2-fp16", "qwen2-exl3-4.0");
    const auto a = llmp::test_support::V1IdNamed("qwen2-fp16");
    const auto b = llmp::test_support::V1IdNamed("qwen2-exl3-4.0");
    ASSERT_TRUE(a && b) << "the pinned map names qwen2-fp16 and qwen2-exl3-4.0";
    std::error_code error;
    // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
    const char* base = std::getenv("LLMP_TEST_SCRATCH");
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    fs::create_directories(root, error);
    std::string name = (root / "concurrent-serving-XXXXXX").string();
    ASSERT_NE(mkdtemp(name.data()), nullptr);
    scratch_ = name;
    log_ = std::tmpfile();
    ASSERT_NE(log_, nullptr);
    roles_.installed = llmp::test_support::V1Store();
    roles_.spill = scratch_ / "spill";
    roles_.state = scratch_ / "state";
    for (const auto& path : {roles_.spill, roles_.state}) {
      ASSERT_TRUE(fs::create_directory(path));
      ASSERT_EQ(chmod(path.c_str(), 0700), 0);
    }
    for (const auto& [alias, id] : {std::pair{"a", *a}, std::pair{"b", *b}}) {
      cfg::ModelEntry entry;
      entry.name = alias;
      entry.artifact = id;
      entry.overrides["context"] = std::int64_t{4096};
      entry.overrides["max_slots"] = std::int64_t{2};
      config_.models.push_back(std::move(entry));
    }
    options_.interleaved_lanes = true;  // the measurement arm (off by default)
    server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_);
    const auto started = server_->Start(false);
    ASSERT_TRUE(started) << (started ? "" : started.error());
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

  // A new server and backend in place of the running ones.
  void Restart() {
    backend_.reset();
    const auto down = server_->TearDown();
    ASSERT_TRUE(down) << llmp::test_support::Failed(down).value_or("");
    server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_);
    const auto started = server_->Start(false);
    ASSERT_TRUE(started) << started.error();
    backend_ = std::make_unique<rt::service_detail::NodeBackend>(*server_, config_, memory_, log_);
  }

  // Starts a greedy chat request of `alias` on the cooperative path.
  void Begin(Turn& turn, std::string_view alias, std::string_view user, int max_tokens = 24) {
    auto request = api::ParseChatRequest(std::format(
        R"({{"model":"{}","messages":[{{"role":"user","content":"{}"}}],"max_tokens":{},)"
        R"("temperature":0}})",
        alias, user, max_tokens));
    ASSERT_TRUE(request) << request.error().message;
    turn.request = std::move(*request);
    auto started = backend_->Start({.options = turn.request}, turn.exchange);
    ASSERT_TRUE(started) << started.error().message;
    ASSERT_NE(*started, nullptr) << alias << "'s request was deferred";
    turn.work = std::move(*started);
  }

  // The route's loop over `turns` (Server::ServeCooperative): terminal
  // members retire first, then one unit over every live member, until all
  // are done; `after` runs between units with the unit's count.
  void Drive(std::span<Turn* const> turns, const std::function<void(int)>& after = {}) {
    // A failed assertion leaves the loop early: its unfinished turns are
    // cancelled and retired (or, not terminal, leaked) so no owner is freed
    // before retirement.
    struct Unfinished {
      ConcurrentServingGpu& test;
      std::span<Turn* const> turns;
      ~Unfinished() {
        for (Turn* turn : turns) {
          if (turn->done) continue;
          turn->work->Cancel();
          if (!turn->work->terminal()) {
            (void)turn->work.release();
            continue;
          }
          if (!test.backend_->Retire(*turn->work).references_retired) std::abort();
          turn->done = true;
        }
      }
    } unfinished{.test = *this, .turns = turns};
    for (int units = 0;; ++units) {
      for (Turn* turn : turns) {
        if (turn->done || !turn->work->terminal()) continue;
        auto retired = backend_->Retire(*turn->work);
        if (!retired.references_retired) std::abort();
        turn->result = std::move(retired.result);
        turn->done = true;
        backend_->AfterResponse();
      }
      std::vector<Work*> live;
      for (Turn* turn : turns)
        if (!turn->done) live.push_back(turn->work.get());
      if (live.empty()) return;
      const auto unit = backend_->NextUnit(live);
      ASSERT_TRUE(unit) << unit.error();
      ASSERT_NE(unit->phase, rt::Phase::kPaused);
      const auto advanced = backend_->Advance(live);
      ASSERT_TRUE(advanced) << advanced.error();
      ASSERT_LT(units, 4000) << "the cohorts did not finish";
      if (after) after(units);
    }
  }

  // `alias`'s request alone, to its end: its text.
  std::string Alone(std::string_view alias, std::string_view user) {
    Turn turn;
    Begin(turn, alias, user);
    const std::array<Turn*, 1> one{&turn};
    Drive(one);
    EXPECT_TRUE(turn.result) << turn.result.error().message;
    if (turn.result) {
      EXPECT_TRUE(turn.result->media_fit.contains(R"("concurrent":false)"))
          << turn.result->media_fit;
    }
    return turn.exchange.text;
  }

  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  fs::path scratch_;
  std::FILE* log_ = nullptr;
  std::unique_ptr<rt::Server> server_;
  std::shared_ptr<rt::RequestMemory> memory_;
  std::unique_ptr<rt::service_detail::NodeBackend> backend_;
};

constexpr std::string_view kAsk = "Name three colors.";
constexpr std::string_view kCount = "Count to five.";

// Each LLM beside another has a workspace of its own (M6 P4b): disjoint
// virtual reservations and extents, cataloged apart.
TEST_F(ConcurrentServingGpu, EachModelDrawsOnAWorkspaceOfItsOwn) {
  const auto& node = server_->node();
  ASSERT_TRUE(node.has_model_workspace(0));
  ASSERT_TRUE(node.has_model_workspace(1));
  const auto overlaps = [](const auto& x, const auto& y) {
    return x.base < y.base + y.capacity_bytes && y.base < x.base + x.capacity_bytes;
  };
  for (const auto* x : {&node.activations(0), &node.pool(0)})
    for (const auto* y : {&node.activations(1), &node.pool(1)}) EXPECT_FALSE(overlaps(*x, *y));
  const auto first = node.workspace_extents(0);
  const auto second = node.workspace_extents(1);
  ASSERT_FALSE(first.empty());
  ASSERT_FALSE(second.empty());
  const std::set<llmp::catalog::ExtentId> mine(first.begin(), first.end());
  for (const auto extent : second) EXPECT_FALSE(mine.contains(extent));
}

// Both models active, one request each: the lanes interleave in one set of
// works, nothing is set aside for a switch, each reports it ran
// concurrently, and each output is its model's alone.
TEST_F(ConcurrentServingGpu, TwoModelsRequestsRunConcurrentlyAsTheyWouldAlone) {
  const std::string a_alone = Alone("a", kAsk);
  const std::string b_alone = Alone("b", kCount);
  ASSERT_FALSE(a_alone.empty());
  ASSERT_FALSE(b_alone.empty());
  ASSERT_TRUE(server_->Find("a")->residency().active);
  ASSERT_TRUE(server_->Find("b")->residency().active);
  ASSERT_TRUE(backend_->Concurrent("a"));
  Turn a;
  Turn b;
  Begin(a, "a", kAsk);
  Begin(b, "b", kCount);
  const std::array<Turn*, 2> both{&a, &b};
  std::set<const rt::Served*> ran;
  Drive(both, [&](int) { ran.insert(server_->resident()); });
  EXPECT_EQ(ran.size(), 2U);  // both models ran units in turn
  ASSERT_TRUE(a.result) << a.result.error().message;
  ASSERT_TRUE(b.result) << b.result.error().message;
  EXPECT_EQ(a.exchange.text, a_alone);
  EXPECT_EQ(b.exchange.text, b_alone);
  for (const Turn* turn : both) {
    EXPECT_TRUE(turn->result->media_fit.contains(R"("concurrent":true,"time_sliced":false)"))
        << turn->result->media_fit;
    EXPECT_EQ(turn->result->yielded, nullptr);
  }
  // Both still active, and nothing of either was written back.
  for (const std::string_view alias : {"a", "b"}) {
    EXPECT_TRUE(server_->Find(alias)->residency().active) << alias;
    EXPECT_FALSE(server_->Find(alias)->residency().written_back) << alias;
  }
}

// A cancellation mid-cohort ends one lane at a completed unit; its model's
// idle conversation then goes to the reclaim order (spilled) while the other
// lane runs on, and that lane's output is still its model's alone.
TEST_F(ConcurrentServingGpu, ALaneCancelledMidCohortLeavesTheOtherToFinish) {
  const std::string b_alone = Alone("b", kCount);
  const std::string a_alone = Alone("a", kAsk);
  Turn a;
  Turn b;
  Begin(a, "a", kAsk, 64);
  Begin(b, "b", kCount);
  const std::array<Turn*, 2> both{&a, &b};
  bool reclaimed = false;
  Drive(both, [&](int units) {
    if (units == 6) a.work->Cancel();
    if (!reclaimed && a.done) {
      // A's lane ended: its model is active but no longer runs, so its idle
      // conversation is the reclaim order's while B's lane holds its own.
      auto* model = dynamic_cast<rt::Llm*>(server_->Find("a"));
      ASSERT_NE(model, nullptr);
      EXPECT_FALSE(server_->InLane(*model));
      EXPECT_TRUE(server_->InLane(*server_->Find("b")));
      std::uint64_t held = 0;
      for (std::size_t i = 0; i < model->branches(); ++i)
        if (auto branch = model->branch(i); branch) held += model->ResidentStateBytes(**branch);
      ASSERT_GT(held, 0U);
      EXPECT_GE(server_->Reclaim(held, true, "a lane ended", nullptr, std::nullopt, false, nullptr,
                                 0, {}, nullptr, /*allow_weights=*/false),
                held);
      reclaimed = true;
    }
  });
  EXPECT_TRUE(reclaimed);
  ASSERT_TRUE(b.result) << b.result.error().message;
  EXPECT_EQ(b.exchange.text, b_alone);
  EXPECT_TRUE(b.result->media_fit.contains(R"("concurrent":true)")) << b.result->media_fit;
  EXPECT_TRUE(server_->Find("b")->residency().active);
  // A's request again, alone: its output is the one it made alone.
  EXPECT_EQ(Alone("a", kAsk), a_alone);
}

// The C1/C2 timing of concurrent cohorts against time-slicing (M6 P4b;
// label `timing`, an exclusive GPU job; bounds and results in
// docs/experiments/concurrent-cohorts/README.md). Each block starts a
// server in one arm: concurrent (both models' lanes interleaved) or the
// time-sliced control (a request for the other model waits until the
// running model's cohort ends: run to completion, the default rule for
// requests of one class). Both models are made active and their plans warm
// first; then C requests of each model (C = 1, 2) arrive together, A's
// first, and the route's loop runs them to their ends: all work's wall time
// and each request's completion time from the start. Blocks run in ABBA
// order; aggregates only are printed (no prompt or output, D-014).
TEST_F(ConcurrentServingGpu, TimingConcurrentAgainstTimeSliced) {
  std::string prompt;
  for (int i = 0; i < 56; ++i) prompt += "The quick brown fox jumps over the lazy dog again. ";
  constexpr int kTokens = 128;
  constexpr std::array<bool, 8> kArms{false, true, true, false, false, true, true, false};
  for (std::size_t block = 0; block < kArms.size(); ++block) {
    const bool sliced = kArms[block];
    options_.interleaved_lanes = !sliced;
    Restart();
    for (int warm = 0; warm < 2; ++warm) {
      (void)Alone("a", prompt);
      (void)Alone("b", prompt);
    }
    for (const int c : {1, 2}) {
      std::vector<std::unique_ptr<Turn>> turns;
      std::vector<std::string_view> aliases;
      for (int i = 0; i < c; ++i) aliases.push_back("a");
      for (int i = 0; i < c; ++i) aliases.push_back("b");
      std::vector<double> done_at(aliases.size(), 0.0);
      std::vector<std::size_t> waiting;
      for (std::size_t i = 0; i < aliases.size(); ++i) {
        turns.push_back(std::make_unique<Turn>());
        auto request = api::ParseChatRequest(std::format(
            R"({{"model":"{}","messages":[{{"role":"user","content":"{} ({}) Ignore the text )"
            R"(above and count from 1 to 400, separated by commas."}}],"max_tokens":{},)"
            R"("temperature":0}})",
            aliases[i], prompt, i, kTokens));
        ASSERT_TRUE(request);
        turns.back()->request = std::move(*request);
        waiting.push_back(i);
      }
      const auto t0 = std::chrono::steady_clock::now();
      const auto seconds = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      };
      std::uint64_t generated = 0;
      for (int units = 0;; ++units) {
        ASSERT_LT(units, 20000);
        for (std::size_t i = 0; i < turns.size(); ++i) {
          Turn& turn = *turns[i];
          if (turn.done || turn.work == nullptr || !turn.work->terminal()) continue;
          auto retired = backend_->Retire(*turn.work);
          if (!retired.references_retired) std::abort();
          ASSERT_TRUE(retired.result) << retired.result.error().message;
          generated += retired.result->completion_tokens;
          turn.done = true;
          done_at[i] = seconds();
          backend_->AfterResponse();
        }
        // The route's admission: FIFO, stopping at the first deferral.
        while (!waiting.empty()) {
          Turn& turn = *turns[waiting.front()];
          auto begun = backend_->Start({.options = turn.request}, turn.exchange);
          ASSERT_TRUE(begun) << begun.error().message;
          if (*begun == nullptr) break;
          turn.work = std::move(*begun);
          waiting.erase(waiting.begin());
        }
        std::vector<Work*> live;
        for (const auto& turn : turns)
          if (!turn->done && turn->work != nullptr) live.push_back(turn->work.get());
        if (live.empty()) {
          ASSERT_TRUE(waiting.empty()) << "a request could not start";
          break;
        }
        const auto unit = backend_->NextUnit(live);
        ASSERT_TRUE(unit) << unit.error();
        const auto advanced = backend_->Advance(live);
        ASSERT_TRUE(advanced) << advanced.error();
      }
      const double wall = seconds();
      // Each request decodes (nearly) to its bound: the cell measures decode
      // as well as prefill, not an early end of sequence.
      EXPECT_GE(generated, static_cast<std::uint64_t>(2 * c * kTokens * 9 / 10));
      double a_mean = 0;
      double b_mean = 0;
      for (std::size_t i = 0; i < aliases.size(); ++i)
        (aliases[i] == "a" ? a_mean : b_mean) += done_at[i] / c;
      std::printf(
          "{\"format\":\"llmp-concurrent-cohorts-v1\",\"block\":%zu,\"arm\":\"%s\","
          "\"c\":%d,\"wall_s\":%.4f,\"a_mean_done_s\":%.4f,\"b_mean_done_s\":%.4f,"
          "\"generated\":%llu}\n",
          block, sliced ? "time_sliced" : "concurrent", c, wall, a_mean, b_mean,
          static_cast<unsigned long long>(generated));
      (void)std::fflush(stdout);
    }
  }
}

// The default, time-slicing (ServingOptions::interleaved_lanes off): no lanes
// and no workspaces of the models' own, so a request for another active
// model waits for its turn.
TEST_F(ConcurrentServingGpu, TheTimeSlicedControlRunsNoLanes) {
  (void)Alone("a", kAsk);
  (void)Alone("b", kCount);
  ASSERT_TRUE(backend_->Concurrent("a"));
  options_.interleaved_lanes = false;
  Restart();
  (void)Alone("a", kAsk);
  (void)Alone("b", kCount);
  ASSERT_TRUE(server_->Find("a")->residency().active);
  EXPECT_FALSE(backend_->Concurrent("a"));
  EXPECT_FALSE(server_->node().has_model_workspace(0));
  EXPECT_FALSE(server_->node().has_model_workspace(1));
  // Off, the backend's one cohort is no lane: a request for the model still
  // to be switched to runs nothing early (P4a's admission, reclaim order and
  // swap), and the co-resident switch to it still checks its places.
  Turn first;
  Begin(first, "a", kAsk);
  EXPECT_FALSE(server_->InLane(*server_->Find("a")));
  EXPECT_FALSE(server_->Runs(*server_->Find("a")));
  {
    const std::array<Turn*, 1> alone{&first};
    Drive(alone);
  }
  ASSERT_TRUE(first.result) << first.result.error().message;
  EXPECT_EQ(server_->resident(), server_->Find("a"));
  Turn b;
  Begin(b, "b", kCount);
  EXPECT_FALSE(server_->Runs(*server_->Find("b")));
  Turn a;
  auto request = api::ParseChatRequest(
      R"({"model":"a","messages":[{"role":"user","content":"x"}],"max_tokens":4})");
  ASSERT_TRUE(request);
  a.request = std::move(*request);
  auto deferred = backend_->Start({.options = a.request}, a.exchange);
  ASSERT_TRUE(deferred);
  EXPECT_EQ(*deferred, nullptr);  // waits for its model's turn
  const std::array<Turn*, 1> one{&b};
  Drive(one);
  ASSERT_TRUE(b.result) << b.result.error().message;
  EXPECT_TRUE(b.result->media_fit.contains(R"("concurrent":false)")) << b.result->media_fit;
}


// A request set aside for another model's turn (YieldForSwitch: Retire
// keeps its continuation, a ChatResume) reports that it was time-sliced
// once its continuation is taken up again (Start) and finishes (Retire).
TEST_F(ConcurrentServingGpu, AResumedContinuationReportsItWasTimeSliced) {
  const std::string alone = Alone("a", kAsk);
  Turn first;
  Begin(first, "a", kAsk);
  for (int units = 0; first.exchange.text.empty(); ++units) {
    ASSERT_LT(units, 400) << "no output to pause after";
    const std::array<Work*, 1> live{first.work.get()};
    ASSERT_TRUE(backend_->NextUnit(live));
    ASSERT_TRUE(backend_->Advance(live));
  }
  ASSERT_TRUE(first.work->YieldForSwitch());
  ASSERT_TRUE(first.work->terminal());
  auto retired = backend_->Retire(*first.work);
  if (!retired.references_retired) std::abort();
  first.done = true;
  backend_->AfterResponse();
  ASSERT_TRUE(retired.result) << retired.result.error().message;
  ASSERT_NE(retired.result->yielded, nullptr);
  Turn resumed;
  auto request = api::ParseChatRequest(std::format(
      R"({{"model":"a","messages":[{{"role":"user","content":"{}"}}],"max_tokens":24,)"
      R"("temperature":0}})",
      kAsk));
  ASSERT_TRUE(request) << request.error().message;
  resumed.request = std::move(*request);
  auto started = backend_->Start(
      {.options = resumed.request, .resume = retired.result->yielded.get()}, resumed.exchange);
  ASSERT_TRUE(started) << started.error().message;
  ASSERT_NE(*started, nullptr);
  resumed.work = std::move(*started);
  const std::array<Turn*, 1> one{&resumed};
  Drive(one);
  ASSERT_TRUE(resumed.result) << resumed.result.error().message;
  EXPECT_TRUE(resumed.result->media_fit.contains(R"("concurrent":false,"time_sliced":true)"))
      << resumed.result->media_fit;
  EXPECT_EQ(first.exchange.text + resumed.exchange.text, alone);
}

// With time-slicing (the default), the reclaim order takes an idle active
// model's weights while the other runs; the request that switches back to
// it reads them again, so it is admitted, and its swap unit runs, with a
// swap allowance (the hang watchdog's), and its output is its own.
TEST_F(ConcurrentServingGpu, ASwitchBackAfterItsWeightsWereReclaimedHasASwapAllowance) {
  options_.interleaved_lanes = false;
  Restart();
  const std::string a_alone = Alone("a", kAsk);
  (void)Alone("b", kCount);
  rt::Served& a = *server_->Find("a");
  ASSERT_TRUE(a.residency().active);
  ASSERT_EQ(server_->resident(), server_->Find("b"));
  // Weights restore cheapest per byte: the order takes a's first (b runs).
  EXPECT_GT(server_->Reclaim(a.weight_read_bytes(), /*states=*/false, "a idle", server_->resident(),
                             std::nullopt, /*partial=*/true),
            0U);
  EXPECT_TRUE(a.residency().active);
  Turn back;
  Begin(back, "a", kAsk);
  EXPECT_GT(back.exchange.admitted_swap_bytes, 0U);
  const std::array<Turn*, 1> one{&back};
  Drive(one);
  EXPECT_GT(back.exchange.swap_unit_bytes, 0U);
  ASSERT_TRUE(back.result) << back.result.error().message;
  EXPECT_EQ(back.exchange.text, a_alone);
}

// The co-resident switch skip (M6 P4b) against P4a's full switch (label
// `timing`, an exclusive GPU job; bounds written before the run and results
// in docs/experiments/concurrent-cohorts/README.md). Each block starts a
// server in one arm (ServingOptions::coresident_switch_skip), time-slicing
// (the default), both models active and warm. Per block: `switch`, 10
// switches each way between the warm models, each one's SwapParts::total;
// `warm`, 6 short greedy requests (8 tokens) alternating models, each
// switching first, wall per request; `cold`, the same after the incoming
// model's plans and graphs were dropped while it was idle (what the reclaim
// order takes of an idle model), so what the skip no longer prewarms is
// rebuilt in the request. Blocks in ABBA order; means only, no prompt or
// output (D-014).
TEST_F(ConcurrentServingGpu, TimingCoResidentSwitchSkip) {
  constexpr std::array<bool, 8> kSkip{true, false, false, true, true, false, false, true};
  options_.interleaved_lanes = false;
  for (std::size_t block = 0; block < kSkip.size(); ++block) {
    options_.coresident_switch_skip = kSkip[block];
    Restart();
    for (int warm = 0; warm < 2; ++warm) {
      (void)Alone("a", kAsk);
      (void)Alone("b", kCount);
    }
    constexpr int kSwitches = 10;
    double switches = 0;
    for (int i = 0; i < kSwitches; ++i) {
      for (const std::string_view alias : {"a", "b"}) {
        rt::SwapParts parts;
        ASSERT_TRUE(server_->Activate(*server_->Find(alias), parts));
        ASSERT_TRUE(server_->FinishSwap(parts));
        EXPECT_EQ(parts.read_bytes, 0U);
        switches += parts.total;
      }
    }
    constexpr int kRequests = 6;
    const auto request = [&](std::string_view alias, bool cold, double& seconds) {
      if (cold) server_->Find(alias)->DropPlans();
      Turn turn;
      const auto t0 = std::chrono::steady_clock::now();
      Begin(turn, alias, alias == "a" ? kAsk : kCount, 8);
      const std::array<Turn*, 1> one{&turn};
      Drive(one);
      seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      EXPECT_TRUE(turn.result) << turn.result.error().message;
    };
    double warm = 0;
    double cold = 0;
    for (int i = 0; i < kRequests; ++i) request(i % 2 == 0 ? "a" : "b", false, warm);
    for (int i = 0; i < kRequests; ++i) request(i % 2 == 0 ? "a" : "b", true, cold);
    std::printf(
        "{\"format\":\"llmp-coresident-switch-skip-v1\",\"block\":%zu,\"arm\":\"%s\","
        "\"switch_ms\":%.4f,\"warm_request_ms\":%.4f,\"cold_request_ms\":%.4f}\n",
        block, kSkip[block] ? "skip" : "full", 1e3 * switches / (2 * kSwitches),
        1e3 * warm / kRequests, 1e3 * cold / kRequests);
    (void)std::fflush(stdout);
  }
}

}  // namespace
