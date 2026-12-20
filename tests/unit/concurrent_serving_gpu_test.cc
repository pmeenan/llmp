// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Concurrent cohorts on real weights (M6 P4b, P4c, D-144; label `models`,
// functional, not timing): two published Qwen2.5 0.5B artifacts (FP16 and
// EXL3 4.0 bpw) that fit together on one server, the node backend's
// cooperative path driving both models' chat requests in one set of works,
// as the chat route does once both are active. Each model's cohort is its
// own lane on its own workspace: the lanes' units overlap (one lane's unit
// begins while the other's step is in flight), each request reports that it
// ran concurrently, and each model's greedy output is the one its request
// makes alone (the same composition per model, so the same result: no
// cross-request or cross-model leak). A lane that ends (a cancellation
// mid-cohort) lets its model's idle state go to the reclaim order while the
// other lane runs on to its reference.

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <memory>
#include <optional>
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
  // When its first output arrived (the timing test's prefill phase).
  std::optional<std::chrono::steady_clock::time_point> first_output;
  bool Admit(const Admission& admission) override {
    admitted_swap_bytes = admission.swap_bytes;
    return true;
  }
  bool Next(rt::Phase phase, std::uint64_t bytes) override {
    if (phase == rt::Phase::kSwap) swap_unit_bytes = bytes;
    return true;
  }
  bool Reasoning(std::string_view piece) override {
    if (!first_output) first_output = std::chrono::steady_clock::now();
    text.append(piece);
    return true;
  }
  bool Content(std::string_view piece) override {
    if (!first_output) first_output = std::chrono::steady_clock::now();
    text.append(piece);
    return true;
  }
  bool Continue() override { return true; }
  // Its client behind (backpressure): a generating member waits at its
  // completed step.
  bool paused = false;
  bool Paused() const override { return paused; }
};

// One request in flight: its parsed request (borrowed by its work until
// retirement), its exchange, its work and its result.
struct Turn {
  api::ChatRequest request;
  TextExchange exchange;
  std::unique_ptr<Work> work;
  std::expected<api::Completion, api::Error> result = std::unexpected(api::Error{});
  bool done = false;
  bool queued = false;  // started by Drive (ConcurrentServingGpu::Queue)
  // What a deferred Start kept with it in the queue (the route's
  // Pending::prepared): its rendering, its held wait (M6 P4e).
  std::shared_ptr<api::CooperativeBackend::Prepared> prepared;
};

class ConcurrentServingGpu : public ::testing::Test {
 protected:
  void SetUp() override { Configure("qwen2-fp16", "qwen2-exl3-4.0", 2); }
  // A server over the published artifacts `first` (alias "a") and `second`
  // ("b"), each with `slots` request slots, in the overlapped-lanes arm.
  void Configure(std::string_view first, std::string_view second, int slots) {
    LLMP_SKIP_UNLESS_PUBLISHED(std::string(first), std::string(second));
    const auto a = llmp::test_support::V1IdNamed(first);
    const auto b = llmp::test_support::V1IdNamed(second);
    ASSERT_TRUE(a && b) << "the pinned map names " << first << " and " << second;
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
      entry.overrides["max_slots"] = std::int64_t{slots};
      config_.models.push_back(std::move(entry));
    }
    options_.overlapped_lanes = true;  // the measurement arm (off by default)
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
    ASSERT_NE(server_, nullptr);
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
    auto started =
        backend_->Start({.options = turn.request, .prepared = &turn.prepared}, turn.exchange);
    ASSERT_TRUE(started) << started.error().message;
    ASSERT_NE(*started, nullptr) << alias << "'s request was deferred; " << Branches(alias)
                                 << "; the server's log:\n"
                                 << Log();
    turn.work = std::move(*started);
  }
  // Queues a greedy chat request of `alias` as the route does: started now
  // unless deferred (M6 P4e: while another model's earlier prompt waits to
  // run), then started by Drive, first in first out.
  void Queue(Turn& turn, std::string_view alias, std::string_view user, int max_tokens = 24) {
    auto request = api::ParseChatRequest(std::format(
        R"({{"model":"{}","messages":[{{"role":"user","content":"{}"}}],"max_tokens":{},)"
        R"("temperature":0}})",
        alias, user, max_tokens));
    ASSERT_TRUE(request) << request.error().message;
    turn.request = std::move(*request);
    turn.queued = true;
  }

  // Starts queued `turn` as the route does (its preparation kept with it):
  // true if admitted, false if deferred.
  bool TryStart(Turn& turn) {
    auto started =
        backend_->Start({.options = turn.request, .prepared = &turn.prepared}, turn.exchange);
    EXPECT_TRUE(started) << started.error().message;
    if (!started || *started == nullptr) return false;
    turn.work = std::move(*started);
    return true;
  }
  // One unit over `turns`' started works (NextUnit, Advance): its phase.
  rt::Phase Step(std::span<Turn* const> turns) {
    std::vector<Work*> live;
    for (Turn* turn : turns)
      if (turn->work != nullptr && !turn->done) live.push_back(turn->work.get());
    const auto unit = backend_->NextUnit(live);
    EXPECT_TRUE(unit) << unit.error();
    if (!unit) return rt::Phase::kPaused;
    const auto advanced = backend_->Advance(live);
    EXPECT_TRUE(advanced) << advanced.error();
    return unit->phase;
  }

  // The route's loop over `turns` (Server::ServeCooperative): terminal
  // members retire first, then queued turns start (in order, stopping at
  // the first deferred), then one unit over every live member, until all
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
          if (turn->done || turn->work == nullptr) continue;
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
        if (turn->done || turn->work == nullptr || !turn->work->terminal()) continue;
        auto retired = backend_->Retire(*turn->work);
        if (!retired.references_retired) std::abort();
        turn->result = std::move(retired.result);
        turn->done = true;
        backend_->AfterResponse();
      }
      for (Turn* turn : turns) {
        if (!turn->queued || turn->work != nullptr) continue;
        auto started = backend_->Start({.options = turn->request, .prepared = &turn->prepared},
                                       turn->exchange);
        ASSERT_TRUE(started) << started.error().message;
        if (*started == nullptr) break;
        turn->work = std::move(*started);
      }
      std::vector<Work*> live;
      for (Turn* turn : turns)
        if (!turn->done && turn->work != nullptr) live.push_back(turn->work.get());
      if (live.empty()) {
        ASSERT_TRUE(std::ranges::all_of(turns, [](const Turn* t) { return t->done; }))
            << "a queued request could not start";
        return;
      }
      const auto unit = backend_->NextUnit(live);
      ASSERT_TRUE(unit) << unit.error();
      ASSERT_NE(unit->phase, rt::Phase::kPaused);
      const auto advanced = backend_->Advance(live);
      ASSERT_TRUE(advanced) << advanced.error();
      ASSERT_LT(units, 4000) << "the cohorts did not finish";
      if (after) after(units);
    }
  }

  // `alias`'s branches (a deferral's diagnosis): held by a continuation,
  // retained state, idle; its wave capacity and whether it is active.
  std::string Branches(std::string_view alias) {
    auto* served = server_->Find(alias);
    if (served == nullptr || !served->llm()) return "no such LLM";
    auto& model = static_cast<rt::Llm&>(*served);
    std::string text = std::format("{} branches, capacity {}, active {}, concurrent {}:",
                                   model.branches(), model.generation_wave_capacity(),
                                   model.residency().active, backend_->Concurrent(alias));
    for (std::size_t i = 0; i < model.branches(); ++i) {
      auto branch = model.branch(i);
      if (!branch) {
        text += std::format(" [{}: {}]", i, branch.error());
        continue;
      }
      text += std::format(" [{}: held {}, retained {}, idle {}]", i,
                          (*branch)->HeldByContinuation(), (*branch)->HasRetainedState(),
                          model.BranchIdle(**branch));
    }
    return text;
  }

  // The server's log so far (no prompt or output in it, D-014).
  std::string Log() {
    std::string text;
    if (log_ == nullptr) return text;
    (void)std::fflush(log_);
    const long end = std::ftell(log_);
    std::rewind(log_);
    std::array<char, 4096> chunk{};
    for (std::size_t n; (n = std::fread(chunk.data(), 1, chunk.size(), log_)) > 0;)
      text.append(chunk.data(), n);
    (void)std::fseek(log_, end, SEEK_SET);
    return text.size() > 8000 ? text.substr(text.size() - 8000) : text;
  }

  // `alias`'s request alone, to its end: its text.
  std::string Alone(std::string_view alias, std::string_view user) {
    Turn turn;
    Begin(turn, alias, user);
    const std::array<Turn*, 1> one{&turn};
    Drive(one);
    EXPECT_TRUE(turn.result) << turn.result.error().message;
    if (turn.result) {
      EXPECT_TRUE(turn.result->media_fit.contains(R"("execution":{"time_sliced":false})"))
          << turn.result->media_fit;
    }
    return turn.exchange.text;
  }

  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  std::atomic<bool> hold_steps_{false};  // ServingOptions::diagnostic_hold_steps (a hang test)
  fs::path scratch_;
  std::FILE* log_ = nullptr;
  std::unique_ptr<rt::Server> server_;
  std::shared_ptr<rt::RequestMemory> memory_;
  std::unique_ptr<rt::service_detail::NodeBackend> backend_;
};

constexpr std::string_view kAsk = "Name three colors.";
constexpr std::string_view kCount = "Count to five.";
constexpr std::string_view kCountLong = "Count to thirty.";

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
  // Both still serve, each on its own workspace.
  EXPECT_FALSE(Alone("a", kAsk).empty());
  EXPECT_FALSE(Alone("b", kCount).empty());
}

// Both models active, one request each: the lanes' units overlap in one set
// of works (one lane's unit begins while the other's step is in flight),
// nothing is set aside for a switch, each reports it ran concurrently, and
// each output is its model's alone (exact: the same composition per model,
// so no cross-request or cross-model leak).
TEST_F(ConcurrentServingGpu, TwoModelsRequestsRunConcurrentlyAsTheyWouldAlone) {
  const std::string a_alone = Alone("a", kAsk);
  const std::string b_alone = Alone("b", kCount);
  ASSERT_FALSE(a_alone.empty());
  ASSERT_FALSE(b_alone.empty());
  ASSERT_TRUE(server_->Find("a")->residency().active);
  ASSERT_TRUE(server_->Find("b")->residency().active);
  ASSERT_TRUE(backend_->Concurrent("a"));
  // The idle time after those requests (the driver's): b's prewarm, deferred
  // by its activation (the default since M6 P5b2), runs, so the lanes'
  // units below step warm plans, as P4's overlap was measured.
  backend_->WhileIdle([] { return false; });
  ASSERT_FALSE(server_->prewarm_deferred());
  const std::uint64_t overlapped = backend_->overlapped_units();
  const std::uint64_t concurrent = server_->node().concurrent_steps();
  Turn a;
  Turn b;
  Begin(a, "a", kAsk);
  Queue(b, "b", kCount);  // started once a's prompt has run (M6 P4e)
  const std::array<Turn*, 2> both{&a, &b};
  Drive(both);
  // Real simultaneous device work: steps queued while the other model's
  // step was still on the device (its fence pending), not hooks that only
  // drained output or ran after the outer step ended.
  EXPECT_GE(server_->node().concurrent_steps() - concurrent,
            backend_->overlapped_units() - overlapped);
  // Units that queued a step beside the other lane's in flight (a unit
  // that only drains output queues none, and history speculation takes
  // several tokens a step, so fewer than the 24 tokens).
  EXPECT_GE(backend_->overlapped_units() - overlapped, 2U);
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

// The order across lanes (M6 P4e): the first-arriving model's prompts all
// run before the later model's (each of A's first outputs before any of
// B's, as time-slicing would order them; B's requests are admitted once
// A's prompts have run), and the later model's prompts run before the
// first model's decode ends (B's first output before A's requests finish,
// where time-slicing would hold B for A's whole cohort); then the lanes
// decode overlapped.
TEST_F(ConcurrentServingGpu, TheFirstModelsPromptsRunFirstAndTheLatersBeforeItsDecode) {
  (void)Alone("a", kCountLong);
  (void)Alone("b", kAsk);
  ASSERT_TRUE(backend_->Concurrent("a"));
  // Run b's deferred prewarm (the driver's idle time, M6 P5b2) before timing
  // overlap so both lanes step warm plans.
  backend_->WhileIdle([] { return false; });
  ASSERT_FALSE(server_->prewarm_deferred());
  const std::uint64_t overlapped = backend_->overlapped_units();
  std::array<Turn, 4> turns;
  std::array<std::optional<std::chrono::steady_clock::time_point>, 4> done;
  // A's two requests first (its prompts admitted first), then B's.
  Begin(turns[0], "a", kCountLong, 48);
  Begin(turns[1], "a", kCountLong, 48);
  Queue(turns[2], "b", kAsk);
  Queue(turns[3], "b", kAsk);
  // While A's prompts wait to run, B's requests are not admitted (their
  // rendering and lane would delay A's first tokens).
  const auto early = backend_->Start({.options = turns[2].request, .prepared = &turns[2].prepared},
                                     turns[2].exchange);
  ASSERT_TRUE(early) << early.error().message;
  EXPECT_EQ(*early, nullptr);
  const std::array<Turn*, 4> all{&turns[0], &turns[1], &turns[2], &turns[3]};
  Drive(all, [&](int) {
    for (std::size_t i = 0; i < turns.size(); ++i)
      if (!done[i] && turns[i].work != nullptr && turns[i].work->terminal())
        done[i] = std::chrono::steady_clock::now();
  });
  for (const Turn& turn : turns) {
    ASSERT_TRUE(turn.result) << turn.result.error().message;
    ASSERT_TRUE(turn.exchange.first_output.has_value());
  }
  for (std::size_t i = 0; i < 4; ++i) ASSERT_TRUE(done[i].has_value()) << i;
  const auto a_first = std::max(*turns[0].exchange.first_output, *turns[1].exchange.first_output);
  const auto b_first = std::min(*turns[2].exchange.first_output, *turns[3].exchange.first_output);
  EXPECT_LT(a_first, b_first) << "a later model's prompt ran before the first model's";
  EXPECT_LT(std::max(*turns[2].exchange.first_output, *turns[3].exchange.first_output),
            std::min(*done[0], *done[1]))
      << "the later model's prompts waited for the first model's decode";
  EXPECT_GE(backend_->overlapped_units() - overlapped, 2U);
  // Two members a model: another batch composition, not bit-exact.
  for (const Turn& turn : turns) EXPECT_FALSE(turn.exchange.text.empty());
}

// The deferral above has the starvation bound (D-102): a request held in
// the queue for another lane's prompts ages in calibrated unit time as the
// units it waits for run, its wait its own (kept with it in the queue,
// through another request's admission), and at the bound it is admitted
// though the other lane still has a prompt to run; admitted, its member
// keeps that wait through its lane's activation and its prefill runs next,
// before the other lane's older prompt.
TEST_F(ConcurrentServingGpu, AHeldRequestAgesAndIsAdmittedAtTheStarvationBound) {
  EXPECT_FALSE(Alone("a", kAsk).empty());
  EXPECT_FALSE(Alone("b", kCount).empty());
  ASSERT_TRUE(backend_->Concurrent("a"));
  Turn a1;
  Turn a2;
  Turn b;
  // A long first prompt: b is held through its prefill, a wait longer than
  // b's own lane's activation (about 20 ms on GB10), which a2 waits through.
  std::string long_ask = "Repeat the last sentence:";
  for (int i = 0; i < 150; ++i) long_ask += " The quick brown fox jumps over the lazy dog.";
  Begin(a1, "a", long_ask, 8);
  Queue(b, "b", kAsk, 8);
  const std::array<Turn*, 3> all{&a1, &a2, &b};
  // Held while a's prompt is still to run (its lane's activation, then its
  // prefill), gaining each unit's time.
  for (rt::Phase phase = rt::Phase::kStarting; phase != rt::Phase::kPrefill;) {
    ASSERT_FALSE(TryStart(b)) << "admitted with a's prompt still to run";
    phase = Step(std::span(all).first(1));
  }
  const double held = rt::service_detail::NodeBackend::HeldSeconds(b.prepared);
  ASSERT_GT(held, 0.0) << "held through a's prompt without aging";
  // Another prompt of a's, admitted after it (a's own lane): its admission
  // leaves b's wait as it was.
  Begin(a2, "a", kCountLong, 8);
  EXPECT_EQ(rt::service_detail::NodeBackend::HeldSeconds(b.prepared), held);
  // Short of the bound, still held behind a2's prompt; at it, admitted.
  backend_->set_starvation_bound_seconds(2 * held + 1);
  ASSERT_FALSE(TryStart(b));
  backend_->set_starvation_bound_seconds(held);
  ASSERT_TRUE(TryStart(b)) << "held past the starvation bound";
  b.queued = false;
  EXPECT_EQ(rt::service_detail::NodeBackend::WaitedSeconds(*b.work), held);
  // Its lane's activation first (a swap, alone), which its wait survives.
  rt::Phase phase = Step(all);
  if (phase == rt::Phase::kSwap) {
    EXPECT_GE(rt::service_detail::NodeBackend::WaitedSeconds(*b.work), held);
    // The setup this test needs: b's hold outlasted its activation.
    ASSERT_LT(rt::service_detail::NodeBackend::WaitedSeconds(*a2.work), held)
        << "b's activation took longer than a's long prefill";
    phase = Step(all);
  }
  // Then b's prefill (it waited longest, past the bound), not a2's older
  // prompt (a2 waited through b's activation, less than b's hold): b's
  // wait is spent, a2's goes on.
  ASSERT_EQ(phase, rt::Phase::kPrefill);
  const double a2_waited = rt::service_detail::NodeBackend::WaitedSeconds(*a2.work);
  EXPECT_GT(a2_waited, 0.0);
  EXPECT_EQ(rt::service_detail::NodeBackend::WaitedSeconds(*b.work), 0.0)
      << "a2's wait " << a2_waited << ", b's held " << held;
  backend_->set_starvation_bound_seconds(60);
  Drive(all);
  for (const Turn* turn : all) ASSERT_TRUE(turn->result) << turn->result.error().message;
}

// A held request's wait is its own: one that leaves the queue takes it
// along, and the next request held starts from none.
TEST_F(ConcurrentServingGpu, AHeldRequestThatLeavesTakesItsWaitAlong) {
  EXPECT_FALSE(Alone("a", kAsk).empty());
  EXPECT_FALSE(Alone("b", kCount).empty());
  ASSERT_TRUE(backend_->Concurrent("a"));
  Turn a1;
  Turn a2;
  Turn b;
  Turn c;
  Begin(a1, "a", kCountLong, 8);
  Queue(b, "b", kAsk, 8);
  const std::array<Turn*, 1> first{&a1};
  for (rt::Phase phase = rt::Phase::kStarting; phase != rt::Phase::kPrefill;) {
    ASSERT_FALSE(TryStart(b));
    phase = Step(first);
  }
  const double held = rt::service_detail::NodeBackend::HeldSeconds(b.prepared);
  ASSERT_GT(held, 0.0);
  Begin(a2, "a", kCountLong, 8);  // a's prompt to run again
  ASSERT_FALSE(TryStart(b));      // held again, then its client leaves:
  b.prepared.reset();             // the queue drops it with its preparation
  // The next head, at a bound b's wait would have met: held from none.
  backend_->set_starvation_bound_seconds(held);
  Queue(c, "b", kAsk, 8);
  ASSERT_FALSE(TryStart(c)) << "the next request took the wait of one that left";
  EXPECT_EQ(rt::service_detail::NodeBackend::HeldSeconds(c.prepared), 0.0);
  backend_->set_starvation_bound_seconds(60);
  const std::array<Turn*, 3> rest{&a1, &a2, &c};
  Drive(rest);
  for (const Turn* turn : rest) ASSERT_TRUE(turn->result) << turn->result.error().message;
}

// A member whose client is behind (paused) takes part in no device unit
// while the other lanes overlap: it does not report that it ran
// concurrently; its peers beside the other model's lane do.
TEST_F(ConcurrentServingGpu, APausedMemberBesideOverlappedLanesDoesNotReportConcurrent) {
  // Both models active first: a request for an inactive model waits for the
  // running lane rather than overlapping it.
  ASSERT_FALSE(Alone("a", kAsk).empty());
  ASSERT_FALSE(Alone("b", kCount).empty());
  ASSERT_TRUE(backend_->Concurrent("b"));
  Turn held;
  Turn a;
  Turn b;
  held.exchange.paused = true;
  Begin(held, "a", kCount);
  Begin(a, "a", kAsk);
  // b decodes long enough to overlap a's lane over many units (M6 F72: with
  // "Count to five." b ended right after the held member's and a's
  // prefills, leaving a single overlapped unit, and whether that one ran
  // concurrently depends on host timing: under other jobs' CPU load its
  // nested step was queued after the outer step had already finished).
  Queue(b, "b", kCountLong, 64);
  const std::array<Turn*, 3> all{&held, &a, &b};
  // The held member reads again once the other lane is done.
  std::string trace;  // per unit: overlapped units, concurrent steps, output sizes (a failure's)
  Drive(all, [&](int units) {
    trace +=
        std::format(" [{}: o{} c{} h{} a{}{} b{}{}]", units, backend_->overlapped_units(),
                    server_->node().concurrent_steps(), held.exchange.text.size(),
                    a.exchange.text.size(), a.done || a.work->terminal() ? "." : "",
                    b.exchange.text.size(), b.done || (b.work && b.work->terminal()) ? "." : "");
    if (held.exchange.paused && (b.done || (b.work && b.work->terminal())))
      held.exchange.paused = false;
  });
  for (const Turn* turn : all) ASSERT_TRUE(turn->result) << turn->result.error().message;
  EXPECT_FALSE(held.exchange.text.empty());  // another batch composition: not bit-exact
  EXPECT_FALSE(held.result->media_fit.contains(R"("concurrent")")) << held.result->media_fit;
  EXPECT_TRUE(b.result->media_fit.contains(R"("concurrent":true)"))
      << b.result->media_fit << "\nunits:" << trace;
}

// Both lanes' waits cancelled for a hang inside one overlapped unit (rung
// 1, the nested lane's and the outer lane's): the device stalls (every
// step's fence held pending, ServingOptions::diagnostic_hold_steps) while
// both lanes decode; the nested lane's wait is cancelled, then, the hook
// handing back, the outer lane's. Each lane's cohort fails with 503 and its
// own model is reset once its members retire; the service stays healthy and
// the next requests are exact.
TEST_F(ConcurrentServingGpu, BothLanesHungInOneOverlappedUnitAreEachRecovered) {
  std::atomic<bool>& hold = hold_steps_;
  options_.diagnostic_hold_steps = &hold;
  Restart();
  const std::string a_alone = Alone("a", kAsk);
  const std::string b_alone = Alone("b", kCount);
  // Armed, it cancels each held wait at its first check; a cancelled wait
  // is released (the work ends as queued), and the hold resumes for the
  // next lane's wait until two were cancelled.
  class Patience final : public llmp::engine::Patience {
   public:
    explicit Patience(std::atomic<bool>& h) : hold(h) {}
    std::atomic<bool>& hold;
    bool armed = false;
    int cancels = 0;
    int unit = 0;  // the Drive unit running now
    std::array<int, 2> cancelled_in{-1, -1};
    void Begin() override {}
    void End() override {
      if (!armed) return;
      if (cancels == 1) hold.store(true);
      if (cancels >= 2) armed = false;
    }
    llmp::engine::WaitVerdict Check(const llmp::engine::WaitState& wait,
                                    std::uint64_t /*progress*/) override {
      if (!armed) return llmp::engine::WaitVerdict::kWait;
      if (wait.cancelled) {
        hold.store(false);
        return llmp::engine::WaitVerdict::kWait;
      }
      if (cancels < 2) cancelled_in[static_cast<std::size_t>(cancels)] = unit;
      ++cancels;
      return llmp::engine::WaitVerdict::kCancel;
    }
  } patience(hold);
  server_->SetPatience(&patience);
  Turn a;
  Turn b;
  Begin(a, "a", kAsk);
  Queue(b, "b", kCount);
  const std::array<Turn*, 2> both{&a, &b};
  Drive(both, [&](int units) {
    patience.unit = units + 1;
    if (patience.cancels == 0 && !patience.armed && !a.exchange.text.empty() &&
        !b.exchange.text.empty()) {
      patience.armed = true;  // the next unit: both lanes decoding, overlapped
      hold.store(true);
    }
  });
  hold.store(false);
  server_->SetPatience(nullptr);
  ASSERT_EQ(patience.cancels, 2);
  EXPECT_EQ(patience.cancelled_in[0], patience.cancelled_in[1]) << "not one unit";
  for (const Turn* turn : both) {
    ASSERT_FALSE(turn->result) << "a hung lane answered";
    EXPECT_EQ(turn->result.error().status, 503) << turn->result.error().message;
  }
  EXPECT_TRUE(backend_->healthy()) << backend_->failure();
  EXPECT_EQ(Alone("a", kAsk), a_alone);
  EXPECT_EQ(Alone("b", kCount), b_alone);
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
  Queue(b, "b", kCount);
  const std::array<Turn*, 2> both{&a, &b};
  bool reclaimed = false;
  const std::uint64_t overlapped = backend_->overlapped_units();
  bool cancelled = false;
  Drive(both, [&](int units) {
    // Cancelled once the lanes ran overlapped (B reports it ran so).
    if (!cancelled && units >= 6 && backend_->overlapped_units() > overlapped) {
      a.work->Cancel();
      cancelled = true;
    }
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

// Overlapped lanes against time-slicing (M6 P4c; label `timing`, an
// exclusive GPU job; bounds written before the run and results in
// docs/experiments/concurrent-cohorts/README.md). Per pair of co-resident
// models, each block starts a server in one arm: overlapped (each model's
// cohort its own lane, the lanes' units in flight together) or the
// time-sliced control (a request for the other model waits until the
// running model's cohort ends: run to completion, the default rule for
// requests of one class). Both models are made active and their plans warm
// first; then C requests of each model (C = 1, 2, 4) arrive together, A's
// first, and the route's loop runs them to their ends. Per cell: all work's
// wall time, the mean time to first output (prefill), the decode rate over
// the cohort (tokens after the first over the span from the first output to
// the last completion), each model's mean completion, and the overlapped
// units and pipelined steps that ran. Two discarded warm-up blocks per arm
// (M6 P4d: the first servers a process starts run slow, and P4c's single
// warm-up left the overlapped arm's first measured block slow), then 12
// blocks ABBA, n = 6 per arm. Each cell also prints each model's mean
// time to first output, and each block each model's
// workspace (its activations and pool, beside the other's when
// overlapped; the larger shared one when time-sliced). Aggregates only are
// printed (no prompt or output, D-014).
struct Pair {
  const char* a;
  const char* b;
};

class OverlapTiming : public ConcurrentServingGpu, public ::testing::WithParamInterface<Pair> {
 protected:
  void SetUp() override { Configure(GetParam().a, GetParam().b, 4); }
};

TEST_P(OverlapTiming, TimingOverlappedAgainstTimeSliced) {
  std::string prompt;
  for (int i = 0; i < 56; ++i) prompt += "The quick brown fox jumps over the lazy dog again. ";
  constexpr int kTokens = 128;
  // -1 the overlapped arm's warm-ups, -2 the time-sliced one's; 1 sliced.
  // Two warm-ups per arm: overlapped units hold their models' calibration
  // samples (RE-143), so the overlapped arm's first measured block after
  // only one still measured them (M6 P4d's first run: the Llama 3.2 1B
  // pair's C2, 0.95 s against 0.56-0.61 s).
  constexpr std::array<int, 16> kArms{-1, -2, -1, -2, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0};
  const auto hits = [this](std::string_view alias) {
    return dynamic_cast<rt::Llm&>(*server_->Find(alias)).runner().pipelined_hits();
  };
  for (std::size_t block = 0; block < kArms.size(); ++block) {
    const bool sliced = kArms[block] == 1 || kArms[block] == -2;
    options_.overlapped_lanes = !sliced;
    Restart();
    const auto workspace = [this](std::string_view alias) {
      const auto& model = *server_->Find(alias);
      return static_cast<unsigned long long>(model.activations_needed() + model.pool_needed());
    };
    std::printf(
        "{\"format\":\"llmp-overlapped-lanes-workspace-v1\",\"pair\":\"%s+%s\","
        "\"block\":%zu,\"own\":%s,\"a_bytes\":%llu,\"b_bytes\":%llu}\n",
        GetParam().a, GetParam().b, block, server_->overlapped_lanes() ? "true" : "false",
        workspace("a"), workspace("b"));
    for (int warm = 0; warm < 2; ++warm) {
      (void)Alone("a", prompt);
      (void)Alone("b", prompt);
    }
    for (const int c : {1, 2, 4}) {
      std::vector<std::unique_ptr<Turn>> turns;
      std::vector<std::string_view> aliases;
      for (int i = 0; i < c; ++i) aliases.push_back("a");
      for (int i = 0; i < c; ++i) aliases.push_back("b");
      std::vector<double> done_at(aliases.size(), 0.0);
      std::vector<std::uint32_t> tokens(aliases.size(), 0);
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
      const std::uint64_t overlapped_before = backend_->overlapped_units();
      const std::uint64_t concurrent_before = server_->node().concurrent_steps();
      const std::uint64_t hits_before = hits("a") + hits("b");
      // The cell's window on the system clock (M6 P4e: an nsys trace's
      // session time maps to it, so a profile is cut by cell).
      const auto unix_ns = [] {
        return static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::system_clock::now().time_since_epoch())
                                          .count());
      };
      const long long t0_unix_ns = unix_ns();
      const auto t0 = std::chrono::steady_clock::now();
      const auto since = [&](std::chrono::steady_clock::time_point at) {
        return std::chrono::duration<double>(at - t0).count();
      };
      std::uint64_t generated = 0;
      double admit_s = 0;  // host time in Start (admission and its deferrals)
      for (int units = 0;; ++units) {
        ASSERT_LT(units, 40000);
        for (std::size_t i = 0; i < turns.size(); ++i) {
          Turn& turn = *turns[i];
          if (turn.done || turn.work == nullptr || !turn.work->terminal()) continue;
          auto retired = backend_->Retire(*turn.work);
          if (!retired.references_retired) std::abort();
          ASSERT_TRUE(retired.result) << retired.result.error().message;
          generated += retired.result->completion_tokens;
          tokens[i] = retired.result->completion_tokens;
          turn.done = true;
          done_at[i] = since(std::chrono::steady_clock::now());
          backend_->AfterResponse();
        }
        // The route's admission: FIFO, stopping at the first deferral.
        while (!waiting.empty()) {
          Turn& turn = *turns[waiting.front()];
          const auto admit = std::chrono::steady_clock::now();
          auto begun =
              backend_->Start({.options = turn.request, .prepared = &turn.prepared}, turn.exchange);
          admit_s +=
              std::chrono::duration<double>(std::chrono::steady_clock::now() - admit).count();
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
      const double wall = *std::ranges::max_element(done_at);
      const long long t1_unix_ns = unix_ns();
      // Each request decodes (nearly) to its bound: the cell measures decode
      // as well as prefill, not an early end of sequence.
      EXPECT_GE(generated, static_cast<std::uint64_t>(2 * c * kTokens * 9 / 10));
      double a_mean = 0;
      double b_mean = 0;
      double a_ttft = 0;
      double b_ttft = 0;
      double ttft_mean = 0;
      double first_output = wall;
      std::uint64_t after_first = 0;
      for (std::size_t i = 0; i < aliases.size(); ++i) {
        (aliases[i] == "a" ? a_mean : b_mean) += done_at[i] / c;
        ASSERT_TRUE(turns[i]->exchange.first_output.has_value());
        const double first = since(*turns[i]->exchange.first_output);
        ttft_mean += first / static_cast<double>(aliases.size());
        (aliases[i] == "a" ? a_ttft : b_ttft) += first / c;
        first_output = std::min(first_output, first);
        after_first += tokens[i] > 0 ? tokens[i] - 1 : 0;
      }
      std::printf(
          "{\"format\":\"llmp-overlapped-lanes-v1\",\"pair\":\"%s+%s\",\"block\":%zu,"
          "\"arm\":\"%s\",\"c\":%d,\"wall_s\":%.4f,\"ttft_mean_s\":%.4f,"
          "\"decode_tok_s\":%.2f,\"a_mean_done_s\":%.4f,\"b_mean_done_s\":%.4f,"
          "\"a_ttft_s\":%.4f,\"b_ttft_s\":%.4f,"
          "\"generated\":%llu,\"overlapped_units\":%llu,\"concurrent_steps\":%llu,"
          "\"pipelined_hits\":%llu,\"admit_s\":%.4f,\"t0_unix_ns\":%lld,\"t1_unix_ns\":%lld}\n",
          GetParam().a, GetParam().b, block,
          kArms[block] < 0 ? (sliced ? "warmup_sliced" : "warmup_overlapped")
                           : (sliced ? "time_sliced" : "overlapped"),
          c, wall, ttft_mean,
          static_cast<double>(after_first) / std::max(wall - first_output, 1e-9), a_mean, b_mean,
          a_ttft, b_ttft, static_cast<unsigned long long>(generated),
          static_cast<unsigned long long>(backend_->overlapped_units() - overlapped_before),
          static_cast<unsigned long long>(server_->node().concurrent_steps() - concurrent_before),
          static_cast<unsigned long long>(hits("a") + hits("b") - hits_before), admit_s, t0_unix_ns,
          t1_unix_ns);
      (void)std::fflush(stdout);
    }
  }
}

// 1%-resolving first-model TTFT measurement (M6 P4g): longer unshared
// prompts with warm plans/graphs (no Restart() between repeats) so prefill
// compute dominates over cold first_k host variance. Aggregates only (D-014).
TEST_P(OverlapTiming, TimingFirstModelTtft) {
  std::string body;
  for (int i = 0; i < 200; ++i) body += "The quick brown fox jumps over the lazy dog again. ";
  constexpr int kTokens = 16;
  constexpr int kRepeats = 4;
  constexpr std::array<int, 8> kArms{-1, -2, 0, 1, 1, 0, 0, 1};
  for (std::size_t block = 0; block < kArms.size(); ++block) {
    const bool sliced = kArms[block] == 1 || kArms[block] == -2;
    options_.overlapped_lanes = !sliced;
    Restart();
    // Warm both models' prefill and decode paths before timing.
    (void)Alone("a", "W0: " + body);
    (void)Alone("b", "W0: " + body);
    const int reps = kArms[block] < 0 ? 1 : kRepeats;
    for (int rep = 0; rep < reps; ++rep) {
      for (const int c : {1, 2, 4}) {
        std::vector<std::unique_ptr<Turn>> turns;
        std::vector<std::string_view> aliases;
        for (int i = 0; i < c; ++i) aliases.push_back("a");
        for (int i = 0; i < c; ++i) aliases.push_back("b");
        std::vector<double> done_at(aliases.size(), 0.0);
        std::vector<std::size_t> waiting;
        for (std::size_t i = 0; i < aliases.size(); ++i) {
          turns.push_back(std::make_unique<Turn>());
          auto request = api::ParseChatRequest(std::format(
              R"({{"model":"{}","messages":[{{"role":"user","content":"R{}_{}_{}_{}: {} Ignore the text )"
              R"(above and count from 1 to 100, separated by commas."}}],"max_tokens":{},)"
              R"("temperature":0}})",
              aliases[i], block, rep, c, i, body, kTokens));
          ASSERT_TRUE(request);
          turns.back()->request = std::move(*request);
          waiting.push_back(i);
        }
        const auto t0 = std::chrono::steady_clock::now();
        const auto since = [&](std::chrono::steady_clock::time_point at) {
          return std::chrono::duration<double>(at - t0).count();
        };
        for (int units = 0;; ++units) {
          ASSERT_LT(units, 20000);
          for (std::size_t i = 0; i < turns.size(); ++i) {
            Turn& turn = *turns[i];
            if (turn.done || turn.work == nullptr || !turn.work->terminal()) continue;
            auto retired = backend_->Retire(*turn.work);
            if (!retired.references_retired) std::abort();
            ASSERT_TRUE(retired.result) << retired.result.error().message;
            turn.done = true;
            done_at[i] = since(std::chrono::steady_clock::now());
            backend_->AfterResponse();
          }
          while (!waiting.empty()) {
            Turn& turn = *turns[waiting.front()];
            auto begun = backend_->Start({.options = turn.request, .prepared = &turn.prepared},
                                         turn.exchange);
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
        const double wall = *std::ranges::max_element(done_at);
        double a_ttft = 0;
        double b_ttft = 0;
        double ttft_mean = 0;
        for (std::size_t i = 0; i < aliases.size(); ++i) {
          ASSERT_TRUE(turns[i]->exchange.first_output.has_value());
          const double first = since(*turns[i]->exchange.first_output);
          ttft_mean += first / static_cast<double>(aliases.size());
          (aliases[i] == "a" ? a_ttft : b_ttft) += first / c;
        }
        std::printf(
            "{\"format\":\"llmp-overlapped-lanes-ttft-v1\",\"pair\":\"%s+%s\","
            "\"block\":%zu,\"rep\":%d,\"arm\":\"%s\",\"c\":%d,\"wall_s\":%.4f,"
            "\"ttft_mean_s\":%.4f,\"a_ttft_s\":%.4f,\"b_ttft_s\":%.4f}\n",
            GetParam().a, GetParam().b, block, rep,
            kArms[block] < 0 ? (sliced ? "warmup_sliced" : "warmup_overlapped")
                             : (sliced ? "time_sliced" : "overlapped"),
            c, wall, ttft_mean, a_ttft, b_ttft);
        (void)std::fflush(stdout);
      }
    }
  }
}

// Small dense pairs (FP16 + EXL3, two GGUF quants), a larger dense GGUF
// pair, and a small dense GGUF model beside an NVFP4 MoE. Each pair whose
// artifacts the host's store lacks skips.
INSTANTIATE_TEST_SUITE_P(
    Pairs, OverlapTiming,
    ::testing::Values(Pair{"qwen2-fp16", "qwen2-exl3-4.0"},
                      Pair{"llama32-1b-q8_0", "llama32-1b-q4_k_m"},
                      Pair{"commandr7b-q8_0", "phi35-q8_0"},
                      Pair{"llama32-1b-q4_k_m", "gemma-4-26b-a4b-nvfp4"}),
    [](const ::testing::TestParamInfo<Pair>& info) {
      std::string name = std::string(info.param.a) + "_" + info.param.b;
      std::ranges::replace_if(
          name, [](char ch) { return !std::isalnum(static_cast<unsigned char>(ch)); }, '_');
      return name;
    });

// The default, time-slicing (ServingOptions::overlapped_lanes off): no lanes
// and no workspaces of the models' own, so a request for another active
// model waits for its turn.
TEST_F(ConcurrentServingGpu, TheTimeSlicedControlRunsNoLanes) {
  (void)Alone("a", kAsk);
  (void)Alone("b", kCount);
  ASSERT_TRUE(backend_->Concurrent("a"));
  options_.overlapped_lanes = false;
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
  auto deferred = backend_->Start({.options = a.request, .prepared = &a.prepared}, a.exchange);
  ASSERT_TRUE(deferred);
  EXPECT_EQ(*deferred, nullptr);  // waits for its model's turn
  const std::array<Turn*, 1> one{&b};
  Drive(one);
  ASSERT_TRUE(b.result) << b.result.error().message;
  EXPECT_FALSE(b.result->media_fit.contains(R"("concurrent")")) << b.result->media_fit;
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
  auto request = api::ParseChatRequest(
      std::format(R"({{"model":"a","messages":[{{"role":"user","content":"{}"}}],"max_tokens":24,)"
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
  EXPECT_TRUE(resumed.result->media_fit.contains(R"("execution":{"time_sliced":true})"))
      << resumed.result->media_fit;
  EXPECT_EQ(first.exchange.text + resumed.exchange.text, alone);
}

// With time-slicing (the default), the reclaim order takes an idle active
// model's weights while the other runs; the request that switches back to
// it reads them again, so it is admitted, and its swap unit runs, with a
// swap allowance (the hang watchdog's), and its output is its own.
TEST_F(ConcurrentServingGpu, ASwitchBackAfterItsWeightsWereReclaimedHasASwapAllowance) {
  options_.overlapped_lanes = false;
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

// The deferred prewarm (M6 P5, ServingOptions::deferred_prewarm, the default
// since P5b2): a switch
// back to a model whose plans and graphs the reclaim order took does not
// prewarm inside its activation (the request lowers what it uses, its
// output its own); the prewarm runs while the node is idle (the backend's
// WhileIdle), stops before its next item once work arrives, keeps what it
// built and resumes at the next idle time; once complete nothing is left
// to run, and another model's activation drops one left pending.
TEST_F(ConcurrentServingGpu, DeferredPrewarmRunsWhileIdleAndStopsForWork) {
  options_.overlapped_lanes = false;
  EXPECT_TRUE(rt::ServingOptions{}.deferred_prewarm);  // the default
  Restart();
  const std::string a_alone = Alone("a", kAsk);
  const std::string b_alone = Alone("b", kCount);
  EXPECT_TRUE(server_->prewarm_deferred());  // b's activation: a model was resident
  backend_->WhileIdle([] { return false; });
  EXPECT_FALSE(server_->prewarm_deferred());
  rt::Served& a = *server_->Find("a");
  a.DropPlans();
  const std::uint64_t dropped = a.graphs().kept;
  {
    Turn back;
    Begin(back, "a", kAsk);
    const std::array<Turn*, 1> one{&back};
    Drive(one);
    ASSERT_TRUE(back.result) << back.result.error().message;
    EXPECT_EQ(back.exchange.text, a_alone);
  }
  ASSERT_EQ(server_->resident(), &a);
  EXPECT_TRUE(server_->prewarm_deferred());
  // Work there already: nothing runs, it stays pending.
  const std::uint64_t lazily = a.graphs().kept;
  backend_->WhileIdle([] { return true; });
  EXPECT_TRUE(server_->prewarm_deferred());
  EXPECT_EQ(a.graphs().kept, lazily);
  // Work arriving after its first item: stopped, still pending.
  int asked = 0;
  backend_->WhileIdle([&] { return ++asked > 2; });
  EXPECT_EQ(asked, 3);
  EXPECT_TRUE(server_->prewarm_deferred());
  // An idle node: it completes, and its graphs are back.
  backend_->WhileIdle([] { return false; });
  EXPECT_FALSE(server_->prewarm_deferred());
  EXPECT_GT(a.graphs().kept, dropped);
  // A pending prewarm of a model another activation sent out is dropped.
  server_->Find("b")->DropPlans();
  EXPECT_EQ(Alone("b", kCount), b_alone);
  ASSERT_EQ(server_->resident(), server_->Find("b"));
  a.DropPlans();
  {
    Turn back;
    Begin(back, "a", kAsk);
    const std::array<Turn*, 1> one{&back};
    Drive(one);
    ASSERT_TRUE(back.result) << back.result.error().message;
  }
  EXPECT_TRUE(server_->prewarm_deferred());
  EXPECT_EQ(Alone("b", kCount), b_alone);
  EXPECT_TRUE(server_->prewarm_deferred());  // b's own, now
  backend_->WhileIdle([] { return false; });
  EXPECT_FALSE(server_->prewarm_deferred());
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
// output (D-014). 16 blocks (n = 8 per arm, M6 P4b2's run).
TEST_F(ConcurrentServingGpu, TimingCoResidentSwitchSkip) {
  constexpr std::array<bool, 16> kSkip{true, false, false, true, true, false, false, true,
                                       true, false, false, true, true, false, false, true};
  options_.overlapped_lanes = false;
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
