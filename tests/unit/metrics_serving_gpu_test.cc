// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// `/metrics`' counting hooks on real weights (D-044; label `models`,
// functional, not timing): two published Qwen2.5 0.5B artifacts (FP16 and
// EXL3 4.0 bpw) on one server, the node backend's cooperative path driving
// chat turns A, B, then A's conversation again, as the chat route does. After
// each turn the backend samples into the registry and it publishes; every
// count moves by exactly what the turn served (its admission's prompt
// tokens, the reuse its usage reports, the tokens it generated), the other
// model's counts stay where they were, residency follows the swaps and
// each activation is one swap observed. The rendered text names aliases
// only, never the prompts or the answers (D-014). Under the time-slicing
// control, each turn's breakdown (M6 S2) reports its swap as paging and
// its units as compute, within its wall time.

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
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "base/json.h"
#include "expected_error.h"
#include "runtime/metrics.h"
#include "runtime/service_backend.h"
#include "runtime/serving.h"
#include "v1_frozen.h"

namespace {

namespace rt = llmp::runtime;
namespace api = llmp::runtime::api;
namespace cfg = llmp::config;
namespace fs = std::filesystem;
namespace json = llmp::base::json;
namespace m = llmp::runtime::metrics;

// What the backend told the exchange: the admission's prompt, the text and
// the units that committed tokens.
class CountingExchange final : public api::Exchange {
 public:
  std::uint32_t prompt_tokens = 0;
  std::string text;
  bool Admit(const Admission& admission) override {
    prompt_tokens = admission.prompt_tokens;
    return true;
  }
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
  // Units that committed its tokens (the route's TTFT and ITL).
  std::uint32_t generated_units = 0;
  void Generated() override { ++generated_units; }
  // Its breakdown's parts (M6 S2): paging it waited for, its compute.
  api::Paging paged;
  std::uint32_t swaps = 0;
  double computed = 0;
  std::uint32_t computed_units = 0;
  void Paged(const api::Paging& paging) override {
    paged.seconds += paging.seconds;
    paged.restore_seconds += paging.restore_seconds;
    paged.read_bytes += paging.read_bytes;
    paged.written_bytes += paging.written_bytes;
    if (paging.swap) ++swaps;
  }
  void Computed(double seconds) override {
    EXPECT_GE(seconds, 0.0);
    computed += seconds;
    ++computed_units;
  }
  void Preempted(double /*seconds*/) override { ADD_FAILURE() << "a lone turn is never preempted"; }
};

std::string Quoted(std::string_view text) {
  std::string out;
  json::AppendQuoted(text, out);
  return out;
}

class MetricsServingGpu : public ::testing::Test {
 protected:
  void SetUp() override { SetUpServer(); }
  void SetUpServer() {
    const auto a = llmp::test_support::V1IdNamed("qwen2-fp16");
    const auto b = llmp::test_support::V1IdNamed("qwen2-exl3-4.0");
    if (!a || !b) GTEST_SKIP() << "no published v1 qwen2-fp16 and qwen2-exl3-4.0 artifacts";
    std::error_code error;
    // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
    const char* base = std::getenv("LLMP_TEST_SCRATCH");
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    fs::create_directories(root, error);
    std::string name = (root / "metrics-serving-XXXXXX").string();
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
    server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_);
    const auto started = server_->Start(false);
    ASSERT_TRUE(started) << (started ? "" : started.error());
    memory_ = std::make_shared<rt::RequestMemory>(rt::kRequestMemoryFloor);
    backend_ =
        std::make_unique<rt::service_detail::NodeBackend>(*server_, config_, memory_, log_);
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

  // One chat request to its end on the cooperative path, as the server
  // drives it, then the server's publication.
  std::expected<api::Completion, api::Error> Turn(std::string_view alias, std::string_view messages,
                                                  CountingExchange& exchange) {
    auto request = api::ParseChatRequest(std::format(
        R"({{"model":"{}","messages":[{}],"max_tokens":16,"temperature":0}})", alias, messages));
    EXPECT_TRUE(request) << (request ? "" : request.error().message);
    if (!request) return std::unexpected(request.error());
    auto started = backend_->Start({.options = *request}, exchange);
    if (!started) return std::unexpected(started.error());
    if (!*started) {
      ADD_FAILURE() << "deferred";
      return std::unexpected(api::Error{
          .status = 503, .type = "server_error", .message = "deferred", .param = "", .code = ""});
    }
    auto work = std::move(*started);
    peak_kv_ = 0.0;
    while (!work->terminal()) {
      const std::array<api::CooperativeBackend::Work*, 1> owners{work.get()};
      const auto unit = backend_->NextUnit(owners);
      if (!unit) {
        ADD_FAILURE() << unit.error();
        break;
      }
      if (const auto advanced = backend_->Advance(owners); !advanced) {
        ADD_FAILURE() << advanced.error();
        break;
      }
      // Mid-turn, as the route samples after each unit: its member's state
      // is the KV-cache usage.
      backend_->SampleMetrics(registry_);
      if (const m::ModelSeries* live = registry_.Find(alias);
          live != nullptr && live->kv_cache_usage) {
        peak_kv_ = std::max(peak_kv_, *live->kv_cache_usage);
      }
    }
    auto retired = backend_->Retire(*work);
    if (!retired.references_retired) std::abort();
    backend_->AfterResponse();
    backend_->SampleMetrics(registry_);
    registry_.Publish();
    return std::move(retired.result);
  }

  // A copy of the alias's last published series, and the node's.
  m::ModelSeries Series(std::string_view alias) const {
    const auto snapshot = registry_.Latest();
    for (const auto& series : snapshot->models)
      if (series.alias == alias) return series;
    ADD_FAILURE() << "no series for " << alias;
    return m::ModelSeries(std::string(alias));
  }
  m::NodeSeries Node() const { return registry_.Latest()->node; }

  // The served turn moved `alias`'s counts by exactly what it served.
  void ExpectServed(std::string_view alias, const m::ModelSeries& before,
                    const api::Completion& done, const CountingExchange& exchange) const {
    const m::ModelSeries after = Series(alias);
    EXPECT_GT(exchange.prompt_tokens, 0U);
    EXPECT_GT(done.completion_tokens, 0U);
    EXPECT_EQ(after.prompt_tokens - before.prompt_tokens, exchange.prompt_tokens);
    EXPECT_EQ(after.prefix_cache_queries - before.prefix_cache_queries, exchange.prompt_tokens);
    EXPECT_EQ(after.prefix_cache_hits - before.prefix_cache_hits, done.cached_tokens);
    EXPECT_EQ(after.generation_tokens - before.generation_tokens, done.completion_tokens);
    // One TTFT, then an ITL a unit: at least one unit, never more than
    // the tokens it committed.
    EXPECT_GE(exchange.generated_units, 1U);
    EXPECT_LE(exchange.generated_units, done.completion_tokens);
    EXPECT_TRUE(after.resident);
    EXPECT_GT(peak_kv_, 0.0);  // mid-turn its state held positions
    EXPECT_LE(peak_kv_, 1.0);
    ASSERT_TRUE(after.kv_cache_usage.has_value());
    EXPECT_EQ(*after.kv_cache_usage, 0.0);  // its turn retired: no member holds state
  }

  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  fs::path scratch_;
  std::FILE* log_ = nullptr;
  std::unique_ptr<rt::Server> server_;
  std::shared_ptr<rt::RequestMemory> memory_;
  m::Metrics registry_{"test"};
  double peak_kv_ = 0.0;  // the turn's largest mid-turn KV-cache usage
  std::unique_ptr<rt::service_detail::NodeBackend> backend_;
};

TEST_F(MetricsServingGpu, CountsMoveByWhatEachTurnServedAcrossASwitch) {
  backend_->SampleMetrics(registry_);
  registry_.Publish();
  const m::NodeSeries start = Node();
  EXPECT_GT(start.budget_bytes, 0U);

  // A, from nothing resident: one activation.
  const std::string first_user = Quoted("Name three colors.");
  const std::string first = std::format(R"({{"role":"user","content":{}}})", first_user);
  const m::ModelSeries a0 = Series("a");
  CountingExchange a_turn;
  const auto a_done = Turn("a", first, a_turn);
  ASSERT_TRUE(a_done) << a_done.error().message;
  ExpectServed("a", a0, *a_done, a_turn);
  EXPECT_EQ(Node().swaps - start.swaps, 1U);

  // B: A's counts stay. Two 0.5B models fit together, so A stays resident
  // beside B (M6 P4, co-resident placements): its gauge and KV sample stay.
  const m::ModelSeries a1 = Series("a");
  const m::ModelSeries b0 = Series("b");
  CountingExchange b_turn;
  const auto b_done =
      Turn("b", std::format(R"({{"role":"user","content":{}}})", Quoted("Count to five.")), b_turn);
  ASSERT_TRUE(b_done) << b_done.error().message;
  ExpectServed("b", b0, *b_done, b_turn);
  const m::ModelSeries a2 = Series("a");
  EXPECT_EQ(a2.prompt_tokens, a1.prompt_tokens);
  EXPECT_EQ(a2.generation_tokens, a1.generation_tokens);
  ASSERT_TRUE(server_->Find("a")->residency().active);
  EXPECT_TRUE(a2.resident);
  EXPECT_TRUE(a2.kv_cache_usage.has_value());
  EXPECT_TRUE(Series("b").resident);
  EXPECT_EQ(Node().swaps - start.swaps, 2U);

  // A's conversation again: its reuse (restored or recomputed) is its hits,
  // and its prompt's tokens still count whole.
  CountingExchange again;
  const auto a_again =
      Turn("a",
           std::format(R"({},{{"role":"assistant","content":{}}},{{"role":"user","content":{}}})",
                       first, Quoted(a_turn.text), Quoted("And three more.")),
           again);
  ASSERT_TRUE(a_again) << a_again.error().message;
  ExpectServed("a", a2, *a_again, again);
  ASSERT_TRUE(server_->Find("b")->residency().active);
  EXPECT_TRUE(Series("b").resident);
  const m::NodeSeries end = Node();
  EXPECT_EQ(end.swaps - start.swaps, 3U);
  EXPECT_EQ(end.swap_seconds.count() - start.swap_seconds.count(), 3U);
  EXPECT_GT(end.swap_read_bytes, start.swap_read_bytes);
  EXPECT_GT(end.page_in_events, start.page_in_events);
  std::printf("A again: %u prompt tokens, %u reused, %u generated\n", again.prompt_tokens,
              a_again->cached_tokens, a_again->completion_tokens);

  // Aliases and counts only.
  // Through the route's rendering: the series' exposition lines.
  const std::string text = m::Render(*registry_.Latest());
  const m::ModelSeries a_end = Series("a");
  EXPECT_TRUE(text.contains("# TYPE vllm:generation_tokens_total counter\n"));
  EXPECT_TRUE(text.contains(std::format("vllm:generation_tokens_total{{model_name=\"a\"}} {}.0\n",
                                        a_end.generation_tokens)));
  EXPECT_TRUE(text.contains(std::format("vllm:prompt_tokens_total{{model_name=\"a\"}} {}.0\n",
                                        a_end.prompt_tokens)));
  EXPECT_TRUE(text.contains(std::format("llmp_swaps_total {}.0\n", end.swaps)));
  EXPECT_TRUE(text.contains(R"(llmp_model_resident{model_name="a"} 1.0)"));
  EXPECT_TRUE(text.contains(R"(llmp_model_resident{model_name="b"} 1.0)"));
  for (const std::string_view said : {"colors", "five", "three more"})
    EXPECT_FALSE(text.contains(said)) << said;
  if (!a_turn.text.empty()) EXPECT_FALSE(text.contains(a_turn.text));
}

// A request's breakdown (M6 S2) through a real A -> B -> A switch, every
// activation a swap (the time-slicing control: B's activation sends A out,
// A's sends B out): each turn's swap is its paging, with the bytes the
// swap read, and the units it took part in its compute; together they fit
// inside the turn's wall time, which they mostly fill (the remainder is
// host work: rendering, admission, retirement).
class BreakdownServingGpu : public MetricsServingGpu {
 protected:
  void SetUp() override {
    options_.single_resident_control = true;
    SetUpServer();
  }
};

TEST_F(BreakdownServingGpu, EachTurnsSwapIsItsPagingAndItsUnitsItsCompute) {
  const std::string first =
      std::format(R"({{"role":"user","content":{}}})", Quoted("Name three colors."));
  struct Turned {
    CountingExchange exchange;
    double wall = 0;
  };
  const auto turn = [&](std::string_view alias, const std::string& messages, Turned& into) {
    const auto began = std::chrono::steady_clock::now();
    const auto done = Turn(alias, messages, into.exchange);
    into.wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    ASSERT_TRUE(done) << done.error().message;
  };
  Turned a;
  turn("a", first, a);
  Turned b;
  turn("b", std::format(R"({{"role":"user","content":{}}})", Quoted("Count to five.")), b);
  ASSERT_FALSE(server_->Find("a")->residency().active) << "the control sends A out for B";
  Turned again;
  turn("a",
       std::format(R"({},{{"role":"assistant","content":{}}},{{"role":"user","content":{}}})",
                   first, Quoted(a.exchange.text), Quoted("And three more.")),
       again);
  ASSERT_FALSE(server_->Find("b")->residency().active);

  for (const auto& [name, t] :
       {std::pair{"A", &a}, std::pair{"B", &b}, std::pair{"A again", &again}}) {
    const CountingExchange& x = t->exchange;
    std::printf(
        "%s: wall %.3f s, paging %.3f s (%u swaps, restore %.3f s, read %llu B, wrote %llu B), "
        "compute %.3f s in %u units\n",
        name, t->wall, x.paged.seconds, x.swaps, x.paged.restore_seconds,
        static_cast<unsigned long long>(x.paged.read_bytes),
        static_cast<unsigned long long>(x.paged.written_bytes), x.computed, x.computed_units);
    EXPECT_EQ(x.swaps, 1U) << name;
    EXPECT_GT(x.paged.seconds, 0.0) << name;
    EXPECT_GE(x.paged.seconds, x.paged.restore_seconds) << name;
    EXPECT_GT(x.computed, 0.0) << name;
    EXPECT_GE(x.computed_units, 1U) << name;
    const double remainder = t->wall - x.paged.seconds - x.computed;
    EXPECT_GE(remainder, 0.0) << name << ": no part counted twice";
    EXPECT_LE(remainder, t->wall / 2) << name << ": the parts are most of the turn";
  }
  // The first loads read their weights; A's return reads what B's
  // activation took of it (possibly nothing, when the budget held both).
  EXPECT_GT(a.exchange.paged.read_bytes, 0U);
  EXPECT_GT(b.exchange.paged.read_bytes, 0U);
}

}  // namespace
