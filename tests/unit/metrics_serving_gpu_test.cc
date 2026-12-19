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
// its units as compute, within its wall time. An explicit warm job (M6 W2)
// brings a cold model's weights into free room, and its next turn reads
// none of them (its time to first token measured against a cold turn's).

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
#include <thread>
#include <utility>

#include "base/json.h"
#include "expected_error.h"
#include "runtime/metrics.h"
#include "runtime/node_diagnostics.h"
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
  // Units that committed its tokens (the route's TTFT and ITL), the first's
  // end.
  std::uint32_t generated_units = 0;
  std::chrono::steady_clock::time_point first_token{};
  void Generated() override {
    if (generated_units++ == 0) first_token = std::chrono::steady_clock::now();
  }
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

namespace llmp::runtime {
// The reclaim order's selection for a need, as Reclaim would make it (M6
// D1's what-if), none of it taken.
struct ServerTestAccess {
  static ReclaimWhatIf Plan(Server& s, std::uint64_t needed) {
    return s.PlanReclaim(needed, true, nullptr, {}, /*swap=*/false);
  }
};
}  // namespace llmp::runtime

namespace {

// The node's diagnostics (M6 D1) on real weights, through the backend's
// management queries as the driver answers them: each activation's
// what-if names the path, what goes out and what is read, and the swap
// that follows reads exactly that; the status follows the swaps; a
// reclaim takes the victims the what-if named for the same need, and its
// explanation is in the log. Aliases, reasons and numbers only (D-014).
class NodeDiagnosticsGpu : public MetricsServingGpu {
 protected:
  void SetUp() override {
    options_.single_resident_control = true;  // every activation a swap
    SetUpServer();
  }
  // A query's answer, parsed (the answer kept alive with it).
  struct Answer {
    std::string text;
    json::Document doc;
  };
  Answer Ask(std::string_view query, std::string_view body) {
    auto answered = backend_->Diagnose(query, body, {});
    EXPECT_TRUE(answered) << query << ": " << (answered ? "" : answered.error().message);
    Answer a{.text = answered ? *answered : std::string("{}"), .doc = {}};
    auto parsed = json::Parse(a.text);
    EXPECT_TRUE(parsed) << a.text;
    if (parsed) a.doc = std::move(*parsed);
    return a;
  }
  static std::uint64_t U(const json::Value& v, std::string_view name) {
    const auto found = v.find(name);
    return found && found->uint64() ? *found->uint64() : ~std::uint64_t{0};
  }
  static std::string_view S(const json::Value& v, std::string_view name) {
    const auto found = v.find(name);
    return found ? found->string() : std::string_view{};
  }
  static bool B(const json::Value& v, std::string_view name) {
    const auto found = v.find(name);
    return found && found->boolean();
  }
};

TEST_F(NodeDiagnosticsGpu, TheWhatIfIsTheDecisionTheNodeThenMakes) {
  backend_->SampleMetrics(registry_);
  registry_.Publish();
  // Nothing runs: A's first load reads its closure.
  const Answer a_if = Ask("what-if", R"({"model":"a"})");
  const json::Value a_root = a_if.doc.root();
  EXPECT_EQ(S(a_root, "path"), "first_load") << a_if.text;
  EXPECT_TRUE(B(a_root, "admitted")) << a_if.text;
  const std::uint64_t a_read = U(a_root, "read_bytes");
  EXPECT_GT(a_read, 0U);
  const std::uint64_t read0 = Node().swap_read_bytes;
  const std::string first =
      std::format(R"({{"role":"user","content":{}}})", Quoted("Name three colors."));
  CountingExchange a_turn;
  ASSERT_TRUE(Turn("a", first, a_turn));
  // The weights it named came in; the bytes read are their files' (the
  // backing rounds each extent up to the allocation granule).
  const Answer loaded = Ask("status", "");
  EXPECT_EQ(U(loaded.doc.root().find("models")->at(0), "weight_resident_bytes"), a_read)
      << loaded.text;
  EXPECT_GT(Node().swap_read_bytes - read0, 0U);
  EXPECT_LE(Node().swap_read_bytes - read0, a_read + U(a_root, "restore_bytes"));

  // A runs with a conversation: B's activation is a swap sending A out,
  // its state written back, B's closure read.
  const Answer b_if = Ask("what-if", R"({"model":"b"})");
  const json::Value b_root = b_if.doc.root();
  EXPECT_EQ(S(b_root, "path"), "swap") << b_if.text;
  EXPECT_TRUE(B(b_root, "admitted")) << b_if.text;
  ASSERT_TRUE(b_root.find("out").has_value());
  ASSERT_EQ(b_root.find("out")->size(), 1U);
  EXPECT_EQ(b_root.find("out")->at(0).string(), "a");
  // Its conversation written back, or dropped where the spill write
  // budget's value gate says recomputing it is cheaper.
  EXPECT_TRUE(U(b_root, "written_back_bytes") > 0 || U(b_root, "dropped_conversations") > 0)
      << b_if.text;
  const std::uint64_t b_read = U(b_root, "read_bytes");
  EXPECT_GT(b_read, 0U);
  // A request's room is decided once its model runs.
  EXPECT_FALSE(backend_->Diagnose("what-if", R"({"model":"b","tokens":64})", {}));
  const std::uint64_t read1 = Node().swap_read_bytes;
  CountingExchange b_turn;
  ASSERT_TRUE(Turn("b", std::format(R"({{"role":"user","content":{}}})", Quoted("Count to five.")),
                   b_turn));
  EXPECT_GT(Node().swap_read_bytes - read1, 0U);
  EXPECT_LE(Node().swap_read_bytes - read1, b_read + U(b_root, "restore_bytes"));

  // The status follows: B runs whole, A went out with its state on disk.
  const Answer status = Ask("status", "");
  const json::Value node = *status.doc.root().find("node");
  EXPECT_GT(U(node, "budget_bytes"), 0U) << status.text;
  EXPECT_GT(U(*node.find("occupancy"), "total_bytes"), 0U);
  const json::Value models = *status.doc.root().find("models");
  ASSERT_EQ(models.size(), 2U);
  EXPECT_EQ(S(models.at(0), "model"), "a");
  EXPECT_FALSE(B(models.at(0), "running"));
  EXPECT_FALSE(B(models.at(0), "active"));
  // What the what-if said went to disk did (a copy stays resident until
  // the room is needed: release is not eviction, D-007).
  EXPECT_EQ(U(models.at(0), "state_spilled_bytes"), U(b_root, "written_back_bytes"))
      << status.text << b_if.text;
  EXPECT_EQ(B(models.at(0), "written_back"), U(b_root, "written_back_bytes") > 0);
  EXPECT_EQ(S(models.at(1), "model"), "b");
  EXPECT_TRUE(B(models.at(1), "running"));
  EXPECT_EQ(U(models.at(1), "weight_resident_bytes"), U(models.at(1), "weight_bytes"));
  EXPECT_EQ(U(models.at(1), "weight_resident_bytes"), b_read) << b_if.text;
  const Answer request = Ask("what-if", R"({"model":"b","tokens":64})");
  EXPECT_GT(U(request.doc.root(), "state_bytes"), 0U) << request.text;
  EXPECT_TRUE(B(request.doc.root(), "admitted")) << request.text;

  // The order's selection for 64 MiB, then the reclaim itself: the same
  // victims, explained in the log.
  constexpr std::uint64_t kNeed = std::uint64_t{64} << 20U;
  const rt::ReclaimWhatIf plan = rt::ServerTestAccess::Plan(*server_, kNeed);
  const std::uint64_t freed = server_->Reclaim(kNeed, true, "a diagnostics test");
  EXPECT_GE(freed, kNeed);
  ASSERT_FALSE(server_->reclaim_log().records().empty());
  const llmp::memory::ReclaimRecord& took = server_->reclaim_log().records().back();
  EXPECT_EQ(took.why, "a diagnostics test");
  EXPECT_EQ(took.first, plan.empty_backing);
  ASSERT_EQ(plan.selection.rounds, 1U);
  EXPECT_TRUE(plan.selection.sufficient);
  ASSERT_EQ(took.explanation.victims.size(), plan.selection.victims.size());
  for (std::size_t i = 0; i < plan.selection.victims.size(); ++i) {
    const auto& want = plan.selection.victims[i];
    const auto& got = took.explanation.victims[i];
    EXPECT_EQ(got.kind, want.kind) << i;
    EXPECT_EQ(got.owner, want.owner) << i;
    EXPECT_EQ(got.count, want.count) << i;
    EXPECT_EQ(got.bytes, want.bytes) << i;
  }
  const Answer log = Ask("evictions", "");
  EXPECT_TRUE(log.text.contains("a diagnostics test")) << log.text;

  // M_state, set and restored: the cap follows.
  const Answer zero = Ask("memory", R"({"retained_state_gib":0})");
  EXPECT_TRUE(B(zero.doc.root(), "overridden")) << zero.text;
  EXPECT_EQ(U(zero.doc.root(), "cap_bytes"), 0U);
  const Answer back = Ask("memory", R"({"retained_state_gib":null})");
  EXPECT_FALSE(B(back.doc.root(), "overridden")) << back.text;
  EXPECT_EQ(U(back.doc.root(), "retained_state_gib"), config_.memory.retained_state_gib.value);
  EXPECT_FALSE(backend_->Diagnose("memory", R"({"retained_state_gib":-1})", {}));
  EXPECT_FALSE(backend_->Diagnose("memory", R"({"other":1})", {}));

  // Names and numbers only: no prompt or output text.
  for (const std::string& said : {status.text, a_if.text, b_if.text, log.text}) {
    for (const std::string_view text : {"colors", "five"}) EXPECT_FALSE(said.contains(text));
    if (!a_turn.text.empty()) EXPECT_FALSE(said.contains(a_turn.text));
  }
}

// An explicit warm job (M6 W2, D-041) on real weights, under the
// time-slicing control (every activation a swap): A cold (its weights sent
// out after B's swap), a warm job reads them into the free room in steps as
// the idle driver runs them, and A's next turn (a new conversation) reads
// none of its weights; its time to first token is measured against a cold
// turn's, interleaved cold, warm, warm, cold (a measured number, not a
// timing gate). Between the warm job's first step and the rest, B (running)
// takes a turn, against B's turns with no job pending: a job between steps
// holds nothing that slows a turn. Only free room is used: nothing of B's is
// evicted by the job.
class WarmServingGpu : public NodeDiagnosticsGpu {  // the time-slicing control
 protected:
  struct Job {
    std::string status;
    std::uint64_t weight_bytes = 0;
    std::uint64_t resident_bytes = 0;
    std::uint64_t warmed_bytes = 0;
    std::uint64_t steps = 0;
    double step_seconds = 0;
  };
  Job Read(std::string_view query, std::string_view body = "") {
    auto answered = backend_->Diagnose(query, body, {});
    EXPECT_TRUE(answered) << query << ": " << (answered ? "" : answered.error().message);
    Job job;
    if (!answered) return job;
    auto doc = json::Parse(*answered);
    EXPECT_TRUE(doc) << *answered;
    if (!doc) return job;
    const json::Value root = doc->root();
    job.status = std::string(root.find("status")->string());
    job.weight_bytes = root.find("weight_bytes")->uint64().value_or(0);
    job.resident_bytes = root.find("resident_bytes")->uint64().value_or(0);
    job.warmed_bytes = root.find("warmed_bytes")->uint64().value_or(0);
    job.steps = root.find("steps")->uint64().value_or(0);
    job.step_seconds = root.find("step_seconds")->float64().value_or(0);
    return job;
  }
  // A's weights out: B's turn swaps A out, then what is left of A's goes.
  void SendAOut(int cycle) {
    CountingExchange b;
    ASSERT_TRUE(Turn("b",
                     std::format(R"({{"role":"user","content":{}}})",
                                 Quoted(std::format("Count to {}.", 3 + cycle))),
                     b));
    ASSERT_TRUE(server_->EvictPaged(*server_->Find("a")));
  }
  // A turn's time to first token, in seconds (arrival to its first token,
  // its swap inside), and what its swap read.
  struct Timed {
    double ttft = 0;
    std::uint64_t read = 0;
  };
  Timed TimedTurn(std::string_view alias, std::string_view prompt) {
    CountingExchange x;
    const auto began = std::chrono::steady_clock::now();
    const auto done =
        Turn(alias, std::format(R"({{"role":"user","content":{}}})", Quoted(prompt)), x);
    EXPECT_TRUE(done) << (done ? "" : done.error().message);
    EXPECT_GE(x.generated_units, 1U);
    return {.ttft = std::chrono::duration<double>(x.first_token - began).count(),
            .read = x.paged.read_bytes};
  }
};

TEST_F(WarmServingGpu, AWarmJobBringsTheWeightsInAndTheNextTurnReadsNone) {
  // A and B each loaded once (their plans built), A's weights then sent out.
  CountingExchange first;
  ASSERT_TRUE(Turn("a", std::format(R"({{"role":"user","content":{}}})", Quoted("Hi.")), first));
  const std::array<bool, 4> warmed_arm = {false, true, true, false};
  std::array<Timed, 4> a_turns{};
  std::array<Timed, 4> b_turns{};
  Job warm{};
  for (std::size_t cycle = 0; cycle < warmed_arm.size(); ++cycle) {
    SendAOut(static_cast<int>(cycle));
    const Answer cold = Ask("status", "");
    const json::Value a_status = cold.doc.root().find("models")->at(0);
    ASSERT_EQ(S(a_status, "model"), "a");
    EXPECT_EQ(U(a_status, "weight_resident_bytes"), 0U) << cold.text;
    const std::uint64_t b_resident =
        U(cold.doc.root().find("models")->at(1), "weight_resident_bytes");
    const std::string b_prompt = std::format("Name {} fruits.", 2 + cycle);
    if (warmed_arm[cycle]) {
      Job submitted = Read("warm", R"({"model":"a"})");
      EXPECT_EQ(submitted.status, "queued");
      EXPECT_EQ(submitted.resident_bytes, 0U);
      // The first step as the idle driver runs it, then B's turn with the
      // job pending, then the rest of the job.
      ASSERT_EQ(backend_->WarmDue(), std::chrono::milliseconds(0));
      backend_->WarmStep();
      b_turns[cycle] = TimedTurn("b", b_prompt);
      for (int i = 0; i < 100000; ++i) {
        if (backend_->WarmDue() == std::chrono::milliseconds(0)) {
          backend_->WarmStep();
        } else if (Read("warm-jobs/warm-1").status == "running") {
          std::this_thread::sleep_for(std::chrono::milliseconds(5));  // room in flight
        } else {
          break;
        }
      }
      warm = Read("warm-jobs/warm-1");
      ASSERT_EQ(warm.status, "done");
      EXPECT_EQ(warm.resident_bytes, warm.weight_bytes);
      EXPECT_EQ(warm.warmed_bytes, warm.weight_bytes);
      const Answer after = Ask("status", "");
      EXPECT_EQ(U(after.doc.root().find("models")->at(0), "weight_resident_bytes"),
                warm.weight_bytes)
          << after.text;
      // Only free room: B's weights are all still in.
      EXPECT_EQ(U(after.doc.root().find("models")->at(1), "weight_resident_bytes"), b_resident)
          << after.text;
    } else {
      b_turns[cycle] = TimedTurn("b", b_prompt);
    }
    a_turns[cycle] = TimedTurn("a", std::format("Spell the word {}.", 10 + cycle));
  }
  double cold_ttft = 0;
  double warm_ttft = 0;
  double cold_b = 0;
  double warm_b = 0;
  for (std::size_t cycle = 0; cycle < warmed_arm.size(); ++cycle) {
    std::printf("cycle %zu (%s): A ttft %.4f s, read %llu B; B ttft %.4f s\n", cycle,
                warmed_arm[cycle] ? "warm" : "cold", a_turns[cycle].ttft,
                static_cast<unsigned long long>(a_turns[cycle].read), b_turns[cycle].ttft);
    (warmed_arm[cycle] ? warm_ttft : cold_ttft) += a_turns[cycle].ttft / 2;
    (warmed_arm[cycle] ? warm_b : cold_b) += b_turns[cycle].ttft / 2;
  }
  // The warm turns' swaps read none of A's weights (what they read is the
  // state a swap restores): a small part of what the cold turns read.
  const std::uint64_t cold_read = std::min(a_turns[0].read, a_turns[3].read);
  EXPECT_GT(cold_read, warm.weight_bytes / 2);
  for (const std::size_t cycle : {1U, 2U}) EXPECT_LT(a_turns[cycle].read * 4, cold_read) << cycle;
  std::printf(
      "warm job: %llu B in %llu steps, %.4f s (%.2f GB/s, %.4f s a step); A ttft cold %.4f s, "
      "warm %.4f s (%.2fx); B ttft with no job %.4f s, with one pending %.4f s\n",
      static_cast<unsigned long long>(warm.warmed_bytes),
      static_cast<unsigned long long>(warm.steps), warm.step_seconds,
      warm.step_seconds > 0 ? static_cast<double>(warm.warmed_bytes) / warm.step_seconds / 1e9 : 0,
      warm.steps > 0 ? warm.step_seconds / static_cast<double>(warm.steps) : 0, cold_ttft,
      warm_ttft, warm_ttft > 0 ? cold_ttft / warm_ttft : 0, cold_b, warm_b);
}

// The warm step's chunk (WarmJobs::kChunkBytes) against its read rate on
// this machine: A's weights sent out, then read back whole by
// Server::Warm's steps of each chunk size, in an interleaved order, twice
// each. Printed, not gated: the chunk bounds how long a request arriving
// mid-step waits, the rate how soon an idle gap's warm is done.
TEST_F(WarmServingGpu, TheWarmChunkAgainstItsReadRate) {
  CountingExchange first;
  ASSERT_TRUE(Turn("a", std::format(R"({{"role":"user","content":{}}})", Quoted("Hi.")), first));
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  const std::array<std::uint64_t, 8> order = {32 * kMiB,   128 * kMiB, 512 * kMiB, 2048 * kMiB,
                                              2048 * kMiB, 512 * kMiB, 128 * kMiB, 32 * kMiB};
  for (std::size_t i = 0; i < order.size(); ++i) {
    SendAOut(static_cast<int>(i));
    rt::Served& a = *server_->Find("a");
    double seconds = 0;
    double longest = 0;
    std::uint64_t bytes = 0;
    int steps = 0;
    for (int n = 0; n < 100000; ++n) {
      auto step = server_->Warm(a, order[i]);
      ASSERT_TRUE(step) << step.error();
      seconds += step->seconds;
      longest = std::max(longest, step->seconds);
      bytes += step->loaded_bytes;
      if (step->loaded_bytes != 0) ++steps;
      if (step->outcome == rt::WarmStepReport::Outcome::kResident) break;
      ASSERT_NE(step->outcome, rt::WarmStepReport::Outcome::kNoRoom);
      if (step->outcome == rt::WarmStepReport::Outcome::kWaiting)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::printf("chunk %4llu MiB: %llu B in %d steps, %.4f s (%.2f GB/s), longest step %.4f s\n",
                static_cast<unsigned long long>(order[i] / kMiB),
                static_cast<unsigned long long>(bytes), steps, seconds,
                seconds > 0 ? static_cast<double>(bytes) / seconds / 1e9 : 0, longest);
  }
}

}  // namespace
