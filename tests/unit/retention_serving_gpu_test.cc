// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Retention entries on a real model (M6 R4; label `models`, functional, not
// timing). A published Llama 3.2 1B artifact (Q4_K_M or Q8_0) serves a cooperative chat
// whose prompt fills whole 2 MiB state extents (2,048 positions of each K or
// V tensor; the fake backend's models never fill one, and Qwen2.5 0.5B's
// 8,192-position extents need more than its runner's context): its retirement publishes a
// continuation entry whose claim holds the branch's sealed blocks, the next turn's admission finds
// that entry and publishes its own, and an unrelated conversation on the one slot (its state
// cleared or spilled) leaves no claim behind; teardown then drops the rest.

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "base/json.h"
#include "catalog/catalog.h"
#include "engine/paged_node.h"
#include "engine/slot_lifecycle.h"
#include "expected_error.h"
#include "memory/reclaim.h"
#include "memory/spill_budget.h"
#include "runtime/entry_meta.h"
#include "runtime/node_diagnostics.h"
#include "runtime/retention_serving.h"
#include "runtime/service_backend.h"
#include "runtime/serving.h"
#include "v1_frozen.h"

namespace llmp::runtime {
// The reclaim order's selection for a need, as Reclaim would make it (M6
// D1's what-if), none of it taken.
struct ServerTestAccess {
  static ReclaimWhatIf Plan(Server& s, std::uint64_t needed) {
    return s.PlanReclaim(needed, true, nullptr, {}, /*swap=*/false);
  }
  static Status MakeRoomForSwap(Server& s, Served& m) { return s.MakeRoomForSwap(m, {}); }
  static Status SpillBranchesToStore(Server& s, Llm& l, SpillView view, bool allow_partial_room,
                                     std::size_t* dropped_idle, std::size_t* dropped_paused,
                                     std::uint64_t* written_bytes) {
    return s.SpillBranchesToStore(l, view, allow_partial_room, dropped_idle, dropped_paused,
                                  written_bytes);
  }
};
}  // namespace llmp::runtime

namespace {

namespace rt = llmp::runtime;
namespace api = llmp::runtime::api;
namespace cfg = llmp::config;
namespace fs = std::filesystem;
namespace json = llmp::base::json;

constexpr std::uint64_t kExtent = std::uint64_t{2} << 20U;
constexpr auto kContinuation = static_cast<std::size_t>(rt::EntryClass::kContinuation);

class Capture final : public api::Exchange {
 public:
  std::string content;
  bool admitted = false;
  std::optional<std::string> continuation;  // the `llmp-continuation` handle
  bool Admit(const Admission& admission) override {
    admitted = true;
    continuation = admission.continuation;
    return true;
  }
  // Set: the client leaves after this many content pieces (each later
  // call returns false, as a gone client's do).
  std::optional<std::size_t> leaves_after;
  std::size_t pieces = 0;
  bool gone = false;
  std::optional<rt::Phase> phase;  // the last phase the request entered
  bool Next(rt::Phase entered, std::uint64_t) override {
    phase = entered;
    return !gone;
  }
  bool Reasoning(std::string_view) override { return !gone; }
  bool Content(std::string_view text) override {
    if (gone || (leaves_after && pieces >= *leaves_after)) {
      gone = true;
      return false;
    }
    ++pieces;
    content.append(text);
    return true;
  }
  bool Content(std::string_view text, std::vector<api::TokenLogprob>&&) override {
    return Content(text);
  }
  bool Continue() override { return !gone; }
  // What the server tracked the request by as it was queued (M6 B2c).
  const api::Arrival* arrived = nullptr;
  const api::Arrival* arrival() const override { return arrived; }
};

class DenseDecoderRetentionGpu : public ::testing::Test {
 protected:
  cfg::NodeConfig config;
  cfg::RuntimeRoles roles;
  rt::ServingOptions options;
  fs::path scratch;
  std::FILE* log = nullptr;
  std::unique_ptr<rt::Server> server;
  std::shared_ptr<rt::RequestMemory> memory;
  rt::Llm* llm = nullptr;

  // The artifacts the test may run on, the first staged one taken.
  virtual std::vector<std::string> Names() const {
    return {"llama32-1b-q4_k_m", "llama32-1b-q8_0"};
  }
  // Before the server starts: a fixture's own model settings and options.
  virtual void Tune(cfg::ModelEntry& /*entry*/) {}
  // Other models configured beside "m" (named "o0", "o1", ...): the first
  // staged artifact of each list; skipped when one has none staged.
  virtual std::vector<std::vector<std::string>> Others() const { return {}; }

  void SetUp() override {
    // Either Llama 3.2 1B artifact (one state layout); skipped when the
    // store holds neither (models are not pinned on every host).
    const fs::path store = llmp::test_support::V1Store();
    std::optional<std::string> id;
    std::error_code error;
    for (const std::string& name : Names()) {
      if (auto named = llmp::test_support::V1IdNamed(name);
          named && fs::is_directory(store / *named, error)) {
        id = std::move(named);
        break;
      }
    }
    if (!id) GTEST_SKIP() << "no staged " << Names().front() << " v1 artifact in " << store;
    // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
    const char* base = std::getenv("LLMP_TEST_SCRATCH");
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    fs::create_directories(root, error);
    std::string name = (root / "retention-serving-XXXXXX").string();
    ASSERT_NE(mkdtemp(name.data()), nullptr);
    scratch = name;
    log = std::tmpfile();
    ASSERT_NE(log, nullptr);
    roles.installed = llmp::test_support::V1Store();
    roles.spill = scratch / "spill";
    roles.state = scratch / "state";
    for (const auto& path : {roles.spill, roles.state}) {
      ASSERT_TRUE(fs::create_directory(path));
      ASSERT_EQ(chmod(path.c_str(), 0700), 0);
    }
    cfg::ModelEntry entry;
    entry.name = "m";
    entry.artifact = *id;
    entry.overrides["context"] = std::int64_t{8192};
    entry.overrides["max_slots"] = std::int64_t{1};
    Tune(entry);
    config.models.push_back(std::move(entry));
    const auto others = Others();
    for (std::size_t i = 0; i < others.size(); ++i) {
      std::optional<std::string> other;
      for (const std::string& candidate : others[i]) {
        if (auto named = llmp::test_support::V1IdNamed(candidate);
            named && fs::is_directory(store / *named, error)) {
          other = std::move(named);
          break;
        }
      }
      if (!other) GTEST_SKIP() << "no staged " << others[i].front() << " v1 artifact in " << store;
      cfg::ModelEntry more;
      more.name = std::format("o{}", i);
      more.artifact = *other;
      more.overrides["context"] = std::int64_t{4096};
      more.overrides["max_slots"] = std::int64_t{1};
      config.models.push_back(std::move(more));
    }
    server = std::make_unique<rt::Server>(config, roles, options, log);
    const auto started = server->Start(false);
    ASSERT_TRUE(started) << (started ? "" : started.error());
    llm = dynamic_cast<rt::Llm*>(server->Find("m"));
    ASSERT_NE(llm, nullptr);
    memory = std::make_shared<rt::RequestMemory>(rt::kRequestMemoryFloor);
  }

  void TearDown() override {
    if (server) {
      const auto down = server->TearDown();
      EXPECT_TRUE(down) << llmp::test_support::Failed(down).value_or("");
      server.reset();
    }
    if (log != nullptr) (void)std::fclose(log);
    std::error_code error;
    if (!scratch.empty()) fs::remove_all(scratch, error);
  }

  static api::ChatRequest Chat(std::string_view messages) {
    auto request = api::ParseChatRequest(
        std::format(R"({{"model":"m","messages":[{}],"max_tokens":4,"temperature":0}})", messages));
    EXPECT_TRUE(request) << (request ? "" : request.error().message);
    return request ? std::move(*request) : api::ChatRequest{};
  }

  // A user message of about 3K tokens (Llama's tokenizer splits numbers
  // into groups of up to three digits): past the first 2,048 positions of
  // every K and V tensor, so its turn claims sealed blocks.
  // `set` picks another sequence of as many 4-digit numbers.
  // `diverge`: from that number on, set 1's (a prompt sharing only a
  // prefix of set 0's).
  static std::string LongMessage(std::uint32_t set = 0, std::uint32_t diverge = 1100) {
    std::string numbers = "Remember these numbers:";
    for (std::uint32_t i = 0; i < 1100; ++i) {
      const std::uint32_t from = i < diverge ? set : set + 1;
      numbers += std::format(" {}", 1000 + (((i * 7919U) + (from * 104729U)) % 9000U));
    }
    return Message("user", numbers + "\nWhich number came first?");
  }

  static std::string Message(std::string_view role, std::string_view content) {
    std::string quoted;
    json::AppendQuoted(content, quoted);
    return std::format(R"({{"role":"{}","content":{}}})", role, quoted);
  }

  // One request to its end on the cooperative path, as the server drives it
  // (`resume`: continuing where it yielded its place).
  // (`arrival`: what the server tracked it by as it was queued).
  std::expected<api::Completion, api::Error> Run(const api::ChatRequest& request, Capture& exchange,
                                                 const api::Yielded* resume = nullptr,
                                                 const api::Arrival* arrival = nullptr) {
    return RunWith(request, exchange, {}, resume, arrival);
  }
  // As Run, `between` called before each unit with the unit's index.
  using Between = std::function<void(rt::service_detail::NodeBackend&,
                                     api::CooperativeBackend::Work&, std::size_t)>;
  std::expected<api::Completion, api::Error> RunWith(const api::ChatRequest& request,
                                                     Capture& exchange, const Between& between,
                                                     const api::Yielded* resume = nullptr,
                                                     const api::Arrival* arrival = nullptr) {
    rt::service_detail::NodeBackend backend(*server, config, memory, log);
    auto started = backend.Start(api::CooperativeBackend::Request{.options = request,
                                                                  .literal = nullptr,
                                                                  .resume = resume,
                                                                  .prepared = nullptr,
                                                                  .arrival = arrival},
                                 exchange);
    if (!started) return std::unexpected(started.error());
    if (!*started) {
      return std::unexpected(api::Error{
          .status = 503, .type = "server_error", .message = "deferred", .param = "", .code = ""});
    }
    auto work = std::move(*started);
    for (std::size_t units = 0; !work->terminal(); ++units) {
      if (between) {
        between(backend, *work, units);
        if (work->terminal()) break;
      }
      const std::array<api::CooperativeBackend::Work*, 1> owners{work.get()};
      if (const auto unit = backend.NextUnit(owners); !unit) {
        ADD_FAILURE() << unit.error();
        break;
      }
      if (const auto advanced = backend.Advance(owners); !advanced) {
        ADD_FAILURE() << advanced.error();
        break;
      }
    }
    auto retired = backend.Retire(*work);
    if (!retired.references_retired) std::abort();
    backend.AfterResponse();
    return std::move(retired.result);
  }

  // One request on the serial path (Backend::Complete), as the server
  // serves a chat whose empty cohort's first Start deferred (M6 B2c).
  std::expected<api::Completion, api::Error> RunSerial(const api::ChatRequest& request,
                                                       Capture& exchange) {
    rt::service_detail::NodeBackend backend(*server, config, memory, log);
    auto done = backend.Complete(request, exchange);
    backend.AfterResponse();
    return done;
  }

  rt::ServingRetentionStats Stats() {
    rt::ServingRetention* entries = server->retention_entries();
    EXPECT_NE(entries, nullptr);
    return entries != nullptr ? entries->Stats() : rt::ServingRetentionStats{};
  }

  // The catalog's own count, independent of ServingRetention's books: the
  // distinct state extents (in the state or detached from it) some claim
  // holds, each charged once however many claims name it.
  std::uint64_t CatalogClaimedBytes() {
    std::vector<llmp::catalog::ExtentId> ids = llm->state();
    const auto detached = llm->runner().slots().detached_state();
    ids.insert(ids.end(), detached.begin(), detached.end());
    std::uint64_t claimed = 0;
    auto& node = server->node();
    const auto counted = node.Call(
        [&]() -> llmp::engine::Status {
          for (const auto id : ids) {
            const auto view = node.catalog().Describe(id);
            if (view && view->claims != 0) claimed += view->descriptor.size.value();
          }
          return {};
        },
        "counting the test's claimed state");
    EXPECT_TRUE(counted) << (counted ? "" : counted.error());
    return claimed;
  }

  static void Print(std::string_view when, const rt::ServingRetentionStats& s) {
    std::printf(
        "[%.*s] published %llu, refused %llu, retained %.1f MiB, continuation entries "
        "%zu, hits %llu, continued %llu\n",
        static_cast<int>(when.size()), when.data(), static_cast<unsigned long long>(s.published),
        static_cast<unsigned long long>(s.refused),
        static_cast<double>(s.retained_bytes) / (1U << 20U), s.index.entries[kContinuation],
        static_cast<unsigned long long>(s.index.hits[kContinuation]),
        static_cast<unsigned long long>(s.continued));
  }
};

TEST_F(DenseDecoderRetentionGpu, AContinuationEntryClaimsSealedBlocksAndIsFoundNextTurn) {
  ASSERT_GT(server->RetainedCap(), 0U) << "M_state leaves no room on this node";
  // About 3K tokens (Llama's tokenizer splits numbers into groups of up to
  // three digits): past the first 2,048 positions of every K and V tensor.
  std::string numbers = "Remember these numbers:";
  for (std::uint32_t i = 0; i < 1100; ++i) {
    numbers += std::format(" {}", 1000 + ((i * 7919U) % 9000U));
  }
  const std::string first = Message("user", numbers + "\nWhich number came first?");

  Capture a;
  const auto request_a = Chat(first);
  auto done_a = Run(request_a, a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  const std::size_t history_a = llm->history().size();
  std::printf("first turn: %zu tokens processed\n", history_a);
  ASSERT_GT(history_a, 2048U) << "the prompt must fill whole state extents";
  const auto after_a = Stats();
  Print("first turn", after_a);
  EXPECT_EQ(after_a.published, 1U);
  EXPECT_EQ(after_a.refused, 0U);
  EXPECT_EQ(after_a.index.entries[kContinuation], 1U);
  EXPECT_GE(after_a.retained_bytes, kExtent) << "the entry's claim holds the sealed blocks";
  EXPECT_EQ(after_a.retained_bytes % kExtent, 0U);
  EXPECT_EQ(CatalogClaimedBytes(), after_a.retained_bytes);

  // The next turn extends the first: its admission finds the entry, and its
  // retirement publishes its own (the blocks they share counted once).
  Capture b;
  const auto request_b =
      Chat(first + "," + Message("assistant", a.content) + "," + Message("user", "And last?"));
  auto done_b = Run(request_b, b);
  ASSERT_TRUE(done_b) << done_b.error().message;
  const auto after_b = Stats();
  Print("second turn", after_b);
  EXPECT_EQ(after_b.index.hits[kContinuation], 1U) << "the first turn's entry was found";
  // Through its recorded input end (a hit on the chat template's preamble
  // alone also counts as a continuation hit, so the hit count proves nothing).
  EXPECT_EQ(after_b.continued, 1U) << "the next turn continued the first";
  EXPECT_EQ(after_b.published, 2U);
  EXPECT_EQ(after_b.index.entries[kContinuation], 2U);
  EXPECT_GE(after_b.retained_bytes, after_a.retained_bytes);
  // Both entries claim the blocks the first turn sealed (the second seals
  // more only past another 2,048 positions): the catalog charges each once,
  // and so must the cap's books.
  EXPECT_EQ(after_b.retained_bytes, CatalogClaimedBytes()) << "shared blocks are counted once";
  if (llm->history().size() / 2048 == history_a / 2048) {
    EXPECT_EQ(after_b.retained_bytes, after_a.retained_bytes) << "shared blocks are counted once";
  }

  // An unrelated conversation on the one slot clears the branch: its
  // entries claim their whole state (Llama's is per position, R5b2b), so
  // they outlive it in the region the branch moved off.
  Capture c;
  auto done_c = Run(Chat(Message("user", "Say hello.")), c);
  ASSERT_TRUE(done_c) << done_c.error().message;
  const auto after_c = Stats();
  Print("unrelated turn", after_c);
  EXPECT_GT(after_c.retained_bytes, after_b.retained_bytes) << "the earlier entries outlive it";
  EXPECT_EQ(CatalogClaimedBytes(), after_c.retained_bytes) << "the catalog counts each once";
  EXPECT_EQ(after_c.continued, 1U) << "the unrelated turn continued nothing";
  EXPECT_EQ(after_c.index.entries[kContinuation], 3U) << "both earlier entries and its own";
}

// An output-only resumption (its generation finished before it yielded,
// only its output left to send) runs no native work: the free branch its
// history matched best holds another conversation's state, which it must
// not publish as its own, under its own scope.
TEST_F(DenseDecoderRetentionGpu, AnOutputOnlyResumptionPublishesNoOtherConversationsState) {
  Capture a;
  auto request_a = Chat(Message("user", "Which planet is the largest?"));
  request_a.principal_scope = "scope-a";
  auto done_a = Run(request_a, a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  const auto after_a = Stats();
  ASSERT_EQ(after_a.published, 1U);
  ASSERT_FALSE(llm->history().empty());

  // Another conversation, in another scope, with the same prompt (so the
  // branch's history begins with its input: only its being output-only
  // tells it the first scope's output is not its own), yielded with its
  // generation complete: its record parked with its continuation (as
  // Retire parks one).
  Capture b;
  auto request_b = Chat(Message("user", "Which planet is the largest?"));
  request_b.principal_scope = "scope-b";
  auto rendered = rt::service_detail::PrepareChat(*llm, request_b, b, *memory);
  ASSERT_TRUE(rendered) << rendered.error().message;
  {
    const auto& history = llm->history();
    const auto& input = rendered->tokens();
    ASSERT_TRUE(history.size() > input.size() &&
                std::ranges::equal(input, std::span(history).first(input.size())))
        << "the branch's history begins with the other scope's input";
  }
  rt::Generation generation;
  generation.tokens = {rendered->tokens().back()};
  generation.stopped = true;
  auto output = std::make_shared<rt::service_detail::ChatOutput::State>(llm->tokenizer(), false,
                                                                        nullptr, nullptr);
  auto resume = rt::service_detail::KeepContinuation(*rendered, generation, rt::GenerateOptions{},
                                                     std::move(output), 0, *memory);
  ASSERT_TRUE(resume) << resume.error().message;
  rt::ServingRetention* entries = server->retention_entries();
  ASSERT_NE(entries, nullptr);
  auto admitted = entries->Admit(rt::TrackedRequest{.domain = llm->PrefixDomainFor(),
                                                    .scope = "scope-b",
                                                    .tokens = rendered->tokens(),
                                                    .affinity = std::nullopt,
                                                    .mode = rt::RetainMode::kRetain,
                                                    .context_compacted = false},
                                 rt::RetentionClock::now());
  ASSERT_TRUE(admitted) << admitted.error();
  const std::shared_ptr<api::Yielded> yielded = *resume;
  entries->Park({.id = admitted->id, .handle = admitted->handle}, yielded);

  auto done_b = Run(request_b, b, yielded.get());
  ASSERT_TRUE(done_b) << done_b.error().message;
  const auto after_b = Stats();
  Print("output-only resumption", after_b);
  EXPECT_EQ(after_b.published, after_a.published) << "it published the other scope's state";
  EXPECT_EQ(after_b.index.entries[kContinuation], 1U);
  EXPECT_FALSE(entries->Unpark(yielded.get()).has_value()) << "its record was taken back";
}

// A final turn releases the tip it continued even when it publishes no
// state of its own (D-148): here an output-only resumption, which ran no
// native work, of a `llmp-retain: final` turn that extends the first.
TEST_F(DenseDecoderRetentionGpu, AFinalTurnThatPublishesNothingStillReleasesItsTip) {
  Capture a;
  const std::string first = Message("user", "Which planet is the largest?");
  auto done_a = Run(Chat(first), a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  ASSERT_EQ(Stats().index.entries[kContinuation], 1U);

  Capture b;
  auto request_b =
      Chat(first + "," + Message("assistant", a.content) + "," + Message("user", "Thanks."));
  request_b.retain = rt::RetainMode::kFinal;
  auto rendered = rt::service_detail::PrepareChat(*llm, request_b, b, *memory);
  ASSERT_TRUE(rendered) << rendered.error().message;
  rt::Generation generation;
  generation.tokens = {rendered->tokens().back()};
  generation.stopped = true;
  auto output = std::make_shared<rt::service_detail::ChatOutput::State>(llm->tokenizer(), false,
                                                                        nullptr, nullptr);
  auto resume = rt::service_detail::KeepContinuation(*rendered, generation, rt::GenerateOptions{},
                                                     std::move(output), 0, *memory);
  ASSERT_TRUE(resume) << resume.error().message;
  rt::ServingRetention* entries = server->retention_entries();
  ASSERT_NE(entries, nullptr);
  auto admitted = entries->Admit(rt::TrackedRequest{.domain = llm->PrefixDomainFor(),
                                                    .scope = request_b.principal_scope,
                                                    .tokens = rendered->tokens(),
                                                    .affinity = std::nullopt,
                                                    .mode = rt::RetainMode::kFinal,
                                                    .context_compacted = false},
                                 rt::RetentionClock::now());
  ASSERT_TRUE(admitted) << admitted.error();
  ASSERT_TRUE(admitted->lookup.hit && admitted->lookup.hit->continues)
      << "the final turn continues the first";
  const std::shared_ptr<api::Yielded> yielded = *resume;
  entries->Park({.id = admitted->id, .handle = admitted->handle}, yielded);

  auto done_b = Run(request_b, b, yielded.get());
  ASSERT_TRUE(done_b) << done_b.error().message;
  const auto after_b = Stats();
  Print("final output-only resumption", after_b);
  EXPECT_EQ(after_b.index.entries[kContinuation], 0U) << "the tip it continued was released";
  EXPECT_EQ(after_b.retained_bytes, 0U);
  EXPECT_EQ(CatalogClaimedBytes(), 0U);
}

// B2's wire through the node backend (D-148): a retaining turn's admission
// carries its lineage handle (`llmp-continuation`), a final or
// non-retaining one's none; a close of the handle in its own scope ends the
// lineage's entries and drops their claims, in another scope nothing.
TEST_F(DenseDecoderRetentionGpu, AHandleIsIssuedOnlyToRetainingTurnsAndItsCloseEndsTheEntries) {
  const std::string first = LongMessage();
  Capture a;
  auto request_a = Chat(first);
  request_a.principal_scope = "scope-h";
  auto done_a = Run(request_a, a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  ASSERT_TRUE(a.admitted);
  ASSERT_TRUE(a.continuation.has_value()) << "a retaining turn gets its handle";
  EXPECT_FALSE(a.continuation->empty());
  const auto after_a = Stats();
  ASSERT_EQ(after_a.index.entries[kContinuation], 1U);
  ASSERT_GE(after_a.retained_bytes, kExtent);

  rt::service_detail::NodeBackend backend(*server, config, memory, log);
  backend.CloseContinuation("another-scope", *a.continuation);
  EXPECT_EQ(Stats().index.entries[kContinuation], 1U) << "a handle opens only in its scope";
  EXPECT_EQ(Stats().retained_bytes, after_a.retained_bytes);
  backend.CloseContinuation("scope-h", *a.continuation);
  const auto closed = Stats();
  Print("closed", closed);
  EXPECT_EQ(closed.index.entries[kContinuation], 0U) << "the close ended the lineage's entry";
  EXPECT_EQ(closed.retained_bytes, 0U);
  EXPECT_EQ(CatalogClaimedBytes(), 0U) << "and dropped its claim";

  for (const rt::RetainMode mode : {rt::RetainMode::kNoRetain, rt::RetainMode::kFinal}) {
    Capture n;
    auto request = Chat(Message("user", "Which planet is the largest?"));
    request.principal_scope = "scope-h";
    request.retain = mode;
    auto done = Run(request, n);
    ASSERT_TRUE(done) << done.error().message;
    EXPECT_TRUE(n.admitted);
    EXPECT_FALSE(n.continuation.has_value()) << "a turn that keeps nothing gets no handle";
  }
  EXPECT_EQ(Stats().published, after_a.published) << "neither published an entry";
}

// M6 B2b through the node backend: a turn tracked as it was queued
// (Backend::Arrived) and admitted from that record; a close that arrived
// while it waited covers it (no handle, nothing published, no claim), and a
// turn queued after the close is a new conversation. No record outlives
// its request.
TEST_F(DenseDecoderRetentionGpu, ACloseCoversATurnQueuedBeforeIt) {
  const std::string first = LongMessage();
  Capture a;
  auto done_a = Run(Chat(first), a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  ASSERT_TRUE(a.continuation.has_value());
  ASSERT_EQ(Stats().index.entries[kContinuation], 1U);
  const auto request_b =
      Chat(first + "," + Message("assistant", a.content) + "," + Message("user", "Thanks."));
  const auto arrival_of = [](const api::ChatRequest& request) {
    return std::make_shared<const api::Arrival>(api::Arrival{.scope = request.principal_scope,
                                                             .claude_session_id = {},
                                                             .claude_agent_id = {},
                                                             .retain = rt::RetainMode::kRetain,
                                                             .context_compacted = false});
  };
  rt::service_detail::NodeBackend backend(*server, config, memory, log);
  const auto queued = arrival_of(request_b);
  backend.Arrived(queued);
  backend.CloseContinuation(request_b.principal_scope, *a.continuation);
  EXPECT_EQ(Stats().index.entries[kContinuation], 0U);
  const auto after = arrival_of(request_b);
  backend.Arrived(after);
  ASSERT_EQ(server->retention_entries()->tracked(), 2U);

  Capture b;
  auto done_b = Run(request_b, b, nullptr, queued.get());
  ASSERT_TRUE(done_b) << done_b.error().message;
  EXPECT_TRUE(b.admitted);
  EXPECT_FALSE(b.content.empty()) << "a covered turn still answers";
  EXPECT_FALSE(b.continuation.has_value()) << "a covered queued turn gets no handle";
  const auto covered = Stats();
  EXPECT_EQ(covered.index.entries[kContinuation], 0U) << "nothing recreated the conversation";
  EXPECT_EQ(CatalogClaimedBytes(), 0U);

  Capture c;
  auto done_c = Run(request_b, c, nullptr, after.get());
  ASSERT_TRUE(done_c) << done_c.error().message;
  ASSERT_TRUE(c.continuation.has_value()) << "queued after the close: a new conversation";
  EXPECT_NE(*c.continuation, *a.continuation);
  EXPECT_EQ(Stats().index.entries[kContinuation], 1U);
  EXPECT_EQ(server->retention_entries()->tracked(), 0U);
}

// M6 B2c: the serial path (Backend::Complete) issues handles and publishes
// as a cohort member does: a retaining turn's admission carries its
// lineage's handle and its retirement publishes its continuation from the
// default branch; the next turn continues it under the same handle; a
// non-retaining one gets none; a close ends the lineage's entries.
TEST_F(DenseDecoderRetentionGpu, TheSerialPathIssuesHandlesPublishesAndClosesApply) {
  const std::string first = LongMessage();
  Capture a;
  auto request_a = Chat(first);
  request_a.principal_scope = "scope-s";
  auto done_a = RunSerial(request_a, a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  ASSERT_TRUE(a.continuation.has_value()) << "a retaining serial turn gets its handle";
  const auto after_a = Stats();
  Print("serial turn", after_a);
  EXPECT_EQ(after_a.published, 1U);
  EXPECT_EQ(after_a.index.entries[kContinuation], 1U);
  EXPECT_GE(after_a.retained_bytes, kExtent) << "the entry's claim holds the sealed blocks";
  EXPECT_EQ(CatalogClaimedBytes(), after_a.retained_bytes);

  Capture b;
  auto request_b =
      Chat(first + "," + Message("assistant", a.content) + "," + Message("user", "And last?"));
  request_b.principal_scope = "scope-s";
  auto done_b = RunSerial(request_b, b);
  ASSERT_TRUE(done_b) << done_b.error().message;
  ASSERT_TRUE(b.continuation.has_value());
  EXPECT_EQ(*b.continuation, *a.continuation) << "the lineage's handle";
  const auto after_b = Stats();
  Print("serial next turn", after_b);
  EXPECT_EQ(after_b.continued, after_a.continued + 1) << "the next turn continued the first";
  EXPECT_EQ(after_b.published, 2U);
  EXPECT_EQ(after_b.retained_bytes, CatalogClaimedBytes());

  Capture n;
  auto request_n = Chat(Message("user", "Which planet is the largest?"));
  request_n.principal_scope = "scope-s";
  request_n.retain = rt::RetainMode::kNoRetain;
  auto done_n = RunSerial(request_n, n);
  ASSERT_TRUE(done_n) << done_n.error().message;
  EXPECT_TRUE(n.admitted);
  EXPECT_FALSE(n.continuation.has_value()) << "a turn that keeps nothing gets no handle";
  EXPECT_EQ(Stats().published, 2U);

  rt::service_detail::NodeBackend backend(*server, config, memory, log);
  backend.CloseContinuation("scope-s", *a.continuation);
  const auto closed = Stats();
  Print("serial closed", closed);
  EXPECT_EQ(closed.index.entries[kContinuation], 0U) << "the close ended the lineage's entries";
  EXPECT_EQ(closed.retained_bytes, 0U);
  EXPECT_EQ(CatalogClaimedBytes(), 0U);
  EXPECT_EQ(server->retention_entries()->tracked(), 0U);
}

// M6 B2c: a serial turn tracked as it was queued is admitted from that
// record (Exchange::arrival): a close that arrived while it waited covers
// it (no handle, nothing published, no claim); one queued after the close
// is a new conversation; a compaction signal releases its session's
// continuation.
TEST_F(DenseDecoderRetentionGpu, ACloseOrACompactionCoversASerialTurnQueuedBeforeIt) {
  const std::string first = LongMessage();
  Capture a;
  auto request_a = Chat(first);
  request_a.claude_session_id = "session-s";
  auto done_a = RunSerial(request_a, a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  ASSERT_TRUE(a.continuation.has_value());
  ASSERT_EQ(Stats().index.entries[kContinuation], 1U);
  const auto request_b =
      Chat(first + "," + Message("assistant", a.content) + "," + Message("user", "Thanks."));
  const auto arrival_of = [](const api::ChatRequest& request, bool compacted = false) {
    return std::make_shared<const api::Arrival>(api::Arrival{.scope = request.principal_scope,
                                                             .claude_session_id = "session-s",
                                                             .claude_agent_id = {},
                                                             .retain = rt::RetainMode::kRetain,
                                                             .context_compacted = compacted});
  };
  rt::service_detail::NodeBackend backend(*server, config, memory, log);
  const auto queued = arrival_of(request_b);
  backend.Arrived(queued);
  backend.CloseContinuation(request_b.principal_scope, *a.continuation);
  EXPECT_EQ(Stats().index.entries[kContinuation], 0U);
  const auto after = arrival_of(request_b);
  backend.Arrived(after);
  ASSERT_EQ(server->retention_entries()->tracked(), 2U);

  Capture b;
  b.arrived = queued.get();
  auto done_b = RunSerial(request_b, b);
  ASSERT_TRUE(done_b) << done_b.error().message;
  EXPECT_TRUE(b.admitted);
  EXPECT_FALSE(b.content.empty()) << "a covered turn still answers";
  EXPECT_FALSE(b.continuation.has_value()) << "a covered queued serial turn gets no handle";
  EXPECT_EQ(Stats().index.entries[kContinuation], 0U) << "nothing recreated the conversation";
  EXPECT_EQ(CatalogClaimedBytes(), 0U);

  Capture c;
  c.arrived = after.get();
  auto done_c = RunSerial(request_b, c);
  ASSERT_TRUE(done_c) << done_c.error().message;
  ASSERT_TRUE(c.continuation.has_value()) << "queued after the close: a new conversation";
  EXPECT_NE(*c.continuation, *a.continuation);
  EXPECT_EQ(Stats().index.entries[kContinuation], 1U);
  EXPECT_EQ(server->retention_entries()->tracked(), 0U);

  // A compaction-signalled turn of the session, queued (its signal applied
  // as it arrives): the session's continuation is released, and the
  // signalled turn itself retains.
  auto request_d = Chat(Message("user", "Summary: numbers were listed."));
  request_d.claude_session_id = "session-s";
  request_d.context_compacted = true;
  const auto compacting = arrival_of(request_d, true);
  backend.Arrived(compacting);
  EXPECT_EQ(Stats().index.entries[kContinuation], 0U) << "the compaction released it";
  Capture d;
  d.arrived = compacting.get();
  auto done_d = RunSerial(request_d, d);
  ASSERT_TRUE(done_d) << done_d.error().message;
  EXPECT_TRUE(d.continuation.has_value()) << "the signalled turn itself may retain";
  EXPECT_EQ(Stats().index.entries[kContinuation], 1U);
  EXPECT_EQ(server->retention_entries()->tracked(), 0U);
}

// A serial turn cut short (its client gone mid-decode) did not complete:
// as a cancelled cohort member's, it publishes nothing and leaves no
// record; a final one cut short releases nothing, so the next turn still
// continues the tip under its handle (M6 B2c).
TEST_F(DenseDecoderRetentionGpu, ASerialTurnCutShortPublishesAndReleasesNothing) {
  const std::string first = LongMessage();
  Capture a;
  auto done_a = RunSerial(Chat(first), a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  ASSERT_TRUE(a.continuation.has_value());
  const auto after_a = Stats();
  ASSERT_EQ(after_a.index.entries[kContinuation], 1U);

  Capture left;
  auto request_left = Chat(LongMessage(1));
  request_left.max_tokens = 32;
  left.leaves_after = 1;
  auto done_left = RunSerial(request_left, left);
  ASSERT_TRUE(done_left) << done_left.error().message;
  ASSERT_TRUE(left.gone) << "the client left mid-decode";
  const auto after_left = Stats();
  Print("retaining turn cut short", after_left);
  EXPECT_EQ(after_left.published, after_a.published) << "an incomplete turn published";
  EXPECT_EQ(server->retention_entries()->tracked(), 0U);

  const std::string next =
      first + "," + Message("assistant", a.content) + "," + Message("user", "Thanks.");
  Capture final_left;
  auto request_final = Chat(next);
  request_final.retain = rt::RetainMode::kFinal;
  request_final.max_tokens = 32;
  final_left.leaves_after = 1;
  auto done_final = RunSerial(request_final, final_left);
  ASSERT_TRUE(done_final) << done_final.error().message;
  ASSERT_TRUE(final_left.gone);
  const auto after_final = Stats();
  Print("final turn cut short", after_final);
  EXPECT_EQ(after_final.index.entries[kContinuation], after_left.index.entries[kContinuation])
      << "an incomplete final turn released the tip it continued";
  EXPECT_EQ(server->retention_entries()->tracked(), 0U);

  Capture c;
  auto done_c = RunSerial(Chat(next), c);
  ASSERT_TRUE(done_c) << done_c.error().message;
  ASSERT_TRUE(c.continuation.has_value());
  EXPECT_EQ(*c.continuation, *a.continuation) << "the lineage's handle";
  EXPECT_EQ(Stats().continued, after_final.continued + 1) << "the next turn continued the tip";
}

// A final turn (`llmp-retain: final`) that ran its prompt releases the tip
// it continued, publishes nothing and leaves no claim.
TEST_F(DenseDecoderRetentionGpu, AFinalTurnReleasesTheTipItContinued) {
  const std::string first = LongMessage();
  Capture a;
  auto done_a = Run(Chat(first), a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  const auto after_a = Stats();
  ASSERT_EQ(after_a.index.entries[kContinuation], 1U);
  ASSERT_GE(after_a.retained_bytes, kExtent);

  Capture b;
  auto request_b =
      Chat(first + "," + Message("assistant", a.content) + "," + Message("user", "Thanks."));
  request_b.retain = rt::RetainMode::kFinal;
  auto done_b = Run(request_b, b);
  ASSERT_TRUE(done_b) << done_b.error().message;
  EXPECT_FALSE(b.continuation.has_value());
  const auto after_b = Stats();
  Print("final turn", after_b);
  EXPECT_EQ(after_b.continued, 1U) << "the final turn continued the first";
  EXPECT_EQ(after_b.published, after_a.published);
  EXPECT_EQ(after_b.index.entries[kContinuation], 0U) << "the tip it continued was released";
  EXPECT_EQ(after_b.retained_bytes, 0U);
  EXPECT_EQ(CatalogClaimedBytes(), 0U);
}

// M6 R6 on real state: the M_state cap ends an entry by dropping its claim,
// never the branch's state (release is not eviction, D-007); a spill of the
// idle branch keeps the entry (its claim dropped) and the next turn restores
// the state exactly, its output what the resident state gave (a restore's
// invariant at the same composition); then the maintenance sweep, its idle
// clocks advanced past seven days, ends the entries as expired, keeps a
// branch a suspended request holds (D-050) and releases it once idle, and
// the next turn recomputes from nothing.
TEST_F(DenseDecoderRetentionGpu, TheCapTheSpillAndTheSweepEndEntriesWithoutLosingAnswers) {
  rt::ServingRetention* entries = server->retention_entries();
  ASSERT_NE(entries, nullptr);
  ASSERT_GT(server->RetainedCap(), 0U) << "M_state leaves no room on this node";
  ASSERT_LE(server->RetainedCap(), std::uint64_t{16} << 30U) << "the default soft cap";
  constexpr auto kEvicted = static_cast<std::size_t>(rt::MissReason::kEvicted);
  constexpr auto kExpired = static_cast<std::size_t>(rt::MissReason::kExpired);
  const std::string first = LongMessage();
  const auto second = [&](const std::string& answer) {
    return Chat(first + "," + Message("assistant", answer) + "," + Message("user", "And last?"));
  };

  // The reference: the second turn on the first's resident state.
  Capture a;
  auto done_a = Run(Chat(first), a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  ASSERT_GT(Stats().retained_bytes, 0U);
  Capture b_resident;
  auto done_b = Run(second(a.content), b_resident);
  ASSERT_TRUE(done_b) << done_b.error().message;
  ASSERT_GT(done_b->cached_tokens, 2048U) << "the second turn reused the first's state";

  // M_state lowered to nothing (a shared budget's shrink): the entries end
  // in victim order, their claims dropped, the branch's state untouched.
  const std::uint64_t resident = llm->ResidentStateBytes(llm->default_branch());
  ASSERT_GT(resident, 0U);
  const auto before_cap = Stats();
  entries->set_retained_cap(0, rt::RetentionClock::now());
  const auto capped = Stats();
  Print("capped to nothing", capped);
  EXPECT_EQ(capped.retained_bytes, 0U);
  EXPECT_EQ(CatalogClaimedBytes(), 0U);
  EXPECT_EQ(capped.index.entries[kContinuation], 0U);
  EXPECT_EQ(capped.capped, before_cap.capped + before_cap.index.entries[kContinuation]);
  EXPECT_EQ(capped.ended[kEvicted], before_cap.ended[kEvicted] + capped.capped - before_cap.capped);
  EXPECT_EQ(llm->ResidentStateBytes(llm->default_branch()), resident) << "release is not eviction";
  entries->set_retained_cap(server->RetainedCap(), rt::RetentionClock::now());

  // The same first turn again, after an unrelated one cleared the slot:
  // recomputed at the same composition, it answers as before.
  Capture hello;
  ASSERT_TRUE(Run(Chat(Message("user", "Say hello.")), hello));
  // The unrelated turn's own entry claims its whole state (R5b2b): it
  // outlives the branch the next turn clears, its claim no spill's.
  const std::uint64_t outlived = Stats().retained_bytes;
  Capture a_again;
  auto done_a_again = Run(Chat(first), a_again);
  ASSERT_TRUE(done_a_again) << done_a_again.error().message;
  ASSERT_EQ(a_again.content, a.content) << "a fixed composition reproduces its answer";
  const auto published = Stats();
  ASSERT_GT(published.retained_bytes, 0U);

  // Spilled (as the reclaim order's take spills an idle conversation): the
  // entry's claim drops, the entry stays; the next turn's admission finds
  // it, restores the branch and continues as the resident state did.
  const auto spilled = llm->SpillIdle(llm->default_branch());
  ASSERT_TRUE(spilled) << spilled.error();
  ASSERT_TRUE(llm->default_branch().spilled());
  const auto after_spill = Stats();
  EXPECT_EQ(after_spill.retained_bytes, outlived) << "a spill drops its entries' claims";
  EXPECT_EQ(after_spill.index.entries[kContinuation], published.index.entries[kContinuation]);
  Capture b_restored;
  auto done_b_restored = Run(second(a.content), b_restored);
  ASSERT_TRUE(done_b_restored) << done_b_restored.error().message;
  const auto after_restore = Stats();
  Print("restored turn", after_restore);
  EXPECT_EQ(after_restore.continued, after_spill.continued + 1) << "the spilled entry was found";
  EXPECT_EQ(done_b_restored->cached_tokens, done_b->cached_tokens);
  EXPECT_EQ(b_restored.content, b_resident.content) << "restored state continues as resident";

  // The sweep, eight days on: every entry expires (not `evicted`: entries
  // are swept before the branches they rest on), the idle state goes, and
  // the next turn misses with the reason `expired` and recomputes.
  const auto before_sweep = Stats();
  ASSERT_GT(before_sweep.index.entries[kContinuation], 0U);
  // A suspended request's branch (a continuation holds it through a
  // switch) is admitted state (D-050): the sweep ends the entries, never
  // its state; once nothing holds it, the next sweep releases it.
  const std::uint64_t held_bytes = llm->ResidentStateBytes(llm->default_branch());
  ASSERT_GT(held_bytes, 0U);
  llm->default_branch().HoldContinuation();
  (void)server->SweepRetention(std::chrono::hours(24 * 8));
  EXPECT_FALSE(llm->default_branch().history().empty()) << "a held branch was released";
  EXPECT_EQ(llm->ResidentStateBytes(llm->default_branch()), held_bytes);
  EXPECT_EQ(Stats().index.entries[kContinuation], 0U);
  llm->default_branch().ReleaseContinuation();
  (void)server->SweepRetention(std::chrono::hours(24 * 8));
  const auto swept = Stats();
  Print("swept", swept);
  EXPECT_EQ(swept.index.entries[kContinuation], 0U);
  EXPECT_EQ(swept.ended[kExpired],
            before_sweep.ended[kExpired] + before_sweep.index.entries[kContinuation]);
  EXPECT_EQ(swept.ended[kEvicted], before_sweep.ended[kEvicted]);
  EXPECT_EQ(swept.retained_bytes, 0U);
  EXPECT_EQ(CatalogClaimedBytes(), 0U);
  EXPECT_TRUE(llm->default_branch().history().empty()) << "the idle conversation expired";
  Capture b_recomputed;
  auto done_b_recomputed = Run(second(a.content), b_recomputed);
  ASSERT_TRUE(done_b_recomputed) << done_b_recomputed.error().message;
  const auto after_recompute = Stats();
  EXPECT_EQ(done_b_recomputed->cached_tokens, 0U) << "nothing was left to reuse";
  EXPECT_EQ(after_recompute.index.misses[kExpired], swept.index.misses[kExpired] + 1);
  EXPECT_FALSE(b_recomputed.content.empty());
}

// Claude Code's session affinity reaches the record (the entry carries its
// hash), and a compaction signal from that session releases its
// continuation before the signalled turn's lookup, so the turn continues
// nothing though its prompt extends the released entry.
TEST_F(DenseDecoderRetentionGpu, ACompactionSignalReleasesItsSessionsContinuation) {
  rt::ServingRetention* entries = server->retention_entries();
  ASSERT_NE(entries, nullptr);
  const std::string first = LongMessage();
  Capture a;
  auto request_a = Chat(first);
  request_a.principal_scope = "scope-c";
  request_a.claude_session_id = "session-1";
  auto done_a = Run(request_a, a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  const rt::Affinity affinity = entries->HashAffinity("session-1", std::nullopt);
  const auto owned = entries->index().AffinityEntries("scope-c", affinity);
  ASSERT_EQ(owned.size(), 1U) << "the entry carries the session's affinity";
  EXPECT_TRUE(entries->index()
                  .AffinityEntries("scope-c", entries->HashAffinity("session-2", std::nullopt))
                  .empty());
  const auto after_a = Stats();

  Capture c;
  auto request_c =
      Chat(first + "," + Message("assistant", a.content) + "," + Message("user", "And last?"));
  request_c.principal_scope = "scope-c";
  request_c.claude_session_id = "session-1";
  request_c.context_compacted = true;
  auto done_c = Run(request_c, c);
  ASSERT_TRUE(done_c) << done_c.error().message;
  const auto after_c = Stats();
  Print("compacted turn", after_c);
  EXPECT_EQ(entries->index().Get(owned.front()), nullptr) << "the compaction released it";
  EXPECT_EQ(after_c.continued, after_a.continued) << "the signalled turn continued nothing";
  EXPECT_TRUE(c.continuation.has_value()) << "the signalled turn itself may retain";
  EXPECT_EQ(after_c.published, after_a.published + 1);
}

}  // namespace

namespace {

// R5b2b: entries outlive their branch's state and new conversations fork
// from them, on each dense artifact and a MoE with per-position MLA state
// (GLM-4.7-Flash); R5b3: a hybrid MoE (Qwen3.8, recurrent and convolution
// state beside full attention: a snapshot contract) publishes its entry as
// a snapshot at the input's end, which outlives its branch and is forked
// from at exactly its count.
class EntryForkGpu : public DenseDecoderRetentionGpu,
                     public ::testing::WithParamInterface<const char*> {
 protected:
  std::vector<std::string> Names() const override { return {GetParam()}; }
  // Whether entries claim their whole state (one stage, per-position
  // state: SlotLifecycle::PerPositionOnly); otherwise none outlives its
  // branch (a snapshot contract has no validated restore from an entry).
  bool Own() const {
    const auto& slots = llm->runner().slots();
    return slots.stages() == 1 && llmp::engine::SlotLifecycle::PerPositionOnly(slots.layout(0));
  }
  // A chat request; a thinking model answers without thinking, so its
  // answer is the history the next turn renders (no stripped reasoning).
  api::ChatRequest Ask(std::string_view messages) const {
    auto request = Chat(messages);
    if (std::string_view(GetParam()).starts_with("qwen38")) request.enable_thinking = false;
    return request;
  }
  api::ChatRequest Next(const std::string& first, const std::string& answer,
                        std::uint32_t max_tokens = 4) {
    auto request = Ask(first + "," + Message("assistant", answer) + "," +
                       Message("user", "And which came last?"));
    request.max_tokens = max_tokens;
    // Publishes nothing: the first turn's entry stays the longest match.
    request.retain = rt::RetainMode::kNoRetain;
    return request;
  }
  api::ChatRequest Unrelated() {
    auto request = Ask(Message("user", "Say hello."));
    request.retain = rt::RetainMode::kNoRetain;
    return request;
  }
};

TEST_P(EntryForkGpu, ANewConversationForksFromAnEntryThatOutlivedItsBranchExactly) {
  ASSERT_GT(server->RetainedCap(), 0U) << "M_state leaves no room on this node";
  const std::string first = LongMessage();
  Capture a;
  auto done_a = Run(Ask(first), a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  const auto after_a = Stats();
  if (!Own() && llm->SnapshotEntries()) {
    // R5b3 + BP-19: the state's snapshots at stable_boundary_ (scoped) and at
    // the input's end, claimed (whole blocks in place, the rest copied once),
    // resting on no branch.
    EXPECT_EQ(after_a.published, 2U);
    EXPECT_EQ(llm->entry_snapshots(), 1U);
    EXPECT_GT(after_a.retained_bytes, 0U);
    EXPECT_EQ(CatalogClaimedBytes(), after_a.retained_bytes);
    // An unrelated conversation clears the one branch; the entries stay.
    Capture c;
    auto done_c = Run(Unrelated(), c);
    ASSERT_TRUE(done_c) << done_c.error().message;
    const auto after_c = Stats();
    EXPECT_EQ(after_c.retained_bytes, after_a.retained_bytes) << "the entries outlive their branch";
    EXPECT_EQ(CatalogClaimedBytes(), after_c.retained_bytes);
    EXPECT_EQ(after_c.index.entries[kContinuation], 2U);
    // The next turn as a new conversation forks from it at its count (the
    // first turn's input), and prefills the rest.
    const std::uint64_t forks = llm->entry_forks();
    const auto request_b = Next(first, a.content);
    Capture b;
    auto done_b = Run(request_b, b);
    ASSERT_TRUE(done_b) << done_b.error().message;
    EXPECT_EQ(llm->entry_forks(), forks + 1) << "a fork from the retained snapshot";
    EXPECT_GT(done_b->cached_tokens, 0U);
    // No leak: the unrelated conversation answers as it did.
    Capture c2;
    auto done_c2 = Run(Unrelated(), c2);
    ASSERT_TRUE(done_c2) << done_c2.error().message;
    EXPECT_EQ(c2.content, c.content);
    // The truth it is judged by: the same turn recomputed with nothing
    // retained (the model's state evicted whole first). Its greedy tokens
    // are the fork's (a state that was not the snapshot's would not keep
    // them).
    ASSERT_FALSE(llm->runner().slots().retired_extents().empty())
        << "the snapshot's private part rests in a region of its own";
    auto evicted = server->EvictPaged(*llm, /*weights=*/false);
    ASSERT_TRUE(evicted) << evicted.error();
    EXPECT_EQ(Stats().index.entries[kContinuation], 0U);
    EXPECT_EQ(Stats().retained_bytes, 0U);
    EXPECT_TRUE(llm->runner().slots().retired_extents().empty())
        << "no block an ended entry held stays resident";
    Capture b_ref;
    auto done_ref = Run(request_b, b_ref);
    ASSERT_TRUE(done_ref) << done_ref.error().message;
    EXPECT_EQ(done_ref->cached_tokens, 0U) << "recomputed";
    EXPECT_EQ(b.content, b_ref.content) << "the fork continues as a recompute does";
    std::printf("%s: snapshot entry of %u tokens forked; fork \"%s\", recompute \"%s\"\n",
                GetParam(), done_b->cached_tokens, b.content.c_str(), b_ref.content.c_str());
    return;
  }
  if (!Own()) {
    // A snapshot contract's entries rest on their branch: whatever its
    // turns published (a restore point at an input's end, its turn
    // checkpoint) ends when an unrelated conversation clears the branch.
    Capture b;
    auto request_b = Next(first, a.content);
    request_b.retain = rt::RetainMode::kRetain;
    auto done_b = Run(request_b, b);
    ASSERT_TRUE(done_b) << done_b.error().message;
    const auto after_b = Stats();
    Print("snapshot contract, before the clear", after_b);
    Capture c;
    auto done_c = Run(Unrelated(), c);
    ASSERT_TRUE(done_c) << done_c.error().message;
    const auto after_c = Stats();
    EXPECT_EQ(after_c.retained_bytes, 0U) << "no snapshot entry outlives its branch";
    EXPECT_EQ(after_c.index.entries[kContinuation], 0U);
    EXPECT_EQ(CatalogClaimedBytes(), 0U);
    std::printf("%s: %llu entries published before the clear, none outlived it\n", GetParam(),
                static_cast<unsigned long long>(after_b.published));
    return;
  }
  EXPECT_EQ(after_a.published, 1U);
  EXPECT_EQ(CatalogClaimedBytes(), after_a.retained_bytes);
  // The reference: the conversation continues on its own branch.
  Capture b;
  const auto request_b = Next(first, a.content);
  auto done_b = Run(request_b, b);
  ASSERT_TRUE(done_b) << done_b.error().message;
  ASSERT_GT(done_b->cached_tokens, 0U) << "the next turn reused the first's state";
  // An unrelated conversation clears the one branch.
  Capture c;
  auto done_c = Run(Unrelated(), c);
  ASSERT_TRUE(done_c) << done_c.error().message;
  const auto after_c = Stats();
  EXPECT_EQ(after_c.retained_bytes, after_a.retained_bytes) << "the entry outlives its branch";
  EXPECT_EQ(CatalogClaimedBytes(), after_c.retained_bytes) << "its claim holds its whole state";
  EXPECT_EQ(after_c.index.entries[kContinuation], 1U);
  // The same next turn again, now a new conversation on the cleared
  // branch: it forks from the entry at the reference's reuse, so the same
  // rows follow the same state (exact: the composition is fixed).
  const std::uint64_t forks = llm->entry_forks();
  Capture b2;
  auto done_b2 = Run(request_b, b2);
  ASSERT_TRUE(done_b2) << done_b2.error().message;
  EXPECT_EQ(llm->entry_forks(), forks + 1) << "a fork from the retained entry";
  EXPECT_EQ(done_b2->cached_tokens, done_b->cached_tokens);
  EXPECT_EQ(b2.content, b.content) << "the fork continues exactly as its source did";
  // No leak: the unrelated conversation answers as it did before the fork.
  Capture c2;
  auto done_c2 = Run(Unrelated(), c2);
  ASSERT_TRUE(done_c2) << done_c2.error().message;
  EXPECT_EQ(done_c2->cached_tokens, done_c->cached_tokens);
  EXPECT_EQ(c2.content, c.content);
  EXPECT_EQ(CatalogClaimedBytes(), Stats().retained_bytes);
  // An eviction's write-back (a swap's, a recovery's) takes the model's
  // state out whole: the entry that outlived its branch ends, and the
  // blocks only it held (a retired region's, in no state list the
  // eviction writes back) are evicted with it, never left resident.
  ASSERT_FALSE(llm->runner().slots().retired_extents().empty())
      << "the entry's blocks rest in the region its branch moved off";
  auto evicted = server->EvictPaged(*llm, /*weights=*/false);
  ASSERT_TRUE(evicted) << evicted.error();
  EXPECT_EQ(Stats().index.entries[kContinuation], 0U);
  EXPECT_EQ(Stats().retained_bytes, 0U);
  EXPECT_TRUE(llm->runner().slots().retired_extents().empty())
      << "no block an ended entry held stays resident";
}

// An offered entry is forked only where it reuses the most of the prompt:
// a longer shared-prefix checkpoint over the same tokens wins (reuse takes
// the longest valid source, whichever kind).
// R5b3: a snapshot contract's turn snapshots its input's end before its
// first token; cut short there (its client gone mid-decode), on the
// cohort path and the serial one, it publishes nothing and its snapshot's
// claim and region go with it.
TEST_P(EntryForkGpu, ASnapshotOfATurnCutShortEndsWithIt) {
  if (Own() || !llm->SnapshotEntries()) GTEST_SKIP() << "snapshot contracts only";
  const auto before = Stats();
  for (const bool serial : {false, true}) {
    Capture left;
    auto request = Ask(LongMessage(serial ? 2 : 1));
    request.max_tokens = 32;
    left.leaves_after = 1;
    auto done = serial ? RunSerial(request, left) : Run(request, left);
    ASSERT_TRUE(done) << done.error().message;
    ASSERT_TRUE(left.gone) << "the client left mid-decode";
    EXPECT_EQ(Stats().published, before.published) << "an incomplete turn published";
    EXPECT_EQ(CatalogClaimedBytes(), 0U) << "no claim outlives its turn";
  }
  EXPECT_EQ(llm->entry_snapshots(), 2U) << "each turn snapshotted its input's end";
  llm->runner().slots().CollectRetiredState();
  EXPECT_TRUE(llm->runner().slots().retired_extents().empty()) << "its region collected";
}

// R5b3: a publishing turn's snapshot is taken after its first token, off
// that token's path, and gives way to its turn: a preemption before it
// (mid-prompt) takes it once the turn begins again; one after it drops it
// at once and the turn publishes no snapshot entry; past the retained-
// state cap none is taken; a client gone at its first token copies
// nothing; a one-token turn takes it at retirement.
TEST_P(EntryForkGpu, ASnapshotFollowsTheFirstTokenAndGivesWayToItsTurn) {
  if (Own() || !llm->SnapshotEntries()) GTEST_SKIP() << "snapshot contracts only";
  rt::ServingRetention* entries = server->retention_entries();
  ASSERT_NE(entries, nullptr);
  ASSERT_EQ(Stats().retained_bytes, 0U);
  const auto ask = [&](std::uint32_t set) {
    auto request = Ask(LongMessage(set));
    request.max_tokens = 16;
    return request;
  };
  // Preempted after its capture: the snapshot's claim goes at once.
  {
    const std::uint64_t snapshots = llm->entry_snapshots();
    bool preempted = false;
    std::uint64_t held = 0, after = 0;
    Capture a;
    auto done = RunWith(ask(3), a, [&](auto& backend, auto& work, std::size_t) {
      if (preempted || llm->entry_snapshots() == snapshots || work.terminal()) return;
      held = CatalogClaimedBytes();
      backend.PreemptForTest(work);
      after = CatalogClaimedBytes();
      preempted = true;
    });
    ASSERT_TRUE(done) << done.error().message;
    ASSERT_TRUE(preempted) << "the turn ran past its capture";
    EXPECT_GT(held, after) << "the preemption dropped the snapshot's claim";
    EXPECT_EQ(llm->entry_snapshots(), snapshots + 1) << "taken once, never again";
    Capture c;
    ASSERT_TRUE(Run(Unrelated(), c));
    EXPECT_EQ(Stats().retained_bytes, 0U) << "no snapshot entry: only its branch's, now gone";
    EXPECT_EQ(CatalogClaimedBytes(), 0U);
  }
  // Preempted mid-prompt, before its first token: begun again, it takes
  // its snapshot once and publishes it, resting on no branch.
  {
    const std::uint64_t snapshots = llm->entry_snapshots();
    const auto published = Stats().published;
    bool preempted = false;
    Capture a;
    auto done = RunWith(ask(4), a, [&](auto& backend, auto& work, std::size_t unit) {
      if (preempted || unit != 1 || a.pieces != 0 || work.terminal()) return;
      EXPECT_EQ(llm->entry_snapshots(), snapshots) << "nothing taken before the first token";
      backend.PreemptForTest(work);
      preempted = true;
    });
    ASSERT_TRUE(done) << done.error().message;
    std::printf("preempted mid-prompt: %s\n", preempted ? "yes" : "no (one prompt unit)");
    EXPECT_EQ(llm->entry_snapshots(), snapshots + 1);
    EXPECT_EQ(Stats().published, published + 1);
    Capture c;
    ASSERT_TRUE(Run(Unrelated(), c));
    EXPECT_GT(Stats().retained_bytes, 0U) << "the snapshot entry outlives its branch";
  }
  // A one-token turn never steps: its retirement takes the snapshot.
  {
    const std::uint64_t snapshots = llm->entry_snapshots();
    const auto published = Stats().published;
    Capture a;
    auto request = Ask(LongMessage(5));
    request.max_tokens = 1;
    auto done = Run(request, a);
    ASSERT_TRUE(done) << done.error().message;
    EXPECT_EQ(llm->entry_snapshots(), snapshots + 1);
    EXPECT_EQ(Stats().published, published + 2);
  }
  // A client gone at its first token: nothing copied, nothing published.
  {
    const std::uint64_t snapshots = llm->entry_snapshots();
    const auto published = Stats().published;
    Capture gone;
    gone.leaves_after = 0;
    auto done = Run(ask(6), gone);
    ASSERT_TRUE(done) << done.error().message;
    ASSERT_TRUE(gone.gone);
    EXPECT_EQ(llm->entry_snapshots(), snapshots) << "no copy for a client that left";
    EXPECT_EQ(Stats().published, published);
  }
  // Past the retained-state cap: no snapshot, the turn completes.
  {
    entries->set_retained_cap(2 * kExtent, rt::RetentionClock::now());
    const std::uint64_t snapshots = llm->entry_snapshots();
    Capture a;
    auto done = Run(ask(7), a);
    ASSERT_TRUE(done) << done.error().message;
    EXPECT_FALSE(a.content.empty());
    EXPECT_EQ(llm->entry_snapshots(), snapshots) << "a snapshot past the cap is never taken";
    Capture c;
    ASSERT_TRUE(Run(Unrelated(), c));
    EXPECT_EQ(Stats().retained_bytes, 0U);
    EXPECT_EQ(CatalogClaimedBytes(), 0U);
  }
  llm->runner().slots().CollectRetiredState();
  EXPECT_TRUE(llm->runner().slots().retired_extents().empty());
}

// R5b3 (second review): memory pressure and a snapshot. A generation that
// fits where generation and snapshot do not completes, its snapshot never
// taken and no entry published; and a snapshot held when a refused
// request asks the node for room (Server::RelieveRefusedState, every
// refused path's) is dropped once the reclaim order falls short, the turn
// completing with no entry.
TEST_P(EntryForkGpu, ASnapshotGivesWayToMemoryPressure) {
  if (Own() || !llm->SnapshotEntries()) GTEST_SKIP() << "snapshot contracts only";
  rt::ServingRetention* entries = server->retention_entries();
  ASSERT_NE(entries, nullptr);
  auto& node = server->node();
  const std::uint64_t budget = node.budget().value();
  const std::uint64_t cap = entries->retained_cap();
  const auto occupied = [&]() {
    const auto o = rt::CatalogOccupancy(node);
    EXPECT_TRUE(o.has_value());
    return o.value_or(0);
  };
  const auto ask = [&](std::uint32_t set) {
    auto request = Ask(LongMessage(set));
    request.max_tokens = 16;
    return request;
  };
  const auto clear_entries = [&]() {
    entries->set_retained_cap(0, rt::RetentionClock::now());
    entries->set_retained_cap(cap, rt::RetentionClock::now());
    llm->runner().slots().CollectRetiredState();
  };
  // A publishing turn of this shape: what its snapshot's copies take (the
  // occupancy across the unit that took it), its plans and graphs made.
  std::uint64_t copies = 0;
  {
    const std::uint64_t snapshots = llm->entry_snapshots();
    std::uint64_t last = 0;
    Capture a;
    auto done = RunWith(ask(10), a, [&](auto&, auto&, std::size_t) {
      const std::uint64_t now = occupied();
      if (copies == 0 && llm->entry_snapshots() != snapshots && now > last) copies = now - last;
      last = now;
    });
    ASSERT_TRUE(done) << done.error().message;
    ASSERT_EQ(llm->entry_snapshots(), snapshots + 1);
    ASSERT_GT(copies, kExtent) << "a snapshot copies its private part";
    std::printf("a snapshot's copies: %.1f MiB\n", static_cast<double>(copies) / (1U << 20U));
  }
  clear_entries();
  // The budget at the generation's start leaves it half the copies: the
  // generation fits, the snapshot beside it does not.
  {
    const std::uint64_t snapshots = llm->entry_snapshots();
    const auto published = Stats().published;
    bool squeezed = false;
    Capture a;
    auto done = RunWith(ask(11), a, [&](auto&, auto&, std::size_t) {
      if (squeezed || a.phase != rt::Phase::kDecode || llm->entry_snapshots() != snapshots) return;
      const std::uint64_t room = (occupied() + (copies / 2) + kExtent - 1) / kExtent * kExtent;
      ASSERT_TRUE(node.SetBudget(llmp::base::Bytes(room)));
      squeezed = true;
    });
    ASSERT_TRUE(node.SetBudget(llmp::base::Bytes(budget)));
    ASSERT_TRUE(squeezed) << "the generation began and took its snapshot in one unit";
    ASSERT_TRUE(done) << done.error().message;
    EXPECT_FALSE(a.content.empty());
    EXPECT_EQ(llm->entry_snapshots(), snapshots) << "no room for the snapshot beside its turn";
    EXPECT_EQ(Stats().published, published) << "no snapshot, no entry";
  }
  clear_entries();
  // A snapshot held when a refused request asks for room the order cannot
  // make: dropped, the turn completing with no entry.
  {
    const std::uint64_t snapshots = llm->entry_snapshots();
    const auto published = Stats().published;
    bool relieved = false;
    std::uint64_t held = 0, after = 0;
    Capture a;
    auto done = RunWith(ask(12), a, [&](auto&, auto& work, std::size_t) {
      if (relieved || llm->entry_snapshots() == snapshots || work.terminal()) return;
      // A need the order's selection cannot cover (all of it or nothing).
      std::uint64_t need = copies;
      while (need < (std::uint64_t{64} << 30U) &&
             rt::ServerTestAccess::Plan(*server, need).covered()) {
        need *= 2;
      }
      held = occupied();
      (void)server->RelieveRefusedState(need);
      after = occupied();
      relieved = true;
    });
    ASSERT_TRUE(relieved) << "the turn ran past its capture";
    ASSERT_TRUE(done) << done.error().message;
    EXPECT_FALSE(a.content.empty());
    EXPECT_GE(held, after + (copies / 2)) << "the held snapshot's copies freed";
    EXPECT_EQ(llm->entry_snapshots(), snapshots + 1) << "taken once, never again";
    EXPECT_EQ(Stats().published, published) << "its snapshot dropped, no entry";
  }
  clear_entries();
  // R5b4: a scoring batch's room (Server::RelieveRoom) with no idle
  // conversation to spill drops a held snapshot too, and counts it made.
  {
    const std::uint64_t snapshots = llm->entry_snapshots();
    const auto published = Stats().published;
    bool relieved = false;
    std::uint64_t held = 0, after = 0, made = 0;
    Capture a;
    auto done = RunWith(ask(13), a, [&](auto&, auto& work, std::size_t) {
      if (relieved || llm->entry_snapshots() == snapshots || work.terminal()) return;
      held = occupied();
      made = server->RelieveRoom(copies / 2, "a test's head rows");
      after = occupied();
      relieved = true;
    });
    ASSERT_TRUE(relieved) << "the turn ran past its capture";
    ASSERT_TRUE(done) << done.error().message;
    EXPECT_FALSE(a.content.empty());
    EXPECT_GE(held, after + (copies / 2)) << "the held snapshot's copies freed";
    EXPECT_GE(made, copies / 2) << "what the drop freed is room made";
    EXPECT_EQ(llm->entry_snapshots(), snapshots + 1);
    EXPECT_EQ(Stats().published, published) << "its snapshot dropped, no entry";
  }
  clear_entries();
  Capture c;
  ASSERT_TRUE(Run(Unrelated(), c));
  EXPECT_EQ(Stats().retained_bytes, 0U);
  EXPECT_EQ(CatalogClaimedBytes(), 0U);
  llm->runner().slots().CollectRetiredState();
  EXPECT_TRUE(llm->runner().slots().retired_extents().empty());
}

TEST_P(EntryForkGpu, ALongerSharedPrefixCheckpointWinsOverAnOfferedEntry) {
  if (!Own()) GTEST_SKIP() << "per-position entries only; snapshot entries fork at their count";
  Capture a;
  auto done_a = Run(Ask(LongMessage()), a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  rt::Llm::Branch& branch = llm->default_branch();
  const std::vector<std::int32_t> history(branch.history().begin(), branch.history().end());
  rt::ServingRetention* entries = server->retention_entries();
  ASSERT_NE(entries, nullptr);
  const auto claims = entries->ClaimsOf(llm->SourceOf(branch));
  ASSERT_EQ(claims.size(), 1U) << "the turn's entry rests on its branch";
  // A prompt that follows the entry's tokens for `entry_reuse` of them and
  // then diverges; a shared-prefix checkpoint holds a longer prefix of it.
  const std::size_t entry_reuse = history.size() / 2;
  std::vector<std::int32_t> prompt(history.begin(),
                                   history.begin() + static_cast<std::ptrdiff_t>(entry_reuse));
  for (std::size_t i = 0; prompt.size() < entry_reuse + 600; ++i) {
    prompt.push_back(history[(i + 7) % entry_reuse]);
  }
  if (prompt[entry_reuse] == history[entry_reuse]) prompt[entry_reuse] = history[entry_reuse + 1];
  ASSERT_NE(prompt[entry_reuse], history[entry_reuse]);
  const auto shared = static_cast<std::uint32_t>(entry_reuse + 320);
  // Shared-prefix checkpoints are written only under memory pressure
  // (D-055 as amended): this test's is written unconditionally.
  llm->set_spill_writes({});
  std::vector<float> last;
  std::uint32_t reused = 0;
  const std::vector<std::int32_t> head(prompt.begin(), prompt.begin() + shared + 1);
  ASSERT_TRUE(branch.PreparePrompt(head, 0, last, reused, {}, nullptr, false, false, shared));
  ASSERT_TRUE(llm->HasSharedPrefixCheckpoint(std::span(prompt).first(shared)));
  ASSERT_TRUE(llm->Clear());
  EXPECT_EQ(Stats().index.entries[kContinuation], 1U) << "the entry outlived the clear";
  const std::uint64_t forks = llm->entry_forks();
  llm->OfferEntry(branch, claims.front(), prompt, entry_reuse, entry_reuse);
  ASSERT_TRUE(branch.PreparePrompt(prompt, 0, last, reused));
  EXPECT_EQ(reused, shared) << "the longer shared prefix, not the entry's " << entry_reuse;
  EXPECT_EQ(llm->entry_forks(), forks);
  ASSERT_TRUE(llm->Clear());
  // With no checkpoint that long, the entry is forked.
  const std::vector<std::int32_t> other(
      prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(entry_reuse + 100));
  llm->OfferEntry(branch, claims.front(), other, entry_reuse, entry_reuse);
  ASSERT_TRUE(branch.PreparePrompt(other, 0, last, reused));
  EXPECT_EQ(reused, entry_reuse);
  EXPECT_EQ(llm->entry_forks(), forks + 1);
}

// A drop of the idle branch (the reclaim order's, the sweep's) ends even
// the entries that own their state: their blocks free with the drop.
TEST_P(EntryForkGpu, ADroppedIdleBranchEndsItsOwnEntries) {
  if (!Own()) GTEST_SKIP() << "per-position entries only; snapshot entries rest on no branch";
  Capture a;
  auto done_a = Run(Ask(LongMessage()), a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  ASSERT_EQ(Stats().index.entries[kContinuation], 1U);
  ASSERT_GT(Stats().retained_bytes, 0U);
  ASSERT_TRUE(llm->default_branch().ReleaseIdleState());
  EXPECT_EQ(Stats().index.entries[kContinuation], 0U) << "the drop ended it";
  EXPECT_EQ(Stats().retained_bytes, 0U);
  EXPECT_EQ(CatalogClaimedBytes(), 0U);
}

// Two turns of one conversation claim the same blocks; once their branch
// clears, neither alone frees anything, so the reclaim order takes them
// as one candidate and frees the blocks.
TEST_P(EntryForkGpu, EntriesSharingTheirBlocksAreReclaimedTogether) {
  if (!Own()) GTEST_SKIP() << "per-position entries only; snapshot entries rest on no branch";
  const std::string first = LongMessage();
  Capture a;
  auto done_a = Run(Ask(first), a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  auto request_b = Next(first, a.content);
  request_b.retain = rt::RetainMode::kRetain;
  Capture b;
  auto done_b = Run(request_b, b);
  ASSERT_TRUE(done_b) << done_b.error().message;
  Capture c;
  ASSERT_TRUE(Run(Unrelated(), c));
  const auto before = Stats();
  Print("two entries, their branch cleared", before);
  ASSERT_EQ(before.index.entries[kContinuation], 2U);
  ASSERT_GT(before.retained_bytes, 0U);
  (void)server->Reclaim(std::numeric_limits<std::uint64_t>::max(), true, "a retention test",
                        nullptr, std::nullopt, /*partial=*/true, nullptr, 0, {}, nullptr,
                        /*allow_weights=*/false);
  const auto after = Stats();
  Print("reclaimed", after);
  EXPECT_EQ(after.index.entries[kContinuation], 0U) << "both ended together";
  EXPECT_EQ(after.retained_bytes, 0U);
  EXPECT_EQ(CatalogClaimedBytes(), 0U);
}

// New conversations forked from one entry share its blocks, but each holds
// blocks of its own: the reclaim order takes each apart (a fresh one never
// keeps an old one alive, nor ends with it), the shared blocks freed with
// the last of them.
TEST_P(EntryForkGpu, ConversationsForkedFromOneEntryAreReclaimedApart) {
  if (!Own()) GTEST_SKIP() << "per-position entries only; snapshot entries rest on no branch";
  const std::string first = LongMessage();
  Capture a;
  auto done_a = Run(Ask(first), a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  Capture clear;
  ASSERT_TRUE(Run(Unrelated(), clear));
  for (const char* question : {"And which came last?", "And which came first?"}) {
    auto request =
        Ask(first + "," + Message("assistant", a.content) + "," + Message("user", question));
    request.max_tokens = 4;
    const std::uint64_t forks = llm->entry_forks();
    Capture b;
    auto done_b = Run(request, b);
    ASSERT_TRUE(done_b) << done_b.error().message;
    ASSERT_EQ(llm->entry_forks(), forks + 1) << "a new conversation forked from an entry";
    ASSERT_TRUE(Run(Unrelated(), clear));
  }
  const auto before = Stats();
  Print("three conversations sharing a prefix's blocks", before);
  ASSERT_EQ(before.index.entries[kContinuation], 3U);
  // One candidate each: none of them frees nothing alone.
  const rt::ReclaimWhatIf plan =
      rt::ServerTestAccess::Plan(*server, std::numeric_limits<std::uint64_t>::max());
  std::uint64_t entry_candidates = 0;
  for (const auto* rows : {&plan.selection.victims, &plan.selection.kept}) {
    for (const auto& row : *rows) {
      if (row.kind == llmp::memory::ReclaimKind::kRetainedEntry) entry_candidates += row.count;
    }
  }
  EXPECT_EQ(entry_candidates, 3U) << "each conversation's entry is its own candidate";
  (void)server->Reclaim(std::numeric_limits<std::uint64_t>::max(), true, "a retention test",
                        nullptr, std::nullopt, /*partial=*/true, nullptr, 0, {}, nullptr,
                        /*allow_weights=*/false);
  const auto after = Stats();
  Print("reclaimed", after);
  EXPECT_EQ(after.index.entries[kContinuation], 0U);
  EXPECT_EQ(after.retained_bytes, 0U);
  EXPECT_EQ(CatalogClaimedBytes(), 0U) << "the shared blocks went with the last of them";
  EXPECT_TRUE(llm->runner().slots().retired_extents().empty());
}

// An offer is its admission's alone: one left on the branch (a request
// cancelled before its prompt began) never reaches another request.
TEST_P(EntryForkGpu, AnOfferLeftOnTheBranchReachesNoOtherRequest) {
  if (!Own()) GTEST_SKIP() << "per-position entries only; snapshot entries fork at their count";
  Capture c;
  auto done_c = Run(Unrelated(), c);
  ASSERT_TRUE(done_c) << done_c.error().message;
  rt::Llm::Branch& branch = llm->default_branch();
  const std::vector<std::int32_t> history(branch.history().begin(), branch.history().end());
  ASSERT_GT(history.size(), 2U);
  llm->OfferEntry(branch, 1, history, history.size() - 1, history.size() - 1);
  ASSERT_TRUE(branch.entry_offered());
  const std::uint64_t forks = llm->entry_forks();
  Capture again;
  auto done_again = Run(Unrelated(), again);
  ASSERT_TRUE(done_again) << done_again.error().message;
  EXPECT_FALSE(branch.entry_offered());
  EXPECT_EQ(llm->entry_forks(), forks);
  EXPECT_EQ(again.content, c.content);
}

// The reuse win: the first token of the next turn as a new conversation,
// forked from the retained entry against recomputed (the first turn
// retaining nothing and no entry left: earlier runs' entries share the
// chat template's preamble, which a fork would reuse), in ABBA rounds
// (LLMP_ENTRY_FORK_ROUNDS, default 2).
TEST_P(EntryForkGpu, TimesTheFirstTokenOfAForkFromAnEntryAgainstRecompute) {
  if (!Own()) GTEST_SKIP() << "per-position entries only; snapshot entries fork at their count";
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const char* env = std::getenv("LLMP_ENTRY_FORK_ROUNDS");
  const int rounds = env != nullptr ? std::max(1, std::atoi(env)) : 2;
  std::array<std::vector<double>, 2> ms;  // [0] fork, [1] recompute
  std::uint32_t reused = 0;
  std::uint32_t set = 0;
  for (int round = 0; round < rounds; ++round) {
    for (const std::size_t arm : {0U, 1U, 1U, 0U}) {
      // A conversation of its own each run: an earlier run's entry (they
      // outlive their branches) never matches a recompute run's prompt.
      const std::string first = LongMessage(++set);
      Capture clear;
      ASSERT_TRUE(Run(Unrelated(), clear));
      if (arm == 1) {
        rt::ServingRetention* entries = server->retention_entries();
        ASSERT_NE(entries, nullptr);
        entries->Sweep(rt::RetentionClock::now() + std::chrono::hours(24 * 365));
        ASSERT_EQ(entries->Stats().index.entries[kContinuation], 0U);
      }
      auto request_a = Ask(first);
      if (arm == 1) request_a.retain = rt::RetainMode::kNoRetain;
      Capture a;
      auto done_a = Run(request_a, a);
      ASSERT_TRUE(done_a) << done_a.error().message;
      Capture again;
      ASSERT_TRUE(Run(Unrelated(), again));
      const std::uint64_t forks = llm->entry_forks();
      Capture b;
      const auto start = std::chrono::steady_clock::now();
      auto done_b = Run(Next(first, a.content, 1), b);
      const auto end = std::chrono::steady_clock::now();
      ASSERT_TRUE(done_b) << done_b.error().message;
      EXPECT_EQ(llm->entry_forks(), forks + (arm == 0 ? 1U : 0U));
      if (arm == 0) {
        reused = done_b->cached_tokens;
      } else {
        EXPECT_EQ(done_b->cached_tokens, 0U) << "the recompute arm reuses nothing";
      }
      ms[arm].push_back(std::chrono::duration<double, std::milli>(end - start).count());
    }
  }
  for (auto& arm : ms) std::ranges::sort(arm);
  const auto median = [](const std::vector<double>& v) { return v[v.size() / 2]; };
  std::printf(
      "%s: first token of the next turn, %zu runs an arm: fork from the entry (%u tokens "
      "reused) median %.2f ms [%.2f, %.2f], recompute median %.2f ms [%.2f, %.2f]\n",
      GetParam(), ms[0].size(), reused, median(ms[0]), ms[0].front(), ms[0].back(), median(ms[1]),
      ms[1].front(), ms[1].back());
  EXPECT_GT(reused, 0U);
}

// R5b2c: entries on the entry spill store. The value gate admits every
// spill here (recompute priced at 1 s a token), so the reclaim order's take
// of an entry that outlived its branch writes it to the store instead of
// dropping it; the store is the service's (keep_conversations), kept across
// a restart.
class EntrySpillGpu : public EntryForkGpu {
 protected:
  void SetUp() override {
    options.keep_conversations = true;
    EntryForkGpu::SetUp();
  }
  void Tune(cfg::ModelEntry& entry) override { entry.overrides["recompute_ms_per_token"] = 1000.0; }
  // Takes every retained entry under pressure (nothing else reclaimed).
  void Pressure() {
    (void)server->Reclaim(std::numeric_limits<std::uint64_t>::max(), true, "a retention test",
                          nullptr, std::nullopt, /*partial=*/true, nullptr, 0, {}, nullptr,
                          /*allow_weights=*/false);
  }
  // A new conversation over a prompt sharing only part of the first's.
  api::ChatRequest Partial() {
    auto request = Ask(LongMessage(0, 600));
    request.retain = rt::RetainMode::kNoRetain;
    return request;
  }
  // Restarts the service on the same roles (a graceful stop: the store's
  // records kept), the first turn's entry adopted by the next process.
  void Restart() {
    server->Persist(rt::Clock::now() + std::chrono::seconds(30), {});
    const auto down = server->TearDown();
    ASSERT_TRUE(down) << llmp::test_support::Failed(down).value_or("");
    server = std::make_unique<rt::Server>(config, roles, options, log);
    const auto started = server->Start(false);
    ASSERT_TRUE(started) << (started ? "" : started.error());
    llm = dynamic_cast<rt::Llm*>(server->Find("m"));
    ASSERT_NE(llm, nullptr);
  }
};

TEST_P(EntrySpillGpu, AnEntryTakenUnderPressureIsSpilledAndRestoredExactly) {
  if (!Own() && !llm->SnapshotEntries()) {
    GTEST_SKIP() << "entries of this layout are not spilled";
  }
  ASSERT_NE(server->entry_store(), nullptr) << "the service opens its entry store";
  ASSERT_TRUE(llm->has_entry_store());
  const std::string first = LongMessage();
  Capture a;
  auto done_a = Run(Ask(first), a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  const std::uint64_t expected_entries = (!Own() && llm->SnapshotEntries()) ? 2U : 1U;
  ASSERT_EQ(Stats().published, expected_entries);
  // The references, all while the entry is resident: the next turn on its
  // own branch, an unrelated conversation (which clears the branch; the
  // entry outlives it), and (for per-position state) a new conversation
  // sharing only part of the first's prompt (forked from the entry at that
  // prefix).
  const auto request_b = Next(first, a.content);
  Capture b;
  auto done_b = Run(request_b, b);
  ASSERT_TRUE(done_b) << done_b.error().message;
  ASSERT_GT(done_b->cached_tokens, 0U);
  Capture c;
  auto done_c = Run(Unrelated(), c);
  ASSERT_TRUE(done_c) << done_c.error().message;
  Capture p;
  std::uint32_t partial_cached = 0;
  if (Own()) {
    const std::uint64_t forks = llm->entry_forks();
    auto done_p = Run(Partial(), p);
    ASSERT_TRUE(done_p) << done_p.error().message;
    ASSERT_EQ(llm->entry_forks(), forks + 1) << "the partial prompt forks from the entry";
    ASSERT_GT(done_p->cached_tokens, 0U);
    ASSERT_LT(done_p->cached_tokens, done_b->cached_tokens);
    partial_cached = done_p->cached_tokens;
    Capture c_again;
    ASSERT_TRUE(Run(Unrelated(), c_again));
  }
  const auto resident = Stats();
  ASSERT_EQ(resident.index.entries[kContinuation], expected_entries);
  ASSERT_GT(resident.retained_bytes, 0U);

  // Pressure: the reclaim order's take spills the entry onto the store,
  // its claim dropped and its blocks evicted; it is still found.
  rt::spill::SpillStore& store = *server->entry_store();
  const std::uint64_t used_before = store.used_bytes();
  // The driver's stall while the take spills it (R5b2d's measurement: the
  // entry's I/O runs on the driver thread between jobs; not a gate).
  const auto took = std::chrono::steady_clock::now();
  Pressure();
  const double stall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - took).count();
  const auto spilled = Stats();
  Print("spilled", spilled);
  EXPECT_EQ(spilled.spilled, expected_entries);
  EXPECT_EQ(spilled.on_store, expected_entries);
  EXPECT_EQ(spilled.index.entries[kContinuation], expected_entries)
      << "the entries stay, their state the store's";
  EXPECT_EQ(spilled.retained_bytes, 0U);
  EXPECT_EQ(CatalogClaimedBytes(), 0U);
  EXPECT_TRUE(llm->runner().slots().retired_extents().empty()) << "its blocks were evicted";
  const std::uint64_t written = store.used_bytes() - used_before;
  EXPECT_GE(written, resident.retained_bytes) << "every block it claimed is on the store";
  std::printf(
      "%s: %llu MiB on the store for %llu MiB claimed; the take stalled the driver "
      "%.1f ms (%.0f ms a GiB written)\n",
      GetParam(), static_cast<unsigned long long>(written >> 20U),
      static_cast<unsigned long long>(resident.retained_bytes >> 20U), stall_ms,
      written == 0 ? 0.0
                   : stall_ms * static_cast<double>(1ULL << 30U) / static_cast<double>(written));

  if (Own()) {
    // A partial prefix restores only that prefix's blocks, exactly as the
    // fork from the resident entry read them (first: it retains nothing, so
    // the full restore below still reads the store).
    const std::uint64_t partial = llm->partial_entry_restores();
    Capture p2;
    auto done_p2 = Run(Partial(), p2);
    ASSERT_TRUE(done_p2) << done_p2.error().message;
    EXPECT_EQ(llm->partial_entry_restores(), partial + 1);
    EXPECT_EQ(done_p2->cached_tokens, partial_cached);
    EXPECT_EQ(p2.content, p.content) << "a partial-prefix restore is exact";
  }
  // The next turn as a new conversation restores it, digest-checked, and
  // continues exactly as the live branch did (a fixed composition).
  const std::uint64_t restores = llm->entry_restores();
  Capture b2;
  auto done_b2 = Run(request_b, b2);
  ASSERT_TRUE(done_b2) << done_b2.error().message;
  EXPECT_EQ(llm->entry_restores(), restores + 1) << "restored from the store";
  if (Own()) {
    EXPECT_EQ(done_b2->cached_tokens, done_b->cached_tokens);
  } else {
    // A snapshot entry is sealed at the input's end, not including the
    // live branch's generated tail.
    EXPECT_GT(done_b2->cached_tokens, 0U);
    EXPECT_LE(done_b2->cached_tokens, done_b->cached_tokens);
  }
  EXPECT_EQ(b2.content, b.content) << "the restore continues exactly as its source did";
  // No leak into an unrelated conversation.
  Capture c2;
  auto done_c2 = Run(Unrelated(), c2);
  ASSERT_TRUE(done_c2) << done_c2.error().message;
  EXPECT_EQ(c2.content, c.content);
  EXPECT_EQ(store.used_bytes() - used_before, written) << "a restore writes nothing";

  // A restart keeps it (keep_across_restart): the next process adopts it
  // from its record and restores it as exactly.
  Restart();
  const auto adopted = Stats();
  EXPECT_EQ(adopted.adopted, expected_entries);
  EXPECT_EQ(adopted.index.entries[kContinuation], expected_entries);
  Capture b3;
  auto done_b3 = Run(request_b, b3);
  ASSERT_TRUE(done_b3) << done_b3.error().message;
  EXPECT_EQ(llm->entry_restores(), 1U) << "restored from the adopted entry";
  EXPECT_EQ(done_b3->cached_tokens, done_b2->cached_tokens);
  EXPECT_EQ(b3.content, b.content) << "an adopted entry restores exactly";
}

// R5b2f: an idle conversation whose whole state is the entry resting on it
// moves onto the entry store in its branch's place: its slot's spill file
// is not written, the branch's state goes, and its next turn restores it
// from the store and continues exactly as the resident state did; a
// restart keeps it through the store's record (not D-105's).
TEST_P(EntrySpillGpu, AnIdleConversationThatIsItsEntryMovesOntoTheStore) {
  if (!Own()) GTEST_SKIP() << "entries of this layout rest on their branch (R5b3)";
  ASSERT_NE(server->entry_store(), nullptr);
  const std::string first = LongMessage();
  // The reference: the next turn on the first's resident state.
  Capture a;
  auto done_a = Run(Ask(first), a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  const auto request_b = Next(first, a.content);
  Capture b;
  auto done_b = Run(request_b, b);
  ASSERT_TRUE(done_b) << done_b.error().message;
  ASSERT_GT(done_b->cached_tokens, 0U);
  // The same first turn again after an unrelated one (a fixed composition
  // reproduces it): its entry rests on the branch at its whole length.
  Capture hello;
  ASSERT_TRUE(Run(Unrelated(), hello));
  Capture a_again;
  auto done_a_again = Run(Ask(first), a_again);
  ASSERT_TRUE(done_a_again) << done_a_again.error().message;
  ASSERT_EQ(a_again.content, a.content);
  rt::Llm::Branch& branch = llm->default_branch();
  ASSERT_TRUE(llm->MovesOntoStore(branch)) << "an idle conversation that is its entry";

  rt::spill::SpillStore& store = *server->entry_store();
  const std::uint64_t used_before = store.used_bytes();
  const auto stats_before = llm->spill_stats();
  const auto entries_before = Stats();
  const auto spilled = llm->SpillIdle(branch);
  ASSERT_TRUE(spilled) << spilled.error();
  const auto moved = Stats();
  Print("moved onto the store", moved);
  EXPECT_EQ(llm->spill_stats().onto_store, stats_before.onto_store + 1);
  EXPECT_EQ(llm->spill_stats().spills, stats_before.spills) << "its slot's file is not written";
  EXPECT_FALSE(branch.spilled());
  EXPECT_TRUE(branch.history().empty());
  EXPECT_EQ(llm->ResidentStateBytes(branch), 0U);
  EXPECT_EQ(moved.spilled, entries_before.spilled + 1);
  EXPECT_EQ(moved.on_store, entries_before.on_store + 1);
  EXPECT_GT(store.used_bytes(), used_before);

  // Its next turn restores it from the store, exactly.
  const std::uint64_t restores = llm->entry_restores();
  Capture b2;
  auto done_b2 = Run(request_b, b2);
  ASSERT_TRUE(done_b2) << done_b2.error().message;
  EXPECT_EQ(llm->entry_restores(), restores + 1) << "restored from the store";
  EXPECT_EQ(done_b2->cached_tokens, done_b->cached_tokens);
  EXPECT_EQ(b2.content, b.content) << "the store's copy continues as the resident state did";

  // A restart keeps it: the next process adopts the store's record (an
  // unrelated turn first, so the branch's own conversation, kept by its
  // slot's file since it retains nothing, is not the next turn's match).
  Capture hello2;
  ASSERT_TRUE(Run(Unrelated(), hello2));
  Restart();
  EXPECT_GE(Stats().adopted, 1U);
  Capture b3;
  auto done_b3 = Run(request_b, b3);
  ASSERT_TRUE(done_b3) << done_b3.error().message;
  EXPECT_EQ(llm->entry_restores(), 1U) << "restored from the adopted entry";
  EXPECT_EQ(done_b3->cached_tokens, done_b->cached_tokens);
  EXPECT_EQ(b3.content, b.content);
}

// R5b2f review: a graceful stop (Server::Persist) moves an idle
// conversation that is its entry onto the store itself, its slot's file
// not written, and the next process restores it from the store's record
// exactly.
TEST_P(EntrySpillGpu, AGracefulStopMovesAConversationThatIsItsEntryOntoTheStore) {
  if (!Own()) GTEST_SKIP() << "entries of this layout rest on their branch (R5b3)";
  ASSERT_NE(server->entry_store(), nullptr);
  const std::string first = LongMessage();
  Capture a;
  auto done_a = Run(Ask(first), a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  const auto request_b = Next(first, a.content);
  Capture b;
  auto done_b = Run(request_b, b);
  ASSERT_TRUE(done_b) << done_b.error().message;
  ASSERT_GT(done_b->cached_tokens, 0U);
  Capture hello;
  ASSERT_TRUE(Run(Unrelated(), hello));
  Capture a_again;
  ASSERT_TRUE(Run(Ask(first), a_again));
  ASSERT_EQ(a_again.content, a.content);
  rt::Llm::Branch& branch = llm->default_branch();
  ASSERT_TRUE(llm->MovesOntoStore(branch));
  const auto stats_before = llm->spill_stats();
  const auto entries_before = Stats();
  server->Persist(rt::Clock::now() + std::chrono::seconds(30), [] {});
  EXPECT_EQ(llm->spill_stats().onto_store, stats_before.onto_store + 1) << "moved by the stop";
  EXPECT_EQ(llm->spill_stats().spills, stats_before.spills) << "its slot's file is not written";
  EXPECT_TRUE(branch.history().empty());
  EXPECT_EQ(llm->ResidentStateBytes(branch), 0U);
  EXPECT_EQ(Stats().on_store, entries_before.on_store + 1);
  Restart();
  EXPECT_GE(Stats().adopted, 1U);
  Capture b2;
  auto done_b2 = Run(request_b, b2);
  ASSERT_TRUE(done_b2) << done_b2.error().message;
  EXPECT_EQ(llm->entry_restores(), 1U) << "restored from the adopted entry";
  EXPECT_EQ(done_b2->cached_tokens, done_b->cached_tokens);
  EXPECT_EQ(b2.content, b.content);
}

// R5b2c review: a block restored from the store whose rows then change
// (here a shorter prefix of the entry restored into the same branch, the
// rest prefilled from another prompt) is written to the store again when
// an entry claiming it spills, never bound to the slot it was first
// restored from, which holds the old rows (Bind binds only equal bytes:
// an unclaimed block's writer appends in place unseen by its content
// generation, catalog.h).
TEST_P(EntrySpillGpu, ARestoredBlockWrittenAgainIsSpilledAgain) {
  if (!Own()) GTEST_SKIP() << "per-position entries only";
  const std::string first = LongMessage();
  Capture a;
  ASSERT_TRUE(Run(Ask(first), a));
  Capture c;
  ASSERT_TRUE(Run(Unrelated(), c));
  Pressure();
  ASSERT_EQ(Stats().on_store, 1U);
  // Restored into the branch by a turn that publishes nothing: its whole
  // blocks rest in the branch unclaimed.
  const std::uint64_t restores = llm->entry_restores();
  Capture b;
  ASSERT_TRUE(Run(Next(first, a.content), b));
  ASSERT_EQ(llm->entry_restores(), restores + 1) << "restored from the store";
  // Another prompt sharing a part of the first's on the same branch,
  // published: from where they differ its rows replace the restored ones,
  // inside a block that was whole.
  const std::string second = LongMessage(0, 600);
  Capture p;
  auto done_p = Run(Ask(second), p);
  ASSERT_TRUE(done_p) << done_p.error().message;
  ASSERT_GT(done_p->cached_tokens, 0U);
  // The reference, while its entry is resident.
  const auto request_q = Next(second, p.content, 16);
  Capture q;
  auto done_q = Run(request_q, q);
  ASSERT_TRUE(done_q) << done_q.error().message;
  Capture c2;
  ASSERT_TRUE(Run(Unrelated(), c2));
  const auto resident = Stats();
  ASSERT_EQ(resident.index.entries[kContinuation], 2U);
  ASSERT_GT(resident.retained_bytes, 0U);
  rt::spill::SpillStore& store = *server->entry_store();
  const std::uint64_t used_before = store.used_bytes();
  Pressure();
  ASSERT_EQ(Stats().on_store, 2U);
  std::printf("%s: reused %llu of the first's; %llu MiB written for %llu MiB claimed\n", GetParam(),
              static_cast<unsigned long long>(done_p->cached_tokens),
              static_cast<unsigned long long>((store.used_bytes() - used_before) >> 20U),
              static_cast<unsigned long long>(resident.retained_bytes >> 20U));
  EXPECT_GE(store.used_bytes() - used_before, resident.retained_bytes)
      << "every block it holds differs from the first entry's: each is written";
  const std::uint64_t restored = llm->entry_restores();
  Capture q2;
  auto done_q2 = Run(request_q, q2);
  ASSERT_TRUE(done_q2) << done_q2.error().message;
  EXPECT_EQ(llm->entry_restores(), restored + 1) << "restored from the store";
  EXPECT_EQ(done_q2->cached_tokens, done_q->cached_tokens);
  EXPECT_EQ(q2.content, q.content) << "the second entry restores its own rows";
}

// R5b2c review: a block restored from the store and claimed again
// unchanged is not written again when the new entry spills (Bind): only
// its other blocks are. Llama 3.2 1B's whole blocks are its first 2,048
// positions of each K and V tensor (Qwen2.5 0.5B's 8,192 fill no block
// here, so every block of its entries is private and written).
TEST_P(EntrySpillGpu, ARestoredBlockClaimedAgainUnchangedIsNotWrittenAgain) {
  if (!Own()) GTEST_SKIP() << "per-position entries only";
  const std::string first = LongMessage();
  Capture a;
  ASSERT_TRUE(Run(Ask(first), a));
  Capture c;
  ASSERT_TRUE(Run(Unrelated(), c));
  Pressure();
  ASSERT_EQ(Stats().on_store, 1U);
  const std::uint64_t restores = llm->entry_restores();
  auto request_b = Next(first, a.content);
  request_b.retain = rt::RetainMode::kRetain;  // its turn's entry claims the restored blocks
  Capture b;
  ASSERT_TRUE(Run(request_b, b));
  ASSERT_EQ(llm->entry_restores(), restores + 1) << "restored from the store";
  Capture c2;
  ASSERT_TRUE(Run(Unrelated(), c2));
  const auto resident = Stats();
  ASSERT_EQ(resident.index.entries[kContinuation], 2U);
  rt::spill::SpillStore& store = *server->entry_store();
  const std::uint64_t used_before = store.used_bytes();
  Pressure();
  ASSERT_EQ(Stats().on_store, 2U);
  const std::uint64_t written = store.used_bytes() - used_before;
  std::printf("%s: %llu MiB written for %llu MiB claimed\n", GetParam(),
              static_cast<unsigned long long>(written >> 20U),
              static_cast<unsigned long long>(resident.retained_bytes >> 20U));
  if (std::string_view(GetParam()).starts_with("llama")) {
    EXPECT_LT(written, resident.retained_bytes)
        << "the restored whole blocks are bound, not written";
  }
}

// R5b2d: a re-eviction whose blocks are mostly bound to their slots is
// gated on its new blocks alone: S_spill is not asked for its whole
// footprint, so with room for less than that it is still spilled, and
// making room deletes nothing (the first entry, whose slots it shares,
// stays on the store). Before R5b2d it was asked for its whole
// footprint: the first entry was deleted for bytes it never wrote.
TEST_P(EntrySpillGpu, AReEvictionIsGatedOnItsNewBlocksAlone) {
  if (!Own()) GTEST_SKIP() << "per-position entries only";
  if (!std::string_view(GetParam()).starts_with("llama")) {
    GTEST_SKIP() << "its entries fill no whole block here: every block is new";
  }
  const std::string first = LongMessage();
  Capture a;
  ASSERT_TRUE(Run(Ask(first), a));
  Capture c;
  ASSERT_TRUE(Run(Unrelated(), c));
  Pressure();
  ASSERT_EQ(Stats().on_store, 1U);
  auto request_b = Next(first, a.content);
  request_b.retain = rt::RetainMode::kRetain;  // its turn's entry claims the restored blocks
  Capture b;
  ASSERT_TRUE(Run(request_b, b));
  Capture c2;
  ASSERT_TRUE(Run(Unrelated(), c2));
  const auto resident = Stats();
  ASSERT_EQ(resident.index.entries[kContinuation], 2U);
  const std::uint64_t footprint = resident.retained_bytes;
  ASSERT_GT(footprint, 32 * kExtent) << "its whole blocks are bound (32 of Llama's)";
  // Room in S_spill for less than its whole footprint. (The bucket is not
  // drained here: below its whole footprint the value gate's margin, which
  // rises as the bucket empties, refuses an entry of this size anyway.)
  const std::uint64_t room = footprint - 16 * kExtent;
  server->SetSpillBudgetForTest(server->SpilledBytes() + room);
  rt::spill::SpillStore& store = *server->entry_store();
  const std::uint64_t used_before = store.used_bytes();
  Pressure();
  const auto after = Stats();
  const std::uint64_t written = store.used_bytes() - used_before;
  std::printf("%s: %llu MiB written for %llu MiB claimed\n", GetParam(),
              static_cast<unsigned long long>(written >> 20U),
              static_cast<unsigned long long>(footprint >> 20U));
  EXPECT_EQ(after.on_store, 2U) << "spilled, and the first entry not deleted for room";
  EXPECT_EQ(after.ended[static_cast<std::size_t>(rt::MissReason::kWriteBudget)], 0U);
  EXPECT_EQ(after.ended[static_cast<std::size_t>(rt::MissReason::kSpillFull)], 0U);
  EXPECT_LE(written, room);
  // It restores exactly.
  const auto request_b2 = Next(first, a.content, 2);
  Capture ref;
  const std::uint64_t restores = llm->entry_restores();
  auto done = Run(request_b2, ref);
  ASSERT_TRUE(done) << done.error().message;
  EXPECT_EQ(llm->entry_restores(), restores + 1) << "restored from the store";
}

// R5b2d: an entry kept across a restart whose layout is not what the
// model serving its artifact keeps now (here its context changed) is
// deleted at startup, not adopted to hold S_spill until its restore
// refuses it.
TEST_P(EntrySpillGpu, AnEntryOfAnotherLayoutIsDeletedAtStartup) {
  if (!Own() && !llm->SnapshotEntries()) {
    GTEST_SKIP() << "entries of this layout are not spilled";
  }
  Capture a;
  ASSERT_TRUE(Run(Ask(LongMessage()), a));
  Capture c;
  ASSERT_TRUE(Run(Unrelated(), c));
  Pressure();
  ASSERT_EQ(Stats().on_store, (!Own() && llm->SnapshotEntries()) ? 2U : 1U);
  const std::string layout = llm->KeptLayout();
  server->Persist(rt::Clock::now() + std::chrono::seconds(30), {});
  const auto down = server->TearDown();
  ASSERT_TRUE(down) << llmp::test_support::Failed(down).value_or("");
  config.models.front().overrides["context"] = std::int64_t{4096};
  server = std::make_unique<rt::Server>(config, roles, options, log);
  const auto started = server->Start(false);
  ASSERT_TRUE(started) << (started ? "" : started.error());
  llm = dynamic_cast<rt::Llm*>(server->Find("m"));
  ASSERT_NE(llm, nullptr);
  ASSERT_NE(llm->KeptLayout(), layout) << "the context is part of its layout";
  EXPECT_EQ(Stats().adopted, 0U);
  ASSERT_NE(server->entry_store(), nullptr);
  EXPECT_TRUE(server->entry_store()->entries().empty()) << "deleted, not held in S_spill";
  EXPECT_EQ(server->entry_store()->used_bytes(), 0U);
}

// R5b2c: a block whose bytes on the store changed is refused before any
// device copy: the entry ends (integrity failure) and the prompt is
// prefilled from its start.
TEST_P(EntrySpillGpu, ACorruptSlotIsRefusedAndTheTurnRecomputes) {
  if (!Own() && !llm->SnapshotEntries()) {
    GTEST_SKIP() << "entries of this layout are not spilled";
  }
  const std::string first = LongMessage();
  Capture a;
  ASSERT_TRUE(Run(Ask(first), a));
  const auto request_b = Next(first, a.content);
  Capture c;
  ASSERT_TRUE(Run(Unrelated(), c));
  Pressure();
  ASSERT_EQ(Stats().on_store, (!Own() && llm->SnapshotEntries()) ? 2U : 1U);
  // Flip a byte in every slab file the store holds.
  std::size_t touched = 0;
  for (const auto& file : fs::directory_iterator(roles.spill / "entries")) {
    if (file.path().extension() != ".spill") continue;
    std::fstream slab(file.path(), std::ios::in | std::ios::out | std::ios::binary);
    for (std::uint64_t at = 0; at < fs::file_size(file.path()); at += kExtent) {
      slab.seekg(static_cast<std::streamoff>(at + 4096));
      char byte = 0;
      slab.read(&byte, 1);
      slab.seekp(static_cast<std::streamoff>(at + 4096));
      byte = static_cast<char>(byte ^ 0x5a);
      slab.write(&byte, 1);
    }
    ++touched;
  }
  ASSERT_GT(touched, 0U);
  const std::uint64_t restores = llm->entry_restores();
  Capture b;
  auto done_b = Run(request_b, b);
  ASSERT_TRUE(done_b) << done_b.error().message;
  EXPECT_EQ(llm->entry_restores(), restores) << "nothing corrupt is restored";
  const auto after = Stats();
  EXPECT_EQ(after.on_store, 0U);
  EXPECT_EQ(after.ended[static_cast<std::size_t>(rt::MissReason::kIntegrityFailure)],
            (!Own() && llm->SnapshotEntries()) ? 2U : 1U);
  // The turn is prefilled whole instead (as an expired entry's is).
  EXPECT_EQ(done_b->cached_tokens, 0U) << "nothing corrupt is reused";
  EXPECT_FALSE(b.content.empty());
}

// R5b2c review: a private block goes onto the store with only the rows
// below its entry's length. A later turn of its branch that retains
// nothing appends in place past them; those rows are zero in the slot, and
// the entry still restores exactly.
TEST_P(EntrySpillGpu, APrivateBlockIsSpilledWithoutALaterTurnsRows) {
  if (!Own()) GTEST_SKIP() << "per-position entries only";
  const std::string first = LongMessage();
  Capture a;
  ASSERT_TRUE(Run(Ask(first), a));
  ASSERT_EQ(Stats().published, 1U);
  auto later = Next(first, a.content);
  later.retain = rt::RetainMode::kNoRetain;
  Capture b;
  auto done_b = Run(later, b);
  ASSERT_TRUE(done_b) << done_b.error().message;
  ASSERT_GT(done_b->cached_tokens, 0U);
  ASSERT_EQ(Stats().published, 1U) << "the later turn publishes nothing";
  Capture c;
  ASSERT_TRUE(Run(Unrelated(), c));
  Pressure();
  ASSERT_EQ(Stats().on_store, 1U);
  rt::spill::SpillStore& store = *server->entry_store();
  ASSERT_EQ(store.entries().size(), 1U);
  const rt::spill::EntryId id = store.entries()[0];
  const rt::spill::SpilledEntry* entry = store.Find(id);
  ASSERT_NE(entry, nullptr);
  const auto meta = rt::ParseEntryMeta(entry->meta);
  ASSERT_TRUE(meta) << meta.error();
  const auto plan = llm->runner().slots().EntryRestorePlan(meta->count());
  ASSERT_TRUE(plan) << plan.error();
  auto reads = store.BeginRestore(id);
  ASSERT_TRUE(reads.has_value());
  std::size_t partial = 0;
  std::uint64_t past = 0;
  std::uint64_t kept = 0;
  for (const rt::spill::Transfer& t : *reads) {
    if (!t.shared) {
      const std::uint64_t extent = meta->stages[0].blocks.at(entry->shared_blocks + t.index);
      const auto f = static_cast<std::size_t>(std::ranges::find(plan->extents, extent) -
                                              plan->extents.begin());
      ASSERT_LT(f, plan->extents.size());
      std::unique_ptr<std::byte, decltype(&std::free)> buffer(
          static_cast<std::byte*>(std::aligned_alloc(4096, t.bytes)), &std::free);
      ASSERT_NE(buffer, nullptr);
      ASSERT_EQ(::pread(t.fd, buffer.get(), t.bytes, static_cast<off_t>(t.offset)),
                static_cast<ssize_t>(t.bytes));
      if (!plan->whole[f]) {
        ++partial;
        const std::uint64_t base = plan->footprint[f].offset;
        for (std::uint64_t i = 0; i < t.bytes; ++i) {
          const bool in_keep = std::ranges::any_of(plan->keeps[f], [&](const auto& k) {
            return base + i >= k.offset && base + i < k.offset + k.bytes;
          });
          if (buffer.get()[i] == std::byte{0}) continue;
          (in_keep ? kept : past) += 1;
        }
      }
    }
    store.EndRead(t.slot);
  }
  ASSERT_GT(partial, 0U) << "the entry has a partial tail block";
  EXPECT_GT(kept, 0U) << "its rows below the length are there";
  EXPECT_EQ(past, 0U) << "no row at or past the entry's length is on the store";
  const std::uint64_t restores = llm->entry_restores();
  Capture b2;
  auto done_b2 = Run(later, b2);
  ASSERT_TRUE(done_b2) << done_b2.error().message;
  EXPECT_EQ(llm->entry_restores(), restores + 1) << "restored from the store";
  EXPECT_EQ(done_b2->cached_tokens, done_b->cached_tokens);
  EXPECT_EQ(b2.content, b.content) << "the restore continues exactly as its source did";
}

// R5b2f3: a single outgoing branch whose store write fits within S_spill
// is not double-counted or falsely dropped by SpillBranchesToStore.
TEST_P(EntrySpillGpu, AnOutgoingBranchFittingInSpillBudgetIsNotDropped) {
  if (!Own()) GTEST_SKIP() << "per-position entries only";
  Capture a;
  ASSERT_TRUE(Run(Ask(LongMessage()), a));
  rt::Llm::Branch& branch = llm->default_branch();
  const std::uint64_t state_bytes = llm->StateBytes(branch);
  ASSERT_GT(state_bytes, 0U);
  rt::spill::SpillStore& store = *server->entry_store();
  const std::uint64_t used = store.used_bytes();
  // Room for this branch alone (less than 2 * state_bytes): a double-count
  // of StateBytes beside p.plan.new_bytes() would falsely drop it.
  server->SetSpillBudgetForTest(used + state_bytes + (state_bytes / 4));
  std::size_t dropped_idle = 0;
  std::size_t dropped_paused = 0;
  std::uint64_t written = 0;
  auto status = rt::ServerTestAccess::SpillBranchesToStore(
      *server, *llm, {.out = llm}, /*allow_partial_room=*/true, &dropped_idle, &dropped_paused,
      &written);
  ASSERT_TRUE(status) << status.error();
  EXPECT_EQ(dropped_idle, 0U);
  EXPECT_EQ(dropped_paused, 0U);
  EXPECT_TRUE(branch.store_entry_evicted());
  EXPECT_NE(branch.store_entry(), 0U);
  EXPECT_LE(written, state_bytes);
}

// R5b2c review: an eviction's write-backs to come count in S_spill beside
// the entries it spills first: with room for the write-back alone, the
// entry that outlived its branch is dropped (`spill full`), not written.
TEST_P(EntrySpillGpu, AnEvictionsWriteBacksCountBesideItsEntrysSpill) {
  if (!Own()) GTEST_SKIP() << "per-position entries only";
  Capture a;
  ASSERT_TRUE(Run(Ask(LongMessage()), a));
  Capture c;
  ASSERT_TRUE(Run(Unrelated(), c));
  const auto resident = Stats();
  ASSERT_EQ(resident.index.entries[kContinuation], 1U) << "the unrelated turn retains nothing";
  ASSERT_GT(resident.retained_bytes, 0U);
  const std::uint64_t write_back = llm->StateBytes(llm->default_branch());
  ASSERT_GT(write_back, 0U);
  server->SetSpillBudgetForTest(write_back + (resident.retained_bytes / 2));
  rt::spill::SpillStore& store = *server->entry_store();
  const std::uint64_t used = store.used_bytes();
  auto evicted = server->EvictPaged(*llm, /*weights=*/false);
  ASSERT_TRUE(evicted) << evicted.error();
  const auto after = Stats();
  EXPECT_EQ(after.spilled, 0U);
  EXPECT_EQ(after.ended[static_cast<std::size_t>(rt::MissReason::kSpillFull)], 1U);
  // R5b2f3: the branch's own write-back now lives on the entry store; the
  // outlived entry was dropped without exceeding S_spill.
  EXPECT_TRUE(llm->default_branch().store_entry_evicted());
  EXPECT_LE(store.used_bytes() - used, write_back) << "nothing written past S_spill";
}

// R5b2f3: an eviction spills outlived entries while its branches still hold
// their pre-write state (`SpillView{.out = &m}` counts every resident branch):
// room-making for the entry deletes an older idle conversation before it is
// ever written or charged, so only the entry and the newer conversation land
// on the entry store and count against the spill write budget (D-055).
TEST_P(EntrySpillGpu, AnEntrysRoomMakingGivesBackTheWriteBackItDeleted) {
  if (!Own()) GTEST_SKIP() << "per-position entries only";
  ASSERT_TRUE(server->TearDown());
  config.models.front().overrides["max_slots"] = std::int64_t{2};
  server = std::make_unique<rt::Server>(config, roles, options, log);
  ASSERT_TRUE(server->Start(false));
  llm = dynamic_cast<rt::Llm*>(server->Find("m"));
  ASSERT_NE(llm, nullptr);
  ASSERT_EQ(llm->branches(), 2U);
  // The older conversation, on the lowest empty branch; held meanwhile, so
  // the next two turns take the other: the entry the first publishes
  // outlives its conversation, newer than the older one.
  auto request_c = Ask(LongMessage(2));
  request_c.retain = rt::RetainMode::kNoRetain;
  Capture c;
  ASSERT_TRUE(Run(request_c, c));
  rt::Llm::Branch& older = **llm->branch(0);
  rt::Llm::Branch& newer = **llm->branch(1);
  ASSERT_FALSE(older.history().empty());
  older.HoldContinuation();
  Capture a;
  auto done_a = Run(Ask(LongMessage()), a);
  auto request_g = Ask(Message("user", "Say goodbye."));
  request_g.retain = rt::RetainMode::kNoRetain;
  Capture g;
  auto done_g = Run(request_g, g);
  older.ReleaseContinuation();
  ASSERT_TRUE(done_a) << done_a.error().message;
  ASSERT_TRUE(done_g) << done_g.error().message;
  ASSERT_EQ(server->retention_entries()->Outlived(llm).size(), 1U);
  ASSERT_LT(llm->LastUsed(older), llm->LastUsed(newer));
  const std::uint64_t footprint = Stats().retained_bytes;
  const std::uint64_t older_held = llm->StateBytes(older);
  const std::uint64_t older_writes = llm->SpillWriteBytes(older);
  const std::uint64_t newer_held = llm->StateBytes(newer);
  ASSERT_GT(older_writes, 0U);
  ASSERT_GT(newer_held, 0U);
  ASSERT_GT(footprint, 0U);
  // Room on disk for the newer conversation and the entry, not the older
  // conversation too: the entry's room-making deletes it before it is written.
  // A large bucket refilling at a byte a second: its level shows every charge.
  rt::spill::SpillStore& store = *server->entry_store();
  const std::uint64_t used = store.used_bytes();
  server->SetSpillBudgetForTest(used + newer_held + footprint + (older_held / 2));
  constexpr std::uint64_t kBurst = std::uint64_t{1} << 40U;
  server->spill_writes() = llmp::memory::SpillWriteBudget(
      {.burst_bytes = kBurst, .refill_bytes_per_second = 1.0}, std::chrono::steady_clock::now());
  auto evicted = server->EvictPaged(*llm, /*weights=*/false);
  ASSERT_TRUE(evicted) << evicted.error();
  const std::uint64_t stored = store.used_bytes() - used;
  EXPECT_EQ(Stats().spilled, 1U) << "the entry was spilled";
  EXPECT_TRUE(older.history().empty()) << "the older conversation was deleted for the entry";
  EXPECT_FALSE(newer.history().empty());
  EXPECT_TRUE(newer.store_entry_evicted()) << "the newer conversation moved onto the entry store";
  EXPECT_LE(stored, footprint + newer_held);
  EXPECT_EQ(server->spill_writes().written_bytes(), stored)
      << "the deleted conversation must never be written or charged";
  const std::uint64_t level = server->spill_writes().Available(std::chrono::steady_clock::now());
  EXPECT_GE(level, kBurst - stored);
  EXPECT_LT(level, kBurst - stored + (older_writes / 2)) << "unexpected extra charge";
}

// R5b2c: with spill writes disabled ([memory] spill_write_gib_per_day = 0)
// the take drops the entry, its reason `write budget`; nothing is written.
TEST_P(EntrySpillGpu, NoWriteBudgetDropsTheEntryWithThatReason) {
  if (!Own() && !llm->SnapshotEntries()) {
    GTEST_SKIP() << "entries of this layout are not spilled";
  }
  ASSERT_TRUE(server->TearDown());
  config.memory.spill_write_gib_per_day = {0, true};
  server = std::make_unique<rt::Server>(config, roles, options, log);
  ASSERT_TRUE(server->Start(false));
  llm = dynamic_cast<rt::Llm*>(server->Find("m"));
  ASSERT_NE(llm, nullptr);
  Capture a;
  ASSERT_TRUE(Run(Ask(LongMessage()), a));
  Capture c;
  ASSERT_TRUE(Run(Unrelated(), c));
  const std::uint64_t used =
      server->entry_store() != nullptr ? server->entry_store()->used_bytes() : 0;
  Pressure();
  const auto after = Stats();
  EXPECT_EQ(after.spilled, 0U);
  EXPECT_EQ(after.index.entries[kContinuation], 0U);
  EXPECT_EQ(after.ended[static_cast<std::size_t>(rt::MissReason::kWriteBudget)],
            (!Own() && llm->SnapshotEntries()) ? 2U : 1U);
  if (server->entry_store() != nullptr) EXPECT_EQ(server->entry_store()->used_bytes(), used);
  EXPECT_EQ(CatalogClaimedBytes(), 0U);
}

// M6 R5b2e's measurement (not a gate; run by hand with
// --gtest_also_run_disabled_tests): the driver's stall while the take
// spills a few-GiB entry onto the store, and its restore, at a long
// context. The same test on the tree before the storage lane gives the
// "before" number.
class EntryStallGpu : public EntrySpillGpu {
 protected:
  void Tune(cfg::ModelEntry& entry) override {
    EntrySpillGpu::Tune(entry);
    entry.overrides["context"] = std::int64_t{kContext};
  }
  static constexpr std::int64_t kContext = 81920;
  // About 64K tokens of numbers (Llama's tokenizer: about three a number).
  static std::string Longest() {
    std::string numbers = "Remember these numbers:";
    for (std::uint32_t i = 0; i < 21000; ++i) {
      numbers += std::format(" {}", 1000 + ((i * 7919U) % 9000U));
    }
    return Message("user", numbers + "\nWhich number came first?");
  }
};

TEST_P(EntryStallGpu, DISABLED_TheTakesDriverStallOnAFewGiBEntry) {
  if (!Own()) GTEST_SKIP() << "entries of this layout rest on their branch (R5b3)";
  ASSERT_NE(server->entry_store(), nullptr);
  const std::string first = Longest();
  Capture a;
  auto done_a = Run(Ask(first), a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  const auto request_b = Next(first, a.content);
  Capture b;
  auto done_b = Run(request_b, b);
  ASSERT_TRUE(done_b) << done_b.error().message;
  Capture c;
  ASSERT_TRUE(Run(Unrelated(), c));
  const auto resident = Stats();
  ASSERT_EQ(resident.index.entries[kContinuation], 1U);
  rt::spill::SpillStore& store = *server->entry_store();
  const std::uint64_t used_before = store.used_bytes();
  const auto took = std::chrono::steady_clock::now();
  Pressure();
  const double stall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - took).count();
  const auto spilled = Stats();
  ASSERT_EQ(spilled.on_store, 1U);
  const std::uint64_t written = store.used_bytes() - used_before;
  Capture b2;
  const auto restoring = std::chrono::steady_clock::now();
  auto done_b2 = Run(request_b, b2);
  const double restore_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - restoring)
          .count();
  ASSERT_TRUE(done_b2) << done_b2.error().message;
  EXPECT_EQ(done_b2->cached_tokens, done_b->cached_tokens);
  EXPECT_EQ(b2.content, b.content) << "the restore continues exactly as its source did";
  std::printf(
      "%s: %llu tokens cached, %llu MiB claimed, %llu MiB written; the take stalled the driver "
      "%.1f ms (%.0f ms a GiB written); the next turn with its restore took %.1f ms\n",
      GetParam(), static_cast<unsigned long long>(done_b->cached_tokens),
      static_cast<unsigned long long>(resident.retained_bytes >> 20U),
      static_cast<unsigned long long>(written >> 20U), stall_ms,
      written == 0 ? 0.0
                   : stall_ms * static_cast<double>(1ULL << 30U) / static_cast<double>(written),
      restore_ms);
}

// R5b4: a swap's room (Server::MakeRoomForSwap) drops a held entry
// snapshot once the reclaim order falls short, as RelieveRefusedState
// does, before the swap is refused: another model's incoming closure
// cannot be made room for while a turn holds its snapshot's copies.
class EntrySwapRoomGpu : public EntryForkGpu {
 protected:
  std::vector<std::vector<std::string>> Others() const override {
    return {{"llama32-1b-q4_k_m", "llama32-1b-q8_0"}};
  }
};

TEST_P(EntrySwapRoomGpu, ASwapsRoomDropsAHeldSnapshotBeforeItRefuses) {
  if (Own() || !llm->SnapshotEntries()) GTEST_SKIP() << "snapshot contracts only";
  rt::Served* other = server->Find("o0");
  ASSERT_NE(other, nullptr);
  auto& node = server->node();
  const std::uint64_t budget = node.budget().value();
  const std::uint64_t snapshots = llm->entry_snapshots();
  const auto published = Stats().published;
  auto request = Ask(LongMessage(14));
  request.max_tokens = 16;
  bool tried = false;
  rt::Status room;
  Capture a;
  auto done = RunWith(request, a, [&](auto&, auto& work, std::size_t) {
    if (tried || llm->entry_snapshots() == snapshots || work.terminal()) return;
    // The budget down to what is claimed (the node clamps it there): the
    // other model's closure, resident and protected as the incoming one's,
    // or missing, is short however much the order reclaims.
    const auto squeezed = node.SetBudget(llmp::base::Bytes(0));
    ASSERT_TRUE(squeezed);
    ASSERT_GT(squeezed->value(), 0U);
    room = rt::ServerTestAccess::MakeRoomForSwap(*server, *other);
    ASSERT_TRUE(node.SetBudget(llmp::base::Bytes(budget)));
    tried = true;
  });
  ASSERT_TRUE(tried) << "the turn ran past its capture";
  ASSERT_TRUE(done) << done.error().message;
  EXPECT_FALSE(a.content.empty());
  EXPECT_FALSE(room) << "the closure still does not fit";
  EXPECT_EQ(llm->entry_snapshots(), snapshots + 1) << "taken once, never again";
  EXPECT_EQ(Stats().published, published) << "the swap's room dropped the snapshot: no entry";
  Capture c;
  ASSERT_TRUE(Run(Unrelated(), c));
  EXPECT_EQ(Stats().retained_bytes, 0U);
}

// M6 R5b6: a shared-prefix boundary >= min_prefix_tokens publishes a
// kPrefix entry over blocks (no host-file checkpoint written), hits from
// another caller scope via ForkEntry, and survives clearing the source
// branch.
TEST_F(DenseDecoderRetentionGpu, SharedPrefixPublishedOverBlocksCrossesScopesAndSurvivesClear) {
  std::string sys = "System rules:";
  for (std::uint32_t i = 0; i < 160; ++i) {
    sys += std::format(" rule-{}={}", i, 1000 + ((i * 3571U) % 9000U));
  }
  const std::string sys_msg = Message("system", sys);
  auto req_a = Chat(sys_msg + "," + Message("user", "Alpha question one."));
  req_a.principal_scope = "scope-a";
  Capture a;
  auto done_a = Run(req_a, a);
  ASSERT_TRUE(done_a) << done_a.error().message;
  EXPECT_EQ(llm->shared_prefix_checkpoints(), 0U) << "no host-file checkpoint written";
  EXPECT_EQ(Stats().index.entries[static_cast<std::size_t>(rt::EntryClass::kPrefix)], 1U);
  EXPECT_GT(Stats().retained_bytes, 0U);

  // Clear branch 0: the packed kPrefix entry outlives it.
  ASSERT_TRUE(llm->Clear());
  EXPECT_EQ(Stats().index.entries[static_cast<std::size_t>(rt::EntryClass::kPrefix)], 1U);

  // A new conversation from another caller scope hits and forks the kPrefix entry.
  auto req_b = Chat(sys_msg + "," + Message("user", "Beta question two."));
  req_b.principal_scope = "scope-b";
  const std::uint64_t forks = llm->entry_forks();
  const std::uint64_t prefix_hits =
      Stats().index.hits[static_cast<std::size_t>(rt::EntryClass::kPrefix)];
  Capture b;
  auto done_b = Run(req_b, b);
  ASSERT_TRUE(done_b) << done_b.error().message;
  EXPECT_EQ(Stats().index.hits[static_cast<std::size_t>(rt::EntryClass::kPrefix)], prefix_hits + 1);
  EXPECT_EQ(llm->entry_forks(), forks + 1);
}

// BP-19: cohort-level in-flight prefix leader/follower on a real 4-slot server.
class ConcurrentSharedPrefixCohortGpu : public DenseDecoderRetentionGpu {
 protected:
  void Tune(cfg::ModelEntry& entry) override {
    entry.overrides["context"] = std::int64_t{4096};
    entry.overrides["max_slots"] = std::int64_t{4};
  }

  static std::string SharedSystem() {
    std::string sys = "System rules:";
    for (std::uint32_t i = 0; i < 160; ++i) {
      sys += std::format(" rule-{}={}", i, 1000 + ((i * 3571U) % 9000U));
    }
    return Message("system", sys);
  }

  std::vector<std::expected<api::Completion, api::Error>> RunCohort(
      const std::vector<api::ChatRequest>& requests, std::vector<Capture>& exchanges,
      std::function<void(std::size_t unit,
                         std::vector<std::unique_ptr<api::CooperativeBackend::Work>>& works)>
          between = {}) {
    rt::service_detail::NodeBackend backend(*server, config, memory, log);
    std::vector<std::unique_ptr<api::CooperativeBackend::Work>> works;
    works.reserve(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto started = backend.Start(api::CooperativeBackend::Request{.options = requests[i],
                                                                    .literal = nullptr,
                                                                    .resume = nullptr,
                                                                    .prepared = nullptr,
                                                                    .arrival = nullptr},
                                   exchanges[i]);
      EXPECT_TRUE(started.has_value()) << (started ? "" : started.error().message);
      if (!started || !*started) return {};
      works.push_back(std::move(*started));
    }
    std::vector<std::expected<api::Completion, api::Error>> results(works.size());
    std::vector<bool> retired(works.size(), false);
    for (std::size_t unit = 0; unit < 256; ++unit) {
      if (between) between(unit, works);
      std::vector<api::CooperativeBackend::Work*> active;
      for (std::size_t i = 0; i < works.size(); ++i) {
        if (retired[i]) continue;
        if (works[i]->terminal()) {
          auto ret = backend.Retire(*works[i]);
          EXPECT_TRUE(ret.references_retired);
          results[i] = std::move(ret.result);
          retired[i] = true;
        } else {
          active.push_back(works[i].get());
        }
      }
      if (active.empty()) break;
      const auto next = backend.NextUnit(active);
      if (!next) {
        ADD_FAILURE() << next.error();
        break;
      }
      const auto adv = backend.Advance(active);
      if (!adv) {
        ADD_FAILURE() << adv.error();
        break;
      }
    }
    for (std::size_t i = 0; i < works.size(); ++i) {
      if (!retired[i]) {
        works[i]->Cancel();
        auto ret = backend.Retire(*works[i]);
        EXPECT_TRUE(ret.references_retired);
        results[i] = std::move(ret.result);
        ADD_FAILURE() << "cohort request " << i << " did not finish within unit bound";
      }
    }
    backend.AfterResponse();
    return results;
  }
};

TEST_F(ConcurrentSharedPrefixCohortGpu, FourConcurrentRequestsReuseLeaderPrefix) {
  const std::string sys_msg = SharedSystem();
  const std::array<std::string_view, 4> questions = {
      "Alpha question one.",
      "Beta question two.",
      "Gamma question three.",
      "Delta question four.",
  };
  std::vector<api::ChatRequest> requests;
  std::vector<Capture> exchanges(4);
  for (std::size_t i = 0; i < questions.size(); ++i) {
    auto req = Chat(sys_msg + "," + Message("user", questions[i]));
    req.principal_scope = std::format("scope-{}", i);
    requests.push_back(std::move(req));
  }
  const std::uint64_t forks_before = llm->entry_forks();
  auto results = RunCohort(requests, exchanges);
  ASSERT_EQ(results.size(), 4U);
  std::size_t cached_count = 0;
  std::size_t uncached_count = 0;
  for (std::size_t i = 0; i < results.size(); ++i) {
    ASSERT_TRUE(results[i].has_value()) << results[i].error().message;
    if (results[i]->cached_tokens >= 256U) {
      ++cached_count;
    } else {
      ++uncached_count;
    }
  }
  EXPECT_EQ(uncached_count, 1U) << "exactly one leader prefills the shared prefix";
  EXPECT_EQ(cached_count, 3U) << "three followers fork the leader's published prefix";
  EXPECT_EQ(llm->entry_forks() - forks_before, 3U);
  EXPECT_EQ(llm->shared_prefix_checkpoints(), 0U);
}

TEST_F(ConcurrentSharedPrefixCohortGpu, LeaderCancelPromotesFollowerWithoutDeadlock) {
  const std::string sys_msg = SharedSystem();
  const std::array<std::string_view, 3> questions = {
      "First cancelled question.",
      "Second promoted question.",
      "Third follower question.",
  };
  std::vector<api::ChatRequest> requests;
  std::vector<Capture> exchanges(3);
  for (std::size_t i = 0; i < questions.size(); ++i) {
    auto req = Chat(sys_msg + "," + Message("user", questions[i]));
    req.principal_scope = std::format("cancel-scope-{}", i);
    requests.push_back(std::move(req));
  }
  const std::uint64_t forks_before = llm->entry_forks();
  auto results = RunCohort(requests, exchanges, [](std::size_t unit, auto& works) {
    // Cancel the leader after unit 0 elected it and bound followers to it,
    // before it reaches Phase::kCheckpoint.
    if (unit == 1) works[0]->Cancel();
  });
  ASSERT_EQ(results.size(), 3U);
  ASSERT_TRUE(results[1].has_value()) << results[1].error().message;
  ASSERT_TRUE(results[2].has_value()) << results[2].error().message;
  EXPECT_EQ(results[1]->cached_tokens, 0U) << "second request becomes the promoted leader";
  EXPECT_GE(results[2]->cached_tokens, 256U) << "third request forks from the promoted leader";
  EXPECT_EQ(llm->entry_forks() - forks_before, 1U);
}

TEST_F(ConcurrentSharedPrefixCohortGpu, LeaderPublishFailureReleasesFollowersWithoutDeadlock) {
  const std::string sys_msg = SharedSystem();
  std::vector<api::ChatRequest> requests;
  std::vector<Capture> exchanges(3);
  for (std::size_t i = 0; i < 3; ++i) {
    auto req = Chat(sys_msg + "," + Message("user", std::format("Failure case {}.", i)));
    req.principal_scope = std::format("fail-scope-{}", i);
    requests.push_back(std::move(req));
  }
  std::uint32_t hook_calls = 0;
  llm->set_prefix_entry([&](rt::Llm::Branch&, std::uint64_t, std::size_t) {
    ++hook_calls;
    return false;
  });
  auto results = RunCohort(requests, exchanges);
  ASSERT_EQ(results.size(), 3U);
  for (std::size_t i = 0; i < 3; ++i) {
    ASSERT_TRUE(results[i].has_value()) << results[i].error().message;
    EXPECT_EQ(results[i]->cached_tokens, 0U);
  }
  EXPECT_GE(hook_calls, 1U);
}

TEST_F(ConcurrentSharedPrefixCohortGpu, IdenticalConcurrentPromptsUnderPressureDoNotAbort) {
  const std::string sys_msg = SharedSystem();
  std::string body = "Repeat carefully:";
  for (std::uint32_t i = 0; i < 80; ++i) {
    body += std::format(" item-{}={}", i, 2000 + ((i * 6151U) % 7000U));
  }
  std::vector<api::ChatRequest> requests;
  std::vector<Capture> exchanges(2);
  for (std::size_t i = 0; i < 2; ++i) {
    auto req = Chat(sys_msg + "," + Message("user", body));
    req.principal_scope = "same-pressure-scope";
    requests.push_back(std::move(req));
  }
  // Identical prompts sharing a declared system-prompt boundary under pressure
  // must coordinate cleanly without tripping base::Check(at < end) in
  // PromptSession::NextUnit.
  const std::uint64_t forks_before = llm->entry_forks();
  auto results = RunCohort(requests, exchanges);
  ASSERT_EQ(results.size(), 2U);
  ASSERT_TRUE(results[0].has_value()) << results[0].error().message;
  ASSERT_TRUE(results[1].has_value()) << results[1].error().message;
  EXPECT_EQ(results[0]->cached_tokens, 0U);
  EXPECT_GE(results[1]->cached_tokens, 256U);
  EXPECT_EQ(llm->entry_forks() - forks_before, 1U);
}

TEST_F(ConcurrentSharedPrefixCohortGpu, WarmSlotWithLongerHistoryDoesNotReleaseFollowersEarly) {
  // Warm slot 0 with a long unrelated conversation (> SharedSystem() length).
  std::string long_user = "Warmup history:";
  for (std::uint32_t i = 0; i < 320; ++i) {
    long_user += std::format(" tok-{}={}", i, 5000 + ((i * 4099U) % 4000U));
  }
  Capture warm;
  ASSERT_TRUE(Run(Chat(Message("user", long_user)), warm));

  const std::string sys_msg = SharedSystem();
  std::vector<api::ChatRequest> requests;
  std::vector<Capture> exchanges(4);
  for (std::size_t i = 0; i < 3; ++i) {
    auto req = Chat(sys_msg + "," + Message("user", std::format("Warm slot query {}.", i)));
    req.principal_scope = std::format("warm-scope-{}", i);
    requests.push_back(std::move(req));
  }
  // A much shorter unrelated request runs first while the leader (occupying
  // the warm slot with longer stale history) is still in Phase::kReuse.
  auto short_req = Chat(Message("user", "Hi."));
  short_req.principal_scope = "warm-short";
  requests.push_back(std::move(short_req));

  const std::uint64_t forks_before = llm->entry_forks();
  auto results = RunCohort(requests, exchanges);
  ASSERT_EQ(results.size(), 4U);
  std::size_t cached = 0;
  for (std::size_t i = 0; i < 3; ++i) {
    ASSERT_TRUE(results[i].has_value()) << results[i].error().message;
    if (results[i]->cached_tokens >= 256U) ++cached;
  }
  ASSERT_TRUE(results[3].has_value()) << results[3].error().message;
  EXPECT_EQ(cached, 2U) << "followers must stay held while leader sits in kReuse on a warm slot";
  EXPECT_EQ(llm->entry_forks() - forks_before, 2U);
}

TEST_F(ConcurrentSharedPrefixCohortGpu, CrossScopeDivergingInUserTextOnlySharesDeclaredSystem) {
  const std::string sys_msg = SharedSystem();
  std::string shared_user = "Private shared user preamble:";
  for (std::uint32_t i = 0; i < 120; ++i) {
    shared_user += std::format(" priv-{}={}", i, 3000 + ((i * 2713U) % 5000U));
  }
  std::vector<api::ChatRequest> requests;
  std::vector<Capture> exchanges(3);
  auto r0 = Chat(sys_msg + "," + Message("user", shared_user + " ending alpha."));
  r0.principal_scope = "xscope-a";
  auto r1 = Chat(sys_msg + "," + Message("user", shared_user + " ending beta."));
  r1.principal_scope = "xscope-b";
  // Third scope shares only the declared system prompt (no user overlap).
  auto r2 = Chat(sys_msg + "," + Message("user", "Completely different question."));
  r2.principal_scope = "xscope-c";
  requests.push_back(std::move(r0));
  requests.push_back(std::move(r1));
  requests.push_back(std::move(r2));

  const std::uint64_t forks_before = llm->entry_forks();
  auto results = RunCohort(requests, exchanges);
  ASSERT_EQ(results.size(), 3U);
  for (std::size_t i = 0; i < 3; ++i) {
    ASSERT_TRUE(results[i].has_value()) << results[i].error().message;
  }
  EXPECT_EQ(results[0]->cached_tokens, 0U);
  EXPECT_GE(results[1]->cached_tokens, 256U);
  EXPECT_EQ(results[1]->cached_tokens, results[2]->cached_tokens)
      << "cross-scope peers must coordinate only at the declared system-prompt boundary";
  EXPECT_EQ(llm->entry_forks() - forks_before, 2U);
}

TEST_F(ConcurrentSharedPrefixCohortGpu, LateThirdArrivalBeforeLeaderReusePreservesBoundary) {
  std::string part1 = "Shared prefix part one:";
  for (std::uint32_t i = 0; i < 110; ++i) {
    part1 += std::format(" p1-{}={}", i, 1000 + ((i * 1999U) % 8000U));
  }
  std::string part2 = " shared prefix part two:";
  for (std::uint32_t i = 0; i < 90; ++i) {
    part2 += std::format(" p2-{}={}", i, 4000 + ((i * 3109U) % 5000U));
  }
  rt::service_detail::NodeBackend backend(*server, config, memory, log);
  std::vector<api::ChatRequest> requests(4);
  std::vector<Capture> exchanges(4);
  std::vector<std::unique_ptr<api::CooperativeBackend::Work>> works;
  auto start_req = [&](std::size_t idx, const std::string& sys, const std::string& user) {
    requests[idx] =
        sys.empty() ? Chat(Message("user", user)) : Chat(Message("system", sys) + "," + Message("user", user));
    requests[idx].principal_scope = "late-scope";
    auto started = backend.Start(api::CooperativeBackend::Request{.options = requests[idx],
                                                                  .literal = nullptr,
                                                                  .resume = nullptr,
                                                                  .prepared = nullptr,
                                                                  .arrival = nullptr},
                                 exchanges[idx]);
    ASSERT_TRUE(started.has_value()) << (started ? "" : started.error().message);
    works.push_back(std::move(*started));
  };
  start_req(0, part1 + part2, "alpha.");
  start_req(1, part1 + part2, "beta.");
  // Short unrelated request runs unit 0 so r0 stays elected in Phase::kReuse.
  start_req(2, "", "Short.");

  const std::uint64_t forks_before = llm->entry_forks();
  std::vector<std::expected<api::Completion, api::Error>> results(4);
  std::vector<bool> retired(4, false);
  bool added_third = false;
  for (std::size_t unit = 0; unit < 256; ++unit) {
    if (unit == 1 && !added_third) {
      // Late 3rd arrival shares only part1 (shorter than elected part1+part2).
      start_req(3, part1, "gamma divergence.");
      added_third = true;
    }
    std::vector<api::CooperativeBackend::Work*> active;
    for (std::size_t i = 0; i < works.size(); ++i) {
      if (retired[i]) continue;
      if (works[i]->terminal()) {
        auto ret = backend.Retire(*works[i]);
        EXPECT_TRUE(ret.references_retired);
        results[i] = std::move(ret.result);
        retired[i] = true;
      } else {
        active.push_back(works[i].get());
      }
    }
    if (active.empty()) break;
    ASSERT_TRUE(backend.NextUnit(active).has_value());
    ASSERT_TRUE(backend.Advance(active).has_value());
  }
  backend.AfterResponse();
  ASSERT_TRUE(added_third);
  for (std::size_t i = 0; i < 4; ++i) {
    ASSERT_TRUE(retired[i]);
    ASSERT_TRUE(results[i].has_value()) << results[i].error().message;
  }
  EXPECT_EQ(results[0]->cached_tokens, 0U);
  EXPECT_GT(results[1]->cached_tokens, 400U)
      << "late shorter peer must not overwrite leader's elected boundary";
  EXPECT_EQ(results[3]->cached_tokens, 0U);
  EXPECT_EQ(llm->entry_forks() - forks_before, 1U);
}

TEST_F(ConcurrentSharedPrefixCohortGpu, MixedPrefixLengthsPreserveDeclaredSystemPromptBoundary) {
  const std::string sys_msg = SharedSystem();
  std::string common_user = "Same-scope shared user prefix:";
  for (std::uint32_t i = 0; i < 80; ++i) {
    common_user += std::format(" su-{}={}", i, 7000 + ((i * 1511U) % 2000U));
  }
  std::vector<api::ChatRequest> requests;
  std::vector<Capture> exchanges(3);
  auto r0 = Chat(sys_msg + "," + Message("user", common_user + " one."));
  r0.principal_scope = "mixed-scope";
  auto r1 = Chat(sys_msg + "," + Message("user", common_user + " two."));
  r1.principal_scope = "mixed-scope";
  auto r2 = Chat(sys_msg + "," + Message("user", "Unrelated question three."));
  r2.principal_scope = "mixed-scope";
  requests.push_back(std::move(r0));
  requests.push_back(std::move(r1));
  requests.push_back(std::move(r2));

  const std::uint64_t forks_before = llm->entry_forks();
  auto results = RunCohort(requests, exchanges);
  ASSERT_EQ(results.size(), 3U);
  for (std::size_t i = 0; i < 3; ++i) {
    ASSERT_TRUE(results[i].has_value()) << results[i].error().message;
  }
  EXPECT_EQ(results[0]->cached_tokens, 0U);
  EXPECT_GE(results[1]->cached_tokens, 256U);
  EXPECT_EQ(results[1]->cached_tokens, results[2]->cached_tokens)
      << "same-scope peers must share the declared system prompt instead of splitting the cohort";
  EXPECT_EQ(llm->entry_forks() - forks_before, 2U);
}

TEST_F(ConcurrentSharedPrefixCohortGpu, NoRetainRequestIsNotElectedAsPrefixLeader) {
  const std::string sys_msg = SharedSystem();
  std::vector<api::ChatRequest> requests;
  std::vector<Capture> exchanges(2);
  auto r0 = Chat(sys_msg + "," + Message("user", "Ephemeral first request."));
  r0.principal_scope = "noretain-scope";
  r0.retain = rt::RetainMode::kNoRetain;
  auto r1 = Chat(sys_msg + "," + Message("user", "Retained second request."));
  r1.principal_scope = "noretain-scope";
  r1.retain = rt::RetainMode::kRetain;
  requests.push_back(std::move(r0));
  requests.push_back(std::move(r1));

  const std::uint64_t forks_before = llm->entry_forks();
  auto results = RunCohort(requests, exchanges);
  ASSERT_EQ(results.size(), 2U);
  ASSERT_TRUE(results[0].has_value()) << results[0].error().message;
  ASSERT_TRUE(results[1].has_value()) << results[1].error().message;
  EXPECT_EQ(results[1]->cached_tokens, 0U) << "kRetain peer should become the leader";
  EXPECT_GE(results[0]->cached_tokens, 256U) << "kNoRetain peer may follow without leading";
  EXPECT_EQ(llm->entry_forks() - forks_before, 1U);
}

INSTANTIATE_TEST_SUITE_P(Artifacts, EntrySwapRoomGpu, ::testing::Values("qwen38-gguf"),
                         [](const auto& info) {
                           std::string name = info.param;
                           std::ranges::replace_if(
                               name, [](char ch) { return std::isalnum(ch) == 0; }, '_');
                           return name;
                         });

INSTANTIATE_TEST_SUITE_P(Artifacts, EntryStallGpu, ::testing::Values("llama32-1b-q4_k_m"),
                         [](const auto& info) {
                           std::string name = info.param;
                           std::ranges::replace_if(
                               name, [](char ch) { return std::isalnum(ch) == 0; }, '_');
                           return name;
                         });

INSTANTIATE_TEST_SUITE_P(Artifacts, EntrySpillGpu,
                         ::testing::Values("llama32-1b-q4_k_m", "qwen2-fp16", "qwen2-exl3-4.0",
                                           "glm-4.7-flash-q8_0", "qwen38-gguf"),
                         [](const auto& info) {
                           std::string name = info.param;
                           std::ranges::replace_if(
                               name, [](char ch) { return std::isalnum(ch) == 0; }, '_');
                           return name;
                         });

INSTANTIATE_TEST_SUITE_P(Artifacts, EntryForkGpu,
                         ::testing::Values("llama32-1b-q4_k_m", "qwen2-fp16", "qwen2-exl3-4.0",
                                           "glm-4.7-flash-q8_0", "qwen38-gguf"),
                         [](const auto& info) {
                           std::string name = info.param;
                           std::ranges::replace_if(
                               name, [](char ch) { return std::isalnum(ch) == 0; }, '_');
                           return name;
                         });

// BP-19 remainder: scoped in-VRAM stable_boundary_ snapshots on SWA/GDN models
// (Rule::kSnapshots) let same-scope warm-slot divergence/branching reuse in-VRAM
// with zero disk spills, while isolating cross-scope callers (D-055) and never
// publishing for RetainMode::kNoRetain.
TEST_P(EntryForkGpu, ScopedStableBoundarySnapshotReusesInVramAndIsolatesScopes) {
  if (Own() || !llm->SnapshotEntries()) GTEST_SKIP() << "snapshot contracts only";
  ASSERT_GT(server->RetainedCap(), 0U) << "M_state leaves no room on this node";
  const std::string doc = LongMessage(42);
  const auto warm_req = [&]() {
    auto r = Ask(doc);
    r.principal_scope = "scope-a";
    r.max_tokens = 4;
    return r;
  };
  const auto branch_req = [&](std::string_view scope, std::string_view reply,
                              std::string_view follow_up) {
    auto r = Ask(doc + "," + Message("assistant", reply) + "," + Message("user", follow_up));
    r.principal_scope = std::string(scope);
    r.max_tokens = 4;
    r.retain = rt::RetainMode::kNoRetain;
    return r;
  };

  // Warm setup turn [D] in scope-a publishes scoped snapshot at stable_boundary_
  // plus continuation at input_end (never global kPrefix).
  Capture warm;
  const std::uint64_t scoped_before = llm->scoped_entry_snapshots();
  auto done_warm = Run(warm_req(), warm);
  ASSERT_TRUE(done_warm) << done_warm.error().message;
  ASSERT_TRUE(warm.continuation.has_value());
  const auto after_warm = Stats();
  EXPECT_EQ(after_warm.index.entries[static_cast<std::size_t>(rt::EntryClass::kPrefix)], 0U)
      << "stable_boundary_ must never enter global kPrefix (D-055)";
  EXPECT_EQ(after_warm.index.entries[kContinuation], 2U);
  EXPECT_EQ(llm->scoped_entry_snapshots(), scoped_before + 1U);
  EXPECT_EQ(after_warm.spilled, 0U);
  EXPECT_GT(after_warm.retained_bytes, 0U);
  EXPECT_EQ(CatalogClaimedBytes(), after_warm.retained_bytes);

  // Branched turn in scope-a diverging after stable_boundary_ hits in-VRAM
  // (0 disk spills, entry_forks incremented).
  const std::uint64_t forks_before = llm->entry_forks();
  Capture b1;
  auto done_b1 = Run(branch_req("scope-a", "Alternative reply A.", "Follow-up one?"), b1);
  ASSERT_TRUE(done_b1) << done_b1.error().message;
  EXPECT_GT(done_b1->cached_tokens, 256U);
  EXPECT_EQ(llm->entry_forks(), forks_before + 1U);
  EXPECT_EQ(Stats().spilled, 0U);

  // Cross-scope caller sending identical [D + Q_1] must NOT hit (D-055).
  Capture b_other;
  auto done_other = Run(branch_req("scope-b", "Alternative reply A.", "Follow-up one?"), b_other);
  ASSERT_TRUE(done_other) << done_other.error().message;
  EXPECT_EQ(done_other->cached_tokens, 0U)
      << "cross-scope caller must not hit scoped stable_boundary_ snapshot";
  EXPECT_EQ(llm->entry_forks(), forks_before + 1U);

  // RetainMode::kNoRetain never captures or publishes a scoped snapshot.
  const std::uint64_t scoped_before_nr = llm->scoped_entry_snapshots();
  const std::uint64_t cont_before_nr = Stats().index.entries[kContinuation];
  auto nr_req = Ask(LongMessage(43));
  nr_req.principal_scope = "scope-c";
  nr_req.retain = rt::RetainMode::kNoRetain;
  Capture nr;
  auto done_nr = Run(nr_req, nr);
  ASSERT_TRUE(done_nr) << done_nr.error().message;
  EXPECT_EQ(llm->scoped_entry_snapshots(), scoped_before_nr);
  EXPECT_EQ(Stats().index.entries[kContinuation], cont_before_nr);

  // Closing scope-a's lineage handle releases both entries and all block claims.
  rt::ServingRetention* entries = server->retention_entries();
  ASSERT_NE(entries, nullptr);
  entries->Close("scope-a", *warm.continuation, rt::RetentionClock::now());
  llm->runner().slots().CollectRetiredState();
  const auto after_close = Stats();
  EXPECT_EQ(after_close.index.entries[kContinuation], 0U);
  EXPECT_EQ(after_close.retained_bytes, 0U);
  EXPECT_EQ(CatalogClaimedBytes(), 0U);
}

}  // namespace
