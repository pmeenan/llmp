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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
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
#include "expected_error.h"
#include "runtime/retention_serving.h"
#include "runtime/service_backend.h"
#include "runtime/serving.h"
#include "v1_frozen.h"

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
  bool Next(rt::Phase, std::uint64_t) override { return true; }
  bool Reasoning(std::string_view) override { return true; }
  bool Content(std::string_view text) override {
    content.append(text);
    return true;
  }
  bool Content(std::string_view text, std::vector<api::TokenLogprob>&&) override {
    content.append(text);
    return true;
  }
  bool Continue() override { return true; }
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

  void SetUp() override {
    // Either Llama 3.2 1B artifact (one state layout); skipped when the
    // store holds neither (models are not pinned on every host).
    const fs::path store = llmp::test_support::V1Store();
    std::optional<std::string> id;
    std::error_code error;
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
    config.models.push_back(std::move(entry));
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
  static std::string LongMessage() {
    std::string numbers = "Remember these numbers:";
    for (std::uint32_t i = 0; i < 1100; ++i) {
      numbers += std::format(" {}", 1000 + ((i * 7919U) % 9000U));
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
  std::expected<api::Completion, api::Error> Run(const api::ChatRequest& request, Capture& exchange,
                                                 const api::Yielded* resume = nullptr) {
    rt::service_detail::NodeBackend backend(*server, config, memory, log);
    auto started = backend.Start(
        api::CooperativeBackend::Request{.options = request, .resume = resume}, exchange);
    if (!started) return std::unexpected(started.error());
    if (!*started) {
      return std::unexpected(api::Error{
          .status = 503, .type = "server_error", .message = "deferred", .param = "", .code = ""});
    }
    auto work = std::move(*started);
    while (!work->terminal()) {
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

  // An unrelated conversation on the one slot clears or spills the branch:
  // every claim its entries held is dropped first.
  Capture c;
  auto done_c = Run(Chat(Message("user", "Say hello.")), c);
  ASSERT_TRUE(done_c) << done_c.error().message;
  const auto after_c = Stats();
  Print("unrelated turn", after_c);
  EXPECT_EQ(after_c.retained_bytes, 0U) << "no claim outlives its branch's state";
  EXPECT_EQ(CatalogClaimedBytes(), 0U) << "the catalog holds no claim either";
  EXPECT_TRUE(llm->runner().slots().detached_state().empty());
  EXPECT_EQ(after_c.continued, 1U) << "the unrelated turn continued nothing";
  EXPECT_EQ(after_c.index.entries[kContinuation], 1U) << "only its own entry is left";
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
  EXPECT_EQ(after_spill.retained_bytes, 0U) << "a spill drops the entries' claims";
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
