// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The release ledger on a fake clock (docs/retention-policy.md "Retention,
// release and expiry"): lineage handles, idempotent close, compaction,
// final/no-retain/auxiliary requests and publication suppression, covering
// the host-only release rows of "Functional and adversarial cases".

#include "runtime/retention_release.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace rt = llmp::runtime;
using rt::MissReason;
using rt::RetainMode;
using Time = rt::RetentionClock::time_point;
using std::chrono::hours;
using std::chrono::minutes;

constexpr Time kT0 = Time(hours(1000));

std::vector<std::int32_t> Seq(std::int32_t base, std::size_t n) {
  std::vector<std::int32_t> out(n);
  std::ranges::iota(out, base);
  return out;
}

std::vector<std::int32_t> Cat(std::vector<std::int32_t> a, const std::vector<std::int32_t>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

// A lookup's hit, after its ASSERT_TRUE(lookup.hit.has_value()).
rt::RetentionHit Hit(const rt::RetentionLookup& lookup) {
  EXPECT_TRUE(lookup.hit.has_value());
  return lookup.hit.value_or(rt::RetentionHit{});
}

// How a test request arrives: Options().In("k2").With(affinity) and so on.
struct Options {
  std::string scope = "k1";
  RetainMode mode = RetainMode::kRetain;
  std::optional<rt::Affinity> affinity;
  bool compacted = false;
  const rt::PrefixDomain* domain = nullptr;

  Options In(std::string to) const {
    Options out = *this;
    out.scope = std::move(to);
    return out;
  }
  Options As(RetainMode to) const {
    Options out = *this;
    out.mode = to;
    return out;
  }
  Options With(const rt::Affinity& to) const {
    Options out = *this;
    out.affinity = to;
    return out;
  }
  Options Compacted() const {
    Options out = *this;
    out.compacted = true;
    return out;
  }
  Options On(const rt::PrefixDomain& to) const {
    Options out = *this;
    out.domain = &to;
    return out;
  }
};

class ReleaseLedgerTest : public ::testing::Test {
 protected:
  rt::Enqueued Enqueue(const std::vector<std::int32_t>& tokens, Time now, const Options& options) {
    return ledger.Enqueue(index,
                          rt::TrackedRequest{
                              .domain = options.domain != nullptr ? *options.domain : fp16,
                              .scope = options.scope,
                              .tokens = tokens,
                              .affinity = options.affinity,
                              .mode = options.mode,
                              .context_compacted = options.compacted,
                          },
                          now);
  }
  rt::RequestId Track(const std::vector<std::int32_t>& tokens, Time now,
                      const Options& options = {}) {
    return Enqueue(tokens, now, options).id;
  }

  // A request that arrives before its input is rendered (M6 B2b).
  rt::RequestId Arrive(Time now, const Options& options = {}) {
    return ledger
        .Arrive(index,
                rt::ArrivingRequest{.scope = options.scope,
                                    .affinity = options.affinity,
                                    .mode = options.mode,
                                    .context_compacted = options.compacted},
                now)
        .id;
  }
  void Render(rt::RequestId id, const std::vector<std::int32_t>& tokens,
              const rt::PrefixDomain* domain = nullptr) {
    const auto rendered = ledger.Render(id, domain != nullptr ? *domain : fp16, tokens);
    EXPECT_TRUE(rendered.has_value()) << (rendered ? "" : rendered.error());
  }

  rt::Admission Admit(rt::RequestId id, Time now) {
    auto admitted = ledger.Admit(index, id, now);
    EXPECT_TRUE(admitted.has_value()) << (admitted ? "" : admitted.error());
    return admitted ? std::move(*admitted) : rt::Admission{};
  }

  // Retires a request whose input was `prompt` and that generated `generated`.
  rt::Retirement Retire(rt::RequestId id, const std::vector<std::int32_t>& prompt,
                        const std::vector<std::int32_t>& generated, Time now) {
    const std::vector<std::int32_t> tokens = Cat(prompt, generated);
    const auto retired = ledger.Retire(
        index, id,
        rt::Continuation{.publication = {.tokens = tokens, .restore = {}, .state = ++state},
                         .input_end = prompt.size()},
        now);
    EXPECT_TRUE(retired.has_value()) << (retired ? "" : retired.error());
    return retired.value_or(rt::Retirement{});
  }

  // One whole turn: tracked, admitted and retired at `now`; its handle.
  std::string Turn(const std::vector<std::int32_t>& prompt,
                   const std::vector<std::int32_t>& generated, Time now,
                   const Options& options = {}) {
    const rt::RequestId id = Track(prompt, now, options);
    const rt::Admission admission = Admit(id, now);
    EXPECT_TRUE(Retire(id, prompt, generated, now).entry.has_value());
    return admission.handle.value_or("");
  }

  rt::RetentionLookup Look(const std::vector<std::int32_t>& tokens, Time now,
                           std::string_view scope = "k1") {
    return index.Lookup(
        rt::RetentionQuery{
            .domain = fp16, .scope = scope, .tokens = tokens, .refreshes_continuation = true},
        now);
  }

  std::size_t Continuations() { return index.Stats().entries[1]; }

  rt::RetentionIndex index = *rt::RetentionIndex::Create({});
  rt::ReleaseLedger ledger = *rt::ReleaseLedger::Create();
  rt::PrefixDomain fp16{.artifact_id = "qwen2-fp16", .plan_id = "plan-1", .conditioning = {}};
  rt::PrefixDomain exl3{.artifact_id = "qwen2-exl3-4.0", .plan_id = "plan-1", .conditioning = {}};
  rt::StateHandle state = 0;
  // A 512-token system prompt S, three conversations' first turns and replies.
  std::vector<std::int32_t> s = Seq(1, 512);
  std::vector<std::int32_t> a = Cat(s, Seq(10'000, 300));
  std::vector<std::int32_t> b = Cat(s, Seq(20'000, 300));
  std::vector<std::int32_t> c = Cat(s, Seq(30'000, 300));
  std::vector<std::int32_t> reply = Seq(90'000, 20);
  // A's second turn: its first turn, the reply, a new user message.
  std::vector<std::int32_t> a2 = Cat(Cat(a, reply), Seq(40'000, 30));
};

TEST_F(ReleaseLedgerTest, HandlesAreOpaqueScopeBoundAndPerLineage) {
  const rt::RequestId first = Track(a, kT0);
  const rt::Admission admitted = Admit(first, kT0);
  ASSERT_TRUE(admitted.handle.has_value());
  const std::string handle = admitted.handle.value_or("");
  EXPECT_EQ(handle.size(), 48U);
  EXPECT_TRUE(std::ranges::all_of(
      handle, [](char ch) { return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'); }));
  Retire(first, a, reply, kT0);

  // A later turn of the lineage receives the same handle; another
  // conversation, or another scope, another one.
  const rt::RequestId next = Track(a2, kT0 + minutes(1));
  const rt::Admission continued = Admit(next, kT0 + minutes(1));
  ASSERT_TRUE(continued.lookup.hit.has_value());
  EXPECT_TRUE(Hit(continued.lookup).continues);
  EXPECT_EQ(continued.handle, handle);
  const rt::RequestId other = Track(b, kT0 + minutes(1));
  EXPECT_NE(Admit(other, kT0 + minutes(1)).handle, handle);
  const rt::RequestId foreign = Track(a, kT0 + minutes(1), Options().In("k2"));
  EXPECT_NE(Admit(foreign, kT0 + minutes(1)).handle, handle);
}

TEST_F(ReleaseLedgerTest, AffinityHashesAreKeyedAndDistinguishAgents) {
  const rt::Affinity session = ledger.HashAffinity("session-1", std::nullopt);
  EXPECT_EQ(session, ledger.HashAffinity("session-1", std::nullopt));
  EXPECT_NE(session, ledger.HashAffinity("session-2", std::nullopt));
  const rt::Affinity agent = ledger.HashAffinity("session-1", "agent-7");
  EXPECT_EQ(agent.session, session.session);
  EXPECT_NE(agent, session);
  EXPECT_NE(agent, ledger.HashAffinity("session-1", "agent-8"));
  // Another process (another key) hashes the same IDs differently.
  EXPECT_NE(rt::ReleaseLedger::Create()->HashAffinity("session-1", std::nullopt), session);
}

// Close A, start S+C, then resume A.
TEST_F(ReleaseLedgerTest, ClosedConversationRecomputesWithReasonReleased) {
  const rt::RequestId first = Track(a, kT0);
  const std::string handle = Admit(first, kT0).handle.value_or("");
  ASSERT_TRUE(
      index.PublishPrefix(*ledger.Ticket(first), {.tokens = s, .restore = {}, .state = 1}, kT0)
          .has_value());
  Retire(first, a, reply, kT0);
  Turn(b, reply, kT0);
  ASSERT_EQ(Continuations(), 2U);

  const auto ended = ledger.Close(index, "k1", handle, kT0 + minutes(1));
  ASSERT_EQ(ended.size(), 1U);
  EXPECT_EQ(ended[0].reason, MissReason::kReleased);
  EXPECT_TRUE(ledger.Close(index, "k1", handle, kT0 + minutes(1)).empty());  // idempotent

  const auto lc = Look(c, kT0 + minutes(2));
  ASSERT_TRUE(lc.hit.has_value());
  EXPECT_EQ(Hit(lc).reuse, s.size());
  const auto resume = Look(a2, kT0 + minutes(2));
  ASSERT_TRUE(resume.hit.has_value());
  EXPECT_EQ(Hit(resume).reuse, s.size());
  EXPECT_EQ(resume.reason, MissReason::kReleased);
  const auto lb = Look(Cat(Cat(b, reply), Seq(50'000, 5)), kT0 + minutes(2));
  ASSERT_TRUE(lb.hit.has_value());
  EXPECT_TRUE(Hit(lb).continues);
}

// Close racing an in-flight request and a turn queued before the close on
// its branch; a late completion after the close.
TEST_F(ReleaseLedgerTest, CloseWithholdsInFlightAndQueuedTurnsOfTheBranch) {
  const std::string handle = Turn(a, reply, kT0);
  const rt::RequestId running = Track(a2, kT0 + minutes(1));
  ASSERT_EQ(Admit(running, kT0 + minutes(1)).handle, handle);
  const rt::RequestId retry = Track(a2, kT0 + minutes(1));     // queued
  const rt::RequestId unrelated = Track(b, kT0 + minutes(1));  // queued
  const rt::RequestId other_model = Track(a2, kT0 + minutes(1), Options().On(exl3));
  const rt::RequestId foreign = Track(a2, kT0 + minutes(1), Options().In("k2"));

  ASSERT_EQ(ledger.Close(index, "k1", handle, kT0 + minutes(2)).size(), 1U);

  // The running turn completes normally, but publishes nothing.
  const rt::Retirement late = Retire(running, a2, reply, kT0 + minutes(3));
  EXPECT_TRUE(late.withheld);
  EXPECT_FALSE(late.entry);
  // The queued retry stays withheld through its admission: no handle, no
  // publication, no resurrection of the closed lineage.
  const rt::Admission admitted = Admit(retry, kT0 + minutes(3));
  EXPECT_FALSE(admitted.handle);
  EXPECT_EQ(admitted.lookup.reason, MissReason::kReleased);
  EXPECT_TRUE(Retire(retry, a2, reply, kT0 + minutes(4)).withheld);
  EXPECT_EQ(Continuations(), 0U);

  // Requests the close did not cover publish: another conversation, the same
  // tokens on another model or in another scope.
  for (const rt::RequestId id : {unrelated, other_model, foreign}) {
    EXPECT_TRUE(Admit(id, kT0 + minutes(4)).handle.has_value());
  }
  EXPECT_TRUE(Retire(unrelated, b, reply, kT0 + minutes(5)).entry);
  EXPECT_TRUE(Retire(other_model, a2, reply, kT0 + minutes(5)).entry);
  EXPECT_TRUE(Retire(foreign, a2, reply, kT0 + minutes(5)).entry);
  EXPECT_EQ(ledger.size(), 0U);

  // A request arriving after the close starts a new branch with a new handle.
  const rt::RequestId fresh = Track(a2, kT0 + minutes(6));
  const rt::Admission restarted = Admit(fresh, kT0 + minutes(6));
  ASSERT_TRUE(restarted.handle.has_value());
  EXPECT_NE(restarted.handle, handle);
  EXPECT_TRUE(Retire(fresh, a2, reply, kT0 + minutes(7)).entry);
}

// A close while a lineage's first turn is in flight, so nothing is published
// yet: a retry of that turn, or a next turn, queued before the close must not
// start a new branch of the closed conversation.
TEST_F(ReleaseLedgerTest, CloseWithholdsQueuedRetriesOfAnUnpublishedFirstTurn) {
  const rt::RequestId running = Track(a, kT0);
  const std::string handle = Admit(running, kT0).handle.value_or("");
  ASSERT_FALSE(handle.empty());
  const rt::RequestId retry = Track(a, kT0);                            // queued
  const rt::RequestId next = Track(a2, kT0);                            // queued
  const rt::RequestId other_model = Track(a, kT0, Options().On(exl3));  // not the same input
  const rt::RequestId sibling = Track(b, kT0);                          // shares only S

  EXPECT_TRUE(ledger.Close(index, "k1", handle, kT0 + minutes(1)).empty());

  EXPECT_TRUE(Retire(running, a, reply, kT0 + minutes(2)).withheld);
  for (const rt::RequestId id : {retry, next}) {
    EXPECT_FALSE(Admit(id, kT0 + minutes(2)).handle);
  }
  EXPECT_TRUE(Retire(retry, a, reply, kT0 + minutes(3)).withheld);
  EXPECT_TRUE(Retire(next, a2, reply, kT0 + minutes(3)).withheld);
  for (const rt::RequestId id : {other_model, sibling}) {
    EXPECT_TRUE(Admit(id, kT0 + minutes(2)).handle.has_value());
  }
  EXPECT_TRUE(Retire(other_model, a, reply, kT0 + minutes(3)).entry);
  EXPECT_TRUE(Retire(sibling, b, reply, kT0 + minutes(3)).entry);
  EXPECT_EQ(Continuations(), 2U);
}

// A repeated close while the original holder still runs: a fresh identical
// request arriving between the closes is a new conversation, not covered.
TEST_F(ReleaseLedgerTest, RepeatedCloseDoesNotCoverRequestsArrivingAfterTheFirst) {
  const rt::RequestId original = Track(a, kT0);
  const std::string handle = Admit(original, kT0).handle.value_or("");
  ASSERT_FALSE(handle.empty());
  EXPECT_TRUE(ledger.Close(index, "k1", handle, kT0 + minutes(1)).empty());
  const rt::RequestId fresh = Track(a, kT0 + minutes(2));
  EXPECT_TRUE(ledger.Close(index, "k1", handle, kT0 + minutes(3)).empty());  // idempotent

  EXPECT_TRUE(Retire(original, a, reply, kT0 + minutes(4)).withheld);
  EXPECT_TRUE(Admit(fresh, kT0 + minutes(4)).handle.has_value());
  const rt::Retirement retired = Retire(fresh, a, reply, kT0 + minutes(5));
  EXPECT_FALSE(retired.withheld);
  EXPECT_TRUE(retired.entry);
}

// An expired entry suppresses nothing, whether or not maintenance swept it
// before the close; the close still ends it as expired.
TEST_F(ReleaseLedgerTest, ExpiredEntriesSuppressNothingWhateverTheSweepOrder) {
  index = *rt::RetentionIndex::Create({.continuation_idle = hours(1)});
  const std::string handle_a = Turn(a, reply, kT0);
  const std::string handle_b = Turn(b, reply, kT0);
  const Time late = kT0 + hours(3);
  const auto b2 = Cat(Cat(b, reply), Seq(41'000, 3));
  const rt::RequestId queued_a = Track(a2, late);
  const rt::RequestId queued_b = Track(b2, late);

  // Close before the sweep: A's entry ends as expired.
  const auto ended = ledger.Close(index, "k1", handle_a, late);
  ASSERT_EQ(ended.size(), 1U);
  EXPECT_EQ(ended[0].reason, MissReason::kExpired);
  // Sweep before the close: nothing left to end.
  EXPECT_EQ(index.Sweep(late).size(), 1U);
  EXPECT_TRUE(ledger.Close(index, "k1", handle_b, late).empty());

  for (const auto& [id, prompt] : {std::pair(queued_a, a2), std::pair(queued_b, b2)}) {
    EXPECT_TRUE(Admit(id, late).handle.has_value());
    const rt::Retirement retired = Retire(id, prompt, reply, late + minutes(1));
    EXPECT_FALSE(retired.withheld);
    EXPECT_TRUE(retired.entry);
  }
}

// Only requests that were issued the handle are holders: a no-retain request
// continuing the lineage (a ticket, no handle) covers nothing at a close.
TEST_F(ReleaseLedgerTest, OnlyRequestsIssuedTheHandleAreHolders) {
  const rt::RequestId first = Track(a, kT0);
  const std::string handle = Admit(first, kT0).handle.value_or("");
  const rt::EntryId entry = Retire(first, a, reply, kT0).entry.value_or(0);
  const rt::RequestId aux = Track(a2, kT0 + minutes(1), Options().As(RetainMode::kNoRetain));
  const rt::Admission admitted = Admit(aux, kT0 + minutes(1));
  ASSERT_TRUE(admitted.lookup.hit.has_value());
  ASSERT_TRUE(Hit(admitted.lookup).continues);
  ASSERT_FALSE(admitted.handle);
  ASSERT_TRUE(index.End(entry, MissReason::kEvicted).has_value());  // capacity, say
  const auto a3 = Cat(Cat(a2, reply), Seq(42'000, 3));
  const rt::RequestId queued = Track(a3, kT0 + minutes(2));

  EXPECT_TRUE(ledger.Close(index, "k1", handle, kT0 + minutes(3)).empty());
  EXPECT_TRUE(Admit(queued, kT0 + minutes(4)).handle.has_value());
  EXPECT_FALSE(Retire(queued, a3, reply, kT0 + minutes(5)).withheld);
}

TEST_F(ReleaseLedgerTest, UnknownForeignOrMalformedClosesAreIdenticalNoOps) {
  const std::string handle = Turn(a, reply, kT0);
  const rt::RequestId running = Track(a2, kT0 + minutes(1));
  Admit(running, kT0 + minutes(1));

  // A handle another process (another key) issued for a lineage here.
  rt::ReleaseLedger other = *rt::ReleaseLedger::Create();
  const rt::RequestId stranger = other
                                     .Enqueue(index,
                                              {.domain = fp16,
                                               .scope = "k1",
                                               .tokens = a2,
                                               .affinity = std::nullopt,
                                               .mode = RetainMode::kRetain,
                                               .context_compacted = false},
                                              kT0)
                                     .id;
  const std::string other_handle = other.Admit(index, stranger, kT0)->handle.value_or("");
  std::string upper = handle;
  std::ranges::transform(upper, upper.begin(), [](char ch) {
    return static_cast<char>(ch >= 'a' && ch <= 'f' ? ch - 'a' + 'A' : ch);
  });
  std::string tampered = handle;
  tampered[47] = tampered[47] == '0' ? '1' : '0';  // the masked lineage
  std::string forged_tag = handle;
  forged_tag[0] = forged_tag[0] == '0' ? '1' : '0';
  const std::vector<std::string> cases = {
      "",       "zz",       handle.substr(0, 46), handle + "00",       upper,
      tampered, forged_tag, other_handle,         std::string(48, '0')};
  for (const std::string& bad : cases) {
    EXPECT_TRUE(ledger.Close(index, "k1", bad, kT0 + minutes(2)).empty()) << bad;
  }
  EXPECT_TRUE(ledger.Close(index, "k2", handle, kT0 + minutes(2)).empty());  // foreign scope
  EXPECT_EQ(Continuations(), 1U);

  const rt::Retirement retired = Retire(running, a2, reply, kT0 + minutes(3));
  EXPECT_FALSE(retired.withheld);
  EXPECT_TRUE(retired.entry);
}

// Concurrent successors of one entry (a retry or a fork), then a close of
// the handle both received.
TEST_F(ReleaseLedgerTest, CloseReleasesEveryBranchOfTheLineage) {
  const std::string handle = Turn(a, reply, kT0);
  const rt::RequestId first = Track(a2, kT0 + minutes(1));
  const rt::RequestId second = Track(a2, kT0 + minutes(1));
  EXPECT_EQ(Admit(first, kT0 + minutes(1)).handle, handle);
  EXPECT_EQ(Admit(second, kT0 + minutes(1)).handle, handle);
  const rt::EntryId winner = Retire(first, a2, Seq(91'000, 5), kT0 + minutes(2)).entry.value_or(0);
  const rt::EntryId racer = Retire(second, a2, Seq(92'000, 5), kT0 + minutes(2)).entry.value_or(0);
  ASSERT_NE(index.Get(winner), nullptr);
  ASSERT_NE(index.Get(racer), nullptr);
  EXPECT_NE(index.Get(winner)->branch, index.Get(racer)->branch);
  EXPECT_EQ(Continuations(), 3U);

  EXPECT_EQ(ledger.Close(index, "k1", handle, kT0 + minutes(3)).size(), 3U);
  EXPECT_EQ(Continuations(), 0U);
}

// Compaction matching several entries by affinity; compaction while a
// matching earlier request is admitted or queued with no published entry.
TEST_F(ReleaseLedgerTest, CompactionReleasesByAffinityAndWithholdsEarlierRequests) {
  const rt::Affinity session = ledger.HashAffinity("session-1", std::nullopt);
  const rt::Affinity subagent = ledger.HashAffinity("session-1", "agent-7");
  Turn(a, reply, kT0, Options().With(session));
  Turn(c, reply, kT0, Options().With(session));
  Turn(b, reply, kT0, Options().With(subagent));
  Turn(b, reply, kT0, Options().In("k2").With(session));

  const rt::RequestId admitted = Track(a2, kT0 + minutes(1), Options().With(session));
  Admit(admitted, kT0 + minutes(1));
  const auto d = Seq(60'000, 700);  // a new conversation, nothing published yet
  const rt::RequestId queued = Track(d, kT0 + minutes(1), Options().With(session));
  const rt::RequestId sub =
      Track(Cat(b, Seq(70'000, 9)), kT0 + minutes(1), Options().With(subagent));
  // A subagent's fork of A's context: another agent ID, so compaction keeps it.
  const auto fork_prompt = Cat(Cat(a, reply), Seq(71'000, 4));
  const rt::RequestId fork = Track(fork_prompt, kT0 + minutes(1), Options().With(subagent));

  // No match: a no-op that withholds nothing.
  const auto nothing =
      Enqueue(Seq(80'000, 600), kT0 + minutes(2),
              Options().With(ledger.HashAffinity("session-9", std::nullopt)).Compacted());
  EXPECT_TRUE(nothing.ended.empty());
  ledger.Drop(nothing.id);

  const auto compacted_prompt = Cat(s, Seq(61'000, 100));
  const auto signal =
      Enqueue(compacted_prompt, kT0 + minutes(2), Options().With(session).Compacted());
  ASSERT_EQ(signal.ended.size(), 2U);  // A and C, in this scope, without an agent
  for (const rt::EndedEntry& ended : signal.ended) EXPECT_EQ(ended.reason, MissReason::kReleased);
  EXPECT_EQ(Continuations(), 2U);  // the subagent's and the other scope's

  EXPECT_TRUE(Retire(admitted, a2, reply, kT0 + minutes(3)).withheld);
  EXPECT_FALSE(Admit(queued, kT0 + minutes(3)).handle);
  const rt::Retirement late = Retire(queued, d, reply, kT0 + minutes(4));
  EXPECT_TRUE(late.withheld);
  EXPECT_FALSE(late.entry);
  // The signalled request, the subagent and later arrivals may publish.
  EXPECT_TRUE(Admit(signal.id, kT0 + minutes(3)).handle);
  EXPECT_TRUE(Retire(signal.id, compacted_prompt, reply, kT0 + minutes(4)).entry);
  Admit(sub, kT0 + minutes(3));
  EXPECT_TRUE(Retire(sub, Cat(b, Seq(70'000, 9)), reply, kT0 + minutes(4)).entry);
  EXPECT_TRUE(Admit(fork, kT0 + minutes(3)).handle);
  EXPECT_TRUE(Retire(fork, fork_prompt, reply, kT0 + minutes(4)).entry);
  Turn(d, reply, kT0 + minutes(5), Options().With(session));
  EXPECT_EQ(Continuations(), 6U);
}

// Final-request flag, no-retain hint and auxiliary request class.
TEST_F(ReleaseLedgerTest, FinalAndNoRetainRequestsPublishNoContinuation) {
  const rt::RequestId first = Track(a, kT0);
  Admit(first, kT0);
  const rt::EntryId entry = Retire(first, a, reply, kT0).entry.value_or(0);
  ASSERT_NE(index.Get(entry), nullptr);

  // No-retain (and auxiliary): reuses without refreshing, withholds its own.
  const rt::RequestId aux = Track(a2, kT0 + minutes(5), Options().As(RetainMode::kNoRetain));
  const rt::Admission aux_admitted = Admit(aux, kT0 + minutes(5));
  ASSERT_TRUE(aux_admitted.lookup.hit.has_value());
  EXPECT_TRUE(Hit(aux_admitted.lookup).continues);
  EXPECT_FALSE(aux_admitted.handle);
  const rt::Retirement aux_retired = Retire(aux, a2, reply, kT0 + minutes(6));
  EXPECT_FALSE(aux_retired.entry);
  EXPECT_FALSE(aux_retired.withheld);
  EXPECT_TRUE(aux_retired.ended.empty());
  ASSERT_NE(index.Get(entry), nullptr);
  EXPECT_EQ(index.Get(entry)->last_refresh, kT0);

  // A new branch by a final request still creates its shared prefix.
  const rt::RequestId final_new = Track(b, kT0 + minutes(7), Options().As(RetainMode::kFinal));
  Admit(final_new, kT0 + minutes(7));
  EXPECT_TRUE(index
                  .PublishPrefix(*ledger.Ticket(final_new),
                                 {.tokens = s, .restore = {}, .state = 99}, kT0 + minutes(7))
                  .has_value());
  const rt::Retirement final_new_retired = Retire(final_new, b, reply, kT0 + minutes(8));
  EXPECT_FALSE(final_new_retired.entry);
  EXPECT_TRUE(final_new_retired.ended.empty());
  EXPECT_EQ(index.Stats().entries[0], 1U);

  // A final request continuing the branch releases its tip at retirement.
  const rt::RequestId last = Track(a2, kT0 + minutes(9), Options().As(RetainMode::kFinal));
  EXPECT_FALSE(Admit(last, kT0 + minutes(9)).handle);
  EXPECT_EQ(index.Get(entry)->last_refresh, kT0);
  const rt::Retirement final_retired = Retire(last, a2, reply, kT0 + minutes(10));
  EXPECT_FALSE(final_retired.entry);
  ASSERT_EQ(final_retired.ended.size(), 1U);
  EXPECT_EQ(final_retired.ended[0].id, entry);
  EXPECT_EQ(final_retired.ended[0].reason, MissReason::kReleased);
  EXPECT_EQ(Look(a2, kT0 + minutes(11)).reason, MissReason::kReleased);
}

// Closing an expired entry's lineage, before and after maintenance.
TEST_F(ReleaseLedgerTest, CloseAfterExpiryStillWithholdsInFlightRequests) {
  index = *rt::RetentionIndex::Create({.continuation_idle = hours(1)});
  const std::string handle = Turn(a, reply, kT0);
  const rt::RequestId running = Track(a2, kT0 + minutes(30));
  ASSERT_EQ(Admit(running, kT0 + minutes(30)).handle, handle);
  // Past the cap, not yet swept: ended as expired, not released.
  const auto ended = ledger.Close(index, "k1", handle, kT0 + minutes(150));
  ASSERT_EQ(ended.size(), 1U);
  EXPECT_EQ(ended[0].reason, MissReason::kExpired);
  EXPECT_TRUE(Retire(running, a2, reply, kT0 + minutes(151)).withheld);

  // Swept before the close: nothing left to end, the in-flight turn is still withheld.
  const std::string handle_b = Turn(b, reply, kT0 + hours(10));
  const auto b2 = Cat(Cat(b, reply), Seq(41'000, 3));
  const rt::RequestId running_b = Track(b2, kT0 + hours(10));
  ASSERT_EQ(Admit(running_b, kT0 + hours(10)).handle, handle_b);
  EXPECT_EQ(index.Sweep(kT0 + hours(12)).size(), 1U);
  EXPECT_TRUE(ledger.Close(index, "k1", handle_b, kT0 + hours(12)).empty());
  EXPECT_TRUE(Retire(running_b, b2, reply, kT0 + hours(12)).withheld);
  EXPECT_EQ(Continuations(), 0U);
}

TEST_F(ReleaseLedgerTest, RecordsEndAtRetirementOrDrop) {
  EXPECT_FALSE(ledger.Admit(index, 12'345, kT0).has_value());
  EXPECT_FALSE(ledger.Retire(index, 12'345, std::nullopt, kT0).has_value());
  ledger.Drop(12'345);

  const rt::RequestId queued = Track(a, kT0);
  EXPECT_EQ(ledger.Ticket(queued), nullptr);
  EXPECT_FALSE(ledger.Retire(index, queued, std::nullopt, kT0).has_value());  // not admitted
  EXPECT_EQ(ledger.size(), 0U);

  const rt::RequestId admitted = Track(a, kT0);
  Admit(admitted, kT0);
  EXPECT_NE(ledger.Ticket(admitted), nullptr);
  EXPECT_FALSE(ledger.Admit(index, admitted, kT0).has_value());  // once
  const rt::RequestId dropped = Track(b, kT0);
  EXPECT_EQ(ledger.size(), 2U);
  ledger.Drop(dropped);
  // A cancelled request with nothing confirmed publishes nothing.
  const auto cancelled = ledger.Retire(index, admitted, std::nullopt, kT0);
  ASSERT_TRUE(cancelled.has_value());
  EXPECT_FALSE(cancelled->entry);
  EXPECT_EQ(ledger.size(), 0U);
  EXPECT_EQ(Continuations(), 0U);
}

// M6 B2b: requests tracked from their arrival, before their inputs are
// rendered. A close that arrives while they wait covers exactly those whose
// rendered inputs reach what it released or found held (as if they had been
// rendered at the close), and no request that arrived after it.
TEST_F(ReleaseLedgerTest, ACloseCoversQueuedTurnsRenderedOnlyAtAdmission) {
  const std::string handle = Turn(a, reply, kT0);
  const rt::RequestId running = Track(a2, kT0 + minutes(1));
  ASSERT_EQ(Admit(running, kT0 + minutes(1)).handle, handle);
  // Queued, not yet rendered: the next turn, a retry of the running turn,
  // another conversation, the next turn on another model and in another scope.
  const rt::RequestId next = Arrive(kT0 + minutes(1));
  const rt::RequestId retry = Arrive(kT0 + minutes(1));
  const rt::RequestId unrelated = Arrive(kT0 + minutes(1));
  const rt::RequestId other_model = Arrive(kT0 + minutes(1));
  const rt::RequestId foreign = Arrive(kT0 + minutes(1), Options().In("k2"));
  EXPECT_FALSE(ledger.Admit(index, next, kT0 + minutes(1)).has_value());  // not rendered

  ASSERT_EQ(ledger.Close(index, "k1", handle, kT0 + minutes(2)).size(), 1U);
  EXPECT_EQ(Continuations(), 0U);
  const rt::RequestId after = Arrive(kT0 + minutes(3));  // a new conversation

  EXPECT_TRUE(Retire(running, a2, reply, kT0 + minutes(3)).withheld);
  const std::vector<std::int32_t> a3 = Cat(Cat(a2, reply), Seq(50'000, 10));
  Render(next, a3);   // reaches the released entry's input end
  Render(retry, a2);  // reaches the running holder's whole input
  for (const rt::RequestId id : {next, retry}) {
    const rt::Admission admitted = Admit(id, kT0 + minutes(4));
    EXPECT_FALSE(admitted.handle) << "a covered queued turn gets no handle";
    EXPECT_EQ(admitted.lookup.reason, MissReason::kReleased);
  }
  EXPECT_TRUE(Retire(next, a3, reply, kT0 + minutes(5)).withheld);
  EXPECT_TRUE(Retire(retry, a2, reply, kT0 + minutes(5)).withheld);
  EXPECT_EQ(Continuations(), 0U) << "nothing recreated the closed conversation";

  Render(unrelated, b);
  Render(other_model, a2, &exl3);
  Render(foreign, a2);
  Render(after, a2);
  for (const rt::RequestId id : {unrelated, other_model, foreign, after}) {
    EXPECT_TRUE(Admit(id, kT0 + minutes(4)).handle.has_value());
  }
  EXPECT_TRUE(Retire(unrelated, b, reply, kT0 + minutes(5)).entry);
  EXPECT_TRUE(Retire(other_model, a2, reply, kT0 + minutes(5)).entry);
  EXPECT_TRUE(Retire(foreign, a2, reply, kT0 + minutes(5)).entry);
  EXPECT_TRUE(Retire(after, a2, reply, kT0 + minutes(5)).entry);
  EXPECT_EQ(ledger.size(), 0U);
}

// A close while a lineage's first turn runs (nothing published): a retry
// queued before it, rendered only later, matches the holder's whole input.
TEST_F(ReleaseLedgerTest, ACloseOfAnUnpublishedTurnCoversItsUnrenderedRetry) {
  const rt::RequestId running = Track(a, kT0);
  const std::string handle = Admit(running, kT0).handle.value_or("");
  ASSERT_FALSE(handle.empty());
  const rt::RequestId retry = Arrive(kT0);
  const rt::RequestId sibling = Arrive(kT0);
  EXPECT_TRUE(ledger.Close(index, "k1", handle, kT0 + minutes(1)).empty());
  EXPECT_TRUE(Retire(running, a, reply, kT0 + minutes(2)).withheld);
  Render(retry, a);
  Render(sibling, b);  // shares only S
  EXPECT_FALSE(Admit(retry, kT0 + minutes(2)).handle);
  EXPECT_TRUE(Admit(sibling, kT0 + minutes(2)).handle.has_value());
  EXPECT_TRUE(Retire(retry, a, reply, kT0 + minutes(3)).withheld);
  EXPECT_TRUE(Retire(sibling, b, reply, kT0 + minutes(3)).entry);
}

// A compaction signal applies as its request arrives, before it is
// rendered: requests of its affinity already queued (rendered or not) are
// withheld, the signalled one and later arrivals are not.
TEST_F(ReleaseLedgerTest, ACompactionAppliesAtArrival) {
  const rt::Affinity session = ledger.HashAffinity("s1", std::nullopt);
  ASSERT_FALSE(Turn(a, reply, kT0, Options().With(session)).empty());
  const rt::RequestId earlier = Arrive(kT0 + minutes(1), Options().With(session));
  const rt::RequestId compacted = ledger
                                      .Arrive(index,
                                              rt::ArrivingRequest{.scope = "k1",
                                                                  .affinity = session,
                                                                  .mode = RetainMode::kRetain,
                                                                  .context_compacted = true},
                                              kT0 + minutes(1))
                                      .id;
  EXPECT_EQ(Continuations(), 0U) << "released as it arrived";
  const rt::RequestId later = Arrive(kT0 + minutes(1), Options().With(session));
  Render(earlier, a2);
  Render(compacted, c);
  Render(later, Cat(Cat(c, reply), Seq(60'000, 5)));
  EXPECT_FALSE(Admit(earlier, kT0 + minutes(2)).handle);
  EXPECT_TRUE(Admit(compacted, kT0 + minutes(2)).handle.has_value());
  EXPECT_TRUE(Retire(earlier, a2, reply, kT0 + minutes(3)).withheld);
  EXPECT_TRUE(Retire(compacted, c, reply, kT0 + minutes(3)).entry);
  EXPECT_TRUE(Admit(later, kT0 + minutes(4)).handle.has_value());
}

// A queued request that leaves before it is rendered ends its record; a
// rendering is once per request.
TEST_F(ReleaseLedgerTest, AnArrivalEndsWithItsDropAndRendersOnce) {
  const std::string handle = Turn(a, reply, kT0);
  const rt::RequestId left = Arrive(kT0);
  ASSERT_EQ(ledger.Close(index, "k1", handle, kT0 + minutes(1)).size(), 1U);
  EXPECT_EQ(ledger.size(), 1U);
  ledger.Drop(left);
  EXPECT_EQ(ledger.size(), 0U);
  EXPECT_FALSE(ledger.Render(left, fp16, a2).has_value());
  const rt::RequestId twice = Arrive(kT0 + minutes(2));
  Render(twice, b);
  EXPECT_FALSE(ledger.Render(twice, fp16, b).has_value());
  ledger.Drop(twice);
  EXPECT_EQ(ledger.size(), 0U);
}

}  // namespace
