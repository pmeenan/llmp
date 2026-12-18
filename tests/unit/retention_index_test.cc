// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The retention index on a fake clock (docs/retention-policy.md): identity,
// restore points, branches and the grace window, release, expiry, caps and
// miss reasons, including the host-only "Functional and adversarial cases".

#include "runtime/retention_index.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace {

namespace rt = llmp::runtime;
using rt::EntryClass;
using rt::MissReason;
using Time = rt::RetentionClock::time_point;
using std::chrono::hours;
using std::chrono::minutes;
using std::chrono::nanoseconds;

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

std::vector<std::int32_t> Head(const std::vector<std::int32_t>& a, std::size_t n) {
  return {a.begin(), a.begin() + static_cast<std::ptrdiff_t>(n)};
}

rt::RestorePoints Snapshots(std::vector<std::size_t> at) {
  return rt::RestorePoints{
      .rule = rt::RestorePoints::Rule::kSnapshots, .lowest_resume = 0, .snapshots = std::move(at)};
}

rt::RestorePoints Window(std::size_t lowest_resume) {
  return rt::RestorePoints{.rule = rt::RestorePoints::Rule::kAnyPosition,
                           .lowest_resume = lowest_resume,
                           .snapshots = {}};
}

rt::Publication Pub(std::span<const std::int32_t> tokens, rt::StateHandle state = 0,
                    rt::RestorePoints restore = {}) {
  return rt::Publication{.tokens = tokens, .restore = std::move(restore), .state = state};
}

// A lookup's hit, after its ASSERT_TRUE(lookup.hit.has_value()).
rt::RetentionHit Hit(const rt::RetentionLookup& lookup) {
  EXPECT_TRUE(lookup.hit.has_value());
  return lookup.hit.value_or(rt::RetentionHit{});
}

class RetentionIndexTest : public ::testing::Test {
 protected:
  rt::RetentionLookup Look(const std::vector<std::int32_t>& tokens, Time now,
                           std::string_view scope = "k1", bool refreshes = true,
                           const rt::PrefixDomain* domain = nullptr) {
    return index.Lookup(rt::RetentionQuery{.domain = domain != nullptr ? *domain : fp16,
                                           .scope = scope,
                                           .tokens = tokens,
                                           .refreshes_continuation = refreshes},
                        now);
  }

  rt::EntryId Continue(const rt::RetentionLookup& lookup, const std::vector<std::int32_t>& tokens,
                       Time now, rt::RestorePoints restore = {},
                       std::optional<rt::Affinity> affinity = std::nullopt,
                       std::size_t input_end = 0) {  // 0: the whole of `tokens`
    auto published =
        index.PublishContinuation(lookup.ticket, Pub(tokens, ++state, std::move(restore)),
                                  input_end == 0 ? tokens.size() : input_end, affinity, now);
    EXPECT_TRUE(published.has_value()) << (published ? "" : published.error());
    return published ? published->entry : 0;
  }

  rt::EntryId Prefix(const rt::RetentionLookup& lookup, const std::vector<std::int32_t>& tokens,
                     Time now) {
    auto published = index.PublishPrefix(lookup.ticket, Pub(tokens, ++state), now);
    EXPECT_TRUE(published.has_value()) << (published ? "" : published.error());
    return published ? published->entry : 0;
  }

  // A close or compaction release, as ReleaseLedger ends it.
  std::vector<rt::EndedEntry> Release(const std::vector<rt::EntryId>& ids) {
    std::vector<rt::EndedEntry> out;
    out.reserve(ids.size());
    for (rt::EntryId id : ids) {
      const auto ended = index.End(id, MissReason::kReleased);
      EXPECT_TRUE(ended.has_value());
      if (ended) out.push_back(*ended);
    }
    return out;
  }

  const rt::RetainedEntry& Entry(rt::EntryId id) {
    const rt::RetainedEntry* entry = index.Get(id);
    EXPECT_NE(entry, nullptr);
    return *entry;
  }

  rt::RetentionIndex index = *rt::RetentionIndex::Create({});
  rt::PrefixDomain fp16{.artifact_id = "qwen2-fp16", .plan_id = "plan-1", .conditioning = {}};
  rt::PrefixDomain exl3{.artifact_id = "qwen2-exl3-4.0", .plan_id = "plan-1", .conditioning = {}};
  rt::StateHandle state = 0;
  // A 512-token system prompt S, and three conversations' first turns.
  std::vector<std::int32_t> s = Seq(1, 512);
  std::vector<std::int32_t> a = Cat(s, Seq(10'000, 300));
  std::vector<std::int32_t> b = Cat(s, Seq(20'000, 300));
  std::vector<std::int32_t> c = Cat(s, Seq(30'000, 300));
};

TEST(RetentionBoundsTest, DefaultsArePinnedValuesAndValidated) {
  const rt::RetentionBounds bounds;
  EXPECT_EQ(bounds.continuation_idle, hours(168));
  EXPECT_EQ(bounds.prefix_idle, hours(168));
  EXPECT_EQ(bounds.prefix_entries, 256U);
  EXPECT_EQ(bounds.continuation_entries, 1024U);
  EXPECT_EQ(bounds.continuation_entries_per_scope, 256U);
  EXPECT_EQ(bounds.min_prefix_tokens, 256U);
  EXPECT_TRUE(rt::RetentionIndex::Create(bounds).has_value());

  const auto refused = [](auto change) {
    rt::RetentionBounds b;
    change(b);
    return !rt::RetentionIndex::Create(b).has_value();
  };
  EXPECT_TRUE(refused([](auto& b) { b.continuation_idle = {}; }));
  EXPECT_TRUE(refused([](auto& b) { b.prefix_idle = hours(8761); }));
  EXPECT_TRUE(refused([](auto& b) { b.prefix_entries = 0; }));
  EXPECT_TRUE(refused([](auto& b) { b.continuation_entries = 0; }));
  EXPECT_TRUE(refused([](auto& b) { b.continuation_entries_per_scope = 1025; }));
  EXPECT_TRUE(refused([](auto& b) { b.min_prefix_tokens = 0; }));
  EXPECT_FALSE(refused([](auto& b) { b.prefix_idle = hours(8760); }));
}

TEST(RestorePointsTest, ResumeOnlyAtDeclaredPositions) {
  const rt::RestorePoints full;
  EXPECT_EQ(full.Resume(0), std::nullopt);
  EXPECT_EQ(full.Resume(77), 77U);
  // Sliding window: positions below 300 lack part of their window.
  const rt::RestorePoints window = Window(300);
  EXPECT_EQ(window.Resume(299), std::nullopt);
  EXPECT_EQ(window.Resume(450), 450U);
  // Recurrent or hybrid: only recorded snapshots.
  const rt::RestorePoints hybrid = Snapshots({64, 130, 200});
  EXPECT_EQ(hybrid.Resume(63), std::nullopt);
  EXPECT_EQ(hybrid.Resume(150), 130U);
  EXPECT_EQ(hybrid.Resume(5000), 200U);
}

TEST(SharedPrefixEndsTest, RoundsDownToResumableWholeBlocks) {
  const std::vector<std::size_t> breakpoints{300, 700, 1200, 0, 500, 600, 650};
  // Inside the segment, at most four: 300, 700, 500, 600 (1200 lies outside,
  // 650 is a fifth). A boundary inside a block rounds down to it.
  EXPECT_EQ(rt::SharedPrefixEnds(1000, breakpoints, 5000, {}, 256, 256),
            (std::vector<std::size_t>{256, 512, 768}));
  // Only boundaries the request covered (a cancelled prefill stops short of
  // the segment's end), never below L_prefix.
  EXPECT_TRUE(rt::SharedPrefixEnds(1000, {}, 600, {}, 256, 256).empty());
  EXPECT_EQ(rt::SharedPrefixEnds(1000, std::vector<std::size_t>{300}, 600, {}, 256, 256),
            (std::vector<std::size_t>{256}));
  EXPECT_TRUE(rt::SharedPrefixEnds(255, {}, 5000, {}, 1, 256).empty());
  EXPECT_EQ(rt::SharedPrefixEnds(300, {}, 5000, {}, 1, 256), (std::vector<std::size_t>{300}));
  // Snapshot representations: the largest whole-block snapshot below.
  EXPECT_EQ(rt::SharedPrefixEnds(700, std::vector<std::size_t>{300}, 5000,
                                 Snapshots({256, 300, 512, 700}), 256, 256),
            (std::vector<std::size_t>{256, 512}));
  // A window whose first resumable position lies past the boundary: none.
  EXPECT_TRUE(rt::SharedPrefixEnds(512, {}, 5000, Window(600), 256, 256).empty());
}

TEST_F(RetentionIndexTest, PublicationsAreValidated) {
  auto lookup = Look(a, kT0);
  const auto bad = [&](std::span<const std::int32_t> tokens, const rt::RestorePoints& restore) {
    return !index
                .PublishContinuation(lookup.ticket, Pub(tokens, 0, restore), tokens.size(),
                                     std::nullopt, kT0)
                .has_value();
  };
  EXPECT_TRUE(bad({}, {}));
  EXPECT_TRUE(bad(a, Window(a.size() + 1)));
  EXPECT_TRUE(bad(a, Snapshots({})));
  EXPECT_TRUE(bad(a, Snapshots({0, 64})));
  EXPECT_TRUE(bad(a, Snapshots({128, 64})));
  EXPECT_TRUE(bad(a, Snapshots({64, a.size() + 1})));
  EXPECT_FALSE(index.PublishContinuation({}, Pub(a), a.size(), std::nullopt, kT0).error().empty());
  // Shared prefixes: at least L_prefix, and resumable at their end.
  EXPECT_FALSE(index.PublishPrefix(lookup.ticket, Pub(Head(s, 255)), kT0).has_value());
  EXPECT_FALSE(index.PublishPrefix(lookup.ticket, Pub(s, 0, Snapshots({256})), kT0).has_value());
  EXPECT_EQ(index.Stats().entries, (std::array<std::size_t, 2>{0, 0}));
}

// Conversations S+A and S+B on one model; B's first request.
TEST_F(RetentionIndexTest, NewConversationReusesSharedPrefixOnly) {
  auto first = Look(a, kT0);
  EXPECT_FALSE(first.hit);
  EXPECT_EQ(first.reason, MissReason::kNone);
  const rt::EntryId prefix = Prefix(first, s, kT0);
  const rt::EntryId conversation = Continue(first, a, kT0);

  auto second = Look(b, kT0 + minutes(5));
  ASSERT_TRUE(second.hit.has_value());
  EXPECT_EQ(Hit(second).entry, prefix);
  EXPECT_EQ(Hit(second).entry_class, EntryClass::kPrefix);
  EXPECT_EQ(Hit(second).reuse, s.size());  // none of A's divergent suffix
  EXPECT_FALSE(Hit(second).continues);
  EXPECT_FALSE(second.ticket.continued);
  EXPECT_NE(second.ticket.lineage, first.ticket.lineage);
  EXPECT_EQ(second.reason, MissReason::kNone);
  EXPECT_EQ(Entry(prefix).last_refresh, kT0 + minutes(5));
  EXPECT_EQ(Entry(conversation).last_refresh, kT0);  // neither refreshed
  EXPECT_TRUE(Entry(conversation).tip);              // nor superseded
}

// Another caller scope sends S+B after S+A (owner, 2026-11-13).
TEST_F(RetentionIndexTest, SharedPrefixCrossesScopesContinuationsDoNot) {
  auto first = Look(a, kT0);
  const rt::EntryId prefix = Prefix(first, s, kT0);
  Continue(first, a, kT0);

  auto other = Look(Cat(a, Seq(50'000, 20)), kT0 + hours(1), "k2");
  ASSERT_TRUE(other.hit.has_value());
  EXPECT_EQ(Hit(other).entry, prefix);
  EXPECT_EQ(Hit(other).reuse, s.size());
  EXPECT_EQ(other.reason, MissReason::kNone);  // a scope mismatch is an ordinary miss
  EXPECT_EQ(Entry(prefix).last_refresh, kT0 + hours(1));
  EXPECT_EQ(Entry(prefix).scope, "");
}

TEST_F(RetentionIndexTest, ContinuationContinuesThenSupersedes) {
  auto turn1 = Look(a, kT0);
  const rt::EntryId e1 = Continue(turn1, a, kT0);
  const auto prompt2 = Cat(a, Seq(40'000, 50));
  auto turn2 = Look(prompt2, kT0 + minutes(1));
  ASSERT_TRUE(turn2.hit.has_value());
  EXPECT_EQ(Hit(turn2).entry, e1);
  EXPECT_EQ(Hit(turn2).reuse, a.size());
  EXPECT_TRUE(Hit(turn2).continues);
  EXPECT_EQ(turn2.ticket.lineage, turn1.ticket.lineage);
  EXPECT_EQ(turn2.ticket.continued, e1);
  EXPECT_EQ(Entry(e1).last_refresh, kT0 + minutes(1));

  const rt::EntryId e2 = Continue(turn2, Cat(prompt2, Seq(41'000, 7)), kT0 + minutes(2));
  EXPECT_FALSE(Entry(e1).tip);
  EXPECT_EQ(Entry(e1).grace_turns, 2);
  EXPECT_TRUE(Entry(e2).tip);
  EXPECT_EQ(Entry(e2).branch, Entry(e1).branch);
  EXPECT_EQ(Entry(e2).lineage, Entry(e1).lineage);
  // A continuing request creates no shared prefix.
  EXPECT_FALSE(index.PublishPrefix(turn2.ticket, Pub(s), kT0).has_value());
}

// Reuse always leaves the final prompt token to compute.
TEST_F(RetentionIndexTest, ReuseLeavesTheFinalPromptToken) {
  auto turn1 = Look(a, kT0);
  const rt::EntryId e1 = Continue(turn1, a, kT0);
  auto retry = Look(a, kT0 + minutes(1));
  ASSERT_TRUE(retry.hit.has_value());
  EXPECT_EQ(Hit(retry).entry, e1);
  EXPECT_EQ(Hit(retry).reuse, a.size() - 1);
  EXPECT_FALSE(Hit(retry).continues);
  EXPECT_EQ(Entry(e1).last_refresh, kT0);
  EXPECT_FALSE(Look({7}, kT0).hit);
  EXPECT_FALSE(Look({}, kT0).hit);
}

// The two-turn grace window keeps superseded ancestors ahead of active tips'
// demotion only for two later turns along the superseding branch.
TEST_F(RetentionIndexTest, GraceWindowCountsTurnsAlongTheBranch) {
  std::vector<std::int32_t> prompt = a;
  auto lookup = Look(prompt, kT0);
  std::vector<rt::EntryId> chain{Continue(lookup, prompt, kT0)};
  for (int turn = 1; turn <= 3; ++turn) {
    prompt = Cat(prompt, Seq(100'000 * (turn + 1), 40));
    lookup = Look(prompt, kT0 + minutes(turn));
    ASSERT_TRUE(lookup.hit.has_value());
    ASSERT_TRUE(Hit(lookup).continues);
    chain.push_back(Continue(lookup, prompt, kT0 + minutes(turn)));
  }
  EXPECT_EQ(Entry(chain[0]).grace_turns, 0);
  EXPECT_EQ(Entry(chain[1]).grace_turns, 1);
  EXPECT_EQ(Entry(chain[2]).grace_turns, 2);
  EXPECT_TRUE(Entry(chain[3]).tip);

  // A fork from a superseded ancestor's end continues it on a new branch and
  // does not count against the ancestors' grace.
  auto fork = Look(Cat(Entry(chain[1]).tokens, Seq(900'000, 30)), kT0 + minutes(10));
  ASSERT_TRUE(fork.hit.has_value());
  EXPECT_EQ(Hit(fork).entry, chain[1]);
  EXPECT_TRUE(Hit(fork).continues);
  EXPECT_EQ(Entry(chain[1]).last_refresh, kT0 + minutes(10));
  const rt::EntryId forked =
      Continue(fork, Cat(Entry(chain[1]).tokens, Seq(900'000, 31)), kT0 + minutes(10));
  EXPECT_NE(Entry(forked).branch, Entry(chain[1]).branch);
  EXPECT_EQ(Entry(forked).lineage, Entry(chain[1]).lineage);
  EXPECT_EQ(Entry(chain[1]).grace_turns, 1);
  EXPECT_FALSE(Entry(chain[1]).tip);

  // Only the ancestor two turns back is past grace, however recently
  // refreshed.
  auto refresh = Look(Cat(Entry(chain[0]).tokens, Seq(700'000, 5)), kT0 + minutes(30));
  EXPECT_EQ(Hit(refresh).entry, chain[0]);
  EXPECT_TRUE(rt::PastGrace(Entry(chain[0])));
  for (std::size_t i = 1; i < chain.size(); ++i) EXPECT_FALSE(rt::PastGrace(Entry(chain[i])));
  EXPECT_FALSE(rt::PastGrace(Entry(forked)));
}

// The victim order across both classes (M6 R6): past its idle cap first,
// then a superseded continuation past its grace however recently
// refreshed, then the least recently refreshed; it never ends anything.
TEST_F(RetentionIndexTest, VictimsComeExpiredThenPastGraceThenLeastRecent) {
  index = *rt::RetentionIndex::Create({.continuation_idle = hours(5), .prefix_idle = hours(1)});
  auto la = Look(a, kT0);
  const rt::EntryId prefix = Prefix(la, s, kT0);  // expires at 1 h
  std::vector<std::int32_t> prompt = a;
  std::vector<rt::EntryId> chain{Continue(la, prompt, kT0)};
  for (int turn = 1; turn <= 3; ++turn) {
    prompt = Cat(prompt, Seq(100'000 * (turn + 1), 40));
    auto lookup = Look(prompt, kT0 + minutes(turn));
    ASSERT_TRUE(Hit(lookup).continues);
    chain.push_back(Continue(lookup, prompt, kT0 + minutes(turn)));
  }
  // A new conversation in another scope refreshes the shared prefix at 5 min.
  const rt::EntryId eb = Continue(Look(b, kT0 + minutes(5), "k2"), b, kT0 + minutes(5));
  // The past-grace ancestor refreshed last of all still goes before the rest.
  auto refresh = Look(Cat(Entry(chain[0]).tokens, Seq(700'000, 5)), kT0 + minutes(30));
  ASSERT_EQ(Hit(refresh).entry, chain[0]);
  ASSERT_TRUE(rt::PastGrace(Entry(chain[0])));
  EXPECT_EQ(index.Victims(kT0 + hours(2)),
            (std::vector<rt::EntryId>{prefix, chain[0], chain[1], chain[2], chain[3], eb}));
  // Within its idle cap the prefix ranks by its refresh time.
  EXPECT_EQ(index.Victims(kT0 + minutes(40)),
            (std::vector<rt::EntryId>{chain[0], chain[1], chain[2], chain[3], prefix, eb}));
  EXPECT_EQ(index.Stats().entries[0] + index.Stats().entries[1], 6U);  // nothing ended
}

// Concurrent successors of one entry, then close of the handle both received.
TEST_F(RetentionIndexTest, RacingSuccessorsBranchAndCloseReleasesBoth) {
  const rt::EntryId parent = Continue(Look(a, kT0), a, kT0);
  const auto prompt = Cat(a, Seq(60'000, 10));
  auto first = Look(prompt, kT0 + minutes(1));
  auto second = Look(prompt, kT0 + minutes(1));
  ASSERT_EQ(first.ticket.continued, parent);
  ASSERT_EQ(second.ticket.continued, parent);
  const rt::EntryId winner = Continue(first, Cat(prompt, {1}), kT0 + minutes(2));
  const rt::EntryId racer = Continue(second, Cat(prompt, {2}), kT0 + minutes(2));
  EXPECT_EQ(Entry(winner).branch, Entry(parent).branch);
  EXPECT_NE(Entry(racer).branch, Entry(parent).branch);
  EXPECT_EQ(Entry(racer).lineage, Entry(parent).lineage);
  EXPECT_TRUE(Entry(racer).tip);
  EXPECT_EQ(Entry(parent).grace_turns, 2);

  // An unknown or foreign close ends nothing; a repeated close is a no-op.
  EXPECT_TRUE(Release(index.LineageEntries("k2", first.ticket.lineage)).empty());
  EXPECT_TRUE(Release(index.LineageEntries("k1", 987'654)).empty());
  const auto released = Release(index.LineageEntries("k1", first.ticket.lineage));
  EXPECT_EQ(released.size(), 3U);
  for (const rt::EndedEntry& ended : released) EXPECT_EQ(ended.reason, MissReason::kReleased);
  EXPECT_TRUE(Release(index.LineageEntries("k1", first.ticket.lineage)).empty());
  EXPECT_EQ(index.Stats().entries[1], 0U);
}

// Close A, start S+C, then resume A.
TEST_F(RetentionIndexTest, ClosedConversationMissesWithReasonReleased) {
  auto la = Look(a, kT0);
  const rt::EntryId prefix = Prefix(la, s, kT0);
  Continue(la, a, kT0);
  auto lb = Look(b, kT0);
  const rt::EntryId eb = Continue(lb, b, kT0);
  ASSERT_EQ(Release(index.LineageEntries("k1", la.ticket.lineage)).size(), 1U);
  EXPECT_TRUE(Release(index.LineageEntries("k1", la.ticket.lineage)).empty());

  auto lc = Look(c, kT0 + minutes(1));
  ASSERT_TRUE(lc.hit.has_value());
  EXPECT_EQ(Hit(lc).entry, prefix);

  auto resume = Look(Cat(a, Seq(70'000, 9)), kT0 + minutes(2));
  ASSERT_TRUE(resume.hit.has_value());
  EXPECT_EQ(Hit(resume).entry, prefix);
  EXPECT_EQ(resume.reason, MissReason::kReleased);

  auto again = Look(Cat(b, Seq(71'000, 9)), kT0 + minutes(3));
  ASSERT_TRUE(again.hit.has_value());
  EXPECT_EQ(Hit(again).entry, eb);
  EXPECT_TRUE(Hit(again).continues);
  EXPECT_EQ(index.Stats().misses[static_cast<std::size_t>(MissReason::kReleased)], 1U);
}

// New conversations keep hitting S past A's idle cap (test-shortened caps).
TEST_F(RetentionIndexTest, IdleCapsExpirePerClass) {
  index = *rt::RetentionIndex::Create({.continuation_idle = hours(1), .prefix_idle = hours(2)});
  auto la = Look(a, kT0);
  const rt::EntryId prefix = Prefix(la, s, kT0);
  const rt::EntryId ea = Continue(la, a, kT0);
  // New conversations hit S every 30 minutes; at A's cap it is still
  // retained, and past it lookup misses even before maintenance runs.
  const auto other = [&](int i) {
    auto lookup = Look(Cat(s, Seq(80'000 + (i * 1000), 50)), kT0 + minutes(30 * i));
    ASSERT_TRUE(lookup.hit.has_value());
    EXPECT_EQ(Hit(lookup).entry, prefix);
  };
  other(1);
  other(2);
  auto at_cap = Look(Cat(a, Seq(90'000, 5)), kT0 + hours(1), "k1", false);
  ASSERT_TRUE(at_cap.hit.has_value());
  EXPECT_EQ(Hit(at_cap).entry, ea);
  auto late = Look(Cat(a, Seq(90'000, 5)), kT0 + hours(1) + nanoseconds(1));
  ASSERT_TRUE(late.hit.has_value());
  EXPECT_EQ(Hit(late).entry, prefix);
  EXPECT_EQ(late.reason, MissReason::kExpired);
  ASSERT_NE(index.Get(ea), nullptr);
  for (int i = 3; i <= 6; ++i) other(i);

  const auto swept = index.Sweep(kT0 + hours(3));
  ASSERT_EQ(swept.size(), 1U);
  EXPECT_EQ(swept[0].id, ea);
  EXPECT_EQ(swept[0].reason, MissReason::kExpired);
  EXPECT_NE(index.Get(prefix), nullptr);             // S was refreshed at 3 h
  EXPECT_TRUE(index.Sweep(kT0 + hours(5)).empty());  // exactly its cap
  EXPECT_EQ(index.Sweep(kT0 + hours(5) + nanoseconds(1)).size(), 1U);
  EXPECT_EQ(index.Get(prefix), nullptr);
}

// S expires while B, which reused S, is admitted; S is recreated at the next
// new-branch retirement that covers it.
TEST_F(RetentionIndexTest, ExpiredPrefixIsRecreatedByTheNextNewBranch) {
  index = *rt::RetentionIndex::Create({.prefix_idle = hours(1)});
  auto la = Look(a, kT0);
  const rt::EntryId first = Prefix(la, s, kT0);
  auto lb = Look(b, kT0 + minutes(10));  // B admitted, reusing S
  ASSERT_TRUE(lb.hit.has_value());
  ASSERT_TRUE(Hit(lb).entry == first);
  ASSERT_EQ(index.Sweep(kT0 + hours(2)).size(), 1U);
  // B's retirement is unaffected and recreates S.
  auto recreated = index.PublishPrefix(lb.ticket, Pub(s, 77), kT0 + hours(2));
  ASSERT_TRUE(recreated.has_value());
  EXPECT_TRUE(recreated->created);
  EXPECT_NE(recreated->entry, first);
  // Publishing S again only refreshes it; the new state is not adopted.
  auto lc = Look(c, kT0 + hours(3));
  auto again = index.PublishPrefix(lc.ticket, Pub(s, 78), kT0 + hours(3));
  ASSERT_TRUE(again.has_value());
  EXPECT_FALSE(again->created);
  EXPECT_EQ(again->entry, recreated->entry);
  EXPECT_EQ(Entry(again->entry).state, 77U);
  EXPECT_EQ(Entry(again->entry).last_refresh, kT0 + hours(3));
  // An equal prefix past its cap is replaced, not resurrected.
  auto ld = Look(Cat(s, Seq(5, 9)), kT0 + hours(5));
  auto replaced = index.PublishPrefix(ld.ticket, Pub(s, 79), kT0 + hours(5));
  ASSERT_TRUE(replaced.has_value());
  EXPECT_TRUE(replaced->created);
  ASSERT_EQ(replaced->ended.size(), 1U);
  EXPECT_EQ(replaced->ended[0].reason, MissReason::kExpired);
}

// A's continuation is evicted under capacity (or spill trouble) while S
// remains.
TEST_F(RetentionIndexTest, EndedContinuationReportsItsReason) {
  for (MissReason reason : {MissReason::kEvicted, MissReason::kSpillFull, MissReason::kWriteBudget,
                            MissReason::kIntegrityFailure}) {
    index = *rt::RetentionIndex::Create({});
    auto la = Look(a, kT0);
    const rt::EntryId prefix = Prefix(la, s, kT0);
    const rt::EntryId ea = Continue(la, a, kT0);
    const rt::EndedEntry ended = index.End(ea, reason).value_or(rt::EndedEntry{});
    EXPECT_EQ(ended.id, ea);
    EXPECT_EQ(ended.state, state);
    EXPECT_FALSE(index.End(ea, reason));
    auto resume = Look(Cat(a, Seq(91'000, 5)), kT0 + minutes(1));
    ASSERT_TRUE(resume.hit.has_value());
    EXPECT_EQ(Hit(resume).entry, prefix);
    EXPECT_EQ(Hit(resume).reuse, s.size());
    EXPECT_EQ(resume.reason, reason) << rt::MissReasonName(reason);
  }
}

// Edit an earlier A message.
TEST_F(RetentionIndexTest, EditStartsADifferentBranch) {
  auto turn1 = Look(a, kT0);
  const rt::EntryId e1 = Continue(turn1, a, kT0);
  const auto prompt2 = Cat(a, Seq(40'000, 50));
  auto turn2 = Look(prompt2, kT0 + minutes(1));
  const rt::EntryId e2 = Continue(turn2, prompt2, kT0 + minutes(1));
  const auto edited = Cat(Head(a, 600), Seq(42'000, 100));
  auto edit = Look(edited, kT0 + minutes(2));
  ASSERT_TRUE(edit.hit.has_value());
  EXPECT_EQ(Hit(edit).reuse, 600U);
  EXPECT_FALSE(Hit(edit).continues);
  EXPECT_FALSE(edit.ticket.continued);
  EXPECT_NE(edit.ticket.lineage, turn1.ticket.lineage);
  EXPECT_EQ(edit.reason, MissReason::kNone);
  const rt::EntryId e3 = Continue(edit, edited, kT0 + minutes(2));
  EXPECT_EQ(Entry(e2).last_refresh, kT0 + minutes(1));
  EXPECT_TRUE(Entry(e2).tip);
  EXPECT_EQ(Entry(e1).grace_turns, 2);
  EXPECT_NE(Entry(e3).branch, Entry(e2).branch);
}

// Different content before the same system text; changed plan or artifact;
// FP16 versus EXL3; other non-text input; another scope's continuation.
TEST_F(RetentionIndexTest, IdentityMismatchesNeverHit) {
  auto la = Look(a, kT0);
  Prefix(la, s, kT0);
  const rt::EntryId ea = Continue(la, a, kT0);
  EXPECT_FALSE(Look(Cat({99}, a), kT0).hit);
  EXPECT_FALSE(Look(a, kT0, "k1", true, &exl3).hit);
  rt::PrefixDomain replanned = fp16;
  replanned.plan_id = "plan-2";
  EXPECT_FALSE(Look(a, kT0, "k1", true, &replanned).hit);
  auto foreign = Look(Cat(a, {1}), kT0, "k2");
  ASSERT_TRUE(foreign.hit.has_value());
  EXPECT_NE(Hit(foreign).entry, ea);
  EXPECT_EQ(Hit(foreign).reuse, s.size());

  // Media inside the shared range breaks the match at its position, even
  // inside a partial block.
  rt::PrefixDomain media = fp16;
  media.conditioning = {{.position = 700, .digest = "image-1"}};
  auto lm = Look(Cat(a, {5}), kT0, "k1", true, &media);
  ASSERT_TRUE(lm.hit.has_value());
  EXPECT_EQ(Hit(lm).reuse, 700U);
  const rt::EntryId em = Continue(lm, Cat(a, {5}), kT0);
  EXPECT_EQ(Entry(em).conditioning.size(), 1U);
  media.conditioning[0].digest = "image-2";
  auto other_image = Look(Cat(a, {5, 6}), kT0, "k1", true, &media);
  ASSERT_TRUE(other_image.hit.has_value());
  EXPECT_EQ(Hit(other_image).reuse, 700U);  // never past the differing image

  // Invalidated for a plan change: the new plan's request says why.
  EXPECT_EQ(index.InvalidateArtifact("qwen2-fp16").size(), 3U);
  auto after = Look(Cat(a, {3}), kT0, "k1", true, &replanned);
  EXPECT_FALSE(after.hit);
  EXPECT_EQ(after.reason, MissReason::kIncompatibleIdentity);
  // Another artifact on the same text is not an identity change of this one.
  EXPECT_EQ(Look(Cat(a, {3}), kT0, "k1", true, &exl3).reason, MissReason::kNone);
}

// Final-request flag, no-retain hint, auxiliary request class.
TEST_F(RetentionIndexTest, FinalNoRetainAndAuxiliary) {
  auto la = Look(a, kT0);
  const rt::EntryId prefix = Prefix(la, s, kT0);
  const rt::EntryId ea = Continue(la, a, kT0);
  // No refresh of the continued entry; shared prefixes are still refreshed
  // by a request starting a branch.
  auto aux = Look(Cat(a, {1}), kT0 + minutes(1), "k1", false);
  ASSERT_TRUE(aux.hit.has_value());
  ASSERT_TRUE(Hit(aux).continues);
  EXPECT_EQ(Entry(ea).last_refresh, kT0);
  auto aux_new = Look(b, kT0 + minutes(2), "k1", false);
  ASSERT_TRUE(aux_new.hit.has_value());
  EXPECT_EQ(Entry(prefix).last_refresh, kT0 + minutes(2));

  // A final request continuing the active tip releases it, but never a
  // superseded ancestor or its superseding tip.
  auto final_turn = Look(Cat(a, {2}), kT0 + minutes(3), "k1", false);
  const rt::EndedEntry released =
      index.RetireFinal(final_turn.ticket, kT0 + minutes(4)).value_or(rt::EndedEntry{});
  EXPECT_EQ(released.id, ea);
  EXPECT_EQ(released.reason, MissReason::kReleased);
  EXPECT_FALSE(index.RetireFinal(final_turn.ticket, kT0 + minutes(4)));
  EXPECT_FALSE(index.RetireFinal(aux_new.ticket, kT0 + minutes(4)));

  auto lb = Look(b, kT0);
  const rt::EntryId b1 = Continue(lb, b, kT0);
  auto next = Look(Cat(b, {1}), kT0);
  auto stale = Look(Cat(b, {2}), kT0);
  const rt::EntryId b2 = Continue(next, Cat(b, {1}), kT0);
  EXPECT_FALSE(index.RetireFinal(stale.ticket, kT0));
  EXPECT_NE(index.Get(b1), nullptr);
  EXPECT_NE(index.Get(b2), nullptr);
}

// An entry chosen for a queued request is evicted before admission, or the
// entry an admitted request continued ends before it retires.
TEST_F(RetentionIndexTest, TicketsPinNothing) {
  const rt::EntryId ea = Continue(Look(a, kT0), a, kT0);
  auto queued = Look(Cat(a, {1}), kT0);
  ASSERT_EQ(queued.ticket.continued, ea);
  ASSERT_TRUE(index.End(ea, MissReason::kEvicted).has_value());
  auto admitted = Look(Cat(a, {1}), kT0 + minutes(1));
  EXPECT_FALSE(admitted.hit);
  EXPECT_EQ(admitted.reason, MissReason::kEvicted);
  // The earlier ticket's retirement starts a new branch in its lineage.
  const rt::EntryId next = Continue(queued, Cat(a, {1, 2}), kT0 + minutes(2));
  EXPECT_EQ(Entry(next).lineage, queued.ticket.lineage);
  EXPECT_TRUE(Entry(next).tip);
  EXPECT_EQ(Release(index.LineageEntries("k1", queued.ticket.lineage)).size(), 1U);
}

// Fake backend: sliding-window coverage, recurrent snapshot positions.
TEST_F(RetentionIndexTest, CoverageLimitsReuse) {
  auto lw = Look(a, kT0);
  const rt::EntryId window = Continue(lw, a, kT0, Window(300));
  auto short_match = Look(Cat(Head(a, 250), Seq(1'000'000, 40)), kT0);
  EXPECT_FALSE(short_match.hit);
  EXPECT_EQ(short_match.reason, MissReason::kInsufficientCoverage);
  auto long_match = Look(Cat(Head(a, 600), Seq(1'000'000, 40)), kT0);
  ASSERT_TRUE(long_match.hit.has_value());
  EXPECT_EQ(Hit(long_match).entry, window);
  EXPECT_EQ(Hit(long_match).reuse, 600U);

  const auto h = Seq(5'000'000, 812);
  const rt::EntryId hybrid = Continue(Look(h, kT0), h, kT0, Snapshots({256, 700, h.size()}));
  auto mid = Look(Cat(Head(h, 650), Seq(2'000'000, 40)), kT0);
  ASSERT_TRUE(mid.hit.has_value());
  EXPECT_EQ(Hit(mid).entry, hybrid);
  EXPECT_EQ(Hit(mid).reuse, 256U);
  EXPECT_EQ(mid.reason, MissReason::kInsufficientCoverage);
}

// Fake backend: an unaligned hybrid continuation forked by concurrent and
// sequential subagents (marked auxiliary and unmarked), parent resumption,
// a one-turn context edit.
TEST_F(RetentionIndexTest, HybridSubagentForksKeepTheParentSnapshot) {
  const auto parent_tokens = Cat(s, Seq(3'000'000, 489));  // 1,001: inside a block
  const rt::EntryId parent =
      Continue(Look(parent_tokens, kT0), parent_tokens, kT0, Snapshots({parent_tokens.size()}));
  const auto task = [&](int i) { return Cat(parent_tokens, Seq(4'000'000 + (i * 1000), 60)); };
  // Concurrent subagents: one marked auxiliary, two unmarked.
  auto aux = Look(task(0), kT0 + minutes(1), "k1", false);
  auto sub1 = Look(task(1), kT0 + minutes(1));
  auto sub2 = Look(task(2), kT0 + minutes(1));
  for (const auto* l : {&aux, &sub1, &sub2}) {
    ASSERT_TRUE(l->hit.has_value());
    EXPECT_EQ(Hit(*l).entry, parent);
    EXPECT_EQ(Hit(*l).reuse, parent_tokens.size());
  }
  const rt::EntryId s1 = Continue(sub1, task(1), kT0 + minutes(2), Snapshots({task(1).size()}));
  const rt::EntryId s2 = Continue(sub2, task(2), kT0 + minutes(3), Snapshots({task(2).size()}));
  EXPECT_FALSE(Entry(parent).tip);
  EXPECT_EQ(Entry(s1).branch, Entry(parent).branch);
  EXPECT_NE(Entry(s2).branch, Entry(parent).branch);
  // A sequential unmarked subagent and the returning parent still find the
  // exact snapshot, as does a one-turn edit of the parent's next message.
  for (int i = 3; i <= 5; ++i) {
    auto later = Look(task(i), kT0 + minutes(i * 2));
    ASSERT_TRUE(later.hit.has_value());
    EXPECT_EQ(Hit(later).entry, parent);
    EXPECT_EQ(Hit(later).reuse, parent_tokens.size());
    EXPECT_TRUE(Hit(later).continues);
  }
  EXPECT_EQ(Entry(parent).grace_turns, 2);
  EXPECT_EQ(Release(index.LineageEntries("k1", aux.ticket.lineage)).size(), 3U);
}

TEST_F(RetentionIndexTest, ReleaseByAffinityWithinScope) {
  const rt::Affinity session{.session = {1}, .agent = std::nullopt};
  const rt::Affinity agent{.session = {1}, .agent = rt::AffinityHash{9}};
  const rt::EntryId plain = Continue(Look(a, kT0), a, kT0, {}, session);
  const rt::EntryId plain2 = Continue(Look(c, kT0), c, kT0, {}, session);
  const rt::EntryId sub = Continue(Look(b, kT0), b, kT0, {}, agent);
  const rt::EntryId none = Continue(Look(Seq(5, 400), kT0), Seq(5, 400), kT0);
  EXPECT_TRUE(Release(index.AffinityEntries("k2", session)).empty());
  const auto released = Release(index.AffinityEntries("k1", session));
  ASSERT_EQ(released.size(), 2U);
  EXPECT_EQ(index.Get(plain), nullptr);
  EXPECT_EQ(index.Get(plain2), nullptr);
  EXPECT_NE(index.Get(sub), nullptr);  // an absent agent ID matches only absent
  EXPECT_NE(index.Get(none), nullptr);
  EXPECT_TRUE(Release(index.AffinityEntries("k1", session)).empty());
}

TEST_F(RetentionIndexTest, ScopeShareAndTotalCaps) {
  index = *rt::RetentionIndex::Create(
      {.prefix_entries = 2, .continuation_entries = 3, .continuation_entries_per_scope = 2});
  std::vector<rt::EntryId> ids;
  for (int i = 0; i < 3; ++i) {
    const auto tokens = Seq(i * 10'000, 100);
    auto published = index.PublishContinuation(Look(tokens, kT0 + minutes(i)).ticket, Pub(tokens),
                                               tokens.size(), std::nullopt, kT0 + minutes(i));
    ASSERT_TRUE(published.has_value());
    ids.push_back(published->entry);
    EXPECT_EQ(published->ended.size(), i == 2 ? 1U : 0U);
  }
  EXPECT_EQ(index.Get(ids[0]), nullptr);  // k1's share: its least recent went
  const auto other = Seq(900'000, 100);
  const auto in_k2 =
      index.PublishContinuation(Look(other, kT0 + minutes(5), "k2").ticket, Pub(other),
                                other.size(), std::nullopt, kT0 + minutes(5));
  ASSERT_TRUE(in_k2.has_value());
  EXPECT_TRUE(in_k2->ended.empty());
  const auto other2 = Seq(800'000, 100);
  const auto total =
      index.PublishContinuation(Look(other2, kT0 + minutes(6), "k2").ticket, Pub(other2),
                                other2.size(), std::nullopt, kT0 + minutes(6));
  ASSERT_TRUE(total.has_value());
  ASSERT_EQ(total->ended.size(), 1U);  // the total: the least recent anywhere
  EXPECT_EQ(total->ended[0].id, ids[1]);
  EXPECT_EQ(total->ended[0].reason, MissReason::kEvicted);
  EXPECT_EQ(index.Stats().entries[1], 3U);
}

// Ten times more distinct conversations than the entry caps, at 8K context.
TEST_F(RetentionIndexTest, TenTimesTheCapsStaysBounded) {
  const rt::RetentionBounds bounds;
  constexpr std::size_t kContext = 8192;
  const std::size_t conversations = 10 * bounds.continuation_entries;
  std::vector<rt::EntryId> last;
  for (std::size_t i = 0; i < conversations; ++i) {
    const std::string scope = "scope-" + std::to_string(i % 8);
    const auto tokens = Seq(static_cast<std::int32_t>(i * kContext), kContext);
    const Time now = kT0 + std::chrono::seconds(i);
    auto lookup = Look(tokens, now, scope);
    ASSERT_FALSE(lookup.hit);
    auto published =
        index.PublishContinuation(lookup.ticket, Pub(tokens), tokens.size(), std::nullopt, now);
    ASSERT_TRUE(published.has_value());
    if (i < 10 * bounds.prefix_entries) {
      ASSERT_TRUE(index.PublishPrefix(lookup.ticket, Pub(Head(tokens, 4096)), now).has_value());
    }
    if (i + 1 + bounds.continuation_entries > conversations) last.push_back(published->entry);
  }
  const rt::RetentionStats stats = index.Stats();
  EXPECT_EQ(stats.entries[0], bounds.prefix_entries);
  EXPECT_EQ(stats.entries[1], bounds.continuation_entries);
  EXPECT_LT(stats.metadata_bytes, std::size_t{64} << 20);
  // Least recently refreshed went; the newest remain.
  for (rt::EntryId id : last) EXPECT_NE(index.Get(id), nullptr);
}

// A ticket supersedes or releases only the active tip it continued, in its
// own scope and lineage: never a shared prefix or another scope's entry.
TEST_F(RetentionIndexTest, TicketsActOnlyOnTheirOwnTip) {
  auto la = Look(a, kT0);
  const rt::EntryId prefix = Prefix(la, s, kT0);
  const rt::EntryId e1 = Continue(la, a, kT0);
  const auto prompt2 = Cat(a, Seq(40'000, 50));
  const auto turn2 = Look(prompt2, kT0 + minutes(1));
  ASSERT_EQ(turn2.ticket.continued, e1);

  rt::RetentionTicket at_prefix = turn2.ticket;
  at_prefix.continued = prefix;
  EXPECT_FALSE(index.RetireFinal(at_prefix, kT0 + minutes(2)).has_value());
  ASSERT_NE(index.Get(prefix), nullptr);
  ASSERT_TRUE(index
                  .PublishContinuation(at_prefix, Pub(prompt2), prompt2.size(), std::nullopt,
                                       kT0 + minutes(2))
                  .has_value());
  EXPECT_TRUE(Entry(prefix).tip);
  EXPECT_EQ(Entry(prefix).grace_turns, 0);

  rt::RetentionTicket foreign = turn2.ticket;
  foreign.scope = "k2";
  EXPECT_FALSE(index.RetireFinal(foreign, kT0 + minutes(2)).has_value());
  ASSERT_TRUE(index
                  .PublishContinuation(foreign, Pub(prompt2), prompt2.size(), std::nullopt,
                                       kT0 + minutes(2))
                  .has_value());
  EXPECT_TRUE(Entry(e1).tip);

  rt::RetentionTicket other_lineage = turn2.ticket;
  other_lineage.lineage = turn2.ticket.lineage + 1000;
  EXPECT_FALSE(index.RetireFinal(other_lineage, kT0 + minutes(2)).has_value());
  EXPECT_TRUE(Entry(e1).tip);
}

// A continuation entry must be resumable where its input ended, or no later
// request could ever continue (and supersede) it.
TEST_F(RetentionIndexTest, ContinuationInputEndMustBeResumable) {
  const auto lookup = Look(a, kT0);
  const auto publish = [&](std::size_t input_end) {
    return index
        .PublishContinuation(lookup.ticket, Pub(a, 0, Snapshots({256, 700})), input_end,
                             std::nullopt, kT0)
        .has_value();
  };
  EXPECT_FALSE(publish(a.size()));
  EXPECT_FALSE(publish(0));
  EXPECT_FALSE(publish(a.size() + 1));
  EXPECT_TRUE(publish(700));
}

// A client returns the generated reply rewritten (reasoning stripped, say):
// reuse still reaches the recorded input end, so the request continues the
// branch, refreshing and superseding it, and a final one releases it.
TEST_F(RetentionIndexTest, RewrittenGeneratedTailStillContinues) {
  const auto input = Cat(s, Seq(10'000, 288));  // 800 input tokens
  const rt::EntryId e1 =
      Continue(Look(input, kT0), Cat(input, Seq(60'000, 127)), kT0, {}, std::nullopt, 800);
  const auto turn2 = Cat(Cat(input, Seq(61'000, 90)), Seq(62'000, 30));
  auto next = Look(turn2, kT0 + minutes(1));
  EXPECT_EQ(Hit(next).entry, e1);
  EXPECT_EQ(Hit(next).reuse, 800U);
  EXPECT_TRUE(Hit(next).continues);
  EXPECT_EQ(next.ticket.continued, e1);
  EXPECT_EQ(Entry(e1).last_refresh, kT0 + minutes(1));
  const rt::EntryId e2 =
      Continue(next, Cat(turn2, Seq(63'000, 64)), kT0 + minutes(2), {}, std::nullopt, turn2.size());
  EXPECT_FALSE(Entry(e1).tip);
  EXPECT_EQ(Entry(e2).branch, Entry(e1).branch);

  // Short of the input end it is a different branch.
  auto short_of = Look(Cat(Head(input, 799), Seq(64'000, 10)), kT0 + minutes(3));
  EXPECT_FALSE(Hit(short_of).continues);
  EXPECT_FALSE(short_of.ticket.continued);

  const auto turn3 = Cat(Cat(turn2, Seq(65'000, 64)), Seq(66'000, 10));
  auto final_turn = Look(turn3, kT0 + minutes(4), "k1", false);
  EXPECT_EQ(Hit(final_turn).entry, e2);
  const rt::EndedEntry released =
      index.RetireFinal(final_turn.ticket, kT0 + minutes(5)).value_or(rt::EndedEntry{});
  EXPECT_EQ(released.id, e2);
}

// Another scope can reuse a shared prefix only through a recorded end, never
// a part of one, so it cannot probe the prefix's tokens one at a time; the
// owning scope's own continuation still serves a partial match.
TEST_F(RetentionIndexTest, CrossScopeSharedPrefixHitsOnlyWholeEntries) {
  auto la = Look(a, kT0);
  const rt::EntryId short_prefix = Prefix(la, Head(s, 256), kT0);
  const rt::EntryId prefix = Prefix(la, s, kT0);
  const rt::EntryId ea = Continue(la, a, kT0);

  auto probe = Look(Cat(Head(s, 400), Seq(8'000'000, 20)), kT0, "k2");
  EXPECT_EQ(Hit(probe).entry, short_prefix);
  EXPECT_EQ(Hit(probe).reuse, 256U);
  EXPECT_EQ(probe.reason, MissReason::kNone);
  auto too_short = Look(Cat(Head(s, 255), Seq(8'000'000, 20)), kT0, "k2");
  EXPECT_FALSE(too_short.hit);
  auto whole = Look(Cat(s, Seq(8'100'000, 20)), kT0, "k2");
  EXPECT_EQ(Hit(whole).entry, prefix);
  EXPECT_EQ(Hit(whole).reuse, s.size());

  auto own = Look(Cat(Head(s, 400), Seq(8'000'000, 20)), kT0, "k1");
  EXPECT_EQ(Hit(own).entry, ea);
  EXPECT_EQ(Hit(own).reuse, 400U);
}

// Ended entries explain later misses at their exact end: unaligned, shorter
// than a block, and only under the same media.
TEST_F(RetentionIndexTest, EndedEntriesExplainMissesAtTheirExactEnd) {
  auto la = Look(Cat(s, Seq(10'000, 38)), kT0);  // 550 tokens over S
  Prefix(la, s, kT0);
  Continue(la, Cat(s, Seq(10'000, 38)), kT0);
  ASSERT_EQ(Release(index.LineageEntries("k1", la.ticket.lineage)).size(), 1U);
  auto resume = Look(Cat(Cat(s, Seq(10'000, 38)), Seq(11'000, 9)), kT0 + minutes(1));
  EXPECT_EQ(Hit(resume).reuse, s.size());
  EXPECT_EQ(resume.reason, MissReason::kReleased);

  rt::PrefixDomain media = fp16;
  media.conditioning = {{.position = 20, .digest = "image-1"}};
  const auto brief = Seq(9'000'000, 40);
  const rt::EntryId short_entry = Continue(Look(brief, kT0, "k1", true, &media), brief, kT0);
  ASSERT_TRUE(index.End(short_entry, MissReason::kEvicted).has_value());
  EXPECT_EQ(Look(Cat(brief, {1}), kT0, "k1", true, &media).reason, MissReason::kEvicted);
  media.conditioning[0].digest = "image-2";
  EXPECT_EQ(Look(Cat(brief, {1}), kT0, "k1", true, &media).reason, MissReason::kNone);
}

// A request that starts a branch (an edited message) refreshes the shared
// prefix its reuse covers; one that continues a branch does not.
TEST_F(RetentionIndexTest, OnlyNewBranchesRefreshSharedPrefixes) {
  auto la = Look(a, kT0);
  const rt::EntryId prefix = Prefix(la, s, kT0);
  Continue(la, a, kT0);
  auto continuing = Look(Cat(a, Seq(12'000, 10)), kT0 + minutes(1));
  EXPECT_TRUE(Hit(continuing).continues);
  EXPECT_EQ(Entry(prefix).last_refresh, kT0);
  auto edited = Look(Cat(Head(a, 600), Seq(13'000, 10)), kT0 + minutes(2));
  EXPECT_FALSE(Hit(edited).continues);
  EXPECT_EQ(Entry(prefix).last_refresh, kT0 + minutes(2));
}

TEST_F(RetentionIndexTest, StatsCountHitsByClass) {
  auto la = Look(a, kT0);
  Prefix(la, s, kT0);
  Continue(la, a, kT0);
  Look(b, kT0);
  Look(Cat(a, {1}), kT0);
  Look(Seq(7'000'000, 600), kT0);
  const auto stats = index.Stats();
  EXPECT_EQ(stats.hits[0], 1U);
  EXPECT_EQ(stats.hits[1], 1U);
  EXPECT_GT(stats.metadata_bytes, (s.size() + a.size()) * sizeof(std::int32_t));
}

}  // namespace
