// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// ServingRetention (M6 R4): admission's lookup names the hit's source
// branch; retirement publishes with the branch's claim, or drops it; past
// the M_state cap the victim order ends entries that free room (R6), and
// only a publication larger than the whole cap is refused (counted only
// where the ledger would publish); a source's lost state ends its
// entries and a spill drops only their claims; an entry's snapshot restore
// points end with the checkpoints they rest on; a yielded request's record
// waits parked, admitted once; every ended entry's claim is dropped exactly
// once.

#include "runtime/retention_serving.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <vector>

#include "memory/reclaim.h"
#include "runtime/entry_meta.h"

namespace {

namespace rt = llmp::runtime;
using rt::RetainMode;
using Time = rt::RetentionClock::time_point;
using std::chrono::hours;

constexpr Time kT0 = Time(hours(1000));
constexpr std::uint64_t kExtent = std::uint64_t{2} << 20U;

std::vector<std::int32_t> Seq(std::int32_t base, std::size_t n) {
  std::vector<std::int32_t> out(n);
  std::ranges::iota(out, base);
  return out;
}

class ServingRetentionTest : public ::testing::Test {
 protected:
  void SetUp() override { Make(std::uint64_t{16} << 30U); }

  void Make(std::uint64_t cap, rt::RetentionBounds bounds = {}) {
    dropped.clear();
    auto made = rt::ServingRetention::Create(bounds, cap, kExtent,
                                             [this](rt::StateHandle c) { dropped.push_back(c); });
    ASSERT_TRUE(made.has_value()) << made.error();
    retention.emplace(std::move(*made));
  }

  rt::ServingRetention::Admitted Admit(const std::vector<std::int32_t>& tokens, Time now,
                                       RetainMode mode = RetainMode::kRetain) {
    auto admitted = retention->Admit(rt::TrackedRequest{.domain = domain,
                                                        .scope = "k1",
                                                        .tokens = tokens,
                                                        .affinity = std::nullopt,
                                                        .mode = mode,
                                                        .context_compacted = false},
                                     now);
    EXPECT_TRUE(admitted.has_value()) << (admitted ? "" : admitted.error());
    return admitted ? std::move(*admitted) : rt::ServingRetention::Admitted{};
  }

  // Retires `id` whose input was `prompt` and whose state holds `processed`,
  // published from `source` with claim `claim` over `extents`.
  rt::Retirement Retire(rt::RequestId id, const std::vector<std::int32_t>& prompt,
                        const std::vector<std::int32_t>& processed, rt::EntrySource source,
                        rt::StateHandle claim, std::vector<std::uint64_t> extents, Time now) {
    auto retired = retention->Retire(
        id,
        rt::Continuation{.publication = {.tokens = processed, .restore = {}, .state = 0},
                         .input_end = prompt.size()},
        source, rt::PublishedBlocks{.claim = claim, .extents = std::move(extents), .snapshots = {}},
        now);
    EXPECT_TRUE(retired.has_value()) << (retired ? "" : retired.error());
    return retired ? std::move(*retired) : rt::Retirement{};
  }

  rt::PrefixDomain domain{.artifact_id = "a", .plan_id = "p", .conditioning = {}};
  std::optional<rt::ServingRetention> retention;
  std::vector<rt::StateHandle> dropped;
  int model_tag = 0;
  rt::EntrySource branch0{.model = &model_tag, .slot = 0};
  rt::EntrySource branch1{.model = &model_tag, .slot = 1};
};

TEST_F(ServingRetentionTest, AContinuationIsFoundAtItsSourceBranchAndSupersededInPlace) {
  const auto prompt = Seq(1, 40);
  auto first = Admit(prompt, kT0);
  EXPECT_FALSE(first.lookup.hit.has_value());
  EXPECT_TRUE(first.handle.has_value());
  auto processed = Seq(1, 50);
  const auto published = Retire(first.id, prompt, processed, branch0, 7, {100, 101}, kT0);
  ASSERT_TRUE(published.entry.has_value());
  EXPECT_EQ(retention->Stats().retained_bytes, 2 * kExtent);

  auto next = Seq(1, 50);
  next.push_back(500);
  const auto second = Admit(next, kT0 + hours(1));
  ASSERT_TRUE(second.lookup.hit.has_value());
  EXPECT_TRUE(second.lookup.hit->continues);
  EXPECT_EQ(second.lookup.hit->state, 7U);
  ASSERT_TRUE(second.source.has_value());
  EXPECT_EQ(*second.source, branch0);
  EXPECT_EQ(retention->Stats().continued, 1U);
  // The successor's blocks overlap its predecessor's: counted once.
  const auto successor =
      Retire(second.id, next, Seq(1, 60), branch0, 8, {100, 101, 102}, kT0 + hours(1));
  ASSERT_TRUE(successor.entry.has_value());
  EXPECT_EQ(retention->Stats().retained_bytes, 3 * kExtent);
  EXPECT_TRUE(dropped.empty());  // the superseded entry stays in its grace window
}

TEST_F(ServingRetentionTest, AWithheldOrRefusedPublicationDropsItsClaim) {
  // A no-retain request publishes nothing: its claim is dropped.
  auto plain = Admit(Seq(1, 10), kT0, RetainMode::kNoRetain);
  const auto withheld = Retire(plain.id, Seq(1, 10), Seq(1, 12), branch0, 5, {1}, kT0);
  EXPECT_FALSE(withheld.entry.has_value());
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{5});

  // A cap of two extents: a publication larger than the whole cap is
  // refused, never over-committed, and ends nothing.
  Make(2 * kExtent);
  auto a = Admit(Seq(1, 10), kT0);
  ASSERT_TRUE(Retire(a.id, Seq(1, 10), Seq(1, 12), branch0, 1, {10, 11}, kT0).entry);
  auto b = Admit(Seq(100, 10), kT0);
  const auto refused = Retire(b.id, Seq(100, 10), Seq(100, 12), branch1, 2, {12, 13, 14}, kT0);
  EXPECT_FALSE(refused.entry.has_value());
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{2});
  EXPECT_EQ(retention->Stats().refused, 1U);
  EXPECT_EQ(retention->Stats().capped, 0U);
  EXPECT_EQ(retention->Stats().retained_bytes, 2 * kExtent);
  // An entry without blocks (state shorter than an extent) always fits.
  auto c = Admit(Seq(200, 10), kT0);
  EXPECT_TRUE(Retire(c.id, Seq(200, 10), Seq(200, 12), branch1, 0, {}, kT0).entry.has_value());
}

TEST_F(ServingRetentionTest, PastTheCapTheVictimOrderChoosesWhatEnds) {
  // M_state of three extents (M6 R6): a publication past it ends entries in
  // victim order (superseded past their grace, then least recently
  // refreshed) until it fits, none that frees nothing the new one does not
  // claim too.
  Make(3 * kExtent);
  auto a = Admit(Seq(1, 10), kT0);
  const auto ea = Retire(a.id, Seq(1, 10), Seq(1, 12), branch0, 1, {10}, kT0).entry;
  auto b = Admit(Seq(100, 10), kT0 + hours(1));
  const auto eb = Retire(b.id, Seq(100, 10), Seq(100, 12), branch1, 2, {20}, kT0 + hours(1)).entry;
  auto c = Admit(Seq(300, 10), kT0 + hours(2));
  const auto ec = Retire(c.id, Seq(300, 10), Seq(300, 12), branch0, 3, {30}, kT0 + hours(2)).entry;
  ASSERT_TRUE(ea && eb && ec);
  // Refreshing the oldest makes the second the least recently refreshed.
  auto again = Seq(1, 12);
  again.push_back(9);
  const auto hit = Admit(again, kT0 + hours(3));
  ASSERT_TRUE(hit.lookup.hit.has_value());
  retention->Drop(hit.id);

  // Two new extents (one shared with the oldest, 10): one victim is enough.
  auto d = Admit(Seq(400, 10), kT0 + hours(4));
  const auto ed =
      Retire(d.id, Seq(400, 10), Seq(400, 12), branch1, 4, {10, 40}, kT0 + hours(4)).entry;
  ASSERT_TRUE(ed.has_value());
  EXPECT_EQ(retention->index().Get(*eb), nullptr);  // least recently refreshed
  EXPECT_NE(retention->index().Get(*ea), nullptr);
  EXPECT_NE(retention->index().Get(*ec), nullptr);
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{2});
  EXPECT_EQ(retention->Stats().capped, 1U);
  EXPECT_EQ(retention->Stats().refused, 0U);
  EXPECT_EQ(retention->Stats().retained_bytes, 3 * kExtent);
  EXPECT_EQ(retention->Stats().ended[static_cast<std::size_t>(rt::MissReason::kEvicted)], 1U);
  // Its later lookup reports why it missed.
  auto lost = Seq(100, 12);
  lost.push_back(9);
  const auto miss = Admit(lost, kT0 + hours(5));
  EXPECT_FALSE(miss.lookup.hit.has_value());
  EXPECT_EQ(miss.lookup.reason, rt::MissReason::kEvicted);
  retention->Drop(miss.id);

  // A lower cap ends the least recently refreshed (ec, extent 30).
  retention->set_retained_cap(2 * kExtent, kT0 + hours(5));
  EXPECT_EQ(retention->index().Get(*ec), nullptr);
  EXPECT_NE(retention->index().Get(*ea), nullptr);
  EXPECT_NE(retention->index().Get(*ed), nullptr);
  EXPECT_EQ(retention->Stats().retained_bytes, 2 * kExtent);
  // Then the oldest left (ea) frees nothing alone while the newest also
  // claims its extent 10: the order runs on to the newest, and both end.
  retention->set_retained_cap(kExtent, kT0 + hours(5));
  EXPECT_EQ(retention->index().Get(*ea), nullptr);
  EXPECT_EQ(retention->index().Get(*ed), nullptr);
  EXPECT_EQ(retention->Stats().retained_bytes, 0U);
  EXPECT_EQ(retention->Stats().capped, 4U);
  std::ranges::sort(dropped);
  EXPECT_EQ(dropped, (std::vector<rt::StateHandle>{1, 2, 3, 4}));
}

TEST_F(ServingRetentionTest, BlocksOnlySeveralEntriesClaimTogetherEndWithAllOfThem) {
  // A continuation and its successor claim the same sealed block, which
  // neither frees alone; a third entry's block is held by no victim the
  // cap needs. A cap of one extent ends the pair (the shortest run of the
  // victim order that frees enough), never the third.
  Make(2 * kExtent);
  auto a = Admit(Seq(1, 10), kT0);
  const auto ea = Retire(a.id, Seq(1, 10), Seq(1, 12), branch0, 1, {10}, kT0).entry;
  auto next = Seq(1, 12);
  next.push_back(9);
  auto b = Admit(next, kT0 + hours(1));
  ASSERT_TRUE(b.lookup.hit.has_value());
  const auto eb = Retire(b.id, next, Seq(1, 16), branch0, 2, {10}, kT0 + hours(1)).entry;
  auto c = Admit(Seq(100, 10), kT0 + hours(2));
  const auto ec = Retire(c.id, Seq(100, 10), Seq(100, 12), branch1, 3, {20}, kT0 + hours(2)).entry;
  ASSERT_TRUE(ea && eb && ec);
  retention->set_retained_cap(kExtent, kT0 + hours(3));
  EXPECT_EQ(retention->index().Get(*ea), nullptr);
  EXPECT_EQ(retention->index().Get(*eb), nullptr);
  EXPECT_NE(retention->index().Get(*ec), nullptr);
  EXPECT_EQ(retention->Stats().retained_bytes, kExtent);
  EXPECT_EQ(retention->Stats().capped, 2U);
  std::ranges::sort(dropped);
  EXPECT_EQ(dropped, (std::vector<rt::StateHandle>{1, 2}));
}

// M6 R5b2a: a branch's spill is sized without its own entries' claims,
// which it drops first: ClaimsOf names every claim published from that
// branch (a superseded one in its grace window too), none of another's,
// and none once a spill dropped them.
TEST_F(ServingRetentionTest, ClaimsOfNamesTheClaimsABranchsSpillDrops) {
  auto a = Admit(Seq(1, 10), kT0);
  ASSERT_TRUE(Retire(a.id, Seq(1, 10), Seq(1, 12), branch0, 1, {10}, kT0).entry);
  auto next = Seq(1, 12);
  next.push_back(9);
  auto b = Admit(next, kT0 + hours(1));
  ASSERT_TRUE(Retire(b.id, next, Seq(1, 16), branch0, 2, {10, 11}, kT0 + hours(1)).entry);
  auto c = Admit(Seq(100, 10), kT0 + hours(2));
  ASSERT_TRUE(Retire(c.id, Seq(100, 10), Seq(100, 12), branch1, 3, {10, 20}, kT0 + hours(2)).entry);
  auto mine = retention->ClaimsOf(branch0);
  std::ranges::sort(mine);
  EXPECT_EQ(mine, (std::vector<rt::StateHandle>{1, 2}));
  EXPECT_EQ(retention->ClaimsOf(branch1), (std::vector<rt::StateHandle>{3}));
  retention->Changed(branch0, rt::SourceChange::kSpilled);
  EXPECT_TRUE(retention->ClaimsOf(branch0).empty());
  EXPECT_EQ(retention->ClaimsOf(branch1), (std::vector<rt::StateHandle>{3}));
}

TEST_F(ServingRetentionTest, AnEntryPastItsIdleCapThatTheCapEndsEndsExpired) {
  // An entry past its idle cap is the first victim; the cap ending it ends
  // it as `expired` (as the count caps do: RetentionIndex::MakeRoom), so
  // the fallback report and its later miss say why, not `evicted`.
  rt::RetentionBounds bounds;
  bounds.continuation_idle = hours(10);
  Make(kExtent, bounds);
  auto old = Admit(Seq(100, 10), kT0 - hours(11));
  const auto eo =
      Retire(old.id, Seq(100, 10), Seq(100, 12), branch1, 1, {20}, kT0 - hours(11)).entry;
  ASSERT_TRUE(eo.has_value());
  auto fresh = Admit(Seq(1, 10), kT0);
  ASSERT_TRUE(Retire(fresh.id, Seq(1, 10), Seq(1, 12), branch0, 2, {10}, kT0).entry);
  EXPECT_EQ(retention->index().Get(*eo), nullptr);
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{1});
  constexpr auto kExpired = static_cast<std::size_t>(rt::MissReason::kExpired);
  constexpr auto kEvicted = static_cast<std::size_t>(rt::MissReason::kEvicted);
  EXPECT_EQ(retention->Stats().ended[kExpired], 1U);
  EXPECT_EQ(retention->Stats().ended[kEvicted], 0U);
  auto lost = Seq(100, 12);
  lost.push_back(9);
  const auto miss = Admit(lost, kT0 + hours(1));
  EXPECT_FALSE(miss.lookup.hit.has_value());
  EXPECT_EQ(miss.lookup.reason, rt::MissReason::kExpired);
}

TEST_F(ServingRetentionTest, ExpiredAndPastGraceEntriesAreTheFirstVictims) {
  rt::RetentionBounds bounds;
  bounds.continuation_idle = hours(10);
  Make(std::uint64_t{1} << 30U, bounds);
  // A lineage: its first entry superseded by two continuation turns.
  auto first = Admit(Seq(1, 10), kT0);
  const auto e1 = Retire(first.id, Seq(1, 10), Seq(1, 12), branch0, 1, {10}, kT0).entry;
  auto turn = Seq(1, 12);
  turn.push_back(50);
  auto second = Admit(turn, kT0 + hours(1));
  const auto e2 = Retire(second.id, turn, Seq(1, 16), branch0, 2, {10, 11}, kT0 + hours(1)).entry;
  auto turn3 = Seq(1, 16);
  turn3.push_back(60);
  auto third = Admit(turn3, kT0 + hours(2));
  const auto e3 =
      Retire(third.id, turn3, Seq(1, 20), branch0, 3, {10, 11, 12}, kT0 + hours(2)).entry;
  // An unrelated, older entry that will be past its idle cap.
  auto other = Admit(Seq(100, 10), kT0 - hours(9));
  const auto eo =
      Retire(other.id, Seq(100, 10), Seq(100, 12), branch1, 4, {20}, kT0 - hours(9)).entry;
  ASSERT_TRUE(e1 && e2 && e3 && eo);
  auto turn4 = Seq(1, 20);
  turn4.push_back(70);
  auto fourth = Admit(turn4, kT0 + hours(3));
  const auto e4 =
      Retire(fourth.id, turn4, Seq(1, 24), branch0, 5, {10, 11, 12, 13}, kT0 + hours(3)).entry;
  ASSERT_TRUE(e4.has_value());
  const rt::RetentionClock::time_point now = kT0 + hours(4);
  ASSERT_TRUE(rt::PastGrace(*retention->index().Get(*e1)));
  const auto victims = retention->Victims(now);
  ASSERT_EQ(victims.size(), 5U);
  EXPECT_EQ(victims[0].id, *eo);  // past its idle cap
  EXPECT_EQ(victims[1].id, *e1);  // superseded, past its grace
  EXPECT_TRUE(victims[0].stale);
  EXPECT_TRUE(victims[1].stale);
  EXPECT_FALSE(victims[2].stale);
  EXPECT_EQ(victims[1].tokens, 12U);
  EXPECT_EQ(victims[1].source, branch0);
  EXPECT_EQ(victims.back().id, *e4);  // the active tip, refreshed last
  // Ending one for the reclaim order drops its claim once and records why.
  EXPECT_TRUE(retention->End(*e1, rt::MissReason::kEvicted));
  EXPECT_FALSE(retention->End(*e1, rt::MissReason::kEvicted));
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{1});
  EXPECT_EQ(retention->Stats().ended[static_cast<std::size_t>(rt::MissReason::kEvicted)], 1U);
  // An entry whose claim a spill dropped holds nothing to take.
  retention->Changed(branch1, rt::SourceChange::kSpilled);
  EXPECT_EQ(retention->Victims(now).size(), 3U);
}

// The node's reclaim order keeps the victim order among entries (M6 R6):
// candidates made from the real victims' stamps (EntryReclaimCandidate, as
// the server gathers them) come out of ReclaimOrder in the index's rank,
// expired and superseded-past-grace first however recently stamped, and
// SelectReclaim takes those two first even where a smaller, later entry
// would cover what is left.
TEST_F(ServingRetentionTest, TheReclaimOrderKeepsTheVictimOrderOfEntries) {
  rt::RetentionBounds bounds;
  bounds.continuation_idle = hours(10);
  Make(std::uint64_t{1} << 30U, bounds);
  auto first = Admit(Seq(1, 10), kT0);
  const auto e1 = Retire(first.id, Seq(1, 10), Seq(1, 12), branch0, 1, {10}, kT0).entry;
  auto turn = Seq(1, 12);
  turn.push_back(50);
  auto second = Admit(turn, kT0 + hours(1));
  const auto e2 = Retire(second.id, turn, Seq(1, 16), branch0, 2, {10, 11}, kT0 + hours(1)).entry;
  auto turn3 = Seq(1, 16);
  turn3.push_back(60);
  auto third = Admit(turn3, kT0 + hours(2));
  const auto e3 =
      Retire(third.id, turn3, Seq(1, 20), branch0, 3, {10, 11, 12}, kT0 + hours(2)).entry;
  // Past its idle cap by the index's clock, though stamped after e1..e3.
  auto other = Admit(Seq(100, 10), kT0 - hours(9));
  const auto eo =
      Retire(other.id, Seq(100, 10), Seq(100, 12), branch1, 4, {20}, kT0 - hours(9)).entry;
  auto turn4 = Seq(1, 20);
  turn4.push_back(70);
  auto fourth = Admit(turn4, kT0 + hours(3));
  const auto e4 =
      Retire(fourth.id, turn4, Seq(1, 24), branch0, 5, {10, 11, 12, 13}, kT0 + hours(3)).entry;
  ASSERT_TRUE(e1 && e2 && e3 && eo && e4);
  const auto victims = retention->Victims(kT0 + hours(4));
  ASSERT_EQ(victims.size(), 5U);
  ASSERT_EQ(victims[0].id, *eo);
  ASSERT_EQ(victims[1].id, *e1);
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  // Gathered in reverse, so only the order itself can rank them.
  std::vector<llmp::memory::ReclaimCandidate> candidates;
  for (std::size_t rank = victims.size(); rank-- > 0;) {
    const rt::EntryId id = victims[rank].id;
    const std::uint64_t bytes = id == *eo || id == *e1 ? kGiB : kGiB / 4;
    candidates.push_back(rt::EntryReclaimCandidate(victims[rank], rank, 0, bytes, 1.0, false));
  }
  std::vector<rt::EntryId> ordered;
  for (const std::size_t i : llmp::memory::ReclaimOrder(candidates)) {
    ordered.push_back(candidates[i].id);
  }
  EXPECT_EQ(ordered, (std::vector<rt::EntryId>{*eo, *e1, *e2, *e3, *e4}));
  // 1.5 GiB: the expired entry, then the past-grace one though a quarter-GiB
  // entry later in the order would cover the half left.
  const auto plan = llmp::memory::SelectReclaim(candidates, kGiB + kGiB / 2);
  ASSERT_TRUE(plan.sufficient);
  std::vector<rt::EntryId> taken;
  for (const std::size_t i : plan.victims) taken.push_back(candidates[i].id);
  EXPECT_EQ(taken, (std::vector<rt::EntryId>{*eo, *e1}));
}

// R5b5: a snapshot entry's state holds its count (the input's end), not
// its length (with the generated tail a restore still prefills): the
// reclaim order and D-055's value gate price recomputing the count alone.
TEST(EntryReclaimCandidate, ASnapshotEntryCostsItsCountNotItsLength) {
  rt::EntryVictim victim;
  victim.id = 1;
  victim.tokens = 1000;
  victim.count = 600;
  victim.own = true;
  EXPECT_EQ(victim.restores(), 600U);
  EXPECT_DOUBLE_EQ(rt::EntryReclaimCandidate(victim, 0, 0, 1, 2.0, false).restore_seconds, 1.2);
  victim.count = 0;  // a per-position entry: its length
  EXPECT_EQ(victim.restores(), 1000U);
  EXPECT_DOUBLE_EQ(rt::EntryReclaimCandidate(victim, 0, 0, 1, 2.0, false).restore_seconds, 2.0);
  victim.count = 5000;  // never past its length
  EXPECT_EQ(victim.restores(), 1000U);
}

// `retained_state_gib = 0` (or a ceiling of nothing): no entry holds
// resident state, so every publication with blocks is refused (its claim
// dropped), while one whose state is shorter than an extent (metadata
// only, no blocks) is still published.
TEST_F(ServingRetentionTest, AZeroCapRetainsNoStateButKeepsMetadataOnlyEntries) {
  Make(0);
  auto a = Admit(Seq(1, 10), kT0);
  EXPECT_FALSE(Retire(a.id, Seq(1, 10), Seq(1, 12), branch0, 1, {10}, kT0).entry.has_value());
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{1});
  EXPECT_EQ(retention->Stats().refused, 1U);
  auto b = Admit(Seq(100, 10), kT0);
  EXPECT_TRUE(Retire(b.id, Seq(100, 10), Seq(100, 12), branch1, 0, {}, kT0).entry.has_value());
  EXPECT_EQ(retention->Stats().retained_bytes, 0U);
  EXPECT_EQ(retention->Stats().capped, 0U);
}

// M_state's arithmetic (Server::RetainedCap): min(soft cap, max(0, B − F −
// max_m(R_m + E_m))), saturating, and an unmeasured R_m reserving all.
TEST(RetainedStateCap, TheSoftCapAndTheCeilingClampAndNeverWrap) {
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  constexpr std::uint64_t kMost = std::numeric_limits<std::uint64_t>::max();
  // The soft cap binds below the ceiling; 0 GiB retains none.
  EXPECT_EQ(rt::RetainedStateCap(100 * kGiB, 10 * kGiB, 40 * kGiB, 16), 16 * kGiB);
  EXPECT_EQ(rt::RetainedStateCap(100 * kGiB, 10 * kGiB, 40 * kGiB, 0), 0U);
  // The ceiling binds below the soft cap: B − F − (R_m + E_m).
  EXPECT_EQ(rt::RetainedStateCap(60 * kGiB, 10 * kGiB, 45 * kGiB, 16), 5 * kGiB);
  // A largest request that fills the budget leaves nothing, never a wrap.
  EXPECT_EQ(rt::RetainedStateCap(60 * kGiB, 10 * kGiB, 50 * kGiB, 16), 0U);
  EXPECT_EQ(rt::RetainedStateCap(60 * kGiB, 10 * kGiB, 70 * kGiB, 16), 0U);
  EXPECT_EQ(rt::RetainedStateCap(60 * kGiB, 10 * kGiB, kMost, 16), 0U);
  EXPECT_EQ(rt::RetainedStateCap(kMost, kMost, 1, 16), 0U);
  EXPECT_EQ(rt::RetainedStateCap(kMost, 0, 0, std::uint64_t{1} << 40U), kMost);
  // R_m + E_m: the footprint beside the state; unmeasured reserves all.
  EXPECT_EQ(rt::RetainedReserve(30 * kGiB, 6 * kGiB), 36 * kGiB);
  EXPECT_EQ(rt::RetainedReserve(30 * kGiB, 0), 30 * kGiB);
  EXPECT_EQ(rt::RetainedReserve(30 * kGiB, std::nullopt), kMost);
  EXPECT_EQ(rt::RetainedReserve(kMost - 1, 2), kMost);
}

TEST_F(ServingRetentionTest, ALostSourceEndsItsEntriesAndASpillDropsOnlyTheirClaims) {
  auto a = Admit(Seq(1, 10), kT0);
  const auto ea = Retire(a.id, Seq(1, 10), Seq(1, 12), branch0, 1, {10}, kT0).entry;
  auto b = Admit(Seq(100, 10), kT0);
  const auto eb = Retire(b.id, Seq(100, 10), Seq(100, 12), branch1, 2, {20}, kT0).entry;
  ASSERT_TRUE(ea && eb);

  retention->Changed(branch1, rt::SourceChange::kSpilled);
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{2});
  EXPECT_NE(retention->index().Get(*eb), nullptr);  // the entry stays, its state spilled
  EXPECT_EQ(retention->Stats().retained_bytes, kExtent);
  retention->Changed(branch1, rt::SourceChange::kSpilled);  // nothing left to drop
  EXPECT_EQ(dropped.size(), 1U);
  // A hit on the spilled entry names no claim: the dropped handle is gone.
  auto spilled = Seq(100, 12);
  spilled.push_back(9);
  const auto hit = Admit(spilled, kT0);
  ASSERT_TRUE(hit.lookup.hit.has_value());
  EXPECT_EQ(hit.lookup.hit->entry, *eb);
  EXPECT_EQ(hit.lookup.hit->state, 0U);
  EXPECT_EQ(hit.source, branch1);
  retention->Drop(hit.id);

  retention->Changed(branch0, rt::SourceChange::kLost);
  EXPECT_EQ(dropped, (std::vector<rt::StateHandle>{2, 1}));
  EXPECT_EQ(retention->index().Get(*ea), nullptr);
  EXPECT_EQ(retention->Stats().retained_bytes, 0U);
  // Its lookup now misses, and says why.
  auto again = Seq(1, 12);
  again.push_back(9);
  const auto miss = Admit(again, kT0);
  EXPECT_FALSE(miss.lookup.hit.has_value());
  EXPECT_EQ(miss.lookup.reason, rt::MissReason::kEvicted);
  retention->Drop(miss.id);

  // The spilled branch's state is lost too: its entry ends; no second drop.
  retention->Changed(branch1, rt::SourceChange::kLost);
  EXPECT_EQ(retention->index().Get(*eb), nullptr);
  EXPECT_EQ(dropped.size(), 2U);
}

// R5b2b: an entry whose claim holds its whole state outlives its branch's
// state: lost, it leaves the branch (no source, its claim kept, offered as
// a fork); the branch's later spill or refusal no longer touches it; the
// model's departure, or a refused move's release of its blocks, ends it.
TEST_F(ServingRetentionTest, AnEntryOwningItsStateOutlivesItsBranch) {
  const auto own = [&](rt::RequestId id, const std::vector<std::int32_t>& prompt,
                       const std::vector<std::int32_t>& processed, rt::EntrySource source,
                       rt::StateHandle claim, std::vector<std::uint64_t> extents) {
    auto retired = retention->Retire(
        id,
        rt::Continuation{.publication = {.tokens = processed, .restore = {}, .state = 0},
                         .input_end = prompt.size()},
        source,
        rt::PublishedBlocks{
            .claim = claim, .extents = std::move(extents), .snapshots = {}, .own = true},
        kT0);
    EXPECT_TRUE(retired.has_value());
    return retired ? retired->entry : std::nullopt;
  };
  auto a = Admit(Seq(1, 10), kT0);
  const auto ea = own(a.id, Seq(1, 10), Seq(1, 12), branch0, 1, {10, 11});
  auto b = Admit(Seq(100, 10), kT0);
  const auto eb = own(b.id, Seq(100, 10), Seq(100, 12), branch0, 2, {20});
  auto c = Admit(Seq(200, 10), kT0);
  const auto ec = Retire(c.id, Seq(200, 10), Seq(200, 12), branch0, 3, {30}, kT0).entry;
  ASSERT_TRUE(ea && eb && ec);
  EXPECT_EQ(retention->Stats().retained_bytes, 4 * kExtent) << "private parts count in M_state";

  // Lost: the owning entries stay claimed; the other ends.
  retention->Changed(branch0, rt::SourceChange::kLost);
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{3});
  EXPECT_NE(retention->index().Get(*ea), nullptr);
  EXPECT_NE(retention->index().Get(*eb), nullptr);
  EXPECT_EQ(retention->index().Get(*ec), nullptr);
  // A hit on one offers it as a fork, resting on no branch.
  auto next = Seq(1, 12);
  next.push_back(9);
  const auto hit = Admit(next, kT0);
  ASSERT_TRUE(hit.lookup.hit.has_value());
  EXPECT_EQ(hit.lookup.hit->state, 1U);
  EXPECT_TRUE(hit.own);
  EXPECT_EQ(hit.count, 12U);
  EXPECT_FALSE(hit.source.has_value());
  retention->Drop(hit.id);
  // The branch's next conversation spills or is refused: not theirs.
  retention->Changed(branch0, rt::SourceChange::kSpilled);
  retention->Changed(branch0, rt::SourceChange::kRefused);
  EXPECT_EQ(dropped.size(), 1U);
  // A refused move hands back extent 20: the entry claiming it ends.
  const std::array<std::uint64_t, 1> back = {20};
  retention->EndClaiming(back);
  EXPECT_EQ(dropped, (std::vector<rt::StateHandle>{3, 2}));
  EXPECT_EQ(retention->index().Get(*eb), nullptr);
  // The model's state leaves residence: the last one ends.
  retention->Departs(&model_tag);
  EXPECT_EQ(dropped, (std::vector<rt::StateHandle>{3, 2, 1}));
  EXPECT_EQ(retention->index().Get(*ea), nullptr);
  EXPECT_EQ(retention->Stats().retained_bytes, 0U);
  EXPECT_EQ(retention->Stats().ended[static_cast<std::size_t>(rt::MissReason::kEvicted)], 3U);
}

// R5b3: a snapshot contract's entry, its state snapshotted at the input's
// end: it rests on no branch from its publication (the branch's spill,
// end or refusal never ends it), and a hit offers its snapshot's count
// (its one restore point), not its length.
TEST_F(ServingRetentionTest, ASnapshotEntryRestsOnNoBranchAndOffersItsCount) {
  auto a = Admit(Seq(1, 10), kT0);
  auto retired = retention->Retire(
      a.id,
      rt::Continuation{.publication = {.tokens = Seq(1, 12),
                                       .restore = {.rule = rt::RestorePoints::Rule::kSnapshots,
                                                   .lowest_resume = 0,
                                                   .snapshots = {10}},
                                       .state = 0},
                       .input_end = 10},
      branch0,
      rt::PublishedBlocks{
          .claim = 7, .extents = {70, 71}, .snapshots = {}, .own = true, .count = 10},
      kT0);
  ASSERT_TRUE(retired && retired->entry);
  for (const auto change : {rt::SourceChange::kSpilled, rt::SourceChange::kEnded,
                            rt::SourceChange::kRefused, rt::SourceChange::kLost}) {
    retention->Changed(branch0, change);
  }
  EXPECT_TRUE(dropped.empty()) << "none of its branch's changes is the entry's";
  EXPECT_TRUE(retention->ClaimsOf(branch0).empty()) << "its claim stays through a spill";
  auto next = Seq(1, 12);
  next.push_back(9);
  const auto hit = Admit(next, kT0);
  ASSERT_TRUE(hit.lookup.hit.has_value());
  EXPECT_EQ(hit.lookup.hit->state, 7U);
  EXPECT_EQ(hit.lookup.hit->reuse, 10U) << "its one restore point";
  EXPECT_TRUE(hit.own);
  EXPECT_EQ(hit.count, 10U) << "the snapshot's count, not the entry's length";
  EXPECT_FALSE(hit.source.has_value());
  retention->Drop(hit.id);
  retention->Departs(&model_tag);
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{7});
  EXPECT_EQ(retention->Stats().retained_bytes, 0U);
}

// R5b2f: the entry an idle conversation may move onto the store in its
// branch's place is the longest resting on it that owns its state, while
// within its idle cap; once spilled it rests there no more.
TEST_F(ServingRetentionTest, RestingNamesTheLongestOwnEntryOnABranch) {
  const auto own = [&](const std::vector<std::int32_t>& prompt,
                       const std::vector<std::int32_t>& processed, rt::EntrySource source,
                       rt::StateHandle claim, std::vector<std::uint64_t> extents) {
    auto admitted = Admit(prompt, kT0);
    auto retired = retention->Retire(
        admitted.id,
        rt::Continuation{.publication = {.tokens = processed, .restore = {}, .state = 0},
                         .input_end = prompt.size()},
        source,
        rt::PublishedBlocks{
            .claim = claim, .extents = std::move(extents), .snapshots = {}, .own = true},
        kT0);
    EXPECT_TRUE(retired.has_value());
    return retired ? retired->entry : std::nullopt;
  };
  const auto first = own(Seq(1, 10), Seq(1, 12), branch0, 1, {10});
  const auto second = own(Seq(500, 14), Seq(500, 16), branch0, 2, {20, 21});
  auto c = Admit(Seq(200, 10), kT0);
  ASSERT_TRUE(Retire(c.id, Seq(200, 10), Seq(200, 12), branch1, 3, {30}, kT0).entry);
  ASSERT_TRUE(first && second);
  auto lead = retention->Resting(branch0, kT0);
  ASSERT_TRUE(lead.has_value());
  EXPECT_EQ(lead->id, *second);
  EXPECT_EQ(lead->claim, 2U);
  EXPECT_EQ(lead->tokens, 16U);
  EXPECT_TRUE(lead->own);
  EXPECT_FALSE(retention->Resting(branch1, kT0).has_value()) << "its claim is not its whole state";
  EXPECT_FALSE(retention->Resting(branch0, kT0 + hours(24 * 8)).has_value()) << "past its idle cap";
  // Spilled onto the store: it rests on the branch no more.
  ASSERT_TRUE(retention->Spilled(*second, 7));
  lead = retention->Resting(branch0, kT0);
  ASSERT_TRUE(lead.has_value());
  EXPECT_EQ(lead->id, *first);
  retention->Changed(branch0, rt::SourceChange::kEnded);
  EXPECT_FALSE(retention->Resting(branch0, kT0).has_value());
}

TEST_F(ServingRetentionTest, AnEndedSourceEndsEvenAnEntryOwningItsState) {
  auto a = Admit(Seq(1, 10), kT0);
  auto retired = retention->Retire(
      a.id,
      rt::Continuation{.publication = {.tokens = Seq(1, 12), .restore = {}, .state = 0},
                       .input_end = 10},
      branch0, rt::PublishedBlocks{.claim = 1, .extents = {10}, .snapshots = {}, .own = true}, kT0);
  ASSERT_TRUE(retired.has_value() && retired->entry.has_value());
  retention->Changed(branch0, rt::SourceChange::kEnded);
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{1});
  EXPECT_EQ(retention->index().Get(*retired->entry), nullptr);
  EXPECT_EQ(retention->Stats().retained_bytes, 0U);
}

TEST_F(ServingRetentionTest, AStateDroppedForTheWriteBudgetEndsItsEntriesWithThatReason) {
  auto a = Admit(Seq(1, 10), kT0);
  const auto ea = Retire(a.id, Seq(1, 10), Seq(1, 12), branch0, 1, {10}, kT0).entry;
  ASSERT_TRUE(ea);

  retention->Changed(branch0, rt::SourceChange::kRefused);
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{1});
  EXPECT_EQ(retention->index().Get(*ea), nullptr);
  auto again = Seq(1, 12);
  again.push_back(9);
  const auto miss = Admit(again, kT0);
  EXPECT_FALSE(miss.lookup.hit.has_value());
  EXPECT_EQ(miss.lookup.reason, rt::MissReason::kWriteBudget);
  retention->Drop(miss.id);
  // The release that follows loses nothing more.
  retention->Changed(branch0, rt::SourceChange::kLost);
  EXPECT_EQ(dropped.size(), 1U);
}

TEST_F(ServingRetentionTest, ExpiryAndCloseDropEveryClaimOnce) {
  rt::RetentionBounds bounds;
  bounds.continuation_idle = hours(2);
  Make(std::uint64_t{1} << 30U, bounds);
  auto a = Admit(Seq(1, 10), kT0);
  ASSERT_TRUE(Retire(a.id, Seq(1, 10), Seq(1, 12), branch0, 1, {10}, kT0).entry);
  auto b = Admit(Seq(100, 10), kT0 + hours(1));
  ASSERT_TRUE(b.handle.has_value());
  ASSERT_TRUE(Retire(b.id, Seq(100, 10), Seq(100, 12), branch1, 2, {20}, kT0 + hours(1)).entry);

  retention->Sweep(kT0 + hours(2) + std::chrono::minutes(30));
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{1});
  retention->Close("k2", *b.handle, kT0 + hours(2));  // another scope's close: nothing
  EXPECT_EQ(dropped.size(), 1U);
  retention->Close("k1", *b.handle, kT0 + hours(2));
  EXPECT_EQ(dropped, (std::vector<rt::StateHandle>{1, 2}));
  retention->Sweep(kT0 + hours(10));
  EXPECT_EQ(dropped.size(), 2U);
  EXPECT_EQ(retention->Stats().retained_bytes, 0U);
}

TEST_F(ServingRetentionTest, AFinalRequestReleasesTheTipItContinued) {
  auto a = Admit(Seq(1, 10), kT0);
  ASSERT_TRUE(Retire(a.id, Seq(1, 10), Seq(1, 12), branch0, 1, {10}, kT0).entry);
  auto next = Seq(1, 12);
  next.push_back(77);
  auto last = Admit(next, kT0, RetainMode::kFinal);
  ASSERT_TRUE(last.lookup.hit.has_value());
  const auto released = Retire(last.id, next, Seq(1, 20), branch0, 3, {10, 11}, kT0);
  EXPECT_FALSE(released.entry.has_value());
  ASSERT_EQ(released.ended.size(), 1U);
  // The final request's own claim and the released tip's both drop.
  std::ranges::sort(dropped);
  EXPECT_EQ(dropped, (std::vector<rt::StateHandle>{1, 3}));
  EXPECT_EQ(retention->Stats().retained_bytes, 0U);
}

TEST_F(ServingRetentionTest, ARefusalCountsOnlyAPublicationTheLedgerWouldMake) {
  Make(kExtent);  // one extent
  for (const RetainMode mode : {RetainMode::kNoRetain, RetainMode::kFinal}) {
    auto plain = Admit(Seq(1, 10), kT0, mode);
    EXPECT_FALSE(Retire(plain.id, Seq(1, 10), Seq(1, 12), branch0, 5, {1, 2}, kT0).entry);
  }
  EXPECT_EQ(retention->Stats().refused, 0U) << "nothing the cap could have refused";
  EXPECT_EQ(dropped, (std::vector<rt::StateHandle>{5, 5}));
  auto kept = Admit(Seq(1, 10), kT0);
  EXPECT_FALSE(Retire(kept.id, Seq(1, 10), Seq(1, 12), branch0, 6, {1, 2}, kT0).entry);
  EXPECT_EQ(retention->Stats().refused, 1U);
}

TEST_F(ServingRetentionTest, AnEntryEndsWithTheCheckpointsItsSnapshotsRestOn) {
  const rt::SnapshotBacking turn{.position = 10, .created = 111};
  rt::RestorePoints restore{
      .rule = rt::RestorePoints::Rule::kSnapshots, .lowest_resume = 0, .snapshots = {10, 12}};
  auto a = Admit(Seq(1, 10), kT0);
  const auto processed = Seq(1, 12);
  auto published = retention->Retire(
      a.id,
      rt::Continuation{.publication = {.tokens = processed, .restore = restore, .state = 0},
                       .input_end = 10},
      branch0, rt::PublishedBlocks{.claim = 4, .extents = {30}, .snapshots = {turn}}, kT0);
  ASSERT_TRUE(published && published->entry);
  // Another branch's entry rests on no checkpoint.
  auto b = Admit(Seq(100, 10), kT0);
  const auto eb = Retire(b.id, Seq(100, 10), Seq(100, 12), branch1, 5, {40}, kT0).entry;
  ASSERT_TRUE(eb);

  std::vector<rt::EntrySource> asked;
  const auto held = [&](std::vector<rt::SnapshotBacking> now) {
    return [&asked, now](rt::EntrySource source) {
      asked.push_back(source);
      return now;
    };
  };
  retention->Verify(held({{.position = 4, .created = 1}, turn}));
  EXPECT_NE(retention->index().Get(*published->entry), nullptr);
  EXPECT_EQ(asked, std::vector<rt::EntrySource>{branch0}) << "only sources with snapshots";
  EXPECT_TRUE(dropped.empty());
  // A checkpoint at the same position made later is another backing.
  retention->Verify(held({{.position = 10, .created = 222}}));
  EXPECT_EQ(retention->index().Get(*published->entry), nullptr);
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{4});
  EXPECT_NE(retention->index().Get(*eb), nullptr);
  auto again = Seq(1, 12);
  again.push_back(7);
  const auto miss = Admit(again, kT0);
  EXPECT_FALSE(miss.lookup.hit.has_value());
  EXPECT_EQ(miss.lookup.reason, rt::MissReason::kEvicted);
}

// The endpoint of snapshot-only state is its branch's live state: once the
// branch advances past it (the next turn's prefill), nothing restores there.
TEST_F(ServingRetentionTest, ASnapshotEntryEndsOnceItsBranchAdvancesPastItsEndpoint) {
  const rt::SnapshotBacking turn{.position = 10, .created = 111};
  const rt::SnapshotBacking end{.position = 12, .created = rt::SnapshotBacking::kLive};
  rt::RestorePoints restore{
      .rule = rt::RestorePoints::Rule::kSnapshots, .lowest_resume = 0, .snapshots = {10, 12}};
  auto a = Admit(Seq(1, 10), kT0);
  const auto processed = Seq(1, 12);
  auto published = retention->Retire(
      a.id,
      rt::Continuation{.publication = {.tokens = processed, .restore = restore, .state = 0},
                       .input_end = 10},
      branch0, rt::PublishedBlocks{.claim = 4, .extents = {30}, .snapshots = {turn, end}}, kT0);
  ASSERT_TRUE(published && published->entry);
  retention->Verify([&](rt::EntrySource) { return std::vector<rt::SnapshotBacking>{turn, end}; });
  EXPECT_NE(retention->index().Get(*published->entry), nullptr);
  retention->Verify([&](rt::EntrySource) {
    return std::vector<rt::SnapshotBacking>{
        turn, {.position = 20, .created = rt::SnapshotBacking::kLive}};
  });
  EXPECT_EQ(retention->index().Get(*published->entry), nullptr) << "its endpoint is gone";
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{4});
}

TEST_F(ServingRetentionTest, AYieldedRequestIsAdmittedOnceAndStaysCoveredByACloseWhileParked) {
  auto a = Admit(Seq(1, 10), kT0);
  ASSERT_TRUE(Retire(a.id, Seq(1, 10), Seq(1, 12), branch0, 1, {10}, kT0).entry);
  auto next = Seq(1, 12);
  next.push_back(77);
  auto b = Admit(next, kT0);
  ASSERT_TRUE(b.lookup.hit.has_value());
  ASSERT_TRUE(b.handle.has_value());
  const auto hits = retention->Stats().index.hits;

  // It yields: its record waits with its continuation, which it resumes as.
  auto owner = std::make_shared<int>(0);
  retention->Park({.id = b.id, .handle = b.handle}, owner);
  int other = 0;
  EXPECT_FALSE(retention->Unpark(&other).has_value());
  auto resumed = retention->Unpark(owner.get());
  ASSERT_TRUE(resumed.has_value());
  EXPECT_EQ(resumed->id, b.id);
  EXPECT_EQ(resumed->handle, b.handle);
  EXPECT_EQ(retention->Stats().index.hits, hits) << "one lookup per logical request";
  // It yields again; a close of its lineage while it waits covers it.
  retention->Park(std::move(*resumed), owner);
  retention->Close("k1", *b.handle, kT0);
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{1});
  resumed = retention->Unpark(owner.get());
  ASSERT_TRUE(resumed.has_value());
  const auto withheld = Retire(resumed->id, next, Seq(1, 20), branch0, 2, {10, 11}, kT0);
  EXPECT_FALSE(withheld.entry.has_value());
  EXPECT_TRUE(withheld.withheld);

  // A continuation nobody resumes: its record goes with it.
  auto c = Admit(Seq(300, 10), kT0);
  auto gone = std::make_shared<int>(0);
  retention->Park({.id = c.id, .handle = c.handle}, gone);
  gone.reset();
  retention->Sweep(kT0);
  EXPECT_FALSE(retention
                   ->Retire(c.id, std::nullopt, branch0,
                            rt::PublishedBlocks{.claim = 0, .extents = {}, .snapshots = {}}, kT0)
                   .has_value())
      << "its record was dropped";
}

// M6 B2b: a request tracked from its arrival (Track) is admitted from that
// record, its rendered input matched against the closes that arrived while
// it waited; a request that left the queue (its owner gone) and one that
// will make no entry (Forget) leave nothing in the ledger.
TEST_F(ServingRetentionTest, AQueuedRequestTrackedAtArrivalIsCoveredByACloseAndLeaksNothing) {
  const auto prompt = Seq(1, 10);
  auto a = Admit(prompt, kT0);
  ASSERT_TRUE(a.handle.has_value());
  ASSERT_TRUE(Retire(a.id, prompt, Seq(1, 12), branch0, 1, {10}, kT0).entry);
  auto next = Seq(1, 12);
  next.push_back(77);
  const auto arriving = [&] {
    return rt::ArrivingRequest{.scope = "k1",
                               .affinity = std::nullopt,
                               .mode = RetainMode::kRetain,
                               .context_compacted = false};
  };
  const auto admit = [&](const std::vector<std::int32_t>& tokens, const void* arrived) {
    auto admitted = retention->Admit(rt::TrackedRequest{.domain = domain,
                                                        .scope = "k1",
                                                        .tokens = tokens,
                                                        .affinity = std::nullopt,
                                                        .mode = RetainMode::kRetain,
                                                        .context_compacted = false},
                                     arrived, kT0);
    EXPECT_TRUE(admitted.has_value()) << (admitted ? "" : admitted.error());
    return admitted ? std::move(*admitted) : rt::ServingRetention::Admitted{};
  };
  // Queued behind a swap or a slot: its next turn, and one that will leave.
  auto queued = std::make_shared<int>(0);
  auto leaves = std::make_shared<int>(0);
  auto media = std::make_shared<int>(0);
  retention->Track(arriving(), queued, kT0);
  retention->Track(arriving(), leaves, kT0);
  retention->Track(arriving(), media, kT0);
  EXPECT_EQ(retention->tracked(), 3U);

  retention->Close("k1", *a.handle, kT0);
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{1});
  const auto hits = retention->Stats().index.hits;
  // Taken up: admitted from its arrival's record (no second record), covered.
  auto b = admit(next, queued.get());
  EXPECT_FALSE(b.handle.has_value()) << "a closed queued turn gets no handle";
  EXPECT_FALSE(b.lookup.hit.has_value());
  EXPECT_EQ(b.lookup.reason, rt::MissReason::kReleased);
  EXPECT_EQ(retention->Stats().index.hits, hits);
  EXPECT_FALSE(retention->Publishes(b.id));
  const auto withheld = Retire(b.id, next, Seq(1, 20), branch0, 2, {10, 11}, kT0);
  EXPECT_TRUE(withheld.withheld);
  EXPECT_FALSE(withheld.entry.has_value());

  retention->Forget(media.get());  // non-text input: no entry made or used
  leaves.reset();                  // its client left the queue
  retention->Sweep(kT0);
  EXPECT_EQ(retention->tracked(), 0U) << "no record outlives its request";
  EXPECT_EQ(retention->Stats().index.entries[1], 0U);

  // An arrival nobody tracked (or whose record went) is tracked at admission.
  auto fresh = std::make_shared<int>(0);
  auto c = admit(next, fresh.get());
  EXPECT_TRUE(c.handle.has_value()) << "arrived after the close: a new conversation";
  auto processed = next;
  processed.push_back(78);
  EXPECT_TRUE(Retire(c.id, next, processed, branch0, 3, {12}, kT0).entry.has_value());
  EXPECT_EQ(retention->tracked(), 0U);
}

}  // namespace

// R5b2c: an entry whose claim holds its state moves onto the entry store:
// its claim drops, it stays found (its hit names the store's entry, no
// claim), a swap's Departs leaves it, the store ending it ends it with the
// store's reason, and its end otherwise releases its store entry once.
TEST_F(ServingRetentionTest, AnEntryOnTheStoreIsFoundAndEndsWithItsStoreEntry) {
  std::vector<std::uint64_t> released;
  std::vector<std::uint64_t> touched;
  retention->set_drop_spilled([&](std::uint64_t id) { released.push_back(id); });
  retention->set_touch_spilled([&](std::uint64_t id) { touched.push_back(id); });
  const auto own = [&](const std::vector<std::int32_t>& prompt,
                       const std::vector<std::int32_t>& processed, rt::StateHandle claim,
                       std::uint64_t extent) {
    auto a = Admit(prompt, kT0);
    auto retired = retention->Retire(
        a.id,
        rt::Continuation{.publication = {.tokens = processed, .restore = {}, .state = 0},
                         .input_end = prompt.size()},
        branch0,
        rt::PublishedBlocks{.claim = claim, .extents = {extent}, .snapshots = {}, .own = true},
        kT0);
    EXPECT_TRUE(retired.has_value() && retired->entry.has_value());
    return *retired->entry;
  };
  const rt::EntryId ea = own(Seq(1, 10), Seq(1, 12), 1, 10);
  const rt::EntryId eb = own(Seq(100, 10), Seq(100, 12), 2, 20);
  retention->Changed(branch0, rt::SourceChange::kLost);  // both outlive the branch
  EXPECT_EQ(retention->Outlived(&model_tag).size(), 2U);
  // Not an entry that is gone, nor a store entry of 0.
  EXPECT_FALSE(retention->Spilled(9999, 5));
  EXPECT_FALSE(retention->Spilled(ea, 0));
  ASSERT_TRUE(retention->Spilled(ea, 5));
  EXPECT_FALSE(retention->Spilled(ea, 6)) << "its claim is gone: spilled once";
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{1});
  EXPECT_EQ(retention->Stats().retained_bytes, kExtent);
  EXPECT_EQ(retention->Stats().spilled, 1U);
  EXPECT_EQ(retention->Stats().on_store, 1U);
  // The reclaim order no longer sees it: it holds no memory.
  const auto victims = retention->Victims(kT0);
  ASSERT_EQ(victims.size(), 1U);
  EXPECT_EQ(victims[0].id, eb);
  // A hit names the store's entry, with no claim and no branch.
  auto next = Seq(1, 12);
  next.push_back(9);
  const auto hit = retention->Admit(rt::TrackedRequest{.domain = domain,
                                                       .scope = "k1",
                                                       .tokens = next,
                                                       .affinity = std::nullopt,
                                                       .mode = RetainMode::kRetain,
                                                       .context_compacted = false},
                                    kT0);
  ASSERT_TRUE(hit.has_value() && hit->lookup.hit.has_value());
  EXPECT_EQ(hit->lookup.hit->state, 0U);
  EXPECT_FALSE(hit->own);
  EXPECT_EQ(hit->spilled, 5U);
  EXPECT_EQ(hit->count, 12U);
  EXPECT_FALSE(hit->source.has_value());
  EXPECT_EQ(touched, std::vector<std::uint64_t>{5});
  retention->Drop(hit->id);
  // The model leaves residence: the entry on the store stays, the other ends.
  retention->Departs(&model_tag);
  EXPECT_NE(retention->index().Get(ea), nullptr);
  EXPECT_EQ(retention->index().Get(eb), nullptr);
  EXPECT_TRUE(released.empty());
  // The store ends another of its entries: nothing here.
  retention->StoreEnded(77, rt::MissReason::kIntegrityFailure);
  EXPECT_NE(retention->index().Get(ea), nullptr);
  // It ends it (a corrupt block): ended with that reason, never released twice.
  retention->StoreEnded(5, rt::MissReason::kIntegrityFailure);
  EXPECT_EQ(retention->index().Get(ea), nullptr);
  EXPECT_TRUE(released.empty());
  EXPECT_EQ(retention->Stats().ended[static_cast<std::size_t>(rt::MissReason::kIntegrityFailure)],
            1U);
  EXPECT_EQ(retention->Stats().on_store, 0U);
}

// R5b2c: only a hit that refreshes a spilled entry refreshes its store
// record (its idle age across a restart); a no-retain hit, which leaves
// the entry's last refresh alone, touches nothing.
TEST_F(ServingRetentionTest, OnlyAHitThatRefreshesASpilledEntryTouchesItsRecord) {
  std::vector<std::uint64_t> touched;
  retention->set_touch_spilled([&](std::uint64_t id) { touched.push_back(id); });
  auto a = Admit(Seq(1, 10), kT0);
  auto retired = retention->Retire(
      a.id,
      rt::Continuation{.publication = {.tokens = Seq(1, 12), .restore = {}, .state = 0},
                       .input_end = 10},
      branch0, rt::PublishedBlocks{.claim = 1, .extents = {10}, .snapshots = {}, .own = true}, kT0);
  ASSERT_TRUE(retired.has_value() && retired->entry.has_value());
  const rt::EntryId ea = *retired->entry;
  retention->Changed(branch0, rt::SourceChange::kLost);
  ASSERT_TRUE(retention->Spilled(ea, 5));
  auto next = Seq(1, 12);
  next.push_back(9);
  const auto ask = [&](RetainMode mode, Time at) {
    auto hit = retention->Admit(rt::TrackedRequest{.domain = domain,
                                                   .scope = "k1",
                                                   .tokens = next,
                                                   .affinity = std::nullopt,
                                                   .mode = mode,
                                                   .context_compacted = false},
                                at);
    EXPECT_TRUE(hit.has_value() && hit->lookup.hit.has_value() && hit->spilled == 5U);
    if (hit) retention->Drop(hit->id);
  };
  ask(RetainMode::kNoRetain, kT0 + hours(1));
  EXPECT_TRUE(touched.empty()) << "a no-retain hit refreshes nothing";
  EXPECT_EQ(retention->index().Get(ea)->last_refresh, kT0);
  ask(RetainMode::kRetain, kT0 + hours(2));
  EXPECT_EQ(touched, std::vector<std::uint64_t>{5});
}

TEST_F(ServingRetentionTest, EndingAnEntryOnTheStoreReleasesItsStoreEntryOnce) {
  std::vector<std::uint64_t> released;
  retention->set_drop_spilled([&](std::uint64_t id) { released.push_back(id); });
  auto a = Admit(Seq(1, 10), kT0);
  auto retired = retention->Retire(
      a.id,
      rt::Continuation{.publication = {.tokens = Seq(1, 12), .restore = {}, .state = 0},
                       .input_end = 10},
      branch0, rt::PublishedBlocks{.claim = 1, .extents = {10}, .snapshots = {}, .own = true}, kT0);
  ASSERT_TRUE(retired.has_value() && retired->entry.has_value());
  ASSERT_TRUE(retention->Spilled(*retired->entry, 8));
  EXPECT_TRUE(retention->End(*retired->entry, rt::MissReason::kReleased));
  EXPECT_FALSE(retention->End(*retired->entry, rt::MissReason::kReleased));
  EXPECT_EQ(released, std::vector<std::uint64_t>{8});
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{1});
}

// R5b2c: an entry an earlier process kept is registered again with its
// state on the store (its own lineage), found by the same tokens under the
// same domain and scope, never another's; one past its idle cap or that
// does not resume where its input ended is refused.
TEST_F(ServingRetentionTest, AnAdoptedEntryIsFoundUnderItsDomainAndScope) {
  rt::AdoptedEntry adopted{.entry_class = rt::EntryClass::kContinuation,
                           .domain = domain,
                           .tokens = Seq(1, 12),
                           .restore = {},
                           .last_refresh = kT0 - hours(1),
                           .input_end = 10,
                           .scope = "k1",
                           .affinity = std::nullopt};
  auto id = retention->AdoptSpilled(adopted, 42, kT0);
  ASSERT_TRUE(id.has_value()) << id.error();
  EXPECT_EQ(retention->Stats().adopted, 1U);
  auto next = Seq(1, 12);
  next.push_back(9);
  const auto hit = Admit(next, kT0);
  ASSERT_TRUE(hit.lookup.hit.has_value());
  EXPECT_EQ(hit.lookup.hit->entry, *id);
  EXPECT_EQ(hit.spilled, 42U);
  EXPECT_EQ(hit.count, 12U);
  retention->Drop(hit.id);
  // Another scope never sees it; another plan never matches it.
  const auto other = retention->Admit(rt::TrackedRequest{.domain = domain,
                                                         .scope = "k2",
                                                         .tokens = next,
                                                         .affinity = std::nullopt,
                                                         .mode = RetainMode::kRetain,
                                                         .context_compacted = false},
                                      kT0);
  ASSERT_TRUE(other.has_value());
  EXPECT_FALSE(other->lookup.hit.has_value());
  retention->Drop(other->id);
  rt::AdoptedEntry old = adopted;
  old.last_refresh = kT0 - hours(24 * 30);
  EXPECT_FALSE(retention->AdoptSpilled(old, 43, kT0).has_value());
  rt::AdoptedEntry bad = adopted;
  bad.input_end = 13;
  EXPECT_FALSE(retention->AdoptSpilled(bad, 44, kT0).has_value());
  EXPECT_FALSE(retention->AdoptSpilled(adopted, 0, kT0).has_value());
}

TEST(EntryMeta, RoundTripsAndRefusesWhatItIsNot) {
  rt::EntryMeta meta{.entry_class = rt::EntryClass::kContinuation,
                     .domain = {.artifact_id = "art\"x",
                                .plan_id = "plan",
                                .conditioning = {{.position = 3, .digest = "d1"}}},
                     .restore = {.rule = rt::RestorePoints::Rule::kAnyPosition,
                                 .lowest_resume = 2,
                                 .snapshots = {4, 9}},
                     .input_end = 7,
                     .scope = "scope",
                     .affinity = rt::Affinity{.session = {1, 2, 255}, .agent = std::nullopt},
                     .stages = {{.count = 12,
                                 .packed = true,
                                 .shared_blocks = 2,
                                 .private_blocks = 1,
                                 .blocks = {0, 8, 3}}},
                     .conversation = false,
                     .slot = 0,
                     .decoding = {}};
  const std::string text = rt::EncodeEntryMeta(meta);
  auto parsed = rt::ParseEntryMeta(text);
  ASSERT_TRUE(parsed.has_value()) << parsed.error();
  EXPECT_EQ(parsed->entry_class, meta.entry_class);
  EXPECT_EQ(parsed->domain, meta.domain);
  EXPECT_EQ(parsed->restore.lowest_resume, 2U);
  EXPECT_EQ(parsed->restore.snapshots, meta.restore.snapshots);
  EXPECT_EQ(parsed->input_end, 7U);
  EXPECT_EQ(parsed->scope, "scope");
  ASSERT_TRUE(parsed->affinity.has_value());
  EXPECT_EQ(*parsed->affinity, *meta.affinity);
  EXPECT_EQ(parsed->count(), 12U);
  EXPECT_EQ(parsed->stages, meta.stages);
  EXPECT_TRUE(parsed->any_packed());
  EXPECT_FALSE(parsed->conversation);
  meta.affinity->agent = rt::AffinityHash{7};
  meta.entry_class = rt::EntryClass::kPrefix;
  meta.stages[0].packed = false;
  parsed = rt::ParseEntryMeta(rt::EncodeEntryMeta(meta));
  ASSERT_TRUE(parsed.has_value());
  EXPECT_EQ(*parsed->affinity, *meta.affinity);
  EXPECT_EQ(parsed->entry_class, rt::EntryClass::kPrefix);
  EXPECT_FALSE(parsed->any_packed());
  for (const std::string_view bad :
       {std::string_view("not json"), std::string_view("{}"), std::string_view("[]")}) {
    EXPECT_FALSE(rt::ParseEntryMeta(bad).has_value()) << bad;
  }
  std::string extra = text;
  extra.insert(1, R"("x":1,)");
  EXPECT_FALSE(rt::ParseEntryMeta(extra).has_value());
  std::string negative = text;
  negative.replace(negative.find(R"("count":12)"), 11, R"("count":-1)");
  EXPECT_FALSE(rt::ParseEntryMeta(negative).has_value());
  std::string bad_packed = text;
  bad_packed.replace(bad_packed.find(R"("packed":true)"), 13, R"("packed":1)");
  EXPECT_FALSE(rt::ParseEntryMeta(bad_packed).has_value());
  // Multi-stage metadata round-trips and refuses malformed objects.
  meta.stages = {
      {.count = 12, .packed = false, .shared_blocks = 2, .private_blocks = 1, .blocks = {0, 1, 2}},
      {.count = 8, .packed = true, .shared_blocks = 1, .private_blocks = 1, .blocks = {0, 0}}};
  const std::string ms_text = rt::EncodeEntryMeta(meta);
  parsed = rt::ParseEntryMeta(ms_text);
  ASSERT_TRUE(parsed.has_value()) << parsed.error();
  EXPECT_EQ(parsed->stages, meta.stages);
  std::string bad_stage = ms_text;
  bad_stage.replace(bad_stage.find(R"("shared":2)"), 10, R"("shared":-1)");
  EXPECT_FALSE(rt::ParseEntryMeta(bad_stage).has_value());
  std::string extra_stage_field = ms_text;
  const std::size_t pos = extra_stage_field.find(R"("stages":[{)") + 11;
  extra_stage_field.insert(pos, R"("x":1,)");
  EXPECT_FALSE(rt::ParseEntryMeta(extra_stage_field).has_value());
  // Empty stages refused.
  rt::EntryMeta empty_stages = meta;
  empty_stages.stages.clear();
  EXPECT_FALSE(rt::ParseEntryMeta(rt::EncodeEntryMeta(empty_stages)).has_value());
  // Conversation spill metadata round-trips and refuses on retention entries.
  rt::EntryMeta conv = meta;
  conv.conversation = true;
  conv.slot = 2;
  conv.decoding = {1, 2, 3};
  conv.stages[1].lag = 2;
  conv.stages[1].held = {.first = 10, .count = 2, .preceding = 1};
  conv.stages[1].previous = {.first = 8, .count = 2};
  parsed = rt::ParseEntryMeta(rt::EncodeEntryMeta(conv));
  ASSERT_TRUE(parsed.has_value()) << parsed.error();
  EXPECT_TRUE(parsed->conversation);
  EXPECT_EQ(parsed->slot, 2U);
  EXPECT_EQ(parsed->decoding, conv.decoding);
  EXPECT_EQ(parsed->stages, conv.stages);
  auto malformed = rt::EncodeEntryMeta(conv);
  constexpr std::string_view spans = "[10,2,1,8,2,0]";
  ASSERT_NE(malformed.find(spans), std::string::npos);
  malformed.replace(malformed.find(spans), spans.size(), "[10,2,1]");
  EXPECT_FALSE(rt::ParseEntryMeta(malformed));
  conv.stages[1].lag = conv.stages[1].count + 1;
  EXPECT_FALSE(rt::ParseEntryMeta(rt::EncodeEntryMeta(conv)));
  conv.stages[1].lag = 2;
  conv.conversation = false;
  EXPECT_FALSE(rt::ParseEntryMeta(rt::EncodeEntryMeta(conv)).has_value());
}

TEST_F(ServingRetentionTest, PublishPrefixRefreshesAndSurvivesBranchEnd) {
  const auto prefix = Seq(1, 256);
  auto full = prefix;
  full.push_back(999);
  const auto admitted = Admit(full, kT0);
  ASSERT_TRUE(retention->CanPublishPrefix(admitted.id));

  // Publish a detached shared-prefix snapshot entry (own = true, count > 0).
  rt::PublishedBlocks first{
      .claim = 10, .extents = {1}, .snapshots = {}, .own = true, .count = prefix.size()};
  auto made = retention->PublishPrefix(admitted.id, prefix,
                                       {.rule = rt::RestorePoints::Rule::kSnapshots,
                                        .lowest_resume = 0,
                                        .snapshots = {prefix.size()}},
                                       branch0, first, kT0);
  ASSERT_TRUE(made.has_value()) << made.error();
  ASSERT_TRUE(made->has_value());
  EXPECT_EQ(retention->Stats().index.entries[static_cast<std::size_t>(rt::EntryClass::kPrefix)],
            1U);

  // Refreshing without copying hits the existing prefix entry.
  EXPECT_TRUE(retention->RefreshPrefix(admitted.id, prefix, kT0 + std::chrono::seconds(5)));
  // Duplicate PublishPrefix refreshes and drops the duplicate claim.
  rt::PublishedBlocks dup{
      .claim = 11, .extents = {2}, .snapshots = {}, .own = true, .count = prefix.size()};
  auto again = retention->PublishPrefix(admitted.id, prefix,
                                        {.rule = rt::RestorePoints::Rule::kSnapshots,
                                         .lowest_resume = 0,
                                         .snapshots = {prefix.size()}},
                                        branch0, dup, kT0 + std::chrono::seconds(10));
  ASSERT_TRUE(again.has_value()) << again.error();
  EXPECT_FALSE(again->has_value());
  EXPECT_NE(std::ranges::find(dropped, 11U), dropped.end());

  // Resting() returns only continuations (never detached or prefix entries).
  EXPECT_FALSE(retention->Resting(branch0, kT0 + std::chrono::seconds(10)).has_value());

  // A different scope hits the shared-prefix entry.
  const auto other = retention->Admit(rt::TrackedRequest{.domain = domain,
                                                         .scope = "other",
                                                         .tokens = full,
                                                         .affinity = std::nullopt,
                                                         .mode = RetainMode::kRetain,
                                                         .context_compacted = false},
                                      kT0 + std::chrono::seconds(10));
  ASSERT_TRUE(other.has_value());
  ASSERT_TRUE(other->lookup.hit.has_value());
  EXPECT_EQ(other->lookup.hit->entry_class, rt::EntryClass::kPrefix);
  EXPECT_EQ(other->lookup.hit->reuse, prefix.size());
  retention->Drop(other->id);

  // A request that continued a branch may not publish a shared prefix.
  ASSERT_TRUE(
      retention->Retire(admitted.id,
                        rt::Continuation{.publication = {.tokens = full, .restore = {}, .state = 0},
                                         .input_end = 257},
                        branch0, {.claim = 12, .extents = {3}, .snapshots = {}, .own = true}, kT0));
  EXPECT_TRUE(retention->Resting(branch0, kT0).has_value());
  // Ending branch 0 ends its continuation, never the detached prefix entry.
  retention->Changed(branch0, rt::SourceChange::kEnded);
  EXPECT_EQ(retention->Stats().index.entries[static_cast<std::size_t>(rt::EntryClass::kPrefix)],
            1U);
}

// R5b6 (Astra #2): a lookup that starts a new branch and hits a longer
// shared prefix also updates the reclaim stamp and touch_spilled_ for
// shorter spilled prefixes covered by the hit.
TEST_F(ServingRetentionTest, LongerHitRefreshesShorterSpilledPrefix) {
  std::vector<std::uint64_t> touched;
  retention->set_touch_spilled([&](std::uint64_t store_id) { touched.push_back(store_id); });

  const auto short_prefix = Seq(1, 256);
  const auto long_prefix = Seq(1, 320);
  auto prompt = long_prefix;
  prompt.push_back(999);

  const auto a1 = Admit(prompt, kT0);
  auto short_id = retention->PublishPrefix(
      a1.id, short_prefix,
      {.rule = rt::RestorePoints::Rule::kSnapshots,
       .lowest_resume = 0,
       .snapshots = {short_prefix.size()}},
      branch0,
      {.claim = 20, .extents = {20}, .snapshots = {}, .own = true, .count = short_prefix.size()},
      kT0);
  ASSERT_TRUE(short_id.has_value() && short_id->has_value());
  auto long_id = retention->PublishPrefix(
      a1.id, long_prefix,
      {.rule = rt::RestorePoints::Rule::kSnapshots,
       .lowest_resume = 0,
       .snapshots = {long_prefix.size()}},
      branch0,
      {.claim = 21, .extents = {21}, .snapshots = {}, .own = true, .count = long_prefix.size()},
      kT0);
  ASSERT_TRUE(long_id.has_value() && long_id->has_value());
  ASSERT_TRUE(retention->Spilled(**short_id, 101));
  ASSERT_TRUE(retention->Spilled(**long_id, 202));
  retention->Drop(a1.id);

  // Another scope hits the longer prefix: both store records must be touched.
  const auto a2 = retention->Admit(rt::TrackedRequest{.domain = domain,
                                                      .scope = "other",
                                                      .tokens = prompt,
                                                      .affinity = std::nullopt,
                                                      .mode = RetainMode::kRetain,
                                                      .context_compacted = false},
                                   kT0 + std::chrono::seconds(30));
  ASSERT_TRUE(a2.has_value());
  ASSERT_TRUE(a2->lookup.hit.has_value());
  EXPECT_EQ(a2->lookup.hit->entry, **long_id);
  EXPECT_NE(std::ranges::find(touched, 101U), touched.end());
  EXPECT_NE(std::ranges::find(touched, 202U), touched.end());
  retention->Drop(a2->id);
}

TEST_F(ServingRetentionTest, FindPrefixReturnsLongestMatchingInVramOrSpilledEntry) {
  std::vector<std::uint64_t> touched;
  retention->set_touch_spilled([&](std::uint64_t store_id) { touched.push_back(store_id); });

  const auto short_prefix = Seq(10, 256);
  const auto long_prefix = Seq(10, 320);
  auto prompt = long_prefix;
  prompt.push_back(777);

  // Nothing published yet.
  EXPECT_FALSE(retention->FindPrefix(domain, prompt, kT0).has_value());

  const auto a1 = Admit(prompt, kT0);
  auto short_id = retention->PublishPrefix(
      a1.id, short_prefix,
      {.rule = rt::RestorePoints::Rule::kSnapshots,
       .lowest_resume = 0,
       .snapshots = {short_prefix.size()}},
      branch0,
      {.claim = 30, .extents = {30}, .snapshots = {}, .own = true, .count = short_prefix.size()},
      kT0);
  ASSERT_TRUE(short_id.has_value() && short_id->has_value());
  auto long_id = retention->PublishPrefix(
      a1.id, long_prefix,
      {.rule = rt::RestorePoints::Rule::kSnapshots,
       .lowest_resume = 0,
       .snapshots = {long_prefix.size()}},
      branch0,
      {.claim = 31, .extents = {31}, .snapshots = {}, .own = true, .count = long_prefix.size()},
      kT0);
  ASSERT_TRUE(long_id.has_value() && long_id->has_value());
  retention->Drop(a1.id);

  // Exact-length prompt leaves no trailing token to compute, so only the
  // shorter prefix is reusable.
  auto exact_hit = retention->FindPrefix(domain, long_prefix, kT0);
  ASSERT_TRUE(exact_hit.has_value());
  EXPECT_EQ(exact_hit->entry, **short_id);
  EXPECT_EQ(exact_hit->claim, 30U);
  EXPECT_EQ(exact_hit->length, short_prefix.size());

  // Prompt strictly longer than long_prefix hits long_prefix in VRAM.
  auto hit = retention->FindPrefix(domain, prompt, kT0);
  ASSERT_TRUE(hit.has_value());
  EXPECT_EQ(hit->entry, **long_id);
  EXPECT_EQ(hit->claim, 31U);
  EXPECT_EQ(hit->length, long_prefix.size());
  EXPECT_EQ(hit->count, long_prefix.size());
  EXPECT_EQ(hit->spilled, 0U);

  // Different domain misses.
  rt::PrefixDomain other_domain = domain;
  other_domain.artifact_id = "other-model";
  EXPECT_FALSE(retention->FindPrefix(other_domain, prompt, kT0).has_value());

  // Spilled entry returns store id with claim == 0 without mutating/touching
  // the spill store, and allow_spilled=false falls back to the shorter in-VRAM
  // entry.
  ASSERT_TRUE(retention->Spilled(**long_id, 505));
  auto spilled_hit = retention->FindPrefix(domain, prompt, kT0 + std::chrono::hours(100));
  ASSERT_TRUE(spilled_hit.has_value());
  EXPECT_EQ(spilled_hit->entry, **long_id);
  EXPECT_EQ(spilled_hit->claim, 0U);
  EXPECT_EQ(spilled_hit->spilled, 505U);
  EXPECT_TRUE(touched.empty()) << "FindPrefix must remain read-only";

  auto vram_fallback =
      retention->FindPrefix(domain, prompt, kT0 + std::chrono::seconds(5), /*allow_spilled=*/false);
  ASSERT_TRUE(vram_fallback.has_value());
  EXPECT_EQ(vram_fallback->entry, **short_id);
  EXPECT_EQ(vram_fallback->claim, 30U);
  EXPECT_EQ(vram_fallback->spilled, 0U);

  // Polling at kT0 + 100h must not have refreshed last_refresh (default idle
  // is 168h).
  EXPECT_FALSE(retention->FindPrefix(domain, prompt, kT0 + std::chrono::hours(170)).has_value());
}

TEST_F(ServingRetentionTest, ScopedSnapshotIsScopeIsolatedAndNeverGlobalPrefix) {
  const auto stable = Seq(1, 256);
  auto input = stable;
  for (std::int32_t t = 500; t < 544; ++t) input.push_back(t);  // 300 tokens
  auto turn0 = input;
  turn0.push_back(900);  // 1 generated token

  const auto a0 = Admit(turn0, kT0);
  ASSERT_TRUE(retention->CanPublishScopedSnapshot(a0.id));
  auto scoped_id = retention->PublishScopedSnapshot(
      a0.id, stable,
      {.rule = rt::RestorePoints::Rule::kSnapshots,
       .lowest_resume = 0,
       .snapshots = {stable.size()}},
      branch0,
      {.claim = 100, .extents = {10, 11}, .snapshots = {}, .own = true, .count = stable.size()},
      kT0);
  ASSERT_TRUE(scoped_id.has_value()) << scoped_id.error();
  ASSERT_TRUE(scoped_id->has_value());

  ASSERT_TRUE(retention->Retire(
      a0.id,
      rt::Continuation{.publication = {.tokens = turn0,
                                       .restore = {.rule = rt::RestorePoints::Rule::kSnapshots,
                                                   .lowest_resume = 0,
                                                   .snapshots = {input.size()}},
                                       .state = 0},
                       .input_end = input.size()},
      branch0,
      {.claim = 101, .extents = {10, 12}, .snapshots = {}, .own = true, .count = input.size()},
      kT0));

  EXPECT_EQ(retention->Stats().index.entries[static_cast<std::size_t>(rt::EntryClass::kPrefix)],
            0U)
      << "stable_boundary_ must never enter global kPrefix (D-055)";
  EXPECT_EQ(
      retention->Stats().index.entries[static_cast<std::size_t>(rt::EntryClass::kContinuation)],
      2U);
  EXPECT_EQ(retention->Stats().retained_bytes, 3U * kExtent);

  // Branch diverging right after stable_boundary_ hits in-VRAM in the same scope.
  auto branch_q = [&](std::int32_t tail) {
    auto q = stable;
    for (std::int32_t t = 0; t < 16; ++t) q.push_back(tail + t);
    return q;
  };
  const auto q1 = branch_q(700);
  EXPECT_FALSE(retention->FindPrefix(domain, q1, kT0).has_value());

  const auto a1 = Admit(q1, kT0 + std::chrono::seconds(1));
  ASSERT_TRUE(a1.lookup.hit.has_value());
  EXPECT_EQ(a1.lookup.hit->entry_class, rt::EntryClass::kContinuation);
  EXPECT_EQ(a1.lookup.hit->entry, **scoped_id);
  EXPECT_EQ(a1.lookup.hit->reuse, stable.size());
  EXPECT_TRUE(a1.lookup.hit->continues);
  EXPECT_TRUE(a1.own);
  EXPECT_EQ(a1.lookup.hit->state, 100U);
  EXPECT_EQ(a1.count, stable.size());
  EXPECT_EQ(a1.spilled, 0U);
  // Retiring branch 1 marks the scoped snapshot superseded (with grace) without removing it.
  ASSERT_TRUE(retention->Retire(
      a1.id,
      rt::Continuation{.publication = {.tokens = q1,
                                       .restore = {.rule = rt::RestorePoints::Rule::kSnapshots,
                                                   .lowest_resume = 0,
                                                   .snapshots = {q1.size()}},
                                       .state = 0},
                       .input_end = q1.size()},
      branch0,
      {.claim = 102, .extents = {10, 13}, .snapshots = {}, .own = true, .count = q1.size()},
      kT0 + std::chrono::seconds(1)));

  // Second and third branches in the same scope still hit the scoped snapshot in-VRAM.
  for (std::int32_t tail : {800, 900}) {
    const auto q = branch_q(tail);
    const auto ax = Admit(q, kT0 + std::chrono::seconds(2));
    ASSERT_TRUE(ax.lookup.hit.has_value());
    EXPECT_EQ(ax.lookup.hit->entry, **scoped_id);
    EXPECT_EQ(ax.lookup.hit->reuse, stable.size());
    EXPECT_EQ(ax.lookup.hit->state, 100U);
    EXPECT_EQ(ax.spilled, 0U);
    retention->Drop(ax.id);
  }

  // Cross-scope caller sending identical [D + Q_1] must NOT hit (D-055).
  const auto other = retention->Admit(rt::TrackedRequest{.domain = domain,
                                                         .scope = "other",
                                                         .tokens = q1,
                                                         .affinity = std::nullopt,
                                                         .mode = RetainMode::kRetain,
                                                         .context_compacted = false},
                                      kT0 + std::chrono::seconds(2));
  ASSERT_TRUE(other.has_value());
  EXPECT_FALSE(other->lookup.hit.has_value()) << "cross-scope must not see scoped snapshot";
  retention->Drop(other->id);

  // Closing from a foreign scope does nothing; owning scope ("k1") releases all
  // three entries (scoped snapshot, turn0 input_end, and branch1 input_end).
  ASSERT_TRUE(a0.handle.has_value());
  retention->Close("foreign-scope", *a0.handle, kT0 + std::chrono::seconds(3));
  EXPECT_EQ(
      retention->Stats().index.entries[static_cast<std::size_t>(rt::EntryClass::kContinuation)],
      3U);
  retention->Close("k1", *a0.handle, kT0 + std::chrono::seconds(3));
  EXPECT_EQ(
      retention->Stats().index.entries[static_cast<std::size_t>(rt::EntryClass::kContinuation)],
      0U);
  EXPECT_EQ(retention->Stats().retained_bytes, 0U);
  EXPECT_NE(std::ranges::find(dropped, 100U), dropped.end());
  EXPECT_NE(std::ranges::find(dropped, 101U), dropped.end());
  EXPECT_NE(std::ranges::find(dropped, 102U), dropped.end());
}

TEST_F(ServingRetentionTest, ScopedSnapshotRespectsNoRetainRefreshesInVramAndFreesOnCapZero) {
  const auto stable = Seq(20, 256);
  auto prompt = stable;
  prompt.push_back(999);

  // kNoRetain and kFinal must never publish a scoped snapshot (and drop passed claims).
  for (const auto mode : {RetainMode::kNoRetain, RetainMode::kFinal}) {
    const auto a = retention->Admit(rt::TrackedRequest{.domain = domain,
                                                       .scope = "scope-a",
                                                       .tokens = prompt,
                                                       .affinity = std::nullopt,
                                                       .mode = mode,
                                                       .context_compacted = false},
                                    kT0);
    ASSERT_TRUE(a.has_value());
    EXPECT_FALSE(retention->CanPublishScopedSnapshot(a->id));
    const rt::StateHandle claim = mode == RetainMode::kNoRetain ? 200U : 201U;
    auto res = retention->PublishScopedSnapshot(
        a->id, stable,
        {.rule = rt::RestorePoints::Rule::kSnapshots,
         .lowest_resume = 0,
         .snapshots = {stable.size()}},
        branch0,
        {.claim = claim, .extents = {20}, .snapshots = {}, .own = true, .count = stable.size()},
        kT0);
    EXPECT_FALSE(res.has_value());
    EXPECT_NE(std::ranges::find(dropped, claim), dropped.end());
    retention->Drop(a->id);
  }
  EXPECT_EQ(
      retention->Stats().index.entries[static_cast<std::size_t>(rt::EntryClass::kContinuation)],
      0U);

  // Retaining request publishes once, refreshes duplicate in-VRAM without new claim,
  // and spilled duplicate does not satisfy RefreshScopedSnapshot.
  const auto a1 = Admit(prompt, kT0);
  auto id1 = retention->PublishScopedSnapshot(
      a1.id, stable,
      {.rule = rt::RestorePoints::Rule::kSnapshots,
       .lowest_resume = 0,
       .snapshots = {stable.size()}},
      branch0,
      {.claim = 210, .extents = {21}, .snapshots = {}, .own = true, .count = stable.size()}, kT0);
  ASSERT_TRUE(id1.has_value() && id1->has_value());
  EXPECT_TRUE(retention->RefreshScopedSnapshot(a1.id, stable, kT0 + std::chrono::seconds(5)));
  auto dup = retention->PublishScopedSnapshot(
      a1.id, stable,
      {.rule = rt::RestorePoints::Rule::kSnapshots,
       .lowest_resume = 0,
       .snapshots = {stable.size()}},
      branch0,
      {.claim = 211, .extents = {22}, .snapshots = {}, .own = true, .count = stable.size()},
      kT0 + std::chrono::seconds(6));
  ASSERT_TRUE(dup.has_value());
  EXPECT_FALSE(dup->has_value());
  EXPECT_NE(std::ranges::find(dropped, 211U), dropped.end());

  ASSERT_TRUE(retention->Spilled(**id1, 909));
  EXPECT_FALSE(retention->RefreshScopedSnapshot(a1.id, stable, kT0 + std::chrono::seconds(7)));
  auto id2 = retention->PublishScopedSnapshot(
      a1.id, stable,
      {.rule = rt::RestorePoints::Rule::kSnapshots,
       .lowest_resume = 0,
       .snapshots = {stable.size()}},
      branch0,
      {.claim = 212, .extents = {23}, .snapshots = {}, .own = true, .count = stable.size()},
      kT0 + std::chrono::seconds(8));
  ASSERT_TRUE(id2.has_value() && id2->has_value());
  retention->Drop(a1.id);

  // Eviction via zero retained cap cleanly releases all in-VRAM claims.
  retention->set_retained_cap(0, kT0 + std::chrono::seconds(9));
  EXPECT_EQ(retention->Stats().retained_bytes, 0U);
  EXPECT_NE(std::ranges::find(dropped, 212U), dropped.end());
}

TEST_F(ServingRetentionTest, ScopedSnapshotAllowedWhenContinuingAndDoesNotSupersedeTip) {
  const auto turn0 = Seq(30, 260);
  const auto a0 = Admit(turn0, kT0);
  ASSERT_TRUE(retention->Retire(
      a0.id,
      rt::Continuation{.publication = {.tokens = turn0,
                                       .restore = {.rule = rt::RestorePoints::Rule::kSnapshots,
                                                   .lowest_resume = 0,
                                                   .snapshots = {turn0.size()}},
                                       .state = 0},
                       .input_end = turn0.size()},
      branch0,
      {.claim = 300, .extents = {30}, .snapshots = {}, .own = true, .count = turn0.size()}, kT0));

  auto turn1_stable = turn0;
  for (std::int32_t t = 500; t < 540; ++t) turn1_stable.push_back(t);  // 300 tokens
  auto turn1 = turn1_stable;
  turn1.push_back(999);
  const auto a1 = Admit(turn1, kT0 + std::chrono::seconds(1));
  ASSERT_TRUE(a1.lookup.hit.has_value());
  ASSERT_TRUE(a1.lookup.hit->continues);
  const rt::EntryId prev_tip = a1.lookup.hit->entry;
  ASSERT_TRUE(retention->CanPublishScopedSnapshot(a1.id));

  auto snap = retention->PublishScopedSnapshot(
      a1.id, turn1_stable,
      {.rule = rt::RestorePoints::Rule::kSnapshots,
       .lowest_resume = 0,
       .snapshots = {turn1_stable.size()}},
      branch0,
      {.claim = 301, .extents = {31}, .snapshots = {}, .own = true, .count = turn1_stable.size()},
      kT0 + std::chrono::seconds(1));
  ASSERT_TRUE(snap.has_value() && snap->has_value());
  // Previous tip stays active until turn1 actually retires.
  const rt::RetainedEntry* prev = retention->index().Get(prev_tip);
  ASSERT_NE(prev, nullptr);
  EXPECT_TRUE(prev->tip);
  retention->Drop(a1.id);
}
