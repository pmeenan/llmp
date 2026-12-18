// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// ServingRetention (M6 R4): admission's lookup names the hit's source
// branch; retirement publishes with the branch's claim, or drops it; the
// M_state cap refuses a publication instead of over-committing (counted
// only where the ledger would publish); a source's lost state ends its
// entries and a spill drops only their claims; an entry's snapshot restore
// points end with the checkpoints they rest on; a yielded request's record
// waits parked, admitted once; every ended entry's claim is dropped exactly
// once.

#include "runtime/retention_serving.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <vector>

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

  // A cap of two extents: a third distinct extent is refused, not over-committed.
  Make(2 * kExtent);
  auto a = Admit(Seq(1, 10), kT0);
  ASSERT_TRUE(Retire(a.id, Seq(1, 10), Seq(1, 12), branch0, 1, {10, 11}, kT0).entry);
  EXPECT_TRUE(retention->Fits(std::vector<std::uint64_t>{10, 11}));
  EXPECT_FALSE(retention->Fits(std::vector<std::uint64_t>{12}));
  EXPECT_TRUE(retention->Fits(std::vector<std::uint64_t>{11, 10, 11}));
  EXPECT_FALSE(retention->Fits(std::vector<std::uint64_t>{12, 12}));
  auto b = Admit(Seq(100, 10), kT0);
  const auto refused = Retire(b.id, Seq(100, 10), Seq(100, 12), branch1, 2, {12}, kT0);
  EXPECT_FALSE(refused.entry.has_value());
  EXPECT_EQ(dropped, std::vector<rt::StateHandle>{2});
  EXPECT_EQ(retention->Stats().refused, 1U);
  EXPECT_EQ(retention->Stats().retained_bytes, 2 * kExtent);
  // An entry without blocks (state shorter than an extent) always fits.
  auto c = Admit(Seq(200, 10), kT0);
  EXPECT_TRUE(Retire(c.id, Seq(200, 10), Seq(200, 12), branch1, 0, {}, kT0).entry.has_value());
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

}  // namespace
