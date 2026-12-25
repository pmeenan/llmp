// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The commitment ledger against D-050's worked cases
// (docs/reservation-policy.md#worked-cases-and-implementation-gates), and
// the victim-selection baseline.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "catalog/catalog.h"
#include "expected_error.h"
#include "memory/commitment.h"
#include "memory/materialize.h"
#include "memory/reclaim.h"
#include "memory/reclaim_explain.h"
#include "memory/victims.h"

namespace {

using llmp::base::Bytes;
using llmp::test_support::Failed;
using llmp::base::operator""_MiB;
using llmp::catalog::Catalog;
using llmp::catalog::ExtentId;
using llmp::catalog::MemoryClass;
using llmp::catalog::Recovery;
using llmp::memory::CommitmentError;
using llmp::memory::CommitmentLedger;
using llmp::memory::Envelope;
using llmp::memory::GrantId;
using ::testing::ElementsAre;

Envelope E(std::uint64_t retained, std::uint64_t phase) {
  return {.retained = Bytes(retained), .phase = Bytes(phase)};
}

constexpr llmp::catalog::DomainId kSpark(0, 1);
constexpr llmp::catalog::DomainId kSparkB(1, 1);
constexpr Bytes kBudget = 1024_MiB;

llmp::memory::CommitmentTotals Totals(const CommitmentLedger& ledger) {
  const auto totals = ledger.Totals(kSpark);
  EXPECT_TRUE(totals.has_value());
  return totals.value_or(llmp::memory::CommitmentTotals{});
}

CommitmentLedger Ledger(std::uint64_t budget) {
  CommitmentLedger ledger;
  EXPECT_TRUE(ledger.AddDomain(kSpark, Bytes(budget)).has_value());
  return ledger;
}

// B=100, F=10, J=0: A and B (R=20, E=50) fit serially; a third (1, 1) is
// deferred; (41, 50) is impossible even alone.
TEST(CommitmentLedger, TheWorkedCases) {
  CommitmentLedger ledger = Ledger(100);
  ASSERT_TRUE(ledger.AddFixed(kSpark, Bytes(10)).has_value());
  const GrantId a = ledger.Grant(kSpark, E(20, 50)).value();
  const GrantId b = ledger.Grant(kSpark, E(20, 50)).value();
  EXPECT_EQ(Totals(ledger).required, Bytes(100));
  EXPECT_EQ(Failed(ledger.Grant(kSpark, E(1, 1))), CommitmentError::kDoesNotFit);
  // Both phases at once would need 10 + 40 + 100.
  const std::vector<GrantId> cohort = {a, b};
  EXPECT_EQ(Failed(ledger.SetCohort(kSpark, cohort)), CommitmentError::kDoesNotFit);
  const std::vector<GrantId> alone = {a};
  EXPECT_TRUE(ledger.SetCohort(kSpark, alone).has_value());

  CommitmentLedger empty = Ledger(100);
  ASSERT_TRUE(empty.AddFixed(kSpark, Bytes(10)).has_value());
  EXPECT_EQ(Failed(empty.Grant(kSpark, E(41, 50))), CommitmentError::kDoesNotFit);
}

TEST(CommitmentLedger, ReplacementIsAtomicAndRetirementNeverRefused) {
  CommitmentLedger ledger = Ledger(100);
  const GrantId a = ledger.Grant(kSpark, E(20, 50)).value();
  EXPECT_EQ(Failed(ledger.Replace(a, E(60, 50))), CommitmentError::kDoesNotFit);
  EXPECT_EQ(ledger.EnvelopeOf(a).value_or(Envelope{}).retained, Bytes(20));  // the old grant stands
  ASSERT_TRUE(ledger.Replace(a, E(30, 50)).has_value());
  EXPECT_EQ(Totals(ledger).required, Bytes(80));
  ASSERT_TRUE(ledger.Retire(a).has_value());
  EXPECT_EQ(Failed(ledger.Retire(a)), CommitmentError::kUnknownGrant);
  EXPECT_EQ(Failed(ledger.Replace(a, E(1, 1))), CommitmentError::kUnknownGrant);
  EXPECT_EQ(Totals(ledger).required, Bytes(0));
}

// Every change is checked against the active cohort, not only the serial
// rule (docs/reservation-policy.md: "recheck the serial and any
// active-cohort inequalities").
TEST(CommitmentLedger, ChangesAreCheckedAgainstTheActiveCohort) {
  CommitmentLedger ledger = Ledger(100);
  const GrantId a = ledger.Grant(kSpark, E(0, 40)).value();
  const GrantId b = ledger.Grant(kSpark, E(0, 40)).value();
  const std::vector<GrantId> both = {a, b};
  ASSERT_TRUE(ledger.SetCohort(kSpark, both).has_value());
  EXPECT_EQ(Failed(ledger.Replace(a, E(0, 70))), CommitmentError::kDoesNotFit);  // 70 + 40
  EXPECT_EQ(Failed(ledger.AddFixed(kSpark, Bytes(21))), CommitmentError::kDoesNotFit);
  EXPECT_EQ(Failed(ledger.SetBudget(kSpark, Bytes(79))), CommitmentError::kDoesNotFit);
  // Retiring a member leaves the cohort, and never fails.
  ASSERT_TRUE(ledger.Retire(b).has_value());
  EXPECT_EQ(Totals(ledger).cohort_phase, Bytes(40));
  EXPECT_TRUE(ledger.Replace(a, E(0, 70)).has_value());
}

// A budget reduction waits or is refused; it never drops below claims.
TEST(CommitmentLedger, TheBudgetNeverDropsBelowClaims) {
  CommitmentLedger ledger = Ledger(100);
  ASSERT_TRUE(ledger.AddBackground(kSpark, Bytes(10)).has_value());
  ASSERT_TRUE(ledger.Grant(kSpark, E(20, 50)).has_value());
  EXPECT_EQ(Failed(ledger.SetBudget(kSpark, Bytes(79))), CommitmentError::kDoesNotFit);
  EXPECT_EQ(Totals(ledger).budget, Bytes(100));
  ASSERT_TRUE(ledger.SetBudget(kSpark, Bytes(80)).has_value());
  // F and J increases are checked too; releases are not.
  EXPECT_EQ(Failed(ledger.AddFixed(kSpark, Bytes(1))), CommitmentError::kDoesNotFit);
  EXPECT_EQ(Failed(ledger.AddBackground(kSpark, Bytes(1))), CommitmentError::kDoesNotFit);
  ASSERT_TRUE(ledger.ReleaseBackground(kSpark, Bytes(10)).has_value());
  EXPECT_EQ(Failed(ledger.ReleaseBackground(kSpark, Bytes(1))), CommitmentError::kUnderflow);
  EXPECT_EQ(Failed(ledger.ReleaseFixed(kSpark, Bytes(1))), CommitmentError::kUnderflow);
}

TEST(CommitmentLedger, ArithmeticOverflowIsRefused) {
  CommitmentLedger ledger = Ledger(UINT64_MAX);
  ASSERT_TRUE(ledger.Grant(kSpark, E(UINT64_MAX - 1, 1)).has_value());
  EXPECT_EQ(Failed(ledger.Grant(kSpark, E(1, 0))), CommitmentError::kOverflow);
  EXPECT_EQ(Failed(ledger.AddFixed(kSpark, Bytes(UINT64_MAX))), CommitmentError::kOverflow);
}

TEST(CommitmentLedger, ResumptionOverflowDefersAChangeThatFitsNow) {
  CommitmentLedger ledger = Ledger(UINT64_MAX);
  const GrantId paused = ledger.Grant(kSpark, E(0, UINT64_MAX - 10)).value();
  const GrantId peer = ledger.Grant(kSpark, E(0, 10)).value();
  const GrantId substitute = ledger.Grant(kSpark, E(0, 1)).value();
  const std::vector<GrantId> running = {peer, substitute};
  const std::vector<GrantId> resuming = {paused, peer};
  ASSERT_TRUE(ledger.SetCohort(kSpark, running).has_value());
  ASSERT_TRUE(ledger.SetResumption(kSpark, resuming, substitute).has_value());
  EXPECT_EQ(Failed(ledger.Replace(peer, E(0, 20))), CommitmentError::kBreaksResumption);
  const auto envelope = ledger.EnvelopeOf(peer);
  ASSERT_TRUE(envelope.has_value());
  EXPECT_EQ(envelope.value_or(Envelope{}).phase, Bytes(10));
}

// Domains are separate budgets, and a grant belongs to one of them.
TEST(CommitmentLedger, DomainsAreSeparate) {
  CommitmentLedger ledger = Ledger(100);
  ASSERT_TRUE(ledger.AddDomain(kSparkB, Bytes(50)).has_value());
  EXPECT_EQ(Failed(ledger.AddDomain(kSparkB, Bytes(50))), CommitmentError::kUnknownDomain);
  const GrantId here = ledger.Grant(kSpark, E(0, 80)).value();
  EXPECT_EQ(Failed(ledger.Grant(kSparkB, E(0, 80))), CommitmentError::kDoesNotFit);
  const GrantId there = ledger.Grant(kSparkB, E(0, 40)).value();
  EXPECT_NE(here, there);
  EXPECT_EQ(ledger.DomainOf(there), kSparkB);
  const std::vector<GrantId> mixed = {here, there};
  EXPECT_EQ(Failed(ledger.SetCohort(kSpark, mixed)), CommitmentError::kUnknownGrant);
  const std::vector<GrantId> twice = {here, here};
  EXPECT_EQ(Failed(ledger.SetCohort(kSpark, twice)), CommitmentError::kUnknownGrant);
  EXPECT_EQ(Failed(ledger.Grant(llmp::catalog::DomainId(9, 1), E(1, 1))),
            CommitmentError::kUnknownDomain);
}

class VictimTest : public ::testing::Test {
 protected:
  void SetUp() override { domain_ = catalog_.AddDomain("spark"); }

  ExtentId Resident(MemoryClass memory_class, Recovery recovery, std::uint32_t chunk,
                    std::uint64_t used) {
    llmp::catalog::ExtentDescriptor descriptor{.domain = domain_,
                                               .memory_class = memory_class,
                                               .recovery = recovery,
                                               .size = 2_MiB,
                                               .content = {}};
    descriptor.content.chunk = chunk;
    const ExtentId extent = catalog_.AddExtent(descriptor).value();
    const auto ticket = catalog_.BeginLoad(extent, kBudget).value();
    EXPECT_TRUE(catalog_.CompleteLoad(ticket).has_value());
    if (used != 0) {
      const std::vector<ExtentId> only = {extent};
      const auto lease = catalog_.AcquireLease(catalog_.ClosureOfExtents(only).value()).value();
      EXPECT_TRUE(catalog_.RecordUse(lease, used).has_value());
      EXPECT_TRUE(catalog_.ReleaseLease(lease).has_value());
    }
    return extent;
  }

  Catalog catalog_;
  llmp::catalog::DomainId domain_;
};

TEST_F(VictimTest, DiscardedFirstThenLeastRecentlyUsedThenContent) {
  const ExtentId recent = Resident(MemoryClass::kWeights, Recovery::kFromArtifact, 0, 9);
  const ExtentId old_b = Resident(MemoryClass::kWeights, Recovery::kFromArtifact, 5, 2);
  const ExtentId old_a = Resident(MemoryClass::kWeights, Recovery::kFromArtifact, 3, 2);
  const ExtentId scratch = Resident(MemoryClass::kScratch, Recovery::kDiscardable, 0, 20);
  const ExtentId never = Resident(MemoryClass::kWeights, Recovery::kFromArtifact, 7, 0);
  auto plan = llmp::memory::SelectVictims(catalog_, domain_, 10_MiB);
  std::vector<ExtentId> order;
  order.reserve(plan.victims.size());
  for (const auto& victim : plan.victims) {
    order.push_back(victim.extent);
  }
  EXPECT_THAT(order, ElementsAre(scratch, never, old_a, old_b, recent));
  EXPECT_TRUE(plan.sufficient);
  EXPECT_EQ(plan.credited, 10_MiB);
  EXPECT_EQ(plan.passed_over, 0U);
  // Only what is needed; the rest are passed over.
  plan = llmp::memory::SelectVictims(catalog_, domain_, 3_MiB);
  ASSERT_EQ(plan.victims.size(), 2U);
  EXPECT_EQ(plan.passed_over, 3U);
  EXPECT_EQ(plan.victims[0].memory_class, MemoryClass::kScratch);
}

TEST_F(VictimTest, NeverHeldPinnedOrProtected) {
  const ExtentId leased = Resident(MemoryClass::kWeights, Recovery::kFromArtifact, 0, 1);
  const ExtentId state = Resident(MemoryClass::kLiveState, Recovery::kPreserve, 1, 1);
  const ExtentId pending = Resident(MemoryClass::kWeights, Recovery::kFromArtifact, 2, 1);
  const ExtentId free = Resident(MemoryClass::kWeights, Recovery::kFromArtifact, 3, 1);
  const std::vector<ExtentId> only = {leased};
  (void)catalog_.AcquireLease(catalog_.ClosureOfExtents(only).value()).value();
  (void)catalog_
      .AddExtent({.domain = domain_,
                  .memory_class = MemoryClass::kUnknown,
                  .recovery = Recovery::kPinned,
                  .size = 2_MiB,
                  .content = {}},
                 /*resident=*/true)
      .value();
  (void)state;
  const std::vector<ExtentId> protect = {pending};
  const auto plan = llmp::memory::SelectVictims(catalog_, domain_, 8_MiB, protect);
  ASSERT_EQ(plan.victims.size(), 1U);
  EXPECT_EQ(plan.victims[0].extent, free);
  EXPECT_FALSE(plan.sufficient);  // not enough: nothing should be evicted for it
}

TEST_F(VictimTest, TheChoiceIsDeterministic) {
  for (std::uint32_t chunk = 0; chunk < 16; ++chunk) {
    (void)Resident(MemoryClass::kWeights, Recovery::kFromArtifact, 15 - chunk, 1);
  }
  const auto first = llmp::memory::SelectVictims(catalog_, domain_, 8_MiB);
  const auto second = llmp::memory::SelectVictims(catalog_, domain_, 8_MiB);
  ASSERT_EQ(first.victims.size(), 4U);
  for (std::size_t i = 0; i < first.victims.size(); ++i) {
    EXPECT_EQ(first.victims[i].extent, second.victims[i].extent);
    EXPECT_EQ(catalog_.Describe(first.victims[i].extent).value().descriptor.content.chunk, i);
  }
}

class MaterializeTest : public VictimTest {
 protected:
  ExtentId Absent(std::uint32_t chunk) {
    llmp::catalog::ExtentDescriptor descriptor{.domain = domain_,
                                               .memory_class = MemoryClass::kWeights,
                                               .recovery = Recovery::kFromArtifact,
                                               .size = 2_MiB,
                                               .content = {}};
    descriptor.content.chunk = chunk;
    return catalog_.AddExtent(descriptor).value();
  }

  llmp::catalog::Closure Of(const std::vector<ExtentId>& extents) {
    return catalog_.ClosureOfExtents(extents).value();
  }
};

TEST_F(MaterializeTest, AResidentClosureIsReady) {
  const ExtentId a = Resident(MemoryClass::kWeights, Recovery::kFromArtifact, 0, 1);
  const auto plan = llmp::memory::PlanMaterialization(catalog_, domain_, 2_MiB, Of({a}));
  EXPECT_TRUE(plan.feasible);
  EXPECT_TRUE(plan.ready);
  EXPECT_EQ(plan.missing, Bytes());
}

// Only the missing dependencies are materialized, and victims are chosen
// only for the shortfall against B, never from the closure or protected.
TEST_F(MaterializeTest, OnlyTheShortfallIsReclaimed) {
  const ExtentId needed = Resident(MemoryClass::kWeights, Recovery::kFromArtifact, 0, 1);
  const ExtentId kept = Resident(MemoryClass::kWeights, Recovery::kFromArtifact, 1, 2);
  const ExtentId old = Resident(MemoryClass::kWeights, Recovery::kFromArtifact, 2, 3);
  const ExtentId newer = Resident(MemoryClass::kWeights, Recovery::kFromArtifact, 3, 4);
  const ExtentId x = Absent(10);
  const ExtentId y = Absent(11);
  const std::vector<ExtentId> protect = {kept};
  // 8 MiB occupied, 4 MiB missing, B = 10 MiB: 2 MiB short.
  auto plan =
      llmp::memory::PlanMaterialization(catalog_, domain_, 10_MiB, Of({needed, x, y}), protect);
  EXPECT_THAT(plan.load, ElementsAre(x, y));
  EXPECT_EQ(plan.missing, 4_MiB);
  EXPECT_EQ(plan.shortfall, 2_MiB);
  ASSERT_EQ(plan.victims.victims.size(), 1U);
  EXPECT_EQ(plan.victims.victims[0].extent, old);  // not `needed` (older) or `kept`
  EXPECT_TRUE(plan.feasible);
  EXPECT_FALSE(plan.ready);
  // Loads wait for the victim's eviction to complete.
  EXPECT_EQ(catalog_.BeginLoad(x, 10_MiB).value_or(llmp::catalog::Ticket{}).extent, x);
  EXPECT_EQ(Failed(catalog_.BeginLoad(y, 10_MiB)), llmp::catalog::CatalogError::kOverBudget);
  auto evict = catalog_.BeginEvict(old).value();
  EXPECT_EQ(Failed(catalog_.BeginLoad(y, 10_MiB)), llmp::catalog::CatalogError::kOverBudget);
  ASSERT_TRUE(catalog_.CompleteEvict(evict).has_value());
  EXPECT_TRUE(catalog_.BeginLoad(y, 10_MiB).has_value());
  plan = llmp::memory::PlanMaterialization(catalog_, domain_, 10_MiB, Of({needed, x, y}), protect);
  EXPECT_THAT(plan.loading, ElementsAre(x, y));
  EXPECT_EQ(plan.shortfall, Bytes());
  EXPECT_TRUE(plan.feasible);
  (void)newer;
}

TEST_F(MaterializeTest, InsufficientVictimsMakeItInfeasible) {
  const ExtentId leased = Resident(MemoryClass::kWeights, Recovery::kFromArtifact, 0, 1);
  const std::vector<ExtentId> only = {leased};
  (void)catalog_.AcquireLease(catalog_.ClosureOfExtents(only).value()).value();
  const ExtentId x = Absent(10);
  const auto plan = llmp::memory::PlanMaterialization(catalog_, domain_, 3_MiB, Of({x}));
  EXPECT_EQ(plan.shortfall, 1_MiB);
  EXPECT_FALSE(plan.victims.sufficient);
  EXPECT_FALSE(plan.feasible);
}

TEST_F(MaterializeTest, InFlightQuarantinedAndStaleExtents) {
  const ExtentId evicting = Resident(MemoryClass::kWeights, Recovery::kFromArtifact, 0, 1);
  const ExtentId loading = Absent(1);
  const ExtentId broken = Absent(2);
  (void)catalog_.BeginEvict(evicting).value();
  (void)catalog_.BeginLoad(loading, kBudget).value();
  const auto failed = catalog_.BeginLoad(broken, kBudget).value();
  auto plan =
      llmp::memory::PlanMaterialization(catalog_, domain_, kBudget, Of({evicting, loading}));
  EXPECT_THAT(plan.cancel, ElementsAre(evicting));
  EXPECT_THAT(plan.loading, ElementsAre(loading));
  EXPECT_TRUE(plan.feasible);
  EXPECT_FALSE(plan.ready);
  ASSERT_TRUE(catalog_.FailLoad(failed, /*completion_known=*/false).has_value());
  plan = llmp::memory::PlanMaterialization(catalog_, domain_, kBudget, Of({broken}));
  EXPECT_THAT(plan.quarantined, ElementsAre(broken));
  EXPECT_FALSE(plan.feasible);
  // Invalidated state cannot be restored by loading.
  const ExtentId state = Resident(MemoryClass::kLiveState, Recovery::kPreserve, 3, 0);
  const auto taken = Of({state});
  ASSERT_TRUE(catalog_.InvalidateContents(state).has_value());
  plan = llmp::memory::PlanMaterialization(catalog_, domain_, kBudget, taken);
  EXPECT_THAT(plan.stale, ElementsAre(state));
  EXPECT_FALSE(plan.feasible);
}

// The node's one reclaim order (memory/reclaim.h): GreedyDual-Size over
// each kind's measured cost to restore a byte, so with equal inflation the
// cheapest kind first; strict least recent use within a kind (never largest
// first), the running model's last.
using llmp::memory::KindCosts;
using llmp::memory::ProtectFloor;
using llmp::memory::ReclaimCandidate;
using llmp::memory::ReclaimKind;
using llmp::memory::ReclaimOrder;
using llmp::memory::RunReclaim;
using llmp::memory::SelectReclaim;

constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;

// The costs measured on a GB10 (docs/experiments/memory-pressure), a GiB
// each: weights paged in at 13.3 GB/s, idle state written back and read
// again at 11.0 and 14.5 GB/s, a decode graph's capture (9 ms for ~40 MiB),
// a decode plan's planning (23 ms for ~2.4 MiB).
std::vector<ReclaimCandidate> Measured() {
  return {
      {.kind = ReclaimKind::kPlan,
       .owner = 0,
       .id = 1,
       .bytes = 2516582,
       .last_use = 1,
       .restore_seconds = 0.023},
      {.kind = ReclaimKind::kGraph,
       .owner = 0,
       .id = 1,
       .bytes = 41943040,
       .last_use = 1,
       .restore_seconds = 0.009},
      {.kind = ReclaimKind::kIdleState,
       .owner = 0,
       .id = 2,
       .bytes = kGiB,
       .last_use = 5,
       .restore_seconds = (1.0737 / 11.0) + (1.0737 / 14.5)},
      {.kind = ReclaimKind::kIdleWeights,
       .owner = 1,
       .id = 3,
       .bytes = kGiB,
       .last_use = 9,
       .restore_seconds = 1.0737 / 13.3},
  };
}

TEST(ReclaimOrder, ConnectedWeightsAreLastEvenWhenCheaperAndSmaller) {
  const std::vector<ReclaimCandidate> candidates{
      {.kind = ReclaimKind::kIdleWeights, .owner = 1, .bytes = 1, .realtime_protected = true},
      {.kind = ReclaimKind::kIdleState, .bytes = 100, .restore_seconds = 5},
      {.kind = ReclaimKind::kIdleWeights, .bytes = 10, .restore_seconds = 1}};
  EXPECT_THAT(ReclaimOrder(candidates), ElementsAre(1U, 2U, 0U));
  EXPECT_THAT(SelectReclaim(candidates, 1).victims, ElementsAre(2U));
  EXPECT_THAT(SelectReclaim(candidates, 110).victims, ElementsAre(1U, 2U));
  const auto fallback = SelectReclaim(candidates, 111);
  EXPECT_TRUE(fallback.sufficient);
  EXPECT_THAT(fallback.victims, ElementsAre(1U, 2U, 0U));
  EXPECT_FALSE(SelectReclaim(candidates, 112).sufficient);
}

TEST(ReclaimOrder, OptionalWorkLeavesConnectedWeightsAlone) {
  const std::vector<ReclaimCandidate> candidates{
      {.kind = ReclaimKind::kIdleWeights, .bytes = 100, .realtime_protected = true}};
  EXPECT_TRUE(SelectReclaim(candidates, 1, 1.0).victims.empty());
  EXPECT_TRUE(SelectReclaim(candidates, 1).sufficient);
}

TEST(ReclaimOrder, RetryWithoutOrdinarySpillWhenItBlocksAdmission) {
  const std::vector<ReclaimCandidate> candidates{
      {.kind = ReclaimKind::kIdleState, .bytes = 10},
      {.kind = ReclaimKind::kIdleState, .bytes = 100, .realtime_protected = true}};
  const std::array<std::uint64_t, 2> files{10, 100};
  const auto fits = [](std::uint64_t bytes) { return bytes <= 100; };
  EXPECT_THAT(SelectSpills(candidates, files, 10, fits), ElementsAre(0U));
  EXPECT_THAT(SelectSpills(candidates, files, 100, fits), ElementsAre(1U));
  EXPECT_TRUE(SelectSpills(candidates, files, 101, fits).empty());
}

TEST(ReclaimOrder, KindsGoByTheirMeasuredCostToRestoreAByte) {
  const auto candidates = Measured();
  const auto cost = KindCosts(candidates);
  EXPECT_NEAR(cost[static_cast<std::size_t>(ReclaimKind::kIdleWeights)], 0.081, 0.001);
  EXPECT_NEAR(cost[static_cast<std::size_t>(ReclaimKind::kIdleState)], 0.172, 0.001);
  EXPECT_NEAR(cost[static_cast<std::size_t>(ReclaimKind::kGraph)], 0.230, 0.001);
  EXPECT_NEAR(cost[static_cast<std::size_t>(ReclaimKind::kPlan)], 9.81, 0.01);
  // Weights, then idle state (spilled), then graphs, then plans.
  EXPECT_THAT(ReclaimOrder(candidates), ElementsAre(3U, 2U, 1U, 0U));
  // A measurement that makes plans cheaper per byte moves them first.
  auto cheap = candidates;
  cheap[0].restore_seconds = 0.0001;
  EXPECT_EQ(ReclaimOrder(cheap).front(), 0U);
}

// A retained entry's blocks (M6 R6) are restored by recompute until R5b2
// spills them: at the GB10's measured 64 s a GiB they go after every
// cheaper kind (weights, spilled idle state, graphs, plans) at equal
// recency, and within their kind the least recently used first.
TEST(ReclaimOrder, RetainedEntriesGoByTheirRecomputeCostBesideTheOtherKinds) {
  auto candidates = Measured();
  candidates.push_back({.kind = ReclaimKind::kRetainedEntry,
                        .owner = 0,
                        .id = 4,
                        .bytes = kGiB,
                        .last_use = 7,
                        .restore_seconds = 64.0});
  candidates.push_back({.kind = ReclaimKind::kRetainedEntry,
                        .owner = 0,
                        .id = 5,
                        .bytes = kGiB / 2,
                        .last_use = 2,
                        .restore_seconds = 32.0});
  EXPECT_EQ(llmp::memory::ToString(ReclaimKind::kRetainedEntry), "retained entry");
  EXPECT_NEAR(KindCosts(candidates)[static_cast<std::size_t>(ReclaimKind::kRetainedEntry)], 64.0,
              0.1);
  EXPECT_THAT(ReclaimOrder(candidates), ElementsAre(3U, 2U, 1U, 0U, 5U, 4U));
}

TEST(ReclaimOrder, WithinAKindTheLeastRecentlyUsedGoesFirstNeverTheLargest) {
  std::vector<ReclaimCandidate> plans = {
      {.kind = ReclaimKind::kPlan,
       .owner = 0,
       .id = 1,
       .bytes = 100,
       .last_use = 9,
       .restore_seconds = 0.05},
      {.kind = ReclaimKind::kPlan,
       .owner = 0,
       .id = 2,
       .bytes = 900,
       .last_use = 3,
       .restore_seconds = 0.05},
      {.kind = ReclaimKind::kPlan,
       .owner = 1,
       .id = 3,
       .bytes = 5000,
       .last_use = 6,
       .restore_seconds = 0.05},
      // The running model's goes after every other model's of its kind.
      {.kind = ReclaimKind::kPlan,
       .owner = 1,
       .id = 4,
       .bytes = 50,
       .last_use = 1,
       .restore_seconds = 0.05,
       .running = true},
  };
  EXPECT_THAT(ReclaimOrder(plans), ElementsAre(1U, 2U, 0U, 3U));
  // Enough is taken in that order and no more.
  const auto plan = SelectReclaim(plans, 950);
  EXPECT_THAT(plan.victims, ElementsAre(1U, 2U));
  EXPECT_EQ(plan.bytes, 5900U);
  EXPECT_TRUE(plan.sufficient);
  const auto all = SelectReclaim(plans, 1U << 20U);
  EXPECT_EQ(all.victims.size(), 4U);
  EXPECT_FALSE(all.sufficient);
}

TEST(ReclaimOrder, TheChoiceIsDeterministicAndIgnoresEmptyCandidates) {
  std::vector<ReclaimCandidate> c = {
      {.kind = ReclaimKind::kGraph, .owner = 2, .id = 1, .bytes = 10, .last_use = 4},
      {.kind = ReclaimKind::kGraph, .owner = 1, .id = 7, .bytes = 10, .last_use = 4},
      {.kind = ReclaimKind::kGraph, .owner = 1, .id = 5, .bytes = 0, .last_use = 1},
      {.kind = ReclaimKind::kGraph, .owner = 1, .id = 6, .bytes = 10, .last_use = 4},
  };
  EXPECT_THAT(ReclaimOrder(c), ElementsAre(3U, 1U, 0U));
  EXPECT_TRUE(SelectReclaim(c, 0).victims.empty());
  EXPECT_TRUE(SelectReclaim({}, 1).victims.empty());
  EXPECT_FALSE(SelectReclaim({}, 1).sufficient);
}

// GreedyDual-Size: a candidate's priority is the inflation value at its last
// use plus its kind's cost a GiB, and every reclaim raises the inflation to
// what it took. A costly kind outlasts a cheap one while both are in use; one
// left unused falls behind cheap ones used after reclaims raised the value.
TEST(ReclaimOrder, AStaleCostlyEntryFallsBehindFreshCheapOnesAsReclaimsGoOn) {
  std::vector<ReclaimCandidate> c = {
      {.kind = ReclaimKind::kPlan,
       .owner = 0,
       .id = 1,
       .bytes = kGiB / 64,
       .last_use = 1,
       .inflation = 0,
       .restore_seconds = 0.08},  // 5.12 s a GiB
      {.kind = ReclaimKind::kIdleState,
       .owner = 0,
       .id = 2,
       .bytes = kGiB,
       .last_use = 8,
       .inflation = 0,
       .restore_seconds = 0.17},
  };
  // Both used at the same inflation: the cheap idle state goes first.
  EXPECT_THAT(ReclaimOrder(c), ElementsAre(1U, 0U));
  // Idle state used again once reclaims raised the value past the plan's
  // cost: the plan, unused since, goes first.
  c[1].inflation = 5.0;
  EXPECT_THAT(ReclaimOrder(c), ElementsAre(0U, 1U));
  const auto plan = SelectReclaim(c, 1);
  ASSERT_EQ(plan.priorities.size(), 1U);
  EXPECT_NEAR(plan.priorities[0], 5.12, 0.01);
  // The value only rises.
  const double before = llmp::memory::ReclaimInflation();
  llmp::memory::RaiseReclaimInflation(before + 1.5);
  EXPECT_DOUBLE_EQ(llmp::memory::ReclaimInflation(), before + 1.5);
  llmp::memory::RaiseReclaimInflation(before);
  EXPECT_DOUBLE_EQ(llmp::memory::ReclaimInflation(), before + 1.5);
}

// Staleness decays the expected cost directly: a plan (about 6 s a GiB)
// unused for a handful of reclaims, or for minutes, ranks below an idle
// conversation used just now (0.2 s a GiB), whatever the inflation did;
// within a kind the order stays strict least recent use.
TEST(ReclaimOrder, AStalePlanFallsBelowAFreshConversationWithinAFewReclaims) {
  const ReclaimCandidate plan{.kind = ReclaimKind::kPlan,
                              .owner = 0,
                              .id = 1,
                              .bytes = kGiB / 64,
                              .last_use = 1,
                              .restore_seconds = 6.0 / 64};
  const ReclaimCandidate fresh{.kind = ReclaimKind::kIdleState,
                               .owner = 0,
                               .id = 2,
                               .bytes = kGiB,
                               .last_use = 9,
                               .restore_seconds = 0.2};
  // Used at the same time: the plan stays.
  std::vector<ReclaimCandidate> c = {plan, fresh};
  EXPECT_THAT(ReclaimOrder(c), ElementsAre(1U, 0U));
  // Unused for k reclaims since (each raising the inflation by what it
  // took, about 0.2): the first k at which the plan goes first.
  std::uint64_t k = 0;
  for (; k < 64; ++k) {
    c[0].reclaims_since = k;
    c[1].inflation = 0.2 * static_cast<double>(k);
    if (ReclaimOrder(c).front() == 0U) {
      break;
    }
  }
  EXPECT_LE(k, 5U);
  // Unused for minutes with no reclaim at all: it goes first too.
  c[0].reclaims_since = 0;
  c[1].inflation = 0;
  c[0].idle_seconds = 30 * 60;
  EXPECT_EQ(ReclaimOrder(c).front(), 0U);
  // Within a kind, staler is never ranked after fresher.
  std::vector<ReclaimCandidate> plans = {plan, plan};
  plans[0].id = 1;
  plans[0].reclaims_since = 0;
  plans[0].idle_seconds = 1;
  plans[1].id = 2;
  plans[1].reclaims_since = 3;
  plans[1].idle_seconds = 90;
  EXPECT_THAT(ReclaimOrder(plans), ElementsAre(1U, 0U));
}

// No more than needed: a few KiB do not cost an idle conversation when a
// later candidate covers them at no more absolute cost to restore.
TEST(ReclaimOrder, ATinyNeedTakesASmallSufficientCandidateNotAConversation) {
  std::vector<ReclaimCandidate> c = {
      {.kind = ReclaimKind::kIdleState,
       .owner = 0,
       .id = 1,
       .bytes = 451 * (kGiB >> 10U),
       .last_use = 1,
       .restore_seconds = 0.08},
      {.kind = ReclaimKind::kPlan,
       .owner = 0,
       .id = 2,
       .bytes = 3 * (kGiB >> 10U),
       .last_use = 1,
       .restore_seconds = 0.03},
  };
  ASSERT_THAT(ReclaimOrder(c), ElementsAre(0U, 1U));  // the conversation is cheaper a byte
  const auto tiny = SelectReclaim(c, 4096);
  EXPECT_THAT(tiny.victims, ElementsAre(1U));
  EXPECT_TRUE(tiny.sufficient);
  // A need the plan does not cover, or a plan that costs more to rebuild
  // than the conversation to spill, keeps the order.
  EXPECT_THAT(SelectReclaim(c, 64 * (kGiB >> 10U)).victims, ElementsAre(0U));
  c[1].restore_seconds = 0.2;
  EXPECT_THAT(SelectReclaim(c, 4096).victims, ElementsAre(0U));
}

// A small need costs less to cover from several small entries of a costlier
// kind than from one large cheap one: 55 MiB for a request slot takes seven
// stale 8 MiB graphs (about 0.02 s to capture again), not a 704 MiB idle
// conversation (0.12 s to spill and restore), though the order ranks the
// conversation's GiB cheaper. The graphs go in strict least recent use;
// a need the graphs cannot cover takes the conversation.
TEST(ReclaimOrder, ASmallNeedTakesTheCheapestTotalToRestoreNotACheapGiB) {
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  std::vector<ReclaimCandidate> c = {
      {.kind = ReclaimKind::kIdleState,
       .owner = 0,
       .id = 1,
       .bytes = 704 * kMiB,
       .last_use = 100,
       .restore_seconds = (704.0 / 1024) * 0.17},
  };
  for (std::uint64_t g = 0; g < 10; ++g) {
    c.push_back({.kind = ReclaimKind::kGraph,
                 .owner = 0,
                 .id = 10 + g,
                 .bytes = 8 * kMiB,
                 .last_use = 50 - g,  // the last pushed is the oldest
                 .restore_seconds = (8.0 / 1024) * 0.36});
  }
  ASSERT_EQ(ReclaimOrder(c).front(), 0U);  // the conversation is cheaper a GiB
  const auto small = SelectReclaim(c, 55 * kMiB);
  EXPECT_TRUE(small.sufficient);
  EXPECT_EQ(small.bytes, 56 * kMiB);
  EXPECT_THAT(small.victims, ElementsAre(10U, 9U, 8U, 7U, 6U, 5U, 4U));
  // Ten graphs hold 80 MiB: a need past them takes the conversation.
  const auto large = SelectReclaim(c, 100 * kMiB);
  EXPECT_THAT(large.victims, ElementsAre(0U));
  // Graphs that cost more in all than the conversation keep the order.
  for (std::size_t i = 1; i < c.size(); ++i) {
    c[i].restore_seconds = 0.05;
  }
  EXPECT_THAT(SelectReclaim(c, 55 * kMiB).victims, ElementsAre(0U));
}

// Within a kind too: 100 MiB beside an old 704 MiB conversation, a newer
// 30 MiB one and ten 8 MiB graphs takes the 30 MiB conversation and nine
// graphs (about 0.03 s to restore), not the old 704 MiB one (0.12 s); the
// old one gives way only because a later conversation fits what is left.
TEST(ReclaimOrder, AnOldLargeEntryGivesWayToALaterOneOfItsKindThatFits) {
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  std::vector<ReclaimCandidate> c = {
      {.kind = ReclaimKind::kIdleState,
       .owner = 0,
       .id = 1,
       .bytes = 704 * kMiB,
       .last_use = 100,
       .restore_seconds = (704.0 / 1024) * 0.17},
      {.kind = ReclaimKind::kIdleState,
       .owner = 0,
       .id = 2,
       .bytes = 30 * kMiB,
       .last_use = 200,
       .restore_seconds = (30.0 / 1024) * 0.17},
  };
  for (std::uint64_t g = 0; g < 10; ++g) {
    c.push_back({.kind = ReclaimKind::kGraph,
                 .owner = 0,
                 .id = 10 + g,
                 .bytes = 8 * kMiB,
                 .last_use = 50 - g,  // the last pushed is the oldest
                 .restore_seconds = (8.0 / 1024) * 0.36});
  }
  const auto plan = SelectReclaim(c, 100 * kMiB);
  EXPECT_TRUE(plan.sufficient);
  EXPECT_EQ(plan.bytes, 102 * kMiB);
  EXPECT_THAT(plan.victims, ElementsAre(1U, 11U, 10U, 9U, 8U, 7U, 6U, 5U, 4U, 3U));
  // A need only the old one covers takes it.
  EXPECT_THAT(SelectReclaim(c, 200 * kMiB).victims, ElementsAre(0U));
}

// An optional charge reclaims only what costs less to restore than what it
// charges, and all of it or nothing; a plan and its graph count once.
TEST(ReclaimOrder, AReclaimTakesOnlyWhatIsCheaperAndCountsAPlanWithItsGraphOnce) {
  const std::vector<ReclaimCandidate> c = {
      {.kind = ReclaimKind::kGraph,
       .owner = 0,
       .id = 1,
       .bytes = 40,
       .last_use = 1,
       .restore_seconds = 0.000001},
      {.kind = ReclaimKind::kPlan,
       .owner = 0,
       .id = 1,
       .bytes = 50,  // 10 of its own beside its graph's 40
       .last_use = 1,
       .restore_seconds = 0.01},
      {.kind = ReclaimKind::kIdleState,
       .owner = 0,
       .id = 2,
       .bytes = 1000,
       .last_use = 2,
       .restore_seconds = 0.0000001},
  };
  // Everything: the idle state, the graph, then the plan's own 10.
  const auto all = SelectReclaim(c, 2000);
  EXPECT_EQ(all.bytes, 1050U);
  EXPECT_FALSE(all.sufficient);
  // Below the graphs' priority: only the idle state.
  const auto cost = KindCosts(c);
  const double graph = llmp::memory::ReclaimPriority(c[0], cost);
  const auto cheaper = SelectReclaim(c, 2000, graph);
  EXPECT_THAT(cheaper.victims, ElementsAre(2U));
  EXPECT_FALSE(cheaper.sufficient);
  EXPECT_TRUE(SelectReclaim(c, 500, graph).sufficient);
}

// The running model's in-use floor: its most recently used plans with their
// graphs, newest first, within its plan_floor_bytes (a plan's own bytes and
// its graphs', as the floor's working set counts them), are never
// candidates; its older ones and every other model's stay. Nothing it keeps
// goes past the floor (F63: the start sets the floor apart outside the
// budget, so what is charged inside it stays a candidate).
TEST(ReclaimOrder, TheRunningModelsInUseFloorIsNeverTaken) {
  const auto plan = [](std::uint32_t owner, std::uint64_t id, std::uint64_t bytes,
                       std::uint64_t used, bool running) {
    return ReclaimCandidate{.kind = ReclaimKind::kPlan,
                            .owner = owner,
                            .id = id,
                            .bytes = bytes,
                            .last_use = used,
                            .restore_seconds = 0.05,
                            .running = running};
  };
  const auto graph = [](std::uint32_t owner, std::uint64_t id, std::uint64_t bytes,
                        std::uint64_t used, bool running) {
    return ReclaimCandidate{.kind = ReclaimKind::kGraph,
                            .owner = owner,
                            .id = id,
                            .bytes = bytes,
                            .last_use = used,
                            .restore_seconds = 0.01,
                            .running = running};
  };
  const std::vector<ReclaimCandidate> all = {
      plan(0, 1, 100, 1, true),                                // the oldest: not in the floor
      plan(0, 2, 1100, 5, true),                               // 100 of its own beside its graph
      graph(0, 2, 1000, 5, true),   plan(0, 3, 100, 9, true),  // the newest
      plan(1, 4, 1100, 10, false),  // another model's: 100 of its own beside its graph
      graph(1, 4, 1000, 10, false),
  };
  // A floor of 1200: the newest (100), then the next with its graph (1100)
  // reach it; the oldest (100) would pass it.
  std::vector<ReclaimCandidate> c = all;
  ProtectFloor(c, 1200);
  ASSERT_EQ(c.size(), 3U);
  EXPECT_EQ(c[0].id, 1U);
  EXPECT_EQ(c[1].id, 4U);
  EXPECT_EQ(c[2].id, 4U);
  // A floor of 150 keeps only the newest: the next, 100 of its own beside
  // its 1000-byte graph, would pass it (the graph is no free rider).
  c = all;
  ProtectFloor(c, 150);
  ASSERT_EQ(c.size(), all.size() - 1);
  EXPECT_TRUE(std::ranges::none_of(c, [](const ReclaimCandidate& x) { return x.id == 3; }));
  EXPECT_EQ(std::ranges::count(c, 2U, &ReclaimCandidate::id), 2);
  // A floor its newest plan alone covers keeps only that one.
  c = all;
  ProtectFloor(c, 100);
  EXPECT_EQ(c.size(), all.size() - 1);
  EXPECT_TRUE(std::ranges::none_of(c, [](const ReclaimCandidate& x) { return x.id == 3; }));
  // A floor of 0 keeps nothing back; one past everything keeps every
  // running plan and graph back, never another model's.
  c = all;
  ProtectFloor(c, 0);
  EXPECT_EQ(c.size(), all.size());
  c = all;
  ProtectFloor(c, kGiB);
  ASSERT_EQ(c.size(), 2U);
  EXPECT_FALSE(c[0].running);
  EXPECT_FALSE(c[1].running);
  // So a reclaim asking for everything takes the rest, not the floor (the
  // other model's plan and graph counted once).
  c = all;
  ProtectFloor(c, 1200);
  EXPECT_EQ(SelectReclaim(c, kGiB).bytes, 100U + 100U + 1000U);
}

// Several running models (M6 P4b's lanes), one model's plans all newer than
// the other's: a floor per owner keeps each model's own newest plans, where
// one summed floor would spend itself on the newer model's alone.
TEST(ReclaimOrder, EachRunningModelKeepsItsOwnFloor) {
  const auto plan = [](std::uint32_t owner, std::uint64_t id, std::uint64_t used) {
    return ReclaimCandidate{.kind = ReclaimKind::kPlan,
                            .owner = owner,
                            .id = id,
                            .bytes = 100,
                            .last_use = used,
                            .restore_seconds = 0.01,
                            .running = true};
  };
  const std::vector<ReclaimCandidate> all = {plan(0, 1, 10), plan(0, 2, 11), plan(1, 3, 1),
                                             plan(1, 4, 2)};
  const auto kept = [](const std::vector<ReclaimCandidate>& left) {
    std::set<std::uint64_t> ids{1, 2, 3, 4};
    for (const auto& c : left) ids.erase(c.id);
    return ids;
  };
  std::vector<ReclaimCandidate> c = all;
  ProtectFloor(c, 200);  // the two floors summed: model 1 keeps nothing
  EXPECT_EQ(kept(c), (std::set<std::uint64_t>{1, 2}));
  c = all;
  ProtectFloor(c, 100, 0U);
  ProtectFloor(c, 100, 1U);
  EXPECT_EQ(kept(c), (std::set<std::uint64_t>{2, 4}));
}

// F63, as DeepSeek V4's four-slot start measured it: 96 plans holding 701
// MiB of their own and 91 graphs 1,175 MiB, against a 1,016 MiB working-set
// floor (plans and graphs) the start set apart outside the budget. The 860
// MiB charged past the floor, inside the budget, must stay candidates for
// the conversation state room: counting only the plans' own bytes kept all
// of it, graphs riding free, and a state growth found nothing to take.
TEST(ReclaimOrder, TheFloorKeepsNothingChargedInsideTheBudget) {
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  constexpr std::uint64_t kFloor = 1065765962;  // the failing start's plan_floor_bytes
  std::vector<ReclaimCandidate> c;
  std::uint64_t total = 0;
  for (std::uint64_t id = 1; id <= 96; ++id) {
    const std::uint64_t own = 701 * kMiB / 96;
    const std::uint64_t graph = id <= 91 ? 1175 * kMiB / 91 : 0;
    c.push_back({.kind = ReclaimKind::kPlan,
                 .owner = 0,
                 .id = id,
                 .bytes = own + graph,
                 .last_use = id,
                 .restore_seconds = 0.03,
                 .running = true});
    if (graph != 0)
      c.push_back({.kind = ReclaimKind::kGraph,
                   .owner = 0,
                   .id = id,
                   .bytes = graph,
                   .last_use = id,
                   .restore_seconds = 0.009,
                   .running = true});
    total += own + graph;
  }
  const auto before = c;
  ProtectFloor(c, kFloor);
  // What it kept, plans with their graphs, lies within the floor.
  std::uint64_t kept = 0;
  for (const auto& p : before) {
    if (p.kind != ReclaimKind::kPlan) continue;
    const bool left = std::ranges::any_of(
        c, [&](const ReclaimCandidate& x) { return x.kind == p.kind && x.id == p.id; });
    if (!left) kept += p.bytes;
  }
  EXPECT_GT(kept, 0U);
  EXPECT_LE(kept, kFloor);
  // Everything charged past the floor can be taken back for state.
  const auto plan = SelectReclaim(c, total - kFloor);
  EXPECT_TRUE(plan.sufficient);
}

// F67: plans a step under way holds (a PlanStep's, a PlanHold's) are kept
// whatever the floor, so they count against it first: the floor protects
// no more than its bytes in total, held plans (with their graphs) and the
// newest others together. A held plan is never a victim, whoever's it is,
// and a shared program a held wrapper keeps is counted once.
TEST(ReclaimOrder, HeldPlansCountAgainstTheFloorAndAreNeverTaken) {
  const auto plan = [](std::uint32_t owner, std::uint64_t id, std::uint64_t bytes,
                       std::uint64_t used, bool running, bool held) {
    return ReclaimCandidate{.kind = ReclaimKind::kPlan,
                            .owner = owner,
                            .id = id,
                            .bytes = bytes,
                            .last_use = used,
                            .restore_seconds = 0.05,
                            .running = running,
                            .held = held};
  };
  const std::vector<ReclaimCandidate> all = {
      plan(0, 1, 100, 1, true, false),  plan(0, 2, 100, 5, true, false),
      plan(0, 3, 100, 9, true, false),  plan(0, 9, 1000, 0, true, true),    // held, graphs in it
      plan(1, 4, 100, 2, false, false), plan(1, 8, 5000, 30, false, true),  // another's held
  };
  const auto left = [](const std::vector<ReclaimCandidate>& c) {
    std::set<std::uint64_t> ids;
    for (const auto& x : c)
      if (!x.held) ids.insert(x.id);
    return ids;
  };
  // A floor of 1150: the held 1000 first, whatever its last use, then the
  // newest (100); the next would pass it. Another model's held plan counts
  // against no floor of model 0's.
  std::vector<ReclaimCandidate> c = all;
  ProtectFloor(c, 1150);
  EXPECT_EQ(left(c), (std::set<std::uint64_t>{1, 2, 4}));
  c = all;
  ProtectFloor(c, 1150, 0U);
  EXPECT_EQ(left(c), (std::set<std::uint64_t>{1, 2, 4}));
  // A floor the held plan alone fills (or passes) keeps nothing more.
  for (const std::uint64_t floor : {500ULL, 1000ULL, 1099ULL}) {
    c = all;
    ProtectFloor(c, floor);
    EXPECT_EQ(left(c), (std::set<std::uint64_t>{1, 2, 3, 4})) << floor;
  }
  // Held plans are never selected, nor ranked, whoever's and whatever is
  // needed; their bytes are no kind's cost.
  c = all;
  const auto order = ReclaimOrder(c);
  EXPECT_TRUE(std::ranges::none_of(order, [&](std::size_t i) { return c[i].held; }));
  EXPECT_EQ(order.size(), 4U);
  const auto selected = SelectReclaim(c, kGiB);
  EXPECT_FALSE(selected.sufficient);
  EXPECT_EQ(selected.bytes, 400U);
  EXPECT_TRUE(std::ranges::none_of(selected.victims, [&](std::size_t i) { return c[i].held; }));
  std::vector<ReclaimCandidate> unheld;
  std::ranges::copy_if(all, std::back_inserter(unheld),
                       [](const ReclaimCandidate& x) { return !x.held; });
  EXPECT_EQ(KindCosts(c), KindCosts(unheld));
  // RunReclaim offers its selection callback no held plan and takes none.
  std::vector<std::uint64_t> taken;
  const auto run = RunReclaim(
      kGiB, true, [&](std::vector<ReclaimCandidate>& out, double&) { out = all; },
      [&](const ReclaimCandidate& v) {
        taken.push_back(v.id);
        return v.bytes;
      },
      {},
      [](std::span<const ReclaimCandidate> offered, const auto&) {
        EXPECT_TRUE(std::ranges::none_of(offered, &ReclaimCandidate::held));
      });
  EXPECT_EQ(run.freed, 400U);
  EXPECT_TRUE(std::ranges::none_of(taken, [](std::uint64_t id) { return id == 8 || id == 9; }));
  // A shared program a held wrapper keeps counts once, with the held
  // wrapper: its idle sibling's own bytes are all the floor adds for it,
  // and the sibling alone never frees the shared bytes.
  const auto member = [](std::uint64_t id, std::uint64_t used, bool held) {
    return ReclaimCandidate{.kind = ReclaimKind::kPlan,
                            .owner = 0,
                            .id = id,
                            .bytes = 24,
                            .last_use = used,
                            .restore_seconds = 0.01,
                            .running = true,
                            .held = held,
                            .shared_group = 1,
                            .shared_bytes = 1000,
                            .shared_members = 2};
  };
  const std::vector<ReclaimCandidate> group = {member(1, 1, false), member(2, 9, true),
                                               plan(0, 3, 100, 0, true, false)};
  c = group;
  ProtectFloor(c, 1024 + 24);  // the held wrapper and its program, then the sibling
  EXPECT_EQ(left(c), (std::set<std::uint64_t>{3}));
  c = group;
  ProtectFloor(c, 1024 + 23);  // the sibling would pass it
  EXPECT_EQ(left(c), (std::set<std::uint64_t>{1, 3}));
  c = group;
  EXPECT_EQ(SelectReclaim(c, kGiB).bytes, 124U);
}

// Active resident model plans and graphs up to working_set_plan_bytes are
// protected from self-cannibalization, and unleased idle weights from another
// model are reclaimed first when KindCosts ranks weight restore cheaper per GiB.
TEST(ReclaimOrder, WorkingSetFloorProtectsActivePlansAndReclaimsCheaperIdleWeights) {
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  constexpr std::uint64_t kPlanHost = 4U * kMiB;
  constexpr std::uint64_t kGraphBytes = 40U * kMiB;
  constexpr std::uint64_t kWorkingSetFloor = 6U * (kPlanHost + kGraphBytes);
  std::vector<ReclaimCandidate> c;
  // 6 active shapes (decode/verify/draft/commit) of the running resident model.
  for (std::uint64_t id = 1; id <= 6; ++id) {
    c.push_back({.kind = ReclaimKind::kPlan,
                 .owner = 0,
                 .id = id,
                 .bytes = kPlanHost + kGraphBytes,
                 .last_use = id,
                 .restore_seconds = 0.20,
                 .running = true});
    c.push_back({.kind = ReclaimKind::kGraph,
                 .owner = 0,
                 .id = id,
                 .bytes = kGraphBytes,
                 .last_use = id,
                 .restore_seconds = 0.15,
                 .running = true});
  }
  // Without idle weights, protecting the working-set floor leaves zero victims:
  // the active resident model never cannibalizes its own working set.
  std::vector<ReclaimCandidate> active_only = c;
  ProtectFloor(active_only, kWorkingSetFloor);
  EXPECT_TRUE(active_only.empty());
  const llmp::memory::ReclaimPlan none = SelectReclaim(active_only, 40U * kMiB);
  EXPECT_FALSE(none.sufficient);
  EXPECT_TRUE(none.victims.empty());

  // With unleased idle weights from an idle model (owner 1) whose restore cost
  // per GiB (~0.5 s/GiB) is much cheaper than a graph (~3.75 s/GiB), a graph
  // charge reclaims the idle weights instead of touching active plans/graphs.
  for (std::uint64_t id = 100; id < 104; ++id) {
    c.push_back({.kind = ReclaimKind::kIdleWeights,
                 .owner = 1,
                 .id = id,
                 .bytes = 16U * kMiB,
                 .last_use = id,
                 .restore_seconds = 0.008,  // ~0.5 s/GiB
                 .running = false});
  }
  const auto costs = KindCosts(c);
  const double graph_below =
      llmp::memory::ReclaimInflation() + costs[static_cast<std::size_t>(ReclaimKind::kGraph)];
  ProtectFloor(c, kWorkingSetFloor);
  ASSERT_EQ(c.size(), 4U);
  const llmp::memory::ReclaimPlan plan = SelectReclaim(c, 40U * kMiB, graph_below);
  EXPECT_TRUE(plan.sufficient);
  ASSERT_FALSE(plan.victims.empty());
  for (const std::size_t idx : plan.victims) {
    EXPECT_EQ(c[idx].kind, ReclaimKind::kIdleWeights);
    EXPECT_EQ(c[idx].owner, 1U);
  }
}

// One reclaim's rounds: all of what is needed or nothing. A selection that
// cannot cover it takes nothing (with `partial`, what there is). A victim
// that gives back nothing is never offered again: the next round selects
// for the rest without it, and when the rest cannot be covered the reclaim
// ends short with what it took.
TEST(ReclaimOrder, AReclaimSelectsAgainWithoutAVictimThatGaveNothing) {
  const auto graph = [](std::uint64_t id) {
    return ReclaimCandidate{.kind = ReclaimKind::kGraph,
                            .owner = 0,
                            .id = id,
                            .bytes = 100,
                            .last_use = id,
                            .restore_seconds = 0.01};
  };
  std::vector<std::uint64_t> failing;
  std::vector<std::uint64_t> taken;
  std::vector<std::uint64_t> gone;
  int rounds = 0;
  const auto gather = [&](std::vector<ReclaimCandidate>& out, double&) {
    ++rounds;
    for (const std::uint64_t id : {1U, 2U, 3U}) {
      if (std::ranges::find(gone, id) == gone.end()) {
        out.push_back(graph(id));
      }
    }
  };
  const auto take = [&](const ReclaimCandidate& c) -> std::uint64_t {
    taken.push_back(c.id);
    if (std::ranges::find(failing, c.id) != failing.end()) {
      return 0;  // held: still a candidate next round, were it offered
    }
    gone.push_back(c.id);
    return c.bytes;
  };
  const auto reset = [&](std::vector<std::uint64_t> fail) {
    failing = std::move(fail);
    taken.clear();
    gone.clear();
    rounds = 0;
  };
  // Every victim gives back its count: the least recently used, once.
  reset({});
  auto run = RunReclaim(150, false, gather, take);
  EXPECT_EQ(run.freed, 200U);
  EXPECT_FALSE(run.short_of_need);
  EXPECT_THAT(taken, ElementsAre(1U, 2U));
  EXPECT_EQ(rounds, 1);
  // The oldest gives nothing: the next round covers the rest without it.
  reset({1});
  run = RunReclaim(150, false, gather, take);
  EXPECT_EQ(run.freed, 200U);
  EXPECT_FALSE(run.short_of_need);
  EXPECT_THAT(taken, ElementsAre(1U, 2U, 3U));
  // Two give nothing: what was taken stays, and the reclaim ends short.
  reset({1, 3});
  run = RunReclaim(150, false, gather, take);
  EXPECT_EQ(run.freed, 100U);
  EXPECT_TRUE(run.short_of_need);
  EXPECT_THAT(taken, ElementsAre(1U, 2U, 3U));
  // More than there is: nothing taken; with `partial`, all there is.
  reset({});
  run = RunReclaim(400, false, gather, take);
  EXPECT_EQ(run.freed, 0U);
  EXPECT_TRUE(run.short_of_need);
  EXPECT_TRUE(taken.empty());
  reset({});
  run = RunReclaim(400, true, gather, take);
  EXPECT_EQ(run.freed, 300U);
  EXPECT_TRUE(run.short_of_need);
  EXPECT_THAT(taken, ElementsAre(1U, 2U, 3U));
  // Nothing gives anything back: each victim tried once, then the one
  // left cannot cover the need and is not taken.
  reset({1, 2, 3});
  run = RunReclaim(150, false, gather, take);
  EXPECT_EQ(run.freed, 0U);
  EXPECT_TRUE(run.short_of_need);
  EXPECT_THAT(taken, ElementsAre(1U, 2U));
  EXPECT_EQ(rounds, 2);
  EXPECT_LE(rounds, llmp::memory::kReclaimRounds);
}

// RE-155: a swap refused tens of MiB short with over 100 GiB of idle
// weights beside it. Plans and graphs give the budget back only what their
// host charge holds past the node's floor; with the plans below the floor
// (the charge 0) the order still offered them, a small need picked six
// graphs (cheap to capture again), each took nothing, and the swap's one
// selection ended with the weights untried. Offered no further than the
// charge, the need takes weights.
TEST(ReclaimOrder, PlansAndGraphsAreOfferedOnlyUpToTheirChargePastTheFloor) {
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  using llmp::memory::LimitPlansToCharge;
  std::vector<ReclaimCandidate> c;
  for (std::uint64_t g = 0; g < 6; ++g) {
    c.push_back({.kind = ReclaimKind::kGraph,
                 .owner = 0,
                 .id = 10 + g,
                 .bytes = 12 * kMiB,
                 .last_use = 50 - g,  // the last pushed is the oldest
                 .restore_seconds = 0.00001});
  }
  for (std::uint64_t w = 0; w < 40; ++w) {
    c.push_back({.kind = ReclaimKind::kIdleWeights,
                 .owner = 1,
                 .id = 100 + w,
                 .bytes = 2 * kMiB,
                 .last_use = 60,
                 .restore_seconds = (2.0 / 1024) / 13.3});
  }
  const auto kinds = [&](const std::vector<ReclaimCandidate>& cs, std::uint64_t needed) {
    std::set<ReclaimKind> out;
    for (const std::size_t v : SelectReclaim(cs, needed).victims) out.insert(cs[v].kind);
    return out;
  };
  // Uncapped (the bug's selection): the graphs cover 66 MiB.
  ASSERT_THAT(kinds(c, 66 * kMiB), ElementsAre(ReclaimKind::kGraph));
  // No charge past the floor: no plan or graph is offered; weights cover it.
  auto none = c;
  LimitPlansToCharge(none, 0);
  EXPECT_EQ(none.size(), 40U);
  EXPECT_THAT(kinds(none, 66 * kMiB), ElementsAre(ReclaimKind::kIdleWeights));
  // 30 MiB charged: the oldest graphs up to it, the one that crosses it
  // counting only what is left; the rest of the need from weights.
  auto some = c;
  LimitPlansToCharge(some, 30 * kMiB);
  ASSERT_EQ(some.size(), 43U);
  std::uint64_t offered = 0;
  std::set<std::uint64_t> graphs;
  for (const auto& candidate : some) {
    if (candidate.kind != ReclaimKind::kGraph) continue;
    offered += candidate.bytes;
    graphs.insert(candidate.id);
  }
  EXPECT_EQ(offered, 30 * kMiB);
  EXPECT_THAT(graphs, ElementsAre(13U, 14U, 15U));
  const auto plan = SelectReclaim(some, 66 * kMiB);
  EXPECT_TRUE(plan.sufficient);
  EXPECT_THAT(kinds(some, 66 * kMiB), ElementsAre(ReclaimKind::kIdleWeights, ReclaimKind::kGraph));
  // A charge that holds every one of them changes nothing.
  auto all = c;
  LimitPlansToCharge(all, 72 * kMiB);
  EXPECT_EQ(all.size(), c.size());
  EXPECT_EQ(kinds(all, 66 * kMiB), kinds(c, 66 * kMiB));
}

// A plan's candidate includes its graphs' bytes: the charge counts them
// once, whichever of the two the order reaches first. Held plans (a step
// under way's) and the other kinds are left as they are.
TEST(ReclaimOrder, TheChargeCountsAPlanWithItsGraphOnce) {
  using llmp::memory::LimitPlansToCharge;
  std::vector<ReclaimCandidate> c = {
      // Graph 1 first in the order (cheapest), then its plan (graph + 40).
      {.kind = ReclaimKind::kGraph,
       .owner = 0,
       .id = 1,
       .bytes = 60,
       .last_use = 1,
       .restore_seconds = 0.00001},
      {.kind = ReclaimKind::kPlan,
       .owner = 0,
       .id = 1,
       .bytes = 100,
       .last_use = 1,
       .restore_seconds = 0.5},
      {.kind = ReclaimKind::kPlan,
       .owner = 0,
       .id = 2,
       .bytes = 100,
       .last_use = 2,
       .restore_seconds = 0.5},
      {.kind = ReclaimKind::kPlan,
       .owner = 0,
       .id = 3,
       .bytes = 100,
       .last_use = 3,
       .restore_seconds = 0.5,
       .held = true},
      {.kind = ReclaimKind::kIdleState,
       .owner = 0,
       .id = 4,
       .bytes = 500,
       .last_use = 1,
       .restore_seconds = 0.1},
  };
  // 120: graph 1 (60) and plan 1's own 40, then 20 of plan 2.
  LimitPlansToCharge(c, 120);
  ASSERT_EQ(c.size(), 5U);
  EXPECT_EQ(c[0].bytes, 60U);
  EXPECT_EQ(c[1].bytes, 100U);
  EXPECT_EQ(c[2].bytes, 20U);
  EXPECT_TRUE(c[3].held);
  EXPECT_EQ(c[3].bytes, 100U);
  EXPECT_EQ(c[4].bytes, 500U);
  // 100: plan 2 goes; the held plan and the conversation stay.
  auto d = c;
  d[2].bytes = 100;
  LimitPlansToCharge(d, 100);
  ASSERT_EQ(d.size(), 4U);
  EXPECT_EQ(d[2].id, 3U);
  EXPECT_EQ(d[3].kind, ReclaimKind::kIdleState);
}

// The other way round: a plan before its own graph in the order. The graph
// of a plan past the charge goes with it, and the graph of the plan that
// crosses it counts no more than that plan does: taken alone it frees at
// most what the plan was counted for, so no selection of the graphs (the
// graphs-only one included) covers more than the charge.
TEST(ReclaimOrder, AGraphCountsNoMoreThanItsPlanWithinTheCharge) {
  using llmp::memory::LimitPlansToCharge;
  std::vector<ReclaimCandidate> c = {
      // Plans cheap to plan again, graphs costly to capture: plans first.
      {.kind = ReclaimKind::kPlan,
       .owner = 0,
       .id = 1,
       .bytes = 100,
       .last_use = 1,
       .restore_seconds = 0.00001},
      {.kind = ReclaimKind::kPlan,
       .owner = 0,
       .id = 2,
       .bytes = 100,
       .last_use = 2,
       .restore_seconds = 0.00001},
      {.kind = ReclaimKind::kGraph,
       .owner = 0,
       .id = 1,
       .bytes = 60,
       .last_use = 1,
       .restore_seconds = 0.5},
      {.kind = ReclaimKind::kGraph,
       .owner = 0,
       .id = 2,
       .bytes = 60,
       .last_use = 2,
       .restore_seconds = 0.5},
  };
  ASSERT_EQ(llmp::memory::ReclaimOrder(c)[0], 0U);  // plan 1 leads
  LimitPlansToCharge(c, 50);
  std::uint64_t graphs = 0;
  for (const auto& candidate : c) {
    EXPECT_NE(candidate.id, 2U);  // plan 2 and its graph past the charge
    if (candidate.kind == ReclaimKind::kGraph) graphs += candidate.bytes;
  }
  EXPECT_EQ(c.size(), 2U);
  EXPECT_EQ(graphs, 50U);
  EXPECT_FALSE(SelectReclaim(c, 51).sufficient);
  EXPECT_TRUE(SelectReclaim(c, 50).sufficient);
}

// A shared program's bytes (freed with its group's last member) are host
// bytes like the rest: within the charge they count with the group's last
// member in the order, past it they count nothing.
TEST(ReclaimOrder, ASharedProgramCountsOnlyWithinTheCharge) {
  using llmp::memory::LimitPlansToCharge;
  const auto member = [](std::uint64_t id) {
    return ReclaimCandidate{.kind = ReclaimKind::kPlan,
                            .owner = 0,
                            .id = id,
                            .bytes = 10,
                            .last_use = id,
                            .restore_seconds = 0.001,
                            .shared_group = 7,
                            .shared_bytes = 100,
                            .shared_members = 2};
  };
  std::vector<ReclaimCandidate> c = {member(1), member(2)};
  ASSERT_TRUE(SelectReclaim(c, 120).sufficient);
  auto some = c;
  LimitPlansToCharge(some, 30);  // 10 + 10 own, 10 of the program
  ASSERT_EQ(some.size(), 2U);
  EXPECT_EQ(some[0].shared_bytes, 10U);
  EXPECT_EQ(some[1].shared_bytes, 10U);
  EXPECT_TRUE(SelectReclaim(some, 30).sufficient);
  EXPECT_FALSE(SelectReclaim(some, 31).sufficient);
  auto own = c;
  LimitPlansToCharge(own, 15);  // the first member and half the second
  ASSERT_EQ(own.size(), 2U);
  EXPECT_EQ(own[0].bytes + own[1].bytes, 15U);
  EXPECT_EQ(own[0].shared_bytes + own[1].shared_bytes, 0U);
  EXPECT_FALSE(SelectReclaim(own, 16).sufficient);
}

// R5b2f2: a resident block shared by two holders (idle branches or a branch
// and a retained entry) is credited to neither alone, only when both go in
// the same selection.
TEST(ReclaimOrder, SharedBlockCountsOnlyWhenAllHoldersAreSelected) {
  using llmp::memory::SharedBlockRef;
  const auto holder = [](ReclaimKind kind, std::uint64_t id, std::uint64_t own_bytes) {
    return ReclaimCandidate{
        .kind = kind,
        .owner = 0,
        .id = id,
        .bytes = own_bytes,
        .last_use = id,
        .restore_seconds = 0.001,
        .shared_blocks = {SharedBlockRef{.group = 42, .bytes = 100, .members = 2}}};
  };
  // Two idle branches whose only block is shared (own bytes = 0 each).
  std::vector<ReclaimCandidate> pair = {holder(ReclaimKind::kIdleState, 1, 0),
                                        holder(ReclaimKind::kIdleState, 2, 0)};
  const auto order = llmp::memory::ReclaimOrder(pair);
  ASSERT_EQ(order.size(), 2U);
  const auto plan = SelectReclaim(pair, 100);
  EXPECT_TRUE(plan.sufficient);
  EXPECT_EQ(plan.bytes, 100U);
  EXPECT_EQ(plan.victims.size(), 2U);
  EXPECT_FALSE(SelectReclaim(pair, 101).sufficient);

  // If one holder is held (unavailable), the shared block cannot be freed.
  auto held_one = pair;
  held_one[1].held = true;
  EXPECT_TRUE(llmp::memory::ReclaimOrder(held_one).empty());
  EXPECT_FALSE(SelectReclaim(held_one, 1).sufficient);

  // Cross-kind pair (idle branch + retained entry): credited once both go.
  std::vector<ReclaimCandidate> cross = {holder(ReclaimKind::kIdleState, 1, 0),
                                         holder(ReclaimKind::kRetainedEntry, 2, 10)};
  const auto cross_plan = SelectReclaim(cross, 110);
  EXPECT_TRUE(cross_plan.sufficient);
  EXPECT_EQ(cross_plan.bytes, 110U);
  EXPECT_EQ(cross_plan.victims.size(), 2U);
}

// R5b2f2 review fix: a zero-byte co-holder whose shared-block group does not
// complete (because an intervening victim satisfies `needed`, or because its
// co-holder is cut off by `below`) is pruned so it is never spilled/dropped
// for 0 freed bytes.
TEST(ReclaimOrder, SharedBlockZeroByteCoHolderPrunedWhenIncomplete) {
  using llmp::memory::SharedBlockRef;
  // Case 1: intervening victim D satisfies `needed` before co-holder B runs.
  std::vector<ReclaimCandidate> mid = {
      ReclaimCandidate{.kind = ReclaimKind::kIdleState,
                       .owner = 0,
                       .id = 1,
                       .bytes = 0,
                       .last_use = 1,
                       .restore_seconds = 0.001,
                       .shared_blocks = {SharedBlockRef{.group = 9, .bytes = 100, .members = 2}}},
      ReclaimCandidate{.kind = ReclaimKind::kIdleState,
                       .owner = 0,
                       .id = 2,
                       .bytes = 50,
                       .last_use = 2,
                       .restore_seconds = 0.001},
      ReclaimCandidate{.kind = ReclaimKind::kIdleState,
                       .owner = 0,
                       .id = 3,
                       .bytes = 0,
                       .last_use = 3,
                       .restore_seconds = 0.001,
                       .shared_blocks = {SharedBlockRef{.group = 9, .bytes = 100, .members = 2}}}};
  const auto mid_plan = SelectReclaim(mid, 50);
  ASSERT_TRUE(mid_plan.sufficient);
  EXPECT_EQ(mid_plan.bytes, 50U);
  ASSERT_EQ(mid_plan.victims.size(), 1U);
  EXPECT_EQ(mid[mid_plan.victims[0]].id, 2U) << "zero-byte co-holder A must be pruned";

  // Case 2: co-holder B is cut off by `below` (higher inflation/priority).
  std::vector<ReclaimCandidate> cutoff = {
      ReclaimCandidate{.kind = ReclaimKind::kIdleState,
                       .owner = 0,
                       .id = 10,
                       .bytes = 0,
                       .last_use = 1,
                       .inflation = 0.0,
                       .restore_seconds = 1e-10,
                       .shared_blocks = {SharedBlockRef{.group = 11, .bytes = 100, .members = 2}}},
      ReclaimCandidate{.kind = ReclaimKind::kIdleState,
                       .owner = 0,
                       .id = 11,
                       .bytes = 0,
                       .last_use = 2,
                       .inflation = 10.0,
                       .restore_seconds = 1e-10,
                       .shared_blocks = {SharedBlockRef{.group = 11, .bytes = 100, .members = 2}}},
      ReclaimCandidate{.kind = ReclaimKind::kIdleState,
                       .owner = 0,
                       .id = 12,
                       .bytes = 50,
                       .last_use = 3,
                       .inflation = 0.0,
                       .restore_seconds = 1e-10}};
  const auto cutoff_plan = SelectReclaim(cutoff, 50, /*below=*/5.0);
  ASSERT_TRUE(cutoff_plan.sufficient);
  EXPECT_EQ(cutoff_plan.bytes, 50U);
  ASSERT_EQ(cutoff_plan.victims.size(), 1U);
  EXPECT_EQ(cutoff[cutoff_plan.victims[0]].id, 12U) << "group cut off by below must be excluded";
}

// A swap's reclaim (RunDeferredReclaim): weight victims are deferred to
// the swap, never taken; a taken victim that gives back less than it
// counted (a graph whose charge did not move) leaves the round short, and
// the next one, without it, selects for the rest: the swap's room comes
// from the weights instead of ending short (RE-155).
TEST(ReclaimOrder, ASwapsReclaimSelectsAgainWhenATakenVictimGaveLess) {
  using llmp::memory::RunDeferredReclaim;
  std::vector<std::uint64_t> taken;
  std::vector<std::uint64_t> deferred;
  std::map<std::uint64_t, std::uint64_t> gives;  // a graph's actual release
  int rounds = 0;
  const auto gather = [&](std::vector<ReclaimCandidate>& out, double&) {
    ++rounds;
    for (const std::uint64_t id : {1U, 2U}) {
      if (std::ranges::find(taken, id) == taken.end())
        out.push_back({.kind = ReclaimKind::kGraph,
                       .owner = 0,
                       .id = id,
                       .bytes = 100,
                       .last_use = id,
                       .restore_seconds = 0.00001});
    }
    for (const std::uint64_t id : {10U, 11U, 12U, 13U}) {
      if (std::ranges::find(deferred, id) == deferred.end())
        out.push_back({.kind = ReclaimKind::kIdleWeights,
                       .owner = 1,
                       .id = id,
                       .bytes = 100,
                       .last_use = 5,
                       .restore_seconds = 0.1});
    }
  };
  const auto take = [&](const ReclaimCandidate& c) -> std::uint64_t {
    EXPECT_NE(c.kind, ReclaimKind::kIdleWeights);
    taken.push_back(c.id);
    return gives.contains(c.id) ? gives[c.id] : c.bytes;
  };
  const auto defer = [&](const ReclaimCandidate& c, double) -> std::uint64_t {
    deferred.push_back(c.id);
    return c.bytes;
  };
  const auto reset = [&](std::map<std::uint64_t, std::uint64_t> g) {
    gives = std::move(g);
    taken.clear();
    deferred.clear();
    rounds = 0;
  };
  // Every graph gives its count: one round, the graphs cover it.
  reset({});
  auto run = RunDeferredReclaim(150, gather, take, defer);
  EXPECT_EQ(run.freed, 200U);
  EXPECT_EQ(run.deferred, 0U);
  EXPECT_FALSE(run.short_of_need);
  EXPECT_EQ(rounds, 1);
  // The graphs give nothing (below the floor): the next round defers
  // weights for the whole need.
  reset({{1, 0}, {2, 0}});
  run = RunDeferredReclaim(150, gather, take, defer);
  EXPECT_EQ(run.freed, 0U);
  EXPECT_EQ(run.deferred, 200U);
  EXPECT_FALSE(run.short_of_need);
  EXPECT_THAT(taken, ElementsAre(1U, 2U));
  EXPECT_THAT(deferred, ElementsAre(10U, 11U));
  EXPECT_EQ(rounds, 2);
  // One gives part: the rest from one weight.
  reset({{2, 30}});
  run = RunDeferredReclaim(150, gather, take, defer);
  EXPECT_EQ(run.freed, 130U);
  EXPECT_EQ(run.deferred, 100U);
  EXPECT_THAT(deferred, ElementsAre(10U));
  // More than there is: nothing taken or deferred.
  reset({});
  run = RunDeferredReclaim(1000, gather, take, defer);
  EXPECT_EQ(run.freed + run.deferred, 0U);
  EXPECT_TRUE(run.short_of_need);
  EXPECT_TRUE(taken.empty());
  EXPECT_TRUE(deferred.empty());
}

// A swap's reclaim loops on what is still needed, not on a victim giving
// less than its own bytes: a shared plan selected for its group's program
// too, whose program stays (another wrapper, say), leaves the need short
// though the plan gave all its own bytes, and the next round defers a
// weight for the rest.
TEST(ReclaimOrder, ASwapsReclaimSelectsAgainWhileTheNeedIsNotCovered) {
  using llmp::memory::RunDeferredReclaim;
  bool plan_taken = false;
  std::vector<std::uint64_t> deferred;
  int rounds = 0;
  const auto gather = [&](std::vector<ReclaimCandidate>& out, double&) {
    ++rounds;
    if (!plan_taken)
      out.push_back({.kind = ReclaimKind::kPlan,
                     .owner = 0,
                     .id = 1,
                     .bytes = 100,
                     .last_use = 1,
                     .restore_seconds = 0.00001,
                     .shared_group = 7,
                     .shared_bytes = 100,
                     .shared_members = 1});
    for (const std::uint64_t id : {10U, 11U}) {
      if (std::ranges::find(deferred, id) == deferred.end())
        out.push_back({.kind = ReclaimKind::kIdleWeights,
                       .owner = 1,
                       .id = id,
                       .bytes = 100,
                       .last_use = 5,
                       .restore_seconds = 0.1});
    }
  };
  const auto take = [&](const ReclaimCandidate& c) -> std::uint64_t {
    plan_taken = true;
    return c.bytes;  // its own bytes; the shared program stays
  };
  const auto defer = [&](const ReclaimCandidate& c, double) -> std::uint64_t {
    deferred.push_back(c.id);
    return c.bytes;
  };
  const auto run = RunDeferredReclaim(150, gather, take, defer);
  EXPECT_TRUE(plan_taken);
  EXPECT_EQ(run.freed, 100U);
  EXPECT_EQ(run.deferred, 100U);
  EXPECT_FALSE(run.short_of_need);
  EXPECT_EQ(rounds, 2);
}

// A charge moves in whole extents: plans and graphs that together cross no
// extent boundary give back nothing. With the charge 1.75 MiB past the
// floor (2 MiB booked), four cheap 260 KiB graphs are each offered for a
// 200 KiB need, but no number of them frees an extent; once a round's
// graph gave nothing, later rounds offer no plan or graph, so the rounds
// do not run out on them and the need is taken from the weights (RE-155).
TEST(ReclaimOrder, PlansAndGraphsThatGaveNothingAreNotOfferedAgain) {
  using llmp::memory::LimitPlansToCharge;
  using llmp::memory::RunDeferredReclaim;
  using llmp::memory::RunReclaim;
  constexpr std::uint64_t kKiB = 1024;
  constexpr std::uint64_t kMiB = 1024 * kKiB;
  const auto charge = [](std::uint64_t past) {
    return (past + 2 * kMiB - 1) / (2 * kMiB) * 2 * kMiB;
  };
  std::uint64_t past = 0;  // what the plans and graphs hold past the floor
  std::vector<std::uint64_t> taken;
  std::vector<std::uint64_t> weights;
  int rounds = 0;
  const auto gather = [&](std::vector<ReclaimCandidate>& out, double&) {
    ++rounds;
    for (const std::uint64_t id : {1U, 2U, 3U, 4U}) {
      if (std::ranges::find(taken, id) == taken.end())
        out.push_back({.kind = ReclaimKind::kGraph,
                       .owner = 0,
                       .id = id,
                       .bytes = 260 * kKiB,
                       .last_use = id,
                       .restore_seconds = 0.00001});
    }
    for (const std::uint64_t id : {10U, 11U}) {
      if (std::ranges::find(weights, id) == weights.end())
        out.push_back({.kind = ReclaimKind::kIdleWeights,
                       .owner = 1,
                       .id = id,
                       .bytes = 2 * kMiB,
                       .last_use = 5,
                       .restore_seconds = 0.1});
    }
  };
  // A graph frees what the charge (whole extents) fell.
  const auto take = [&](const ReclaimCandidate& c) -> std::uint64_t {
    if (c.kind == ReclaimKind::kIdleWeights) {
      weights.push_back(c.id);
      return c.bytes;
    }
    taken.push_back(c.id);
    const std::uint64_t before = charge(past);
    past -= std::min(past, c.bytes);
    return before - charge(past);
  };
  const auto plan_charge = [&] { return charge(past); };
  // The graphs alone are offered for the need: the charge covers them.
  past = 1792 * kKiB;
  {
    std::vector<ReclaimCandidate> candidates;
    double below = 0;
    gather(candidates, below);
    LimitPlansToCharge(candidates, plan_charge());
    EXPECT_EQ(std::ranges::count(candidates, ReclaimKind::kGraph, &ReclaimCandidate::kind), 4);
  }
  // A swap's: one graph tried, then a weight deferred.
  rounds = 0;
  const auto defer = [&](const ReclaimCandidate& c, double) -> std::uint64_t {
    weights.push_back(c.id);
    return c.bytes;
  };
  auto run = RunDeferredReclaim(200 * kKiB, gather, take, defer, {}, plan_charge);
  EXPECT_EQ(run.freed, 0U);
  EXPECT_EQ(run.deferred, 2 * kMiB);
  EXPECT_FALSE(run.short_of_need);
  EXPECT_EQ(taken.size(), 1U);
  EXPECT_THAT(weights, ElementsAre(10U));
  EXPECT_EQ(rounds, 2);
  // Pressure's (RunReclaim): the same, the weight taken.
  past = 1792 * kKiB;
  taken.clear();
  weights.clear();
  rounds = 0;
  run = RunReclaim(200 * kKiB, false, gather, take, {}, {}, plan_charge);
  EXPECT_EQ(run.freed, 2 * kMiB);
  EXPECT_FALSE(run.short_of_need);
  EXPECT_EQ(taken.size(), 1U);
  EXPECT_THAT(weights, ElementsAre(10U));
  EXPECT_EQ(rounds, 2);
}

// Eviction explanations (M6 D1): built from a selection itself, so a
// what-if's (SelectReclaim on the same candidates, nothing taken) names
// the victims the reclaim then takes, each row a kind and an owner with
// its count, bytes and lowest priority, and the cheapest candidates passed
// over as kept, each priority at least the victims'.
TEST(ReclaimExplanation, AWhatIfNamesTheVictimsTheReclaimTakes) {
  using llmp::memory::ExplainSelection;
  using llmp::memory::ReclaimExplanation;
  std::vector<ReclaimCandidate> candidates;
  // Owner 1's idle weights in eight extents, owner 0's idle state, graphs
  // and plans: a need of 2.5 extents takes three of the weights first.
  for (std::uint64_t i = 0; i < 8; ++i) {
    candidates.push_back({.kind = ReclaimKind::kIdleWeights,
                          .owner = 1,
                          .id = 10 + i,
                          .bytes = kGiB / 8,
                          .last_use = 1 + i,
                          .restore_seconds = 0.01});
  }
  for (const auto& c : Measured()) {
    if (c.kind != ReclaimKind::kIdleWeights) candidates.push_back(c);
  }
  const std::uint64_t needed = (kGiB / 8) * 5 / 2;
  ReclaimExplanation what_if;
  ExplainSelection(candidates, SelectReclaim(candidates, needed), needed,
                   std::numeric_limits<double>::infinity(), what_if);
  EXPECT_EQ(what_if.rounds, 1U);
  EXPECT_TRUE(what_if.sufficient);
  EXPECT_EQ(what_if.needed, needed);
  EXPECT_EQ(what_if.candidates, candidates.size());
  ASSERT_EQ(what_if.victims.size(), 1U);
  EXPECT_EQ(what_if.victims[0].kind, ReclaimKind::kIdleWeights);
  EXPECT_EQ(what_if.victims[0].owner, 1U);
  EXPECT_EQ(what_if.victims[0].count, 3U);
  EXPECT_EQ(what_if.victims[0].bytes, 3 * (kGiB / 8));
  EXPECT_NEAR(what_if.victims[0].restore_seconds, 0.03, 1e-9);
  // Kept: the next weights (one row for the owner), then the other kinds.
  ASSERT_FALSE(what_if.kept.empty());
  EXPECT_EQ(what_if.kept[0].kind, ReclaimKind::kIdleWeights);
  EXPECT_EQ(what_if.kept[0].count, 5U);
  for (const auto& kept : what_if.kept) {
    EXPECT_GE(kept.priority, what_if.victims[0].priority);
  }
  EXPECT_LE(what_if.kept.size(), llmp::memory::kExplainedKeptRows);

  // The reclaim over the same candidates, told each selection as made.
  ReclaimExplanation taken;
  std::vector<std::uint64_t> gone;
  const auto run = RunReclaim(
      needed, false, [&](auto& out, double&) { out = candidates; },
      [&](const ReclaimCandidate& c) {
        gone.push_back(c.id);
        return c.bytes;
      },
      {},
      [&](auto offered, const auto& plan) {
        ExplainSelection(offered, plan, needed, std::numeric_limits<double>::infinity(), taken);
      });
  EXPECT_EQ(run.freed, 3 * (kGiB / 8));
  EXPECT_THAT(gone, ElementsAre(10U, 11U, 12U));
  ASSERT_EQ(taken.victims.size(), what_if.victims.size());
  EXPECT_EQ(taken.victims[0].kind, what_if.victims[0].kind);
  EXPECT_EQ(taken.victims[0].owner, what_if.victims[0].owner);
  EXPECT_EQ(taken.victims[0].count, what_if.victims[0].count);
  EXPECT_EQ(taken.victims[0].bytes, what_if.victims[0].bytes);
  EXPECT_EQ(taken.selected_bytes, what_if.selected_bytes);
}

// Bounded: victims past the row bound are counted, not kept; a stale
// candidate's row says so; the log keeps the last records, the oldest
// dropped and counted, each occasion cut to its bound.
TEST(ReclaimExplanation, RowsAndTheLogAreBounded) {
  using llmp::memory::ExplainSelection;
  using llmp::memory::ReclaimExplanation;
  using llmp::memory::ReclaimLog;
  using llmp::memory::ReclaimRecord;
  std::vector<ReclaimCandidate> candidates;
  for (std::uint32_t owner = 0; owner < 20; ++owner) {
    candidates.push_back({.kind = ReclaimKind::kPlan,
                          .owner = owner,
                          .id = owner,
                          .bytes = 100,
                          .last_use = owner,
                          .restore_seconds = 0.01,
                          .stale = owner == 0});
  }
  ReclaimExplanation e;
  ExplainSelection(candidates, SelectReclaim(candidates, 100 * 20), 100 * 20, 0.0, e);
  EXPECT_TRUE(e.sufficient);
  EXPECT_EQ(e.victims.size(), llmp::memory::kExplainedVictimRows);
  EXPECT_EQ(e.victims_past_rows, 20U - llmp::memory::kExplainedVictimRows);
  EXPECT_TRUE(e.kept.empty());
  EXPECT_TRUE(e.victims[0].stale);  // the stale one goes first
  EXPECT_EQ(e.victims[0].reuse, 0.0);
  EXPECT_EQ(e.below, 0.0);

  ReclaimLog log(3);
  // A selection that chose nothing (no candidate, or none needed) is not
  // logged: the ring holds only decisions that took something.
  ReclaimRecord nothing;
  ExplainSelection({}, SelectReclaim({}, kGiB), kGiB, 0.0, nothing.explanation);
  EXPECT_EQ(nothing.explanation.rounds, 1U);
  EXPECT_TRUE(nothing.explanation.victims.empty());
  EXPECT_FALSE(log.Push(std::move(nothing)));
  EXPECT_EQ(log.recorded(), 0U);
  EXPECT_TRUE(log.records().empty());
  for (int i = 0; i < 5; ++i) {
    ReclaimRecord record;
    record.why = std::string(200, 'x');
    record.needed = static_cast<std::uint64_t>(i);
    record.explanation = e;  // twenty victims, past the rows included
    EXPECT_TRUE(log.Push(std::move(record)));
  }
  EXPECT_EQ(log.recorded(), 5U);
  EXPECT_EQ(log.dropped(), 2U);
  ASSERT_EQ(log.records().size(), 3U);
  EXPECT_EQ(log.records().front().sequence, 3U);
  EXPECT_EQ(log.records().back().needed, 4U);
  EXPECT_EQ(log.records().back().why.size(), llmp::memory::kReclaimWhyBytes);
}

TEST(ReclaimOrder, WeightBatchesCreditCompletedVictimsAndRetryOnlyUntriedOnes) {
  std::set<std::uint64_t> gone;
  std::vector<std::vector<std::uint64_t>> batches;
  const auto gather = [&](std::vector<ReclaimCandidate>& out, double&) {
    for (std::uint64_t id = 1; id <= 4; ++id) {
      if (!gone.contains(id)) {
        out.push_back({.kind = ReclaimKind::kIdleWeights,
                       .id = id,
                       .bytes = 100,
                       .last_use = id,
                       .restore_seconds = 0.01});
      }
    }
  };
  const auto take = [](const ReclaimCandidate&) -> std::uint64_t {
    ADD_FAILURE() << "weights should use the batch path";
    return 0;
  };
  const auto batch = [&](std::span<const ReclaimCandidate> victims,
                         std::span<std::uint64_t> freed) {
    batches.emplace_back();
    for (std::size_t i = 0; i < victims.size(); ++i) {
      batches.back().push_back(victims[i].id);
      if (victims[i].id != 1) {
        gone.insert(victims[i].id);
        freed[i] = victims[i].bytes;
      }
    }
  };
  const auto reclaims = llmp::memory::ReclaimsTaken();
  const auto run = RunReclaim(250, false, gather, take, batch);
  EXPECT_EQ(run.freed, 300U);
  EXPECT_FALSE(run.short_of_need);
  EXPECT_THAT(batches, ElementsAre(ElementsAre(1U, 2U, 3U), ElementsAre(4U)));
  // One reclaim per model a batch took weights from: the first batch's two
  // completed extents count once, the second's one once more.
  EXPECT_EQ(llmp::memory::ReclaimsTaken() - reclaims, 2U);
}

TEST(ReclaimOrder, AWeightBatchAgesOtherCandidatesOnceAModelNotOncePerExtent) {
  // 512 extents of two models' weights (1 GiB) go in one batch: two
  // reclaims, so a plan last used just before keeps a quarter of its
  // chance of reuse rather than none.
  const auto gather = [](std::vector<ReclaimCandidate>& out, double&) {
    for (std::uint64_t id = 1; id <= 512; ++id) {
      out.push_back({.kind = ReclaimKind::kIdleWeights,
                     .owner = static_cast<std::uint32_t>(id % 2),
                     .id = id,
                     .bytes = 2U << 20U,
                     .last_use = id,
                     .restore_seconds = 0.0002});
    }
  };
  const auto take = [](const ReclaimCandidate&) -> std::uint64_t { return 0; };
  const auto batch = [](std::span<const ReclaimCandidate> victims, std::span<std::uint64_t> freed) {
    for (std::size_t i = 0; i < victims.size(); ++i) freed[i] = victims[i].bytes;
  };
  const llmp::memory::ReclaimStamp used = llmp::memory::StampUse();
  const auto run = RunReclaim(std::uint64_t{1} << 30U, false, gather, take, batch);
  EXPECT_EQ(run.freed, std::uint64_t{1} << 30U);
  ReclaimCandidate plan{.kind = ReclaimKind::kPlan, .owner = 2, .id = 1, .bytes = 1U << 20U};
  llmp::memory::SetUse(plan, used);
  EXPECT_EQ(plan.reclaims_since, 2U);
  EXPECT_NEAR(llmp::memory::ReuseChance(plan), 0.25, 1e-3);
}

TEST(ReclaimOrder, WeightExtentPopulationKeepsTheSameDeterministicOrder) {
  std::vector<ReclaimCandidate> candidates;
  constexpr std::size_t kCandidates = 100000;
  candidates.reserve(kCandidates);
  for (std::size_t i = 0; i < kCandidates; ++i) {
    candidates.push_back({.kind = ReclaimKind::kIdleWeights,
                          .owner = static_cast<std::uint32_t>(i / 25000),
                          .id = i,
                          .bytes = 2U << 20U,
                          .last_use = i,
                          .restore_seconds = 0.0002});
  }
  const auto start = std::chrono::steady_clock::now();
  const auto plan = SelectReclaim(candidates, 5000ULL * (2U << 20U));
  const auto elapsed = std::chrono::steady_clock::now() - start;
  RecordProperty(
      "selection_microseconds",
      std::to_string(std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count()));
  ASSERT_TRUE(plan.sufficient);
  ASSERT_EQ(plan.victims.size(), 5000U);
  for (std::size_t i = 0; i < plan.victims.size(); ++i) EXPECT_EQ(plan.victims[i], i);
}

TEST(ReclaimOrder, WeightBatchStopsAtActualRemainingNeedAfterRoundedPlanRelease) {
  const auto gather = [](std::vector<ReclaimCandidate>& out, double&) {
    out = {{.kind = ReclaimKind::kGraph, .id = 1, .bytes = 100, .restore_seconds = 0.00001},
           {.kind = ReclaimKind::kIdleWeights, .id = 2, .bytes = 100, .restore_seconds = 0.1},
           {.kind = ReclaimKind::kIdleWeights, .id = 3, .bytes = 100, .restore_seconds = 0.1},
           {.kind = ReclaimKind::kIdleWeights, .id = 4, .bytes = 100, .restore_seconds = 0.1}};
  };
  const auto take = [](const ReclaimCandidate& c) -> std::uint64_t {
    EXPECT_EQ(c.kind, ReclaimKind::kGraph);
    return 230;  // the pinned charge dropped past a rounded boundary
  };
  std::size_t tried_weights = 0;
  const auto batch = [&](std::span<const ReclaimCandidate> victims,
                         std::span<std::uint64_t> freed) {
    tried_weights += victims.size();
    for (std::size_t i = 0; i < victims.size(); ++i) freed[i] = victims[i].bytes;
  };
  const auto run = RunReclaim(250, false, gather, take, batch);
  EXPECT_EQ(run.freed, 330U);
  EXPECT_EQ(tried_weights, 1U);
}

TEST(ReclaimOrder, DrafterWeightsGoBeforeTargetWeightsEvenIfNewer) {
  constexpr std::uint64_t kExtent = 2U << 20U;
  std::vector<ReclaimCandidate> candidates = {
      {.kind = ReclaimKind::kIdleWeights,
       .owner = 0,
       .id = 10,
       .bytes = kExtent,
       .last_use = 1,
       .inflation = 1.0,
       .restore_seconds = 0.01,
       .drafter = false},
      {.kind = ReclaimKind::kIdleWeights,
       .owner = 0,
       .id = 11,
       .bytes = kExtent,
       .last_use = 2,
       .inflation = 1.0,
       .restore_seconds = 0.01,
       .drafter = false},
      // Drafter loaded after target (newer last_use), still reclaimed first.
      {.kind = ReclaimKind::kIdleWeights,
       .owner = 0,
       .id = 20,
       .bytes = kExtent,
       .last_use = 100,
       .inflation = 1.0,
       .restore_seconds = 0.01,
       .drafter = true},
      {.kind = ReclaimKind::kIdleWeights,
       .owner = 0,
       .id = 21,
       .bytes = kExtent,
       .last_use = 101,
       .inflation = 1.0,
       .restore_seconds = 0.01,
       .drafter = true},
      // An older idle model (lower inflation) still goes before both.
      {.kind = ReclaimKind::kIdleWeights,
       .owner = 1,
       .id = 30,
       .bytes = kExtent,
       .last_use = 50,
       .inflation = 0.0,
       .restore_seconds = 0.01,
       .drafter = false},
  };
  const auto order = ReclaimOrder(candidates);
  ASSERT_EQ(order.size(), 5U);
  EXPECT_EQ(candidates[order[0]].id, 30U);
  EXPECT_EQ(candidates[order[1]].id, 20U);
  EXPECT_EQ(candidates[order[2]].id, 21U);
  EXPECT_EQ(candidates[order[3]].id, 10U);
  EXPECT_EQ(candidates[order[4]].id, 11U);
}

TEST(ReclaimOrder, SharedPlanGroupCreditsSharedBytesStrictlyOnFinalMemberInAnyOrder) {
  constexpr std::uint64_t kShared = 8U << 20U;
  constexpr std::uint64_t kWrapper = 24U << 10U;
  // Test both forward and reversed last_use orders for a 3-member shared group.
  for (const bool reverse_order : {false, true}) {
    SCOPED_TRACE(reverse_order ? "reverse" : "forward");
    std::vector<ReclaimCandidate> c = {
        {.kind = ReclaimKind::kPlan,
         .owner = 0,
         .id = 1,
         .bytes = kWrapper,
         .last_use = reverse_order ? 30U : 10U,
         .restore_seconds = 1.0,
         .shared_group = 1,
         .shared_bytes = kShared,
         .shared_members = 3},
        {.kind = ReclaimKind::kPlan,
         .owner = 0,
         .id = 2,
         .bytes = kWrapper,
         .last_use = 20U,
         .restore_seconds = 0.001,
         .shared_group = 1,
         .shared_bytes = kShared,
         .shared_members = 3},
        {.kind = ReclaimKind::kPlan,
         .owner = 0,
         .id = 3,
         .bytes = kWrapper,
         .last_use = reverse_order ? 10U : 30U,
         .restore_seconds = 0.001,
         .shared_group = 1,
         .shared_bytes = kShared,
         .shared_members = 3},
    };
    const auto costs = KindCosts(c);
    const double expected_gib = static_cast<double>((3 * kWrapper) + kShared) / (1ULL << 30U);
    EXPECT_NEAR(costs[static_cast<std::size_t>(ReclaimKind::kPlan)], 1.002 / expected_gib, 1e-6);

    // A need covered by a single wrapper takes only 1 member and credits only its wrapper bytes.
    const auto one = SelectReclaim(c, kWrapper);
    EXPECT_TRUE(one.sufficient);
    EXPECT_EQ(one.victims.size(), 1U);
    EXPECT_EQ(one.bytes, kWrapper);

    // A need exceeding 2 wrappers requires all 3 members to unlock shared_bytes.
    const auto full = SelectReclaim(c, (2 * kWrapper) + 1);
    EXPECT_TRUE(full.sufficient);
    EXPECT_EQ(full.victims.size(), 3U);
    EXPECT_EQ(full.bytes, (3 * kWrapper) + kShared);
  }
}

TEST(ReclaimOrder, SharedPlanGroupWithPinnedOrFloorProtectedMemberNeverCreditsSharedBytes) {
  constexpr std::uint64_t kShared = 8U << 20U;
  constexpr std::uint64_t kWrapper = 24U << 10U;

  // 1) One member is pinned (absent from candidates): only 1 of 2 members is offered.
  {
    const std::vector<ReclaimCandidate> c = {
        {.kind = ReclaimKind::kPlan,
         .owner = 0,
         .id = 1,
         .bytes = kWrapper,
         .last_use = 10,
         .restore_seconds = 1.0,
         .shared_group = 1,
         .shared_bytes = kShared,
         .shared_members = 2},
    };
    const auto costs = KindCosts(c);
    const double expected_gib = static_cast<double>(kWrapper) / (1ULL << 30U);
    EXPECT_NEAR(costs[static_cast<std::size_t>(ReclaimKind::kPlan)], 1.0 / expected_gib, 1e-6);
    const auto plan = SelectReclaim(c, kWrapper + 1);
    EXPECT_FALSE(plan.sufficient);
    EXPECT_EQ(plan.bytes, kWrapper);
  }

  // 2) ProtectFloor protects the newest member of a 2-member shared group:
  // `shared_bytes` is counted once toward `floor_bytes`, and the remaining
  // unprotected sibling can never credit `shared_bytes`.
  {
    std::vector<ReclaimCandidate> c = {
        {.kind = ReclaimKind::kPlan,
         .owner = 0,
         .id = 1,
         .bytes = kWrapper,
         .last_use = 10,
         .restore_seconds = 1.0,
         .running = true,
         .shared_group = 1,
         .shared_bytes = kShared,
         .shared_members = 2},
        {.kind = ReclaimKind::kPlan,
         .owner = 0,
         .id = 2,
         .bytes = kWrapper,
         .last_use = 20,
         .restore_seconds = 0.001,
         .running = true,
         .shared_group = 1,
         .shared_bytes = kShared,
         .shared_members = 2},
    };
    // A floor of `kShared + kWrapper` is satisfied by protecting just the newest wrapper.
    ProtectFloor(c, kShared + kWrapper);
    ASSERT_EQ(c.size(), 1U);
    EXPECT_EQ(c[0].id, 1U);
    const auto plan = SelectReclaim(c, kWrapper + 1);
    EXPECT_FALSE(plan.sufficient);
    EXPECT_EQ(plan.bytes, kWrapper);
  }

  // 3) ProtectFloor counts `shared_bytes` at most once per group even when
  // multiple wrappers of the same group are protected.
  {
    std::vector<ReclaimCandidate> c = {
        {.kind = ReclaimKind::kPlan,
         .owner = 0,
         .id = 1,
         .bytes = kWrapper,
         .last_use = 10,
         .restore_seconds = 0.5,
         .running = true},
        {.kind = ReclaimKind::kPlan,
         .owner = 0,
         .id = 2,
         .bytes = kWrapper,
         .last_use = 20,
         .restore_seconds = 1.0,
         .running = true,
         .shared_group = 2,
         .shared_bytes = kShared,
         .shared_members = 2},
        {.kind = ReclaimKind::kPlan,
         .owner = 0,
         .id = 3,
         .bytes = kWrapper,
         .last_use = 30,
         .restore_seconds = 0.001,
         .running = true,
         .shared_group = 2,
         .shared_bytes = kShared,
         .shared_members = 2},
    };
    // Protecting id=3 counts kShared + kWrapper; protecting id=2 adds only kWrapper
    // (not a second kShared), so all three fit a floor of kShared + 3*kWrapper,
    // and one byte less leaves the oldest, id=1, a candidate.
    auto under = c;
    ProtectFloor(c, kShared + (3 * kWrapper));
    EXPECT_TRUE(c.empty());
    ProtectFloor(under, kShared + (3 * kWrapper) - 1);
    ASSERT_EQ(under.size(), 1U);
    EXPECT_EQ(under[0].id, 1U);
  }

  // 4) A zero-byte shared wrapper whose sibling is absent (pinned/protected/tried)
  // is excluded from ReclaimOrder and SelectReclaim so it is not evicted for 0 B.
  {
    const std::vector<ReclaimCandidate> c = {
        {.kind = ReclaimKind::kPlan,
         .owner = 0,
         .id = 1,
         .bytes = 0,
         .last_use = 10,
         .restore_seconds = 1.0,
         .shared_group = 3,
         .shared_bytes = kShared,
         .shared_members = 2},
    };
    EXPECT_TRUE(ReclaimOrder(c).empty());
    const auto plan = SelectReclaim(c, 1);
    EXPECT_FALSE(plan.sufficient);
    EXPECT_TRUE(plan.victims.empty());
    EXPECT_EQ(plan.bytes, 0U);
  }
}

}  // namespace
