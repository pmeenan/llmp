// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "scheduler/cohort_policy.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace llmp::scheduler {
namespace {
using namespace std::chrono_literals;
using Head = CohortPolicy::Head;
using Role = CohortPolicy::Role;
using Point = CohortPolicy::Point;
using Unit = CohortPolicy::Unit;
using Action = CohortPolicy::Action;
constexpr CohortPolicy::Clock::time_point kStart{};
constexpr auto kNever = CohortPolicy::Clock::time_point::max();
constexpr std::size_t kCapacity = 4;
// The runtime's rules with no guard set: every request interactive, a turn
// ends at the 30 s quantum (the [client] default).
const CohortPolicy::Rules kTurns{.quantum = 30s};

// The queue at one look: its head, and where another model's first request waits.
CohortPolicy::Queue Q(Head head, std::optional<std::size_t> other = std::nullopt) {
  if (head == Head::kOtherModel) other = 0;
  return {.head = head, .other = other};
}

// One decision, as the executor (Server::ServeCooperative) makes it.
struct Step {
  Point point = Point::kPass;
  CohortPolicy::Queue queue{};
  std::chrono::seconds at{};                          // kPass's now, from kStart
  std::size_t active = 1;                             // kAdmit, kWait
  std::size_t attempts = 0;                           // kAdmit
  bool release = false;                               // kPass, kAdmit
  bool suspended_elsewhere = false;                   // kWait
  bool stopped = false;                               // kEnd
  RequestClass running = RequestClass::kInteractive;  // kPass, kWait
  std::uint32_t pauses = 0;                           // kPass, kWait
};
std::expected<Action, std::string> Ask(CohortPolicy& policy, const Step& step) {
  return policy.Decide({.point = step.point,
                        .queue = step.queue,
                        .active = step.active,
                        .capacity = kCapacity,
                        .attempts = step.attempts,
                        .suspended_elsewhere = step.suspended_elsewhere,
                        .release_pending = step.release,
                        .stopped = step.stopped,
                        .running = step.running,
                        .pauses = step.pauses,
                        .now = kStart + step.at});
}
// One the executor asks in its order: a decision, never an error.
Action Decide(CohortPolicy& policy, const Step& step) {
  auto action = Ask(policy, step);
  EXPECT_TRUE(action.has_value()) << action.error();
  return action.value_or(Action{});
}

struct Waiting {
  std::string_view model;
  RequestClass tier;
  bool held = false;
  std::chrono::seconds arrival{};
};
void Order(std::deque<Waiting>& queue, std::chrono::seconds now) {
  CohortPolicy::Order(
      queue, kStart + now, 60s, [](const Waiting& w) { return w.model; },
      [](const Waiting& w) { return w.held; }, [](const Waiting& w) { return w.tier; },
      [](const Waiting& w) { return kStart + w.arrival; });
}

TEST(CohortPolicy, IncompatibleHeadWakesAtStarvationAndRunsBeforeRestore) {
  CohortPolicy policy({.starvation_bound = 60s}, kStart);
  policy.UnitCompleted(kStart, Unit::kProgress);
  auto queue = Q(Head::kIncompatible);
  const auto look = [&](auto now) {
    policy.ConsiderHead(queue, RequestClass::kBackground, RequestClass::kInteractive, kStart, now);
    return queue;
  };
  EXPECT_FALSE(Decide(policy, {.queue = look(kStart)}).yield_for_switch);
  EXPECT_EQ(Decide(policy, {.point = Point::kWait}).wake, kStart + 60s);
  EXPECT_TRUE(Decide(policy, {.queue = look(kStart + 60s), .at = 60s}).yield_for_switch);
  policy.ContinuationRetired();
  EXPECT_TRUE(Decide(policy, {.point = Point::kEnd, .queue = queue}).run_substitute);
  EXPECT_EQ(queue.other, 0U);
}

TEST(CohortPolicy, SerialRealtimeHeadInterruptsALowerClassSubstitute) {
  using enum RequestClass;
  CohortPolicy policy(kTurns, kStart, Role::kSubstitute, kBackground);
  policy.UnitCompleted(kStart, Unit::kProgress);
  auto queue = Q(Head::kIncompatible, 1);
  policy.ConsiderHead(queue, kRealtime, kPriority, kStart, kStart);
  EXPECT_TRUE(Decide(policy, {.queue = queue, .running = kPriority}).yield_for_switch);
  EXPECT_EQ(queue.other, 0U);
  policy.ContinuationRetired();
  EXPECT_TRUE(Decide(policy, {.point = Point::kEnd, .queue = queue}).run_substitute);
}

TEST(CohortPolicy, RealtimePrecedesPriorityWithinSwitchingGuards) {
  using enum RequestClass;
  std::deque<Waiting> queue{{"bg", kBackground},
                            {"ia", kInteractive},
                            {"urgent", kPriority},
                            {"live", kRealtime, false, 1s}};
  Order(queue, 2s);
  EXPECT_EQ(queue.front().tier, kRealtime);
  Order(queue, 60s);
  EXPECT_NE(queue.front().tier, kRealtime);
  queue = {{"urgent", kPriority}, {"live", kBackground, true}, {"live", kRealtime}};
  Order(queue, 2s);
  EXPECT_TRUE(queue.front().held);
  EXPECT_EQ(queue[1].tier, kRealtime);
  const CohortPolicy::Rules rules{.quantum = 30s, .minimum_run = 5s, .starvation_bound = 60s};
  for (auto lower : {kBackground, kInteractive, kPriority}) {
    EXPECT_EQ(rules.PauseAt(lower, kRealtime, 1s), 5s);
    EXPECT_EQ(rules.PauseAt(kRealtime, lower, 1s), 61s);
  }
}

TEST(CohortPolicy, HeldSubstitutePrecedesFreshPriorityPeer) {
  using enum RequestClass;
  std::deque<Waiting> queue{{"alpha", kInteractive}, {"tiny", kPriority}};
  std::deque<Waiting> suspended{{"tiny", kInteractive, true}};
  CohortPolicy(kTurns, kStart, Role::kSubstitute).Restore(queue, suspended, [](const Waiting& w) {
    return w.model;
  });
  ASSERT_TRUE(queue[1].held);
  Order(queue, 1s);
  while (queue.front().model != "tiny") queue.pop_front();
  EXPECT_TRUE(queue.front().held);
  queue.pop_front();
  EXPECT_EQ(queue.front().tier, kPriority);
}

TEST(CohortPolicy, FlexAgesPastSteadySameModelArrivals) {
  using enum RequestClass;
  std::deque<Waiting> queue{{"alpha", kBackground}};
  for (auto t = 1s; t <= 60s; t += 1s) {
    queue.push_back({"alpha", t.count() % 2 ? kInteractive : kPriority, false, t});
    Order(queue, t);
    EXPECT_EQ(queue.front().tier == kBackground, t == 60s);
    queue.pop_front();
  }
}

TEST(CohortPolicy, OldestOtherWaiterGetsNextTurnAcrossTiers) {
  using enum RequestClass;
  std::deque<Waiting> queue{{"alpha", kInteractive, false, 61s},
                            {"tiny", kPriority, false, 60s},
                            {"beta", kInteractive, false, 1s},
                            {"gamma", kBackground}};
  Order(queue, 61s);
  auto seen = CohortPolicy::Look(
      queue, "alpha", [](const Waiting& w) { return w.model; }, [](const Waiting&) { return true; },
      [](const Waiting& w) { return w.tier; });
  ASSERT_TRUE(seen.other);
  EXPECT_EQ(queue[*seen.other].model, "gamma");
  seen.other_since = kStart + queue[*seen.other].arrival;
  CohortPolicy policy({.quantum = 30s, .starvation_bound = 60s}, kStart + 60s);
  policy.UnitCompleted(kStart + 61s, Unit::kProgress);
  EXPECT_TRUE(Decide(policy, {.queue = seen, .at = 61s, .running = kPriority}).yield_for_switch);
  policy.ContinuationRetired();
  EXPECT_TRUE(Decide(policy, {.point = Point::kEnd, .queue = seen}).run_substitute);
}

Step Pass(CohortPolicy::Queue queue, std::chrono::seconds at = {}, bool release = false) {
  return {.point = Point::kPass, .queue = queue, .at = at, .release = release};
}
Step Admit(CohortPolicy::Queue queue, std::size_t active = 1, std::size_t attempts = 0,
           bool release = false) {
  return {.point = Point::kAdmit,
          .queue = queue,
          .active = active,
          .attempts = attempts,
          .release = release};
}
Step Wait(std::size_t active = 1, bool suspended_elsewhere = false) {
  return {.point = Point::kWait, .active = active, .suspended_elsewhere = suspended_elsewhere};
}
Step End(CohortPolicy::Queue queue, bool stopped = false) {
  return {.point = Point::kEnd, .queue = queue, .stopped = stopped};
}
// A step for a cohort one of whose members was set aside `pauses` times.
Step Paused(Step step, std::uint32_t pauses) {
  step.pauses = pauses;
  return step;
}
// A step for a cohort of class `running`.
Step Running(Step step, RequestClass running) {
  step.running = running;
  return step;
}
constexpr RequestClass kBg = RequestClass::kBackground;
constexpr RequestClass kIa = RequestClass::kInteractive;
// Another model's request of class `waiting` at the queue's head.
CohortPolicy::Queue Other(RequestClass waiting) {
  return {.head = Head::kOtherModel, .other = 0, .other_class = waiting};
}

// A table row: a step and the action expected of it (only the field the
// step's point decides is compared).
struct Row {
  Row(Step s, bool e = false, std::optional<std::chrono::seconds> w = std::nullopt)
      : step(s), expected(e), wake(w) {}
  Step step;
  bool expected = false;                     // yield, admit, blocks or substitute
  std::optional<std::chrono::seconds> wake;  // kWait: the turn's end, none: never
};
void Expect(CohortPolicy& policy, const std::vector<Row>& rows) {
  for (std::size_t i = 0; i < rows.size(); ++i) {
    SCOPED_TRACE(i);
    const Row& row = rows[i];
    const Action action = Decide(policy, row.step);
    switch (row.step.point) {
      case Point::kPass:
        EXPECT_EQ(action.yield_for_switch, row.expected);
        break;
      case Point::kAdmit:
        EXPECT_EQ(action.admit, row.expected);
        break;
      case Point::kWait:
        EXPECT_EQ(action.blocks_waiters, row.expected);
        EXPECT_EQ(action.wake, row.wake ? kStart + *row.wake : kNever);
        break;
      case Point::kEnd:
        EXPECT_EQ(action.run_substitute, row.expected);
        break;
    }
  }
}

TEST(CohortPolicyTest, RefillFollowsCurrentHeadAndCapacityWithoutRefusingWork) {
  CohortPolicy policy(kTurns, kStart);
  Expect(policy, {
                     {Pass(Q(Head::kCompatible))},
                     {Admit(Q(Head::kCompatible)), true},
                     {Admit(Q(Head::kCompatible), kCapacity), false},
                     {Admit(Q(Head::kCompatible), 1, kCapacity), false},
                     {Admit(Q(Head::kIncompatible)), false},
                     {Admit(Q(Head::kCompatible)), false},  // drains for the incompatible head
                     {Wait(), true},
                     {Pass(Q(Head::kCompatible))},  // the incompatible request departed
                     {Admit(Q(Head::kCompatible)), true},
                 });
  policy.Deferred();
  Expect(policy, {
                     {Admit(Q(Head::kCompatible)), false},
                     {Wait(), true},
                     {Pass(Q(Head::kEmpty))},
                     {Admit(Q(Head::kEmpty)), false},
                     {Wait(), false},
                     {Pass(Q(Head::kEmpty))},
                     {Wait(kCapacity), true},
                     {Pass(Q(Head::kEmpty))},
                     {Wait(1, true), true},
                 });
}

TEST(CohortPolicyTest, FullCohortYieldsAtItsTurnOnlyForAnotherModel) {
  CohortPolicy policy(kTurns, kStart);
  policy.UnitCompleted(kStart + 1s, Unit::kProgress);
  Expect(policy, {
                     {Pass(Q(Head::kCompatible), 60s), false},
                     {Pass(Q(Head::kOtherModel), 29s), false},
                     {Admit(Q(Head::kOtherModel)), false},
                     {Wait(), true, 30s},
                     {Pass(Q(Head::kOtherModel), 30s), true},
                     // A request disappearing before any owner retired cancels the switch.
                     {Pass(Q(Head::kEmpty), 60s), false},
                     {Wait(), false, std::nullopt},
                 });
}

TEST(CohortPolicyTest, AnotherModelBehindACompatibleHeadEndsTheTurnWithoutBlockingFifoAdmission) {
  CohortPolicy policy(kTurns, kStart);
  policy.UnitCompleted(kStart + 1s, Unit::kProgress);
  const auto behind = Q(Head::kCompatible, 2);
  Expect(policy, {
                     {Pass(behind, 29s), false},
                     // Admission stays FIFO: the compatible head arrived first.
                     {Admit(behind), true},
                     {Wait(2), false, 30s},
                     {Pass(behind, 30s), true},
                 });
  policy.ContinuationRetired();
  // The substitute is that request, wherever it waits.
  Expect(policy, {{End(behind), true}});
}

TEST(CohortPolicyTest, PartialRetirementFinishesDrainingEvenWhenCompetingClientLeaves) {
  const auto retired = [] {
    CohortPolicy policy(kTurns, kStart);
    policy.ContinuationRetired();
    return policy;
  };
  auto policy = retired();
  Expect(policy, {
                     {Pass(Q(Head::kEmpty)), true},
                     {Admit(Q(Head::kCompatible)), false},
                     {Wait(), true, std::nullopt},
                     {End(Q(Head::kEmpty)), false},
                 });
  auto same = retired();
  Expect(same, {{End(Q(Head::kCompatible)), false}});
  auto other = retired();
  Expect(other, {{End(Q(Head::kOtherModel)), true}});
}

TEST(CohortPolicyTest, CompetingHeadFoundDuringRefillArmsThePausedReaderDeadline) {
  CohortPolicy policy(kTurns, kStart);
  policy.UnitCompleted(kStart + 1s, Unit::kProgress);
  Expect(policy, {
                     {Pass(Q(Head::kCompatible))},
                     {Admit(Q(Head::kCompatible)), true},
                     // Starting that peer exposes B at the head, after the pass's first
                     // look. If every A reader pauses now, no completed unit will refresh it.
                     {Admit(Q(Head::kOtherModel), 2), false},
                     {Wait(2), true, 30s},
                     {Pass(Q(Head::kOtherModel), 30s), true},
                     {Pass(Q(Head::kEmpty), 30s), false},  // B may still leave before then
                     {Wait(2), false, std::nullopt},
                 });
}

TEST(CohortPolicyTest, SwapCostIsExcludedAndAResumedTurnMustAdvanceBeforeYielding) {
  CohortPolicy policy(kTurns, kStart);
  const auto other = Q(Head::kOtherModel);
  Expect(policy, {{Pass(other, 300s), false}});
  policy.UnitCompleted(kStart + 300s, Unit::kSwap);
  Expect(policy, {{Pass(other, 600s), false}});
  policy.UnitCompleted(kStart + 301s, Unit::kReadiness);
  Expect(policy, {{Pass(other, 600s), false}});
  policy.UnitCompleted(kStart + 301s, Unit::kProgress);
  Expect(policy, {{Pass(other, 329s), false}, {Pass(other, 330s), true}});
}

TEST(CohortPolicyTest, SubstituteBatchesInitialPeersThenYieldsToPausedOriginalWithoutQueueHead) {
  CohortPolicy policy(kTurns, kStart, Role::kSubstitute);
  Expect(policy, {
                     {Pass(Q(Head::kCompatible))},
                     {Admit(Q(Head::kCompatible)), true},
                     {Wait(2), false, std::nullopt},
                     {Pass(Q(Head::kCompatible))},
                     {Admit(Q(Head::kCompatible), 2), false},
                     {Wait(2), true, std::nullopt},
                 });
  policy.UnitCompleted(kStart + 1s, Unit::kProgress);
  Expect(policy, {
                     {Pass(Q(Head::kEmpty), 29s), false},
                     {Pass(Q(Head::kEmpty), 30s), true},
                     {Wait(2), true, 30s},
                 });
  policy.ContinuationRetired();
  // A third model never nests another substitute call (maximum depth two).
  Expect(policy, {{End(Q(Head::kOtherModel)), false}});
}

TEST(CohortPolicyTest, AnUnswitchablePausedMemberWaitsForReadersInsteadOfSpinning) {
  CohortPolicy policy(kTurns, kStart, Role::kSubstitute);
  policy.UnitCompleted(kStart + 1s, Unit::kProgress);
  Expect(policy, {{Pass(Q(Head::kEmpty), 30s), true}});
  policy.SwitchAttempted(kStart + 30s);  // backend refused; every member is now reader-paused
  Expect(policy, {
                     {Wait(), false, std::nullopt},
                     {Pass(Q(Head::kEmpty), 30s), true},
                     {Wait(), true, std::nullopt},
                 });
  policy.UnitCompleted(kStart + 31s, Unit::kProgress);
  Expect(policy, {{Pass(Q(Head::kEmpty), 31s), true}, {Wait(), true, 30s}});
}

// A pending release changes neither admission nor turns (the starvation
// bound comes first): the cohort refills and rotates as it would, and the
// release is answered busy at the turn's end.
TEST(CohortPolicyTest, APendingReleaseNeitherDrainsNorSuspendsTurns) {
  CohortPolicy policy(kTurns, kStart);
  policy.UnitCompleted(kStart + 1s, Unit::kProgress);
  const auto other = Q(Head::kOtherModel);
  // Another model waits past its turn: members pause for it with a release
  // waiting too, and the release is answered busy at that turn's end.
  auto pass = Decide(policy, Pass(other, 60s, true));
  EXPECT_TRUE(pass.yield_for_switch);
  EXPECT_TRUE(pass.release_busy);
  policy.SwitchAttempted(kStart + 60s);
  Expect(policy, {{Wait(), true, std::nullopt}});

  // Same model only: refills go on, and the wait for readers is bounded by
  // the turn's end, where the release is answered.
  CohortPolicy same(kTurns, kStart);
  same.UnitCompleted(kStart + 1s, Unit::kProgress);
  pass = Decide(same, Pass(Q(Head::kCompatible), 10s, true));
  EXPECT_FALSE(pass.yield_for_switch);
  EXPECT_FALSE(pass.release_busy);
  Expect(same, {
                   {Admit(Q(Head::kCompatible), 1, 0, true), true},
                   {Wait(2), false, 30s},
               });
  pass = Decide(same, Pass(Q(Head::kEmpty), 30s, true));
  EXPECT_FALSE(pass.yield_for_switch);  // no other model: nothing to pause for
  EXPECT_TRUE(pass.release_busy);
  Expect(same, {
                   {Wait(2), false, std::nullopt},  // answered: no turn end to wait for
                   {Pass(Q(Head::kEmpty), 31s), false},
               });

  // Before any useful work (a swap's), no turn runs out for it.
  CohortPolicy fresh(kTurns, kStart);
  pass = Decide(fresh, Pass(Q(Head::kCompatible), 60s, true));
  EXPECT_FALSE(pass.release_busy);
  Expect(fresh, {{Admit(Q(Head::kCompatible), 1, 0, true), true}, {Wait(2), false, std::nullopt}});
}

// The switching rules (D-069): each policy and guard, on a fake clock.
TEST(SwitchingRulesTest, EachPolicyAndGuardSaysWhenRunningWorkPauses) {
  using Rules = SwitchingRules<std::chrono::seconds>;
  using P = SwitchingPolicy;
  const auto never = std::optional<std::chrono::seconds>();
  // Priority-aware: a higher class after the minimum run, one class at the
  // quantum, a lower class never (without a starvation bound).
  const Rules priority{.quantum = 30s, .minimum_run = 5s};
  EXPECT_EQ(priority.PauseAt(kBg, kIa, 0s), 5s);
  EXPECT_EQ(priority.PauseAt(kIa, kIa, 0s), 30s);
  EXPECT_EQ(priority.PauseAt(kBg, kBg, 0s), 30s);
  EXPECT_EQ(priority.PauseAt(kIa, kBg, 0s), never);
  // Run-to-completion: never; time-slicing: the quantum, whatever the classes.
  const Rules complete{.policy = P::kRunToCompletion, .quantum = 30s, .minimum_run = 5s};
  const Rules sliced{.policy = P::kTimeSlicing, .quantum = 30s, .minimum_run = 5s};
  for (const RequestClass running : {kBg, kIa}) {
    for (const RequestClass waiting : {kBg, kIa}) {
      EXPECT_EQ(complete.PauseAt(running, waiting, 0s), never);
      EXPECT_EQ(sliced.PauseAt(running, waiting, 0s), 30s);
    }
  }
  // The minimum run holds past the quantum; the starvation bound wins over
  // it (the configuration keeps it within the bound).
  EXPECT_EQ(
      (Rules{.policy = P::kTimeSlicing, .quantum = 30s, .minimum_run = 45s}.PauseAt(kIa, kIa, 0s)),
      45s);
  EXPECT_EQ(
      (Rules{.policy = P::kRunToCompletion, .minimum_run = 5s, .starvation_bound = 1s}.PauseAt(
          kIa, kIa, 0s)),
      1s);
  // The starvation bound counts from the waiter's start, under every policy,
  // and the sooner of it and the policy's own pause wins.
  Rules bounded = complete;
  bounded.starvation_bound = 60s;
  EXPECT_EQ(bounded.PauseAt(kIa, kBg, 0s), 60s);
  EXPECT_EQ(bounded.PauseAt(kIa, kBg, 20s), 80s);
  bounded = priority;
  bounded.starvation_bound = 60s;
  EXPECT_EQ(bounded.PauseAt(kIa, kBg, 10s), 70s);
  EXPECT_EQ(bounded.PauseAt(kIa, kIa, 10s), 30s);
  // No quantum (the M2 admission model's default): one class runs to completion.
  EXPECT_EQ((Rules{.minimum_run = 5s}.PauseAt(kIa, kIa, 0s)), never);
  EXPECT_EQ((Rules{.minimum_run = 5s}.PauseAt(kBg, kIa, 0s)), 5s);
  // The pause cap, per request; 0 is none.
  EXPECT_TRUE(Rules{}.MayPause(1'000'000));
  EXPECT_TRUE(Rules{.pause_cap = 2}.MayPause(1));
  EXPECT_FALSE(Rules{.pause_cap = 2}.MayPause(2));
  // At its cap the policy no longer pauses a request; the starvation bound
  // still does (it wins under every setting).
  const Rules capped{.policy = P::kTimeSlicing, .quantum = 30s, .pause_cap = 1};
  EXPECT_EQ(capped.PauseAt(kIa, kIa, 0s, 0), 30s);
  EXPECT_EQ(capped.PauseAt(kIa, kIa, 0s, 1), never);
  Rules capped_bounded = capped;
  capped_bounded.starvation_bound = 60s;
  EXPECT_EQ(capped_bounded.PauseAt(kIa, kIa, 0s, 1), 60s);
  EXPECT_EQ(capped_bounded.PauseAt(kBg, kIa, 10s, 1), 70s);
  // Logical ticks saturate rather than wrap.
  const SwitchingRules<std::uint64_t> ticks{.policy = P::kRunToCompletion,
                                            .starvation_bound = UINT64_MAX - 1};
  EXPECT_EQ(ticks.PauseAt(kIa, kIa, 10), UINT64_MAX);
}

// Priority-aware, the default: an interactive request for another model
// pauses a background cohort after the minimum run; a background request
// waits for an interactive cohort until the starvation bound.
TEST(CohortPolicyTest, PriorityAwareSwitchesByClassWithinItsGuards) {
  const CohortPolicy::Rules rules{.quantum = 30s, .minimum_run = 5s, .starvation_bound = 60s};
  CohortPolicy background(rules, kStart);
  background.UnitCompleted(kStart + 1s, Unit::kProgress);
  Expect(background, {
                         {Running(Pass(Other(kIa), 1s), kBg), false},
                         {Admit(Other(kIa)), false},
                         {Running(Wait(), kBg), true, 5s},
                         {Running(Pass(Other(kIa), 5s), kBg), true},
                     });
  CohortPolicy interactive(rules, kStart);
  interactive.UnitCompleted(kStart + 1s, Unit::kProgress);
  Expect(interactive, {
                          {Pass(Other(kBg), 10s), false},  // first seen at 10 s
                          {Admit(Other(kBg)), false},
                          {Wait(), true, 70s},  // not the quantum's 30 s
                          {Pass(Other(kBg), 69s), false},
                          {Admit(Other(kBg)), false},
                          {Wait(), true, 70s},
                          {Pass(Other(kBg), 70s), true},
                      });
  // A cohort pauses as a unit: one with a member at its cap runs on past
  // the quantum, and pauses whole once the waiter has waited the
  // starvation bound (it wins under every setting).
  CohortPolicy capped({.quantum = 30s, .pause_cap = 1, .starvation_bound = 60s}, kStart);
  capped.UnitCompleted(kStart + 1s, Unit::kProgress);
  Expect(capped, {{Paused(Pass(Other(kIa), 10s), 1), false},
                  {Paused(Wait(), 1), true, 70s},  // the bound, from 10 s; not the quantum
                  {Paused(Pass(Other(kIa), 40s), 1), false},
                  {Paused(Wait(), 1), true, 70s},
                  {Paused(Pass(Other(kIa), 70s), 1), true}});
  CohortPolicy uncapped({.quantum = 30s, .pause_cap = 1}, kStart);  // below its cap
  uncapped.UnitCompleted(kStart + 1s, Unit::kProgress);
  Expect(uncapped,
         {{Pass(Other(kIa), 10s), false}, {Wait(), true, 30s}, {Pass(Other(kIa), 30s), true}});
  CohortPolicy unbounded({.quantum = 30s, .pause_cap = 1}, kStart);
  unbounded.UnitCompleted(kStart + 1s, Unit::kProgress);
  Expect(unbounded, {{Paused(Pass(Other(kIa), 10s), 1), false},
                     {Paused(Wait(), 1), true, std::nullopt},
                     {Paused(Pass(Other(kIa), 3600s), 1), false}});
}

// A switch the members refused (a paused reader) still wakes a wait once
// at the starvation bound, then does not spin on it.
TEST(CohortPolicyTest, ARefusedSwitchStillWakesAtTheStarvationBound) {
  CohortPolicy policy({.quantum = 30s, .starvation_bound = 60s}, kStart);
  policy.UnitCompleted(kStart + 1s, Unit::kProgress);
  Expect(policy,
         {{Pass(Other(kIa), 10s), false}, {Wait(), true, 30s}, {Pass(Other(kIa), 30s), true}});
  policy.SwitchAttempted(kStart + 30s);
  Expect(policy, {{Wait(), true, 70s}, {Pass(Other(kIa), 70s), true}});
  policy.SwitchAttempted(kStart + 70s);
  Expect(policy, {{Wait(), true, std::nullopt}});
  // A unit completed: the next attempt is due again.
  policy.UnitCompleted(kStart + 71s, Unit::kProgress);
  Expect(policy, {{Pass(Other(kIa), 71s), true}});
}

TEST(CohortPolicyTest, RunToCompletionYieldsOnlyAtTheStarvationBound) {
  CohortPolicy bounded({.policy = SwitchingPolicy::kRunToCompletion,
                        .quantum = 30s,
                        .minimum_run = 5s,
                        .starvation_bound = 60s},
                       kStart);
  bounded.UnitCompleted(kStart + 1s, Unit::kProgress);
  Expect(bounded, {
                      {Pass(Other(kIa), 20s), false},
                      {Admit(Other(kIa)), false},
                      {Wait(), true, 80s},
                      {Pass(Other(kIa), 79s), false},
                      {Admit(Other(kIa)), false},
                      {Wait(), true, 80s},
                      {Pass(Other(kIa), 80s), true},
                  });
  // Without a bound, never: only readers and arrivals end a wait.
  CohortPolicy unbounded({.policy = SwitchingPolicy::kRunToCompletion, .quantum = 30s}, kStart);
  unbounded.UnitCompleted(kStart + 1s, Unit::kProgress);
  Expect(unbounded, {
                        {Pass(Other(kIa), 1000s), false},
                        {Admit(Other(kIa)), false},
                        {Wait(), true, std::nullopt},
                    });
}

TEST(CohortPolicyTest, TimeSlicingYieldsAtTheQuantumWhateverTheClasses) {
  CohortPolicy policy({.policy = SwitchingPolicy::kTimeSlicing,
                       .quantum = 30s,
                       .minimum_run = 5s,
                       .starvation_bound = 60s},
                      kStart);
  policy.UnitCompleted(kStart + 1s, Unit::kProgress);
  Expect(policy, {
                     {Pass(Other(kBg), 29s), false},
                     {Admit(Other(kBg)), false},
                     {Wait(), true, 30s},
                     {Pass(Other(kBg), 30s), true},
                 });
}

// The starvation bound runs on the turn's clock: from when this turn first
// saw the waiter, a swap's time excluded, and a departed waiter's wait gone.
TEST(CohortPolicyTest, TheStarvationClockStartsWithTheWaiterAndExcludesSwaps) {
  CohortPolicy policy(
      {.policy = SwitchingPolicy::kRunToCompletion, .quantum = 30s, .starvation_bound = 60s},
      kStart);
  Expect(policy, {
                     {Pass(Other(kIa), 10s), false},
                     {Admit(Other(kIa)), false},
                     {Wait(), true, std::nullopt},  // no useful work yet
                 });
  policy.UnitCompleted(kStart + 100s, Unit::kSwap);
  policy.UnitCompleted(kStart + 101s, Unit::kProgress);
  Expect(policy, {
                     {Pass(Other(kIa), 159s), false},
                     {Admit(Other(kIa)), false},
                     {Wait(), true, 160s},
                     // It leaves; the next waiter starts the clock again.
                     {Pass(Q(Head::kCompatible), 170s), false},
                     {Admit(Q(Head::kCompatible)), true},
                     {Wait(2), false, std::nullopt},
                     {Pass(Other(kIa), 200s), false},
                     {Admit(Other(kIa), 2), false},
                     {Wait(2), true, 260s},
                     {Pass(Other(kIa), 260s), true},
                 });
}

// A substitute's waiter is the original cohort, of the class it was paused
// with.
TEST(CohortPolicyTest, ASubstituteWeighsItsOriginalsClass) {
  const CohortPolicy::Rules rules{.quantum = 30s, .minimum_run = 5s, .starvation_bound = 60s};
  // Background originals paused for an interactive substitute: it runs past
  // the quantum, to the starvation bound.
  CohortPolicy over_background(rules, kStart, Role::kSubstitute, kBg);
  over_background.UnitCompleted(kStart + 1s, Unit::kProgress);
  Expect(over_background, {
                              {Pass(Q(Head::kEmpty), 30s), false},
                              {Admit(Q(Head::kEmpty)), false},
                              {Wait(), false, 60s},
                              {Pass(Q(Head::kEmpty), 60s), true},
                          });
  // A background substitute (one the bound reached) yields to interactive
  // originals after its minimum run.
  CohortPolicy under_interactive(rules, kStart, Role::kSubstitute, kIa);
  under_interactive.UnitCompleted(kStart + 1s, Unit::kProgress);
  Expect(under_interactive, {
                                {Running(Pass(Q(Head::kEmpty), 4s), kBg), false},
                                {Admit(Q(Head::kEmpty)), false},
                                {Running(Wait(), kBg), false, 5s},
                                {Running(Pass(Q(Head::kEmpty), 5s), kBg), true},
                            });
}

// A decision asked out of the executor's order is the executor's fault: an
// error the cohort ends on (Server::ServeCooperative's fatal), never an abort
// of the serving process.
TEST(CohortPolicyTest, ADecisionOutOfTheExecutorsOrderIsAnErrorNotAnAbort) {
  const auto refused = [](std::expected<Action, std::string> action) {
    ASSERT_FALSE(action.has_value());
    EXPECT_THAT(action.error(), ::testing::HasSubstr("out of its order"));
  };
  {
    CohortPolicy policy(kTurns, kStart);
    refused(Ask(policy, Admit(Q(Head::kCompatible))));
    refused(Ask(policy, Wait()));
    EXPECT_TRUE(Ask(policy, Pass(Q(Head::kEmpty))).has_value());  // the order still holds
  }
  {
    CohortPolicy policy(kTurns, kStart);
    (void)Decide(policy, Pass(Q(Head::kEmpty)));
    (void)Decide(policy, Admit(Q(Head::kEmpty)));
    refused(Ask(policy, Pass(Q(Head::kEmpty))));  // a pass's admissions end with its wait
    refused(Ask(policy, End(Q(Head::kEmpty))));
    EXPECT_TRUE(Ask(policy, Wait()).has_value());
  }
  {
    CohortPolicy policy(kTurns, kStart);
    (void)Decide(policy, End(Q(Head::kEmpty)));
    refused(Ask(policy, Pass(Q(Head::kEmpty))));
    refused(Ask(policy, End(Q(Head::kEmpty))));
  }
}

TEST(CohortPolicyTest, LookClassifiesTheHeadAndFindsAnotherModelAnywhere) {
  const auto key = [](const std::string& model) -> std::string_view { return model; };
  const auto supports = [](const std::string& model) { return model != "A-serial"; };
  const auto interactive = [](const std::string&) { return RequestClass::kInteractive; };
  const auto look = [&](std::deque<std::string> queue) {
    return CohortPolicy::Look(queue, std::string_view("A"), key, supports, interactive);
  };
  const auto empty = look({});
  EXPECT_EQ(empty.head, Head::kEmpty);
  EXPECT_FALSE(empty.other);
  const auto same = look({"A", "A"});
  EXPECT_EQ(same.head, Head::kCompatible);
  EXPECT_FALSE(same.other);
  const auto behind = look({"A", "A", "B", "C"});
  EXPECT_EQ(behind.head, Head::kCompatible);
  EXPECT_EQ(behind.other, 2U);
  const auto first = look({"B", "A"});
  EXPECT_EQ(first.head, Head::kOtherModel);
  EXPECT_EQ(first.other, 0U);
  // An incompatible head is classified by `supports`; the model key decides
  // whether a request is another model's.
  const auto serial = CohortPolicy::Look(std::deque<std::string>{"A-serial"},
                                         std::string_view("A-serial"), key, supports, interactive);
  EXPECT_EQ(serial.head, Head::kIncompatible);
  EXPECT_FALSE(serial.other);
}

struct Request {
  std::string model;
  std::unique_ptr<int> owner;
};
Request Owned(std::string model, int id) {
  return {.model = std::move(model), .owner = std::make_unique<int>(id)};
}
const auto kModel = [](const Request& request) -> std::string_view { return request.model; };
std::vector<int> Owners(const std::deque<Request>& requests) {
  std::vector<int> owners;
  for (const auto& request : requests) {
    owners.push_back(*request.owner);
  }
  return owners;
}

TEST(CohortPolicyTest, FailedOrStoppedTurnRestoresAllRetiredOwnersForNormalCancellation) {
  CohortPolicy primary(kTurns, kStart);
  primary.ContinuationRetired();
  Expect(primary, {{End(Q(Head::kOtherModel), true), false}});
  std::deque<Request> queue;
  queue.push_back(Owned("B", 3));
  std::deque<Request> suspended;
  suspended.push_back(Owned("A", 1));
  suspended.push_back(Owned("A", 2));
  primary.Restore(queue, suspended, kModel);
  EXPECT_TRUE(suspended.empty());
  EXPECT_EQ(Owners(queue), (std::vector<int>{1, 2, 3}));
}

TEST(CohortPolicyTest, YieldedSubstituteRotatesBehindOtherModelsAheadOfItsFreshArrivals) {
  CohortPolicy primary(kTurns, kStart);
  CohortPolicy substitute(kTurns, kStart, Role::kSubstitute);
  std::deque<Request> queue;
  queue.push_back(Owned("B", 5));
  queue.push_back(Owned("C", 6));
  queue.push_back(Owned("B", 7));
  queue.push_back(Owned("D", 8));
  std::deque<Request> a;
  a.push_back(Owned("A", 1));
  a.push_back(Owned("A", 2));
  std::deque<Request> b;
  b.push_back(Owned("B", 3));
  b.push_back(Owned("B", 4));
  substitute.Restore(queue, b, kModel);
  primary.Restore(queue, a, kModel);
  EXPECT_EQ(Owners(queue), (std::vector<int>{1, 2, 6, 8, 3, 4, 5, 7}));
  EXPECT_TRUE(a.empty());
  EXPECT_TRUE(b.empty());
}

// Continuations of several models (lanes paused together, M6 P4b): every
// one of their models' fresh arrivals goes behind them, not only the first's.
TEST(CohortPolicyTest, ContinuationsOfSeveralModelsPrecedeEachModelsFreshArrivals) {
  CohortPolicy substitute(kTurns, kStart, Role::kSubstitute);
  std::deque<Request> queue;
  queue.push_back(Owned("C", 5));
  queue.push_back(Owned("B", 6));
  queue.push_back(Owned("A", 7));
  std::deque<Request> suspended;
  suspended.push_back(Owned("A", 1));
  suspended.push_back(Owned("B", 2));
  substitute.Restore(queue, suspended, kModel);
  EXPECT_EQ(Owners(queue), (std::vector<int>{5, 1, 2, 6, 7}));
  EXPECT_TRUE(suspended.empty());
}

TEST(CohortPolicyTest, RepeatedModelTurnsKeepAllContinuationsAndReachEveryWaitingCohort) {
  // A remains the primary; B/C/D are indefinitely long substitute cohorts.
  // Each yielded substitute must rotate, rather than an A/B pair blocking C:
  // the primary runs every other turn, each other model one in 2n.
  std::deque<Request> queue;
  for (int id = 1; id <= 4; ++id) {
    queue.push_back(Owned(std::string(1, static_cast<char>('A' + id - 1)), id));
  }
  std::vector<int> ran;
  for (int turn = 0; turn < 9; ++turn) {
    CohortPolicy primary(kTurns, kStart);
    std::deque<Request> a;
    a.push_back(std::move(queue.front()));
    queue.pop_front();
    ASSERT_EQ(*a.front().owner, 1);
    primary.UnitCompleted(kStart + 1s, Unit::kProgress);
    ASSERT_TRUE(Decide(primary, Pass(Q(Head::kOtherModel), 30s)).yield_for_switch);
    primary.ContinuationRetired();
    ASSERT_TRUE(Decide(primary, End(Q(Head::kOtherModel))).run_substitute);
    CohortPolicy substitute(kTurns, kStart, Role::kSubstitute);
    std::deque<Request> b;
    b.push_back(std::move(queue.front()));
    queue.pop_front();
    ran.push_back(*b.front().owner);
    substitute.UnitCompleted(kStart + 1s, Unit::kProgress);
    ASSERT_TRUE(Decide(substitute, Pass(Q(Head::kOtherModel), 30s)).yield_for_switch);
    substitute.ContinuationRetired();
    ASSERT_FALSE(Decide(substitute, End(Q(Head::kOtherModel))).run_substitute);
    substitute.Restore(queue, b, kModel);
    primary.Restore(queue, a, kModel);
    ASSERT_EQ(queue.size(), 4U);
  }
  EXPECT_EQ(ran, (std::vector<int>{2, 3, 4, 2, 3, 4, 2, 3, 4}));
  EXPECT_EQ(Owners(queue), (std::vector<int>{1, 2, 3, 4}));
}

}  // namespace
}  // namespace llmp::scheduler
