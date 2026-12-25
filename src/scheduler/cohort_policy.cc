// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "scheduler/cohort_policy.h"

#include <algorithm>

namespace llmp::scheduler {
namespace {

// The executor's order (cohort_policy.h): a pass, its admissions, its wait,
// then the next pass; the end once.
bool Follows(std::optional<CohortPolicy::Point> last, CohortPolicy::Point next) {
  using P = CohortPolicy::Point;
  if (!last) return next == P::kPass || next == P::kEnd;
  switch (*last) {
    case P::kPass:
      return true;
    case P::kAdmit:
      return next == P::kAdmit || next == P::kWait;
    case P::kWait:
      return next == P::kPass || next == P::kEnd;
    case P::kEnd:
      return false;
  }
  return false;
}

const char* Name(std::optional<CohortPolicy::Point> point) {
  if (!point) return "the start";
  switch (*point) {
    case CohortPolicy::Point::kPass:
      return "a pass";
    case CohortPolicy::Point::kAdmit:
      return "an admission";
    case CohortPolicy::Point::kWait:
      return "a wait";
    case CohortPolicy::Point::kEnd:
      return "the end";
  }
  return "?";
}

}  // namespace

void CohortPolicy::ConsiderHead(Queue& queue, RequestClass tier, RequestClass running,
                                Clock::time_point since, Clock::time_point now) {
  incompatible_due_.reset();
  if (queue.head != Head::kIncompatible) return;
  if (tier <= running) {
    const auto bound = rules_.starvation_bound;
    if (!bound || *bound <= Clock::duration::zero() || since > Clock::time_point::max() - *bound)
      return;
    if (now < since + *bound) {
      incompatible_due_ = since + *bound;
      return;
    }
  }
  queue.other = 0;
  queue.other_class = tier;
  queue.other_since = since;
}

void CohortPolicy::See(const Queue& queue, Clock::time_point now) {
  if (queue.head != Head::kIncompatible) incompatible_due_.reset();
  other_model_ = queue.other.has_value();
  if (role_ == Role::kPrimary) {
    waiting_ = queue.other_class;
    queued_since_ = queue.other_since;
    if (!other_model_) {
      waiter_since_.reset();  // refreshed each look: a departed request stops waiting
    } else if (!waiter_since_) {
      waiter_since_ = now;
    }
  } else {
    // A serial same-model head can interrupt a substitute too. The
    // original cohort still waits from the start of the substitute.
    const bool urgent = queue.head == Head::kIncompatible && queue.other == 0;
    waiting_ = urgent ? std::max(originals_, queue.other_class) : originals_;
    queued_since_ = urgent ? queue.other_since : std::nullopt;
  }
}

CohortPolicy::Clock::duration CohortPolicy::WaiterSince() const {
  // What the waiter waited during a swap (residency cost, not useful work)
  // does not count.
  return std::max(*waiter_since_, turn_since_) - turn_since_;
}

CohortPolicy::Clock::time_point CohortPolicy::IntoTurn(Clock::duration d) const {
  return d > Clock::time_point::max() - turn_since_ ? Clock::time_point::max() : turn_since_ + d;
}

std::optional<CohortPolicy::Clock::time_point> CohortPolicy::SwitchDue() const {
  // A turn must advance useful work before it yields (a resumed one too).
  if (!progressed_ || !Waited() || !waiter_since_) {
    return std::nullopt;
  }
  const std::optional<Clock::duration> at =
      rules_.PauseAt(running_, waiting_, WaiterSince(), pauses_);
  const auto starved = StarvedDue();
  if (!at) return starved;
  return starved ? std::min(*starved, IntoTurn(*at)) : IntoTurn(*at);
}

std::optional<CohortPolicy::Clock::time_point> CohortPolicy::StarvedDue() const {
  if (!progressed_ || !Waited() || !waiter_since_) {
    return std::nullopt;
  }
  if (queued_since_ && rules_.starvation_bound &&
      *rules_.starvation_bound > Clock::duration::zero() &&
      *queued_since_ <= Clock::time_point::max() - *rules_.starvation_bound)
    return *queued_since_ + *rules_.starvation_bound;
  const std::optional<Clock::duration> at = rules_.StarvedAt(WaiterSince());
  return at ? std::optional(IntoTurn(*at)) : std::nullopt;
}

std::expected<CohortPolicy::Action, std::string> CohortPolicy::Decide(const View& view) {
  if (!Follows(last_, view.point)) {
    return std::unexpected(std::string("a cohort policy decision out of its order: ") +
                           Name(view.point) + " after " + Name(last_));
  }
  last_ = view.point;
  const Head head = view.queue.head;
  Action action;
  switch (view.point) {
    case Point::kPass: {
      // Refreshed each pass: a departed competing request does not keep a
      // cohort draining, unless a continuation already retired for it.
      running_ = view.running;
      pauses_ = view.pauses;
      See(view.queue, view.now);
      release_ = view.release_pending;
      drain_ = head == Head::kOtherModel || head == Head::kIncompatible || suspended_ ||
               (role_ == Role::kSubstitute && formed_);
      const std::optional<Clock::time_point> due = SwitchDue();
      action.yield_for_switch = suspended_ || (due && view.now >= *due);
      // A release waits at most for the quantum's end, and the node is not
      // idle at it (its members still run, or pause for another model):
      // answered busy, the turn going on or rotating as it would without it.
      action.release_busy =
          release_ && progressed_ && rules_.quantum && view.now >= IntoTurn(*rules_.quantum);
      if (action.release_busy) release_ = false;
      break;
    }
    case Point::kAdmit:
      // A competing request found during refill arms the turn as well.
      See(view.queue, view.now);
      release_ = release_ || view.release_pending;
      if (head == Head::kOtherModel || head == Head::kIncompatible) drain_ = true;
      action.admit = !drain_ && head == Head::kCompatible && view.active < view.capacity &&
                     view.attempts < view.capacity;
      break;
    case Point::kWait: {
      running_ = view.running;
      pauses_ = view.pauses;
      formed_ = true;
      action.blocks_waiters = drain_ || view.active >= view.capacity || view.suspended_elsewhere;
      // A wait for paused readers lasts at most to the turn's end: there
      // the members pause for what waits, or a waiting release is answered.
      // After a refused attempt, once more at the starvation bound if the
      // attempt came before it; never a spin on a passed one.
      if (const std::optional<Clock::time_point> due = SwitchDue(); due && !attempted_) {
        action.wake = *due;
      } else if (const std::optional<Clock::time_point> starved = StarvedDue();
                 due && starved && *attempted_ < *starved) {
        action.wake = *starved;
      }
      if (progressed_ && incompatible_due_) action.wake = std::min(action.wake, *incompatible_due_);
      if (progressed_ && release_ && rules_.quantum) {
        action.wake = std::min(action.wake, IntoTurn(*rules_.quantum));
      }
      break;
    }
    case Point::kEnd:
      // A substitute may only service the incompatible serial head here.
      // Never nest another cooperative turn beneath it.
      action.run_substitute = suspended_ && !view.stopped && view.queue.other.has_value() &&
                              (role_ == Role::kPrimary ||
                               (view.queue.head == Head::kIncompatible && view.queue.other == 0));
      break;
  }
  return action;
}

void CohortPolicy::UnitCompleted(Clock::time_point now, Unit unit) {
  attempted_.reset();
  if (unit == Unit::kSwap) {
    turn_since_ = now;  // residency cost is not useful work
    progressed_ = false;
  } else if (unit == Unit::kProgress) {
    progressed_ = true;  // a resumed turn must advance before yielding again
  }
}

}  // namespace llmp::scheduler
