// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_SCHEDULER_COHORT_POLICY_H_
#define LLMP_SCHEDULER_COHORT_POLICY_H_

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <optional>
#include <string>
#include <utility>

#include "scheduler/switching_policy.h"

namespace llmp::scheduler {

// A node's model-turn policy for one cooperative cohort, independent of
// transport, backend ownership and clocks (docs/runtime-serving.md, "Pending
// model switches"). It is node-local: a conductor places models across nodes
// and leaves each node's turns to it. Unit selection within a model lives in
// cohort_schedule.h; turn expiry only asks for a yield at a completed
// boundary, never cancellation or request refusal.
//
// One decision function, Decide(view) -> action, with the executor
// (Server::ServeCooperative) performing each action. Each pass of the
// executor asks at its points in this order, which Decide checks:
//
//   kPass   the queue looked at: yield every member for a switch?
//   kAdmit  (repeated) the queue's head looked at again: admit it?
//   kWait   admission over: does the cohort block waiters, and until when
//           may a wait for paused readers last?
//   ...     a unit runs (UnitCompleted), then the next pass: kPass again.
//   kEnd    the cohort ended with members set aside for a switch: run a
//           substitute cohort for another model?
//
// The executor reports what happened between decisions: SwitchAttempted,
// ContinuationRetired, Deferred and UnitCompleted.
//
// Turns. A turn ends (its members pause at their next completed unit) when
// the switching rules (switching_policy.h, D-069) say so for what waits: a
// primary's waiter is the first request for another model, anywhere in the
// queue. A substitute normally yields to the originals. An incompatible
// head of higher class or at the starvation bound can interrupt either. The rules compare the
// cohort's highest member class with the waiter's, the turn's useful resident work (from its start
// or its swap's end) with the quantum and the minimum run, and the waiter's wait (counted on the
// same clock) with the starvation bound. A cohort pauses as a unit: one with a member at its pause
// cap ends its turn only at the starvation bound (which wins under every setting). A pending
// working-set release changes neither turns nor admission (the starvation bound comes first,
// D-102): it waits at most until the quantum's end (useful work, as for another model), where the
// node is still busy and it is answered so (Action::release_busy); a cohort that ends sooner leaves
// the release to the executor's idle point. Admission follows effective priority. An incompatible
// or other-model head stops refills, a compatible head behind which another model waits is still
// admitted. The primary cohort's model alternates with substitutes: for equal tiers without aging,
// when each turn ends at its quantum, with n other models waiting, the primary runs every other
// turn and each other model at least one turn in 2n, so every waiting model is reached within 2n
// turns (Restore's rotation); under the other rules the starvation bound ends a turn that would
// not.
class CohortPolicy {
 public:
  using Clock = std::chrono::steady_clock;
  using Rules = SwitchingRules<Clock::duration>;
  enum class Unit { kSwap, kReadiness, kProgress };
  enum class Role { kPrimary, kSubstitute };
  enum class Head { kEmpty, kCompatible, kIncompatible, kOtherModel };
  enum class Point : std::uint8_t { kPass, kAdmit, kWait, kEnd };

  // The queue as a cohort sees it at one look (Look).
  // NOLINTBEGIN(readability-redundant-member-init)
  // Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers.
  struct Queue {
    Head head = Head::kEmpty;
    // The first other model or an urgent incompatible head: a turn
    // ends for it, and it is the substitute a primary runs; and its class.
    std::optional<std::size_t> other{};
    RequestClass other_class = RequestClass::kInteractive;
    std::optional<Clock::time_point> other_since{};
  };
  struct View {
    Point point = Point::kPass;
    Queue queue{};
    // kAdmit and kWait: the active works, the caller's bounded storage for
    // them and this pass's admission attempts (capacity bounds both; they are
    // not client admission limits).
    std::size_t active = 0;
    std::size_t capacity = 0;
    std::size_t attempts = 0;
    bool suspended_elsewhere = false;  // kWait: continuations of an enclosing cohort wait
    bool release_pending = false;      // kPass/kAdmit: a working-set release waits
    bool stopped = false;              // kEnd: the runtime stops or the backend failed
    // kPass and kWait: the cohort's highest member class.
    RequestClass running = RequestClass::kInteractive;
    // kPass and kWait: the most times any member was set aside for a switch
    // (the pause cap's: the cohort pauses as a unit).
    std::uint32_t pauses = 0;
    Clock::time_point now{};  // kPass and kAdmit
  };
  // NOLINTEND(readability-redundant-member-init)
  struct Action {
    bool yield_for_switch = false;  // kPass: ask every member to pause for a switch
    // kPass: the turn ended with a release waiting: answer it busy (409).
    bool release_busy = false;
    bool admit = false;           // kAdmit: start the head
    bool blocks_waiters = false;  // kWait: paused members yield their place once due
    // kWait: the latest a wait for paused readers lasts (when the turn ends
    // for what waits, or a release is answered).
    Clock::time_point wake = Clock::time_point::max();
    // kEnd: run a substitute cohort for the request at View::queue.other.
    // Stop or failure restores the set-aside owners for the caller's normal
    // cancellation/retirement path instead.
    bool run_substitute = false;
  };

  // `rules` are the running model's; a substitute's `originals` are the
  // class of the cohort paused for it.
  CohortPolicy(Rules rules, Clock::time_point now, Role role = Role::kPrimary,
               RequestClass originals = RequestClass::kInteractive)
      : rules_(rules),
        turn_since_(now),
        role_(role),
        originals_(originals),
        waiter_since_(role == Role::kSubstitute ? std::optional(now) : std::nullopt) {}

  std::expected<Action, std::string> Decide(const View& view);

  // A member may refuse to pause. If all members then wait for their
  // readers, a wait does not spin on an expired turn: readers, intake and
  // backpressure wake it, and so does the starvation bound once, if the
  // attempt came before it. Completing another unit permits another wake.
  void SwitchAttempted(Clock::time_point now) { attempted_ = now; }
  // A member retired with a continuation for a switch: its peers finish
  // pausing, even if the competing request leaves.
  void ContinuationRetired() { suspended_ = true; }
  // The admitted head could not start (capacity): no further refill.
  void Deferred() { drain_ = true; }
  void UnitCompleted(Clock::time_point now, Unit unit);

  // The queue as a cohort of `model` sees it: its head's class (another
  // model, or for this model whether `supports` admits it to a cohort) and
  // the first request for another model, with its class (`request_class`).
  // `key` gives a request's model. O(queue), under the caller's queue lock.
  template <typename Range, typename Model, typename Key, typename Supports, typename Class>
  static Queue Look(const Range& queue, const Model& model, Key key, Supports supports,
                    Class request_class) {
    Queue seen;
    std::size_t i = 0;
    for (const auto& request : queue) {
      if (key(request) != model) {
        seen.other = i;
        seen.other_class = request_class(request);
        break;
      }
      ++i;
    }
    if (!queue.empty()) {
      // NOLINTBEGIN(readability-avoid-nested-conditional-operator): flat selection chain
      seen.head = seen.other == std::size_t{0} ? Head::kOtherModel
                  : supports(queue.front())    ? Head::kCompatible
                                               : Head::kIncompatible;
      // NOLINTEND(readability-avoid-nested-conditional-operator)
    }
    return seen;
  }

  // An incompatible head may take a turn before held owners resume.
  void ConsiderHead(Queue& queue, RequestClass tier, RequestClass running, Clock::time_point since,
                    Clock::time_point now);

  // Keep the returning primary in front. Elsewhere a held owner inherits
  // the place of its earliest fresh peer if sorting would put it behind.
  template <typename Range, typename Key, typename Held, typename Tier, typename Since>
  static void Order(Range& queue, Clock::time_point now, std::optional<Clock::duration> bound,
                    Key key, Held held, Tier tier, Since since) {
    auto first = std::ranges::find_if_not(queue, held);
    const auto aged = [&](const auto& p) {
      return bound && *bound > Clock::duration::zero() && now - since(p) >= *bound;
    };
    const auto before = [&](const auto& a, const auto& b) {
      if (aged(a) != aged(b)) return aged(a);
      if (aged(a)) return since(a) < since(b);
      return tier(a) > tier(b);
    };
    if (!std::is_sorted(first, queue.end(), before)) std::stable_sort(first, queue.end(), before);
    // Aging crosses turn boundaries, including a prefix of returning owners.
    if (first != queue.begin() && bound && *bound > Clock::duration::zero()) {
      const auto oldest = [&](const auto& a, const auto& b) {
        return aged(a) && (!aged(b) || since(a) < since(b));
      };
      if (!std::is_sorted(queue.begin(), queue.end(), oldest))
        std::stable_sort(queue.begin(), queue.end(), oldest);
      first = std::ranges::find_if_not(queue, held);
    }
    for (auto owner = first; owner != queue.end(); ++owner) {
      if (!held(*owner)) continue;
      auto peer = std::find_if(first, owner,
                               [&](const auto& p) { return !held(p) && key(p) == key(*owner); });
      if (peer != owner) std::rotate(peer, owner, owner + 1);
    }
  }

  // Return original owners first. A yielded substitute rotates behind other
  // models, carrying its fresh queued arrivals with it: they must never take
  // a slot held by a continuation. This prevents an A/B pair starving C while
  // preserving admission order within every model. The continuations may be
  // several models' (concurrent lanes paused together): every one of their
  // models' fresh arrivals goes behind them. Key returns model identity.
  template <typename Request, typename Key>
  void Restore(std::deque<Request>& queue, std::deque<Request>& suspended, Key key) const {
    if (suspended.empty()) {
      return;
    }
    if (role_ == Role::kPrimary) {
      while (!suspended.empty()) {
        queue.push_front(std::move(suspended.back()));
        suspended.pop_back();
      }
      return;
    }
    std::deque<Request> later;
    for (auto remaining = queue.size(); remaining != 0; --remaining) {
      auto request = std::move(queue.front());
      queue.pop_front();
      if (std::ranges::any_of(suspended,
                              [&](const Request& held) { return key(held) == key(request); })) {
        later.push_back(std::move(request));
      } else {
        queue.push_back(std::move(request));
      }
    }
    for (auto* group : {&suspended, &later}) {
      while (!group->empty()) {
        queue.push_back(std::move(group->front()));
        group->pop_front();
      }
    }
  }

 private:
  // Whether something waits for this turn to end: another model's request,
  // or a substitute's paused originals.
  bool Waited() const { return other_model_ || role_ == Role::kSubstitute; }
  // The waiter, as the latest look saw it.
  void See(const Queue& queue, Clock::time_point now);
  // When the turn ends for what waits (the switching rules); none: not
  // before something changes (a unit, a waiter, the cohort's class).
  std::optional<Clock::time_point> SwitchDue() const;
  // When the waiter reaches the starvation bound; none: no bound or waiter.
  std::optional<Clock::time_point> StarvedDue() const;
  // The waiter's start on the turn's clock (swap time excluded).
  Clock::duration WaiterSince() const;
  // turn_since_ + d, saturating.
  Clock::time_point IntoTurn(Clock::duration d) const;

  std::optional<Clock::time_point> queued_since_;
  std::optional<Clock::time_point> incompatible_due_;
  Rules rules_;
  Clock::time_point turn_since_;
  Role role_;
  RequestClass originals_;
  RequestClass running_ = RequestClass::kInteractive;
  RequestClass waiting_ = RequestClass::kInteractive;
  std::optional<Clock::time_point> waiter_since_;  // when this turn first saw it
  std::optional<Point> last_;                      // the previous decision's point (its order)
  bool other_model_ = false;
  bool release_ = false;
  bool formed_ = false;
  bool suspended_ = false;
  bool progressed_ = false;
  std::uint32_t pauses_ = 0;                    // the members' most (View::pauses)
  std::optional<Clock::time_point> attempted_;  // a switch attempted since the last unit
  bool drain_ = false;
};

}  // namespace llmp::scheduler

#endif  // LLMP_SCHEDULER_COHORT_POLICY_H_
