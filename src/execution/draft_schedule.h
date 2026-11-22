// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_EXECUTION_DRAFT_SCHEDULE_H_
#define LLMP_EXECUTION_DRAFT_SCHEDULE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "execution/acceptance_profile.h"

namespace llmp::execution {

// A request's draft schedule: its acceptance profile (conditional acceptance
// per depth and per proposal source, AcceptanceProfile) and the draft depth
// it chooses from it. It travels with conversation state (a kept record, a
// turn checkpoint, D-105), so a restored continuation schedules as an
// uninterrupted one does; wall time never changes it.
//
// The depth is chosen between max - 1 and max, the two whose relative cost
// is calibrated (`relative_cost`, cost(max) / cost(max - 1), D-103), by the
// profile's expected tokens a unit for that cost (E(W) = 1 + p1 + p1·p2 + …).
// It starts at max for four complete units; it changes its preference only
// for a 3% gain. At max every depth's acceptance is observed; at max - 1 the
// deepest's is not, so after 32 units there it probes max for four. A unit of
// another depth than its choice (a joined wave's shared depth cap) teaches the
// profile but not those counts. Only
// complete units teach it (a verify cut by the reply's end or the context, or
// a cascade's earlier drafter refused, says nothing of the drafter's
// acceptance).
//
// The source (ProposalSource) names what proposed the drafts: a learned
// drafter today; history-copy drafts (HDraft) are another source with their
// own conditionals (ObserveDrafts), to be chosen per request by the same
// expected-tokens rule; the depth choice here is the learned drafter's.
class DraftSchedule {
 public:
  static constexpr std::uint32_t kExplore = 4;      // complete units at max before choosing
  static constexpr std::uint32_t kProbeEvery = 32;  // units at max - 1 between probes
  static constexpr std::uint32_t kProbe = 4;        // units a probe of max
  static constexpr double kMargin = 1.03;           // a preference changes past 3%

  explicit DraftSchedule(std::uint32_t maximum = 3, double relative_cost = 1.16);

  // The depth of the request's next unit from its learned drafter.
  std::uint32_t Choose() const;
  // A learned drafter's unit of `depth` drafts whose verify kept `kept` rows
  // (its anchor and the accepted drafts, 1 to depth + 1); `complete`: not
  // cut (see above).
  void Observe(std::uint32_t depth, std::uint32_t kept, bool complete = true);
  // Judged drafts outside the depth choice (a block drafter's verdict, a
  // sampled request's): the profile learns them, the depth's state does not
  // move.
  void ObserveDrafts(ProposalSource source, std::uint32_t proposed, std::uint32_t accepted) {
    profile_.Observe(source, proposed, accepted);
  }

  const AcceptanceProfile& profile() const { return profile_; }
  std::uint32_t maximum() const { return maximum_; }
  std::uint32_t minimum() const { return minimum_; }
  double relative_cost() const { return relative_cost_; }
  // The same state at another relative cost (a calibration measured since
  // it was saved, D-103); an invalid cost keeps its own.
  DraftSchedule WithCost(double relative_cost) const;

  bool operator==(const DraftSchedule&) const = default;

  // Its whole state as words (a kept conversation's record, D-105), and
  // back: Load refuses words that no state Save could give.
  static constexpr std::size_t kProfileWords =
      AcceptanceProfile::kSourceCount * ((2 * AcceptanceProfile::kMaxDepth) + 1);
  static constexpr std::size_t kWords = 7 + kProfileWords;
  std::array<std::uint64_t, kWords> Save() const;
  static std::optional<DraftSchedule> Load(std::span<const std::uint64_t> words);

 private:
  std::uint32_t maximum_;
  std::uint32_t minimum_;
  std::uint32_t preferred_;
  double relative_cost_;
  std::uint32_t units_ = 0;  // complete units observed, counted to kExplore
  std::uint32_t since_probe_ = 0;
  std::uint32_t probe_left_ = 0;
  AcceptanceProfile profile_;
};

}  // namespace llmp::execution

#endif  // LLMP_EXECUTION_DRAFT_SCHEDULE_H_
