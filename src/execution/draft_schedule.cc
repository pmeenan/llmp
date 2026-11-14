// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "execution/draft_schedule.h"

#include <algorithm>
#include <bit>
#include <cmath>

namespace llmp::execution {

namespace {

constexpr double kDefaultCost = 1.16;
bool ValidCost(double cost) { return std::isfinite(cost) && cost > 0; }

}  // namespace

DraftSchedule::DraftSchedule(std::uint32_t maximum, double relative_cost)
    : maximum_(std::clamp(maximum, 1U, static_cast<std::uint32_t>(AcceptanceProfile::kMaxDepth))),
      minimum_(std::max(1U, maximum_ - 1)),
      preferred_(maximum_),
      relative_cost_(ValidCost(relative_cost) ? relative_cost : kDefaultCost) {}

std::uint32_t DraftSchedule::Choose() const {
  if (minimum_ == maximum_ || units_ < kExplore || probe_left_ > 0) return maximum_;
  return preferred_;
}

void DraftSchedule::Observe(std::uint32_t depth, std::uint32_t kept, bool complete) {
  if (!complete || depth == 0 || depth > maximum_ || kept == 0 || kept > depth + 1) return;
  // A unit of another depth than the schedule's choice (a wave's shared
  // depth cap, a context's end) still teaches the profile; only the
  // schedule's own units move its explore and probe counts.
  const bool own = depth == Choose();
  profile_.Observe(ProposalSource::kLearnedDrafter, depth, kept - 1);
  if (minimum_ == maximum_ || !own) return;
  if (units_ < kExplore) ++units_;
  if (units_ < kExplore) return;
  bool probed = false;
  if (probe_left_ > 0) {
    --probe_left_;
    probed = true;
  }
  // Expected tokens a unit for its cost: max - 1 at 1, max at relative_cost.
  const double shorter = profile_.ExpectedTokens(ProposalSource::kLearnedDrafter, minimum_);
  const double longer =
      profile_.ExpectedTokens(ProposalSource::kLearnedDrafter, maximum_) / relative_cost_;
  if (preferred_ == maximum_ && shorter > kMargin * longer) {
    preferred_ = minimum_;
    since_probe_ = 0;
    return;
  }
  if (preferred_ == minimum_ && longer > kMargin * shorter) preferred_ = maximum_;
  if (preferred_ == maximum_) {
    since_probe_ = 0;
    probe_left_ = 0;
    return;
  }
  // At max - 1 the deepest's acceptance is not observed: probe it, every
  // kProbeEvery units of max - 1 (a probe's own units do not count).
  if (!probed && ++since_probe_ >= kProbeEvery) {
    since_probe_ = 0;
    probe_left_ = kProbe;
  }
}

DraftSchedule DraftSchedule::WithCost(double relative_cost) const {
  DraftSchedule out = *this;
  if (ValidCost(relative_cost)) out.relative_cost_ = relative_cost;
  return out;
}

std::array<std::uint64_t, DraftSchedule::kWords> DraftSchedule::Save() const {
  std::array<std::uint64_t, kWords> words{};
  words[0] = maximum_;
  words[1] = minimum_;
  words[2] = preferred_;
  words[3] = std::bit_cast<std::uint64_t>(relative_cost_);
  words[4] = units_;
  words[5] = since_probe_;
  words[6] = probe_left_;
  const AcceptanceProfile::State state = profile_.Save();
  std::size_t at = 7;
  for (std::size_t s = 0; s < AcceptanceProfile::kSourceCount; ++s) {
    for (const double p : state.conditional[s]) words[at++] = std::bit_cast<std::uint64_t>(p);
    for (const std::uint64_t n : state.seen[s]) words[at++] = n;
    words[at++] = state.steps[s];
  }
  return words;
}

std::optional<DraftSchedule> DraftSchedule::Load(std::span<const std::uint64_t> words) {
  if (words.size() != kWords || words[0] < 1 || words[0] > AcceptanceProfile::kMaxDepth) {
    return std::nullopt;
  }
  const auto cost = std::bit_cast<double>(words[3]);
  DraftSchedule out(static_cast<std::uint32_t>(words[0]), cost);
  if (out.relative_cost_ != cost || words[1] != out.minimum_ ||
      (words[2] != out.minimum_ && words[2] != out.maximum_) || words[4] > kExplore ||
      words[5] >= kProbeEvery || words[6] > kProbe ||
      (words[2] == out.maximum_ && (words[5] != 0 || words[6] != 0)) ||
      (words[4] < kExplore && words[2] != out.maximum_) || (words[6] != 0 && words[5] != 0) ||
      (out.minimum_ == out.maximum_ && words[4] != 0)) {
    return std::nullopt;
  }
  out.preferred_ = static_cast<std::uint32_t>(words[2]);
  out.units_ = static_cast<std::uint32_t>(words[4]);
  out.since_probe_ = static_cast<std::uint32_t>(words[5]);
  out.probe_left_ = static_cast<std::uint32_t>(words[6]);
  AcceptanceProfile::State state{};
  std::size_t at = 7;
  for (std::size_t s = 0; s < AcceptanceProfile::kSourceCount; ++s) {
    for (double& p : state.conditional[s]) p = std::bit_cast<double>(words[at++]);
    for (std::uint64_t& n : state.seen[s]) n = words[at++];
    state.steps[s] = words[at++];
  }
  if (!out.profile_.Load(state)) return std::nullopt;
  return out;
}

}  // namespace llmp::execution
