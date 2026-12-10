// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_EXECUTION_ACCEPTANCE_PROFILE_H_
#define LLMP_EXECUTION_ACCEPTANCE_PROFILE_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace llmp::execution {

enum class ProposalSource : std::uint8_t {
  kLearnedDrafter = 0,
  kHistoryCopy = 1,
  kCrossHistory = 2,
};

// Tracks conditional acceptance probabilities per depth and per proposal source,
// with prior 0.5 and exponential moving-average memory 128. The prior weighs
// as one observation: a depth's n-th observation moves it by 1/(n + 1) until
// that reaches 1/128 (a running mean, then the moving average), so a
// request's first units decide on its own acceptance, not on the prior.
// Used for adaptive draft width scheduling and state persistence across turns
// (execution::DraftSchedule).
class AcceptanceProfile {
 public:
  static constexpr std::size_t kMaxDepth = 7;
  static constexpr std::size_t kSourceCount = 3;
  static constexpr double kDefaultConditional = 0.5;
  static constexpr double kMemory = 128.0;

  AcceptanceProfile() {
    for (std::size_t s = 0; s < kSourceCount; ++s) {
      conditional_[s].fill(kDefaultConditional);
    }
  }

  // 1-based depth in 1..kMaxDepth. Returns conditional acceptance probability
  // p(depth | depth-1 accepted).
  double Conditional(ProposalSource source, std::size_t depth) const noexcept {
    const auto s = static_cast<std::size_t>(source);
    if (s >= kSourceCount || depth == 0 || depth > kMaxDepth) {
      return 0.0;
    }
    return conditional_[s][depth - 1];
  }

  // Expected tokens generated at width W in [0, kMaxDepth]:
  // 1 + sum_{d=1}^W prod_{j=1}^d p_j.
  double ExpectedTokens(ProposalSource source, std::size_t width) const noexcept {
    const auto s = static_cast<std::size_t>(source);
    if (s >= kSourceCount) {
      return 1.0;
    }
    double expected = 1.0;
    double product = 1.0;
    const std::size_t capped = std::min(width, kMaxDepth);
    for (std::size_t d = 0; d < capped; ++d) {
      product *= conditional_[s][d];
      expected += product;
    }
    return expected;
  }

  // The largest width W in [0, min(max_width, kMaxDepth)] whose marginal
  // expected token contribution (prod_{j=1}^W p_j) is at least min_marginal_gain.
  std::size_t RecommendWidth(ProposalSource source, std::size_t max_width,
                             double min_marginal_gain = 0.25) const noexcept {
    const auto s = static_cast<std::size_t>(source);
    if (s >= kSourceCount || max_width == 0) {
      return 0;
    }
    std::size_t best = 0;
    double product = 1.0;
    const std::size_t limit = std::min(max_width, kMaxDepth);
    for (std::size_t d = 0; d < limit; ++d) {
      product *= conditional_[s][d];
      if (product >= min_marginal_gain) {
        best = d + 1;
      } else {
        break;
      }
    }
    return best;
  }

  // Observes verification outcome for a step with `proposed` drafts where
  // the first `accepted` drafts were accepted.
  // Updates conditional acceptance probabilities causally for reached depths.
  void Observe(ProposalSource source, std::size_t proposed, std::size_t accepted) noexcept {
    const auto s = static_cast<std::size_t>(source);
    if (s >= kSourceCount || proposed == 0) {
      return;
    }
    // Depth d (1-indexed) is reached iff depths 1..d-1 were accepted,
    // so d <= accepted + 1.
    const std::size_t max_reached = std::min({proposed, accepted + 1, kMaxDepth});
    for (std::size_t d = 1; d <= max_reached; ++d) {
      const double outcome = (d <= accepted) ? 1.0 : 0.0;
      auto& seen = seen_[s][d - 1];
      if (seen < kWarm) ++seen;
      const double weight = std::min(static_cast<double>(seen) + 1.0, kMemory);
      conditional_[s][d - 1] += (outcome - conditional_[s][d - 1]) / weight;
    }
    ++steps_[s];
  }

  // Observations of a depth (reached), counted to the memory: past it the
  // average is a plain moving one.
  std::uint64_t Seen(ProposalSource source, std::size_t depth) const noexcept {
    const auto s = static_cast<std::size_t>(source);
    if (s >= kSourceCount || depth == 0 || depth > kMaxDepth) return 0;
    return seen_[s][depth - 1];
  }

  std::uint64_t Steps(ProposalSource source) const noexcept {
    const auto s = static_cast<std::size_t>(source);
    return s < kSourceCount ? steps_[s] : 0;
  }

  struct State {
    std::array<std::array<double, kMaxDepth>, kSourceCount> conditional{};
    std::array<std::uint64_t, kSourceCount> steps{};
    std::array<std::array<std::uint64_t, kMaxDepth>, kSourceCount> seen{};
  };

  State Save() const noexcept {
    return State{.conditional = conditional_, .steps = steps_, .seen = seen_};
  }

  bool Load(const State& state) noexcept {
    for (std::size_t s = 0; s < kSourceCount; ++s) {
      for (std::size_t d = 0; d < kMaxDepth; ++d) {
        const double v = state.conditional[s][d];
        if (!std::isfinite(v) || v < 0.0 || v > 1.0 || state.seen[s][d] > kWarm) {
          return false;
        }
      }
    }
    conditional_ = state.conditional;
    steps_ = state.steps;
    seen_ = state.seen;
    return true;
  }

  bool operator==(const AcceptanceProfile&) const = default;

 private:
  // A depth's count stops at the memory (its weight's cap).
  static constexpr std::uint64_t kWarm = static_cast<std::uint64_t>(kMemory);
  std::array<std::array<double, kMaxDepth>, kSourceCount> conditional_{};
  std::array<std::uint64_t, kSourceCount> steps_{};
  std::array<std::array<std::uint64_t, kMaxDepth>, kSourceCount> seen_{};
};

// Causal-prefix confidence admission: evaluates draft positions i = 0, 1, ...
// using only confidences through position i (c_0 ... c_i).
// Returns the count of admitted draft positions.
inline std::size_t AdmitCausalConfidence(std::span<const float> confidences,
                                         float min_step_confidence,
                                         float min_cumulative_confidence) noexcept {
  float cumulative = 1.0F;
  for (std::size_t i = 0; i < confidences.size(); ++i) {
    const float c = confidences[i];
    if (!std::isfinite(c) || c < min_step_confidence) {
      return i;
    }
    cumulative *= c;
    if (!std::isfinite(cumulative) || cumulative < min_cumulative_confidence) {
      return i;
    }
  }
  return confidences.size();
}

}  // namespace llmp::execution

#endif  // LLMP_EXECUTION_ACCEPTANCE_PROFILE_H_
