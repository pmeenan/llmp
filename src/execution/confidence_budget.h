// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

namespace llmp::execution {

// Extract trailing F32 draft confidence scores from draft step output bytes.
// Validates that each value is finite and in [0.0, 1.0].
std::expected<std::vector<float>, std::string> ExtractDraftConfidences(
    std::span<const std::byte> outputs, std::uint32_t rows, bool device_tokens,
    std::size_t logit_width = 0);

// Causal prefix admission: returns the longest prefix count k in [0, D] where
// cumulative product prod_{j=0}^{i-1} c_j >= threshold for every 1 <= i <= k.
// Only inspects positions <= i; stops before any position where c_j is not in [0, 1] or NaN.
std::uint32_t AdmitDraftsByConfidence(std::span<const float> row_confidences, float threshold);

// Select per-request verification budget k in [0, D] maximizing expected committed
// tokens per calibrated step cost: (1.0 + sum_{m=1}^k C_m) / verify_row_costs[k].
std::uint32_t ChooseConfidenceVerifyRows(std::span<const float> row_confidences,
                                         std::span<const double> verify_row_costs,
                                         std::span<const double> empirical_conditional_rates = {},
                                         double empirical_weight = 0.0,
                                         float min_cumulative_confidence = 0.0F);

// Multi-request wave verification budget allocation: greedily advances the slot
// with the highest cumulative prefix confidence >= min_cumulative_confidence as
// long as marginal wave efficiency improves.
std::vector<std::uint32_t> ChooseWaveConfidenceBudgets(
    std::span<const std::vector<float>> slot_confidences, std::span<const double> wave_row_costs,
    float min_cumulative_confidence = 0.0F);

// Calibration screen tracking 10 decile confidence bins in [0, 1], expected
// calibration error (ECE), mean pointwise error, and per-position statistics.
class ConfidenceCalibration {
 public:
  static constexpr std::size_t kNumBins = 10;
  static constexpr std::size_t kMaxPositions = 8;

  void Observe(std::span<const float> row_confidences, std::size_t accepted);

  double expected_calibration_error() const;
  double avg_confidence_error() const;
  double brier_score() const;
  bool monotonic_non_decreasing() const;

  std::size_t total_observations() const { return total_observations_; }
  std::size_t total_positions() const { return total_positions_; }

  double position_mean_confidence(std::size_t pos) const;
  double position_acceptance_rate(std::size_t pos) const;
  double position_single_confidence(std::size_t pos) const;
  std::size_t position_count(std::size_t pos) const;

 private:
  struct Bin {
    std::size_t count = 0;
    double sum_confidence = 0.0;
    double sum_accepted = 0.0;
  };
  struct PosStat {
    std::size_t count = 0;
    double sum_cumulative_conf = 0.0;
    double sum_single_conf = 0.0;
    double sum_accepted = 0.0;
  };

  std::array<Bin, kNumBins> bins_{};
  std::array<PosStat, kMaxPositions> positions_{};
  std::size_t total_observations_ = 0;
  std::size_t total_positions_ = 0;
  double sum_abs_error_ = 0.0;
  double sum_squared_error_ = 0.0;
};

}  // namespace llmp::execution
