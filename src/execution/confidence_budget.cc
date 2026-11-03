// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "execution/confidence_budget.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>

namespace llmp::execution {

std::expected<std::vector<float>, std::string> ExtractDraftConfidences(
    std::span<const std::byte> outputs, std::uint32_t rows, bool device_tokens,
    std::size_t logit_width) {
  if (rows == 0) return std::vector<float>{};
  std::size_t prefix_bytes = 0;
  if (device_tokens) {
    prefix_bytes = std::size_t{rows} * sizeof(std::int32_t);
  } else {
    std::size_t elems = 0;
    if (__builtin_mul_overflow(std::size_t{rows}, logit_width, &elems) ||
        __builtin_mul_overflow(elems, sizeof(float), &prefix_bytes)) {
      return std::unexpected("draft confidence prefix size overflows");
    }
  }
  const std::size_t conf_bytes = std::size_t{rows} * sizeof(float);
  std::size_t required_bytes = 0;
  if (__builtin_add_overflow(prefix_bytes, conf_bytes, &required_bytes)) {
    return std::unexpected("draft confidence total size overflows");
  }
  if (outputs.size() < required_bytes) {
    return std::unexpected(
        std::format("outputs buffer too small for draft confidences (got {} bytes, need {} bytes)",
                    outputs.size(), required_bytes));
  }
  std::vector<float> conf(rows);
  std::memcpy(conf.data(), outputs.data() + prefix_bytes, conf_bytes);
  for (std::size_t i = 0; i < rows; ++i) {
    const float c = conf[i];
    if (!std::isfinite(c) || c < 0.0F || c > 1.0F) {
      return std::unexpected(
          std::format("confidence score at row {} out of [0, 1] bounds or non-finite: {}", i, c));
    }
  }
  return conf;
}

std::uint32_t AdmitDraftsByConfidence(std::span<const float> row_confidences, float threshold) {
  const double th = std::clamp(static_cast<double>(threshold), 0.0, 1.0);
  double cum = 1.0;
  std::uint32_t admitted = 0;
  for (const float c : row_confidences) {
    if (!std::isfinite(c) || c < 0.0F || c > 1.0F) break;
    cum *= static_cast<double>(c);
    if (cum < th) break;
    ++admitted;
  }
  return admitted;
}

std::uint32_t ChooseConfidenceVerifyRows(std::span<const float> row_confidences,
                                         std::span<const double> verify_row_costs,
                                         std::span<const double> empirical_conditional_rates,
                                         double empirical_weight, float min_cumulative_confidence) {
  if (verify_row_costs.empty() || verify_row_costs[0] <= 0.0) return 0;
  const std::size_t d_max = std::min(row_confidences.size(), verify_row_costs.size() - 1);
  const double w_emp = std::clamp(empirical_weight, 0.0, 1.0);
  const double min_c = std::clamp(static_cast<double>(min_cumulative_confidence), 0.0, 1.0);

  std::uint32_t best_k = 0;
  double best_utility = 1.0 / verify_row_costs[0];  // k = 0: E[0] = 1.0

  double cum_c = 1.0;
  double sum_c = 0.0;
  for (std::size_t m = 1; m <= d_max; ++m) {
    const std::size_t j = m - 1;
    const float raw_c = row_confidences[j];
    if (!std::isfinite(raw_c) || raw_c < 0.0F) break;
    const double c_j = std::clamp(static_cast<double>(raw_c), 0.0, 1.0);
    double s_j = c_j;
    if (j < empirical_conditional_rates.size()) {
      const double p_j = std::clamp(empirical_conditional_rates[j], 0.0, 1.0);
      s_j = std::clamp((1.0 - w_emp) * c_j + w_emp * p_j, 0.0, 1.0);
    }
    cum_c *= s_j;
    if (cum_c < min_c) break;
    sum_c += cum_c;
    const double expected_tokens = 1.0 + sum_c;
    const double cost = verify_row_costs[m];
    if (cost <= 0.0) continue;
    const double utility = expected_tokens / cost;
    if (utility > best_utility) {
      best_utility = utility;
      best_k = static_cast<std::uint32_t>(m);
    }
  }
  return best_k;
}

std::vector<std::uint32_t> ChooseWaveConfidenceBudgets(
    std::span<const std::vector<float>> slot_confidences, std::span<const double> wave_row_costs,
    float min_cumulative_confidence) {
  const std::size_t s_count = slot_confidences.size();
  std::vector<std::uint32_t> budgets(s_count, 0);
  if (s_count == 0 || wave_row_costs.empty() || wave_row_costs[0] <= 0.0) {
    return budgets;
  }
  const double min_c = std::clamp(static_cast<double>(min_cumulative_confidence), 0.0, 1.0);

  std::vector<std::vector<double>> cum_conf(s_count);
  for (std::size_t s = 0; s < s_count; ++s) {
    double p = 1.0;
    for (const float c : slot_confidences[s]) {
      if (!std::isfinite(c) || c < 0.0F) break;
      p *= std::clamp(static_cast<double>(c), 0.0, 1.0);
      cum_conf[s].push_back(p);
    }
  }

  std::size_t total_draft_rows = 0;
  double expected_tokens = static_cast<double>(s_count);
  double current_utility = expected_tokens / wave_row_costs[0];

  while (total_draft_rows + 1 < wave_row_costs.size() &&
         wave_row_costs[total_draft_rows + 1] > 0.0) {
    int best_slot = -1;
    double best_c = -1.0;
    for (std::size_t s = 0; s < s_count; ++s) {
      const std::size_t next_k = budgets[s];
      if (next_k < cum_conf[s].size()) {
        const double c = cum_conf[s][next_k];
        if (c >= min_c && c > best_c) {
          best_c = c;
          best_slot = static_cast<int>(s);
        }
      }
    }
    if (best_slot < 0) break;

    const double new_expected = expected_tokens + best_c;
    const double new_utility = new_expected / wave_row_costs[total_draft_rows + 1];
    if (new_utility >= current_utility) {
      budgets[static_cast<std::size_t>(best_slot)]++;
      total_draft_rows++;
      expected_tokens = new_expected;
      current_utility = new_utility;
    } else {
      break;
    }
  }
  return budgets;
}

void ConfidenceCalibration::Observe(std::span<const float> row_confidences, std::size_t accepted) {
  ++total_observations_;
  double cum = 1.0;
  for (std::size_t d = 0; d < row_confidences.size(); ++d) {
    const float raw_c = row_confidences[d];
    if (!std::isfinite(raw_c)) break;
    const double single_c = std::clamp(static_cast<double>(raw_c), 0.0, 1.0);
    cum *= single_c;
    const double y = (accepted > d) ? 1.0 : 0.0;
    const double err = std::abs(cum - y);
    sum_abs_error_ += err;
    sum_squared_error_ += err * err;
    ++total_positions_;

    const auto bin_idx = std::min(static_cast<std::size_t>(cum * 10.0), kNumBins - 1);
    bins_[bin_idx].count++;
    bins_[bin_idx].sum_confidence += cum;
    bins_[bin_idx].sum_accepted += y;

    if (d < kMaxPositions) {
      positions_[d].count++;
      positions_[d].sum_cumulative_conf += cum;
      positions_[d].sum_single_conf += single_c;
      positions_[d].sum_accepted += y;
    }
  }
}

double ConfidenceCalibration::expected_calibration_error() const {
  if (total_positions_ == 0) return 0.0;
  double ece = 0.0;
  for (const auto& b : bins_) {
    if (b.count == 0) continue;
    const double mean_conf = b.sum_confidence / static_cast<double>(b.count);
    const double mean_acc = b.sum_accepted / static_cast<double>(b.count);
    ece += (static_cast<double>(b.count) / static_cast<double>(total_positions_)) *
           std::abs(mean_conf - mean_acc);
  }
  return ece;
}

double ConfidenceCalibration::avg_confidence_error() const {
  if (total_positions_ == 0) return 0.0;
  return sum_abs_error_ / static_cast<double>(total_positions_);
}

double ConfidenceCalibration::brier_score() const {
  if (total_positions_ == 0) return 0.0;
  return sum_squared_error_ / static_cast<double>(total_positions_);
}

bool ConfidenceCalibration::monotonic_non_decreasing() const {
  double prev_acc = 0.0;
  bool first = true;
  for (const auto& b : bins_) {
    if (b.count == 0) continue;
    const double acc = b.sum_accepted / static_cast<double>(b.count);
    if (!first && acc < prev_acc - 0.05) return false;
    prev_acc = acc;
    first = false;
  }
  return true;
}

double ConfidenceCalibration::position_mean_confidence(std::size_t pos) const {
  if (pos >= kMaxPositions || positions_[pos].count == 0) return 0.0;
  return positions_[pos].sum_cumulative_conf / static_cast<double>(positions_[pos].count);
}

double ConfidenceCalibration::position_acceptance_rate(std::size_t pos) const {
  if (pos >= kMaxPositions || positions_[pos].count == 0) return 0.0;
  return positions_[pos].sum_accepted / static_cast<double>(positions_[pos].count);
}

double ConfidenceCalibration::position_single_confidence(std::size_t pos) const {
  if (pos >= kMaxPositions || positions_[pos].count == 0) return 0.0;
  return positions_[pos].sum_single_conf / static_cast<double>(positions_[pos].count);
}

std::size_t ConfidenceCalibration::position_count(std::size_t pos) const {
  if (pos >= kMaxPositions) return 0;
  return positions_[pos].count;
}

}  // namespace llmp::execution
