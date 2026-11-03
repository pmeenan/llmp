// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "execution/confidence_budget.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace {

using llmp::execution::AdmitDraftsByConfidence;
using llmp::execution::ChooseConfidenceVerifyRows;
using llmp::execution::ConfidenceCalibration;
using llmp::execution::ExtractDraftConfidences;

std::vector<std::uint32_t> ChooseWaveConfidenceBudgets(
    std::span<const std::vector<float>> slot_confidences, std::span<const double> wave_row_costs,
    float min_cumulative_confidence = 0.0F) {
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

TEST(ConfidenceBudgetTest, ExtractDraftConfidencesHandlesEmptyAndZeroRows) {
  std::vector<std::byte> buf;
  auto res = ExtractDraftConfidences(buf, 0, true);
  ASSERT_TRUE(res.has_value());
  EXPECT_TRUE(res->empty());
}

TEST(ConfidenceBudgetTest, ExtractDraftConfidencesValidatesSizeAndPayload) {
  // Device tokens format: 4 tokens (uint32_t) + 4 confidences (float)
  const std::uint32_t rows = 4;
  std::vector<std::byte> buf(rows * sizeof(std::uint32_t) + rows * sizeof(float));

  // Write valid token IDs
  std::uint32_t tokens[4] = {101, 102, 103, 104};
  std::memcpy(buf.data(), tokens, sizeof(tokens));

  // Write valid confidences
  float confs[4] = {0.95F, 0.85F, 0.75F, 0.65F};
  std::memcpy(buf.data() + rows * sizeof(std::uint32_t), confs, sizeof(confs));

  auto extracted = ExtractDraftConfidences(buf, rows, true);
  ASSERT_TRUE(extracted.has_value()) << extracted.error();
  ASSERT_EQ(extracted->size(), 4U);
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ((*extracted)[i], confs[i]);
  }

  // Too short buffer returns error
  std::vector<std::byte> short_buf(buf.size() - 1);
  EXPECT_FALSE(ExtractDraftConfidences(short_buf, rows, true).has_value());

  // Out of bounds confidence (< 0 or > 1) returns error
  confs[2] = 1.05F;
  std::memcpy(buf.data() + rows * sizeof(std::uint32_t), confs, sizeof(confs));
  EXPECT_FALSE(ExtractDraftConfidences(buf, rows, true).has_value());

  confs[2] = -0.01F;
  std::memcpy(buf.data() + rows * sizeof(std::uint32_t), confs, sizeof(confs));
  EXPECT_FALSE(ExtractDraftConfidences(buf, rows, true).has_value());

  // Non-finite confidence returns error
  confs[2] = std::numeric_limits<float>::quiet_NaN();
  std::memcpy(buf.data() + rows * sizeof(std::uint32_t), confs, sizeof(confs));
  EXPECT_FALSE(ExtractDraftConfidences(buf, rows, true).has_value());
}

TEST(ConfidenceBudgetTest, ExtractDraftConfidencesHandlesCpuLogitsPayload) {
  const std::uint32_t rows = 2;
  const std::size_t logit_width = 16;
  std::vector<std::byte> buf(rows * logit_width * sizeof(float) + rows * sizeof(float));

  float confs[2] = {0.88F, 0.72F};
  std::memcpy(buf.data() + rows * logit_width * sizeof(float), confs, sizeof(confs));

  auto extracted = ExtractDraftConfidences(buf, rows, false, logit_width);
  ASSERT_TRUE(extracted.has_value()) << extracted.error();
  ASSERT_EQ(extracted->size(), 2U);
  EXPECT_FLOAT_EQ((*extracted)[0], 0.88F);
  EXPECT_FLOAT_EQ((*extracted)[1], 0.72F);
}

TEST(ConfidenceBudgetTest, AdmitDraftsByConfidenceCausalPrefixProperty) {
  // Threshold 0.7
  // Confs: [0.9, 0.8, 0.7, 0.9]
  // Cumulative products:
  // pos 0: 0.9 >= 0.7 -> admit
  // pos 1: 0.9 * 0.8 = 0.72 >= 0.7 -> admit
  // pos 2: 0.72 * 0.7 = 0.504 < 0.7 -> drop!
  // Should admit 2 tokens.
  const std::vector<float> confs = {0.9F, 0.8F, 0.7F, 0.9F};
  EXPECT_EQ(AdmitDraftsByConfidence(confs, 0.7F), 2U);

  // Changing position 3 (future) must not alter admission of earlier tokens
  const std::vector<float> confs_alt = {0.9F, 0.8F, 0.7F, 0.0F};
  EXPECT_EQ(AdmitDraftsByConfidence(confs_alt, 0.7F), 2U);

  // Low threshold admits all
  EXPECT_EQ(AdmitDraftsByConfidence(confs, 0.5F), 3U);
  EXPECT_EQ(AdmitDraftsByConfidence(confs, 0.1F), 4U);

  // Threshold 0 or negative admits all
  EXPECT_EQ(AdmitDraftsByConfidence(confs, 0.0F), 4U);
  EXPECT_EQ(AdmitDraftsByConfidence(confs, -0.5F), 4U);

  // Impossible threshold admits 0
  EXPECT_EQ(AdmitDraftsByConfidence(confs, 0.99F), 0U);

  // Invalid confidence in stream stops immediately
  const std::vector<float> confs_bad = {0.9F, std::numeric_limits<float>::quiet_NaN(), 0.9F};
  EXPECT_EQ(AdmitDraftsByConfidence(confs_bad, 0.5F), 1U);
}

TEST(ConfidenceBudgetTest, ChooseConfidenceVerifyRowsMaximizesExpectedEfficiency) {
  // 3 draft tokens with confidences [0.9, 0.8, 0.7]
  // Cumulative: C_1 = 0.9, C_2 = 0.72, C_3 = 0.504
  const std::vector<float> confs = {0.9F, 0.8F, 0.7F};

  // Case 1: Flat step costs: 1.0 for any row count k
  // k = 0: (1 + 0) / 1.0 = 1.0
  // k = 1: (1 + 0.9) / 1.0 = 1.9
  // k = 2: (1 + 0.9 + 0.72) / 1.0 = 2.62
  // k = 3: (1 + 0.9 + 0.72 + 0.504) / 1.0 = 3.124
  // Max efficiency at k = 3.
  const std::vector<double> flat_costs = {1.0, 1.0, 1.0, 1.0};
  EXPECT_EQ(ChooseConfidenceVerifyRows(confs, flat_costs), 3U);

  // Case 2: Steeply increasing step costs: [1.0, 1.5, 3.0, 6.0]
  // k = 0: 1 / 1.0 = 1.0
  // k = 1: 1.9 / 1.5 = 1.2667
  // k = 2: 2.62 / 3.0 = 0.8733
  // k = 3: 3.124 / 6.0 = 0.5207
  // Max efficiency at k = 1.
  const std::vector<double> steep_costs = {1.0, 1.5, 3.0, 6.0};
  EXPECT_EQ(ChooseConfidenceVerifyRows(confs, steep_costs), 1U);

  // Case 3: min_cumulative_confidence pruning
  // If min_cumulative_confidence = 0.8F, C_2 = 0.72 < 0.8, so candidate search stops at k = 1.
  EXPECT_EQ(ChooseConfidenceVerifyRows(confs, flat_costs, {}, 0.0, 0.8F), 1U);
}

TEST(ConfidenceBudgetTest, ChooseWaveConfidenceBudgetsAllocatesMultiSlotBudgets) {
  // Two slots:
  // Slot 0: [0.95, 0.9] -> C_1 = 0.95, C_2 = 0.855
  // Slot 1: [0.80, 0.7] -> C_1 = 0.80, C_2 = 0.560
  std::vector<std::vector<float>> slots = {
      {0.95F, 0.90F},
      {0.80F, 0.70F},
  };

  // Costs for total rows [0..4]
  // If flat costs: each token added gives positive gain
  std::vector<double> costs = {1.0, 1.0, 1.0, 1.0, 1.0};
  auto budgets = ChooseWaveConfidenceBudgets(slots, costs);
  ASSERT_EQ(budgets.size(), 2U);
  EXPECT_EQ(budgets[0], 2U);
  EXPECT_EQ(budgets[1], 2U);

  // If cost jumps heavily beyond 2 total rows:
  std::vector<double> steep_costs = {1.0, 1.0, 1.1, 5.0, 10.0};
  auto budgets_steep = ChooseWaveConfidenceBudgets(slots, steep_costs);
  ASSERT_EQ(budgets_steep.size(), 2U);
  // Total rows should be 2: slot 0 gets row 1 (C=0.95) and row 2 (C=0.855) since both > slot 1 row
  // 1 (0.80)
  EXPECT_EQ(budgets_steep[0], 2U);
  EXPECT_EQ(budgets_steep[1], 0U);
}

TEST(ConfidenceBudgetTest, ConfidenceCalibrationCalculatesEceAndMetrics) {
  ConfidenceCalibration cal;

  // Simulate 100 observations of 2 positions
  // Pos 0: predicted 0.9, accepted 90% of the time (perfectly calibrated)
  // Pos 1: predicted 0.8 (cum 0.72), accepted 72% of the time (perfectly calibrated)
  for (int i = 0; i < 100; ++i) {
    const float confs[2] = {0.9F, 0.8F};
    std::size_t accepted = 0;
    if (i < 90) {
      accepted = (i < 72) ? 2 : 1;
    }
    cal.Observe(confs, accepted);
  }

  EXPECT_EQ(cal.total_observations(), 100U);
  EXPECT_EQ(cal.total_positions(), 200U);
  EXPECT_NEAR(cal.position_mean_confidence(0), 0.90, 1e-4);
  EXPECT_NEAR(cal.position_acceptance_rate(0), 0.90, 1e-4);
  EXPECT_NEAR(cal.position_mean_confidence(1), 0.72, 1e-4);
  EXPECT_NEAR(cal.position_acceptance_rate(1), 0.72, 1e-4);

  // ECE should be near 0
  EXPECT_LT(cal.expected_calibration_error(), 0.05);

  // Now add miscalibrated observations: predicted 0.99, but accepted 0
  ConfidenceCalibration bad_cal;
  for (int i = 0; i < 50; ++i) {
    const float confs[1] = {0.99F};
    bad_cal.Observe(confs, 0);
  }
  EXPECT_GT(bad_cal.expected_calibration_error(), 0.90);
  EXPECT_GT(bad_cal.avg_confidence_error(), 0.90);
}

}  // namespace
