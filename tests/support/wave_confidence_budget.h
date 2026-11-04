// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Multi-slot wave verification budgets: greedy marginal-efficiency allocation
// of draft rows across slots to maximize expected committed tokens per
// calibrated wave step cost. Test-only: no production caller exists. S1 brings
// it back to src/execution when the joined-wave admission (llm_execution.cc)
// calls it.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace llmp::test_support {

inline std::vector<std::uint32_t> ChooseWaveConfidenceBudgets(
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

}  // namespace llmp::test_support
