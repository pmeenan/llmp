// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "execution/tripwire_metrics.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <vector>

namespace llmp::execution {

bool SequenceTripwireSummary::passed(const TripwireBounds& bounds) const {
  if (rows == 0) {
    return true;
  }
  if (mean_kl > bounds.max_mean_kl) {
    return false;
  }
  if (max_kl > bounds.max_row_kl) {
    return false;
  }
  if (mean_top10_overlap < bounds.min_mean_top10_overlap) {
    return false;
  }
  if (non_benign_top1_flips > bounds.max_non_benign_flips) {
    return false;
  }
  return true;
}

std::expected<RowTripwireMetrics, SamplingError> CompareLogitRow(
    std::span<const float> reference_logits, std::span<const float> candidate_logits,
    std::size_t vocabulary) {
  const auto ref = VocabularyRow(reference_logits, vocabulary);
  const auto cand = VocabularyRow(candidate_logits, vocabulary);
  if (ref.empty() || cand.empty()) {
    return std::unexpected(SamplingError::kNoLogits);
  }
  if (ref.size() != cand.size()) {
    return std::unexpected(SamplingError::kInvalidParams);
  }
  const auto scan_ref = ScanLogits(ref);
  if (!scan_ref) {
    return std::unexpected(scan_ref.error());
  }
  const auto scan_cand = ScanLogits(cand);
  if (!scan_cand) {
    return std::unexpected(scan_cand.error());
  }

  // Softmax and KL divergence: KL(P_ref || P_cand)
  // Double precision summation of exp(z - max)
  double sum_ref = 0.0;
  double sum_cand = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    if (std::isfinite(ref[i])) {
      sum_ref += std::exp(static_cast<double>(ref[i]) - scan_ref->max);
    }
    if (std::isfinite(cand[i])) {
      sum_cand += std::exp(static_cast<double>(cand[i]) - scan_cand->max);
    }
  }
  if (sum_ref <= 0.0 || sum_cand <= 0.0) {
    return std::unexpected(SamplingError::kInvalidLogits);
  }
  const double log_z_ref = scan_ref->max + std::log(sum_ref);
  const double log_z_cand = scan_cand->max + std::log(sum_cand);

  double kl = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    if (std::isfinite(ref[i])) {
      const double log_p_ref = static_cast<double>(ref[i]) - log_z_ref;
      const double p_ref = std::exp(log_p_ref);
      if (p_ref > 0.0) {
        if (!std::isfinite(cand[i])) {
          kl = std::numeric_limits<double>::infinity();
          break;
        }
        const double log_p_cand = static_cast<double>(cand[i]) - log_z_cand;
        kl += p_ref * (log_p_ref - log_p_cand);
      }
    }
  }
  if (std::isfinite(kl)) {
    kl = std::max(0.0, kl);
  }

  std::vector<SamplingCandidate> ref_top;
  std::vector<SamplingCandidate> cand_top;
  Ranked(ref, 10, ref_top);
  Ranked(cand, 10, cand_top);

  RowTripwireMetrics metrics;
  metrics.kl_divergence = kl;
  metrics.ref_top1 = ref_top.empty() ? -1 : ref_top[0].id;
  metrics.cand_top1 = cand_top.empty() ? -1 : cand_top[0].id;
  metrics.top1_agreed = (metrics.ref_top1 == metrics.cand_top1 && metrics.ref_top1 != -1);

  if (ref_top.size() >= 2) {
    metrics.ref_top1_margin = ref_top[0].value - ref_top[1].value;
  } else if (ref_top.size() == 1) {
    metrics.ref_top1_margin = std::numeric_limits<double>::infinity();
  } else {
    metrics.ref_top1_margin = 0.0;
  }

  std::size_t matches = 0;
  for (const auto& r : ref_top) {
    for (const auto& c : cand_top) {
      if (r.id == c.id) {
        ++matches;
        break;
      }
    }
  }
  const std::size_t denom = std::max(ref_top.size(), cand_top.size());
  metrics.top10_overlap =
      denom == 0 ? 1.0 : static_cast<double>(matches) / static_cast<double>(denom);

  return metrics;
}

std::expected<SequenceTripwireSummary, SamplingError> SummarizeTripwireRows(
    std::span<const RowTripwireMetrics> rows, double benign_top1_margin) {
  SequenceTripwireSummary summary;
  summary.rows = rows.size();
  if (rows.empty()) {
    return summary;
  }

  double sum_kl = 0.0;
  double sum_overlap = 0.0;
  for (const auto& row : rows) {
    sum_kl += row.kl_divergence;
    summary.max_kl = std::max(summary.max_kl, row.kl_divergence);
    sum_overlap += row.top10_overlap;
    summary.min_top10_overlap = std::min(summary.min_top10_overlap, row.top10_overlap);

    if (!row.top1_agreed) {
      ++summary.total_top1_flips;
      summary.max_flipped_ref_margin =
          std::max(summary.max_flipped_ref_margin, row.ref_top1_margin);
      if (row.ref_top1_margin <= benign_top1_margin) {
        ++summary.benign_top1_flips;
      } else {
        ++summary.non_benign_top1_flips;
      }
    }
  }

  summary.mean_kl = sum_kl / static_cast<double>(rows.size());
  summary.mean_top10_overlap = sum_overlap / static_cast<double>(rows.size());
  return summary;
}

TripwireBounds DeriveThreeWayBounds(const SequenceTripwireSummary& noise_floor,
                                    double safety_factor) {
  TripwireBounds bounds;
  const double factor = std::max(1.0, safety_factor);
  bounds.max_mean_kl = std::max(1e-4, noise_floor.mean_kl * factor);
  bounds.max_row_kl = std::max(1e-3, noise_floor.max_kl * factor);
  bounds.benign_top1_margin = std::max(1e-4, noise_floor.max_flipped_ref_margin * factor);
  const double overlap_slack = (1.0 - noise_floor.mean_top10_overlap) * factor;
  bounds.min_mean_top10_overlap = std::clamp(1.0 - overlap_slack, 0.8, 1.0);
  bounds.max_non_benign_flips = 0;
  return bounds;
}

}  // namespace llmp::execution
