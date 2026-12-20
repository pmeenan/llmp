// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "tripwire_metrics.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"

namespace llmp::execution {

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

  constexpr std::size_t kTopOverlapRank = 10;
  std::vector<SamplingCandidate> ref_top;
  std::vector<SamplingCandidate> cand_top;
  Ranked(ref, kTopOverlapRank, ref_top);
  Ranked(cand, kTopOverlapRank, cand_top);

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

double KolmogorovSmirnovPValue(double ks_statistic, std::size_t samples) {
  if (samples == 0 || !std::isfinite(ks_statistic) || ks_statistic <= 0.0) {
    return 1.0;
  }
  if (ks_statistic >= 1.0) {
    return 0.0;
  }
  const double root_n = std::sqrt(static_cast<double>(samples));
  const double lambda = (root_n + 0.12 + (0.11 / root_n)) * ks_statistic;
  if (lambda < 0.15) {
    return 1.0;
  }
  const double a2 = -2.0 * lambda * lambda;
  double sum = 0.0;
  double prev_term = 0.0;
  for (int k = 1; k <= 100; ++k) {
    const double term = 2.0 * std::exp(a2 * static_cast<double>(k * k));
    sum += (k % 2 == 1) ? term : -term;
    if (term <= 1e-12 * prev_term || term <= 1e-15) {
      return std::clamp(sum, 0.0, 1.0);
    }
    prev_term = term;
  }
  return 1.0;
}

std::expected<TripwireBounds, std::string> ParseTripwireBoundsJson(std::string_view json_text) {
  auto doc = base::json::Parse(json_text);
  if (!doc) {
    return std::unexpected(doc.error().ToString());
  }
  const base::json::Value root = doc->root();
  if (!root.is_object()) {
    return std::unexpected("tripwire bounds JSON must be an object");
  }
  TripwireBounds bounds;
  auto read_nonneg_double = [&](std::string_view key,
                                double& out) -> std::expected<void, std::string> {
    const auto field = root.find(key);
    if (!field) return {};
    const auto val = field->float64();
    if (!val || !std::isfinite(*val) || *val < 0.0) {
      return std::unexpected(
          std::format("tripwire bounds '{}' must be a finite non-negative number", key));
    }
    out = *val;
    return {};
  };
  if (auto r = read_nonneg_double("max_mean_kl", bounds.max_mean_kl); !r)
    return std::unexpected(r.error());
  if (auto r = read_nonneg_double("max_row_kl", bounds.max_row_kl); !r)
    return std::unexpected(r.error());
  if (auto r = read_nonneg_double("benign_top1_margin", bounds.benign_top1_margin); !r) {
    return std::unexpected(r.error());
  }
  if (const auto field = root.find("min_mean_top10_overlap")) {
    const auto val = field->float64();
    if (!val || !std::isfinite(*val) || *val < 0.0 || *val > 1.0) {
      return std::unexpected("tripwire bounds 'min_mean_top10_overlap' must be in [0, 1]");
    }
    bounds.min_mean_top10_overlap = *val;
  }
  if (const auto field = root.find("max_non_benign_flips")) {
    const auto val = field->uint64();
    if (!val) {
      return std::unexpected(
          "tripwire bounds 'max_non_benign_flips' must be a non-negative integer");
    }
    bounds.max_non_benign_flips = static_cast<std::size_t>(*val);
  }
  return bounds;
}

std::string FormatTripwireBoundsJson(const TripwireBounds& bounds) {
  return std::format(
      "{{\"max_mean_kl\":{:.12g},\"max_row_kl\":{:.12g},\"benign_top1_margin\":{:.12g},"
      "\"min_mean_top10_overlap\":{:.12g},\"max_non_benign_flips\":{}}}",
      bounds.max_mean_kl, bounds.max_row_kl, bounds.benign_top1_margin,
      bounds.min_mean_top10_overlap, bounds.max_non_benign_flips);
}

}  // namespace llmp::execution
