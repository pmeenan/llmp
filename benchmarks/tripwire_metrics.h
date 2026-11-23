// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Logit-row tripwire metrics (KL divergence, top-1 margin, top-10 overlap)
// for numerical drift and three-way harness checks.

#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>

#include "execution/sampling.h"

namespace llmp::execution {

struct RowTripwireMetrics {
  double kl_divergence = 0.0;
  std::int32_t ref_top1 = -1;
  std::int32_t cand_top1 = -1;
  double ref_top1_margin = 0.0;
  double top10_overlap = 0.0;
  bool top1_agreed = false;
};

struct TripwireBounds {
  double max_mean_kl = 1e-3;
  double max_row_kl = 1e-2;
  double benign_top1_margin = 0.0;
  double min_mean_top10_overlap = 0.95;
  std::size_t max_non_benign_flips = 0;
};

struct SequenceTripwireSummary {
  std::size_t rows = 0;
  double mean_kl = 0.0;
  double max_kl = 0.0;
  double mean_top10_overlap = 0.0;
  double min_top10_overlap = 1.0;
  std::size_t total_top1_flips = 0;
  std::size_t benign_top1_flips = 0;
  std::size_t non_benign_top1_flips = 0;
  double max_flipped_ref_margin = 0.0;

  [[nodiscard]] bool passed(const TripwireBounds& bounds) const {
    if (rows == 0) {
      return true;
    }
    if (mean_kl > bounds.max_mean_kl || max_kl > bounds.max_row_kl ||
        mean_top10_overlap < bounds.min_mean_top10_overlap ||
        non_benign_top1_flips > bounds.max_non_benign_flips) {
      return false;
    }
    return true;
  }
};

std::expected<RowTripwireMetrics, SamplingError> CompareLogitRow(
    std::span<const float> reference_logits, std::span<const float> candidate_logits,
    std::size_t vocabulary = 0);

std::expected<SequenceTripwireSummary, SamplingError> SummarizeTripwireRows(
    std::span<const RowTripwireMetrics> rows, double benign_top1_margin = 0.0);

TripwireBounds DeriveThreeWayBounds(const SequenceTripwireSummary& noise_floor,
                                    double safety_factor = 2.0);

// Asymptotic two-sided Kolmogorov-Smirnov survival probability P(D_n >= ks)
// with Stephens' finite-sample correction. Returns 1.0 when n == 0 or ks <= 0.
double KolmogorovSmirnovPValue(double ks_statistic, std::size_t samples);

// Parse and format declared tripwire bounds as canonical JSON.
std::expected<TripwireBounds, std::string> ParseTripwireBoundsJson(std::string_view json_text);
std::string FormatTripwireBoundsJson(const TripwireBounds& bounds);

}  // namespace llmp::execution
