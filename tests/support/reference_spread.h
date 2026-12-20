// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_TESTS_SUPPORT_REFERENCE_SPREAD_H_
#define LLMP_TESTS_SUPPORT_REFERENCE_SPREAD_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <span>
#include <string>

namespace llmp::test_support {

// D-151 universal reference-spread rule for quality and agreement gates:
// a candidate's discrepancy is measured *beyond* the reference engine's own
// variance/spread interval [ref_min, ref_max] across its applicable geometries
// (for example, chunk/batch sizes or precision/kernel toggles). Values inside
// the reference interval have zero excess error; values outside it are charged
// only the distance to the nearest endpoint.
inline double SpreadExcess(double actual, double ref_min, double ref_max) {
  if (!std::isfinite(actual) || !std::isfinite(ref_min) || !std::isfinite(ref_max) ||
      ref_min > ref_max) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (actual < ref_min) return ref_min - actual;
  if (actual > ref_max) return actual - ref_max;
  return 0.0;
}

// Per-target reference NLL interval across measured reference geometries.
struct ReferenceSpreadSummary {
  double raw_mean_abs = 0.0;
  double raw_max_abs = 0.0;
  double excess_mean_abs = 0.0;
  double excess_max_abs = 0.0;
  double ref_span_max = 0.0;
  double mean_delta = 0.0;
};

// Summarizes candidate NLLs against the primary reference NLLs and the
// per-target reference interval [ref_min, ref_max] (D-151).
// Requires actual.size() == ref_primary.size() == ref_min.size() == ref_max.size() > 0,
// finite values throughout, and ref_min[i] <= ref_max[i].
inline std::expected<ReferenceSpreadSummary, std::string> EvaluateReferenceSpread(
    std::span<const double> actual, std::span<const double> ref_primary,
    std::span<const double> ref_min, std::span<const double> ref_max) {
  const std::size_t n = actual.size();
  if (n == 0 || ref_primary.size() != n || ref_min.size() != n || ref_max.size() != n) {
    return std::unexpected("reference spread input sizes differ or are empty");
  }
  ReferenceSpreadSummary out;
  double actual_sum = 0.0;
  double primary_sum = 0.0;
  double raw_sum = 0.0;
  double excess_sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(actual[i]) || !std::isfinite(ref_primary[i]) || !std::isfinite(ref_min[i]) ||
        !std::isfinite(ref_max[i])) {
      return std::unexpected("non-finite NLL in reference spread comparison");
    }
    if (ref_min[i] > ref_max[i]) {
      return std::unexpected("inverted reference spread interval");
    }
    actual_sum += actual[i];
    primary_sum += ref_primary[i];
    const double raw = std::abs(actual[i] - ref_primary[i]);
    const double excess = SpreadExcess(actual[i], ref_min[i], ref_max[i]);
    raw_sum += raw;
    excess_sum += excess;
    out.raw_max_abs = std::max(out.raw_max_abs, raw);
    out.excess_max_abs = std::max(out.excess_max_abs, excess);
    out.ref_span_max = std::max(out.ref_span_max, ref_max[i] - ref_min[i]);
  }
  const double count = static_cast<double>(n);
  out.raw_mean_abs = raw_sum / count;
  out.excess_mean_abs = excess_sum / count;
  out.mean_delta = (actual_sum - primary_sum) / count;
  return out;
}

}  // namespace llmp::test_support

#endif  // LLMP_TESTS_SUPPORT_REFERENCE_SPREAD_H_
