// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_EXECUTION_CONFIDENCE_BUDGET_H_
#define LLMP_EXECUTION_CONFIDENCE_BUDGET_H_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llmp::execution {

// A draft step's confidences of its first `rows` proposals, from the step's
// typed confidence output (one F32 a row, engine::WaveOutcome::confidence):
// refused unless it holds at least `rows` values, each finite and in
// [0.0, 1.0].
std::expected<std::span<const float>, std::string> DraftConfidences(
    std::span<const float> confidences, std::uint32_t rows);

// Causal prefix admission: returns the longest prefix count k in [0, D] where
// cumulative product prod_{j=0}^{i-1} c_j >= threshold for every 1 <= i <= k.
// Only inspects positions <= i; stops before any position where c_j is not in [0, 1] or NaN.
std::uint32_t AdmitDraftsByConfidence(std::span<const float> row_confidences, float threshold);

// The joined wave's verify budget (confidence-budgeted verification,
// docs/experiments/m35-dspark-confidence-budget): how many of each slot's
// drafts the wave's one verify checks. Each slot's rows are taken as a prefix
// (a causal prefix, so a sampled draft's acceptance stays unbiased), in
// descending cumulative confidence across slots (C_d = c_1 ... c_d, the
// probability that rows 1..d are all accepted), and the wave keeps the count
// of rows r that maximizes its expected committed tokens per cost,
// (slots + sum of the r chosen C) / wave_row_costs[r]; ties keep fewer rows.
// wave_row_costs[r] is the wave's cost with r draft rows in all (any unit,
// from a calibrated table: no clock read); r past its end is not
// considered. A slot's rows stop at its first confidence that is not a
// number in [0, 1], or whose cumulative falls below
// min_cumulative_confidence.
std::vector<std::uint32_t> ChooseWaveConfidenceBudgets(
    std::span<const std::span<const float>> slot_confidences,
    std::span<const double> wave_row_costs, float min_cumulative_confidence = 0.0F);

// Confidence-budgeted verification snapped to prewarmed verify buckets:
// - C == 1: picks `b` in `allowed_buckets` (b <= admissible prefix) maximizing
//   `(1 + sum_{d < b} C_d) / wave_row_costs[b]`.
// - C >= 2: picks a uniform per-owner `b` in `allowed_buckets`
//   (b <= min_s slot_confidences[s].size()) maximizing
//   `(C + sum_{s, d < b} C_{s,d}) / wave_row_costs[b * C]`, so confidence
//   trimming never creates mixed or unprewarmed verify shapes mid-decode.
// Ties keep fewer rows; empty `allowed_buckets` falls back to unsnapped
// ChooseWaveConfidenceBudgets.
std::vector<std::uint32_t> ChooseSnappedWaveConfidenceBudgets(
    std::span<const std::span<const float>> slot_confidences,
    std::span<const double> wave_row_costs, std::span<const std::uint32_t> allowed_buckets,
    float min_cumulative_confidence = 0.0F);

// One width's wave_row_costs for ChooseWaveConfidenceBudgets from measured
// waves: `points` holds (draft rows verified in all, the wave's cost). The
// result has (most rows) + 1 entries, linear in total rows between the
// points and the first point's below it (a cut wave still pays its draft);
// empty for no point, a repeated row count or a cost that is not positive.
std::vector<double> BudgetCostsByTotalRows(
    std::span<const std::pair<std::uint32_t, double>> points);

// A budget cost table, "W:R=cost,R=cost;W:...": each width W (1 to
// max_width, each once) with its measured waves' costs by draft rows verified
// in all, as BudgetCostsByTotalRows makes them; the result is indexed by
// width (an absent width empty). Refused: anything else, including a width
// out of range or repeated, a number that does not parse whole, and a width
// whose points BudgetCostsByTotalRows refuses.
std::expected<std::vector<std::vector<double>>, std::string> ParseBudgetCostTable(
    std::string_view text, std::size_t max_width);

// One judged verify of a drafter's proposals, for the calibration screen
// (docs/experiments/m35-dspark-confidence-budget): the drafter's per-row
// confidences for the rows the verify judged, and how many of them the
// target accepted (a prefix). No token, text or prompt content: counts and
// the drafter's scores only (D-014).
struct DraftCalibrationRecord {
  std::uint32_t slot = 0;
  std::uint64_t wave = 0;        // the speculative wave's serial (its slots share it)
  std::uint64_t micros = 0;      // a steady clock at the verdict, for the screen's cost table only
  std::uint32_t wave_width = 0;  // slots in the speculative wave
  std::uint64_t position = 0;    // the slot's committed positions before the verify
  std::uint32_t accepted = 0;    // judged rows the target kept, a prefix
  bool sampled = false;          // the request samples (else greedy agreement)
  // NOLINTBEGIN(readability-redundant-member-init)
  // Explicit {} member initializer stays: removing it broke -Werror=missing-field-initializers
  // in includers.
  std::span<const float> confidences{};  // one per judged draft row, in order
  // NOLINTEND(readability-redundant-member-init)
  // The judged draft rows: the confidences' count, or a drafter without a
  // confidence head's (an MTP drafter's: no confidences, the acceptance alone).
  std::uint32_t judged = 0;
};

// The record as one JSON line (no newline), every confidence written with
// enough digits to read back the same F32.
std::string FormatDraftCalibrationRecord(const DraftCalibrationRecord& record);

// An append-only JSON-lines file of DraftCalibrationRecord (a diagnostic,
// never on by default: the runtime's LLMP_DIAGNOSTIC_DRAFT_CALIBRATION).
// Created private (0600); written by the serving driver thread only.
class DraftCalibrationLog {
 public:
  static std::expected<std::unique_ptr<DraftCalibrationLog>, std::string> Open(
      const std::filesystem::path& path);
  DraftCalibrationLog(const DraftCalibrationLog&) = delete;
  DraftCalibrationLog& operator=(const DraftCalibrationLog&) = delete;
  DraftCalibrationLog(DraftCalibrationLog&&) = delete;
  DraftCalibrationLog& operator=(DraftCalibrationLog&&) = delete;
  ~DraftCalibrationLog();
  // Appends and flushes one record; false once a write failed (later
  // records are dropped, never partially written).
  bool Write(const DraftCalibrationRecord& record);
  std::uint64_t written() const { return written_; }

 private:
  explicit DraftCalibrationLog(std::FILE* file) : file_(file) {}
  std::FILE* file_ = nullptr;
  std::uint64_t written_ = 0;
  bool failed_ = false;
};

}  // namespace llmp::execution

#endif  // LLMP_EXECUTION_CONFIDENCE_BUDGET_H_
