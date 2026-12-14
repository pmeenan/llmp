// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "execution/confidence_budget.h"

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace {

using llmp::execution::AdmitDraftsByConfidence;
using llmp::execution::BudgetCostsByTotalRows;
using llmp::execution::ChooseWaveConfidenceBudgets;
using llmp::execution::DraftCalibrationLog;
using llmp::execution::DraftCalibrationRecord;
using llmp::execution::DraftConfidences;
using llmp::execution::FormatDraftCalibrationRecord;
using llmp::execution::ParseBudgetCostTable;

TEST(ConfidenceBudgetTest, DraftConfidencesTakesTheTypedRowsItNeeds) {
  // No proposals: nothing to read, whatever the step returned.
  auto none = DraftConfidences({}, 0);
  ASSERT_TRUE(none.has_value());
  EXPECT_TRUE(none->empty());

  std::array<float, 5> confs = {0.95F, 0.85F, 0.75F, 0.65F, 0.55F};
  auto first = DraftConfidences(confs, 4);
  ASSERT_TRUE(first.has_value()) << first.error();
  ASSERT_EQ(first->size(), 4U);
  for (std::size_t i = 0; i < 4; ++i) EXPECT_FLOAT_EQ((*first)[i], confs[i]);

  // Fewer confidences than proposals: refused (never read past the output).
  EXPECT_FALSE(DraftConfidences(std::span(confs).first(3), 4).has_value());
}

TEST(ConfidenceBudgetTest, DraftConfidencesRefusesValuesOutsideAProbability) {
  std::array<float, 4> confs = {0.95F, 0.85F, 0.75F, 0.65F};
  for (const float bad : {1.05F, -0.01F, std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity()}) {
    confs[2] = bad;
    EXPECT_FALSE(DraftConfidences(confs, 4).has_value()) << bad;
    // A bad value past the rows asked for is not read.
    EXPECT_TRUE(DraftConfidences(confs, 2).has_value()) << bad;
  }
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

TEST(ConfidenceBudgetTest, ChooseWaveConfidenceBudgetsAllocatesMultiSlotBudgets) {
  // Slot 0: C = 0.95, 0.855; slot 1: C = 0.80, 0.56.
  const std::vector<float> s0 = {0.95F, 0.90F}, s1 = {0.80F, 0.70F};
  const std::array<std::span<const float>, 2> slots = {s0, s1};
  // Flat costs: every row adds tokens.
  const std::vector<double> flat = {1.0, 1.0, 1.0, 1.0, 1.0};
  EXPECT_EQ(ChooseWaveConfidenceBudgets(slots, flat), (std::vector<std::uint32_t>{2, 2}));
  // Steep past two rows: r = 2 gives (2 + 0.95 + 0.855) / 1.1 = 3.459, the most
  // (r = 3: 4.605 / 5).
  const std::vector<double> steep = {1.0, 1.0, 1.1, 5.0, 10.0};
  EXPECT_EQ(ChooseWaveConfidenceBudgets(slots, steep), (std::vector<std::uint32_t>{2, 0}));
  // Costs shorter than the rows bound the count considered.
  const std::vector<double> short_costs = {1.0, 1.0};
  EXPECT_EQ(ChooseWaveConfidenceBudgets(slots, short_costs), (std::vector<std::uint32_t>{1, 0}));
  // The floor on cumulative confidence: 0.6 drops slot 1's second row.
  EXPECT_EQ(ChooseWaveConfidenceBudgets(slots, flat, 0.6F), (std::vector<std::uint32_t>{2, 1}));
  // No slot, no cost, a cost that is not positive: nothing verified past
  // the anchors.
  EXPECT_TRUE(ChooseWaveConfidenceBudgets({}, flat).empty());
  EXPECT_EQ(ChooseWaveConfidenceBudgets(slots, {}), (std::vector<std::uint32_t>{0, 0}));
  const std::vector<double> zero = {0.0, 1.0, 1.0};
  EXPECT_EQ(ChooseWaveConfidenceBudgets(slots, zero), (std::vector<std::uint32_t>{0, 0}));
}

// The best count is the maximum over every count, not the first that stops
// improving: one row loses (1.4 / 1.5 < 1), three gain (2.188 / 1.5).
TEST(ConfidenceBudgetTest, ChooseWaveConfidenceBudgetsLooksPastALosingRow) {
  const std::vector<float> s0 = {0.4F, 0.99F, 0.99F};
  const std::array<std::span<const float>, 1> slots = {s0};
  const std::vector<double> costs = {1.0, 1.5, 1.5, 1.5};
  EXPECT_EQ(ChooseWaveConfidenceBudgets(slots, costs), (std::vector<std::uint32_t>{3}));
  // A score that is not a probability ends its slot's rows.
  const std::vector<float> bad = {0.9F, std::numeric_limits<float>::quiet_NaN(), 0.9F};
  const std::array<std::span<const float>, 1> bad_slots = {bad};
  EXPECT_EQ(ChooseWaveConfidenceBudgets(bad_slots, std::vector<double>(4, 1.0)),
            (std::vector<std::uint32_t>{1}));
}

TEST(ConfidenceBudgetTest, ChooseSnappedWaveConfidenceBudgetsSnapsC1AndUniformMultiSlot) {
  using llmp::execution::ChooseSnappedWaveConfidenceBudgets;
  constexpr std::array<std::uint32_t, 7> kC1Buckets{0U, 1U, 2U, 3U, 4U, 5U, 7U};
  // C1 high-confidence (0.95^d) with gentle slope expands to b=7 (never unprewarmed b=6).
  const std::vector<float> high(7, 0.95F);
  const std::array<std::span<const float>, 1> c1_high{high};
  const std::vector<double> gentle = {1.0, 1.12, 1.24, 1.36, 1.48, 1.60, 1.72, 1.84};
  EXPECT_EQ(ChooseSnappedWaveConfidenceBudgets(c1_high, gentle, kC1Buckets),
            (std::vector<std::uint32_t>{7U}));

  // C1 where unsnapped would pick b=6 (6th token 0.9, 7th token 0.05) snaps to b=5 (not 6!).
  const std::vector<float> drop_at_7 = {0.95F, 0.95F, 0.95F, 0.95F, 0.95F, 0.95F, 0.05F};
  const std::array<std::span<const float>, 1> c1_drop{drop_at_7};
  const std::vector<double> steep_at_7 = {1.0, 1.10, 1.20, 1.30, 1.40, 1.50, 1.60, 2.20};
  const auto snapped_c1 = ChooseSnappedWaveConfidenceBudgets(c1_drop, steep_at_7, kC1Buckets);
  ASSERT_EQ(snapped_c1.size(), 1U);
  EXPECT_NE(snapped_c1[0], 6U);
  EXPECT_EQ(snapped_c1[0], 5U);

  // C1 low-confidence tail trims BEFORE steep M=3->4->5 MoE cliff.
  const std::vector<float> low_tail = {0.90F, 0.85F, 0.30F, 0.20F, 0.20F, 0.20F, 0.20F};
  const std::array<std::span<const float>, 1> c1_low{low_tail};
  const std::vector<double> moe_cliff = {50.0, 54.0, 58.0, 75.0, 95.0, 110.0, 120.0, 130.0};
  EXPECT_EQ(ChooseSnappedWaveConfidenceBudgets(c1_low, moe_cliff, kC1Buckets),
            (std::vector<std::uint32_t>{2U}));

  // C2 with asymmetric slot confidences ALWAYS returns a uniform per-owner bucket!
  constexpr std::array<std::uint32_t, 5> kC2Buckets{0U, 1U, 2U, 3U, 4U};
  const std::vector<float> s0 = {0.95F, 0.95F, 0.95F, 0.95F};
  const std::vector<float> s1 = {0.95F, 0.10F, 0.10F, 0.10F};
  const std::array<std::span<const float>, 2> c2_asym{s0, s1};
  const std::vector<double> c2_costs = {60.0, 65.0, 70.0, 82.0, 94.0, 110.0, 126.0, 142.0, 158.0};
  const auto snapped_c2 = ChooseSnappedWaveConfidenceBudgets(c2_asym, c2_costs, kC2Buckets);
  ASSERT_EQ(snapped_c2.size(), 2U);
  EXPECT_EQ(snapped_c2[0], snapped_c2[1]);
  EXPECT_LE(snapped_c2[0], 4U);
}

// A width's costs by total draft rows from its measured waves: linear
// between them, the first's below it, none past the last.
TEST(ConfidenceBudgetTest, BudgetCostsByTotalRowsInterpolates) {
  const std::vector<std::pair<std::uint32_t, double>> points = {{6, 200.0}, {2, 120.0}};
  const auto costs = BudgetCostsByTotalRows(points);
  ASSERT_EQ(costs.size(), 7U);
  EXPECT_DOUBLE_EQ(costs[0], 120.0);
  EXPECT_DOUBLE_EQ(costs[2], 120.0);
  EXPECT_DOUBLE_EQ(costs[3], 140.0);
  EXPECT_DOUBLE_EQ(costs[4], 160.0);
  EXPECT_DOUBLE_EQ(costs[6], 200.0);
  EXPECT_TRUE(BudgetCostsByTotalRows({}).empty());
  const std::vector<std::pair<std::uint32_t, double>> twice = {{1, 1.0}, {1, 2.0}};
  EXPECT_TRUE(BudgetCostsByTotalRows(twice).empty());
  const std::vector<std::pair<std::uint32_t, double>> negative = {{1, -1.0}};
  EXPECT_TRUE(BudgetCostsByTotalRows(negative).empty());
}

// LLMP_DIAGNOSTIC_CONFIDENCE_BUDGET's table: each width's points, through
// BudgetCostsByTotalRows; anything malformed refused whole.
TEST(ConfidenceBudgetTest, ParseBudgetCostTableReadsWidthsAndRefusesMalformedText) {
  const auto table = ParseBudgetCostTable("1:1=64.95,3=80.84;2:6=122.5", 4);
  ASSERT_TRUE(table) << table.error();
  ASSERT_EQ(table->size(), 5U);
  EXPECT_TRUE((*table)[0].empty());
  ASSERT_EQ((*table)[1].size(), 4U);
  EXPECT_DOUBLE_EQ((*table)[1][0], 64.95);
  EXPECT_DOUBLE_EQ((*table)[1][1], 64.95);
  EXPECT_DOUBLE_EQ((*table)[1][2], (64.95 + 80.84) / 2);
  EXPECT_DOUBLE_EQ((*table)[1][3], 80.84);
  ASSERT_EQ((*table)[2].size(), 7U);
  EXPECT_DOUBLE_EQ((*table)[2][0], 122.5);
  EXPECT_DOUBLE_EQ((*table)[2][6], 122.5);
  EXPECT_TRUE((*table)[3].empty());
  EXPECT_TRUE((*table)[4].empty());
  for (const char* bad :
       {"", "1", "1:", ":1=2", "0:1=2", "5:1=2", "1:1=2;1:2=3", "1:1=", "1:=2", "1:1=2,", "1:x=2",
        "1:1=2x", "1:1=-2", "1:1=0", "1:1=2,1=3", "1:1=2;", "a:1=2", "1:1=2;;2:2=3"}) {
    EXPECT_FALSE(ParseBudgetCostTable(bad, 4)) << '"' << bad << '"';
  }
}

TEST(ConfidenceBudgetTest, DraftCalibrationRecordFormatsCountsAndExactScores) {
  const std::vector<float> confs = {0.1F, 0.987654321F, 1.0F, 0.0F};
  const std::string line = FormatDraftCalibrationRecord({.slot = 2,
                                                         .wave = 7,
                                                         .micros = 99,
                                                         .wave_width = 4,
                                                         .position = 1234,
                                                         .accepted = 1,
                                                         .sampled = false,
                                                         .confidences = confs,
                                                         .judged = 4});
  const std::string head =
      R"({"slot":2,"wave":7,"us":99,"width":4,"pos":1234,"accepted":1,"judged":4,"sampled":false,"c":[)";
  ASSERT_TRUE(line.starts_with(head)) << line;
  ASSERT_TRUE(line.ends_with("]}")) << line;
  // Each written score parses back to the identical F32.
  std::string body = line.substr(head.size(), line.size() - head.size() - 2);
  std::vector<float> back;
  for (std::size_t at = 0; at <= body.size();) {
    const std::size_t comma = std::min(body.find(',', at), body.size());
    float v = -1.0F;
    const auto parsed = std::from_chars(body.data() + at, body.data() + comma, v);
    ASSERT_EQ(parsed.ec, std::errc{}) << body;
    back.push_back(v);
    at = comma + 1;
  }
  ASSERT_EQ(back.size(), confs.size());
  for (std::size_t i = 0; i < confs.size(); ++i)
    EXPECT_EQ(std::memcmp(&back[i], &confs[i], sizeof(float)), 0) << i;
  // A non-finite score is JSON null; an empty record has no scores.
  const std::vector<float> nan = {std::numeric_limits<float>::quiet_NaN()};
  EXPECT_TRUE(FormatDraftCalibrationRecord({.sampled = true, .confidences = nan})
                  .ends_with(R"("sampled":true,"c":[null]})"));
  EXPECT_TRUE(FormatDraftCalibrationRecord({}).ends_with(R"("c":[]})"));
  // A drafter without confidences (an MTP drafter) records its judged rows.
  EXPECT_TRUE(FormatDraftCalibrationRecord({.accepted = 2, .judged = 3})
                  .ends_with(R"("accepted":2,"judged":3,"sampled":false,"c":[]})"));
}

TEST(ConfidenceBudgetTest, DraftCalibrationLogAppendsPrivateLines) {
  const auto dir = std::filesystem::path(::testing::TempDir()) /
                   ("draft-calibration-" + std::to_string(::getpid()));
  std::filesystem::remove_all(dir);
  ASSERT_TRUE(std::filesystem::create_directories(dir));
  const auto path = dir / "m.draft-calibration.jsonl";
  const std::vector<float> confs = {0.5F, 0.25F};
  {
    auto log = DraftCalibrationLog::Open(path);
    ASSERT_TRUE(log) << log.error();
    EXPECT_TRUE((*log)->Write({.accepted = 2, .confidences = confs}));
    EXPECT_TRUE((*log)->Write({.accepted = 0, .confidences = confs}));
    EXPECT_EQ((*log)->written(), 2U);
  }
  {  // Reopened, it appends.
    auto log = DraftCalibrationLog::Open(path);
    ASSERT_TRUE(log) << log.error();
    EXPECT_TRUE((*log)->Write({.accepted = 1, .confidences = confs}));
  }
  struct stat st{};
  ASSERT_EQ(::stat(path.c_str(), &st), 0);
  EXPECT_EQ(st.st_mode & 0777, 0600);
  std::ifstream in(path);
  std::vector<std::string> lines;
  for (std::string l; std::getline(in, l);) lines.push_back(l);
  ASSERT_EQ(lines.size(), 3U);
  EXPECT_NE(lines[0].find(R"("accepted":2)"), std::string::npos);
  EXPECT_NE(lines[2].find(R"("accepted":1)"), std::string::npos);
  EXPECT_FALSE(DraftCalibrationLog::Open(dir / "missing" / "x.jsonl"));
  std::filesystem::remove_all(dir);
}

}  // namespace
