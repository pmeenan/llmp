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
using llmp::execution::ExtractDraftConfidences;
using llmp::execution::FormatDraftCalibrationRecord;
using llmp::execution::ParseBudgetCostTable;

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
