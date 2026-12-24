// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Greedy and seeded sampling (execution/sampling.h).

#include "execution/sampling.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numbers>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "execution/acceptance_profile.h"
#include "execution/history_drafts.h"
#include "expected_error.h"
#include "tripwire_metrics.h"

namespace {

namespace ex = llmp::execution;
using ex::CompareLogitRow;
using ex::DeriveThreeWayBounds;
using ex::RowTripwireMetrics;
using ex::SequenceTripwireSummary;
using ex::SummarizeTripwireRows;
using ex::TripwireBounds;
using llmp::test_support::Failed;

TEST(SamplingModifiers, PenaltiesBiasAndTrimmedDrafts) {
  ex::SamplingModifiers m{.presence_penalty = 0.5,
                          .frequency_penalty = 0.25,
                          .repetition_penalty = 2,
                          .bias = {{2, 5}}};
  std::vector<ex::SamplingCandidate> scratch;
  std::vector<std::int32_t> tokens{0, 0, 1, 2, 2};
  const auto apply = [&] {
    std::array row{4.F, -2.F, 0.F, -std::numeric_limits<float>::infinity()};
    ex::ModifyLogits(row, m, tokens, scratch);
    return row;
  };
  EXPECT_EQ(apply()[2], 4.F);
  const auto verdict =
      ex::VerifyDraft(std::array{0.F, 1.F, 0.F}, tokens[3], {.temperature = 0}, {}, scratch);
  ASSERT_TRUE(verdict);
  ASSERT_FALSE(verdict->accepted);
  tokens.resize(3);
  auto row = apply();
  EXPECT_EQ(row[0], 1.F);
  EXPECT_EQ(row[1], -4.75F);
  EXPECT_EQ(row[2], 5.F);
  EXPECT_TRUE(std::isinf(row[3]));
  EXPECT_EQ(ex::Greedy(row), 2);
}

TEST(SamplingModifiers, DryUsesLongestSuffixAndWindow) {
  ex::SamplingModifiers m{.dry_multiplier = 2};
  std::vector<ex::SamplingCandidate> scratch;
  const std::array tokens{0, 1, 2, 3, 1, 2, 3, 0, 1, 2};
  std::array<float, 4> row{};
  ex::ModifyLogits(row, m, tokens, scratch);
  EXPECT_EQ(row[3], -3.5F);
  m.dry_penalty_last_n = 5;
  row.fill(0);
  ex::ModifyLogits(row, m, tokens, scratch);
  EXPECT_EQ(row[3], 0);
}

TEST(SamplingModifiers, BiasAndTypicalSkipHistoryScratch) {
  std::array row{1.F, 2.F};
  std::vector<ex::SamplingCandidate> scratch;
  ex::SamplingModifiers m;
  m.typical_p = 0.8;
  m.bias.emplace_back(1, 3.F);
  ex::ModifyLogits(row, m, std::array<std::int32_t, 1>{1}, scratch);
  EXPECT_TRUE(scratch.empty());
  EXPECT_EQ(row[1], 5.F);
}

TEST(SamplingModifiers, TypicalKeepsClosestSurprisal) {
  // H=1.280 nats, closest to -log(.3), not the modal .4.
  const std::array row{std::log(.4F), std::log(.3F), std::log(.2F), std::log(.1F)};
  std::vector<ex::SamplingCandidate> scratch;
  for (unsigned seed = 0; seed < 16; ++seed)
    EXPECT_EQ(ex::Sample(row, {}, {.seed = seed}, scratch, 0.25), 1);
  EXPECT_FALSE(ex::Sample(row, {}, {}, scratch, 0));
  EXPECT_FALSE(ex::Sample(row, {}, {}, scratch, std::numeric_limits<double>::quiet_NaN()));
}

// Random123's published known-answer vectors for Philox4x32-10 (its
// tests/kat_vectors).
TEST(Philox, KnownAnswers) {
  EXPECT_EQ(ex::Philox4x32({0, 0, 0, 0}, {0, 0}),
            (std::array<std::uint32_t, 4>{0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8}));
  EXPECT_EQ(
      ex::Philox4x32({0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff}, {0xffffffff, 0xffffffff}),
      (std::array<std::uint32_t, 4>{0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd}));
  EXPECT_EQ(
      ex::Philox4x32({0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344}, {0xa4093822, 0x299f31d0}),
      (std::array<std::uint32_t, 4>{0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1}));
}

TEST(Uniform, InRangeAndKeyedByEveryField) {
  const double u = ex::UniformAt({1, 2, 3});
  EXPECT_GE(u, 0.0);
  EXPECT_LT(u, 1.0);
  EXPECT_EQ(u, ex::UniformAt({1, 2, 3}));
  EXPECT_NE(u, ex::UniformAt({2, 2, 3}));
  EXPECT_NE(u, ex::UniformAt({1, 3, 3}));
  EXPECT_NE(u, ex::UniformAt({1, 2, 4}));
  double sum = 0;
  for (std::uint64_t p = 0; p < 100000; ++p) {
    sum += ex::UniformAt({7, 0, p});
  }
  EXPECT_NEAR(sum / 100000, 0.5, 0.01);
}

TEST(Greedy, TakesTheLowestIdAmongEqualMaxima) {
  const std::vector<float> logits = {1.0F, 3.0F, -2.0F, 3.0F};
  EXPECT_EQ(ex::Greedy(logits), 1);
  const std::vector<float> masked = {-INFINITY, -INFINITY, 0.5F};
  EXPECT_EQ(ex::Greedy(masked), 2);
}

TEST(Greedy, RefusesBadLogits) {
  EXPECT_EQ(Failed(ex::Greedy(std::vector<float>{})), ex::SamplingError::kNoLogits);
  EXPECT_EQ(Failed(ex::Greedy(std::vector<float>{-INFINITY, -INFINITY})),
            ex::SamplingError::kNoLogits);
  EXPECT_EQ(Failed(ex::Greedy(std::vector<float>{1.0F, NAN})), ex::SamplingError::kInvalidLogits);
  EXPECT_EQ(Failed(ex::Greedy(std::vector<float>{1.0F, INFINITY})),
            ex::SamplingError::kInvalidLogits);
}

// RE-050: a head wider than its tokenizer. Its padding rows, past the
// vocabulary, are left out of every choice and score exactly as if they
// were negative infinity, even where one holds the row's highest logit.
TEST(VocabularyRow, PaddingRowsPastTheTokenizerAreNeverChosenNorScored) {
  const std::vector<float> head = {1.0F, 3.0F, -2.0F, 2.5F, 0.5F, 9.0F, 4.0F, 9.0F};
  constexpr std::size_t kVocabulary = 5;
  std::vector<float> masked = head;
  std::fill(masked.begin() + static_cast<std::ptrdiff_t>(kVocabulary), masked.end(), -INFINITY);
  const auto row = ex::VocabularyRow(head, kVocabulary);
  EXPECT_EQ(row.size(), kVocabulary);
  EXPECT_EQ(row.data(), head.data());
  EXPECT_EQ(ex::VocabularyRow(head, 0).size(), head.size());
  EXPECT_EQ(ex::VocabularyRow(head, head.size() + 3).size(), head.size());
  EXPECT_EQ(ex::Greedy(head), 5);  // what an unbounded choice would emit
  EXPECT_EQ(ex::Greedy(row), 1);
  EXPECT_EQ(ex::Greedy(row), ex::Greedy(masked));
  for (std::int32_t token = 0; token < static_cast<std::int32_t>(kVocabulary); ++token) {
    const auto bounded = ex::ScoreToken(row, token, static_cast<std::uint32_t>(kVocabulary));
    const auto reference = ex::ScoreToken(masked, token, static_cast<std::uint32_t>(head.size()));
    ASSERT_TRUE(bounded.has_value());
    ASSERT_TRUE(reference.has_value());
    EXPECT_DOUBLE_EQ(bounded->logprob, reference->logprob) << token;
    ASSERT_EQ(bounded->top.size(), reference->top.size());
    for (std::size_t i = 0; i < bounded->top.size(); ++i) {
      EXPECT_LT(bounded->top[i].id, static_cast<std::int32_t>(kVocabulary));
      EXPECT_EQ(bounded->top[i].id, reference->top[i].id);
      EXPECT_DOUBLE_EQ(bounded->top[i].logprob, reference->top[i].logprob);
    }
  }
  // The unbounded score gives the padding rows most of the probability.
  const auto unbounded = ex::ScoreToken(head, 1, 0);
  const auto in_vocabulary = ex::ScoreToken(row, 1, 0);
  ASSERT_TRUE(unbounded.has_value());
  ASSERT_TRUE(in_vocabulary.has_value());
  EXPECT_LT(unbounded->logprob, in_vocabulary->logprob);
  std::vector<ex::SamplingCandidate> scratch;
  for (const ex::SamplingParams params : {ex::SamplingParams{}, ex::SamplingParams{.top_k = 3},
                                          ex::SamplingParams{.temperature = 0.7F, .top_p = 0.9F}}) {
    for (std::uint64_t p = 0; p < 64; ++p) {
      const auto drawn = ex::Sample(row, params, {7, 0, p}, scratch);
      ASSERT_TRUE(drawn.has_value());
      EXPECT_LT(*drawn, static_cast<std::int32_t>(kVocabulary));
      EXPECT_EQ(drawn, ex::Sample(masked, params, {7, 0, p}, scratch)) << p;
      // A draft past the vocabulary has no probability: always replaced.
      const auto verdict = ex::VerifyDraft(row, 5, params, {7, 0, p}, scratch);
      ASSERT_TRUE(verdict.has_value());
      EXPECT_FALSE(verdict->accepted);
      EXPECT_LT(verdict->token, static_cast<std::int32_t>(kVocabulary));
    }
  }
  EXPECT_TRUE(ex::InVocabulary(4, kVocabulary));
  EXPECT_FALSE(ex::InVocabulary(5, kVocabulary));
  EXPECT_FALSE(ex::InVocabulary(-1, kVocabulary));
  EXPECT_TRUE(ex::InVocabulary(1 << 20, 0));
}

TEST(TokenScores, ScoresTheSuppliedTokenOutsideTopOneWithoutSamplingBias) {
  const std::vector<float> row = {0, 2, -3, -INFINITY};
  const auto score = ex::ScoreToken(row, 2, 0);
  ASSERT_TRUE(score.has_value());
  const double norm = std::log(std::exp(-2.0) + 1 + std::exp(-5.0));
  EXPECT_DOUBLE_EQ(score->logprob, -5 - norm);
  ASSERT_EQ(score->top.size(), 2U);
  EXPECT_EQ(score->top[0].id, 1);
  EXPECT_DOUBLE_EQ(score->top[0].logprob, -norm);
  EXPECT_EQ(score->top[0].rank, 1U);
  EXPECT_EQ(score->top[1].id, 2);
  EXPECT_EQ(score->top[1].rank, 3U);
  EXPECT_DOUBLE_EQ(score->top[1].logprob, score->logprob);
  const auto shifted = ex::ScoreToken(std::vector<float>{100, 102, 97, -INFINITY}, 2, 5);
  ASSERT_TRUE(shifted.has_value());
  EXPECT_DOUBLE_EQ(shifted->logprob, score->logprob);
  EXPECT_EQ(shifted->top.size(), 3U);  // padding never becomes a candidate
}

TEST(TokenScores, TiesHaveEqualProbabilitiesAndStableLowestIdOrdering) {
  const auto score = ex::ScoreToken(std::vector<float>{2, -2, 2, 2}, 3, 2);
  ASSERT_TRUE(score.has_value());
  ASSERT_EQ(score->top.size(), 3U);
  EXPECT_EQ(score->top[0].id, 0);
  EXPECT_EQ(score->top[1].id, 2);
  EXPECT_EQ(score->top[2].id, 3);
  EXPECT_DOUBLE_EQ(score->logprob, score->top[0].logprob);
  EXPECT_EQ(score->top[2].rank, 1U);
}

TEST(TokenScores, RefusesInvalidTargetsAndNonJsonDistributions) {
  for (const auto& row : {std::vector<float>{NAN, 0}, std::vector<float>{INFINITY, 0},
                          std::vector<float>{-INFINITY, -INFINITY}}) {
    EXPECT_FALSE(ex::ScoreToken(row, 1, 1));
  }
  EXPECT_FALSE(ex::ScoreToken(std::vector<float>{0, -INFINITY}, 1, 1));
  EXPECT_FALSE(ex::ScoreToken(std::vector<float>{0}, -1, 1));
  EXPECT_FALSE(ex::ScoreToken(std::vector<float>{0}, 1, 1));
  // More top scores than the row asks for all of it (D-102: no cap of 5).
  const auto all = ex::ScoreToken(std::vector<float>{0}, 0, 6);
  ASSERT_TRUE(all.has_value());
  EXPECT_EQ(all->top.size(), 1U);
}

// Many top scores (D-102 raised the API's 5 to the vocabulary) keep the
// few-score ordering and ranks: more likely first, ties by the lower ID,
// equal logits sharing the first one's rank; the whole row in order.
TEST(TokenScores, ManyTopScoresKeepTheOrderAndRanks) {
  std::vector<float> row(5000);
  for (std::size_t i = 0; i < row.size(); ++i) {
    row[i] = static_cast<float>((i * 7919) % 97) - 40.0F;  // many ties
  }
  row[17] = -INFINITY;  // padding: never a candidate
  const auto few = ex::ScoreToken(row, 3, 16);
  const auto many = ex::ScoreToken(row, 3, 4000);
  const auto whole = ex::ScoreToken(row, 3, 5000);
  ASSERT_TRUE(few.has_value() && many.has_value() && whole.has_value());
  ASSERT_GE(many->top.size(), 4000U);
  EXPECT_EQ(whole->top.size(), row.size() - 1);  // every finite logit, the actual among them
  for (std::size_t j = 0; j < 16; ++j) {
    EXPECT_EQ(few->top[j].id, many->top[j].id) << j;
    EXPECT_EQ(few->top[j].rank, many->top[j].rank) << j;
    EXPECT_DOUBLE_EQ(few->top[j].logprob, many->top[j].logprob) << j;
  }
  for (std::size_t j = 1; j < whole->top.size(); ++j) {
    const auto& a = whole->top[j - 1];
    const auto& b = whole->top[j];
    EXPECT_TRUE(a.logprob > b.logprob || (a.logprob == b.logprob && a.id < b.id)) << j;
    EXPECT_EQ(b.rank, a.logprob == b.logprob ? a.rank : static_cast<std::uint32_t>(j + 1)) << j;
  }
  EXPECT_DOUBLE_EQ(whole->logprob, many->logprob);
}

// T6a-3: a record's scores (forced or drawn, with ties) are ScoreToken's
// for the same token and top count, and every field round trips.
TEST(SampleRow, RecordScoresAreScoreTokens) {
  const ex::SamplingKey key{.seed = 5, .stream = 1, .position = 77};
  std::vector<float> logits(3000);
  std::mt19937 rng(9);
  std::uniform_real_distribution<float> spread(-8.0F, 8.0F);
  for (float& x : logits) x = std::round(spread(rng) * 4.0F) / 4.0F;  // ties
  logits[17] = -std::numeric_limits<float>::infinity();
  const auto w = ex::PackSampleRow({.temperature = 0}, key, 1234, 7);
  EXPECT_EQ(w[10], 1234);
  EXPECT_EQ(w[11], 7);
  EXPECT_EQ(ex::PackSampleRow({.temperature = 0}, key)[10], -1);
  std::vector<ex::SamplingCandidate> scratch;
  for (const std::int32_t forced : {-1, 0, 5, 1234, 2999}) {
    for (const std::uint32_t top : {1U, 2U, 5U, 20U}) {
      SCOPED_TRACE(forced);
      SCOPED_TRACE(top);
      const auto record =
          ex::SampleRow(logits, {.temperature = 0.8F, .top_p = 0.9F}, key, scratch, forced, top);
      ASSERT_EQ(record.status, 0);
      if (forced >= 0) EXPECT_EQ(record.token, forced);
      const auto back = ex::UnpackSampleRecord(ex::PackSampleRecord(record));
      EXPECT_EQ(back.token, record.token);
      EXPECT_EQ(back.rank, record.rank);
      EXPECT_EQ(back.count, record.count);
      EXPECT_EQ(back.lse, record.lse);
      EXPECT_EQ(back.logit, record.logit);
      for (std::size_t j = 0; j < record.count; ++j) {
        EXPECT_EQ(back.top[j].id, record.top[j].id);
        EXPECT_EQ(back.top[j].logit, record.top[j].logit);
      }
      const auto scores = ex::ScoresOf(back);
      const auto want = ex::ScoreToken(logits, record.token, top);
      ASSERT_TRUE(want);
      EXPECT_NEAR(scores.logprob, want->logprob, 1e-12);
      ASSERT_EQ(scores.top.size(), want->top.size());
      for (std::size_t j = 0; j < scores.top.size(); ++j) {
        EXPECT_EQ(scores.top[j].id, want->top[j].id);
        EXPECT_EQ(scores.top[j].rank, want->top[j].rank);
        EXPECT_NEAR(scores.top[j].logprob, want->top[j].logprob, 1e-12);
      }
    }
  }
  EXPECT_EQ(ex::SampleRow(logits, {.temperature = 0}, key, scratch, 17, 1).status,
            1 + static_cast<int>(ex::SamplingError::kInvalidLogits));
  EXPECT_EQ(ex::SampleRow(logits, {.temperature = 0}, key, scratch, 3000, 1).status,
            1 + static_cast<int>(ex::SamplingError::kInvalidParams));
  EXPECT_EQ(ex::SampleRow(logits, {.temperature = 0}, key, scratch, -1, 21).status,
            1 + static_cast<int>(ex::SamplingError::kInvalidParams));
}

// The device sampler's row and record words (T6a): every field round
// trips, and the host's record is Sample's token with its natural score.
TEST(SampleRow, PacksItsWordsAndRecordsTheHostChoice) {
  const ex::SamplingParams params{.temperature = 0.7F, .top_k = 40, .top_p = 0.95F, .min_p = 0.05F};
  const ex::SamplingKey key{
      .seed = 0x0123456789abcdefULL, .stream = 0xfedcba9876543210ULL, .position = (1ULL << 33) + 5};
  const auto w = ex::PackSampleRow(params, key);
  EXPECT_EQ(std::bit_cast<float>(w[0]), 0.7F);
  EXPECT_EQ(static_cast<std::uint32_t>(w[1]), 40U);
  EXPECT_EQ(std::bit_cast<float>(w[2]), 0.95F);
  EXPECT_EQ(std::bit_cast<float>(w[3]), 0.05F);
  const auto wide = [&](std::size_t i) {
    return std::uint64_t{static_cast<std::uint32_t>(w[i])} |
           (std::uint64_t{static_cast<std::uint32_t>(w[i + 1])} << 32U);
  };
  EXPECT_EQ(wide(4), key.seed);
  EXPECT_EQ(wide(6), key.stream);
  EXPECT_EQ(wide(8), key.position);
  const ex::SampleRecord record{.token = 17, .status = 0, .logprob = -1.25F, .logsumexp = 3.5F};
  const auto words = ex::PackSampleRecord(record);
  const auto back = ex::UnpackSampleRecord(words);
  EXPECT_EQ(back.token, 17);
  EXPECT_EQ(back.logprob, -1.25F);
  EXPECT_EQ(back.logsumexp, 3.5F);

  const std::vector<float> logits = {0.5F, 2.0F, -1.0F, -std::numeric_limits<float>::infinity(),
                                     1.5F};
  std::vector<ex::SamplingCandidate> scratch;
  const auto got = ex::SampleRow(logits, params, key, scratch);
  ASSERT_EQ(got.status, 0);
  EXPECT_EQ(got.token, *ex::Sample(logits, params, key, scratch));
  const auto scored = ex::ScoreToken(logits, got.token, 0);
  ASSERT_TRUE(scored);
  EXPECT_NEAR(got.logprob, scored->logprob, 1e-6);
  double sum = 0;
  for (const float x : logits) sum += std::exp(static_cast<double>(x));
  EXPECT_NEAR(got.logsumexp, std::log(sum), 1e-6);
  EXPECT_EQ(ex::SampleRow(logits, {.temperature = -1}, key, scratch).status,
            1 + static_cast<int>(ex::SamplingError::kInvalidParams));
  const std::vector<float> nan = {0, std::numeric_limits<float>::quiet_NaN()};
  EXPECT_EQ(ex::SampleRow(nan, params, key, scratch).status,
            1 + static_cast<int>(ex::SamplingError::kInvalidLogits));
  EXPECT_EQ(ex::SampleRow(nan, params, key, scratch).token, 0);
}

TEST(Sample, TemperatureZeroIsGreedy) {
  std::vector<ex::SamplingCandidate> scratch;
  const std::vector<float> logits = {0.1F, 0.9F, 0.3F};
  for (std::uint64_t p = 0; p < 20; ++p) {
    EXPECT_EQ(ex::Sample(logits, {.temperature = 0}, {5, 0, p}, scratch), 1);
  }
}

TEST(Sampling, TopKOneIsGreedyForSamplesAndDraftVerdicts) {
  std::vector<ex::SamplingCandidate> scratch;
  const std::array<std::vector<float>, 4> rows = {{
      {0.1F, 0.9F, 0.3F},
      {-INFINITY, 3.0F, 3.0F, -1.0F},  // ties choose the lower ID
      {-INFINITY, 3.0F, -INFINITY},    // just one finite logit
      {0.0F},
  }};
  for (const auto& logits : rows) {
    const auto greedy = ex::Greedy(logits);
    ASSERT_TRUE(greedy.has_value());
    for (const float temperature : {0.0F, std::numeric_limits<float>::denorm_min(), 0.6F,
                                    std::numeric_limits<float>::max()}) {
      const ex::SamplingParams params{.temperature = temperature,
                                      .top_k = 1,
                                      .top_p = std::numeric_limits<float>::denorm_min(),
                                      .min_p = 1.0F};
      for (std::uint64_t s = 0; s < 20; ++s) {
        const ex::SamplingKey key{.seed = s, .stream = s + 1, .position = s + 2};
        EXPECT_EQ(ex::Sample(logits, params, key, scratch), greedy);
        for (std::int32_t draft = -1; std::cmp_less_equal(draft, logits.size()); ++draft) {
          const auto verdict = ex::VerifyDraft(logits, draft, params, key, scratch);
          ASSERT_TRUE(verdict.has_value());
          EXPECT_EQ(verdict->accepted, draft == *greedy);
          EXPECT_EQ(verdict->token, *greedy);
        }
      }
    }
  }
  EXPECT_EQ(scratch.capacity(), 0U);  // no candidate storage allocated
}

TEST(Sampling, TopKOneStillValidatesParametersAndLogits) {
  std::vector<ex::SamplingCandidate> scratch;
  for (ex::SamplingParams params :
       {ex::SamplingParams{.temperature = -1.0F}, ex::SamplingParams{.temperature = NAN},
        ex::SamplingParams{.temperature = INFINITY}, ex::SamplingParams{.top_p = 0.0F},
        ex::SamplingParams{.top_p = 1.5F}, ex::SamplingParams{.top_p = NAN},
        ex::SamplingParams{.min_p = -0.1F}, ex::SamplingParams{.min_p = 1.5F},
        ex::SamplingParams{.min_p = NAN}}) {
    params.top_k = 1;
    // Parameters must be checked even before invalid logits.
    for (const auto& logits : {std::vector<float>{0.0F, 1.0F}, std::vector<float>{NAN}}) {
      EXPECT_EQ(Failed(ex::Sample(logits, params, {}, scratch)), ex::SamplingError::kInvalidParams);
      EXPECT_EQ(Failed(ex::VerifyDraft(logits, 1, params, {}, scratch)),
                ex::SamplingError::kInvalidParams);
    }
  }
  for (const auto& logits : {std::vector<float>{}, std::vector<float>{-INFINITY, -INFINITY}}) {
    EXPECT_EQ(Failed(ex::Sample(logits, {.top_k = 1}, {}, scratch)), ex::SamplingError::kNoLogits);
    EXPECT_EQ(Failed(ex::VerifyDraft(logits, 0, {.top_k = 1}, {}, scratch)),
              ex::SamplingError::kNoLogits);
  }
  for (const auto& logits : {std::vector<float>{1.0F, NAN}, std::vector<float>{1.0F, INFINITY}}) {
    EXPECT_EQ(Failed(ex::Sample(logits, {.top_k = 1}, {}, scratch)),
              ex::SamplingError::kInvalidLogits);
    EXPECT_EQ(Failed(ex::VerifyDraft(logits, 0, {.top_k = 1}, {}, scratch)),
              ex::SamplingError::kInvalidLogits);
  }
}

TEST(Sample, IsReproducibleFromItsKey) {
  std::vector<ex::SamplingCandidate> scratch;
  const std::vector<float> logits = {1.0F, 1.2F, 0.8F, 1.1F, 0.0F};
  for (std::uint64_t p = 0; p < 50; ++p) {
    const auto a = ex::Sample(logits, {}, {9, 1, p}, scratch);
    const auto b = ex::Sample(logits, {}, {9, 1, p}, scratch);
    ASSERT_TRUE(a.has_value());
    EXPECT_EQ(a, b);
  }
}

TEST(Sample, FollowsTheSoftmax) {
  std::vector<ex::SamplingCandidate> scratch;
  const std::vector<float> logits = {std::log(0.5F), std::log(0.3F), std::log(0.2F)};
  std::map<int, int> counts;
  constexpr int kDraws = 60000;
  for (int p = 0; p < kDraws; ++p) {
    ++counts[*ex::Sample(logits, {}, {3, 0, static_cast<std::uint64_t>(p)}, scratch)];
  }
  EXPECT_NEAR(counts[0] / double{kDraws}, 0.5, 0.01);
  EXPECT_NEAR(counts[1] / double{kDraws}, 0.3, 0.01);
  EXPECT_NEAR(counts[2] / double{kDraws}, 0.2, 0.01);
}

TEST(Sample, FiltersAsDocumented) {
  std::vector<ex::SamplingCandidate> scratch;
  const std::vector<float> logits = {std::log(0.5F), std::log(0.3F), std::log(0.15F),
                                     std::log(0.05F)};
  auto seen = [&](ex::SamplingParams params) {
    std::map<int, int> counts;
    for (std::uint64_t p = 0; p < 4000; ++p) {
      ++counts[*ex::Sample(logits, params, {11, 0, p}, scratch)];
    }
    return counts;
  };
  EXPECT_EQ(seen({.top_k = 1}).size(), 1U);
  EXPECT_EQ(seen({.top_k = 2}).size(), 2U);
  EXPECT_EQ(seen({.top_p = 0.45F}).size(), 1U);  // 0.5 reaches 0.45
  EXPECT_EQ(seen({.top_p = 0.79F}).size(), 2U);  // 0.5 + 0.3
  EXPECT_EQ(seen({.min_p = 0.5F}).size(), 2U);   // 0.3 >= 0.25, 0.15 is not
  EXPECT_EQ(seen({.min_p = 0.05F}).size(), 4U);
}

TEST(Sample, TiesOrderByIdNotBySortStability) {
  std::vector<ex::SamplingCandidate> scratch;
  const std::vector<float> logits(1000, 0.0F);
  const auto a = ex::Sample(logits, {.top_k = 10}, {1, 0, 0}, scratch);
  ASSERT_TRUE(a.has_value());
  EXPECT_LT(*a, 10);  // top_k keeps the ten lowest IDs among equals
}

TEST(Sample, RefusesBadParameters) {
  std::vector<ex::SamplingCandidate> scratch;
  const std::vector<float> logits = {0.0F, 1.0F};
  EXPECT_EQ(Failed(ex::Sample(logits, {.temperature = -1}, {}, scratch)),
            ex::SamplingError::kInvalidParams);
  EXPECT_EQ(Failed(ex::Sample(logits, {.temperature = NAN}, {}, scratch)),
            ex::SamplingError::kInvalidParams);
  EXPECT_EQ(Failed(ex::Sample(logits, {.top_p = 0}, {}, scratch)),
            ex::SamplingError::kInvalidParams);
  EXPECT_EQ(Failed(ex::Sample(logits, {.top_p = 1.5F}, {}, scratch)),
            ex::SamplingError::kInvalidParams);
  EXPECT_EQ(Failed(ex::Sample(logits, {.min_p = -0.1F}, {}, scratch)),
            ex::SamplingError::kInvalidParams);
  EXPECT_EQ(Failed(ex::Sample(std::vector<float>{NAN}, {}, {}, scratch)),
            ex::SamplingError::kInvalidLogits);
}

// Speculative sampling with a greedy drafter: the verdict's token is
// distributed as Sample's, the draft accepted with its probability.
TEST(VerifyDraft, PreservesTheDistribution) {
  std::vector<ex::SamplingCandidate> scratch;
  const std::vector<float> logits = {2.0F, 1.0F, 0.0F, -1.0F, 0.5F};
  std::vector<double> p(logits.size());
  double total = 0;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    p[i] = std::exp(static_cast<double>(logits[i]));
    total += p[i];
  }
  for (double& x : p) {
    x /= total;
  }
  constexpr std::uint64_t kDraws = 200000;
  for (const std::int32_t draft : {0, 1, 3}) {
    std::vector<double> seen(logits.size(), 0.0);
    std::uint64_t accepted = 0;
    for (std::uint64_t s = 0; s < kDraws; ++s) {
      auto v = ex::VerifyDraft(logits, draft, {}, {.seed = s, .stream = 0, .position = 9}, scratch);
      ASSERT_TRUE(v.has_value());
      seen[static_cast<std::size_t>(v->token)] += 1.0;
      accepted += v->accepted ? 1 : 0;
      // A rejected draft is never the token.
      EXPECT_TRUE(v->accepted || v->token != draft);
    }
    EXPECT_NEAR(static_cast<double>(accepted) / kDraws, p[static_cast<std::size_t>(draft)], 0.01)
        << draft;
    for (std::size_t i = 0; i < p.size(); ++i) {
      EXPECT_NEAR(seen[i] / kDraws, p[i], 0.01) << draft << " " << i;
    }
  }
  // Reproducible from the key.
  const auto a = ex::VerifyDraft(logits, 1, {}, {.seed = 3, .stream = 1, .position = 2}, scratch);
  const auto b = ex::VerifyDraft(logits, 1, {}, {.seed = 3, .stream = 1, .position = 2}, scratch);
  ASSERT_TRUE(a && b);
  EXPECT_EQ(a->accepted, b->accepted);
  EXPECT_EQ(a->token, b->token);
}

// The distribution the documented order gives, computed the plain way (a
// full sort, double softmax): each token's probability.
std::vector<double> Reference(const std::vector<float>& logits, const ex::SamplingParams& p) {
  struct C {
    double value;
    std::int32_t id;
  };
  std::vector<C> c;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    if (std::isfinite(logits[i])) {
      c.push_back({static_cast<double>(logits[i]) / p.temperature, static_cast<std::int32_t>(i)});
    }
  }
  std::ranges::sort(c, [](const C& a, const C& b) {
    return a.value > b.value || (a.value == b.value && a.id < b.id);
  });
  if (p.top_k != 0 && p.top_k < c.size()) {
    c.resize(p.top_k);
  }
  const double top = c[0].value;
  double total = 0;
  for (C& x : c) {
    x.value = std::exp(x.value - top);
    total += x.value;
  }
  std::size_t keep = c.size();
  while (p.min_p > 0 && keep > 1 && c[keep - 1].value < p.min_p * c[0].value) {
    total -= c[--keep].value;
  }
  if (p.top_p < 1) {
    double cumulative = 0;
    std::size_t n = 0;
    while (n < keep && cumulative < p.top_p * total) {
      cumulative += c[n++].value;
    }
    keep = n;
    total = cumulative;
  }
  std::vector<double> probability(logits.size(), 0.0);
  for (std::size_t i = 0; i < keep; ++i) {
    probability[static_cast<std::size_t>(c[i].id)] = c[i].value / total;
  }
  return probability;
}

// Total variation between draws' counts and a distribution; `outside`:
// draws of tokens it gives no probability.
double TotalVariation(const std::vector<std::uint64_t>& counts, const std::vector<double>& p,
                      std::uint64_t draws, std::uint64_t& outside) {
  double tv = 0;
  outside = 0;
  for (std::size_t i = 0; i < p.size(); ++i) {
    tv += std::abs((static_cast<double>(counts[i]) / static_cast<double>(draws)) - p[i]);
    outside += p[i] == 0 ? counts[i] : 0;
  }
  return tv / 2;
}

// A bound on the total variation of `draws` exact draws from `p`: three
// times its expectation (each count's mean absolute deviation, about
// sqrt(2 p (1 - p) / (pi draws))), plus a little.
double TvBound(const std::vector<double>& p, std::uint64_t draws) {
  double expected = 0;
  for (const double x : p) {
    expected += std::sqrt(2 * x * (1 - x) / (std::numbers::pi * static_cast<double>(draws)));
  }
  return (3 * expected / 2) + 0.002;
}

// Logits spread over [-4, 4] by a fixed formula, with ties and a masked
// token, so each filter's boundary falls between tokens.
std::vector<float> Spread(std::size_t n) {
  std::vector<float> logits(n);
  for (std::size_t i = 0; i < n; ++i) {
    logits[i] = 4.0F * std::sin((static_cast<float>(i) * 1.7F) + 0.3F);
  }
  logits[n / 2] = -INFINITY;
  logits[3] = logits[5];  // a tie
  return logits;
}

// The draws follow the exact softmax with each filter and their mix
// (total variation over many draws; never a token the filters drop), for
// plain draws and for speculative verdicts on a likely and an unlikely
// draft, on a small vocabulary.
TEST(Sample, DrawsFollowTheExactDistribution) {
  std::vector<ex::SamplingCandidate> scratch;
  const std::vector<float> logits = Spread(48);
  constexpr std::uint64_t kDraws = 200000;
  const std::array<ex::SamplingParams, 7> cases = {{
      {},
      {.temperature = 0.6F},
      {.temperature = 1.0F, .top_k = 5},
      {.temperature = 1.0F, .top_k = 0, .top_p = 0.8F},
      {.temperature = 1.0F, .top_k = 0, .top_p = 1.0F, .min_p = 0.1F},
      {.temperature = 1.3F, .top_k = 12, .top_p = 0.9F, .min_p = 0.02F},
      {.temperature = 0.9F, .top_k = 0, .top_p = 0.7F, .min_p = 0.05F},
  }};
  const auto greedy = ex::Greedy(logits);
  ASSERT_TRUE(greedy.has_value());
  for (std::size_t k = 0; k < cases.size(); ++k) {
    const ex::SamplingParams& p = cases[k];
    const std::vector<double> want = Reference(logits, p);
    // An unlikely draft that the filters may or may not keep.
    const std::int32_t unlikely = 7;
    for (int mode = 0; mode < 3; ++mode) {
      std::vector<std::uint64_t> counts(logits.size(), 0);
      for (std::uint64_t s = 0; s < kDraws; ++s) {
        const ex::SamplingKey key{.seed = 17, .stream = k, .position = s};
        std::int32_t token = -1;
        if (mode == 0) {
          token = ex::Sample(logits, p, key, scratch).value_or(-1);
        } else {
          const auto v = ex::VerifyDraft(logits, mode == 1 ? *greedy : unlikely, p, key, scratch);
          token = v ? v->token : -1;
        }
        ASSERT_GE(token, 0);
        ++counts[static_cast<std::size_t>(token)];
      }
      std::uint64_t outside = 0;
      EXPECT_LT(TotalVariation(counts, want, kDraws, outside), TvBound(want, kDraws))
          << "case " << k << " mode " << mode;
      EXPECT_EQ(outside, 0U) << "case " << k << " mode " << mode;
      // Each token's count within five standard deviations of its
      // expectation: the total variation alone would miss a 1% mass error
      // (its bound is about 0.02 here), which this catches on any token
      // (at 200,000 draws, 1% is 2,000 draws, five deviations at most
      // about 1,120).
      for (std::size_t i = 0; i < want.size(); ++i) {
        const double mean = want[i] * static_cast<double>(kDraws);
        EXPECT_LE(std::abs(static_cast<double>(counts[i]) - mean),
                  (5 * std::sqrt(mean * (1 - want[i]))) + 5)
            << "case " << k << " mode " << mode << " token " << i;
      }
    }
  }
}

// Filter edges: every logit equal (top-p's boundary bucket holds them
// all, ties by ID), a temperature near 0, top-k beyond the vocabulary,
// one finite logit among -infinity, and min-p with top-p (min-p first).
TEST(Sample, FilterEdges) {
  std::vector<ex::SamplingCandidate> scratch;
  const auto drawn = [&](const std::vector<float>& logits, const ex::SamplingParams& p) {
    std::vector<std::uint64_t> counts(logits.size(), 0);
    for (std::uint64_t s = 0; s < 20000; ++s) {
      const auto t = ex::Sample(logits, p, {.seed = 5, .stream = 0, .position = s}, scratch);
      EXPECT_TRUE(t.has_value());
      if (t) {
        ++counts[static_cast<std::size_t>(*t)];
      }
    }
    return counts;
  };
  const auto kept = [](const std::vector<std::uint64_t>& counts) {
    std::vector<std::size_t> ids;
    for (std::size_t i = 0; i < counts.size(); ++i) {
      if (counts[i] != 0) {
        ids.push_back(i);
      }
    }
    return ids;
  };
  // 1000 equal logits, top-p 0.25: the 250 lowest IDs.
  const std::vector<float> flat(1000, 0.5F);
  const auto nucleus = drawn(flat, {.temperature = 1.0F, .top_k = 0, .top_p = 0.25F});
  const auto ids = kept(nucleus);
  ASSERT_EQ(ids.size(), 250U);
  EXPECT_EQ(ids.front(), 0U);
  EXPECT_EQ(ids.back(), 249U);
  // Top-k past the vocabulary is off; top-p 1 is off.
  EXPECT_EQ(kept(drawn(flat, {.temperature = 1.0F, .top_k = 5000, .top_p = 1.0F})).size(), 1000U);
  // A temperature near 0 draws the most likely token only.
  std::vector<float> spread(64);
  for (std::size_t i = 0; i < spread.size(); ++i) {
    spread[i] = std::sin(static_cast<float>(i));
  }
  const auto cold = kept(drawn(spread, {.temperature = 1e-30F}));
  ASSERT_EQ(cold.size(), 1U);
  EXPECT_EQ(static_cast<std::int32_t>(cold[0]), *ex::Greedy(spread));
  // One finite logit: it, whatever the filters.
  std::vector<float> one(50, -INFINITY);
  one[17] = -3.0F;
  for (const ex::SamplingParams& p :
       {ex::SamplingParams{}, ex::SamplingParams{.temperature = 2.0F, .top_k = 3},
        ex::SamplingParams{.temperature = 0.5F, .top_k = 0, .top_p = 0.2F, .min_p = 0.9F}}) {
    EXPECT_EQ(kept(drawn(one, p)), std::vector<std::size_t>{17});
  }
  // min-p before top-p. Weights 1, 0.8, 0.1, 0.1: min-p 0.5 leaves 1 and
  // 0.8 (total 1.8), and top-p 0.55 of that (0.99) is reached by the first
  // alone; top-p first would need 0.55 of 2.0 (1.1), keeping two.
  const std::vector<float> four = {0.0F, std::log(0.8F), std::log(0.1F), std::log(0.1F)};
  EXPECT_EQ(kept(drawn(four, {.temperature = 1.0F, .top_k = 0, .top_p = 0.55F, .min_p = 0.5F})),
            std::vector<std::size_t>{0});
  EXPECT_EQ(kept(drawn(four, {.temperature = 1.0F, .top_k = 0, .top_p = 0.55F, .min_p = 0.0F})),
            (std::vector<std::size_t>{0, 1}));
  // The same through top-k's path (top-k 3 keeps 1, 0.8 and the lower ID's
  // 0.1).
  EXPECT_EQ(kept(drawn(four, {.temperature = 1.0F, .top_k = 3, .top_p = 0.55F, .min_p = 0.5F})),
            std::vector<std::size_t>{0});
  EXPECT_EQ(kept(drawn(four, {.temperature = 1.0F, .top_k = 3, .top_p = 1.0F, .min_p = 0.0F})),
            (std::vector<std::size_t>{0, 1, 2}));
}

// At a real vocabulary's size: top-k's one pass cuts back many times, and
// top-p's boundary falls in a crowded bucket. The kept set is exactly the
// reference's (every kept token drawn, none other) and the draws follow it.
TEST(Sample, LargeVocabulariesKeepExactlyTheReferenceSet) {
  std::vector<ex::SamplingCandidate> scratch;
  std::vector<float> logits(60000);
  for (std::size_t i = 0; i < logits.size(); ++i) {
    // Ascending in parts, so the top-k pass meets ever better candidates.
    logits[i] = (static_cast<float>(i % 5000) / 1000.0F) + (0.5F * std::sin(static_cast<float>(i)));
  }
  constexpr std::uint64_t kDraws = 10000;
  for (const ex::SamplingParams& p :
       {ex::SamplingParams{.temperature = 0.2F, .top_k = 40},
        ex::SamplingParams{.temperature = 0.05F, .top_k = 0, .top_p = 0.9F},
        ex::SamplingParams{.temperature = 0.05F, .top_k = 0, .top_p = 0.9F, .min_p = 0.2F}}) {
    const std::vector<double> want = Reference(logits, p);
    std::vector<std::uint64_t> counts(logits.size(), 0);
    for (std::uint64_t s = 0; s < kDraws; ++s) {
      const auto t = ex::Sample(logits, p, {.seed = 3, .stream = p.top_k, .position = s}, scratch);
      ASSERT_TRUE(t.has_value());
      ++counts[static_cast<std::size_t>(*t)];
    }
    std::uint64_t outside = 0;
    std::size_t kept = 0;
    std::size_t unseen = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      kept += want[i] > 0 ? 1 : 0;
      unseen += want[i] > 20.0 / kDraws && counts[i] == 0 ? 1 : 0;
    }
    EXPECT_GT(kept, 20U);
    EXPECT_EQ(unseen, 0U) << "tokens the reference keeps, never drawn";
    EXPECT_LT(TotalVariation(counts, want, kDraws, outside), TvBound(want, kDraws))
        << kept << " kept";
    EXPECT_EQ(outside, 0U);
  }
}

TEST(VerifyDraft, GreedyAndFilteredDrafts) {
  std::vector<ex::SamplingCandidate> scratch;
  const std::vector<float> logits = {0.0F, 3.0F, 1.0F};
  // Temperature 0: accepted exactly when the draft is the greedy token.
  auto yes = ex::VerifyDraft(logits, 1, {.temperature = 0}, {}, scratch);
  auto no = ex::VerifyDraft(logits, 2, {.temperature = 0}, {}, scratch);
  ASSERT_TRUE(yes && no);
  EXPECT_TRUE(yes->accepted);
  EXPECT_EQ(yes->token, 1);
  EXPECT_FALSE(no->accepted);
  EXPECT_EQ(no->token, 1);
  // A draft top-k filters out has probability 0: always rejected, and the
  // replacement is from what top-k keeps.
  for (std::uint64_t s = 0; s < 1000; ++s) {
    auto v =
        ex::VerifyDraft(logits, 0, {.top_k = 2}, {.seed = s, .stream = 0, .position = 0}, scratch);
    ASSERT_TRUE(v.has_value());
    EXPECT_FALSE(v->accepted);
    EXPECT_NE(v->token, 0);
  }
  // A draft holding all the weight is always accepted.
  auto only =
      ex::VerifyDraft(logits, 1, {.top_k = 1}, {.seed = 5, .stream = 0, .position = 0}, scratch);
  ASSERT_TRUE(only.has_value());
  EXPECT_TRUE(only->accepted);
  EXPECT_EQ(Failed(ex::VerifyDraft(logits, 1, {.top_p = 0}, {}, scratch)),
            ex::SamplingError::kInvalidParams);
}

TEST(SamplingPitKs, SevenFilterCombinationsPassUniformity) {
  std::vector<ex::SamplingCandidate> scratch;
  std::vector<float> logits(50);
  for (std::size_t i = 0; i < logits.size(); ++i) {
    logits[i] = static_cast<float>(i) * 0.12F;
  }
  constexpr std::size_t kDraws = 2000;
  const std::array<ex::SamplingParams, 7> combos = {
      ex::SamplingParams{.temperature = 0.8F},
      ex::SamplingParams{.temperature = 0.8F, .top_k = 15},
      ex::SamplingParams{.temperature = 0.8F, .top_p = 0.8F},
      ex::SamplingParams{.temperature = 0.8F, .min_p = 0.05F},
      ex::SamplingParams{.temperature = 0.8F, .top_k = 20, .top_p = 0.8F},
      ex::SamplingParams{.temperature = 0.8F, .top_k = 20, .min_p = 0.05F},
      ex::SamplingParams{.temperature = 0.8F, .top_k = 20, .top_p = 0.8F, .min_p = 0.05F},
  };
  for (std::size_t c = 0; c < combos.size(); ++c) {
    const auto& p = combos[c];
    std::vector<double> pit_values;
    pit_values.reserve(kDraws);
    for (std::size_t s = 0; s < kDraws; ++s) {
      const ex::SamplingKey key{.seed = 42 + c, .stream = 1, .position = s};
      const auto token = ex::Sample(logits, p, key, scratch);
      ASSERT_TRUE(token.has_value()) << "combo " << c << " step " << s;
      const auto pit = ex::RandomizedPit(logits, *token, p, key, scratch);
      ASSERT_TRUE(pit.has_value()) << "combo " << c << " step " << s;
      pit_values.push_back(*pit);
    }
    const auto report = ex::EvaluatePitUniformity(pit_values, 0, 1e-4);
    EXPECT_EQ(report.out_of_support, 0U);
    EXPECT_TRUE(report.passed) << "combo " << c << " KS: " << report.ks_statistic
                               << " bound: " << report.bound;
  }
}

TEST(SamplingPitKs, SpeculativeVerifyDraftUniformity) {
  std::vector<ex::SamplingCandidate> scratch;
  std::vector<float> logits(40);
  for (std::size_t i = 0; i < logits.size(); ++i) {
    logits[i] = static_cast<float>(i) * 0.15F;
  }
  constexpr std::size_t kDraws = 2000;
  const ex::SamplingParams p{.temperature = 0.85F, .top_k = 25, .top_p = 0.9F};

  // Draft 39 is the most likely token; draft 10 is an unlikely token.
  for (const std::int32_t draft : {39, 10}) {
    std::vector<double> pit_values;
    pit_values.reserve(kDraws);
    for (std::size_t s = 0; s < kDraws; ++s) {
      const ex::SamplingKey key{
          .seed = 1234, .stream = static_cast<std::uint64_t>(draft), .position = s};
      const auto verdict = ex::VerifyDraft(logits, draft, p, key, scratch);
      ASSERT_TRUE(verdict.has_value());
      const auto pit = ex::RandomizedPit(logits, verdict->token, p, key, scratch);
      ASSERT_TRUE(pit.has_value());
      pit_values.push_back(*pit);
    }
    const auto report = ex::EvaluatePitUniformity(pit_values, 0, 1e-4);
    EXPECT_EQ(report.out_of_support, 0U);
    EXPECT_TRUE(report.passed) << "draft " << draft << " KS: " << report.ks_statistic
                               << " bound: " << report.bound;
  }
}

TEST(SamplingPitKs, LiveAutoregressiveRolloutUniformity) {
  std::vector<ex::SamplingCandidate> scratch;
  constexpr std::size_t kDraws = 2000;
  std::vector<double> pit_values;
  pit_values.reserve(kDraws);
  std::int32_t prev_token = 0;
  std::vector<float> step_logits(40);
  const ex::SamplingParams p{.temperature = 0.75F, .top_p = 0.9F};

  for (std::size_t t = 0; t < kDraws; ++t) {
    for (std::size_t i = 0; i < step_logits.size(); ++i) {
      step_logits[i] =
          std::sin(static_cast<float>(t) + static_cast<float>(i) + static_cast<float>(prev_token)) *
          2.0F;
    }
    const ex::SamplingKey key{.seed = 999, .stream = 0, .position = t};
    const auto token = ex::Sample(step_logits, p, key, scratch);
    ASSERT_TRUE(token.has_value());
    const auto pit = ex::RandomizedPit(step_logits, *token, p, key, scratch);
    ASSERT_TRUE(pit.has_value());
    pit_values.push_back(*pit);
    prev_token = *token;
  }
  const auto report = ex::EvaluatePitUniformity(pit_values, 0, 1e-4);
  EXPECT_EQ(report.out_of_support, 0U);
  EXPECT_TRUE(report.passed) << "Rollout KS: " << report.ks_statistic << " bound: " << report.bound;
}

TEST(SamplingPitKs, NegativeControlsFailUniformityOrReportInvalid) {
  std::vector<ex::SamplingCandidate> scratch;
  std::vector<float> logits(50);
  for (std::size_t i = 0; i < logits.size(); ++i) {
    logits[i] = static_cast<float>(i) * 0.15F;
  }
  // Negative control 1: Tokens sampled at T = 1.25 evaluated against T = 1.0.
  constexpr std::size_t kDraws = 2000;
  std::vector<double> pit_values;
  pit_values.reserve(kDraws);
  for (std::size_t s = 0; s < kDraws; ++s) {
    const ex::SamplingKey key{.seed = 777, .stream = 0, .position = s};
    const auto token = ex::Sample(logits, {.temperature = 1.25F}, key, scratch);
    ASSERT_TRUE(token.has_value());
    const auto pit = ex::RandomizedPit(logits, *token, {.temperature = 1.0F}, key, scratch);
    ASSERT_TRUE(pit.has_value());
    pit_values.push_back(*pit);
  }
  const auto report = ex::EvaluatePitUniformity(pit_values, 0, 1e-4);
  EXPECT_FALSE(report.passed) << "Perturbed temperature must fail PIT/KS test: KS = "
                              << report.ks_statistic << " bound = " << report.bound;

  // Negative control 2: Out of support token returns kInvalidParams.
  // With top_k = 2, only tokens 49 and 48 are kept. Token 0 is outside support.
  const auto out_token =
      ex::RandomizedPit(logits, 0, {.temperature = 1.0F, .top_k = 2}, {}, scratch);
  EXPECT_EQ(Failed(out_token), ex::SamplingError::kInvalidParams);

  // Negative control 3: Temperature 0 greedily chooses 49. Token 48 is invalid.
  const auto greedy_invalid = ex::RandomizedPit(logits, 48, {.temperature = 0.0F}, {}, scratch);
  EXPECT_EQ(Failed(greedy_invalid), ex::SamplingError::kInvalidParams);
}

TEST(TripwireMetrics, IdenticalRowsYieldZeroKlAndFullOverlap) {
  const std::vector<float> row = {1.0F, 5.0F, 3.0F, -1.0F, 2.5F, 0.0F,
                                  4.0F, 1.5F, 2.0F, 3.5F,  0.5F};
  auto metrics = CompareLogitRow(row, row);
  ASSERT_TRUE(metrics.has_value());
  EXPECT_DOUBLE_EQ(metrics->kl_divergence, 0.0);
  EXPECT_DOUBLE_EQ(metrics->top10_overlap, 1.0);
  EXPECT_TRUE(metrics->top1_agreed);
  EXPECT_EQ(metrics->ref_top1, 1);
  EXPECT_EQ(metrics->cand_top1, 1);
  EXPECT_NEAR(metrics->ref_top1_margin, 1.0, 1e-5);  // 5.0 - 4.0

  const std::vector<RowTripwireMetrics> rows = {*metrics, *metrics, *metrics};
  auto summary = SummarizeTripwireRows(rows, 0.0);
  ASSERT_TRUE(summary.has_value());
  EXPECT_EQ(summary->rows, 3U);
  EXPECT_DOUBLE_EQ(summary->mean_kl, 0.0);
  EXPECT_DOUBLE_EQ(summary->max_kl, 0.0);
  EXPECT_DOUBLE_EQ(summary->mean_top10_overlap, 1.0);
  EXPECT_DOUBLE_EQ(summary->min_top10_overlap, 1.0);
  EXPECT_EQ(summary->total_top1_flips, 0U);
  EXPECT_EQ(summary->benign_top1_flips, 0U);
  EXPECT_EQ(summary->non_benign_top1_flips, 0U);

  TripwireBounds bounds;
  EXPECT_TRUE(summary->passed(bounds));
}

TEST(TripwireMetrics, BenignVsNonBenignTop1Flips) {
  // Near-tie flip: ref = [5.0, 4.99, 1.0], cand = [4.99, 5.0, 1.0]
  const std::vector<float> ref_near = {5.0F, 4.99F, 1.0F};
  const std::vector<float> cand_near = {4.99F, 5.0F, 1.0F};
  auto near_metrics = CompareLogitRow(ref_near, cand_near);
  ASSERT_TRUE(near_metrics.has_value());
  EXPECT_FALSE(near_metrics->top1_agreed);
  EXPECT_NEAR(near_metrics->ref_top1_margin, 0.01, 1e-4);

  // With benign margin 0.05, the near-tie flip is benign.
  const std::vector<RowTripwireMetrics> near_rows = {*near_metrics};
  auto benign_summary = SummarizeTripwireRows(near_rows, 0.05);
  ASSERT_TRUE(benign_summary.has_value());
  EXPECT_EQ(benign_summary->total_top1_flips, 1U);
  EXPECT_EQ(benign_summary->benign_top1_flips, 1U);
  EXPECT_EQ(benign_summary->non_benign_top1_flips, 0U);

  TripwireBounds bounds;
  bounds.max_non_benign_flips = 0;
  bounds.max_mean_kl = 1.0;
  bounds.max_row_kl = 1.0;
  EXPECT_TRUE(benign_summary->passed(bounds));

  // Big flip: ref = [5.0, 1.0, 0.0], cand = [1.0, 5.0, 0.0]
  const std::vector<float> ref_far = {5.0F, 1.0F, 0.0F};
  const std::vector<float> cand_far = {1.0F, 5.0F, 0.0F};
  auto far_metrics = CompareLogitRow(ref_far, cand_far);
  ASSERT_TRUE(far_metrics.has_value());
  EXPECT_FALSE(far_metrics->top1_agreed);
  EXPECT_NEAR(far_metrics->ref_top1_margin, 4.0, 1e-4);

  const std::vector<RowTripwireMetrics> far_rows = {*far_metrics};
  auto non_benign_summary = SummarizeTripwireRows(far_rows, 0.05);
  ASSERT_TRUE(non_benign_summary.has_value());
  EXPECT_EQ(non_benign_summary->total_top1_flips, 1U);
  EXPECT_EQ(non_benign_summary->benign_top1_flips, 0U);
  EXPECT_EQ(non_benign_summary->non_benign_top1_flips, 1U);
  EXPECT_FALSE(non_benign_summary->passed(bounds));
}

TEST(TripwireMetrics, DeriveThreeWayBoundsFromReferenceSummary) {
  SequenceTripwireSummary noise_floor;
  noise_floor.rows = 100;
  noise_floor.mean_kl = 0.0002;
  noise_floor.max_kl = 0.001;
  noise_floor.mean_top10_overlap = 0.99;
  noise_floor.max_flipped_ref_margin = 0.02;

  const auto bounds = DeriveThreeWayBounds(noise_floor, 2.0);
  EXPECT_GE(bounds.max_mean_kl, noise_floor.mean_kl * 2.0);
  EXPECT_GE(bounds.max_row_kl, noise_floor.max_kl * 2.0);
  EXPECT_GE(bounds.benign_top1_margin, noise_floor.max_flipped_ref_margin * 2.0);
  EXPECT_LE(bounds.min_mean_top10_overlap, noise_floor.mean_top10_overlap);
  EXPECT_EQ(bounds.max_non_benign_flips, 0U);
}

TEST(SampledSpeculation, SampledSpeculationMatchesTargetDistribution) {
  std::vector<ex::SamplingCandidate> scratch;
  const std::vector<float> target_logits = {2.5F, 1.8F, 0.5F, -0.2F, 1.2F, -1.0F, 0.0F, 0.8F};

  // Case A: Peaked drafter different from target p.
  const std::vector<float> peaked_logits = {-1.0F, 4.0F, -2.0F, -2.0F, -1.0F, -3.0F, -2.0F, -1.0F};
  // Case B: Uniform drafter.
  const std::vector<float> uniform_logits = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  // Case C: Identical drafter (q = p).
  const std::vector<float>& identical_logits = target_logits;

  constexpr std::size_t kDraws = 4096;

  // Exact target probabilities for standard temperature 1.0 (Cases A, B, C).
  std::vector<double> p_exact(target_logits.size(), 0.0);
  double sum_exp = 0.0;
  for (std::size_t i = 0; i < target_logits.size(); ++i) {
    p_exact[i] = std::exp(static_cast<double>(target_logits[i]));
    sum_exp += p_exact[i];
  }
  for (double& v : p_exact) {
    v /= sum_exp;
  }

  const struct DrafterCase {
    const char* name;
    const std::vector<float>& logits;
    bool expect_100pct_accepted;
  } cases[] = {
      {"peaked", peaked_logits, false},
      {"uniform", uniform_logits, false},
      {"identical", identical_logits, true},
  };

  for (const auto& tc : cases) {
    std::vector<double> pit_values;
    pit_values.reserve(kDraws);
    std::vector<std::size_t> counts(target_logits.size(), 0);
    std::size_t accepted_count = 0;

    for (std::size_t s = 0; s < kDraws; ++s) {
      const ex::SamplingKey key{.seed = 2026, .stream = 17, .position = s};
      const auto draft = ex::SampleDraft(tc.logits, {}, key, scratch);
      ASSERT_TRUE(draft.has_value());
      const auto verdict =
          ex::VerifySampledDraft(target_logits, tc.logits, *draft, {}, key, scratch);
      ASSERT_TRUE(verdict.has_value());
      if (verdict->accepted) {
        ++accepted_count;
      }
      ASSERT_GE(verdict->token, 0);
      ASSERT_LT(static_cast<std::size_t>(verdict->token), target_logits.size());
      counts[static_cast<std::size_t>(verdict->token)]++;

      const auto pit = ex::RandomizedPit(target_logits, verdict->token, {}, key, scratch);
      ASSERT_TRUE(pit.has_value());
      pit_values.push_back(*pit);
    }

    if (tc.expect_100pct_accepted) {
      EXPECT_EQ(accepted_count, kDraws) << tc.name;
    } else {
      EXPECT_GT(accepted_count, 0U) << tc.name;
      EXPECT_LT(accepted_count, kDraws) << tc.name;
    }

    // Total variation distance <= 0.025.
    double tv_distance = 0.0;
    for (std::size_t i = 0; i < target_logits.size(); ++i) {
      const double emp = static_cast<double>(counts[i]) / static_cast<double>(kDraws);
      tv_distance += 0.5 * std::abs(emp - p_exact[i]);
    }
    EXPECT_LT(tv_distance, 0.025) << tc.name << " TV: " << tv_distance;

    const auto pit_report = ex::EvaluatePitUniformity(pit_values, 0, 1e-4);
    EXPECT_EQ(pit_report.out_of_support, 0U) << tc.name;
    EXPECT_TRUE(pit_report.passed)
        << tc.name << " KS: " << pit_report.ks_statistic << " bound: " << pit_report.bound;
  }

  // Case D: Truncated parameters top_k = 4, top_p = 0.85, min_p = 0.05, temperature = 0.8.
  const ex::SamplingParams truncated_params{
      .temperature = 0.8F, .top_k = 4, .top_p = 0.85F, .min_p = 0.05F};
  {
    std::vector<double> pit_values;
    pit_values.reserve(kDraws);
    std::vector<std::size_t> counts(target_logits.size(), 0);

    for (std::size_t s = 0; s < kDraws; ++s) {
      const ex::SamplingKey key{.seed = 3044, .stream = 99, .position = s};
      const auto draft = ex::SampleDraft(peaked_logits, truncated_params, key, scratch);
      ASSERT_TRUE(draft.has_value());
      const auto verdict = ex::VerifySampledDraft(target_logits, peaked_logits, *draft,
                                                  truncated_params, key, scratch);
      ASSERT_TRUE(verdict.has_value());
      counts[static_cast<std::size_t>(verdict->token)]++;

      const auto pit =
          ex::RandomizedPit(target_logits, verdict->token, truncated_params, key, scratch);
      ASSERT_TRUE(pit.has_value());
      pit_values.push_back(*pit);
    }

    // Only tokens 0, 1, 4 are in the kept nucleus of target_logits.
    EXPECT_EQ(counts[2], 0U);
    EXPECT_EQ(counts[3], 0U);
    EXPECT_EQ(counts[5], 0U);
    EXPECT_EQ(counts[6], 0U);
    EXPECT_EQ(counts[7], 0U);

    // Exact weights for {0, 1, 4} under temperature 0.8:
    const double w0 = 1.0;
    const double w1 = std::exp(static_cast<double>(1.8F - 2.5F) / 0.8);
    const double w4 = std::exp(static_cast<double>(1.2F - 2.5F) / 0.8);
    const double w_tot = w0 + w1 + w4;
    const double p0 = w0 / w_tot;
    const double p1 = w1 / w_tot;
    const double p4 = w4 / w_tot;

    double tv = 0.5 * (std::abs(static_cast<double>(counts[0]) / kDraws - p0) +
                       std::abs(static_cast<double>(counts[1]) / kDraws - p1) +
                       std::abs(static_cast<double>(counts[4]) / kDraws - p4));
    EXPECT_LT(tv, 0.025) << "Truncated TV: " << tv;

    const auto pit_report = ex::EvaluatePitUniformity(pit_values, 0, 1e-4);
    EXPECT_EQ(pit_report.out_of_support, 0U);
    EXPECT_TRUE(pit_report.passed)
        << "Truncated KS: " << pit_report.ks_statistic << " bound: " << pit_report.bound;
  }
}

TEST(SampledSpeculation, VerifySampledDraftForcedOneTokenConstraint) {
  std::vector<ex::SamplingCandidate> scratch;
  const std::vector<float> target_logits = {1.0F, 4.0F, 2.0F, -0.5F};  // argmax is 1
  const std::vector<float> draft_logits = {0.0F, 0.0F, 3.0F, 0.0F};    // drafter prefers 2

  // 1. top_k = 1 forces token 1.
  const ex::SamplingParams greedy_params{.top_k = 1};
  const ex::SamplingKey key{.seed = 42, .stream = 1, .position = 0};

  // If draft is token 1, accepted.
  auto v_acc = ex::VerifySampledDraft(target_logits, draft_logits, 1, greedy_params, key, scratch);
  ASSERT_TRUE(v_acc.has_value());
  EXPECT_TRUE(v_acc->accepted);
  EXPECT_EQ(v_acc->token, 1);

  // If draft is token 2, rejected and replaced with forced token 1.
  auto v_rej = ex::VerifySampledDraft(target_logits, draft_logits, 2, greedy_params, key, scratch);
  ASSERT_TRUE(v_rej.has_value());
  EXPECT_FALSE(v_rej->accepted);
  EXPECT_EQ(v_rej->token, 1);

  // 2. Single finite logit in target.
  const std::vector<float> single_target = {-INFINITY, -INFINITY, 0.0F, -INFINITY};
  auto s_acc = ex::VerifySampledDraft(single_target, draft_logits, 2, {}, key, scratch);
  ASSERT_TRUE(s_acc.has_value());
  EXPECT_TRUE(s_acc->accepted);
  EXPECT_EQ(s_acc->token, 2);

  auto s_rej = ex::VerifySampledDraft(single_target, draft_logits, 0, {}, key, scratch);
  ASSERT_TRUE(s_rej.has_value());
  EXPECT_FALSE(s_rej->accepted);
  EXPECT_EQ(s_rej->token, 2);

  // 3. Invalid drafter logits caught even in greedy path.
  const std::vector<float> bad_draft = {1.0F, NAN, 0.0F, 0.0F};
  EXPECT_EQ(
      Failed(ex::VerifySampledDraft(target_logits, bad_draft, 1, greedy_params, key, scratch)),
      ex::SamplingError::kInvalidLogits);
}

TEST(SampledSpeculation, OctavePrefilterMatchesFullScanDistribution) {
  // Reference full-scan top-p distribution (same float exp, min-p, and bucket
  // logic as Distribution without the logit-domain octave prefilter).
  auto full_scan_dist = [](std::span<const float> logits, const ex::SamplingParams& p) {
    float max_l = -INFINITY;
    for (const float x : logits) {
      if (x > max_l) max_l = x;
    }
    const double inv = 1.0 / static_cast<double>(p.temperature);
    std::vector<ex::SamplingCandidate> cands;
    cands.reserve(logits.size());
    double total = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
      const float w = std::exp(static_cast<float>((static_cast<double>(logits[i]) - max_l) * inv));
      if (w >= p.min_p && w > 0.0F) {
        cands.push_back({static_cast<double>(w), static_cast<std::int32_t>(i)});
        total += w;
      }
    }
    std::ranges::sort(cands, [](const ex::SamplingCandidate& a, const ex::SamplingCandidate& b) {
      return a.value > b.value || (a.value == b.value && a.id < b.id);
    });
    const double target = static_cast<double>(p.top_p) * total;
    double cum = 0.0;
    std::vector<ex::SamplingCandidate> out;
    for (const auto& c : cands) {
      out.push_back(c);
      cum += c.value;
      if (cum >= target) break;
    }
    for (auto& c : out) c.value /= cum;
    std::ranges::sort(out, [](const ex::SamplingCandidate& a, const ex::SamplingCandidate& b) {
      return a.id < b.id;
    });
    return out;
  };

  constexpr std::size_t kVocab = 65536;
  std::vector<float> peaked(kVocab, -25.0F);
  for (std::size_t i = 0; i < 64; ++i) {
    peaked[(i * 997U + 13U) % kVocab] = 10.0F - static_cast<float>(i) * 0.25F;
  }
  peaked[17] = 10.0F;       // tie with highest logit
  peaked[100] = -INFINITY;  // legal padding

  // Near-uniform logits where the prefilter must gracefully fall back to full scan.
  std::vector<float> flat(kVocab, 0.0F);
  for (std::size_t i = 0; i < kVocab; ++i) {
    flat[i] = -0.1F * static_cast<float>(i % 7U);
  }

  // Boundary case where omitted tail mass is non-negligible vs nucleus gap.
  std::vector<float> razor(kVocab, -10.0F);
  razor[0] = 2.0F;
  razor[1] = 2.0F - static_cast<float>(std::log(1.0 / 0.12));

  // Accumulation-rounding boundary: 4 tied max logits + 3 tiny tail logits
  // where `0.5 * 4.0 == 2.0` exactly without tail mass, but full scan sees
  // `target > 2.0` and keeps a 3rd token.
  const std::vector<float> tie_rounding{0.0F, -36.6F, -36.6F, -36.6F, 0.0F, 0.0F, 0.0F};

  std::vector<ex::SamplingCandidate> scratch;
  std::vector<ex::SamplingCandidate> kept_q;
  const ex::SamplingKey key{.seed = 1234, .stream = 5, .position = 7};
  const ex::SamplingParams configs[] = {
      {.temperature = 1.0F, .top_k = 0, .top_p = 0.9F, .min_p = 0.0F},
      {.temperature = 0.7F, .top_k = 0, .top_p = 0.95F, .min_p = 0.0F},
      {.temperature = 1.3F, .top_k = 0, .top_p = 0.85F, .min_p = 0.05F},
      {.temperature = 1.0F, .top_k = 0, .top_p = 0.5F, .min_p = 0.0F},
  };
  for (const auto& logits : {peaked, flat, razor, tie_rounding}) {
    for (const auto& p : configs) {
      const auto ref = full_scan_dist(logits, p);
      const auto tok = ex::SampleDraft(logits, p, key, scratch, kept_q);
      ASSERT_TRUE(tok.has_value());
      ASSERT_EQ(kept_q.size(), ref.size());
      double sum = 0.0;
      for (std::size_t i = 0; i < ref.size(); ++i) {
        EXPECT_EQ(kept_q[i].id, ref[i].id);
        EXPECT_NEAR(kept_q[i].value, ref[i].value, 1e-12);
        sum += kept_q[i].value;
      }
      EXPECT_NEAR(sum, 1.0, 1e-10);
      const auto tok_plain = ex::SampleDraft(logits, p, key, scratch);
      ASSERT_TRUE(tok_plain.has_value());
      EXPECT_EQ(*tok, *tok_plain);
    }
  }
}

TEST(SampledSpeculation, CachedKeptQMatchesUncachedVerifySampledDraft) {
  constexpr std::size_t kVocab = 4096;
  std::vector<float> target(kVocab, -20.0F);
  std::vector<float> draft(kVocab, -20.0F);
  for (std::size_t i = 0; i < 32; ++i) {
    target[i * 101U] = 6.0F - static_cast<float>(i) * 0.3F;
    draft[i * 101U] = 5.5F - static_cast<float>(i) * 0.28F;
  }
  draft[5] = 6.2F;   // extra draft peak outside target's top logits
  target[7] = 5.9F;  // extra target peak outside draft's top logits
  draft[1000] = -INFINITY;

  std::vector<ex::SamplingCandidate> scratch;
  std::vector<ex::SamplingCandidate> q_scratch;
  std::vector<ex::SamplingCandidate> kept_q;
  const ex::SamplingParams configs[] = {
      {.temperature = 1.0F, .top_k = 0, .top_p = 1.0F, .min_p = 0.0F},
      {.temperature = 0.8F, .top_k = 0, .top_p = 0.9F, .min_p = 0.0F},
      {.temperature = 0.9F, .top_k = 16, .top_p = 0.85F, .min_p = 0.02F},
      {.temperature = 0.0F, .top_k = 0, .top_p = 1.0F, .min_p = 0.0F},
      {.temperature = 1.0F, .top_k = 1, .top_p = 1.0F, .min_p = 0.0F},
  };
  for (const auto& p : configs) {
    for (std::uint64_t pos = 0; pos < 64; ++pos) {
      const ex::SamplingKey key{.seed = 9001, .stream = 42, .position = pos};
      const auto d_cached = ex::SampleDraft(draft, p, key, scratch, kept_q);
      const auto d_uncached = ex::SampleDraft(draft, p, key, scratch);
      ASSERT_TRUE(d_cached.has_value());
      ASSERT_TRUE(d_uncached.has_value());
      EXPECT_EQ(*d_cached, *d_uncached);
      const auto v_uncached =
          ex::VerifySampledDraft(target, draft, *d_cached, p, key, scratch, q_scratch);
      ASSERT_TRUE(v_uncached.has_value());
      if (p.temperature == 0.0F || p.top_k == 1U) {
        EXPECT_TRUE(kept_q.empty());
        const auto v_greedy = ex::VerifySampledDraft(target, kept_q, *d_cached, p, key, scratch);
        ASSERT_TRUE(v_greedy.has_value());
        EXPECT_EQ(v_greedy->accepted, v_uncached->accepted);
        EXPECT_EQ(v_greedy->token, v_uncached->token);
      } else {
        ASSERT_FALSE(kept_q.empty());
        const auto v_cached = ex::VerifySampledDraft(target, kept_q, *d_cached, p, key, scratch);
        ASSERT_TRUE(v_cached.has_value());
        EXPECT_EQ(v_cached->accepted, v_uncached->accepted);
        EXPECT_EQ(v_cached->token, v_uncached->token);
      }
    }
  }
}

TEST(AcceptanceProfile, ExpectedTokensAndSerialization) {
  ex::AcceptanceProfile profile;
  EXPECT_EQ(profile.Steps(ex::ProposalSource::kLearnedDrafter), 0U);
  EXPECT_EQ(profile.Steps(ex::ProposalSource::kHistoryCopy), 0U);
  EXPECT_EQ(profile.Steps(ex::ProposalSource::kCrossHistory), 0U);

  // Default conditional is 0.5 for all depths 1..7.
  for (std::size_t d = 1; d <= ex::AcceptanceProfile::kMaxDepth; ++d) {
    EXPECT_DOUBLE_EQ(profile.Conditional(ex::ProposalSource::kLearnedDrafter, d), 0.5);
    EXPECT_DOUBLE_EQ(profile.Conditional(ex::ProposalSource::kHistoryCopy, d), 0.5);
    EXPECT_DOUBLE_EQ(profile.Conditional(ex::ProposalSource::kCrossHistory, d), 0.5);
  }

  // Expected tokens at width W: 1 + sum_{d=1}^W (0.5)^d.
  EXPECT_DOUBLE_EQ(profile.ExpectedTokens(ex::ProposalSource::kLearnedDrafter, 0), 1.0);
  EXPECT_DOUBLE_EQ(profile.ExpectedTokens(ex::ProposalSource::kLearnedDrafter, 1), 1.5);
  EXPECT_DOUBLE_EQ(profile.ExpectedTokens(ex::ProposalSource::kLearnedDrafter, 2), 1.75);
  EXPECT_DOUBLE_EQ(profile.ExpectedTokens(ex::ProposalSource::kLearnedDrafter, 3), 1.875);

  // RecommendWidth with min_marginal_gain 0.25:
  // W=1: 0.5 >= 0.25 -> 1
  // W=2: 0.25 >= 0.25 -> 2
  // W=3: 0.125 < 0.25 -> stops, returns 2.
  EXPECT_EQ(profile.RecommendWidth(ex::ProposalSource::kLearnedDrafter, 5, 0.25), 2U);
  EXPECT_EQ(profile.RecommendWidth(ex::ProposalSource::kLearnedDrafter, 1, 0.25), 1U);
  EXPECT_EQ(profile.RecommendWidth(ex::ProposalSource::kLearnedDrafter, 0, 0.25), 0U);

  // Observe causal depth updates: proposed=3, accepted=1.
  // Depth 1 (reached & accepted): outcome = 1.0.
  // Depth 2 (reached & rejected): outcome = 0.0.
  // Depth 3 (not reached): untouched!
  profile.Observe(ex::ProposalSource::kLearnedDrafter, 3, 1);
  EXPECT_EQ(profile.Steps(ex::ProposalSource::kLearnedDrafter), 1U);
  EXPECT_EQ(profile.Steps(ex::ProposalSource::kHistoryCopy), 0U);

  const double d1 = profile.Conditional(ex::ProposalSource::kLearnedDrafter, 1);
  const double d2 = profile.Conditional(ex::ProposalSource::kLearnedDrafter, 2);
  const double d3 = profile.Conditional(ex::ProposalSource::kLearnedDrafter, 3);
  // The prior weighs as one observation (a running mean until the memory).
  EXPECT_NEAR(d1, 0.5 + (1.0 - 0.5) / 2.0, 1e-9);
  EXPECT_NEAR(d2, 0.5 + (0.0 - 0.5) / 2.0, 1e-9);
  EXPECT_EQ(profile.Seen(ex::ProposalSource::kLearnedDrafter, 1), 1U);
  EXPECT_EQ(profile.Seen(ex::ProposalSource::kLearnedDrafter, 3), 0U);
  EXPECT_DOUBLE_EQ(d3, 0.5);

  // HistoryCopy and CrossHistory sources remain at prior.
  EXPECT_DOUBLE_EQ(profile.Conditional(ex::ProposalSource::kHistoryCopy, 1), 0.5);
  EXPECT_DOUBLE_EQ(profile.Conditional(ex::ProposalSource::kCrossHistory, 1), 0.5);

  profile.Observe(ex::ProposalSource::kCrossHistory, 2, 2);
  EXPECT_EQ(profile.Steps(ex::ProposalSource::kCrossHistory), 1U);
  EXPECT_NEAR(profile.Conditional(ex::ProposalSource::kCrossHistory, 1), 0.75, 1e-9);
  EXPECT_NEAR(profile.Conditional(ex::ProposalSource::kCrossHistory, 2), 0.75, 1e-9);
  EXPECT_DOUBLE_EQ(profile.Conditional(ex::ProposalSource::kHistoryCopy, 1), 0.5);

  // Save / Load round trip.
  const auto saved = profile.Save();
  ex::AcceptanceProfile loaded;
  EXPECT_TRUE(loaded.Load(saved));
  EXPECT_EQ(loaded.Steps(ex::ProposalSource::kLearnedDrafter), 1U);
  EXPECT_DOUBLE_EQ(loaded.Conditional(ex::ProposalSource::kLearnedDrafter, 1), d1);
  EXPECT_DOUBLE_EQ(loaded.Conditional(ex::ProposalSource::kLearnedDrafter, 2), d2);
  EXPECT_DOUBLE_EQ(loaded.Conditional(ex::ProposalSource::kLearnedDrafter, 3), d3);

  // Load rejects corrupted state (out-of-bounds probabilities or NaN).
  auto bad_state = saved;
  bad_state.conditional[0][0] = 1.5;
  EXPECT_FALSE(loaded.Load(bad_state));
  bad_state.conditional[0][0] = -0.1;
  EXPECT_FALSE(loaded.Load(bad_state));
  bad_state.conditional[0][0] = NAN;
  EXPECT_FALSE(loaded.Load(bad_state));
  bad_state = saved;
  bad_state.seen[0][0] = 129;  // past the memory
  EXPECT_FALSE(loaded.Load(bad_state));
}

TEST(AcceptanceProfile, CausalConfidenceAdmissionIsIndependentOfFutureDrafts) {
  const std::vector<float> conf_a = {0.9F, 0.85F, 0.2F, 0.99F};
  const std::vector<float> conf_b = {0.9F, 0.85F, 0.2F, 0.01F};
  const std::vector<float> conf_c = {0.9F, 0.85F, 0.2F, NAN};

  // With min_step_confidence = 0.5, step 2 (0.2) fails.
  // The admission of positions 0 and 1 must be strictly independent of position 3.
  EXPECT_EQ(ex::AdmitCausalConfidence(conf_a, 0.5F, 0.3F), 2U);
  EXPECT_EQ(ex::AdmitCausalConfidence(conf_b, 0.5F, 0.3F), 2U);
  EXPECT_EQ(ex::AdmitCausalConfidence(conf_c, 0.5F, 0.3F), 2U);

  // Test cumulative confidence threshold:
  // Step 0: 0.8, cum = 0.8
  // Step 1: 0.8, cum = 0.64
  // Step 2: 0.8, cum = 0.512
  // Step 3: 0.8, cum = 0.4096 (< 0.5)
  const std::vector<float> conf_geom = {0.8F, 0.8F, 0.8F, 0.8F};
  EXPECT_EQ(ex::AdmitCausalConfidence(conf_geom, 0.1F, 0.5F), 3U);
  EXPECT_EQ(ex::AdmitCausalConfidence(conf_geom, 0.1F, 0.7F), 1U);
}

TEST(HistoryDrafts, ConsensusKeepsUniqueMatchAndProposalMetadata) {
  const std::vector<std::int32_t> history = {1, 2, 3, 4, 8, 9, 0, 1, 2, 3, 4};
  const auto proposals = ex::ProposeHistoryCopyDrafts(history, 2, 4096, 4, 4);
  ASSERT_EQ(proposals.size(), 2U);
  EXPECT_EQ(proposals[0].token, 8);
  EXPECT_EQ(proposals[1].token, 9);
  for (const auto& proposal : proposals) {
    EXPECT_EQ(proposal.source, ex::ProposalSource::kHistoryCopy);
    EXPECT_FLOAT_EQ(proposal.confidence, 1.0F);
  }
}

TEST(HistoryDrafts, ConsensusKeepsSeveralAgreeingContinuations) {
  const std::vector<std::int32_t> history = {1, 2, 3, 4, 8, 9, 0, 1, 2, 3, 4, 8, 9,
                                             0, 1, 2, 3, 4, 8, 9, 0, 1, 2, 3, 4};
  const auto proposals = ex::ProposeHistoryCopyDrafts(history, 2, 4096, 4, 4);
  ASSERT_EQ(proposals.size(), 2U);
  EXPECT_EQ(proposals[0].token, 8);
  EXPECT_EQ(proposals[1].token, 9);
}

TEST(HistoryDrafts, ConsensusTruncatesAtFirstContinuationDisagreement) {
  const std::vector<std::int32_t> history = {1, 2, 3, 4, 8, 9, 0, 1, 2, 3, 4, 8, 6, 0, 1, 2, 3, 4};
  const auto proposals = ex::ProposeHistoryCopyDrafts(history, 2, 4096, 4, 4);
  ASSERT_EQ(proposals.size(), 1U);
  EXPECT_EQ(proposals[0].token, 8);
  const auto one = ex::ProposeHistoryCopyDrafts(history, 1, 4096, 4, 4);
  ASSERT_EQ(one.size(), 1U);
  EXPECT_EQ(one[0].token, proposals[0].token);
}

TEST(HistoryDrafts, AmbiguousLongestMatchDoesNotUseShorterRecentContinuation) {
  // The longest matches continue with 7 and 8. A newer short-only match continues 9.
  // Ambiguity at the longest length must refuse, not select that shorter source.
  const std::vector<std::int32_t> history = {1, 2, 3, 4, 8, 0, 1, 2, 3, 4, 7,
                                             0, 2, 3, 4, 9, 0, 1, 2, 3, 4};
  EXPECT_TRUE(ex::ProposeHistoryCopyDrafts(history, 2, 4096, 4, 3).empty());
  EXPECT_TRUE(ex::ProposeHistoryCopyDrafts(history, 1, 4096, 4, 3).empty());
}

TEST(HistoryDrafts, ConsensusExcludesMatchesOutsideWindow) {
  const std::vector<std::int32_t> history = {1, 2, 3, 4, 8, 9, 0, 1, 2, 3, 4, 7, 6, 0, 1, 2, 3, 4};
  EXPECT_TRUE(ex::ProposeHistoryCopyDrafts(history, 2, 4096, 4, 4).empty());
  const auto proposals = ex::ProposeHistoryCopyDrafts(history, 2, 11, 4, 4);
  ASSERT_EQ(proposals.size(), 2U);
  EXPECT_EQ(proposals[0].token, 7);
  EXPECT_EQ(proposals[1].token, 6);
  EXPECT_TRUE(ex::ProposeHistoryCopyDrafts(history, 2, 4, 4, 4).empty());
}

TEST(HistoryDrafts, OverlappingMatchesContinueWithTheirPeriodWithinTheBudget) {
  // The most recent match overlaps the suffix, one token before the end: the
  // run goes on with period 1 (an overlapping copy), up to the budget.
  const std::vector<std::int32_t> history = {5, 5, 5, 5, 5, 5};
  const auto many = ex::ProposeHistoryCopyDrafts(history, 7, 4096, 4, 4);
  const auto one = ex::ProposeHistoryCopyDrafts(history, 1, 4096, 4, 4);
  ASSERT_EQ(many.size(), 7U);
  for (const auto& proposal : many) EXPECT_EQ(proposal.token, 5);
  ASSERT_EQ(one.size(), 1U);
  EXPECT_EQ(one[0].token, 5);
  EXPECT_TRUE(ex::ProposeHistoryCopyDrafts(history, 0, 4096, 4, 4).empty());
  // Period 2 (", NULL, NULL", M6 F49): every earlier match agrees on it.
  const std::vector<std::int32_t> pairs = {9, 3, 4, 3, 4, 3, 4, 3, 4};
  const auto five = ex::ProposeHistoryCopyDrafts(pairs, 5, 4096, 4, 4);
  ASSERT_EQ(five.size(), 5U);
  for (std::size_t k = 0; k < five.size(); ++k) EXPECT_EQ(five[k].token, k % 2 == 0 ? 3 : 4);
  // A period an older match breaks is cut where it breaks: the older run of
  // (3 4) continued (3 8).
  const std::vector<std::int32_t> broken = {3, 4, 3, 4, 3, 8, 1, 3, 4, 3, 4, 3, 4};
  const auto cut = ex::ProposeHistoryCopyDrafts(broken, 5, 4096, 4, 4);
  ASSERT_EQ(cut.size(), 1U);
  EXPECT_EQ(cut[0].token, 3);
  ex::HistoryIndex index;
  index.Sync(broken);
  const auto indexed = index.Propose(broken, 5);
  ASSERT_EQ(indexed.size(), 1U);
  EXPECT_EQ(indexed[0].token, 3);
}

TEST(HistoryDrafts, HistoryCopyDraftsAndAgentTranscriptReplay) {
  // 1. ProposeHistoryCopyDrafts with 4-gram repetition.
  const std::vector<std::int32_t> history = {
      10, 11, 12, 13,
      20, 21, 22, 23,  // earlier occurrence of (10, 11, 12, 13) followed by (20, 21, 22, 23)
      99, 98,          // unrelated tokens
      10, 11, 12, 13,  // current suffix matches the 4-gram
  };

  const auto proposals = ex::ProposeHistoryCopyDrafts(history, 4, 4096);
  ASSERT_EQ(proposals.size(), 4U);
  EXPECT_EQ(proposals[0].token, 20);
  EXPECT_EQ(proposals[1].token, 21);
  EXPECT_EQ(proposals[2].token, 22);
  EXPECT_EQ(proposals[3].token, 23);
  for (const auto& p : proposals) {
    EXPECT_EQ(p.source, ex::ProposalSource::kHistoryCopy);
    EXPECT_FLOAT_EQ(p.confidence, 1.0F);
  }

  // 2. MergeDraftProposals prioritization:
  const std::vector<ex::DraftProposal> learned = {
      {.token = 101, .source = ex::ProposalSource::kLearnedDrafter, .confidence = 0.9F},
  };
  const auto merged_b2 = ex::MergeDraftProposals(learned, proposals, 2);
  ASSERT_EQ(merged_b2.size(), 2U);
  EXPECT_EQ(merged_b2[0].token, 101);
  EXPECT_EQ(merged_b2[0].source, ex::ProposalSource::kLearnedDrafter);
  EXPECT_EQ(merged_b2[1].token, 20);
  EXPECT_EQ(merged_b2[1].source, ex::ProposalSource::kHistoryCopy);

  const auto merged_b4 = ex::MergeDraftProposals(learned, proposals, 4);
  ASSERT_EQ(merged_b4.size(), 4U);
  EXPECT_EQ(merged_b4[0].token, 101);
  EXPECT_EQ(merged_b4[1].token, 20);
  EXPECT_EQ(merged_b4[2].token, 21);
  EXPECT_EQ(merged_b4[3].token, 22);

  // 3. Non-repeating sequence: mean_tokens_per_step == 1.0.
  std::vector<std::int32_t> non_repeating(100);
  for (std::size_t i = 0; i < non_repeating.size(); ++i) {
    non_repeating[i] = static_cast<std::int32_t>(i);
  }
  const auto report_non_rep = ex::EvaluateHistoryCopyTranscript(non_repeating, 10, 4);
  EXPECT_EQ(report_non_rep.steps_with_proposals, 0U);
  EXPECT_EQ(report_non_rep.total_accepted_tokens, 0U);
  EXPECT_EQ(report_non_rep.verification_steps, 90U);
  EXPECT_DOUBLE_EQ(report_non_rep.mean_tokens_per_step, 1.0);

  // 4. Repetitive agent code-edit / tool-call transcript:
  // Simulate an agent transcript where a structured 16-token tool call header repeats.
  std::vector<std::int32_t> agent_transcript;
  const std::vector<std::int32_t> tool_call_block = {
      500, 501, 502, 503, 504, 505, 506, 507, 600, 601, 602, 603, 604, 605, 606, 607,
  };
  // Initial prompt prefix:
  for (std::int32_t tok : tool_call_block) {
    agent_transcript.push_back(tok);
  }
  // Repeat the block 12 times:
  for (int rep = 0; rep < 12; ++rep) {
    for (std::int32_t tok : tool_call_block) {
      agent_transcript.push_back(tok);
    }
  }

  const auto report_agent = ex::EvaluateHistoryCopyTranscript(agent_transcript, 16, 4);
  EXPECT_GT(report_agent.steps_with_proposals, 0U);
  EXPECT_GT(report_agent.total_accepted_tokens, 0U);
  EXPECT_GT(report_agent.mean_tokens_per_step, 2.0);
  EXPECT_GT(report_agent.profile.Steps(ex::ProposalSource::kHistoryCopy), 0U);
}

// HistoryIndex against ProposeHistoryCopyDrafts' scan over the whole history
// (a window that covers it), with every occurrence's agreement (recent
// unbounded), at every position of each sequence, synced incrementally.
void ExpectIndexMatchesScan(const std::vector<std::int32_t>& sequence, std::size_t want) {
  ex::HistoryIndex index;
  const std::span<const std::int32_t> all(sequence);
  for (std::size_t pos = 0; pos <= sequence.size(); ++pos) {
    const auto history = all.first(pos);
    index.Sync(history);
    ASSERT_EQ(index.size(), pos);
    const auto got = index.Propose(history, want, std::numeric_limits<std::size_t>::max());
    const auto expected =
        ex::ProposeHistoryCopyDrafts(history, want, pos + 1, ex::HistoryIndex::kMaxSuffixMatch);
    ASSERT_EQ(got.size(), expected.size()) << "position " << pos;
    for (std::size_t k = 0; k < got.size(); ++k) {
      EXPECT_EQ(got[k].token, expected[k].token) << "position " << pos;
      EXPECT_EQ(got[k].source, ex::ProposalSource::kHistoryCopy);
    }
  }
}

TEST(HistoryIndex, MatchesTheScanOnTheWindowCase) {
  std::mt19937 rng(20261114);
  for (const std::uint32_t alphabet : {2U, 3U, 5U, 40U}) {
    for (int trial = 0; trial < 6; ++trial) {
      // Random tokens with copied spans, as an agent re-emits earlier text.
      std::vector<std::int32_t> sequence;
      while (sequence.size() < 300) {
        if (sequence.size() > 16 && rng() % 3 == 0) {
          const std::size_t from = rng() % (sequence.size() - 8);
          const std::size_t length = 4 + (rng() % 12);
          for (std::size_t k = 0; k < length && from + k < sequence.size(); ++k)
            sequence.push_back(sequence[from + k]);
        } else {
          sequence.push_back(static_cast<std::int32_t>(rng() % alphabet));
        }
      }
      for (const std::size_t want : {std::size_t{1}, std::size_t{8}}) {
        ExpectIndexMatchesScan(sequence, want);
      }
    }
  }
}

TEST(HistoryIndex, KeepsTheScansCases) {
  // ProposeHistoryCopyDrafts' own cases, under the index's default (recent 8).
  const std::vector<std::vector<std::int32_t>> cases = {
      {1, 2, 3, 4, 8, 9, 0, 1, 2, 3, 4},
      {1, 2, 3, 4, 8, 9, 0, 1, 2, 3, 4, 8, 6, 0, 1, 2, 3, 4},
      {1, 2, 3, 4, 8, 0, 1, 2, 3, 4, 7, 0, 2, 3, 4, 9, 0, 1, 2, 3, 4},
      {5, 5, 5, 5, 5, 5},
      {1, 2, 3},
      {1, 2, 3, 4},
  };
  for (const auto& history : cases) {
    ex::HistoryIndex index;
    index.Sync(history);
    for (const std::size_t want :
         {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{7}}) {
      const auto got = index.Propose(history, want);
      const auto expected = ex::ProposeHistoryCopyDrafts(history, want, 4096);
      ASSERT_EQ(got.size(), expected.size());
      for (std::size_t k = 0; k < got.size(); ++k) EXPECT_EQ(got[k].token, expected[k].token);
    }
  }
}

TEST(HistoryIndex, AgreementIsAmongTheEightMostRecentOccurrences) {
  // Unique leading tokens ensure all ten occurrences tie at match_len == 8.
  // The oldest occurrence of (5 6 7 8 1 2 3 4) continues (7, 9); the nine
  // newer continue (8, 9).
  std::vector<std::int32_t> history = {100, 5, 6, 7, 8, 1, 2, 3, 4, 7, 9};
  for (int k = 1; k <= 9; ++k) {
    history.insert(history.end(), {100 + k, 5, 6, 7, 8, 1, 2, 3, 4, 8, 9});
  }
  history.insert(history.end(), {200, 5, 6, 7, 8, 1, 2, 3, 4});
  ex::HistoryIndex index;
  index.Sync(history);
  // Every occurrence: ambiguous. The eight most recent: unanimous.
  EXPECT_TRUE(ex::ProposeHistoryCopyDrafts(history, 2, history.size() + 1,
                                           ex::HistoryIndex::kMaxSuffixMatch)
                  .empty());
  EXPECT_TRUE(index.Propose(history, 2, std::numeric_limits<std::size_t>::max()).empty());
  const auto recent = index.Propose(history, 2);
  ASSERT_EQ(recent.size(), 2U);
  EXPECT_EQ(recent[0].token, 8);
  EXPECT_EQ(recent[1].token, 9);
}

// M6 F49: a run of short period drafts a whole verify's width from the
// request's own history, as the scan does; a chained query (drafted tokens
// the index does not hold) shows no period of the history and stops at its
// end.
TEST(HistoryIndex, ShortPeriodRunDraftsTheWholeWidth) {
  std::vector<std::int32_t> history = {50};
  for (int k = 0; k < 10; ++k) history.insert(history.end(), {60, 61});
  ex::HistoryIndex index;
  index.Sync(history);
  const auto own = index.ProposeMatch(history, 7);
  EXPECT_FALSE(own.ambiguous);
  ASSERT_EQ(own.proposals.size(), 7U);
  for (std::size_t k = 0; k < own.proposals.size(); ++k) {
    EXPECT_EQ(own.proposals[k].token, k % 2 == 0 ? 60 : 61);
  }
  const auto scan = ex::ProposeHistoryCopyDrafts(history, 7, 4096);
  ASSERT_EQ(scan.size(), 7U);
  for (std::size_t k = 0; k < scan.size(); ++k) EXPECT_EQ(scan[k].token, own.proposals[k].token);

  const std::span<const std::int32_t> tail = std::span<const std::int32_t>(history).last(8);
  const auto chained =
      index.ProposeMatch(history, 7, ex::HistoryQueryOptions{.query_suffix = tail});
  ASSERT_EQ(chained.proposals.size(), 2U);
  EXPECT_EQ(chained.proposals[0].token, 60);
  EXPECT_EQ(chained.proposals[1].token, 61);

  // Replayed: a period-2 run verifies a whole width a step, not two tokens.
  std::vector<std::int32_t> transcript = {50, 60, 61, 60, 61, 60, 61};
  for (int k = 0; k < 200; ++k) transcript.insert(transcript.end(), {60, 61});
  const auto replay = ex::EvaluateHistoryCopyTranscript(transcript, 7, 7);
  EXPECT_GT(replay.mean_tokens_per_step, 7.5);
}

TEST(HistoryIndex, ReachesTheWholeContext) {
  // The only earlier occurrence lies beyond the retired 4,096-token window.
  std::vector<std::int32_t> history = {11, 12, 13, 14, 15, 16, 17};
  for (std::int32_t k = 0; k < 6000; ++k) history.push_back(1000 + k);
  history.insert(history.end(), {11, 12, 13, 14});
  EXPECT_TRUE(ex::ProposeHistoryCopyDrafts(history, 3, 4096).empty());
  ex::HistoryIndex index;
  index.Sync(history);
  const auto got = index.Propose(history, 3);
  ASSERT_EQ(got.size(), 3U);
  EXPECT_EQ(got[0].token, 15);
  EXPECT_EQ(got[2].token, 17);
  EXPECT_EQ(index.bytes(), ex::HistoryIndex::BytesFor(history.size()));
  EXPECT_EQ(index.bytes(), std::uint64_t{8192} * 2 * 5 * sizeof(std::uint32_t));
}

TEST(HistoryIndex, SyncExtendsAndRebuildsOnAShorterOrDivergingHistory) {
  std::vector<std::int32_t> history;
  for (int k = 0; k < 3; ++k) history.insert(history.end(), {1, 2, 3, 4, 5, 6, 9});
  history.insert(history.end(), {1, 2, 3, 4});
  ex::HistoryIndex index;
  index.Sync(std::span(history).first(10));
  EXPECT_EQ(index.rebuilds(), 1U);
  index.Sync(history);  // extends
  EXPECT_EQ(index.rebuilds(), 1U);
  ASSERT_EQ(index.Propose(history, 2).size(), 2U);
  EXPECT_EQ(index.Propose(history, 2)[0].token, 5);
  // A history the index has not been synced to proposes nothing.
  EXPECT_TRUE(index.Propose(std::span(history).first(20), 2).empty());

  // Shorter: rebuilt, and proposes as a fresh index would.
  const auto shorter = std::span<const std::int32_t>(history).first(18);
  index.Sync(shorter);
  EXPECT_EQ(index.rebuilds(), 2U);
  ex::HistoryIndex fresh;
  fresh.Sync(shorter);
  EXPECT_EQ(index.Propose(shorter, 3).size(), fresh.Propose(shorter, 3).size());

  // Diverging at the boundary token, same length or longer: rebuilt.
  std::vector<std::int32_t> other = history;
  other[17] = 77;
  index.Sync(other);
  EXPECT_EQ(index.rebuilds(), 3U);
  other.back() = 78;
  index.Sync(other);  // same length, last token differs
  EXPECT_EQ(index.rebuilds(), 4U);
  // Diverging first token: rebuilt.
  std::vector<std::int32_t> head = other;
  head.push_back(1);
  head.front() = 55;
  index.Sync(head);
  EXPECT_EQ(index.rebuilds(), 5U);

  // Growing past its capacity rebuilds at the next power of two.
  std::vector<std::int32_t> longer = head;
  while (longer.size() <= 1024) longer.push_back(static_cast<std::int32_t>(longer.size()));
  index.Sync(longer);
  EXPECT_EQ(index.rebuilds(), 6U);
  EXPECT_EQ(index.bytes(), ex::HistoryIndex::BytesFor(2048));

  index.Reset();
  EXPECT_EQ(index.size(), 0U);
  EXPECT_EQ(index.bytes(), 0U);
  EXPECT_EQ(index.allocated_bytes(), 0U);
  EXPECT_TRUE(index.Propose({}, 2).empty());
}

TEST(HistoryIndex, ResetReleasesBackingVectorCapacity) {
  std::vector<std::int32_t> history(2048);
  for (std::size_t i = 0; i < history.size(); ++i) {
    history[i] = static_cast<std::int32_t>(i + 1);
  }
  ex::HistoryIndex index;
  index.Sync(history);
  EXPECT_EQ(index.bytes(), ex::HistoryIndex::BytesFor(2048));
  EXPECT_GE(index.allocated_bytes(), ex::HistoryIndex::BytesFor(2048));

  index.Reset();
  EXPECT_EQ(index.size(), 0U);
  EXPECT_EQ(index.bytes(), 0U);
  EXPECT_EQ(index.allocated_bytes(), 0U);
}

TEST(HistoryIndex, SuffixVerificationDisambiguatesEditedCodeCopy) {
  // Older pre-edit copy shares only an 8-token tail [201..208] and continues [901, 902, 903].
  // Newer edited copy shares 20 tokens [101..112, 201..208] and continues [801, 802, 803].
  std::vector<std::int32_t> history = {
      500, 501, 502, 503, 201, 202, 203, 204, 205, 206, 207, 208, 901, 902, 903,
      700, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 201, 202,
      203, 204, 205, 206, 207, 208, 801, 802, 803, 701, 101, 102, 103, 104, 105,
      106, 107, 108, 109, 110, 111, 112, 201, 202, 203, 204, 205, 206, 207, 208,
  };
  ex::HistoryIndex index;
  index.Sync(history);

  const auto match = index.ProposeMatch(history, 3);
  EXPECT_FALSE(match.ambiguous);
  EXPECT_EQ(match.match_len, 20U);
  EXPECT_EQ(match.agreeing, 1U);
  ASSERT_EQ(match.proposals.size(), 3U);
  EXPECT_EQ(match.proposals[0].token, 801);
  EXPECT_EQ(match.proposals[1].token, 802);
  EXPECT_EQ(match.proposals[2].token, 803);

  // Reverse order: 20-token match is older than the 8-token match, still wins.
  std::vector<std::int32_t> reversed = {
      101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 201, 202, 203,
      204, 205, 206, 207, 208, 801, 802, 803, 701, 500, 501, 502, 503, 201, 202,
      203, 204, 205, 206, 207, 208, 901, 902, 903, 700, 101, 102, 103, 104, 105,
      106, 107, 108, 109, 110, 111, 112, 201, 202, 203, 204, 205, 206, 207, 208,
  };
  index.Sync(reversed);
  const auto rev_match = index.ProposeMatch(reversed, 3);
  EXPECT_FALSE(rev_match.ambiguous);
  EXPECT_EQ(rev_match.match_len, 20U);
  EXPECT_EQ(rev_match.agreeing, 1U);
  ASSERT_EQ(rev_match.proposals.size(), 3U);
  EXPECT_EQ(rev_match.proposals[0].token, 801);

  // Tie at 20 tokens with disagreeing continuations reports ambiguous without falling back.
  std::vector<std::int32_t> tied = {
      101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 201, 202, 203, 204,
      205, 206, 207, 208, 801, 701, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110,
      111, 112, 201, 202, 203, 204, 205, 206, 207, 208, 901, 702, 101, 102, 103, 104,
      105, 106, 107, 108, 109, 110, 111, 112, 201, 202, 203, 204, 205, 206, 207, 208,
  };
  index.Sync(tied);
  const auto tied_match = index.ProposeMatch(tied, 3);
  EXPECT_TRUE(tied_match.ambiguous);
  EXPECT_EQ(tied_match.match_len, 20U);
  EXPECT_EQ(tied_match.agreeing, 0U);
  EXPECT_TRUE(tied_match.proposals.empty());

  // Suffix longer than kMaxSuffixMatch (32) caps match_len at 32.
  std::vector<std::int32_t> long_block;
  for (std::int32_t t = 1000; t < 1040; ++t) long_block.push_back(t);
  std::vector<std::int32_t> capped = long_block;
  capped.push_back(42);
  capped.push_back(43);
  capped.insert(capped.end(), long_block.begin(), long_block.end());
  index.Sync(capped);
  const auto cap_match = index.ProposeMatch(capped, 2);
  EXPECT_EQ(cap_match.match_len, ex::HistoryIndex::kMaxSuffixMatch);
  ASSERT_EQ(cap_match.proposals.size(), 2U);
  EXPECT_EQ(cap_match.proposals[0].token, 42);
  EXPECT_EQ(cap_match.proposals[1].token, 43);
}

TEST(HistoryIndex, QuerySuffixChainsWithoutMutatingIndex) {
  const std::vector<std::int32_t> history = {
      10, 11, 12, 13, 14, 15, 16, 17, 50, 51, 52, 900, 901, 902, 903, 904,
  };
  ex::HistoryIndex index;
  index.Sync(history);
  const std::uint64_t rebuilds_before = index.rebuilds();
  EXPECT_TRUE(index.Propose(history, 3).empty());

  // Post-drafter suffix query: last tokens + drafted tokens without modifying index.
  const std::vector<std::int32_t> drafted_suffix = {10, 11, 12, 13, 14, 15, 16, 17};
  const auto chained =
      index.ProposeMatch(history, 3, ex::HistoryQueryOptions{.query_suffix = drafted_suffix});
  EXPECT_FALSE(chained.ambiguous);
  EXPECT_EQ(chained.match_len, 8U);
  EXPECT_EQ(chained.agreeing, 1U);
  ASSERT_EQ(chained.proposals.size(), 3U);
  EXPECT_EQ(chained.proposals[0].token, 50);
  EXPECT_EQ(chained.proposals[1].token, 51);
  EXPECT_EQ(chained.proposals[2].token, 52);

  // Index state is untouched.
  EXPECT_EQ(index.size(), history.size());
  EXPECT_EQ(index.rebuilds(), rebuilds_before);
  EXPECT_TRUE(index.Propose(history, 3).empty());
}

TEST(HistoryIndex, SentinelAndExcludedTokensActAsMatchBoundaries) {
  constexpr std::int32_t kImagePad = 9999;
  const std::array<std::int32_t, 1> excluded = {kImagePad};

  // Continuation stops before kImagePad and negative sentinel; never proposed.
  const std::vector<std::int32_t> history = {
      10, 11, 12, 13, 20, kImagePad, 21, 30, 31, 32, 33, 40, -1, 41, 10, 11, 12, 13,
  };
  ex::HistoryIndex index;
  index.Sync(history);

  const auto pad_match =
      index.ProposeMatch(history, 4, ex::HistoryQueryOptions{.excluded_tokens = excluded});
  ASSERT_EQ(pad_match.proposals.size(), 1U);
  EXPECT_EQ(pad_match.proposals[0].token, 20);

  // Negative sentinel stops continuation even with no excluded_tokens.
  const std::vector<std::int32_t> query_neg = {30, 31, 32, 33};
  const auto neg_match =
      index.ProposeMatch(history, 4, ex::HistoryQueryOptions{.query_suffix = query_neg});
  ASSERT_EQ(neg_match.proposals.size(), 1U);
  EXPECT_EQ(neg_match.proposals[0].token, 40);

  // Excluded token inside the suffix prevents matching across it.
  const std::vector<std::int32_t> across_pad = {
      1, 2, 3, kImagePad, 4, 5, 6, 77, 88, 1, 2, 3, kImagePad, 4, 5, 6,
  };
  index.Sync(across_pad);
  const auto blocked =
      index.ProposeMatch(across_pad, 2, ex::HistoryQueryOptions{.excluded_tokens = excluded});
  EXPECT_TRUE(blocked.proposals.empty());
  EXPECT_EQ(blocked.match_len, 0U);
}

TEST(HistoryIndex, MinNgramAboveMaxNgramRejectsShortMatchesWithoutProposals) {
  // History contains an earlier 9-token match [101..109] -> [501, 502] and no 10-token match.
  const std::vector<std::int32_t> h9 = {
      999, 101, 102, 103, 104, 105, 106, 107, 108, 109, 501,
      502, 888, 101, 102, 103, 104, 105, 106, 107, 108, 109,
  };
  ex::HistoryIndex index;
  index.Sync(h9);

  // At min_ngram = 8, the 9-token match succeeds.
  const auto m8 = index.ProposeMatch(h9, 2, ex::HistoryQueryOptions{.min_ngram = 8});
  EXPECT_EQ(m8.match_len, 9U);
  ASSERT_EQ(m8.proposals.size(), 2U);
  EXPECT_EQ(m8.proposals[0].token, 501);

  // At min_ngram = 10 (> kMaxNgram = 8), the 9-token match is rejected with zero proposals.
  const auto m10_reject = index.ProposeMatch(h9, 2, ex::HistoryQueryOptions{.min_ngram = 10});
  EXPECT_TRUE(m10_reject.proposals.empty());
  EXPECT_EQ(m10_reject.match_len, 0U);
  EXPECT_FALSE(m10_reject.ambiguous);

  // With a 10-token match [100..109] -> [601, 602], min_ngram = 10 accepts it.
  const std::vector<std::int32_t> h10 = {
      100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 601, 602,
      888, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109,
  };
  index.Sync(h10);
  const auto m10_accept = index.ProposeMatch(h10, 2, ex::HistoryQueryOptions{.min_ngram = 10});
  EXPECT_EQ(m10_accept.match_len, 10U);
  ASSERT_EQ(m10_accept.proposals.size(), 2U);
  EXPECT_EQ(m10_accept.proposals[0].token, 601);
  EXPECT_EQ(m10_accept.proposals[1].token, 602);
}

TEST(TripwireMetrics, KolmogorovSmirnovPValueAndBoundsJsonRoundTrip) {
  // Boundary and monotonic sanity checks for asymptotic KS p-values.
  EXPECT_DOUBLE_EQ(ex::KolmogorovSmirnovPValue(0.0, 256), 1.0);
  EXPECT_DOUBLE_EQ(ex::KolmogorovSmirnovPValue(0.05, 0), 1.0);
  EXPECT_DOUBLE_EQ(ex::KolmogorovSmirnovPValue(1.0, 256), 0.0);
  EXPECT_GT(ex::KolmogorovSmirnovPValue(1e-4, 256), 0.999999);
  EXPECT_GT(ex::KolmogorovSmirnovPValue(1e-5, 256), 0.999999);
  const double p_small = ex::KolmogorovSmirnovPValue(0.03, 256);
  const double p_large = ex::KolmogorovSmirnovPValue(0.15, 256);
  EXPECT_GT(p_small, 0.5);
  EXPECT_LT(p_large, 1e-4);
  EXPECT_GT(p_small, p_large);

  // Format -> Parse round-trip of declared TripwireBounds.
  const ex::TripwireBounds orig{
      .max_mean_kl = 2.5e-4,
      .max_row_kl = 4.2e-3,
      .benign_top1_margin = 0.08,
      .min_mean_top10_overlap = 0.96,
      .max_non_benign_flips = 2,
  };
  const std::string encoded = ex::FormatTripwireBoundsJson(orig);
  const auto decoded = ex::ParseTripwireBoundsJson(encoded);
  ASSERT_TRUE(decoded.has_value()) << decoded.error();
  EXPECT_NEAR(decoded->max_mean_kl, orig.max_mean_kl, 1e-12);
  EXPECT_NEAR(decoded->max_row_kl, orig.max_row_kl, 1e-12);
  EXPECT_NEAR(decoded->benign_top1_margin, orig.benign_top1_margin, 1e-12);
  EXPECT_NEAR(decoded->min_mean_top10_overlap, orig.min_mean_top10_overlap, 1e-12);
  EXPECT_EQ(decoded->max_non_benign_flips, orig.max_non_benign_flips);

  // Reject malformed or out-of-range bounds.
  EXPECT_FALSE(ex::ParseTripwireBoundsJson("not json").has_value());
  EXPECT_FALSE(ex::ParseTripwireBoundsJson("[]").has_value());
  EXPECT_FALSE(ex::ParseTripwireBoundsJson("{\"max_mean_kl\": -1.0}").has_value());
  EXPECT_FALSE(ex::ParseTripwireBoundsJson("{\"min_mean_top10_overlap\": 1.5}").has_value());
  EXPECT_FALSE(ex::ParseTripwireBoundsJson("{\"max_non_benign_flips\": -1}").has_value());
}

}  // namespace
