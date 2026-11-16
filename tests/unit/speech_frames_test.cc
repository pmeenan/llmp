// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The speech frame loop's host choices (slice P6a-2g; runtime/engine_pipeline.h):
// code 0's suppression, EOS rule and repetition penalty (HF's
// RepetitionPenaltyLogitsProcessor: a positive logit divided, a negative one
// multiplied, generated codes only), greedy as torch's argmax, seeded
// sampling reproducible from its key, and the codec's chunks as upstream's
// chunked_decode cuts them.

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <set>
#include <vector>

#include "runtime/engine_pipeline.h"

namespace {
namespace rt = llmp::runtime;

rt::FrameRules Rules() {
  rt::FrameRules rules;
  rules.groups = 16;
  rules.eos = 7;
  rules.min_frames = 2;
  rules.suppress_first = 6;  // codes 6..9 never, EOS (7) excepted
  rules.suppress_end = 10;
  return rules;
}

std::int32_t Choose(const std::vector<float>& logits, const rt::FrameChoice& choice,
                    const std::vector<bool>& seen, std::uint32_t frame) {
  std::vector<float> scratch;
  std::vector<llmp::execution::SamplingCandidate> candidates;
  auto code = rt::ChooseFrameCode0(logits, Rules(), choice, seen, frame, scratch, candidates);
  EXPECT_TRUE(code) << code.error();
  return code.value_or(-1);
}

TEST(SpeechFrames, Code0SkipsSuppressedCodesAndEosBeforeMinFrames) {
  std::vector<float> logits(10, 0.0F);
  logits[8] = 9.0F;  // suppressed
  logits[7] = 5.0F;  // EOS
  logits[3] = 1.0F;
  const std::vector<bool> seen(10, false);
  EXPECT_EQ(Choose(logits, {}, seen, 0), 3);
  EXPECT_EQ(Choose(logits, {}, seen, 1), 3);
  EXPECT_EQ(Choose(logits, {}, seen, 2), 7);  // EOS from frame 2
}

TEST(SpeechFrames, GreedyTakesTheFirstLargest) {
  std::vector<float> logits(10, -1.0F);
  logits[4] = 2.0F;
  logits[2] = 2.0F;
  EXPECT_EQ(Choose(logits, {}, std::vector<bool>(10, false), 3), 2);
}

// HF's processor: score < 0 ? score * penalty : score / penalty, over the
// codes generated so far only.
TEST(SpeechFrames, RepetitionPenaltyDividesPositiveAndMultipliesNegativeLogits) {
  rt::FrameChoice choice;
  choice.repetition_penalty = 2.0F;
  std::vector<bool> seen(10, false);
  // A seen positive logit halves (3.0 -> 1.5) below an unseen 2.0.
  std::vector<float> logits(10, -10.0F);
  logits[1] = 3.0F;
  logits[2] = 2.0F;
  EXPECT_EQ(Choose(logits, choice, seen, 3), 1);
  seen[1] = true;
  EXPECT_EQ(Choose(logits, choice, seen, 3), 2);
  // A seen negative logit doubles away from zero (-1 -> -2) below an unseen -1.5.
  std::vector<float> negative(10, -10.0F);
  negative[4] = -1.0F;
  negative[5] = -1.5F;
  seen.assign(10, false);
  EXPECT_EQ(Choose(negative, choice, seen, 3), 4);
  seen[4] = true;
  EXPECT_EQ(Choose(negative, choice, seen, 3), 5);
  // Penalty 1 changes nothing; a non-positive penalty is refused.
  choice.repetition_penalty = 1.0F;
  EXPECT_EQ(Choose(negative, choice, seen, 3), 4);
  choice.repetition_penalty = 0.0F;
  std::vector<float> scratch;
  std::vector<llmp::execution::SamplingCandidate> candidates;
  EXPECT_FALSE(rt::ChooseFrameCode0(negative, Rules(), choice, seen, 3, scratch, candidates));
}

TEST(SpeechFrames, NoAllowedFiniteCodeIsRefused) {
  std::vector<float> logits(10, -std::numeric_limits<float>::infinity());
  logits[8] = 1.0F;  // suppressed only
  std::vector<float> scratch;
  std::vector<llmp::execution::SamplingCandidate> candidates;
  EXPECT_FALSE(rt::ChooseFrameCode0(logits, Rules(), {}, std::vector<bool>(10, false), 0, scratch,
                                    candidates));
  // A row of another width than the seen set is refused.
  EXPECT_FALSE(rt::ChooseFrameCode0(logits, Rules(), {}, std::vector<bool>(9, false), 0, scratch,
                                    candidates));
}

// A draw is its key's: the same seed, codebook and frame draw the same code;
// sampling never draws a suppressed code; other seeds draw others.
TEST(SpeechFrames, SamplingIsReproducibleFromItsKeyAndHonoursTheRules) {
  rt::FrameChoice choice;
  choice.code0 = llmp::execution::SamplingParams{.temperature = 0.9F, .top_k = 50, .top_p = 1.0F};
  choice.codes = choice.code0;
  std::vector<float> logits(10, 0.0F);
  logits[8] = 50.0F;  // suppressed, however likely
  const std::vector<bool> seen(10, false);
  std::set<std::int32_t> drawn;
  for (std::uint64_t seed = 0; seed < 64; ++seed) {
    choice.seed = seed;
    const auto a = Choose(logits, choice, seen, 1);
    EXPECT_EQ(a, Choose(logits, choice, seen, 1));
    EXPECT_FALSE(a >= 6 && a < 10) << a;
    drawn.insert(a);
  }
  EXPECT_GT(drawn.size(), 3U);
  // The predictor's codes are chosen on the device from their rows: the
  // codes' sampling keyed by the seed, the codebook and the frame; greedy
  // (temperature 0) without one; a forced code carried.
  choice.seed = 3;
  const auto row = rt::FrameCodeRow(choice, 4, 5);
  const auto params = *choice.codes;
  EXPECT_EQ(row, llmp::execution::PackSampleRow(params, {.seed = 3, .stream = 5, .position = 4}));
  EXPECT_EQ(rt::FrameCodeRow({}, 4, 5, 7),
            llmp::execution::PackSampleRow({.temperature = 0}, {.stream = 5, .position = 4}, 7));
}

// upstream's chunked_decode(chunk_size 300, left_context_size 25).
TEST(SpeechFrames, CodecChunksAreUpstreamsChunkedDecode) {
  const auto one = rt::CodecChunks(300, 300, 25);
  ASSERT_EQ(one.size(), 1U);
  EXPECT_EQ(one[0].first, 0U);
  EXPECT_EQ(one[0].frames, 300U);
  EXPECT_EQ(one[0].context, 0U);
  const auto three = rt::CodecChunks(650, 300, 25);
  ASSERT_EQ(three.size(), 3U);
  EXPECT_EQ(three[1].first, 275U);
  EXPECT_EQ(three[1].frames, 325U);
  EXPECT_EQ(three[1].context, 25U);
  EXPECT_EQ(three[2].first, 575U);
  EXPECT_EQ(three[2].frames, 75U);
  EXPECT_EQ(three[2].context, 25U);
  // A chunk starting within the context takes what precedes it.
  const auto near = rt::CodecChunks(40, 20, 25);
  ASSERT_EQ(near.size(), 2U);
  EXPECT_EQ(near[1].first, 0U);
  EXPECT_EQ(near[1].context, 20U);
  EXPECT_EQ(near[1].frames, 40U);
  EXPECT_TRUE(rt::CodecChunks(0, 300, 25).empty());
}

}  // namespace
