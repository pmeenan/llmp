// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include "runtime/step_record.h"
namespace llmp::runtime::pair {
namespace {
template <class T, class Encoder, class Decoder>
void Exercise(const T& item, Encoder encode, Decoder decode) {
  auto bytes = encode(item);
  ASSERT_TRUE(bytes);
  EXPECT_EQ(decode(*bytes), item);
  for (std::size_t n = 0; n < bytes->size(); ++n) {
    auto cut = *bytes;
    cut.resize(n);
    if (n >= 4) cut[3] = static_cast<std::uint8_t>(n - 4);
    EXPECT_FALSE(decode(cut)) << n;
  }
  auto bad = *bytes;
  bad[4] = 255;
  EXPECT_FALSE(decode(bad));
  bad = *bytes;
  bad[0] = 255;
  EXPECT_FALSE(decode(bad));
  bad = *bytes;
  bad.push_back(0);
  ++bad[3];
  EXPECT_FALSE(decode(bad));
  for (std::size_t i = 0; i < bytes->size(); ++i) {
    bad = *bytes;
    bad[i] ^= 255;
    if (auto decoded = decode(bad)) EXPECT_EQ(encode(*decoded), bad);
  }
}
TEST(PairProtocol, EveryMessage) {
  const std::vector<Message> samples = {
      Hello{"abc", "abc", 1, 123456789012ULL, 1},
      TransportOffer{123456789012ULL, {1, 0, 255}},
      PairUp{123456789012ULL},
      Precheck{123456789012ULL, "abc", "abc"},
      PrecheckReply{123456789012ULL, true, 123456789012ULL, "abc"},
      PrepareSwap{123456789012ULL, "abc", "abc", 123456789012ULL},
      SwapProgress{123456789012ULL, 123456789012ULL, 123456789012ULL},
      SwapReady{123456789012ULL, 1, "abc", "abc", "abc", "abc", "abc", 123456789012ULL, 1,
                123456789012ULL},
      SwapCommit{123456789012ULL, 123456789012ULL, 1},
      SwapCommitted{123456789012ULL},
      SwapAbort{123456789012ULL, "abc"},
      SwapAbortAck{123456789012ULL, 123456789012ULL, {3, 4}},
      PhaseBegin{123456789012ULL, 123456789012ULL, "abc", 123456789012ULL, {1, 0, 255}},
      PhaseVote{123456789012ULL, false, "abc", {9, 10}},
      PhaseGo{123456789012ULL},
      PhaseDone{123456789012ULL, true, 123456789012ULL, "abc"},
      Heartbeat{123456789012ULL},
      HeartbeatAck{123456789012ULL},
      Stop{"abc"},
      StopAck{}};
  ASSERT_EQ(samples.size(), std::variant_size_v<Message>);
  for (auto& m : samples) {
    SCOPED_TRACE(m.index());
    Exercise(m, EncodeMessage, DecodeMessage);
  }
}
TEST(PairProtocol, Records) {
  StepRecord step{.rows = 2,
                  .outputs = 1,
                  .batch = 1,
                  .greedy = true,
                  .phase = execution::Phase::kPrefill,
                  .token_ids = {1, 2},
                  .positions = {3, 4},
                  .slot_ids = {0},
                  .seed = 42,
                  .temperature = 0.7F,
                  .top_p = 0.95F,
                  .top_k = 10,
                  .pair_entry_ids = {123},
                  .positions_hash = 77,
                  .segment_rows = {2},
                  .segment_outputs = {1},
                  .read_cells = {256},
                  .flags = {3},
                  .row_invariant = true,
                  .history_digest = std::string(64, 'a'),
                  .txn_id = 2};
  Exercise(Record{step}, EncodeRecord, DecodeRecord);
  for (unsigned i = 0; i <= static_cast<unsigned>(Verb::kDrop); ++i) {
    StateRecord state{static_cast<Verb>(i), {0, 1}, {17, 18}, 12, 4, 2, {1, 2}, 1};
    if (state.verb == Verb::kAccept || state.verb == Verb::kDiscardVerify) {
      state.pair_entry_ids.clear();
      state.offset = 0;
      state.tap_rows.clear();
    }
    if (state.verb == Verb::kAccept) state.keep = {1, 4};
    Exercise(Record{state}, EncodeRecord, DecodeRecord);
  }
  Exercise(Record{StateRecord{.verb = Verb::kReleaseModel}}, EncodeRecord, DecodeRecord);
  Exercise(Record{StateRecord{.verb = Verb::kDropCorrupt, .pair_entry_ids = {9}}}, EncodeRecord,
           DecodeRecord);
  EXPECT_FALSE(EncodeRecord(StepRecord{}));
}
TEST(PairProtocol, SpeculativeBounds) {
  StepRecord step{.rows = 2,
                  .outputs = 2,
                  .batch = 1,
                  .phase = execution::Phase::kDraft,
                  .token_ids = {3, 4},
                  .positions = {1, 2},
                  .slot_ids = {0},
                  .pair_entry_ids = {0},
                  .segment_rows = {2},
                  .segment_outputs = {2},
                  .read_cells = {256},
                  .flags = {1},
                  .history_digest = std::string(64, 'a'),
                  .stage = 1,
                  .advance = false,
                  .txn_id = 9,
                  .feature_kind = {1},
                  .feature_position = {0},
                  .history_sizes = {2},
                  .history_tokens = {3, 4}};
  Exercise(Record{step}, EncodeRecord, DecodeRecord);
  step.feature_kind[0] = 3;
  EXPECT_FALSE(EncodeRecord(step));
  step.feature_kind.clear();
  step.feature_position.clear();
  step.phase = execution::Phase::kVerify;
  EXPECT_FALSE(EncodeRecord(step));
  step.stage = 0;
  Exercise(Record{step}, EncodeRecord, DecodeRecord);
  step.advance = true;
  EXPECT_FALSE(EncodeRecord(step));
  step.advance = false;
  step.history_sizes[0] = UINT32_MAX;
  EXPECT_FALSE(EncodeRecord(step));
  step.history_sizes[0] = 2;
  step.positions[1] = 3;
  EXPECT_FALSE(EncodeRecord(step));
  step.positions[1] = 2;
  step.txn_id = 0;
  EXPECT_FALSE(EncodeRecord(step));
  StateRecord verdict{
      .verb = Verb::kAccept, .slot_ids = {0, 1}, .rows = 2, .txn_id = 9, .keep = {1, 2}};
  Exercise(Record{verdict}, EncodeRecord, DecodeRecord);
  verdict.keep = {0, 2};
  EXPECT_FALSE(EncodeRecord(verdict));
  verdict.keep = {1, 3};
  EXPECT_FALSE(EncodeRecord(verdict));
  verdict.keep = {1};
  EXPECT_FALSE(EncodeRecord(verdict));
  verdict.verb = Verb::kDiscardVerify;
  EXPECT_FALSE(EncodeRecord(verdict));
}
TEST(PairProtocol, StateStructure) {
  for (unsigned i = 0; i <= static_cast<unsigned>(Verb::kDrop); ++i)
    EXPECT_FALSE(EncodeRecord(StateRecord{static_cast<Verb>(i)}));
  EXPECT_FALSE(EncodeRecord(StateRecord{Verb::kFork, {0}}));
  EXPECT_FALSE(EncodeRecord(StateRecord{Verb::kForkEntry, {0}}));
  EXPECT_FALSE(EncodeRecord(StateRecord{Verb::kDrop, {0}}));
  StateRecord range{Verb::kClear, {0}, {}, 0, 1, UINT32_MAX};
  EXPECT_FALSE(EncodeRecord(range));
  --range.offset;
  auto bytes = EncodeRecord(range);
  ASSERT_TRUE(bytes);
  (*bytes)[5] = static_cast<std::uint8_t>(Verb::kFork);
  EXPECT_FALSE(DecodeRecord(*bytes));
}
TEST(PairProtocol, MalformedCountsAndLimits) {
  EXPECT_FALSE(EncodeMessage(Stop{std::string(kMaxPayload, 'x')}));
  EXPECT_FALSE(DecodeMessage(Bytes(kMaxPayload + 5)));
  auto bytes = *EncodeMessage(Stop{"hi"});
  std::fill_n(bytes.begin() + 5, 4, 255);
  EXPECT_FALSE(DecodeMessage(bytes));
  bytes = *EncodeRecord(StateRecord{Verb::kSelectSlots, {0}});
  std::fill_n(bytes.begin() + 6, 4, 255);
  EXPECT_FALSE(DecodeRecord(bytes));
  bytes = *EncodeMessage(PhaseVote{1, true, ""});
  bytes[13] = 2;
  EXPECT_FALSE(DecodeMessage(bytes));
}
}  // namespace
}  // namespace llmp::runtime::pair
