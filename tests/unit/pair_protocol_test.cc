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
  Exercise(Record{StepRecord{2,   1,   1,     true,  false, {1, 2}, {3, 4},
                             {0}, 42,  0.7F,  0.95F, 10,    {123},  77,
                             {2}, {1}, {256}, {3},   256,   true,   std::string(64, 'a')}},
           EncodeRecord, DecodeRecord);
  for (unsigned i = 0; i <= static_cast<unsigned>(Verb::kDrop); ++i)
    Exercise(Record{StateRecord{static_cast<Verb>(i), {0, 1}, {17, 18}, 12, 4, 2, {1, 2}}},
             EncodeRecord, DecodeRecord);
  Exercise(Record{StateRecord{.verb = Verb::kReleaseModel}}, EncodeRecord, DecodeRecord);
  Exercise(Record{StateRecord{.verb = Verb::kDropCorrupt, .pair_entry_ids = {9}}}, EncodeRecord,
           DecodeRecord);
  EXPECT_FALSE(EncodeRecord(StepRecord{}));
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
