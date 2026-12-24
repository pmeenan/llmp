// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "providers/fake/fake_collective.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>

#include "providers/collective_schedule.h"
#include "providers/fake/fake_device_execution.h"
namespace llmp::providers::fake {
namespace {
using Op = CollectiveOp;
using E = CollectiveElement;
using Error = CollectiveError;
std::uint64_t Addr(const void* p) { return reinterpret_cast<std::uint64_t>(p); }
struct Group {
  FakeDeviceExecution execution;
  FakeFabric fabric;
  PhaseControl phase{.seq_base = MakeSeqBase(1, 0), .timeout_ns = 100};
  std::vector<std::uint32_t> errors;
  std::vector<StreamId> streams;
  std::vector<std::unique_ptr<FakeCollectiveProvider>> ranks;
  std::vector<std::vector<std::byte>> offers;
  explicit Group(std::uint32_t n = 2)
      : fabric(CollectiveLimits{.world_size = n, .max_chunk_bytes = 8}), errors(n) {
    for (std::uint32_t i = 0; i < n; ++i) {
      streams.push_back(*execution.CreateStream());
      ranks.push_back(std::make_unique<FakeCollectiveProvider>(fabric, i));
    }
  }
  void Offer(std::uint16_t session) {
    offers.clear();
    phase.seq_base = MakeSeqBase(session, 0);
    for (std::size_t i = 0; i < ranks.size(); ++i) {
      ASSERT_TRUE(ranks[i]->Register(
          {reinterpret_cast<std::byte*>(&errors[i]), Addr(&errors[i]), sizeof(errors[i])}));
      auto blob = ranks[i]->Offer(session);
      ASSERT_TRUE(blob);
      offers.push_back(*blob);
    }
  }
  void Connect() {
    for (std::size_t i = 0; i < ranks.size(); ++i) {
      std::vector<std::byte> peers;
      for (std::size_t j = 0; j < ranks.size(); ++j)
        if (i != j) peers.insert(peers.end(), offers[j].begin(), offers[j].end());
      ASSERT_TRUE(ranks[i]->Connect(peers));
    }
  }
  void Queue(std::size_t i, CollectiveCall c) {
    c.phase = Addr(&phase);
    ASSERT_TRUE(ranks[i]->Queue(*execution.Submission(streams[i]), c));
  }
  void Barrier(std::uint32_t ordinal = 0) {
    for (std::size_t i = 0; i < ranks.size(); ++i)
      Queue(i, {.op = Op::kBarrier, .element = E::kByte, .ordinal = ordinal});
    execution.Drain();
  }
  void Check(Error error, std::uint64_t completed) {
    for (std::size_t i = 0; i < ranks.size(); ++i) {
      EXPECT_EQ(ranks[i]->Health().error, error);
      EXPECT_EQ(errors[i], static_cast<std::uint32_t>(error));
      EXPECT_EQ(ranks[i]->Health().completed_ops, completed);
    }
  }
};
template <class T>
void CheckElements(std::uint32_t n, E element, T one, T sum) {
  Group g(n);
  g.Offer(1);
  g.Connect();
  std::array<std::array<T, 9>, 4> inputs{};
  std::array<std::array<T, 36>, 4> outputs{};
  std::uint32_t ordinal = 0;
  for (auto op : {Op::kAllReduceSum, Op::kAllGather, Op::kBroadcast, Op::kSendRecv}) {
    for (std::uint32_t i = 0; i < n; ++i) {
      inputs[i].fill(op == Op::kAllReduceSum ? one : static_cast<T>(i + 1));
      outputs[i].fill(0);
      g.Queue(i, {.op = op,
                  .element = element,
                  .root = 1,
                  .ordinal = ordinal,
                  .count = 9,
                  .input = Addr(inputs[i].data()),
                  .output = Addr(outputs[i].data())});
    }
    g.execution.Drain();
    for (std::uint32_t i = 0; i < n; ++i) {
      for (std::uint32_t j = 0; j < 9; ++j) {
        if (op == Op::kAllGather) {
          for (std::uint32_t k = 0; k < n; ++k) EXPECT_EQ(outputs[i][k * 9 + j], inputs[k][j]);
        } else {
          const T expected =
              op == Op::kAllReduceSum ? sum : inputs[op == Op::kBroadcast ? 1 : (i + n - 1) % n][j];
          EXPECT_EQ(outputs[i][j], expected);
        }
      }
    }
    ordinal += 8;
  }
  g.Barrier(ordinal);
  std::array<VocabCandidate, 4> in{}, out{};
  for (std::uint32_t i = 0; i < n; ++i) {
    in[i] = {5, n - i};
    g.Queue(i, {.op = Op::kVocabArgmax,
                .element = E::kF32,
                .ordinal = ordinal + 1,
                .count = 1,
                .input = Addr(&in[i]),
                .output = Addr(&out[i])});
  }
  g.execution.Drain();
  g.Check(Error::kNone, 6);
  for (std::uint32_t i = 0; i < n; ++i) EXPECT_EQ(out[i].global_id, 1U);
}
TEST(FakeCollective, AllOperations) {
  for (auto n : {2U, 4U}) {
    CheckElements<std::uint8_t>(n, E::kByte, 1, static_cast<std::uint8_t>(n));
    CheckElements<std::uint32_t>(n, E::kI32, 1, n);
    CheckElements<float>(n, E::kF32, 1, static_cast<float>(n));
    CheckElements<std::uint16_t>(n, E::kF16, 0x3c00, n == 2 ? 0x4000 : 0x4400);
    CheckElements<std::uint16_t>(n, E::kBf16, 0x3f80, n == 2 ? 0x4000 : 0x4080);
  }
}
TEST(FakeCollective, CanonicalInPlaceSum) {
  for (auto n : {2U, 4U}) {
    Group g(n);
    g.Offer(1);
    g.Connect();
    std::array<float, 4> values{1e20F, -1e20F, 1, 2};
    for (auto i = n; i-- > 0;) {
      g.Queue(i, {.op = Op::kAllReduceSum,
                  .element = E::kF32,
                  .count = 1,
                  .input = Addr(&values[i]),
                  .output = Addr(&values[i])});
      g.execution.Step(g.streams[i]);
    }
    g.execution.Drain();
    for (std::uint32_t i = 0; i < n; ++i)
      EXPECT_EQ(std::bit_cast<std::uint32_t>(values[i]),
                std::bit_cast<std::uint32_t>(n == 2 ? 0.F : 3.F));
  }
}
TEST(FakeCollective, StreamWaitAndDelay) {
  Group g;
  g.Offer(1);
  g.Connect();
  g.fabric.Inject({.kind = FaultKind::kDelayFlag, .delay_ns = 50});
  g.Queue(0, {Op::kBarrier, E::kByte});
  const auto fence = *g.execution.Record(g.streams[0]);
  g.execution.Drain();
  EXPECT_EQ(*g.execution.Query(fence), FenceState::kPending);
  g.Queue(1, {Op::kBarrier, E::kByte});
  g.execution.Drain();
  g.fabric.AdvanceTime(49);
  g.execution.Drain();
  EXPECT_EQ(*g.execution.Query(fence), FenceState::kPending);
  g.fabric.AdvanceTime(1);
  g.execution.Drain();
  EXPECT_EQ(*g.execution.Query(fence), FenceState::kComplete);
  EXPECT_TRUE(g.execution.Release(fence));
  g.Check(Error::kNone, 1);
}
TEST(FakeCollective, VirtualClockOrdersEvents) {
  Group g;
  g.Offer(1);
  g.Connect();
  g.fabric.AdvanceTime(200);
  g.fabric.Inject({.kind = FaultKind::kDelayFlag, .delay_ns = 50});
  g.Barrier();
  g.fabric.AdvanceTime(200);
  g.execution.Drain();
  g.Check(Error::kNone, 1);
  g.fabric.Inject({.kind = FaultKind::kDelayFlag, .ordinal = 1, .delay_ns = 150});
  g.Barrier(1);
  g.fabric.AdvanceTime(200);
  g.execution.Drain();
  g.Check(Error::kTimeout, 1);
}
TEST(FakeCollective, BatchedArgmax) {
  Group g;
  g.Offer(1);
  g.Connect();
  constexpr auto inf = std::numeric_limits<float>::infinity();
  constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
  VocabCandidate rows[2][4] = {{{2, 1}, {3, 2}, {-inf, 3}, {+0.F, 8}},
                               {{4, 5}, {nan, 6}, {-inf, 7}, {-0.F, 4}}};
  for (auto i : {0U, 1U}) {
    auto& row = rows[i];
    g.Queue(i, {.op = Op::kVocabArgmax,
                .element = E::kF32,
                .count = 4,
                .input = Addr(row),
                .output = Addr(row)});
  }
  g.execution.Drain();
  for (const auto& row : rows) {
    EXPECT_EQ(row[0].global_id, 5U);
    EXPECT_EQ(row[0].value, 4.F);
    for (auto i : {1, 2}) {
      EXPECT_TRUE(std::isnan(row[i].value));
      EXPECT_EQ(row[i].global_id, kInvalidArgmaxId);
    }
    EXPECT_EQ(row[3].global_id, 4U);
    EXPECT_TRUE(std::signbit(row[3].value));
  }
  g.Barrier(4);
  g.Check(Error::kNone, 2);
}
TEST(FakeCollective, Bf16HalfwayRoundsToEven) {
  Group g;
  g.Offer(1);
  g.Connect();
  // Add half a ULP (2^-8) to even and odd significands near one.
  std::uint16_t values[2][2] = {{0x3f80, 0x3f81}, {0x3b80, 0x3b80}};
  for (auto i : {0U, 1U})
    g.Queue(i, {.op = Op::kAllReduceSum,
                .element = E::kBf16,
                .count = 2,
                .input = Addr(values[i]),
                .output = Addr(values[i])});
  g.execution.Drain();
  for (const auto& row : values) {
    EXPECT_EQ(row[0], 0x3f80);
    EXPECT_EQ(row[1], 0x3f82);
  }
}
TEST(FakeCollective, ValidationAndCleanDisconnect) {
  Group g;
  alignas(std::uint32_t) std::byte pool[8]{};
  EXPECT_FALSE(g.ranks[0]->Register({pool + 1, Addr(pool + 1), 4}));
  g.Offer(1);
  g.Connect();
  auto stream = *g.execution.Submission(g.streams[0]);
  CollectiveCall call{.op = Op::kBarrier, .element = E::kByte, .phase = Addr(&g.phase)};
  g.phase.timeout_ns = 0;
  EXPECT_FALSE(g.ranks[0]->Queue(stream, call));
  g.phase.timeout_ns = PhaseControl{}.timeout_ns;
  EXPECT_EQ(g.phase.timeout_ns, 5'000'000'000ULL);
  ASSERT_TRUE(FakeDeviceExecution::BeginRecording(stream));
  EXPECT_FALSE(g.ranks[0]->Queue(stream, call));
  auto recording = FakeDeviceExecution::EndRecording(stream);
  ASSERT_TRUE(recording);
  EXPECT_TRUE((*recording)->empty());
  g.Barrier();
  for (auto& rank : g.ranks) {
    rank->Disconnect();
    EXPECT_FALSE(rank->Health().connected);
  }
  g.Check(Error::kNone, 1);
  ASSERT_TRUE(g.ranks[0]->Register({pool, Addr(pool), sizeof(pool)}));
  EXPECT_FALSE(g.ranks[0]->Offer(1));
  g.ranks[0]->Disconnect();
}
TEST(FakeCollective, DisconnectWithQueuedWork) {
  Group g;
  g.Offer(1);
  g.Connect();
  g.Queue(0, {Op::kBarrier, E::kByte});
  g.ranks[1]->Disconnect();
  g.execution.Drain();
  EXPECT_EQ(g.ranks[0]->Health().error, Error::kPeerAbort);
  EXPECT_EQ(g.ranks[1]->Health().error, Error::kLocalAbort);
}
TEST(FakeCollective, ConcurrentAbort) {
  Group g;
  g.Offer(1);
  g.Connect();
  g.Queue(0, {Op::kBarrier, E::kByte});
  const auto fence = *g.execution.Record(g.streams[0]);
  g.execution.Drain();
  ASSERT_EQ(*g.execution.Query(fence), FenceState::kPending);
  std::atomic_ref word(g.errors[0]);
  std::atomic<bool> polling{false};
  std::thread aborter([&] {
    polling.wait(false);
    g.ranks[1]->Abort(Error::kLocalAbort);
  });
  EXPECT_EQ(word.load(std::memory_order_acquire), 0U);
  polling.store(true);
  polling.notify_one();
  while (!word.load(std::memory_order_acquire) && g.ranks[0]->Health().connected)
    std::this_thread::yield();
  aborter.join();
  EXPECT_EQ(word.load(std::memory_order_acquire), static_cast<std::uint32_t>(Error::kPeerAbort));
  g.execution.Drain();
  EXPECT_EQ(*g.execution.Query(fence), FenceState::kComplete);
  EXPECT_TRUE(g.execution.Release(fence));
}
TEST(FakeCollective, RankAgreement) {
  for (int field = 0; field < 7; ++field) {
    SCOPED_TRACE(field);
    Group g;
    g.Offer(1);
    g.Connect();
    auto phase = g.phase;
    std::uint32_t data[2]{};
    CollectiveCall call{.op = Op::kBroadcast,
                        .element = E::kI32,
                        .count = 1,
                        .input = Addr(data),
                        .output = Addr(data),
                        .phase = Addr(&phase)};
    g.Queue(0, call);
    switch (field) {
      case 0:
        ++phase.seq_base;
        break;
      case 1:
        ++phase.phase_id;
        break;
      case 2:
        call.op = Op::kSendRecv;
        break;
      case 3:
        ++call.count;
        break;
      case 4:
        ++call.root;
        break;
      case 5:
        call.element = E::kF32;
        break;
      case 6:
        ++phase.timeout_ns;
        break;
    }
    ASSERT_TRUE(g.ranks[1]->Queue(*g.execution.Submission(g.streams[1]), call));
    g.execution.Drain();
    g.Check(Error::kDesync, 0);
  }
}
TEST(FakeCollective, SessionIsolation) {
  Group g;
  g.Offer(1);
  g.Connect();
  g.phase.seq_base = MakeSeqBase(2, 0);
  g.Barrier();
  g.Check(Error::kDesync, 0);
}
TEST(FakeCollective, SequenceReplay) {
  Group g;
  g.Offer(1);
  g.Connect();
  g.Barrier();
  g.Barrier();
  g.Check(Error::kDesync, 1);
}
TEST(FakeCollective, TimeoutAndAbort) {
  for (bool drop : {false, true}) {
    Group g;
    g.Offer(1);
    g.Connect();
    if (drop) {
      g.fabric.Inject({FaultKind::kDropFlag});
      g.Barrier();
    } else {
      g.Queue(0, {Op::kBarrier, E::kByte});
      g.execution.Drain();
    }
    g.fabric.AdvanceTime(100);
    g.execution.Drain();
    g.ranks[0]->Abort(Error::kLocalAbort);
    g.Check(Error::kTimeout, 0);
  }
  Group g;
  g.Offer(1);
  g.Connect();
  g.ranks[1]->Abort(Error::kLocalAbort);
  EXPECT_EQ(g.ranks[0]->Health().error, Error::kPeerAbort);
  EXPECT_EQ(g.ranks[1]->Health().error, Error::kLocalAbort);
}
TEST(FakeCollective, BarrierPreservesPayloadFault) {
  Group g;
  g.Offer(1);
  g.Connect();
  g.fabric.Inject({FaultKind::kCorruptPayload});
  g.Barrier();
  g.Check(Error::kNone, 1);
  std::uint32_t data = 1;
  for (auto i : {0U, 1U})
    g.Queue(i, {.op = Op::kBroadcast,
                .element = E::kI32,
                .ordinal = 7,
                .count = 1,
                .input = Addr(&data),
                .output = Addr(&data)});
  g.execution.Drain();
  g.Check(Error::kDesync, 1);
}
TEST(FakeCollective, InjectedFaults) {
  for (auto kind : {FaultKind::kReorderFlag, FaultKind::kDuplicateFlag, FaultKind::kCorruptPayload,
                    FaultKind::kFailRail, FaultKind::kStaleSession, FaultKind::kKillRank}) {
    Group g;
    g.Offer(1);
    g.Connect();
    g.fabric.Inject({kind, 1, 2});
    g.Barrier();
    g.Check(Error::kNone, 1);
    std::array<std::uint32_t, 3> data{1, 2, 3};
    for (auto i : {0U, 1U})
      g.Queue(i, {.op = Op::kAllReduceSum,
                  .element = E::kI32,
                  .ordinal = 1,
                  .count = 3,
                  .input = Addr(data.data()),
                  .output = Addr(data.data())});
    g.execution.Drain();
    EXPECT_EQ(data[2], 3U);
    if (kind == FaultKind::kKillRank) {
      EXPECT_EQ(g.ranks[1]->Health().error, Error::kLocalAbort);
      EXPECT_EQ(g.ranks[0]->Health().error, Error::kPeerAbort);
    } else
      g.Check(kind == FaultKind::kFailRail ? Error::kLinkDown : Error::kDesync, 1);
  }
}
TEST(FakeCollective, SessionsAndWrap) {
  Group g;
  g.Offer(1);
  EXPECT_FALSE(g.ranks[0]->Connect(g.offers[0]));
  g.Connect();
  auto stale = g.offers[1];
  g.phase.seq_base = MakeSeqBase(1, UINT32_MAX);
  g.Barrier();
  g.Barrier(1);
  g.Check(Error::kNone, 2);
  g.phase.seq_base = MakeSeqBase(1, kMaxSeqCounter);
  g.Barrier();
  g.Check(Error::kNone, 3);
  g.Barrier(1);
  g.Check(Error::kDesync, 3);
  for (auto& r : g.ranks) r->Disconnect();
  g.Offer(2);
  EXPECT_FALSE(g.ranks[0]->Connect(stale));
  g.Connect();
  g.Barrier();
  g.Check(Error::kNone, 1);
  g.phase.seq_base = MakeSeqBase(1, 10);
  g.Barrier();
  g.Check(Error::kDesync, 1);
}
TEST(FakeCollective, MismatchedOrdinal) {
  Group g;
  g.Offer(1);
  g.Connect();
  g.Queue(0, {Op::kBarrier, E::kByte});
  g.Queue(1, {.op = Op::kBarrier, .element = E::kByte, .ordinal = 1});
  g.execution.Drain();
  g.Check(Error::kDesync, 0);
}
}  // namespace
}  // namespace llmp::providers::fake
