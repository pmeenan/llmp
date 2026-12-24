// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "pair_channel.h"
namespace llmp::runtime::pair {
namespace {
enum class Fault { kNone, kLoad, kMemory, kHash, kTimeout, kVote, kProgress, kPollOnce };
struct Rank final : Hooks {
  explicit Rank(std::uint32_t r) : rank(r) {}
  std::uint32_t rank;
  std::uint64_t session = 0, held = 0, ticks = 0;
  int commits = 0, executions = 0, aborts = 0;
  bool fence_ok = true;
  bool FenceAfterStop() override { return fence_ok; }
  bool drained = false, leak = false, collective_aborted = false;
  std::binary_semaphore wake{0};
  bool wait_for_abort = false, fail_step = false;
  Timeout delay{};
  std::string schedule = "schedule";
  Fault fault = Fault::kNone;
  SwapCommit capacity;
  Bytes Offer(std::uint64_t id) override {
    session = id;
    return {1};
  }
  bool Join(const TransportOffer& o) override {
    return o.session == session && o.offer_bytes == Bytes{1};
  }
  PrecheckReply Check(const Precheck& p) override {
    return {p.txn_id, p.base_model_id != "refused", 100, {}};
  }
  Preparation Prepare(const PrepareSwap& p, Deadline) override {
    held = 42;
    if (p.txn_id == 1) {
      if (fault == Fault::kLoad || fault == Fault::kMemory)
        return SwapAbort{1, fault == Fault::kLoad ? "load" : "memory"};
      if (fault == Fault::kPollOnce && ticks++ == 0) return std::monostate{};
      if (fault == Fault::kTimeout) return std::monostate{};
      if (fault == Fault::kProgress && ticks < 6) {
        std::this_thread::sleep_for(15ms);
        return SwapProgress{1, ++ticks, 6};
      }
    }
    return SwapReady{p.txn_id,
                     rank,
                     p.base_model_id,
                     p.assignment_sha256,
                     "artifact",
                     "layout",
                     fault == Fault::kHash && p.txn_id == 1 ? "bad" : "schema",
                     rank ? 80U : 100U,
                     rank ? 4U : 2U,
                     session};
  }
  bool MatchesShard(const SwapReady& r) override {
    return r.artifact_digest == "artifact" && r.state_layout_hash == "layout";
  }
  void Commit(const SwapCommit& c) override {
    capacity = c;
    ++commits;
    held = 0;
  }
  SwapAbortAck Abort(const SwapAbort& a) override {
    ++aborts;
    if (leak) return {a.txn_id, 0, {0, held}};
    return {a.txn_id, std::exchange(held, 0), {0}};
  }
  PhaseVote Vote(const PhaseBegin& p, const Record&) override {
    return {p.phase_id, fault != Fault::kVote, {}, {}, schedule};
  }
  PhaseDone Execute(const PhaseBegin& p, const Record&) override {
    ++executions;
    std::this_thread::sleep_for(delay);
    if (wait_for_abort) EXPECT_TRUE(wake.try_acquire_for(1s));
    if (fail_step) return {p.phase_id, false, 0, "injected execution failure"};
    return {p.phase_id, true, 12, {}};
  }
  void AbortCollective() override {
    if (!collective_aborted) wake.release();
    collective_aborted = true;
  }
  void StopIntakeAndDrain() override { drained = true; }
};
PrepareSwap Request(std::uint64_t id) { return {id, "model", "assignment", id}; }
PhaseBegin Step() {
  StepRecord step{.rows = 1,
                  .outputs = 1,
                  .batch = 1,
                  .greedy = true,
                  .phase = execution::Phase::kDecode,
                  .token_ids = {1},
                  .positions = {0},
                  .slot_ids = {0},
                  .top_p = 1,
                  .pair_entry_ids = {42},
                  .positions_hash = 11,
                  .segment_rows = {1},
                  .segment_outputs = {1},
                  .read_cells = {256},
                  .flags = {3},
                  .history_digest = std::string(64, 'a'),
                  .txn_id = 2};
  return {2, 0, "schedule", 11, *EncodeRecord(step)};
}
void Cycle(PairTransport& root, PairTransport& peer, Fault fault) {
  Rank a(0), b(1);
  b.fault = fault;
  Follower follower(b, {"build", 2}, 1s);
  std::jthread worker([&] { EXPECT_TRUE(follower.Run(peer, 2s)); });
  Conductor c(a, {"build", 1}, 1s);
  ASSERT_TRUE(c.Rendezvous(root, 9));
  ASSERT_TRUE(c.Ping(7));
  ASSERT_TRUE(c.Swap(Request(1)));
  EXPECT_EQ(c.Phase(Step()), fault != Fault::kVote);
  if (fault == Fault::kVote) {
    EXPECT_TRUE(c.pair_ready() && c.active());
    EXPECT_TRUE(c.Ping(8));
    EXPECT_TRUE(c.Swap(Request(3)));
  }
  EXPECT_TRUE(c.Shutdown());
  worker.join();
  EXPECT_TRUE(a.drained && b.drained);
  EXPECT_EQ(a.capacity, (SwapCommit{fault == Fault::kVote ? 3U : 1U, 80, 2}));
  EXPECT_EQ(a.capacity, b.capacity);
  EXPECT_EQ(a.executions, fault == Fault::kVote ? 0 : 1);
  EXPECT_EQ(a.executions, b.executions);
}
TEST(PairConductor, FakeCycle) {
  Channel ch;
  Cycle(ch.root, ch.peer, Fault::kNone);
}
TEST(PairConductor, VoteRefusal) {
  Channel ch;
  Cycle(ch.root, ch.peer, Fault::kVote);
  EXPECT_EQ(ch.root.go, 0);
}
TEST(PairConductor, Loopback) {
  config::DevPair cfg;
  cfg.enabled = true;
  cfg.peer = "127.0.0.1:42000";
  std::unique_ptr<TcpPairLink> listener;
  for (int port = 42001; port < 42101 && !listener; ++port) {
    cfg.listen = "127.0.0.1:" + std::to_string(port);
    listener = TcpPairLink::Listen(cfg);
  }
  ASSERT_TRUE(listener);
  std::swap(cfg.listen, cfg.peer);
  cfg.rank = 1;
  auto peer = TcpPairLink::Connect(cfg, Clock::now() + 1s);
  ASSERT_TRUE(peer);
  auto root = listener->Accept(Clock::now() + 1s);
  ASSERT_TRUE(root);
  Cycle(*root, *peer, Fault::kNone);
}
TEST(PairConductor, RollbackAndRetry) {
  for (auto fault :
       {Fault::kLoad, Fault::kMemory, Fault::kHash, Fault::kTimeout, Fault::kProgress}) {
    for (int rank : {0, 1}) {
      SCOPED_TRACE(rank);
      SCOPED_TRACE(static_cast<int>(fault));
      Channel ch;
      Rank a(0), b(1);
      (rank ? b : a).fault = fault;
      Follower follower(b, {"build", 2}, 75ms);
      std::jthread worker([&] { EXPECT_TRUE(follower.Run(ch.peer, 2s)); });
      Conductor c(a, {"build", 1}, 75ms);
      ASSERT_TRUE(c.Rendezvous(ch.root, 9));
      if (fault == Fault::kProgress)
        EXPECT_TRUE(c.Swap(Request(1)));
      else {
        EXPECT_FALSE(c.Swap(Request(1)));
        ASSERT_TRUE(c.local_release());
        ASSERT_TRUE(c.peer_release());
        EXPECT_EQ(a.held, 0U);
        EXPECT_TRUE(c.pair_ready());
        EXPECT_FALSE(c.peer_held());
        ASSERT_TRUE(c.Swap(Request(2)));
      }
      EXPECT_TRUE(c.Shutdown());
      worker.join();
      EXPECT_EQ(b.held, 0U);
      EXPECT_EQ(a.commits, 1);
      EXPECT_EQ(b.commits, 1);
      EXPECT_EQ(a.aborts, fault == Fault::kProgress ? 0 : 1);
      EXPECT_EQ(a.aborts, b.aborts);
    }
  }
}
TEST(PairConductor, MissingAckFencesUntilNewIncarnation) {
  Rank a(0);
  a.fault = Fault::kLoad;
  Conductor c(a, {"build", 1}, 75ms);
  for (std::uint64_t session : {1U, 2U, 3U}) {
    Channel ch;
    Rank b(1);
    ch.peer.drop_ack = true;
    Follower follower(b, {"build", session == 3 ? 3U : 2U}, 250ms);
    std::jthread worker([&] { follower.Run(ch.peer, 1s); });
    if (session == 1) {
      ASSERT_TRUE(c.Rendezvous(ch.root, session));
      EXPECT_FALSE(c.Swap(Request(1)));
    } else if (session == 2)
      EXPECT_FALSE(c.Rendezvous(ch.root, session));
    else {
      ASSERT_TRUE(c.Rendezvous(ch.root, session));
      EXPECT_FALSE(c.peer_held());
      EXPECT_TRUE(c.Swap(Request(2)));
      EXPECT_TRUE(c.Shutdown());
      break;
    }
    EXPECT_TRUE(c.peer_held());
    EXPECT_FALSE(c.pair_ready());
    EXPECT_FALSE(c.Swap(Request(2)));
    ch.root.Close();
  }
}
TEST(PairConductor, DisconnectDuringPreparation) {
  Channel ch;
  ch.peer.disconnect = true;
  Rank a(0), b(1);
  Follower follower(b, {"build", 2}, 1s);
  std::jthread worker([&] { EXPECT_FALSE(follower.Run(ch.peer, 2s)); });
  Conductor c(a, {"build", 1}, 1s);
  ASSERT_TRUE(c.Rendezvous(ch.root, 9));
  EXPECT_FALSE(c.Swap(Request(1)));
  worker.join();
  EXPECT_FALSE(c.pair_ready());
  EXPECT_TRUE(c.peer_held());
  EXPECT_EQ(a.held, 0U);
  EXPECT_EQ(b.held, 0U);
  EXPECT_EQ(a.commits + b.commits, 0);
}
TEST(PairConductor, LateRelease) {
  Channel ch;
  Rank a(0), b(1);
  a.fault = Fault::kMemory;
  ch.peer.drop_ack = true;
  Follower follower(b, {"build", 2}, 1s);
  std::jthread worker([&] { EXPECT_TRUE(follower.Run(ch.peer, 2s)); });
  Conductor c(a, {"build", 1}, 75ms);
  ASSERT_TRUE(c.Rendezvous(ch.root, 9));
  EXPECT_FALSE(c.Swap(Request(1)));
  ASSERT_TRUE(c.peer_held());
  {
    std::lock_guard lock(ch.a.mutex);
    ch.a.queue.push_back(SwapAbortAck{1, 0, {42}});
  }
  EXPECT_FALSE(c.AwaitRelease());
  EXPECT_TRUE(c.peer_held());
  EXPECT_FALSE(c.pair_ready());
  ch.peer.DeliverAck();
  EXPECT_TRUE(c.AwaitRelease());
  EXPECT_TRUE(c.Swap(Request(2)));
  EXPECT_TRUE(c.Shutdown());
}
TEST(PairConductor, ProgressWatermarkSurvivesPreparation) {
  Channel ch;
  Rank b(1);
  b.fault = Fault::kPollOnce;
  Follower follower(b, {"build", 2}, 1s);
  ch.b.queue = {Hello{kProtocol, "build", 0, 1, 2},
                TransportOffer{1, {1}},
                PairUp{1},
                Precheck{1, "model", "assignment"},
                Request(1),
                SwapProgress{1, 5, 10},  // consumed while local preparation is pending
                SwapProgress{1, 5, 10},
                SwapProgress{1, 4, 10},
                SwapCommit{1, 80, 2},
                Stop{"done"}};
  ASSERT_TRUE(follower.Run(ch.peer, 1s));
  const auto& deadlines = ch.peer.deadlines;
  ASSERT_EQ(deadlines.size(), 10U);
  EXPECT_EQ(deadlines[6], deadlines[7]);
  EXPECT_EQ(deadlines[7], deadlines[8]);
}
TEST(PairConductor, LocalLeakSurvivesPeerRestart) {
  Channel ch, replacement;
  Rank a(0), b(1);
  a.fault = Fault::kLoad;
  a.leak = true;
  Follower follower(b, {"build", 2}, 1s);
  std::jthread worker([&] { follower.Run(ch.peer, 2s); });
  Conductor c(a, {"build", 1}, 1s);
  ASSERT_TRUE(c.Rendezvous(ch.root, 1));
  EXPECT_FALSE(c.Swap(Request(1)));
  ASSERT_TRUE(c.peer_release());
  EXPECT_FALSE(c.pair_ready());
  EXPECT_TRUE(c.peer_held());
  EXPECT_FALSE(c.Swap(Request(2)));
  ch.root.Close();
  worker.join();
  Follower fresh(b, {"build", 3}, 1s);
  std::jthread restarted([&] { fresh.Run(replacement.peer, 2s); });
  EXPECT_FALSE(c.Rendezvous(replacement.root, 2));
  EXPECT_FALSE(c.pair_ready());
  replacement.root.Close();
}
TEST(PairConductor, RestartReusesSessionOnlyAfterCleanRelease) {
  for (bool leak : {false, true}) {
    Rank b(1);
    b.fault = Fault::kLoad;
    b.leak = leak;
    Follower follower(b, {"build", 2}, 1s);
    for (auto incarnation : {1U, 3U}) {
      Channel ch;
      Rank a(0);
      Conductor c(a, {"build", incarnation}, 150ms);
      std::jthread worker([&] { follower.Run(ch.peer, 2s); });
      if (incarnation == 1) {
        ASSERT_TRUE(c.Rendezvous(ch.root, 1));
        EXPECT_FALSE(c.Swap(Request(1)));
        EXPECT_EQ(c.pair_ready(), !leak);
        ch.root.Close();
        worker.join();
        b.fault = Fault::kNone;
      } else if (leak) {
        EXPECT_FALSE(c.Rendezvous(ch.root, 1));
        EXPECT_FALSE(c.pair_ready());
        EXPECT_FALSE(c.Swap(Request(1)));
        ch.root.Close();
      } else {
        ASSERT_TRUE(c.Rendezvous(ch.root, 1));
        EXPECT_TRUE(c.Swap(Request(1)));
        EXPECT_TRUE(c.Shutdown());
      }
    }
  }
}
TEST(PairConductor, PrecheckAndOversizePreserveOutgoingPhase) {
  Channel ch;
  Rank a(0), b(1);
  Follower follower(b, {"build", 2}, 1s);
  std::jthread worker([&] { EXPECT_TRUE(follower.Run(ch.peer, 2s)); });
  Conductor c(a, {"build", 1}, 1s);
  ASSERT_TRUE(c.Rendezvous(ch.root, 1));
  ASSERT_TRUE(c.Swap(Request(1)));
  auto refused = Request(2);
  refused.base_model_id = "refused";
  EXPECT_FALSE(c.Swap(refused));
  auto step = Step();
  step.phase_id = 3;
  step.schedule_digest.resize(kMaxPayload - step.step_record_bytes.size(), 'x');
  EXPECT_FALSE(c.Phase(step));
  EXPECT_TRUE(c.pair_ready());
  step.schedule_digest = "schedule";
  EXPECT_TRUE(c.Phase(step));
  EXPECT_TRUE(c.Shutdown());
  worker.join();
  EXPECT_EQ(a.executions, 1);
  EXPECT_EQ(b.executions, 1);
}
TEST(PairConductor, LongLocalExecutionDoesNotConsumeCompletionTimeout) {
  Channel ch;
  Rank a(0), b(1);
  a.delay = 150ms;
  b.delay = 175ms;
  Follower follower(b, {"build", 2}, 1s);
  std::jthread worker([&] { EXPECT_TRUE(follower.Run(ch.peer)); });
  Conductor root(a, {"build", 1}, 100ms);
  ASSERT_TRUE(root.Rendezvous(ch.root, 1));
  ASSERT_TRUE(root.Swap(Request(1)));
  auto step = Step();
  step.schedule_digest = "paired step";
  EXPECT_TRUE(root.Phase(step));
  EXPECT_TRUE(root.Shutdown());
  worker.join();
  EXPECT_FALSE(a.collective_aborted);
}
TEST(PairConductor, ParallelScheduleMismatchCancelsWithoutSubmission) {
  Channel ch;
  Rank a(0), b(1);
  b.schedule = "different";
  Follower follower(b, {"build", 2}, 2s);
  std::jthread worker([&] { EXPECT_TRUE(follower.Run(ch.peer)); });
  Conductor root(a, {"build", 1}, 2s);
  ASSERT_TRUE(root.Rendezvous(ch.root, 1));
  ASSERT_TRUE(root.Swap(Request(1)));
  auto step = Step();
  step.schedule_digest = "paired step";
  EXPECT_FALSE(root.Phase(step));
  EXPECT_TRUE(root.Ping(3));
  EXPECT_TRUE(root.Shutdown());
  worker.join();
  EXPECT_EQ(a.executions, 0);
  EXPECT_EQ(b.executions, 0);
}
TEST(PairConductor, FailedFollowerWakesExecutingRootAndReportsError) {
  Channel ch;
  Rank a(0), b(1);
  a.wait_for_abort = true;
  b.fail_step = true;
  Follower follower(b, {"build", 2}, 2s);
  std::jthread worker([&] { EXPECT_FALSE(follower.Run(ch.peer)); });
  Conductor root(a, {"build", 1}, 2s);
  ASSERT_TRUE(root.Rendezvous(ch.root, 1));
  ASSERT_TRUE(root.Swap(Request(1)));
  auto step = Step();
  step.schedule_digest = "paired step";
  testing::internal::CaptureStderr();
  EXPECT_FALSE(root.Phase(step));
  worker.join();
  auto errors = testing::internal::GetCapturedStderr();
  EXPECT_NE(errors.find("injected execution failure"), std::string::npos);
  EXPECT_EQ(a.executions, 1);
  EXPECT_TRUE(a.collective_aborted);
}
TEST(PairConductor, LostEchoAbortsCollective) {
  Channel ch;
  ch.peer.lose_echo = true;
  Rank a(0), b(1);
  Follower follower(b, {"build", 2}, 1s);
  std::jthread worker([&] { EXPECT_FALSE(follower.Run(ch.peer, 2s)); });
  Conductor c(a, {"build", 1}, 1s);
  ASSERT_TRUE(c.Rendezvous(ch.root, 1));
  ASSERT_TRUE(c.Swap(Request(1)));
  EXPECT_FALSE(c.Phase(Step()));
  EXPECT_FALSE(c.pair_ready());
  EXPECT_TRUE(a.collective_aborted);
  EXPECT_EQ(a.executions, 0);
}
TEST(PairConductor, FollowerFenceFailureWithholdsStopAck) {
  Channel ch;
  Rank a(0), b(1);
  b.fence_ok = false;
  Follower peer(b, {"build", 2}, 1s);
  std::jthread worker([&] { EXPECT_FALSE(peer.Run(ch.peer)); });
  Conductor root(a, {"build", 1}, 1s);
  EXPECT_TRUE(root.Rendezvous(ch.root, 9));
  EXPECT_FALSE(root.Shutdown());
}
TEST(PairConductor, ShutdownWithoutLink) {
  Rank a(0);
  Conductor c(a, {"build", 1});
  EXPECT_TRUE(c.Shutdown());
  EXPECT_TRUE(a.drained);
}
TEST(PairConductor, ShutdownIgnoresLateRelease) {
  Channel ch;
  Rank a(0), b(1);
  a.fault = Fault::kLoad;
  ch.peer.drop_ack = true;
  Follower follower(b, {"build", 2}, 1s);
  std::jthread worker([&] { EXPECT_TRUE(follower.Run(ch.peer, 2s)); });
  Conductor c(a, {"build", 1}, 100ms);
  ASSERT_TRUE(c.Rendezvous(ch.root, 1));
  EXPECT_FALSE(c.Swap(Request(1)));
  ch.peer.DeliverAck();
  EXPECT_TRUE(c.Shutdown());
}
TEST(PairConductor, StaleMessages) {
  Channel ch;
  Rank a(0), b(1);
  Follower follower(b, {"build", 2}, 1s);
  std::jthread worker([&] { EXPECT_TRUE(follower.Run(ch.peer, 2s)); });
  Conductor c(a, {"build", 1}, 1s);
  ASSERT_TRUE(c.Rendezvous(ch.root, 9));
  ASSERT_TRUE(c.Swap(Request(1)));
  EXPECT_FALSE(c.Swap(Request(1)));
  ch.root.Send(SwapCommit{1, 80, 2}, {});
  ch.root.Send(SwapProgress{1, 1, 2}, {});
  ch.root.Send(SwapAbort{1, "late"}, {});
  SwapReady old;
  old.txn_id = 1;
  ch.peer.Send(old, {});
  ASSERT_TRUE(c.Swap(Request(2)));
  EXPECT_TRUE(c.Shutdown());
  worker.join();
  EXPECT_EQ(b.commits, 2);
  EXPECT_EQ(b.aborts, 0);
}
}  // namespace
}  // namespace llmp::runtime::pair
