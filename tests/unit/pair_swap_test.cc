// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "engine/file_transfers.h"
#include "llm_fixture.h"
#include "pair_channel.h"
#include "providers/fake/fake_collective.h"
#include "runtime/pair_serving.h"
#include "spill_fixture.h"
namespace llmp::runtime::pair {
namespace {
using namespace test_support::llm_fixture;
TEST(PairSwap, SessionLossPreservesTerminalAndErroredFrames) {
  struct Frame {
    bool done = false;
    std::optional<api::Error> error;
    bool terminal() const { return done; }
  };
  for (std::uint16_t current : std::array<std::uint16_t, 2>{0, 4}) {
    Frame done{true, {}}, active, failed{false, api::Error{}};
    std::array<Frame*, 4> cohort{&done, nullptr, &active, &failed};
    EXPECT_FALSE(LoseCohort(3, 3, cohort));
    EXPECT_FALSE(active.error);
    EXPECT_TRUE(LoseCohort(3, current, cohort));
    EXPECT_FALSE(done.error);
    EXPECT_EQ(failed.error->status, 400);
    ASSERT_TRUE(active.error);
    EXPECT_EQ(active.error->status, 503);
  }
}
struct Inject final : ServingHooks {
  using ServingHooks::ServingHooks;
  std::atomic<unsigned> fault{};
  std::atomic<bool> predicted_pair{}, predicted_decode{};
  PhaseVote Vote(const PhaseBegin& p, const Record& r) override {
    if (fault == 5 && std::holds_alternative<StepRecord>(r)) {
      fault = 0;
      auto wrong = p;
      ++wrong.seq_base;
      return ServingHooks::Vote(wrong, r);
    }
    if (fault == 3 && std::holds_alternative<StepRecord>(r)) {
      fault = 0;
      return {p.phase_id, false, "injected pre-Go refusal"};
    }
    if (auto* s = std::get_if<StepRecord>(&r); s && !s->ahead.empty()) {
      auto hints = std::span(s->ahead);
      while (hints.size() >= 3 && hints[2] <= (hints.size() - 3) / 6) {
        if (hints[1] & 4U) predicted_decode = true;
        hints = hints.subspan(3 + 6 * hints[2]);
        if (!hints.empty()) predicted_pair = true;
      }
    }
    return ServingHooks::Vote(p, r);
  }
  PhaseDone Execute(const PhaseBegin& p, const Record& r) override {
    auto result = ServingHooks::Execute(p, r);
    if (fault == 4 && std::holds_alternative<StateRecord>(r)) {
      fault = 0;
      result.ok = false;
      result.error = "injected post-Go failure";
    }
    return result;
  }
  Status Load(std::span<const catalog::ExtentId> ids) override {
    if (fault == 1) {
      fault = 0;
      auto partial = ServingHooks::Load(ids.first(ids.size() / 2));
      if (!partial) return partial;
      return std::unexpected("injected load failure");
    }
    return ServingHooks::Load(ids);
  }
  Status Admit(const catalog::Closure& c) override {
    if (fault.exchange(0) == 2) return std::unexpected("injected admission failure");
    return ServingHooks::Admit(c);
  }
};
struct Side : LlmFixture {
  void TestBody() override {}
  using LlmFixture::BranchAt;
  using LlmFixture::Close;
  using LlmFixture::JoinedTurn;
  using LlmFixture::llm_;
  using LlmFixture::node_;
  using LlmFixture::Open;
  using LlmFixture::Turn;
  void NativeDraft() { native_outputs_ = true; }
  void ReplicateDraft() { replicated_draft_ = true; }
  void UseExtents() {
    cell_bytes_ = 8192;
    extent_layouts_ = true;
  }
  ts::FakeStepSource* first_source = nullptr;
  std::unique_ptr<Llm> second;
  std::unique_ptr<Inject> hooks;
  std::atomic<Served*> current{};
  catalog::Occupancy baseline;
  void Init(unsigned rank, providers::fake::FakeFabric* fabric = nullptr, bool speculative = false,
            unsigned width = 0) {
    if (width) slot_count_ = width;
    entry_.name = "A";
    spec_ = base::Sha256().Update(std::string_view("pair")).Finish();
    roles_.spill =
        fs::path(std::getenv("LLMP_TEST_SCRATCH")) / std::format("pair-{}-{}", ::getpid(), rank);
    fs::create_directories(roles_.spill);
    node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
        .compute_streams = 2, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
    ASSERT_TRUE(node_->Open());
    std::shared_ptr<providers::CollectiveProvider> provider;
    if (fabric) {
      provider = std::make_shared<providers::fake::FakeCollectiveProvider>(*fabric, rank);
      ASSERT_TRUE(node_->CommunicationPool(provider));
    }
    auto fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();
    recurrent_commit_ = speculative;
    if (speculative || width) collective_ = provider.get();
    llm_ =
        std::make_unique<Llm>(*node_, entry_, Settings(speculative), roles_, 0, Build(speculative));
    auto other = entry_;
    other.name = "B";
    second = std::make_unique<Llm>(*node_, other, Settings(false), roles_, 1, Build(false));
    ASSERT_TRUE(llm_->Setup());
    first_source = source_;
    ASSERT_TRUE(second->Setup());
    ASSERT_TRUE(node_->MapWorkspace(llm_->activations_needed(),
                                    std::max(llm_->pool_needed(), kExtent), 16 * kExtent));
    ASSERT_TRUE(node_->Start(base::Bytes(fixed + 128 * kExtent)));
    ASSERT_TRUE(llm_->Register() && second->Register());
    node_->Run();
    ASSERT_TRUE(llm_->Bind() && second->Bind());
    baseline = node_->catalog().OccupancyOf(node_->domain());
    hooks = std::make_unique<Inject>(*node_, rank, [this](Served* m) { current = m; });
    hooks->collective = std::move(provider);
    for (auto* m : {llm_.get(), second.get()}) {
      ASSERT_TRUE(
          hooks->Add({m,
                      {0, rank, m == llm_.get() ? "A" : "B", "assignment", std::to_string(rank),
                       "layout", "io", native_outputs_ ? m->context() : 512 - rank,
                       width ? width : (rank == 1 ? 1U : 2U), 0}}));
    }
  }
  void Check() {
    EXPECT_EQ(current.load(), nullptr);
    EXPECT_TRUE(node_->Call(
        [&]() -> Status {
          auto live = node_->catalog().OccupancyOf(node_->domain());
          EXPECT_EQ(live.by_class, baseline.by_class);
          EXPECT_EQ(live.held, baseline.held);
          return node_->catalog().CheckInvariants();
        },
        "pair invariants"));
  }
  void Finish() {
    std::array<en::PagedModel*, 2> models{&llm_->paged(), &second->paged()};
    EXPECT_TRUE(node_->TearDown(models));
    hooks.reset();
    second.reset();
    llm_.reset();
    node_.reset();
    fs::remove_all(roles_.spill);
  }
};
template <std::size_t N>
void Joined(bool speculative, bool stagger = false, bool grow = false) {
  providers::fake::FakeFabric fabric;
  Side a, b;
  ASSERT_NO_FATAL_FAILURE(a.Init(0, &fabric, speculative, N));
  ASSERT_NO_FATAL_FAILURE(b.Init(1, &fabric, speculative, N));
  Channel link;
  Conductor root(*a.hooks, {"build", 1}, 5s);
  Follower peer(*b.hooks, {"build", 2}, 5s);
  std::jthread worker([&] { EXPECT_TRUE(peer.Run(link.peer)); });
  EXPECT_TRUE(root.Rendezvous(link.root, 3));
  std::uint64_t seq = 1;
  EXPECT_TRUE(root.Swap({seq, "A", "assignment", seq}));
  const auto before = b.llm_->runner().activation_bytes();
  if (grow) b.first_source->options().extra_activation_bytes = 2 * kExtent;
  auto& runner = a.llm_->runner();
  std::set<planner::Phase> joined;
  runner.SetStepCoordinator([&](const en::StepRequest& request) {
    auto result = a.hooks->RunStep(root, seq, request);
    if (!result)
      ADD_FAILURE() << result.error().what;
    else if (request.shape.segments.size() == N)
      joined.insert(request.shape.phase);
    return result;
  });
  runner.SetStateCoordinator([&](auto action, auto ids, auto keep) {
    return a.hooks->CoordinateState(root, seq, action, ids, keep);
  });
  std::array<std::vector<std::int32_t>, N> prompts;
  std::array<Generation, N> outputs;
  for (unsigned i = 0; i < N; ++i)
    prompts[i] = Prompt(grow ? 160 : 32, static_cast<std::int32_t>(i) + 3);
  a.JoinedTurn(prompts, outputs, stagger);
  if (grow) {
    EXPECT_GT(b.llm_->runner().activation_bytes(), before);
    EXPECT_TRUE(b.hooks->predicted_pair);
    // PreparePrompt has no generation budget. Give a continuation session
    // an explicit budget to exercise the first decode prediction.
    a.Open({&a.BranchAt(0)});
    auto continuation = a.BranchAt(0).history();
    std::vector<std::int32_t> tokens(continuation.begin(), continuation.end());
    tokens.push_back(outputs[0].tokens.back());
    auto prompt = a.BranchAt(0).BeginPrompt(tokens);
    EXPECT_TRUE(prompt);
    if (prompt) {
      (*prompt)->SetContinuationRows(3, false);
      while (!(*prompt)->done()) {
        if (!(*prompt)->Advance()) break;
      }
      EXPECT_TRUE((*prompt)->Finish());
    }
    a.Close();
    EXPECT_TRUE(b.hooks->predicted_decode);
  }
  EXPECT_TRUE(joined.contains(speculative ? planner::Phase::kVerify : planner::Phase::kDecode));
  if (speculative) EXPECT_TRUE(joined.contains(planner::Phase::kDraft));
  for (unsigned i = 0; i < N; ++i) {
    if (stagger && i + 1 < N) {
      EXPECT_LT(outputs[i].tokens.size(), 16U);
      EXPECT_EQ(outputs[i].tokens,
                Chain(prompts[i], static_cast<unsigned>(outputs[i].tokens.size())));
    } else
      EXPECT_EQ(outputs[i].tokens, Chain(prompts[i], 16));
    if (speculative) EXPECT_LT(outputs[i].accepted, outputs[i].drafted);
    EXPECT_EQ(a.BranchAt(i).history(), b.BranchAt(i).history());
    EXPECT_EQ(runner.slots().positions(i), b.llm_->runner().slots().positions(i));
  }
  runner.SetStepCoordinator({});
  runner.SetStateCoordinator({});
  EXPECT_TRUE(root.Shutdown());
  worker.join();
  a.Finish();
  b.Finish();
}
template <std::size_t N>
void JoinedVerify(bool disconnect = true) {
  providers::fake::FakeFabric fabric;
  Side a, b;
  ASSERT_NO_FATAL_FAILURE(a.Init(0, &fabric, true, N));
  ASSERT_NO_FATAL_FAILURE(b.Init(1, &fabric, true, N));
  Channel link;
  Conductor root(*a.hooks, {"build", 1}, 5s);
  Follower peer(*b.hooks, {"build", 2}, 5s);
  std::jthread worker([&] { EXPECT_EQ(peer.Run(link.peer), !disconnect); });
  EXPECT_TRUE(root.Rendezvous(link.root, 3));
  std::uint64_t seq = 1;
  EXPECT_TRUE(root.Swap({seq, "A", "assignment", seq}));
  auto& runner = a.llm_->runner();
  runner.SetStepCoordinator(
      [&](const en::StepRequest& request) { return a.hooks->RunStep(root, seq, request); });
  runner.SetStateCoordinator([&](auto action, auto ids, auto keep) {
    return a.hooks->CoordinateState(root, seq, action, ids, keep);
  });
  std::vector<Llm::Branch*> branches;
  std::array<en::SegmentWork, N> work{};
  const std::array<std::int32_t, 4> proposal{7, 11, 23, 36};
  auto shape = Wide(0, pl::Phase::kVerify, 4, 256, 256, N);
  for (unsigned i = 0; i < N; ++i) {
    branches.push_back(&a.BranchAt(i));
    shape.segments[i].past = 0;
    work[i].tokens = proposal;
  }
  a.Open(branches);
  auto verified = runner.RunStep({.shape = shape, .work = work, .advance = false, .ahead = {}});
  EXPECT_TRUE(verified) << (verified ? "" : verified.error().what);
  if (!disconnect) {
    using enum en::ModelRunner::StateAction;
    for (unsigned i = 0; i < N; ++i) {
      const std::array<std::uint32_t, 1> id{i};
      const auto keep = i + 1;
      EXPECT_TRUE(b.node_->InRequest(b.llm_->paged().stream()));
      EXPECT_TRUE(runner.ApplyState(kAccept, id, keep));
      EXPECT_TRUE(b.node_->InRequest(b.llm_->paged().stream()));
      EXPECT_TRUE(a.llm_->RecordFollowerTokens(i, 0, std::span(proposal).first(keep)));
      EXPECT_EQ(a.BranchAt(i).history(), b.BranchAt(i).history());
      EXPECT_EQ(runner.slots().positions(i), keep);
      EXPECT_EQ(b.llm_->runner().slots().positions(i), keep);
    }
    a.Close();
    runner.SetStepCoordinator({});
    runner.SetStateCoordinator({});
    EXPECT_TRUE(root.Shutdown());
    worker.join();
    a.Finish();
    b.Finish();
    return;
  }
  link.root.Close();
  worker.join();
  const std::array<std::uint32_t, 1> first{0};
  EXPECT_FALSE(runner.ApplyState(en::ModelRunner::StateAction::kAccept, first, 2));
  EXPECT_FALSE(root.pair_ready());
  for (auto* side : {&a, &b}) {
    EXPECT_FALSE(side->node_->InRequest(side->llm_->paged().stream()));
    for (unsigned i = 0; i < N; ++i) EXPECT_FALSE(side->llm_->runner().slots().verify_pending(i));
  }
  Channel next;
  Follower restarted(*b.hooks, {"build", 4}, 5s);
  std::jthread replacement([&] { EXPECT_TRUE(restarted.Run(next.peer)); });
  EXPECT_TRUE(root.Rendezvous(next.root, 5));
  ++seq;
  EXPECT_TRUE(root.Swap({seq, "A", "assignment", seq}));
  std::array<std::vector<std::int32_t>, N> prompts;
  std::array<Generation, N> outputs;
  for (unsigned i = 0; i < N; ++i) prompts[i] = Prompt(32, static_cast<std::int32_t>(i) + 3);
  a.JoinedTurn(prompts, outputs);
  for (unsigned i = 0; i < N; ++i) EXPECT_EQ(outputs[i].tokens, Chain(prompts[i], 16));
  runner.SetStepCoordinator({});
  runner.SetStateCoordinator({});
  EXPECT_TRUE(root.Shutdown());
  replacement.join();
  a.Finish();
  b.Finish();
}
TEST(PairSwap, UnequalAcceptanceTwo) { JoinedVerify<2>(false); }
TEST(PairSwap, UnequalAcceptanceFour) { JoinedVerify<4>(false); }
TEST(PairSwap, LostJoinedVerifyTwo) { JoinedVerify<2>(); }
TEST(PairSwap, LostJoinedVerifyFour) { JoinedVerify<4>(); }
TEST(PairSwap, StaggeredCancellationTwo) { Joined<2>(false, true); }
TEST(PairSwap, StaggeredCancellationFour) { Joined<4>(false, true); }
TEST(PairSwap, JoinedPlainTwo) { Joined<2>(false); }
TEST(PairSwap, FollowerVoteGrowsActivationWorkspace) { Joined<4>(false, false, true); }
TEST(PairSwap, JoinedPlainFour) { Joined<4>(false); }
TEST(PairSwap, JoinedSpeculativeTwo) { Joined<2>(true); }
TEST(PairSwap, JoinedSpeculativeFour) { Joined<4>(true); }
TEST(PairSwap, SpeculativeTurnPublishesOnlyAcceptedHistory) {
  providers::fake::FakeFabric fabric;
  Side a, b;
  ASSERT_NO_FATAL_FAILURE(a.Init(0, &fabric, true));
  ASSERT_NO_FATAL_FAILURE(b.Init(1, &fabric, true));
  Channel link;
  Conductor root(*a.hooks, {"build", 1}, 5s);
  Follower peer(*b.hooks, {"build", 2}, 5s);
  std::jthread worker([&] { EXPECT_FALSE(peer.Run(link.peer)); });
  EXPECT_TRUE(root.Rendezvous(link.root, 3));
  std::uint64_t seq = 1;
  EXPECT_TRUE(root.Swap({seq, "A", "assignment", seq}));
  auto& runner = a.llm_->runner();
  unsigned refusals = 0, catchups = 0;
  runner.SetStepCoordinator([&](const en::StepRequest& request) {
    auto result = a.hooks->RunStep(root, seq, request);
    if (!result) {
      ++refusals;
      ADD_FAILURE() << result.error().what;
    }
    if (request.shape.stage == kMtp && request.shape.rows() > 2) ++catchups;
    return result;
  });
  runner.SetStateCoordinator([&](auto action, auto ids, auto keep) {
    return a.hooks->CoordinateState(root, seq, action, ids, keep);
  });
  auto prompt = Prompt(32, 3);
  auto turn = a.Turn(0, prompt, 12);
  EXPECT_EQ(turn.out.tokens, Chain(prompt, 12));
  EXPECT_GT(turn.out.drafted, 0U);
  EXPECT_GT(catchups, 0U);
  auto next = a.BranchAt(0).history();
  const auto processed = next.size();
  next.push_back(19);
  auto resumed = a.Turn(0, next, 6);
  EXPECT_EQ(resumed.reused, processed);
  EXPECT_EQ(resumed.out.tokens, Chain(next, 6));
  EXPECT_EQ(a.BranchAt(0).history(), b.BranchAt(0).history());
  EXPECT_EQ(runner.slots().positions(0), b.llm_->runner().slots().positions(0));
  auto continuation = a.BranchAt(0).history();
  continuation.push_back(23);
  link.root.Close();
  worker.join();
  EXPECT_FALSE(root.Ping(++seq));
  b.Finish();
  Side fresh;
  ASSERT_NO_FATAL_FAILURE(fresh.Init(1, &fabric, true));
  Channel replacement;
  Follower restarted(*fresh.hooks, {"build", 4}, 5s);
  std::jthread rejoined([&] { EXPECT_TRUE(restarted.Run(replacement.peer)); });
  EXPECT_TRUE(root.Rendezvous(replacement.root, 5));
  EXPECT_TRUE(root.Swap({++seq, "A", "assignment", seq}));
  auto rebuilt = a.Turn(0, continuation, 6);
  EXPECT_EQ(rebuilt.reused, 0U);
  EXPECT_EQ(rebuilt.out.tokens, Chain(continuation, 6));
  EXPECT_EQ(a.BranchAt(0).history(), fresh.BranchAt(0).history());
  EXPECT_EQ(refusals, 0U);
  runner.SetStepCoordinator({});
  runner.SetStateCoordinator({});
  EXPECT_TRUE(root.Shutdown());
  rejoined.join();
  a.Finish();
  fresh.Finish();
}
TEST(PairSwap, DraftUsesMarginAtContextLimit) {
  providers::fake::FakeFabric fabric;
  Side a, b, control;
  for (auto* side : {&a, &b, &control}) side->NativeDraft();
  ASSERT_NO_FATAL_FAILURE(a.Init(0, &fabric, true));
  ASSERT_NO_FATAL_FAILURE(b.Init(1, &fabric, true));
  ASSERT_NO_FATAL_FAILURE(control.Init(2, nullptr, true));
  Channel link;
  Conductor root(*a.hooks, {"build", 1}, 5s);
  Follower peer(*b.hooks, {"build", 2}, 5s);
  std::jthread worker([&] { EXPECT_TRUE(peer.Run(link.peer)); });
  EXPECT_TRUE(root.Rendezvous(link.root, 3));
  std::uint64_t seq = 1;
  EXPECT_TRUE(root.Swap({seq, "A", "assignment", seq}));
  auto& runner = a.llm_->runner();
  bool used_margin = false;
  runner.SetStepCoordinator([&](const en::StepRequest& request) {
    for (const auto& segment : request.shape.segments)
      if (segment.past + segment.rows > a.llm_->usable_context()) used_margin = true;
    auto result = a.hooks->RunStep(root, seq, request);
    EXPECT_TRUE(result) << result.error().what;
    return result;
  });
  runner.SetStateCoordinator([&](auto action, auto ids, auto keep) {
    return a.hooks->CoordinateState(root, seq, action, ids, keep);
  });
  EXPECT_EQ(a.llm_->usable_context(), control.llm_->usable_context());
  auto prompt = Prompt(control.llm_->usable_context() - 3, 7);
  auto expected = control.Turn(0, prompt, 3);
  auto turn = a.Turn(0, prompt, 3);
  EXPECT_TRUE(used_margin);
  EXPECT_EQ(turn.out.tokens, expected.out.tokens);
  EXPECT_EQ(turn.out.drafted, expected.out.drafted);
  EXPECT_EQ(a.BranchAt(0).history(), b.BranchAt(0).history());
  runner.SetStepCoordinator({});
  runner.SetStateCoordinator({});
  EXPECT_TRUE(root.Shutdown());
  worker.join();
  a.Finish();
  b.Finish();
  control.Finish();
}
void ExerciseVerifyFailure(bool lose_link) {
  providers::fake::FakeFabric fabric;
  Side a, b, control;
  a.ReplicateDraft();
  b.ReplicateDraft();
  ASSERT_NO_FATAL_FAILURE(a.Init(0, &fabric, true));
  ASSERT_NO_FATAL_FAILURE(b.Init(1, &fabric, true));
  ASSERT_NO_FATAL_FAILURE(control.Init(2, nullptr, true));
  Channel link;
  Conductor root(*a.hooks, {"build", 1}, 5s);
  Follower peer(*b.hooks, {"build", 2}, 5s);
  std::jthread worker([&] { EXPECT_FALSE(peer.Run(link.peer)); });
  EXPECT_TRUE(root.Rendezvous(link.root, 3));
  std::uint64_t seq = 1;
  EXPECT_TRUE(root.Swap({seq, "A", "assignment", seq}));
  auto& runner = a.llm_->runner();
  runner.SetStepCoordinator(
      [&](const en::StepRequest& request) { return a.hooks->RunStep(root, seq, request); });
  runner.SetStateCoordinator([&](auto action, auto ids, auto keep) {
    return a.hooks->CoordinateState(root, seq, action, ids, keep);
  });
  a.Open({&a.BranchAt(0)});
  control.Open({&control.BranchAt(0)});
  auto run = [](Side& side, pl::Phase phase, std::span<const std::int32_t> tokens) {
    auto& r = side.llm_->runner();
    auto n = static_cast<std::uint32_t>(tokens.size());
    auto shape = Wide(0, phase, n, 256, 256, 1);
    shape.segments.front().past = r.slots().positions(0);
    if (phase == pl::Phase::kDraft) {
      shape.stage = kMtp;
      shape.read_align = 512;
      shape.segments.front().read_cells = 512;
    }
    const en::SegmentWork work{.tokens = tokens};
    return r.RunStep({.shape = shape,
                      .work = std::span(&work, 1),
                      .advance = phase == pl::Phase::kDecode,
                      .ahead = {}});
  };
  auto exercise = [&] {
    const std::array<std::uint32_t, 1> ids{0};
    const std::array<std::int32_t, 4> proposal{7, 11, 23, 36};
    using enum en::ModelRunner::StateAction;
    const std::array<std::int32_t, 1> seed{2};
    const auto before = seq;
    ASSERT_TRUE(runner.ApplyState(kSelect, ids));
    EXPECT_EQ(seq, before);
    auto shape = Wide(0, pl::Phase::kVerify, 4, 256, 256, 1);
    shape.segments.front().past = 0;
    for (const auto& work :
         {en::SegmentWork{.tokens = proposal, .sampled_verify = true},
          en::SegmentWork{.tokens = proposal, .sample = seed},
          en::SegmentWork{.tokens = proposal, .draft_stash_row = 0},
          en::SegmentWork{.tokens = proposal, .bytes = std::as_bytes(std::span(seed))},
          en::SegmentWork{.tokens = proposal, .positions = proposal},
          en::SegmentWork{.tokens = proposal, .output_rows = seed}}) {
      auto unsupported = a.hooks->RunStep(
          root, seq, {.shape = shape, .work = std::span(&work, 1), .advance = false, .ahead = {}});
      ASSERT_FALSE(unsupported);
      EXPECT_TRUE(unsupported.error().clean);
      EXPECT_EQ(unsupported.error().what, "unsupported paired inputs");
      EXPECT_EQ(seq, before);
    }
    // Fail after opening the follower request, then cancel a successful
    // follower vote by refusing on the conductor. Ping orders the cleanup.
    auto holdings = [&] {
      catalog::Occupancy live;
      EXPECT_TRUE(b.node_->Call(
          [&]() -> Status {
            live = b.node_->catalog().OccupancyOf(b.node_->domain());
            return b.node_->catalog().CheckInvariants();
          },
          "decode vote holdings"));
      return live.held;
    };
    const auto held = holdings();
    for (bool cancel : {false, true}) {
      if (cancel)
        a.hooks->fault = 3;
      else
        b.hooks->fault = 5;
      auto failed = run(a, pl::Phase::kDecode, seed);
      ASSERT_FALSE(failed);
      EXPECT_TRUE(failed.error().clean);
      ASSERT_TRUE(root.Ping(seq));
      EXPECT_FALSE(b.node_->InRequest(b.llm_->paged().stream()));
      EXPECT_EQ(holdings(), held);
    }
    ASSERT_TRUE(run(a, pl::Phase::kDecode, seed));
    ASSERT_TRUE(run(control, pl::Phase::kDecode, seed));
    ASSERT_TRUE(a.llm_->RecordFollowerTokens(0, 0, seed));
    b.hooks->fault = 3;
    auto refused = run(a, pl::Phase::kVerify, proposal);
    ASSERT_FALSE(refused);
    EXPECT_TRUE(refused.error().clean);
    EXPECT_FALSE(b.node_->InRequest(b.llm_->paged().stream()));
    EXPECT_TRUE(root.pair_ready() && root.active());
    for (auto* side : {&a, &b}) EXPECT_FALSE(side->llm_->runner().slots().verify_pending(0));
    for (std::uint32_t keep = 0; !lose_link && keep <= proposal.size(); ++keep) {
      SCOPED_TRACE(keep);
      auto past = runner.slots().positions(0);
      auto draft = run(a, pl::Phase::kDraft, proposal);
      ASSERT_TRUE(draft) << draft.error().what;
      EXPECT_TRUE(b.node_->InRequest(b.llm_->paged().stream()));
      auto verify = run(a, pl::Phase::kVerify, proposal);
      ASSERT_TRUE(verify) << verify.error().what;
      for (auto* side : {&a, &b}) {
        EXPECT_EQ(side->llm_->runner().slots().positions(0), past);
        EXPECT_EQ(side->BranchAt(0).history().size(), past);
      }
      auto verdict = runner.ApplyState(keep ? kAccept : kDiscard, ids, keep);
      ASSERT_TRUE(verdict) << Why(verdict);
      auto accepted = std::span(proposal).first(keep);
      ASSERT_TRUE(a.llm_->RecordFollowerTokens(0, past, accepted));
      for (auto token : accepted) {
        auto plain = run(control, pl::Phase::kDecode, std::span(&token, 1));
        ASSERT_TRUE(plain) << plain.error().what;
      }
      auto check = [&] {
        auto& ref = control.llm_->runner().slots();
        for (auto* side : {&a, &b}) {
          auto& slots = side->llm_->runner().slots();
          EXPECT_FALSE(slots.verify_pending(0));
          EXPECT_FALSE(slots.owed(0));
          EXPECT_EQ(slots.positions(0), ref.positions(0));
          EXPECT_EQ(side->BranchAt(0).history(), a.BranchAt(0).history());
          EXPECT_EQ(side->llm_->runner().SaveTapRows(0), control.llm_->runner().SaveTapRows(0));
          for (std::size_t stage = 0; stage < slots.stages(); ++stage) {
            for (auto& item : slots.layout(stage).items) {
              if (stage && !item.contract.target_writes) continue;
              const auto bytes = item.contract.kind == md::StateKind::kKv
                                     ? ref.positions(0) * item.contract.cell_bytes
                                     : item.bytes;
              auto data = [&](auto& owner) {
                return reinterpret_cast<const void*>(owner.live(0, stage).base(0) + item.offset);
              };
              EXPECT_EQ(std::memcmp(data(slots), data(ref), bytes), 0)
                  << stage << " " << item.contract.name;
            }
          }
        }
      };
      check();
      const std::array<std::int32_t, 1> continuation{42};
      auto resumed = run(a, pl::Phase::kDecode, continuation);
      ASSERT_TRUE(resumed) << resumed.error().what;
      auto expected = run(control, pl::Phase::kDecode, continuation);
      ASSERT_TRUE(expected) << expected.error().what;
      EXPECT_TRUE(std::ranges::equal(resumed->outputs.at(0), expected->outputs.at(0)));
      ASSERT_TRUE(a.llm_->RecordFollowerTokens(0, past + keep, continuation));
      check();
    }
    ASSERT_TRUE(run(a, pl::Phase::kVerify, proposal));
    if (lose_link)
      link.root.Close();
    else
      b.hooks->fault = 4;
    EXPECT_FALSE(runner.ApplyState(kAccept, ids, 2));
    EXPECT_FALSE(root.pair_ready());
    EXPECT_FALSE(root.active());
    EXPECT_FALSE(run(a, pl::Phase::kDecode, seed));
  };
  exercise();
  EXPECT_FALSE(a.node_->InRequest(a.llm_->paged().stream()));
  control.Close();
  if (root.pair_ready()) (void)root.Shutdown();
  worker.join();
  if (lose_link) {
    for (auto* side : {&a, &b}) EXPECT_FALSE(side->llm_->runner().slots().verify_pending(0));
    Channel next;
    Follower restarted(*b.hooks, {"build", 4}, 5s);
    std::jthread replacement([&] { EXPECT_TRUE(restarted.Run(next.peer)); });
    EXPECT_TRUE(root.Rendezvous(next.root, 5));
    ++seq;
    EXPECT_TRUE(root.Swap({seq, "A", "assignment", seq}));
    auto prompt = Prompt(32, 3);
    auto turn = a.Turn(0, prompt, 12);
    EXPECT_EQ(turn.out.tokens, Chain(prompt, 12));
    EXPECT_GT(turn.out.drafted, 0U);
    EXPECT_EQ(a.BranchAt(0).history(), b.BranchAt(0).history());
    EXPECT_TRUE(root.Shutdown());
    replacement.join();
  }
  runner.SetStepCoordinator({});
  runner.SetStateCoordinator({});
  a.Finish();
  b.Finish();
  control.Finish();
}
TEST(PairSwap, ForcedRejectionAtEveryDepth) { ExerciseVerifyFailure(false); }
TEST(PairSwap, LinkLostBeforeAcceptDiscardsVerifyAndReconnects) { ExerciseVerifyFailure(true); }
TEST(PairSwap, LiveHistoryOnlyAndRefusedSpill) {
  providers::fake::FakeFabric fabric;
  Side a, b;
  a.UseExtents();
  b.UseExtents();
  ASSERT_NO_FATAL_FAILURE(a.Init(0, &fabric));
  ASSERT_NO_FATAL_FAILURE(b.Init(1, &fabric));
  Dir d0(Scratch("budget-left")), d1(Scratch("budget-right"));
  auto settings = ::Settings(8);
  settings.slot_bytes = kExtent;
  settings.capacity_bytes = 8 * kExtent;
  auto left = spill::SpillStore::Open(d0.fd, settings);
  auto right = spill::SpillStore::Open(d1.fd, settings);
  ASSERT_TRUE(left && right);
  auto budget = Budget(), refused = Budget(1);
  auto io = std::make_unique<en::FileTransfers>(*a.node_);
  auto peer_io = std::make_unique<en::FileTransfers>(*b.node_);
  ASSERT_TRUE(io->Open(2, kExtent));
  ASSERT_TRUE(peer_io->Open(2, kExtent));
  a.hooks->store = left->get();
  b.hooks->store = right->get();
  a.llm_->set_entry_store(left->get(), &budget, {}, io.get());
  b.llm_->set_entry_store(right->get(), &refused, {}, peer_io.get());
  Channel link;
  Conductor root(*a.hooks, {"build", 1}, 5s);
  Follower peer(*b.hooks, {"build", 2}, 5s);
  std::jthread worker([&] { EXPECT_TRUE(peer.Run(link.peer)); });
  EXPECT_TRUE(root.Rendezvous(link.root, 3));
  std::uint64_t sequence = 1;
  EXPECT_TRUE(root.Swap({sequence, "A", "assignment", sequence}));
  a.llm_->SetPairStore("A", 0, [&](Verb v, const PairEntry& e) {
    return a.hooks->CoordinateEntry(root, sequence, v, e);
  });
  b.llm_->SetPairStore("A", 1, {});
  a.llm_->set_turn_checkpoints(true);
  auto first = Prompt(64, 3), other = first;
  other.back() += 1;
  // The fixture runs local fake kernels. Drive both slots to the same
  // position with distinct tokens before exercising the real vote.
  for (const auto& prompt : {first, other, first, first})
    EXPECT_EQ(a.Turn(0, prompt, 2, false, 32).reused, 0U);
  b.Turn(0, other, 2);
  auto history = a.BranchAt(0).history();
  EXPECT_EQ(history.size(), b.BranchAt(0).history().size());
  EXPECT_NE(history, b.BranchAt(0).history());
  StepRecord step{.rows = 1,
                  .outputs = 1,
                  .batch = 1,
                  .phase = execution::Phase::kDecode,
                  .token_ids = {1},
                  .positions = {static_cast<std::uint32_t>(history.size())},
                  .slot_ids = {0},
                  .pair_entry_ids = {0},
                  .segment_rows = {1},
                  .segment_outputs = {1},
                  .read_cells = {256},
                  .flags = {1},
                  .history_digest = base::ToHex(
                      base::Sha256().Update(std::as_bytes(std::span(history))).Finish())};
  step.positions_hash = PositionsHash(step);
  EXPECT_EQ(b.hooks->Vote({2, 0, "schedule", step.positions_hash, {}}, step).error,
            "rank token history differs");
  // Prefix extension, rewind and subsequent re-extension must match a
  // fresh SHA. Stop at the transaction check before entering a request.
  for (unsigned n : {0U, 1U, 63U, 64U, 7U, 65U}) {
    auto tokens = std::span(b.BranchAt(0).history()).first(n);
    step.history_digest = base::ToHex(base::Sha256().Update(std::as_bytes(tokens)).Finish());
    step.positions = {n};
    step.positions_hash = PositionsHash(step);
    EXPECT_EQ(b.hooks->Vote({2, 0, "schedule", step.positions_hash, {}}, step).error,
              "invalid paired transaction or history");
  }
  history.push_back(7);
  EXPECT_EQ(a.Turn(0, history, 2).reused, history.size() - 1);
  b.Turn(0, history, 2);
  std::uint64_t written = 0;
  auto before = sequence;
  auto dropped = a.llm_->SpillForPairSwap(a.BranchAt(0), written);
  EXPECT_TRUE(dropped) << Why(dropped);
  // The follower declined a real spill, then both ranks withdrew its
  // store identity and released the live branch.
  EXPECT_EQ(sequence, before + 3);
  EXPECT_EQ(written, 0U);
  EXPECT_TRUE(a.BranchAt(0).history().empty() && b.BranchAt(0).history().empty());
  EXPECT_TRUE((*left)->entries().empty() && (*right)->entries().empty());
  EXPECT_TRUE(root.Swap({++sequence, "B", "assignment", sequence}));
  EXPECT_TRUE(root.Swap({++sequence, "A", "assignment", sequence}));
  auto peer_budget = Budget();
  b.llm_->set_entry_store(right->get(), &peer_budget, {}, peer_io.get());
  a.hooks->verification_slot = {io->memory(0), kExtent};
  b.hooks->verification_slot = {peer_io->memory(0), kExtent};
  a.Turn(0, first, 4);
  b.Turn(0, first, 4);
  EXPECT_TRUE(a.llm_->SpillForPairSwap(a.BranchAt(0), written));
  EXPECT_GT(written, 0U);
  EXPECT_TRUE(a.BranchAt(0).store_entry_evicted() && b.BranchAt(0).store_entry_evicted());
  a.Open({&a.BranchAt(0)});
  auto restored = a.llm_->RestoreBranchFromStore(a.BranchAt(0));
  EXPECT_TRUE(restored && *restored);
  a.Close();
  EXPECT_FALSE(a.BranchAt(0).store_entry_evicted() || b.BranchAt(0).store_entry_evicted());
  auto prior = written;
  EXPECT_TRUE(a.llm_->SpillForPairSwap(a.BranchAt(0), written));
  EXPECT_EQ(written, prior);
  EXPECT_TRUE(a.BranchAt(0).store_entry_evicted() && b.BranchAt(0).store_entry_evicted());
  EXPECT_TRUE(root.Shutdown());
  worker.join();
  a.llm_->set_entry_store(nullptr, nullptr, {}, nullptr);
  b.llm_->set_entry_store(nullptr, nullptr, {}, nullptr);
  peer_io.reset();
  io.reset();
  a.Finish();
  b.Finish();
}
TEST(PairSwap, LostPhaseReleasesBeforeReconnectAndUnload) {
  providers::fake::FakeFabric fabric;
  Side a, b;
  ASSERT_NO_FATAL_FAILURE(a.Init(0, &fabric));
  ASSERT_NO_FATAL_FAILURE(b.Init(1, &fabric));
  Dir d0(Scratch("reconnect-left")), d1(Scratch("reconnect-right"));
  auto left = spill::SpillStore::Open(d0.fd, ::Settings(8)),
       right = spill::SpillStore::Open(d1.fd, ::Settings(8));
  ASSERT_TRUE(left && right);
  a.hooks->store = left->get();
  b.hooks->store = right->get();
  Channel link;
  Conductor root(*a.hooks, {"build", 1}, 5s);
  Follower peer(*b.hooks, {"build", 2}, 5s);
  std::jthread worker([&] { EXPECT_FALSE(peer.Run(link.peer)); });
  EXPECT_TRUE(root.Rendezvous(link.root, 3));
  EXPECT_EQ(a.llm_->generation_wave_capacity(), 1U);
  std::array<Llm::Branch*, 1> outside{&a.BranchAt(1)};
  EXPECT_FALSE(a.llm_->SelectBranches(outside));
  for (auto* side : {&a, &b}) {
    auto health = side->hooks->collective->Health();
    EXPECT_TRUE(health.connected);
    EXPECT_EQ(health.session, 3);
  }
  EXPECT_TRUE(root.Swap({1, "A", "assignment", 1}));
  link.root.Close();
  std::uint64_t sequence = 1;
  EXPECT_FALSE(a.hooks->CoordinateEntry(root, sequence, Verb::kDrop, {9, "digest", 0, 42}));
  worker.join();
  EXPECT_FALSE(root.pair_ready());
  for (auto* side : {&a, &b}) EXPECT_FALSE(side->hooks->collective->Health().connected);
  a.Check();
  b.Check();
  Channel next;
  Follower restarted(*b.hooks, {"build", 4}, 5s);
  std::jthread replacement([&] { EXPECT_TRUE(restarted.Run(next.peer)); });
  EXPECT_TRUE(root.Rendezvous(next.root, 5));
  for (auto* side : {&a, &b}) {
    auto health = side->hooks->collective->Health();
    EXPECT_TRUE(health.connected);
    EXPECT_EQ(health.session, 5);
  }
  EXPECT_FALSE(root.active());
  EXPECT_EQ(a.current.load(), nullptr);
  EXPECT_TRUE(root.Swap({3, "A", "assignment", 3}));
  EXPECT_TRUE(root.ReleaseActive(4));
  EXPECT_FALSE(root.active());
  a.Check();
  b.Check();
  EXPECT_TRUE(root.Swap({5, "A", "assignment", 5}));
  EXPECT_TRUE(root.Shutdown());
  replacement.join();
  a.Finish();
  b.Finish();
}
TEST(PairSwap, CommitPrecheckAbortAndRetry) {
  Side a, b;
  ASSERT_NO_FATAL_FAILURE(a.Init(0));
  ASSERT_NO_FATAL_FAILURE(b.Init(1));
  Dir d0(Scratch("swap-left")), d1(Scratch("swap-right"));
  auto left = spill::SpillStore::Open(d0.fd, ::Settings(8)),
       right = spill::SpillStore::Open(d1.fd, ::Settings(8));
  ASSERT_TRUE(left && right);
  Buffer host0(kSlot), host1(kSlot);
  a.hooks->store = left->get();
  b.hooks->store = right->get();
  a.hooks->verification_slot = host0.span();
  b.hooks->verification_slot = host1.span();
  std::array<std::vector<spill::EntryId>, 2> ended;
  a.hooks->notify = [&](auto id, MissReason) { ended[0].push_back(id); };
  b.hooks->notify = [&](auto id, MissReason) { ended[1].push_back(id); };
  auto budget = Budget();
  auto write = [&](unsigned rank, std::uint64_t key) {
    auto& store = rank ? **right : **left;
    EntryMeta meta;
    meta.pair = PairEntry{key, "digest", rank, 42};
    meta.stages.push_back({.count = 3, .shared_blocks = 1, .blocks = {0}});
    auto spec = ::Spec({{1, 1, 1}}, 0);
    spec.meta = EncodeEntryMeta(meta);
    auto plan = store.BeginSpill(std::move(spec), budget, ::Clock::time_point{}, kNow);
    if (plan) WriteAll(store, budget, *plan);
    return plan;
  };
  ASSERT_TRUE(write(1, 8));
  Channel link;
  Conductor root(*a.hooks, {"build", 1}, 5s);
  Follower peer(*b.hooks, {"build", 2}, 5s);
  std::jthread worker([&] { EXPECT_TRUE(peer.Run(link.peer)); });
  EXPECT_FALSE(root.pair_ready());
  EXPECT_EQ(Unavailable().error.status, 503);
  EXPECT_TRUE(root.Rendezvous(link.root, 3));
  std::uint64_t txn = 0;
  auto swap = [&](std::string name) {
    ++txn;
    return root.Swap({txn, name, "assignment", txn});
  };
  EXPECT_TRUE(swap("A"));
  EXPECT_TRUE((*right)->entries().empty());
  EXPECT_EQ(ended[1].size(), 1U);
  ended[1].clear();
  auto x = write(0, 9), y = write(1, 9);
  EXPECT_TRUE(x && y);
  PairEntry key{9, "digest", 0, 42};
  EXPECT_TRUE(a.hooks->CoordinateEntry(root, txn, Verb::kSpill, key));
  EXPECT_TRUE(a.hooks->CoordinateEntry(root, txn, Verb::kRestore, key));
  if (x && y) {
    EXPECT_TRUE(RestoreAll(**left, x->entry));
    EXPECT_TRUE(RestoreAll(**right, y->entry));
    auto l = write(0, 10), r = write(1, 10);
    EXPECT_TRUE(l && r && l->writes.empty() && r->writes.empty());
    EXPECT_TRUE(a.hooks->CoordinateEntry(root, txn, Verb::kSpill, {10, "digest", 0, 42}));
    const auto& slot = y->writes.front();
    Fill(host1.span(), 23);
    EXPECT_TRUE(pf::TransferDirectFile(slot.fd, slot.offset, host1.span(), true));
    EXPECT_FALSE(a.hooks->CoordinateEntry(root, txn, Verb::kRestore, key));
    EXPECT_TRUE((*left)->entries().empty() && (*right)->entries().empty());
    for (const auto& ids : ended) {
      EXPECT_EQ(ids.size(), 2U);
      if (ids.size() == 2) EXPECT_NE(ids[0], ids[1]);
    }
  }
  EXPECT_TRUE(swap("B"));
  EXPECT_TRUE(swap("A"));
  EXPECT_EQ(a.hooks->agreed().agreed_kv_capacity, 511U);
  EXPECT_EQ(b.hooks->agreed().agreed_slots, 1U);
  auto* previous = a.current.load();
  if (previous) {
    EXPECT_EQ(static_cast<Llm*>(previous)->usable_context(), 511U);
    EXPECT_EQ(static_cast<Llm*>(previous)->slots(), 1U);
    EXPECT_EQ(static_cast<Llm*>(previous)->generation_wave_capacity(), 1U);
  }
  EXPECT_FALSE(swap("missing"));
  EXPECT_NE(previous, nullptr);
  EXPECT_EQ(a.current.load(), previous);
  for (auto* side : {&a, &b})
    for (unsigned fault : {1U, 2U}) {
      side->hooks->fault = fault;
      EXPECT_FALSE(swap("B"));
      EXPECT_FALSE(root.peer_held());
      a.Check();
      b.Check();
      EXPECT_TRUE(swap("A"));
    }
  EXPECT_TRUE(root.Shutdown());
  worker.join();
  a.Finish();
  b.Finish();
}
}  // namespace
}  // namespace llmp::runtime::pair
