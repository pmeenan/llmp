// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "llm_fixture.h"
#include "pair_channel.h"
#include "runtime/pair_serving.h"
#include "spill_fixture.h"
namespace llmp::runtime::pair {
namespace {
using namespace test_support::llm_fixture;
struct Inject final : ServingHooks {
  using ServingHooks::ServingHooks;
  std::atomic<unsigned> fault{};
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
  std::unique_ptr<Llm> second;
  std::unique_ptr<Inject> hooks;
  std::atomic<Served*> current{};
  catalog::Occupancy baseline;
  void Init(unsigned rank) {
    entry_.name = "A";
    spec_ = base::Sha256().Update(std::string_view("pair")).Finish();
    roles_.spill =
        fs::path(std::getenv("LLMP_TEST_SCRATCH")) / std::format("pair-{}-{}", ::getpid(), rank);
    fs::create_directories(roles_.spill);
    node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
        .compute_streams = 2, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
    ASSERT_TRUE(node_->Open());
    auto fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();
    llm_ = std::make_unique<Llm>(*node_, entry_, Settings(false), roles_, 0, Build(false));
    auto other = entry_;
    other.name = "B";
    second = std::make_unique<Llm>(*node_, other, Settings(false), roles_, 1, Build(false));
    ASSERT_TRUE(llm_->Setup() && second->Setup());
    ASSERT_TRUE(
        node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
    ASSERT_TRUE(node_->Start(base::Bytes(fixed + 128 * kExtent)));
    ASSERT_TRUE(llm_->Register() && second->Register());
    node_->Run();
    ASSERT_TRUE(llm_->Bind() && second->Bind());
    baseline = node_->catalog().OccupancyOf(node_->domain());
    hooks = std::make_unique<Inject>(*node_, rank, [this](Served* m) { current = m; });
    for (auto* m : {llm_.get(), second.get()}) {
      ASSERT_TRUE(hooks->Add({m,
                              {0, rank, m == llm_.get() ? "A" : "B", "assignment",
                               std::to_string(rank), "layout", "io", 512 - rank, 2 - rank, 0}}));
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
TEST(PairSwap, LostPhaseReleasesBeforeReconnectAndUnload) {
  Side a, b;
  ASSERT_NO_FATAL_FAILURE(a.Init(0));
  ASSERT_NO_FATAL_FAILURE(b.Init(1));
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
  EXPECT_TRUE(root.Swap({1, "A", "assignment", 1}));
  link.root.Close();
  std::uint64_t sequence = 1;
  EXPECT_FALSE(a.hooks->CoordinateEntry(root, sequence, Verb::kDrop, {9, "digest", 0, 42}));
  worker.join();
  EXPECT_FALSE(root.pair_ready());
  a.Check();
  b.Check();
  Channel next;
  Follower restarted(*b.hooks, {"build", 4}, 5s);
  std::jthread replacement([&] { EXPECT_TRUE(restarted.Run(next.peer)); });
  EXPECT_TRUE(root.Rendezvous(next.root, 5));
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
