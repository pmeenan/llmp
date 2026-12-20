// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The entry spill's refusal and corruption paths on the fake backend (M6
// R5b2d; runtime/entry_spill.cc, docs/retention-policy.md "As built:
// entries on the entry store"): a retained entry's claim spilled onto a
// real entry store (direct I/O under LLMP_TEST_SCRATCH) and restored into
// another branch, with a layout or description that does not match, a
// slot cut short or changed on disk, and writes that fail (alone, or after
// others succeeded). Nothing refused is published or restored; a refused
// restore ends the entry with its reason and the prompt prefills.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "engine/file_transfers.h"
#include "llm_fixture.h"
#include "memory/spill_budget.h"
#include "runtime/entry_meta.h"
#include "runtime/retention_index.h"
#include "runtime/serving_support.h"
#include "runtime/spill_store.h"

namespace {
using namespace llmp::test_support::llm_fixture;
namespace spill = llmp::runtime::spill;
using llmp::memory::SpillBudgetSettings;
using llmp::memory::SpillWriteBudget;
using rt::MissReason;

constexpr std::size_t kTokens = 600;  // two whole blocks a tensor, and a private tail

class EntrySpillTest : public LlmFixture {
 protected:
  void SetUp() override {
    LlmFixture::SetUp();
    cell_bytes_ = 8192;  // 256 positions an extent
    drafter_cell_bytes_ = 8192;
    extent_layouts_ = true;
    Start(/*drafters=*/false, /*speculate=*/false);
    store_root_ = root_ / "entry-spill";
    fs::create_directories(store_root_);
    fs::permissions(store_root_, fs::perms::owner_all, fs::perm_options::replace);
    dir_ = ::open(store_root_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    ASSERT_GE(dir_, 0);
    auto store = spill::SpillStore::Open(dir_, {.capacity_bytes = 64 * kExtent,
                                                .slot_bytes = kExtent,
                                                .slab_slots = 64,
                                                .build = "build",
                                                .keep_across_restart = false,
                                                .now_unix_ms = rt::serving_support::NowUnixMs(),
                                                .retention_ms = 86'400'000});
    ASSERT_TRUE(store.has_value()) << store.error();
    store_ = std::move(*store);
    budget_.emplace(
        SpillBudgetSettings{.burst_bytes = std::uint64_t{1} << 40U, .refill_bytes_per_second = 1.0},
        SpillWriteBudget::Clock::now());
    io_ = std::make_unique<en::FileTransfers>(*node_);
    ASSERT_TRUE(io_->Open(kSlots, kExtent));
    UseTransfers(*io_);
  }
  void UseTransfers(en::FileTransfers& io) {
    llm_->set_entry_store(
        store_.get(), &*budget_,
        [this](std::uint64_t id, MissReason why) { ended_.emplace_back(id, why); }, &io);
  }
  void TearDown() override {
    if (node_ != nullptr) DropClaims();
    if (llm_ != nullptr) llm_->set_entry_store(nullptr, nullptr, {}, nullptr);
    one_.reset();
    io_.reset();
    store_.reset();
    if (dir_ >= 0) ::close(dir_);
    LlmFixture::TearDown();
  }

  // Branch 0's turn over `tokens`, its whole state claimed for an entry.
  rt::StateHandle Publish(const std::vector<std::int32_t>& tokens) {
    Open({&BranchAt(0)});
    std::vector<float> head;
    std::uint32_t reused = 0;
    EXPECT_TRUE(BranchAt(0).PreparePrompt(tokens, 0, head, reused));
    Close();
    auto blocks = llm_->PublishBlocks(BranchAt(0));
    EXPECT_TRUE(blocks.has_value()) << blocks.error();
    if (!blocks) return 0;
    EXPECT_TRUE(blocks->own) << "per-position state: the claim holds its whole state";
    // The branch moves on (no idle peer offers the same prefix): the
    // claim alone holds the entry's state, as one that outlived it.
    Open({&BranchAt(0)});
    EXPECT_TRUE(BranchAt(0).Clear().has_value());
    Close();
    claims_.push_back(blocks->claim);
    return blocks->claim;
  }
  void DropClaims() {
    for (const rt::StateHandle claim : claims_) {
      EXPECT_TRUE(node_->Call(
          [&]() -> en::Status {
            std::ignore = node_->catalog().DropClaim(llmp::catalog::ClaimFromHandle(claim));
            return {};
          },
          "dropping the test's claims"));
    }
    claims_.clear();
  }
  rt::EntryMeta Meta() const {
    rt::EntryMeta meta;
    meta.domain.artifact_id = llm_->ArtifactId();
    meta.domain.plan_id = llm_->KeptLayout();
    return meta;
  }
  std::expected<rt::Llm::EntrySpillPlan, std::string> Prepare(
      rt::StateHandle claim, const std::vector<std::int32_t>& tokens) {
    return llm_->PrepareEntrySpill(claim, tokens, rt::serving_support::NowUnixMs(), Meta());
  }
  // Branch 1's prompt (the entry's tokens and more) offered the spilled
  // entry: its reuse, and whether it was restored.
  std::uint32_t Resume(const std::vector<std::int32_t>& tokens, std::uint64_t id) {
    auto prompt = tokens;
    const auto more = Prompt(32, 77);
    prompt.insert(prompt.end(), more.begin(), more.end());
    llm_->OfferEntry(BranchAt(1), 0, prompt, tokens.size(), tokens.size(), id);
    Open({&BranchAt(1)});
    std::vector<float> head;
    std::uint32_t reused = 0;
    EXPECT_TRUE(BranchAt(1).PreparePrompt(prompt, 0, head, reused));
    Close();
    return reused;
  }
  std::uint64_t Available() { return budget_->Available(SpillWriteBudget::Clock::now()); }
  fs::path Slab() const { return store_root_ / "entries" / "slab-0.spill"; }

  static constexpr std::uint32_t kSlots = 8;
  fs::path store_root_;
  int dir_ = -1;
  std::unique_ptr<en::FileTransfers> io_;
  std::unique_ptr<en::FileTransfers> one_;  // a single staging slot
  std::unique_ptr<spill::SpillStore> store_;
  std::optional<SpillWriteBudget> budget_;
  std::vector<std::pair<std::uint64_t, MissReason>> ended_;
  std::vector<rt::StateHandle> claims_;
};

// The reference: spilled, then restored into another branch at its length.
// A second spill of the same claim newly writes only its private block:
// its shared blocks are on the store (Hold sizes it so, R5b2d).
TEST_F(EntrySpillTest, AnEntrySpillsRestoresAndIsSizedByItsNewBlocks) {
  const auto tokens = Prompt(kTokens, 5);
  const rt::StateHandle claim = Publish(tokens);
  ASSERT_NE(claim, 0U);
  auto plan = Prepare(claim, tokens);
  ASSERT_TRUE(plan.has_value()) << plan.error();
  ASSERT_FALSE(plan->shared.empty());
  ASSERT_FALSE(plan->privates.empty());
  const std::uint64_t blocks = plan->shared.size() + plan->privates.size();
  EXPECT_EQ(plan->held.new_bytes, blocks * kExtent) << "nothing on the store yet";
  EXPECT_EQ(plan->read_bytes, blocks * kExtent);
  const auto first = llm_->WriteEntrySpill(std::move(*plan));
  ASSERT_NE(first.store, 0U);
  EXPECT_EQ(first.written, blocks * kExtent);
  EXPECT_EQ(store_->used_bytes(), blocks * kExtent);

  auto again = Prepare(claim, tokens);
  ASSERT_TRUE(again.has_value()) << again.error();
  EXPECT_EQ(again->held.new_bytes, again->privates.size() * kExtent)
      << "its shared blocks are on the store";
  const std::uint64_t again_new_bytes = again->held.new_bytes;
  again = std::unexpected("abandoned");  // its holds released as it goes (spill::Holding)
  EXPECT_EQ(store_->used_bytes(), blocks * kExtent) << "an abandoned plan changes nothing";
  auto third = Prepare(claim, tokens);
  ASSERT_TRUE(third.has_value()) << third.error();
  EXPECT_EQ(third->held.new_bytes, again_new_bytes) << "the abandoned plan held nothing more";

  const std::uint64_t restores = llm_->entry_restores();
  EXPECT_EQ(Resume(tokens, first.store), kTokens);
  EXPECT_EQ(llm_->entry_restores(), restores + 1);
  EXPECT_TRUE(ended_.empty());
}

// A block-aligned entry (no private tail) spilled again once its blocks
// are all on the store writes nothing: kept even with spill writes
// disabled (a zero write budget), the store and the budget unchanged.
TEST_F(EntrySpillTest, AnEntryWhoseBlocksAreAllOnTheStoreIsKeptWithWritesDisabled) {
  constexpr std::size_t kAligned = 512;  // two whole blocks a tensor
  const auto tokens = Prompt(kAligned, 11);
  const rt::StateHandle claim = Publish(tokens);
  ASSERT_NE(claim, 0U);
  auto plan = Prepare(claim, tokens);
  ASSERT_TRUE(plan.has_value()) << plan.error();
  ASSERT_FALSE(plan->shared.empty());
  ASSERT_TRUE(plan->privates.empty()) << "every block whole";
  const std::uint64_t blocks = plan->shared.size();
  const auto first = llm_->WriteEntrySpill(std::move(*plan));
  ASSERT_NE(first.store, 0U);
  ASSERT_EQ(store_->used_bytes(), blocks * kExtent);

  *budget_ = SpillWriteBudget(SpillBudgetSettings{.burst_bytes = 0, .refill_bytes_per_second = 0.0},
                              SpillWriteBudget::Clock::now());
  ASSERT_FALSE(budget_->enabled());
  auto again = Prepare(claim, tokens);
  ASSERT_TRUE(again.has_value()) << again.error();
  EXPECT_EQ(again->held.new_bytes, 0U) << "every block is on the store";
  const auto kept = llm_->WriteEntrySpill(std::move(*again));
  EXPECT_NE(kept.store, 0U) << "kept with writes disabled";
  EXPECT_EQ(kept.refused, MissReason::kNone);
  EXPECT_EQ(kept.written, 0U);
  EXPECT_EQ(store_->used_bytes(), blocks * kExtent) << "nothing new on the store";
  EXPECT_EQ(budget_->written_bytes(), 0U);
  EXPECT_EQ(budget_->refusals(), 0U);
  EXPECT_EQ(Available(), 0U);
  EXPECT_EQ(Resume(tokens, kept.store), kAligned) << "restored from the shared slots";
  EXPECT_TRUE(ended_.empty());
}

// A layout that is not the model's (another plan or alias mode): refused,
// the entry ended `incompatible identity` and dropped from the store.
TEST_F(EntrySpillTest, AnotherLayoutIsRefusedAndEnded) {
  const auto tokens = Prompt(kTokens, 6);
  auto plan = Prepare(Publish(tokens), tokens);
  ASSERT_TRUE(plan.has_value()) << plan.error();
  plan->spec.layout = "llmp-state-v2:another";
  const auto spilled = llm_->WriteEntrySpill(std::move(*plan));
  ASSERT_NE(spilled.store, 0U);
  const std::uint64_t restores = llm_->entry_restores();
  EXPECT_EQ(Resume(tokens, spilled.store), 0U) << "prefilled from its start";
  EXPECT_EQ(llm_->entry_restores(), restores);
  ASSERT_EQ(ended_.size(), 1U);
  EXPECT_EQ(ended_.front(), std::make_pair(spilled.store, MissReason::kIncompatibleIdentity));
  EXPECT_EQ(store_->Find(spilled.store), nullptr);
  EXPECT_EQ(store_->used_bytes(), 0U);
}

// A description that does not match its blocks (its count, here): refused
// as an integrity failure, the entry dropped.
TEST_F(EntrySpillTest, ADescriptionThatDoesNotMatchIsRefusedAndEnded) {
  const auto tokens = Prompt(kTokens, 7);
  auto plan = Prepare(Publish(tokens), tokens);
  ASSERT_TRUE(plan.has_value()) << plan.error();
  auto meta = rt::ParseEntryMeta(plan->spec.meta);
  ASSERT_TRUE(meta.has_value()) << meta.error();
  meta->stages[0].private_blocks += 1;
  meta->stages[0].blocks.push_back(99);
  plan->spec.meta = rt::EncodeEntryMeta(*meta);
  const auto spilled = llm_->WriteEntrySpill(std::move(*plan));
  ASSERT_NE(spilled.store, 0U);
  EXPECT_EQ(Resume(tokens, spilled.store), 0U);
  ASSERT_EQ(ended_.size(), 1U);
  EXPECT_EQ(ended_.front(), std::make_pair(spilled.store, MissReason::kIntegrityFailure));
  EXPECT_EQ(store_->Find(spilled.store), nullptr);
}

// A slot cut short on disk (its slab truncated: a short read) and a slot
// whose bytes changed (a digest mismatch): each refused before any device
// copy, every entry using it ended `integrity failure`, the turn prefilled.
TEST_F(EntrySpillTest, AShortReadOrAChangedSlotIsRefusedBeforeUse) {
  for (const bool truncate : {true, false}) {
    SCOPED_TRACE(truncate ? "short read" : "digest mismatch");
    ended_.clear();
    const auto tokens = Prompt(kTokens, truncate ? 8 : 9);
    auto plan = Prepare(Publish(tokens), tokens);
    ASSERT_TRUE(plan.has_value()) << plan.error();
    const auto spilled = llm_->WriteEntrySpill(std::move(*plan));
    ASSERT_NE(spilled.store, 0U);
    if (truncate) {
      fs::resize_file(Slab(), kExtent / 2);
    } else {
      std::fstream slab(Slab(), std::ios::in | std::ios::out | std::ios::binary);
      for (std::uint64_t at = 0; at < fs::file_size(Slab()); at += kExtent) {
        slab.seekg(static_cast<std::streamoff>(at + 4096));
        char byte = 0;
        slab.read(&byte, 1);
        slab.seekp(static_cast<std::streamoff>(at + 4096));
        byte = static_cast<char>(byte ^ 0x5a);
        slab.write(&byte, 1);
      }
    }
    const std::uint64_t restores = llm_->entry_restores();
    EXPECT_EQ(Resume(tokens, spilled.store), 0U) << "nothing corrupt is reused";
    EXPECT_EQ(llm_->entry_restores(), restores);
    ASSERT_EQ(ended_.size(), 1U);
    EXPECT_EQ(ended_.front(), std::make_pair(spilled.store, MissReason::kIntegrityFailure));
    EXPECT_EQ(store_->Find(spilled.store), nullptr);
    if (truncate) {
      // Made whole again for the next case (the store allocates its slabs
      // once): its freed slots are reused.
      fs::resize_file(Slab(), 64 * kExtent);
    }
  }
}

// A write that fails (here on a read-only descriptor, through the storage
// lane): nothing published, the entry dropped (`spill full`); the charge
// of every write that started is kept (a failed one may have written some),
// the writes never started are refunded, and only writes retired whole
// count. With one staging slot the first failure stops the rest; with
// several, the writes already in flight retire first (their charge kept,
// whole ones counted written), nothing of them published.
TEST_F(EntrySpillTest, AWriteThatFailsPublishesNothingAndRefundsWhatNeverStarted) {
  const auto tokens = Prompt(kTokens, 10);
  const rt::StateHandle claim = Publish(tokens);
  one_ = std::make_unique<en::FileTransfers>(*node_);
  ASSERT_TRUE(one_->Open(1, kExtent));
  for (const bool single : {true, false}) {
    UseTransfers(single ? *one_ : *io_);
    for (const std::uint64_t fail_at : {std::uint64_t{0}, std::uint64_t{1}}) {
      SCOPED_TRACE(std::string(single ? "one slot, " : "several slots, ") +
                   (fail_at == 0 ? "the first write fails" : "a later write fails"));
      auto plan = Prepare(claim, tokens);
      ASSERT_TRUE(plan.has_value()) << plan.error();
      const std::uint64_t blocks = plan->shared.size() + plan->privates.size();
      ASSERT_GE(blocks, 3U);
      std::uint64_t started = 0;
      int read_only = -1;
      llm_->set_entry_transfer([&](int fd, bool write) {
        if (!write || started++ != fail_at) return fd;
        read_only = ::open(Slab().c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        return read_only;  // the write fails at the lane (EBADF)
      });
      const std::uint64_t before = Available();
      const std::uint64_t written_before = budget_->written_bytes();
      const auto spilled = llm_->WriteEntrySpill(std::move(*plan));
      llm_->set_entry_transfer({});
      if (read_only >= 0) ::close(read_only);
      ASSERT_GE(read_only, 0);
      EXPECT_EQ(spilled.store, 0U);
      EXPECT_EQ(spilled.refused, MissReason::kSpillFull);
      if (single) {
        EXPECT_EQ(started, fail_at + 1) << "the failure stops the rest";
      } else {
        EXPECT_EQ(started, blocks) << "every write in flight together";
      }
      const std::uint64_t whole = (started - 1) * kExtent;
      EXPECT_EQ(spilled.written, whole);
      EXPECT_TRUE(store_->entries().empty()) << "nothing published";
      EXPECT_EQ(store_->used_bytes(), 0U);
      EXPECT_EQ(store_->outstanding(), 0U) << "every write retired";
      EXPECT_EQ(budget_->written_bytes() - written_before, whole)
          << "only writes retired whole count";
      // Charged: the writes that ran (done or failed); refunded: the rest.
      EXPECT_NEAR(static_cast<double>(before - Available()), static_cast<double>(started * kExtent),
                  4096.0);
    }
  }
  EXPECT_TRUE(ended_.empty()) << "no other entry used its slots";
}

// R5b2f: an idle conversation whose whole state is its entry's moves onto
// the store in its branch's place (Llm::SpillOntoStore through the
// server's hook, here the test's): the entry is spilled, the branch's
// state dropped with nothing written to its slot's file, and its next
// turn restores it from the store. A refusal changes nothing, and the
// slot's own spill follows.
TEST_F(EntrySpillTest, AConversationThatIsItsEntryMovesOntoTheStore) {
  const auto tokens = Prompt(kTokens, 21);
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(tokens, 0, head, reused));
  Close();
  auto blocks = llm_->PublishBlocks(BranchAt(0));
  ASSERT_TRUE(blocks.has_value()) << blocks.error();
  ASSERT_TRUE(blocks->own);
  claims_.push_back(blocks->claim);
  EXPECT_FALSE(llm_->MovesOntoStore(BranchAt(0))) << "no hook: the slot's file";
  bool accept = false;
  int asked = 0;
  std::uint64_t stored = 0;
  llm_->set_onto_store([&](rt::Llm::Branch& branch, std::uint64_t most, bool may_delete,
                           std::uint64_t reserved_writes) {
    ++asked;
    EXPECT_EQ(&branch, &BranchAt(0));
    EXPECT_EQ(most, std::numeric_limits<std::uint64_t>::max()) << "it keeps no slot's file";
    EXPECT_TRUE(may_delete);
    EXPECT_EQ(reserved_writes, 0U);
    if (!accept) return false;
    auto plan = Prepare(blocks->claim, tokens);
    if (!plan) return false;
    const auto spilled = llm_->WriteEntrySpill(std::move(*plan));
    if (spilled.store == 0) return false;
    stored = spilled.store;
    DropClaims();  // the entry's claim, as ServingRetention::Spilled drops it
    return true;
  });
  ASSERT_TRUE(llm_->MovesOntoStore(BranchAt(0)));
  const auto before = llm_->spill_stats();
  const std::uint64_t held = llm_->ResidentStateBytes(BranchAt(0));
  ASSERT_NE(held, 0U);

  // Refused: nothing changed, and the slot's file spill decides.
  EXPECT_FALSE(llm_->SpillOntoStore(BranchAt(0)));
  EXPECT_EQ(asked, 1);
  EXPECT_EQ(llm_->ResidentStateBytes(BranchAt(0)), held);
  EXPECT_EQ(store_->used_bytes(), 0U);

  accept = true;
  ASSERT_TRUE(llm_->SpillIdle(BranchAt(0)).has_value());
  EXPECT_EQ(asked, 2);
  ASSERT_NE(stored, 0U);
  const auto after = llm_->spill_stats();
  EXPECT_EQ(after.onto_store, before.onto_store + 1);
  EXPECT_EQ(after.spills, before.spills) << "its slot's file is not written";
  EXPECT_EQ(after.spilled_bytes, before.spilled_bytes);
  EXPECT_FALSE(BranchAt(0).spilled());
  EXPECT_EQ(llm_->ResidentStateBytes(BranchAt(0)), 0U);
  EXPECT_TRUE(BranchAt(0).history().empty()) << "its conversation is the store's entry";
  EXPECT_NE(store_->used_bytes(), 0U);

  // Its next turn restores it from the store (the entry's offer).
  const std::uint64_t restores = llm_->entry_restores();
  EXPECT_EQ(Resume(tokens, stored), kTokens);
  EXPECT_EQ(llm_->entry_restores(), restores + 1);
  EXPECT_TRUE(ended_.empty());
  llm_->set_onto_store({});
}

// R5b2f3: a conversation whose retention-entry store move is refused still
// spills onto the unified entry spill store as a conversation entry (no
// per-slot spill file is ever written).
TEST_F(EntrySpillTest, AConversationTheStoreRefusesSpillsOntoTheStoreAsAConversation) {
  const auto tokens = Prompt(kTokens, 22);
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(tokens, 0, head, reused));
  Close();
  int asked = 0;
  llm_->set_onto_store([&](rt::Llm::Branch&, std::uint64_t, bool, std::uint64_t) {
    ++asked;
    return false;
  });
  const auto before = llm_->spill_stats();
  ASSERT_TRUE(llm_->SpillIdle(BranchAt(0)).has_value());
  EXPECT_EQ(asked, 1);
  EXPECT_EQ(llm_->spill_stats().spills, before.spills + 1);
  EXPECT_EQ(llm_->spill_stats().onto_store, before.onto_store);
  EXPECT_TRUE(BranchAt(0).spilled());
  EXPECT_TRUE(BranchAt(0).store_entry_evicted());
  EXPECT_NE(BranchAt(0).store_entry(), 0U);
  EXPECT_GT(store_->used_bytes(), 0U);
  // Restoring from the store directly keeps it clean and writes 0 bytes on
  // re-spill (never write twice, D-055).
  const std::uint64_t used_before = store_->used_bytes();
  const std::uint64_t store_id = BranchAt(0).store_entry();
  auto restored = llm_->RestoreBranchFromStore(BranchAt(0));
  ASSERT_TRUE(restored.has_value() && *restored);
  EXPECT_FALSE(BranchAt(0).spilled());
  EXPECT_TRUE(BranchAt(0).store_entry_clean());
  EXPECT_EQ(BranchAt(0).store_entry(), store_id);
  const auto before_res = llm_->spill_stats();
  ASSERT_TRUE(llm_->SpillIdle(BranchAt(0)).has_value());
  EXPECT_EQ(llm_->spill_stats().spilled_bytes, before_res.spilled_bytes);
  EXPECT_EQ(store_->used_bytes(), used_before);
  EXPECT_TRUE(BranchAt(0).spilled());
  // Continuing with a longer prompt restores from the store and reuses all kTokens.
  auto longer = tokens;
  longer.push_back(77);
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).PreparePrompt(longer, 0, head, reused));
  Close();
  EXPECT_EQ(reused, kTokens);
  llm_->set_onto_store({});
}

// R5b2f2 (R5b2f1 review residual): SpillIdle(..., /*may_delete=*/false)
// forwards may_delete = false to onto_store_ so cohort room never deletes
// older spills or checkpoints to make room for a store move.
TEST_F(EntrySpillTest, ACohortRoomSpillPassesMayDeleteFalse) {
  const auto tokens = Prompt(kTokens, 29);
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(tokens, 0, head, reused));
  Close();
  bool saw_may_delete = true;
  llm_->set_onto_store([&](rt::Llm::Branch&, std::uint64_t, bool may_delete, std::uint64_t) {
    saw_may_delete = may_delete;
    return false;
  });
  ASSERT_TRUE(llm_->SpillIdle(BranchAt(0), /*try_store=*/true, /*may_delete=*/false).has_value());
  EXPECT_FALSE(saw_may_delete);
  EXPECT_TRUE(BranchAt(0).spilled()) << "falls back to the slot's file";
  llm_->set_onto_store({});
}

// R5b2f review: a caller whose store move was refused (here a write that
// failed part way, its started writes' charge kept) falls back to the
// slot's file alone (SpillIdle's try_store false): the store is not asked
// again, so the budget left for exactly the file's spill covers it.
TEST_F(EntrySpillTest, AFailedStoreMoveFallsBackToTheFileAlone) {
  const auto tokens = Prompt(kTokens, 27);
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(tokens, 0, head, reused));
  Close();
  auto blocks = llm_->PublishBlocks(BranchAt(0));
  ASSERT_TRUE(blocks.has_value()) << blocks.error();
  claims_.push_back(blocks->claim);
  const rt::StateHandle claim = blocks->claim;
  llm_->set_entry_claims(
      [claim](const rt::Llm::Branch&) { return std::vector<rt::StateHandle>{claim}; });
  // The file's spill charged on the same budget as the store's writes.
  llm_->set_spill_writes({.charge =
                              [&](const rt::Llm::Branch&, std::uint64_t bytes, std::uint64_t) {
                                return budget_->TryCharge(bytes, SpillWriteBudget::Clock::now());
                              },
                          .admits = {},
                          .wrote = {},
                          .pressure = {}});
  int asked = 0;
  std::uint64_t started = 0;
  int read_only = -1;
  llm_->set_onto_store([&](rt::Llm::Branch&, std::uint64_t, bool, std::uint64_t) {
    ++asked;
    auto plan = Prepare(claim, tokens);
    if (!plan) return false;
    llm_->set_entry_transfer([&](int fd, bool write) {
      if (!write || started++ != 1) return fd;
      read_only = ::open(Slab().c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
      return read_only;  // the second write fails at the lane
    });
    const auto spilled = llm_->WriteEntrySpill(std::move(*plan));
    llm_->set_entry_transfer({});
    return spilled.store != 0;
  });
  // The caller's own store attempt (the reclaim take's, a release's, a
  // graceful stop's): refused, its started writes charged.
  const std::uint64_t level = Available();
  EXPECT_FALSE(llm_->SpillOntoStore(BranchAt(0)));
  if (read_only >= 0) ::close(read_only);
  ASSERT_EQ(asked, 1);
  ASSERT_GE(started, 2U);
  EXPECT_LT(Available(), level) << "the failed write's charge is kept";
  // Exactly the file's spill left in the budget.
  const std::uint64_t file = llm_->SpillSizesOf(BranchAt(0)).writes;
  ASSERT_GT(file, 0U);
  ASSERT_TRUE(budget_->TryCharge(Available() - file, SpillWriteBudget::Clock::now()));
  const auto before = llm_->spill_stats();
  ASSERT_TRUE(llm_->SpillIdle(BranchAt(0), /*try_store=*/false).has_value());
  EXPECT_EQ(asked, 1) << "the store is not asked again";
  EXPECT_TRUE(BranchAt(0).spilled()) << "its file holds it, not dropped";
  EXPECT_EQ(llm_->spill_stats().spills, before.spills + 1);
  EXPECT_LT(Available(), kExtent) << "the file's spill spent what was left";
  llm_->set_onto_store({});
  llm_->set_spill_writes({});
  llm_->set_entry_claims({});
}

// The entry's restore through one staging slot (each read waited before
// the next starts) gives what the pipelined restore gives.
TEST_F(EntrySpillTest, ARestoreThroughOneSlotIsTheSame) {
  const auto tokens = Prompt(kTokens, 12);
  auto plan = Prepare(Publish(tokens), tokens);
  ASSERT_TRUE(plan.has_value()) << plan.error();
  one_ = std::make_unique<en::FileTransfers>(*node_);
  ASSERT_TRUE(one_->Open(1, kExtent));
  UseTransfers(*one_);
  const auto spilled = llm_->WriteEntrySpill(std::move(*plan));
  ASSERT_NE(spilled.store, 0U);
  EXPECT_EQ(one_->started(), spilled.written / kExtent) << "one transfer a block";
  const std::uint64_t restores = llm_->entry_restores();
  EXPECT_EQ(Resume(tokens, spilled.store), kTokens);
  EXPECT_EQ(llm_->entry_restores(), restores + 1);
  EXPECT_EQ(store_->outstanding(), 0U) << "every read ended";
  EXPECT_TRUE(ended_.empty());
}

// M6 R5b5: packed snapshot entries on the entry store: a snapshot contract
// (KV + fixed recurrent state) spills its shared whole blocks and its packed
// private part (one extent instead of two), gates on new bytes so shared
// blocks are never written twice, restores digest-checked at its exact count
// only (refusing a shorter prefix), and corrupt packed slots end the entry
// with MissReason::kIntegrityFailure.
class SnapshotEntrySpillTest : public EntrySpillTest {
 protected:
  void SetUp() override {
    snapshot_contract_ = true;
    EntrySpillTest::SetUp();
  }
  rt::StateHandle TakeSnapshot(const std::vector<std::int32_t>& tokens,
                               std::vector<std::uint8_t>* expected = nullptr,
                               std::uint64_t room = std::numeric_limits<std::uint64_t>::max()) {
    Open({&BranchAt(0)});
    std::vector<float> head;
    std::uint32_t reused = 0;
    EXPECT_TRUE(BranchAt(0).PreparePrompt(tokens, 0, head, reused));
    Close();
    if (expected != nullptr) *expected = ReadSlot(0);
    llm_->SnapshotEntryFor(BranchAt(0), room);
    auto taken = llm_->TakeEntrySnapshot(BranchAt(0), tokens);
    EXPECT_TRUE(taken.has_value());
    if (!taken) return 0;
    EXPECT_TRUE(taken->own);
    EXPECT_EQ(taken->count, tokens.size());
    claims_.push_back(taken->claim);
    return taken->claim;
  }
  std::vector<std::uint8_t> ReadSlot(std::uint32_t slot) {
    const auto& live = llm_->runner().slots().live(slot, 0);
    const std::uint64_t bytes = llm_->runner().slots().layout(0).bytes;
    std::vector<std::uint8_t> out(bytes, 0);
    for (const auto& r : live.used_ranges()) {
      std::vector<std::uint8_t> part(r.bytes, 0);
      Open({&BranchAt(slot)});
      EXPECT_TRUE(llm_->runner().slots().CopyState(slot, part.data(), {&r, 1}, /*to_host=*/true));
      Close();
      std::copy(part.begin(), part.end(), out.begin() + static_cast<std::ptrdiff_t>(r.offset));
    }
    return out;
  }
  rt::EntryMeta SnapshotMeta(std::uint32_t count) const {
    rt::EntryMeta meta = Meta();
    meta.restore.rule = rt::RestorePoints::Rule::kSnapshots;
    meta.restore.snapshots = {count};
    meta.stages = {{.count = count}};
    return meta;
  }
};

TEST_F(SnapshotEntrySpillTest, ASnapshotEntrySpillsPacksRestoresAndDedupesSharedBlocks) {
  const auto input = Prompt(kTokens, 21);
  // Full turn tokens are longer than the snapshot count (input + generated tail).
  auto full = input;
  const auto tail = Prompt(16, 99);
  full.insert(full.end(), tail.begin(), tail.end());
  const rt::StateHandle claim = TakeSnapshot(input);
  ASSERT_NE(claim, 0U);
  // Reference: branch 0 continues from the exact same `input + more` prompt.
  const auto more = Prompt(32, 77);
  auto continued = input;
  continued.insert(continued.end(), more.begin(), more.end());
  std::vector<float> expected_head;
  {
    Open({&BranchAt(0)});
    std::uint32_t reused = 0;
    ASSERT_TRUE(BranchAt(0).PreparePrompt(continued, 0, expected_head, reused));
    Close();
    EXPECT_EQ(reused, kTokens);
  }
  const auto expected_after = ReadSlot(0);
  // Clear branch 0 so the snapshot claim alone holds its state.
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).Clear().has_value());
  Close();
  EXPECT_FALSE(llm_->runner().slots().retired_extents().empty());

  auto plan =
      llm_->PrepareEntrySpill(claim, full, rt::serving_support::NowUnixMs(), SnapshotMeta(kTokens));
  ASSERT_TRUE(plan.has_value()) << plan.error();
  EXPECT_EQ(plan->shared.size(), 2U) << "two whole KV blocks at 600 tokens (256/extent)";
  EXPECT_EQ(plan->privates.size(), 1U)
      << "the KV tail (88 rows) and fixed recurrent state pack into one extent";
  const std::uint64_t expected_bytes = (plan->shared.size() + plan->privates.size()) * kExtent;
  EXPECT_EQ(plan->held.new_bytes, expected_bytes);
  EXPECT_EQ(plan->read_bytes, expected_bytes);
  const auto parsed = rt::ParseEntryMeta(plan->spec.meta);
  ASSERT_TRUE(parsed.has_value()) << parsed.error();
  EXPECT_TRUE(parsed->any_packed());
  EXPECT_EQ(parsed->count(), kTokens);

  const auto spilled = llm_->WriteEntrySpill(std::move(*plan));
  ASSERT_NE(spilled.store, 0U);
  EXPECT_EQ(spilled.written, expected_bytes);
  EXPECT_EQ(store_->used_bytes(), expected_bytes);

  // A second prepare of the same claim sees the 2 shared blocks already on the
  // store and newly writes only the packed private extent.
  auto again =
      llm_->PrepareEntrySpill(claim, full, rt::serving_support::NowUnixMs(), SnapshotMeta(kTokens));
  ASSERT_TRUE(again.has_value()) << again.error();
  EXPECT_EQ(again->held.new_bytes, again->privates.size() * kExtent);
  again = std::unexpected("abandoned");

  // Drop the resident claim and collect retired extents so only the store holds it.
  DropClaims();
  llm_->runner().slots().CollectRetiredState();
  EXPECT_TRUE(llm_->runner().slots().retired_extents().empty());

  // A shorter prefix is refused for a snapshot entry (no state of it).
  {
    auto prompt = input;
    llm_->OfferEntry(BranchAt(1), 0, prompt, 500, kTokens, spilled.store);
    Open({&BranchAt(1)});
    std::vector<float> head;
    std::uint32_t reused = 0;
    EXPECT_TRUE(BranchAt(1).PreparePrompt(prompt, 0, head, reused));
    Close();
    EXPECT_NE(reused, 500U);
    EXPECT_EQ(llm_->entry_restores(), 0U);
    Open({&BranchAt(1)});
    ASSERT_TRUE(BranchAt(1).Clear().has_value());
    Close();
  }

  // Exact restore at `kTokens` continues identically to the live source:
  // same head logits and byte-exact KV + recurrent state after `more`.
  const std::uint64_t restores = llm_->entry_restores();
  llm_->OfferEntry(BranchAt(0), 0, continued, input.size(), kTokens, spilled.store);
  Open({&BranchAt(0)});
  std::vector<float> restored_head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(continued, 0, restored_head, reused));
  Close();
  EXPECT_EQ(reused, kTokens);
  EXPECT_EQ(llm_->entry_restores(), restores + 1);
  EXPECT_TRUE(ended_.empty());
  EXPECT_EQ(restored_head, expected_head);
  const auto restored = ReadSlot(0);
  ASSERT_EQ(restored.size(), expected_after.size());
  for (std::size_t i = 0; i < restored.size(); ++i) {
    if (restored[i] != expected_after[i]) {
      FAIL() << "first byte mismatch at offset " << i << " (extent " << (i / kExtent) << " +"
             << (i % kExtent) << "): got " << static_cast<unsigned>(restored[i]) << " expected "
             << static_cast<unsigned>(expected_after[i]);
    }
  }
}

// A snapshot entry restored from the store whose next turn is snapshotted
// in turn: the restored shared blocks, unchanged, are bound to the slots
// they were read from (restored_blocks_), so its spill newly writes only
// its packed part, never a shared block twice (D-055).
TEST_F(SnapshotEntrySpillTest, ARestoredSnapshotsSharedBlocksAreNotWrittenAgain) {
  const auto input = Prompt(kTokens, 41);
  const rt::StateHandle claim = TakeSnapshot(input);
  ASSERT_NE(claim, 0U);
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).Clear().has_value());
  Close();
  auto plan = llm_->PrepareEntrySpill(claim, input, rt::serving_support::NowUnixMs(),
                                      SnapshotMeta(kTokens));
  ASSERT_TRUE(plan.has_value()) << plan.error();
  ASSERT_EQ(plan->shared.size(), 2U);
  const auto spilled = llm_->WriteEntrySpill(std::move(*plan));
  ASSERT_NE(spilled.store, 0U);
  const std::uint64_t used = store_->used_bytes();
  DropClaims();
  llm_->runner().slots().CollectRetiredState();

  // The next turn restores it and goes on, then is snapshotted at its end.
  auto next = input;
  const auto more = Prompt(32, 77);
  next.insert(next.end(), more.begin(), more.end());
  const std::uint64_t restores = llm_->entry_restores();
  llm_->OfferEntry(BranchAt(0), 0, next, kTokens, kTokens, spilled.store);
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(next, 0, head, reused));
  Close();
  ASSERT_EQ(reused, kTokens);
  ASSERT_EQ(llm_->entry_restores(), restores + 1);
  llm_->SnapshotEntryFor(BranchAt(0), std::numeric_limits<std::uint64_t>::max());
  auto taken = llm_->TakeEntrySnapshot(BranchAt(0), next);
  ASSERT_TRUE(taken.has_value());
  claims_.push_back(taken->claim);
  ASSERT_EQ(taken->count, next.size());

  auto again = llm_->PrepareEntrySpill(taken->claim, next, rt::serving_support::NowUnixMs(),
                                       SnapshotMeta(static_cast<std::uint32_t>(next.size())));
  ASSERT_TRUE(again.has_value()) << again.error();
  ASSERT_FALSE(again->stopped) << again->why;
  EXPECT_EQ(again->shared.size(), 2U);
  EXPECT_EQ(again->held.new_bytes, again->privates.size() * kExtent)
      << "its restored shared blocks are bound to the slots they were read from";
  const auto second = llm_->WriteEntrySpill(std::move(*again));
  ASSERT_NE(second.store, 0U);
  EXPECT_EQ(store_->used_bytes(), used + (second.written));
  EXPECT_TRUE(ended_.empty());
}

TEST_F(SnapshotEntrySpillTest, ACorruptPackedSlotIsRefusedAndEndsTheEntry) {
  const auto input = Prompt(kTokens, 33);
  const rt::StateHandle claim = TakeSnapshot(input);
  ASSERT_NE(claim, 0U);
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).Clear().has_value());
  Close();
  auto plan = llm_->PrepareEntrySpill(claim, input, rt::serving_support::NowUnixMs(),
                                      SnapshotMeta(kTokens));
  ASSERT_TRUE(plan.has_value()) << plan.error();
  const auto spilled = llm_->WriteEntrySpill(std::move(*plan));
  ASSERT_NE(spilled.store, 0U);
  DropClaims();
  llm_->runner().slots().CollectRetiredState();

  // Corrupt the packed private slot (the last slot written: index 2).
  {
    std::fstream slab(Slab(), std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(slab.good());
    slab.seekg(static_cast<std::streamoff>(2 * kExtent + 64));
    char b = 0;
    slab.read(&b, 1);
    b = static_cast<char>(b ^ 0x5A);
    slab.seekp(static_cast<std::streamoff>(2 * kExtent + 64));
    slab.write(&b, 1);
  }
  const std::uint64_t restores = llm_->entry_restores();
  EXPECT_NE(Resume(input, spilled.store), kTokens);
  EXPECT_EQ(llm_->entry_restores(), restores);
  ASSERT_EQ(ended_.size(), 1U);
  EXPECT_EQ(ended_[0].first, spilled.store);
  EXPECT_EQ(ended_[0].second, MissReason::kIntegrityFailure);
}

// M6 R5b6: a shared-prefix entry created via SnapshotEntry on a
// per-position model packs its private tail; it spills onto the entry store
// and restores digest-checked at its exact count.
TEST_F(EntrySpillTest, APackedPerPositionPrefixEntrySpillsAndRestoresExactly) {
  const auto prefix = Prompt(kTokens, 61);
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prefix, 0, head, reused));
  Close();
  auto snapped = llm_->SnapshotEntryBlocks(BranchAt(0));
  ASSERT_TRUE(snapped.has_value()) << snapped.error();
  ASSERT_TRUE(snapped->own);
  claims_.push_back(snapped->claim);

  // Move branch 0 on so only the prefix entry's claim holds its state.
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).Clear().has_value());
  Close();

  rt::EntryMeta meta = Meta();
  meta.entry_class = rt::EntryClass::kPrefix;
  meta.restore = {
      .rule = rt::RestorePoints::Rule::kSnapshots, .lowest_resume = 0, .snapshots = {kTokens}};
  meta.stages = {{.count = static_cast<std::uint32_t>(kTokens)}};
  auto plan =
      llm_->PrepareEntrySpill(snapped->claim, prefix, rt::serving_support::NowUnixMs(), meta);
  ASSERT_TRUE(plan.has_value()) << plan.error();
  EXPECT_TRUE(plan->keep.is_packed);
  ASSERT_GT(plan->privates.size(), 0U);
  const auto spilled = llm_->WriteEntrySpill(std::move(*plan));
  ASSERT_NE(spilled.store, 0U);

  DropClaims();
  llm_->runner().slots().CollectRetiredState();
  EXPECT_TRUE(llm_->runner().slots().retired_extents().empty());

  const std::uint64_t restores = llm_->entry_restores();
  EXPECT_EQ(Resume(prefix, spilled.store), kTokens);
  EXPECT_EQ(llm_->entry_restores(), restores + 1);
  EXPECT_TRUE(ended_.empty());
}

// M6 R5b6: a detached PublishPrefix snapshot outlives its source
// conversation's move onto the entry store automatically and serves another
// caller scope (via ForkEntry) without being touched by ConversationOntoStore.
TEST_F(EntrySpillTest, DetachedPrefixSnapshotSurvivesConversationMoveOntoStore) {
  const auto prefix = Prompt(256, 81);
  auto full = prefix;
  const auto tail = Prompt(64, 82);
  full.insert(full.end(), tail.begin(), tail.end());
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prefix, 0, head, reused));
  Close();
  auto pref_blocks = llm_->SnapshotEntryBlocks(BranchAt(0));
  ASSERT_TRUE(pref_blocks.has_value() && pref_blocks->own);
  ASSERT_EQ(pref_blocks->count, prefix.size());

  // Continue prefilling the same branch to the full prompt and publish its
  // continuation entry (attached to branch 0).
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).PreparePrompt(full, 0, head, reused));
  Close();
  auto cont_blocks = llm_->PublishBlocks(BranchAt(0));
  ASSERT_TRUE(cont_blocks.has_value() && cont_blocks->own);

  auto retention = rt::ServingRetention::Create(
      rt::RetentionBounds{.min_prefix_tokens = 256}, std::uint64_t{1} << 34U, kExtent,
      [&](rt::StateHandle h) {
        EXPECT_TRUE(node_->Call(
            [&]() -> en::Status {
              std::ignore = node_->catalog().DropClaim(llmp::catalog::ClaimFromHandle(h));
              return {};
            },
            "dropping entry claim"));
      });
  ASSERT_TRUE(retention.has_value());
  const auto now = rt::RetentionClock::now();
  const rt::PrefixDomain domain{
      .artifact_id = llm_->ArtifactId(), .plan_id = llm_->KeptLayout(), .conditioning = {}};
  const auto adm = retention->Admit(rt::TrackedRequest{.domain = domain,
                                                       .scope = "a",
                                                       .tokens = full,
                                                       .affinity = std::nullopt,
                                                       .mode = rt::RetainMode::kRetain,
                                                       .context_compacted = false},
                                    now);
  ASSERT_TRUE(adm.has_value());
  const rt::EntrySource src = llm_->SourceOf(BranchAt(0));
  auto pref_id = retention->PublishPrefix(adm->id, prefix,
                                          {.rule = rt::RestorePoints::Rule::kSnapshots,
                                           .lowest_resume = 0,
                                           .snapshots = {prefix.size()}},
                                          src, *pref_blocks, now);
  ASSERT_TRUE(pref_id.has_value() && pref_id->has_value());
  ASSERT_TRUE(
      retention->Retire(adm->id,
                        rt::Continuation{.publication = {.tokens = full, .restore = {}, .state = 0},
                                         .input_end = full.size()},
                        src, *cont_blocks, now));

  // Move the conversation's continuation onto the store, then simulate
  // DropState -> Changed(kEnded): the detached prefix stays resident and live.
  const auto lead = retention->Resting(src, now);
  ASSERT_TRUE(lead.has_value());
  const rt::RetainedEntry* e = retention->index().Get(lead->id);
  ASSERT_NE(e, nullptr);
  std::vector<rt::EntryStageMeta> stages;
  if (!lead->stage_counts.empty()) {
    for (const std::uint32_t sc : lead->stage_counts) stages.push_back({.count = sc});
  } else {
    stages.push_back({.count = static_cast<std::uint32_t>(lead->count)});
  }
  auto plan = llm_->PrepareEntrySpill(lead->claim, e->tokens, rt::serving_support::NowUnixMs(),
                                      rt::EntryMeta{.entry_class = e->entry_class,
                                                    .domain = domain,
                                                    .restore = e->restore,
                                                    .input_end = e->input_end,
                                                    .scope = e->scope,
                                                    .affinity = e->affinity,
                                                    .stages = std::move(stages)});
  ASSERT_TRUE(plan.has_value()) << plan.error();
  const auto res = llm_->WriteEntrySpill(std::move(*plan));
  ASSERT_NE(res.store, 0U);
  ASSERT_TRUE(retention->Spilled(lead->id, res.store));
  retention->Changed(src, rt::SourceChange::kEnded);
  EXPECT_EQ(retention->Stats().ended[static_cast<std::size_t>(MissReason::kEvicted)], 0U);
  EXPECT_EQ(retention->Stats().on_store, 1U);

  // Another scope hits the detached resident prefix entry and forks it cleanly.
  auto next = prefix;
  next.push_back(777);
  const auto other = retention->Admit(rt::TrackedRequest{.domain = domain,
                                                         .scope = "b",
                                                         .tokens = next,
                                                         .affinity = std::nullopt,
                                                         .mode = rt::RetainMode::kRetain,
                                                         .context_compacted = false},
                                      now);
  ASSERT_TRUE(other.has_value());
  ASSERT_TRUE(other->lookup.hit.has_value());
  EXPECT_EQ(other->lookup.hit->entry_class, rt::EntryClass::kPrefix);
  EXPECT_TRUE(other->own);
  EXPECT_EQ(other->spilled, 0U);
  llm_->OfferEntry(BranchAt(1), other->lookup.hit->state, next, prefix.size(), other->count);
  Open({&BranchAt(1)});
  ASSERT_TRUE(BranchAt(1).PreparePrompt(next, 0, head, reused));
  Close();
  EXPECT_EQ(reused, prefix.size());
  retention->Drop(other->id);
  retention->ReleaseClaims();
  llm_->runner().slots().CollectRetiredState();
}

// M6 R5b6: in-memory kPrefix entries still run when host-file checkpoints
// are disabled (spill_budget_ == 0), and PromptSession falls back to the
// host-file checkpoint when the prefix entry hook returns false.
TEST_F(EntrySpillTest, PrefixEntryIgnoresDisabledFileCheckpointsAndFallsBackOnFalse) {
  const auto prompt = Prompt(300, 91);
  // 1. With host-file prefix checkpoints disabled, the prefix-entry hook still runs.
  llm_->set_prefix_checkpoints(false);
  bool hook_ran = false;
  llm_->set_prefix_entry([&](rt::Llm::Branch&, std::uint64_t id, std::size_t boundary) {
    EXPECT_EQ(id, 7U);
    EXPECT_EQ(boundary, 256U);
    hook_ran = true;
    return true;
  });
  llm_->WantPrefixEntry(BranchAt(0), 7, 256);
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt, 0, head, reused, {}, nullptr, false, false, 256));
  Close();
  EXPECT_TRUE(hook_ran);
  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 0U);

  // 2. When the prefix-entry hook returns false and file checkpoints are
  // enabled, PromptSession falls back to CaptureSharedPrefixCheckpoint.
  llm_->set_prefix_checkpoints(true);
  llm_->set_spill_writes({});
  hook_ran = false;
  llm_->set_prefix_entry([&](rt::Llm::Branch&, std::uint64_t, std::size_t) {
    hook_ran = true;
    return false;
  });
  llm_->WantPrefixEntry(BranchAt(1), 8, 256);
  Open({&BranchAt(1)});
  ASSERT_TRUE(BranchAt(1).PreparePrompt(prompt, 0, head, reused, {}, nullptr, false, false, 256));
  Close();
  EXPECT_TRUE(hook_ran);
  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 1U);
}

// M6 R5b2f3: a corrupt block during branch restore (RestoreSpilled ->
// RestoreBranchFromStore) drops the orphaned store entry, clears non-held
// history/state, and lets the next turn recompute cleanly without error.
TEST_F(EntrySpillTest, ACorruptBlockOnBranchRestoreDropsStoreEntryAndRecomputes) {
  const auto tokens = Prompt(kTokens, 41);
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(tokens, 0, head, reused));
  Close();
  ASSERT_EQ(reused, 0U);
  const auto expected_head = head;

  auto plan = llm_->PrepareBranchSpill(BranchAt(0), rt::serving_support::NowUnixMs());
  ASSERT_TRUE(plan.has_value()) << plan.error();
  const auto res = llm_->WriteBranchSpill(BranchAt(0), std::move(*plan), /*drop_state=*/true);
  ASSERT_NE(res.store, 0U);
  ASSERT_TRUE(BranchAt(0).store_entry_evicted());
  ASSERT_EQ(BranchAt(0).store_entry(), res.store);
  ASSERT_EQ(llm_->ResidentStateBytes(BranchAt(0)), 0U);

  // Corrupt the stored block bytes on disk.
  std::fstream slab(Slab(), std::ios::in | std::ios::out | std::ios::binary);
  for (std::uint64_t at = 0; at < fs::file_size(Slab()); at += kExtent) {
    slab.seekg(static_cast<std::streamoff>(at + 4096));
    char byte = 0;
    slab.read(&byte, 1);
    slab.seekp(static_cast<std::streamoff>(at + 4096));
    byte = static_cast<char>(byte ^ 0x5a);
    slab.write(&byte, 1);
  }
  slab.close();

  // Continuing turn sees the corrupt block during RestoreSpilled ->
  // RestoreBranchFromStore, cleans up the branch and drops the orphaned store
  // entry, and returns cleanly ready to recompute from start.
  auto next = tokens;
  next.push_back(77);
  ended_.clear();
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).PreparePrompt(next, 0, head, reused));
  Close();
  EXPECT_EQ(reused, 0U);
  EXPECT_EQ(BranchAt(0).store_entry(), 0U);
  EXPECT_FALSE(BranchAt(0).store_entry_evicted());
  EXPECT_EQ(store_->Find(res.store), nullptr);
  EXPECT_NE(std::ranges::find_if(ended_,
                                 [&](const auto& p) {
                                   return p.first == res.store &&
                                          p.second == MissReason::kIntegrityFailure;
                                 }),
            ended_.end());
  // Recomputing the original prompt yields the exact expected head logits.
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).PreparePrompt(tokens, 0, head, reused));
  Close();
  EXPECT_EQ(reused, 0U);
  EXPECT_EQ(head, expected_head);
}

// M6 R5b2f3: an own resting entry on a branch survives WriteBranchSpill's
// eviction (detached via kLost before ReleaseIdleStateFor sends kEnded),
// while the branch's store entry stays marked clean.
TEST_F(EntrySpillTest, ARestingEntrySurvivesBranchStoreSpill) {
  const auto tokens = Prompt(kTokens, 52);
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(tokens, 0, head, reused));
  Close();
  auto blocks = llm_->PublishBlocks(BranchAt(0));
  ASSERT_TRUE(blocks.has_value()) << blocks.error();
  ASSERT_TRUE(blocks->own);
  claims_.push_back(blocks->claim);

  auto retention = rt::ServingRetention::Create(
      rt::RetentionBounds{.min_prefix_tokens = 256}, std::uint64_t{1} << 34U, kExtent,
      [this](rt::StateHandle claim) {
        std::ignore = node_->Call(
            [&]() -> en::Status {
              std::ignore = node_->catalog().DropClaim(llmp::catalog::ClaimFromHandle(claim));
              return {};
            },
            "dropping retention test claim");
      });
  ASSERT_TRUE(retention.has_value());
  llm_->set_source_change([&](const rt::Llm::Branch& b, rt::SourceChange change) {
    retention->Changed(b.model().SourceOf(b), change);
  });
  const auto now = rt::RetentionClock::now();
  const rt::PrefixDomain domain{
      .artifact_id = llm_->ArtifactId(), .plan_id = llm_->KeptLayout(), .conditioning = {}};
  const auto adm = retention->Admit(rt::TrackedRequest{.domain = domain,
                                                       .scope = "s",
                                                       .tokens = tokens,
                                                       .affinity = std::nullopt,
                                                       .mode = rt::RetainMode::kRetain,
                                                       .context_compacted = false},
                                    now);
  ASSERT_TRUE(adm.has_value());
  const rt::EntrySource src = llm_->SourceOf(BranchAt(0));
  ASSERT_TRUE(retention->Retire(
      adm->id,
      rt::Continuation{.publication = {.tokens = tokens, .restore = {}, .state = 0},
                       .input_end = tokens.size()},
      src, *blocks, now));
  claims_.pop_back();  // owned by retention now

  auto plan = llm_->PrepareBranchSpill(BranchAt(0), rt::serving_support::NowUnixMs());
  ASSERT_TRUE(plan.has_value()) << plan.error();
  const auto res = llm_->WriteBranchSpill(BranchAt(0), std::move(*plan), /*drop_state=*/true);
  ASSERT_NE(res.store, 0U);
  EXPECT_TRUE(BranchAt(0).store_entry_clean());
  EXPECT_TRUE(BranchAt(0).store_entry_evicted());
  EXPECT_EQ(retention->Stats().ended[static_cast<std::size_t>(MissReason::kEvicted)], 0U);
  EXPECT_EQ(retention->Outlived(llm_.get()).size(), 1U);
  llm_->set_source_change({});
  retention->ReleaseClaims();
  llm_->runner().slots().CollectRetiredState();
}

// M6 M3: branch-level spills without a RetentionIndex entry (e.g., when
// retained_state_gib = 0) are released by compaction (scope + affinity) and
// explicit close (scope + lineage), while foreign scopes/sessions and resident
// state remain untouched (D-007, D-148).
TEST_F(EntrySpillTest, BranchSpillReleaseMatchesAffinityAndLineage) {
  const auto tokens = Prompt(kTokens, 53);
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(tokens, 0, head, reused));
  Close();

  const rt::Affinity alpha{.session = {0x11, 0x22, 0x33}, .agent = std::nullopt};
  const rt::Affinity beta{.session = {0x44, 0x55, 0x66}, .agent = std::nullopt};
  BranchAt(0).set_release({.scope = "scope-a", .affinity = alpha, .lineage = 7});

  auto plan = llm_->PrepareBranchSpill(BranchAt(0), rt::serving_support::NowUnixMs());
  ASSERT_TRUE(plan.has_value()) << plan.error();
  const auto res = llm_->WriteBranchSpill(BranchAt(0), std::move(*plan), /*drop_state=*/true);
  ASSERT_NE(res.store, 0U);
  ASSERT_TRUE(BranchAt(0).store_entry_evicted());
  ASSERT_GT(store_->used_bytes(), 0U);

  // Wrong scope or wrong affinity/lineage releases nothing.
  llm_->ReleaseBranchSpills("scope-b", alpha, 7);
  llm_->ReleaseBranchSpills("scope-a", beta, 99);
  EXPECT_EQ(BranchAt(0).store_entry(), res.store);
  EXPECT_TRUE(BranchAt(0).store_entry_evicted());
  EXPECT_GT(store_->used_bytes(), 0U);

  // Matching affinity (compaction) drops the evicted store entry and history.
  llm_->ReleaseBranchSpills("scope-a", alpha, 0);
  EXPECT_EQ(BranchAt(0).store_entry(), 0U);
  EXPECT_FALSE(BranchAt(0).store_entry_evicted());
  EXPECT_TRUE(BranchAt(0).history().empty());
  EXPECT_FALSE(BranchAt(0).release().has_value());
  EXPECT_EQ(store_->used_bytes(), 0U);

  // Repeat with lineage match (explicit close).
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).PreparePrompt(tokens, 0, head, reused));
  Close();
  BranchAt(0).set_release({.scope = "scope-a", .affinity = alpha, .lineage = 42});
  auto plan2 = llm_->PrepareBranchSpill(BranchAt(0), rt::serving_support::NowUnixMs());
  ASSERT_TRUE(plan2.has_value()) << plan2.error();
  const auto res2 = llm_->WriteBranchSpill(BranchAt(0), std::move(*plan2), /*drop_state=*/true);
  ASSERT_NE(res2.store, 0U);
  llm_->ReleaseBranchSpills("scope-a", std::nullopt, 42);
  EXPECT_EQ(BranchAt(0).store_entry(), 0U);
  EXPECT_FALSE(BranchAt(0).store_entry_evicted());
  EXPECT_TRUE(BranchAt(0).history().empty());
  EXPECT_EQ(store_->used_bytes(), 0U);

  // Resident branch (D-007): release clears release tag without evicting state.
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).PreparePrompt(tokens, 0, head, reused));
  Close();
  const std::uint64_t resident_before = llm_->ResidentStateBytes(BranchAt(0));
  ASSERT_GT(resident_before, 0U);
  BranchAt(0).set_release({.scope = "scope-a", .affinity = alpha, .lineage = 77});
  llm_->ReleaseBranchSpills("scope-a", alpha, 0);
  EXPECT_FALSE(BranchAt(0).release().has_value());
  EXPECT_EQ(llm_->ResidentStateBytes(BranchAt(0)), resident_before);
  EXPECT_FALSE(BranchAt(0).history().empty());
}

// M6 R5b2f2: a multi-stage entry (per-position target + packed MTP snapshot +
// unsettled block drafter) spills onto the entry store with per-stage metadata,
// restores exact content at full length, refuses a shorter prefix on packed
// snapshots, and refuses mismatched stage metadata.
class MultiStageEntrySpillTest : public LlmFixture {
 protected:
  void SetUp() override {
    LlmFixture::SetUp();
    cell_bytes_ = 8192;  // 256 positions an extent
    drafter_cell_bytes_ = 8192;
    extent_layouts_ = true;
    Start(/*drafters=*/true, /*speculate=*/true);
    store_root_ = root_ / "ms-entry-spill";
    fs::create_directories(store_root_);
    fs::permissions(store_root_, fs::perms::owner_all, fs::perm_options::replace);
    dir_ = ::open(store_root_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    ASSERT_GE(dir_, 0);
    auto store = spill::SpillStore::Open(dir_, {.capacity_bytes = 64 * kExtent,
                                                .slot_bytes = kExtent,
                                                .slab_slots = 64,
                                                .build = "build",
                                                .keep_across_restart = false,
                                                .now_unix_ms = rt::serving_support::NowUnixMs(),
                                                .retention_ms = 86'400'000});
    ASSERT_TRUE(store.has_value()) << store.error();
    store_ = std::move(*store);
    budget_.emplace(
        SpillBudgetSettings{.burst_bytes = std::uint64_t{1} << 40U, .refill_bytes_per_second = 1.0},
        SpillWriteBudget::Clock::now());
    io_ = std::make_unique<en::FileTransfers>(*node_);
    ASSERT_TRUE(io_->Open(8, kExtent));
    llm_->set_entry_store(
        store_.get(), &*budget_,
        [this](std::uint64_t id, MissReason why) { ended_.emplace_back(id, why); }, io_.get());
  }
  void TearDown() override {
    if (node_ != nullptr) {
      for (const rt::StateHandle claim : claims_) {
        std::ignore = node_->Call(
            [&]() -> en::Status {
              std::ignore = node_->catalog().DropClaim(llmp::catalog::ClaimFromHandle(claim));
              return {};
            },
            "dropping test claims");
      }
      claims_.clear();
    }
    if (llm_ != nullptr) llm_->set_entry_store(nullptr, nullptr, {}, nullptr);
    io_.reset();
    store_.reset();
    if (dir_ >= 0) ::close(dir_);
    LlmFixture::TearDown();
  }
  fs::path store_root_;
  int dir_ = -1;
  std::unique_ptr<en::FileTransfers> io_;
  std::unique_ptr<spill::SpillStore> store_;
  std::optional<SpillWriteBudget> budget_;
  std::vector<std::pair<std::uint64_t, MissReason>> ended_;
  std::vector<rt::StateHandle> claims_;
};

TEST_F(MultiStageEntrySpillTest, AMultiStageEntrySpillsAndRestoresExactly) {
  ASSERT_GT(llm_->runner().slots().stages(), 1U);
  const auto tokens = Prompt(kTokens, 33);
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(tokens, 0, head, reused));
  Close();
  const auto expected_head = head;
  auto blocks = llm_->SnapshotEntryBlocks(BranchAt(0));
  ASSERT_TRUE(blocks.has_value()) << blocks.error();
  claims_.push_back(blocks->claim);
  ASSERT_TRUE(blocks->own);
  ASSERT_EQ(blocks->stage_counts.size(), llm_->runner().slots().stages());

  // Move branch 0 off so the claim alone holds the multi-stage entry.
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).Clear().has_value());
  Close();

  rt::EntryMeta meta;
  meta.domain.artifact_id = llm_->ArtifactId();
  meta.domain.plan_id = llm_->KeptLayout();
  meta.restore.rule = rt::RestorePoints::Rule::kSnapshots;
  meta.restore.snapshots = {tokens.size()};
  for (const std::uint32_t sc : blocks->stage_counts) meta.stages.push_back({.count = sc});

  auto plan =
      llm_->PrepareEntrySpill(blocks->claim, tokens, rt::serving_support::NowUnixMs(), meta);
  ASSERT_TRUE(plan.has_value()) << plan.error();
  EXPECT_FALSE(plan->shared.empty());
  EXPECT_FALSE(plan->stage_keeps.empty());
  const auto spilled = llm_->WriteEntrySpill(std::move(*plan));
  ASSERT_NE(spilled.store, 0U);
  EXPECT_GT(spilled.written, 0U);

  const auto* stored = store_->Find(spilled.store);
  ASSERT_NE(stored, nullptr);
  auto parsed = rt::ParseEntryMeta(stored->meta);
  ASSERT_TRUE(parsed.has_value()) << parsed.error();
  EXPECT_EQ(parsed->stages.size(), llm_->runner().slots().stages());
  EXPECT_TRUE(parsed->stages[0].packed) << "SnapshotEntryBlocks packs stage 0's tail";
  EXPECT_TRUE(parsed->stages[1].packed) << "MTP drafter stage is packed";
  EXPECT_FALSE(parsed->stages[2].packed) << "unsettled block drafter claims nothing";
  EXPECT_EQ(parsed->stages[2].count, 0U);
  EXPECT_TRUE(parsed->stages[2].blocks.empty());

  // Full restore into branch 1 (all settled stages, including packed MTP).
  // Compare logits after continuing with the exact same suffix against branch 0.
  auto prompt = tokens;
  const auto more = Prompt(32, 88);
  prompt.insert(prompt.end(), more.begin(), more.end());
  llm_->OfferEntry(BranchAt(1), 0, prompt, tokens.size(), tokens.size(), spilled.store,
                   blocks->stage_counts);
  Open({&BranchAt(1)});
  ASSERT_TRUE(BranchAt(1).PreparePrompt(prompt, 0, head, reused));
  Close();
  EXPECT_EQ(reused, kTokens);
  EXPECT_FALSE(head.empty());
  const auto restored_head = head;

  // Fresh recompute on branch 1 matches the restored multi-stage entry's logits.
  Open({&BranchAt(1)});
  ASSERT_TRUE(BranchAt(1).Clear().has_value());
  ASSERT_TRUE(BranchAt(1).PreparePrompt(prompt, 0, head, reused));
  Close();
  EXPECT_EQ(reused, 0U);
  EXPECT_EQ(restored_head, head);
  EXPECT_FALSE(expected_head.empty());

  // A packed snapshot entry refuses a shorter prefix restore (exact count only).
  Open({&BranchAt(1)});
  ASSERT_TRUE(BranchAt(1).Clear().has_value());
  Close();
  const std::size_t partial = 300;
  llm_->OfferEntry(BranchAt(1), 0, prompt, partial, tokens.size(), spilled.store,
                   blocks->stage_counts);
  Open({&BranchAt(1)});
  ASSERT_TRUE(BranchAt(1).PreparePrompt(prompt, 0, head, reused));
  Close();
  EXPECT_EQ(reused, 0U);
  EXPECT_EQ(llm_->entry_restores(), 1U);
  EXPECT_EQ(llm_->partial_entry_restores(), 0U);
  EXPECT_TRUE(ended_.empty());

  // Mismatched stage metadata (wrong stage count) is refused.
  auto bad_meta = *parsed;
  bad_meta.stages.pop_back();
  auto bad_plan =
      llm_->PrepareEntrySpill(blocks->claim, tokens, rt::serving_support::NowUnixMs(), bad_meta);
  EXPECT_FALSE(bad_plan.has_value()) << "wrong stage count must be refused";
}

// M6 R5b2f3: a 3-stage entry whose middle stage (packed MTP) is skipped during
// a partial-position restore still advances shared_base/private_base so the
// trailing stage (stage 2) reads its own blocks instead of stage 1's.
TEST_F(MultiStageEntrySpillTest, ASkippedMiddlePackedStageStillAdvancesBlockBaseForLaterStage) {
  ASSERT_EQ(llm_->runner().slots().stages(), 3U);
  const auto tokens = Prompt(kTokens, 77);
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(tokens, 0, head, reused));
  Close();
  auto blocks = llm_->SnapshotEntryBlocks(BranchAt(0));
  ASSERT_TRUE(blocks.has_value()) << blocks.error();
  claims_.push_back(blocks->claim);
  ASSERT_EQ(blocks->stage_counts.size(), 3U);
  const std::uint32_t s0_count = blocks->stage_counts[0];
  const std::uint32_t s1_count = blocks->stage_counts[1];
  ASSERT_GT(s1_count, 0U);

  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).Clear().has_value());
  Close();

  rt::EntryMeta meta;
  meta.domain.artifact_id = llm_->ArtifactId();
  meta.domain.plan_id = llm_->KeptLayout();
  meta.restore.rule = rt::RestorePoints::Rule::kSnapshots;
  meta.restore.snapshots = {s0_count};
  for (const std::uint32_t sc : blocks->stage_counts) meta.stages.push_back({.count = sc});

  auto plan =
      llm_->PrepareEntrySpill(blocks->claim, tokens, rt::serving_support::NowUnixMs(), meta);
  ASSERT_TRUE(plan.has_value()) << plan.error();
  const auto spilled = llm_->WriteEntrySpill(std::move(*plan));
  ASSERT_NE(spilled.store, 0U);
  const auto* stored = store_->Find(spilled.store);
  ASSERT_NE(stored, nullptr);
  auto parsed = rt::ParseEntryMeta(stored->meta);
  ASSERT_TRUE(parsed.has_value()) << parsed.error();
  ASSERT_EQ(parsed->stages.size(), 3U);
  ASSERT_TRUE(parsed->stages[1].packed);
  ASSERT_GT(parsed->stages[1].shared_blocks + parsed->stages[1].private_blocks, 0U);

  // Build a 3-stage store entry where stage 0 is per-position (so `partial`
  // is admissible), stage 1 is packed at `s1_count` (skipped at `partial`),
  // and stage 2 is packed at `partial` with distinct block bytes placed
  // strictly after stage 1's blocks.
  const std::uint32_t partial = 256;
  ASSERT_LT(partial, s1_count);
  auto s2_plan =
      llm_->runner().slots().EntryRestorePlan(/*stage=*/2, partial, /*force_packed=*/true);
  ASSERT_TRUE(s2_plan.has_value()) << s2_plan.error();
  std::vector<std::uint64_t> s2_blocks;
  for (std::size_t p = 0; p < s2_plan->pack_extents; ++p) s2_blocks.push_back(p);
  rt::EntryMeta m3 = *parsed;
  m3.restore.rule = rt::RestorePoints::Rule::kAnyPosition;
  m3.restore.snapshots.clear();
  m3.stages[0].packed = false;
  m3.stages[2].count = partial;
  m3.stages[2].packed = true;
  m3.stages[2].shared_blocks = 0;
  m3.stages[2].private_blocks = static_cast<std::uint32_t>(s2_blocks.size());
  m3.stages[2].blocks = s2_blocks;
  const std::uint32_t total_shared =
      m3.stages[0].shared_blocks + m3.stages[1].shared_blocks + m3.stages[2].shared_blocks;
  const std::uint32_t total_private =
      m3.stages[0].private_blocks + m3.stages[1].private_blocks + m3.stages[2].private_blocks;
  auto reads = store_->BeginRestore(
      spilled.store, {.shared_blocks = stored->shared_blocks, .with_private = true, .blocks = {}});
  ASSERT_TRUE(reads.has_value()) << spill::ToString(reads.error());
  std::vector<std::vector<std::byte>> shared_bytes(total_shared, std::vector<std::byte>(kExtent));
  std::vector<std::vector<std::byte>> private_bytes(total_private, std::vector<std::byte>(kExtent));
  for (const auto& t : *reads) {
    auto& dst = t.shared ? shared_bytes[t.index] : private_bytes[t.index];
    ASSERT_EQ(::pread(t.fd, dst.data(), kExtent, static_cast<off_t>(t.offset)),
              static_cast<ssize_t>(kExtent));
    store_->EndRead(t.slot);
  }
  for (std::size_t p = 0; p < s2_blocks.size(); ++p) {
    std::ranges::fill(private_bytes[m3.stages[0].private_blocks + m3.stages[1].private_blocks + p],
                      std::byte{0x42});
  }
  std::vector<spill::BlockKey> shared_keys;
  shared_keys.reserve(total_shared);
  for (std::uint32_t i = 0; i < total_shared; ++i) {
    shared_keys.push_back({.incarnation = 1, .lineage = 1000 + i, .generation = 1});
  }
  const auto now_ms = rt::serving_support::NowUnixMs();
  auto begun = store_->BeginSpill({.artifact = llm_->ArtifactId(),
                                   .layout = llm_->KeptLayout(),
                                   .tokens = tokens,
                                   .used_unix_ms = now_ms,
                                   .shared = std::move(shared_keys),
                                   .private_blocks = total_private,
                                   .meta = rt::EncodeEntryMeta(m3)},
                                  *budget_, SpillWriteBudget::Clock::now(), now_ms);
  ASSERT_TRUE(begun.has_value()) << spill::ToString(begun.error());
  for (const auto& w : begun->writes) {
    const auto& src = w.shared ? shared_bytes[w.index] : private_bytes[w.index];
    ASSERT_EQ(::pwrite(w.fd, src.data(), kExtent, static_cast<off_t>(w.offset)),
              static_cast<ssize_t>(kExtent));
    std::ignore = store_->FinishWrite(w.slot, spill::WriteOutcome::kDone, *budget_,
                                      llmp::base::Xxh3_128(src));
  }
  ASSERT_NE(store_->Find(begun->entry), nullptr);
  ASSERT_EQ(store_->Find(begun->entry)->state, spill::EntryState::kSpilled);

  // Restore at `partial`: stage 0 restores `partial`, stage 1 (packed, count
  // `s1_count != partial`) is SKIPPED, stage 2 (packed, count `partial`)
  // MUST advance past stage 1's block indices and restore its own 0x42 block.
  auto prompt = tokens;
  const std::array<std::uint32_t, 3> stage_counts{s0_count, s1_count, partial};
  llm_->OfferEntry(BranchAt(1), 0, prompt, partial, s0_count, begun->entry, stage_counts);
  ended_.clear();
  Open({&BranchAt(1)});
  ASSERT_TRUE(BranchAt(1).PreparePrompt(prompt, 0, head, reused));
  Close();
  EXPECT_EQ(reused, partial) << "stage 2 must read past skipped stage 1's block base";
  EXPECT_EQ(llm_->entry_restores(), 1U);
  EXPECT_EQ(llm_->partial_entry_restores(), 1U);
  EXPECT_TRUE(ended_.empty());
}

}  // namespace
