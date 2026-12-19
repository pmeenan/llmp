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
  meta->blocks.pop_back();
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

}  // namespace
