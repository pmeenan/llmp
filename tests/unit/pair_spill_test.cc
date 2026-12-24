// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "spill_fixture.h"
namespace {
TEST(PairSpill, BothVotesRequiredAndEitherMissWithdrawsBoth) {
  using namespace llmp::runtime;
  Dir a(Scratch("pair-a")), b(Scratch("pair-b"));
  auto left = SpillStore::Open(a.fd, Settings(16)), right = SpillStore::Open(b.fd, Settings(16));
  ASSERT_TRUE(left && right);
  auto& x = **left;
  auto& y = **right;
  auto budget = Budget();
  Buffer host(kSlot);
  for (unsigned trial = 1; trial <= 4; ++trial) {
    auto begin = [&](SpillStore& store, unsigned rank) {
      EntryMeta meta;
      meta.pair = PairEntry{trial, "digest", rank, 1234};
      meta.stages.push_back({.count = 3, .private_blocks = 1, .blocks = {0}});
      auto spec = Spec({}, 1);
      spec.meta = EncodeEntryMeta(meta);
      return store.BeginSpill(std::move(spec), budget, Clock::time_point{}, kNow);
    };
    auto l = begin(x, 0), r = begin(y, 1);
    ASSERT_TRUE(l && r);
    WriteAll(x, budget, *l);
    EXPECT_FALSE(RestoreAll(x, l->entry));
    if (trial == 2) {
      (void)y.FinishWrite(r->writes.front().slot, WriteOutcome::kNotStarted, budget, {});
    } else
      WriteAll(y, budget, *r, 9);
    auto lv = x.PairVote(l->entry), rv = y.PairVote(r->entry);
    EXPECT_EQ(x.ConfirmPairedEntry(l->entry, rv), trial != 2);
    EXPECT_EQ(y.ConfirmPairedEntry(r->entry, lv), trial != 2);
    if (trial == 1) {
      EXPECT_TRUE(x.VerifyPairedEntry(l->entry, host.span()));
      EXPECT_TRUE(y.VerifyPairedEntry(r->entry, host.span()));
      EXPECT_FALSE(RestoreAll(x, l->entry));
      const auto a_vote = x.RestoreVote(l->entry), b_vote = y.RestoreVote(r->entry);
      ASSERT_TRUE(x.ConfirmPairedRestore(l->entry, b_vote));
      ASSERT_TRUE(y.ConfirmPairedRestore(r->entry, a_vote));
      EXPECT_TRUE(RestoreAll(x, l->entry) && RestoreAll(y, r->entry));
      EXPECT_FALSE(RestoreAll(x, l->entry));
      EXPECT_TRUE(y.SweepExpired(kNow + 2 * kDay, kDay).empty());
      EXPECT_TRUE(x.SweepExpired(kNow + 2 * kDay, kDay).empty());
      x.ReconcilePairedEntries({});
      y.ReconcilePairedEntries({});
    } else if (trial == 3) {
      const auto& t = r->writes.front();
      Fill(host.span(), 22);
      ASSERT_TRUE(pf::TransferDirectFile(t.fd, t.offset, host.span(), true));
      EXPECT_TRUE(x.VerifyPairedEntry(l->entry, host.span()));
      EXPECT_FALSE(y.VerifyPairedEntry(r->entry, host.span()));
      EXPECT_FALSE(x.ConfirmPairedRestore(l->entry, y.RestoreVote(r->entry)));
    } else if (trial == 4) {
      x.ReconcilePairedEntries({});
      y.ReconcilePairedEntries({});
    }
    EXPECT_TRUE(x.entries().empty() && y.entries().empty());
  }
}
}  // namespace
