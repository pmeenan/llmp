// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The entry spill store and the spill write budget (D-055 as amended
// 2026-12-17; runtime/spill_store.h, memory/spill_budget.h), host-only:
// the budget's bucket, override and value gate; block-level dedupe and
// its accounting; quarantine of an uncertain write; corruption, truncation
// and stale-slot injection caught before any state is used; writes racing
// a close, a fork and expiry; punching only after I/O retires; and the one
// durable entry records' adoption across a restart or wipe at startup. The
// transfers the storage lane makes in production are made here
// synchronously with direct I/O, in the build tree's scratch
// (LLMP_TEST_SCRATCH), on a filesystem with direct I/O.

#include "runtime/spill_store.h"

#include <fcntl.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/xxh3.h"
#include "memory/spill_budget.h"
#include "platform/direct_io.h"
#include "platform/kept_files.h"
#include "runtime/durable_record.h"

namespace {

namespace fs = std::filesystem;
namespace pf = llmp::platform;
namespace spill = llmp::runtime::spill;
using llmp::memory::SpillBudgetFor;
using llmp::memory::SpillBudgetSettings;
using llmp::memory::SpillWriteBudget;
using spill::BlockKey;
using spill::EntrySpec;
using spill::EntryState;
using spill::Refusal;
using spill::SpillStore;
using spill::StoreSettings;
using spill::Transfer;
using spill::WriteOutcome;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using Clock = SpillWriteBudget::Clock;

constexpr std::uint64_t kSlot = std::uint64_t{64}
                                << 10U;  // small slots: the tests' files stay small
constexpr std::uint32_t kSlabSlots = 4;
constexpr std::int64_t kNow = 1'800'000'000'000;
constexpr std::int64_t kDay = 86'400'000;

fs::path Scratch(std::string_view name) {
  const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const fs::path root = base != nullptr ? fs::path(base) : fs::path(::testing::TempDir());
  const fs::path path = root / std::format("spill-{}-{}", name, ::getpid());
  fs::remove_all(path);
  fs::create_directories(path);
  fs::permissions(path, fs::perms::owner_all);
  return path;
}

// An open directory, closed at the end.
struct Dir {
  explicit Dir(const fs::path& path) : fd(::open(path.c_str(), O_RDONLY | O_DIRECTORY)) {}
  Dir(const Dir&) = delete;
  Dir& operator=(const Dir&) = delete;
  Dir(Dir&&) = delete;
  Dir& operator=(Dir&&) = delete;
  ~Dir() {
    if (fd >= 0) (void)::close(fd);
  }
  int fd;
};

// Direct-I/O memory.
struct Buffer {
  explicit Buffer(std::uint64_t bytes)
      : data(static_cast<std::byte*>(std::aligned_alloc(4096, bytes))), size(bytes) {}
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&&) = delete;
  Buffer& operator=(Buffer&&) = delete;
  ~Buffer() { std::free(data); }  // NOLINT(cppcoreguidelines-no-malloc)
  std::span<std::byte> span() const { return {data, size}; }
  std::byte* data;
  std::uint64_t size;
};

StoreSettings Settings(std::uint64_t slots, bool keep = false) {
  return {.capacity_bytes = slots * kSlot,
          .slot_bytes = kSlot,
          .slab_slots = kSlabSlots,
          .build = "build-1",
          .keep_across_restart = keep,
          .now_unix_ms = kNow,
          .retention_ms = 7 * kDay};
}

SpillWriteBudget Budget(std::uint64_t burst = std::uint64_t{1} << 40U, double per_second = 1.0) {
  return SpillWriteBudget({.burst_bytes = burst, .refill_bytes_per_second = per_second},
                          Clock::time_point{});
}

EntrySpec Spec(std::vector<BlockKey> shared, std::uint32_t privates,
               std::vector<std::int32_t> tokens = {1, 2, 3}) {
  return {.artifact = "a1",
          .layout = "l1",
          .tokens = std::move(tokens),
          .used_unix_ms = kNow,
          .shared = std::move(shared),
          .private_blocks = privates};
}

// The pattern a block of `seed` holds.
void Fill(std::span<std::byte> bytes, std::uint32_t seed) {
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<std::byte>((i * 131) + seed);
  }
}

// Makes every write the plan asks for, as the storage lane would, and
// reports each done with its digest.
std::vector<spill::EntryId> WriteAll(SpillStore& store, SpillWriteBudget& budget,
                                     const spill::SpillPlan& plan, std::uint32_t seed = 7) {
  std::vector<spill::EntryId> spilled;
  Buffer buffer(kSlot);
  for (const Transfer& t : plan.writes) {
    Fill(buffer.span(), seed + t.index + (t.shared ? 0 : 1000));
    EXPECT_TRUE(pf::TransferDirectFile(t.fd, t.offset, buffer.span(), true).has_value());
    const auto settled =
        store.FinishWrite(t.slot, WriteOutcome::kDone, budget, llmp::base::Xxh3_128(buffer.span()));
    spilled.insert(spilled.end(), settled.spilled.begin(), settled.spilled.end());
  }
  return spilled;
}

// Reads every block of a restore back and verifies it; true if all match.
bool RestoreAll(SpillStore& store, spill::EntryId entry) {
  auto reads = store.BeginRestore(entry);
  if (!reads) return false;
  Buffer buffer(kSlot);
  bool ok = true;
  for (const Transfer& t : *reads) {
    ok = pf::TransferDirectFile(t.fd, t.offset, buffer.span(), false).has_value() &&
         store.Verify(t, buffer.span()) && ok;
    store.EndRead(t.slot);
  }
  return ok;
}

std::uint64_t AllocatedBytes(const fs::path& file) {
  struct stat st{};
  EXPECT_EQ(::stat(file.c_str(), &st), 0);
  return static_cast<std::uint64_t>(st.st_blocks) * 512;
}

// ---------------------------------------------------------------- budget

TEST(SpillWriteBudget, DefaultsToTwoPercentOfTheFilesystemADayWithABurstOfSSpill) {
  const SpillBudgetSettings settings = SpillBudgetFor(1'000'000 * 86'400ULL, 4096, std::nullopt);
  EXPECT_EQ(settings.burst_bytes, 4096U);
  EXPECT_DOUBLE_EQ(settings.refill_bytes_per_second, 20'000.0);  // 2% of it a day
  const SpillBudgetSettings set = SpillBudgetFor(1'000'000, 4096, 1);
  EXPECT_DOUBLE_EQ(set.refill_bytes_per_second, static_cast<double>(1ULL << 30U) / 86'400.0);
  // 0 disables spill writes, whatever the filesystem.
  SpillWriteBudget off(SpillBudgetFor(1ULL << 40U, 1ULL << 30U, 0), Clock::time_point{});
  EXPECT_FALSE(off.enabled());
  EXPECT_FALSE(off.TryCharge(1, Clock::time_point{} + std::chrono::hours(48)));
  EXPECT_TRUE(off.TryCharge(0, Clock::time_point{}));  // nothing to write passes
  EXPECT_FALSE(off.WorthSpilling(1e9, 0.0, 0.0, Clock::time_point{}));
  EXPECT_EQ(off.written_bytes(), 0U);
  // No burst (S_spill of 0) disables it too.
  EXPECT_FALSE(
      SpillWriteBudget({.burst_bytes = 0, .refill_bytes_per_second = 1.0}, Clock::time_point{})
          .enabled());
}

TEST(SpillWriteBudget, ABucketThatRunsOutRefusesWholeAndRefillsWithTime) {
  const Clock::time_point t0{};
  SpillWriteBudget budget({.burst_bytes = 1000, .refill_bytes_per_second = 10.0}, t0);
  EXPECT_EQ(budget.Available(t0), 1000U);  // starts full
  EXPECT_TRUE(budget.TryCharge(600, t0));
  EXPECT_FALSE(budget.TryCharge(600, t0));  // all or nothing: 400 left
  EXPECT_EQ(budget.Available(t0), 400U);
  EXPECT_EQ(budget.refusals(), 1U);
  EXPECT_TRUE(budget.TryCharge(600, t0 + std::chrono::seconds(20)));  // 400 + 200
  EXPECT_EQ(budget.Available(t0 + std::chrono::seconds(20)), 0U);
  // Never past the burst, and an older time adds nothing.
  EXPECT_EQ(budget.Available(t0 + std::chrono::hours(1)), 1000U);
  EXPECT_EQ(budget.Available(t0), 1000U);
  // Charged is not written: only writes retired whole count.
  EXPECT_EQ(budget.written_bytes(), 0U);
  budget.Wrote(600);
  EXPECT_EQ(budget.written_bytes(), 600U);
  // A charge whose write never started comes back, never past the burst.
  const auto later = t0 + std::chrono::hours(1);
  ASSERT_TRUE(budget.TryCharge(500, later));
  EXPECT_FALSE(budget.Covers(501, later));
  budget.Refund(500);
  EXPECT_EQ(budget.Available(later), 1000U);
  budget.Refund(500);
  EXPECT_EQ(budget.Available(later), 1000U);
}

TEST(SpillWriteBudget, ARestartRefillsOnlyForTheWallTimeSince) {
  const Clock::time_point t0{};
  SpillWriteBudget budget({.burst_bytes = 1000, .refill_bytes_per_second = 10.0}, t0);
  ASSERT_TRUE(budget.TryCharge(900, t0));
  const llmp::memory::SpillBudgetLevel saved = budget.Level(t0, kNow);
  EXPECT_EQ(saved.bytes, 100U);
  EXPECT_EQ(saved.unix_ms, kNow);
  // The next process: 10 s later, 100 more bytes; never past the burst.
  SpillWriteBudget next({.burst_bytes = 1000, .refill_bytes_per_second = 10.0}, t0);
  next.Restore(saved, t0, kNow + 10'000);
  EXPECT_EQ(next.Available(t0), 200U);
  next.Restore(saved, t0, kNow + kDay);
  EXPECT_EQ(next.Available(t0), 1000U);
  // A clock stepped back counts as no time.
  next.Restore(saved, t0, kNow - kDay);
  EXPECT_EQ(next.Available(t0), 100U);
  // A negative stamp is a torn record: empty, with no overflow at extremes.
  next.Restore({.bytes = 100, .unix_ms = -1}, t0, kNow);
  EXPECT_EQ(next.Available(t0), 0U);
  next.Restore({.bytes = 100, .unix_ms = 0}, t0, std::numeric_limits<std::int64_t>::max());
  EXPECT_EQ(next.Available(t0), 1000U);
  // S_spill: the budget within the free space less the reserve.
  constexpr std::uint64_t kGib = std::uint64_t{1} << 30U;
  EXPECT_EQ(llmp::memory::EffectiveSpillBytes(128 * kGib, 1000 * kGib), 128 * kGib);
  EXPECT_EQ(llmp::memory::EffectiveSpillBytes(128 * kGib, 100 * kGib), 84 * kGib);
  EXPECT_EQ(llmp::memory::EffectiveSpillBytes(128 * kGib, 10 * kGib), 0U);
}

TEST(SpillWriteBudget, TheValueGateRisesAsTheBucketEmpties) {
  const Clock::time_point t0{};
  SpillWriteBudget budget({.burst_bytes = 1000, .refill_bytes_per_second = 0.001}, t0);
  // Full: a spill that saves more than it costs passes; one that does not, never.
  EXPECT_TRUE(budget.WorthSpilling(1.1, 0.5, 0.5, t0));
  EXPECT_FALSE(budget.WorthSpilling(0.9, 0.5, 0.5, t0));
  ASSERT_TRUE(budget.TryCharge(750, t0));  // a quarter left: a margin of 4
  EXPECT_FALSE(budget.WorthSpilling(3.9, 0.5, 0.5, t0));
  EXPECT_TRUE(budget.WorthSpilling(4.1, 0.5, 0.5, t0));
  ASSERT_TRUE(budget.TryCharge(250, t0));  // empty: the largest margin
  EXPECT_FALSE(budget.WorthSpilling(1000.0, 0.5, 0.5, t0));
  EXPECT_TRUE(budget.WorthSpilling(1025.0, 0.5, 0.5, t0));
}

// ---------------------------------------------------------------- store

TEST(SpillStore, ItsDirectoryAndSlabsArePrivateAndPreallocated) {
  const fs::path root = Scratch("private");
  Dir spill(root);
  std::ofstream(root / "unrelated") << "kept";
  auto store = SpillStore::Open(spill.fd, Settings(16));
  ASSERT_TRUE(store.has_value()) << store.error();
  auto budget = Budget();
  auto plan = (*store)->BeginSpill(Spec({}, 1), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(plan.has_value());
  const fs::path dir = root / "entries";
  EXPECT_EQ(fs::status(dir).permissions() & fs::perms::all, fs::perms::owner_all);
  const fs::path slab = dir / "slab-0.spill";
  EXPECT_EQ(fs::status(slab).permissions() & fs::perms::all,
            fs::perms::owner_read | fs::perms::owner_write);
  EXPECT_EQ(fs::file_size(slab), kSlot * kSlabSlots);
  EXPECT_GE(AllocatedBytes(slab), kSlot * kSlabSlots);  // space before anything is written
  WriteAll(**store, budget, *plan);
  store->reset();
  // Startup without keeping removes the store's directory whole, and only it.
  auto again = SpillStore::Open(spill.fd, Settings(16));
  ASSERT_TRUE(again.has_value());
  EXPECT_FALSE(fs::exists(slab));
  EXPECT_TRUE(fs::exists(root / "unrelated"));
}

TEST(SpillStore, SharersWriteABlockOnceAndAreChargedOnce) {
  const fs::path root = Scratch("dedupe");
  Dir spill(root);
  auto store = SpillStore::Open(spill.fd, Settings(16));
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  auto budget = Budget();
  const std::vector<BlockKey> prefix = {{.lineage = 10, .generation = 1},
                                        {.lineage = 11, .generation = 1}};
  auto first = s.BeginSpill(Spec(prefix, 1), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(first.has_value());
  EXPECT_EQ(first->writes.size(), 3U);
  EXPECT_EQ(first->written_bytes, 3 * kSlot);
  // A fork claims the shared blocks while they are still being written.
  auto fork = s.BeginSpill(Spec(prefix, 1), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(fork.has_value());
  EXPECT_EQ(fork->writes.size(), 1U);  // its private tail alone
  EXPECT_EQ(fork->shared_bytes, 2 * kSlot);
  EXPECT_EQ(s.Find(fork->entry)->state, EntryState::kWriting);
  WriteAll(s, budget, *fork);
  EXPECT_EQ(s.Find(fork->entry)->state, EntryState::kWriting);  // its prefix is not on disk yet
  EXPECT_THAT(WriteAll(s, budget, *first), ElementsAre(fork->entry, first->entry));
  // Five more sharers of the whole prefix write nothing and charge nothing.
  for (int i = 0; i < 5; ++i) {
    auto more = s.BeginSpill(Spec(prefix, 0), budget, Clock::time_point{}, kNow);
    ASSERT_TRUE(more.has_value());
    EXPECT_THAT(more->writes, IsEmpty());
    EXPECT_EQ(s.Find(more->entry)->state, EntryState::kSpilled);
  }
  EXPECT_EQ(budget.written_bytes(), 4 * kSlot);
  EXPECT_EQ(s.used_bytes(), 4 * kSlot);
  EXPECT_TRUE(RestoreAll(s, fork->entry));
  // A changed generation is another block: written again.
  auto stale =
      s.BeginSpill(Spec({{.lineage = 10, .generation = 2}}, 0), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(stale.has_value());
  EXPECT_EQ(stale->writes.size(), 1U);
  WriteAll(s, budget, *stale);
  // The last sharer's drop frees a block; until then it stays.
  for (const spill::EntryId id : s.entries()) {
    if (id != stale->entry) s.Drop(id);
  }
  EXPECT_EQ(s.used_bytes(), kSlot);
}

// R5b2d: a spill is gated on the bytes it newly writes. Hold names them
// (its distinct shared blocks not on disk, plus its private ones) and
// keeps the blocks it would claim: ending every other entry that uses
// them (making room) frees and credits none of them, so the spill's new
// bytes stay what was asked for; once it took its references, Unhold
// leaves them to it, and an unclaimed held block is freed at Unhold.
TEST(SpillStore, AHeldSpillIsSizedByItsNewBlocksAndKeepsTheOnesItClaims) {
  const fs::path root = Scratch("hold");
  Dir spill(root);
  auto store = SpillStore::Open(spill.fd, Settings(16));
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  auto budget = Budget();
  const BlockKey a{.lineage = 10, .generation = 1};
  const BlockKey b{.lineage = 11, .generation = 1};
  const BlockKey c{.lineage = 12, .generation = 1};
  auto first = s.BeginSpill(Spec({a, b}, 1), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(first.has_value());
  WriteAll(s, budget, *first);
  // Re-evicted with one more block: a, b on disk (a named twice is one),
  // c and one private block new.
  const std::vector<BlockKey> again = {a, b, a, c};
  SpillStore::Held held = s.Hold(again, 1);
  EXPECT_EQ(held.new_bytes, 2 * kSlot);
  EXPECT_EQ(held.slots.size(), 2U);
  // Making room ends the first entry: its private slot frees, its shared
  // ones are held, freed by nothing and credited to no one.
  const std::array<spill::EntryId, 1> order = {first->entry};
  EXPECT_THAT(s.FreedInOrder(order), ElementsAre(kSlot));
  EXPECT_TRUE(s.Drop(first->entry));
  EXPECT_EQ(s.used_bytes(), 2 * kSlot);
  auto next = s.BeginSpill(Spec(again, 1), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(next.has_value());
  EXPECT_EQ(next->written_bytes, held.new_bytes);
  EXPECT_EQ(next->writes.size(), 2U);
  s.Unhold(held.slots);
  WriteAll(s, budget, *next, 7);
  EXPECT_EQ(s.Find(next->entry)->state, EntryState::kSpilled);
  EXPECT_TRUE(RestoreAll(s, next->entry));
  EXPECT_EQ(s.used_bytes(), 4 * kSlot);
  // A hold no spill followed: its blocks freed at Unhold if no entry uses
  // them, kept if one does.
  SpillStore::Held idle = s.Hold(std::vector<BlockKey>{a, c}, 0);
  EXPECT_EQ(idle.new_bytes, 0U);
  EXPECT_TRUE(s.Drop(next->entry));
  EXPECT_EQ(s.used_bytes(), 2 * kSlot);  // a and c, held
  s.Unhold(idle.slots);
  EXPECT_EQ(s.used_bytes(), 0U);
  // A held slot an integrity failure frees loses its hold.
  auto third = s.BeginSpill(Spec({a}, 0), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(third.has_value());
  WriteAll(s, budget, *third);
  SpillStore::Held corrupt = s.Hold(std::vector<BlockKey>{a}, 0);
  auto reads = s.BeginRestore(third->entry);
  ASSERT_TRUE(reads.has_value());
  ASSERT_EQ(reads->size(), 1U);
  EXPECT_THAT(s.Corrupt(reads->front().slot), ElementsAre(third->entry));
  s.EndRead(reads->front().slot);
  EXPECT_EQ(s.used_bytes(), 0U);
  EXPECT_EQ(s.Hold(std::vector<BlockKey>{a}, 0).new_bytes, kSlot);  // written again
  s.Unhold(corrupt.slots);                                          // stale: ignored
  EXPECT_EQ(s.used_bytes(), 0U);
}

TEST(SpillStore, ARestoredCleanBlockKeepsItsSlotSoEvictingItAgainWritesNothing) {
  const fs::path root = Scratch("rebind");
  Dir spill(root);
  auto store = SpillStore::Open(spill.fd, Settings(16));
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  auto budget = Budget();
  auto plan =
      s.BeginSpill(Spec({{.lineage = 5, .generation = 3}}, 0), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(plan.has_value());
  WriteAll(s, budget, *plan);
  auto reads = s.BeginRestore(plan->entry);
  ASSERT_TRUE(reads.has_value());
  ASSERT_EQ(reads->size(), 1U);
  // Claimed again under a new lineage once restored: bound to the same slot
  // only while its bytes are the slot's (a writer may change an unclaimed
  // block unseen by its generation).
  Buffer now(kSlot);
  Fill(now.span(), 8);  // WriteAll's block 0 is seed 7 + 0: changed
  EXPECT_FALSE(
      s.Bind((*reads)[0].slot, {.lineage = 77, .generation = 3}, llmp::base::Xxh3_128(now.span())));
  Fill(now.span(), 7);
  EXPECT_TRUE(
      s.Bind((*reads)[0].slot, {.lineage = 77, .generation = 3}, llmp::base::Xxh3_128(now.span())));
  s.EndRead((*reads)[0].slot);
  const std::uint64_t written = budget.written_bytes();
  auto again =
      s.BeginSpill(Spec({{.lineage = 77, .generation = 3}}, 0), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(again.has_value());
  EXPECT_THAT(again->writes, IsEmpty());
  EXPECT_EQ(budget.written_bytes(), written);
  EXPECT_EQ(s.Find(again->entry)->state, EntryState::kSpilled);
  EXPECT_TRUE(RestoreAll(s, again->entry));
}

TEST(SpillStore, AnEmptyOrDisabledBudgetAndAFullStoreRefuseWithNothingReserved) {
  const fs::path root = Scratch("refusals");
  Dir spill(root);
  auto store = SpillStore::Open(spill.fd, Settings(6));
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  auto budget = Budget(3 * kSlot, 0.001);
  auto first =
      s.BeginSpill(Spec({{.lineage = 1, .generation = 1}}, 1), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(first.has_value());
  WriteAll(s, budget, *first);
  // The bucket holds one slot's worth: a two-slot spill is refused whole.
  auto refused = s.BeginSpill(Spec({}, 2), budget, Clock::time_point{}, kNow);
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error(), Refusal::kWriteBudget);
  EXPECT_EQ(s.used_bytes(), 2 * kSlot);
  EXPECT_EQ(budget.written_bytes(), 2 * kSlot);
  // Disabled: anything to write is refused; a spill of blocks on disk passes.
  SpillWriteBudget off(SpillBudgetFor(1ULL << 40U, 1ULL << 40U, 0), Clock::time_point{});
  EXPECT_EQ(s.BeginSpill(Spec({}, 1), off, Clock::time_point{}, kNow).error(),
            Refusal::kWriteBudget);
  auto shared =
      s.BeginSpill(Spec({{.lineage = 1, .generation = 1}}, 0), off, Clock::time_point{}, kNow);
  ASSERT_TRUE(shared.has_value());
  EXPECT_EQ(s.Find(shared->entry)->state, EntryState::kSpilled);
  // S_spill: six slots in all.
  auto plenty = Budget();
  EXPECT_EQ(s.BeginSpill(Spec({}, 5), plenty, Clock::time_point{}, kNow).error(),
            Refusal::kSpillFull);
  EXPECT_EQ(s.used_bytes(), 2 * kSlot);
  EXPECT_TRUE(s.BeginSpill(Spec({}, 4), plenty, Clock::time_point{}, kNow).has_value());
}

TEST(SpillStore, ARefusedSpillAllocatesNothing) {
  const fs::path root = Scratch("nothing");
  Dir spill(root);
  auto store = SpillStore::Open(spill.fd, Settings(16));
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  SpillWriteBudget off(SpillBudgetFor(1ULL << 40U, 1ULL << 40U, 0), Clock::time_point{});
  EXPECT_EQ(s.BeginSpill(Spec({}, 1), off, Clock::time_point{}, kNow).error(),
            Refusal::kWriteBudget);
  auto small = Budget(kSlot, 0.001);
  EXPECT_EQ(s.BeginSpill(Spec({}, 2), small, Clock::time_point{}, kNow).error(),
            Refusal::kWriteBudget);
  EXPECT_EQ(s.slabs(), 0U);
  EXPECT_EQ(s.used_bytes(), 0U);
  EXPECT_FALSE(fs::exists(root / "entries" / "slab-0.spill"));
  EXPECT_EQ(small.Available(Clock::time_point{}), kSlot);
}

TEST(SpillStore, TheLastSlabHoldsOnlyWhatSSpillLeaves) {
  const fs::path root = Scratch("short");
  Dir spill(root);
  {
    auto store = SpillStore::Open(spill.fd, Settings(6, true));  // a slab and a half
    ASSERT_TRUE(store.has_value());
    auto budget = Budget();
    auto plan = (*store)->BeginSpill(Spec({}, 6), budget, Clock::time_point{}, kNow);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(fs::file_size(root / "entries" / "slab-1.spill"), 2 * kSlot);
    EXPECT_EQ((*store)->BeginSpill(Spec({}, 1), budget, Clock::time_point{}, kNow).error(),
              Refusal::kSpillFull);
    WriteAll(**store, budget, *plan);
    ASSERT_TRUE((*store)->Persist(budget, Clock::time_point{}, kNow).has_value());
  }
  // Adopted with its short last slab.
  auto store = SpillStore::Open(spill.fd, Settings(6, true));
  ASSERT_TRUE(store.has_value());
  ASSERT_EQ((*store)->entries().size(), 1U);
  EXPECT_TRUE(RestoreAll(**store, (*store)->entries()[0]));
  auto budget = Budget();
  ASSERT_TRUE((*store)->Persist(budget, Clock::time_point{}, kNow).has_value());
  store->reset();
  // A slab cut short no longer holds the blocks past its end: refused.
  fs::resize_file(root / "entries" / "slab-0.spill", kSlot);
  std::vector<std::string> notes;
  auto refused = SpillStore::Open(spill.fd, Settings(6, true), &notes);
  ASSERT_TRUE(refused.has_value());
  EXPECT_THAT((*refused)->entries(), IsEmpty());
  EXPECT_THAT(notes, ElementsAre(HasSubstr("a block is past its slab's end")));
}

TEST(SpillStore, AWriteNeverStartedIsRefundedAndOnlyRetiredWritesCount) {
  const fs::path root = Scratch("refund");
  Dir spill(root);
  auto store = SpillStore::Open(spill.fd, Settings(8));
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  auto budget = Budget(8 * kSlot, 0.001);
  auto plan =
      s.BeginSpill(Spec({{.lineage = 1, .generation = 1}}, 2), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(plan.has_value());
  EXPECT_EQ(budget.Available(Clock::time_point{}), 5 * kSlot);  // charged up front
  EXPECT_EQ(budget.written_bytes(), 0U);                        // nothing written yet
  // The first write fails before submission: its charge comes back, its
  // entry ends, its slot is free again.
  EXPECT_THAT(s.FinishWrite(plan->writes[0].slot, WriteOutcome::kNotStarted, budget).failed,
              ElementsAre(plan->entry));
  EXPECT_EQ(budget.Available(Clock::time_point{}), 6 * kSlot);
  EXPECT_EQ(s.quarantined_bytes(), 0U);
  // One retires whole (counted), one uncertainly (its charge kept).
  Buffer buffer(kSlot);
  Fill(buffer.span(), 1);
  (void)s.FinishWrite(plan->writes[1].slot, WriteOutcome::kDone, budget,
                      llmp::base::Xxh3_128(buffer.span()));
  (void)s.FinishWrite(plan->writes[2].slot, WriteOutcome::kUnknown, budget);
  EXPECT_EQ(budget.written_bytes(), kSlot);
  EXPECT_EQ(budget.Available(Clock::time_point{}), 6 * kSlot);
  EXPECT_EQ(s.used_bytes(), kSlot);  // the quarantined slot alone
  EXPECT_EQ(s.outstanding(), 0U);
  // The shared block is not known any more: written again by the next.
  auto again =
      s.BeginSpill(Spec({{.lineage = 1, .generation = 1}}, 0), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(again.has_value());
  EXPECT_EQ(again->writes.size(), 1U);
}

TEST(SpillStore, TheBudgetLevelOutlivesTheProcessWhetherOrNotEntriesDo) {
  const fs::path root = Scratch("level");
  Dir spill(root);
  const fs::path record = root / "write-budget";
  {
    auto store = SpillStore::Open(spill.fd, Settings(16));
    ASSERT_TRUE(store.has_value());
    EXPECT_FALSE((*store)->kept_budget().has_value());  // a first start: full
    auto budget = Budget(8 * kSlot, 0.001);
    ASSERT_TRUE((*store)->BeginSpill(Spec({}, 3), budget, Clock::time_point{}, kNow).has_value());
    EXPECT_EQ(fs::status(record).permissions() & fs::perms::all,
              fs::perms::owner_read | fs::perms::owner_write);
  }  // a crash, the writes never reported: the charge stays kept
  auto store = SpillStore::Open(spill.fd, Settings(16));
  ASSERT_TRUE(store.has_value());
  const auto kept = (*store)->kept_budget();
  ASSERT_TRUE(kept.has_value());
  const llmp::memory::SpillBudgetLevel level = kept.value_or(llmp::memory::SpillBudgetLevel{});
  EXPECT_EQ(level.bytes, 5 * kSlot);
  EXPECT_EQ(level.unix_ms, kNow);
  auto budget = Budget(8 * kSlot, 0.001);
  budget.Restore(level, Clock::time_point{}, kNow);
  EXPECT_EQ(budget.Available(Clock::time_point{}), 5 * kSlot);
  store->reset();
  // A torn record starts empty.
  fs::resize_file(record, 10);
  std::vector<std::string> notes;
  store = SpillStore::Open(spill.fd, Settings(16), &notes);
  ASSERT_TRUE(store.has_value());
  ASSERT_TRUE((*store)->kept_budget().has_value());
  EXPECT_EQ((*store)->kept_budget().value_or(llmp::memory::SpillBudgetLevel{.bytes = 1}).bytes, 0U);
  EXPECT_THAT(notes, ElementsAre(HasSubstr("starts empty")));
}

TEST(SpillStore, AnotherWritersChargeIsKeptFirstAndAllOrNothing) {
  // A slot's write-back or a checkpoint (Server::ChargeSpillWrite):
  // charged through the store so a crash cannot forget it.
  const fs::path root = Scratch("charge");
  Dir spill(root);
  {
    auto store = SpillStore::Open(spill.fd, Settings(16));
    ASSERT_TRUE(store.has_value());
    auto budget = Budget(8 * kSlot, 0.001);
    EXPECT_TRUE((*store)->Charge(budget, 0, Clock::time_point{}, kNow));  // nothing written
    EXPECT_TRUE((*store)->Charge(budget, 3 * kSlot, Clock::time_point{}, kNow));
    EXPECT_FALSE((*store)->Charge(budget, 6 * kSlot, Clock::time_point{}, kNow));  // whole or none
    EXPECT_EQ(budget.Available(Clock::time_point{}), 5 * kSlot);
    EXPECT_EQ(budget.refusals(), 1U);
    auto disabled = Budget(8 * kSlot, 0.0);
    EXPECT_FALSE((*store)->Charge(disabled, 1, Clock::time_point{}, kNow));
  }  // a crash before any Persist
  auto store = SpillStore::Open(spill.fd, Settings(16));
  ASSERT_TRUE(store.has_value());
  ASSERT_TRUE((*store)->kept_budget().has_value());
  EXPECT_EQ((*store)->kept_budget().value_or(llmp::memory::SpillBudgetLevel{}).bytes, 5 * kSlot);
}

TEST(SpillStore, AnUncertainWriteQuarantinesItsSlotAndEndsItsEntries) {
  const fs::path root = Scratch("quarantine");
  Dir spill(root);
  auto store = SpillStore::Open(spill.fd, Settings(4));
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  auto budget = Budget();
  auto plan =
      s.BeginSpill(Spec({{.lineage = 1, .generation = 1}}, 1), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(plan.has_value());
  auto sharer =
      s.BeginSpill(Spec({{.lineage = 1, .generation = 1}}, 0), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(sharer.has_value());
  EXPECT_EQ(s.outstanding(), 2U);
  // The shared block's write: outcome unknown (it may still change the slot).
  const Transfer uncertain = plan->writes[0];
  const auto settled = s.FinishWrite(uncertain.slot, WriteOutcome::kUnknown, budget);
  EXPECT_THAT(settled.failed, ElementsAre(plan->entry, sharer->entry));
  EXPECT_EQ(s.Find(plan->entry), nullptr);
  EXPECT_EQ(s.quarantined_bytes(), kSlot);
  // The other write retires with nobody left wanting it: freed.
  (void)s.FinishWrite(plan->writes[1].slot, WriteOutcome::kDone, budget, {});
  EXPECT_EQ(s.used_bytes(), kSlot);  // the quarantined slot alone
  EXPECT_EQ(s.outstanding(), 0U);
  // Never reused or published, and no longer deduplicated against.
  for (int i = 0; i < 3; ++i) {
    auto more = s.BeginSpill(Spec({}, 1), budget, Clock::time_point{}, kNow);
    ASSERT_TRUE(more.has_value());
    EXPECT_NE(more->writes[0].slot.slot, uncertain.slot.slot);
    WriteAll(s, budget, *more);
  }
  EXPECT_EQ(s.BeginSpill(Spec({}, 1), budget, Clock::time_point{}, kNow).error(),
            Refusal::kSpillFull);
  EXPECT_THAT(s.FinishWrite(uncertain.slot, WriteOutcome::kDone, budget, {}).spilled, IsEmpty());
  // A known failure frees its slot for reuse.
  SpillStore& t = **store;
  t.Drop(t.entries().front());
  auto failing = t.BeginSpill(Spec({}, 1), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(failing.has_value());
  EXPECT_THAT(t.FinishWrite(failing->writes[0].slot, WriteOutcome::kFailed, budget).failed,
              ElementsAre(failing->entry));
  EXPECT_EQ(t.quarantined_bytes(), kSlot);
  EXPECT_TRUE(t.BeginSpill(Spec({}, 1), budget, Clock::time_point{}, kNow).has_value());
}

TEST(SpillStore, CorruptTruncatedOrStaleReadsAreRefusedBeforeUse) {
  const fs::path root = Scratch("integrity");
  Dir spill(root);
  auto store = SpillStore::Open(spill.fd, Settings(8));
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  auto budget = Budget();
  const BlockKey key{.lineage = 3, .generation = 1};
  auto a = s.BeginSpill(Spec({key}, 1), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(a.has_value());
  WriteAll(s, budget, *a);
  auto b = s.BeginSpill(Spec({key}, 0), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(b.has_value());
  auto reads = s.BeginRestore(a->entry);
  ASSERT_TRUE(reads.has_value());
  Buffer buffer(kSlot);
  const Transfer& shared = (*reads)[0];
  ASSERT_TRUE(pf::TransferDirectFile(shared.fd, shared.offset, buffer.span(), false).has_value());
  EXPECT_TRUE(s.Verify(shared, buffer.span()));
  // Truncated: a short read is never accepted.
  EXPECT_FALSE(s.Verify(shared, buffer.span().first(kSlot - 4096)));
  // Corrupted on disk: one flipped byte.
  buffer.data[100] = static_cast<std::byte>(~static_cast<unsigned>(buffer.data[100]));
  ASSERT_TRUE(pf::TransferDirectFile(shared.fd, shared.offset, buffer.span(), true).has_value());
  ASSERT_TRUE(pf::TransferDirectFile(shared.fd, shared.offset, buffer.span(), false).has_value());
  EXPECT_FALSE(s.Verify(shared, buffer.span()));
  // An integrity failure ends every entry using the block.
  EXPECT_THAT(s.Corrupt(shared.slot), ElementsAre(a->entry, b->entry));
  EXPECT_EQ(s.Find(b->entry), nullptr);
  EXPECT_EQ(s.BeginRestore(b->entry).error(), Refusal::kUnknownEntry);
  // The slots stay in use while the restore's reads are outstanding.
  EXPECT_EQ(s.used_bytes(), 2 * kSlot);
  for (const Transfer& t : *reads) s.EndRead(t.slot);
  EXPECT_EQ(s.used_bytes(), 0U);
  // A stale transfer (its slot since reused) never verifies.
  auto c = s.BeginSpill(Spec({}, 4), budget, Clock::time_point{}, kNow);  // reuses every slot freed
  ASSERT_TRUE(c.has_value());
  WriteAll(s, budget, *c, 7);
  ASSERT_TRUE(pf::TransferDirectFile(shared.fd, shared.offset, buffer.span(), false).has_value());
  EXPECT_FALSE(s.Verify(shared, buffer.span()));
  EXPECT_TRUE(s.Corrupt(shared.slot).empty());  // stale: changes nothing
  EXPECT_TRUE(RestoreAll(s, c->entry));
}

TEST(SpillStore, WritesRacingACloseOrExpiryFreeTheirSlotsOnlyOnceTheyRetire) {
  const fs::path root = Scratch("races");
  Dir spill(root);
  auto store = SpillStore::Open(spill.fd, Settings(8));
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  auto budget = Budget();
  auto closed =
      s.BeginSpill(Spec({{.lineage = 1, .generation = 1}}, 1), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(closed.has_value());
  // Closed while its writes are in flight: its slots stay until they retire.
  EXPECT_TRUE(s.Drop(closed->entry));
  EXPECT_EQ(s.used_bytes(), 2 * kSlot);
  EXPECT_EQ(s.outstanding(), 2U);
  EXPECT_THAT(WriteAll(s, budget, *closed), IsEmpty());
  EXPECT_EQ(s.used_bytes(), 0U);
  // The freed block is no longer known: a later spill writes it again.
  auto later =
      s.BeginSpill(Spec({{.lineage = 1, .generation = 1}}, 0), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(later.has_value());
  EXPECT_EQ(later->writes.size(), 1U);
  WriteAll(s, budget, *later);
  // Expiry while a restore reads: the slot is punched once the read retires.
  EntrySpec old = Spec({}, 1);
  old.used_unix_ms = kNow - (8 * kDay);
  auto expiring = s.BeginSpill(std::move(old), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(expiring.has_value());
  WriteAll(s, budget, *expiring);
  auto reads = s.BeginRestore(expiring->entry);
  ASSERT_TRUE(reads.has_value());
  const fs::path slab = root / "entries" / "slab-0.spill";
  const std::uint64_t before = AllocatedBytes(slab);
  EXPECT_THAT(s.SweepExpired(kNow, 7 * kDay), ElementsAre(expiring->entry));
  EXPECT_EQ(AllocatedBytes(slab), before);  // not while its read is outstanding
  EXPECT_EQ(s.used_bytes(), 2 * kSlot);
  s.EndRead((*reads)[0].slot);
  EXPECT_EQ(s.used_bytes(), kSlot);
  EXPECT_LT(AllocatedBytes(slab), before);  // punched
  EXPECT_EQ(s.punch_failures(), 0U);
}

// The entry records beneath root/entries, by name.
std::vector<std::string> Records(const fs::path& root) {
  std::vector<std::string> out;
  for (const auto& entry : fs::directory_iterator(root / "entries")) {
    const std::string name = entry.path().filename().string();
    if (name.starts_with("entry-") && name.ends_with(".rec")) out.push_back(name);
  }
  std::ranges::sort(out);
  return out;
}

std::string ReadText(const fs::path& path) {
  std::ifstream in(path);
  return {(std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()};
}

void WriteText(const fs::path& path, const std::string& text) {
  fs::permissions(path, fs::perms::owner_read | fs::perms::owner_write);
  std::ofstream(path, std::ios::trunc) << text;
}

TEST(SpillStore, KeptEntriesAreAdoptedAfterARestartAndEverythingElseIsWiped) {
  const fs::path root = Scratch("restart");
  Dir spill(root);
  {
    auto store = SpillStore::Open(spill.fd, Settings(16, true));
    ASSERT_TRUE(store.has_value());
    SpillStore& s = **store;
    auto budget = Budget();
    const std::vector<BlockKey> prefix = {{.incarnation = 1, .lineage = 1, .generation = 1}};
    auto a = s.BeginSpill(Spec(prefix, 1, {5, 6, 7}), budget, Clock::time_point{}, kNow);
    auto b = s.BeginSpill(Spec(prefix, 2, {5, 6, 8}), budget, Clock::time_point{}, kNow);
    EntrySpec old = Spec({}, 1);
    old.used_unix_ms = kNow - (8 * kDay);
    auto expired = s.BeginSpill(std::move(old), budget, Clock::time_point{}, kNow);
    auto writing = s.BeginSpill(Spec({}, 1), budget, Clock::time_point{}, kNow);  // never finished
    ASSERT_TRUE(a && b && expired && writing);
    WriteAll(s, budget, *a);
    WriteAll(s, budget, *b, 11);
    WriteAll(s, budget, *expired);
    ASSERT_TRUE(s.Persist(budget, Clock::time_point{}, kNow).has_value());
    EXPECT_EQ(s.recorded(), 3U);
    (void)s.FinishWrite(writing->writes[0].slot, WriteOutcome::kDone, budget,
                        {});  // retired, unpersisted
  }
  EXPECT_EQ(Records(root).size(), 3U);  // one a spilled entry
  // A slab file no record needs goes at adoption, as does a crashed write.
  std::ofstream(root / "entries" / "slab-9.spill") << "x";
  std::ofstream(root / "entries" / "entry-7.rec.tmp") << "partial";
  std::vector<std::string> notes;
  auto store = SpillStore::Open(spill.fd, Settings(16, true), &notes);
  ASSERT_TRUE(store.has_value()) << store.error();
  SpillStore& s = **store;
  EXPECT_THAT(notes, ElementsAre(HasSubstr("1 spilled entries past their retention")));
  EXPECT_FALSE(fs::exists(root / "entries" / "slab-9.spill"));
  EXPECT_FALSE(fs::exists(root / "entries" / "entry-7.rec.tmp"));
  EXPECT_EQ(Records(root).size(), 2U);  // the expired one's removed
  ASSERT_EQ(s.entries().size(), 2U);
  const spill::SpilledEntry* first = s.Find(s.entries()[0]);
  ASSERT_NE(first, nullptr);
  EXPECT_TRUE(first->adopted);
  EXPECT_EQ(first->state, EntryState::kSpilled);
  EXPECT_EQ(first->artifact, "a1");
  EXPECT_THAT(first->tokens, ElementsAre(5, 6, 7));
  EXPECT_EQ(first->shared_blocks, 1U);
  EXPECT_EQ(first->private_blocks, 1U);
  EXPECT_THAT(s.Find(s.entries()[1])->tokens, ElementsAre(5, 6, 8));
  EXPECT_EQ(s.used_bytes(), 4 * kSlot);  // a shared block counted once
  EXPECT_TRUE(RestoreAll(s, s.entries()[0]));
  EXPECT_TRUE(RestoreAll(s, s.entries()[1]));
  // An adopted block has no key: the same lineage from this process's
  // catalog (a reissued number) writes a block of its own.
  auto budget = Budget();
  auto again = s.BeginSpill(Spec({{.incarnation = 1, .lineage = 1, .generation = 1}}, 0), budget,
                            Clock::time_point{}, kNow);
  ASSERT_TRUE(again.has_value());
  EXPECT_EQ(again->writes.size(), 1U);
  ASSERT_TRUE(s.Persist(budget, Clock::time_point{}, kNow).has_value());
  store->reset();

  // Another build: every record refused, alone, and the slabs with them.
  auto foreign = Settings(16, true);
  foreign.build = "build-2";
  notes.clear();
  auto other = SpillStore::Open(spill.fd, foreign, &notes);
  ASSERT_TRUE(other.has_value());
  EXPECT_THAT((*other)->entries(), IsEmpty());
  EXPECT_EQ(notes.size(), 2U);
  EXPECT_THAT(notes[0], HasSubstr("another build"));
  EXPECT_THAT(Records(root), IsEmpty());
  EXPECT_FALSE(fs::exists(root / "entries" / "slab-0.spill"));
  other->reset();
  // Without keeping, entries/ goes whole.
  {
    auto kept = SpillStore::Open(spill.fd, Settings(16, true));
    ASSERT_TRUE(kept.has_value());
    auto plan = (*kept)->BeginSpill(Spec({}, 1), budget, Clock::time_point{}, kNow);
    ASSERT_TRUE(plan.has_value());
    WriteAll(**kept, budget, *plan);
    ASSERT_TRUE((*kept)->Persist(budget, Clock::time_point{}, kNow).has_value());
    ASSERT_EQ(Records(root).size(), 1U);
  }
  auto plain = SpillStore::Open(spill.fd, Settings(16));
  ASSERT_TRUE(plain.has_value());
  EXPECT_THAT(Records(root), IsEmpty());
  EXPECT_FALSE(fs::exists(root / "entries" / "slab-0.spill"));
}

TEST(SpillStore, ACutShortOrChangedRecordIsRefusedAloneAndTheOthersAdopted) {
  const fs::path root = Scratch("tamper");
  Dir spill(root);
  const auto persist = [&] {
    fs::remove_all(root / "entries");
    auto store = SpillStore::Open(spill.fd, Settings(16, true));
    ASSERT_TRUE(store.has_value());
    auto budget = Budget();
    auto a = (*store)->BeginSpill(Spec({}, 1), budget, Clock::time_point{}, kNow);
    auto b = (*store)->BeginSpill(Spec({}, 1, {9, 9}), budget, Clock::time_point{}, kNow);
    ASSERT_TRUE(a && b);
    WriteAll(**store, budget, *a);
    WriteAll(**store, budget, *b);
    ASSERT_TRUE((*store)->Persist(budget, Clock::time_point{}, kNow).has_value());
  };
  for (int variant = 0; variant < 4; ++variant) {
    persist();
    ASSERT_EQ(Records(root).size(), 2U);
    const fs::path first = root / "entries" / Records(root)[0];
    std::string text = ReadText(first);
    if (variant == 0) text.resize(text.size() / 2);                      // cut short
    if (variant == 1) text.replace(text.find("[1,2,3]"), 7, "[1,2,4]");  // edited
    if (variant == 2) text.replace(text.find("\"build-1\""), 9, "\"build-x\"");
    if (variant == 3) {
      // A forged record claiming the other entry's private block: sealed
      // anew, so only the cross-check refuses it.
      text = ReadText(root / "entries" / Records(root)[1]);
      text.replace(text.find("[9,9]"), 5, "[1,2,3]");
      text.resize(text.rfind(",\"digest\""));
      text += '}';
      llmp::runtime::durable::Seal(text);
    }
    WriteText(first, text);
    std::vector<std::string> notes;
    auto store = SpillStore::Open(spill.fd, Settings(16, true), &notes);
    ASSERT_TRUE(store.has_value());
    ASSERT_EQ((*store)->entries().size(), 1U) << variant;
    EXPECT_TRUE(RestoreAll(**store, (*store)->entries()[0])) << variant;
    ASSERT_EQ(notes.size(), 1U) << variant;
    EXPECT_THAT(notes[0], HasSubstr("not kept"));
    EXPECT_EQ(Records(root).size(), 1U) << variant;
  }
  // A slab replaced by another file of the same name: not the file named.
  persist();
  const fs::path slab = root / "entries" / "slab-0.spill";
  {
    std::ofstream out(root / "entries" / "other");
    out << std::string(kSlot * kSlabSlots, '\0');
  }
  fs::rename(root / "entries" / "other", slab);  // another inode, whatever its generation
  std::vector<std::string> notes;
  auto store = SpillStore::Open(spill.fd, Settings(16, true), &notes);
  ASSERT_TRUE(store.has_value());
  EXPECT_THAT((*store)->entries(), IsEmpty());
  ASSERT_EQ(notes.size(), 2U);
  EXPECT_THAT(notes[0], HasSubstr("is not the file it names"));
}

TEST(SpillStore, ARecordPastItsBoundIsNotKeptAndTheOthersAre) {
  // Every entry repeats its whole token list: a record of a long entry
  // could outgrow what a start reads back. That entry alone is not kept.
  const fs::path root = Scratch("bound");
  Dir spill(root);
  auto settings = Settings(16, true);
  settings.most_record_bytes = 1024;
  {
    auto store = SpillStore::Open(spill.fd, settings);
    ASSERT_TRUE(store.has_value());
    auto budget = Budget();
    auto shorter = (*store)->BeginSpill(Spec({}, 1), budget, Clock::time_point{}, kNow);
    auto longer = (*store)->BeginSpill(Spec({}, 1, std::vector<std::int32_t>(200, 1'000'000)),
                                       budget, Clock::time_point{}, kNow);
    ASSERT_TRUE(shorter && longer);
    WriteAll(**store, budget, *shorter);
    WriteAll(**store, budget, *longer);
    ASSERT_TRUE((*store)->Persist(budget, Clock::time_point{}, kNow).has_value());
    EXPECT_EQ((*store)->recorded(), 1U);
  }
  std::vector<std::string> notes;
  auto store = SpillStore::Open(spill.fd, settings, &notes);
  ASSERT_TRUE(store.has_value());
  EXPECT_THAT(notes, IsEmpty());
  ASSERT_EQ((*store)->entries().size(), 1U);
  EXPECT_THAT((*store)->Find((*store)->entries()[0])->tokens, ElementsAre(1, 2, 3));
  EXPECT_TRUE(RestoreAll(**store, (*store)->entries()[0]));
}

TEST(SpillStore, PersistWritesOnlyNewOrTouchedEntriesRecords) {
  const fs::path root = Scratch("incremental");
  Dir spill(root);
  auto store = SpillStore::Open(spill.fd, Settings(16, true));
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  auto budget = Budget();
  auto a = s.BeginSpill(Spec({}, 1), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(a.has_value());
  WriteAll(s, budget, *a);
  ASSERT_TRUE(s.Persist(budget, Clock::time_point{}, kNow).has_value());
  ASSERT_EQ(Records(root).size(), 1U);
  const fs::path record = root / "entries" / Records(root)[0];
  struct stat before{};
  ASSERT_EQ(::stat(record.c_str(), &before), 0);
  auto b = s.BeginSpill(Spec({}, 1, {4}), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(b.has_value());
  WriteAll(s, budget, *b);
  ASSERT_TRUE(s.Persist(budget, Clock::time_point{}, kNow).has_value());
  struct stat after{};
  ASSERT_EQ(::stat(record.c_str(), &after), 0);
  EXPECT_EQ(after.st_ino, before.st_ino) << "an unchanged record is not written again";
  EXPECT_EQ(Records(root).size(), 2U);
  s.Touch(a->entry, kNow + 5);
  ASSERT_TRUE(s.Persist(budget, Clock::time_point{}, kNow).has_value());
  EXPECT_THAT(ReadText(record), HasSubstr(std::format("\"used_unix_ms\":{}", kNow + 5)));
}

TEST(SpillStore, EndingAPersistedEntryRemovesItsRecordEvenWithItsBlocksKept) {
  const fs::path root = Scratch("withdraw");
  Dir spill(root);
  {
    auto store = SpillStore::Open(spill.fd, Settings(16, true));
    ASSERT_TRUE(store.has_value());
    SpillStore& s = **store;
    auto budget = Budget();
    const std::vector<BlockKey> prefix = {{.incarnation = 1, .lineage = 1, .generation = 1}};
    auto a = s.BeginSpill(Spec(prefix, 1), budget, Clock::time_point{}, kNow);
    auto b = s.BeginSpill(Spec(prefix, 0, {8}), budget, Clock::time_point{}, kNow);
    ASSERT_TRUE(a && b);
    WriteAll(s, budget, *a);
    ASSERT_TRUE(s.Persist(budget, Clock::time_point{}, kNow).has_value());
    ASSERT_EQ(Records(root).size(), 2U);
    const std::uint64_t used = s.used_bytes();
    // Closed: every block it uses is the other's too, so no slot is freed.
    EXPECT_TRUE(s.Drop(b->entry));
    EXPECT_EQ(s.used_bytes(), used);
    EXPECT_EQ(Records(root).size(), 1U);
  }  // a crash before the next Persist
  auto store = SpillStore::Open(spill.fd, Settings(16, true));
  ASSERT_TRUE(store.has_value());
  ASSERT_EQ((*store)->entries().size(), 1U);  // the closed entry never comes back
  EXPECT_THAT((*store)->Find((*store)->entries()[0])->tokens, ElementsAre(1, 2, 3));
}

// A record whose removal fails (here: the directory cannot be written)
// keeps every slot its ended entry used held, so a restart that adopts it
// again finds its blocks as it wrote them; each Persist retries, and once
// the record is gone its slots go.
TEST(SpillStore, AFailedWithdrawalHoldsItsSlotsUntilARetrySucceeds) {
  if (::geteuid() == 0) GTEST_SKIP() << "root writes a read-only directory";
  const fs::path root = Scratch("withdraw-fail");
  Dir spill(root);
  auto store = SpillStore::Open(spill.fd, Settings(16, true));
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  auto budget = Budget();
  const std::vector<BlockKey> prefix = {{.incarnation = 1, .lineage = 1, .generation = 1}};
  auto a = s.BeginSpill(Spec(prefix, 1), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(a);
  WriteAll(s, budget, *a);
  auto b = s.BeginSpill(Spec(prefix, 1, {8}), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(b);
  WriteAll(s, budget, *b, 11);
  ASSERT_TRUE(s.Persist(budget, Clock::time_point{}, kNow).has_value());
  ASSERT_EQ(Records(root).size(), 2U);
  const std::uint64_t used = s.used_bytes();
  ASSERT_EQ(::chmod((root / "entries").c_str(), 0500), 0);
  EXPECT_TRUE(s.Drop(b->entry));
  EXPECT_EQ(s.withdrawing(), 1U);
  EXPECT_EQ(s.used_bytes(), used);  // its private block is held, not freed
  EXPECT_EQ(Records(root).size(), 2U);
  // A retry that fails again changes nothing.
  (void)s.Persist(budget, Clock::time_point{}, kNow);
  EXPECT_EQ(s.withdrawing(), 1U);
  EXPECT_EQ(s.used_bytes(), used);
  ASSERT_EQ(::chmod((root / "entries").c_str(), 0700), 0);
  ASSERT_TRUE(s.Persist(budget, Clock::time_point{}, kNow).has_value());
  EXPECT_EQ(s.withdrawing(), 0U);
  EXPECT_EQ(s.used_bytes(), used - kSlot);  // the shared block stays with its sharer
  EXPECT_EQ(Records(root).size(), 1U);
  ASSERT_EQ(s.entries().size(), 1U);
  EXPECT_TRUE(RestoreAll(s, a->entry));
}

// S_spill shrunk across a restart: an adopted slab's slots past it are
// never used (absent), and what they held is discarded.
TEST(SpillStore, AnAdoptedSlabPastAShrunkCapacityExposesNoSlotPastIt) {
  const fs::path root = Scratch("shrunk");
  Dir spill(root);
  {
    auto store = SpillStore::Open(spill.fd, Settings(8, true));
    ASSERT_TRUE(store.has_value());
    SpillStore& s = **store;
    auto budget = Budget();
    auto a = s.BeginSpill(Spec({}, 1), budget, Clock::time_point{}, kNow);
    ASSERT_TRUE(a);
    WriteAll(s, budget, *a);
    ASSERT_TRUE(s.Persist(budget, Clock::time_point{}, kNow).has_value());
  }
  auto store = SpillStore::Open(spill.fd, Settings(3, true));
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  ASSERT_EQ(s.entries().size(), 1U);
  auto budget = Budget();
  // Two more slots, then full: never a slot past the three S_spill holds.
  auto b = s.BeginSpill(Spec({}, 2), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(b);
  WriteAll(s, budget, *b);
  for (const std::uint32_t slot : {b->writes[0].slot.slot, b->writes[1].slot.slot}) {
    EXPECT_LT(slot, 3U);
  }
  auto c = s.BeginSpill(Spec({}, 1), budget, Clock::time_point{}, kNow);
  ASSERT_FALSE(c);
  EXPECT_EQ(c.error(), spill::Refusal::kSpillFull);
  EXPECT_EQ(s.used_bytes(), 3 * kSlot);
  EXPECT_LE(AllocatedBytes(root / "entries" / "slab-0.spill"), 3 * kSlot);
}

// An entry whose record is past its bound is not kept, and asked once:
// later Persists neither write it nor fail over it.
TEST(SpillStore, AnUnrecordableEntryIsMarkedOnce) {
  const fs::path root = Scratch("unrecordable");
  Dir spill(root);
  auto settings = Settings(16, true);
  settings.most_record_bytes = 256;
  auto store = SpillStore::Open(spill.fd, settings);
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  auto budget = Budget();
  std::vector<std::int32_t> tokens(200, 5);
  auto a = s.BeginSpill(Spec({}, 1, tokens), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(a);
  WriteAll(s, budget, *a);
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(s.Persist(budget, Clock::time_point{}, kNow).has_value());
    EXPECT_EQ(s.recorded(), 0U);
    EXPECT_TRUE(Records(root).empty());
  }
}

TEST(SpillStore, AnAdoptedLastUseFromTheFutureStillExpires) {
  // A wall clock stepped back after a record was written: its entry's
  // last use counts as now, so retention still ends it.
  const fs::path root = Scratch("future");
  Dir spill(root);
  {
    auto store = SpillStore::Open(spill.fd, Settings(16, true));
    ASSERT_TRUE(store.has_value());
    auto budget = Budget();
    EntrySpec spec = Spec({}, 1);
    spec.used_unix_ms = kNow + (30 * kDay);
    auto plan = (*store)->BeginSpill(std::move(spec), budget, Clock::time_point{}, kNow);
    ASSERT_TRUE(plan.has_value());
    WriteAll(**store, budget, *plan);
    ASSERT_TRUE((*store)->Persist(budget, Clock::time_point{}, kNow).has_value());
  }
  auto store = SpillStore::Open(spill.fd, Settings(16, true));
  ASSERT_TRUE(store.has_value());
  ASSERT_EQ((*store)->entries().size(), 1U);
  EXPECT_EQ((*store)->Find((*store)->entries()[0])->used_unix_ms, kNow);
  EXPECT_EQ((*store)->SweepExpired(kNow + (8 * kDay), 7 * kDay).size(), 1U);
}

TEST(SpillStore, AnEarlierSlabNoEntryNeedsIsUsedOrMadeAgainSparse) {
  const fs::path root = Scratch("slabs");
  Dir spill(root);
  {
    auto store = SpillStore::Open(spill.fd, Settings(16, true));
    ASSERT_TRUE(store.has_value());
    SpillStore& s = **store;
    auto budget = Budget();
    auto first = s.BeginSpill(Spec({}, kSlabSlots), budget, Clock::time_point{}, kNow);
    auto second = s.BeginSpill(Spec({}, 1, {4}), budget, Clock::time_point{}, kNow);
    ASSERT_TRUE(first && second);
    WriteAll(s, budget, *first);
    WriteAll(s, budget, *second);
    ASSERT_TRUE(s.Drop(first->entry));  // slab 0 holds nothing now
    ASSERT_TRUE(s.Persist(budget, Clock::time_point{}, kNow).has_value());
  }
  fs::remove(root / "entries" / "slab-0.spill");
  auto store = SpillStore::Open(spill.fd, Settings(16, true));
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  ASSERT_EQ(s.entries().size(), 1U);
  EXPECT_TRUE(RestoreAll(s, s.entries()[0]));
  ASSERT_TRUE(fs::exists(root / "entries" / "slab-0.spill"));
  EXPECT_EQ(AllocatedBytes(root / "entries" / "slab-0.spill"), 0U);  // sparse
  EXPECT_EQ(s.slabs(), 2U);
  // Its slots are reserved (allocated) as spills need them.
  auto budget = Budget();
  auto again = s.BeginSpill(Spec({}, 1, {5}), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(again.has_value());
  WriteAll(s, budget, *again);
  EXPECT_TRUE(RestoreAll(s, again->entry));
  EXPECT_EQ(SpillStore::OnDiskBytes(spill.fd),
            AllocatedBytes(root / "entries" / "slab-0.spill") +
                AllocatedBytes(root / "entries" / "slab-1.spill"));
  EXPECT_GE(SpillStore::OnDiskBytes(spill.fd), 2 * kSlot);
}

TEST(SpillStore, APartialPrefixRestoreReadsAndHoldsOnlyTheBlocksItNeeds) {
  const fs::path root = Scratch("prefix");
  Dir spill(root);
  auto store = SpillStore::Open(spill.fd, Settings(16));
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  auto budget = Budget();
  const std::vector<BlockKey> lineage = {{.incarnation = 1, .lineage = 1, .generation = 1},
                                         {.incarnation = 1, .lineage = 2, .generation = 1},
                                         {.incarnation = 1, .lineage = 3, .generation = 1}};
  auto plan = s.BeginSpill(Spec(lineage, 1), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(plan.has_value());
  WriteAll(s, budget, *plan);
  auto reads = s.BeginRestore(plan->entry, {.shared_blocks = 2, .with_private = false});
  ASSERT_TRUE(reads.has_value());
  ASSERT_EQ(reads->size(), 2U);
  EXPECT_TRUE((*reads)[0].shared && (*reads)[0].index == 0);
  EXPECT_TRUE((*reads)[1].shared && (*reads)[1].index == 1);
  EXPECT_EQ(s.outstanding(), 2U);  // only what it reads is held
  Buffer buffer(kSlot);
  for (const Transfer& t : *reads) {
    ASSERT_TRUE(pf::TransferDirectFile(t.fd, t.offset, buffer.span(), false).has_value());
    EXPECT_TRUE(s.Verify(t, buffer.span()));
    s.EndRead(t.slot);
  }
  EXPECT_EQ(s.outstanding(), 0U);
}

TEST(SpillStore, AnotherCatalogsLineageNeverDedupesOntoABlock) {
  const fs::path root = Scratch("incarnation");
  Dir spill(root);
  auto store = SpillStore::Open(spill.fd, Settings(16));
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  auto budget = Budget();
  auto a = s.BeginSpill(Spec({{.incarnation = 1, .lineage = 7, .generation = 1}}, 0), budget,
                        Clock::time_point{}, kNow);
  auto b = s.BeginSpill(Spec({{.incarnation = 2, .lineage = 7, .generation = 1}}, 0), budget,
                        Clock::time_point{}, kNow);
  ASSERT_TRUE(a && b);
  EXPECT_EQ(a->writes.size(), 1U);
  EXPECT_EQ(b->writes.size(), 1U);  // a block of its own
  EXPECT_EQ(b->shared_bytes, 0U);
}

TEST(SpillStore, ASpillWhoseSpaceCannotBeMadeRefundsItsChargeAndKeepsTheRefund) {
  const fs::path root = Scratch("rollback");
  Dir spill(root);
  auto store = SpillStore::Open(spill.fd, Settings(16));
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  auto budget = Budget(8 * kSlot, 0.001);
  // The first slab's name taken by a directory: AddSlab cannot make it.
  fs::create_directory(root / "entries" / "slab-0.spill");
  EXPECT_EQ(s.BeginSpill(Spec({}, 2), budget, Clock::time_point{}, kNow).error(), Refusal::kIo);
  EXPECT_EQ(budget.Available(Clock::time_point{}), 8 * kSlot);
  EXPECT_EQ(s.used_bytes(), 0U);
  EXPECT_EQ(s.slabs(), 0U);
  fs::remove(root / "entries" / "slab-0.spill");
  auto plan = s.BeginSpill(Spec({}, 2), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(plan.has_value());
  // A write that never started is refunded; Persist keeps the refund even
  // without keep_across_restart.
  (void)s.FinishWrite(plan->writes[0].slot, WriteOutcome::kNotStarted, budget);
  (void)s.FinishWrite(plan->writes[1].slot, WriteOutcome::kNotStarted, budget);
  EXPECT_EQ(budget.Available(Clock::time_point{}), 8 * kSlot);
  ASSERT_TRUE(s.Persist(budget, Clock::time_point{}, kNow).has_value());
  store->reset();
  auto again = SpillStore::Open(spill.fd, Settings(16));
  ASSERT_TRUE(again.has_value());
  ASSERT_TRUE((*again)->kept_budget().has_value());
  EXPECT_EQ((*again)->kept_budget().value_or(llmp::memory::SpillBudgetLevel{}).bytes, 8 * kSlot);
}

TEST(SpillStore, ACapacityPastItsSlotNumbersIsRefused) {
  const fs::path root = Scratch("slots");
  Dir spill(root);
  auto settings = Settings(1);
  settings.slot_bytes = 4096;
  settings.capacity_bytes = ((std::uint64_t{1} << 32U) + 1) * 4096;
  EXPECT_FALSE(SpillStore::Open(spill.fd, settings).has_value());
}

}  // namespace

// R5b2c: a restore at a partial prefix whose blocks are not a prefix of
// the lineage (a per-position state's footprint is a prefix of each
// tensor's extents) names exactly the blocks it reads, shared and private
// alike; anything else is refused with nothing held.
TEST(SpillStore, ARestoreNamingItsBlocksReadsExactlyThose) {
  const fs::path root = Scratch("named");
  Dir spill(root);
  auto store = SpillStore::Open(spill.fd, Settings(16));
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  auto budget = Budget();
  const std::vector<BlockKey> lineage = {{.incarnation = 1, .lineage = 1, .generation = 1},
                                         {.incarnation = 1, .lineage = 2, .generation = 1},
                                         {.incarnation = 1, .lineage = 3, .generation = 1}};
  auto plan = s.BeginSpill(Spec(lineage, 2), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(plan.has_value());
  WriteAll(s, budget, *plan);
  auto reads =
      s.BeginRestore(plan->entry, {.shared_blocks = 0, .with_private = false, .blocks = {0, 2, 4}});
  ASSERT_TRUE(reads.has_value());
  ASSERT_EQ(reads->size(), 3U);
  EXPECT_TRUE((*reads)[0].shared && (*reads)[0].index == 0);
  EXPECT_TRUE((*reads)[1].shared && (*reads)[1].index == 2);
  EXPECT_TRUE(!(*reads)[2].shared && (*reads)[2].index == 1);  // the second private block
  EXPECT_EQ(s.outstanding(), 3U);
  Buffer buffer(kSlot);
  for (const Transfer& t : *reads) {
    ASSERT_TRUE(pf::TransferDirectFile(t.fd, t.offset, buffer.span(), false).has_value());
    EXPECT_TRUE(s.Verify(t, buffer.span()));
    s.EndRead(t.slot);
  }
  for (const std::vector<std::uint32_t>& bad :
       {std::vector<std::uint32_t>{2, 1}, std::vector<std::uint32_t>{1, 1},
        std::vector<std::uint32_t>{5}}) {
    EXPECT_EQ(
        s.BeginRestore(plan->entry, {.shared_blocks = 0, .with_private = false, .blocks = bad})
            .error(),
        Refusal::kUnknownEntry);
  }
  EXPECT_EQ(s.outstanding(), 0U);
}

// R5b2c: an entry's own description (its retention identity and where its
// blocks lie) is kept verbatim in its record and handed back at adoption.
TEST(SpillStore, AnEntrysDescriptionSurvivesARestart) {
  const fs::path root = Scratch("meta");
  Dir spill(root);
  const std::string meta = R"({"class":"continuation","quote":"\"","blocks":[3,1]})";
  {
    auto store = SpillStore::Open(spill.fd, Settings(16, true));
    ASSERT_TRUE(store.has_value());
    SpillStore& s = **store;
    auto budget = Budget();
    EntrySpec spec = Spec({}, 2);
    spec.meta = meta;
    auto plan = s.BeginSpill(std::move(spec), budget, Clock::time_point{}, kNow);
    ASSERT_TRUE(plan.has_value());
    WriteAll(s, budget, *plan);
    EXPECT_EQ(s.Find(plan->entry)->meta, meta);
    ASSERT_TRUE(s.Persist(budget, Clock::time_point{}, kNow).has_value());
  }
  auto store = SpillStore::Open(spill.fd, Settings(16, true));
  ASSERT_TRUE(store.has_value()) << store.error();
  ASSERT_EQ((*store)->entries().size(), 1U);
  const spill::SpilledEntry* adopted = (*store)->Find((*store)->entries()[0]);
  ASSERT_NE(adopted, nullptr);
  EXPECT_TRUE(adopted->adopted);
  EXPECT_EQ(adopted->meta, meta);
}

// R5b2c: what ending entries frees, in the order the spill budget ends
// them: a slot shared with an entry left out (one used after the budget's
// age cutoff) frees nothing; ended with it, the last sharer frees it.
TEST(SpillStore, EndingEntriesFreesOnlySlotsNoRemainingEntryUses) {
  const fs::path root = Scratch("freed");
  Dir spill(root);
  auto store = SpillStore::Open(spill.fd, Settings(16));
  ASSERT_TRUE(store.has_value());
  SpillStore& s = **store;
  auto budget = Budget();
  const std::vector<BlockKey> lineage = {{.incarnation = 1, .lineage = 1, .generation = 1}};
  auto older = s.BeginSpill(Spec(lineage, 1), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(older.has_value());
  WriteAll(s, budget, *older);
  auto newer = s.BeginSpill(Spec(lineage, 1), budget, Clock::time_point{}, kNow);
  ASSERT_TRUE(newer.has_value());
  WriteAll(s, budget, *newer);
  EXPECT_EQ(s.used_bytes(), 3 * kSlot) << "the shared block written once";
  // Only the older is past the cutoff: its private slot alone.
  EXPECT_EQ(s.FreedInOrder(std::vector<spill::EntryId>{older->entry}),
            std::vector<std::uint64_t>{kSlot});
  // Both: the shared slot frees with the last of them.
  EXPECT_EQ(s.FreedInOrder(std::vector<spill::EntryId>{older->entry, newer->entry}),
            (std::vector<std::uint64_t>{kSlot, 2 * kSlot}));
  EXPECT_EQ(s.FreedInOrder(std::vector<spill::EntryId>{9999}), std::vector<std::uint64_t>{0});
  ASSERT_TRUE(s.Drop(older->entry));
  EXPECT_EQ(s.used_bytes(), 2 * kSlot) << "as FreedInOrder said";
}
