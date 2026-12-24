// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_TESTS_UNIT_SPILL_FIXTURE_H_
#define LLMP_TESTS_UNIT_SPILL_FIXTURE_H_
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
#include "runtime/spill_store.h"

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

}  // namespace
#endif
