// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Qwen3.8's n-gram table paged by rows (engine/ple_rows.h): each
// lookup's slot holds its row's bytes once the plan's reads have landed and
// the gather has run; reads are 4 KiB-aligned direct reads within the
// table's stored range, merged where their blocks touch, up to the most a
// read may carry; the whole-chunk count is the chunks the rows touch; rows
// outside the table, a landing too small and too many distinct rows are
// refused; an unknown submission is waited for, and a short or failed read
// refuses the rows once every read has drained. On a GB10: the reads
// through io_uring from a real file and the gather kernel
// (kernels/paging/paging.h) put every row in its slot.

#include "engine/ple_rows.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <thread>
#include <vector>

#include "kernels/paging/paging.h"
#include "providers/fake/fake_storage.h"
#include "providers/storage.h"
#include "providers/uring_storage.h"

namespace {

using llmp::engine::DeviceRowMailboxHeader;
using llmp::engine::DeviceRowMailboxView;
using llmp::engine::kPleBlock;
using llmp::engine::kPleDefaultCacheBytes;
using llmp::engine::kPleMaxRead;
using llmp::engine::kPleStall;
using llmp::engine::MeasurePleRowReuse;
using llmp::engine::PlanPleRows;
using llmp::engine::PleBlockCache;
using llmp::engine::PleBlockCacheBytes;
using llmp::engine::PleLandingBound;
using llmp::engine::PleRowPlan;
using llmp::engine::PleRowReadAhead;
using llmp::engine::PleRowReuseReport;
using llmp::engine::PleTable;
using llmp::engine::ReadPleRows;
using llmp::engine::RowPagingPays;
using llmp::kernels::paging::GatherPleRows;

void PublishDeviceRowRequest(const DeviceRowMailboxView& mailbox, std::uint64_t seq,
                             std::span<const std::int32_t> rows) {
  if (mailbox.header == nullptr) {
    return;
  }
  const std::uint32_t count = rows.size() > std::numeric_limits<std::uint32_t>::max()
                                  ? std::numeric_limits<std::uint32_t>::max()
                                  : static_cast<std::uint32_t>(rows.size());
  const std::uint32_t to_copy = std::min(count, mailbox.max_rows);
  if (mailbox.requested_rows != nullptr && to_copy > 0) {
    std::copy_n(rows.data(), to_copy, mailbox.requested_rows);
  }
  mailbox.header->row_count = count;
  mailbox.header->request_seq.store(seq, std::memory_order_release);
}

std::expected<PleRowPlan, std::string> ServiceDeviceRowMailbox(
    const DeviceRowMailboxView& mailbox, std::uint64_t expected_seq, const PleTable& table,
    llmp::providers::Storage& storage, int fd, std::byte* landing, std::uint64_t landing_capacity,
    std::chrono::milliseconds stall = kPleStall) {
  if (mailbox.header == nullptr) {
    return std::unexpected("null mailbox header");
  }
  const auto start = std::chrono::steady_clock::now();
  while (mailbox.header->request_seq.load(std::memory_order_acquire) != expected_seq) {
    std::this_thread::yield();
    if (std::chrono::steady_clock::now() - start > stall) {
      return std::unexpected("timed out waiting for mailbox request seq");
    }
  }

  const std::uint32_t row_count = mailbox.header->row_count;
  if (row_count > mailbox.max_rows) {
    mailbox.header->status = -1;
    mailbox.header->ready_seq.store(expected_seq, std::memory_order_release);
    return std::unexpected("requested rows exceeds mailbox capacity");
  }
  if (row_count == 0) {
    mailbox.header->distinct_count = 0;
    mailbox.header->status = 0;
    mailbox.header->ready_seq.store(expected_seq, std::memory_order_release);
    return PleRowPlan{};
  }
  if (mailbox.requested_rows == nullptr) {
    mailbox.header->status = -1;
    mailbox.header->ready_seq.store(expected_seq, std::memory_order_release);
    return std::unexpected("mailbox requested_rows buffer is null");
  }

  const auto plan =
      PlanPleRows(table, std::span<const std::int32_t>(mailbox.requested_rows, row_count),
                  landing_capacity, mailbox.max_rows);
  if (!plan.has_value()) {
    mailbox.header->status = -1;
    mailbox.header->ready_seq.store(expected_seq, std::memory_order_release);
    return std::unexpected(plan.error());
  }

  const auto read = ReadPleRows(storage, fd, *plan, landing, stall);
  if (!read.has_value()) {
    mailbox.header->status = -1;
    mailbox.header->ready_seq.store(expected_seq, std::memory_order_release);
    return std::unexpected(read.error());
  }

  if (mailbox.slots_out != nullptr) {
    std::copy(plan->slots.begin(), plan->slots.end(), mailbox.slots_out);
  }
  if (mailbox.sources_out != nullptr) {
    std::copy(plan->sources.begin(), plan->sources.end(), mailbox.sources_out);
  }
  mailbox.header->distinct_count = static_cast<std::uint32_t>(plan->sources.size());
  mailbox.header->status = 0;
  mailbox.header->ready_seq.store(expected_seq, std::memory_order_release);
  return *plan;
}

constexpr std::uint64_t kChunk = std::uint64_t{2} << 20U;

// A file of `bytes` whose byte i is a function of i.
std::vector<std::byte> Pattern(std::uint64_t bytes) {
  std::vector<std::byte> file(bytes);
  for (std::uint64_t i = 0; i < bytes; ++i) {
    file[i] = static_cast<std::byte>((i * 131U) ^ (i >> 11U));
  }
  return file;
}

// A table of 90-byte rows starting 128 bytes into a group at 8 KiB, the
// group's stored range ending on a block: 70,000 rows cross three 2 MiB
// chunks and many blocks.
PleTable Table() {
  const std::uint64_t group = 8192;
  const std::uint64_t rows = 70000;
  const std::uint64_t end = group + 128 + (rows * 90);
  return {.fd = -1,
          .file_offset = group + 128,
          .rows = rows,
          .row_bytes = 90,
          .chunk_file_offset = group,
          .file_bytes = (end + kPleBlock - 1) / kPleBlock * kPleBlock};
}

// The plan's reads applied to `file` in host memory, as the direct reads
// would land them.
std::vector<std::byte> Land(const PleRowPlan& plan, std::span<const std::byte> file) {
  std::vector<std::byte> landing(plan.landing_bytes);
  for (const auto& read : plan.reads) {
    std::memcpy(landing.data() + read.landing, file.data() + read.file_offset, read.length);
  }
  return landing;
}

void CheckReads(const PleRowPlan& plan, const PleTable& table, std::uint64_t max_read) {
  std::uint64_t landing = 0;
  std::uint64_t last_end = 0;
  for (const auto& read : plan.reads) {
    EXPECT_EQ(read.file_offset % kPleBlock, 0U);
    EXPECT_EQ(read.length % kPleBlock, 0U);
    EXPECT_GT(read.length, 0U);
    EXPECT_LE(read.length, max_read);
    EXPECT_EQ(read.landing, landing);  // packed, each block-aligned
    EXPECT_GE(read.file_offset, table.chunk_file_offset);
    EXPECT_LE(read.file_offset + read.length, table.file_bytes);
    // Ascending; a read split at the limit may repeat the last block of the
    // one before (a row must lie within one read), never more.
    EXPECT_GE(read.file_offset + kPleBlock, last_end);
    EXPECT_GT(read.file_offset + read.length, last_end);
    last_end = read.file_offset + read.length;
    landing += read.length;
  }
  EXPECT_EQ(landing, plan.landing_bytes);
}

TEST(PleRowsTest, EachLookupsSlotHoldsItsRowOnceTheReadsLand) {
  const PleTable table = Table();
  const auto file = Pattern(table.file_bytes);
  std::mt19937 rng(38);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::uniform_int_distribution<std::int32_t> row(0, static_cast<std::int32_t>(table.rows) - 1);
  std::vector<std::int32_t> lookups;
  lookups.reserve(4004);
  for (int i = 0; i < 4000; ++i) {
    lookups.push_back(row(rng));
  }
  // Duplicates, both ends, rows crossing a block and a chunk boundary.
  lookups.push_back(lookups.front());
  lookups.push_back(0);
  lookups.push_back(static_cast<std::int32_t>(table.rows - 1));
  for (std::uint64_t r = 0; r < table.rows; ++r) {
    const std::uint64_t start = table.file_offset + (r * 90);
    if (start / kPleBlock != (start + 89) / kPleBlock) {
      lookups.push_back(static_cast<std::int32_t>(r));
      break;
    }
  }
  for (std::uint64_t r = 0; r < table.rows; ++r) {
    const std::uint64_t start = table.file_offset + (r * 90) - table.chunk_file_offset;
    if (start / kChunk != (start + 89) / kChunk) {
      lookups.push_back(static_cast<std::int32_t>(r));
      break;
    }
  }
  const auto plan =
      PlanPleRows(table, lookups, PleLandingBound(lookups.size(), 90), lookups.size());
  ASSERT_TRUE(plan.has_value()) << plan.error();
  CheckReads(*plan, table, llmp::engine::kPleMaxRead);
  const std::set<std::int32_t> distinct(lookups.begin(), lookups.end());
  EXPECT_EQ(plan->sources.size(), distinct.size());
  EXPECT_EQ(plan->useful_bytes, distinct.size() * 90);
  ASSERT_EQ(plan->slots.size(), lookups.size());
  const auto landing = Land(*plan, file);
  for (std::size_t i = 0; i < lookups.size(); ++i) {
    const auto slot = static_cast<std::size_t>(plan->slots[i]);
    ASSERT_LT(slot, plan->sources.size());
    const std::uint64_t source = plan->sources[slot];
    ASSERT_LE(source + 90, landing.size());
    const std::uint64_t at = table.file_offset + (static_cast<std::uint64_t>(lookups[i]) * 90);
    EXPECT_EQ(std::memcmp(landing.data() + source, file.data() + at, 90), 0) << "lookup " << i;
  }
  // Whole chunks: those holding any row's first or last byte.
  std::set<std::uint64_t> chunks;
  for (const std::int32_t r : distinct) {
    const std::uint64_t start =
        table.file_offset + (static_cast<std::uint64_t>(r) * 90) - table.chunk_file_offset;
    chunks.insert(start / kChunk);
    chunks.insert((start + 89) / kChunk);
  }
  EXPECT_EQ(plan->extents, chunks.size());
}

TEST(PleRowsTest, RowsWhoseBlocksTouchShareARead) {
  const PleTable table = Table();
  // Rows 0 and 1 share the first block; a row two blocks on is read apart.
  const auto far = static_cast<std::int32_t>((3 * kPleBlock) / 90);
  const std::vector<std::int32_t> lookups = {1, 0, far, 1};
  const auto plan = PlanPleRows(table, lookups, PleLandingBound(4, 90), 4);
  ASSERT_TRUE(plan.has_value()) << plan.error();
  ASSERT_EQ(plan->reads.size(), 2U);
  EXPECT_EQ(plan->reads[0].length, kPleBlock);
  EXPECT_EQ(plan->slots, (std::vector<std::int32_t>{1, 0, 2, 1}));
  // Every row of the first 64 KiB: one read of 64 KiB, then the rest.
  std::vector<std::int32_t> dense;
  dense.reserve(2000);
  for (std::int32_t r = 0; r < 2000; ++r) {
    dense.push_back(r);
  }
  const auto merged = PlanPleRows(table, dense, PleLandingBound(dense.size(), 90), dense.size());
  ASSERT_TRUE(merged.has_value()) << merged.error();
  CheckReads(*merged, table, llmp::engine::kPleMaxRead);
  EXPECT_EQ(merged->reads.front().length, llmp::engine::kPleMaxRead);
  EXPECT_GT(merged->reads.size(), 1U);
  // A smaller limit makes more reads over the same rows.
  const auto small =
      PlanPleRows(table, dense, PleLandingBound(dense.size(), 90), dense.size(), 2 * kPleBlock);
  ASSERT_TRUE(small.has_value()) << small.error();
  CheckReads(*small, table, 2 * kPleBlock);
  EXPECT_GT(small->reads.size(), merged->reads.size());
}

TEST(PleRowsTest, RowsOutsideTheTableATooSmallLandingAndTooManyRowsAreRefused) {
  const PleTable table = Table();
  const auto rows = static_cast<std::int32_t>(table.rows);
  EXPECT_FALSE(PlanPleRows(table, std::vector<std::int32_t>{rows}, 1 << 20, 8).has_value());
  EXPECT_FALSE(PlanPleRows(table, std::vector<std::int32_t>{-1}, 1 << 20, 8).has_value());
  // Two rows a chunk apart need two blocks; room for one is refused.
  const std::vector<std::int32_t> two = {0, 30000};
  EXPECT_FALSE(PlanPleRows(table, two, kPleBlock, 8).has_value());
  EXPECT_TRUE(PlanPleRows(table, two, 2 * kPleBlock, 8).has_value());
  EXPECT_FALSE(PlanPleRows(table, two, 2 * kPleBlock, 1).has_value());
  // A table the reads cannot address: its rows past its stored range.
  PleTable longer = table;
  longer.rows += 100;
  EXPECT_FALSE(PlanPleRows(longer, two, 2 * kPleBlock, 8).has_value());
}

// Paging by rows pays only for a table larger than its landing and slots:
// Qwen3.8's 28.8 GB n-gram table is paged, DeepSeek V4's 3 MB hash-routing
// table (4,096-row chunks, one 24-byte row a token) is resident.
TEST(PleRowsTest, OnlyATableLargerThanItsLandingAndSlotsIsPagedByRows) {
  constexpr std::uint64_t kLookups = 4096;
  EXPECT_TRUE(RowPagingPays(std::uint64_t{320001536} * 90, kLookups * 64, 90));
  EXPECT_FALSE(RowPagingPays(std::uint64_t{129280} * 24, kLookups, 24));
  const std::uint64_t cost = PleLandingBound(kLookups, 90) + (kLookups * 24);
  EXPECT_FALSE(RowPagingPays(cost, kLookups, 24));
  EXPECT_TRUE(RowPagingPays(cost + 1, kLookups, 24));
  // A cost past 64 bits is more than any table holds.
  EXPECT_FALSE(RowPagingPays(UINT64_MAX, UINT64_MAX / 4, 1));
}

TEST(PleRowsTest, RowTableFitsResidentUsesTwoThirdsBudget) {
  using llmp::engine::RowTableFitsResident;
  constexpr std::uint64_t kGiB = 1ULL << 30U;
  constexpr std::uint64_t kSparkBudget = 120ULL * kGiB;  // 2/3 = 80 GiB
  EXPECT_FALSE(RowTableFitsResident(1ULL * kGiB, 0));
  // Resources + expert_arrays <= 2/3 budget stays resident in cataloged VMM.
  EXPECT_TRUE(RowTableFitsResident((50ULL + 28ULL) * kGiB, kSparkBudget));
  EXPECT_TRUE(RowTableFitsResident(80ULL * kGiB, kSparkBudget));
  EXPECT_FALSE(RowTableFitsResident((80ULL * kGiB) + 1, kSparkBudget));
  // Overflow-safe near UINT64_MAX.
  EXPECT_TRUE(RowTableFitsResident(UINT64_MAX / 2, UINT64_MAX));
  EXPECT_FALSE(RowTableFitsResident(UINT64_MAX, UINT64_MAX));
}

TEST(PleRowsTest, RowTableFitsResidentStateAwareOverload) {
  using llmp::engine::kRowTableWorkspaceHeadroom;
  using llmp::engine::RowTableFitsResident;
  constexpr std::uint64_t kGiB = 1ULL << 30U;
  constexpr std::uint64_t kSparkBudget = 114ULL * kGiB;
  EXPECT_EQ(kRowTableWorkspaceHeadroom, 8ULL * kGiB);
  // Zero budget always falls back to row-paging.
  EXPECT_FALSE(RowTableFitsResident(1ULL * kGiB, 1ULL * kGiB, 0));
  // 85 GiB model + 5 GiB state + 8 GiB headroom = 98 GiB <= 114 GiB -> VMM-resident.
  EXPECT_TRUE(RowTableFitsResident(85ULL * kGiB, 5ULL * kGiB, kSparkBudget));
  // Exact boundary fits; +1 byte row-pages.
  EXPECT_TRUE(RowTableFitsResident(100ULL * kGiB, 6ULL * kGiB, kSparkBudget));
  EXPECT_FALSE(RowTableFitsResident(100ULL * kGiB, (6ULL * kGiB) + 1, kSparkBudget));
  // 103 GiB model + 5 GiB state + 8 GiB headroom = 116 GiB > 114 GiB -> row-pages so
  // conversation state and 8K prefill workspace still fit.
  EXPECT_FALSE(RowTableFitsResident(103ULL * kGiB, 5ULL * kGiB, kSparkBudget));
  // Overflow-safe near UINT64_MAX.
  EXPECT_FALSE(RowTableFitsResident(UINT64_MAX, 1ULL, UINT64_MAX));
  EXPECT_FALSE(RowTableFitsResident(UINT64_MAX - (7ULL * kGiB), 0, UINT64_MAX));
}

// The reads' outcomes, on the storage fake, under the storage lane's rules:
// an unknown submission is in flight and waited for (its row counts once
// its completion proves it); a short read or an error refuses the chunk's
// rows, and only after every read in flight has completed.
TEST(PleRowsTest, UnknownSubmissionsAreWaitedForAndShortOrFailedReadsRefuseAfterDraining) {
  using llmp::providers::Submission;
  using llmp::providers::fake::FakeStorage;
  PleTable table = Table();
  const auto file = Pattern(table.file_bytes);
  // Rows far enough apart that each is a read of its own.
  std::vector<std::int32_t> lookups;
  lookups.reserve(6);
  for (std::int32_t r = 0; r < 6; ++r) {
    lookups.push_back(r * 1000);
  }
  const auto plan =
      PlanPleRows(table, lookups, PleLandingBound(lookups.size(), 90), lookups.size());
  ASSERT_TRUE(plan.has_value()) << plan.error();
  ASSERT_EQ(plan->reads.size(), lookups.size());
  const auto run = [&](const std::vector<FakeStorage::Script>& scripts, bool& drained) {
    FakeStorage storage(4, static_cast<std::uint32_t>(kPleBlock));
    table.fd = storage.AddFile(file);
    for (const FakeStorage::Script& s : scripts) {
      storage.ScriptNext(s);
    }
    std::vector<std::byte> landing(plan->landing_bytes + kPleBlock);
    const auto at = reinterpret_cast<std::uintptr_t>(landing.data());
    std::byte* aligned = landing.data() + ((kPleBlock - (at % kPleBlock)) % kPleBlock);
    auto read = ReadPleRows(storage, table.fd, *plan, aligned);
    drained = storage.in_flight() == 0;
    if (read) {
      const std::vector<std::byte> want = Land(*plan, file);
      EXPECT_EQ(std::memcmp(aligned, want.data(), want.size()), 0);
    }
    return read.has_value();
  };
  const auto script = [](Submission submission, std::optional<std::int64_t> result) {
    return FakeStorage::Script{.submission = submission, .result = result, .hold = false};
  };
  const FakeStorage::Script plain = script(Submission::kAccepted, std::nullopt);
  const FakeStorage::Script unknown = script(Submission::kUnknown, std::nullopt);
  bool drained = false;
  EXPECT_TRUE(run({unknown, plain, unknown}, drained));
  EXPECT_TRUE(drained);
  EXPECT_FALSE(run({plain, script(Submission::kAccepted, 100)}, drained));  // short
  EXPECT_TRUE(drained);
  EXPECT_FALSE(run({plain, plain, script(Submission::kAccepted, -EIO)}, drained));
  EXPECT_TRUE(drained);
}

TEST(PleRowsTest, MeasureRowReuseOnMultiChunkSequences) {
  const PleTable table = Table();

  // 1. Non-repeating chunks: distinct rows and distinct blocks across chunks
  std::vector<std::int32_t> c1 = {0, 1, 2};
  std::vector<std::int32_t> c2 = {1000, 1001, 1002};
  std::vector<std::span<const std::int32_t>> non_rep = {c1, c2};
  auto rep_non = MeasurePleRowReuse(table, non_rep);
  ASSERT_TRUE(rep_non.has_value()) << rep_non.error();
  EXPECT_EQ(rep_non->chunk_count, 2U);
  EXPECT_EQ(rep_non->total_lookups, 6U);
  EXPECT_EQ(rep_non->sum_within_chunk_distinct_rows, 6U);
  EXPECT_EQ(rep_non->global_distinct_rows, 6U);
  EXPECT_EQ(rep_non->cross_chunk_repeated_rows, 0U);
  EXPECT_EQ(rep_non->cross_chunk_repeated_block_bytes, 0U);

  // 2. Explicit repeating chunks:
  // c_a has 10, 20, 30
  // c_b has 10, 40, 50 (10 repeated)
  // c_c has 20, 30, 60 (20, 30 repeated)
  std::vector<std::int32_t> c_a = {10, 20, 30};
  std::vector<std::int32_t> c_b = {10, 40, 50};
  std::vector<std::int32_t> c_c = {20, 30, 60};
  std::vector<std::span<const std::int32_t>> rep_chunks = {c_a, c_b, c_c};
  auto rep_res = MeasurePleRowReuse(table, rep_chunks);
  ASSERT_TRUE(rep_res.has_value()) << rep_res.error();
  EXPECT_EQ(rep_res->chunk_count, 3U);
  EXPECT_EQ(rep_res->total_lookups, 9U);
  EXPECT_EQ(rep_res->sum_within_chunk_distinct_rows, 9U);
  EXPECT_EQ(rep_res->global_distinct_rows, 6U);
  EXPECT_EQ(rep_res->cross_chunk_repeated_rows, 3U);
  EXPECT_GT(rep_res->cross_chunk_repeated_block_bytes, 0U);

  // 3. Multi-chunk n-gram hash simulation:
  // Simulate 3 chunks of 64 tokens with realistic 2-gram to 5-gram multi-head hashing
  // across a 70,000 row table.
  constexpr std::array<std::uint64_t, 4> multipliers = {0x517cc1b727220a95ULL, 0x6d618b7eULL,
                                                        0x7b8dULL, 0x9e3779b97f4a7c15ULL};
  constexpr std::size_t kTokensPerChunk = 64;
  std::vector<std::int32_t> tokens(kTokensPerChunk * 3);
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    tokens[i] = static_cast<std::int32_t>((i * 17 + 23) % 32000);
  }
  std::vector<std::vector<std::int32_t>> ngram_chunks(3);
  for (std::size_t c = 0; c < 3; ++c) {
    for (std::size_t t = 0; t < kTokensPerChunk; ++t) {
      const std::size_t pos = c * kTokensPerChunk + t;
      for (std::size_t head = 0; head < 16; ++head) {
        std::uint64_t hash = static_cast<std::uint64_t>(tokens[pos]) * multipliers[0];
        if (pos >= 1) hash ^= static_cast<std::uint64_t>(tokens[pos - 1]) * multipliers[1];
        if (pos >= 2) hash ^= static_cast<std::uint64_t>(tokens[pos - 2]) * multipliers[2];
        if (pos >= 3) hash ^= static_cast<std::uint64_t>(tokens[pos - 3]) * multipliers[3];
        const auto row = static_cast<std::int32_t>((hash + head * 1009) % table.rows);
        ngram_chunks[c].push_back(row);
      }
    }
  }
  std::vector<std::span<const std::int32_t>> ngram_spans = {ngram_chunks[0], ngram_chunks[1],
                                                            ngram_chunks[2]};
  auto ngram_rep = MeasurePleRowReuse(table, ngram_spans);
  ASSERT_TRUE(ngram_rep.has_value()) << ngram_rep.error();
  EXPECT_EQ(ngram_rep->chunk_count, 3U);
  EXPECT_EQ(ngram_rep->total_lookups, 3 * kTokensPerChunk * 16);
  EXPECT_GT(ngram_rep->global_distinct_rows, 0U);
  EXPECT_LE(ngram_rep->global_distinct_rows, ngram_rep->sum_within_chunk_distinct_rows);
  EXPECT_LE(ngram_rep->global_distinct_block_bytes, ngram_rep->sum_within_chunk_landing_bytes);
}

TEST(PleRowsTest, AsyncReadAheadMatchesSyncAndPreservesDrainInvariants) {
  using llmp::providers::Submission;
  using llmp::providers::fake::FakeStorage;
  PleTable table = Table();
  const auto file = Pattern(table.file_bytes);

  std::vector<std::int32_t> lookups;
  lookups.reserve(8);
  for (std::int32_t r = 0; r < 8; ++r) {
    lookups.push_back(r * 1000);
  }
  const auto plan =
      PlanPleRows(table, lookups, PleLandingBound(lookups.size(), 90), lookups.size());
  ASSERT_TRUE(plan.has_value()) << plan.error();

  // Part 1: Verify PleRowReadAhead matches ReadPleRows bit-for-bit
  {
    FakeStorage storage_sync(4, static_cast<std::uint32_t>(kPleBlock));
    const int fd_sync = storage_sync.AddFile(file);
    std::vector<std::byte> landing_sync(plan->landing_bytes + kPleBlock);
    const auto at_sync = reinterpret_cast<std::uintptr_t>(landing_sync.data());
    std::byte* aligned_sync =
        landing_sync.data() + ((kPleBlock - (at_sync % kPleBlock)) % kPleBlock);
    ASSERT_TRUE(ReadPleRows(storage_sync, fd_sync, *plan, aligned_sync).has_value());

    FakeStorage storage_async(4, static_cast<std::uint32_t>(kPleBlock));
    const int fd_async = storage_async.AddFile(file);
    std::vector<std::byte> landing_async(plan->landing_bytes + kPleBlock);
    const auto at_async = reinterpret_cast<std::uintptr_t>(landing_async.data());
    std::byte* aligned_async =
        landing_async.data() + ((kPleBlock - (at_async % kPleBlock)) % kPleBlock);

    PleRowReadAhead ahead;
    ahead.Begin(storage_async, fd_async, *plan, aligned_async);
    EXPECT_TRUE(ahead.active());
    while (ahead.active() && ahead.in_flight() > 0) {
      if (ahead.Pump()) break;
    }
    auto wait_res = ahead.Wait();
    ASSERT_TRUE(wait_res.has_value()) << wait_res.error();
    EXPECT_FALSE(ahead.active());
    EXPECT_EQ(ahead.in_flight(), 0U);
    EXPECT_EQ(storage_async.in_flight(), 0U);
    EXPECT_EQ(std::memcmp(aligned_async, aligned_sync, plan->landing_bytes), 0);
  }

  // Part 2: Unknown submissions are waited for and drained
  {
    FakeStorage storage(4, static_cast<std::uint32_t>(kPleBlock));
    const int fd = storage.AddFile(file);
    storage.ScriptNext(FakeStorage::Script{
        .submission = Submission::kUnknown, .result = std::nullopt, .hold = false});
    std::vector<std::byte> landing(plan->landing_bytes + kPleBlock);
    const auto at = reinterpret_cast<std::uintptr_t>(landing.data());
    std::byte* aligned = landing.data() + ((kPleBlock - (at % kPleBlock)) % kPleBlock);

    PleRowReadAhead ahead;
    ahead.Begin(storage, fd, *plan, aligned);
    EXPECT_TRUE(ahead.active());
    auto wait_res = ahead.Wait();
    EXPECT_TRUE(wait_res.has_value()) << wait_res.error();
    EXPECT_EQ(storage.in_flight(), 0U);
    EXPECT_FALSE(ahead.active());
  }

  // Part 3: Short/failed reads drain all in-flight before returning error
  {
    FakeStorage storage(4, static_cast<std::uint32_t>(kPleBlock));
    const int fd = storage.AddFile(file);
    storage.ScriptNext(FakeStorage::Script{
        .submission = Submission::kAccepted, .result = std::nullopt, .hold = false});
    storage.ScriptNext(FakeStorage::Script{
        .submission = Submission::kAccepted, .result = 100, .hold = false});  // short read

    std::vector<std::byte> landing(plan->landing_bytes + kPleBlock);
    const auto at = reinterpret_cast<std::uintptr_t>(landing.data());
    std::byte* aligned = landing.data() + ((kPleBlock - (at % kPleBlock)) % kPleBlock);

    PleRowReadAhead ahead;
    ahead.Begin(storage, fd, *plan, aligned);
    auto wait_res = ahead.Wait();
    EXPECT_FALSE(wait_res.has_value());
    EXPECT_EQ(storage.in_flight(), 0U);
    EXPECT_FALSE(ahead.active());
  }
}

TEST(PleRowsTest, DeviceRowMailboxPublishesPollsAndLoadsRows) {
  using llmp::providers::fake::FakeStorage;
  PleTable table = Table();
  const auto file = Pattern(table.file_bytes);
  FakeStorage storage(4, static_cast<std::uint32_t>(kPleBlock));
  const int fd = storage.AddFile(file);

  constexpr std::uint32_t kMaxRows = 16;
  struct alignas(64) Storage {
    DeviceRowMailboxHeader header;
    std::int32_t requested_rows[kMaxRows];
    std::int32_t slots_out[kMaxRows];
    std::uint64_t sources_out[kMaxRows];
  } mb{};

  DeviceRowMailboxView mailbox{
      .header = &mb.header,
      .requested_rows = mb.requested_rows,
      .slots_out = mb.slots_out,
      .sources_out = mb.sources_out,
      .max_rows = kMaxRows,
  };

  const std::uint64_t capacity = PleLandingBound(kMaxRows, 90);
  std::vector<std::byte> landing(capacity + kPleBlock);
  const auto at = reinterpret_cast<std::uintptr_t>(landing.data());
  std::byte* aligned = landing.data() + ((kPleBlock - (at % kPleBlock)) % kPleBlock);

  // Seq 1: normal request
  const std::vector<std::int32_t> req1 = {10, 20, 30, 20};
  PublishDeviceRowRequest(mailbox, 1, req1);
  EXPECT_EQ(mailbox.header->request_seq.load(), 1U);
  EXPECT_EQ(mailbox.header->row_count, 4U);

  auto plan1 = ServiceDeviceRowMailbox(mailbox, 1, table, storage, fd, aligned, capacity);
  ASSERT_TRUE(plan1.has_value()) << plan1.error();
  EXPECT_EQ(mailbox.header->ready_seq.load(), 1U);
  EXPECT_EQ(mailbox.header->status, 0);
  EXPECT_EQ(mailbox.header->distinct_count, 3U);
  EXPECT_EQ(plan1->slots.size(), 4U);
  for (std::size_t i = 0; i < req1.size(); ++i) {
    EXPECT_EQ(mailbox.slots_out[i], plan1->slots[i]);
  }
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(mailbox.sources_out[i], plan1->sources[i]);
  }

  // Seq 2: second request with different rows
  const std::vector<std::int32_t> req2 = {50, 60};
  PublishDeviceRowRequest(mailbox, 2, req2);
  EXPECT_EQ(mailbox.header->request_seq.load(), 2U);
  EXPECT_EQ(mailbox.header->row_count, 2U);

  auto plan2 = ServiceDeviceRowMailbox(mailbox, 2, table, storage, fd, aligned, capacity);
  ASSERT_TRUE(plan2.has_value()) << plan2.error();
  EXPECT_EQ(mailbox.header->ready_seq.load(), 2U);
  EXPECT_EQ(mailbox.header->status, 0);
  EXPECT_EQ(mailbox.header->distinct_count, 2U);

  // Seq 3: row outside table -> refused with status = -1
  const std::vector<std::int32_t> bad_req = {static_cast<std::int32_t>(table.rows + 100)};
  PublishDeviceRowRequest(mailbox, 3, bad_req);
  auto bad_res = ServiceDeviceRowMailbox(mailbox, 3, table, storage, fd, aligned, capacity);
  EXPECT_FALSE(bad_res.has_value());
  EXPECT_EQ(mailbox.header->ready_seq.load(), 3U);
  EXPECT_EQ(mailbox.header->status, -1);

  // Seq 4: row count exceeds capacity -> refused with status = -1
  std::vector<std::int32_t> overflow_req(kMaxRows + 1, 0);
  PublishDeviceRowRequest(mailbox, 4, overflow_req);
  auto over_res = ServiceDeviceRowMailbox(mailbox, 4, table, storage, fd, aligned, capacity);
  EXPECT_FALSE(over_res.has_value());
  EXPECT_EQ(mailbox.header->ready_seq.load(), 4U);
  EXPECT_EQ(mailbox.header->status, -1);
}

TEST(PleRowsTest, EachRowsBlockSpanMustFitOneBoundedDirectRead) {
  const PleTable table{.rows = 2, .row_bytes = kPleMaxRead, .file_bytes = 2 * kPleMaxRead};
  const std::int32_t rows[] = {0, 1};
  EXPECT_TRUE(PlanPleRows(table, rows, table.file_bytes, 2));
  EXPECT_FALSE(PlanPleRows(table, rows, table.file_bytes, 2, kPleMaxRead - kPleBlock));
  // Both the aggregate landing and capacity fit U64, but an individual
  // read larger than U32 must never be narrowed at submission.
  constexpr std::uint64_t huge = (std::uint64_t{1} << 32U) + kPleBlock;
  const PleTable oversized{.rows = 1, .row_bytes = huge, .file_bytes = huge};
  EXPECT_FALSE(PlanPleRows(oversized, std::span(rows).first(1), huge, 1));
}

TEST(PleRowsTest, LandingAndSourcesCanExceedFourGiB) {
  // The plan owns only metadata; no landing or file is allocated. Individual
  // direct reads stay U32 while their aggregate spans more than 4 GiB.
  constexpr std::uint64_t kRows = (std::uint64_t{1} << 20U) + 1;
  const PleTable blocks{.rows = kRows, .row_bytes = kPleBlock, .file_bytes = kRows * kPleBlock};
  std::vector<std::int32_t> ids(kRows);
  for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<std::int32_t>(i);
  const auto plan = PlanPleRows(blocks, ids, blocks.file_bytes, kRows);
  ASSERT_TRUE(plan) << (plan ? "" : plan.error());
  EXPECT_GT(plan->landing_bytes, std::uint64_t{1} << 32U);
  EXPECT_EQ(plan->sources.back(), std::uint64_t{1} << 32U);
  EXPECT_EQ(*plan, *plan);
}

TEST(PleRowsTest, SeparatePrefetchLandingPreservesActiveStepLanding) {
  PleTable table = Table();
  const auto file = Pattern(table.file_bytes);
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const std::filesystem::path directory = scratch != nullptr
                                              ? std::filesystem::path(scratch)
                                              : std::filesystem::path(::testing::TempDir());
  std::filesystem::create_directories(directory);
  const std::filesystem::path path = directory / "ple_rows_double_buffer_test.bin";
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(file.data()),
              static_cast<std::streamsize>(file.size()));
  }
  const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  auto ring = llmp::providers::UringStorage::Create(8);
  ASSERT_TRUE(ring.has_value());

  const std::vector<std::int32_t> step0_rows{0, 1, 2, 3};
  const std::vector<std::int32_t> step1_rows{64, 65, 66, 67};
  const std::uint64_t capacity = PleLandingBound(4, 90);
  const auto plan0 = PlanPleRows(table, step0_rows, capacity, 4);
  const auto plan1 = PlanPleRows(table, step1_rows, capacity, 4);
  ASSERT_TRUE(plan0.has_value());
  ASSERT_TRUE(plan1.has_value());
  EXPECT_NE(plan0->reads, plan1->reads);

  auto* active_landing =
      static_cast<std::byte*>(std::aligned_alloc(kPleBlock, capacity));  // NOLINT(*-no-malloc)
  auto* prefetch_landing =
      static_cast<std::byte*>(std::aligned_alloc(kPleBlock, capacity));  // NOLINT(*-no-malloc)
  ASSERT_NE(active_landing, nullptr);
  ASSERT_NE(prefetch_landing, nullptr);

  ASSERT_TRUE(ReadPleRows(**ring, fd, *plan0, active_landing).has_value());
  const std::vector<std::byte> active_snapshot(active_landing,
                                               active_landing + plan0->landing_bytes);

  PleRowReadAhead prefetch_ahead;
  prefetch_ahead.Begin(**ring, fd, *plan1, prefetch_landing);
  ASSERT_TRUE(prefetch_ahead.Wait().has_value());

  // Active landing must remain byte-for-byte untouched while prefetch_landing holds step 1's rows.
  EXPECT_EQ(std::memcmp(active_landing, active_snapshot.data(), active_snapshot.size()), 0);
  for (std::size_t i = 0; i < step1_rows.size(); ++i) {
    const auto slot = static_cast<std::size_t>(plan1->slots[i]);
    const std::uint64_t src = plan1->sources[slot];
    const std::uint64_t at = table.file_offset + (static_cast<std::uint64_t>(step1_rows[i]) * 90);
    EXPECT_EQ(std::memcmp(prefetch_landing + src, file.data() + at, 90), 0);
  }

  std::free(prefetch_landing);  // NOLINT(cppcoreguidelines-no-malloc)
  std::free(active_landing);    // NOLINT(cppcoreguidelines-no-malloc)
  (void)::close(fd);
  std::filesystem::remove(path);
}

// On a GB10: a real file read through io_uring into pinned memory, the rows
// gathered by the kernel into device memory.
TEST(CudaPleRowsTest, ReadsLandAndTheGatherPutsEveryRowInItsSlot) {
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const std::filesystem::path directory = scratch != nullptr
                                              ? std::filesystem::path(scratch)
                                              : std::filesystem::path(::testing::TempDir());
  std::filesystem::create_directories(directory);
  PleTable table = Table();
  const auto file = Pattern(table.file_bytes);
  const std::filesystem::path path = directory / "ple_rows_test.bin";
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(file.data()),
              static_cast<std::streamsize>(file.size()));
  }
  const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  table.fd = fd;
  std::mt19937 rng(8);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::uniform_int_distribution<std::int32_t> row(0, static_cast<std::int32_t>(table.rows) - 1);
  std::vector<std::int32_t> lookups(2048);
  for (std::int32_t& l : lookups) {
    l = row(rng);
  }
  const std::uint64_t capacity = PleLandingBound(lookups.size(), 90);
  const auto plan = PlanPleRows(table, lookups, capacity, lookups.size());
  ASSERT_TRUE(plan.has_value()) << plan.error();
  auto ring = llmp::providers::UringStorage::Create(8);
  ASSERT_TRUE(ring.has_value());
  void* landing = nullptr;
  void* sources = nullptr;
  void* slots = nullptr;
  // The gather's grid past the rows: the count it reads (pinned, after the
  // sources) bounds what it writes, as a replayed graph's does.
  const std::size_t count = plan->sources.size();
  const std::size_t grid = count + 16;
  ASSERT_EQ(cudaMallocHost(&landing, capacity), cudaSuccess);
  ASSERT_EQ(cudaMallocHost(&sources, count * sizeof(std::uint64_t) + sizeof(std::uint32_t)),
            cudaSuccess);
  ASSERT_EQ(cudaMalloc(&slots, grid * 90), cudaSuccess);
  ASSERT_EQ(cudaMemset(slots, 0xAB, grid * 90), cudaSuccess);
  const auto read = ReadPleRows(**ring, fd, *plan, static_cast<std::byte*>(landing));
  ASSERT_TRUE(read.has_value()) << read.error();
  std::memcpy(sources, plan->sources.data(), count * sizeof(std::uint64_t));
  auto* const rows_count =
      reinterpret_cast<std::uint32_t*>(static_cast<std::uint64_t*>(sources) + count);
  *rows_count = static_cast<std::uint32_t>(count);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(GatherPleRows(
      static_cast<const std::byte*>(landing), static_cast<const std::uint64_t*>(sources),
      rows_count, static_cast<std::uint32_t>(grid), 90, static_cast<std::byte*>(slots), stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<std::byte> gathered(grid * 90);
  ASSERT_EQ(cudaMemcpy(gathered.data(), slots, gathered.size(), cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (std::size_t i = 0; i < lookups.size(); ++i) {
    const auto slot = static_cast<std::size_t>(plan->slots[i]);
    const std::uint64_t at = table.file_offset + (static_cast<std::uint64_t>(lookups[i]) * 90);
    EXPECT_EQ(std::memcmp(gathered.data() + (slot * 90), file.data() + at, 90), 0)
        << "lookup " << i;
  }
  for (std::size_t i = count * 90; i < grid * 90; ++i) {
    ASSERT_EQ(gathered[i], std::byte{0xAB}) << "a slot past the count at byte " << i;
  }
  (void)cudaStreamDestroy(stream);
  (void)cudaFree(slots);
  (void)cudaFreeHost(sources);
  (void)cudaFreeHost(landing);
  (void)::close(fd);
  std::filesystem::remove(path);
}

TEST(CudaPleRowsTest, GatherAddressesSparseVirtualLandingBeyondFourGiB) {
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);  // establish the primary context
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = 0;
  std::size_t granularity = 0;
  ASSERT_EQ(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
            CUDA_SUCCESS);
  const std::uint64_t high = ((std::uint64_t{1} << 32U) / granularity + 1) * granularity;
  CUdeviceptr base = 0;
  ASSERT_EQ(cuMemAddressReserve(&base, high + granularity, granularity, 0, 0), CUDA_SUCCESS);
  CUmemGenericAllocationHandle backing{};
  ASSERT_EQ(cuMemCreate(&backing, granularity, &prop, 0), CUDA_SUCCESS);
  // Map only the high virtual page. The gather must use the
  // full offset; the old narrowed offset names unmapped virtual memory.
  ASSERT_EQ(cuMemMap(base + high, granularity, 0, backing, 0), CUDA_SUCCESS);
  CUmemAccessDesc access{};
  access.location = prop.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  ASSERT_EQ(cuMemSetAccess(base + high, granularity, &access, 1), CUDA_SUCCESS);
  const std::array<std::byte, 8> expected{std::byte{1},  std::byte{3}, std::byte{5},
                                          std::byte{7},  std::byte{9}, std::byte{11},
                                          std::byte{13}, std::byte{15}};
  ASSERT_EQ(cuMemcpyHtoD(base + high, expected.data(), expected.size()), CUDA_SUCCESS);
  void* metadata = nullptr;
  void* slots = nullptr;
  ASSERT_EQ(cudaMallocHost(&metadata, sizeof(std::uint64_t) + sizeof(std::uint32_t)), cudaSuccess);
  auto* sources = static_cast<std::uint64_t*>(metadata);
  *sources = high;
  auto* count = reinterpret_cast<std::uint32_t*>(sources + 1);
  *count = 1;
  ASSERT_EQ(cudaMalloc(&slots, expected.size()), cudaSuccess);
  ASSERT_TRUE(GatherPleRows(reinterpret_cast<const std::byte*>(base), sources, count, 1,
                            expected.size(), static_cast<std::byte*>(slots), nullptr));
  std::array<std::byte, 8> got{};
  ASSERT_EQ(cudaMemcpy(got.data(), slots, got.size(), cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(got, expected);
  EXPECT_EQ(cudaFree(slots), cudaSuccess);
  EXPECT_EQ(cudaFreeHost(metadata), cudaSuccess);
  EXPECT_EQ(cuMemUnmap(base + high, granularity), CUDA_SUCCESS);
  EXPECT_EQ(cuMemRelease(backing), CUDA_SUCCESS);
  EXPECT_EQ(cuMemAddressFree(base, high + granularity), CUDA_SUCCESS);
}

TEST(CudaPleRowsTest, DeviceKeyedMailboxAndReadAheadOnGpu) {
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const std::filesystem::path directory = scratch != nullptr
                                              ? std::filesystem::path(scratch)
                                              : std::filesystem::path(::testing::TempDir());
  std::filesystem::create_directories(directory);
  PleTable table = Table();
  const auto file = Pattern(table.file_bytes);
  const std::filesystem::path path = directory / "ple_rows_mailbox_test.bin";
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(file.data()),
              static_cast<std::streamsize>(file.size()));
  }
  const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  table.fd = fd;

  auto ring = llmp::providers::UringStorage::Create(16);
  ASSERT_TRUE(ring.has_value());

  constexpr std::uint32_t kMaxRows = 4096;
  struct alignas(64) MailboxStorage {
    DeviceRowMailboxHeader header;
    std::int32_t requested_rows[kMaxRows];
    std::int32_t slots_out[kMaxRows];
    std::uint64_t sources_out[kMaxRows];
  };

  void* raw_mb = nullptr;
  ASSERT_EQ(cudaHostAlloc(&raw_mb, sizeof(MailboxStorage), cudaHostAllocMapped), cudaSuccess);
  auto* mb_storage = new (raw_mb) MailboxStorage();

  DeviceRowMailboxView mailbox{
      .header = &mb_storage->header,
      .requested_rows = mb_storage->requested_rows,
      .slots_out = mb_storage->slots_out,
      .sources_out = mb_storage->sources_out,
      .max_rows = kMaxRows,
  };

  const std::uint64_t landing_capacity = PleLandingBound(kMaxRows, 90);
  void* landing = nullptr;
  ASSERT_EQ(cudaMallocHost(&landing, landing_capacity), cudaSuccess);

  const std::size_t grid = kMaxRows + 16;
  void* dev_slots = nullptr;
  ASSERT_EQ(cudaMalloc(&dev_slots, grid * 90), cudaSuccess);
  ASSERT_EQ(cudaMemset(dev_slots, 0xCD, grid * 90), cudaSuccess);

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  // 1. Functional test of device mailbox + gather kernel on GPU
  std::mt19937 rng(42);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::uniform_int_distribution<std::int32_t> row_dist(0,
                                                       static_cast<std::int32_t>(table.rows) - 1);
  std::vector<std::int32_t> test_rows(256);
  for (auto& r : test_rows) r = row_dist(rng);

  PublishDeviceRowRequest(mailbox, 1, test_rows);
  auto service_plan = ServiceDeviceRowMailbox(mailbox, 1, table, **ring, fd,
                                              static_cast<std::byte*>(landing), landing_capacity);
  ASSERT_TRUE(service_plan.has_value()) << service_plan.error();
  EXPECT_EQ(mailbox.header->ready_seq.load(), 1U);
  EXPECT_EQ(mailbox.header->status, 0);

  // Gather on GPU using mailbox-populated sources and distinct_count
  ASSERT_TRUE(GatherPleRows(static_cast<const std::byte*>(landing), mailbox.sources_out,
                            &mailbox.header->distinct_count, static_cast<std::uint32_t>(grid), 90,
                            static_cast<std::byte*>(dev_slots), stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  std::vector<std::byte> gathered(grid * 90);
  ASSERT_EQ(cudaMemcpy(gathered.data(), dev_slots, gathered.size(), cudaMemcpyDeviceToHost),
            cudaSuccess);

  for (std::size_t i = 0; i < test_rows.size(); ++i) {
    const auto slot = static_cast<std::size_t>(service_plan->slots[i]);
    const std::uint64_t at = table.file_offset + (static_cast<std::uint64_t>(test_rows[i]) * 90);
    EXPECT_EQ(std::memcmp(gathered.data() + (slot * 90), file.data() + at, 90), 0)
        << "lookup " << i;
  }

  // 2. Direct-read latency measurement on Spark GB10 for decode and prefill lookup sizes
  const std::vector<std::pair<std::size_t, const char*>> sizes = {
      {16, "decode (1 token, 16 lookups)"},
      {64, "decode draft (4 tokens, 64 lookups)"},
      {1024, "prefill (64 tokens, 1024 lookups)"},
      {4096, "prefill (256 tokens, 4096 lookups)"},
  };

  std::cout << "\n=== Direct-I/O Row Read Latency on Storage ===\n";
  for (const auto& [lookup_count, label] : sizes) {
    std::vector<std::int32_t> lookups(lookup_count);
    for (auto& l : lookups) l = row_dist(rng);
    const auto plan = PlanPleRows(table, lookups, PleLandingBound(lookup_count, 90), lookup_count);
    ASSERT_TRUE(plan.has_value()) << plan.error();

    // Warmup 3 iterations
    for (int w = 0; w < 3; ++w) {
      ASSERT_TRUE(ReadPleRows(**ring, fd, *plan, static_cast<std::byte*>(landing)).has_value());
    }

    // Time 10 iterations
    constexpr int kIters = 10;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
      ASSERT_TRUE(ReadPleRows(**ring, fd, *plan, static_cast<std::byte*>(landing)).has_value());
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    std::cout << "[PLE Direct-Read Latency] " << label << ": avg " << elapsed_us
              << " us, reads=" << plan->reads.size() << ", landing=" << plan->landing_bytes
              << " B (" << (plan->landing_bytes / 1024) << " KiB)\n";
  }
  std::cout << "===============================================\n\n";

  (void)cudaStreamDestroy(stream);
  (void)cudaFree(dev_slots);
  (void)cudaFreeHost(landing);
  mb_storage->~MailboxStorage();
  (void)cudaFreeHost(raw_mb);
  (void)::close(fd);
  std::filesystem::remove(path);
}

}  // namespace

// Rows wider than a block (Gemma 4 E4B's per-layer rows: 11,424 bytes in
// Q8_0, 21,504 in BF16): the landing bound holds every distinct row's blocks
// wherever it starts, and a narrower bound (two blocks a row) does not.
TEST(PleRowsTest, WideRowsFitTheirRowBlocksBound) {
  for (const std::uint64_t row : {std::uint64_t{11424}, std::uint64_t{21504}}) {
    SCOPED_TRACE(row);
    const PleTable table{.fd = -1,
                         .file_offset = 4096 * 3 + 100,
                         .rows = 512,
                         .row_bytes = row,
                         .chunk_file_offset = 4096 * 3,
                         .file_bytes = 4096 * 3 + 100 + (512 * row) + 4096};
    EXPECT_EQ(llmp::engine::PleRowBlocks(row), (row + 8190) / 4096);
    // Every other row: no two share a read's blocks unless they touch.
    std::vector<std::int32_t> lookups;
    for (std::int32_t r = 0; r < 512; r += 2) lookups.push_back(r);
    const auto plan =
        PlanPleRows(table, lookups, PleLandingBound(lookups.size(), row), lookups.size());
    ASSERT_TRUE(plan.has_value()) << plan.error();
    EXPECT_LE(plan->landing_bytes, PleLandingBound(lookups.size(), row));
    EXPECT_GT(plan->landing_bytes, PleLandingBound(lookups.size(), 1));
    EXPECT_FALSE(PlanPleRows(table, lookups, PleLandingBound(lookups.size(), 1), lookups.size()));
    EXPECT_EQ(plan->useful_bytes, lookups.size() * row);
  }
  EXPECT_EQ(llmp::engine::PleRowBlocks(90), 2U);
  EXPECT_EQ(PleLandingBound(7, 1), PleLandingBound(7, 90));
}

namespace {

// Helper: executes a cached step against `file` in a contiguous [landing | cache]
// buffer (mirroring RowTableState's layout), returning the StepPlan and asserting
// every lookup's bytes match `file` verbatim.
PleBlockCache::StepPlan RunCachedStepAndVerify(PleBlockCache& cache, const PleTable& table,
                                               std::span<const std::byte> file,
                                               std::span<const std::int32_t> lookups,
                                               std::byte* buffer_base, std::uint64_t landing_offset,
                                               std::uint64_t landing_capacity) {
  const auto plan = PlanPleRows(table, lookups, landing_capacity, lookups.size());
  EXPECT_TRUE(plan.has_value()) << (plan ? "" : plan.error());
  PleBlockCache::StepPlan step;
  const auto resolved = cache.ResolvePlan(table, *plan, landing_offset, landing_capacity, step);
  EXPECT_TRUE(resolved.has_value()) << (resolved ? "" : resolved.error());
  std::byte* landing = buffer_base + landing_offset;
  // Poison landing before reads land so any stale read would be caught immediately.
  std::memset(landing, 0xEE, landing_capacity);
  for (const auto& read : step.reads) {
    EXPECT_EQ(read.file_offset % kPleBlock, 0U);
    EXPECT_EQ(read.length % kPleBlock, 0U);
    EXPECT_LE(read.landing + read.length, landing_capacity);
    std::memcpy(landing + read.landing, file.data() + read.file_offset, read.length);
  }
  cache.CommitStep(step, landing);
  EXPECT_EQ(step.sources.size(), plan->distinct_rows.size());
  for (std::size_t i = 0; i < lookups.size(); ++i) {
    const auto slot = static_cast<std::size_t>(plan->slots[i]);
    EXPECT_LT(slot, step.sources.size());
    const std::uint64_t src = step.sources[slot];
    const std::uint64_t at =
        table.file_offset + (static_cast<std::uint64_t>(lookups[i]) * table.row_bytes);
    EXPECT_EQ(std::memcmp(buffer_base + src, file.data() + at, table.row_bytes), 0)
        << "lookup " << i << " row " << lookups[i];
  }
  return step;
}

}  // namespace

TEST(PleRowsTest, BlockCacheSizingScalesWithBudgetAndTable) {
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  // Spark budget (111 GiB), 28.8 GB PLE table -> full 512 MiB default cache.
  EXPECT_EQ(PleBlockCacheBytes(28ULL * kGiB, 111ULL * kGiB, 1), kPleDefaultCacheBytes);
  // Small test budget (128 MiB) -> 1/64 = 2 MiB.
  EXPECT_EQ(PleBlockCacheBytes(28ULL * kGiB, 128ULL * kMiB, 1), 2ULL * kMiB);
  // Multiple tables share the budget cleanly.
  EXPECT_EQ(PleBlockCacheBytes(28ULL * kGiB, 128ULL * kMiB, 2), 1ULL * kMiB);
  // Tiny budget (< 64 * 16 KiB = 1 MiB) -> cache cleanly disabled (0 bytes).
  EXPECT_EQ(PleBlockCacheBytes(28ULL * kGiB, 512ULL * 1024, 1), 0U);
  // Table smaller than default cache -> capped to power-of-2 sets <= table size.
  EXPECT_EQ(PleBlockCacheBytes(3ULL * kMiB, 111ULL * kGiB, 1), 2ULL * kMiB);
  // Zero table bytes -> 0.
  EXPECT_EQ(PleBlockCacheBytes(0, 111ULL * kGiB, 1), 0U);
}

TEST(PleRowsTest, AnalyticalHeadroomAndProportionalBlockCacheAndLandingSizing) {
  using llmp::engine::kPleMaxCachePoolBytes;
  using llmp::engine::kPleMinCachePoolBytes;
  using llmp::engine::PleBlockCachePoolBytes;
  using llmp::engine::PlePrefillLandingBytes;
  using llmp::engine::PleProportionalBlockCacheBytes;
  using llmp::engine::PleRingDepth;
  using llmp::engine::RowTableFitsResident;
  using llmp::engine::RowTableRequiredHeadroom;
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;

  // Overflow-safe analytical headroom.
  const std::uint64_t headroom =
      RowTableRequiredHeadroom(2ULL * kGiB, 3ULL * kGiB, 256ULL * kMiB, 1ULL * kGiB);
  EXPECT_EQ(headroom, (6ULL * kGiB) + (256ULL * kMiB));
  EXPECT_EQ(RowTableRequiredHeadroom(UINT64_MAX, 1U, 0U, 0U), UINT64_MAX);
  EXPECT_FALSE(RowTableFitsResident(1ULL * kGiB, 1ULL * kGiB, 100ULL * kGiB, UINT64_MAX));

  // Proportional block-cache pool: clamp((budget - footprint)/4, 64 MiB, 4 GiB).
  EXPECT_EQ(PleBlockCachePoolBytes(100ULL * kGiB, 100ULL * kGiB), 0U);
  EXPECT_EQ(PleBlockCachePoolBytes(100ULL * kGiB, 80ULL * kGiB), kPleMaxCachePoolBytes);
  EXPECT_EQ(PleBlockCachePoolBytes(100ULL * kGiB, 96ULL * kGiB), 1ULL * kGiB);
  EXPECT_EQ(PleBlockCachePoolBytes(100ULL * kGiB, 99ULL * kGiB + (900ULL * kMiB)),
            kPleMinCachePoolBytes);
  EXPECT_EQ(PleBlockCachePoolBytes(100ULL * kGiB, 99ULL * kGiB + (992ULL * kMiB)), 32ULL * kMiB);

  // 3-part MLX (25.6 GiB codes, 3.2 GiB scales, 3.2 GiB biases = 32 GiB total)
  // over a 4 GiB pool -> 2 GiB codes, 256 MiB scales, 256 MiB biases (identical
  // 7.8% row-ID working-set coverage across all 3 parts!).
  const std::uint64_t codes = (256ULL * kGiB) / 10U;
  const std::uint64_t scales = (32ULL * kGiB) / 10U;
  const std::uint64_t biases = scales;
  const std::uint64_t sum = codes + scales + biases;
  EXPECT_EQ(PleProportionalBlockCacheBytes(codes, sum, kPleMaxCachePoolBytes), 2ULL * kGiB);
  EXPECT_EQ(PleProportionalBlockCacheBytes(scales, sum, kPleMaxCachePoolBytes), 256ULL * kMiB);
  EXPECT_EQ(PleProportionalBlockCacheBytes(biases, sum, kPleMaxCachePoolBytes), 256ULL * kMiB);

  // Prefill landing capped by worst-case table span + per-read split overlaps for smaller tables.
  EXPECT_EQ(PlePrefillLandingBytes(131072U, 90U, 28ULL * kGiB), PleLandingBound(131072U, 90U));
  const std::uint64_t one_mib_span = (1ULL * kMiB) + kPleBlock;
  const std::uint64_t one_mib_advance = kPleMaxRead - (2U * kPleBlock) + kPleBlock;
  EXPECT_EQ(PlePrefillLandingBytes(131072U, 90U, 1ULL * kMiB),
            one_mib_span + ((one_mib_span / one_mib_advance) * kPleBlock));

  // Dynamic io_uring ring depth: bit_ceil(clamp(max_decode_verify_lookups * 2, 128, 1024)).
  EXPECT_EQ(PleRingDepth(16U), 128U);
  EXPECT_EQ(PleRingDepth(64U), 128U);
  EXPECT_EQ(PleRingDepth(100U), 256U);
  EXPECT_EQ(PleRingDepth(256U), 512U);
  EXPECT_EQ(PleRingDepth(600U), 1024U);
  EXPECT_EQ(PleRingDepth(UINT64_MAX), 1024U);
}

TEST(PleRowsTest, PrefillLandingAccommodates513DistinctRowsInTenBytePartWith35OverlappingReads) {
  using llmp::engine::PlePrefillLandingBytes;
  // 513 4-KiB blocks in a 10-byte-per-row table (e.g. MLX scales/biases part):
  // 210,124 rows * 10 B = 2,101,240 B (513 * 4096 = 2,101,248 B aligned).
  constexpr std::uint64_t kRowBytes = 10;
  constexpr std::uint64_t kBlocks = 513;
  constexpr std::uint64_t kTableRows = ((kBlocks * kPleBlock) - 1U) / kRowBytes;
  constexpr std::uint64_t kTableBytes = kTableRows * kRowBytes;
  constexpr std::uint64_t kGroupOffset = 8192;
  // An odd file_offset guarantees every even 4-KiB block boundary is straddled
  // by a 10-byte row (no row starts or ends exactly on a 4-KiB boundary).
  const PleTable table{
      .fd = -1,
      .file_offset = kGroupOffset + 1U,
      .rows = kTableRows,
      .row_bytes = kRowBytes,
      .chunk_file_offset = kGroupOffset,
      .file_bytes = kGroupOffset + (kBlocks * kPleBlock),
  };

  // Pick row 0 plus the row straddling every 4-KiB boundary (k = 1..512):
  // 513 distinct rows touching all 513 blocks and forcing 34 overlapping read
  // splits across 35 reads = 2,240,512 B (which exceeded the old 2,166,784 B cap).
  std::vector<std::int32_t> lookups;
  lookups.reserve(kBlocks);
  lookups.push_back(0);
  for (std::uint64_t blk = 1; blk < kBlocks; ++blk) {
    const std::uint64_t boundary = kGroupOffset + (blk * kPleBlock);
    const std::uint64_t row = (boundary - table.file_offset - 1U) / kRowBytes;
    const std::uint64_t start = table.file_offset + (row * kRowBytes);
    ASSERT_LT(start, boundary);
    ASSERT_GT(start + kRowBytes, boundary);
    lookups.push_back(static_cast<std::int32_t>(row));
  }
  ASSERT_EQ(lookups.size(), 513U);

  const std::uint64_t cap = PlePrefillLandingBytes(lookups.size(), kRowBytes, kTableBytes);
  auto plan = PlanPleRows(table, lookups, cap, lookups.size());
  ASSERT_TRUE(plan.has_value()) << plan.error();
  EXPECT_EQ(plan->distinct_rows.size(), 513U);
  EXPECT_EQ(plan->reads.size(), 35U);
  EXPECT_EQ(plan->landing_bytes, 2240512U);
  EXPECT_LE(plan->landing_bytes, cap);
  CheckReads(*plan, table, kPleMaxRead);
}

TEST(PleRowsTest, BlockCacheHitEliminatesReadsAndMatchesUncachedBytes) {
  const PleTable table = Table();
  const auto file = Pattern(table.file_bytes);
  constexpr std::uint64_t kLandingCap = PleLandingBound(64, 90);
  constexpr std::uint64_t kCacheBytes = 256ULL << 10U;  // 64 blocks = 16 sets x 4 ways
  std::vector<std::byte> buf(kLandingCap + kCacheBytes);

  PleBlockCache cache;
  cache.Init(buf.data() + kLandingCap, kLandingCap, kCacheBytes);
  ASSERT_TRUE(cache.enabled());
  EXPECT_EQ(cache.capacity_bytes(), kCacheBytes);

  const std::vector<std::int32_t> lookups = {0, 1, 2, 500, 1000, 5000, 20000, 500};
  // Step 1: cold cache -> misses and populates cache.
  const auto step1 =
      RunCachedStepAndVerify(cache, table, file, lookups, buf.data(), 0, kLandingCap);
  EXPECT_EQ(step1.cache_hits, 0U);
  EXPECT_EQ(step1.cache_misses, 7U);
  EXPECT_FALSE(step1.reads.empty());

  // Step 2: identical lookups -> 100% cache hit, zero PleReads, all sources point into cache!
  const auto step2 =
      RunCachedStepAndVerify(cache, table, file, lookups, buf.data(), 0, kLandingCap);
  EXPECT_EQ(step2.cache_hits, 7U);
  EXPECT_EQ(step2.cache_misses, 0U);
  EXPECT_TRUE(step2.reads.empty());
  EXPECT_EQ(step2.landing_bytes, 0U);
  for (const std::uint64_t src : step2.sources) {
    // Every single-block hit points directly into the cache region [kLandingCap, ...).
    EXPECT_GE(src, kLandingCap);
    EXPECT_LT(src, kLandingCap + kCacheBytes);
  }
}

TEST(PleRowsTest, BlockCacheHandlesMultiBlockAndWideRows) {
  // Part 1: 90-byte rows that specifically cross a 4-KiB block boundary.
  {
    const PleTable table = Table();
    const auto file = Pattern(table.file_bytes);
    std::vector<std::int32_t> crossing_rows;
    for (std::uint64_t r = 0; r < table.rows && crossing_rows.size() < 8; ++r) {
      const std::uint64_t start = table.file_offset + (r * table.row_bytes);
      if (start / kPleBlock != (start + table.row_bytes - 1) / kPleBlock) {
        crossing_rows.push_back(static_cast<std::int32_t>(r));
      }
    }
    ASSERT_EQ(crossing_rows.size(), 8U);

    const std::uint64_t landing_cap = PleLandingBound(crossing_rows.size(), 90);
    constexpr std::uint64_t kCacheBytes = 256ULL << 10U;
    std::vector<std::byte> buf(landing_cap + kCacheBytes);
    PleBlockCache cache;
    cache.Init(buf.data() + landing_cap, landing_cap, kCacheBytes);

    // First step: misses, reads 2 blocks per crossing row and caches both blocks.
    const auto step1 =
        RunCachedStepAndVerify(cache, table, file, crossing_rows, buf.data(), 0, landing_cap);
    EXPECT_EQ(step1.cache_hits, 0U);
    EXPECT_EQ(step1.cache_misses, crossing_rows.size());
    EXPECT_FALSE(step1.reads.empty());

    // Second step: all crossing rows hit via multi-block assembly -> ZERO disk reads!
    const auto step2 =
        RunCachedStepAndVerify(cache, table, file, crossing_rows, buf.data(), 0, landing_cap);
    EXPECT_EQ(step2.cache_hits, crossing_rows.size());
    EXPECT_EQ(step2.cache_misses, 0U);
    EXPECT_TRUE(step2.reads.empty());
    EXPECT_EQ(step2.assembled_hits.size(), crossing_rows.size());
  }

  // Part 2: Wide rows (> 4 KiB, e.g. Gemma 4 E4B 11,424-byte Q8_0 rows spanning 3-4 blocks).
  {
    constexpr std::uint64_t kWideRow = 11424;
    const PleTable wide{.fd = -1,
                        .file_offset = (4096 * 3) + 100,
                        .rows = 64,
                        .row_bytes = kWideRow,
                        .chunk_file_offset = 4096 * 3,
                        .file_bytes = (4096 * 3) + 100 + (64 * kWideRow) + 4096};
    const auto file = Pattern(wide.file_bytes);
    const std::vector<std::int32_t> lookups = {0, 5, 17, 63};
    const std::uint64_t landing_cap = PleLandingBound(lookups.size(), kWideRow);
    constexpr std::uint64_t kCacheBytes = 512ULL << 10U;
    std::vector<std::byte> buf(landing_cap + kCacheBytes);
    PleBlockCache cache;
    cache.Init(buf.data() + landing_cap, landing_cap, kCacheBytes);

    const auto step1 =
        RunCachedStepAndVerify(cache, wide, file, lookups, buf.data(), 0, landing_cap);
    EXPECT_EQ(step1.cache_misses, lookups.size());
    EXPECT_FALSE(step1.reads.empty());

    const auto step2 =
        RunCachedStepAndVerify(cache, wide, file, lookups, buf.data(), 0, landing_cap);
    EXPECT_EQ(step2.cache_hits, lookups.size());
    EXPECT_EQ(step2.cache_misses, 0U);
    EXPECT_TRUE(step2.reads.empty());
    EXPECT_EQ(step2.assembled_hits.size(), lookups.size());
  }
}

TEST(PleRowsTest, BlockCacheSameStepSetConflictNeverCorruptsInFlightReads) {
  const PleTable table = Table();
  const auto file = Pattern(table.file_bytes);
  // Single-set cache (1 set x 4 ways = 16 KiB): EVERY block hashes to set 0!
  constexpr std::uint64_t kCacheBytes = PleBlockCache::kWays * kPleBlock;
  const std::uint64_t landing_cap = PleLandingBound(32, 90);
  std::vector<std::byte> buf(landing_cap + kCacheBytes);
  PleBlockCache cache;
  cache.Init(buf.data() + landing_cap, landing_cap, kCacheBytes);
  ASSERT_EQ(cache.num_sets(), 1U);
  ASSERT_EQ(cache.num_blocks(), PleBlockCache::kWays);

  // Pick 12 rows in 12 distinct single-block 4-KiB blocks (all map to set 0).
  std::vector<std::int32_t> rows;
  for (std::uint64_t b = 0; b < 12; ++b) {
    const auto r = static_cast<std::int32_t>((b * 2 * kPleBlock) / 90) + 1;
    const std::uint64_t start = table.file_offset + (static_cast<std::uint64_t>(r) * 90);
    ASSERT_EQ(start / kPleBlock, (start + 89) / kPleBlock);
    rows.push_back(r);
  }

  // Step 1: Warm all 4 ways of set 0 with rows[0..3].
  const std::vector<std::int32_t> warm(rows.begin(), rows.begin() + 4);
  const auto s1 = RunCachedStepAndVerify(cache, table, file, warm, buf.data(), 0, landing_cap);
  EXPECT_EQ(s1.cache_misses, 4U);

  // Step 2: Request all 4 cached rows[0..3] (hits!) PLUS 8 uncached rows[4..11] (misses!)
  // in the SAME step, all mapping to set 0. CommitStep must NEVER overwrite ways 0..3
  // because step 2's sources[0..3] point into cache ways 0..3!
  const auto s2 = RunCachedStepAndVerify(cache, table, file, rows, buf.data(), 0, landing_cap);
  EXPECT_EQ(s2.cache_hits, 4U);
  EXPECT_EQ(s2.cache_misses, 8U);
  EXPECT_GE(cache.total_skipped_pinned(), 8U);

  // Step 3: Request 2 cached rows[0..1] + 6 uncached rows[4..9] in set 0.
  // Ways holding rows[0..1] stay pinned; the other 2 ways accept 2 misses; remaining 4 skip.
  const std::vector<std::int32_t> mix = {rows[0], rows[1], rows[4], rows[5],
                                         rows[6], rows[7], rows[8], rows[9]};
  const auto s3 = RunCachedStepAndVerify(cache, table, file, mix, buf.data(), 0, landing_cap);
  EXPECT_EQ(s3.cache_hits, 2U);
  EXPECT_EQ(s3.cache_misses, 6U);

  // Step 4: Request 8 misses in set 0 with 0 hits -> 4 fill the set, 4 skip, all 8 read cleanly.
  const std::vector<std::int32_t> all_miss(rows.begin() + 4, rows.end());
  const auto s4 = RunCachedStepAndVerify(cache, table, file, all_miss, buf.data(), 0, landing_cap);
  EXPECT_EQ(s4.sources.size(), 8U);
}

TEST(PleRowsTest, BlockCacheEvictionLruAndWarmFromLandingAcrossThousandsOfLookups) {
  const PleTable table = Table();
  const auto file = Pattern(table.file_bytes);
  // Small cache: 8 sets x 4 ways = 32 blocks (128 KiB) to force heavy LRU eviction.
  constexpr std::uint64_t kCacheBytes = 8 * PleBlockCache::kWays * kPleBlock;
  constexpr std::size_t kMaxStepLookups = 64;
  const std::uint64_t landing_cap = PleLandingBound(kMaxStepLookups, 90);
  std::vector<std::byte> buf(landing_cap + kCacheBytes);
  PleBlockCache cache;
  cache.Init(buf.data() + landing_cap, landing_cap, kCacheBytes);

  // First test WarmFromLanding (matched prefetch path).
  const std::vector<std::int32_t> prefetched = {10, 100, 200, 300};
  const auto prefetch_plan = PlanPleRows(table, prefetched, landing_cap, prefetched.size());
  ASSERT_TRUE(prefetch_plan.has_value());
  for (const auto& read : prefetch_plan->reads) {
    std::memcpy(buf.data() + read.landing, file.data() + read.file_offset, read.length);
  }
  cache.WarmFromLanding(prefetch_plan->reads, buf.data());
  const auto after_warm =
      RunCachedStepAndVerify(cache, table, file, prefetched, buf.data(), 0, landing_cap);
  EXPECT_EQ(after_warm.cache_hits, prefetched.size());
  EXPECT_TRUE(after_warm.reads.empty());

  // Now run 200 steps x 16 lookups (3,200 lookups) with a hot working set + cold tail
  // to stress LRU replacement, multi-block rows, and eviction accounting.
  std::mt19937 rng(2026);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::uniform_int_distribution<std::int32_t> hot(0, 600);  // ~13 blocks, fits in 32-block cache
  std::uniform_int_distribution<std::int32_t> cold(0, static_cast<std::int32_t>(table.rows) - 1);
  std::uniform_int_distribution<int> pct(0, 99);

  for (int step_idx = 0; step_idx < 200; ++step_idx) {
    std::vector<std::int32_t> lookups(16);
    for (std::int32_t& l : lookups) {
      l = (pct(rng) < 75) ? hot(rng) : cold(rng);
    }
    (void)RunCachedStepAndVerify(cache, table, file, lookups, buf.data(), 0, landing_cap);
  }
  EXPECT_GT(cache.total_hits(), 1000U);
  EXPECT_GT(cache.total_evictions(), 100U);
  EXPECT_GT(cache.total_insertions(), 100U);
}

class BatchCountingStorage final : public llmp::providers::Storage {
 public:
  explicit BatchCountingStorage(std::size_t depth) : inner_(depth, kPleBlock) {}

  int AddFile(std::vector<std::byte> contents) { return inner_.AddFile(std::move(contents)); }
  std::size_t batch_calls() const noexcept { return batch_calls_; }
  std::size_t max_batch_size() const noexcept { return max_batch_size_; }

  std::size_t depth() const override { return inner_.depth(); }
  std::size_t in_flight() const override { return inner_.in_flight(); }
  llmp::providers::Submission Submit(const llmp::providers::IoRequest& request) override {
    return inner_.Submit(request);
  }
  std::size_t SubmitBatch(std::span<const llmp::providers::IoRequest> requests,
                          std::span<llmp::providers::Submission> out) override {
    ++batch_calls_;
    max_batch_size_ = std::max(max_batch_size_, requests.size());
    return inner_.SubmitBatch(requests, out);
  }
  llmp::providers::Submission Cancel(std::uint64_t token) override { return inner_.Cancel(token); }
  std::size_t Harvest(std::span<llmp::providers::IoCompletion> out, bool wait) override {
    return inner_.Harvest(out, wait);
  }
  void Wake() override { inner_.Wake(); }

 private:
  llmp::providers::fake::FakeStorage inner_;
  std::size_t batch_calls_ = 0;
  std::size_t max_batch_size_ = 0;
};

TEST(PleRowsTest, ReadAheadSubmits192ColdReadsInOneBatchAtDepth256) {
  // 600 blocks so 192 lookups spaced 3 blocks apart produce 192 non-adjacent 4-KiB reads.
  constexpr std::uint64_t kRowBytes = 90;
  constexpr std::uint64_t kFileBytes = std::uint64_t{600} * kPleBlock;
  const PleTable table{.fd = -1,
                       .file_offset = 0,
                       .rows = kFileBytes / kRowBytes,
                       .row_bytes = kRowBytes,
                       .chunk_file_offset = 0,
                       .file_bytes = kFileBytes};
  const auto file = Pattern(kFileBytes);

  std::vector<std::int32_t> lookups;
  lookups.reserve(192);
  // Pick 192 rows spaced 3 blocks apart, each strictly inside a single 4-KiB block.
  for (std::uint64_t i = 0; i < 192; ++i) {
    const std::uint64_t target_byte = (i * 3 * kPleBlock) + 180;
    lookups.push_back(static_cast<std::int32_t>(target_byte / kRowBytes));
  }
  const std::uint64_t landing_cap = PleLandingBound(lookups.size(), kRowBytes);
  const auto plan = PlanPleRows(table, lookups, landing_cap, lookups.size());
  ASSERT_TRUE(plan.has_value());
  ASSERT_EQ(plan->reads.size(), 192U);

  // Depth 256: all 192 reads submit in ONE SubmitBatch call.
  {
    BatchCountingStorage storage(256);
    const int fd = storage.AddFile(file);
    std::unique_ptr<std::byte, decltype(&std::free)> landing(
        static_cast<std::byte*>(std::aligned_alloc(kPleBlock, landing_cap)), &std::free);
    ASSERT_NE(landing, nullptr);
    PleRowReadAhead ahead;
    ahead.Reserve(192);
    ahead.Begin(storage, fd, *plan, landing.get());
    EXPECT_EQ(storage.batch_calls(), 1U);
    EXPECT_EQ(storage.max_batch_size(), 192U);
    const auto waited = ahead.Wait();
    ASSERT_TRUE(waited.has_value()) << waited.error();
    EXPECT_EQ(storage.in_flight(), 0U);
    for (std::size_t i = 0; i < plan->distinct_rows.size(); ++i) {
      const std::uint64_t expected_off =
          static_cast<std::uint64_t>(plan->distinct_rows[i]) * kRowBytes;
      EXPECT_EQ(
          std::memcmp(landing.get() + plan->sources[i], file.data() + expected_off, kRowBytes), 0);
    }
  }

  // Depth 64: 192 reads submit in 3 waves of 64.
  {
    BatchCountingStorage storage(64);
    const int fd = storage.AddFile(file);
    std::unique_ptr<std::byte, decltype(&std::free)> landing(
        static_cast<std::byte*>(std::aligned_alloc(kPleBlock, landing_cap)), &std::free);
    ASSERT_NE(landing, nullptr);
    PleRowReadAhead ahead;
    ahead.Reserve(192);
    ahead.Begin(storage, fd, *plan, landing.get());
    const auto waited = ahead.Wait();
    ASSERT_TRUE(waited.has_value()) << waited.error();
    EXPECT_EQ(storage.batch_calls(), 3U);
    EXPECT_EQ(storage.max_batch_size(), 64U);
    EXPECT_EQ(storage.in_flight(), 0U);
  }
}

TEST(PleRowsTest, ReadAheadPumpTracksSuccessSeparatelyFromCompletion) {
  using llmp::providers::Submission;
  using llmp::providers::fake::FakeStorage;
  PleTable table = Table();
  const auto file = Pattern(table.file_bytes);
  const std::vector<std::int32_t> lookups = {0, 1000, 2000};
  const auto plan =
      PlanPleRows(table, lookups, PleLandingBound(lookups.size(), 90), lookups.size());
  ASSERT_TRUE(plan.has_value()) << plan.error();

  auto run_pump = [&](const std::vector<FakeStorage::Script>& scripts) {
    FakeStorage storage(4, static_cast<std::uint32_t>(kPleBlock));
    const int fd = storage.AddFile(file);
    for (const FakeStorage::Script& s : scripts) storage.ScriptNext(s);
    std::vector<std::byte> landing(plan->landing_bytes + kPleBlock);
    const auto at = reinterpret_cast<std::uintptr_t>(landing.data());
    std::byte* aligned = landing.data() + ((kPleBlock - (at % kPleBlock)) % kPleBlock);
    PleRowReadAhead ahead;
    ahead.Begin(storage, fd, *plan, aligned);
    while (!ahead.Pump()) {
    }
    EXPECT_FALSE(ahead.active());
    EXPECT_EQ(storage.in_flight(), 0U);
    return std::pair{ahead.succeeded(), ahead.Wait(std::chrono::milliseconds{0}).has_value()};
  };

  const FakeStorage::Script ok{.submission = Submission::kAccepted, .result = std::nullopt};
  const FakeStorage::Script short_read{.submission = Submission::kAccepted, .result = 100};
  const FakeStorage::Script io_err{.submission = Submission::kAccepted, .result = -EIO};

  const auto [ok_succ, ok_wait] = run_pump({ok, ok, ok});
  EXPECT_TRUE(ok_succ);
  EXPECT_TRUE(ok_wait);

  // Short read: Pump returns true (done), but succeeded() must be false!
  const auto [short_succ, short_wait] = run_pump({ok, short_read, ok});
  EXPECT_FALSE(short_succ);
  EXPECT_FALSE(short_wait);

  // I/O error: Pump returns true (done), but succeeded() must be false!
  const auto [err_succ, err_wait] = run_pump({ok, io_err, ok});
  EXPECT_FALSE(err_succ);
  EXPECT_FALSE(err_wait);
}

TEST(PleRowsTest, AllocatePleBlockCacheBytesRedistributesPowerOfTwoRemainder) {
  using llmp::engine::AllocatePleBlockCacheBytes;
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;

  // 3-part MLX table (80:10:10 bytes/row) under 4 GiB pool:
  // Proportional bit_floor gives [2048, 256, 256] MiB (1536 MiB wasted);
  // redistribution upgrades the two small-stride parts to [2048, 1024, 1024] MiB.
  const std::array<std::uint64_t, 3> mlx_parts = {24ULL * kGiB, 3ULL * kGiB, 3ULL * kGiB};
  const auto alloc = AllocatePleBlockCacheBytes(mlx_parts, 4ULL * kGiB);
  ASSERT_EQ(alloc.size(), 3U);
  EXPECT_EQ(alloc[0], 2048ULL * kMiB);
  EXPECT_EQ(alloc[1], 1024ULL * kMiB);
  EXPECT_EQ(alloc[2], 1024ULL * kMiB);

  // Small table is never allocated more than its own floored table size.
  const std::array<std::uint64_t, 2> small_and_big = {24ULL * kGiB, 2ULL * kMiB};
  const auto capped = AllocatePleBlockCacheBytes(small_and_big, 4ULL * kGiB);
  ASSERT_EQ(capped.size(), 2U);
  EXPECT_EQ(capped[0], 2048ULL * kMiB);
  EXPECT_EQ(capped[1], 2ULL * kMiB);

  // Zero or tiny pool returns all zeros.
  const auto empty = AllocatePleBlockCacheBytes(mlx_parts, 0);
  EXPECT_EQ(empty, (std::vector<std::uint64_t>{0, 0, 0}));
}

TEST(PleRowsTest, PlanPleDistinctRadixSortMatchesLargeMultiPartPlan) {
  using llmp::engine::PlanPleDistinct;
  using llmp::engine::PlanPleRowsFromDistinct;
  constexpr std::uint64_t kRows = 300000000ULL;
  PleTable table_a{.fd = -1,
                   .file_offset = kPleBlock,
                   .rows = kRows,
                   .row_bytes = 80,
                   .chunk_file_offset = 0,
                   .file_bytes = kPleBlock + (kRows * 80) + kPleBlock};
  PleTable table_b{.fd = -1,
                   .file_offset = kPleBlock,
                   .rows = kRows,
                   .row_bytes = 10,
                   .chunk_file_offset = 0,
                   .file_bytes = kPleBlock + (kRows * 10) + kPleBlock};

  // Exercise the >= 1024 3-pass 11-bit LSD radix sort with duplicates and 29-bit IDs.
  std::vector<std::int32_t> lookups;
  lookups.reserve(4096);
  std::uint32_t state = 0x12345678U;
  for (std::size_t i = 0; i < 4096; ++i) {
    state = (state * 1664525U) + 1013904223U;
    const std::int32_t id = (i % 7 == 0 && !lookups.empty())
                                ? lookups[i / 2]
                                : static_cast<std::int32_t>(state % static_cast<std::uint32_t>(kRows));
    lookups.push_back(id);
  }

  const auto distinct = PlanPleDistinct(lookups, kRows, lookups.size());
  ASSERT_TRUE(distinct.has_value()) << distinct.error();
  ASSERT_TRUE(std::ranges::is_sorted(distinct->distinct_rows));
  for (std::size_t i = 1; i < distinct->distinct_rows.size(); ++i) {
    EXPECT_LT(distinct->distinct_rows[i - 1], distinct->distinct_rows[i]);
  }
  for (std::size_t i = 0; i < lookups.size(); ++i) {
    EXPECT_EQ(distinct->distinct_rows[static_cast<std::size_t>(distinct->slots[i])], lookups[i]);
  }

  const std::uint64_t cap_a = PleLandingBound(lookups.size(), table_a.row_bytes);
  const std::uint64_t cap_b = PleLandingBound(lookups.size(), table_b.row_bytes);
  const auto plan_a = PlanPleRowsFromDistinct(table_a, *distinct, cap_a, lookups.size());
  const auto plan_b = PlanPleRowsFromDistinct(table_b, *distinct, cap_b, lookups.size());
  ASSERT_TRUE(plan_a.has_value()) << plan_a.error();
  ASSERT_TRUE(plan_b.has_value()) << plan_b.error();
  EXPECT_EQ(plan_a->slots, plan_b->slots);
  EXPECT_EQ(plan_a->distinct_rows, plan_b->distinct_rows);
  EXPECT_EQ(*plan_a, *PlanPleRows(table_a, lookups, cap_a, lookups.size()));
}

TEST(PleRowsTest, BlockCacheSplitAssembleHitsAndDeferredInsertStepReads) {
  PleTable table = Table();
  const auto file = Pattern(table.file_bytes);
  constexpr std::uint64_t kCacheBytes = 8 * PleBlockCache::kWays * kPleBlock;
  constexpr std::uint64_t kLandingCap = 64 * kPleBlock;
  std::vector<std::byte> buf(kLandingCap + kCacheBytes + kPleBlock);
  const auto at = reinterpret_cast<std::uintptr_t>(buf.data());
  std::byte* base = buf.data() + ((kPleBlock - (at % kPleBlock)) % kPleBlock);

  PleBlockCache cache;
  cache.Init(base + kLandingCap, kLandingCap, kCacheBytes);

  // Step 1: cold misses, AssembleHits (no-op) then deferred InsertStepReads.
  const std::vector<std::int32_t> step1_rows = {0, 45, 91, 136, 200};  // includes boundary-crossers
  const auto plan1 = PlanPleRows(table, step1_rows, kLandingCap, step1_rows.size());
  ASSERT_TRUE(plan1.has_value()) << plan1.error();
  PleBlockCache::StepPlan resolved1;
  ASSERT_TRUE(cache.ResolvePlan(table, *plan1, 0, kLandingCap, resolved1).has_value());
  for (const auto& r : resolved1.reads) {
    std::memcpy(base + r.landing, file.data() + r.file_offset, r.length);
  }
  cache.AssembleHits(resolved1, base);
  // Verify sources are readable BEFORE InsertStepReads runs!
  for (std::size_t i = 0; i < plan1->distinct_rows.size(); ++i) {
    const std::uint64_t file_off =
        table.file_offset + (static_cast<std::uint64_t>(plan1->distinct_rows[i]) * table.row_bytes);
    EXPECT_EQ(std::memcmp(base + resolved1.sources[i], file.data() + file_off, table.row_bytes), 0);
  }
  // Now run InsertStepReads (as meanwhile would during GPU execution) and verify again.
  cache.InsertStepReads(resolved1, base);
  EXPECT_GT(cache.total_insertions(), 0U);

  // Step 2: mix of cached hits (including assembled multi-block) and new misses.
  const std::vector<std::int32_t> step2_rows = {0, 45, 91, 300, 400};
  const auto plan2 = PlanPleRows(table, step2_rows, kLandingCap, step2_rows.size());
  ASSERT_TRUE(plan2.has_value()) << plan2.error();
  PleBlockCache::StepPlan resolved2;
  ASSERT_TRUE(cache.ResolvePlan(table, *plan2, 0, kLandingCap, resolved2).has_value());
  EXPECT_EQ(resolved2.cache_hits, 3U);
  EXPECT_EQ(resolved2.cache_misses, 2U);
  for (const auto& r : resolved2.reads) {
    std::memcpy(base + r.landing, file.data() + r.file_offset, r.length);
  }
  cache.AssembleHits(resolved2, base);
  // Every hit (including assembled multi-block hit) and miss must match BEFORE InsertStepReads.
  for (std::size_t i = 0; i < plan2->distinct_rows.size(); ++i) {
    const std::uint64_t file_off =
        table.file_offset + (static_cast<std::uint64_t>(plan2->distinct_rows[i]) * table.row_bytes);
    EXPECT_EQ(std::memcmp(base + resolved2.sources[i], file.data() + file_off, table.row_bytes), 0);
  }
  cache.InsertStepReads(resolved2, base);
  // Pinned hit ways must STILL match after InsertStepReads!
  for (std::size_t i = 0; i < plan2->distinct_rows.size(); ++i) {
    const std::uint64_t file_off =
        table.file_offset + (static_cast<std::uint64_t>(plan2->distinct_rows[i]) * table.row_bytes);
    EXPECT_EQ(std::memcmp(base + resolved2.sources[i], file.data() + file_off, table.row_bytes), 0);
  }
}

TEST(PleRowsTest, ReadAheadWaitAllDrainsMultipleTablesConcurrently) {
  using llmp::providers::fake::FakeStorage;
  PleTable table = Table();
  const auto file = Pattern(table.file_bytes);
  const std::vector<std::int32_t> lookups_a = {0, 500, 1000, 1500, 2000};
  const std::vector<std::int32_t> lookups_b = {10, 600, 1100, 1600, 2100};
  const auto plan_a =
      PlanPleRows(table, lookups_a, PleLandingBound(lookups_a.size(), 90), lookups_a.size());
  const auto plan_b =
      PlanPleRows(table, lookups_b, PleLandingBound(lookups_b.size(), 90), lookups_b.size());
  ASSERT_TRUE(plan_a.has_value());
  ASSERT_TRUE(plan_b.has_value());

  FakeStorage storage_a(2, static_cast<std::uint32_t>(kPleBlock));
  FakeStorage storage_b(2, static_cast<std::uint32_t>(kPleBlock));
  const int fd_a = storage_a.AddFile(file);
  const int fd_b = storage_b.AddFile(file);

  std::vector<std::byte> land_a(plan_a->landing_bytes + kPleBlock);
  std::vector<std::byte> land_b(plan_b->landing_bytes + kPleBlock);
  std::byte* aligned_a =
      land_a.data() + ((kPleBlock - (reinterpret_cast<std::uintptr_t>(land_a.data()) % kPleBlock)) % kPleBlock);
  std::byte* aligned_b =
      land_b.data() + ((kPleBlock - (reinterpret_cast<std::uintptr_t>(land_b.data()) % kPleBlock)) % kPleBlock);

  PleRowReadAhead ahead_a;
  PleRowReadAhead ahead_b;
  ahead_a.Begin(storage_a, fd_a, *plan_a, aligned_a);
  ahead_b.Begin(storage_b, fd_b, *plan_b, aligned_b);

  std::array<PleRowReadAhead*, 2> readers = {&ahead_a, &ahead_b};
  const auto waited = PleRowReadAhead::WaitAll(readers);
  ASSERT_TRUE(waited.has_value()) << waited.error();
  EXPECT_FALSE(ahead_a.active());
  EXPECT_FALSE(ahead_b.active());
  EXPECT_TRUE(ahead_a.succeeded());
  EXPECT_TRUE(ahead_b.succeeded());
  EXPECT_EQ(storage_a.in_flight(), 0U);
  EXPECT_EQ(storage_b.in_flight(), 0U);
}
