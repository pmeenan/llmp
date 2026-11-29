// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Qwen3.8's n-gram (PLE) table paged by rows on demand (D-035; M3's swap
// path, docs/experiments/fast-swap/swap.md): the table (28.8 GB of 90-byte
// rows) is never resident; before each chunk's job the rows its tokens'
// n-gram hash names are read from the artifact, and the job gathers them
// on the GPU into the chunk's row slots, which the graph's row lookup then
// reads in place of the table.
//
// - Granularity: sub-chunk direct reads. Each distinct row's 90 bytes are
//   covered by the 4 KiB blocks around them (one block, or two where the
//   row crosses a block boundary); blocks of rows that touch or overlap
//   are read together, up to `max_read` bytes a read (a read split at that
//   limit starts at its row's first block, which may repeat the last block
//   of the read before: a row lies within one read). The artifact format's reads
//   are whole 2 MiB chunks (docs/artifact-format.md); these reads are
//   smaller, inside one chunk's stored range or across two consecutive
//   chunks of the same shard, and read nothing the chunk does not store.
//   A whole-chunk policy's bytes are counted beside them (`extents`), the
//   evidence D-035 asks for a smaller-read path.
// - Validity and accounting: the rows are the chunk's alone. The landing
//   (pinned host memory, cataloged staging) and the row slots (device
//   memory, cataloged) are fixed-size and charged whole; nothing persists
//   from one chunk to the next, so no row has a residency of its own to
//   track or evict.
// - No CPU payload copy: the reads land by direct I/O and a kernel copies
//   each row into its slot (D-081's GPU copy, by an SM kernel here).

#ifndef LLMP_ENGINE_PLE_ROWS_H_
#define LLMP_ENGINE_PLE_ROWS_H_

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llmp::providers {
class Storage;
}

namespace llmp::engine {

// Where the table is: `rows` rows of `row_bytes` from `file_offset` in one
// shard, stored contiguously; `chunk_file_offset` is where the table's
// group (its first 2 MiB chunk) starts in that shard, for counting whole
// chunks.
struct PleTable {
  int fd = -1;
  std::uint64_t file_offset = 0;
  std::uint64_t rows = 0;
  std::uint64_t row_bytes = 0;
  std::uint64_t chunk_file_offset = 0;
  std::uint64_t file_bytes = 0;  // the end of the group's stored range: no read passes it
};

// One direct read: a 4 KiB-aligned range of the table's shard into the
// landing at `landing` (4 KiB-aligned).
struct PleRead {
  std::uint64_t file_offset = 0;
  std::uint64_t length = 0;
  std::uint64_t landing = 0;
  bool operator==(const PleRead&) const = default;
};

struct PleRowPlan {
  // For each lookup (the chunk's ple_rows, in order), its row slot.
  std::vector<std::int32_t> slots;
  // For each slot, where its row starts in the landing.
  std::vector<std::uint64_t> sources;
  std::vector<PleRead> reads;
  std::uint64_t landing_bytes = 0;  // the reads' total
  std::uint64_t useful_bytes = 0;   // distinct rows x row bytes
  std::uint64_t extents = 0;        // distinct 2 MiB chunks the rows touch
  bool operator==(const PleRowPlan&) const = default;
};

inline constexpr std::uint64_t kPleBlock = 4096;
inline constexpr std::uint64_t kPleMaxRead = std::uint64_t{64} << 10U;

// Plans a chunk's rows. Refused if a row is outside the table, the table's
// placement is not 4 KiB-aligned where it must be, or the reads need more
// than `landing_capacity` bytes or more than `max_slots` slots.
std::expected<PleRowPlan, std::string> PlanPleRows(const PleTable& table,
                                                   std::span<const std::int32_t> rows,
                                                   std::uint64_t landing_capacity,
                                                   std::uint64_t max_slots,
                                                   std::uint64_t max_read = kPleMaxRead);

// Declared caller-paid planning capacities follow the actual lookup count.
// PlanPleRows reserves these exact maxima once (distinct IDs, read index,
// slots, sources and reads); no per-step arbitrary descriptor limit.
inline constexpr std::uint64_t kPleRetainedBytesPerLookup =
    sizeof(std::int32_t) + sizeof(std::uint64_t) + sizeof(PleRead);
inline constexpr std::uint64_t kPleScratchBytesPerLookup =
    sizeof(std::int32_t) + sizeof(std::size_t);

// The 4 KiB blocks a row of `row_bytes` can touch, wherever it starts: two
// for a row of at most one block (Qwen3.8's 90-byte rows), more for a wider
// one (Gemma 4 E4B's per-layer rows, 11,424 bytes in Q8_0: four).
constexpr std::uint64_t PleRowBlocks(std::uint64_t row_bytes) {
  return row_bytes <= 1 ? 2 : (row_bytes + (2 * kPleBlock) - 2) / kPleBlock;
}

// The most landing bytes a chunk of `lookups` lookups of rows of
// `row_bytes` can need: each distinct row's blocks (merged reads never need
// more than their rows' spans).
constexpr std::uint64_t PleLandingBound(std::uint64_t lookups, std::uint64_t row_bytes) {
  return lookups * PleRowBlocks(row_bytes) * kPleBlock;
}

// Whether paging a table by rows holds less than the table itself: its
// reads need the pinned landing for `lookups` lookups and device slots of
// `slot_row_bytes` each. A table no larger than that (DeepSeek V4's
// hash-routing tables, 3 MB against a 4,096-row chunk's 32 MiB landing)
// is better resident like any weight: paging it saves no memory and puts
// a synchronous read before every step that names its rows.
constexpr bool RowPagingPays(std::uint64_t table_bytes, std::uint64_t lookups,
                             std::uint64_t slot_row_bytes) {
  std::uint64_t slots = 0;
  std::uint64_t cost = 0;
  if (__builtin_mul_overflow(lookups, PleRowBlocks(slot_row_bytes) * kPleBlock, &cost) ||
      __builtin_mul_overflow(lookups, slot_row_bytes, &slots) ||
      __builtin_add_overflow(cost, slots, &cost))
    return false;  // more than any table could hold
  return table_bytes > cost;
}

// Whether keeping an artifact's row-addressable table resident in cataloged
// evictable VMM fits comfortably in the node's memory budget (up to 2/3 of
// node_budget, leaving >= 1/3 for KV/activations/workspace).
constexpr bool RowTableFitsResident(std::uint64_t owner_bytes, std::uint64_t node_budget) {
  if (node_budget == 0) return false;
  const std::uint64_t cap = ((node_budget / 3U) * 2U) + (((node_budget % 3U) * 2U) / 3U);
  return owner_bytes <= cap;
}

// How long ReadPleRows waits for reads that make no progress.
inline constexpr std::chrono::milliseconds kPleStall{30000};

// Cross-chunk row and 4 KiB block reuse measurement (docs/plan.md lines 1327-1348).
struct PleRowReuseReport {
  std::size_t chunk_count = 0;
  std::size_t total_lookups = 0;
  std::size_t sum_within_chunk_distinct_rows = 0;
  std::size_t global_distinct_rows = 0;
  std::size_t cross_chunk_repeated_rows =
      0;  // sum_within_chunk_distinct_rows - global_distinct_rows
  std::uint64_t sum_within_chunk_landing_bytes = 0;
  std::uint64_t global_distinct_block_bytes = 0;
  std::uint64_t cross_chunk_repeated_block_bytes = 0;
};

// Measures row and 4 KiB block reuse across multi-chunk sequences.
// For each chunk, plans rows against `table` and tracks within-chunk vs global
// distinct rows and 4 KiB blocks.
std::expected<PleRowReuseReport, std::string> MeasurePleRowReuse(
    const PleTable& table, std::span<const std::span<const std::int32_t>> chunks,
    std::uint64_t max_read = kPleMaxRead);

std::expected<PleRowReuseReport, std::string> MeasurePleRowReuse(
    const PleTable& table, std::span<const std::vector<std::int32_t>> chunks,
    std::uint64_t max_read = kPleMaxRead);

// Two-phase host-keyed read-ahead for n-gram rows: permits issuing direct
// reads ahead of the consuming layer or overlapping the previous chunk's GPU
// execution (docs/plan.md lines 1327-1348, deepinfer-assessment.md §4).
//
// Completion-aware lifetime: reads that stall stay in flight past the step
// that planned them, and the read-ahead (with its ring and landing) outlives
// that step's plan. So it keeps its own copy of the plan's reads, the
// descriptors every later submission and completion check uses, and never
// refers to the caller's plan after Begin returns.
class PleRowReadAhead {
 public:
  PleRowReadAhead() = default;

  // Reserves room for `reads` reads, so a Begin of no more never allocates.
  void Reserve(std::size_t reads) { reads_.reserve(reads); }

  // Starts asynchronous direct reads for `plan` into `landing` on `storage`,
  // submitting up to `storage.depth()` initial reads immediately. The plan's
  // reads are copied: `plan` may go once Begin returns, reads in flight or
  // not.
  void Begin(providers::Storage& storage, int fd, const PleRowPlan& plan, std::byte* landing);

  // Non-blocking progress pump: harvests any ready completions and submits
  // additional queued reads while ring depth allows. Returns true when all
  // reads have completed and been harvested.
  bool Pump();

  // Polls until all reads in `plan` complete (or `stall` elapses without progress).
  // Preserves ReadPleRows's exact unproven-submission and drain invariants.
  std::expected<void, std::string> Wait(std::chrono::milliseconds stall = kPleStall);

  // Stops submitting any remaining queued reads and harvests ready completions.
  void Cancel();

  bool active() const noexcept { return active_; }
  std::size_t in_flight() const noexcept { return in_flight_; }

 private:
  providers::Storage* storage_ = nullptr;
  int fd_ = -1;
  std::vector<PleRead> reads_;  // Begin's plan's, owned (see above)
  std::byte* landing_ = nullptr;
  std::size_t next_ = 0;
  std::size_t in_flight_ = 0;
  bool active_ = false;
  std::string failure_;
  std::chrono::steady_clock::time_point progressed_;

  void SubmitQueued();
};

// Runs a plan's reads into `landing` on `storage` (the caller's own ring,
// never the storage lane's, with nothing else in flight on it), polling
// (never sleeping) until every one has completed, an unknown submission
// included (it is in flight, storage.h); refused on a short or failed read,
// after draining the rest. Refused without draining if reads make no
// progress for `stall`: they may still land, so the caller must neither
// reuse the landing nor destroy the ring until their completions have been
// harvested (and discarded: their tokens are this plan's).
std::expected<void, std::string> ReadPleRows(providers::Storage& storage, int fd,
                                             const PleRowPlan& plan, std::byte* landing,
                                             std::chrono::milliseconds stall = kPleStall);

// Cache-line aligned host-mapped mailbox header for device-keyed PLE row requests.
// Device writes request_seq, row_count, row_ids (in payload), memory barrier / flush.
// Host services request, writes distinct_count, slots, sources, ready_seq.
struct alignas(64) DeviceRowMailboxHeader {
  std::atomic<std::uint64_t> request_seq{0};
  std::atomic<std::uint64_t> ready_seq{0};
  std::uint32_t row_count = 0;
  std::uint32_t distinct_count = 0;
  std::int32_t status = 0;  // 0 = ok, < 0 = error

  DeviceRowMailboxHeader() = default;
  ~DeviceRowMailboxHeader() = default;
  DeviceRowMailboxHeader(const DeviceRowMailboxHeader&) = delete;
  DeviceRowMailboxHeader& operator=(const DeviceRowMailboxHeader&) = delete;
  DeviceRowMailboxHeader(DeviceRowMailboxHeader&&) = delete;
  DeviceRowMailboxHeader& operator=(DeviceRowMailboxHeader&&) = delete;
};

struct DeviceRowMailboxView {
  DeviceRowMailboxHeader* header = nullptr;
  std::int32_t* requested_rows = nullptr;  // capacity >= max_rows
  std::int32_t* slots_out = nullptr;       // capacity >= max_rows
  std::uint64_t* sources_out = nullptr;    // capacity >= max_rows
  std::uint32_t max_rows = 0;
};

// The job's gather is a kernel of its own (kernels/paging/paging.h,
// GatherPleRows).

}  // namespace llmp::engine

#endif  // LLMP_ENGINE_PLE_ROWS_H_
