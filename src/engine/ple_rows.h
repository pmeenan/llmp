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

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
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
  // Exact EOF byte length for unpadded external shards (0: exact `file_bytes`).
  // When > 0, partial final 4 KiB blocks are validated against `exact_file_bytes`
  // and zero-filled past EOF instead of failing as a short read.
  std::uint64_t exact_file_bytes = 0;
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
  // Sorted distinct row IDs, one per slot (`distinct_rows.size() == sources.size()`).
  std::vector<std::int32_t> distinct_rows;
  // For each slot, where its row starts in the landing.
  std::vector<std::uint64_t> sources;
  std::vector<PleRead> reads;
  std::uint64_t landing_bytes = 0;  // the reads' total
  std::uint64_t useful_bytes = 0;   // distinct rows x row bytes
  std::uint64_t extents = 0;        // distinct 2 MiB chunks the rows touch
  std::uint64_t exact_file_bytes = 0;
  bool operator==(const PleRowPlan&) const = default;
};

inline constexpr std::uint64_t kPleBlock = 4096;
inline constexpr std::uint64_t kPleMaxRead = std::uint64_t{64} << 10U;
inline constexpr std::uint64_t kPleDefaultCacheBytes = std::uint64_t{512} << 20U;  // 512 MiB
inline constexpr std::uint64_t kPleMinCachePoolBytes = std::uint64_t{64} << 20U;   // 64 MiB
inline constexpr std::uint64_t kPleMaxCachePoolBytes = std::uint64_t{4} << 30U;    // 4 GiB

struct PleDistinctRows {
  std::vector<std::int32_t> slots;
  std::vector<std::int32_t> distinct_rows;
  bool operator==(const PleDistinctRows&) const = default;
};

// Sorts and deduplicates `rows` into row-slot indices (`slots`) and sorted
// unique row IDs (`distinct_rows`), validating every ID is in `[0, table_rows)`
// and `distinct_rows.size() <= max_slots`. Shared across multi-part row tables
// (e.g. MLX codes+scales+biases) so sorting runs once per component.
std::expected<PleDistinctRows, std::string> PlanPleDistinct(std::span<const std::int32_t> rows,
                                                            std::uint64_t table_rows,
                                                            std::uint64_t max_slots);

// Plans a chunk's reads from pre-deduplicated `distinct` rows (from
// PlanPleDistinct) without re-sorting.
std::expected<PleRowPlan, std::string> PlanPleRowsFromDistinct(
    const PleTable& table, const PleDistinctRows& distinct, std::uint64_t landing_capacity,
    std::uint64_t max_slots, std::uint64_t max_read = kPleMaxRead);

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
    (2 * sizeof(std::int32_t)) + sizeof(std::uint64_t) + sizeof(PleRead);
inline constexpr std::uint64_t kPleScratchBytesPerLookup =
    (2 * sizeof(std::uint64_t)) + (2 * sizeof(std::int32_t));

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

// Default activation/workspace + fixed-catalog headroom fallback when an exact
// analytical headroom is not supplied.
inline constexpr std::uint64_t kRowTableWorkspaceHeadroom = std::uint64_t{8} << 30U;  // 8 GiB

// Overflow-safe analytical headroom for row-table VMM residency decisions:
// `fixed_catalog_bytes + setup_workspace_bound + working_set_plan_bytes +
// device_uncounted_margin`, saturating to UINT64_MAX on overflow.
constexpr std::uint64_t RowTableRequiredHeadroom(std::uint64_t fixed_catalog_bytes,
                                                 std::uint64_t setup_workspace_bound,
                                                 std::uint64_t working_set_plan_bytes,
                                                 std::uint64_t device_uncounted_margin) {
  std::uint64_t total = fixed_catalog_bytes;
  if (__builtin_add_overflow(total, setup_workspace_bound, &total) ||
      __builtin_add_overflow(total, working_set_plan_bytes, &total) ||
      __builtin_add_overflow(total, device_uncounted_margin, &total)) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return total;
}

// State-aware residency check: keeps row tables resident in cataloged,
// evictable VMM (D-006/D-008) whenever weights plus configured conversation
// slots' state plus required workspace/catalog/plan headroom fit within
// `node_budget`.
constexpr bool RowTableFitsResident(std::uint64_t total_artifact_bytes,
                                    std::uint64_t total_state_bytes, std::uint64_t node_budget,
                                    std::uint64_t headroom = kRowTableWorkspaceHeadroom) {
  if (node_budget == 0) return false;
  std::uint64_t needed = 0;
  if (__builtin_add_overflow(total_artifact_bytes, total_state_bytes, &needed) ||
      __builtin_add_overflow(needed, headroom, &needed)) {
    return false;
  }
  return needed <= node_budget;
}

// Computes a catalog-paid 4-KiB block cache size (power-of-2 number of 4-way
// sets of kPleBlock blocks) bounded by kPleDefaultCacheBytes, the table's own
// size, and 1/64 of the node's memory budget (split across `table_count` row
// tables). Returns 0 when the budget cannot fit even one 4-way set (16 KiB).
constexpr std::uint64_t PleBlockCacheBytes(std::uint64_t table_bytes, std::uint64_t node_budget,
                                           std::size_t table_count = 1) {
  constexpr std::uint64_t kMinSetBytes = 4 * kPleBlock;  // 16 KiB (1 set x 4 ways)
  if (table_bytes == 0 || table_count == 0) return 0;
  std::uint64_t limit = kPleDefaultCacheBytes;
  const std::uint64_t table_rounded =
      table_bytes > std::numeric_limits<std::uint64_t>::max() - (kMinSetBytes - 1)
          ? std::numeric_limits<std::uint64_t>::max()
          : ((table_bytes + kMinSetBytes - 1) / kMinSetBytes) * kMinSetBytes;
  limit = std::min(table_rounded, limit);
  if (node_budget > 0) {
    const std::uint64_t budget_share = (node_budget / 64U) / table_count;
    limit = std::min(budget_share, limit);
  }
  if (limit < kMinSetBytes) return 0;
  const std::uint64_t sets = limit / kMinSetBytes;
  return std::bit_floor(sets) * kMinSetBytes;
}

// Total block-cache pool across all paged row-table parts:
// `clamp((node_budget - non_paged_footprint) / 4, 64 MiB, 4 GiB)`, capped to
// the free headroom so it never exceeds available budget.
constexpr std::uint64_t PleBlockCachePoolBytes(std::uint64_t node_budget,
                                               std::uint64_t non_paged_footprint) {
  if (node_budget <= non_paged_footprint) return 0;
  const std::uint64_t free_headroom = node_budget - non_paged_footprint;
  const std::uint64_t quarter = free_headroom / 4U;
  return std::min(std::clamp(quarter, kPleMinCachePoolBytes, kPleMaxCachePoolBytes), free_headroom);
}

// Proportional block-cache share for one paged row-table part out of
// `cache_pool_bytes`: `floor(cache_pool_bytes * part_table_bytes / sum_table_bytes)`,
// capped at the table's own rounded size and floored to a power-of-2 number of
// 4-way 4-KiB sets (so multi-part tables like MLX codes+scales+biases cover the
// same row-ID working set across all parts).
constexpr std::uint64_t PleProportionalBlockCacheBytes(std::uint64_t part_table_bytes,
                                                       std::uint64_t sum_table_bytes,
                                                       std::uint64_t cache_pool_bytes) {
  constexpr std::uint64_t kMinSetBytes = 4 * kPleBlock;  // 16 KiB (1 set x 4 ways)
  if (part_table_bytes == 0 || sum_table_bytes == 0 || cache_pool_bytes < kMinSetBytes) return 0;
  const auto scaled = (static_cast<unsigned __int128>(cache_pool_bytes) * part_table_bytes) /
                      static_cast<unsigned __int128>(sum_table_bytes);
  std::uint64_t limit = scaled > std::numeric_limits<std::uint64_t>::max()
                            ? std::numeric_limits<std::uint64_t>::max()
                            : static_cast<std::uint64_t>(scaled);
  const std::uint64_t table_rounded =
      part_table_bytes > std::numeric_limits<std::uint64_t>::max() - (kMinSetBytes - 1)
          ? std::numeric_limits<std::uint64_t>::max()
          : ((part_table_bytes + kMinSetBytes - 1) / kMinSetBytes) * kMinSetBytes;
  limit = std::min(table_rounded, limit);
  if (limit < kMinSetBytes) return 0;
  const std::uint64_t sets = limit / kMinSetBytes;
  return std::bit_floor(sets) * kMinSetBytes;
}

// Distributes `cache_pool_bytes` across `table_bytes.size()` paged row-table
// parts. Starts from proportional power-of-2 shares
// (`PleProportionalBlockCacheBytes`), then redistributes unspent pool headroom
// (left over from power-of-2 flooring) by doubling the smallest-capacity part
// first while it stays <= its rounded table size and within `cache_pool_bytes`.
// This prevents small-row-stride parts (e.g. 10-byte MLX scales/biases) from
// thrashing a 4-KiB block cache while gigabytes of pool headroom sit unused.
std::vector<std::uint64_t> AllocatePleBlockCacheBytes(std::span<const std::uint64_t> table_bytes,
                                                      std::uint64_t cache_pool_bytes);

// Prefill landing capacity: bounded by the worst-case distinct-row read span
// AND by the true upper bound on covering the table's aligned block span with
// `max_read`-capped direct reads (each overlapping read split advances the read
// start by at least `max_read + kPleBlock - PleRowBlocks(row_bytes) * kPleBlock`
// and repeats at most `kPleBlock` bytes).
constexpr std::uint64_t PlePrefillLandingBytes(std::uint64_t max_prefill_lookups,
                                               std::uint64_t row_bytes, std::uint64_t table_bytes,
                                               std::uint64_t max_read = kPleMaxRead) {
  if (max_prefill_lookups == 0 || row_bytes == 0 || table_bytes == 0) return 0;
  const std::uint64_t blocks = PleRowBlocks(row_bytes);
  std::uint64_t row_span = 0;
  if (__builtin_mul_overflow(blocks, kPleBlock, &row_span)) {
    row_span = std::numeric_limits<std::uint64_t>::max();
  }
  std::uint64_t bound = 0;
  if (__builtin_mul_overflow(max_prefill_lookups, row_span, &bound)) {
    bound = std::numeric_limits<std::uint64_t>::max();
  }
  const std::uint64_t aligned_table =
      table_bytes > std::numeric_limits<std::uint64_t>::max() - (kPleBlock - 1)
          ? std::numeric_limits<std::uint64_t>::max()
          : ((table_bytes + kPleBlock - 1) / kPleBlock) * kPleBlock;
  // A table at a non-4K-aligned file_offset can touch one extra 4-KiB block.
  std::uint64_t table_span = aligned_table;
  if (__builtin_add_overflow(aligned_table, kPleBlock, &table_span)) {
    table_span = std::numeric_limits<std::uint64_t>::max();
  }
  const std::uint64_t min_advance =
      (max_read >= row_span &&
       max_read - row_span <= std::numeric_limits<std::uint64_t>::max() - kPleBlock)
          ? (max_read - row_span + kPleBlock)
          : kPleBlock;
  const std::uint64_t max_overlaps = table_span / min_advance;
  std::uint64_t overlap_bytes = 0;
  std::uint64_t table_cap = table_span;
  if (__builtin_mul_overflow(max_overlaps, kPleBlock, &overlap_bytes) ||
      __builtin_add_overflow(table_span, overlap_bytes, &table_cap)) {
    table_cap = std::numeric_limits<std::uint64_t>::max();
  }
  return bound < table_cap ? bound : table_cap;
}

// Dynamic io_uring ring depth sized for decode/verify concurrency:
// `bit_ceil(clamp(max_decode_verify_lookups * 2, 128, 1024))`.
constexpr std::size_t PleRingDepth(std::uint64_t max_decode_verify_lookups) {
  const std::uint64_t doubled =
      max_decode_verify_lookups > (std::numeric_limits<std::uint64_t>::max() / 2U)
          ? std::numeric_limits<std::uint64_t>::max()
          : max_decode_verify_lookups * 2U;
  const auto clamped = static_cast<std::size_t>(std::clamp<std::uint64_t>(doubled, 128U, 1024U));
  return std::bit_ceil(clamped);
}

// Catalog-paid, 4-way set-associative 4-KiB block cache over caller-owned
// pinned host memory (D-004/D-006: zero uncataloged OS page cache).
//
// Single-block cache hits point `sources[slot]` directly into the cache region
// (zero O_DIRECT reads, zero io_uring syscalls, zero CPU copies). Multi-block
// rows whose blocks are all resident are assembled into the step's landing
// buffer with zero disk I/O. Cache misses emit merged 4-KiB direct reads into
// the step's landing buffer and are inserted into the cache on CommitStep(),
// never evicting any way pinned by the current step's hits.
class PleBlockCache {
 public:
  static constexpr std::size_t kWays = 4;

  struct AssembledHit {
    std::uint64_t landing_offset = 0;  // relative to the step's landing buffer
    std::uint64_t file_offset = 0;     // exact row start in file
    std::uint64_t row_bytes = 0;
  };

  struct StepPlan {
    std::vector<PleRead> reads;          // miss reads only; `landing` relative to step's landing
    std::vector<std::uint64_t> sources;  // per distinct slot; relative to buffer_base
    std::vector<AssembledHit> assembled_hits;
    std::uint64_t landing_bytes = 0;  // total bytes of `reads`
    std::uint64_t cache_hits = 0;     // distinct rows served entirely from cache
    std::uint64_t cache_misses = 0;   // distinct rows requiring a disk read
  };

  PleBlockCache() = default;

  static constexpr std::uint32_t kMissBlockSlot = std::numeric_limits<std::uint32_t>::max();

  // Initializes the cache over caller-owned, kPleBlock-aligned pinned memory
  // `data` located at `base_offset` from the GatherPleRows base pointer.
  // `bytes` is rounded down to a power-of-2 number of `kWays`-way sets of
  // `kPleBlock` blocks; if `< kWays * kPleBlock`, the cache is disabled.
  void Init(std::byte* data, std::uint64_t base_offset, std::uint64_t bytes);

  // Attaches an external pinned per-4KiB-block slot index (`kMissBlockSlot` on
  // miss, cache slot index on hit) kept in sync across Clear/Insert/Reset.
  void AttachBlockSlots(std::span<std::uint32_t> block_slots);

  // Invalidates all cached blocks and detaches from backing memory.
  void Reset();

  // Invalidates all cached blocks while keeping the backing memory.
  void Clear();

  bool enabled() const noexcept { return num_sets_ > 0 && data_ != nullptr; }
  std::uint64_t capacity_bytes() const noexcept {
    return static_cast<std::uint64_t>(num_sets_) * kWays * kPleBlock;
  }
  std::size_t num_sets() const noexcept { return num_sets_; }
  std::size_t num_blocks() const noexcept { return num_sets_ * kWays; }

  // Resolves `plan` against the cache for the upcoming step. All cache ways
  // referenced by hits in this step are pinned until the next ResolvePlan() or
  // WarmFromLanding() call, so CommitStep() will never evict a way that
  // GatherPleRows is about to read.
  std::expected<void, std::string> ResolvePlan(const PleTable& table, const PleRowPlan& plan,
                                               std::uint64_t landing_base_offset,
                                               std::uint64_t landing_capacity, StepPlan& out,
                                               std::uint64_t max_read = kPleMaxRead);

  // Phase 1 of CommitStep (must run before GatherPleRows): copies any
  // `step.assembled_hits` from pinned cache blocks into `landing`.
  void AssembleHits(const StepPlan& step, std::byte* landing) const;

  // Phase 2 of CommitStep (may overlap GatherPleRows / GPU execution because
  // `landing` is read-only during the step and `respect_pin=true` never evicts
  // any cache way referenced by `step.sources`): inserts all 4-KiB blocks from
  // `step.reads` into the cache.
  void InsertStepReads(const StepPlan& step, const std::byte* landing);

  // Call after `step.reads` have landed in `landing` (before GatherPleRows):
  // 1. Copies any `step.assembled_hits` from pinned cache blocks into `landing`.
  // 2. Inserts all 4-KiB blocks from `step.reads` into the cache, skipping any
  //    set whose `kWays` ways are all pinned by this step.
  void CommitStep(const StepPlan& step, std::byte* landing);

  // Warms the cache from a completed uncached read (e.g. a matched prefetch
  // landing) where no cache ways are referenced by the current step's sources.
  void WarmFromLanding(std::span<const PleRead> reads, const std::byte* landing);

  std::uint64_t total_hits() const noexcept { return total_hits_; }
  std::uint64_t total_misses() const noexcept { return total_misses_; }
  std::uint64_t total_insertions() const noexcept { return total_insertions_; }
  std::uint64_t total_evictions() const noexcept { return total_evictions_; }
  std::uint64_t total_skipped_pinned() const noexcept { return total_skipped_pinned_; }

 private:
  struct Entry {
    static constexpr std::uint64_t kInvalid = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t tag = kInvalid;
    std::uint64_t last_used = 0;
  };

  struct SlotResolution {
    enum class Kind : std::uint8_t { kCacheHit, kAssembledHit, kMiss };
    Kind kind = Kind::kMiss;
    std::uint64_t value = 0;  // cache offset (kCacheHit), assembled index (kAssembledHit), or read
                              // index (kMiss)
  };

  std::size_t SetOf(std::uint64_t block_offset) const noexcept;
  std::optional<std::size_t> FindSlot(std::uint64_t block_offset) const noexcept;
  void InsertReads(std::span<const PleRead> reads, const std::byte* landing, bool respect_pin);

  std::byte* data_ = nullptr;
  std::uint64_t base_offset_ = 0;
  std::size_t num_sets_ = 0;
  unsigned set_bits_ = 0;
  std::vector<Entry> entries_;
  std::vector<SlotResolution> scratch_;
  std::span<std::uint32_t> block_slots_;
  std::uint64_t clock_ = 0;
  std::uint64_t step_start_clock_ = 0;
  std::uint64_t total_hits_ = 0;
  std::uint64_t total_misses_ = 0;
  std::uint64_t total_insertions_ = 0;
  std::uint64_t total_evictions_ = 0;
  std::uint64_t total_skipped_pinned_ = 0;
};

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
  void Begin(providers::Storage& storage, int fd, std::span<const PleRead> reads,
             std::byte* landing, std::uint64_t exact_file_bytes = 0);

  // Non-blocking progress pump: harvests any ready completions and submits
  // additional queued reads while ring depth allows. Returns true when all
  // reads have completed and been harvested.
  bool Pump();

  // Polls until all reads in `plan` complete (or `stall` elapses without progress).
  // Preserves ReadPleRows's exact unproven-submission and drain invariants.
  std::expected<void, std::string> Wait(std::chrono::milliseconds stall = kPleStall);

  // Interleaves non-blocking Pump() calls across all active `readers` until
  // every reader completes (or any active reader makes no progress for `stall`).
  // Keeps all tables' io_uring rings concurrently saturated instead of draining
  // one table at a time.
  static std::expected<void, std::string> WaitAll(std::span<PleRowReadAhead* const> readers,
                                                  std::chrono::milliseconds stall = kPleStall);

  // Stops submitting any remaining queued reads and harvests ready completions.
  void Cancel();

  bool active() const noexcept { return active_; }
  bool succeeded() const noexcept { return ok_; }
  std::size_t in_flight() const noexcept { return in_flight_; }

 private:
  providers::Storage* storage_ = nullptr;
  int fd_ = -1;
  std::vector<PleRead> reads_;  // Begin's plan's, owned (see above)
  std::byte* landing_ = nullptr;
  std::uint64_t exact_file_bytes_ = 0;
  std::size_t next_ = 0;
  std::size_t in_flight_ = 0;
  bool active_ = false;
  bool ok_ = false;
  bool cancelled_ = false;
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

// A split two-array external row table in one shard file (e.g. DeepSeek-V4.1
// Engram shards 47/48: contiguous `embed.weight` F8_E4M3 [rows, 256] plus
// separate contiguous `embed.scale` F8_E8M0 [rows, 8] for 1x32 row blocks).
struct PlePairedTable {
  PleTable data;
  PleTable scales;
  std::uint32_t block_size = 32;
};

struct PlePairedRowPlan {
  PleDistinctRows distinct;
  PleRowPlan data_plan;
  PleRowPlan scales_plan;
  std::uint64_t total_landing_bytes = 0;
  std::uint64_t total_useful_bytes = 0;
  // Exact file length when aligned tail reads may straddle EOF (0 = exact length).
  std::uint64_t file_bytes = 0;
  bool operator==(const PlePairedRowPlan&) const = default;
};

// Plans a chunk's reads for a paired (data, scale) row table: deduplicates
// row IDs once, validates non-overlapping ranges and matching block geometry,
// and produces aligned direct-read plans for both arrays.
std::expected<PlePairedRowPlan, std::string> PlanPlePairedRows(
    const PlePairedTable& table, std::span<const std::int32_t> rows,
    std::uint64_t data_landing_capacity, std::uint64_t scale_landing_capacity,
    std::uint64_t max_slots, std::uint64_t max_read = kPleMaxRead);

// Issues both data and scale direct reads of `plan` on `storage` concurrently
// using unambiguous token encoding, draining until completion or `stall`.
std::expected<void, std::string> ReadPlePairedRows(providers::Storage& storage, int fd,
                                                   const PlePairedRowPlan& plan,
                                                   std::byte* data_landing,
                                                   std::byte* scale_landing,
                                                   std::chrono::milliseconds stall = kPleStall);

// Exact OCP FP8 E4M3FN decode (bias 7, subnormals, 0x7F/0xFF -> NaN, no Inf).
float DecodeFp8E4M3(std::uint8_t bits) noexcept;

// Exact OCP E8M0 unsigned exponent decode (2^(bits - 127), 0xFF -> NaN).
float DecodeE8M0(std::uint8_t bits) noexcept;

// Dequantizes one F8_E4M3 + F8_E8M0 (1x`block_size` row-block) row into `out`.
std::expected<void, std::string> DequantizeFp8E8m0Row(std::span<const std::byte> data_row,
                                                      std::span<const std::byte> scale_row,
                                                      std::uint32_t block_size,
                                                      std::span<float> out);

// Gathers rows in original lookup order from `data_landing` and `scale_landing`
// and dequantizes each F8_E4M3 + F8_E8M0 row into `out` (`slots.size() * data_row_bytes`).
std::expected<void, std::string> GatherAndDequantizeFp8E8m0Rows(
    const PlePairedRowPlan& plan, std::span<const std::byte> data_landing,
    std::span<const std::byte> scale_landing, std::uint32_t data_row_bytes,
    std::uint32_t scale_row_bytes, std::uint32_t block_size, std::span<float> out);

}  // namespace llmp::engine

#endif  // LLMP_ENGINE_PLE_ROWS_H_
