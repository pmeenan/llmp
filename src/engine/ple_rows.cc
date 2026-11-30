// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/ple_rows.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <format>
#include <limits>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "engine/support.h"
#include "providers/storage.h"

namespace llmp::engine {

namespace {

constexpr std::uint64_t kChunk = std::uint64_t{2} << 20U;
constexpr std::size_t kPleBatchCap = 256;
constexpr std::uint32_t kIdleSpinBeforeYield = 4096;

using support::Error;

std::uint64_t Down(std::uint64_t v, std::uint64_t to) { return v / to * to; }

inline void PauseCpu() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
  asm volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

}  // namespace

std::expected<PleRowPlan, std::string> PlanPleRows(const PleTable& table,
                                                   std::span<const std::int32_t> rows,
                                                   std::uint64_t landing_capacity,
                                                   std::uint64_t max_slots,
                                                   std::uint64_t max_read) {
  if (table.row_bytes == 0 || table.rows == 0 || max_read < 2 * kPleBlock ||
      max_read % kPleBlock != 0 || table.file_offset < table.chunk_file_offset ||
      table.chunk_file_offset % kPleBlock != 0 || table.file_offset > table.file_bytes ||
      max_read > std::numeric_limits<std::uint32_t>::max() ||
      table.rows > (table.file_bytes - table.file_offset) / table.row_bytes) {
    return Error("an n-gram table the row reads cannot address");
  }
  if (rows.size() > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
    return Error("too many n-gram row lookups");
  }
  std::vector<std::uint64_t> order;
  order.reserve(rows.size());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const std::int32_t r = rows[i];
    if (r < 0 || std::cmp_greater_equal(r, table.rows)) {
      return Error(std::format("n-gram row {} is outside the table's {} rows", r, table.rows));
    }
    order.push_back((std::uint64_t{static_cast<std::uint32_t>(r)} << 32U) |
                    static_cast<std::uint32_t>(i));
  }
  std::ranges::sort(order);

  PleRowPlan plan;
  plan.slots.resize(rows.size());
  std::vector<std::int32_t> distinct;
  distinct.reserve(rows.size());
  std::int32_t prev = -1;
  std::int32_t current_slot = -1;
  for (const std::uint64_t key : order) {
    const auto r = static_cast<std::int32_t>(key >> 32U);
    const auto orig = static_cast<std::size_t>(key & 0xffffffffULL);
    if (r != prev) {
      prev = r;
      current_slot = static_cast<std::int32_t>(distinct.size());
      distinct.push_back(r);
    }
    plan.slots[orig] = current_slot;
  }
  if (distinct.size() > max_slots ||
      distinct.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    return Error(std::format("{} distinct n-gram rows, more than the {} row slots", distinct.size(),
                             max_slots));
  }
  plan.reads.reserve(distinct.size());
  // Reads over the rows in file order, blocks that touch or overlap merged.
  std::vector<std::size_t> read_of(distinct.size());
  std::int64_t last_chunk = -1;
  for (std::size_t i = 0; i < distinct.size(); ++i) {
    const std::uint64_t start =
        table.file_offset + (static_cast<std::uint64_t>(distinct[i]) * table.row_bytes);
    const std::uint64_t a = Down(start, kPleBlock);
    std::uint64_t rounded_end = 0;
    if (__builtin_add_overflow(start + table.row_bytes, kPleBlock - 1, &rounded_end))
      return Error("an n-gram row's rounded end overflows");
    const std::uint64_t b = Down(rounded_end, kPleBlock);
    if (b - a > max_read)
      return Error("an n-gram row's block span exceeds the maximum direct read");
    if (b > table.file_bytes) {
      return Error("an n-gram row's blocks pass the end of its group's stored range");
    }
    if (!plan.reads.empty()) {
      PleRead& back = plan.reads.back();
      const std::uint64_t back_end = back.file_offset + back.length;
      if (a <= back_end && std::max(b, back_end) - back.file_offset <= max_read) {
        back.length = std::max(b, back_end) - back.file_offset;
        read_of[i] = plan.reads.size() - 1;
      } else {
        plan.reads.push_back({.file_offset = a, .length = b - a, .landing = 0});
        read_of[i] = plan.reads.size() - 1;
      }
    } else {
      plan.reads.push_back({.file_offset = a, .length = b - a, .landing = 0});
      read_of[i] = 0;
    }
    // Whole-chunk accounting: the chunks holding the row's first and last
    // byte (rows ascend, so chunks do too).
    for (const std::uint64_t at : {start, start + table.row_bytes - 1}) {
      const auto chunk = static_cast<std::int64_t>((at - table.chunk_file_offset) / kChunk);
      if (chunk != last_chunk) {
        ++plan.extents;
        last_chunk = chunk;
      }
    }
  }
  for (PleRead& read : plan.reads) {
    read.landing = plan.landing_bytes;
    if (__builtin_add_overflow(plan.landing_bytes, read.length, &plan.landing_bytes))
      return Error("the n-gram rows' landing size overflows");
  }
  if (plan.landing_bytes > landing_capacity) {
    return Error(std::format("the n-gram rows' reads need {} bytes, more than the landing's {}",
                             plan.landing_bytes, landing_capacity));
  }
  plan.sources.reserve(distinct.size());
  for (std::size_t i = 0; i < distinct.size(); ++i) {
    const PleRead& read = plan.reads[read_of[i]];
    const std::uint64_t start =
        table.file_offset + (static_cast<std::uint64_t>(distinct[i]) * table.row_bytes);
    plan.sources.push_back(read.landing + (start - read.file_offset));
  }
  plan.useful_bytes = distinct.size() * table.row_bytes;
  plan.distinct_rows = std::move(distinct);
  return plan;
}

namespace {

constexpr std::uint64_t kAlign16 = 16;

std::uint64_t AlignUp16(std::uint64_t v) { return (v + (kAlign16 - 1)) & ~(kAlign16 - 1); }

}  // namespace

void PleBlockCache::Init(std::byte* data, std::uint64_t base_offset, std::uint64_t bytes) {
  Reset();
  constexpr std::uint64_t kSetBytes = kWays * kPleBlock;
  if (data == nullptr || bytes < kSetBytes) {
    return;
  }
  const std::uint64_t sets = std::bit_floor(bytes / kSetBytes);
  if (sets == 0 || sets > std::numeric_limits<std::size_t>::max() / kWays) {
    return;
  }
  data_ = data;
  base_offset_ = base_offset;
  num_sets_ = static_cast<std::size_t>(sets);
  set_bits_ = static_cast<unsigned>(std::countr_zero(sets));
  entries_.assign(num_sets_ * kWays, Entry{});
  clock_ = 0;
  step_start_clock_ = 0;
}

void PleBlockCache::Reset() {
  data_ = nullptr;
  base_offset_ = 0;
  num_sets_ = 0;
  set_bits_ = 0;
  entries_.clear();
  scratch_.clear();
  clock_ = 0;
  step_start_clock_ = 0;
}

void PleBlockCache::Clear() {
  std::ranges::fill(entries_, Entry{});
  clock_ = 0;
  step_start_clock_ = 0;
}

std::size_t PleBlockCache::SetOf(std::uint64_t block_offset) const noexcept {
  if (set_bits_ == 0) {
    return 0;
  }
  const std::uint64_t block_idx = block_offset / kPleBlock;
  // Fibonacci hashing spreads both sequential and power-of-2 strided blocks.
  return static_cast<std::size_t>((block_idx * 0x9e3779b97f4a7c15ULL) >> (64U - set_bits_));
}

std::optional<std::size_t> PleBlockCache::FindSlot(std::uint64_t block_offset) const noexcept {
  if (num_sets_ == 0) {
    return std::nullopt;
  }
  const std::size_t base = SetOf(block_offset) * kWays;
  for (std::size_t w = 0; w < kWays; ++w) {
    if (entries_[base + w].tag == block_offset) {
      return base + w;
    }
  }
  return std::nullopt;
}

std::expected<void, std::string> PleBlockCache::ResolvePlan(const PleTable& table,
                                                            const PleRowPlan& plan,
                                                            std::uint64_t landing_base_offset,
                                                            std::uint64_t landing_capacity,
                                                            StepPlan& out, std::uint64_t max_read) {
  if (!enabled()) {
    return Error("block cache is not initialized");
  }
  if (table.row_bytes == 0 || table.rows == 0 || max_read < 2 * kPleBlock ||
      max_read % kPleBlock != 0 || max_read > std::numeric_limits<std::uint32_t>::max()) {
    return Error("an n-gram table the block cache cannot address");
  }
  out.reads.clear();
  out.sources.clear();
  out.assembled_hits.clear();
  out.landing_bytes = 0;
  out.cache_hits = 0;
  out.cache_misses = 0;

  const std::size_t n = plan.distinct_rows.size();
  if (n == 0) {
    return {};
  }

  // Advance the step pin threshold so every hit in this step gets
  // `last_used >= step_start_clock_`, protecting it from eviction in CommitStep.
  step_start_clock_ = clock_ + 1;

  scratch_.clear();
  scratch_.resize(n);

  for (std::size_t i = 0; i < n; ++i) {
    const std::int32_t row_id = plan.distinct_rows[i];
    if (row_id < 0 || std::cmp_greater_equal(row_id, table.rows)) {
      return Error(std::format("n-gram row {} is outside the table's {} rows", row_id, table.rows));
    }
    const std::uint64_t start =
        table.file_offset + (static_cast<std::uint64_t>(row_id) * table.row_bytes);
    const std::uint64_t a = Down(start, kPleBlock);
    std::uint64_t rounded_end = 0;
    if (__builtin_add_overflow(start + table.row_bytes, kPleBlock - 1, &rounded_end)) {
      return Error("an n-gram row's rounded end overflows");
    }
    const std::uint64_t b = Down(rounded_end, kPleBlock);
    if (b - a > max_read) {
      return Error("an n-gram row's block span exceeds the maximum direct read");
    }
    if (b > table.file_bytes) {
      return Error("an n-gram row's blocks pass the end of its group's stored range");
    }

    if (b - a == kPleBlock) {
      if (const auto slot = FindSlot(a); slot.has_value()) {
        entries_[*slot].last_used = ++clock_;
        const std::uint64_t cache_off =
            base_offset_ + (static_cast<std::uint64_t>(*slot) * kPleBlock) + (start - a);
        scratch_[i] = {.kind = SlotResolution::Kind::kCacheHit, .value = cache_off};
        ++out.cache_hits;
        ++total_hits_;
        continue;
      }
    } else {
      // Multi-block row: hit only if every block in [a, b) is currently cached.
      constexpr std::size_t kStackSlots = 16;
      std::array<std::size_t, kStackSlots> found_slots{};
      const std::uint64_t blk_count = (b - a) / kPleBlock;
      bool all_cached = true;
      std::size_t found_n = 0;
      for (std::uint64_t blk = a; blk < b; blk += kPleBlock) {
        const auto slot = FindSlot(blk);
        if (!slot.has_value()) {
          all_cached = false;
          break;
        }
        if (found_n < kStackSlots) {
          found_slots[found_n] = *slot;
        }
        ++found_n;
      }
      if (all_cached) {
        if (blk_count <= kStackSlots) {
          for (std::size_t k = 0; k < found_n; ++k) {
            entries_[found_slots[k]].last_used = ++clock_;
          }
        } else {
          for (std::uint64_t blk = a; blk < b; blk += kPleBlock) {
            const auto slot = FindSlot(blk);
            if (slot.has_value()) {
              entries_[*slot].last_used = ++clock_;
            }
          }
        }
        const std::uint64_t hit_idx = out.assembled_hits.size();
        out.assembled_hits.push_back(
            {.landing_offset = 0, .file_offset = start, .row_bytes = table.row_bytes});
        scratch_[i] = {.kind = SlotResolution::Kind::kAssembledHit, .value = hit_idx};
        ++out.cache_hits;
        ++total_hits_;
        continue;
      }
    }

    // Cache miss: merge [a, b) into out.reads (ascending file order).
    ++out.cache_misses;
    ++total_misses_;
    if (!out.reads.empty()) {
      PleRead& back = out.reads.back();
      const std::uint64_t back_end = back.file_offset + back.length;
      if (a <= back_end && std::max(b, back_end) - back.file_offset <= max_read) {
        back.length = std::max(b, back_end) - back.file_offset;
        scratch_[i] = {.kind = SlotResolution::Kind::kMiss, .value = out.reads.size() - 1};
        continue;
      }
    }
    out.reads.push_back({.file_offset = a, .length = b - a, .landing = 0});
    scratch_[i] = {.kind = SlotResolution::Kind::kMiss, .value = out.reads.size() - 1};
  }

  for (PleRead& read : out.reads) {
    read.landing = out.landing_bytes;
    if (__builtin_add_overflow(out.landing_bytes, read.length, &out.landing_bytes)) {
      return Error("the n-gram rows' landing size overflows");
    }
  }
  if (out.landing_bytes > landing_capacity) {
    return Error(std::format("the n-gram rows' reads need {} bytes, more than the landing's {}",
                             out.landing_bytes, landing_capacity));
  }

  // Place assembled multi-block cache hits in the unused tail of the landing
  // buffer (16-byte aligned for GatherPleRows's vectorized copy path).
  std::uint64_t assembled_cursor = out.landing_bytes;
  const std::uint64_t assembled_stride = AlignUp16(table.row_bytes);
  for (AssembledHit& hit : out.assembled_hits) {
    if (assembled_cursor > landing_capacity ||
        table.row_bytes > landing_capacity - assembled_cursor) {
      return Error("assembled multi-block cache hits exceed landing capacity");
    }
    hit.landing_offset = assembled_cursor;
    if (__builtin_add_overflow(assembled_cursor, assembled_stride, &assembled_cursor)) {
      assembled_cursor = landing_capacity + 1;
    }
  }

  out.sources.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const SlotResolution& res = scratch_[i];
    switch (res.kind) {
      case SlotResolution::Kind::kCacheHit:
        out.sources.push_back(res.value);
        break;
      case SlotResolution::Kind::kAssembledHit:
        out.sources.push_back(landing_base_offset + out.assembled_hits[res.value].landing_offset);
        break;
      case SlotResolution::Kind::kMiss: {
        const PleRead& read = out.reads[res.value];
        const std::uint64_t start =
            table.file_offset +
            (static_cast<std::uint64_t>(plan.distinct_rows[i]) * table.row_bytes);
        out.sources.push_back(landing_base_offset + read.landing + (start - read.file_offset));
        break;
      }
    }
  }
  return {};
}

void PleBlockCache::CommitStep(const StepPlan& step, std::byte* landing) {
  if (!enabled() || landing == nullptr) {
    return;
  }
  // Phase 1: Assemble multi-block cache hits into `landing` while all hit ways
  // are still pinned (before any miss insertions touch the cache).
  for (const AssembledHit& hit : step.assembled_hits) {
    std::uint64_t remaining = hit.row_bytes;
    std::uint64_t file_pos = hit.file_offset;
    std::byte* dst = landing + hit.landing_offset;
    while (remaining > 0) {
      const std::uint64_t blk = Down(file_pos, kPleBlock);
      const std::uint64_t off_in_blk = file_pos - blk;
      const std::uint64_t chunk = std::min(remaining, kPleBlock - off_in_blk);
      const std::optional<std::size_t> slot = FindSlot(blk);
      if (slot.has_value()) {
        std::memcpy(dst, data_ + (*slot * kPleBlock) + off_in_blk, chunk);
      }
      dst += chunk;
      file_pos += chunk;
      remaining -= chunk;
    }
  }
  // Phase 2: Insert newly read 4-KiB blocks from `landing` into the cache,
  // skipping any set whose kWays ways are all pinned by this step.
  InsertReads(step.reads, landing, /*respect_pin=*/true);
}

void PleBlockCache::WarmFromLanding(std::span<const PleRead> reads, const std::byte* landing) {
  if (!enabled() || landing == nullptr || reads.empty()) {
    return;
  }
  step_start_clock_ = clock_ + 1;
  InsertReads(reads, landing, /*respect_pin=*/true);
}

void PleBlockCache::InsertReads(std::span<const PleRead> reads, const std::byte* landing,
                                bool respect_pin) {
  for (const PleRead& read : reads) {
    for (std::uint64_t off = 0; off < read.length; off += kPleBlock) {
      const std::uint64_t blk = read.file_offset + off;
      const std::size_t base = SetOf(blk) * kWays;

      // Skip if already present (e.g. duplicate block across a max_read split,
      // or a block of a multi-block miss that was already cached).
      bool present = false;
      for (std::size_t w = 0; w < kWays; ++w) {
        if (entries_[base + w].tag == blk) {
          if (!respect_pin || entries_[base + w].last_used < step_start_clock_) {
            entries_[base + w].last_used = ++clock_;
          }
          present = true;
          break;
        }
      }
      if (present) {
        continue;
      }

      std::optional<std::size_t> victim;
      std::uint64_t best_lru = std::numeric_limits<std::uint64_t>::max();
      for (std::size_t w = 0; w < kWays; ++w) {
        const Entry& e = entries_[base + w];
        if (e.tag == Entry::kInvalid) {
          victim = base + w;
          break;
        }
        if (respect_pin && e.last_used >= step_start_clock_) {
          continue;
        }
        if (e.last_used < best_lru) {
          best_lru = e.last_used;
          victim = base + w;
        }
      }
      if (!victim.has_value()) {
        ++total_skipped_pinned_;
        continue;
      }
      if (entries_[*victim].tag != Entry::kInvalid) {
        ++total_evictions_;
      }
      std::memcpy(data_ + (*victim * kPleBlock), landing + read.landing + off, kPleBlock);
      entries_[*victim].tag = blk;
      entries_[*victim].last_used = ++clock_;
      ++total_insertions_;
    }
  }
}

std::expected<PleRowReuseReport, std::string> MeasurePleRowReuse(
    const PleTable& table, std::span<const std::span<const std::int32_t>> chunks,
    std::uint64_t max_read) {
  PleRowReuseReport report;
  report.chunk_count = chunks.size();
  if (chunks.empty()) {
    return report;
  }
  std::unordered_set<std::int32_t> global_rows;
  std::unordered_set<std::uint64_t> global_blocks;

  for (const auto& chunk : chunks) {
    report.total_lookups += chunk.size();
    if (chunk.empty()) {
      continue;
    }
    const auto plan = PlanPleRows(table, chunk, PleLandingBound(chunk.size(), table.row_bytes),
                                  chunk.size(), max_read);
    if (!plan.has_value()) {
      return std::unexpected(plan.error());
    }
    report.sum_within_chunk_distinct_rows += plan->sources.size();
    report.sum_within_chunk_landing_bytes += plan->landing_bytes;

    for (const std::int32_t r : chunk) {
      global_rows.insert(r);
    }
    for (const auto& read : plan->reads) {
      for (std::uint64_t off = read.file_offset; off < read.file_offset + read.length;
           off += kPleBlock) {
        global_blocks.insert(off / kPleBlock);
      }
    }
  }

  report.global_distinct_rows = global_rows.size();
  report.cross_chunk_repeated_rows =
      report.sum_within_chunk_distinct_rows > report.global_distinct_rows
          ? report.sum_within_chunk_distinct_rows - report.global_distinct_rows
          : 0;

  report.global_distinct_block_bytes = static_cast<std::uint64_t>(global_blocks.size()) * kPleBlock;
  report.cross_chunk_repeated_block_bytes =
      report.sum_within_chunk_landing_bytes > report.global_distinct_block_bytes
          ? report.sum_within_chunk_landing_bytes - report.global_distinct_block_bytes
          : 0;

  return report;
}

std::expected<PleRowReuseReport, std::string> MeasurePleRowReuse(
    const PleTable& table, std::span<const std::vector<std::int32_t>> chunks,
    std::uint64_t max_read) {
  std::vector<std::span<const std::int32_t>> spans;
  spans.reserve(chunks.size());
  for (const auto& c : chunks) {
    spans.emplace_back(c);
  }
  return MeasurePleRowReuse(table, spans, max_read);
}

void PleRowReadAhead::Begin(providers::Storage& storage, int fd, const PleRowPlan& plan,
                            std::byte* landing) {
  Begin(storage, fd, plan.reads, landing);
}

void PleRowReadAhead::Begin(providers::Storage& storage, int fd, std::span<const PleRead> reads,
                            std::byte* landing) {
  storage_ = &storage;
  fd_ = fd;
  reads_.assign(reads.begin(), reads.end());
  landing_ = landing;
  next_ = 0;
  in_flight_ = 0;
  active_ = true;
  ok_ = false;
  cancelled_ = false;
  failure_.clear();
  progressed_ = std::chrono::steady_clock::now();
  if (reads_.empty()) {
    active_ = false;
    ok_ = true;
    return;
  }
  SubmitQueued();
}

void PleRowReadAhead::SubmitQueued() {
  if (storage_ == nullptr || !failure_.empty()) {
    return;
  }
  const std::size_t max_depth = storage_->depth();
  std::array<providers::IoRequest, kPleBatchCap> requests{};
  std::array<providers::Submission, kPleBatchCap> results{};
  while (next_ < reads_.size() && in_flight_ < max_depth) {
    const std::size_t avail = max_depth - in_flight_;
    const std::size_t rem = reads_.size() - next_;
    const std::size_t batch = std::min({avail, rem, kPleBatchCap});
    for (std::size_t i = 0; i < batch; ++i) {
      const std::size_t idx = next_ + i;
      const PleRead& read = reads_[idx];
      requests[i] = providers::IoRequest{.token = idx,
                                         .kind = providers::IoKind::kRead,
                                         .fd = fd_,
                                         .offset = read.file_offset,
                                         .memory = landing_ + read.landing,
                                         .length = static_cast<std::uint32_t>(read.length),
                                         .segments = {}};
    }
    const std::size_t submitted =
        storage_->SubmitBatch(std::span(requests).first(batch), std::span(results).first(batch));
    next_ += submitted;
    in_flight_ += submitted;
    if (submitted < batch) {
      break;
    }
  }
}

bool PleRowReadAhead::Pump() {
  if (!active_) {
    return true;
  }
  if (storage_ == nullptr) {
    active_ = false;
    ok_ = false;
    return true;
  }
  std::array<providers::IoCompletion, kPleBatchCap> done{};
  const std::size_t got = storage_->Harvest(done, false);
  if (got > 0) {
    progressed_ = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < got; ++i) {
      if (in_flight_ > 0) {
        --in_flight_;
      }
      const std::uint64_t token = done.at(i).token;
      if (token >= reads_.size() || std::cmp_not_equal(done.at(i).result, reads_[token].length)) {
        if (failure_.empty()) {
          failure_ = std::format("an n-gram row read returned {}", done.at(i).result);
        }
      }
    }
    if (!failure_.empty()) {
      next_ = reads_.size();
    }
  }
  SubmitQueued();
  if (in_flight_ == 0 && (next_ >= reads_.size() || !failure_.empty())) {
    active_ = false;
    ok_ = !cancelled_ && failure_.empty();
    return true;
  }
  return false;
}

void PleRowReadAhead::Cancel() {
  cancelled_ = true;
  ok_ = false;
  next_ = reads_.size();
  if (storage_ != nullptr) {
    std::array<providers::IoCompletion, kPleBatchCap> done{};
    while (storage_->Harvest(done, false) != 0) {
    }
    in_flight_ = storage_->in_flight();
  } else {
    in_flight_ = 0;
  }
  active_ = (in_flight_ != 0);
}

std::expected<void, std::string> PleRowReadAhead::Wait(std::chrono::milliseconds stall) {
  if (!active_) {
    if (!failure_.empty()) {
      return support::Error(failure_);
    }
    if (cancelled_) {
      return support::Error("n-gram row read was cancelled");
    }
    return {};
  }
  if (storage_ == nullptr) {
    active_ = false;
    ok_ = false;
    return {};
  }
  std::array<providers::IoCompletion, kPleBatchCap> done{};
  std::uint32_t idle_spins = 0;
  while (next_ < reads_.size() || in_flight_ > 0) {
    SubmitQueued();
    if (in_flight_ == 0) {
      if (!failure_.empty() || next_ >= reads_.size()) {
        break;
      }
      failure_ = "no n-gram row read could be submitted";
      break;
    }
    const std::size_t got = storage_->Harvest(done, false);
    if (got == 0) {
      ++idle_spins;
      if (idle_spins < kIdleSpinBeforeYield) {
        PauseCpu();
        continue;
      }
      if ((idle_spins & 63U) == 0U) {
        if (std::chrono::steady_clock::now() - progressed_ > stall) {
          return support::Error(std::format("{} n-gram row reads made no progress in {} ms",
                                            in_flight_, stall.count()));
        }
        std::this_thread::yield();
      } else {
        PauseCpu();
      }
      continue;
    }
    idle_spins = 0;
    progressed_ = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < got; ++i) {
      --in_flight_;
      const std::uint64_t token = done.at(i).token;
      if (token >= reads_.size() || std::cmp_not_equal(done.at(i).result, reads_[token].length)) {
        if (failure_.empty()) {
          failure_ = std::format("an n-gram row read returned {}", done.at(i).result);
        }
      }
    }
    if (!failure_.empty()) {
      next_ = reads_.size();
    }
  }
  active_ = false;
  if (!failure_.empty()) {
    ok_ = false;
    return support::Error(failure_);
  }
  if (cancelled_) {
    ok_ = false;
    return support::Error("n-gram row read was cancelled");
  }
  ok_ = true;
  return {};
}

std::expected<void, std::string> ReadPleRows(providers::Storage& storage, int fd,
                                             const PleRowPlan& plan, std::byte* landing,
                                             std::chrono::milliseconds stall) {
  PleRowReadAhead ahead;
  ahead.Begin(storage, fd, plan, landing);
  return ahead.Wait(stall);
}

}  // namespace llmp::engine
