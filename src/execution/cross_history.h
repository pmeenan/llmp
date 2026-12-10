// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_EXECUTION_CROSS_HISTORY_H_
#define LLMP_EXECUTION_CROSS_HISTORY_H_

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "execution/history_drafts.h"

namespace llmp::execution {

// Fixed-size, power-of-two monotonic ring buffer for cross-conversation and
// cross-model n-gram lookup (n = 4..8, with zero-extra-RAM 32-token backward
// suffix verification on the n = 8 chain).
//
// Positions are 32-bit monotonic write counters (1..UINT32_MAX; 0 is null).
// Hash chains (`head_`, `prev_`) self-expire in O(1) as soon as a link falls
// behind `oldest_live` — zero tombstones and zero rebuilds. A boundary
// sentinel (`kBoundarySentinel = -1`) is inserted between segments and in
// place of any negative or excluded token (e.g. vision `<image_pad>`), so
// matches and continuations never cross segment, conversation, or media
// boundaries.
//
// Memory at default capacity (1 << 20 = 1,048,576 tokens):
//   tokens_ (4 B/tok) + head_[5] (20 B/tok) + prev_[5] (20 B/tok) = 44 MiB
//   plus 16 B per contiguous conversation run in `segments_`.
//
// Thread-safe: concurrent readers (`ProposeMatch`, `BytesUsed`, `live_tokens`)
// share a `std::shared_mutex`; writers (`AppendSegment`, `Clear`,
// `EvictOldest`) take a brief exclusive lock.
class CrossHistoryRing {
 public:
  static constexpr std::size_t kMinNgram = HistoryIndex::kMinNgram;
  static constexpr std::size_t kMaxNgram = HistoryIndex::kMaxNgram;
  static constexpr std::size_t kMaxSuffixMatch = HistoryIndex::kMaxSuffixMatch;
  static constexpr std::size_t kRecent = HistoryIndex::kRecent;
  static constexpr std::size_t kScanLimit = HistoryIndex::kScanLimit;
  static constexpr std::int32_t kBoundarySentinel = HistoryIndex::kBoundarySentinel;

  static constexpr std::size_t kMinCapacity = 64;
  static constexpr std::size_t kDefaultCapacity = std::size_t{1} << 20U;
  static constexpr std::size_t kMaxCapacity = std::size_t{1} << 26U;  // 64M tokens (~2.8 GiB)
  static constexpr std::size_t kMinScanLimit = 8;
  static constexpr double kDefaultTargetLookupUs = 50.0;
  static constexpr double kLookupEmaAlpha = 0.125;
  static constexpr double kGrowMinHitRate = 0.02;
  static constexpr std::uint64_t kGrowMinLookups = 8;

  static std::size_t NormalizedCapacity(std::size_t capacity) noexcept;
  // Fixed ring-buffer allocation in bytes for `capacity` (excluding dynamic
  // per-run segment metadata).
  static std::uint64_t BytesFor(std::size_t capacity) noexcept;

  explicit CrossHistoryRing(std::size_t capacity = kDefaultCapacity,
                            double target_lookup_us = kDefaultTargetLookupUs);
  CrossHistoryRing(const CrossHistoryRing&) = delete;
  CrossHistoryRing& operator=(const CrossHistoryRing&) = delete;
  CrossHistoryRing(CrossHistoryRing&&) = delete;
  CrossHistoryRing& operator=(CrossHistoryRing&&) = delete;
  ~CrossHistoryRing() = default;

  // Appends a token segment belonging to `conv_id`. Inserts a boundary
  // sentinel when switching from a different conversation (consecutive appends
  // for the same `conv_id` stitch seamlessly), replaces any negative or
  // `excluded_tokens` entries with `kBoundarySentinel`, and indexes valid
  // n-grams into the monotonic hash chains.
  void AppendSegment(std::uint64_t conv_id, std::span<const std::int32_t> tokens,
                     std::span<const std::int32_t> excluded_tokens = {});

  // Searches for the longest backward suffix match (up to 32 tokens) of
  // `query_suffix` across all live segments whose conversation ID differs
  // from `exclude_conv_id`. Returned proposals carry
  // `ProposalSource::kCrossHistory`.
  HistoryMatch ProposeMatch(std::uint64_t exclude_conv_id,
                            std::span<const std::int32_t> query_suffix, std::size_t max_drafts,
                            HistoryQueryOptions opts = {}) const;

  // Resets ring contents (all live positions, hash heads, and segments) while
  // keeping the allocated buffers for reuse.
  void Clear();

  // Logically evicts up to `tokens` oldest live positions in O(1) by advancing
  // the live floor and pruning expired segment records.
  void EvictOldest(std::size_t tokens);

  // Opportunistically grows or shrinks the ring to `NormalizedCapacity(new_capacity)`
  // while preserving live tokens and segment boundaries. Returns true if resized.
  bool GrowCapacity(std::size_t new_capacity);
  bool ShrinkCapacity(std::size_t new_capacity);

  // Records a lookup latency (µs) and hit/miss observation for time-budget and
  // hit-rate autotuning (also called automatically by ProposeMatch).
  void ObserveLookup(double elapsed_us, bool hit) const noexcept;

  // Exact allocated bytes (fixed ring buffers + live segment metadata).
  std::uint64_t BytesUsed() const;
  std::size_t capacity() const noexcept { return capacity_atomic_.load(std::memory_order_relaxed); }
  std::size_t live_tokens() const;
  bool wrapped() const;

  double lookup_ema_us() const noexcept { return lookup_ema_us_.load(std::memory_order_relaxed); }
  double hit_rate_ema() const noexcept { return hit_rate_ema_.load(std::memory_order_relaxed); }
  std::uint64_t lookup_count() const noexcept {
    return lookup_count_.load(std::memory_order_relaxed);
  }
  std::size_t effective_scan_limit() const noexcept {
    return effective_scan_limit_.load(std::memory_order_relaxed);
  }
  double target_lookup_us() const noexcept {
    return target_lookup_us_.load(std::memory_order_relaxed);
  }
  void SetTargetLookupUs(double target_us) noexcept;

 private:
  static constexpr std::size_t kNs = kMaxNgram - kMinNgram + 1;

  struct SegmentEntry {
    std::uint32_t start_pos = 0;
    std::uint64_t conv_id = 0;
  };

  std::uint32_t OldestLiveLocked() const noexcept;
  void PruneSegmentsLocked() noexcept;
  void ClearLocked() noexcept;
  void ReindexLocked(std::size_t target_capacity, std::uint32_t keep_from);
  std::uint64_t ConvIdAtLocked(std::uint32_t pos) const noexcept;

  std::size_t capacity_ = 0;
  std::size_t mask_ = 0;
  std::atomic<std::size_t> capacity_atomic_{0};

  mutable std::atomic<double> lookup_ema_us_{0.0};
  mutable std::atomic<double> hit_rate_ema_{0.0};
  mutable std::atomic<std::uint64_t> lookup_count_{0};
  mutable std::atomic<std::size_t> effective_scan_limit_{kScanLimit};
  std::atomic<double> target_lookup_us_{kDefaultTargetLookupUs};

  mutable std::shared_mutex mu_;
  std::uint32_t write_pos_ = 1;
  std::uint32_t floor_pos_ = 1;
  std::size_t valid_run_ = 0;
  std::vector<std::int32_t> tokens_;
  std::array<std::vector<std::uint32_t>, kNs> head_;
  std::array<std::vector<std::uint32_t>, kNs> prev_;
  std::deque<SegmentEntry> segments_;
};

struct CrossHistoryKey {
  std::string principal_scope;
  std::string tokenizer_fingerprint;
  bool operator==(const CrossHistoryKey&) const = default;
};

struct CrossHistoryPoolConfig {
  std::uint64_t max_total_bytes = std::uint64_t{128} << 20U;  // 128 MiB
  std::size_t ring_capacity = CrossHistoryRing::kDefaultCapacity;
  std::size_t max_ring_capacity = std::size_t{1} << 24U;      // 16M tokens (~704 MiB)
  double target_lookup_us = CrossHistoryRing::kDefaultTargetLookupUs;
};

// Bounded LRU pool of `CrossHistoryRing` instances keyed by
// `(principal_scope, tokenizer_fingerprint)`, capped by `max_total_bytes`.
// Models sharing a tokenizer within the same principal share one ring;
// different principals are strictly isolated.
class CrossHistoryPool {
 public:
  // Computes an opportunistic pool configuration from host total and available
  // memory (pure arithmetic; no platform dependency). Leaves >= 87.5% of free
  // RAM untouched and caps opportunistic memory at 4 GiB (32 MiB floor).
  static CrossHistoryPoolConfig ConfigForHostBytes(std::uint64_t total_bytes,
                                                   std::uint64_t avail_bytes) noexcept;

  explicit CrossHistoryPool(CrossHistoryPoolConfig config = {});
  CrossHistoryPool(const CrossHistoryPool&) = delete;
  CrossHistoryPool& operator=(const CrossHistoryPool&) = delete;
  CrossHistoryPool(CrossHistoryPool&&) = delete;
  CrossHistoryPool& operator=(CrossHistoryPool&&) = delete;
  ~CrossHistoryPool() = default;

  // Returns the ring for `key`, creating one (and evicting LRU rings if needed
  // to stay within `max_total_bytes`) if absent. Returns nullptr only if a
  // single ring exceeds `max_total_bytes`.
  std::shared_ptr<CrossHistoryRing> GetOrCreate(const CrossHistoryKey& key);

  // Returns the ring for `key` if present (updating LRU order), or nullptr.
  std::shared_ptr<CrossHistoryRing> Find(const CrossHistoryKey& key);

  // Convenience wrappers that look up the ring under the pool lock and run
  // the ring operation without holding the pool lock.
  void AppendSegment(const CrossHistoryKey& key, std::uint64_t conv_id,
                     std::span<const std::int32_t> tokens,
                     std::span<const std::int32_t> excluded_tokens = {});
  HistoryMatch ProposeMatch(const CrossHistoryKey& key, std::uint64_t exclude_conv_id,
                            std::span<const std::int32_t> query_suffix, std::size_t max_drafts,
                            HistoryQueryOptions opts = {});

  // Evicts the least-recently-used ring. Returns true if a ring was evicted.
  bool EvictOne();
  // Shrinks oversized rings first, then evicts LRU rings until retained bytes
  // are <= `target_bytes`. Returns bytes freed.
  std::uint64_t ShrinkOrEvictTo(std::uint64_t target_bytes);
  // Opportunistic pressure trim: shrinks/evicts rings so retained bytes stay
  // within `min(max_total_bytes, avail_bytes / 8)` (0 when free RAM < 256 MiB).
  // Returns bytes freed.
  std::uint64_t TrimToAvailableHostBytes(std::uint64_t avail_bytes);
  // Removes all rings belonging to `principal_scope`. Returns count removed.
  std::size_t ClearPrincipal(std::string_view principal_scope);
  // Removes all rings from the pool.
  void ClearAll();

  // Total fixed ring bytes currently retained in the pool (<= max_total_bytes).
  std::uint64_t TotalBytes() const;
  std::size_t RingCount() const;
  std::uint64_t max_total_bytes() const noexcept { return config_.max_total_bytes; }
  std::size_t ring_capacity() const noexcept { return config_.ring_capacity; }
  std::size_t max_ring_capacity() const noexcept { return config_.max_ring_capacity; }

 private:
  void MaybeGrowRing(const CrossHistoryKey& key, const std::shared_ptr<CrossHistoryRing>& ring);
  struct KeyHash {
    std::size_t operator()(const CrossHistoryKey& k) const noexcept;
  };
  struct Entry {
    CrossHistoryKey key;
    std::shared_ptr<CrossHistoryRing> ring;
    std::uint64_t base_bytes = 0;
  };

  CrossHistoryPoolConfig config_;
  mutable std::mutex mu_;
  std::list<Entry> lru_;
  std::unordered_map<CrossHistoryKey, std::list<Entry>::iterator, KeyHash> index_;
  std::uint64_t total_bytes_ = 0;
  std::uint64_t effective_max_total_bytes_ = 0;
};

}  // namespace llmp::execution

#endif  // LLMP_EXECUTION_CROSS_HISTORY_H_
