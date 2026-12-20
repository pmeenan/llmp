// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "execution/cross_history.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <utility>

namespace llmp::execution {

namespace {

std::uint64_t HashGramLinear(const std::int32_t* last, std::size_t n) noexcept {
  std::uint64_t h = 0x9E3779B97F4A7C15ULL * (n + 1);
  for (std::size_t k = 0; k < n; ++k) {
    h ^= static_cast<std::uint32_t>(*(last - k));
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 31U;
  }
  return h;
}

std::uint64_t HashGramRing(const std::int32_t* ring, std::size_t mask, std::uint32_t end_pos,
                           std::size_t n) noexcept {
  std::uint64_t h = 0x9E3779B97F4A7C15ULL * (n + 1);
  for (std::size_t k = 0; k < n; ++k) {
    h ^= static_cast<std::uint32_t>(ring[(end_pos - static_cast<std::uint32_t>(k)) & mask]);
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 31U;
  }
  return h;
}

bool IsBoundaryToken(std::int32_t token, std::span<const std::int32_t> excluded) noexcept {
  if (token < 0) return true;
  for (const std::int32_t ex : excluded) {
    if (token == ex) return true;
  }
  return false;
}

}  // namespace

std::size_t CrossHistoryRing::NormalizedCapacity(std::size_t capacity) noexcept {
  const std::size_t clamped = std::clamp(capacity, kMinCapacity, kMaxCapacity);
  return std::bit_ceil(clamped);
}

std::uint64_t CrossHistoryRing::BytesFor(std::size_t capacity) noexcept {
  const std::uint64_t cap = NormalizedCapacity(capacity);
  // tokens_ (4 B/tok) + head_[kNs] (4*kNs B/tok) + prev_[kNs] (4*kNs B/tok).
  return (cap * sizeof(std::int32_t)) + (cap * 2U * kNs * sizeof(std::uint32_t));
}

CrossHistoryRing::CrossHistoryRing(std::size_t capacity, double target_lookup_us)
    : capacity_(NormalizedCapacity(capacity)),
      mask_(capacity_ - 1),
      capacity_atomic_(capacity_),
      target_lookup_us_(std::isfinite(target_lookup_us) && target_lookup_us > 1.0
                            ? target_lookup_us
                            : kDefaultTargetLookupUs) {
  tokens_.assign(capacity_, kBoundarySentinel);
  for (std::size_t n = 0; n < kNs; ++n) {
    head_[n].assign(capacity_, 0U);
    prev_[n].assign(capacity_, 0U);
  }
}

std::uint32_t CrossHistoryRing::OldestLiveLocked() const noexcept {
  const std::uint32_t cap32 = static_cast<std::uint32_t>(capacity_);
  const std::uint32_t ring_floor = (write_pos_ > cap32) ? (write_pos_ - cap32) : 1U;
  return std::max(floor_pos_, ring_floor);
}

void CrossHistoryRing::PruneSegmentsLocked() noexcept {
  const std::uint32_t oldest = OldestLiveLocked();
  while (segments_.size() >= 2 && segments_[1].start_pos <= oldest) {
    segments_.pop_front();
  }
  if (!segments_.empty() && oldest >= write_pos_) {
    segments_.clear();
  }
}

void CrossHistoryRing::ClearLocked() noexcept {
  std::ranges::fill(tokens_, kBoundarySentinel);
  for (std::size_t n = 0; n < kNs; ++n) {
    std::ranges::fill(head_[n], 0U);
  }
  write_pos_ = 1;
  floor_pos_ = 1;
  valid_run_ = 0;
  segments_.clear();
}

std::uint64_t CrossHistoryRing::ConvIdAtLocked(std::uint32_t pos) const noexcept {
  if (segments_.empty()) return 0;
  auto it = std::upper_bound(
      segments_.begin(), segments_.end(), pos,
      [](std::uint32_t value, const SegmentEntry& entry) { return value < entry.start_pos; });
  if (it == segments_.begin()) return segments_.front().conv_id;
  --it;
  return it->conv_id;
}

void CrossHistoryRing::Clear() {
  std::unique_lock lock(mu_);
  ClearLocked();
}

void CrossHistoryRing::EvictOldest(std::size_t tokens) {
  std::unique_lock lock(mu_);
  const std::uint32_t oldest = OldestLiveLocked();
  const std::uint32_t live = (write_pos_ > oldest) ? (write_pos_ - oldest) : 0U;
  const auto drop = static_cast<std::uint32_t>(std::min<std::size_t>(tokens, live));
  floor_pos_ = oldest + drop;
  valid_run_ = std::min<std::size_t>(valid_run_, live - drop);
  PruneSegmentsLocked();
}

void CrossHistoryRing::ReindexLocked(std::size_t target_capacity, std::uint32_t keep_from) {
  const std::size_t new_mask = target_capacity - 1U;
  std::vector<std::int32_t> new_tokens(target_capacity, kBoundarySentinel);
  std::array<std::vector<std::uint32_t>, kNs> new_head;
  std::array<std::vector<std::uint32_t>, kNs> new_prev;
  for (std::size_t n = 0; n < kNs; ++n) {
    new_head[n].assign(target_capacity, 0U);
    new_prev[n].assign(target_capacity, 0U);
  }

  std::size_t run = 0;
  for (std::uint32_t pos = keep_from; pos < write_pos_; ++pos) {
    const std::int32_t tok = tokens_[pos & mask_];
    const std::size_t slot = pos & new_mask;
    new_tokens[slot] = tok;
    if (tok < 0) {
      run = 0;
    } else {
      ++run;
      const std::size_t top_n = std::min(kMaxNgram, run);
      for (std::size_t n = kMinNgram; n <= top_n; ++n) {
        const std::size_t table = n - kMinNgram;
        auto& head = new_head[table][HashGramRing(new_tokens.data(), new_mask, pos, n) & new_mask];
        new_prev[table][slot] = head;
        head = pos;
      }
    }
  }

  tokens_ = std::move(new_tokens);
  head_ = std::move(new_head);
  prev_ = std::move(new_prev);
  capacity_ = target_capacity;
  mask_ = new_mask;
  capacity_atomic_.store(target_capacity, std::memory_order_relaxed);
  floor_pos_ = std::max(floor_pos_, keep_from);
  valid_run_ = run;
  PruneSegmentsLocked();
}

bool CrossHistoryRing::GrowCapacity(std::size_t new_capacity) {
  const std::size_t target = NormalizedCapacity(new_capacity);
  std::unique_lock lock(mu_);
  if (target <= capacity_) return false;
  ReindexLocked(target, OldestLiveLocked());
  return true;
}

bool CrossHistoryRing::ShrinkCapacity(std::size_t new_capacity) {
  const std::size_t target = NormalizedCapacity(new_capacity);
  std::unique_lock lock(mu_);
  if (target >= capacity_) return false;
  const std::uint32_t oldest = OldestLiveLocked();
  const auto cap32 = static_cast<std::uint32_t>(target);
  const std::uint32_t keep_from =
      (write_pos_ > cap32) ? std::max(oldest, write_pos_ - cap32) : oldest;
  ReindexLocked(target, keep_from);
  return true;
}

void CrossHistoryRing::SetTargetLookupUs(double target_us) noexcept {
  if (std::isfinite(target_us) && target_us > 1.0) {
    target_lookup_us_.store(target_us, std::memory_order_relaxed);
  }
}

void CrossHistoryRing::ObserveLookup(double elapsed_us, bool hit) const noexcept {
  if (!std::isfinite(elapsed_us) || elapsed_us < 0.0) return;
  const std::uint64_t prev_count = lookup_count_.fetch_add(1U, std::memory_order_relaxed);
  const double hit_val = hit ? 1.0 : 0.0;
  double ema_us = elapsed_us;
  if (prev_count == 0U) {
    lookup_ema_us_.store(elapsed_us, std::memory_order_relaxed);
    hit_rate_ema_.store(hit_val, std::memory_order_relaxed);
  } else {
    const double cur_us = lookup_ema_us_.load(std::memory_order_relaxed);
    ema_us = cur_us + (kLookupEmaAlpha * (elapsed_us - cur_us));
    lookup_ema_us_.store(ema_us, std::memory_order_relaxed);
    const double cur_hit = hit_rate_ema_.load(std::memory_order_relaxed);
    hit_rate_ema_.store(cur_hit + (kLookupEmaAlpha * (hit_val - cur_hit)),
                        std::memory_order_relaxed);
  }
  const double target = target_lookup_us_.load(std::memory_order_relaxed);
  const std::size_t limit = effective_scan_limit_.load(std::memory_order_relaxed);
  if (ema_us > target && limit > kMinScanLimit) {
    const std::size_t next = std::max(kMinScanLimit, (limit * 3U) / 4U);
    effective_scan_limit_.store(next, std::memory_order_relaxed);
  } else if (ema_us < target * 0.5 && limit < kScanLimit) {
    const std::size_t step = std::max<std::size_t>(1U, limit / 8U);
    const std::size_t next = std::min(kScanLimit, limit + step);
    effective_scan_limit_.store(next, std::memory_order_relaxed);
  }
}

std::uint64_t CrossHistoryRing::BytesUsed() const {
  std::shared_lock lock(mu_);
  return BytesFor(capacity_) + (segments_.size() * sizeof(SegmentEntry));
}

std::size_t CrossHistoryRing::live_tokens() const {
  std::shared_lock lock(mu_);
  const std::uint32_t oldest = OldestLiveLocked();
  return (write_pos_ > oldest) ? static_cast<std::size_t>(write_pos_ - oldest) : 0U;
}

bool CrossHistoryRing::wrapped() const {
  std::shared_lock lock(mu_);
  return write_pos_ > static_cast<std::uint32_t>(capacity_);
}

void CrossHistoryRing::AppendSegment(std::uint64_t conv_id, std::span<const std::int32_t> tokens,
                                     std::span<const std::int32_t> excluded_tokens) {
  if (tokens.empty()) return;

  std::unique_lock lock(mu_);
  const bool truncated = tokens.size() > capacity_;
  if (truncated) {
    tokens = tokens.last(capacity_);
  }
  constexpr std::uint32_t kMaxWritePos = std::numeric_limits<std::uint32_t>::max() - 16U;
  const auto needed = static_cast<std::uint32_t>(tokens.size() + 1U);
  if (write_pos_ > kMaxWritePos - needed) {
    ClearLocked();
  }

  // Separate distinct conversations with a boundary sentinel so continuations
  // never bridge across conversations. Consecutive appends for the same
  // conversation stitch seamlessly across turn/delta boundaries unless prefix
  // tokens were truncated to fit capacity.
  const bool same_conv =
      !truncated && !segments_.empty() && segments_.back().conv_id == conv_id && write_pos_ > 1U;
  if (!same_conv) {
    if (write_pos_ > 1U) {
      tokens_[write_pos_ & mask_] = kBoundarySentinel;
      ++write_pos_;
      valid_run_ = 0;
    }
    segments_.push_back(SegmentEntry{.start_pos = write_pos_, .conv_id = conv_id});
  }

  for (const std::int32_t raw : tokens) {
    const std::uint32_t pos = write_pos_;
    const std::size_t slot = pos & mask_;
    if (IsBoundaryToken(raw, excluded_tokens)) {
      tokens_[slot] = kBoundarySentinel;
      valid_run_ = 0;
    } else {
      tokens_[slot] = raw;
      ++valid_run_;
      const std::size_t top_n = std::min(kMaxNgram, valid_run_);
      for (std::size_t n = kMinNgram; n <= top_n; ++n) {
        const std::size_t table = n - kMinNgram;
        auto& head = head_[table][HashGramRing(tokens_.data(), mask_, pos, n) & mask_];
        prev_[table][slot] = head;
        head = pos;
      }
    }
    ++write_pos_;
  }

  PruneSegmentsLocked();
}

HistoryMatch CrossHistoryRing::ProposeMatch(std::uint64_t exclude_conv_id,
                                            std::span<const std::int32_t> query_suffix,
                                            std::size_t max_drafts,
                                            HistoryQueryOptions opts) const {
  const std::size_t min_match = std::max(opts.min_ngram, kMinNgram);
  const std::size_t min_n = std::min(min_match, kMaxNgram);
  const auto query = query_suffix.empty() ? opts.query_suffix : query_suffix;
  if (max_drafts == 0 || opts.recent == 0 || query.size() < min_match) return {};

  const std::size_t q_len = query.size();
  const std::size_t max_check = std::min(q_len, kMaxSuffixMatch);
  std::size_t valid_suffix_len = 0;
  while (valid_suffix_len < max_check &&
         !IsBoundaryToken(query[q_len - 1 - valid_suffix_len], opts.excluded_tokens)) {
    ++valid_suffix_len;
  }
  if (valid_suffix_len < min_match) return {};

  const auto started = std::chrono::steady_clock::now();
  const auto finish = [&](HistoryMatch match) -> HistoryMatch {
    const double elapsed_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started)
            .count();
    ObserveLookup(elapsed_us, !match.proposals.empty());
    return match;
  };

  std::shared_lock lock(mu_);
  const std::uint32_t oldest = OldestLiveLocked();
  if (write_pos_ <= oldest || static_cast<std::size_t>(write_pos_ - oldest) <= min_match) {
    return finish({});
  }

  const std::int32_t* q_last = query.data() + q_len - 1;
  const std::size_t scan_limit =
      std::clamp(effective_scan_limit_.load(std::memory_order_relaxed), kMinScanLimit, kScanLimit);

  for (std::size_t n = std::min(kMaxNgram, valid_suffix_len); n >= min_n; --n) {
    const std::size_t table = n - kMinNgram;
    std::uint32_t link = head_[table][HashGramLinear(q_last, n) & mask_];
    std::size_t visited = 0;
    std::size_t matched = 0;
    std::optional<std::uint32_t> first;
    std::size_t best_match_len = 0;
    std::size_t count = 0;
    std::size_t agreeing = 0;
    bool ambiguous = false;

    const std::uint32_t min_end = oldest + static_cast<std::uint32_t>(n - 1);

    while (link != 0 && link < write_pos_ && link >= oldest) {
      const std::uint32_t end = link;
      link = prev_[table][end & mask_];
      if (++visited > scan_limit) break;
      // Since links are strictly decreasing, once `end < min_end` no older
      // candidate can still have all `n` tokens live in the ring.
      if (end < min_end) break;
      if (end + 1 >= write_pos_) continue;

      // Exact n-gram comparison over the ring.
      bool eq = true;
      for (std::size_t k = 0; k < n; ++k) {
        if (tokens_[(end - static_cast<std::uint32_t>(k)) & mask_] != *(q_last - k)) {
          eq = false;
          break;
        }
      }
      if (!eq) continue;

      // Skip matches belonging to the excluded (caller's own) conversation.
      if (ConvIdAtLocked(end) == exclude_conv_id) continue;

      // Measure valid continuation tokens stopping at write_pos_ or any boundary.
      const std::size_t max_avail =
          std::min(max_drafts, static_cast<std::size_t>(write_pos_ - (end + 1)));
      std::size_t avail = 0;
      while (avail < max_avail) {
        const std::int32_t tok = tokens_[(end + 1U + static_cast<std::uint32_t>(avail)) & mask_];
        if (IsBoundaryToken(tok, opts.excluded_tokens)) break;
        ++avail;
      }
      if (avail == 0) continue;

      // Measure backward suffix match length up to kMaxSuffixMatch on n == 8.
      std::size_t match_len = n;
      if (n == kMaxNgram) {
        const std::size_t max_back =
            std::min(valid_suffix_len, static_cast<std::size_t>(end - oldest + 1U));
        while (match_len < max_back &&
               tokens_[(end - static_cast<std::uint32_t>(match_len)) & mask_] ==
                   query[q_len - 1 - match_len]) {
          ++match_len;
        }
      }
      if (match_len < min_match) continue;

      if (!first || match_len > best_match_len) {
        best_match_len = match_len;
        first = end;
        count = avail;
        agreeing = 1;
        ambiguous = false;
      } else if (match_len == best_match_len) {
        if (count > 0) {
          const std::size_t limit = std::min(count, avail);
          std::size_t common = 0;
          while (common < limit &&
                 tokens_[(end + 1U + static_cast<std::uint32_t>(common)) & mask_] ==
                     tokens_[(*first + 1U + static_cast<std::uint32_t>(common)) & mask_]) {
            ++common;
          }
          count = common;
          if (count == 0) {
            ambiguous = true;
            agreeing = 0;
            if (n < kMaxNgram || best_match_len == valid_suffix_len) {
              return finish(HistoryMatch{
                  .proposals = {},
                  .match_len = best_match_len,
                  .agreeing = 0,
                  .ambiguous = true,
              });
            }
          } else {
            ++agreeing;
          }
        }
      }

      if (++matched >= opts.recent) break;
    }

    if (first) {
      if (count == 0) {
        return finish(HistoryMatch{
            .proposals = {},
            .match_len = best_match_len,
            .agreeing = 0,
            .ambiguous = ambiguous,
        });
      }
      std::vector<DraftProposal> proposals;
      proposals.reserve(count);
      for (std::size_t k = 0; k < count; ++k) {
        proposals.push_back(DraftProposal{
            .token = tokens_[(*first + 1U + static_cast<std::uint32_t>(k)) & mask_],
            .source = ProposalSource::kCrossHistory,
            .confidence = 1.0F,
        });
      }
      return finish(HistoryMatch{
          .proposals = std::move(proposals),
          .match_len = best_match_len,
          .agreeing = agreeing,
          .ambiguous = false,
      });
    }
  }
  return finish({});
}

std::size_t CrossHistoryPool::KeyHash::operator()(const CrossHistoryKey& k) const noexcept {
  const std::size_t h1 = std::hash<std::string>{}(k.principal_scope);
  const std::size_t h2 = std::hash<std::string>{}(k.tokenizer_fingerprint);
  return h1 ^ (h2 + 0x9E3779B97F4A7C15ULL + (h1 << 6U) + (h1 >> 2U));
}

CrossHistoryPoolConfig CrossHistoryPool::ConfigForHostBytes(std::uint64_t total_bytes,
                                                            std::uint64_t avail_bytes) noexcept {
  constexpr std::uint64_t k32MiB = std::uint64_t{32} << 20U;
  constexpr std::uint64_t k64MiB = std::uint64_t{64} << 20U;
  constexpr std::uint64_t k256MiB = std::uint64_t{256} << 20U;
  constexpr std::uint64_t k4GiB = std::uint64_t{4} << 30U;
  constexpr std::uint64_t k16GiB = std::uint64_t{16} << 30U;

  // Opportunistic budget: at most 1/8 of available host RAM (leaving >= 87.5%
  // untouched), capped at 4 GiB, floored to 32 MiB on small/<=16 GiB hosts.
  std::uint64_t budget = avail_bytes > 0U ? std::min(avail_bytes / 8U, k4GiB) : k32MiB;
  if (budget < k32MiB) budget = k32MiB;
  if (total_bytes > 0U && total_bytes <= k16GiB) {
    budget = std::min(budget, std::max(k32MiB, total_bytes / 16U));
  }

  std::size_t init_cap = std::size_t{1} << 18U;  // 256K tokens (~11 MiB)
  if (budget >= k256MiB) {
    init_cap = std::size_t{1} << 20U;  // 1M tokens (~44 MiB)
  } else if (budget >= k64MiB) {
    init_cap = std::size_t{1} << 19U;  // 512K tokens (~22 MiB)
  }

  // Max per-ring capacity: largest power of two <= 16M tokens (704 MiB) that
  // fits within `budget` (at least `init_cap`).
  constexpr std::size_t kDefaultMaxCap = std::size_t{1} << 24U;
  std::size_t max_cap = init_cap;
  while (max_cap < kDefaultMaxCap && CrossHistoryRing::BytesFor(max_cap * 2U) <= budget) {
    max_cap *= 2U;
  }

  return CrossHistoryPoolConfig{
      .max_total_bytes = budget,
      .ring_capacity = init_cap,
      .max_ring_capacity = max_cap,
      .target_lookup_us = CrossHistoryRing::kDefaultTargetLookupUs,
  };
}

CrossHistoryPool::CrossHistoryPool(CrossHistoryPoolConfig config)
    : config_(config), effective_max_total_bytes_(config.max_total_bytes) {
  config_.ring_capacity = CrossHistoryRing::NormalizedCapacity(config_.ring_capacity);
  config_.max_ring_capacity = std::max(
      config_.ring_capacity, CrossHistoryRing::NormalizedCapacity(config_.max_ring_capacity));
  if (!std::isfinite(config_.target_lookup_us) || config_.target_lookup_us <= 1.0) {
    config_.target_lookup_us = CrossHistoryRing::kDefaultTargetLookupUs;
  }
}

std::shared_ptr<CrossHistoryRing> CrossHistoryPool::GetOrCreate(const CrossHistoryKey& key) {
  std::lock_guard lock(mu_);
  if (auto it = index_.find(key); it != index_.end()) {
    lru_.splice(lru_.begin(), lru_, it->second);
    return it->second->ring;
  }

  const std::uint64_t ring_bytes = CrossHistoryRing::BytesFor(config_.ring_capacity);
  if (ring_bytes > effective_max_total_bytes_) {
    return nullptr;
  }

  while (total_bytes_ + ring_bytes > effective_max_total_bytes_ && !lru_.empty()) {
    const auto& victim = lru_.back();
    total_bytes_ -= victim.base_bytes;
    index_.erase(victim.key);
    lru_.pop_back();
  }

  auto ring = std::make_shared<CrossHistoryRing>(config_.ring_capacity, config_.target_lookup_us);
  lru_.push_front(Entry{.key = key, .ring = ring, .base_bytes = ring_bytes});
  index_.emplace(lru_.front().key, lru_.begin());
  total_bytes_ += ring_bytes;
  return ring;
}

std::shared_ptr<CrossHistoryRing> CrossHistoryPool::Find(const CrossHistoryKey& key) {
  std::lock_guard lock(mu_);
  auto it = index_.find(key);
  if (it == index_.end()) return nullptr;
  lru_.splice(lru_.begin(), lru_, it->second);
  return it->second->ring;
}

void CrossHistoryPool::MaybeGrowRing(const CrossHistoryKey& key,
                                     const std::shared_ptr<CrossHistoryRing>& ring) {
  const std::size_t cur_cap = ring->capacity();
  if (cur_cap >= config_.max_ring_capacity) return;
  if (!ring->wrapped()) return;
  if (ring->lookup_count() < CrossHistoryRing::kGrowMinLookups) return;
  if (ring->hit_rate_ema() <= CrossHistoryRing::kGrowMinHitRate) return;
  if (ring->lookup_ema_us() > config_.target_lookup_us * 0.75) return;

  const std::size_t next_cap = std::min(cur_cap * 2U, config_.max_ring_capacity);
  if (next_cap <= cur_cap) return;
  const std::uint64_t next_bytes = CrossHistoryRing::BytesFor(next_cap);
  {
    std::lock_guard lock(mu_);
    auto it = index_.find(key);
    if (it == index_.end() || it->second->ring != ring) return;
    const std::uint64_t cur_bytes = it->second->base_bytes;
    if (next_bytes <= cur_bytes) return;
    const std::uint64_t delta = next_bytes - cur_bytes;
    if (total_bytes_ + delta > effective_max_total_bytes_) return;
    it->second->base_bytes = next_bytes;
    total_bytes_ += delta;
  }
  ring->GrowCapacity(next_cap);
  {
    std::lock_guard lock(mu_);
    if (auto it = index_.find(key); it != index_.end() && it->second->ring == ring) {
      const std::uint64_t actual = CrossHistoryRing::BytesFor(ring->capacity());
      if (actual != it->second->base_bytes) {
        total_bytes_ = (total_bytes_ - it->second->base_bytes) + actual;
        it->second->base_bytes = actual;
      }
    }
  }
}

void CrossHistoryPool::AppendSegment(const CrossHistoryKey& key, std::uint64_t conv_id,
                                     std::span<const std::int32_t> tokens,
                                     std::span<const std::int32_t> excluded_tokens) {
  if (auto ring = GetOrCreate(key)) {
    ring->AppendSegment(conv_id, tokens, excluded_tokens);
    MaybeGrowRing(key, ring);
  }
}

HistoryMatch CrossHistoryPool::ProposeMatch(const CrossHistoryKey& key,
                                            std::uint64_t exclude_conv_id,
                                            std::span<const std::int32_t> query_suffix,
                                            std::size_t max_drafts, HistoryQueryOptions opts) {
  auto ring = Find(key);
  if (!ring) return {};
  return ring->ProposeMatch(exclude_conv_id, query_suffix, max_drafts, opts);
}

bool CrossHistoryPool::EvictOne() {
  std::lock_guard lock(mu_);
  if (lru_.empty()) return false;
  const auto& victim = lru_.back();
  total_bytes_ -= victim.base_bytes;
  index_.erase(victim.key);
  lru_.pop_back();
  return true;
}

std::uint64_t CrossHistoryPool::ShrinkOrEvictTo(std::uint64_t target_bytes) {
  std::uint64_t freed = 0;
  // Pass 1: opportunistically shrink any grown rings back down to base
  // `ring_capacity` from LRU back to front before evicting whole rings.
  // Skip Pass 1 when `target_bytes < base_ring_bytes` (e.g. emergency trim
  // to 0) so we evict directly in Pass 2 without allocating temporary memory.
  const std::uint64_t base_ring_bytes = CrossHistoryRing::BytesFor(config_.ring_capacity);
  if (target_bytes >= base_ring_bytes) {
    while (true) {
      std::shared_ptr<CrossHistoryRing> to_shrink;
      CrossHistoryKey shrink_key;
      {
        std::lock_guard lock(mu_);
        if (total_bytes_ <= target_bytes) break;
        for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
          if (it->ring->capacity() > config_.ring_capacity || it->base_bytes > base_ring_bytes) {
            to_shrink = it->ring;
            shrink_key = it->key;
            break;
          }
        }
      }
      if (!to_shrink) break;
      const bool shrunk = to_shrink->ShrinkCapacity(config_.ring_capacity);
      const std::uint64_t new_bytes = CrossHistoryRing::BytesFor(to_shrink->capacity());
      bool updated = false;
      {
        std::lock_guard lock(mu_);
        if (auto it = index_.find(shrink_key); it != index_.end() &&
                                               it->second->ring == to_shrink &&
                                               it->second->base_bytes != new_bytes) {
          if (it->second->base_bytes > new_bytes) {
            freed += it->second->base_bytes - new_bytes;
          }
          total_bytes_ = (total_bytes_ - it->second->base_bytes) + new_bytes;
          it->second->base_bytes = new_bytes;
          updated = true;
        }
      }
      if (!shrunk && !updated) break;
    }
  }
  // Pass 2: evict LRU rings until retained bytes <= target_bytes.
  std::lock_guard lock(mu_);
  while (total_bytes_ > target_bytes && !lru_.empty()) {
    const auto& victim = lru_.back();
    freed += victim.base_bytes;
    total_bytes_ -= victim.base_bytes;
    index_.erase(victim.key);
    lru_.pop_back();
  }
  return freed;
}

std::uint64_t CrossHistoryPool::TrimToAvailableHostBytes(std::uint64_t avail_bytes) {
  constexpr std::uint64_t k256MiB = std::uint64_t{256} << 20U;
  const std::uint64_t target =
      avail_bytes < k256MiB ? 0U : std::min(config_.max_total_bytes, avail_bytes / 8U);
  {
    std::lock_guard lock(mu_);
    effective_max_total_bytes_ = target;
  }
  return ShrinkOrEvictTo(target);
}

std::size_t CrossHistoryPool::ClearPrincipal(std::string_view principal_scope) {
  std::lock_guard lock(mu_);
  std::size_t removed = 0;
  for (auto it = lru_.begin(); it != lru_.end();) {
    if (it->key.principal_scope == principal_scope) {
      total_bytes_ -= it->base_bytes;
      index_.erase(it->key);
      it = lru_.erase(it);
      ++removed;
    } else {
      ++it;
    }
  }
  return removed;
}

void CrossHistoryPool::ClearAll() {
  std::lock_guard lock(mu_);
  index_.clear();
  lru_.clear();
  total_bytes_ = 0;
}

std::uint64_t CrossHistoryPool::TotalBytes() const {
  std::lock_guard lock(mu_);
  return total_bytes_;
}

std::size_t CrossHistoryPool::RingCount() const {
  std::lock_guard lock(mu_);
  return lru_.size();
}

}  // namespace llmp::execution
