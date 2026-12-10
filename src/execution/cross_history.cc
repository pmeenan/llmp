// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "execution/cross_history.h"

#include <algorithm>
#include <bit>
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

CrossHistoryRing::CrossHistoryRing(std::size_t capacity)
    : capacity_(NormalizedCapacity(capacity)), mask_(capacity_ - 1) {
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

std::uint64_t CrossHistoryRing::BytesUsed() const {
  std::shared_lock lock(mu_);
  return BytesFor(capacity_) + (segments_.size() * sizeof(SegmentEntry));
}

std::size_t CrossHistoryRing::live_tokens() const {
  std::shared_lock lock(mu_);
  const std::uint32_t oldest = OldestLiveLocked();
  return (write_pos_ > oldest) ? static_cast<std::size_t>(write_pos_ - oldest) : 0U;
}

void CrossHistoryRing::AppendSegment(std::uint64_t conv_id, std::span<const std::int32_t> tokens,
                                     std::span<const std::int32_t> excluded_tokens) {
  if (tokens.empty()) return;
  const bool truncated = tokens.size() > capacity_;
  if (truncated) {
    tokens = tokens.last(capacity_);
  }

  std::unique_lock lock(mu_);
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

  std::shared_lock lock(mu_);
  const std::uint32_t oldest = OldestLiveLocked();
  if (write_pos_ <= oldest || static_cast<std::size_t>(write_pos_ - oldest) <= min_match) {
    return {};
  }

  const std::int32_t* q_last = query.data() + q_len - 1;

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
      if (++visited > kScanLimit) break;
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
              return HistoryMatch{
                  .proposals = {},
                  .match_len = best_match_len,
                  .agreeing = 0,
                  .ambiguous = true,
              };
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
        return HistoryMatch{
            .proposals = {},
            .match_len = best_match_len,
            .agreeing = 0,
            .ambiguous = ambiguous,
        };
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
      return HistoryMatch{
          .proposals = std::move(proposals),
          .match_len = best_match_len,
          .agreeing = agreeing,
          .ambiguous = false,
      };
    }
  }
  return {};
}

std::size_t CrossHistoryPool::KeyHash::operator()(const CrossHistoryKey& k) const noexcept {
  const std::size_t h1 = std::hash<std::string>{}(k.principal_scope);
  const std::size_t h2 = std::hash<std::string>{}(k.tokenizer_fingerprint);
  return h1 ^ (h2 + 0x9E3779B97F4A7C15ULL + (h1 << 6U) + (h1 >> 2U));
}

CrossHistoryPool::CrossHistoryPool(CrossHistoryPoolConfig config) : config_(config) {
  config_.ring_capacity = CrossHistoryRing::NormalizedCapacity(config_.ring_capacity);
}

std::shared_ptr<CrossHistoryRing> CrossHistoryPool::GetOrCreate(const CrossHistoryKey& key) {
  std::lock_guard lock(mu_);
  if (auto it = index_.find(key); it != index_.end()) {
    lru_.splice(lru_.begin(), lru_, it->second);
    return it->second->ring;
  }

  const std::uint64_t ring_bytes = CrossHistoryRing::BytesFor(config_.ring_capacity);
  if (ring_bytes > config_.max_total_bytes) {
    return nullptr;
  }

  while (total_bytes_ + ring_bytes > config_.max_total_bytes && !lru_.empty()) {
    const auto& victim = lru_.back();
    total_bytes_ -= victim.base_bytes;
    index_.erase(victim.key);
    lru_.pop_back();
  }

  auto ring = std::make_shared<CrossHistoryRing>(config_.ring_capacity);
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

void CrossHistoryPool::AppendSegment(const CrossHistoryKey& key, std::uint64_t conv_id,
                                     std::span<const std::int32_t> tokens,
                                     std::span<const std::int32_t> excluded_tokens) {
  if (auto ring = GetOrCreate(key)) {
    ring->AppendSegment(conv_id, tokens, excluded_tokens);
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
