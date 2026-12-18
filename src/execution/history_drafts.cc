// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "execution/history_drafts.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace llmp::execution {

std::size_t PeriodicContinuation(std::size_t available, std::size_t k) {
  return available == 0 ? k : k % available;
}

std::vector<DraftProposal> ProposeHistoryCopyDrafts(std::span<const std::int32_t> history,
                                                    std::size_t max_drafts, std::size_t window,
                                                    std::size_t max_ngram, std::size_t min_ngram) {
  if (history.size() <= min_ngram || max_drafts == 0 || min_ngram == 0) {
    return {};
  }
  const std::size_t total = history.size();
  const std::size_t search_start = (total > window) ? (total - window) : 0;
  const std::size_t top_ngram = std::min(max_ngram, total - 1);

  for (std::size_t n = top_ngram; n >= min_ngram; --n) {
    const auto suffix = history.subspan(total - n, n);
    if (search_start + n > total - 1) {
      continue;
    }
    const auto j_start = static_cast<std::ptrdiff_t>(total - 2);
    const auto j_min = static_cast<std::ptrdiff_t>(search_start + n - 1);
    for (std::ptrdiff_t j = j_start; j >= j_min; --j) {
      const auto candidate =
          history.subspan(static_cast<std::size_t>(j - static_cast<std::ptrdiff_t>(n) + 1), n);
      if (std::equal(suffix.begin(), suffix.end(), candidate.begin())) {
        const auto match_end = static_cast<std::size_t>(j);
        // A continuation that reaches the end of the history goes on as the
        // period the match shows (PeriodicContinuation).
        const auto next = [&](std::size_t end, std::size_t k) {
          return history[end + 1 + PeriodicContinuation(total - (end + 1), k)];
        };
        std::size_t count = max_drafts;
        // Keep the most recent continuation only where every same-length match agrees.
        for (std::ptrdiff_t older = j - 1; older >= j_min; --older) {
          const auto earlier = history.subspan(
              static_cast<std::size_t>(older - static_cast<std::ptrdiff_t>(n) + 1), n);
          if (!std::equal(suffix.begin(), suffix.end(), earlier.begin())) {
            continue;
          }
          const auto older_end = static_cast<std::size_t>(older);
          std::size_t common = 0;
          while (common < count && next(match_end, common) == next(older_end, common)) {
            ++common;
          }
          count = common;
          if (count == 0) {
            return {};  // Ambiguous longest n-gram: do not retry a shorter match.
          }
        }
        std::vector<DraftProposal> proposals;
        proposals.reserve(count);
        for (std::size_t k = 0; k < count; ++k) {
          proposals.push_back(DraftProposal{
              .token = next(match_end, k),
              .source = ProposalSource::kHistoryCopy,
              .confidence = 1.0F,
          });
        }
        return proposals;
      }
    }
  }
  return {};
}

namespace {

std::uint64_t HashGram(const std::int32_t* last, std::size_t n) {
  std::uint64_t h = 0x9E3779B97F4A7C15ULL * (n + 1);
  for (std::size_t k = 0; k < n; ++k) {
    h ^= static_cast<std::uint32_t>(*(last - k));
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 31U;
  }
  return h;
}

std::size_t CapacityFor(std::size_t tokens) {
  return std::bit_ceil(std::max<std::size_t>(tokens, 1024));
}

bool IsBoundaryToken(std::int32_t token, std::span<const std::int32_t> excluded) {
  if (token < 0) return true;
  for (const std::int32_t ex : excluded) {
    if (token == ex) return true;
  }
  return false;
}

}  // namespace

std::uint64_t HistoryIndex::BytesFor(std::size_t tokens) {
  if (tokens == 0) return 0;
  // Chains (one entry a position) and heads (one a bucket, as many buckets
  // as positions), for each n.
  return std::uint64_t{CapacityFor(tokens)} * 2U * kNs * sizeof(std::uint32_t);
}

std::uint64_t HistoryIndex::allocated_bytes() const noexcept {
  std::uint64_t total = 0;
  for (std::size_t n = 0; n < kNs; ++n) {
    total += std::uint64_t{head_[n].capacity() + prev_[n].capacity()} * sizeof(std::uint32_t);
  }
  return total;
}

void HistoryIndex::Reset() {
  for (std::size_t n = 0; n < kNs; ++n) {
    std::vector<std::uint32_t>().swap(head_[n]);
    std::vector<std::uint32_t>().swap(prev_[n]);
  }
  capacity_ = 0;
  size_ = 0;
  mask_ = 0;
}

void HistoryIndex::Append(std::span<const std::int32_t> history, std::size_t end) {
  const std::int32_t* last = history.data() + end;
  for (std::size_t n = kMinNgram; n <= kMaxNgram && n <= end + 1; ++n) {
    auto& head = head_[n - kMinNgram][HashGram(last, n) & mask_];
    prev_[n - kMinNgram][end] = head;
    head = static_cast<std::uint32_t>(end + 1);
  }
}

void HistoryIndex::Rebuild(std::span<const std::int32_t> history) {
  ++rebuilds_;
  const std::size_t capacity = CapacityFor(history.size());
  if (capacity != capacity_) {
    Reset();
    for (std::size_t n = 0; n < kNs; ++n) {
      head_[n].assign(capacity, 0);
      prev_[n].assign(capacity, 0);
    }
    capacity_ = capacity;
    mask_ = capacity - 1;
  } else {
    for (std::size_t n = 0; n < kNs; ++n) std::ranges::fill(head_[n], 0U);
  }
  size_ = 0;
  for (std::size_t end = 0; end < history.size(); ++end) Append(history, end);
  size_ = history.size();
  if (size_ != 0) {
    first_ = history.front();
    boundary_ = history.back();
  }
}

HistoryIndex::Synced HistoryIndex::Sync(std::span<const std::int32_t> history) {
  if (history.size() == size_ && size_ != 0 && history.front() == first_ &&
      history.back() == boundary_) {
    return Synced::kCurrent;
  }
  // Positions are 32-bit (end + 1); a context never approaches that.
  if (history.size() >= std::numeric_limits<std::uint32_t>::max()) {
    Reset();
    return Synced::kReset;
  }
  const bool extends = size_ != 0 && history.size() > size_ && history.front() == first_ &&
                       history[size_ - 1] == boundary_;
  if (!extends || history.size() > capacity_) {
    if (history.empty()) {
      Reset();
      return Synced::kReset;
    }
    Rebuild(history);
    return Synced::kRebuilt;
  }
  for (std::size_t end = size_; end < history.size(); ++end) Append(history, end);
  size_ = history.size();
  boundary_ = history.back();
  return Synced::kExtended;
}

HistoryMatch HistoryIndex::ProposeMatch(std::span<const std::int32_t> history,
                                        std::size_t max_drafts, HistoryQueryOptions opts) const {
  const std::size_t min_match = std::max(opts.min_ngram, kMinNgram);
  const std::size_t min_n = std::min(min_match, kMaxNgram);
  if (max_drafts == 0 || opts.recent == 0 || history.size() != size_ || size_ <= min_match) {
    return {};
  }

  const auto query = opts.query_suffix.empty() ? history : opts.query_suffix;
  const std::size_t q_len = query.size();
  const std::size_t max_check = std::min(q_len, kMaxSuffixMatch);
  std::size_t valid_suffix_len = 0;
  while (valid_suffix_len < max_check &&
         !IsBoundaryToken(query[q_len - 1 - valid_suffix_len], opts.excluded_tokens)) {
    ++valid_suffix_len;
  }
  if (valid_suffix_len < min_match) return {};

  const std::size_t stop = history.size();
  const std::int32_t* q_last = query.data() + q_len - 1;
  // The history's own suffix recurs `stop - (end + 1)` tokens back at a
  // match ending at `end`, so its continuation goes on past the history's
  // end as that period (PeriodicContinuation). A separate query (a chained
  // suffix with drafted tokens) shows no period of the history: its
  // continuation ends with the history.
  const bool periodic = opts.query_suffix.empty();
  const auto next = [&](std::size_t end, std::size_t k) {
    return history[end + 1 + (periodic ? PeriodicContinuation(stop - (end + 1), k) : k)];
  };

  for (std::size_t n = std::min(kMaxNgram, valid_suffix_len); n >= min_n; --n) {
    std::uint32_t link = head_[n - kMinNgram][HashGram(q_last, n) & mask_];
    std::size_t visited = 0;
    std::size_t matched = 0;
    std::optional<std::size_t> first;
    std::size_t best_match_len = 0;
    std::size_t count = 0;
    std::size_t agreeing = 0;
    bool ambiguous = false;

    while (link != 0) {
      const std::size_t end = link - 1;
      link = prev_[n - kMinNgram][end];
      if (++visited > kScanLimit) break;
      // The suffix itself (and any n-gram ending at the last position) has no
      // continuation; an n-gram needs n tokens.
      if (end + 1 >= stop || end + 1 < n) continue;
      if (!std::equal(q_last - (n - 1), q_last + 1, history.data() + end - (n - 1))) continue;

      const std::size_t max_avail = periodic ? max_drafts : std::min(max_drafts, stop - (end + 1));
      std::size_t avail = 0;
      while (avail < max_avail && !IsBoundaryToken(next(end, avail), opts.excluded_tokens)) {
        ++avail;
      }
      if (avail == 0) continue;

      std::size_t match_len = n;
      if (n == kMaxNgram) {
        const std::size_t max_back = std::min(valid_suffix_len, end + 1);
        while (match_len < max_back && history[end - match_len] == query[q_len - 1 - match_len]) {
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
          while (common < limit && next(end, common) == next(*first, common)) {
            ++common;
          }
          count = common;
          if (count == 0) {
            ambiguous = true;
            agreeing = 0;
            // Ambiguous longest possible match: stop walking without retrying shorter n-grams.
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
            .token = next(*first, k),
            .source = ProposalSource::kHistoryCopy,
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

std::vector<DraftProposal> HistoryIndex::Propose(std::span<const std::int32_t> history,
                                                 std::size_t max_drafts, std::size_t recent) const {
  return ProposeMatch(history, max_drafts, HistoryQueryOptions{.recent = recent}).proposals;
}

std::vector<DraftProposal> MergeDraftProposals(std::span<const DraftProposal> learned,
                                               std::span<const DraftProposal> history_copy,
                                               std::size_t max_budget) {
  std::vector<DraftProposal> merged;
  merged.reserve(max_budget);
  for (const auto& p : learned) {
    if (merged.size() >= max_budget) {
      break;
    }
    merged.push_back(p);
  }
  for (const auto& p : history_copy) {
    if (merged.size() >= max_budget) {
      break;
    }
    merged.push_back(p);
  }
  return merged;
}

HistoryCopyReplayReport EvaluateHistoryCopyTranscript(std::span<const std::int32_t> transcript,
                                                      std::size_t prompt_prefix_len,
                                                      std::size_t draft_width) {
  HistoryCopyReplayReport report;
  if (transcript.size() <= prompt_prefix_len) {
    return report;
  }
  report.total_positions = transcript.size() - prompt_prefix_len;

  HistoryIndex index;
  std::size_t pos = prompt_prefix_len;
  while (pos < transcript.size()) {
    ++report.verification_steps;
    const auto history = transcript.subspan(0, pos);
    index.Sync(history);
    const auto proposals = index.Propose(history, draft_width);
    if (!proposals.empty()) {
      ++report.steps_with_proposals;
      report.total_proposed_tokens += proposals.size();
    }
    std::size_t accepted = 0;
    for (std::size_t d = 0; d < proposals.size(); ++d) {
      const std::size_t check_pos = pos + d;
      if (check_pos < transcript.size() && proposals[d].token == transcript[check_pos]) {
        ++accepted;
      } else {
        break;
      }
    }
    report.total_accepted_tokens += accepted;
    if (!proposals.empty()) {
      report.profile.Observe(ProposalSource::kHistoryCopy, proposals.size(), accepted);
    }
    pos += 1 + accepted;
  }

  if (report.verification_steps > 0) {
    report.mean_tokens_per_step = static_cast<double>(report.total_positions) /
                                  static_cast<double>(report.verification_steps);
  }
  return report;
}

}  // namespace llmp::execution
