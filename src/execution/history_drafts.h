// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_EXECUTION_HISTORY_DRAFTS_H_
#define LLMP_EXECUTION_HISTORY_DRAFTS_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "execution/acceptance_profile.h"

namespace llmp::execution {

struct DraftProposal {
  std::int32_t token = 0;
  ProposalSource source = ProposalSource::kLearnedDrafter;
  float confidence = 1.0F;
};

// The offset into a match's continuation that proposes its k-th token, when
// `available` tokens follow the match before the history ends: k itself
// while the history holds it, and past the end the continuation repeats
// with period `available`. The history's own suffix recurs `available`
// tokens back, so a run of that period goes on as an overlapping copy
// (LZ77's), rather than proposing only `available` tokens: a run of short
// period (", NULL, NULL", "0, 0, 0") drafts a whole verify's width (M6 F49).
std::size_t PeriodicContinuation(std::size_t available, std::size_t k);

// Suffix-matches the current request history against earlier positions within
// `window` tokens, trying n-grams from max_ngram down to min_ngram, and proposes
// up to `max_drafts` tokens from the most recent match of the longest matching
// n-gram (its continuation periodic past the history's end,
// PeriodicContinuation), limited to the common continuation prefix of every
// earlier match of that same n-gram within the window. A zero common prefix
// returns no proposals without trying shorter n-grams; a unique match keeps its
// original continuation.
// A direct scan (O(window) per n): the reference HistoryIndex is tested
// against, and the rule for experiments that vary the n-gram bounds.
std::vector<DraftProposal> ProposeHistoryCopyDrafts(std::span<const std::int32_t> history,
                                                    std::size_t max_drafts, std::size_t window,
                                                    std::size_t max_ngram = 8,
                                                    std::size_t min_ngram = 4);

struct HistoryQueryOptions {
  // Maximum number of matching n-gram occurrences inspected per table walk.
  std::size_t recent = 8;
  // Minimum n-gram length to consider (clamped to [kMinNgram, kMaxNgram]).
  // HistoryIndex keeps n = 4..8 tables (40 B/tok, zero extra RAM), so 4 is the
  // indexed floor; callers may raise min_ngram for stricter matches.
  std::size_t min_ngram = 4;
  // Optional suffix to query instead of `history`'s own suffix (e.g.
  // `[..., anchor, d_1, ..., d_K]` for post-drafter suffix chaining) without
  // mutating the index. When empty, `history`'s own suffix is queried.
  // Needed: designated initializers omit it (-Wmissing-field-initializers).
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const std::int32_t> query_suffix = {};
  // Optional token IDs (e.g. vision `<image_pad>` placeholders) treated as
  // match boundaries alongside negative sentinel tokens (`< 0`): never matched
  // across and never proposed.
  // Needed: designated initializers omit it (-Wmissing-field-initializers).
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const std::int32_t> excluded_tokens = {};
};

struct HistoryMatch {
  std::vector<DraftProposal> proposals;
  // Actual backward suffix match length (0 when no match; up to kMaxSuffixMatch).
  std::size_t match_len = 0;
  // Number of candidates tied at `match_len` that unanimously agreed on the
  // returned `proposals` prefix (0 when `proposals` is empty).
  std::size_t agreeing = 0;
  // True when candidates tied at `match_len` disagreed on the first continuation
  // token (returning empty proposals without falling back to shorter n-grams).
  bool ambiguous = false;
};

// ProposeHistoryCopyDrafts' rule over a whole context, as hash chains of
// every n-gram (n = 4..8) ending at each position, newest first: the
// longest suffix n-gram with an earlier occurrence proposes the most recent
// occurrence's continuation (periodic past the history's end, unless a
// `query_suffix` is queried), cut to the common prefix of the `recent` most
// recent occurrences' (8 by default; HDraft-a,
// docs/experiments/m35-hdraft/); an ambiguous longest n-gram proposes
// nothing. In the n = 8 chain, each matching candidate's actual backward
// suffix match length is verified up to `kMaxSuffixMatch` (32 tokens) at zero
// extra RAM, and continuation unanimity is required only among candidates tied
// at `best_match_len`. The index holds positions only, never tokens: every
// comparison and every proposed token is read from the history a call passes,
// so a stale index can miss an occurrence but never propose a token that
// history does not hold. Memory: 20 bytes a token of capacity (chains) plus as
// much again in head tables, capacity a power of two >= the history (about
// 10 MiB at 262,144 tokens).
class HistoryIndex {
 public:
  static constexpr std::size_t kMinNgram = 4;
  static constexpr std::size_t kMaxNgram = 8;
  static constexpr std::size_t kMaxSuffixMatch = 32;
  static constexpr std::size_t kRecent = 8;
  static constexpr std::int32_t kBoundarySentinel = -1;
  // Chain entries one n's query may visit (a bound on adversarial bucket
  // collisions; HDraft-a hit it about once in 4x10^6 cross-scope queries).
  static constexpr std::size_t kScanLimit = std::size_t{1} << 16U;

  HistoryIndex() = default;
  HistoryIndex(const HistoryIndex&) = delete;
  HistoryIndex& operator=(const HistoryIndex&) = delete;
  HistoryIndex(HistoryIndex&&) noexcept = default;
  HistoryIndex& operator=(HistoryIndex&&) noexcept = default;
  ~HistoryIndex() = default;

  // The bytes the index holds once synced to `tokens` tokens.
  static std::uint64_t BytesFor(std::size_t tokens);
  std::uint64_t bytes() const { return BytesFor(capacity_); }
  // Actual heap bytes currently backed by internal hash-chain vector capacities.
  std::uint64_t allocated_bytes() const noexcept;
  // Indexed tokens.
  std::size_t size() const { return size_; }
  // Rebuilds performed (tests and diagnostics).
  std::uint64_t rebuilds() const { return rebuilds_; }

  // Brings the index up to `history`: extends it when `history` extends
  // what it indexed (its length, first and boundary tokens agree), and
  // rebuilds it otherwise (a shorter or diverging history), or when it
  // outgrows its capacity. Callers that replace a history invalidate the
  // index (Reset) rather than relying on these checks.
  enum class Synced : std::uint8_t { kCurrent, kExtended, kRebuilt, kReset };
  Synced Sync(std::span<const std::int32_t> history);
  // Drops everything, memory included.
  void Reset();
  // Up to `max_drafts` proposed tokens for the position after `history`,
  // which Sync must have indexed (size() == history.size(); otherwise none).
  std::vector<DraftProposal> Propose(std::span<const std::int32_t> history, std::size_t max_drafts,
                                     std::size_t recent = kRecent) const;
  // Detailed proposal query supporting 32-token backward suffix metadata,
  // non-mutating `opts.query_suffix` chaining, and `opts.excluded_tokens`
  // boundary guards.
  HistoryMatch ProposeMatch(std::span<const std::int32_t> history, std::size_t max_drafts,
                            HistoryQueryOptions opts = {}) const;

 private:
  static constexpr std::size_t kNs = kMaxNgram - kMinNgram + 1;
  void Rebuild(std::span<const std::int32_t> history);
  void Append(std::span<const std::int32_t> history, std::size_t end);

  std::size_t capacity_ = 0;
  std::size_t size_ = 0;
  std::size_t mask_ = 0;
  std::int32_t first_ = 0;
  std::int32_t boundary_ = 0;
  std::uint64_t rebuilds_ = 0;
  std::array<std::vector<std::uint32_t>, kNs> head_;
  std::array<std::vector<std::uint32_t>, kNs> prev_;
};

// Merges learned drafter proposals with history-copy proposals under a total
// budget `max_budget`, prioritizing learned proposals and filling remaining
// capacity with history-copy proposals.
std::vector<DraftProposal> MergeDraftProposals(std::span<const DraftProposal> learned,
                                               std::span<const DraftProposal> history_copy,
                                               std::size_t max_budget);

struct HistoryCopyReplayReport {
  std::size_t total_positions = 0;
  std::size_t steps_with_proposals = 0;
  std::size_t total_proposed_tokens = 0;
  std::size_t total_accepted_tokens = 0;
  std::size_t verification_steps = 0;
  double mean_tokens_per_step = 0.0;
  AcceptanceProfile profile;
};

// Simulates speculative decoding with history-copy proposals (HistoryIndex,
// the serving rule) over a known transcript starting after `prompt_prefix_len`.
HistoryCopyReplayReport EvaluateHistoryCopyTranscript(std::span<const std::int32_t> transcript,
                                                      std::size_t prompt_prefix_len,
                                                      std::size_t draft_width = 4);

}  // namespace llmp::execution

#endif  // LLMP_EXECUTION_HISTORY_DRAFTS_H_
