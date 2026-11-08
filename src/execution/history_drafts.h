// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_EXECUTION_HISTORY_DRAFTS_H_
#define LLMP_EXECUTION_HISTORY_DRAFTS_H_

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

inline constexpr std::size_t kDefaultHistoryWindow = 4096;

// Suffix-matches the current request history against earlier positions within
// `window` tokens, trying n-grams from max_ngram down to min_ngram, and proposes
// up to `max_drafts` tokens from the most recent match of the longest matching
// n-gram, limited to the common continuation prefix of every earlier match of
// that same n-gram within the window. A zero common prefix returns no proposals
// without trying shorter n-grams; a unique match keeps its original continuation.
std::vector<DraftProposal> ProposeHistoryCopyDrafts(std::span<const std::int32_t> history,
                                                    std::size_t max_drafts,
                                                    std::size_t window = kDefaultHistoryWindow,
                                                    std::size_t max_ngram = 8,
                                                    std::size_t min_ngram = 4);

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

// Simulates speculative decoding with history-copy proposals over a known
// transcript starting after `prompt_prefix_len`.
HistoryCopyReplayReport EvaluateHistoryCopyTranscript(std::span<const std::int32_t> transcript,
                                                      std::size_t prompt_prefix_len,
                                                      std::size_t draft_width = 4,
                                                      std::size_t window = kDefaultHistoryWindow);

}  // namespace llmp::execution

#endif  // LLMP_EXECUTION_HISTORY_DRAFTS_H_
