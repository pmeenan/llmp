// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "execution/history_drafts.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace llmp::execution {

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
        const std::size_t match_end = static_cast<std::size_t>(j);
        const std::size_t available = total - (match_end + 1);
        std::size_t count = std::min(max_drafts, available);
        if (count == 0) {
          continue;
        }
        // Older matches end earlier, so each has at least this many continuation tokens.
        // Keep the most recent continuation only where every same-length match agrees.
        for (std::ptrdiff_t older = j - 1; older >= j_min; --older) {
          const auto earlier = history.subspan(
              static_cast<std::size_t>(older - static_cast<std::ptrdiff_t>(n) + 1), n);
          if (!std::equal(suffix.begin(), suffix.end(), earlier.begin())) {
            continue;
          }
          const std::size_t continuation = static_cast<std::size_t>(older) + 1;
          std::size_t common = 0;
          while (common < count &&
                 history[match_end + 1 + common] == history[continuation + common]) {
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
              .token = history[match_end + 1 + k],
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
                                                      std::size_t draft_width, std::size_t window) {
  HistoryCopyReplayReport report;
  if (transcript.size() <= prompt_prefix_len) {
    return report;
  }
  report.total_positions = transcript.size() - prompt_prefix_len;

  std::size_t pos = prompt_prefix_len;
  while (pos < transcript.size()) {
    ++report.verification_steps;
    const auto proposals =
        ProposeHistoryCopyDrafts(transcript.subspan(0, pos), draft_width, window);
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
