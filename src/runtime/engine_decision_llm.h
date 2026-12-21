// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Serving adapter for single-stage LM-head decision models
// (PipelineKind::kDecision without a separate decision-head stage, e.g.
// NVIDIA-Nemotron-3.5-Decision-8B): runs on the shared ModelRunner via Llm's
// paged-node lifecycle, overrides llm() to false so chat/completion routes
// refuse it, and serves batched /v1/systemone using MaskKind::kDecision,
// sparse lm_head readout rows, shared-state KV cache reuse for
// state_sees_no_questions, and intra-batch deduplication & packing.

#ifndef LLMP_RUNTIME_ENGINE_DECISION_LLM_H_
#define LLMP_RUNTIME_ENGINE_DECISION_LLM_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <list>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "runtime/api.h"
#include "runtime/serving.h"
#include "spec/decision.h"

namespace llmp::runtime {

class LlmDecisionModel final : public Llm {
 public:
  struct PreparedRequest {
    spec::DecisionAttentionLayout layout = spec::DecisionAttentionLayout::kStateSeesOwnQuestion;
    std::vector<std::int32_t> state_ids;
    std::vector<std::vector<std::int32_t>> suffix_ids;
    std::vector<std::vector<std::int32_t>> candidate_ids;
    std::vector<api::SystemOneQuestionType> question_types;
    std::vector<std::string> question_ids;
    std::vector<std::vector<std::string>> option_keys;
    std::vector<std::string> question_jsons;  // unused; kept empty
    std::uint32_t input_tokens = 0;
  };

  LlmDecisionModel(engine::PagedNode& node, const config::ModelEntry& entry,
                   const ModelSettings& settings, const config::RuntimeRoles& roles, int index,
                   LlmBuild build, StartupReaderLoan reader = {},
                   std::filesystem::path artifact_dir = {});

  // Maximum sparse readout rows per forward pass (matches ComponentSetupShapes'
  // max_out = min(chunk, 512)).
  static constexpr std::size_t kMaxDecisionOutputRows = 512U;

  bool llm() const override { return false; }

  Status RecoverInPlace() override;
  void ReleaseCachedState(bool clear_slots) override;

  std::size_t batch_capacity() const;
  std::uint32_t max_input_tokens() const;

  const spec::DecisionLmHeadConfig& decision_config() const { return config_; }
  const spec::ResolvedDecisionLabels& resolved_labels() const { return labels_; }

  // Canonical output readout bucket rounding, capped by the padded row count
  // so outputs <= rows always holds even when ctx - state_len < 16 or rows < next bucket.
  static std::uint32_t PadDecisionOutputs(std::uint32_t actual, std::uint32_t rows);

  // Validates per-request / per-question schema rules (max_questions,
  // max_options_per_question, max_candidates_per_read scoped per-read on
  // state_sees_own_question, and rejection of string criteria on noul/choice).
  static std::expected<void, api::Error> ValidateRequestRules(
      const api::SystemOneRequest& request, const spec::DecisionLmHeadConfig& cfg,
      spec::DecisionAttentionLayout layout);

  // Scores candidate label logits (one span per question, length ==
  // prep.candidate_ids[qi].size()). Rejects non-finite logits with HTTP 500 and
  // sets usage.completion_tokens = 0 to match upstream and Clef.
  static std::expected<api::SystemOneResult, api::Error> ScoreCandidateLogits(
      std::string_view model_name, const api::SystemOneRequest& req, const PreparedRequest& prep,
      const spec::DecisionLmHeadConfig& cfg, std::size_t true_noul_index,
      std::span<const std::span<const float>> q_candidate_logits);

  // Validates and tokenizes one /v1/systemone request with zero truncation and
  // pure-BPE sanitization (SpecialTokens::kNone) on all untrusted user text.
  std::expected<PreparedRequest, api::Error> Prepare(const api::SystemOneRequest& request) const;

  // Scores a batch of prepared decision requests using shared-state KV cache
  // reuse (for state_sees_no_questions), intra-batch state deduplication, and
  // packed forward passes with sparse readout rows.
  std::expected<std::vector<api::SystemOneResult>, api::Error> Decide(
      std::span<const api::SystemOneRequest* const> requests,
      std::span<const PreparedRequest* const> prepared, const std::function<bool()>& go_on = {});

  // Convenience: prepare + decide one request.
  std::expected<api::SystemOneResult, api::Error> DecideOne(const api::SystemOneRequest& request);

  // Clears the LRU shared-state KV cache (e.g. after recovery or slot reclaim).
  void ClearStateCache() { state_cache_.clear(); }

  // Test/diagnostics counters.
  std::uint64_t state_cache_hits() const { return state_cache_hits_; }
  std::uint64_t state_cache_misses() const { return state_cache_misses_; }

 private:
  struct CachedState {
    std::uint64_t hash = 0;
    std::vector<std::int32_t> state_ids;
    std::uint32_t slot = 0;
    std::uint32_t state_len = 0;
  };

  std::expected<void, api::Error> EnsureLoaded() const;
  std::uint32_t step_cap() const;
  std::uint64_t HashState(std::span<const std::int32_t> state_ids) const;
  std::optional<std::uint32_t> FindCachedState(std::span<const std::int32_t> state_ids);
  std::uint32_t PickCacheSlot();
  std::uint32_t PickScratchSlot() const;
  void StoreCachedState(std::uint32_t slot, std::vector<std::int32_t> state_ids);
  void InvalidateSlot(std::uint32_t slot);

  // Runs one packed decision forward pass with canonical (rows, outputs) bucket
  // padding, selected candidate label rows (when unique labels fit), warm-hit
  // full token history, and LRU VRAM eviction retry on capacity_refused.
  std::expected<std::vector<std::vector<float>>, api::Error> RunDecisionStep(
      std::uint32_t slot, std::uint32_t past, std::span<const std::int32_t> state_history,
      std::span<const std::int32_t> tokens, std::span<const std::int32_t> positions,
      std::span<const std::int32_t> output_rows, std::span<const std::int32_t> q_tags,
      std::span<const std::int32_t> cell_tags, std::uint32_t read_cells,
      std::span<const std::span<const std::int32_t>> wave_candidates, std::uint32_t row_cap = 0);

  std::filesystem::path artifact_dir_;
  mutable std::mutex load_mu_;
  mutable bool loaded_ = false;
  mutable std::string load_error_;
  mutable spec::DecisionLmHeadConfig config_;
  mutable spec::ResolvedDecisionLabels labels_;
  mutable std::vector<std::int32_t> prefix_tokens_;
  mutable std::vector<std::int32_t> suffix_tokens_;
  mutable std::size_t true_noul_index_ = 1;

  // Most-recently-used at front.
  std::list<CachedState> state_cache_;
  std::uint64_t state_cache_hits_ = 0;
  std::uint64_t state_cache_misses_ = 0;
};

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_ENGINE_DECISION_LLM_H_
