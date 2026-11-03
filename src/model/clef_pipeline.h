// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llmp::model {

// Question types supported by Clef / SystemOne schema decisions.
enum class ClefQuestionType : std::uint8_t {
  kNoul = 0,
  kChoice = 1,
  kScore = 2,
};

// Specification of a question in a record before prompt encoding.
struct ClefQuestionSpec {
  std::string question_id;
  ClefQuestionType type = ClefQuestionType::kNoul;
  std::string instructions;
  // (option_id, description) pairs built according to question_options in joint_schema_model.py.
  std::vector<std::pair<std::string, std::string>> options;
};

// Encoded question with exact token spans in the full prompt token sequence.
struct ClefEncodedQuestion {
  std::string question_id;
  ClefQuestionType type = ClefQuestionType::kNoul;
  std::pair<std::uint32_t, std::uint32_t> question_span{0, 0};
  std::vector<std::pair<std::uint32_t, std::uint32_t>> option_spans;
  std::vector<std::string> option_ids;
};

// Encoded record with input token IDs and shifted token spans.
struct ClefEncodedRecord {
  std::string record_id;
  std::vector<std::int32_t> input_ids;
  std::vector<ClefEncodedQuestion> questions;
  std::uint32_t num_images = 0;
  std::uint32_t num_videos = 0;
};

using ClefTokenizeFn = std::function<std::vector<std::int32_t>(std::string_view)>;

// Helpers to construct option lists matching question_options in joint_schema_model.py.
std::vector<std::pair<std::string, std::string>> BuildClefNoulOptions(
    std::optional<std::string_view> true_criteria = std::nullopt,
    std::optional<std::string_view> false_criteria = std::nullopt);

std::vector<std::pair<std::string, std::string>> BuildClefChoiceOptions(
    std::span<const std::pair<std::string_view, std::string_view>> criteria);

std::vector<std::pair<std::string, std::string>> BuildClefScoreOptions(
    std::span<const std::string_view> criteria);

// Encode a Clef record prompt and track exact token spans matching joint_schema_model.py.
std::expected<ClefEncodedRecord, std::string> EncodeClefRecord(
    const ClefTokenizeFn& tokenize, std::string_view record_id, std::string_view state_text,
    std::span<const ClefQuestionSpec> questions, std::uint32_t num_images = 0,
    std::uint32_t num_videos = 0, std::uint32_t max_length = 16384,
    std::optional<std::uint32_t> max_state_tokens = std::nullopt);

// Configuration parsed from joint_head_config.json.
struct ClefHeadConfig {
  std::uint32_t hidden_size = 4096;
  std::uint32_t width = 1024;
  std::uint32_t routing_layers = 2;
  std::uint32_t layers = 4;
  std::uint32_t heads = 16;
  std::uint32_t feedforward = 4096;
  float dropout = 0.0f;
};

std::expected<ClefHeadConfig, std::string> ParseClefHeadConfig(std::string_view json_text);

// Evidence routing layer weights (width=1024, heads=16, feedforward=4096).
struct ClefEvidenceLayerWeights {
  std::vector<float> query_norm_weight;          // [width]
  std::vector<float> query_norm_bias;            // [width]
  std::vector<float> memory_norm_weight;         // [width]
  std::vector<float> memory_norm_bias;           // [width]
  std::vector<float> attention_in_proj_weight;   // [3*width, width]
  std::vector<float> attention_in_proj_bias;     // [3*width]
  std::vector<float> attention_out_proj_weight;  // [width, width]
  std::vector<float> attention_out_proj_bias;    // [width]
  std::vector<float> feedforward_norm_weight;    // [width]
  std::vector<float> feedforward_norm_bias;      // [width]
  std::vector<float> feedforward_0_weight;       // [feedforward, width]
  std::vector<float> feedforward_0_bias;         // [feedforward]
  std::vector<float> feedforward_3_weight;       // [width, feedforward]
  std::vector<float> feedforward_3_bias;         // [width]
};

// Transformer decoder layer weights (norm_first=True, width=1024, heads=16, feedforward=4096).
struct ClefDecoderLayerWeights {
  std::vector<float> norm1_weight;                    // [width]
  std::vector<float> norm1_bias;                      // [width]
  std::vector<float> self_attn_in_proj_weight;        // [3*width, width]
  std::vector<float> self_attn_in_proj_bias;          // [3*width]
  std::vector<float> self_attn_out_proj_weight;       // [width, width]
  std::vector<float> self_attn_out_proj_bias;         // [width]
  std::vector<float> norm2_weight;                    // [width]
  std::vector<float> norm2_bias;                      // [width]
  std::vector<float> multihead_attn_in_proj_weight;   // [3*width, width]
  std::vector<float> multihead_attn_in_proj_bias;     // [3*width]
  std::vector<float> multihead_attn_out_proj_weight;  // [width, width]
  std::vector<float> multihead_attn_out_proj_bias;    // [width]
  std::vector<float> norm3_weight;                    // [width]
  std::vector<float> norm3_bias;                      // [width]
  std::vector<float> linear1_weight;                  // [feedforward, width]
  std::vector<float> linear1_bias;                    // [feedforward]
  std::vector<float> linear2_weight;                  // [width, feedforward]
  std::vector<float> linear2_bias;                    // [width]
};

// Complete weights for JointSchemaHead (122 tensors total).
struct ClefJointHeadWeights {
  std::vector<float> hidden_norm_weight;                  // [hidden_size]
  std::vector<float> hidden_norm_bias;                    // [hidden_size]
  std::vector<float> memory_projection_weight;            // [width, hidden_size]
  std::vector<float> question_projection_weight;          // [width, hidden_size]
  std::vector<float> option_question_projection_weight;   // [width, hidden_size]
  std::vector<float> global_projection_weight;            // [width, hidden_size]
  std::vector<float> option_context_projection_weight;    // [width, hidden_size]
  std::vector<float> option_lexical_projection_weight;    // [width, hidden_size]
  std::vector<float> type_embedding_weight;               // [3, width]
  std::vector<ClefEvidenceLayerWeights> evidence_layers;  // [routing_layers]
  std::vector<float> option_summary_norm_weight;          // [width]
  std::vector<float> option_summary_norm_bias;            // [width]
  std::vector<ClefDecoderLayerWeights> layers;            // [layers]
  std::vector<float> field_norm_weight;                   // [width]
  std::vector<float> field_norm_bias;                     // [width]
  std::vector<float> option_norm_weight;                  // [width]
  std::vector<float> option_norm_bias;                    // [width]
  std::vector<float> residual_scorer_0_weight;            // [width, 4*width]
  std::vector<float> residual_scorer_0_bias;              // [width]
  std::vector<float> residual_scorer_3_weight;            // [1, width]
  std::vector<float> residual_scorer_3_bias;              // [1]
  float prior_logit_scale = 0.0f;
  float joint_logit_scale = 0.0f;
  float residual_gate = 0.0f;
};

// Inspects joint_head.safetensors header and verifies that all 122 tensors exist with expected
// shapes for cfg.
std::expected<void, std::string> InspectClefJointHeadSafetensors(std::string_view path,
                                                                 const ClefHeadConfig& cfg);

// Loads all 122 tensors from joint_head.safetensors into memory.
std::expected<ClefJointHeadWeights, std::string> LoadClefJointHeadSafetensors(
    std::string_view path, const ClefHeadConfig& cfg);

// Decision output for one question.
struct ClefQuestionDecision {
  std::string question_id;
  std::vector<std::string> option_ids;
  std::vector<float> logits;
  std::vector<float> probabilities;
};

// Decision output for one record.
struct ClefRecordDecision {
  std::string record_id;
  std::vector<ClefQuestionDecision> questions;
};

// Item in a batched execution run.
struct ClefBatchItem {
  std::span<const float> hidden_states;  // [seq_len * hidden_size]
  std::uint32_t seq_len = 0;
  std::span<const std::int32_t> input_ids;  // [seq_len]
  const ClefEncodedRecord* record = nullptr;
};

// Upper bound on host workspace bytes allocated during EvaluateClefJointHead.
std::uint64_t ClefEvaluationWorkspaceBytes(const ClefHeadConfig& config, std::uint32_t seq_len,
                                           const ClefEncodedRecord& record);

// Evaluate single record joint schema head.
std::expected<ClefRecordDecision, std::string> EvaluateClefJointHead(
    const ClefJointHeadWeights& weights, const ClefHeadConfig& config,
    std::span<const float> hidden_states, std::uint32_t seq_len,
    std::span<const std::int32_t> input_ids, const ClefEncodedRecord& record,
    std::span<const float> output_embedding_table, std::size_t vocab_size);

// Evaluate batched records (ragged batches).
std::expected<std::vector<ClefRecordDecision>, std::string> EvaluateClefJointHeadBatch(
    const ClefJointHeadWeights& weights, const ClefHeadConfig& config,
    std::span<const ClefBatchItem> batch, std::span<const float> output_embedding_table,
    std::size_t vocab_size);

}  // namespace llmp::model
