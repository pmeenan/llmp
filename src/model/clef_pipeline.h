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

#include "ir/graph.h"
#include "ir/op.h"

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

// Configuration for Clef's JointSchemaHead.
struct ClefHeadConfig {
  std::uint32_t hidden_size = 4096;
  std::uint32_t width = 1024;
  std::uint32_t routing_layers = 2;
  std::uint32_t layers = 4;
  std::uint32_t heads = 16;
  std::uint32_t feedforward = 4096;
  float dropout = 0.0f;
};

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

// Upper bound on host workspace bytes allocated during ExecuteClefJointHeadGraph.
std::uint64_t ClefEvaluationWorkspaceBytes(const ClefHeadConfig& config, std::uint32_t seq_len,
                                           const ClefEncodedRecord& record);

// IR tensor bindings for one EvidenceRoutingLayer in JointSchemaHead.
struct ClefEvidenceLayerTensorIds {
  ir::TensorId query_norm_weight;
  ir::TensorId query_norm_bias;
  ir::TensorId memory_norm_weight;
  ir::TensorId memory_norm_bias;
  ir::TensorId attention_in_proj_weight;
  ir::TensorId attention_in_proj_bias;
  ir::TensorId attention_out_proj_weight;
  ir::TensorId attention_out_proj_bias;
  ir::TensorId feedforward_norm_weight;
  ir::TensorId feedforward_norm_bias;
  ir::TensorId feedforward_0_weight;
  ir::TensorId feedforward_0_bias;
  ir::TensorId feedforward_3_weight;
  ir::TensorId feedforward_3_bias;
};

// IR tensor bindings for one TransformerDecoderLayer in JointSchemaHead.
struct ClefDecoderLayerTensorIds {
  ir::TensorId norm1_weight;
  ir::TensorId norm1_bias;
  ir::TensorId self_attn_in_proj_weight;
  ir::TensorId self_attn_in_proj_bias;
  ir::TensorId self_attn_out_proj_weight;
  ir::TensorId self_attn_out_proj_bias;
  ir::TensorId norm2_weight;
  ir::TensorId norm2_bias;
  ir::TensorId multihead_attn_in_proj_weight;
  ir::TensorId multihead_attn_in_proj_bias;
  ir::TensorId multihead_attn_out_proj_weight;
  ir::TensorId multihead_attn_out_proj_bias;
  ir::TensorId norm3_weight;
  ir::TensorId norm3_bias;
  ir::TensorId linear1_weight;
  ir::TensorId linear1_bias;
  ir::TensorId linear2_weight;
  ir::TensorId linear2_bias;
};

// IR output tensor IDs for one question's decision logits and probabilities.
struct ClefQuestionOutputTensorIds {
  ir::TensorId logits;
  ir::TensorId probabilities;
};

// Complete IR graph plan for Clef's JointSchemaHead component over llmp::ir::Graph.
struct ClefJointHeadGraphPlan {
  ir::Graph graph;

  // Step inputs:
  ir::TensorId hidden_states;      // F32 [hidden_size, seq_len]
  ir::TensorId input_ids;          // I32 [seq_len]
  ir::TensorId question_type_ids;  // I32 [num_questions]

  // Backbone lexical embedding table weight:
  ir::TensorId output_embedding_table;  // F32 [hidden_size, vocab_size]

  // JointSchemaHead weights (122 tensors):
  ir::TensorId hidden_norm_weight;
  ir::TensorId hidden_norm_bias;
  ir::TensorId memory_projection_weight;
  ir::TensorId question_projection_weight;
  ir::TensorId option_question_projection_weight;
  ir::TensorId global_projection_weight;
  ir::TensorId option_context_projection_weight;
  ir::TensorId option_lexical_projection_weight;
  ir::TensorId type_embedding_weight;
  std::vector<ClefEvidenceLayerTensorIds> evidence_layers;
  ir::TensorId option_summary_norm_weight;
  ir::TensorId option_summary_norm_bias;
  std::vector<ClefDecoderLayerTensorIds> layers;
  ir::TensorId field_norm_weight;
  ir::TensorId field_norm_bias;
  ir::TensorId option_norm_weight;
  ir::TensorId option_norm_bias;
  ir::TensorId residual_scorer_0_weight;
  ir::TensorId residual_scorer_0_bias;
  ir::TensorId residual_scorer_3_weight;
  ir::TensorId residual_scorer_3_bias;
  ir::TensorId prior_logit_scale;
  ir::TensorId joint_logit_scale;
  ir::TensorId residual_gate;

  // Per-question outputs:
  std::vector<ClefQuestionOutputTensorIds> question_outputs;
};

// Builds the JointSchemaHead component graph over llmp::ir::Builder for a given record's spans.
std::expected<ClefJointHeadGraphPlan, std::string> BuildClefJointHeadGraph(
    const ClefHeadConfig& config, std::uint32_t seq_len, const ClefEncodedRecord& record,
    std::size_t vocab_size);

// Builds, verifies, and executes the JointSchemaHead IR graph for a single record.
std::expected<ClefRecordDecision, std::string> ExecuteClefJointHeadGraph(
    const ClefJointHeadWeights& weights, const ClefHeadConfig& config,
    std::span<const float> hidden_states, std::uint32_t seq_len,
    std::span<const std::int32_t> input_ids, const ClefEncodedRecord& record,
    std::span<const float> output_embedding_table, std::size_t vocab_size);

// Builds, verifies, and executes the JointSchemaHead IR graph for a batch of records.
std::expected<std::vector<ClefRecordDecision>, std::string> ExecuteClefJointHeadGraphBatch(
    const ClefJointHeadWeights& weights, const ClefHeadConfig& config,
    std::span<const ClefBatchItem> batch, std::span<const float> output_embedding_table,
    std::size_t vocab_size);

}  // namespace llmp::model
