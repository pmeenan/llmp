// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Gemma 4 vision tower layer and multimodal adapter IR graph builder and
// reference executor over llmp::ir::Builder (D-107, D-128).

#ifndef LLMP_MODEL_VISION_ENCODER_H_
#define LLMP_MODEL_VISION_ENCODER_H_

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "ir/graph.h"
#include "ir/op.h"

namespace llmp::model {

struct Gemma4VisionLayerWeights {
  std::uint32_t patch_dim = 768;
  std::uint32_t hidden_size = 768;
  std::uint32_t num_heads = 12;
  std::uint32_t head_dim = 64;
  std::uint32_t intermediate_size = 3072;
  std::uint32_t out_hidden_size = 1536;
  std::uint32_t max_position_buckets = 10240;

  std::vector<float> input_proj_weight;                  // [768, 768]
  std::vector<float> position_embedding_table;           // [2, 10240, 768]
  std::vector<float> input_layernorm_weight;             // [768]
  std::vector<float> q_proj_weight;                      // [768, 768]
  std::vector<float> k_proj_weight;                      // [768, 768]
  std::vector<float> v_proj_weight;                      // [768, 768]
  std::vector<float> o_proj_weight;                      // [768, 768]
  std::vector<float> q_norm_weight;                      // [64]
  std::vector<float> k_norm_weight;                      // [64]
  std::vector<float> post_attention_layernorm_weight;    // [768]
  std::vector<float> pre_feedforward_layernorm_weight;   // [768]
  std::vector<float> gate_proj_weight;                   // [3072, 768]
  std::vector<float> up_proj_weight;                     // [3072, 768]
  std::vector<float> down_proj_weight;                   // [768, 3072]
  std::vector<float> post_feedforward_layernorm_weight;  // [768]
  std::vector<float> embedding_projection_weight;        // [1536, 768]
};

struct Gemma4VisionGraphPlan {
  ir::Graph graph;

  // Step inputs:
  ir::TensorId patches;  // F32 [patch_dim, num_patches]
  ir::TensorId pos_y;    // I32 [num_patches]
  ir::TensorId pos_x;    // I32 [num_patches]

  // Weights:
  ir::TensorId input_proj_weight;
  ir::TensorId position_embedding_table;
  ir::TensorId input_layernorm_weight;
  ir::TensorId q_proj_weight;
  ir::TensorId k_proj_weight;
  ir::TensorId v_proj_weight;
  ir::TensorId o_proj_weight;
  ir::TensorId q_norm_weight;
  ir::TensorId k_norm_weight;
  ir::TensorId post_attention_layernorm_weight;
  ir::TensorId pre_feedforward_layernorm_weight;
  ir::TensorId gate_proj_weight;
  ir::TensorId up_proj_weight;
  ir::TensorId down_proj_weight;
  ir::TensorId post_feedforward_layernorm_weight;
  ir::TensorId embedding_projection_weight;

  // Outputs:
  ir::TensorId layer_output;      // F32 [hidden_size, num_patches]
  ir::TensorId projected_output;  // F32 [out_hidden_size, num_patches]
};

std::expected<Gemma4VisionGraphPlan, std::string> BuildGemma4VisionLayerAndAdapterGraph(
    std::uint32_t num_patches, std::uint32_t patch_dim = 768, std::uint32_t hidden_size = 768,
    std::uint32_t num_heads = 12, std::uint32_t head_dim = 64,
    std::uint32_t intermediate_size = 3072, std::uint32_t out_hidden_size = 1536,
    std::uint32_t max_position_buckets = 10240, float norm_eps = 1e-6f);

struct Gemma4VisionExecutionResult {
  std::vector<float> layer_output;
  std::vector<float> projected_output;
};

std::expected<Gemma4VisionExecutionResult, std::string> ExecuteGemma4VisionLayerAndAdapterGraph(
    const Gemma4VisionLayerWeights& weights, std::span<const float> patches,
    std::span<const float> pos_y, std::span<const float> pos_x, std::uint32_t num_patches,
    float norm_eps = 1e-6f);

}  // namespace llmp::model

#endif  // LLMP_MODEL_VISION_ENCODER_H_
