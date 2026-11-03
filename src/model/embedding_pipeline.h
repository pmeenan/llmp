// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ir/graph.h"
#include "ir/op.h"

namespace llmp::model {

// Check if a target dimension is a supported Matryoshka dimension for EmbeddingGemma2 (128, 256,
// 512, 768).
inline constexpr bool IsSupportedMatryoshkaDim(std::uint32_t dim) {
  return dim == 128 || dim == 256 || dim == 512 || dim == 768;
}

// Weights for EmbeddingGemma 2's final RMSNorm and [768, 512] embedding projection head.
struct EmbeddingGemma2HeadWeights {
  std::uint32_t hidden_dim = 512;
  std::uint32_t embedding_dim = 768;
  std::vector<float> norm_weight;                  // [hidden_dim] (language_model.norm.weight)
  std::vector<float> embedding_projection_weight;  // [embedding_dim * hidden_dim]
};

// Builds normalized [1, seq_len] mean-pooling weights from an attention mask.
std::expected<std::vector<float>, std::string> BuildEmbeddingPoolWeights(
    std::span<const std::uint8_t> attention_mask, std::uint32_t seq_len);

// IR graph plan for EmbeddingGemma 2's pooling + [768, 512] linear projection + Matryoshka L2
// normalization head over llmp::ir::Graph.
struct EmbeddingGemma2HeadGraphPlan {
  ir::Graph graph;

  // Step inputs:
  ir::TensorId hidden_states;  // F32 [hidden_dim, seq_len]
  ir::TensorId pool_weights;   // F32 [1, seq_len]

  // Weights:
  ir::TensorId norm_weight;        // Optional F32 [hidden_dim] (valid when apply_rms_norm == true)
  ir::TensorId projection_weight;  // F32 [hidden_dim, embedding_dim]

  // Outputs:
  ir::TensorId pooled_output;      // F32 [hidden_dim, 1]
  ir::TensorId projected_output;   // F32 [embedding_dim, 1]
  ir::TensorId normalized_output;  // F32 [target_dim, 1]
};

// Builds the EmbeddingGemma 2 head component graph over llmp::ir::Builder.
std::expected<EmbeddingGemma2HeadGraphPlan, std::string> BuildEmbeddingGemma2HeadGraph(
    std::uint32_t seq_len, std::uint32_t hidden_dim, std::uint32_t embedding_dim,
    std::uint32_t target_dim, bool apply_rms_norm = false, float norm_eps = 1e-6F,
    float l2_eps = 1e-12F);

// Builds, verifies, and executes the EmbeddingGemma 2 head IR graph.
std::expected<std::vector<float>, std::string> ExecuteEmbeddingGemma2HeadGraph(
    const EmbeddingGemma2HeadWeights& weights, std::span<const float> hidden_states,
    std::span<const std::uint8_t> attention_mask, std::uint32_t seq_len, std::uint32_t target_dim,
    bool apply_rms_norm = false, float norm_eps = 1e-6F, float l2_eps = 1e-12F);

}  // namespace llmp::model
