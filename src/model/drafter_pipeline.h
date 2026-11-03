// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_MODEL_DRAFTER_PIPELINE_H_
#define LLMP_MODEL_DRAFTER_PIPELINE_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ir/graph.h"

namespace llmp::model {

struct Eagle3FeatureFusionGraph {
  ir::Graph graph;
  ir::TensorId aux_hidden_in{};
  ir::TensorId token_embed_in{};
  ir::TensorId input_norm_w{};
  ir::TensorId fc_w{};
  ir::TensorId input_ln_w{};
  ir::TensorId hidden_norm_w{};
  ir::TensorId fused_out{};
};

std::expected<Eagle3FeatureFusionGraph, std::string> BuildEagle3FeatureFusionGraph(
    std::uint32_t hidden_size, std::uint32_t num_aux_layers, bool norm_before_fc,
    float eps = 1e-5f);

std::expected<std::vector<float>, std::string> ExecuteEagle3FeatureFusionGraph(
    std::span<const float> aux_hidden_states, std::span<const float> input_norm_weight,
    std::span<const float> fc_weight, std::span<const float> token_embed,
    std::span<const float> input_layernorm_weight, std::span<const float> hidden_norm_weight,
    std::uint32_t hidden_size, std::uint32_t num_aux_layers, bool norm_before_fc,
    float eps = 1e-5f);

struct DFlash2DynamicConvGraph {
  ir::Graph graph;
  ir::TensorId input_seq{};
  ir::TensorId base_kernel_w{};
  ir::TensorId kernel_proj_w{};
  ir::TensorId output_seq{};
};

std::expected<DFlash2DynamicConvGraph, std::string> BuildDFlash2DynamicConvGraph(
    std::uint32_t num_tokens, std::uint32_t hidden_size, std::uint32_t factor_dim,
    std::uint32_t kernel_size = 2, std::uint32_t group_size = 16);

std::expected<std::vector<float>, std::string> ExecuteDFlash2DynamicConvGraph(
    std::span<const float> input_sequence, std::span<const float> base_kernel,
    std::span<const float> kernel_projection_weight, std::uint32_t num_tokens,
    std::uint32_t hidden_size, std::uint32_t factor_dim, std::uint32_t kernel_size = 2,
    std::uint32_t group_size = 16);

std::expected<std::vector<std::pair<std::uint32_t, float>>, std::string>
ExecuteDFlash2CandidateSelectorGraph(std::span<const float> h,
                                     std::span<const float> hidden_proj_weight,
                                     std::span<const float> pred_codebook,
                                     std::span<const float> succ_codebook,
                                     std::uint32_t prev_token, std::uint32_t hidden_size,
                                     std::uint32_t vocab_size, std::uint32_t rank,
                                     std::uint32_t top_k);

struct LiLiCorrScorerWeights {
  std::uint32_t backbone_width = 0;
  std::uint32_t hidden_size = 0;
  std::uint32_t factor_dim = 0;
  std::vector<float> context_proj_weight;
  std::vector<float> context_proj_bias;
  std::vector<float> pass_hidden_proj_weight;
  std::vector<float> pass_hidden_proj_bias;
  std::vector<float> token_proj_weight;
  std::vector<float> token_proj_bias;
  std::vector<float> factor_input_proj_weight;
  std::vector<float> factor_input_proj_bias;
  std::vector<float> in_head_weight;
  std::vector<float> in_head_bias;
  std::vector<float> output_norm_weight;
  std::vector<float> out_head_weight;
  std::vector<float> out_head_bias;
  std::vector<float> anchor_norm_weight;
  std::vector<float> anchor_out_head_weight;
  std::vector<float> anchor_out_head_bias;
};

std::expected<std::vector<float>, std::string> ExecuteLiLiCorrScorerGraph(
    std::span<const float> context_hidden, std::span<const float> pass_hidden,
    std::span<const float> token_hidden, const LiLiCorrScorerWeights& weights, float eps = 1e-6f);

std::expected<std::vector<std::uint32_t>, std::string> ExecuteGemma4CentroidShortlistGraph(
    std::span<const float> query_vec, std::span<const float> centroids_weight,
    std::span<const std::int64_t> token_ordering, std::uint32_t num_centroids,
    std::uint32_t hidden_size, std::uint32_t vocab_size, std::uint32_t centroid_top_k);

}  // namespace llmp::model

#endif  // LLMP_MODEL_DRAFTER_PIPELINE_H_
