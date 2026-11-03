// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// LTX-2.5 video VAE transformer stage IR graph builder and reference executor
// over llmp::ir::Builder (D-107, D-128).

#ifndef LLMP_MODEL_VIDEO_PIPELINE_H_
#define LLMP_MODEL_VIDEO_PIPELINE_H_

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "ir/graph.h"
#include "ir/op.h"

namespace llmp::model {

struct Ltx25VideoVaeStageWeights {
  std::uint32_t latent_channels = 128;
  std::uint32_t hidden_size = 2048;
  std::uint32_t num_heads = 32;
  std::uint32_t head_dim = 64;
  std::uint32_t intermediate_size = 8192;

  std::vector<float> conv_in_weight;  // [2048, 128]
  std::vector<float> conv_in_bias;    // [2048]
  std::vector<float> norm1_weight;    // [2048]
  std::vector<float> qkv_weight;      // [6144, 2048]
  std::vector<float> qkv_bias;        // [6144]
  std::vector<float> q_norm_weight;   // [64]
  std::vector<float> k_norm_weight;   // [64]
  std::vector<float> proj_weight;     // [2048, 2048]
  std::vector<float> proj_bias;       // [2048]
  std::vector<float> norm2_weight;    // [2048]
  std::vector<float> w_gate_weight;   // [8192, 2048]
  std::vector<float> w_up_weight;     // [8192, 2048]
  std::vector<float> w_down_weight;   // [2048, 8192]
};

struct Ltx25VideoVaeStageGraphPlan {
  ir::Graph graph;

  // Step input:
  ir::TensorId latents;  // F32 [latent_channels, num_tokens]

  // Weights:
  ir::TensorId conv_in_weight;
  ir::TensorId conv_in_bias;
  ir::TensorId norm1_weight;
  ir::TensorId qkv_weight;
  ir::TensorId qkv_bias;
  ir::TensorId q_norm_weight;
  ir::TensorId k_norm_weight;
  ir::TensorId proj_weight;
  ir::TensorId proj_bias;
  ir::TensorId norm2_weight;
  ir::TensorId w_gate_weight;
  ir::TensorId w_up_weight;
  ir::TensorId w_down_weight;

  // Outputs:
  ir::TensorId conv_in_output;  // F32 [hidden_size, num_tokens]
  ir::TensorId stage_output;    // F32 [hidden_size, num_tokens]
};

std::expected<Ltx25VideoVaeStageGraphPlan, std::string> BuildLtx25VideoVaeStageGraph(
    std::uint32_t num_tokens, std::uint32_t latent_channels = 128, std::uint32_t hidden_size = 2048,
    std::uint32_t num_heads = 32, std::uint32_t head_dim = 64,
    std::uint32_t intermediate_size = 8192, float norm_eps = 1e-6f);

struct Ltx25VideoVaeStageExecutionResult {
  std::vector<float> conv_in_output;
  std::vector<float> stage_output;
};

std::expected<Ltx25VideoVaeStageExecutionResult, std::string> ExecuteLtx25VideoVaeStageGraph(
    const Ltx25VideoVaeStageWeights& weights, std::span<const float> latents,
    std::uint32_t num_tokens, float norm_eps = 1e-6f);

}  // namespace llmp::model

#endif  // LLMP_MODEL_VIDEO_PIPELINE_H_
