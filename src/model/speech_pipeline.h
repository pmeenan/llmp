// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Speech audio tokenizer SnakeBeta causal Conv1d residual block IR graph
// builder and reference executor over llmp::ir::Builder (D-107, D-128).

#ifndef LLMP_MODEL_SPEECH_PIPELINE_H_
#define LLMP_MODEL_SPEECH_PIPELINE_H_

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "ir/graph.h"
#include "ir/op.h"

namespace llmp::model {

struct SpeechTokenizerResBlockWeights {
  std::uint32_t in_channels = 1024;
  std::uint32_t pre_out_channels = 1536;
  std::uint32_t res_channels = 768;
  std::uint32_t kernel_size = 7;

  std::vector<float> decoder_0_conv_weight;  // [1536, 1024, 7]
  std::vector<float> decoder_0_conv_bias;    // [1536]
  std::vector<float> act1_alpha;             // [768]
  std::vector<float> act1_beta;              // [768]
  std::vector<float> conv1_weight;           // [768, 768, 7]
  std::vector<float> conv1_bias;             // [768]
  std::vector<float> act2_alpha;             // [768]
  std::vector<float> act2_beta;              // [768]
  std::vector<float> conv2_weight;           // [768, 768, 1]
  std::vector<float> conv2_bias;             // [768]
};

struct SpeechTokenizerResBlockGraphPlan {
  ir::Graph graph;

  // Step input:
  ir::TensorId latent_codes;  // F32 [num_frames, 1, in_channels, 1]

  // Weights:
  ir::TensorId decoder_0_conv_weight;
  ir::TensorId decoder_0_conv_bias;
  ir::TensorId act1_alpha;
  ir::TensorId act1_beta;
  ir::TensorId conv1_weight;
  ir::TensorId conv1_bias;
  ir::TensorId act2_alpha;
  ir::TensorId act2_beta;
  ir::TensorId conv2_weight;
  ir::TensorId conv2_bias;

  // Outputs:
  ir::TensorId pre_conv_output;  // F32 [num_frames, 1, pre_out_channels, 1]
  ir::TensorId residual_output;  // F32 [num_frames, 1, res_channels, 1]
};

std::expected<SpeechTokenizerResBlockGraphPlan, std::string> BuildSpeechTokenizerResBlockGraph(
    std::uint32_t num_frames, std::uint32_t in_channels = 1024,
    std::uint32_t pre_out_channels = 1536, std::uint32_t res_channels = 768,
    std::uint32_t kernel_size = 7);

std::expected<std::vector<float>, std::string> ExecuteSpeechTokenizerResBlockGraph(
    const SpeechTokenizerResBlockWeights& weights, std::span<const float> latent_codes,
    std::uint32_t num_frames);

}  // namespace llmp::model

#endif  // LLMP_MODEL_SPEECH_PIPELINE_H_
