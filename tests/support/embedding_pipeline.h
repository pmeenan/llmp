// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace llmp::model {

// Configuration parameters inspected and validated from google/embeddinggemma-2 config.json.
struct EmbeddingGemma2ConfigInfo {
  std::string model_type;
  std::uint32_t text_layers = 0;
  std::uint32_t text_hidden_size = 0;
  std::uint32_t text_intermediate_size = 0;
  std::uint32_t embedding_dim = 0;
  std::uint32_t ple_hidden_size = 0;
  std::uint32_t vocab_size = 0;
  std::uint32_t max_position_embeddings = 0;
  std::uint32_t sliding_window = 0;
  std::uint32_t sliding_head_dim = 0;
  std::uint32_t sliding_num_heads = 0;
  std::uint32_t sliding_num_kv_heads = 0;
  double sliding_rope_theta = 0.0;
  std::uint32_t full_head_dim = 0;
  std::uint32_t full_num_kv_heads = 0;
  double full_rope_theta = 0.0;
  std::vector<std::uint32_t> full_attention_layers;
  std::uint32_t vision_layers = 0;
  std::uint32_t vision_hidden_size = 0;
  std::uint32_t vision_patch_size = 0;
  std::uint32_t vision_pooling_kernel_size = 0;
  std::uint32_t vision_default_output_length = 0;
  std::uint32_t audio_layers = 0;
  std::uint32_t audio_hidden_size = 0;
  std::uint32_t audio_output_proj_dims = 0;
  std::uint32_t audio_chunk_size = 0;
  std::uint32_t audio_context_left = 0;
  std::uint32_t audio_conv_kernel_size = 0;
  std::uint32_t boi_token_id = 0;
  std::uint32_t eoi_token_id = 0;
  std::uint32_t image_token_id = 0;
  std::uint32_t boa_token_id = 0;
  std::uint32_t eoa_token_id = 0;
  std::uint32_t audio_token_id = 0;
  std::uint32_t video_token_id = 0;
};

// Check if a target dimension is a supported Matryoshka dimension for EmbeddingGemma2 (128, 256,
// 512, 768).
inline constexpr bool IsSupportedMatryoshkaDim(std::uint32_t dim) {
  return dim == 128 || dim == 256 || dim == 512 || dim == 768;
}

// Inspects and validates EmbeddingGemma 2 configuration JSON.
std::expected<EmbeddingGemma2ConfigInfo, std::string> InspectEmbeddingGemma2Config(
    std::string_view config_json);

// Resolves task prefix according to config_sentence_transformers.json rules.
std::expected<std::string, std::string> ResolveEmbeddingTaskPrefix(
    std::string_view task_name, std::string_view document_title = "");

// Mean-pools unmasked token hidden states: out[i] = (1 / N) * sum_{t, mask[t] != 0}
// hidden_states[t, i].
std::expected<std::vector<float>, std::string> MeanPoolHiddenStates(
    std::span<const float> hidden_states, std::span<const std::uint8_t> attention_mask,
    std::uint32_t seq_len, std::uint32_t hidden_dim);

// Applies linear projection: out[o] = sum_i projection_weight[o * hidden_dim + i] *
// pooled_hidden[i].
std::expected<std::vector<float>, std::string> ProjectMeanPooledEmbedding(
    std::span<const float> pooled_hidden, std::span<const float> projection_weight,
    std::uint32_t hidden_dim, std::uint32_t embedding_dim);

// Truncates to Matryoshka target_dim and applies L2 normalization: out = v / max(||v||_2, eps).
std::expected<std::vector<float>, std::string> TruncateAndNormalizeEmbedding(
    std::span<const float> embedding, std::uint32_t target_dim, float eps = 1e-12F);

// Computes cosine similarity between two vectors: dot(a, b) / (max(||a||, eps) * max(||b||, eps)).
std::expected<float, std::string> CosineSimilarity(std::span<const float> a,
                                                   std::span<const float> b, float eps = 1e-12F);

}  // namespace llmp::model
