// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "model/drafter_pipeline.h"

namespace llmp::model {

enum class DrafterFamilyKind : std::uint8_t {
  kEagle3,
  kMistralEagle,
  kCohereEagle,
  kGemma4Assistant,
  kDFlash,
  kDFlash2,
  kDFlashLaguna,
  kDFlashLiLiCorr,
  kMuseGlimmerAssistant,
};

// Configuration parameters extracted from a drafter checkpoint's config.json or params.json.
struct DrafterConfigInfo {
  DrafterFamilyKind family = DrafterFamilyKind::kEagle3;
  std::string architecture;
  std::uint32_t num_layers = 0;
  std::uint32_t hidden_size = 0;
  std::uint32_t backbone_hidden_size = 0;
  std::uint32_t intermediate_size = 0;
  std::uint32_t num_attention_heads = 0;
  std::uint32_t num_kv_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t vocab_size = 0;
  std::uint32_t draft_vocab_size = 0;
  std::uint32_t block_size = 0;
  std::uint32_t mask_token_id = 0;
  std::vector<std::uint32_t> target_layer_ids;
  bool norm_before_fc = false;
  std::uint32_t conv_group_size = 0;
  std::uint32_t conv_kernel_size = 0;
  std::uint32_t selector_rank = 0;
  std::uint32_t selector_top_k = 0;
  std::uint32_t num_centroids = 0;
  std::uint32_t centroid_top_k = 0;
  std::uint32_t q_lora_rank = 0;
  std::uint32_t kv_lora_rank = 0;
  bool lilicorr_enabled = false;
  std::uint32_t lilicorr_candidate_topk = 0;
  std::uint32_t lilicorr_hidden_size = 0;
  std::uint32_t lilicorr_num_layers = 0;
  std::uint32_t lilicorr_num_heads = 0;
  float lilicorr_mlp_ratio = 0.0f;
  std::uint32_t lilicorr_factor_dim = 0;
  float lilicorr_vector_eps = 1e-4f;
  float lilicorr_logit_scale = 1.0f;
  bool attention_sink_bias = false;
};

// Result of inspecting a drafter directory and its safetensors weights.
struct DrafterInspectionResult {
  DrafterConfigInfo config;
  std::string config_path;
  std::string safetensors_path;
  std::vector<std::string> tensor_names;
  std::uint64_t total_tensor_bytes = 0;
};

// Gemma 4 Masked Embedding Centroid weights and token permutation table.
struct MaskedEmbeddingCentroidData {
  std::vector<float> centroids;                  // [num_centroids * hidden_size]
  std::vector<std::int64_t> token_ordering;      // [vocab_size]
  std::vector<std::uint32_t> token_to_centroid;  // [vocab_size] O(1) lookup table
  std::uint32_t num_centroids = 0;
  std::uint32_t hidden_size = 0;
  std::uint32_t vocab_size = 0;
};
using MaskedEmbeddingCentroidTable = MaskedEmbeddingCentroidData;

// Classifies a drafter architecture / model_type pair, refusing unknown architectures.
std::expected<DrafterFamilyKind, std::string> ClassifyDrafterArchitecture(
    std::string_view architecture, std::string_view model_type = "");

// Inspects and parses config.json or Mistral params.json text across all 8 drafter families.
std::expected<DrafterConfigInfo, std::string> InspectDrafterConfig(std::string_view json_text);

// Inspects a safetensors file header and verifies required weights, projections, norms and shapes.
std::expected<DrafterInspectionResult, std::string> InspectDrafterSafetensorsHeader(
    std::string_view safetensors_path, const DrafterConfigInfo& info);

// Inspects an entire drafter checkpoint directory, finding config and safetensors and validating
// all.
std::expected<DrafterInspectionResult, std::string> InspectDrafterDirectory(
    std::string_view dir_path);

// Validates a token_ordering permutation and builds an O(1) token_to_centroid lookup vector.
std::expected<std::vector<std::uint32_t>, std::string> BuildMaskedEmbeddingCentroidLookup(
    std::span<const std::int64_t> token_ordering, std::uint32_t num_centroids,
    std::uint32_t vocab_size);

// Loads masked embedding centroids and token ordering permutation from a Gemma 4 safetensors file.
std::expected<MaskedEmbeddingCentroidData, std::string> LoadMaskedEmbeddingCentroids(
    std::string_view safetensors_path, std::uint32_t num_centroids, std::uint32_t hidden_size,
    std::uint32_t vocab_size);

// Finds which centroid cluster (0 .. num_centroids - 1) contains a given token_id in O(1) via
// precomputed table, or validates and maps from token_ordering.
std::optional<std::uint32_t> LookupMaskedEmbeddingCentroid(
    std::uint32_t token_id, const MaskedEmbeddingCentroidData& table);
std::optional<std::uint32_t> LookupMaskedEmbeddingCentroid(
    std::uint32_t token_id, std::span<const std::int64_t> token_ordering,
    std::uint32_t num_centroids);

// Gathers candidate vocabulary token IDs from the top-k scoring centroids.
std::vector<std::uint32_t> EvaluateGemma4CentroidShortlist(
    std::span<const float> query_vec, std::span<const float> centroids_weight,
    std::span<const std::int64_t> token_ordering, std::uint32_t num_centroids,
    std::uint32_t hidden_size, std::uint32_t vocab_size, std::uint32_t centroid_top_k);

// Executes EAGLE-3 auxiliary hidden states fusion through optional input norm and FC projection.
std::vector<float> ExecuteEagle3ConcatFc(std::span<const float> aux_hidden_states,
                                         std::span<const float> input_norm_weight,
                                         std::span<const float> fc_weight,
                                         std::uint32_t hidden_size, std::uint32_t num_aux_layers,
                                         bool norm_before_fc, float eps = 1e-5f);

// Fuses EAGLE-3 auxiliary target hidden states, then normalizes and concatenates with token
// embedding.
std::vector<float> EvaluateEagle3FeatureFusion(
    std::span<const float> aux_hidden_states, std::span<const float> input_norm_weight,
    std::span<const float> fc_weight, std::span<const float> token_embed,
    std::span<const float> input_layernorm_weight, std::span<const float> hidden_norm_weight,
    std::uint32_t hidden_size, std::uint32_t num_aux_layers, bool norm_before_fc,
    float eps = 1e-5f);

// Executes DFlash hidden context projection with optional per-layer aux norms and hidden norm.
std::vector<float> ExecuteDFlashHiddenContextFc(std::span<const float> target_hidden_states,
                                                std::span<const float> fc_weight,
                                                std::span<const float> hidden_norm_weight,
                                                std::span<const float> aux_norms_weights,
                                                std::uint32_t hidden_size,
                                                std::uint32_t num_target_layers, float eps = 1e-6f);

// Computes low-rank Markov candidate scores and returns top-k candidate token IDs and scores.
std::vector<std::pair<std::uint32_t, float>> EvaluateDFlash2CandidateSelector(
    std::span<const float> h, std::span<const float> hidden_proj_weight,
    std::span<const float> pred_codebook, std::span<const float> succ_codebook,
    std::uint32_t prev_token, std::uint32_t hidden_size, std::uint32_t vocab_size,
    std::uint32_t rank, std::uint32_t top_k);

// Maps a drafter vocabulary token ID to the target model vocabulary.
std::expected<std::uint32_t, std::string> MapDrafterToTargetVocab(
    std::uint32_t draft_token, std::uint32_t draft_vocab_size, std::uint32_t target_vocab_size,
    std::span<const std::uint32_t> vocab_map = {});

// Computes Multi-Token Prediction (MTP) stage logits from hidden state via RMSNorm and output head.
std::vector<float> ComputeMtpStageLogits(std::span<const float> hidden_state,
                                         std::span<const float> norm_weight,
                                         std::span<const float> head_weight,
                                         std::uint32_t hidden_size, std::uint32_t vocab_size,
                                         float eps = 1e-6f);

// Verifies compatibility between drafter configuration and target model parameters.
std::expected<void, std::string> VerifyDrafterTargetAlignment(const DrafterConfigInfo& drafter,
                                                              std::uint32_t target_hidden_size,
                                                              std::uint32_t target_num_layers,
                                                              std::uint32_t target_vocab_size);

// Validates and executes DFlash2 / LiLiCorr dynamic grouped causal 1D convolution.
// Rejects mismatched factor_dim (must be num_groups * kernel_size or 2 * num_groups * kernel_size
// where num_groups = hidden_size / group_size).
std::expected<std::vector<float>, std::string> EvaluateLiLiCorrDynamicConv(
    std::span<const float> input_sequence, std::span<const float> base_kernel,
    std::span<const float> kernel_projection_weight, std::uint32_t num_tokens,
    std::uint32_t hidden_size, std::uint32_t factor_dim, std::uint32_t kernel_size = 2,
    std::uint32_t group_size = 16);

// Executes LiLiCorr dynamic depthwise 1D temporal convolution (causal kernel size = 2)
// over an input sequence of tokens [num_tokens, hidden_size].
std::vector<float> ExecuteLiLiCorrDynamicConv1d(std::span<const float> input_sequence,
                                                std::span<const float> base_kernel,
                                                std::span<const float> kernel_projection_weight,
                                                std::uint32_t num_tokens, std::uint32_t hidden_size,
                                                std::uint32_t factor_dim = 1024,
                                                std::uint32_t kernel_size = 2,
                                                std::uint32_t group_size = 16);
inline std::vector<float> ExecuteLiLiCorrDynamicConv(
    std::span<const float> input_sequence, std::span<const float> base_kernel,
    std::span<const float> kernel_projection_weight, std::uint32_t num_tokens,
    std::uint32_t hidden_size, std::uint32_t factor_dim = 1024, std::uint32_t kernel_size = 2,
    std::uint32_t group_size = 16) {
  return ExecuteLiLiCorrDynamicConv1d(input_sequence, base_kernel, kernel_projection_weight,
                                      num_tokens, hidden_size, factor_dim, kernel_size, group_size);
}

// Per-layer block configuration in Nemotron-Bolt puzzle architectures.
struct NemotronBoltBlockConfig {
  std::string block_type;  // "mamba", "moe", "attention"
  std::uint32_t moe_intermediate_size = 0;
  std::uint32_t n_routed_experts = 0;
  std::uint32_t num_experts_per_tok = 0;
};

// Configuration information for Nemotron-Bolt (nemotron_h_puzzle) hybrid models.
struct NemotronBoltConfigInfo {
  std::string model_type;
  std::string llm_model_type;
  std::uint32_t num_layers = 0;
  std::uint32_t num_mamba_layers = 0;
  std::uint32_t num_moe_layers = 0;
  std::uint32_t num_attention_layers = 0;
  std::uint32_t moe_latent_size = 0;
  std::uint32_t moe_shared_expert_intermediate_size = 0;
  std::uint32_t n_shared_experts = 0;
  std::uint32_t num_experts = 0;
  std::vector<std::string> layers_block_type;
  std::vector<NemotronBoltBlockConfig> block_configs;
};

// Inspects and parses config.json of a Nemotron-Bolt puzzle model.
std::expected<NemotronBoltConfigInfo, std::string> InspectNemotronBoltPuzzleConfig(
    std::string_view json_text);

// Inspects a Nemotron-Bolt checkpoint directory, validating its puzzle config and shards.
std::expected<NemotronBoltConfigInfo, std::string> InspectNemotronBoltDirectory(
    std::string_view dir_path);

// -----------------------------------------------------------------------------
// Production IR Graph Builders, Reference Executor Runners & Safetensors Loaders
// -----------------------------------------------------------------------------

struct Eagle3FeatureFusionWeights {
  std::uint32_t hidden_size = 0;
  std::uint32_t num_aux_layers = 0;
  bool norm_before_fc = false;
  std::vector<float> input_norm_weight;
  std::vector<float> fc_weight;
  std::vector<float> token_embedding;
  std::vector<float> input_layernorm_weight;
  std::vector<float> hidden_norm_weight;
};

std::expected<Eagle3FeatureFusionWeights, std::string> LoadEagle3FeatureFusionSafetensors(
    std::string_view safetensors_path, std::uint32_t token_id = 1);


struct DFlash2DynamicConvWeights {
  std::uint32_t hidden_size = 0;
  std::uint32_t kernel_size = 0;
  std::uint32_t group_size = 0;
  std::uint32_t factor_dim = 0;
  std::vector<float> base_kernel;
  std::vector<float> kernel_projection_weight;
};

std::expected<DFlash2DynamicConvWeights, std::string> LoadDFlash2DynamicConvSafetensors(
    std::string_view safetensors_path, std::uint32_t layer_index = 0, bool mlp_branch = false,
    std::uint32_t group_size = 16);


struct DFlash2CandidateSelectorWeights {
  std::uint32_t hidden_size = 0;
  std::uint32_t rank = 0;
  std::uint32_t vocab_size = 0;
  std::vector<float> hidden_projection;
  std::vector<float> predecessor_codebook;
  std::vector<float> successor_codebook;
};

std::expected<DFlash2CandidateSelectorWeights, std::string> LoadDFlash2CandidateSelectorSafetensors(
    std::string_view safetensors_path, std::uint32_t max_vocab_rows = 2048);


std::expected<LiLiCorrScorerWeights, std::string> LoadLiLiCorrScorerSafetensors(
    std::string_view safetensors_path);

}  // namespace llmp::model
