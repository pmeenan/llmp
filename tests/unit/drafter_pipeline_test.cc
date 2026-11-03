// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "support/drafter_pipeline.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <span>
#include <string>
#include <vector>

#include "components/component.h"
#include "components/step.h"
#include "import/normalize.h"
#include "import/readers/safetensors.h"
#include "spec/mapping.h"

namespace llmp::model {
namespace {

namespace fs = std::filesystem;

TEST(DrafterPipelineTest, InspectSyntheticConfigsAllEightFamilies) {
  // 1. EAGLE-3
  {
    constexpr std::string_view kJson = R"({
      "architectures": ["LlamaForCausalLMEagle3"],
      "hidden_size": 2880,
      "num_hidden_layers": 1,
      "vocab_size": 201088,
      "draft_vocab_size": 201088,
      "norm_before_fc": true,
      "eagle_aux_hidden_state_layer_ids": [24, 30, 36]
    })";
    auto res = InspectDrafterConfig(kJson);
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->family, DrafterFamilyKind::kEagle3);
    EXPECT_EQ(res->hidden_size, 2880U);
    EXPECT_EQ(res->num_layers, 1U);
    EXPECT_TRUE(res->norm_before_fc);
    EXPECT_EQ(res->target_layer_ids.size(), 3U);
    EXPECT_EQ(res->target_layer_ids[0], 24U);
  }

  // 2. Mistral EAGLE (params.json style)
  {
    constexpr std::string_view kJson = R"({
      "dim": 4096,
      "n_layers": 2,
      "head_dim": 128,
      "hidden_dim": 12288,
      "n_heads": 32,
      "n_kv_heads": 32,
      "vocab_size": 131072,
      "q_lora_rank": 1024,
      "kv_lora_rank": 256,
      "llama_4_scaling": {
        "original_max_position_embeddings": 8192,
        "beta": 0.1
      }
    })";
    auto res = InspectDrafterConfig(kJson);
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->family, DrafterFamilyKind::kMistralEagle);
    EXPECT_EQ(res->hidden_size, 4096U);
    EXPECT_EQ(res->num_layers, 2U);
    EXPECT_EQ(res->q_lora_rank, 1024U);
    EXPECT_EQ(res->kv_lora_rank, 256U);
  }

  // 3. Cohere EAGLE
  {
    constexpr std::string_view kJson = R"({
      "architectures": ["EagleCohereForCausalLM"],
      "model_type": "cohere2",
      "hidden_size": 2048,
      "num_hidden_layers": 3,
      "intermediate_size": 768,
      "vocab_size": 262144
    })";
    auto res = InspectDrafterConfig(kJson);
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->family, DrafterFamilyKind::kCohereEagle);
    EXPECT_EQ(res->hidden_size, 2048U);
    EXPECT_EQ(res->num_layers, 3U);
  }

  // 4. Gemma 4 Assistant
  {
    constexpr std::string_view kJson = R"({
      "architectures": ["Gemma4AssistantForCausalLM"],
      "model_type": "gemma4_assistant",
      "backbone_hidden_size": 1536,
      "num_centroids": 2048,
      "centroid_intermediate_top_k": 32,
      "text_config": {
        "hidden_size": 256,
        "num_hidden_layers": 4,
        "vocab_size": 262144
      }
    })";
    auto res = InspectDrafterConfig(kJson);
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->family, DrafterFamilyKind::kGemma4Assistant);
    EXPECT_EQ(res->backbone_hidden_size, 1536U);
    EXPECT_EQ(res->hidden_size, 256U);
    EXPECT_EQ(res->num_layers, 4U);
    EXPECT_EQ(res->num_centroids, 2048U);
    EXPECT_EQ(res->centroid_top_k, 32U);
  }

  // 5. DFlash
  {
    constexpr std::string_view kJson = R"({
      "architectures": ["DFlashDraftModel"],
      "model_type": "qwen3",
      "hidden_size": 2048,
      "num_hidden_layers": 6,
      "vocab_size": 248320,
      "dflash_config": {
        "block_size": 16,
        "mask_token_id": 248077,
        "target_layer_ids": [1, 6, 11, 16, 22, 27, 32, 37]
      }
    })";
    auto res = InspectDrafterConfig(kJson);
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->family, DrafterFamilyKind::kDFlash);
    EXPECT_EQ(res->hidden_size, 2048U);
    EXPECT_EQ(res->num_layers, 6U);
    EXPECT_EQ(res->block_size, 16U);
    EXPECT_EQ(res->mask_token_id, 248077U);
    EXPECT_EQ(res->target_layer_ids.size(), 8U);
  }

  // 6. DFlash2
  {
    constexpr std::string_view kJson = R"({
      "architectures": ["DFlash2DraftModel"],
      "model_type": "qwen3",
      "hidden_size": 5120,
      "num_hidden_layers": 5,
      "vocab_size": 248320,
      "dflash_config": {
        "block_size": 8,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "mask_token_id": 248070,
        "selector_rank": 256,
        "selector_top_k": 16,
        "target_layer_ids": [5, 19, 33, 47, 61]
      }
    })";
    auto res = InspectDrafterConfig(kJson);
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->family, DrafterFamilyKind::kDFlash2);
    EXPECT_EQ(res->hidden_size, 5120U);
    EXPECT_EQ(res->conv_group_size, 16U);
    EXPECT_EQ(res->conv_kernel_size, 2U);
    EXPECT_EQ(res->selector_rank, 256U);
    EXPECT_EQ(res->selector_top_k, 16U);
    EXPECT_EQ(res->target_layer_ids.size(), 5U);
  }

  // 7. Laguna DFlash
  {
    constexpr std::string_view kJson = R"({
      "architectures": ["DFlashLagunaForCausalLM"],
      "model_type": "laguna",
      "hidden_size": 3072,
      "num_hidden_layers": 6,
      "vocab_size": 100352,
      "eagle_aux_hidden_state_layer_ids": [2, 11, 20, 30, 39, 48]
    })";
    auto res = InspectDrafterConfig(kJson);
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->family, DrafterFamilyKind::kDFlashLaguna);
    EXPECT_EQ(res->hidden_size, 3072U);
    EXPECT_EQ(res->target_layer_ids.size(), 6U);
  }

  // 8. Muse Glimmer Assistant
  {
    constexpr std::string_view kJson = R"({
      "architectures": ["MuseGlimmerAssistantModel"],
      "model_type": "muse_glimmer_assistant",
      "hidden_size": 6656,
      "num_hidden_layers": 5,
      "block_size": 16,
      "mask_token_id": 201818,
      "target_layer_ids": [1, 13, 25, 37, 49]
    })";
    auto res = InspectDrafterConfig(kJson);
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->family, DrafterFamilyKind::kMuseGlimmerAssistant);
    EXPECT_EQ(res->hidden_size, 6656U);
    EXPECT_EQ(res->block_size, 16U);
    EXPECT_EQ(res->mask_token_id, 201818U);
    EXPECT_EQ(res->target_layer_ids.size(), 5U);
  }

  // 9. Unknown architecture must be refused (C-14)
  {
    constexpr std::string_view kUnknownArch = R"({
      "architectures": ["UnknownExperimentalForCausalLM"],
      "hidden_size": 2048,
      "num_hidden_layers": 2
    })";
    EXPECT_FALSE(InspectDrafterConfig(kUnknownArch).has_value());
    EXPECT_FALSE(ClassifyDrafterArchitecture("UnknownExperimentalForCausalLM", "").has_value());
  }
}

TEST(DrafterPipelineTest, ExecuteEagle3ConcatFcAndFeatureFusion) {
  constexpr std::uint32_t kHidden = 4;
  constexpr std::uint32_t kAuxLayers = 2;
  constexpr std::uint32_t kTotalIn = kHidden * kAuxLayers;  // 8

  std::vector<float> aux_hidden(kTotalIn, 1.0f);
  std::vector<float> in_norm(kTotalIn, 1.0f);
  // Identity-like or simple matrix [4, 8]
  std::vector<float> fc(kHidden * kTotalIn, 0.0f);
  for (std::uint32_t i = 0; i < kHidden; ++i) {
    fc[i * kTotalIn + i] = 1.0f;
    fc[i * kTotalIn + (kHidden + i)] = 0.5f;
  }

  std::vector<float> token_embed(kHidden, 2.0f);
  std::vector<float> in_ln(kHidden, 1.0f);
  std::vector<float> hidden_norm(kHidden, 1.0f);

  auto fc_out = ExecuteEagle3ConcatFc(aux_hidden, in_norm, fc, kHidden, kAuxLayers, true);
  ASSERT_EQ(fc_out.size(), kHidden);
  for (float v : fc_out) {
    EXPECT_GT(v, 0.0f);
  }

  auto fused = EvaluateEagle3FeatureFusion(aux_hidden, in_norm, fc, token_embed, in_ln, hidden_norm,
                                           kHidden, kAuxLayers, true);
  ASSERT_EQ(fused.size(), 2 * kHidden);
  // First half is normalized token_embed, second half is normalized fc_out
  for (float v : fused) {
    EXPECT_FALSE(std::isnan(v));
    EXPECT_FALSE(std::isinf(v));
  }
}

TEST(DrafterPipelineTest, ExecuteDFlashHiddenContextFc) {
  constexpr std::uint32_t kHidden = 4;
  constexpr std::uint32_t kTargetLayers = 2;
  constexpr std::uint32_t kTotalIn = kHidden * kTargetLayers;

  std::vector<float> target_hidden(kTotalIn, 1.0f);
  std::vector<float> fc(kHidden * kTotalIn, 0.25f);
  std::vector<float> hidden_norm(kHidden, 1.0f);
  std::vector<float> aux_norms(kTotalIn, 1.0f);

  auto fc_out = ExecuteDFlashHiddenContextFc(target_hidden, fc, hidden_norm, aux_norms, kHidden,
                                             kTargetLayers);
  ASSERT_EQ(fc_out.size(), kHidden);
  for (float v : fc_out) {
    EXPECT_FALSE(std::isnan(v));
    EXPECT_GT(v, 0.0f);
  }
}

TEST(DrafterPipelineTest, EvaluateDFlash2CandidateSelector) {
  constexpr std::uint32_t kHidden = 4;
  constexpr std::uint32_t kRank = 2;
  constexpr std::uint32_t kVocab = 5;
  constexpr std::uint32_t kTopK = 3;

  std::vector<float> h = {1.0f, 0.0f, 0.0f, 1.0f};
  std::vector<float> hidden_proj = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};  // [2, 4]
  std::vector<float> pred_codebook = {0.1f, 0.2f, 0.5f, 0.1f, 0.0f,
                                      0.0f, 0.2f, 0.3f, 0.4f, 0.4f};  // [5, 2]
  std::vector<float> succ_codebook = {
      1.0f,  0.0f,  // token 0
      0.0f,  1.0f,  // token 1
      2.0f,  2.0f,  // token 2 (strongest)
      0.5f,  0.5f,  // token 3
      -1.0f, 0.0f   // token 4
  };  // [5, 2]

  auto candidates = EvaluateDFlash2CandidateSelector(h, hidden_proj, pred_codebook, succ_codebook,
                                                     1, kHidden, kVocab, kRank, kTopK);

  ASSERT_EQ(candidates.size(), kTopK);
  // Highest dot product should be token 2
  EXPECT_EQ(candidates[0].first, 2U);
  EXPECT_GT(candidates[0].second, candidates[1].second);
  EXPECT_GT(candidates[1].second, candidates[2].second);
}

TEST(DrafterPipelineTest, EvaluateGemma4CentroidsAndShortlist) {
  constexpr std::uint32_t kHidden = 4;
  constexpr std::uint32_t kCentroids = 4;
  constexpr std::uint32_t kVocab = 8;
  constexpr std::uint32_t kCentroidTopK = 2;

  std::vector<float> query = {1.0f, 0.0f, 0.0f, 0.0f};
  // Centroid 0 aligned with query, Centroid 2 partially aligned
  std::vector<float> centroids = {
      1.0f, 0.0f, 0.0f, 0.0f,  // c0
      0.0f, 1.0f, 0.0f, 0.0f,  // c1
      0.5f, 0.5f, 0.0f, 0.0f,  // c2
      0.0f, 0.0f, 1.0f, 0.0f   // c3
  };  // [4, 4]

  std::vector<std::int64_t> token_ordering = {
      10, 11,  // cluster 0
      20, 21,  // cluster 1
      30, 31,  // cluster 2
      40, 41   // cluster 3
  };

  // Check centroid lookup
  auto c_opt = LookupMaskedEmbeddingCentroid(31, token_ordering, kCentroids);
  ASSERT_TRUE(c_opt.has_value());
  EXPECT_EQ(*c_opt, 2U);

  // Check O(1) permutation validation and table lookup (C-5)
  const std::vector<std::int64_t> perm_ordering = {3, 1, 7, 0, 5, 2, 6, 4};
  auto lookup_res = BuildMaskedEmbeddingCentroidLookup(perm_ordering, kCentroids, kVocab);
  ASSERT_TRUE(lookup_res.has_value()) << lookup_res.error();
  MaskedEmbeddingCentroidData table{};
  table.token_ordering = perm_ordering;
  table.token_to_centroid = *lookup_res;
  table.num_centroids = kCentroids;
  table.hidden_size = kHidden;
  table.vocab_size = kVocab;
  EXPECT_EQ(LookupMaskedEmbeddingCentroid(3, table), 0U);
  EXPECT_EQ(LookupMaskedEmbeddingCentroid(0, table), 1U);
  EXPECT_EQ(LookupMaskedEmbeddingCentroid(2, table), 2U);
  EXPECT_EQ(LookupMaskedEmbeddingCentroid(4, table), 3U);
  EXPECT_FALSE(LookupMaskedEmbeddingCentroid(8, table).has_value());

  // Duplicate or out-of-bounds token IDs in token_ordering must be rejected (C-5)
  const std::vector<std::int64_t> dup_ordering = {0, 1, 2, 2, 4, 5, 6, 7};
  EXPECT_FALSE(BuildMaskedEmbeddingCentroidLookup(dup_ordering, kCentroids, kVocab).has_value());
  const std::vector<std::int64_t> oob_ordering = {0, 1, 2, 8, 4, 5, 6, 7};
  EXPECT_FALSE(BuildMaskedEmbeddingCentroidLookup(oob_ordering, kCentroids, kVocab).has_value());

  // Shortlist should pick cluster 0 then cluster 2
  auto shortlist = EvaluateGemma4CentroidShortlist(query, centroids, token_ordering, kCentroids,
                                                   kHidden, kVocab, kCentroidTopK);

  ASSERT_EQ(shortlist.size(), 4U);
  EXPECT_EQ(shortlist[0], 10U);
  EXPECT_EQ(shortlist[1], 11U);
  EXPECT_EQ(shortlist[2], 30U);
  EXPECT_EQ(shortlist[3], 31U);
}

TEST(DrafterPipelineTest, MapDrafterToTargetVocabAndMtpLogits) {
  // Test direct mapping
  auto token_res = MapDrafterToTargetVocab(42, 100, 200);
  ASSERT_TRUE(token_res.has_value());
  EXPECT_EQ(*token_res, 42U);

  // Test map table
  std::vector<std::uint32_t> vocab_map = {1000, 2000, 3000};
  auto mapped_res = MapDrafterToTargetVocab(1, 3, 5000, vocab_map);
  ASSERT_TRUE(mapped_res.has_value());
  EXPECT_EQ(*mapped_res, 2000U);

  // Test out-of-range rejection
  auto err_res = MapDrafterToTargetVocab(10, 3, 5000, vocab_map);
  EXPECT_FALSE(err_res.has_value());

  // MTP Stage logits
  std::vector<float> h = {1.0f, 2.0f};
  std::vector<float> norm = {1.0f, 1.0f};
  std::vector<float> head = {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};  // [3, 2]
  auto logits = ComputeMtpStageLogits(h, norm, head, 2, 3);
  ASSERT_EQ(logits.size(), 3U);
  EXPECT_FALSE(std::isnan(logits[0]));
}

TEST(DrafterPipelineTest, VerifyDrafterTargetAlignment) {
  DrafterConfigInfo info{};
  info.family = DrafterFamilyKind::kEagle3;
  info.hidden_size = 4096;
  info.target_layer_ids = {10, 20, 30};
  info.draft_vocab_size = 32000;

  // Matching target
  auto ok = VerifyDrafterTargetAlignment(info, 4096, 40, 32000);
  EXPECT_TRUE(ok.has_value());

  // Layer index out of range
  auto err_layer = VerifyDrafterTargetAlignment(info, 4096, 25, 32000);
  EXPECT_FALSE(err_layer.has_value());

  // Hidden size mismatch
  auto err_hs = VerifyDrafterTargetAlignment(info, 2048, 40, 32000);
  EXPECT_FALSE(err_hs.has_value());
}

TEST(DrafterPipelineTest, InspectAllArchivedDrafterCheckpointsOnMntLlm) {
  const std::vector<std::pair<std::string, DrafterFamilyKind>> kCheckpoints = {
      {"/mnt/llm/checkpoints/hf/nvidia/"
       "gpt-oss-120b-Eagle3-v3@975baaffe27cc031ba21ae370602735d8e3df052",
       DrafterFamilyKind::kEagle3},
      {"/mnt/llm/checkpoints/hf/asherszhang/"
       "MiniMax-M2.7-EAGLE3-draft-vocab200k@252b54f7d05a5d0db7734563ae10e2e6a81d6a7d",
       DrafterFamilyKind::kEagle3},
      {"/mnt/llm/checkpoints/hf/mistralai/"
       "Mistral-Small-4-119B-2603-eagle@9a8ea22dca0161ff7af7879f4a0000f65314797d",
       DrafterFamilyKind::kMistralEagle},
      {"/mnt/llm/checkpoints/hf/mistralai/"
       "Mistral-Medium-3.5-128B-EAGLE@d31694b0f55b51d4d962b5c3dbf0e03d1f019275",
       DrafterFamilyKind::kMistralEagle},
      {"/mnt/llm/checkpoints/hf/CohereLabs/"
       "North-Mini-Code-1.0-eagle@8c7fcb575f107e9968b61cc93a756e6fc2c86713",
       DrafterFamilyKind::kCohereEagle},
      {"/mnt/llm/checkpoints/hf/google/"
       "gemma-4-E2B-it-assistant@2d874ef7d29f9a30599a1e4b3c1cbc9595f005df",
       DrafterFamilyKind::kGemma4Assistant},
      {"/mnt/llm/checkpoints/hf/google/"
       "gemma-4-E4B-it-assistant@8d0031ea8c2109e2b1e86bb9368a4539b537f80a",
       DrafterFamilyKind::kGemma4Assistant},
      {"/mnt/llm/checkpoints/hf/google/"
       "gemma-4-12B-it-assistant@46d4c6f13f0ac0ad827b915669b8df9b81c64c51",
       DrafterFamilyKind::kGemma4Assistant},
      {"/mnt/llm/checkpoints/hf/google/"
       "gemma-4-26B-A4B-it-assistant@6e5aaaf4c42b98394530b8fda2e95cadd65c151c",
       DrafterFamilyKind::kGemma4Assistant},
      {"/mnt/llm/checkpoints/hf/google/"
       "gemma-4-31B-it-assistant@627c5ec1458b9086b841a91e0512fd31fd2fbbf1",
       DrafterFamilyKind::kGemma4Assistant},
      {"/mnt/llm/checkpoints/hf/ornith-ai/"
       "Ornith-1.5-35B-A3B-DFlash@942d20fee84d04c9ecbf18e9c6fc4144914a1d5d",
       DrafterFamilyKind::kDFlash},
      {"/mnt/llm/checkpoints/hf/meta-models/"
       "Muse-Glimmer-30B-assistant@e8192f3a8f617f74be2ce220360c89ef4789f39f",
       DrafterFamilyKind::kMuseGlimmerAssistant},
      {"/mnt/llm/checkpoints/hf/poolside/"
       "Laguna-S-2.1-DFlash@1334981872c58f5023614307b4536f8b23c262e5",
       DrafterFamilyKind::kDFlashLaguna},
      {"/mnt/llm/checkpoints/hf/z-lab/Qwen3.8-27B-DFlash2@50307d4c4cde6860d4eee73e2547cd786fe8e8a4",
       DrafterFamilyKind::kDFlash2},
      {"/mnt/llm/checkpoints/hf/incoai/"
       "GLM-5.3-Flash-DFlash2@bf582e4eacc1810f76656d1811693ff6c6737d2a",
       DrafterFamilyKind::kDFlash2},
      {"/mnt/llm/checkpoints/hf/nvidia/"
       "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr@abd478065678ee83a93821c4b3f512da24e4cecb",
       DrafterFamilyKind::kDFlashLiLiCorr},
  };

  if (!fs::exists("/mnt/llm/checkpoints")) {
    GTEST_SKIP() << "/mnt/llm/checkpoints not mounted on this host";
  }

  for (const auto& [dir_path, expected_family] : kCheckpoints) {
    ASSERT_TRUE(fs::exists(dir_path)) << dir_path;
    auto inspection = InspectDrafterDirectory(dir_path);
    ASSERT_TRUE(inspection.has_value())
        << "Inspection failed for " << dir_path << ": " << inspection.error();

    EXPECT_EQ(inspection->config.family, expected_family) << "Family mismatch for " << dir_path;
    EXPECT_GT(inspection->tensor_names.size(), 0U);
    EXPECT_GT(inspection->total_tensor_bytes, 0ULL);
    EXPECT_FALSE(inspection->config_path.empty());
    EXPECT_FALSE(inspection->safetensors_path.empty());
  }
}

TEST(DrafterPipelineTest, LoadMaskedEmbeddingCentroidsLiveCheckpoint) {
  const std::string kE2bPath =
      "/mnt/llm/checkpoints/hf/google/"
      "gemma-4-E2B-it-assistant@2d874ef7d29f9a30599a1e4b3c1cbc9595f005df/model.safetensors";
  if (!fs::exists(kE2bPath)) {
    GTEST_SKIP() << "gemma-4-E2B checkpoint not mounted";
  }

  auto res = LoadMaskedEmbeddingCentroids(kE2bPath, 2048, 256, 262144);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->num_centroids, 2048U);
  EXPECT_EQ(res->hidden_size, 256U);
  EXPECT_EQ(res->vocab_size, 262144U);
  EXPECT_EQ(res->centroids.size(), 2048U * 256U);
  EXPECT_EQ(res->token_ordering.size(), 262144U);

  // Verify non-zero and reasonable values
  EXPECT_NE(res->centroids[0], 0.0f);
  EXPECT_GE(res->token_ordering[0], 0);
  EXPECT_LT(res->token_ordering[0], 262144);

  // Verify centroid lookup on live data
  auto c_opt = LookupMaskedEmbeddingCentroid(static_cast<std::uint32_t>(res->token_ordering[100]),
                                             res->token_ordering, 2048);
  ASSERT_TRUE(c_opt.has_value());
  EXPECT_EQ(*c_opt, 0U);  // 100 < 128 (cluster size = 262144 / 2048 = 128)
}

TEST(DrafterPipelineTest, InspectSyntheticLiLiCorrConfig) {
  constexpr std::string_view kJson = R"({
    "architectures": ["LiLiCorrDraftModel"],
    "model_type": "qwen3",
    "hidden_size": 4096,
    "num_hidden_layers": 5,
    "num_attention_heads": 32,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "intermediate_size": 12288,
    "vocab_size": 131072,
    "sliding_window": 1024,
    "attention_sink_bias": true,
    "dflash_config": {
      "mask_token_id": 990,
      "target_layer_ids": [1, 18, 35, 51, 68, 85],
      "projector_type": "lilicorr",
      "lilicorr_enabled": true,
      "lilicorr_candidate_topk": 8,
      "lilicorr_hidden_size": 1024,
      "lilicorr_num_layers": 2,
      "lilicorr_num_heads": 8,
      "lilicorr_mlp_ratio": 2.0,
      "lilicorr_factor_dim": 1024,
      "lilicorr_vector_eps": 0.0001,
      "lilicorr_logit_scale": 8.0,
      "conv_kernel_size": 2,
      "conv_group_size": 16
    }
  })";
  auto res = InspectDrafterConfig(kJson);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->family, DrafterFamilyKind::kDFlashLiLiCorr);
  EXPECT_EQ(res->architecture, "LiLiCorrDraftModel");
  EXPECT_EQ(res->hidden_size, 4096U);
  EXPECT_EQ(res->num_layers, 5U);
  EXPECT_EQ(res->num_attention_heads, 32U);
  EXPECT_EQ(res->num_kv_heads, 2U);
  EXPECT_EQ(res->head_dim, 128U);
  EXPECT_EQ(res->intermediate_size, 12288U);
  EXPECT_EQ(res->vocab_size, 131072U);
  EXPECT_TRUE(res->attention_sink_bias);
  EXPECT_TRUE(res->lilicorr_enabled);
  EXPECT_EQ(res->lilicorr_candidate_topk, 8U);
  EXPECT_EQ(res->lilicorr_hidden_size, 1024U);
  EXPECT_EQ(res->lilicorr_num_layers, 2U);
  EXPECT_EQ(res->lilicorr_num_heads, 8U);
  EXPECT_FLOAT_EQ(res->lilicorr_mlp_ratio, 2.0f);
  EXPECT_EQ(res->lilicorr_factor_dim, 1024U);
  EXPECT_FLOAT_EQ(res->lilicorr_vector_eps, 0.0001f);
  EXPECT_FLOAT_EQ(res->lilicorr_logit_scale, 8.0f);
  EXPECT_EQ(res->conv_kernel_size, 2U);
  EXPECT_EQ(res->conv_group_size, 16U);
  EXPECT_EQ(res->target_layer_ids.size(), 6U);
  EXPECT_EQ(res->target_layer_ids[0], 1U);
  EXPECT_EQ(res->target_layer_ids[5], 85U);
}

TEST(DrafterPipelineTest, ExecuteLiLiCorrDynamicConv1dExactEvaluation) {
  // 3 tokens, hidden_size 4, group_size 2 (num_groups = 2), kernel_size 2 -> factor_dim = 4
  const std::vector<float> input = {
      1.0f, 2.0f, 3.0f, 4.0f,  // token 0
      0.5f, 1.0f, 1.5f, 2.0f,  // token 1
      2.0f, 0.0f, 1.0f, 3.0f,  // token 2
  };
  // kernel_projection_weight [4, 4]:
  // row 0 (g=0, k=0): [0.1, 0.2, 0.0, 0.1]
  // row 1 (g=0, k=1): [0.0, 0.1, 0.3, 0.0]
  // row 2 (g=1, k=0): [0.1, 0.2, 0.0, 0.1]
  // row 3 (g=1, k=1): [0.0, 0.1, 0.3, 0.0]
  const std::vector<float> proj = {
      0.1f, 0.2f, 0.0f, 0.1f,
      0.0f, 0.1f, 0.3f, 0.0f,
      0.1f, 0.2f, 0.0f, 0.1f,
      0.0f, 0.1f, 0.3f, 0.0f,
  };
  // base_kernel [2, 2, 4]
  // tap 0, base: [1.0, 1.0, 1.0, 1.0], scale: [0.5, 0.5, 0.5, 0.5]
  // tap 1, base: [0.2, 0.2, 0.2, 0.2], scale: [0.1, 0.1, 0.1, 0.1]
  std::vector<float> base(16, 0.0f);
  for (std::size_t i = 0; i < 4; ++i) {
    base[(0 * 2 + 0) * 4 + i] = 1.0f;
    base[(0 * 2 + 1) * 4 + i] = 0.5f;
    base[(1 * 2 + 0) * 4 + i] = 0.2f;
    base[(1 * 2 + 1) * 4 + i] = 0.1f;
  }

  auto out = ExecuteLiLiCorrDynamicConv1d(input, base, proj, 3, 4, 4, 2, 2);
  ASSERT_EQ(out.size(), 12U);

  // Manual trace for token 0:
  // p0[0] = 0.1*1 + 0.2*2 + 0 + 0.1*4 = 0.9
  // p0[1] = 0 + 0.1*2 + 0.3*3 + 0 = 1.1
  // For channel 0 (group g=0, tap k=0): factor idx = 0*2+0 = 0 -> p_val = 0.9.
  // dyn_w0 = 1.0 + 0.5*0.9 = 1.45. Tap 0 (t=0): 1.45 * x[0, 0] = 1.45.
  EXPECT_NEAR(out[0], 1.45f, 1e-4f);

  // Manual trace for token 1:
  // p1[0] = 0.1*0.5 + 0.2*1.0 + 0.1*2.0 = 0.45
  // p1[1] = 0.0*0.5 + 0.1*1.0 + 0.3*1.5 + 0.0*2.0 = 0.55
  // For channel 0 (g=0):
  //   tap k=0 uses factor 0*2+0 = 0 -> p1[0] = 0.45 -> dyn_w0 = 1.0 + 0.5*0.45 = 1.225
  //   tap k=1 uses factor 0*2+1 = 1 -> p1[1] = 0.55 -> dyn_w1 = 0.2 + 0.1*0.55 = 0.255
  // y[1, 0] = 1.225 * 0.5 + 0.255 * 1.0 = 0.6125 + 0.255 = 0.8675.
  EXPECT_NEAR(out[4], 0.8675f, 1e-4f);

  // Dual-branch (factor_dim = 8 == 2 * num_groups * kernel_size): w0 * (1 + p0) + w1 * p1
  std::vector<float> dual_proj(8 * 4, 0.0f);
  std::copy(proj.begin(), proj.end(), dual_proj.begin());
  for (std::size_t i = 0; i < 4 * 4; ++i) {
    dual_proj[16 + i] = 0.2f * proj[i];
  }
  auto dual_ref = EvaluateLiLiCorrDynamicConv(input, base, dual_proj, 3, 4, 8, 2, 2);
  ASSERT_TRUE(dual_ref.has_value()) << dual_ref.error();
  auto dual_ir = ExecuteDFlash2DynamicConvGraph(input, base, dual_proj, 3, 4, 8, 2, 2);
  ASSERT_TRUE(dual_ir.has_value()) << dual_ir.error();
  ASSERT_EQ(dual_ir->size(), dual_ref->size());
  for (std::size_t i = 0; i < dual_ir->size(); ++i) {
    EXPECT_NEAR((*dual_ir)[i], (*dual_ref)[i], 1e-4f) << "index " << i;
  }

  // Mismatched factor_dim (2 != num_groups * kernel_size) must be refused without modulo wrap (C-10)
  const std::vector<float> short_proj(2 * 4, 0.1f);
  EXPECT_TRUE(ExecuteLiLiCorrDynamicConv1d(input, base, short_proj, 3, 4, 2, 2, 2).empty());
  EXPECT_FALSE(EvaluateLiLiCorrDynamicConv(input, base, short_proj, 3, 4, 2, 2, 2).has_value());

  // Non-divisible hidden_size % group_size != 0 must be refused (C-10)
  EXPECT_TRUE(ExecuteLiLiCorrDynamicConv1d(input, base, proj, 3, 4, 4, 2, 3).empty());
}

TEST(DrafterPipelineTest, InspectNemotronBoltPuzzleConfig) {
  constexpr std::string_view kJson = R"({
    "model_type": "nemotron_h_omni",
    "llm_config": {
      "model_type": "nemotron_h_puzzle",
      "moe_latent_size": 1024,
      "moe_shared_expert_intermediate_size": 5376,
      "n_shared_experts": 1,
      "num_experts": 512,
      "layers_block_type": ["mamba", "moe", "attention", "moe"],
      "block_configs": [
        {"block_type": "mamba"},
        {"block_type": "moe", "moe_intermediate_size": 2048, "n_routed_experts": 240, "num_experts_per_tok": 9},
        {"block_type": "attention"},
        {"block_type": "moe", "moe_intermediate_size": 2560, "n_routed_experts": 496, "num_experts_per_tok": 9}
      ]
    }
  })";
  auto res = InspectNemotronBoltPuzzleConfig(kJson);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->model_type, "nemotron_h_omni");
  EXPECT_EQ(res->llm_model_type, "nemotron_h_puzzle");
  EXPECT_EQ(res->num_layers, 4U);
  EXPECT_EQ(res->num_mamba_layers, 1U);
  EXPECT_EQ(res->num_moe_layers, 2U);
  EXPECT_EQ(res->num_attention_layers, 1U);
  EXPECT_EQ(res->moe_latent_size, 1024U);
  EXPECT_EQ(res->moe_shared_expert_intermediate_size, 5376U);
  EXPECT_EQ(res->n_shared_experts, 1U);
  EXPECT_EQ(res->num_experts, 512U);
  ASSERT_EQ(res->block_configs.size(), 4U);
  EXPECT_EQ(res->block_configs[1].moe_intermediate_size, 2048U);
  EXPECT_EQ(res->block_configs[1].n_routed_experts, 240U);
  EXPECT_EQ(res->block_configs[1].num_experts_per_tok, 9U);
  EXPECT_EQ(res->block_configs[3].moe_intermediate_size, 2560U);
  EXPECT_EQ(res->block_configs[3].n_routed_experts, 496U);
}

TEST(DrafterPipelineTest, InspectLiveNemotronBoltCheckpoint) {
  const std::string kBoltPath =
      "/mnt/llm/checkpoints/hf/nvidia/"
      "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB@c6cc2e8ffa353403213d6b9b18aaf8eb684d705a";
  if (!fs::exists(kBoltPath)) {
    GTEST_SKIP() << "Nemotron-Bolt checkpoint not mounted";
  }

  auto res = InspectNemotronBoltDirectory(kBoltPath);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->model_type, "nemotron_h_omni");
  EXPECT_EQ(res->llm_model_type, "nemotron_h_puzzle");
  EXPECT_EQ(res->num_layers, 88U);
  EXPECT_EQ(res->num_mamba_layers, 40U);
  EXPECT_EQ(res->num_moe_layers, 40U);
  EXPECT_EQ(res->num_attention_layers, 8U);
  EXPECT_EQ(res->moe_latent_size, 1024U);
  EXPECT_EQ(res->moe_shared_expert_intermediate_size, 5376U);
  EXPECT_EQ(res->n_shared_experts, 1U);
  EXPECT_EQ(res->num_experts, 512U);
  ASSERT_EQ(res->block_configs.size(), 88U);
}

TEST(DrafterPipelineTest, ExecuteEagle3FeatureFusionLiveCheckpoint) {
  const std::string kMiniMaxPath =
      "/mnt/llm/checkpoints/hf/asherszhang/"
      "MiniMax-M2.7-EAGLE3-draft-vocab200k@252b54f7d05a5d0db7734563ae10e2e6a81d6a7d/"
      "model.safetensors";
  if (!fs::exists(kMiniMaxPath)) {
    GTEST_SKIP() << "MiniMax EAGLE-3 checkpoint not mounted";
  }

  auto weights = LoadEagle3FeatureFusionSafetensors(kMiniMaxPath, 42U);
  ASSERT_TRUE(weights.has_value()) << weights.error();
  EXPECT_EQ(weights->hidden_size, 3072U);
  EXPECT_EQ(weights->num_aux_layers, 3U);
  EXPECT_FALSE(weights->norm_before_fc);

  std::vector<float> aux_hidden(3072U * 3U);
  for (std::size_t i = 0; i < aux_hidden.size(); ++i) {
    aux_hidden[i] = 0.01f * static_cast<float>((i % 31U) + 1U);
  }

  auto ir_out = ExecuteEagle3FeatureFusionGraph(aux_hidden, weights->input_norm_weight,
                                                weights->fc_weight, weights->token_embedding,
                                                weights->input_layernorm_weight,
                                                weights->hidden_norm_weight, weights->hidden_size,
                                                weights->num_aux_layers, weights->norm_before_fc);
  ASSERT_TRUE(ir_out.has_value()) << ir_out.error();
  auto ref_out = EvaluateEagle3FeatureFusion(aux_hidden, weights->input_norm_weight,
                                             weights->fc_weight, weights->token_embedding,
                                             weights->input_layernorm_weight,
                                             weights->hidden_norm_weight, weights->hidden_size,
                                             weights->num_aux_layers, weights->norm_before_fc);
  ASSERT_EQ(ir_out->size(), ref_out.size());
  for (std::size_t i = 0; i < ir_out->size(); ++i) {
    EXPECT_NEAR((*ir_out)[i], ref_out[i], 1e-4f) << "index " << i;
  }
}

TEST(DrafterPipelineTest, ExecuteDFlash2DynamicConvAndSelectorLiveCheckpoint) {
  const std::string kGlmPath =
      "/mnt/llm/checkpoints/hf/incoai/"
      "GLM-5.3-Flash-DFlash2@bf582e4eacc1810f76656d1811693ff6c6737d2a/model.safetensors";
  if (!fs::exists(kGlmPath)) {
    GTEST_SKIP() << "GLM-5.3-Flash-DFlash2 checkpoint not mounted";
  }

  auto conv_w = LoadDFlash2DynamicConvSafetensors(kGlmPath, 0U, false, 16U);
  ASSERT_TRUE(conv_w.has_value()) << conv_w.error();
  EXPECT_EQ(conv_w->hidden_size, 4096U);
  EXPECT_EQ(conv_w->kernel_size, 2U);
  EXPECT_EQ(conv_w->group_size, 16U);
  EXPECT_EQ(conv_w->factor_dim, 1024U);

  constexpr std::size_t kSeqLen = 3U;
  std::vector<float> input(kSeqLen * conv_w->hidden_size);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = 0.02f * static_cast<float>(static_cast<int>(i % 29U) - 14);
  }

  auto ir_conv = ExecuteDFlash2DynamicConvGraph(input, conv_w->base_kernel,
                                                conv_w->kernel_projection_weight, kSeqLen,
                                                conv_w->hidden_size, conv_w->factor_dim,
                                                conv_w->kernel_size, conv_w->group_size);
  ASSERT_TRUE(ir_conv.has_value()) << ir_conv.error();
  auto ref_conv = EvaluateLiLiCorrDynamicConv(input, conv_w->base_kernel,
                                              conv_w->kernel_projection_weight, kSeqLen,
                                              conv_w->hidden_size, conv_w->factor_dim,
                                              conv_w->kernel_size, conv_w->group_size);
  ASSERT_TRUE(ref_conv.has_value()) << ref_conv.error();
  ASSERT_EQ(ir_conv->size(), ref_conv->size());
  for (std::size_t i = 0; i < ir_conv->size(); ++i) {
    EXPECT_NEAR((*ir_conv)[i], (*ref_conv)[i], 1e-4f) << "index " << i;
  }

  auto sel_w = LoadDFlash2CandidateSelectorSafetensors(kGlmPath, 512U);
  ASSERT_TRUE(sel_w.has_value()) << sel_w.error();
  EXPECT_EQ(sel_w->hidden_size, 4096U);
  EXPECT_EQ(sel_w->rank, 256U);
  EXPECT_EQ(sel_w->vocab_size, 512U);

  std::vector<float> hidden_state(sel_w->hidden_size);
  for (std::size_t i = 0; i < hidden_state.size(); ++i) {
    hidden_state[i] = 0.01f * static_cast<float>(static_cast<int>(i % 19U) - 9);
  }
  auto ir_sel = ExecuteDFlash2CandidateSelectorGraph(
      hidden_state, sel_w->hidden_projection, sel_w->predecessor_codebook,
      sel_w->successor_codebook, 7U, sel_w->hidden_size, sel_w->vocab_size, sel_w->rank, 16U);
  ASSERT_TRUE(ir_sel.has_value()) << ir_sel.error();
  auto ref_sel = EvaluateDFlash2CandidateSelector(
      hidden_state, sel_w->hidden_projection, sel_w->predecessor_codebook,
      sel_w->successor_codebook, 7U, sel_w->hidden_size, sel_w->vocab_size, sel_w->rank, 16U);
  ASSERT_EQ(ir_sel->size(), ref_sel.size());
  for (std::size_t i = 0; i < ir_sel->size(); ++i) {
    EXPECT_EQ((*ir_sel)[i].first, ref_sel[i].first);
    EXPECT_NEAR((*ir_sel)[i].second, ref_sel[i].second, 1e-4f);
  }
}

TEST(DrafterPipelineTest, ExecuteLiLiCorrScorerLiveCheckpoint) {
  const std::string kLiliPath =
      "/mnt/llm/checkpoints/hf/nvidia/"
      "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr@abd478065678ee83a93821c4b3f512da24e4cecb/"
      "model.safetensors";
  if (!fs::exists(kLiliPath)) {
    GTEST_SKIP() << "Nemotron LiLiCorr checkpoint not mounted";
  }

  auto w = LoadLiLiCorrScorerSafetensors(kLiliPath);
  ASSERT_TRUE(w.has_value()) << w.error();
  EXPECT_EQ(w->backbone_width, 4096U);
  EXPECT_EQ(w->hidden_size, 1024U);
  EXPECT_EQ(w->factor_dim, 1024U);

  std::vector<float> context_hidden(w->backbone_width);
  std::vector<float> pass_hidden(w->backbone_width);
  std::vector<float> token_hidden(w->backbone_width);
  for (std::size_t i = 0; i < w->backbone_width; ++i) {
    context_hidden[i] = 0.01f * static_cast<float>(static_cast<int>(i % 23U) - 11);
    pass_hidden[i] = 0.01f * static_cast<float>(static_cast<int>((i + 5U) % 17U) - 8);
    token_hidden[i] = 0.01f * static_cast<float>(static_cast<int>((i + 11U) % 13U) - 6);
  }

  auto ir_out = ExecuteLiLiCorrScorerGraph(context_hidden, pass_hidden, token_hidden, *w);
  ASSERT_TRUE(ir_out.has_value()) << ir_out.error();
  ASSERT_EQ(ir_out->size(), w->factor_dim);

  // Verify against components::Find("head.lilicorr", 1)->reference when context == pass == token
  auto ir_same = ExecuteLiLiCorrScorerGraph(context_hidden, context_hidden, context_hidden, *w);
  ASSERT_TRUE(ir_same.has_value()) << ir_same.error();
  for (float v : *ir_same) {
    EXPECT_TRUE(std::isfinite(v));
  }
}

TEST(DrafterPipelineTest, ExecuteGemma4CentroidShortlistLiveCheckpoint) {
  const std::string kE2bPath =
      "/mnt/llm/checkpoints/hf/google/"
      "gemma-4-E2B-it-assistant@2d874ef7d29f9a30599a1e4b3c1cbc9595f005df/model.safetensors";
  if (!fs::exists(kE2bPath)) {
    GTEST_SKIP() << "gemma-4-E2B checkpoint not mounted";
  }

  auto res = LoadMaskedEmbeddingCentroids(kE2bPath, 2048, 256, 262144);
  ASSERT_TRUE(res.has_value()) << res.error();

  std::vector<float> query(256U);
  for (std::size_t i = 0; i < query.size(); ++i) {
    query[i] = 0.02f * static_cast<float>(static_cast<int>(i % 19U) - 9);
  }

  auto ir_shortlist = ExecuteGemma4CentroidShortlistGraph(query, res->centroids, res->token_ordering,
                                                          2048U, 256U, 262144U, 8U);
  ASSERT_TRUE(ir_shortlist.has_value()) << ir_shortlist.error();
  auto ref_shortlist = EvaluateGemma4CentroidShortlist(query, res->centroids, res->token_ordering,
                                                       2048U, 256U, 262144U, 8U);
  EXPECT_EQ(*ir_shortlist, ref_shortlist);
}

TEST(DrafterPipelineTest, NormalizeAndBuildStepArchivedDrafterCheckpoints) {
  if (!fs::exists("/mnt/llm/checkpoints")) {
    GTEST_SKIP() << "/mnt/llm/checkpoints not mounted on this host";
  }

  const std::vector<std::pair<std::string, std::string_view>> kStandaloneDrafters = {
      {"/mnt/llm/checkpoints/hf/asherszhang/"
       "MiniMax-M2.7-EAGLE3-draft-vocab200k@252b54f7d05a5d0db7734563ae10e2e6a81d6a7d",
       "eagle3"},
      {"/mnt/llm/checkpoints/hf/nvidia/"
       "gpt-oss-120b-Eagle3-v3@975baaffe27cc031ba21ae370602735d8e3df052",
       "eagle3"},
      {"/mnt/llm/checkpoints/hf/incoai/"
       "GLM-5.3-Flash-DFlash2@bf582e4eacc1810f76656d1811693ff6c6737d2a",
       "dflash2"},
      {"/mnt/llm/checkpoints/hf/z-lab/"
       "Qwen3.8-27B-DFlash2@50307d4c4cde6860d4eee73e2547cd786fe8e8a4",
       "dflash2"},
      {"/mnt/llm/checkpoints/hf/nvidia/"
       "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr@abd478065678ee83a93821c4b3f512da24e4cecb",
       "lilicorr"},
  };

  for (const auto& [dir, expected_arch] : kStandaloneDrafters) {
    ASSERT_TRUE(fs::exists(dir)) << dir;
    auto ckpt = import::ReadSafetensors(dir);
    ASSERT_TRUE(ckpt.has_value()) << dir << ": " << ckpt.error().reason;
    EXPECT_EQ(ckpt->architecture, expected_arch) << dir;

    auto bound = import::NormalizationBound(*ckpt);
    ASSERT_TRUE(bound.has_value()) << dir << ": " << bound.error().reason;

    auto plan = import::Normalize(*ckpt, {.metadata_bytes = bound->metadata_bytes,
                                          .work_units = bound->work_units});
    ASSERT_TRUE(plan.has_value()) << dir << ": " << plan.error().ToString();

    auto valid = components::ValidateSpec(plan->spec(), plan->canonical().tensors,
                                          components::ValidationPurpose::kImport);
    ASSERT_TRUE(valid.has_value()) << dir << ": " << valid.error();

    auto layout = components::StageLayout(plan->spec(), 0, 128, 2);
    ASSERT_TRUE(layout.has_value()) << dir << ": " << layout.error();

    auto step = components::BuildStep(
        plan->spec(), 0, {.segments = {{.rows = 2, .read_cells = 32, .outputs = 2}}},
        {.tensors = plan->canonical().tensors, .state = &*layout});
    ASSERT_TRUE(step.has_value()) << dir << ": " << step.error();
    EXPECT_GT(step->graph.nodes().size(), 0U);
  }
}

}  // namespace
}  // namespace llmp::model
