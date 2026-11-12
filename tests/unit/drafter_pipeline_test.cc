// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "support/drafter_pipeline.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "components/component.h"
#include "components/step.h"
#include "format/encoding.h"
#include "import/normalize.h"
#include "import/reader.h"
#include "import/readers/safetensors.h"
#include "spec/mapping.h"
#include "spec/spec.h"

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

constexpr std::string_view kGptOssEagle3 =
    "/mnt/llm/checkpoints/hf/nvidia/"
    "gpt-oss-120b-Eagle3-v3@975baaffe27cc031ba21ae370602735d8e3df052";
constexpr std::string_view kMiniMaxEagle3 =
    "/mnt/llm/checkpoints/hf/asherszhang/"
    "MiniMax-M2.7-EAGLE3-draft-vocab200k@252b54f7d05a5d0db7734563ae10e2e6a81d6a7d";
constexpr std::string_view kGptOss120b =
    "/mnt/llm/checkpoints/hf/openai/gpt-oss-120b@b5c939de8f754692c1647ca79fbf85e8c1e70f8a";

// A composition's reservation also covers the target's tensors; the checks
// here are about refusal and composition, not about the funding bound.
constexpr import::NormalizationLimits kLimits{4ULL << 30U, 1ULL << 48U};

void SetMetadata(import::Checkpoint& c, std::string key, import::MetaValue value) {
  std::erase_if(c.metadata, [&](const auto& e) { return e.key == key; });
  c.metadata.push_back({std::move(key), std::move(value)});
  std::ranges::sort(c.metadata, {}, &import::MetaEntry::key);
}

// The reader reports a drafter checkpoint as its config.json states it: the
// model_type is the source's ("llama", "qwen3"), the tensor names the file's
// (MiniMax's "midlayer.*"), never a class-name translation.
TEST(DrafterPipelineTest, ArchivedDrafterSourceMetadataIsByteTrue) {
  if (!fs::exists(kGptOssEagle3) || !fs::exists(kMiniMaxEagle3)) {
    GTEST_SKIP() << "/mnt/llm/checkpoints drafters not mounted on this host";
  }
  for (const auto dir : {kGptOssEagle3, kMiniMaxEagle3}) {
    auto ckpt = import::ReadSafetensors(dir);
    ASSERT_TRUE(ckpt.has_value()) << dir << ": " << ckpt.error().ToString();
    EXPECT_EQ(ckpt->architecture, "llama") << dir;
    const auto* model_type = ckpt->FindValue("model_type");
    ASSERT_NE(model_type, nullptr) << dir;
    ASSERT_TRUE(std::holds_alternative<std::string>(*model_type));
    EXPECT_EQ(std::get<std::string>(*model_type), "llama") << dir;
  }
  auto minimax = import::ReadSafetensors(kMiniMaxEagle3);
  ASSERT_TRUE(minimax.has_value());
  EXPECT_NE(minimax->FindTensor("midlayer.self_attn.q_proj.weight"), nullptr);
  EXPECT_EQ(minimax->FindTensor("layers.0.self_attn.q_proj.weight"), nullptr);
}

// An EAGLE-3 drafter is a drafter mapping: it needs a target, and every
// route that would take it for a target model refuses.
TEST(DrafterPipelineTest, ArchivedEagle3RefusesWithoutATarget) {
  if (!fs::exists(kGptOssEagle3)) GTEST_SKIP() << "gpt-oss EAGLE-3 drafter not mounted";
  auto ckpt = import::ReadSafetensors(kGptOssEagle3);
  ASSERT_TRUE(ckpt.has_value()) << ckpt.error().ToString();
  // The component names the drafter mapping; with no target it refuses.
  auto standalone = import::Normalize(*ckpt, kLimits, nullptr, {.component = "eagle3"});
  ASSERT_FALSE(standalone.has_value());
  EXPECT_EQ(standalone.error().rule, import::Rule::kUnsupported);
  EXPECT_NE(standalone.error().ToString().find("--target"), std::string::npos)
      << standalone.error().ToString();
  // Without the component it is a "llama" source: the Llama target mapping
  // must not take the drafter's tensors for a model.
  auto as_llama =
      import::Normalize(*ckpt, {.metadata_bytes = 4ULL << 30U, .work_units = 1ULL << 48U});
  // Refused, as observed on the archived drafter, at its first config key the
  // Llama mapping neither reads nor classifies (`draft_vocab_size`).
  ASSERT_FALSE(as_llama.has_value());
  EXPECT_EQ(as_llama.error().reason,
            "a configuration key its mapping neither reads nor classifies, and not known "
            "provenance")
      << as_llama.error().ToString();
  ASSERT_EQ(as_llama.error().kind, import::ItemKind::kKey);
  ASSERT_LT(as_llama.error().item, ckpt->metadata.size());
  EXPECT_EQ(ckpt->metadata[as_llama.error().item].key, "draft_vocab_size");
}

// LiLiCorr's math is not implemented: its checkpoint (model_type qwen3, which
// no target mapping accepts) is refused, never imported as a surrogate. The
// DFlash2 checkpoints are refused too unless their component is named: then
// the DFlash2 transformers mapping (slice P2b, spec/mappings/drafters.cc)
// decides. Ripple-65B's is refused at bounding (a config key the mapping
// neither reads nor classifies); the others bound, are refused without a
// target, and on the one qwen35 target archived with a DFlash2, Qwen3.8-27B,
// GLM-5.3-Flash's (whose target is not qwen35) is refused (at import or by
// the composed spec's validation) and only Qwen3.8-27B's own composes.
TEST(DrafterPipelineTest, ArchivedDFlash2AndLiLiCorrCheckpointsAreRefused) {
  if (!fs::exists("/mnt/llm/checkpoints")) GTEST_SKIP() << "/mnt/llm/checkpoints not mounted";
  const std::string glm =
      "/mnt/llm/checkpoints/hf/incoai/"
      "GLM-5.3-Flash-DFlash2@bf582e4eacc1810f76656d1811693ff6c6737d2a";
  const std::string ripple =
      "/mnt/llm/checkpoints/hf/ricursiveAI/"
      "Ripple-65B-Preview-DFlash2@35609b3be3dd08a822b3ba1257c1ea5dd6f87632";
  const std::string qwen =
      "/mnt/llm/checkpoints/hf/z-lab/Qwen3.8-27B-DFlash2@50307d4c4cde6860d4eee73e2547cd786fe8e8a4";
  const std::vector<std::string> dirs = {
      glm, ripple, qwen,
      "/mnt/llm/checkpoints/hf/nvidia/"
      "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr@abd478065678ee83a93821c4b3f512da24e4cecb"};
  // The qwen35 target a DFlash2 composes onto (F1's Qwen3.8-27B Q4_K_M).
  const fs::path target_path =
      "/mnt/llm/checkpoints/hf/ggml-org/Qwen3.8-27B-GGUF@71bc7b627595dc8a91039addd9c791ae548d6747/"
      "Qwen3.8-27B-Q4_K_M.gguf";
  ASSERT_TRUE(fs::exists(target_path)) << target_path;
  auto target_ckpt = import::ReadCheckpoint(target_path);
  ASSERT_TRUE(target_ckpt.has_value()) << target_ckpt.error().ToString();
  auto target_plan = import::Normalize(*target_ckpt, kLimits);
  ASSERT_TRUE(target_plan.has_value()) << target_plan.error().ToString();
  const auto* target_mapping =
      spec::FindMapping(target_plan->canonical().architecture, target_plan->canonical().container);
  ASSERT_NE(target_mapping, nullptr);
  const import::NormalizationTarget target{target_mapping, target_plan->spec(),
                                           target_plan->canonical()};
  for (const auto& dir : dirs) {
    ASSERT_TRUE(fs::exists(dir)) << dir;
    auto ckpt = import::ReadSafetensors(dir);
    ASSERT_TRUE(ckpt.has_value()) << dir << ": " << ckpt.error().ToString();
    EXPECT_EQ(ckpt->architecture, "qwen3") << dir;
    for (const std::string_view component : {"", "lilicorr"}) {
      auto bound = import::NormalizationBound(*ckpt, {.component = component});
      ASSERT_FALSE(bound.has_value()) << dir << " " << component;
      EXPECT_EQ(bound.error().rule, import::Rule::kUnsupported) << dir << " " << component;
    }
    const bool dflash2 = dir.find("DFlash2") != std::string::npos;
    auto bound = import::NormalizationBound(*ckpt, {.component = "dflash2"});
    if (!dflash2) {
      EXPECT_FALSE(bound.has_value()) << dir;
      continue;
    }
    // Qwen3.8-27B's bounds; another may be refused already here (Ripple-65B's
    // config carries a key the mapping neither reads nor classifies).
    if (!bound) {
      EXPECT_NE(dir, qwen) << bound.error().ToString();
      continue;
    }
    // Bounding is not import: without a target the drafter is refused.
    auto standalone = import::Normalize(*ckpt, kLimits, nullptr, {.component = "dflash2"});
    ASSERT_FALSE(standalone.has_value()) << dir;
    EXPECT_EQ(standalone.error().rule, import::Rule::kUnsupported) << dir;
    // On the qwen35 target: only its own drafter composes into a valid spec.
    auto composed = import::Normalize(*ckpt, kLimits, &target, {.component = "dflash2"});
    bool valid = composed.has_value();
    std::string why = composed ? std::string() : composed.error().ToString();
    if (composed) {
      const std::array<std::span<const spec::SourceTensor>, 2> tables{
          target_plan->canonical().tensors, composed->canonical().tensors};
      auto validated = components::ValidateSpec(composed->spec(), tables,
                                                components::ValidationPurpose::kImport);
      valid = validated.has_value();
      if (!validated) why = validated.error();
    }
    EXPECT_EQ(valid, dir == qwen) << dir << ": " << (valid ? std::string("composed") : why);
  }
}

// EAGLE-3 composes onto a gpt-oss target (ComposeDrafter builds its drafter
// stage "eagle3" with the MTP draft shape and the three target taps), and its
// import then stops at the component contract: embedding.eagle3 declares no
// target-written feature input, because the engine does not yet join three
// taps into one feature input (the hidden-state export). So an EAGLE-3 import
// refuses; it never produces an artifact the engine cannot run. The archived
// drafter's YaRN `truncate: false` is refused first (the shared RoPE has no
// unrounded form); the same checkpoint with truncate true reaches the
// component contract, which is what fixes the composition as the stage.
TEST(DrafterPipelineTest, ArchivedEagle3ComposesOntoAGptOssTargetAndStopsAtTheEngineContract) {
  if (!fs::exists(kGptOssEagle3) || !fs::exists(kGptOss120b)) {
    GTEST_SKIP() << "gpt-oss target or EAGLE-3 drafter not mounted";
  }
  auto target_ckpt = import::ReadSafetensors(kGptOss120b);
  ASSERT_TRUE(target_ckpt.has_value()) << target_ckpt.error().ToString();
  auto target_plan = import::Normalize(*target_ckpt, kLimits);
  ASSERT_TRUE(target_plan.has_value()) << target_plan.error().ToString();
  const auto* target_mapping =
      spec::FindMapping(target_plan->canonical().architecture, target_plan->canonical().container);
  ASSERT_NE(target_mapping, nullptr);
  import::NormalizationTarget target{target_mapping, target_plan->spec(), target_plan->canonical()};

  auto drafter = import::ReadSafetensors(kGptOssEagle3);
  ASSERT_TRUE(drafter.has_value()) << drafter.error().ToString();

  auto as_archived = import::Normalize(*drafter, kLimits, &target, {.component = "eagle3"});
  ASSERT_FALSE(as_archived.has_value());
  EXPECT_EQ(as_archived.error().rule, import::Rule::kContainer);
  EXPECT_EQ(as_archived.error().reason, "source profile requirement disagrees")
      << as_archived.error().ToString();

  import::Checkpoint truncated = *drafter;
  SetMetadata(truncated, "rope_scaling.truncate", true);
  auto plan = import::Normalize(truncated, kLimits, &target, {.component = "eagle3"});
  ASSERT_FALSE(plan.has_value()) << "an EAGLE-3 artifact needs the engine's joined-tap input";
  EXPECT_NE(plan.error().ToString().find("stage eagle3 drafting protocol disagrees"),
            std::string::npos)
      << plan.error().ToString();

  // norm_before_fc says whether `input_norm.weight` normalizes fc's input:
  // the stated flag, or eagle_config's repeat, contradicting the weight's
  // presence is refused, whichever rule would have come first.
  for (const std::string_view key : {"norm_before_fc", "eagle_config.norm_before_fc"}) {
    import::Checkpoint contradicted = truncated;
    SetMetadata(contradicted, std::string(key), false);
    auto refused = import::Normalize(contradicted, kLimits, &target, {.component = "eagle3"});
    ASSERT_FALSE(refused.has_value()) << key;
    EXPECT_EQ(refused.error().reason, "source flag disagrees with its tensor's presence")
        << key << ": " << refused.error().ToString();
    EXPECT_EQ(refused.error().kind, import::ItemKind::kNone) << key;
    EXPECT_EQ(refused.error().item, import::kNoItem) << key;
  }
  {
    import::Checkpoint unnormed = truncated;
    std::erase_if(unnormed.tensors,
                  [](const import::Tensor& t) { return t.name == "input_norm.weight"; });
    auto refused = import::Normalize(unnormed, kLimits, &target, {.component = "eagle3"});
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().reason, "source flag disagrees with its tensor's presence")
        << refused.error().ToString();
    EXPECT_EQ(refused.error().kind, import::ItemKind::kNone);
    EXPECT_EQ(refused.error().item, import::kNoItem);
  }
  // Flag false with no `input_norm.weight` agrees: presence passes and the import
  // stops at the engine contract, as the archived form does.
  {
    import::Checkpoint plain = truncated;
    std::erase_if(plain.tensors,
                  [](const import::Tensor& t) { return t.name == "input_norm.weight"; });
    SetMetadata(plain, "norm_before_fc", false);
    SetMetadata(plain, "eagle_config.norm_before_fc", false);
    auto stopped = import::Normalize(plain, kLimits, &target, {.component = "eagle3"});
    ASSERT_FALSE(stopped.has_value());
    EXPECT_NE(stopped.error().ToString().find("stage eagle3 drafting protocol disagrees"),
              std::string::npos)
        << stopped.error().ToString();
  }
  // A target-layer list out of order is ambiguous (references disagree): refused.
  {
    import::Checkpoint reordered = truncated;
    SetMetadata(reordered, "eagle_aux_hidden_state_layer_ids",
                std::vector<std::int64_t>{30, 24, 36});
    SetMetadata(reordered, "eagle_config.eagle_aux_hidden_state_layer_ids",
                std::vector<std::int64_t>{30, 24, 36});
    auto refused = import::Normalize(reordered, kLimits, &target, {.component = "eagle3"});
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().ToString().find("does not name ascending distinct layers"),
              std::string::npos)
        << refused.error().ToString();
    EXPECT_EQ(refused.error().reason, "source does not satisfy the architecture mapping");
    EXPECT_EQ(refused.error().kind, import::ItemKind::kNone);
    EXPECT_EQ(refused.error().item, import::kNoItem);
  }

  // TensorAlias::layer_zero: the torchspec spelling of the one layer
  // (`midlayer.*`, MiniMax's export) binds layer 0 exactly as `layers.0.*`
  // does, so the renamed checkpoint reaches the same component contract.
  import::Checkpoint midlayer = truncated;
  std::size_t renamed = 0;
  for (auto& t : midlayer.tensors) {
    if (t.name.starts_with("layers.0.")) {
      t.name.replace(0, 9, "midlayer.");
      ++renamed;
    }
  }
  EXPECT_EQ(renamed, 10U);
  std::ranges::sort(midlayer.tensors, {}, &import::Tensor::name);
  auto renamed_plan = import::Normalize(midlayer, kLimits, &target, {.component = "eagle3"});
  ASSERT_FALSE(renamed_plan.has_value());
  EXPECT_NE(renamed_plan.error().ToString().find("stage eagle3 drafting protocol disagrees"),
            std::string::npos)
      << renamed_plan.error().ToString();

  // A part-suffixed name under a layer_zero alias (a quantized torchspec
  // export's `midlayer.*.weight_scale`) resolves through the part-suffix
  // path, where the alias's layer digits point into no source name: bounding
  // and normalizing must not rebase them through a dangling offset (this
  // part has no encoding to bind, so the import refuses).
  import::Checkpoint scaled = midlayer;
  const auto q = std::ranges::find(scaled.tensors, std::string("midlayer.self_attn.q_proj.weight"),
                                   &import::Tensor::name);
  ASSERT_NE(q, scaled.tensors.end());
  import::Tensor scale = *q;
  scale.name = "midlayer.self_attn.q_proj.weight_scale";
  scale.part = format::PartRole::kBlockScales;
  scaled.tensors.push_back(std::move(scale));
  std::ranges::sort(scaled.tensors, {}, &import::Tensor::name);
  static_cast<void>(import::NormalizationBound(scaled, {.component = "eagle3"}));
  EXPECT_FALSE(import::Normalize(scaled, kLimits, &target, {.component = "eagle3"}).has_value());
}

// attention.dense's hidden_norm concatenates the normed token embedding with
// the normed hidden state; without the embedding wired as the layer's residual
// the stream would stand in for it. The reference refuses (the emit refuses
// the same way: attention.cc "needs the token embedding as the layer's
// residual").
TEST(DrafterPipelineTest, HiddenNormAttentionRefusesWithoutAWiredTokenEmbedding) {
  constexpr std::uint64_t kW = 8;
  spec::ComponentRef ref{.kind = "attention.dense", .version = 1};
  const auto param = [&](const char* name, spec::ParamValue value) {
    ref.params.push_back({name, std::move(value)});
  };
  param("placement", std::string("pre"));
  param("eps", 1e-6);
  param("heads", std::int64_t{2});
  param("kv_heads", std::int64_t{2});
  param("key_dim", std::int64_t{4});
  param("value_dim", std::int64_t{4});
  param("scale", 0.5);
  param("softcap", 0.0);
  param("window", std::int64_t{0});
  param("rotation", std::string("neox"));
  param("rope_dims", std::int64_t{4});
  param("rope_base", 10000.0);
  param("rope_scale", 1.0);
  param("hidden_norm", true);
  std::ranges::sort(ref.params, {}, &spec::Param::name);
  auto in =
      components::MakeInstance(ref, {.width = kW, .context = 64}, components::Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  components::RefIO io;
  io.instance = &*in;
  io.segments = {{.rows = 1, .past = 0, .read_cells = 8, .outputs = 1}};
  io.stream.assign(kW, 1.0);
  io.state.resize(1);
  io.state_cells = {8, 8};
  io.weights.resize(in->def->roles.size());
  auto without = in->def->reference(io);
  ASSERT_FALSE(without.has_value());
  EXPECT_NE(without.error().find("token embedding"), std::string::npos) << without.error();
}

}  // namespace
}  // namespace llmp::model
