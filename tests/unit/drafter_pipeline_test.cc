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
#include "import/readers/gguf.h"
#include "import/readers/safetensors.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/reference/exec.h"
#include "model/state_contract.h"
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

// A drafter checkpoint is never imported as a target: the LiLiCorr and DFlash2
// checkpoints state model_type qwen3, whose target mapping (dense.cc) refuses
// them for what it cannot read (the drafter's own config keys or semantic
// metadata), never importing a surrogate. Named as the lilicorr component,
// LiLiCorr's checkpoint bounds and no other does. Named as the dflash2
// component, the DFlash2 transformers mapping (slice P2b,
// spec/mappings/drafters.cc) decides. Ripple-65B's is refused at bounding (a config key the mapping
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
    {
      auto bound = import::NormalizationBound(*ckpt, {.component = ""});
      ASSERT_FALSE(bound.has_value()) << dir;
      EXPECT_EQ(bound.error().rule, import::Rule::kContainer)
          << dir << ": " << bound.error().ToString();
      EXPECT_NE(bound.error().reason.find("mapping"), std::string_view::npos)
          << dir << ": " << bound.error().ToString();
    }
    const bool is_lilicorr = dir.find("LiLiCorr") != std::string::npos;
    {
      auto bound = import::NormalizationBound(*ckpt, {.component = "lilicorr"});
      if (is_lilicorr) {
        EXPECT_TRUE(bound.has_value()) << dir << ": " << bound.error().ToString();
      } else {
        EXPECT_FALSE(bound.has_value()) << dir;
      }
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
// stage "eagle3" with the MTP draft shape, YaRN truncate:false honored, and
// the three target taps projected by embedding.eagle3's target-side injection
// into its per-row kFeatures state tensor). Both target and drafter stages
// validate against the component contract and build valid step graphs.
TEST(DrafterPipelineTest, ArchivedEagle3ComposesOntoAGptOssTarget) {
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
  ASSERT_TRUE(as_archived.has_value()) << as_archived.error().ToString();
  const std::array<std::span<const spec::SourceTensor>, 2> tables{target_plan->canonical().tensors,
                                                                  as_archived->canonical().tensors};
  auto validated =
      components::ValidateSpec(as_archived->spec(), tables, components::ValidationPurpose::kImport);
  ASSERT_TRUE(validated.has_value()) << validated.error();
  ASSERT_EQ(as_archived->spec().stages.size(), 2U);
  const spec::Stage& draft_stage = as_archived->spec().stages[1];
  EXPECT_EQ(draft_stage.name, "eagle3");
  ASSERT_TRUE(draft_stage.embedding.has_value());
  EXPECT_EQ(draft_stage.embedding->kind, "embedding.eagle3");
  const auto* emb_tap = draft_stage.embedding->Find("tap");
  ASSERT_NE(emb_tap, nullptr);
  EXPECT_EQ(std::get<std::string>(emb_tap->value), "features");
  ASSERT_EQ(draft_stage.layers.size(), 1U);
  const spec::ComponentRef& attn = draft_stage.layers[0].components[0];
  EXPECT_EQ(attn.kind, "attention.dense");
  const auto* yarn_flag = attn.Find("yarn");
  ASSERT_NE(yarn_flag, nullptr);
  EXPECT_TRUE(std::get<bool>(yarn_flag->value));
  const auto* yarn_trunc = attn.Find("yarn_truncate");
  ASSERT_NE(yarn_trunc, nullptr);
  EXPECT_FALSE(std::get<bool>(yarn_trunc->value));
  ASSERT_TRUE(draft_stage.heads.final_norm.has_value());
  const auto* fn_feat = draft_stage.heads.final_norm->Find("features");
  ASSERT_NE(fn_feat, nullptr);
  EXPECT_TRUE(std::get<bool>(fn_feat->value));
  const auto* fn_pre = draft_stage.heads.final_norm->Find("pre_norm_features");
  ASSERT_NE(fn_pre, nullptr);
  EXPECT_TRUE(std::get<bool>(fn_pre->value));
  ASSERT_TRUE(draft_stage.heads.output.has_value());
  const auto* out_gather = draft_stage.heads.output->Find("gather");
  ASSERT_NE(out_gather, nullptr);
  EXPECT_TRUE(std::get<bool>(out_gather->value));

  // norm_before_fc says whether `input_norm.weight` normalizes fc's input:
  // the stated flag, or eagle_config's repeat, contradicting the weight's
  // presence is refused, whichever rule would have come first.
  for (const std::string_view key : {"norm_before_fc", "eagle_config.norm_before_fc"}) {
    import::Checkpoint contradicted = *drafter;
    SetMetadata(contradicted, std::string(key), false);
    auto refused = import::Normalize(contradicted, kLimits, &target, {.component = "eagle3"});
    ASSERT_FALSE(refused.has_value()) << key;
    EXPECT_EQ(refused.error().reason, "source flag disagrees with its tensor's presence")
        << key << ": " << refused.error().ToString();
    EXPECT_EQ(refused.error().kind, import::ItemKind::kNone) << key;
    EXPECT_EQ(refused.error().item, import::kNoItem) << key;
  }
  {
    import::Checkpoint unnormed = *drafter;
    std::erase_if(unnormed.tensors,
                  [](const import::Tensor& t) { return t.name == "input_norm.weight"; });
    auto refused = import::Normalize(unnormed, kLimits, &target, {.component = "eagle3"});
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().reason, "source flag disagrees with its tensor's presence")
        << refused.error().ToString();
    EXPECT_EQ(refused.error().kind, import::ItemKind::kNone);
    EXPECT_EQ(refused.error().item, import::kNoItem);
  }
  // Flag false with no `input_norm.weight` agrees: composes and validates.
  {
    import::Checkpoint plain = *drafter;
    std::erase_if(plain.tensors,
                  [](const import::Tensor& t) { return t.name == "input_norm.weight"; });
    SetMetadata(plain, "norm_before_fc", false);
    SetMetadata(plain, "eagle_config.norm_before_fc", false);
    auto plain_plan = import::Normalize(plain, kLimits, &target, {.component = "eagle3"});
    ASSERT_TRUE(plain_plan.has_value()) << plain_plan.error().ToString();
    const std::array<std::span<const spec::SourceTensor>, 2> plain_tables{
        target_plan->canonical().tensors, plain_plan->canonical().tensors};
    auto plain_ok = components::ValidateSpec(plain_plan->spec(), plain_tables,
                                             components::ValidationPurpose::kImport);
    EXPECT_TRUE(plain_ok.has_value()) << (plain_ok ? std::string() : plain_ok.error());
  }
  // A target-layer list out of order is ambiguous (references disagree): refused.
  {
    import::Checkpoint reordered = *drafter;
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
  // does, so the renamed checkpoint composes and validates.
  import::Checkpoint midlayer = *drafter;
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
  ASSERT_TRUE(renamed_plan.has_value()) << renamed_plan.error().ToString();
  const std::array<std::span<const spec::SourceTensor>, 2> renamed_tables{
      target_plan->canonical().tensors, renamed_plan->canonical().tensors};
  auto renamed_ok = components::ValidateSpec(renamed_plan->spec(), renamed_tables,
                                             components::ValidationPurpose::kImport);
  EXPECT_TRUE(renamed_ok.has_value()) << (renamed_ok ? std::string() : renamed_ok.error());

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

// norm.rms with pre_norm_features=true emits the un-normalized input stream as
// its carried feature (EAGLE-3's hidden_prenorm when norm_output=false), while
// normalizing the stream forwarded to the vocabulary head.
TEST(DrafterPipelineTest, NormRmsPreNormFeaturesParity) {
  constexpr std::uint64_t kW = 8;
  constexpr std::uint64_t kRows = 2;
  spec::ComponentRef ref{.kind = "norm.rms", .version = 1};
  ref.params = {{"eps", 1e-5}, {"features", true}, {"pre_norm_features", true}};
  std::ranges::sort(ref.params, {}, &spec::Param::name);
  auto in = components::MakeInstance(ref, {.width = kW, .context = 64},
                                     components::Site::kFinalNorm, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  components::RefIO io;
  io.instance = &*in;
  io.segments = {{.rows = kRows, .past = 0, .read_cells = 8, .outputs = kRows}};
  io.stream = {1.0,  -2.0, 0.5, 3.0,  -1.5, 2.0,  -0.25, 0.75,
               -0.5, 1.5,  2.5, -1.0, 0.25, -3.0, 1.0,   0.5};
  const std::vector<double> expected_pre = io.stream;
  io.weights = {{1.2F, 0.8F, 1.1F, 0.9F, 1.0F, 1.3F, 0.7F, 1.05F}};
  ASSERT_TRUE(in->def->reference(io).has_value());
  ASSERT_EQ(io.features_out.size(), expected_pre.size());
  for (std::size_t i = 0; i < expected_pre.size(); ++i) {
    EXPECT_DOUBLE_EQ(io.features_out[i], expected_pre[i]);
    EXPECT_NE(io.stream[i], expected_pre[i]);
  }

  // pre_norm_features without features is refused.
  spec::ComponentRef bad{.kind = "norm.rms", .version = 1};
  bad.params = {{"eps", 1e-5}, {"features", false}, {"pre_norm_features", true}};
  std::ranges::sort(bad.params, {}, &spec::Param::name);
  auto bad_in = components::MakeInstance(bad, {.width = kW, .context = 64},
                                         components::Site::kFinalNorm, 0, 1);
  EXPECT_FALSE(bad_in.has_value());
}

// YaRN truncate:false in the reference executor matches exact FP64 unrounded
// correction bounds (gpt-oss EAGLE-3 geometry: D=64, base=500000, factor=32,
// orig_ctx=4096, beta_fast=32, beta_slow=1) and differs from truncate:true.
TEST(DrafterPipelineTest, Eagle3YarnUnroundedRopeParity) {
  constexpr std::uint32_t kDims = 64;
  constexpr std::uint32_t kOrigCtx = 4096;
  constexpr float kBase = 500000.0F;
  constexpr float kFactor = 32.0F;
  constexpr float kBetaFast = 32.0F;
  constexpr float kBetaSlow = 1.0F;
  constexpr std::int32_t kPos = 512;

  const auto run = [&](bool unrounded) {
    ir::Builder b;
    const auto x_id = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kDims, 1, 1})), "x");
    const auto p_id = b.Input(ir::Dense(format::Encoding::kI32, ir::ShapeOf({1})), "pos");
    ir::RopeParams rp{.mode = ir::RopeMode::kNeox,
                      .yarn_unrounded = unrounded,
                      .dims = kDims,
                      .original_context = kOrigCtx,
                      .base = kBase,
                      .scale = 1.0F / kFactor,
                      .ext_factor = 1.0F,
                      .attn_factor = 1.0F,
                      .beta_fast = kBetaFast,
                      .beta_slow = kBetaSlow};
    const auto y_id = b.Rope(x_id, p_id, {}, rp);
    b.Output(y_id);
    auto graph = std::move(b).Finish();
    EXPECT_TRUE(graph.has_value());
    std::vector<float> x(kDims);
    for (std::uint32_t i = 0; i < kDims; ++i) x[i] = 0.1F * static_cast<float>(i + 1) - 3.0F;
    std::vector<std::int64_t> pos{kPos};
    auto exec = kernels::reference::Executor::Create(*graph);
    EXPECT_TRUE(exec.has_value());
    EXPECT_TRUE(exec->BindValues(x_id, x).has_value());
    EXPECT_TRUE(exec->BindInts(p_id, pos).has_value());
    EXPECT_TRUE(exec->Run().has_value());
    auto out = exec->Values(y_id);
    EXPECT_TRUE(out.has_value());
    return *out;
  };

  const std::vector<float> unrounded = run(true);
  const std::vector<float> rounded = run(false);

  // Compute exact FP64 unrounded YaRN NEOX rotation.
  const double two_pi = 2.0 * 3.14159265358979323846;
  const auto corr_dim = [&](double beta) {
    return static_cast<double>(kDims) * std::log(static_cast<double>(kOrigCtx) / (beta * two_pi)) /
           (2.0 * std::log(static_cast<double>(kBase)));
  };
  const double lo = std::max(0.0, corr_dim(kBetaFast));
  const double hi = std::min(static_cast<double>(kDims - 1), corr_dim(kBetaSlow));
  const double mscale = 0.1 * std::log(static_cast<double>(kFactor)) + 1.0;

  std::vector<float> x(kDims);
  for (std::uint32_t i = 0; i < kDims; ++i) x[i] = 0.1F * static_cast<float>(i + 1) - 3.0F;

  double max_err = 0.0;
  double max_diff_from_rounded = 0.0;
  for (std::uint32_t i = 0; i < kDims / 2; ++i) {
    const double theta_base =
        std::pow(static_cast<double>(kBase), -2.0 * static_cast<double>(i) / kDims);
    const double ramp =
        std::clamp((static_cast<double>(i) - lo) / std::max(0.001, hi - lo), 0.0, 1.0);
    const double freq = theta_base * (1.0 - ramp) + (theta_base / kFactor) * ramp;
    const double angle = static_cast<double>(kPos) * freq;
    const double c = std::cos(angle) * mscale;
    const double s = std::sin(angle) * mscale;
    const double x0 = x[i];
    const double x1 = x[i + kDims / 2];
    const double e0 = x0 * c - x1 * s;
    const double e1 = x0 * s + x1 * c;
    ASSERT_TRUE(std::isfinite(unrounded[i]) && std::isfinite(unrounded[i + kDims / 2]) &&
                std::isfinite(rounded[i]))
        << "non-finite at i=" << i;
    max_err = std::max(max_err, std::abs(static_cast<double>(unrounded[i]) - e0));
    max_err = std::max(max_err, std::abs(static_cast<double>(unrounded[i + kDims / 2]) - e1));
    max_diff_from_rounded =
        std::max(max_diff_from_rounded, std::abs(static_cast<double>(unrounded[i] - rounded[i])));
  }
  EXPECT_LT(max_err, 1e-4);
  EXPECT_GT(max_diff_from_rounded, 1e-3);
}

// Synthetic 4-layer target + 1-layer EAGLE-3 drafter: verifies ValidateSpec,
// target step BuildStep (with narrow=true suppressed because the last layer is
// tapped), and drafter step BuildStep (both catch-up rows=3/outputs=1 and
// single-row decode rows=1/outputs=1) with joined-tap projection and
// pre_norm_features.
TEST(DrafterPipelineTest, Eagle3JoinedTapCompositionBuildsTargetAndDrafterSteps) {
  constexpr std::uint64_t kW = 16;
  constexpr std::uint64_t kFfn = 32;
  constexpr std::uint64_t kVocab = 32;
  constexpr std::uint32_t kCtx = 64;

  const auto mk_param = [](std::string name, spec::ParamValue val) {
    return spec::Param{.name = std::move(name), .value = std::move(val)};
  };
  const auto mk_weight = [](std::string role, std::string tensor, std::string stage = {}) {
    return spec::WeightBinding{
        .role = std::move(role), .tensor = std::move(tensor), .stage = std::move(stage)};
  };
  const auto sort_comp = [](spec::ComponentRef& c) {
    std::ranges::sort(c.params, {}, &spec::Param::name);
    std::ranges::sort(c.weights, {}, &spec::WeightBinding::role);
  };

  std::vector<spec::SourceTensor> target_tensors;
  std::vector<spec::SourceTensor> draft_tensors;
  const auto add_tensor = [](std::vector<spec::SourceTensor>& dst, std::string name,
                             std::initializer_list<std::uint64_t> ne) {
    format::Shape shape{};
    shape.rank = static_cast<std::uint8_t>(ne.size());
    std::size_t idx = 0;
    for (std::uint64_t d : ne) shape.ne[idx++] = d;
    dst.push_back(spec::SourceTensor{
        .name = std::move(name),
        .format = {.encoding = format::Encoding::kF32, .shape = shape},
    });
  };

  // Target stage: 4 layers, tapped at layers 1, 2, 3 (including the last layer).
  spec::Stage target_stage{.name = "target",
                           .role = spec::StageRole::kTarget,
                           .artifact = 0,
                           .context = kCtx,
                           .stream = {.streams = 1, .width = kW}};
  add_tensor(target_tensors, "token_embd.weight", {kW, kVocab});
  add_tensor(target_tensors, "output_norm.weight", {kW});
  add_tensor(target_tensors, "output.weight", {kW, kVocab});
  target_stage.embedding = spec::ComponentRef{.kind = "embedding.token",
                                              .version = 1,
                                              .weights = {mk_weight("table", "token_embd.weight")}};
  sort_comp(*target_stage.embedding);
  for (std::uint32_t l = 0; l < 4; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    add_tensor(target_tensors, p + "attn_norm.weight", {kW});
    add_tensor(target_tensors, p + "attn_q.weight", {kW, kW});
    add_tensor(target_tensors, p + "attn_k.weight", {kW, kW});
    add_tensor(target_tensors, p + "attn_v.weight", {kW, kW});
    add_tensor(target_tensors, p + "attn_output.weight", {kW, kW});
    add_tensor(target_tensors, p + "ffn_norm.weight", {kW});
    add_tensor(target_tensors, p + "ffn_gate.weight", {kW, kFfn});
    add_tensor(target_tensors, p + "ffn_up.weight", {kW, kFfn});
    add_tensor(target_tensors, p + "ffn_down.weight", {kFfn, kW});
    spec::ComponentRef attn{
        .kind = "attention.dense",
        .version = 1,
        .params = {mk_param("eps", 1e-5), mk_param("heads", std::int64_t{2}),
                   mk_param("key_dim", std::int64_t{8}), mk_param("kv_heads", std::int64_t{2}),
                   mk_param("placement", std::string("pre")), mk_param("rope_base", 10000.0),
                   mk_param("rope_dims", std::int64_t{8}), mk_param("rope_scale", 1.0),
                   mk_param("rotation", std::string("neox")), mk_param("scale", 0.35355339),
                   mk_param("softcap", 0.0), mk_param("value_dim", std::int64_t{8}),
                   mk_param("window", std::int64_t{0})},
        .weights = {mk_weight("norm", p + "attn_norm.weight"), mk_weight("q", p + "attn_q.weight"),
                    mk_weight("k", p + "attn_k.weight"), mk_weight("v", p + "attn_v.weight"),
                    mk_weight("output", p + "attn_output.weight")}};
    sort_comp(attn);
    spec::ComponentRef ffn{
        .kind = "ffn.glu",
        .version = 1,
        .params = {mk_param("activation", std::string("silu")), mk_param("eps", 1e-5),
                   mk_param("hidden", std::int64_t{kFfn}),
                   mk_param("placement", std::string("pre"))},
        .weights = {mk_weight("norm", p + "ffn_norm.weight"),
                    mk_weight("gate", p + "ffn_gate.weight"), mk_weight("up", p + "ffn_up.weight"),
                    mk_weight("down", p + "ffn_down.weight")}};
    sort_comp(ffn);
    target_stage.layers.push_back({.components = {std::move(attn), std::move(ffn)}});
  }
  target_stage.heads.final_norm =
      spec::ComponentRef{.kind = "norm.rms",
                         .version = 1,
                         .params = {mk_param("eps", 1e-5)},
                         .weights = {mk_weight("weight", "output_norm.weight")}};
  sort_comp(*target_stage.heads.final_norm);
  target_stage.heads.output = spec::ComponentRef{.kind = "head.linear",
                                                 .version = 1,
                                                 .params = {mk_param("gather", true)},
                                                 .weights = {mk_weight("weight", "output.weight")}};
  sort_comp(*target_stage.heads.output);
  target_stage.taps = {
      {.name = "features_0", .layer = 1, .point = spec::TapPoint::kLayerOut},
      {.name = "features_1", .layer = 2, .point = spec::TapPoint::kLayerOut},
      {.name = "features_2", .layer = 3, .point = spec::TapPoint::kLayerOut},
  };

  // Drafter stage: 1 layer EAGLE-3 with YaRN truncate:false and joined taps.
  spec::Stage draft_stage{
      .name = "eagle3",
      .role = spec::StageRole::kDrafter,
      .artifact = 1,
      .context = kCtx,
      .drafting = spec::MtpDraft{},
      .stream = {.streams = 1, .width = kW},
      .reads = {{.stage = "target", .kind = spec::ReadKind::kTap, .name = "features_0"},
                {.stage = "target", .kind = spec::ReadKind::kTap, .name = "features_1"},
                {.stage = "target", .kind = spec::ReadKind::kTap, .name = "features_2"}}};
  add_tensor(draft_tensors, "eagle.fc.weight", {3 * kW, kW});
  add_tensor(draft_tensors, "eagle.input_norm.weight", {3 * kW});
  add_tensor(draft_tensors, "blk.0.attn_norm.weight", {kW});
  add_tensor(draft_tensors, "blk.0.attn_hidden_norm.weight", {kW});
  add_tensor(draft_tensors, "blk.0.attn_q.weight", {2 * kW, kW});
  add_tensor(draft_tensors, "blk.0.attn_k.weight", {2 * kW, kW});
  add_tensor(draft_tensors, "blk.0.attn_v.weight", {2 * kW, kW});
  add_tensor(draft_tensors, "blk.0.attn_output.weight", {kW, kW});
  add_tensor(draft_tensors, "blk.0.ffn_norm.weight", {kW});
  add_tensor(draft_tensors, "blk.0.ffn_gate.weight", {kW, kFfn});
  add_tensor(draft_tensors, "blk.0.ffn_up.weight", {kW, kFfn});
  add_tensor(draft_tensors, "blk.0.ffn_down.weight", {kFfn, kW});
  add_tensor(draft_tensors, "output_norm.weight", {kW});
  add_tensor(draft_tensors, "output.weight", {kW, kVocab});

  draft_stage.embedding = spec::ComponentRef{
      .kind = "embedding.eagle3",
      .version = 1,
      .params = {mk_param("eps", 1e-5), mk_param("feature_width", std::int64_t{3 * kW}),
                 mk_param("has_table", true), mk_param("norm_before_fc", true),
                 mk_param("tap", std::string("features")), mk_param("taps", std::int64_t{3})},
      .weights = {mk_weight("table", "token_embd.weight", "target"),
                  mk_weight("fc", "eagle.fc.weight"),
                  mk_weight("input_norm", "eagle.input_norm.weight")}};
  sort_comp(*draft_stage.embedding);

  spec::ComponentRef d_attn{
      .kind = "attention.dense",
      .version = 1,
      .params = {mk_param("beta_fast", 32.0),
                 mk_param("beta_slow", 1.0),
                 mk_param("eps", 1e-5),
                 mk_param("heads", std::int64_t{2}),
                 mk_param("hidden_norm", true),
                 mk_param("key_dim", std::int64_t{8}),
                 mk_param("kv_heads", std::int64_t{2}),
                 mk_param("placement", std::string("pre")),
                 mk_param("rope_base", 500000.0),
                 mk_param("rope_dims", std::int64_t{8}),
                 mk_param("rope_factor", 32.0),
                 mk_param("rope_scale", 1.0),
                 mk_param("rotation", std::string("neox")),
                 mk_param("scale", 0.35355339),
                 mk_param("softcap", 0.0),
                 mk_param("value_dim", std::int64_t{8}),
                 mk_param("window", std::int64_t{0}),
                 mk_param("yarn", true),
                 mk_param("yarn_context", std::int64_t{32}),
                 mk_param("yarn_truncate", false)},
      .weights = {mk_weight("norm", "blk.0.attn_norm.weight"),
                  mk_weight("hidden_norm", "blk.0.attn_hidden_norm.weight"),
                  mk_weight("q", "blk.0.attn_q.weight"), mk_weight("k", "blk.0.attn_k.weight"),
                  mk_weight("v", "blk.0.attn_v.weight"),
                  mk_weight("output", "blk.0.attn_output.weight")}};
  sort_comp(d_attn);
  spec::ComponentRef d_ffn{
      .kind = "ffn.glu",
      .version = 1,
      .params = {mk_param("activation", std::string("silu")), mk_param("eps", 1e-5),
                 mk_param("hidden", std::int64_t{kFfn}), mk_param("placement", std::string("pre"))},
      .weights = {
          mk_weight("norm", "blk.0.ffn_norm.weight"), mk_weight("gate", "blk.0.ffn_gate.weight"),
          mk_weight("up", "blk.0.ffn_up.weight"), mk_weight("down", "blk.0.ffn_down.weight")}};
  sort_comp(d_ffn);
  draft_stage.layers.push_back({.components = {std::move(d_attn), std::move(d_ffn)}});
  draft_stage.heads.final_norm =
      spec::ComponentRef{.kind = "norm.rms",
                         .version = 1,
                         .params = {mk_param("eps", 1e-5), mk_param("features", true),
                                    mk_param("pre_norm_features", true)},
                         .weights = {mk_weight("weight", "output_norm.weight")}};
  sort_comp(*draft_stage.heads.final_norm);
  draft_stage.heads.output = spec::ComponentRef{.kind = "head.linear",
                                                .version = 1,
                                                .params = {mk_param("gather", true)},
                                                .weights = {mk_weight("weight", "output.weight")}};
  sort_comp(*draft_stage.heads.output);

  spec::ModelSpec composed{.version = 1,
                           .pipeline = spec::PipelineKind::kLlm,
                           .stages = {std::move(target_stage), std::move(draft_stage)}};
  spec::Canonicalize(composed);
  ASSERT_TRUE(spec::Validate(composed).has_value());

  std::ranges::sort(target_tensors, {}, &spec::SourceTensor::name);
  std::ranges::sort(draft_tensors, {}, &spec::SourceTensor::name);
  const std::array<std::span<const spec::SourceTensor>, 2> tables{target_tensors, draft_tensors};
  auto validated = components::ValidateSpec(composed, tables);
  ASSERT_TRUE(validated.has_value()) << validated.error();

  auto t_layout = components::StageLayout(composed, 0, kCtx, 8);
  ASSERT_TRUE(t_layout.has_value()) << t_layout.error();
  auto d_layout = components::StageLayout(composed, 1, kCtx, 8);
  ASSERT_TRUE(d_layout.has_value()) << d_layout.error();
  ASSERT_NE(model::FeatureTap(*d_layout), nullptr);

  const std::array<const model::StateLayoutDerived*, 2> stage_layouts{&*t_layout, &*d_layout};
  const components::Bindings target_bindings{
      .tensors = target_tensors, .state = &*t_layout, .stages = stage_layouts, .artifacts = tables};
  const components::Bindings draft_bindings{
      .tensors = draft_tensors, .state = &*d_layout, .stages = stage_layouts, .artifacts = tables};

  // Target step with narrow=true and 3 rows / 1 output: must succeed (narrowing
  // suppressed because layer 3 is tapped) and write the drafter's kFeatures tap.
  const planner::StepShape target_shape{
      .stage = 0,
      .phase = planner::Phase::kPrefill,
      .segments = {{.slot = 0, .rows = 3, .past = 0, .read_cells = kCtx, .outputs = 1}}};
  auto target_step =
      components::BuildStep(composed, 0, target_shape, target_bindings, {.narrow = true});
  ASSERT_TRUE(target_step.has_value()) << target_step.error();
  EXPECT_TRUE(std::ranges::any_of(target_step->state, [](const components::StepState& st) {
    return st.ref.stage == 1 && st.tap && st.written;
  }));

  // Drafter catch-up step (3 rows, 1 output) and single-row decode step (1 row, 1 output).
  for (const std::uint32_t rows : {3U, 1U}) {
    const planner::StepShape draft_shape{
        .stage = 1,
        .phase = planner::Phase::kDraft,
        .segments = {{.slot = 0, .rows = rows, .past = 0, .read_cells = kCtx, .outputs = 1}}};
    auto draft_step =
        components::BuildStep(composed, 1, draft_shape, draft_bindings, {.narrow = true});
    ASSERT_TRUE(draft_step.has_value()) << "rows=" << rows << ": " << draft_step.error();
    EXPECT_TRUE(draft_step->features.valid());
    EXPECT_EQ(draft_step->graph.tensor(draft_step->features).ne(1), 1U);
    // Verify at least one RoPE op carries yarn_unrounded=true.
    bool saw_unrounded = false;
    for (const auto& node : draft_step->graph.nodes()) {
      if (node.key.op == ir::Op::kRope && node.Params<ir::RopeParams>().yarn_unrounded) {
        saw_unrounded = true;
      }
    }
    EXPECT_TRUE(saw_unrounded);
  }
}

// Archived Ornith-1.5-35B-Q4_K_M.gguf carries both its 40-layer trunk
// (blk.0..39) and its trailing NextN MoE MTP block (blk.40): verify native
// import normalization, 2-stage composition onto the qwen35moe target, and
// ValidateSpec + BuildStep for both target and drafter stages.
TEST(DrafterPipelineTest, ArchivedOrnithMtpBlk40ComposesOntoOrnithTarget) {
  const fs::path gguf =
      "/mnt/llm/checkpoints/hf/ornith-ai/"
      "Ornith-1.5-35B-A3B-GGUF@12393612fd4f730ff5aadc23e9b8f9648aa49ceb/"
      "Ornith-1.5-35B-Q4_K_M.gguf";
  std::error_code ec;
  if (!fs::exists(gguf, ec)) {
    GTEST_SKIP() << "Archived Ornith GGUF not present at " << gguf;
  }

  auto target_cp = import::ReadCheckpoint(gguf);
  ASSERT_TRUE(target_cp) << target_cp.error().ToString();
  EXPECT_EQ(target_cp->architecture, "qwen35moe");
  auto target_bound = import::NormalizationBound(*target_cp);
  ASSERT_TRUE(target_bound) << target_bound.error().ToString();
  const import::Checkpoint mtp_cp = *target_cp;
  auto target_plan = import::Normalize(std::move(*target_cp),
                                       {target_bound->metadata_bytes, target_bound->work_units});
  ASSERT_TRUE(target_plan) << target_plan.error().ToString();
  EXPECT_EQ(target_plan->spec().stages[0].layers.size(), 40U);

  const import::NormalizationTarget target{spec::FindMapping("qwen35moe"), target_plan->spec(),
                                           target_plan->canonical()};
  ASSERT_NE(target.mapping, nullptr);
  const import::NormalizeOptions opts{.component = "mtp"};
  auto mtp_bound = import::NormalizationBound(mtp_cp, {.component = "mtp"});
  ASSERT_TRUE(mtp_bound) << mtp_bound.error().ToString();
  auto mtp_plan =
      import::Normalize(mtp_cp, {mtp_bound->metadata_bytes, mtp_bound->work_units}, &target, opts);
  ASSERT_TRUE(mtp_plan) << mtp_plan.error().ToString();
  EXPECT_EQ(mtp_plan->canonical().architecture, "qwen35moe-mtp");
  // 20 blk.40 tensors + token_embd.weight + output.weight = 22 canonical tensors.
  EXPECT_EQ(mtp_plan->canonical().tensors.size(), 22U);

  const spec::ModelSpec& composed = mtp_plan->spec();
  ASSERT_EQ(composed.stages.size(), 2U);
  EXPECT_EQ(composed.stages[1].name, "mtp");
  ASSERT_EQ(composed.stages[1].layers.size(), 1U);
  EXPECT_EQ(composed.stages[1].layers[0].components[0].kind, "attention.dense");
  EXPECT_EQ(composed.stages[1].layers[0].components[1].kind, "ffn.moe");

  const std::array<std::span<const spec::SourceTensor>, 2> tables{target_plan->canonical().tensors,
                                                                  mtp_plan->canonical().tensors};
  auto validated =
      components::ValidateSpec(composed, tables, components::ValidationPurpose::kImport);
  ASSERT_TRUE(validated) << validated.error();

  auto t_layout = components::StageLayout(composed, 0, 4096, 1);
  ASSERT_TRUE(t_layout) << t_layout.error();
  auto d_layout = components::StageLayout(composed, 1, 4096, 1);
  ASSERT_TRUE(d_layout) << d_layout.error();
  const std::array<const model::StateLayoutDerived*, 2> stage_layouts{&*t_layout, &*d_layout};
  const components::Bindings draft_bindings{.tensors = mtp_plan->canonical().tensors,
                                            .state = &*d_layout,
                                            .stages = stage_layouts,
                                            .artifacts = tables};
  const planner::StepShape draft_shape{
      .stage = 1,
      .phase = planner::Phase::kDraft,
      .segments = {{.slot = 0, .rows = 1, .past = 1, .read_cells = 256, .outputs = 1}}};
  auto draft_step = components::BuildStep(composed, 1, draft_shape, draft_bindings);
  ASSERT_TRUE(draft_step) << draft_step.error();
  EXPECT_TRUE(draft_step->features.valid());
  EXPECT_TRUE(draft_step->logits.valid());
}

TEST(DrafterPipelineTest, Qwen4MtpDialectsCoverFusedBf16SplitFp8AndStandaloneGguf) {
  // 1. Mapping discovery for qwen4_moe / qwen4_moe_text safetensors and qwen4exp gguf MTP.
  const auto* st_moe = import::FindImportMapping("safetensors", "qwen4_moe", "mtp");
  ASSERT_NE(st_moe, nullptr);
  EXPECT_EQ(st_moe->architecture, "qwen4exp-mtp");
  const auto* st_text = import::FindImportMapping("safetensors", "qwen4_moe_text", "mtp");
  ASSERT_NE(st_text, nullptr);
  EXPECT_EQ(st_text->architecture, "qwen4exp-mtp");
  const auto* gguf_mtp = import::FindImportMapping("gguf", "qwen4exp", "mtp");
  ASSERT_NE(gguf_mtp, nullptr);
  EXPECT_EQ(gguf_mtp->architecture, "qwen4exp-mtp");

  // 2. Dialect resolution verifies fused BF16 aliases, split FP8 aliases, and standalone GGUF
  // nextn/down_inject aliases.
  auto st_resolved = spec::ResolveSourceMapping(*st_moe, "qwen4_moe", "safetensors");
  ASSERT_TRUE(st_resolved) << st_resolved.error();
  auto has_alias = [](const spec::Mapping& m, std::string_view src) {
    return std::ranges::any_of(m.tensor_aliases,
                               [&](const spec::TensorAlias& a) { return a.source == src; });
  };
  EXPECT_TRUE(has_alias(st_resolved->mapping, "mtp.layers.{layer}.mlp.experts.gate_up_proj"));
  EXPECT_TRUE(has_alias(st_resolved->mapping, "mtp.layers.{layer}.mlp.experts.down_proj"));
  EXPECT_TRUE(
      has_alias(st_resolved->mapping, "mtp.layers.{layer}.mlp.experts.{expert}.gate_proj.weight"));

  auto gguf_resolved = spec::ResolveSourceMapping(*gguf_mtp, "qwen4exp", "gguf");
  ASSERT_TRUE(gguf_resolved) << gguf_resolved.error();
  EXPECT_EQ(gguf_resolved->mapping.key_prefix, "qwen4exp");
  EXPECT_EQ(gguf_resolved->mapping.layer_count_key, "nextn_predict_layers");
  EXPECT_EQ(gguf_resolved->mapping.source_layers_key, "block_count");
  EXPECT_TRUE(has_alias(gguf_resolved->mapping, "blk.{layer}.nextn.eh_proj.weight"));
  const auto has_tensor = [](const spec::Mapping& m, std::string_view pattern) {
    return std::ranges::any_of(m.tensors,
                               [&](const spec::TensorRule& t) { return t.pattern == pattern; });
  };
  EXPECT_TRUE(has_tensor(gguf_resolved->mapping, "blk.{layer}.hc_attn_inject.weight"));
  EXPECT_TRUE(has_tensor(gguf_resolved->mapping, "blk.{layer}.hc_ffn_inject.weight"));

  // 3. Real archived standalone GGUF MTP header bounds cleanly when mounted.
  constexpr std::string_view kQwen4GgufMtp =
      "/mnt/llm/checkpoints/hf/ggml-org/Qwen4-35B-A3B-GGUF@"
      "a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/mtp-Qwen4-35B-A3B-BF16.gguf";
  if (fs::exists(kQwen4GgufMtp)) {
    auto cp = import::ReadGguf(kQwen4GgufMtp);
    ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
    auto bound = import::NormalizationBound(*cp, {.component = "mtp"});
    ASSERT_TRUE(bound.has_value()) << bound.error().ToString();
    EXPECT_EQ(bound->layers, 1U);
    EXPECT_EQ(bound->layer_base, 40U);
  }
}

TEST(DrafterPipelineTest, Qwen4Dflash2ArchivedCheckpointBoundsCleanly) {
  constexpr std::string_view kQwen4Dflash2 =
      "/mnt/llm/checkpoints/hf/RadixArk/Qwen4-35B-A3B-Dflash2@"
      "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8";
  if (!fs::exists(kQwen4Dflash2)) {
    GTEST_SKIP() << "RadixArk/Qwen4-35B-A3B-Dflash2 not mounted";
  }
  auto cp = import::ReadSafetensors(kQwen4Dflash2);
  ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
  EXPECT_EQ(cp->architecture, "qwen3");
  auto bound = import::NormalizationBound(*cp, {.component = "dflash2"});
  ASSERT_TRUE(bound.has_value()) << bound.error().ToString();
  EXPECT_EQ(bound->layers, 5U);
}

TEST(DrafterPipelineTest, Mistral4EagleArchivedCheckpointBoundsCleanly) {
  constexpr std::string_view kMistral4Eagle =
      "/mnt/llm/checkpoints/hf/mistralai/Mistral-Small-4-119B-2603-eagle@"
      "9a8ea22dca0161ff7af7879f4a0000f65314797d";
  if (!fs::exists(kMistral4Eagle)) {
    GTEST_SKIP() << "mistralai/Mistral-Small-4-119B-2603-eagle not mounted";
  }
  auto cp = import::ReadSafetensors(kMistral4Eagle);
  ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
  EXPECT_EQ(cp->architecture, "mistral4_eagle");
  // Verify Mistral params.json FP8 weights were paired with qscale_weight.
  bool saw_eagle_linear = false;
  bool saw_eagle_scale = false;
  for (const auto& t : cp->tensors) {
    if (t.name == "eagle_linear.weight") {
      saw_eagle_linear = true;
      EXPECT_EQ(t.format.encoding, format::Encoding::kFp8Scaled);
      EXPECT_EQ(t.part, format::PartRole::kCodes);
      EXPECT_TRUE(t.format.params.fp8_inputs);
      EXPECT_EQ(t.format.params.block_rows, 4096U);
      EXPECT_EQ(t.format.params.block_cols, 8192U);
    }
    if (t.name == "eagle_linear.qscale_weight") {
      saw_eagle_scale = true;
      EXPECT_EQ(t.format.encoding, format::Encoding::kFp8Scaled);
      EXPECT_EQ(t.part, format::PartRole::kBlockScales);
      EXPECT_EQ(t.scalar_storage, format::Encoding::kBF16);
      EXPECT_FALSE(t.scalar_fold.has_value());
    }
  }
  EXPECT_TRUE(saw_eagle_linear);
  EXPECT_TRUE(saw_eagle_scale);
  auto bound = import::NormalizationBound(*cp, {.component = "mistral4_eagle"});
  ASSERT_TRUE(bound.has_value()) << bound.error().ToString();
  EXPECT_EQ(bound->layers, 2U);
}

TEST(DrafterPipelineTest, LiLiCorrNativeArchivedCheckpointBoundsCleanly) {
  constexpr std::string_view kLiLiCorrHf =
      "/mnt/llm/checkpoints/hf/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr@"
      "abd478065678ee83a93821c4b3f512da24e4cecb";
  if (!fs::exists(kLiLiCorrHf)) {
    GTEST_SKIP() << "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr not mounted";
  }
  auto cp = import::ReadSafetensors(kLiLiCorrHf);
  ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
  EXPECT_EQ(cp->architecture, "qwen3");
  auto bound = import::NormalizationBound(*cp, {.component = "lilicorr"});
  ASSERT_TRUE(bound.has_value()) << bound.error().ToString();
  EXPECT_EQ(bound->layers, 5U);
}

TEST(DrafterPipelineTest, LiLiCorrGgufArchivedCheckpointBoundsCleanly) {
  constexpr std::string_view kLiLiCorrGguf =
      "/mnt/llm/checkpoints/hf/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr-GGUF@"
      "182d2987939e12f458298b5d5f6ef98912f4ad6c/"
      "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr.gguf";
  if (!fs::exists(kLiLiCorrGguf)) {
    GTEST_SKIP() << "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr-GGUF not mounted";
  }
  auto cp = import::ReadGguf(kLiLiCorrGguf);
  ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
  EXPECT_EQ(cp->architecture, "dflash");
  auto bound = import::NormalizationBound(*cp, {.component = "lilicorr"});
  ASSERT_TRUE(bound.has_value()) << bound.error().ToString();
  EXPECT_EQ(bound->layers, 5U);
}

TEST(DrafterPipelineTest, BoltGgufNormalizesAndComposesWithLiLiCorrGguf) {
  const fs::path kBoltGguf =
      "/mnt/llm/checkpoints/hf/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF@"
      "e0fecb69cb3e5e4c5e8a056fa2aec98c78e91246/"
      "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf";
  const fs::path kLiLiCorrGguf =
      "/mnt/llm/checkpoints/hf/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr-GGUF@"
      "182d2987939e12f458298b5d5f6ef98912f4ad6c/"
      "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr.gguf";
  std::error_code ec;
  if (!fs::exists(kBoltGguf, ec) || !fs::exists(kLiLiCorrGguf, ec)) {
    GTEST_SKIP() << "Archived Nemotron-3.5-Bolt GGUF / LiLiCorr GGUF not mounted";
  }

  auto target_cp = import::ReadCheckpoint(kBoltGguf);
  ASSERT_TRUE(target_cp) << target_cp.error().ToString();
  EXPECT_EQ(target_cp->architecture, "nemotron_h_moe");
  auto target_bound = import::NormalizationBound(*target_cp);
  ASSERT_TRUE(target_bound) << target_bound.error().ToString();
  auto target_plan = import::Normalize(std::move(*target_cp),
                                       {target_bound->metadata_bytes, target_bound->work_units});
  ASSERT_TRUE(target_plan) << target_plan.error().ToString();
  EXPECT_EQ(target_plan->spec().stages[0].layers.size(), 88U);

  const import::NormalizationTarget target{spec::FindMapping("nemotron_h_moe", "gguf"),
                                           target_plan->spec(), target_plan->canonical()};
  ASSERT_NE(target.mapping, nullptr);

  auto drafter_cp = import::ReadCheckpoint(kLiLiCorrGguf);
  ASSERT_TRUE(drafter_cp) << drafter_cp.error().ToString();
  EXPECT_EQ(drafter_cp->architecture, "dflash");
  const import::NormalizeOptions opts{.component = "lilicorr"};
  auto drafter_bound = import::NormalizationBound(*drafter_cp, {.component = "lilicorr"});
  ASSERT_TRUE(drafter_bound) << drafter_bound.error().ToString();
  auto drafter_plan =
      import::Normalize(std::move(*drafter_cp),
                        {drafter_bound->metadata_bytes, drafter_bound->work_units}, &target, opts);
  ASSERT_TRUE(drafter_plan) << drafter_plan.error().ToString();

  const spec::ModelSpec& composed = drafter_plan->spec();
  ASSERT_EQ(composed.stages.size(), 2U);
  EXPECT_EQ(composed.stages[1].name, "lilicorr");
  EXPECT_EQ(composed.stages[1].layers.size(), 5U);

  const std::array<std::span<const spec::SourceTensor>, 2> tables{
      target_plan->canonical().tensors, drafter_plan->canonical().tensors};
  auto validated =
      components::ValidateSpec(composed, tables, components::ValidationPurpose::kImport);
  ASSERT_TRUE(validated) << validated.error();

  auto t_layout = components::StageLayout(composed, 0, 4096, 1);
  ASSERT_TRUE(t_layout) << t_layout.error();
  const components::Bindings commit_bindings{.tensors = target_plan->canonical().tensors,
                                             .state = &*t_layout};
  const planner::StepShape kept{
      .stage = 0,
      .phase = planner::Phase::kCommit,
      .segments = {{.slot = 0, .rows = 2, .past = 0, .read_cells = 4096, .want_head = false}}};
  auto commit = components::BuildCommit(composed, 0, kept, commit_bindings);
  ASSERT_TRUE(commit) << commit.error();
  EXPECT_EQ(commit->weights.size(), 40U);
}

TEST(DrafterPipelineTest, BuildCommitBindsWeightsForMamba2Stage) {
  auto f32 = [](std::initializer_list<std::uint64_t> ne) {
    format::TensorFormat fmt{.encoding = format::Encoding::kF32};
    fmt.shape.rank = static_cast<std::uint8_t>(ne.size());
    std::size_t i = 0;
    for (const auto d : ne) fmt.shape.ne[i++] = d;
    return fmt;
  };
  constexpr std::uint64_t kWidth = 32;
  constexpr std::uint64_t kVocab = 64;
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kHeadDim = 8;
  constexpr std::uint64_t kStateSize = 8;
  constexpr std::uint64_t kGroups = 2;
  constexpr std::uint64_t kConv = 4;
  constexpr std::uint64_t kInner = kHeads * kHeadDim;
  constexpr std::uint64_t kConvCh = kInner + (2 * kGroups * kStateSize);
  constexpr std::uint64_t kInProj = (2 * kInner) + (2 * kGroups * kStateSize) + kHeads;

  spec::ModelSpec model;
  spec::Stage stage;
  stage.name = "target";
  stage.role = spec::StageRole::kTarget;
  stage.stream.width = kWidth;
  stage.embedding =
      spec::ComponentRef{.kind = "embedding.token",
                         .version = 1,
                         .weights = {{.role = "table", .tensor = "token_embd.weight"}}};
  spec::Layer layer;
  layer.components.push_back(
      spec::ComponentRef{.kind = "attention.mamba2",
                         .version = 1,
                         .params = {{"heads", std::int64_t{kHeads}},
                                    {"head_dim", std::int64_t{kHeadDim}},
                                    {"state_size", std::int64_t{kStateSize}},
                                    {"groups", std::int64_t{kGroups}},
                                    {"conv", std::int64_t{kConv}},
                                    {"eps", 1e-5},
                                    {"a_log", false},
                                    {"conv_bias", true},
                                    {"placement", std::string("pre")}},
                         .weights = {{.role = "input_norm", .tensor = "blk.0.attn_norm.weight"},
                                     {.role = "in_proj", .tensor = "blk.0.ssm_in.weight"},
                                     {.role = "conv", .tensor = "blk.0.ssm_conv1d.weight"},
                                     {.role = "conv_bias", .tensor = "blk.0.ssm_conv1d.bias"},
                                     {.role = "dt_bias", .tensor = "blk.0.ssm_dt.bias"},
                                     {.role = "a", .tensor = "blk.0.ssm_a"},
                                     {.role = "d", .tensor = "blk.0.ssm_d"},
                                     {.role = "norm", .tensor = "blk.0.ssm_norm.weight"},
                                     {.role = "output", .tensor = "blk.0.ssm_out.weight"}}});
  stage.layers.push_back(std::move(layer));
  stage.heads.final_norm =
      spec::ComponentRef{.kind = "norm.rms",
                         .version = 1,
                         .params = {{"eps", 1e-5}},
                         .weights = {{.role = "weight", .tensor = "output_norm.weight"}}};
  stage.heads.output =
      spec::ComponentRef{.kind = "head.linear",
                         .version = 1,
                         .weights = {{.role = "weight", .tensor = "output.weight"}}};
  model.stages.push_back(std::move(stage));

  const std::vector<spec::SourceTensor> tensors{
      {"token_embd.weight", f32({kWidth, kVocab})},
      {"blk.0.attn_norm.weight", f32({kWidth})},
      {"blk.0.ssm_in.weight", f32({kWidth, kInProj})},
      {"blk.0.ssm_conv1d.weight", f32({kConv, kConvCh})},
      {"blk.0.ssm_conv1d.bias", f32({kConvCh})},
      {"blk.0.ssm_dt.bias", f32({kHeads})},
      {"blk.0.ssm_a", f32({kHeads})},
      {"blk.0.ssm_d", f32({kHeads})},
      {"blk.0.ssm_norm.weight", f32({kInner})},
      {"blk.0.ssm_out.weight", f32({kInner, kWidth})},
      {"output_norm.weight", f32({kWidth})},
      {"output.weight", f32({kWidth, kVocab})},
  };

  auto layout = components::StageLayout(model, 0, 128, 2);
  ASSERT_TRUE(layout) << layout.error();
  const components::Bindings bindings{.tensors = tensors, .state = &*layout};

  // Single-owner and multi-owner commits both bind blk.0.ssm_a cleanly.
  for (const std::size_t n_seg : {std::size_t{1}, std::size_t{2}}) {
    planner::StepShape kept{.stage = 0, .phase = planner::Phase::kCommit, .segments = {}};
    for (std::size_t s = 0; s < n_seg; ++s) {
      kept.segments.push_back({.slot = static_cast<std::uint8_t>(s),
                               .rows = 3,
                               .past = 0,
                               .read_cells = 128,
                               .want_head = false});
    }
    auto commit = components::BuildCommit(model, 0, kept, bindings);
    ASSERT_TRUE(commit) << commit.error();
    ASSERT_EQ(commit->weights.size(), 1U);
    ASSERT_EQ(commit->weights[0].parts.size(), 1U);
    EXPECT_EQ(commit->weights[0].parts[0].first, "blk.0.ssm_a");
  }
}

TEST(DrafterPipelineTest, LiLiCorrHeadEmitMatchesReferenceBothBiasModes) {
  using namespace llmp::components;
  const ComponentDef* def = Find("head.linear", 1);
  ASSERT_NE(def, nullptr);

  constexpr std::uint64_t kWidth = 8;
  constexpr std::uint64_t kVocab = 12;
  constexpr std::uint64_t kTopK = 4;
  constexpr std::uint64_t kHidden = 8;
  constexpr std::uint64_t kHeads = 2;
  constexpr std::uint64_t kMlp = 16;
  constexpr std::uint64_t kFactor = 8;
  constexpr std::uint64_t kBlockSize = 4;  // max_slots = 3

  auto run_mode = [&](bool pre_attn_bias) {
    spec::ComponentRef ref{
        .kind = "head.linear",
        .version = 1,
        .params =
            {
                {.name = "gather", .value = true},
                {.name = "lilicorr_topk", .value = std::int64_t{kTopK}},
                {.name = "lilicorr_hidden", .value = std::int64_t{kHidden}},
                {.name = "lilicorr_heads", .value = std::int64_t{kHeads}},
                {.name = "lilicorr_mlp_hidden", .value = std::int64_t{kMlp}},
                {.name = "lilicorr_factor_dim", .value = std::int64_t{kFactor}},
                {.name = "lilicorr_block_size", .value = std::int64_t{kBlockSize}},
                {.name = "lilicorr_eps", .value = 1e-6},
                {.name = "lilicorr_vector_eps", .value = 1e-4},
                {.name = "lilicorr_logit_scale", .value = 8.0},
                {.name = "lilicorr_attn_bias", .value = pre_attn_bias},
            },
    };
    const StageFacts stage{.width = kWidth, .context = 256};
    auto inst = MakeInstance(ref, stage, Site::kOutput, 0, 0);
    ASSERT_TRUE(inst.has_value()) << inst.error();
    auto shapes = def->shapes(*inst);
    ASSERT_TRUE(shapes.has_value()) << shapes.error();

    // Deterministic F32 weights for all roles.
    std::vector<std::vector<float>> weights(def->roles.size());
    std::vector<format::TensorFormat> formats(def->roles.size());
    std::uint32_t seed = 0x12345678U;
    auto next_f32 = [&]() {
      seed = seed * 1664525U + 1013904223U;
      return (static_cast<float>(seed & 0xFFFFU) / 32768.0F - 1.0F) * 0.25F;
    };
    for (const RoleShape& rs : *shapes) {
      format::Shape sh{.ne = rs.ne, .rank = rs.rank};
      if (rs.role == 0 || def->roles[rs.role].name == "lilicorr_table") {
        sh.ne[1] = kVocab;
        sh.rank = 2;
      }
      format::TensorFormat fmt{
          .encoding = format::Encoding::kF32, .layout = format::Layout::kDense, .shape = sh};
      formats[rs.role] = fmt;
      const std::uint64_t elems = sh.ne[0] * sh.ne[1] * sh.ne[2] * sh.ne[3];
      weights[rs.role].resize(elems);
      for (float& v : weights[rs.role]) v = next_f32();
      // Keep norms near 1.0 for realistic conditioning.
      if (def->roles[rs.role].name.find("norm") != std::string_view::npos &&
          def->roles[rs.role].name.find("_b") == std::string_view::npos) {
        for (float& v : weights[rs.role]) v = 1.0F + 0.1F * v;
      }
      // Make attention bias large and asymmetric so head/slot permutation is load-bearing.
      if (def->roles[rs.role].name == "lilicorr_rel_bias" ||
          def->roles[rs.role].name == "lilicorr_same_bias" ||
          def->roles[rs.role].name == "lilicorr_attn_bias") {
        for (std::size_t idx = 0; idx < weights[rs.role].size(); ++idx) {
          weights[rs.role][idx] =
              weights[rs.role][idx] * 24.0F + static_cast<float>(idx % 5) - 2.0F;
        }
      }
    }

    // Three joined segments: seg 0 inactive (0 outputs), seg 1 (anchor + 3 mask outputs),
    // seg 2 (anchor + 2 mask outputs < block_size - 1).
    const planner::StepShape step_shape{
        .phase = planner::Phase::kDraft,
        .segments =
            {
                planner::Segment{.slot = 0,
                                 .rows = 1,
                                 .past = 2,
                                 .read_cells = 64,
                                 .outputs = 0,
                                 .greedy = false},
                planner::Segment{.slot = 1,
                                 .rows = 4,
                                 .past = 5,
                                 .read_cells = 64,
                                 .outputs = 3,
                                 .greedy = true},
                planner::Segment{.slot = 2,
                                 .rows = 3,
                                 .past = 7,
                                 .read_cells = 64,
                                 .outputs = 2,
                                 .greedy = true},
            },
    };
    const std::uint64_t total_rows = 8;
    const std::uint64_t total_outputs = 5;

    std::vector<float> stream_f32(total_rows * kWidth);
    std::vector<double> stream_f64(total_rows * kWidth);
    for (std::size_t i = 0; i < stream_f32.size(); ++i) {
      stream_f32[i] = next_f32() * 2.0F;
      stream_f64[i] = static_cast<double>(stream_f32[i]);
    }
    std::vector<float> side_f32(total_rows * kWidth, 0.0F);
    std::vector<double> side_f64(step_shape.segments.size() * kWidth);
    for (std::size_t i = 0; i < side_f64.size(); ++i) {
      side_f32[i] = next_f32() * 2.0F;
      side_f64[i] = static_cast<double>(side_f32[i]);
    }

    // Reference execution.
    RefIO io{
        .instance = &*inst,
        .segments = {{.rows = 1, .past = 2, .outputs = 0},
                     {.rows = 4, .past = 5, .outputs = 3},
                     {.rows = 3, .past = 7, .outputs = 2}},
        .stream = stream_f64,
        .side = side_f64,
        .weights = weights,
        .greedy = true,
    };
    auto ref_ok = def->reference(io);
    ASSERT_TRUE(ref_ok.has_value()) << ref_ok.error();
    ASSERT_EQ(io.tokens_out.size(), total_outputs);

    // Emit + CPU reference graph execution.
    auto built = BuildComponent(*inst, step_shape, formats, {}, {.side = kWidth});
    ASSERT_TRUE(built.has_value()) << built.error();
    ASSERT_TRUE(built->step.greedy.valid());

    auto exec = kernels::reference::Executor::Create(built->step.graph);
    ASSERT_TRUE(exec.has_value()) << exec.error().detail;
    ASSERT_TRUE(exec->BindValues(built->stream_in, stream_f32).has_value());
    ASSERT_TRUE(exec->BindValues(built->side_in, side_f32).has_value());
    const std::vector<std::int32_t> tokens(total_rows, 0);
    for (const StepInput& inp : built->step.inputs) {
      if (inp.tensor == built->stream_in || inp.tensor == built->side_in) continue;
      auto vals = InputValues(inp, step_shape, tokens);
      ASSERT_TRUE(vals.has_value()) << vals.error();
      ASSERT_TRUE(exec->BindInts(inp.tensor, *vals).has_value());
    }
    for (std::size_t r = 0; r < weights.size(); ++r) {
      if (built->weights[r].valid()) {
        ASSERT_TRUE(exec->BindValues(built->weights[r], weights[r]).has_value());
      }
    }
    auto ran = exec->Run();
    ASSERT_TRUE(ran.has_value()) << ran.error().detail;
    auto got_tokens = exec->Ints(built->step.greedy);
    ASSERT_TRUE(got_tokens.has_value()) << got_tokens.error().detail;
    ASSERT_EQ(got_tokens->size(), total_outputs);
    for (std::size_t i = 0; i < total_outputs; ++i) {
      EXPECT_EQ((*got_tokens)[i], io.tokens_out[i])
          << "pre_attn_bias=" << pre_attn_bias << " output[" << i << "]";
    }
  };

  run_mode(/*pre_attn_bias=*/false);
  run_mode(/*pre_attn_bias=*/true);
}

TEST(DrafterPipelineTest, LiLiCorrHeadLargeVocabNoVocabSoftmaxAndDescendingRankOrder) {
  using namespace llmp::components;
  const ComponentDef* def = Find("head.linear", 1);
  ASSERT_NE(def, nullptr);

  constexpr std::uint64_t kWidth = 4;
  constexpr std::uint64_t kVocab = 65536;  // > 32768 (exceeds GPU opt-in SMEM for SoftMax)
  constexpr std::uint64_t kTopK = 4;
  constexpr std::uint64_t kHidden = 4;
  constexpr std::uint64_t kHeads = 2;
  constexpr std::uint64_t kMlp = 8;
  constexpr std::uint64_t kFactor = 4;
  constexpr std::uint64_t kBlockSize = 3;  // max_slots = 2

  spec::ComponentRef ref{
      .kind = "head.linear",
      .version = 1,
      .params =
          {
              {.name = "gather", .value = true},
              {.name = "lilicorr_topk", .value = std::int64_t{kTopK}},
              {.name = "lilicorr_hidden", .value = std::int64_t{kHidden}},
              {.name = "lilicorr_heads", .value = std::int64_t{kHeads}},
              {.name = "lilicorr_mlp_hidden", .value = std::int64_t{kMlp}},
              {.name = "lilicorr_factor_dim", .value = std::int64_t{kFactor}},
              {.name = "lilicorr_block_size", .value = std::int64_t{kBlockSize}},
              {.name = "lilicorr_eps", .value = 1e-6},
              {.name = "lilicorr_vector_eps", .value = 1e-4},
              {.name = "lilicorr_logit_scale", .value = 8.0},
              {.name = "lilicorr_attn_bias", .value = false},
          },
  };
  const StageFacts stage{.width = kWidth, .context = 64};
  auto inst = MakeInstance(ref, stage, Site::kOutput, 0, 0);
  ASSERT_TRUE(inst.has_value()) << inst.error();
  auto shapes = def->shapes(*inst);
  ASSERT_TRUE(shapes.has_value()) << shapes.error();

  std::vector<std::vector<float>> weights(def->roles.size());
  std::vector<format::TensorFormat> formats(def->roles.size());
  std::uint32_t seed = 0x55AA1234U;
  auto next_f32 = [&]() {
    seed = seed * 1664525U + 1013904223U;
    return (static_cast<float>(seed & 0xFFFFU) / 32768.0F - 1.0F) * 0.2F;
  };
  for (const RoleShape& rs : *shapes) {
    format::Shape sh{.ne = rs.ne, .rank = rs.rank};
    if (rs.role == 0 || def->roles[rs.role].name == "lilicorr_table") {
      sh.ne[1] = kVocab;
      sh.rank = 2;
    }
    format::TensorFormat fmt{
        .encoding = format::Encoding::kF32, .layout = format::Layout::kDense, .shape = sh};
    formats[rs.role] = fmt;
    const std::uint64_t elems = sh.ne[0] * sh.ne[1] * sh.ne[2] * sh.ne[3];
    weights[rs.role].resize(elems);
    for (float& v : weights[rs.role]) v = next_f32();
    if (def->roles[rs.role].name.find("norm") != std::string_view::npos &&
        def->roles[rs.role].name.find("_b") == std::string_view::npos) {
      for (float& v : weights[rs.role]) v = 1.0F + 0.1F * v;
    }
  }
  // Force non-monotonic top-K token IDs on the output rows:
  // highest logit at ID 50000, 2nd at ID 1000, 3rd at ID 60000, 4th at ID 2000.
  auto& lm_head = weights[0];
  std::fill(lm_head.begin(), lm_head.end(), 0.0F);
  lm_head[50000U * kWidth + 0U] = 10.0F;
  lm_head[1000U * kWidth + 0U] = 8.0F;
  lm_head[60000U * kWidth + 0U] = 6.0F;
  lm_head[2000U * kWidth + 0U] = 4.0F;

  const planner::StepShape step_shape{
      .phase = planner::Phase::kDraft,
      .segments = {planner::Segment{
          .slot = 0, .rows = 3, .past = 2, .read_cells = 32, .outputs = 2, .greedy = true}},
  };
  std::vector<float> stream_f32(3U * kWidth, 0.0F);
  stream_f32[1U * kWidth + 0U] = 1.0F;
  stream_f32[2U * kWidth + 0U] = 1.0F;
  std::vector<double> stream_f64(stream_f32.begin(), stream_f32.end());
  std::vector<float> side_f32(3U * kWidth, 0.25F);
  std::vector<double> side_f64(kWidth, 0.25);

  RefIO io{
      .instance = &*inst,
      .segments = {{.rows = 3, .past = 2, .outputs = 2}},
      .stream = stream_f64,
      .side = side_f64,
      .weights = weights,
      .greedy = true,
  };
  ASSERT_TRUE(def->reference(io).has_value());
  ASSERT_EQ(io.tokens_out.size(), 2U);

  auto built = BuildComponent(*inst, step_shape, formats, {}, {.side = kWidth});
  ASSERT_TRUE(built.has_value()) << built.error();
  bool has_argsort = false;
  bool has_sum_rows = false;
  for (const ir::Node& node : built->step.graph.nodes()) {
    if (node.key.op == ir::Op::kSoftMax) {
      EXPECT_LT(built->step.graph.tensor(node.src[0]).ne(0), kVocab)
          << "LiLiCorr must not emit a vocab-wide SoftMax";
    }
    if (node.key.op == ir::Op::kArgsort) has_argsort = true;
    if (node.key.op == ir::Op::kSumRows) has_sum_rows = true;
  }
  EXPECT_TRUE(has_argsort);
  EXPECT_TRUE(has_sum_rows);

  auto exec = kernels::reference::Executor::Create(built->step.graph);
  ASSERT_TRUE(exec.has_value()) << exec.error().detail;
  ASSERT_TRUE(exec->BindValues(built->stream_in, stream_f32).has_value());
  ASSERT_TRUE(exec->BindValues(built->side_in, side_f32).has_value());
  const std::vector<std::int32_t> tokens(3U, 0);
  for (const StepInput& inp : built->step.inputs) {
    if (inp.tensor == built->stream_in || inp.tensor == built->side_in) continue;
    auto vals = InputValues(inp, step_shape, tokens);
    ASSERT_TRUE(vals.has_value()) << vals.error();
    ASSERT_TRUE(exec->BindInts(inp.tensor, *vals).has_value());
  }
  for (std::size_t r = 0; r < weights.size(); ++r) {
    if (built->weights[r].valid()) {
      ASSERT_TRUE(exec->BindValues(built->weights[r], weights[r]).has_value());
    }
  }
  auto ran = exec->Run();
  ASSERT_TRUE(ran.has_value()) << ran.error().detail;
  auto got_tokens = exec->Ints(built->step.greedy);
  ASSERT_TRUE(got_tokens.has_value()) << got_tokens.error().detail;
  ASSERT_EQ(got_tokens->size(), 2U);
  EXPECT_EQ((*got_tokens)[0], io.tokens_out[0]);
  EXPECT_EQ((*got_tokens)[1], io.tokens_out[1]);
}

TEST(DrafterPipelineTest, BoltGgufVsNativeSpecParity) {
  const fs::path kBoltGguf =
      "/mnt/llm/checkpoints/hf/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF@"
      "e0fecb69cb3e5e4c5e8a056fa2aec98c78e91246/"
      "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf";
  const fs::path kBoltNative =
      "/mnt/llm/checkpoints/hf/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB@"
      "c6cc2e8ffa353403213d6b9b18aaf8eb684d705a";
  std::error_code ec;
  if (!fs::exists(kBoltGguf, ec) || !fs::exists(kBoltNative, ec)) {
    GTEST_SKIP() << "Archived Nemotron-3.5-Bolt checkpoints not mounted";
  }

  auto norm = [](const fs::path& p) {
    auto cp = import::ReadCheckpoint(p);
    EXPECT_TRUE(cp) << (cp ? "" : cp.error().ToString());
    auto b = import::NormalizationBound(*cp);
    EXPECT_TRUE(b) << (b ? "" : b.error().ToString());
    auto pl = import::Normalize(std::move(*cp), {b->metadata_bytes, b->work_units});
    EXPECT_TRUE(pl) << (pl ? "" : pl.error().ToString());
    return std::move(*pl);
  };
  auto gguf = norm(kBoltGguf);
  auto native = norm(kBoltNative);

  const auto& gs = gguf.spec().stages[0];
  const auto& ns = native.spec().stages[0];
  ASSERT_EQ(gs.layers.size(), 88U);
  ASSERT_EQ(gs.layers.size(), ns.layers.size());
  EXPECT_EQ(gs.folds, ns.folds);
  EXPECT_TRUE(std::ranges::contains(gs.folds, "ssm.a_neg_exp"));

  for (std::size_t l = 0; l < gs.layers.size(); ++l) {
    ASSERT_EQ(gs.layers[l].components.size(), ns.layers[l].components.size());
    const auto& gc = gs.layers[l].components[0];
    const auto& nc = ns.layers[l].components[0];
    EXPECT_EQ(gc.kind, nc.kind) << "layer " << l;
    if (gc.kind == "attention.mamba2") {
      const auto* g_alog = gc.Find("a_log");
      EXPECT_TRUE(g_alog == nullptr || !std::get<bool>(g_alog->value))
          << "layer " << l << " must not double-apply -exp(a) on GGUF ssm_a";
    }
    for (const auto& [k, nv] : nc.params) {
      if (k == "dt_min") continue;  // native explicitly records default 0.0
      const auto* gp = gc.Find(k);
      ASSERT_NE(gp, nullptr) << "layer " << l << " missing param " << k;
      if (const auto* nd = std::get_if<double>(&nv)) {
        const auto* gd = std::get_if<double>(&gp->value);
        ASSERT_NE(gd, nullptr) << "layer " << l << " param " << k;
        EXPECT_FLOAT_EQ(static_cast<float>(*gd), static_cast<float>(*nd))
            << "layer " << l << " param " << k;
      } else {
        EXPECT_EQ(gp->value, nv) << "layer " << l << " param " << k;
      }
    }
    for (const auto& [k, gv] : gc.params) {
      const auto* np = nc.Find(k);
      ASSERT_NE(np, nullptr) << "layer " << l << " extra param " << k;
      if (!std::holds_alternative<double>(gv)) {
        EXPECT_EQ(gv, np->value) << "layer " << l << " param " << k;
      }
    }
  }
}

}  // namespace
}  // namespace llmp::model
