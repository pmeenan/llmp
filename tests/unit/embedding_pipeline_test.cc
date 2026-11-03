// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "model/embedding_pipeline.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "ir/verify.h"
#include "kernels/reference/exec.h"
#include "support/embedding_reference.h"

namespace llmp::model {
namespace {

TEST(EmbeddingPipelineTest, ResolveEmbeddingTaskPrefixCoversAll20Tasks) {
  // Query / Search tasks
  const std::vector<std::string_view> query_tasks = {
      "Retrieval-query", "query", "SearchQuery", "Retrieval", "Reranking", "BitextMining",
  };
  for (const auto task : query_tasks) {
    auto res = ResolveEmbeddingTaskPrefix(task);
    ASSERT_TRUE(res.has_value()) << "failed for task: " << task;
    EXPECT_EQ(*res, "task: search result | query: ") << "failed for task: " << task;
  }

  // Document tasks without title
  const std::vector<std::string_view> doc_tasks = {
      "Retrieval-document",
      "Document",
      "document",
  };
  for (const auto task : doc_tasks) {
    auto res = ResolveEmbeddingTaskPrefix(task);
    ASSERT_TRUE(res.has_value()) << "failed for task: " << task;
    EXPECT_EQ(*res, "title: none | text: ") << "failed for task: " << task;
  }

  // Document tasks with custom title
  for (const auto task : doc_tasks) {
    auto res = ResolveEmbeddingTaskPrefix(task, "Quantum Supremacy");
    ASSERT_TRUE(res.has_value()) << "failed for task: " << task;
    EXPECT_EQ(*res, "title: Quantum Supremacy | text: ") << "failed for task: " << task;
  }

  // Code retrieval tasks
  const std::vector<std::string_view> code_tasks = {
      "CodeRetrieval",
      "InstructionRetrieval",
  };
  for (const auto task : code_tasks) {
    auto res = ResolveEmbeddingTaskPrefix(task);
    ASSERT_TRUE(res.has_value()) << "failed for task: " << task;
    EXPECT_EQ(*res, "task: code retrieval | query: ") << "failed for task: " << task;
  }

  // Classification tasks
  const std::vector<std::string_view> class_tasks = {
      "Classification",
      "MultilabelClassification",
  };
  for (const auto task : class_tasks) {
    auto res = ResolveEmbeddingTaskPrefix(task);
    ASSERT_TRUE(res.has_value()) << "failed for task: " << task;
    EXPECT_EQ(*res, "task: classification | query: ") << "failed for task: " << task;
  }

  // Clustering
  {
    auto res = ResolveEmbeddingTaskPrefix("Clustering");
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(*res, "task: clustering | query: ");
  }

  // Fact Checking
  {
    auto res = ResolveEmbeddingTaskPrefix("FactChecking");
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(*res, "task: fact checking | query: ");
  }

  // Question Answering
  {
    auto res = ResolveEmbeddingTaskPrefix("QuestionAnswering");
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(*res, "task: question answering | query: ");
  }

  // Semantic similarity and summarization
  const std::vector<std::string_view> similarity_tasks = {
      "STS",
      "PairClassification",
      "SentenceSimilarity",
      "Summarization",
  };
  for (const auto task : similarity_tasks) {
    auto res = ResolveEmbeddingTaskPrefix(task);
    ASSERT_TRUE(res.has_value()) << "failed for task: " << task;
    EXPECT_EQ(*res, "task: sentence similarity | query: ") << "failed for task: " << task;
  }

  // Rejection of unknown task
  EXPECT_FALSE(ResolveEmbeddingTaskPrefix("NonExistentTask").has_value());
  EXPECT_FALSE(ResolveEmbeddingTaskPrefix("").has_value());
}

TEST(EmbeddingPipelineTest, MeanPoolHiddenStatesComputesUnmaskedAverage) {
  // 3 tokens, hidden_dim = 4
  const std::vector<float> hidden_states = {
      1.0F, 2.0F,  3.0F,  4.0F,  // t = 0
      5.0F, 6.0F,  7.0F,  8.0F,  // t = 1
      9.0F, 10.0F, 11.0F, 12.0F  // t = 2
  };

  // 1. Without mask (all unmasked)
  auto res_no_mask = MeanPoolHiddenStates(hidden_states, {}, 3, 4);
  ASSERT_TRUE(res_no_mask.has_value());
  ASSERT_EQ(res_no_mask->size(), 4U);
  EXPECT_FLOAT_EQ((*res_no_mask)[0], 5.0F);  // (1 + 5 + 9) / 3
  EXPECT_FLOAT_EQ((*res_no_mask)[1], 6.0F);  // (2 + 6 + 10) / 3
  EXPECT_FLOAT_EQ((*res_no_mask)[2], 7.0F);  // (3 + 7 + 11) / 3
  EXPECT_FLOAT_EQ((*res_no_mask)[3], 8.0F);  // (4 + 8 + 12) / 3

  // 2. With attention mask (ignore token 1)
  const std::vector<std::uint8_t> mask = {1, 0, 1};
  auto res_masked = MeanPoolHiddenStates(hidden_states, mask, 3, 4);
  ASSERT_TRUE(res_masked.has_value());
  ASSERT_EQ(res_masked->size(), 4U);
  EXPECT_FLOAT_EQ((*res_masked)[0], 5.0F);  // (1 + 9) / 2
  EXPECT_FLOAT_EQ((*res_masked)[1], 6.0F);  // (2 + 10) / 2
  EXPECT_FLOAT_EQ((*res_masked)[2], 7.0F);  // (3 + 11) / 2
  EXPECT_FLOAT_EQ((*res_masked)[3], 8.0F);  // (4 + 12) / 2

  // 3. Error handling
  EXPECT_FALSE(MeanPoolHiddenStates(hidden_states, mask, 0, 4).has_value());
  EXPECT_FALSE(MeanPoolHiddenStates(hidden_states, mask, 3, 0).has_value());
  EXPECT_FALSE(MeanPoolHiddenStates(hidden_states, mask, 2, 4).has_value());  // size mismatch
  const std::vector<std::uint8_t> bad_mask = {1, 1};
  EXPECT_FALSE(
      MeanPoolHiddenStates(hidden_states, bad_mask, 3, 4).has_value());  // mask length mismatch
  const std::vector<std::uint8_t> all_masked = {0, 0, 0};
  EXPECT_FALSE(
      MeanPoolHiddenStates(hidden_states, all_masked, 3, 4).has_value());  // active count is 0
}

TEST(EmbeddingPipelineTest, ProjectMeanPooledEmbeddingAppliesLinearProjection) {
  const std::vector<float> pooled = {2.0F, 3.0F};
  // projection_weight shape [3, 2] (3 outputs, 2 inputs)
  const std::vector<float> weights = {
      1.0F, 0.0F,  // row 0: out0 = 2*1 + 3*0 = 2
      0.0F, 2.0F,  // row 1: out1 = 2*0 + 3*2 = 6
      3.0F, 4.0F   // row 2: out2 = 2*3 + 3*4 = 18
  };

  auto proj = ProjectMeanPooledEmbedding(pooled, weights, 2, 3);
  ASSERT_TRUE(proj.has_value());
  ASSERT_EQ(proj->size(), 3U);
  EXPECT_FLOAT_EQ((*proj)[0], 2.0F);
  EXPECT_FLOAT_EQ((*proj)[1], 6.0F);
  EXPECT_FLOAT_EQ((*proj)[2], 18.0F);

  // Error handling
  EXPECT_FALSE(ProjectMeanPooledEmbedding(pooled, weights, 0, 3).has_value());
  EXPECT_FALSE(ProjectMeanPooledEmbedding(pooled, weights, 2, 0).has_value());
  const std::vector<float> bad_pooled = {2.0F};
  EXPECT_FALSE(ProjectMeanPooledEmbedding(bad_pooled, weights, 2, 3).has_value());
  const std::vector<float> bad_weights = {1.0F, 2.0F};
  EXPECT_FALSE(ProjectMeanPooledEmbedding(pooled, bad_weights, 2, 3).has_value());
}

TEST(EmbeddingPipelineTest, TruncateAndNormalizeEmbeddingSupportsMatryoshkaDimensions) {
  // Create 768-dim vector with non-zero elements
  std::vector<float> embedding(768);
  for (std::size_t i = 0; i < 768; ++i) {
    embedding[i] = static_cast<float>(i + 1);
  }

  const std::vector<std::uint32_t> matryoshka_dims = {768, 512, 256, 128};
  for (const auto dim : matryoshka_dims) {
    auto norm_emb = TruncateAndNormalizeEmbedding(embedding, dim);
    ASSERT_TRUE(norm_emb.has_value()) << "failed for dim: " << dim;
    ASSERT_EQ(norm_emb->size(), dim);

    // Verify L2 norm is 1.0
    double sum_sq = 0.0;
    for (const float val : *norm_emb) {
      sum_sq += static_cast<double>(val) * static_cast<double>(val);
    }
    EXPECT_NEAR(std::sqrt(sum_sq), 1.0, 1e-5);
  }

  // Unsupported dimensions should be rejected
  EXPECT_FALSE(TruncateAndNormalizeEmbedding(embedding, 64).has_value());
  EXPECT_FALSE(TruncateAndNormalizeEmbedding(embedding, 384).has_value());
  EXPECT_FALSE(TruncateAndNormalizeEmbedding(embedding, 0).has_value());
  EXPECT_FALSE(TruncateAndNormalizeEmbedding(embedding, 1024).has_value());
}

TEST(EmbeddingPipelineTest, CosineSimilarityCalculatesExpectedMetric) {
  const std::vector<float> a = {1.0F, 0.0F, 0.0F};
  const std::vector<float> b = {1.0F, 0.0F, 0.0F};
  const std::vector<float> c = {0.0F, 1.0F, 0.0F};
  const std::vector<float> d = {-1.0F, 0.0F, 0.0F};

  // Self similarity = 1.0
  auto sim_ab = CosineSimilarity(a, b);
  ASSERT_TRUE(sim_ab.has_value());
  EXPECT_NEAR(*sim_ab, 1.0F, 1e-6F);

  // Orthogonal = 0.0
  auto sim_ac = CosineSimilarity(a, c);
  ASSERT_TRUE(sim_ac.has_value());
  EXPECT_NEAR(*sim_ac, 0.0F, 1e-6F);

  // Opposite = -1.0
  auto sim_ad = CosineSimilarity(a, d);
  ASSERT_TRUE(sim_ad.has_value());
  EXPECT_NEAR(*sim_ad, -1.0F, 1e-6F);

  // Error handling
  const std::vector<float> bad_len = {1.0F, 0.0F};
  EXPECT_FALSE(CosineSimilarity(a, bad_len).has_value());
  EXPECT_FALSE(CosineSimilarity({}, {}).has_value());
}

TEST(EmbeddingPipelineTest, InspectEmbeddingGemma2ConfigParsesRealArchivedCheckpoint) {
  const std::filesystem::path checkpoint_dir =
      "/mnt/llm/checkpoints/hf/google/embeddinggemma-2@914f7f89142e33e77833254d9c9b90c3cef7303b";
  const std::filesystem::path config_path = checkpoint_dir / "config.json";

  std::error_code ec;
  ASSERT_TRUE(std::filesystem::exists(config_path, ec))
      << "real archived checkpoint not accessible at " << config_path;

  std::ifstream f(config_path);
  ASSERT_TRUE(f.is_open());
  std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

  auto info = InspectEmbeddingGemma2Config(content);
  ASSERT_TRUE(info.has_value()) << info.error();

  EXPECT_EQ(info->model_type, "embedding_gemma2");
  EXPECT_EQ(info->text_layers, 24U);
  EXPECT_EQ(info->text_hidden_size, 512U);
  EXPECT_EQ(info->text_intermediate_size, 2048U);
  EXPECT_EQ(info->embedding_dim, 768U);
  EXPECT_EQ(info->ple_hidden_size, 512U);
  EXPECT_EQ(info->vocab_size, 262144U);
  EXPECT_EQ(info->max_position_embeddings, 262144U);
  EXPECT_EQ(info->sliding_window, 512U);
  EXPECT_EQ(info->sliding_head_dim, 256U);
  EXPECT_EQ(info->sliding_num_heads, 4U);
  EXPECT_EQ(info->sliding_num_kv_heads, 2U);
  EXPECT_DOUBLE_EQ(info->sliding_rope_theta, 10000.0);
  EXPECT_EQ(info->full_head_dim, 512U);
  EXPECT_EQ(info->full_num_kv_heads, 1U);
  EXPECT_DOUBLE_EQ(info->full_rope_theta, 1000000.0);

  const std::vector<std::uint32_t> expected_full_layers = {5, 11, 17, 23};
  EXPECT_EQ(info->full_attention_layers, expected_full_layers);

  EXPECT_EQ(info->vision_layers, 16U);
  EXPECT_EQ(info->vision_hidden_size, 768U);
  EXPECT_EQ(info->vision_patch_size, 16U);
  EXPECT_EQ(info->vision_pooling_kernel_size, 3U);
  EXPECT_EQ(info->vision_default_output_length, 280U);

  EXPECT_EQ(info->audio_layers, 12U);
  EXPECT_EQ(info->audio_hidden_size, 1024U);
  EXPECT_EQ(info->audio_output_proj_dims, 1536U);
  EXPECT_EQ(info->audio_chunk_size, 12U);
  EXPECT_EQ(info->audio_context_left, 13U);
  EXPECT_EQ(info->audio_conv_kernel_size, 5U);

  EXPECT_EQ(info->boi_token_id, 255999U);
  EXPECT_EQ(info->eoi_token_id, 258882U);
  EXPECT_EQ(info->image_token_id, 258880U);
  EXPECT_EQ(info->boa_token_id, 256000U);
  EXPECT_EQ(info->eoa_token_id, 258883U);
  EXPECT_EQ(info->audio_token_id, 258881U);
  EXPECT_EQ(info->video_token_id, 258884U);
}

TEST(EmbeddingPipelineTest, InspectSafetensorsHeaderAssertsExactKeyShapes) {
  const std::filesystem::path checkpoint_dir =
      "/mnt/llm/checkpoints/hf/google/embeddinggemma-2@914f7f89142e33e77833254d9c9b90c3cef7303b";
  const std::filesystem::path safetensors_path = checkpoint_dir / "model.safetensors";

  std::error_code ec;
  ASSERT_TRUE(std::filesystem::exists(safetensors_path, ec))
      << "real archived checkpoint not accessible at " << safetensors_path;

  std::ifstream f(safetensors_path, std::ios::binary);
  ASSERT_TRUE(f.is_open());

  std::uint64_t header_len = 0;
  f.read(reinterpret_cast<char*>(&header_len), 8);
  ASSERT_TRUE(f.good());
  ASSERT_GT(header_len, 0U);
  ASSERT_LT(header_len, 64ULL * 1024ULL * 1024ULL);

  std::string header_json(header_len, '\0');
  f.read(header_json.data(), static_cast<std::streamsize>(header_len));
  ASSERT_TRUE(f.good());

  auto doc = base::json::Parse(header_json);
  ASSERT_TRUE(doc.has_value()) << doc.error().ToString();
  const auto root = doc->root();
  ASSERT_TRUE(root.is_object());

  const auto get_shape = [&](std::string_view name) -> std::vector<std::uint64_t> {
    const auto tensor = root.find(name);
    if (!tensor || !tensor->is_object()) return {};
    const auto shape_arr = tensor->find("shape");
    if (!shape_arr || !shape_arr->is_array()) return {};
    std::vector<std::uint64_t> shape;
    for (std::size_t i = 0; i < shape_arr->size(); ++i) {
      const auto dim = shape_arr->at(i).int64();
      if (dim && *dim >= 0) shape.push_back(static_cast<std::uint64_t>(*dim));
    }
    return shape;
  };

  // language_model.embedding_projection.weight [768, 512]
  const std::vector<std::uint64_t> expected_lm_proj = {768, 512};
  EXPECT_EQ(get_shape("language_model.embedding_projection.weight"), expected_lm_proj);

  // language_model.ple.per_layer_model_projection.weight [12288, 512]
  const std::vector<std::uint64_t> expected_ple_proj = {12288, 512};
  EXPECT_EQ(get_shape("language_model.ple.per_layer_model_projection.weight"), expected_ple_proj);

  // embed_vision.embedding_projection.weight [512, 768]
  const std::vector<std::uint64_t> expected_vision_proj = {512, 768};
  EXPECT_EQ(get_shape("embed_vision.embedding_projection.weight"), expected_vision_proj);

  // embed_audio.embedding_projection.weight [512, 1536]
  const std::vector<std::uint64_t> expected_audio_proj = {512, 1536};
  EXPECT_EQ(get_shape("embed_audio.embedding_projection.weight"), expected_audio_proj);
}

TEST(EmbeddingPipelineTest, BuildAndExecuteEmbeddingGemma2HeadGraphMatchesReferencePipeline) {
  const std::uint32_t seq_len = 5;
  const std::uint32_t hidden_dim = 512;
  const std::uint32_t embedding_dim = 768;

  std::vector<float> hidden(seq_len * hidden_dim);
  for (std::size_t i = 0; i < hidden.size(); ++i) {
    hidden[i] = 0.08F * std::sin(static_cast<float>(i) * 0.023F + 0.1F);
  }
  const std::vector<std::uint8_t> mask = {1, 1, 1, 0, 0};

  std::vector<float> proj_weight(embedding_dim * hidden_dim);
  for (std::size_t i = 0; i < proj_weight.size(); ++i) {
    proj_weight[i] = 0.03F * std::cos(static_cast<float>(i) * 0.017F - 0.3F);
  }

  auto pool_weights = BuildEmbeddingPoolWeights(mask, seq_len);
  ASSERT_TRUE(pool_weights.has_value()) << pool_weights.error();

  auto ref_pooled = MeanPoolHiddenStates(hidden, mask, seq_len, hidden_dim);
  ASSERT_TRUE(ref_pooled.has_value()) << ref_pooled.error();
  auto ref_proj = ProjectMeanPooledEmbedding(*ref_pooled, proj_weight, hidden_dim, embedding_dim);
  ASSERT_TRUE(ref_proj.has_value()) << ref_proj.error();

  for (std::uint32_t target_dim : {768U, 512U, 256U, 128U}) {
    auto plan =
        BuildEmbeddingGemma2HeadGraph(seq_len, hidden_dim, embedding_dim, target_dim, false);
    ASSERT_TRUE(plan.has_value()) << plan.error();
    ASSERT_TRUE(ir::Verify(plan->graph).has_value());

    auto exec = kernels::reference::Executor::Create(plan->graph);
    ASSERT_TRUE(exec.has_value()) << exec.error().detail;
    ASSERT_TRUE(exec->BindValues(plan->hidden_states, hidden).has_value());
    ASSERT_TRUE(exec->BindValues(plan->pool_weights, *pool_weights).has_value());
    ASSERT_TRUE(exec->BindValues(plan->projection_weight, proj_weight).has_value());
    ASSERT_TRUE(exec->Run().has_value());

    auto ir_pooled = exec->Values(plan->pooled_output);
    ASSERT_TRUE(ir_pooled.has_value());
    auto ir_proj = exec->Values(plan->projected_output);
    ASSERT_TRUE(ir_proj.has_value());
    auto ir_norm = exec->Values(plan->normalized_output);
    ASSERT_TRUE(ir_norm.has_value());

    auto ref_norm = TruncateAndNormalizeEmbedding(*ref_proj, target_dim);
    ASSERT_TRUE(ref_norm.has_value());

    ASSERT_EQ(ir_pooled->size(), ref_pooled->size());
    for (std::size_t i = 0; i < ir_pooled->size(); ++i) {
      EXPECT_NEAR((*ir_pooled)[i], (*ref_pooled)[i], 1e-6F);
    }
    ASSERT_EQ(ir_proj->size(), ref_proj->size());
    for (std::size_t i = 0; i < ir_proj->size(); ++i) {
      EXPECT_NEAR((*ir_proj)[i], (*ref_proj)[i], 1e-5F);
    }
    ASSERT_EQ(ir_norm->size(), ref_norm->size());
    for (std::size_t i = 0; i < ir_norm->size(); ++i) {
      EXPECT_NEAR((*ir_norm)[i], (*ref_norm)[i], 1e-6F);
    }
  }
}

TEST(EmbeddingPipelineTest, RealCheckpointHeadGraphMatchesPyTorchReference) {
  const std::string safetensors_path =
      "/mnt/llm/checkpoints/hf/google/"
      "embeddinggemma-2@914f7f89142e33e77833254d9c9b90c3cef7303b/model.safetensors";
  ASSERT_TRUE(std::filesystem::exists(safetensors_path)) << "Missing: " << safetensors_path;

  auto weights = LoadEmbeddingGemma2HeadSafetensors(safetensors_path, 512, 768);
  ASSERT_TRUE(weights.has_value()) << weights.error();
  ASSERT_EQ(weights->norm_weight.size(), 512U);
  ASSERT_EQ(weights->embedding_projection_weight.size(), 768U * 512U);

  // Verify exact checkpoint weight values against PyTorch
  EXPECT_NEAR(weights->norm_weight[0], 10.25F, 1e-6F);
  EXPECT_NEAR(weights->norm_weight[1], 7.03125F, 1e-6F);
  EXPECT_NEAR(weights->norm_weight[2], 8.25F, 1e-6F);
  EXPECT_NEAR(weights->norm_weight[3], 6.8125F, 1e-6F);
  EXPECT_NEAR(weights->embedding_projection_weight[0], 2.25F, 1e-6F);
  EXPECT_NEAR(weights->embedding_projection_weight[1], -1.4453125F, 1e-6F);
  EXPECT_NEAR(weights->embedding_projection_weight[2], -0.1455078F, 1e-6F);
  EXPECT_NEAR(weights->embedding_projection_weight[3], -1.515625F, 1e-6F);

  const std::uint32_t seq_len = 6;
  const std::uint32_t hidden_dim = 512;
  const std::uint32_t embedding_dim = 768;
  std::vector<float> hidden(seq_len * hidden_dim);
  for (std::uint32_t t = 0; t < seq_len; ++t) {
    for (std::uint32_t c = 0; c < hidden_dim; ++c) {
      const float idx = static_cast<float>(t * hidden_dim + c);
      const float r = static_cast<float>(t + 1);
      const float col = static_cast<float>(c + 1);
      hidden[t * hidden_dim + c] =
          0.1F * std::sin(idx * 0.019F + 0.2F) + 0.05F * std::cos(r * col * 0.011F);
    }
  }
  const std::vector<std::uint8_t> mask = {1, 1, 1, 1, 0, 0};
  auto pool_weights = BuildEmbeddingPoolWeights(mask, seq_len);
  ASSERT_TRUE(pool_weights.has_value()) << pool_weights.error();

  struct GoldenDimRef {
    std::uint32_t dim;
    std::array<float, 6> first6;
  };
  const std::array<GoldenDimRef, 4> golden_refs = {{
      {.dim = 768,
       .first6 = {-0.0501368F, -0.1021053F, 0.0225450F, -0.0220408F, -0.0359481F, -0.0149740F}},
      {.dim = 512,
       .first6 = {-0.0573776F, -0.1168516F, 0.0258010F, -0.0252240F, -0.0411398F, -0.0171365F}},
      {.dim = 256,
       .first6 = {-0.0793655F, -0.1616308F, 0.0356883F, -0.0348901F, -0.0569051F, -0.0237035F}},
      {.dim = 128,
       .first6 = {-0.1084428F, -0.2208477F, 0.0487634F, -0.0476729F, -0.0777535F, -0.0323878F}},
  }};
  const std::array<float, 6> expected_proj_first6 = {-0.4959300F, -1.0099795F, 0.2230047F,
                                                     -0.2180175F, -0.3555818F, -0.1481156F};

  for (const auto& ref : golden_refs) {
    auto plan = BuildEmbeddingGemma2HeadGraph(seq_len, hidden_dim, embedding_dim, ref.dim, false);
    ASSERT_TRUE(plan.has_value()) << plan.error();
    ASSERT_TRUE(ir::Verify(plan->graph).has_value());

    auto exec = kernels::reference::Executor::Create(plan->graph);
    ASSERT_TRUE(exec.has_value()) << exec.error().detail;
    ASSERT_TRUE(exec->BindValues(plan->hidden_states, hidden).has_value());
    ASSERT_TRUE(exec->BindValues(plan->pool_weights, *pool_weights).has_value());
    ASSERT_TRUE(exec->BindValues(plan->projection_weight, weights->embedding_projection_weight)
                    .has_value());
    ASSERT_TRUE(exec->Run().has_value());

    auto proj = exec->Values(plan->projected_output);
    ASSERT_TRUE(proj.has_value());
    ASSERT_EQ(proj->size(), 768U);
    for (std::size_t i = 0; i < 6; ++i) {
      EXPECT_NEAR((*proj)[i], expected_proj_first6[i], 1e-5F);
    }

    auto norm_out = exec->Values(plan->normalized_output);
    ASSERT_TRUE(norm_out.has_value());
    ASSERT_EQ(norm_out->size(), ref.dim);
    for (std::size_t i = 0; i < 6; ++i) {
      EXPECT_NEAR((*norm_out)[i], ref.first6[i], 1e-5F) << "dim=" << ref.dim << " i=" << i;
    }
  }
}

}  // namespace
}  // namespace llmp::model
