// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "artifact/artifact.h"
#include "base/json.h"
#include "cli/import.h"
#include "config/node_config.h"
#include "engine/paged_node.h"
#include "runtime/engine_embedding.h"
#include "runtime/model_settings.h"
#include "runtime/serving.h"

namespace llmp::runtime {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view kCheckpointPath =
    "/mnt/llm/checkpoints/hf/google/embeddinggemma-2@914f7f89142e33e77833254d9c9b90c3cef7303b";

double CosineSimilarity(std::span<const float> a, std::span<const float> b) {
  double dot = 0.0;
  double na = 0.0;
  double nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

double MaxAbsDiff(std::span<const float> a, std::span<const float> b) {
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (!std::isfinite(d)) return std::nan("");
    m = std::max(m, d);
  }
  return m;
}

TEST(EmbeddingGemma2GpuTest, ImportSoloBatchedAndMatryoshka) {
  const fs::path ckpt(kCheckpointPath);
  if (!fs::exists(ckpt / "config.json")) {
    GTEST_SKIP() << "model absent: archived checkpoint not present at " << kCheckpointPath;
  }

  const char* scratch_env = std::getenv("LLMP_TEST_SCRATCH");
  const fs::path scratch = scratch_env != nullptr ? fs::path(scratch_env) / "emb_gemma2"
                                                  : fs::temp_directory_path() / "llmp_emb_gemma2";
  const fs::path store = scratch / "store";
  const fs::path spill = scratch / "spill";
  fs::create_directories(store);
  fs::create_directories(spill);

  // Import (or reuse existing artifact in scratch store).
  std::string artifact_id;
  if (fs::exists(store)) {
    for (const auto& entry : fs::directory_iterator(store)) {
      if (entry.is_directory() && fs::exists(entry.path() / "manifest.json")) {
        artifact_id = entry.path().filename().string();
        break;
      }
    }
  }
  if (artifact_id.empty()) {
    const std::string src_str = ckpt.string();
    const std::string store_str = store.string();
    const std::array<std::string_view, 3> args{src_str, "--store", store_str};
    ASSERT_EQ(cli::Import(args, stdout, stderr), 0);
    for (const auto& entry : fs::directory_iterator(store)) {
      if (entry.is_directory() && fs::exists(entry.path() / "manifest.json")) {
        artifact_id = entry.path().filename().string();
        break;
      }
    }
    ASSERT_FALSE(artifact_id.empty());
  }

  // Configure and start runtime Server with this embedding model.
  config::NodeConfig cfg;
  config::RuntimeRoles roles;
  roles.installed = store;
  roles.spill = spill;
  config::ModelEntry entry;
  entry.name = "embeddinggemma-2";
  entry.artifact = artifact_id;
  entry.overrides["context"] = std::int64_t{2048};
  entry.overrides["max_slots"] = std::int64_t{4};
  cfg.models.push_back(entry);

  Server server(cfg, roles, ServingOptions{}, stderr);
  auto started = server.Start(false);
  ASSERT_TRUE(started.has_value()) << started.error();

  Served* m = server.Find("embeddinggemma-2");
  ASSERT_NE(m, nullptr);
  EXPECT_FALSE(m->llm());
  auto* emb = dynamic_cast<EmbeddingModel*>(m);
  ASSERT_NE(emb, nullptr);
  EXPECT_EQ(emb->embedding_dim(), 768U);

  SwapParts swap{};
  auto activated = server.Activate(*m, swap);
  ASSERT_TRUE(activated.has_value()) << activated.error();

  const std::vector<std::string> prompts = {
      "Hello world",
      "task: search result | query: What is the capital of France?",
      "title: France | text: Paris is the capital and most populous city of France.",
      "title: Cooking | text: Boil water with a pinch of salt before adding pasta.",
  };

  std::vector<std::vector<std::int32_t>> seqs;
  seqs.reserve(prompts.size());
  for (const auto& p : prompts) {
    auto toks = emb->TokenizeInput(p);
    ASSERT_TRUE(toks.has_value()) << toks.error().message;
    seqs.push_back(std::move(*toks));
  }
  // Verify exact tokenization of "Hello world": [<bos>=2, Hello=9259, _world=1902, <eos>=1].
  EXPECT_EQ(seqs[0], (std::vector<std::int32_t>{2, 9259, 1902, 1}));

  // 1. Batched forward pass (all 4 prompts in one GPU wave).
  auto batched = emb->EmbedTokens(seqs);
  ASSERT_TRUE(batched.has_value()) << batched.error().message;
  ASSERT_EQ(batched->size(), prompts.size());

  // 2. Solo forward passes (each prompt alone) and verify solo-vs-batched parity.
  for (std::size_t i = 0; i < seqs.size(); ++i) {
    const std::span<const std::vector<std::int32_t>> one(&seqs[i], 1);
    auto solo = emb->EmbedTokens(one);
    ASSERT_TRUE(solo.has_value()) << solo.error().message;
    ASSERT_EQ(solo->size(), 1U);
    ASSERT_EQ((*solo)[0].size(), 768U);
    const double cos = CosineSimilarity((*solo)[0], (*batched)[i]);
    const double mad = MaxAbsDiff((*solo)[0], (*batched)[i]);
    std::cout << "Solo vs batched prompt " << i << ": cosine=" << cos << " max_abs_diff=" << mad
              << "\n";
    EXPECT_GT(cos, 0.9999) << "prompt " << i << " solo vs batched cosine=" << cos;
    EXPECT_LT(mad, 2e-3) << "prompt " << i << " solo vs batched max_abs_diff=" << mad;
  }

  // 3. Semantic sanity: Paris query closer to France doc than Cooking doc.
  const double sim_relevant = CosineSimilarity((*batched)[1], (*batched)[2]);
  const double sim_irrelevant = CosineSimilarity((*batched)[1], (*batched)[3]);
  std::cout << "Semantic similarity: Paris-France=" << sim_relevant
            << " Paris-Cooking=" << sim_irrelevant << "\n";
  EXPECT_GT(sim_relevant, sim_irrelevant + 0.15);

  // 4. Matryoshka truncation (512, 256, 128) + mixed-dimensions batched wave.
  std::vector<std::vector<float>> solo_matryoshka;
  for (const std::uint32_t d : {512U, 256U, 128U}) {
    const std::span<const std::vector<std::int32_t>> one(&seqs[0], 1);
    auto trunc = emb->EmbedTokens(one, d);
    ASSERT_TRUE(trunc.has_value()) << trunc.error().message;
    ASSERT_EQ((*trunc)[0].size(), d);
    double sq = 0.0;
    for (float v : (*trunc)[0]) sq += static_cast<double>(v) * v;
    EXPECT_NEAR(std::sqrt(sq), 1.0, 1e-5);
    solo_matryoshka.push_back(std::move((*trunc)[0]));
  }
  {
    const std::array<std::optional<std::uint32_t>, 4> mixed_dims = {std::nullopt, 512U, 256U, 128U};
    auto mixed = emb->EmbedTokens(seqs, mixed_dims);
    ASSERT_TRUE(mixed.has_value()) << mixed.error().message;
    ASSERT_EQ(mixed->size(), 4U);
    const std::array<std::size_t, 4> want_sizes = {768U, 512U, 256U, 128U};
    for (std::size_t i = 0; i < 4; ++i) {
      ASSERT_EQ((*mixed)[i].size(), want_sizes[i]);
      double sq = 0.0;
      for (float v : (*mixed)[i]) sq += static_cast<double>(v) * v;
      EXPECT_NEAR(std::sqrt(sq), 1.0, 1e-5);
    }
    EXPECT_GT(CosineSimilarity((*mixed)[0], (*batched)[0]), 0.99999);
  }

  // 4a. Stateless packed wave with > 16 sequences (20 prompts in one GPU wave).
  {
    EXPECT_GT(emb->batch_capacity(), 16U);
    std::vector<std::vector<std::int32_t>> wave20;
    wave20.reserve(20);
    for (std::size_t i = 0; i < 20; ++i) wave20.push_back(seqs[i % seqs.size()]);
    auto out20 = emb->EmbedTokens(wave20);
    ASSERT_TRUE(out20.has_value()) << out20.error().message;
    ASSERT_EQ(out20->size(), 20U);
    for (const std::size_t idx :
         {std::size_t{0}, std::size_t{15}, std::size_t{16}, std::size_t{19}}) {
      const double cos = CosineSimilarity((*out20)[idx], (*batched)[idx % seqs.size()]);
      EXPECT_GT(cos, 0.9999) << "packed wave20 prompt " << idx << " cosine=" << cos;
    }
  }

  // 4b. Empty and over-length (> max_input_tokens()) inputs refused with 400.
  {
    auto empty_tok = emb->TokenizeInput("");
    ASSERT_FALSE(empty_tok.has_value());
    EXPECT_EQ(empty_tok.error().status, 400);
    EXPECT_EQ(empty_tok.error().code, "invalid_input");

    const std::uint32_t limit = emb->max_input_tokens();
    EXPECT_GT(limit, 0U);
    EXPECT_LE(limit, emb->max_rows());
    std::string huge;
    huge.reserve(static_cast<std::size_t>(limit) * 6);
    for (std::uint32_t i = 0; i < limit + 64; ++i) huge += " word";
    auto over_tok = emb->TokenizeInput(huge);
    ASSERT_FALSE(over_tok.has_value());
    EXPECT_EQ(over_tok.error().status, 400);
    EXPECT_EQ(over_tok.error().code, "context_length_exceeded");

    std::vector<std::vector<std::int32_t>> over_seq(1, std::vector<std::int32_t>(limit + 1, 2));
    auto over_emb = emb->EmbedTokens(over_seq);
    ASSERT_FALSE(over_emb.has_value());
    EXPECT_EQ(over_emb.error().status, 400);
    EXPECT_EQ(over_emb.error().code, "context_length_exceeded");
  }

  // 5. Optional dump for external HF transformers comparison.
  if (const char* dump_path = std::getenv("LLMP_EMB_DUMP_JSON"); dump_path != nullptr) {
    std::ofstream out(dump_path);
    out << "{\n  \"embeddings\": [\n";
    for (std::size_t i = 0; i < batched->size(); ++i) {
      out << "    [";
      for (std::size_t j = 0; j < (*batched)[i].size(); ++j) {
        if (j > 0) out << ", ";
        out << (*batched)[i][j];
      }
      out << "]" << (i + 1 < batched->size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
  }

  // 6. Optional comparison against transformers reference JSON.
  if (const char* ref_path = std::getenv("LLMP_EMB_REF_JSON"); ref_path != nullptr) {
    std::ifstream in(ref_path);
    ASSERT_TRUE(in.good()) << "cannot open " << ref_path;
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto doc = base::json::Parse(text);
    ASSERT_TRUE(doc.has_value()) << doc.error().ToString();
    const auto ref_embs = *doc->root().find("embeddings");
    ASSERT_EQ(ref_embs.size(), batched->size());
    for (std::size_t i = 0; i < ref_embs.size(); ++i) {
      const auto row = ref_embs.at(i);
      ASSERT_EQ(row.size(), 768U);
      std::vector<float> ref(768);
      for (std::size_t j = 0; j < 768; ++j) ref[j] = static_cast<float>(*row.at(j).float64());
      const double cos = CosineSimilarity((*batched)[i], ref);
      const double mad = MaxAbsDiff((*batched)[i], ref);
      std::cout << "HF ref prompt " << i << ": cosine=" << cos << " max_abs_diff=" << mad << "\n";
      EXPECT_GT(cos, 0.999) << "prompt " << i << " vs HF transformers cosine=" << cos;
      EXPECT_LT(mad, 0.01) << "prompt " << i << " vs HF transformers max_abs_diff=" << mad;
    }
  }
}

}  // namespace
}  // namespace llmp::runtime
