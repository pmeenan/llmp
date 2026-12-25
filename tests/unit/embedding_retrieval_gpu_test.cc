// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "base/json.h"
#include "config/node_config.h"
#include "runtime/engine_embedding.h"
#include "runtime/service_backend.h"

namespace llmp::runtime {
namespace {
class QueryExchange final : public api::Exchange {
 public:
  bool Admit(const Admission& /*admission*/) override { return true; }
  bool cancel_at_wave = false;
  int checks = 0;
  bool prefill = false;
  bool Next(Phase phase, std::uint64_t /*work*/) override {
    prefill = phase == Phase::kPrefill;
    return true;
  }
  bool Continue() override { return !cancel_at_wave || !prefill || ++checks < 2; }
  bool Content(std::string_view /*text*/) override { return false; }
  bool Reasoning(std::string_view /*text*/) override { return false; }
};

const char* Environment(const char* name) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): immutable test environment.
  return std::getenv(name);
}

TEST(RetrievalGpuTest, ColQwenQuery) {
  const auto* dir = Environment("LLMP_COLQWEN_ARTIFACT");
  const auto* fixture = Environment("LLMP_RETRIEVAL_PROJECTIONS");
  if (!dir || !fixture) GTEST_SKIP() << "requires merged artifact directory and Transformers JSONL";
  const std::filesystem::path artifact(dir);
  config::NodeConfig cfg;
  config::RuntimeRoles roles;
  roles.installed = artifact.parent_path();
  const auto* scratch = Environment("LLMP_TEST_SCRATCH");
  ASSERT_NE(scratch, nullptr);
  roles.spill = std::filesystem::path(scratch) / "retrieval-spill";
  std::filesystem::create_directories(roles.spill);
  config::ModelEntry entry;
  entry.name = "retrieval";
  entry.artifact = artifact.filename().string();
  entry.overrides["context"] = std::int64_t{2048};
  entry.overrides["max_slots"] = std::int64_t{2};
  cfg.models.push_back(entry);
  Server server(cfg, roles, ServingOptions{}, stderr);
  auto started = server.Start(false);
  ASSERT_TRUE(started) << started.error();
  auto memory = std::make_shared<RequestMemory>(1U << 20);
  service_detail::NodeBackend backend(server, cfg, memory, stderr);
  auto req = api::ParseEmbeddingRequest(R"({"model":"retrieval","input":"a red square"})");
  ASSERT_TRUE(req);
  QueryExchange exchange;
  auto small = std::make_shared<RequestMemory>(32);
  service_detail::NodeBackend constrained(server, cfg, small, stderr);
  auto refused = constrained.Embed(*req, exchange);
  ASSERT_FALSE(refused);
  EXPECT_EQ(refused.error().status, 503);
  EXPECT_EQ(refused.error().code, "request_memory_busy");
  EXPECT_EQ(small->used(), 0U);
  auto longer = *req;
  longer.inputs.front() = "the document contains a large red square centered on a white page";
  ASSERT_TRUE(backend.Embed(longer, exchange));
  auto result = backend.Embed(*req, exchange);
  ASSERT_TRUE(result) << result.error().message;
  ASSERT_EQ(result->row_width, 128U);
  ASSERT_EQ(result->embeddings.size(), 1U);
  ASSERT_TRUE(api::EmbeddingJson("retrieval", *req, *result, "test"));
  std::ifstream in(fixture);
  std::string line;
  ASSERT_TRUE(std::getline(in, line) && std::getline(in, line));
  auto doc = base::json::Parse(line);
  ASSERT_TRUE(doc);
  auto query = doc->root().find("query");
  if (!query) FAIL() << "missing query in reference fixture";
  ASSERT_TRUE(query->is_array() && query->size());
  const auto& values = result->embeddings.front();
  ASSERT_EQ(values.size(), query->size() * result->row_width);
  double minimum = 1;
  for (std::size_t i = 0; i < query->size(); ++i) {
    auto row = query->at(i);
    ASSERT_EQ(row.size(), result->row_width);
    double dot = 0;
    double norm = 0;
    double ref_norm = 0;
    for (std::size_t j = 0; j < row.size(); ++j) {
      auto ref = row.at(j).float64();
      if (!ref) FAIL() << "missing ref in reference fixture";
      double v = values[(i * row.size()) + j];
      dot += v * *ref;
      norm += v * v;
      ref_norm += *ref * *ref;
    }
    ASSERT_NEAR(norm, 1, 1e-6);
    ASSERT_GT(ref_norm, 0);
    minimum = std::min(minimum, dot / std::sqrt(norm * ref_norm));
  }
  std::cout << std::format("ColQwen query rows {} minimum cosine {:.12f}\n", query->size(),
                           minimum);
  ASSERT_GT(minimum, 0.995);
  // Isolate the query's contribution to the score. The document here is
  // still the independent reference and cannot qualify native image execution.
  auto document = doc->root().find("document");
  if (!document) FAIL() << "missing document in reference fixture";
  ASSERT_TRUE(document->is_array() && document->size());
  std::vector<float> projected;
  for (std::size_t i = 0; i < document->size(); ++i) {
    const auto row = document->at(i);
    ASSERT_EQ(row.size(), result->row_width);
    for (std::size_t j = 0; j < row.size(); ++j) {
      const auto value = row.at(j).float64();
      if (!value) FAIL() << "missing value in reference fixture";
      projected.push_back(static_cast<float>(*value));
    }
  }
  auto normalized = EmbeddingModel::NormalizeRows(projected, result->row_width);
  ASSERT_TRUE(normalized);
  auto score = EmbeddingModel::MaxSim(values, *normalized, result->row_width);
  ASSERT_TRUE(score);
  auto expected = doc->root().find("score");
  if (!expected) FAIL() << "missing expected in reference fixture";
  const auto reference = expected->float64();
  if (!reference) FAIL() << "missing reference in reference fixture";
  EXPECT_NEAR(*score, *reference, 0.05);
  std::cout << std::format(
      "Native query vs reference document MaxSim {:.12f}, absolute delta {:.12f}\n", *score,
      std::abs(*score - *reference));
  QueryExchange peer;
  const std::array<const api::EmbeddingRequest*, 2> requests{&longer, &*req};
  const std::array<api::Exchange*, 2> exchanges{&peer, &exchange};
  ASSERT_GE(backend.EmbeddingBatchCapacity("retrieval"), 2U);
  auto batch = backend.EmbedBatch(requests, exchanges);
  ASSERT_EQ(batch.size(), 2U);
  ASSERT_TRUE(batch[0]) << batch[0].error().message;
  ASSERT_TRUE(batch[1]) << batch[1].error().message;
  ASSERT_EQ(batch[1]->embeddings.front().size(), values.size());
  for (std::size_t i = 0; i < query->size(); ++i) {
    double dot = 0;
    double reference_norm = 0;
    for (std::size_t j = 0; j < result->row_width; ++j) {
      const auto k = (i * result->row_width) + j;
      const auto ref = query->at(i).at(j).float64();
      if (!ref) FAIL() << "missing ref in reference fixture";
      reference_norm += *ref * *ref;
      dot += static_cast<double>(batch[1]->embeddings.front()[k]) * *ref;
    }
    EXPECT_GT(dot / std::sqrt(reference_norm), 0.995);
  }
  peer.cancel_at_wave = true;
  longer.inputs.resize(5, longer.inputs.front());
  auto mixed = backend.EmbedBatch(requests, exchanges);
  ASSERT_EQ(mixed.size(), 2U);
  ASSERT_FALSE(mixed[0]);
  EXPECT_EQ(mixed[0].error().status, 499);
  EXPECT_EQ(peer.checks, 2);
  ASSERT_TRUE(mixed[1]) << mixed[1].error().message;
  EXPECT_EQ(mixed[1]->embeddings, result->embeddings);
  // Optional timing worker. Keep the activated model resident between ABBA arms.
  if (Environment("LLMP_QUERY_ABBA")) {
    std::cout << "READY" << '\n' << std::flush;
    while (std::getline(std::cin, line) && line == "run") {
      constexpr int kIterations = 20;
      const auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < kIterations; ++i) {
        auto out = backend.Embed(*req, exchange);
        ASSERT_TRUE(out) << out.error().message;
      }
      const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
      std::cout << "SECONDS " << elapsed.count() / kIterations << '\n' << std::flush;
    }
  }
}
}  // namespace
}  // namespace llmp::runtime
