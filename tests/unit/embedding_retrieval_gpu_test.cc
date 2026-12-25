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

#include "artifact_writer.h"
#include "base/json.h"
#include "config/node_config.h"
#include "reference_spread.h"
#include "runtime/engine_embedding.h"
#include "runtime/engine_pipeline.h"
#include "runtime/service_backend.h"
#include "spec/stored.h"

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

void AddTower(config::NodeConfig& cfg, const config::RuntimeRoles& roles, const char* path) {
  const std::filesystem::path dir(path);
  const auto id = dir.filename().string();
  if (!std::filesystem::exists(roles.installed / id))
    std::filesystem::create_directory_symlink(std::filesystem::absolute(dir), roles.installed / id);
  auto opened = OpenInstalled(roles.installed, id);
  ASSERT_TRUE(opened) << opened.error();
  auto stored = spec::StoredSpec(*opened);
  ASSERT_TRUE(stored) << stored.error();
  ASSERT_EQ(stored->stages.size(), 1U);
  spec::ModelSpec stage{.pipeline = spec::PipelineKind::kVideo, .stages = stored->stages};
  stage.stages.front().artifact = 0;
  spec::Canonicalize(stage);
  auto valid = spec::Validate(stage);
  ASSERT_TRUE(valid) << valid.error();
  config::ModelEntry entry;
  entry.name = stage.stages.front().name;
  test::CompositionPlan composition;
  composition.architecture = "RetrievalEncoderFixture";
  composition.components = {{entry.name, id, opened->model().architecture}};
  composition.spec = spec::ToJson(stage);
  entry.composition = test::Publish(roles.installed, test::Render(composition)).filename().string();
  cfg.models.push_back(entry);
}
PipelineInput RedSquare() {
  PipelineInput request;
  constexpr std::size_t side = 224;
  constexpr std::size_t pixels = side * side;
  std::vector<float> planes(3 * pixels, 1.0F);
  for (unsigned y = 48; y < 176; ++y)
    for (unsigned x = 48; x < 176; ++x)
      planes[pixels + (y * side) + x] = planes[(2 * pixels) + (y * side) + x] = 0;
  auto bytes = std::as_bytes(std::span(planes));
  request.input.assign(bytes.begin(), bytes.end());
  request.input_rows = pixels;
  request.input_shape = components::SpatialShape{1, pixels, 3, 1};
  return request;
}

TEST(RetrievalGpuTest, ColQwenDocument) {
  const auto* path = Environment("LLMP_COLQWEN_VISION");
  const auto* text = Environment("LLMP_COLQWEN_MULTIMODAL");
  const auto* fixture = Environment("LLMP_RETRIEVAL_PROJECTIONS");
  const auto* truth = Environment("LLMP_RETRIEVAL_TRUTH");
  if (!path || !text || !fixture || !truth)
    GTEST_SKIP()
        << "requires vision and M-RoPE retrieval artifacts and BF16 and FP32 reference JSONL";
  const auto* scratch = Environment("LLMP_TEST_SCRATCH");
  ASSERT_NE(scratch, nullptr);
  config::RuntimeRoles roles;
  roles.installed = std::filesystem::path(scratch) / "document";
  roles.spill = roles.installed / "spill";
  roles.state = roles.installed / "state";
  std::filesystem::create_directories(roles.spill);
  std::filesystem::create_directories(roles.state);
  config::NodeConfig cfg;
  ASSERT_NO_FATAL_FAILURE(AddTower(cfg, roles, path));
  const std::filesystem::path dir(text);
  config::ModelEntry entry;
  entry.name = "retrieval";
  entry.artifact = dir.filename().string();
  if (!std::filesystem::exists(roles.installed / dir.filename()))
    std::filesystem::create_directory_symlink(std::filesystem::absolute(dir),
                                              roles.installed / dir.filename());
  entry.overrides["context"] = std::int64_t{2048};
  entry.overrides["max_slots"] = std::int64_t{2};
  cfg.models.push_back(entry);
  ServingOptions opts;
  opts.diagnostic_injected_prompts = true;
  Server server(cfg, roles, opts, stderr);
  auto started = server.Start(true);
  ASSERT_TRUE(started) << started.error();
  auto* vision = dynamic_cast<EnginePipeline*>(server.Find("vision"));
  ASSERT_NE(vision, nullptr);
  SwapParts swap;
  auto active = server.Activate(*vision, swap);
  ASSERT_TRUE(active) << active.error();
  auto request = RedSquare();
  request.input_shape = components::SpatialShape{224, 224, 3, 1};
  auto ran = vision->Run(std::span(&request, 1));
  ASSERT_TRUE(ran) << ran.error();
  ASSERT_EQ(ran->size(), 1U);
  const auto& output = ran->front();
  ASSERT_EQ(output.shape, (components::SpatialShape{8, 8, 2048, 1}));
  constexpr std::uint32_t patches = 64;
  std::vector<float> values(output.values.size());
  ASSERT_EQ(values.size(), patches * 2048U);
  for (std::size_t j = 0; j < values.size(); ++j)
    values[j] = output.values[((j % 2048) * patches) + (j / 2048)];
  auto* model = dynamic_cast<EmbeddingModel*>(server.Find("retrieval"));
  ASSERT_NE(model, nullptr);
  active = server.Activate(*model, swap);
  ASSERT_TRUE(active) << active.error();
  auto query = model->TokenizeInput("a red square");
  ASSERT_TRUE(query) << query.error().message;
  std::vector<std::int32_t> tokens;
  std::string prompt = "<|im_start|>user\n<|vision_start|>";
  for (std::uint32_t i = 0; i < patches; ++i) prompt += "<|image_pad|>";
  prompt += "<|vision_end|>Describe the image.<|im_end|><|endoftext|>";
  auto encoded = model->tokenizer().Encode(
      prompt, {.special = tokenizer::SpecialTokens::kParse, .add_bos_eos = false}, tokens);
  ASSERT_TRUE(encoded) << encoded.error().ToString();
  auto pad = model->tokenizer().Find("<|image_pad|>");
  if (!pad) FAIL() << "missing image pad";
  const auto first = static_cast<std::uint32_t>(std::ranges::find(tokens, *pad) - tokens.begin());
  ASSERT_EQ(std::ranges::count(tokens, *pad), patches);
  std::array<EmbeddingModel::DocumentRows, 2> docs{};
  docs[1] = {.patches = {.first = first, .rows = patches, .values = values},
             .grid = {.first = first, .h = 8, .w = 8}};
  const std::array sequences{*query, tokens};
  const std::array<std::optional<std::uint32_t>, 2> dimensions{};
  auto result = model->EmbedTokens(sequences, dimensions, {}, {}, {}, nullptr, docs);
  ASSERT_TRUE(result) << result.error().message;
  ASSERT_EQ(result->size(), 2U);
  if (Environment("LLMP_DOCUMENT_ABBA")) {
    std::cout << "READY\n" << std::flush;
    std::string command;
    while (std::getline(std::cin, command) && command == "run") {
      constexpr int kIterations = 20;
      const auto start = std::chrono::steady_clock::now();
      for (int rep = 0; rep < kIterations; ++rep) {
        ASSERT_TRUE(server.Activate(*vision, swap));
        auto patches_out = vision->Run(std::span(&request, 1));
        ASSERT_TRUE(patches_out) << patches_out.error();
        ASSERT_EQ(patches_out->size(), 1U);
        const auto& planes = patches_out->front().values;
        ASSERT_EQ(planes.size(), values.size());
        for (std::size_t j = 0; j < values.size(); ++j)
          values[j] = planes[((j % 2048) * patches) + (j / 2048)];
        ASSERT_TRUE(server.Activate(*model, swap));
        std::vector<std::int32_t> ids;
        ASSERT_TRUE(model->tokenizer().Encode(
            prompt, {.special = tokenizer::SpecialTokens::kParse, .add_bos_eos = false}, ids));
        auto out = model->EmbedTokens(std::span(&ids, 1), std::span(dimensions).last(1), {}, {}, {},
                                      nullptr, std::span(docs).last(1));
        ASSERT_TRUE(out) << out.error().message;
      }
      const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
      std::cout << "SECONDS " << elapsed.count() / kIterations << '\n' << std::flush;
    }
  }
  std::ifstream stream(fixture);
  std::string line;
  ASSERT_TRUE(std::getline(stream, line) && std::getline(stream, line));
  auto doc = base::json::Parse(line);
  ASSERT_TRUE(doc);
  std::ifstream exact_stream(truth);
  ASSERT_TRUE(std::getline(exact_stream, line) && std::getline(exact_stream, line));
  auto exact = base::json::Parse(line);
  ASSERT_TRUE(exact);
  for (std::size_t i = 0; i < 2; ++i) {
    auto rows = doc->root().find(i == 0 ? "query" : "document");
    if (!rows) FAIL() << "missing reference rows";
    ASSERT_EQ((*result)[i].size(), rows->size() * 128);
    auto exact_rows = exact->root().find(i == 0 ? "query" : "document");
    if (!exact_rows) FAIL() << "missing FP32 reference rows";
    ASSERT_EQ(exact_rows->size(), rows->size());
    double minimum = 1;
    double worst_excess = 0;
    double minimum_truth = 1;
    for (std::size_t r = 0; r < rows->size(); ++r) {
      auto row = rows->at(r);
      ASSERT_EQ(row.size(), 128U);
      auto target = exact_rows->at(r);
      ASSERT_EQ(target.size(), row.size());
      double target_norm = 0;
      double ref_target = 0;
      double native_target = 0;
      double norm = 0;
      double dot = 0;
      for (std::size_t j = 0; j < row.size(); ++j) {
        auto ref = row.at(j).float64();
        if (!ref) FAIL() << "missing reference value";
        auto value = target.at(j).float64();
        if (!value) FAIL() << "missing FP32 value";
        target_norm += *value * *value;
        ref_target += *value * *ref;
        native_target += (*result)[i][(r * 128) + j] * *value;
        dot += (*result)[i][(r * 128) + j] * *ref;
        norm += *ref * *ref;
      }
      ASSERT_GT(norm, 0);
      minimum = std::min(minimum, dot / std::sqrt(norm));
      ASSERT_GT(target_norm, 0);
      const double native = native_target / std::sqrt(target_norm);
      const double baseline = std::min(1.0, ref_target / std::sqrt(target_norm * norm));
      minimum_truth = std::min(minimum_truth, native);
      const double excess = test_support::SpreadExcess(native, baseline, 1.0);
      ASSERT_TRUE(std::isfinite(excess));
      worst_excess = std::max(worst_excess, excess);
    }
    std::cout << std::format("ColQwen {} rows {} minimum cosine {:.12f}\n", i, rows->size(),
                             minimum);
    std::cout << std::format("FP32 minimum cosine {:.12f} maximum excess {:.12f}\n", minimum_truth,
                             worst_excess);
    EXPECT_LT(worst_excess, 0.005);
  }
  auto score = EmbeddingModel::MaxSim(result->front(), result->back(), 128);
  ASSERT_TRUE(score);
  auto field = doc->root().find("score");
  if (!field) FAIL() << "missing score";
  auto expected = field->float64();
  if (!expected) FAIL() << "invalid score";
  std::cout << std::format("Native MaxSim {:.12f} error {:.12f}\n", *score,
                           std::abs(*score - *expected));
  EXPECT_NEAR(*score, *expected, 0.05);
  EXPECT_TRUE(server.TearDown());
}

// Exercise each installed encoder through the paged spatial runner. The text
// fixture uses Transformers' IDs to isolate the tower from the tokenizer.
TEST(RetrievalGpuTest, SiglipDualEncoder) {
  const auto* text = Environment("LLMP_SIGLIP_TEXT");
  const auto* vision = Environment("LLMP_SIGLIP_VISION");
  const auto* fixture = Environment("LLMP_RETRIEVAL_PROJECTIONS");
  if (!text || !vision || !fixture)
    GTEST_SKIP() << "requires SigLIP components and reference JSONL";
  const auto* scratch = Environment("LLMP_TEST_SCRATCH");
  ASSERT_NE(scratch, nullptr);
  config::RuntimeRoles roles;
  roles.installed = std::filesystem::path(scratch) / "siglip";
  roles.spill = roles.installed / "spill";
  roles.state = roles.installed / "state";
  std::filesystem::create_directories(roles.spill);
  std::filesystem::create_directories(roles.state);
  config::NodeConfig cfg;
  for (const auto* path : {text, vision}) {
    ASSERT_NO_FATAL_FAILURE(AddTower(cfg, roles, path));
  }
  Server server(cfg, roles, ServingOptions{}, stderr);
  auto started = server.Start(true);
  ASSERT_TRUE(started) << started.error();
  std::ifstream stream(fixture);
  std::string line;
  ASSERT_TRUE(std::getline(stream, line));
  auto doc = base::json::Parse(line);
  ASSERT_TRUE(doc);
  std::array<std::vector<float>, 2> embeddings;
  for (std::size_t i = 0; i < 2; ++i) {
    auto* pipeline = dynamic_cast<EnginePipeline*>(server.Find(cfg.models[i].name));
    ASSERT_NE(pipeline, nullptr);
    SwapParts in;
    auto active = server.Activate(*pipeline, in);
    ASSERT_TRUE(active) << active.error();
    PipelineInput request;
    if (i == 0) {
      std::array<std::int32_t, 64> ids{262, 266, 1226, 2393};
      std::fill(ids.begin() + 4, ids.end(), 1);
      auto bytes = std::as_bytes(std::span(ids));
      request.input.assign(bytes.begin(), bytes.end());
      request.input_rows = ids.size();
      request.input_shape = components::SpatialShape{1, ids.size(), 1, 1};
    } else {
      request = RedSquare();
    }
    auto ran = pipeline->Run(std::span(&request, 1));
    ASSERT_TRUE(ran) << ran.error();
    ASSERT_EQ(ran->size(), 1U);
    auto rows = doc->root().find(i == 0 ? "query" : "document");
    if (!rows) FAIL() << "missing reference rows";
    ASSERT_EQ(rows->size(), 1U);
    auto row = rows->at(0);
    ASSERT_EQ(row.size(), 768U);
    ASSERT_EQ(ran->front().values.size(), row.size());
    auto normalized = EmbeddingModel::NormalizeRows(ran->front().values, 768);
    ASSERT_TRUE(normalized);
    embeddings[i] = std::move(*normalized);
    double dot = 0;
    double norm = 0;
    for (std::size_t j = 0; j < row.size(); ++j) {
      auto value = row.at(j).float64();
      if (!value) FAIL() << "missing reference element";
      dot += embeddings[i][j] * *value;
      norm += *value * *value;
    }
    ASSERT_GT(norm, 0);
    const double cosine = dot / std::sqrt(norm);
    std::cout << std::format("SigLIP {} cosine {:.12f}\n", cfg.models[i].name, cosine);
    EXPECT_GT(cosine, 0.995);
    if (const auto* tower = Environment("LLMP_SIGLIP_ABBA"); tower && cfg.models[i].name == tower) {
      std::cout << "READY\n" << std::flush;
      while (std::getline(std::cin, line) && line == "run") {
        constexpr int kIterations = 20;
        const auto start = std::chrono::steady_clock::now();
        for (int rep = 0; rep < kIterations; ++rep) {
          auto out = pipeline->Run(std::span(&request, 1));
          ASSERT_TRUE(out) << out.error();
          ASSERT_EQ(out->size(), 1U);
          ASSERT_TRUE(EmbeddingModel::NormalizeRows(out->front().values, 768));
        }
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        std::cout << "SECONDS " << elapsed.count() / kIterations << '\n' << std::flush;
      }
    }
  }
  auto score = EmbeddingModel::MaxSim(embeddings[0], embeddings[1], 768);
  auto expected = doc->root().find("score");
  ASSERT_TRUE(score);
  if (!expected) FAIL() << "missing reference score";
  const auto reference = expected->float64();
  if (!reference) FAIL() << "invalid reference score";
  std::cout << std::format("SigLIP score {:.12f} error {:.12f}\n", *score,
                           std::abs(*score - *reference));
  EXPECT_NEAR(*score, *reference, 0.01);
  EXPECT_TRUE(server.TearDown());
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
