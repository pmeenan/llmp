// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "base/media.h"
#include "base/sha256.h"
#include "components/component.h"
#include "components/step.h"
#include "engine/paged_node.h"
#include "engine/step_inputs.h"
#include "fake_step_source.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/common/recording_launch.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/reference/exec.h"
#include "runtime/api.h"
#include "runtime/engine_embedding.h"
#include "spec/mapping.h"
#include "spec/mappings/embedding_gemma2.h"
#include "spec/spec.h"
#include "tokenizer/unigram.h"

namespace llmp::runtime::api {
namespace {

TEST(EmbeddingModelsTest, UnigramNormalizationAndBudget) {
  // A minimal double-array trie maps 'x' to an oversized replacement.
  std::vector<std::uint32_t> map(1 + 128);
  map[0] = 128 * sizeof(std::uint32_t);
  map[1 + 'x'] = 'x' | 256U | (1U << 10U);
  map[1 + ('x' ^ 1)] = 0x80000000U;
  std::vector<std::uint8_t> bytes(map.size() * sizeof(std::uint32_t));
  std::memcpy(bytes.data(), map.data(), bytes.size());
  bytes.insert(bytes.end(), {'a', 'a', 'a', 'a', 'a', 0});
  std::string json = R"json({
    "normalizer":{"type":"Sequence","normalizers":[
      {"type":"Lowercase"},{"type":"Replace","pattern":{"Regex":"[!\"\\#\\$%\\&'\\(\\)\\*\\+,\\-\\.:;=\\?@\\[\\\\\\]\\^_`\\{\\|\\}\\~]"},"content":""},
      {"type":"Replace","pattern":{"Regex":"\\s+"},"content":" "},
      {"type":"Strip","strip_left":true,"strip_right":true},
      {"type":"Precompiled","precompiled_charsmap":")json" +
                     base::Base64Encode(bytes) + R"json("},
      {"type":"Replace","pattern":{"Regex":" {2,}"},"content":" "}]},
    "pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true},
    "post_processor":{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A"}},{"SpecialToken":{"id":"</s>"}}]},
    "model":{"type":"Unigram","byte_fallback":true,"vocab":[["</s>",0],["▁",0])json";
  for (unsigned i = 0; i < 256; ++i) json += std::format(R"(,["<0x{:02X}>",0])", i);
  json += "]}}";
  auto encoder = tokenizer::Unigram::Read(json, 258);
  ASSERT_TRUE(encoder) << encoder.error();
  auto ids = encoder->Encode("  AND,/or! <A> ");
  ASSERT_TRUE(ids);
  EXPECT_EQ(*ids, (std::vector<std::int32_t>{1, 'a' + 2, 'n' + 2, 'd' + 2, '/' + 2, 'o' + 2,
                                             'r' + 2, 1, '<' + 2, 'a' + 2, '>' + 2}));
  auto rejected = encoder->Encode("x");
  ASSERT_FALSE(rejected);
  EXPECT_TRUE(rejected.error().contains("expansion"));
  EXPECT_FALSE(encoder->Encode("and/or", [] { return true; }));
}

TEST(EmbeddingModelsTest, UnigramEncoder) {
  std::ifstream stream(
      "/mnt/llm/checkpoints/hf/google/"
      "siglip-base-patch16-224@7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed/tokenizer.json");
  if (!stream) GTEST_SKIP() << "requires archived tokenizer";
  std::string json(std::istreambuf_iterator<char>{stream}, {});
  auto encoder = tokenizer::Unigram::Read(json, 32000);
  ASSERT_TRUE(encoder) << encoder.error();
  EXPECT_EQ(encoder->eos(), 1);
  auto ids = encoder->Encode("  A RED,   square!");
  ASSERT_TRUE(ids);
  EXPECT_EQ(*ids, (std::vector<std::int32_t>{262, 266, 1226, 2393}));
  EXPECT_FALSE(tokenizer::Unigram::Read(json, 31999));
}
TEST(EmbeddingApiTest, ParseSingleStringAndDefaults) {
  auto req = ParseEmbeddingRequest(R"({"model":"emb-gemma2","input":"hello world"})");
  ASSERT_TRUE(req.has_value()) << req.error().message;
  EXPECT_EQ(req->model, "emb-gemma2");
  ASSERT_EQ(req->inputs.size(), 1U);
  EXPECT_EQ(req->inputs[0], "hello world");
  EXPECT_EQ(req->encoding_format, EmbeddingFormat::kFloat);
  EXPECT_FALSE(req->dimensions.has_value());
}

TEST(EmbeddingApiTest, ParseArrayBase64AndDimensions) {
  auto req = ParseEmbeddingRequest(
      R"({"model":"emb-gemma2","input":["a","b","c"],"encoding_format":"base64","dimensions":256,"user":"u1","extra_field":1})");
  ASSERT_TRUE(req.has_value()) << req.error().message;
  EXPECT_EQ(req->model, "emb-gemma2");
  ASSERT_EQ(req->inputs.size(), 3U);
  EXPECT_EQ(req->inputs[0], "a");
  EXPECT_EQ(req->inputs[1], "b");
  EXPECT_EQ(req->inputs[2], "c");
  EXPECT_EQ(req->encoding_format, EmbeddingFormat::kBase64);
  ASSERT_TRUE(req->dimensions.has_value());
  EXPECT_EQ(*req->dimensions, 256U);
  ASSERT_EQ(req->ignored.size(), 1U);
  EXPECT_EQ(req->ignored[0], "extra_field");
}

TEST(EmbeddingApiTest, RejectsInvalidRequests) {
  EXPECT_FALSE(ParseEmbeddingRequest("not json").has_value());
  EXPECT_FALSE(ParseEmbeddingRequest("[]").has_value());
  EXPECT_FALSE(ParseEmbeddingRequest(R"({"input":"hi"})").has_value());
  EXPECT_FALSE(ParseEmbeddingRequest(R"({"model":"m"})").has_value());
  EXPECT_FALSE(ParseEmbeddingRequest(R"({"model":"m","input":[]})").has_value());
  EXPECT_FALSE(ParseEmbeddingRequest(R"({"model":"m","input":[123]})").has_value());
  EXPECT_FALSE(ParseEmbeddingRequest(R"({"model":"m","input":42})").has_value());
  EXPECT_FALSE(
      ParseEmbeddingRequest(R"({"model":"m","input":"x","encoding_format":"int8"})").has_value());
  EXPECT_FALSE(ParseEmbeddingRequest(R"({"model":"m","input":"x","dimensions":0})").has_value());
  EXPECT_FALSE(ParseEmbeddingRequest(R"({"model":"m","input":"x","dimensions":-5})").has_value());
  EXPECT_FALSE(ParseEmbeddingRequest(R"({"model":"m","input":"a","input":"b"})").has_value());
}

TEST(EmbeddingApiTest, ChargesInputArrayMemoryBeforeReserve) {
  // Build an array of 200 empty strings: string contents are 0 bytes, but
  // std::vector<std::string> reserve costs 200 * sizeof(std::string) (>= 4800 B).
  std::string body = R"({"model":"m","input":[)";
  for (int i = 0; i < 200; ++i) {
    if (i > 0) body += ',';
    body += R"("")";
  }
  body += "]}";
  // Give enough budget for JSON working bytes + 2*body.size(), but NOT enough
  // for 200 * sizeof(std::string) on top.
  const std::uint64_t tight = static_cast<std::uint64_t>(base::json::ParseWorkingBytes(body)) +
                              (std::uint64_t{2} * body.size()) + 128;
  RequestMemory mem(tight);
  auto refused = ParseEmbeddingRequest(body, &mem);
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().status, 413);
  EXPECT_EQ(refused.error().code, "request_too_large");
}

TEST(EmbeddingApiTest, FormatsFloatAndBase64Json) {
  EmbeddingRequest req;
  req.model = "emb-gemma2";
  req.inputs = {"hello"};
  EmbeddingResult res;
  res.model = "emb-gemma2";
  res.embeddings = {{0.5F, -0.25F, 1.0F}};
  res.prompt_tokens = 4;

  const auto float_json = EmbeddingJson("emb-gemma2", req, res);
  ASSERT_TRUE(float_json.has_value()) << float_json.error().message;
  auto doc = base::json::Parse(*float_json);
  ASSERT_TRUE(doc.has_value()) << *float_json;
  EXPECT_EQ(doc->root().find("object")->string(), "list");
  EXPECT_EQ(doc->root().find("model")->string(), "emb-gemma2");
  EXPECT_EQ(doc->root().find("usage")->find("prompt_tokens")->int64(), 4);
  EXPECT_EQ(doc->root().find("usage")->find("total_tokens")->int64(), 4);
  const auto data = *doc->root().find("data");
  ASSERT_EQ(data.size(), 1U);
  EXPECT_EQ(data.at(0).find("index")->int64(), 0);
  EXPECT_EQ(data.at(0).find("embedding")->size(), 3U);

  req.encoding_format = EmbeddingFormat::kBase64;
  const auto b64_json = EmbeddingJson("emb-gemma2", req, res);
  ASSERT_TRUE(b64_json.has_value()) << b64_json.error().message;
  auto b64_doc = base::json::Parse(*b64_json);
  ASSERT_TRUE(b64_doc.has_value()) << *b64_json;
  const auto b64_str = b64_doc->root().find("data")->at(0).find("embedding")->string();
  // 3 floats = 12 bytes = 16 base64 chars.
  EXPECT_EQ(b64_str.size(), 16U);
  // 0.5f = 0x3f000000 -> LE bytes 00 00 00 3f
  // -0.25f = 0xbe800000 -> LE bytes 00 00 80 be
  // 1.0f = 0x3f800000 -> LE bytes 00 00 80 3f
  EXPECT_EQ(b64_str, "AAAAPwAAgL4AAIA/");

  // Non-finite embedding values must return a 500 error rather than silently serializing 0.
  res.embeddings = {{0.5F, std::numeric_limits<float>::quiet_NaN(), 1.0F}};
  req.encoding_format = EmbeddingFormat::kFloat;
  auto nan_res = EmbeddingJson("emb-gemma2", req, res);
  ASSERT_FALSE(nan_res.has_value());
  EXPECT_EQ(nan_res.error().status, 500);
  res.embeddings = {{0.5F, std::numeric_limits<float>::infinity(), 1.0F}};
  auto inf_res = EmbeddingJson("emb-gemma2", req, res);
  ASSERT_FALSE(inf_res.has_value());
  EXPECT_EQ(inf_res.error().status, 500);
}

TEST(EmbeddingDocumentTest, InjectionRequiresMultiSectionPositions) {
  const std::array<float, 4> values{};
  const EmbeddingModel::DocumentRows doc{.patches = {.first = 1, .rows = 2, .values = values},
                                         .grid = {.first = 1, .h = 1, .w = 2}};
  EXPECT_TRUE(doc.ValidFor(3, 4, 8));
  EXPECT_FALSE(doc.ValidFor(3, 1, 8));
  EXPECT_FALSE(doc.ValidFor(3, 0, 8));
  EXPECT_FALSE(doc.ValidFor(2, 4, 8));
  EXPECT_FALSE(doc.ValidFor(3, 4, 4));
}

TEST(EmbeddingDocumentTest, RejectsMalformedAndOrphanedGrids) {
  const std::array<float, 1> values{};
  EmbeddingModel::DocumentRows doc{};
  EXPECT_TRUE(doc.ValidFor(1, 1, 0));
  doc.grid.h = 1;
  EXPECT_FALSE(doc.ValidFor(1, 4, 4));
  doc.grid = {};
  doc.patches.values = values;
  EXPECT_FALSE(doc.ValidFor(1, 4, 4));
  doc.patches.rows = 1;
  EXPECT_FALSE(doc.ValidFor(1, 4, 4));
  doc.grid = {.t = UINT32_MAX, .h = UINT32_MAX, .w = UINT32_MAX};
  EXPECT_FALSE(doc.ValidFor(1, 4, 4));
  doc.grid = {.first = 1, .h = 1, .w = 1};
  EXPECT_FALSE(doc.ValidFor(2, 4, 4));
}

// tools/reference/multimodal_embeddings.py emits unnormalized projected
// rows. This isolates reduction errors from encoder and processor errors.
TEST(EmbeddingModelsTest, RetrievalReductionsFromRealProjections) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): immutable test environment.
  const char* path = std::getenv("LLMP_RETRIEVAL_PROJECTIONS");
  if (!path) GTEST_SKIP() << "set LLMP_RETRIEVAL_PROJECTIONS to the reference JSONL";
  std::ifstream input(path);
  ASSERT_TRUE(input);
  for (const auto* model : {"siglip", "colqwen"}) {
    std::string line;
    ASSERT_TRUE(std::getline(input, line));
    auto fixture = base::json::Parse(line);
    ASSERT_TRUE(fixture);
    const auto root = fixture->root();
    const auto name = root.find("model");
    if (!name) FAIL() << "missing name in reference fixture";
    ASSERT_EQ(name->string(), model);
    const auto score_field = root.find("score");
    if (!score_field) FAIL() << "missing score_field in reference fixture";
    const auto reference = score_field->float64();
    if (!reference) FAIL() << "missing reference in reference fixture";
    std::uint32_t width = 0;
    std::array<std::vector<float>, 2> matrices;
    for (std::size_t i = 0; i < matrices.size(); ++i) {
      const auto rows = root.find(i == 0 ? "query" : "document");
      if (!rows) FAIL() << "missing rows in reference fixture";
      ASSERT_TRUE(rows->is_array() && rows->size() > 0);
      for (std::size_t r = 0; r < rows->size(); ++r) {
        const auto row = rows->at(r);
        ASSERT_TRUE(row.is_array());
        if (width == 0) width = static_cast<std::uint32_t>(row.size());
        ASSERT_GT(width, 0U);
        ASSERT_EQ(row.size(), width);
        for (std::size_t j = 0; j < width; ++j) {
          const auto v = row.at(j).float64();
          if (!v) FAIL() << "missing v in reference fixture";
          matrices[i].push_back(static_cast<float>(*v));
        }
      }
      auto normalized = EmbeddingModel::NormalizeRows(matrices[i], width);
      ASSERT_TRUE(normalized);
      matrices[i] = std::move(*normalized);
    }
    auto score = EmbeddingModel::MaxSim(matrices[0], matrices[1], width);
    ASSERT_TRUE(score);
    RecordProperty(std::string(model) + "_absolute_error",
                   std::format("{:.10g}", std::abs(*score - *reference)));
    // FP32 reference dot products and sum, versus double accumulation.
    EXPECT_NEAR(*score, *reference, 2e-6 * (static_cast<double>(matrices[0].size()) / width));
  }
}

TEST(EmbeddingPoolTest, LateInteractionPreservesRowsAndNegativeMatches) {
  auto q = EmbeddingModel::NormalizeRows(std::array{3.F, 4.F, 0.F, -2.F}, 2);
  auto d = EmbeddingModel::NormalizeRows(std::array{0.F, 2.F, -3.F, 4.F}, 2);
  ASSERT_TRUE(q);
  ASSERT_TRUE(d);
  EXPECT_EQ(*q, (std::vector<float>{0.6F, 0.8F, 0.F, -1.F}));
  auto score = EmbeddingModel::MaxSim(*q, *d, 2);
  ASSERT_TRUE(score);
  EXPECT_NEAR(*score, 0., 1e-6);
  EXPECT_FALSE(EmbeddingModel::MaxSim(*q, *d, 3));
  EXPECT_FALSE(EmbeddingModel::MaxSim({}, *d, 2));
  EXPECT_FALSE(EmbeddingModel::NormalizeRows(*d, 0));
  EXPECT_FALSE(EmbeddingModel::NormalizeRows(std::array{0.F, 0.F}, 2));
  EXPECT_FALSE(EmbeddingModel::NormalizeRows(std::array{NAN, 0.F}, 2));
}

TEST(EmbeddingApiTest, MultiVectorJsonPreservesRaggedInputBoundaries) {
  EmbeddingRequest req;
  req.inputs = {"one", "two"};
  EmbeddingResult result;
  result.row_width = 2;
  result.embeddings = {{1, 0, 0, 1}, {-1, 0}};
  auto body = EmbeddingJson("m", req, result);
  ASSERT_TRUE(body);
  EXPECT_TRUE(body->contains(R"("embedding":[[1,0],[0,1]])"));
  EXPECT_TRUE(body->contains(R"("embedding":[[-1,0]])"));
  RequestMemory memory(16);
  MemoryCharge charge;
  auto refused = EmbeddingJson("m", req, result, {}, &memory, &charge);
  ASSERT_FALSE(refused);
  EXPECT_EQ(refused.error().status, 503);
  EXPECT_EQ(refused.error().code, "request_memory_busy");
  EXPECT_EQ(memory.used(), 0U);
  result.embeddings.back().pop_back();
  EXPECT_FALSE(EmbeddingJson("m", req, result));
  result.embeddings.back().push_back(0);
  req.encoding_format = EmbeddingFormat::kBase64;
  EXPECT_FALSE(EmbeddingJson("m", req, result));
}

TEST(EmbeddingPoolTest, MeanPoolMatryoshkaAndNormalize) {
  // 2 rows of width 4: [1, 2, 3, 4] and [3, 6, 9, 12] -> mean = [2, 4, 6, 8].
  const std::array<float, 8> rows{1.0F, 2.0F, 3.0F, 4.0F, 3.0F, 6.0F, 9.0F, 12.0F};
  auto raw = EmbeddingModel::PoolAndNormalize(rows, 2, 4, std::nullopt, false);
  ASSERT_TRUE(raw);
  EXPECT_EQ(*raw, (std::vector<float>{2, 4, 6, 8}));
  auto full = EmbeddingModel::PoolAndNormalize(rows, 2, 4);
  ASSERT_TRUE(full.has_value()) << full.error();
  ASSERT_EQ(full->size(), 4U);
  double sq = 0.0;
  for (float v : *full) sq += static_cast<double>(v) * v;
  EXPECT_NEAR(std::sqrt(sq), 1.0, 1e-6);

  // Truncate to 2 dims: mean[:2] = [2, 4], norm = sqrt(20).
  auto trunc = EmbeddingModel::PoolAndNormalize(rows, 2, 4, 2);
  ASSERT_TRUE(trunc.has_value()) << trunc.error();
  ASSERT_EQ(trunc->size(), 2U);
  EXPECT_NEAR((*trunc)[0], 2.0 / std::sqrt(20.0), 1e-6);
  EXPECT_NEAR((*trunc)[1], 4.0 / std::sqrt(20.0), 1e-6);

  // Invalid dimensions refused.
  EXPECT_FALSE(EmbeddingModel::PoolAndNormalize(rows, 2, 4, 0).has_value());
  EXPECT_FALSE(EmbeddingModel::PoolAndNormalize(rows, 2, 4, 5).has_value());
}

TEST(EmbeddingMappingTest, MergedRetrievalRequiresBiasedProjection) {
  const auto* mapping = spec::FindMapping("colqwen2_5_text", "safetensors");
  ASSERT_NE(mapping, nullptr);
  EXPECT_EQ(mapping->pipeline, spec::PipelineKind::kEmbedding);
  auto valid = spec::ValidateMapping(*mapping);
  ASSERT_TRUE(valid) << valid.error();
  std::size_t roles = 0;
  for (const auto& rule : mapping->tensors) {
    if (rule.slot != "output") continue;
    EXPECT_TRUE(rule.fallback.empty());
    EXPECT_FALSE(rule.optional);
    EXPECT_EQ(rule.pattern, std::format("custom_text_proj.{}", rule.role));
    ++roles;
  }
  EXPECT_EQ(roles, 2U);
}

TEST(EmbeddingMappingTest, EmbeddingGemma2MappingValidates) {
  const spec::Mapping* m = spec::FindMapping("embedding_gemma2", "safetensors");
  ASSERT_NE(m, nullptr);
  EXPECT_EQ(m->pipeline, spec::PipelineKind::kEmbedding);
  EXPECT_EQ(m->role, spec::StageRole::kTarget);
  auto valid = spec::ValidateMapping(*m);
  EXPECT_TRUE(valid.has_value()) << valid.error();
  EXPECT_NE(spec::ServingRecipeOf(*m), nullptr);
}

TEST(EmbeddingPackedWaveTest, PositionsAndBoundsPackMoreThanSixteenSequences) {
  // 24 sequences (> kMaxRequestSlots = 16) with varying lengths summing to 96 rows.
  std::vector<std::uint32_t> lengths;
  std::uint32_t total_rows = 0;
  for (std::uint32_t i = 0; i < 24; ++i) {
    const std::uint32_t len = 2U + (i % 5U);
    lengths.push_back(len);
    total_rows += len;
  }

  planner::StepShape shape{};
  shape.stage = 0;
  shape.phase = planner::Phase::kPrefill;
  shape.segments.push_back({.slot = 0,
                            .rows = total_rows,
                            .past = 0,
                            .read_cells = total_rows,
                            .outputs = total_rows,
                            .want_head = true,
                            .greedy = false,
                            .packed = true});

  kernels::InputSlot pos_slot{};
  pos_slot.kind = kernels::InputKind::kPositions;
  pos_slot.segment = ir::kJoinedSegment;
  pos_slot.sections = 1;

  const std::array<std::span<const engine::RotaryGrid>, 1> rotary{};
  const std::array<std::span<const std::uint32_t>, 1> packed{lengths};

  std::vector<std::int32_t> pos_out(total_rows, -1);
  auto pos_ok = engine::step_inputs::WritePositions(
      pos_slot, shape, rotary, std::as_writable_bytes(std::span(pos_out)), packed);
  ASSERT_TRUE(pos_ok.has_value()) << pos_ok.error();

  std::vector<std::int32_t> bounds_out(static_cast<std::size_t>(total_rows) * 2U, -1);
  auto bounds_ok = engine::step_inputs::WriteSequenceBounds(
      shape, packed, std::as_writable_bytes(std::span(bounds_out)));
  ASSERT_TRUE(bounds_ok.has_value()) << bounds_ok.error();

  std::uint32_t offset = 0;
  for (const std::uint32_t len : lengths) {
    for (std::uint32_t r = 0; r < len; ++r) {
      EXPECT_EQ(pos_out[offset + r], static_cast<std::int32_t>(r));
      EXPECT_EQ(bounds_out[(static_cast<std::size_t>(offset + r) * 2U)],
                static_cast<std::int32_t>(offset));
      EXPECT_EQ(bounds_out[(static_cast<std::size_t>(offset + r) * 2U) + 1U],
                static_cast<std::int32_t>(offset + len));
    }
    offset += len;
  }

  // Malformed packed lengths (zero length or wrong sum) must be refused.
  const std::vector<std::uint32_t> bad_sum = {10, 10};
  const std::array<std::span<const std::uint32_t>, 1> bad_packed{bad_sum};
  EXPECT_FALSE(engine::step_inputs::WritePositions(
                   pos_slot, shape, rotary, std::as_writable_bytes(std::span(pos_out)), bad_packed)
                   .has_value());
  EXPECT_FALSE(engine::step_inputs::WriteSequenceBounds(
                   shape, bad_packed, std::as_writable_bytes(std::span(bounds_out)))
                   .has_value());
}

TEST(EmbeddingPackedWaveTest, StatelessAttentionZeroCrossSequenceContamination) {
  // Run 20 packed sequences (> 16) through FusedKind::kStatelessAttention in
  // bidirectional full, bidirectional sliding-window, and causal modes, then
  // perturb one sequence and verify zero cross-sequence contamination and exact
  // parity with running each sequence solo.
  constexpr std::uint64_t kHeadDim = 8;
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kKvHeads = 2;
  std::vector<std::uint32_t> lengths;
  std::uint64_t total_rows = 0;
  for (std::uint32_t s = 0; s < 20; ++s) {
    const std::uint32_t len = 2U + (s % 4U);
    lengths.push_back(len);
    total_rows += len;
  }

  auto make_data = [](std::size_t n, float seed) {
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) {
      out[i] = std::sin(seed + (static_cast<float>(i) * 0.137F));
    }
    return out;
  };
  const auto q_data = make_data(kHeadDim * kHeads * total_rows, 0.3F);
  const auto k_data = make_data(kHeadDim * kKvHeads * total_rows, 1.7F);
  const auto v_data = make_data(kHeadDim * kKvHeads * total_rows, 2.9F);

  std::vector<std::int32_t> bounds(total_rows * 2U);
  std::uint64_t off = 0;
  for (const std::uint32_t len : lengths) {
    for (std::uint32_t r = 0; r < len; ++r) {
      bounds[(off + r) * 2U] = static_cast<std::int32_t>(off);
      bounds[((off + r) * 2U) + 1U] = static_cast<std::int32_t>(off + len);
    }
    off += len;
  }

  auto run_attn = [&](std::span<const float> qv, std::span<const float> kv,
                      std::span<const float> vv, std::span<const std::int32_t> bv,
                      std::uint64_t rows, const ir::StatelessAttnParams& params) {
    ir::Builder b;
    const auto qt =
        b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kHeadDim, kHeads, rows})), "q");
    const auto kt =
        b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kHeadDim, kKvHeads, rows})), "k");
    const auto vt =
        b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kHeadDim, kKvHeads, rows})), "v");
    const auto bt = b.Input(ir::Dense(format::Encoding::kI32, ir::ShapeOf({2, rows})), "bounds");
    const std::array<ir::TensorId, 4> srcs{qt, kt, vt, bt};
    const auto out_t = b.Fused(ir::FusedKind::kStatelessAttention, srcs, params)[0];
    b.Output(out_t);
    auto g = std::move(b).Finish();
    EXPECT_TRUE(g.has_value());
    auto exec = kernels::reference::Executor::Create(*g);
    EXPECT_TRUE(exec.has_value()) << (exec ? "" : exec.error().detail);
    std::vector<std::int64_t> b64(bv.begin(), bv.end());
    EXPECT_TRUE(exec->BindValues(qt, qv).has_value());
    EXPECT_TRUE(exec->BindValues(kt, kv).has_value());
    EXPECT_TRUE(exec->BindValues(vt, vv).has_value());
    EXPECT_TRUE(exec->BindInts(bt, b64).has_value());
    EXPECT_TRUE(exec->Run().has_value());
    auto vals = exec->Values(out_t);
    EXPECT_TRUE(vals.has_value());
    return *vals;
  };

  for (const ir::StatelessAttnParams& params : {
           ir::StatelessAttnParams{.scale = 1.0F, .window = 0, .bidirectional = 1},
           ir::StatelessAttnParams{.scale = 0.5F, .window = 2, .bidirectional = 1},
           ir::StatelessAttnParams{.scale = 1.0F, .window = 0, .bidirectional = 0},
       }) {
    const auto packed_out = run_attn(q_data, k_data, v_data, bounds, total_rows, params);

    // Perturb sequence 7's K and V drastically and verify all other 19 sequences are bit-identical.
    auto k_pert = k_data;
    auto v_pert = v_data;
    std::uint64_t seq7_off = 0;
    for (std::size_t s = 0; s < 7; ++s) seq7_off += lengths[s];
    for (std::uint64_t r = seq7_off; r < seq7_off + lengths[7]; ++r) {
      for (std::uint64_t i = 0; i < kHeadDim * kKvHeads; ++i) {
        k_pert[(r * kHeadDim * kKvHeads) + i] += 50.0F;
        v_pert[(r * kHeadDim * kKvHeads) + i] -= 50.0F;
      }
    }
    const auto pert_out = run_attn(q_data, k_pert, v_pert, bounds, total_rows, params);

    std::uint64_t cur = 0;
    for (std::size_t s = 0; s < lengths.size(); ++s) {
      const std::uint64_t len = lengths[s];
      if (s != 7) {
        for (std::uint64_t i = 0; i < len * kHeadDim * kHeads; ++i) {
          EXPECT_EQ(packed_out[(cur * kHeadDim * kHeads) + i],
                    pert_out[(cur * kHeadDim * kHeads) + i])
              << "cross-sequence contamination in seq " << s;
        }
      }
      // Verify exact solo parity on first, middle, and last (>16) sequences.
      if (s == 0 || s == 10 || s == 19) {
        std::vector<std::int32_t> solo_b(len * 2U);
        for (std::uint64_t r = 0; r < len; ++r) {
          solo_b[r * 2U] = 0;
          solo_b[(r * 2U) + 1U] = static_cast<std::int32_t>(len);
        }
        const auto solo_out = run_attn(
            std::span(q_data).subspan(cur * kHeadDim * kHeads, len * kHeadDim * kHeads),
            std::span(k_data).subspan(cur * kHeadDim * kKvHeads, len * kHeadDim * kKvHeads),
            std::span(v_data).subspan(cur * kHeadDim * kKvHeads, len * kHeadDim * kKvHeads), solo_b,
            len, params);
        for (std::uint64_t i = 0; i < solo_out.size(); ++i) {
          EXPECT_NEAR(packed_out[(cur * kHeadDim * kHeads) + i], solo_out[i], 1e-6F)
              << "solo parity mismatch in seq " << s;
        }
      }
      cur += len;
    }
  }
}

TEST(EmbeddingPackedWaveTest, RefusesPackedFallbackAndUnpackedStatelessAttnAndPackedInputValues) {
  // #4: EmitInputValues / InputValues must refuse packed segments for both
  // kPositions and kSequenceBounds.
  planner::StepShape packed_shape{};
  packed_shape.stage = 0;
  packed_shape.phase = planner::Phase::kPrefill;
  packed_shape.segments.push_back({.slot = 0,
                                   .rows = 6,
                                   .past = 0,
                                   .read_cells = 6,
                                   .outputs = 6,
                                   .want_head = true,
                                   .greedy = false,
                                   .packed = true});
  const std::vector<std::int32_t> tokens(6, 1);
  const components::StepInput pos_in{.kind = components::InputKind::kPositions,
                                     .segment = ir::kJoinedSegment};
  const components::StepInput bounds_in{.kind = components::InputKind::kSequenceBounds,
                                        .segment = ir::kJoinedSegment};
  EXPECT_FALSE(components::InputValues(pos_in, packed_shape, tokens).has_value());
  EXPECT_FALSE(components::InputValues(bounds_in, packed_shape, tokens).has_value());

  // #3: AcceptsStatelessAttn must reject non-packed bounds or output memory.
  const execution::Capability* cap = kernels::ggml::CapabilityOf("llmp.attn.stateless");
  ASSERT_NE(cap, nullptr);
  ASSERT_NE(cap->accepts, nullptr);
  const ir::StatelessAttnParams sp{.scale = 1.0F, .softcap = 0.0F, .window = 0, .bidirectional = 1};
  auto check_cap = [&](bool bad_bounds_stride, bool bad_out_stride) {
    execution::OperandMemory packed_bounds{.nb = {4, 8, 48, 48}};
    if (bad_bounds_stride) packed_bounds.nb[1] = 16;  // non-packed
    execution::OperandMemory packed_out{.nb = {4, 32, 128, 768}};
    if (bad_out_stride) packed_out.nb[1] = 64;  // non-packed
    const std::array<execution::OperandFormat, 5> operands{{
        {.operand = 0, .encoding = format::Encoding::kF32, .ne = {8, 4, 6, 1}},
        {.operand = 1, .encoding = format::Encoding::kF32, .ne = {8, 2, 6, 1}},
        {.operand = 2, .encoding = format::Encoding::kF32, .ne = {8, 2, 6, 1}},
        {.operand = 3,
         .encoding = format::Encoding::kI32,
         .ne = {2, 6, 1, 1},
         .memory = packed_bounds},
        {.operand = execution::kOutputOperand,
         .encoding = format::Encoding::kF32,
         .ne = {8, 4, 6, 1},
         .memory = packed_out},
    }};
    execution::CapabilityQuery q{};
    q.op = ir::Fused(ir::FusedKind::kStatelessAttention);
    q.arch = 121;
    q.params = std::as_bytes(std::span(&sp, 1));
    q.operands = operands;
    return cap->accepts(q);
  };
  EXPECT_TRUE(check_cap(false, false));
  EXPECT_FALSE(check_cap(true, false));
  EXPECT_FALSE(check_cap(false, true));

  // #1: attention.dense must refuse packed stateless segments if forced out of
  // the fused kStatelessAttention path (e.g. explicit_scores = true).
  const components::ComponentDef* attn_def = components::Find("attention.dense", 1);
  ASSERT_NE(attn_def, nullptr);
  spec::ComponentRef ref{};
  ref.kind = "attention.dense";
  ref.params = {
      {.name = "placement", .value = std::string("pre")},
      {.name = "rotation", .value = std::string("neox")},
      {.name = "heads", .value = std::int64_t{4}},
      {.name = "kv_heads", .value = std::int64_t{2}},
      {.name = "key_dim", .value = std::int64_t{8}},
      {.name = "value_dim", .value = std::int64_t{8}},
      {.name = "window", .value = std::int64_t{0}},
      {.name = "softcap", .value = 0.0},
      {.name = "stateless", .value = true},
      {.name = "bidirectional", .value = true},
      {.name = "explicit_scores", .value = true},
      {.name = "eps", .value = 1e-6},
      {.name = "scale", .value = 1.0},
      {.name = "rope_dims", .value = std::int64_t{8}},
      {.name = "rope_base", .value = 10000.0},
      {.name = "rope_scale", .value = 1.0},
  };
  const components::StageFacts stage{.width = 32, .context = 64};
  auto inst = components::MakeInstance(ref, stage, components::Site::kLayer, 0, 0);
  ASSERT_TRUE(inst.has_value()) << inst.error();

  ir::Builder b;
  const std::vector<components::SegmentRows> segs{{.slot = 0,
                                                   .first_row = 0,
                                                   .rows = 6,
                                                   .past = 0,
                                                   .read_cells = 6,
                                                   .outputs = 6,
                                                   .packed = true}};
  components::StepContext step(b, segs, false);
  const auto x = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({32, 6})), "x");
  const auto w_norm = b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf({32})), {}, "norm");
  const auto w_q = b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf({32, 32})), {}, "q");
  const auto w_k = b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf({32, 16})), {}, "k");
  const auto w_v = b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf({32, 16})), {}, "v");
  const auto w_o = b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf({32, 32})), {}, "o");
  std::vector<ir::TensorId> weights(attn_def->roles.size());
  for (std::size_t i = 0; i < attn_def->roles.size(); ++i) {
    const auto name = attn_def->roles[i].name;
    if (name == "norm")
      weights[i] = w_norm;
    else if (name == "q")
      weights[i] = w_q;
    else if (name == "k")
      weights[i] = w_k;
    else if (name == "v")
      weights[i] = w_v;
    else if (name == "output")
      weights[i] = w_o;
  }
  components::Fragment frag{
      .b = b, .instance = *inst, .step = step, .stream = x, .weight = [&](std::uint16_t role) {
        return weights[role];
      }};
  auto emitted = attn_def->emit(frag);
  ASSERT_FALSE(emitted.has_value());
  EXPECT_NE(emitted.error().find("packed stateless segments require fused stateless attention"),
            std::string::npos)
      << emitted.error();
}

TEST(EmbeddingPackedWaveTest, EmbedTokensSucceedsWithPagedTokenEmbeddingsSideRows) {
  constexpr std::uint64_t kExtent = 2ULL << 20U;
  constexpr std::uint32_t kContext = 32;
  constexpr std::uint32_t kDim = 4;

  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
  ASSERT_NE(scratch, nullptr);
  const std::filesystem::path root = std::filesystem::path(scratch) / "embedding-side-rows";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);

  engine::PagedNode node(engine::NodeSettings{
      .compute_streams = 1, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node.Open());
  const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();

  config::ModelEntry entry;
  entry.name = "emb-paged";
  ModelSettings settings;
  settings.name = "emb-paged";
  settings.architecture = "embedding_gemma2";
  settings.pipeline = spec::PipelineKind::kEmbedding;
  settings.context.value = kContext;
  settings.prefill_chunk.value = kContext;
  settings.max_slots.value = 1;
  settings.speculation.value = false;

  const config::RuntimeRoles roles{
      .installed = root / "installed", .spill = root, .state = root / "state", .warnings = {}};
  const auto spec_hash = base::Sha256().Update(std::string_view("emb-paged-side-rows")).Finish();

  std::size_t side_row_calls = 0;
  std::vector<std::int32_t> observed_side_tokens;
  LlmBuild build = [&](const ModelSettings&) -> std::expected<LlmBuildParts, std::string> {
    LlmBuildParts parts;
    ChatAssets assets;
    auto& vocab = assets.spec;
    vocab.pre_tokenizer = tokenizer::PreTokenizer::kRawBpe;
    for (unsigned i = 0; i < 256; ++i) {
      vocab.tokens.push_back(std::format("<0x{:02X}>", i));
      vocab.kinds.push_back(tokenizer::TokenKind::kByte);
    }
    for (const auto* token : {"<bos>", "<eos>"}) {
      vocab.tokens.emplace_back(token);
      vocab.kinds.push_back(tokenizer::TokenKind::kControl);
    }
    vocab.tokens.emplace_back("▁");
    vocab.kinds.push_back(tokenizer::TokenKind::kNormal);
    vocab.bos = 256;
    vocab.eos = 257;
    vocab.add_bos = true;
    vocab.add_eos = true;
    parts.chat_assets.emplace(std::move(assets));
    const std::vector<std::pair<std::uint32_t, model::StateContract>> target = {};
    auto layout = model::Layout(target, kContext, kContext);
    if (!layout) return std::unexpected(layout.error());
    std::vector<engine::StageState> stages = {
        {.name = "target", .layout = std::move(*layout), .read_align = 0}};

    test_support::FakeSourceOptions o;
    o.layouts.push_back(stages[0].layout);
    o.logits = kDim;
    o.spec = spec_hash;
    o.extra_inputs = [](const planner::StepShape& shape) {
      std::uint64_t rows = 0;
      for (const auto& seg : shape.segments) rows += seg.rows;
      return std::vector<kernels::InputSlot>{{.bytes = rows * sizeof(std::int32_t),
                                              .segment = ir::kJoinedSegment,
                                              .kind = kernels::InputKind::kSideRows,
                                              .component = 0}};
    };
    o.side_rows = [&](std::uint16_t stage_id, std::uint16_t component,
                      std::span<const std::int32_t> history, std::uint32_t position,
                      std::span<std::int32_t> out) -> engine::Status {
      if (stage_id != 0 || component != 0 || out.size() != 1 || position >= history.size()) {
        return std::unexpected("invalid side_rows lookup coordinates");
      }
      ++side_row_calls;
      out[0] = history[position];
      observed_side_tokens.push_back(history[position]);
      return {};
    };
    parts.source = std::make_unique<test_support::FakeStepSource>(std::move(o));
    parts.config.slots = {.model = "emb-paged",
                          .slots = 1,
                          .stages = std::move(stages),
                          .spec = spec_hash,
                          .read_align = 256,
                          .spill_place = {},
                          .spill_directory = {},
                          .invalidate = {},
                          .drop_plans = {}};
    planner::StepShape setup_shape{
        .stage = 0, .phase = planner::Phase::kPrefill, .segments = {}, .read_align = 256};
    setup_shape.segments.push_back({.slot = 0,
                                    .rows = kContext,
                                    .past = 0,
                                    .read_cells = kContext,
                                    .outputs = kContext,
                                    .want_head = true,
                                    .greedy = false,
                                    .packed = true});
    parts.config.setup_shapes.push_back(std::move(setup_shape));
    parts.config.launch = [](llmp::providers::AddressRange)
        -> std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> {
      return std::make_unique<kernels::RecordingLaunch>();
    };
    parts.caps.max_segments = 1;
    parts.caps.join_prefill = true;
    parts.logit_width = kDim;
    parts.prefill = {.chunk_rows = kContext, .state_only = false};
    parts.architecture = "embedding_gemma2";
    return parts;
  };

  auto emb = std::make_unique<EmbeddingModel>(
      node, entry, settings, roles, 0, std::move(build), StartupReaderLoan{},
      std::vector<VisionEncoderBuild>{}, std::shared_ptr<VisionLayout>{});
  auto set = emb->Setup();
  ASSERT_TRUE(set.has_value()) << set.error();
  ASSERT_TRUE(node.MapWorkspace(emb->activations_needed(), std::max(kExtent, emb->pool_needed())));
  ASSERT_TRUE(node.Start(base::Bytes(fixed + (64ULL * kExtent))));
  auto reg = emb->Register();
  ASSERT_TRUE(reg.has_value()) << reg.error();
  node.Run();
  auto bound = emb->Bind();
  ASSERT_TRUE(bound.has_value()) << bound.error();

  // The 32-token window includes both framing tokens.
  const std::string exact(kContext - 2, 'a');
  const auto expected = emb->TokenizeInput(exact);
  ASSERT_TRUE(expected) << expected.error().message;
  ASSERT_EQ(expected->size(), kContext);
  EXPECT_EQ(expected->front(), 256);
  EXPECT_EQ(expected->back(), 257);
  EXPECT_FALSE(emb->TokenizeInput(exact + "b"));
  for (auto mode : {api::Truncation::kStart, api::Truncation::kEnd}) {
    EXPECT_EQ(emb->TokenizeInput(exact, mode).value(), *expected);
    for (const auto& extra : {std::string("b"), std::string((4U << 20U) + 1, 'b')}) {
      const auto truncated =
          emb->TokenizeInput(mode == api::Truncation::kStart ? extra + exact : exact + extra, mode);
      ASSERT_TRUE(truncated) << truncated.error().message;
      EXPECT_EQ(*truncated, *expected);
      EXPECT_EQ(truncated->capacity(), kContext);
    }
  }

  // 1. Single sequence (unpacked path) with paged token embeddings (kSideRows).
  const std::vector<std::vector<std::int32_t>> single{{10, 20, 30}};
  auto single_res = emb->EmbedTokens(single);
  ASSERT_TRUE(single_res.has_value()) << single_res.error().message;
  ASSERT_EQ(single_res->size(), 1U);
  EXPECT_EQ((*single_res)[0].size(), kDim);
  EXPECT_EQ(side_row_calls, 3U);
  EXPECT_EQ(observed_side_tokens, (std::vector<std::int32_t>{10, 20, 30}));

  // 2. Multi-sequence batch (packed path) with paged token embeddings (kSideRows).
  side_row_calls = 0;
  observed_side_tokens.clear();
  const std::vector<std::vector<std::int32_t>> packed_seqs{{4, 5}, {6, 7, 8}};
  auto packed_res = emb->EmbedTokens(packed_seqs);
  ASSERT_TRUE(packed_res.has_value()) << packed_res.error().message;
  ASSERT_EQ(packed_res->size(), 2U);
  EXPECT_EQ((*packed_res)[0].size(), kDim);
  EXPECT_EQ((*packed_res)[1].size(), kDim);
  EXPECT_EQ(side_row_calls, 5U);
  EXPECT_EQ(observed_side_tokens, (std::vector<std::int32_t>{4, 5, 6, 7, 8}));

  std::array<engine::PagedModel*, 1> models = {&emb->paged()};
  ASSERT_TRUE(node.TearDown(models).has_value());
  emb.reset();
  std::filesystem::remove_all(root);
}

}  // namespace
}  // namespace llmp::runtime::api
