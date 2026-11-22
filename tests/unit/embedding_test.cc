// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "components/component.h"
#include "runtime/api.h"
#include "runtime/engine_embedding.h"
#include "spec/mapping.h"
#include "spec/mappings/embedding_gemma2.h"
#include "spec/spec.h"

namespace llmp::runtime::api {
namespace {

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

  const std::string float_json = EmbeddingJson("emb-gemma2", req, res);
  auto doc = base::json::Parse(float_json);
  ASSERT_TRUE(doc.has_value()) << float_json;
  EXPECT_EQ(doc->root().find("object")->string(), "list");
  EXPECT_EQ(doc->root().find("model")->string(), "emb-gemma2");
  EXPECT_EQ(doc->root().find("usage")->find("prompt_tokens")->int64(), 4);
  EXPECT_EQ(doc->root().find("usage")->find("total_tokens")->int64(), 4);
  const auto data = *doc->root().find("data");
  ASSERT_EQ(data.size(), 1U);
  EXPECT_EQ(data.at(0).find("index")->int64(), 0);
  EXPECT_EQ(data.at(0).find("embedding")->size(), 3U);

  req.encoding_format = EmbeddingFormat::kBase64;
  const std::string b64_json = EmbeddingJson("emb-gemma2", req, res);
  auto b64_doc = base::json::Parse(b64_json);
  ASSERT_TRUE(b64_doc.has_value()) << b64_json;
  const auto b64_str = b64_doc->root().find("data")->at(0).find("embedding")->string();
  // 3 floats = 12 bytes = 16 base64 chars.
  EXPECT_EQ(b64_str.size(), 16U);
  // 0.5f = 0x3f000000 -> LE bytes 00 00 00 3f
  // -0.25f = 0xbe800000 -> LE bytes 00 00 80 be
  // 1.0f = 0x3f800000 -> LE bytes 00 00 80 3f
  EXPECT_EQ(b64_str, "AAAAPwAAgL4AAIA/");
}

TEST(EmbeddingPoolTest, MeanPoolMatryoshkaAndNormalize) {
  // 2 rows of width 4: [1, 2, 3, 4] and [3, 6, 9, 12] -> mean = [2, 4, 6, 8].
  const std::array<float, 8> rows{1.0F, 2.0F, 3.0F, 4.0F, 3.0F, 6.0F, 9.0F, 12.0F};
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

TEST(EmbeddingMappingTest, EmbeddingGemma2MappingValidates) {
  const spec::Mapping* m = spec::FindMapping("embedding_gemma2", "safetensors");
  ASSERT_NE(m, nullptr);
  EXPECT_EQ(m->pipeline, spec::PipelineKind::kEmbedding);
  EXPECT_EQ(m->role, spec::StageRole::kTarget);
  auto valid = spec::ValidateMapping(*m);
  EXPECT_TRUE(valid.has_value()) << valid.error();
  EXPECT_NE(spec::ServingRecipeOf(*m), nullptr);
}

}  // namespace
}  // namespace llmp::runtime::api
