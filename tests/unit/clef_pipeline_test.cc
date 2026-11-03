// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "model/clef_pipeline.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

#include "ir/verify.h"
#include "kernels/reference/exec.h"
#include "support/clef_reference.h"

namespace llmp::model {
namespace {

TEST(ClefPipelineTest, BuildClefOptionsCoversAllQuestionTypes) {
  // 1. Noul options (default criteria)
  const auto noul_default = BuildClefNoulOptions();
  ASSERT_EQ(noul_default.size(), 2U);
  EXPECT_EQ(noul_default[0].first, "true");
  EXPECT_EQ(noul_default[0].second, "The proposition is true or the answer is yes.");
  EXPECT_EQ(noul_default[1].first, "false");
  EXPECT_EQ(noul_default[1].second, "The proposition is false or the answer is no.");

  // Noul options (custom criteria)
  const auto noul_custom = BuildClefNoulOptions("Is yes", "Is no");
  ASSERT_EQ(noul_custom.size(), 2U);
  EXPECT_EQ(noul_custom[0].first, "true");
  EXPECT_EQ(noul_custom[0].second, "Is yes");
  EXPECT_EQ(noul_custom[1].first, "false");
  EXPECT_EQ(noul_custom[1].second, "Is no");

  // 2. Choice options (alphabetically sorted by option_id)
  const std::array<std::pair<std::string_view, std::string_view>, 3> choice_in = {{
      {"zebra", "Animals with stripes"},
      {"apple", "A red fruit"},
      {"banana", "A yellow fruit"},
  }};
  const auto choice_out = BuildClefChoiceOptions(choice_in);
  ASSERT_EQ(choice_out.size(), 3U);
  EXPECT_EQ(choice_out[0].first, "apple");
  EXPECT_EQ(choice_out[1].first, "banana");
  EXPECT_EQ(choice_out[2].first, "zebra");

  // 3. Score options (indexed 0, 1, 2...)
  const std::array<std::string_view, 4> score_in = {"Bad", "Fair", "Good", "Excellent"};
  const auto score_out = BuildClefScoreOptions(score_in);
  ASSERT_EQ(score_out.size(), 4U);
  EXPECT_EQ(score_out[0].first, "0");
  EXPECT_EQ(score_out[0].second, "Bad");
  EXPECT_EQ(score_out[1].first, "1");
  EXPECT_EQ(score_out[1].second, "Fair");
  EXPECT_EQ(score_out[2].first, "2");
  EXPECT_EQ(score_out[2].second, "Good");
  EXPECT_EQ(score_out[3].first, "3");
  EXPECT_EQ(score_out[3].second, "Excellent");
}

TEST(ClefPipelineTest, EncodeClefRecordConstructsExactPromptAndShiftedSpans) {
  // Deterministic mock tokenizer: map each unique string to a distinct sequence of token IDs.
  std::map<std::string, std::int32_t> vocab;
  auto tokenize = [&](std::string_view text) -> std::vector<std::int32_t> {
    std::vector<std::int32_t> ids;
    if (text.empty()) return ids;
    // Emit one token per 4 bytes or word chunk
    for (std::size_t i = 0; i < text.size(); i += 4) {
      std::string chunk(text.substr(i, 4));
      if (!vocab.contains(chunk)) {
        vocab[chunk] = static_cast<std::int32_t>(vocab.size() + 100);
      }
      ids.push_back(vocab[chunk]);
    }
    return ids;
  };

  std::vector<ClefQuestionSpec> questions;
  questions.push_back({
      .question_id = "is_urgent",
      .type = ClefQuestionType::kNoul,
      .instructions = "Determine whether this task is urgent.",
      .options = BuildClefNoulOptions(),
  });
  const std::array<std::pair<std::string_view, std::string_view>, 3> choice_crit = {{
      {"P0", "Blocker"},
      {"P1", "High"},
      {"P2", "Normal"},
  }};
  questions.push_back({
      .question_id = "priority_level",
      .type = ClefQuestionType::kChoice,
      .instructions = "Select priority level.",
      .options = BuildClefChoiceOptions(choice_crit),
  });
  const std::array<std::string_view, 3> score_crit = {"poor", "acceptable", "good"};
  questions.push_back({
      .question_id = "quality_score",
      .type = ClefQuestionType::kScore,
      .instructions = "Rate quality.",
      .options = BuildClefScoreOptions(score_crit),
  });

  const std::string state = R"({"user":"alice","status":"pending"})";

  auto res = EncodeClefRecord(tokenize, "record_001", state, questions,
                              /*num_images=*/1,
                              /*num_videos=*/1,
                              /*max_length=*/4096);

  ASSERT_TRUE(res.has_value()) << res.error();
  const auto& rec = *res;

  EXPECT_EQ(rec.record_id, "record_001");
  EXPECT_EQ(rec.num_images, 1U);
  EXPECT_EQ(rec.num_videos, 1U);
  ASSERT_EQ(rec.questions.size(), 3U);

  // Verify questions
  EXPECT_EQ(rec.questions[0].question_id, "is_urgent");
  EXPECT_EQ(rec.questions[0].type, ClefQuestionType::kNoul);
  EXPECT_GT(rec.questions[0].question_span.second, rec.questions[0].question_span.first);
  ASSERT_EQ(rec.questions[0].option_spans.size(), 2U);
  EXPECT_EQ(rec.questions[0].option_ids[0], "true");
  EXPECT_EQ(rec.questions[0].option_ids[1], "false");

  EXPECT_EQ(rec.questions[1].question_id, "priority_level");
  EXPECT_EQ(rec.questions[1].type, ClefQuestionType::kChoice);
  ASSERT_EQ(rec.questions[1].option_spans.size(), 3U);
  EXPECT_EQ(rec.questions[1].option_ids[0], "P0");
  EXPECT_EQ(rec.questions[1].option_ids[1], "P1");
  EXPECT_EQ(rec.questions[1].option_ids[2], "P2");

  EXPECT_EQ(rec.questions[2].question_id, "quality_score");
  EXPECT_EQ(rec.questions[2].type, ClefQuestionType::kScore);
  ASSERT_EQ(rec.questions[2].option_spans.size(), 3U);
  EXPECT_EQ(rec.questions[2].option_ids[0], "0");
  EXPECT_EQ(rec.questions[2].option_ids[1], "1");
  EXPECT_EQ(rec.questions[2].option_ids[2], "2");

  // Verify span ordering: spans must be strictly increasing and within input_ids length
  const auto total_len = static_cast<std::uint32_t>(rec.input_ids.size());
  for (const auto& q : rec.questions) {
    EXPECT_LT(q.question_span.first, q.question_span.second);
    EXPECT_LE(q.question_span.second, total_len);
    for (const auto& osp : q.option_spans) {
      EXPECT_LT(osp.first, osp.second);
      EXPECT_LE(osp.second, total_len);
      EXPECT_GE(osp.first, q.question_span.second);
    }
  }
}

TEST(ClefPipelineTest, EncodeClefRecordMatchesJointSchemaModelSystemOneWirePromptAndSpans) {
  // Byte-identity tokenizer: 1 byte = 1 token ID, so token spans equal exact byte spans in the
  // wire prompt produced by joint_schema_model.py's systemone() / encode_record().
  auto byte_tokenize = [](std::string_view text) -> std::vector<std::int32_t> {
    std::vector<std::int32_t> ids;
    ids.reserve(text.size());
    for (char ch : text) {
      ids.push_back(static_cast<std::int32_t>(static_cast<unsigned char>(ch)));
    }
    return ids;
  };

  // Multi-question record matching joint_schema_model.py's systemone() input:
  // 1. choice with criteria dict (unsorted input order -> sorted by option_id)
  const std::array<std::pair<std::string_view, std::string_view>, 3> choice_criteria = {{
      {"sec", "Security & Abuse"},
      {"infra", "Core Infrastructure"},
      {"billing", "Payments & Billing"},
  }};
  // 2. score with criteria list
  const std::array<std::string_view, 3> score_criteria = {
      "Low impact",
      "Moderate impact",
      "Critical outage",
  };
  // 3. noul with criteria dict override and empty instructions (falls back to question_id)
  std::vector<ClefQuestionSpec> questions = {
      {
          .question_id = "route_team",
          .type = ClefQuestionType::kChoice,
          .instructions = "Pick the owning team.",
          .options = BuildClefChoiceOptions(choice_criteria),
      },
      {
          .question_id = "severity",
          .type = ClefQuestionType::kScore,
          .instructions = "Rate impact severity.",
          .options = BuildClefScoreOptions(score_criteria),
      },
      {
          .question_id = "page_oncall",
          .type = ClefQuestionType::kNoul,
          .instructions = "",
          .options = BuildClefNoulOptions("Page on-call immediately.", "Defer to business hours."),
      },
  };

  const std::string_view state = R"({"priority_hint":"high","ticket":"T-42"})";
  auto res = EncodeClefRecord(byte_tokenize, "req_parity", state, questions,
                              /*num_images=*/0, /*num_videos=*/0, /*max_length=*/16384);
  ASSERT_TRUE(res.has_value()) << res.error();

  std::string actual_prompt;
  actual_prompt.reserve(res->input_ids.size());
  for (std::int32_t id : res->input_ids) {
    actual_prompt.push_back(static_cast<char>(id));
  }

  const std::string expected_prompt =
      "<|im_start|>system\n"
      "Read the complete state and schema. Decide every field jointly. Each answer "
      "must be exactly one of that field's allowed options."
      "<|im_end|>\n<|im_start|>user\nSTATE:\n"
      "{\"priority_hint\":\"high\",\"ticket\":\"T-42\"}"
      "\n\nSCHEMA FIELDS:\n"
      "\nFIELD 1\nID: route_team\nTYPE: choice\nINSTRUCTION: Pick the owning team."
      "\nALLOWED OPTIONS:\n"
      "OPTION 1: {\"description\":\"Payments & Billing\",\"option_id\":\"billing\"}\n"
      "OPTION 2: {\"description\":\"Core Infrastructure\",\"option_id\":\"infra\"}\n"
      "OPTION 3: {\"description\":\"Security & Abuse\",\"option_id\":\"sec\"}\n"
      "END FIELD\n"
      "\nFIELD 2\nID: severity\nTYPE: score\nINSTRUCTION: Rate impact severity."
      "\nALLOWED OPTIONS:\n"
      "OPTION 1: {\"description\":\"Low impact\",\"option_id\":\"0\"}\n"
      "OPTION 2: {\"description\":\"Moderate impact\",\"option_id\":\"1\"}\n"
      "OPTION 3: {\"description\":\"Critical outage\",\"option_id\":\"2\"}\n"
      "END FIELD\n"
      "\nFIELD 3\nID: page_oncall\nTYPE: noul\nINSTRUCTION: page_oncall"
      "\nALLOWED OPTIONS:\n"
      "OPTION 1: {\"description\":\"Page on-call immediately.\",\"option_id\":\"true\"}\n"
      "OPTION 2: {\"description\":\"Defer to business hours.\",\"option_id\":\"false\"}\n"
      "END FIELD\n"
      "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:";

  EXPECT_EQ(actual_prompt, expected_prompt);

  auto slice_of = [&](std::pair<std::uint32_t, std::uint32_t> span) -> std::string_view {
    return std::string_view(actual_prompt).substr(span.first, span.second - span.first);
  };

  ASSERT_EQ(res->questions.size(), 3U);

  // Question 1: choice (exact spans verified against joint_schema_model.encode_record)
  EXPECT_EQ(res->questions[0].question_id, "route_team");
  EXPECT_EQ(res->questions[0].question_span, (std::pair<std::uint32_t, std::uint32_t>{289U, 310U}));
  EXPECT_EQ(slice_of(res->questions[0].question_span), "Pick the owning team.");
  ASSERT_EQ(res->questions[0].option_ids, (std::vector<std::string>{"billing", "infra", "sec"}));
  ASSERT_EQ(res->questions[0].option_spans.size(), 3U);
  EXPECT_EQ(res->questions[0].option_spans[0],
            (std::pair<std::uint32_t, std::uint32_t>{338U, 396U}));
  EXPECT_EQ(res->questions[0].option_spans[1],
            (std::pair<std::uint32_t, std::uint32_t>{407U, 464U}));
  EXPECT_EQ(res->questions[0].option_spans[2],
            (std::pair<std::uint32_t, std::uint32_t>{475U, 527U}));
  EXPECT_EQ(slice_of(res->questions[0].option_spans[0]),
            R"({"description":"Payments & Billing","option_id":"billing"})");
  EXPECT_EQ(slice_of(res->questions[0].option_spans[1]),
            R"({"description":"Core Infrastructure","option_id":"infra"})");
  EXPECT_EQ(slice_of(res->questions[0].option_spans[2]),
            R"({"description":"Security & Abuse","option_id":"sec"})");

  // Question 2: score (exact spans verified against joint_schema_model.encode_record)
  EXPECT_EQ(res->questions[1].question_id, "severity");
  EXPECT_EQ(res->questions[1].question_span, (std::pair<std::uint32_t, std::uint32_t>{585U, 606U}));
  EXPECT_EQ(slice_of(res->questions[1].question_span), "Rate impact severity.");
  ASSERT_EQ(res->questions[1].option_ids, (std::vector<std::string>{"0", "1", "2"}));
  ASSERT_EQ(res->questions[1].option_spans.size(), 3U);
  EXPECT_EQ(res->questions[1].option_spans[0],
            (std::pair<std::uint32_t, std::uint32_t>{634U, 678U}));
  EXPECT_EQ(res->questions[1].option_spans[1],
            (std::pair<std::uint32_t, std::uint32_t>{689U, 738U}));
  EXPECT_EQ(res->questions[1].option_spans[2],
            (std::pair<std::uint32_t, std::uint32_t>{749U, 798U}));
  EXPECT_EQ(slice_of(res->questions[1].option_spans[0]),
            R"({"description":"Low impact","option_id":"0"})");
  EXPECT_EQ(slice_of(res->questions[1].option_spans[1]),
            R"({"description":"Moderate impact","option_id":"1"})");
  EXPECT_EQ(slice_of(res->questions[1].option_spans[2]),
            R"({"description":"Critical outage","option_id":"2"})");

  // Question 3: noul (with criteria override and empty instructions -> question_id fallback)
  EXPECT_EQ(res->questions[2].question_id, "page_oncall");
  EXPECT_EQ(res->questions[2].question_span, (std::pair<std::uint32_t, std::uint32_t>{858U, 869U}));
  EXPECT_EQ(slice_of(res->questions[2].question_span), "page_oncall");
  ASSERT_EQ(res->questions[2].option_ids, (std::vector<std::string>{"true", "false"}));
  ASSERT_EQ(res->questions[2].option_spans.size(), 2U);
  EXPECT_EQ(res->questions[2].option_spans[0],
            (std::pair<std::uint32_t, std::uint32_t>{897U, 959U}));
  EXPECT_EQ(res->questions[2].option_spans[1],
            (std::pair<std::uint32_t, std::uint32_t>{970U, 1032U}));
  EXPECT_EQ(slice_of(res->questions[2].option_spans[0]),
            R"({"description":"Page on-call immediately.","option_id":"true"})");
  EXPECT_EQ(slice_of(res->questions[2].option_spans[1]),
            R"({"description":"Defer to business hours.","option_id":"false"})");
}

TEST(ClefPipelineTest, EncodeClefRecordHonorsMaxStateTokensAndMaxLength) {
  auto tokenize = [](std::string_view text) -> std::vector<std::int32_t> {
    std::vector<std::int32_t> ids(text.size(), 42);
    return ids;
  };

  std::vector<ClefQuestionSpec> questions;
  questions.push_back({
      .question_id = "q1",
      .type = ClefQuestionType::kNoul,
      .instructions = "Instructions",
      .options = BuildClefNoulOptions(),
  });

  const std::string long_state(500, 'x');

  // Test state truncation with max_state_tokens
  auto res_trunc = EncodeClefRecord(tokenize, "rec", long_state, questions,
                                    /*num_images=*/0, /*num_videos=*/0, /*max_length=*/10000,
                                    /*max_state_tokens=*/50);
  ASSERT_TRUE(res_trunc.has_value());

  // Test failure when max_length is too small for fixed schema
  auto res_overflow = EncodeClefRecord(tokenize, "rec", long_state, questions,
                                       /*num_images=*/0, /*num_videos=*/0, /*max_length=*/10);
  EXPECT_FALSE(res_overflow.has_value());
}

TEST(ClefPipelineTest, EncodeClefRecordEscapesLongQuoteBackslashOptionsWithinSingleBufferBound) {
  constexpr std::size_t kPatternRepeats = 1024;
  std::string heavy_opt;
  heavy_opt.reserve(kPatternRepeats * 5);
  for (std::size_t i = 0; i < kPatternRepeats; ++i) {
    heavy_opt.append("\"\'\\\n\t", 5);
  }
  ASSERT_EQ(heavy_opt.size(), 5120U);

  std::string captured_semantics;
  std::size_t max_seen_chunk = 0;
  auto tokenize = [&](std::string_view text) -> std::vector<std::int32_t> {
    max_seen_chunk = std::max(max_seen_chunk, text.size());
    if (text.starts_with(R"({"description":")")) {
      captured_semantics = std::string(text);
    }
    return {1};
  };

  const std::array<std::pair<std::string_view, std::string_view>, 1> choice_in = {{
      {heavy_opt, heavy_opt},
  }};
  std::vector<ClefQuestionSpec> questions;
  questions.push_back({
      .question_id = "q_heavy",
      .type = ClefQuestionType::kChoice,
      .instructions = {},
      .options = BuildClefChoiceOptions(choice_in),
  });

  auto res = EncodeClefRecord(tokenize, "rec_heavy", "state", questions,
                              /*num_images=*/0, /*num_videos=*/0, /*max_length=*/1024);
  ASSERT_TRUE(res.has_value()) << res.error();
  // 4 of every 5 characters (", \, \n, \t) expand to 2 characters -> 9 bytes per 5-byte repeat.
  const std::size_t expected_escaped_len = kPatternRepeats * 9;
  const std::size_t expected_semantics_len =
      std::string_view(R"({"description":"","option_id":""})").size() + 2 * expected_escaped_len;
  EXPECT_EQ(captured_semantics.size(), expected_semantics_len);
  EXPECT_LE(max_seen_chunk, 4 * heavy_opt.size() + 128);
  EXPECT_TRUE(captured_semantics.starts_with(R"({"description":"\"'\\\n\t)"));
  EXPECT_TRUE(captured_semantics.ends_with(R"(\"'\\\n\t"})"));
}

TEST(ClefPipelineTest, ParseClefHeadConfigParsesValidAndRejectsInvalid) {
  const std::string_view valid_json = R"({
    "hidden_size": 4096,
    "width": 1024,
    "routing_layers": 2,
    "layers": 4,
    "heads": 16,
    "feedforward": 4096,
    "dropout": 0.1
  })";

  auto cfg = ParseClefHeadConfig(valid_json);
  ASSERT_TRUE(cfg.has_value()) << cfg.error();
  EXPECT_EQ(cfg->hidden_size, 4096U);
  EXPECT_EQ(cfg->width, 1024U);
  EXPECT_EQ(cfg->routing_layers, 2U);
  EXPECT_EQ(cfg->layers, 4U);
  EXPECT_EQ(cfg->heads, 16U);
  EXPECT_EQ(cfg->feedforward, 4096U);
  EXPECT_FLOAT_EQ(cfg->dropout, 0.1f);

  // Missing required field
  const std::string_view invalid_json = R"({
    "width": 1024,
    "layers": 4
  })";
  auto bad_cfg = ParseClefHeadConfig(invalid_json);
  EXPECT_FALSE(bad_cfg.has_value());
}

TEST(ClefPipelineTest, InspectRealCheckpointsIfAvailable) {
  const struct CheckpointEntry {
    std::string path_prefix;
    std::uint32_t expected_hidden_size;
  } entries[] = {
      {"/mnt/llm/checkpoints/hf/Cloudflare/clef@2f3de3dd85f379784083b0814d997ab627200f0c", 5120},
      {"/mnt/llm/checkpoints/hf/Cloudflare/clef-flash@17f0b0ad64efb65d273590632833508766b2aae6",
       4096},
      {"/mnt/llm/checkpoints/hf/Cloudflare/clef-omni@0db1cd2607d76a7bdb2a382f659e7b313079f84b",
       2048},
  };

  for (const auto& entry : entries) {
    const auto config_path = entry.path_prefix + "/joint_head_config.json";
    const auto safetensors_path = entry.path_prefix + "/joint_head.safetensors";
    ASSERT_TRUE(std::filesystem::exists(config_path)) << "Missing: " << config_path;
    ASSERT_TRUE(std::filesystem::exists(safetensors_path)) << "Missing: " << safetensors_path;

    // Read and parse config
    std::ifstream cfg_file(config_path);
    std::string cfg_str((std::istreambuf_iterator<char>(cfg_file)),
                        std::istreambuf_iterator<char>());
    auto cfg = ParseClefHeadConfig(cfg_str);
    ASSERT_TRUE(cfg.has_value()) << "Failed to parse config for: " << entry.path_prefix;
    EXPECT_EQ(cfg->hidden_size, entry.expected_hidden_size);
    EXPECT_EQ(cfg->width, 1024U);
    EXPECT_EQ(cfg->routing_layers, 2U);
    EXPECT_EQ(cfg->layers, 4U);
    EXPECT_EQ(cfg->heads, 16U);
    EXPECT_EQ(cfg->feedforward, 4096U);

    // Inspect safetensors header
    auto inspect_res = InspectClefJointHeadSafetensors(safetensors_path, *cfg);
    EXPECT_TRUE(inspect_res.has_value())
        << "Inspect failed for " << safetensors_path << ": " << inspect_res.error();

    // Verify shape mismatch returns error
    ClefHeadConfig mismatched_cfg = *cfg;
    mismatched_cfg.hidden_size = (entry.expected_hidden_size == 4096 ? 5120 : 4096);
    auto mismatch_res = InspectClefJointHeadSafetensors(safetensors_path, mismatched_cfg);
    EXPECT_FALSE(mismatch_res.has_value()) << "Expected mismatch error for " << safetensors_path;
  }
}

TEST(ClefPipelineTest, EvaluateClefJointHeadSoloVsRaggedBatchBitEquivalence) {
  // Construct small test config: hidden_size=64, width=32, routing_layers=1, layers=1, heads=2,
  // feedforward=64
  ClefHeadConfig config{
      .hidden_size = 64,
      .width = 32,
      .routing_layers = 1,
      .layers = 1,
      .heads = 2,
      .feedforward = 64,
  };

  auto fill_synthetic = [](std::vector<float>& v, std::size_t n, float scale, float phase) {
    v.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      v[i] = scale * std::sin(static_cast<float>(i) * 0.17f + phase);
    }
  };

  ClefJointHeadWeights weights;
  weights.hidden_norm_weight.assign(config.hidden_size, 1.0f);
  weights.hidden_norm_bias.assign(config.hidden_size, 0.0f);
  fill_synthetic(weights.memory_projection_weight, config.width * config.hidden_size, 0.04f, 0.1f);
  fill_synthetic(weights.question_projection_weight, config.width * config.hidden_size, 0.05f,
                 0.3f);
  fill_synthetic(weights.option_question_projection_weight, config.width * config.hidden_size,
                 0.03f, 0.5f);
  fill_synthetic(weights.global_projection_weight, config.width * config.hidden_size, 0.035f, 0.7f);
  fill_synthetic(weights.option_context_projection_weight, config.width * config.hidden_size,
                 0.045f, 0.9f);
  fill_synthetic(weights.option_lexical_projection_weight, config.width * config.hidden_size,
                 0.055f, 1.1f);
  fill_synthetic(weights.type_embedding_weight, 3 * config.width, 0.08f, 1.3f);

  weights.evidence_layers.resize(config.routing_layers);
  for (auto& el : weights.evidence_layers) {
    el.query_norm_weight.assign(config.width, 1.0f);
    el.query_norm_bias.assign(config.width, 0.0f);
    el.memory_norm_weight.assign(config.width, 1.0f);
    el.memory_norm_bias.assign(config.width, 0.0f);
    fill_synthetic(el.attention_in_proj_weight, 3 * config.width * config.width, 0.03f, 0.2f);
    el.attention_in_proj_bias.assign(3 * config.width, 0.0f);
    fill_synthetic(el.attention_out_proj_weight, config.width * config.width, 0.03f, 0.4f);
    el.attention_out_proj_bias.assign(config.width, 0.0f);
    el.feedforward_norm_weight.assign(config.width, 1.0f);
    el.feedforward_norm_bias.assign(config.width, 0.0f);
    fill_synthetic(el.feedforward_0_weight, config.feedforward * config.width, 0.04f, 0.6f);
    el.feedforward_0_bias.assign(config.feedforward, 0.0f);
    fill_synthetic(el.feedforward_3_weight, config.width * config.feedforward, 0.04f, 0.8f);
    el.feedforward_3_bias.assign(config.width, 0.0f);
  }

  weights.option_summary_norm_weight.assign(config.width, 1.0f);
  weights.option_summary_norm_bias.assign(config.width, 0.0f);

  weights.layers.resize(config.layers);
  for (auto& dl : weights.layers) {
    dl.norm1_weight.assign(config.width, 1.0f);
    dl.norm1_bias.assign(config.width, 0.0f);
    fill_synthetic(dl.self_attn_in_proj_weight, 3 * config.width * config.width, 0.03f, 1.0f);
    dl.self_attn_in_proj_bias.assign(3 * config.width, 0.0f);
    fill_synthetic(dl.self_attn_out_proj_weight, config.width * config.width, 0.03f, 1.2f);
    dl.self_attn_out_proj_bias.assign(config.width, 0.0f);
    dl.norm2_weight.assign(config.width, 1.0f);
    dl.norm2_bias.assign(config.width, 0.0f);
    fill_synthetic(dl.multihead_attn_in_proj_weight, 3 * config.width * config.width, 0.03f, 1.4f);
    dl.multihead_attn_in_proj_bias.assign(3 * config.width, 0.0f);
    fill_synthetic(dl.multihead_attn_out_proj_weight, config.width * config.width, 0.03f, 1.6f);
    dl.multihead_attn_out_proj_bias.assign(config.width, 0.0f);
    dl.norm3_weight.assign(config.width, 1.0f);
    dl.norm3_bias.assign(config.width, 0.0f);
    fill_synthetic(dl.linear1_weight, config.feedforward * config.width, 0.04f, 1.8f);
    dl.linear1_bias.assign(config.feedforward, 0.0f);
    fill_synthetic(dl.linear2_weight, config.width * config.feedforward, 0.04f, 2.0f);
    dl.linear2_bias.assign(config.width, 0.0f);
  }

  weights.field_norm_weight.assign(config.width, 1.0f);
  weights.field_norm_bias.assign(config.width, 0.0f);
  weights.option_norm_weight.assign(config.width, 1.0f);
  weights.option_norm_bias.assign(config.width, 0.0f);
  fill_synthetic(weights.residual_scorer_0_weight, config.width * 4 * config.width, 0.03f, 2.2f);
  weights.residual_scorer_0_bias.assign(config.width, 0.0f);
  fill_synthetic(weights.residual_scorer_3_weight, 1 * config.width, 0.04f, 2.4f);
  weights.residual_scorer_3_bias.assign(1, 0.0f);
  weights.prior_logit_scale = 1.5f;
  weights.joint_logit_scale = 2.0f;
  weights.residual_gate = 0.5f;

  const std::size_t vocab_size = 100;
  std::vector<float> output_embedding_table(vocab_size * config.hidden_size);
  for (std::size_t i = 0; i < output_embedding_table.size(); ++i) {
    output_embedding_table[i] = static_cast<float>(i % 17) * 0.05f;
  }

  // Record A: seq_len = 20, 2 questions
  const std::uint32_t seq_len_a = 20;
  std::vector<float> hidden_a(seq_len_a * config.hidden_size);
  for (std::size_t i = 0; i < hidden_a.size(); ++i) {
    hidden_a[i] = std::sin(static_cast<float>(i)) * 0.1f;
  }
  std::vector<std::int32_t> input_ids_a(seq_len_a);
  std::iota(input_ids_a.begin(), input_ids_a.end(), 5);

  ClefEncodedRecord rec_a{
      .record_id = "rec_a",
      .input_ids = input_ids_a,
      .questions =
          {
              {
                  .question_id = "q1",
                  .type = ClefQuestionType::kNoul,
                  .question_span = {2, 5},
                  .option_spans = {{5, 8}, {8, 11}},
                  .option_ids = {"true", "false"},
              },
              {
                  .question_id = "q2",
                  .type = ClefQuestionType::kChoice,
                  .question_span = {11, 14},
                  .option_spans = {{14, 16}, {16, 18}, {18, 20}},
                  .option_ids = {"optA", "optB", "optC"},
              },
          },
  };

  // Record B: seq_len = 35, 1 question with 4 options
  const std::uint32_t seq_len_b = 35;
  std::vector<float> hidden_b(seq_len_b * config.hidden_size);
  for (std::size_t i = 0; i < hidden_b.size(); ++i) {
    hidden_b[i] = std::cos(static_cast<float>(i)) * 0.2f;
  }
  std::vector<std::int32_t> input_ids_b(seq_len_b);
  std::iota(input_ids_b.begin(), input_ids_b.end(), 12);

  ClefEncodedRecord rec_b{
      .record_id = "rec_b",
      .input_ids = input_ids_b,
      .questions =
          {
              {
                  .question_id = "score_q",
                  .type = ClefQuestionType::kScore,
                  .question_span = {3, 7},
                  .option_spans = {{7, 12}, {12, 17}, {17, 22}, {22, 27}},
                  .option_ids = {"0", "1", "2", "3"},
              },
          },
  };

  // Solo evaluation of record A
  auto res_solo_a = EvaluateClefJointHead(weights, config, hidden_a, seq_len_a, input_ids_a, rec_a,
                                          output_embedding_table, vocab_size);
  ASSERT_TRUE(res_solo_a.has_value()) << res_solo_a.error();

  // Solo evaluation of record B
  auto res_solo_b = EvaluateClefJointHead(weights, config, hidden_b, seq_len_b, input_ids_b, rec_b,
                                          output_embedding_table, vocab_size);
  ASSERT_TRUE(res_solo_b.has_value()) << res_solo_b.error();

  // Check probability sum == 1.0 for each solo decision
  for (const auto& q : res_solo_a->questions) {
    float prob_sum = 0.0f;
    for (float p : q.probabilities) {
      EXPECT_GE(p, 0.0f);
      EXPECT_LE(p, 1.0f);
      prob_sum += p;
    }
    EXPECT_NEAR(prob_sum, 1.0f, 1e-5f);
  }
  for (const auto& q : res_solo_b->questions) {
    float prob_sum = 0.0f;
    for (float p : q.probabilities) {
      EXPECT_GE(p, 0.0f);
      EXPECT_LE(p, 1.0f);
      prob_sum += p;
    }
    EXPECT_NEAR(prob_sum, 1.0f, 1e-5f);
  }

  // Batched evaluation of [A, B]
  const std::array<ClefBatchItem, 2> batch = {{
      {.hidden_states = hidden_a, .seq_len = seq_len_a, .input_ids = input_ids_a, .record = &rec_a},
      {.hidden_states = hidden_b, .seq_len = seq_len_b, .input_ids = input_ids_b, .record = &rec_b},
  }};

  auto res_batch =
      EvaluateClefJointHeadBatch(weights, config, batch, output_embedding_table, vocab_size);
  ASSERT_TRUE(res_batch.has_value()) << res_batch.error();
  ASSERT_EQ(res_batch->size(), 2U);

  // Verify bit-identical results between solo and batch executions
  const auto& batch_a = (*res_batch)[0];
  ASSERT_EQ(batch_a.questions.size(), res_solo_a->questions.size());
  for (std::size_t q = 0; q < batch_a.questions.size(); ++q) {
    const auto& bq = batch_a.questions[q];
    const auto& sq = res_solo_a->questions[q];
    ASSERT_EQ(bq.logits.size(), sq.logits.size());
    for (std::size_t opt = 0; opt < bq.logits.size(); ++opt) {
      EXPECT_EQ(bq.logits[opt], sq.logits[opt]) << "Logit mismatch at q=" << q << " opt=" << opt;
      EXPECT_EQ(bq.probabilities[opt], sq.probabilities[opt])
          << "Prob mismatch at q=" << q << " opt=" << opt;
    }
  }

  const auto& batch_b = (*res_batch)[1];
  ASSERT_EQ(batch_b.questions.size(), res_solo_b->questions.size());
  for (std::size_t q = 0; q < batch_b.questions.size(); ++q) {
    const auto& bq = batch_b.questions[q];
    const auto& sq = res_solo_b->questions[q];
    ASSERT_EQ(bq.logits.size(), sq.logits.size());
    for (std::size_t opt = 0; opt < bq.logits.size(); ++opt) {
      EXPECT_EQ(bq.logits[opt], sq.logits[opt]) << "Logit mismatch at q=" << q << " opt=" << opt;
      EXPECT_EQ(bq.probabilities[opt], sq.probabilities[opt])
          << "Prob mismatch at q=" << q << " opt=" << opt;
    }
  }

  // Verify IR graph execution (BuildClefJointHeadGraph + kernels::reference::Executor) matches
  // EvaluateClefJointHead on both Record A and Record B
  auto ir_res_a = ExecuteClefJointHeadGraph(weights, config, hidden_a, seq_len_a, input_ids_a,
                                            rec_a, output_embedding_table, vocab_size);
  ASSERT_TRUE(ir_res_a.has_value()) << ir_res_a.error();
  ASSERT_EQ(ir_res_a->questions.size(), res_solo_a->questions.size());
  for (std::size_t q = 0; q < ir_res_a->questions.size(); ++q) {
    for (std::size_t opt = 0; opt < ir_res_a->questions[q].logits.size(); ++opt) {
      EXPECT_NEAR(ir_res_a->questions[q].logits[opt], res_solo_a->questions[q].logits[opt], 1e-5f);
      EXPECT_NEAR(ir_res_a->questions[q].probabilities[opt],
                  res_solo_a->questions[q].probabilities[opt], 1e-5f);
    }
  }

  auto ir_res_b = ExecuteClefJointHeadGraph(weights, config, hidden_b, seq_len_b, input_ids_b,
                                            rec_b, output_embedding_table, vocab_size);
  ASSERT_TRUE(ir_res_b.has_value()) << ir_res_b.error();
  ASSERT_EQ(ir_res_b->questions.size(), res_solo_b->questions.size());
  for (std::size_t q = 0; q < ir_res_b->questions.size(); ++q) {
    for (std::size_t opt = 0; opt < ir_res_b->questions[q].logits.size(); ++opt) {
      EXPECT_NEAR(ir_res_b->questions[q].logits[opt], res_solo_b->questions[q].logits[opt], 1e-5f);
      EXPECT_NEAR(ir_res_b->questions[q].probabilities[opt],
                  res_solo_b->questions[q].probabilities[opt], 1e-5f);
    }
  }
}

TEST(ClefPipelineTest, RealCheckpointLoadAndEvaluationIfAvailable) {
  struct GoldenQuestionRef {
    std::vector<float> logits;
    std::vector<float> probs;
  };
  struct CheckpointGoldenCase {
    std::string_view dir;
    std::uint32_t expected_hidden_size;
    std::vector<GoldenQuestionRef> expected_questions;
  };

  // Golden reference outputs produced by running upstream joint_schema_model.py (JointSchemaHead)
  // in PyTorch on the real joint_head.safetensors weights with the deterministic non-constant
  // hidden states and lexical embedding table constructed below.
  const std::array<CheckpointGoldenCase, 3> cases = {{
      {
          .dir = "/mnt/llm/checkpoints/hf/Cloudflare/"
                 "clef-flash@17f0b0ad64efb65d273590632833508766b2aae6",
          .expected_hidden_size = 4096,
          .expected_questions =
              {
                  {.logits = {-1.0172905f, -0.8777987f}, .probs = {0.4651835f, 0.5348165f}},
                  {.logits = {-4.0977936f, -2.2348843f, -0.2829941f},
                   .probs = {0.0189358f, 0.1219928f, 0.8590715f}},
                  {.logits = {1.0001464f, -0.4110954f}, .probs = {0.8039617f, 0.1960383f}},
              },
      },
      {
          .dir = "/mnt/llm/checkpoints/hf/Cloudflare/clef@2f3de3dd85f379784083b0814d997ab627200f0c",
          .expected_hidden_size = 5120,
          .expected_questions =
              {
                  {.logits = {-0.2392945f, 0.0309109f}, .probs = {0.4328566f, 0.5671433f}},
                  {.logits = {-2.0051973f, -1.7003547f, 0.1332017f},
                   .probs = {0.0922318f, 0.1251042f, 0.7826641f}},
                  {.logits = {0.5269535f, -0.7363254f}, .probs = {0.7795901f, 0.2204100f}},
              },
      },
      {
          .dir = "/mnt/llm/checkpoints/hf/Cloudflare/"
                 "clef-omni@0db1cd2607d76a7bdb2a382f659e7b313079f84b",
          .expected_hidden_size = 2048,
          .expected_questions =
              {
                  {.logits = {-0.0530058f, 0.9194834f}, .probs = {0.2743846f, 0.7256154f}},
                  {.logits = {-3.7993388f, -0.1775716f, 0.9834501f},
                   .probs = {0.0063355f, 0.2369708f, 0.7566937f}},
                  {.logits = {-2.9871831f, -0.1308110f}, .probs = {0.0543529f, 0.9456472f}},
              },
      },
  }};

  const std::uint32_t seq_len = 16;
  const std::size_t vocab_size = 32;
  const std::vector<std::int32_t> input_ids = {1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

  const ClefEncodedRecord record{
      .record_id = "real_eval_test",
      .input_ids = input_ids,
      .questions =
          {
              {
                  .question_id = "safe",
                  .type = ClefQuestionType::kNoul,
                  .question_span = {5, 8},
                  .option_spans = {{5, 7}, {7, 8}},
                  .option_ids = {"true", "false"},
              },
              {
                  .question_id = "topic",
                  .type = ClefQuestionType::kChoice,
                  .question_span = {8, 12},
                  .option_spans = {{8, 9}, {9, 11}, {11, 12}},
                  .option_ids = {"a", "b", "c"},
              },
              {
                  .question_id = "quality",
                  .type = ClefQuestionType::kScore,
                  .question_span = {12, 16},
                  .option_spans = {{12, 14}, {14, 16}},
                  .option_ids = {"0", "1"},
              },
          },
  };

  for (const auto& tc : cases) {
    const std::string config_path = std::string(tc.dir) + "/joint_head_config.json";
    const std::string safetensors_path = std::string(tc.dir) + "/joint_head.safetensors";

    ASSERT_TRUE(std::filesystem::exists(config_path)) << "Missing: " << config_path;
    ASSERT_TRUE(std::filesystem::exists(safetensors_path)) << "Missing: " << safetensors_path;

    std::ifstream cfg_file(config_path);
    std::string cfg_str((std::istreambuf_iterator<char>(cfg_file)),
                        std::istreambuf_iterator<char>());
    auto cfg = ParseClefHeadConfig(cfg_str);
    ASSERT_TRUE(cfg.has_value()) << tc.dir;
    ASSERT_EQ(cfg->hidden_size, tc.expected_hidden_size);

    auto weights = LoadClefJointHeadSafetensors(safetensors_path, *cfg);
    ASSERT_TRUE(weights.has_value()) << weights.error();

    const std::uint32_t H = cfg->hidden_size;
    std::vector<float> hidden(seq_len * H);
    for (std::uint32_t t = 0; t < seq_len; ++t) {
      for (std::uint32_t c = 0; c < H; ++c) {
        const float idx = static_cast<float>(t * H + c);
        const float r = static_cast<float>(t + 1);
        const float col = static_cast<float>(c + 1);
        hidden[t * H + c] =
            0.05f * std::sin(idx * 0.013f + 0.1f) + 0.03f * std::cos(r * col * 0.007f);
      }
    }

    std::vector<float> output_embedding_table(vocab_size * H);
    for (std::size_t v = 0; v < vocab_size; ++v) {
      for (std::uint32_t c = 0; c < H; ++c) {
        const float idx = static_cast<float>(v * H + c);
        const float r = static_cast<float>(v + 3);
        const float col = static_cast<float>(c + 2);
        output_embedding_table[v * H + c] =
            0.04f * std::cos(idx * 0.017f - 0.2f) + 0.02f * std::sin(r * col * 0.005f);
      }
    }

    auto res = EvaluateClefJointHead(*weights, *cfg, hidden, seq_len, input_ids, record,
                                     output_embedding_table, vocab_size);
    ASSERT_TRUE(res.has_value()) << res.error();

    auto ir_res = ExecuteClefJointHeadGraph(*weights, *cfg, hidden, seq_len, input_ids, record,
                                            output_embedding_table, vocab_size);
    ASSERT_TRUE(ir_res.has_value()) << ir_res.error();

    ASSERT_EQ(res->questions.size(), tc.expected_questions.size());
    ASSERT_EQ(ir_res->questions.size(), tc.expected_questions.size());
    for (std::size_t q = 0; q < tc.expected_questions.size(); ++q) {
      const auto& expected_q = tc.expected_questions[q];
      const auto& actual_q = res->questions[q];
      const auto& ir_q = ir_res->questions[q];
      ASSERT_EQ(actual_q.logits.size(), expected_q.logits.size());
      ASSERT_EQ(ir_q.logits.size(), expected_q.logits.size());
      for (std::size_t opt = 0; opt < expected_q.logits.size(); ++opt) {
        EXPECT_NEAR(actual_q.logits[opt], expected_q.logits[opt], 1e-4f)
            << "EvaluateClefJointHead logit mismatch for " << tc.dir << " q=" << q
            << " opt=" << opt;
        EXPECT_NEAR(actual_q.probabilities[opt], expected_q.probs[opt], 1e-4f)
            << "EvaluateClefJointHead prob mismatch for " << tc.dir << " q=" << q << " opt=" << opt;
        EXPECT_NEAR(ir_q.logits[opt], expected_q.logits[opt], 1e-4f)
            << "IR Graph logit mismatch for " << tc.dir << " q=" << q << " opt=" << opt;
        EXPECT_NEAR(ir_q.probabilities[opt], expected_q.probs[opt], 1e-4f)
            << "IR Graph prob mismatch for " << tc.dir << " q=" << q << " opt=" << opt;
        EXPECT_NEAR(ir_q.logits[opt], actual_q.logits[opt], 1e-5f);
        EXPECT_NEAR(ir_q.probabilities[opt], actual_q.probabilities[opt], 1e-5f);
      }
    }
  }
}

}  // namespace
}  // namespace llmp::model
