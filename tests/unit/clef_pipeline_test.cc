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

  // Question 1: choice
  EXPECT_EQ(res->questions[0].question_id, "route_team");
  EXPECT_EQ(slice_of(res->questions[0].question_span), "Pick the owning team.");
  ASSERT_EQ(res->questions[0].option_ids, (std::vector<std::string>{"billing", "infra", "sec"}));
  ASSERT_EQ(res->questions[0].option_spans.size(), 3U);
  EXPECT_EQ(slice_of(res->questions[0].option_spans[0]),
            R"({"description":"Payments & Billing","option_id":"billing"})");
  EXPECT_EQ(slice_of(res->questions[0].option_spans[1]),
            R"({"description":"Core Infrastructure","option_id":"infra"})");
  EXPECT_EQ(slice_of(res->questions[0].option_spans[2]),
            R"({"description":"Security & Abuse","option_id":"sec"})");

  // Question 2: score
  EXPECT_EQ(res->questions[1].question_id, "severity");
  EXPECT_EQ(slice_of(res->questions[1].question_span), "Rate impact severity.");
  ASSERT_EQ(res->questions[1].option_ids, (std::vector<std::string>{"0", "1", "2"}));
  ASSERT_EQ(res->questions[1].option_spans.size(), 3U);
  EXPECT_EQ(slice_of(res->questions[1].option_spans[0]),
            R"({"description":"Low impact","option_id":"0"})");
  EXPECT_EQ(slice_of(res->questions[1].option_spans[1]),
            R"({"description":"Moderate impact","option_id":"1"})");
  EXPECT_EQ(slice_of(res->questions[1].option_spans[2]),
            R"({"description":"Critical outage","option_id":"2"})");

  // Question 3: noul (with criteria override and empty instructions -> question_id fallback)
  EXPECT_EQ(res->questions[2].question_id, "page_oncall");
  EXPECT_EQ(slice_of(res->questions[2].question_span), "page_oncall");
  ASSERT_EQ(res->questions[2].option_ids, (std::vector<std::string>{"true", "false"}));
  ASSERT_EQ(res->questions[2].option_spans.size(), 2U);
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

  ClefJointHeadWeights weights;
  weights.hidden_norm_weight.assign(config.hidden_size, 1.0f);
  weights.hidden_norm_bias.assign(config.hidden_size, 0.0f);
  weights.memory_projection_weight.assign(config.width * config.hidden_size, 0.02f);
  weights.question_projection_weight.assign(config.width * config.hidden_size, 0.03f);
  weights.option_question_projection_weight.assign(config.width * config.hidden_size, 0.01f);
  weights.global_projection_weight.assign(config.width * config.hidden_size, 0.015f);
  weights.option_context_projection_weight.assign(config.width * config.hidden_size, 0.025f);
  weights.option_lexical_projection_weight.assign(config.width * config.hidden_size, 0.035f);
  weights.type_embedding_weight.assign(3 * config.width, 0.05f);

  weights.evidence_layers.resize(config.routing_layers);
  for (auto& el : weights.evidence_layers) {
    el.query_norm_weight.assign(config.width, 1.0f);
    el.query_norm_bias.assign(config.width, 0.0f);
    el.memory_norm_weight.assign(config.width, 1.0f);
    el.memory_norm_bias.assign(config.width, 0.0f);
    el.attention_in_proj_weight.assign(3 * config.width * config.width, 0.01f);
    el.attention_in_proj_bias.assign(3 * config.width, 0.0f);
    el.attention_out_proj_weight.assign(config.width * config.width, 0.01f);
    el.attention_out_proj_bias.assign(config.width, 0.0f);
    el.feedforward_norm_weight.assign(config.width, 1.0f);
    el.feedforward_norm_bias.assign(config.width, 0.0f);
    el.feedforward_0_weight.assign(config.feedforward * config.width, 0.02f);
    el.feedforward_0_bias.assign(config.feedforward, 0.0f);
    el.feedforward_3_weight.assign(config.width * config.feedforward, 0.02f);
    el.feedforward_3_bias.assign(config.width, 0.0f);
  }

  weights.option_summary_norm_weight.assign(config.width, 1.0f);
  weights.option_summary_norm_bias.assign(config.width, 0.0f);

  weights.layers.resize(config.layers);
  for (auto& dl : weights.layers) {
    dl.norm1_weight.assign(config.width, 1.0f);
    dl.norm1_bias.assign(config.width, 0.0f);
    dl.self_attn_in_proj_weight.assign(3 * config.width * config.width, 0.01f);
    dl.self_attn_in_proj_bias.assign(3 * config.width, 0.0f);
    dl.self_attn_out_proj_weight.assign(config.width * config.width, 0.01f);
    dl.self_attn_out_proj_bias.assign(config.width, 0.0f);
    dl.norm2_weight.assign(config.width, 1.0f);
    dl.norm2_bias.assign(config.width, 0.0f);
    dl.multihead_attn_in_proj_weight.assign(3 * config.width * config.width, 0.01f);
    dl.multihead_attn_in_proj_bias.assign(3 * config.width, 0.0f);
    dl.multihead_attn_out_proj_weight.assign(config.width * config.width, 0.01f);
    dl.multihead_attn_out_proj_bias.assign(config.width, 0.0f);
    dl.norm3_weight.assign(config.width, 1.0f);
    dl.norm3_bias.assign(config.width, 0.0f);
    dl.linear1_weight.assign(config.feedforward * config.width, 0.02f);
    dl.linear1_bias.assign(config.feedforward, 0.0f);
    dl.linear2_weight.assign(config.width * config.feedforward, 0.02f);
    dl.linear2_bias.assign(config.width, 0.0f);
  }

  weights.field_norm_weight.assign(config.width, 1.0f);
  weights.field_norm_bias.assign(config.width, 0.0f);
  weights.option_norm_weight.assign(config.width, 1.0f);
  weights.option_norm_bias.assign(config.width, 0.0f);
  weights.residual_scorer_0_weight.assign(config.width * 4 * config.width, 0.01f);
  weights.residual_scorer_0_bias.assign(config.width, 0.0f);
  weights.residual_scorer_3_weight.assign(1 * config.width, 0.02f);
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
}

TEST(ClefPipelineTest, RealCheckpointLoadAndEvaluationIfAvailable) {
  const std::string flash_dir =
      "/mnt/llm/checkpoints/hf/Cloudflare/clef-flash@17f0b0ad64efb65d273590632833508766b2aae6";
  const std::string config_path = flash_dir + "/joint_head_config.json";
  const std::string safetensors_path = flash_dir + "/joint_head.safetensors";

  ASSERT_TRUE(std::filesystem::exists(config_path)) << "Missing: " << config_path;
  ASSERT_TRUE(std::filesystem::exists(safetensors_path)) << "Missing: " << safetensors_path;

  std::ifstream cfg_file(config_path);
  std::string cfg_str((std::istreambuf_iterator<char>(cfg_file)), std::istreambuf_iterator<char>());
  auto cfg = ParseClefHeadConfig(cfg_str);
  ASSERT_TRUE(cfg.has_value());

  auto weights = LoadClefJointHeadSafetensors(safetensors_path, *cfg);
  ASSERT_TRUE(weights.has_value()) << weights.error();

  EXPECT_EQ(weights->hidden_norm_weight.size(), cfg->hidden_size);
  EXPECT_EQ(weights->evidence_layers.size(), cfg->routing_layers);
  EXPECT_EQ(weights->layers.size(), cfg->layers);

  // Evaluate on a short synthetic sequence
  const std::uint32_t seq_len = 16;
  std::vector<float> hidden(seq_len * cfg->hidden_size, 0.01f);
  std::vector<std::int32_t> input_ids(seq_len, 100);

  ClefEncodedRecord record{
      .record_id = "real_eval_test",
      .input_ids = input_ids,
      .questions =
          {
              {
                  .question_id = "test_noul",
                  .type = ClefQuestionType::kNoul,
                  .question_span = {2, 6},
                  .option_spans = {{6, 10}, {10, 14}},
                  .option_ids = {"true", "false"},
              },
          },
  };

  const std::size_t vocab_size = 200;
  std::vector<float> output_embedding_table(vocab_size * cfg->hidden_size, 0.005f);

  auto res = EvaluateClefJointHead(*weights, *cfg, hidden, seq_len, input_ids, record,
                                   output_embedding_table, vocab_size);
  ASSERT_TRUE(res.has_value()) << res.error();

  ASSERT_EQ(res->questions.size(), 1U);
  const auto& q_dec = res->questions[0];
  ASSERT_EQ(q_dec.logits.size(), 2U);
  ASSERT_EQ(q_dec.probabilities.size(), 2U);
  EXPECT_TRUE(std::isfinite(q_dec.logits[0]));
  EXPECT_TRUE(std::isfinite(q_dec.logits[1]));
  EXPECT_NEAR(q_dec.probabilities[0] + q_dec.probabilities[1], 1.0f, 1e-5f);
}

}  // namespace
}  // namespace llmp::model
