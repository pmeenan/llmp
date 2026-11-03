// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Unit tests for cross-conversation shared-prefix reuse, prefill launch hit
// verification, independent retention (T_prefix), and domain separation
// (runtime/serving.h, runtime/llm.cc, runtime/prefill.h).

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "chat/chat.h"
#include "llm_fixture.h"
#include "runtime/api.h"
#include "runtime/prefix_key.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/unicode.h"

namespace {
using namespace llmp::test_support::llm_fixture;
class LlmServingTest : public LlmFixture {};

TEST_F(LlmServingTest, CrossConversationSharedPrefixReuseAndHitLaunches) {
  Start(false, false);

  const auto prefix = Prompt(128, 7);
  auto prompt_a = prefix;
  const auto suffix_a = Prompt(64, 13);
  prompt_a.insert(prompt_a.end(), suffix_a.begin(), suffix_a.end());

  auto prompt_b = prefix;
  const auto suffix_b = Prompt(64, 29);
  prompt_b.insert(prompt_b.end(), suffix_b.begin(), suffix_b.end());

  const std::string scope = "user-shared-prefix";

  // Conversation A on slot 0: captures SharedPrefixCheckpoint at prefix_boundary=128
  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 0U);
  EXPECT_EQ(llm_->shared_prefix_reuses(), 0U);

  Open({&BranchAt(0)});
  std::vector<float> head_a;
  std::uint32_t reused_a = 0;
  rt::PrefillRun run_a;
  auto prep_a = BranchAt(0).PreparePrompt(prompt_a, 0, head_a, reused_a, {}, &run_a,
                                          /*fresh=*/false, /*state_only=*/false,
                                          /*prefix_boundary=*/128, scope);
  ASSERT_TRUE(prep_a) << Why(prep_a);
  EXPECT_EQ(reused_a, 0U);
  EXPECT_TRUE(run_a.hit_launches_verified);
  EXPECT_EQ(run_a.chunks, run_a.expected_chunks);
  Close();

  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 1U);
  EXPECT_EQ(llm_->shared_prefix_reuses(), 0U);
  EXPECT_GT(llm_->shared_prefix_checkpoint_bytes(), 0U);
  EXPECT_TRUE(llm_->HasSharedPrefixCheckpoint(prefix, scope));

  // Conversation B on slot 1: reuses the 128 prefix tokens
  Open({&BranchAt(1)});
  std::vector<float> head_b;
  std::uint32_t reused_b = 0;
  rt::PrefillRun run_b;
  auto prep_b = BranchAt(1).PreparePrompt(prompt_b, 0, head_b, reused_b, {}, &run_b,
                                          /*fresh=*/false, /*state_only=*/false,
                                          /*prefix_boundary=*/128, scope);
  ASSERT_TRUE(prep_b) << Why(prep_b);
  EXPECT_EQ(reused_b, 128U);
  EXPECT_TRUE(run_b.hit_launches_verified);
  EXPECT_EQ(run_b.chunks, run_b.expected_chunks);
  Close();

  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 1U);
  EXPECT_EQ(llm_->shared_prefix_reuses(), 1U);

  // Conversation C on slot 0 after Clear(): reuses prefix and matches fresh logits
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).Clear().has_value());
  std::vector<float> head_c;
  std::uint32_t reused_c = 0;
  rt::PrefillRun run_c;
  auto prep_c = BranchAt(0).PreparePrompt(prompt_b, 0, head_c, reused_c, {}, &run_c,
                                          /*fresh=*/false, /*state_only=*/false,
                                          /*prefix_boundary=*/128, scope);
  ASSERT_TRUE(prep_c) << Why(prep_c);
  EXPECT_EQ(reused_c, 128U);
  EXPECT_TRUE(run_c.hit_launches_verified);
  EXPECT_EQ(run_c.chunks, run_c.expected_chunks);
  Close();

  // Validate logits on slot 0 match fresh prefill of prompt_b
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).Clear().has_value());
  std::vector<float> head_fresh;
  std::uint32_t reused_fresh = 0;
  auto prep_fresh = BranchAt(0).PreparePrompt(prompt_b, 0, head_fresh, reused_fresh, {}, nullptr,
                                              /*fresh=*/true);
  ASSERT_TRUE(prep_fresh) << Why(prep_fresh);
  EXPECT_EQ(reused_fresh, 0U);
  Close();

  EXPECT_EQ(head_c, head_fresh);
  Stop();
}

TEST_F(LlmServingTest, SharedPrefixIndependentRetentionAndHitRefresh) {
  Start(false, false);

  const auto prefix = Prompt(128, 3);
  auto prompt_a = prefix;
  const auto suffix_a = Prompt(64, 5);
  prompt_a.insert(prompt_a.end(), suffix_a.begin(), suffix_a.end());

  auto prompt_b = prefix;
  const auto suffix_b = Prompt(64, 11);
  prompt_b.insert(prompt_b.end(), suffix_b.begin(), suffix_b.end());

  const std::string scope = "test-retention-scope";

  // Conversation A captures checkpoint
  Open({&BranchAt(0)});
  std::vector<float> head_a;
  std::uint32_t reused_a = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_a, 0, head_a, reused_a, {}, nullptr, false, false,
                                        128, scope));
  Close();

  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 1U);
  EXPECT_EQ(llm_->shared_prefix_reuses(), 0U);

  // Continuing a branch does NOT increment shared_prefix_reuses()
  Open({&BranchAt(0)});
  auto prompt_a_turn2 = prompt_a;
  const auto continuation = Prompt(32, 17);
  prompt_a_turn2.insert(prompt_a_turn2.end(), continuation.begin(), continuation.end());
  std::vector<float> head_turn2;
  std::uint32_t reused_turn2 = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_a_turn2, 0, head_turn2, reused_turn2, {}, nullptr,
                                        false, false, 0, scope));
  EXPECT_EQ(reused_turn2, prompt_a.size());
  EXPECT_EQ(llm_->shared_prefix_reuses(), 0U);
  Close();

  // Clearing or forgetting Branch 0 preserves shared_prefix_checkpoints (D-031)
  ASSERT_TRUE(BranchAt(0).Clear().has_value());
  BranchAt(0).Forget();
  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 1U);

  // Conversation B hits the shared prefix on Branch 0 after Clear
  Open({&BranchAt(0)});
  std::vector<float> head_b;
  std::uint32_t reused_b = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_b, 0, head_b, reused_b, {}, nullptr, false, false,
                                        128, scope));
  EXPECT_EQ(reused_b, 128U);
  EXPECT_EQ(llm_->shared_prefix_reuses(), 1U);
  Close();

  // Expiration testing with steady clock
  const auto now = std::chrono::steady_clock::now();
  // Within retention (e.g. now + 24 hours): not expired
  EXPECT_EQ(llm_->ExpireSharedPrefixCheckpoints(now + std::chrono::hours(24)), 0U);
  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 1U);

  // Past retention (now + 168h + 1s): expired
  EXPECT_EQ(llm_->ExpireSharedPrefixCheckpoints(now + rt::kTurnCheckpointRetention +
                                                std::chrono::seconds(1)),
            1U);
  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 0U);
  Stop();
}

TEST_F(LlmServingTest, SharedPrefixDomainSeparation) {
  Start(false, false);

  const auto prefix = Prompt(128, 4);
  auto prompt_a = prefix;
  const auto suffix_a = Prompt(64, 8);
  prompt_a.insert(prompt_a.end(), suffix_a.begin(), suffix_a.end());

  const std::string scope_alice = "user-alice";
  const std::string scope_bob = "user-bob";

  // Capture under scope_alice
  Open({&BranchAt(0)});
  std::vector<float> head_a;
  std::uint32_t reused_a = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_a, 0, head_a, reused_a, {}, nullptr, false, false,
                                        128, scope_alice));
  EXPECT_EQ(reused_a, 0U);
  Close();

  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 1U);
  EXPECT_TRUE(llm_->HasSharedPrefixCheckpoint(prefix, scope_alice));
  EXPECT_FALSE(llm_->HasSharedPrefixCheckpoint(prefix, scope_bob));

  // Request under scope_bob cannot reuse scope_alice checkpoint
  Open({&BranchAt(1)});
  std::vector<float> head_b;
  std::uint32_t reused_b = 0;
  ASSERT_TRUE(BranchAt(1).PreparePrompt(prompt_a, 0, head_b, reused_b, {}, nullptr, false, false,
                                        128, scope_bob));
  EXPECT_EQ(reused_b, 0U);  // Refused cross-scope reuse!
  Close();

  // Now both scopes have their own checkpoints
  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 2U);
  EXPECT_TRUE(llm_->HasSharedPrefixCheckpoint(prefix, scope_alice));
  EXPECT_TRUE(llm_->HasSharedPrefixCheckpoint(prefix, scope_bob));
  Stop();
}

TEST_F(LlmServingTest, GenericStateContractPreservationWithDrafters) {
  Start(true, true);

  const auto prefix = Prompt(128, 9);
  auto prompt_a = prefix;
  const auto suffix_a = Prompt(64, 15);
  prompt_a.insert(prompt_a.end(), suffix_a.begin(), suffix_a.end());

  auto prompt_b = prefix;
  const auto suffix_b = Prompt(64, 25);
  prompt_b.insert(prompt_b.end(), suffix_b.begin(), suffix_b.end());

  const std::string scope = "drafter-scope";

  // Capture with drafter taps active
  Open({&BranchAt(0)});
  std::vector<float> head_a;
  std::uint32_t reused_a = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_a, 0, head_a, reused_a, {}, nullptr, false, false,
                                        128, scope));
  EXPECT_EQ(reused_a, 0U);

  rt::GenerateOptions opt_a;
  opt_a.max_tokens = 8;
  rt::Generation out_a;
  ASSERT_TRUE(BranchAt(0).Generate(head_a, opt_a, out_a));
  EXPECT_EQ(out_a.tokens, Chain(prompt_a, 8));
  Close();

  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 1U);

  // Restore on Branch 0 after Clear() with drafters
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).Clear().has_value());
  std::vector<float> head_b;
  std::uint32_t reused_b = 0;
  rt::PrefillRun run_b;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_b, 0, head_b, reused_b, {}, &run_b, false, false,
                                        128, scope));
  EXPECT_EQ(reused_b, 128U);
  EXPECT_TRUE(run_b.hit_launches_verified);

  rt::GenerateOptions opt_b;
  opt_b.max_tokens = 8;
  rt::Generation out_b;
  ASSERT_TRUE(BranchAt(0).Generate(head_b, opt_b, out_b));
  EXPECT_EQ(out_b.tokens, Chain(prompt_b, 8));
  Close();

  EXPECT_EQ(llm_->shared_prefix_reuses(), 1U);
  Stop();
}

TEST_F(LlmServingTest, SharedPrefixDiskAccountingAndTrimming) {
  Start(false, false);

  const auto prefix_1 = Prompt(128, 2);
  const auto prefix_2 = Prompt(128, 6);

  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prefix_1, 0, head, reused, {}, nullptr, false, false, 64,
                                        "scope-trim-1"));
  Close();

  Open({&BranchAt(1)});
  ASSERT_TRUE(BranchAt(1).PreparePrompt(prefix_2, 0, head, reused, {}, nullptr, false, false, 64,
                                        "scope-trim-2"));
  Close();

  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 2U);
  EXPECT_GT(llm_->shared_prefix_checkpoint_bytes(), 0U);
  EXPECT_TRUE(llm_->OldestSharedPrefixCheckpoint().has_value());

  const std::uint64_t dropped_bytes = llm_->DropOldestSharedPrefixCheckpoint();
  EXPECT_GT(dropped_bytes, 0U);
  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 1U);

  const std::uint64_t dropped_bytes2 = llm_->DropOldestSharedPrefixCheckpoint();
  EXPECT_GT(dropped_bytes2, 0U);
  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 0U);
  EXPECT_EQ(llm_->shared_prefix_checkpoint_bytes(), 0U);
  EXPECT_FALSE(llm_->OldestSharedPrefixCheckpoint().has_value());
  Stop();
}

TEST_F(LlmServingTest,
       SharedPrefixCrossBranchRestorePreservesEarlierImmutablePagesAcrossPageBoundary) {
  cell_bytes_ = 4096;
  Start(false, false);

  // 640 tokens crosses the 512 tokens/page boundary (2 MiB / 4096 = 512 tokens).
  // Tokens 0..511 are on page 0; tokens 512..639 are on page 1.
  const auto prefix = Prompt(640, 11);
  auto prompt_a = prefix;
  const auto suffix_a = Prompt(64, 17);
  prompt_a.insert(prompt_a.end(), suffix_a.begin(), suffix_a.end());

  auto prompt_b = prefix;
  const auto suffix_b = Prompt(64, 23);
  prompt_b.insert(prompt_b.end(), suffix_b.begin(), suffix_b.end());

  const std::string scope = "multi-page-shared-prefix";

  // Conversation A on slot 0: captures SharedPrefixCheckpoint at prefix_boundary=640
  Open({&BranchAt(0)});
  std::vector<float> head_a;
  std::uint32_t reused_a = 0;
  rt::PrefillRun run_a;
  auto prep_a = BranchAt(0).PreparePrompt(prompt_a, 0, head_a, reused_a, {}, &run_a,
                                          /*fresh=*/false, /*state_only=*/false,
                                          /*prefix_boundary=*/640, scope);
  ASSERT_TRUE(prep_a) << Why(prep_a);
  EXPECT_EQ(reused_a, 0U);
  EXPECT_TRUE(run_a.hit_launches_verified);
  EXPECT_EQ(run_a.chunks, run_a.expected_chunks);
  Close();

  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 1U);
  EXPECT_EQ(llm_->shared_prefix_reuses(), 0U);
  EXPECT_TRUE(llm_->HasSharedPrefixCheckpoint(prefix, scope));

  // Conversation B on slot 1: cross-branch restore of the 640 prefix tokens
  Open({&BranchAt(1)});
  std::vector<float> head_b;
  std::uint32_t reused_b = 0;
  rt::PrefillRun run_b;
  auto prep_b = BranchAt(1).PreparePrompt(prompt_b, 0, head_b, reused_b, {}, &run_b,
                                          /*fresh=*/false, /*state_only=*/false,
                                          /*prefix_boundary=*/640, scope);
  ASSERT_TRUE(prep_b) << Why(prep_b);
  EXPECT_EQ(reused_b, 640U);
  EXPECT_TRUE(run_b.hit_launches_verified);
  EXPECT_EQ(run_b.chunks, run_b.expected_chunks);
  Close();

  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 1U);
  EXPECT_EQ(llm_->shared_prefix_reuses(), 1U);

  // Conversation on slot 0 after Clear(): fresh prefill of prompt_b for exact reference logits
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).Clear().has_value());
  std::vector<float> head_fresh;
  std::uint32_t reused_fresh = 0;
  auto prep_fresh = BranchAt(0).PreparePrompt(prompt_b, 0, head_fresh, reused_fresh, {}, nullptr,
                                              /*fresh=*/true);
  ASSERT_TRUE(prep_fresh) << Why(prep_fresh);
  EXPECT_EQ(reused_fresh, 0U);
  Close();

  // Validate logits on slot 1 match fresh prefill bit-for-bit across page boundary
  EXPECT_EQ(head_b, head_fresh);
  Stop();
}

TEST_F(LlmServingTest, RealLlmDecisionExecution) {
  Start(false, false);
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).Clear().has_value());

  const auto prompt = Prompt(32, 1);
  std::vector<float> head;
  std::uint32_t reused = 0;
  rt::PrefillRun run;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt, 0, head, reused, {}, &run, false, false, 0, ""));
  EXPECT_FALSE(head.empty());

  // Evaluate decision logits from the real Llm prefill's last logits row
  const double no_logit = head.size() > 0 ? static_cast<double>(head[0]) : 0.0;
  const double yes_logit = head.size() > 1 ? static_cast<double>(head[1]) : 1.0;

  rt::api::SystemOneQuestion q_noul;
  q_noul.id = "q_triage";
  q_noul.type = rt::api::SystemOneQuestionType::kNoul;
  q_noul.prompt = "Is immediate emergency triage required?";
  const std::array<double, 2> noul_logits = {no_logit, yes_logit};
  auto answer_noul = rt::api::EvaluateSystemOneQuestion(q_noul, noul_logits);
  EXPECT_EQ(answer_noul.question_id, "q_triage");
  EXPECT_EQ(answer_noul.type, rt::api::SystemOneQuestionType::kNoul);
  EXPECT_GE(answer_noul.confidence, 0.0);
  EXPECT_LE(answer_noul.confidence, 1.0);
  EXPECT_TRUE(answer_noul.noul_true.has_value());

  rt::api::SystemOneQuestion q_choice;
  q_choice.id = "q_dept";
  q_choice.type = rt::api::SystemOneQuestionType::kChoice;
  q_choice.prompt = "Target care department";
  q_choice.options = {"ICU", "General", "Outpatient"};
  std::vector<double> choice_logits = {yes_logit, no_logit, 0.5 * (yes_logit + no_logit)};
  auto answer_choice = rt::api::EvaluateSystemOneQuestion(q_choice, choice_logits);
  EXPECT_EQ(answer_choice.question_id, "q_dept");
  EXPECT_EQ(answer_choice.type, rt::api::SystemOneQuestionType::kChoice);
  EXPECT_GE(answer_choice.confidence, 0.0);
  EXPECT_LE(answer_choice.confidence, 1.0);
  EXPECT_TRUE(answer_choice.choice_answer.has_value());

  rt::api::SystemOneQuestion q_score;
  q_score.id = "q_acuity";
  q_score.type = rt::api::SystemOneQuestionType::kScore;
  q_score.prompt = "Acuity level";
  q_score.levels = 5;
  std::vector<double> score_logits(5, 1.0);
  score_logits[2] = 3.5;
  auto answer_score = rt::api::EvaluateSystemOneQuestion(q_score, score_logits);
  EXPECT_EQ(answer_score.question_id, "q_acuity");
  EXPECT_EQ(answer_score.type, rt::api::SystemOneQuestionType::kScore);
  EXPECT_GE(answer_score.confidence, 0.0);
  EXPECT_LE(answer_score.confidence, 1.0);
  EXPECT_TRUE(answer_score.score_value.has_value());

  // Verify ClefDecisionHead binding with explicit extract_hidden_states contract
  // and end-to-end EncodeClefRecord + extract_hidden_states + EvaluateClefJointHead +
  // EvaluateSystemOneQuestion evaluation.
  rt::Llm::ClefDecisionHead clef_head{};
  clef_head.config.hidden_size = 8;
  clef_head.config.width = 8;
  clef_head.config.routing_layers = 1;
  clef_head.config.layers = 1;
  clef_head.config.heads = 2;
  clef_head.config.feedforward = 16;
  clef_head.vocab_size = score_width_;
  clef_head.output_embedding_table.resize(score_width_ * 8, 0.0f);
  for (std::size_t idx = 0; idx < clef_head.output_embedding_table.size(); ++idx) {
    clef_head.output_embedding_table[idx] = 0.05f * static_cast<float>((idx % 7) + 1);
  }
  clef_head.weights.hidden_norm_weight.assign(8, 1.0f);
  clef_head.weights.hidden_norm_bias.assign(8, 0.0f);
  clef_head.weights.memory_projection_weight.assign(8 * 8, 0.1f);
  clef_head.weights.question_projection_weight.assign(8 * 8, 0.1f);
  clef_head.weights.option_question_projection_weight.assign(8 * 8, 0.1f);
  clef_head.weights.global_projection_weight.assign(8 * 8, 0.1f);
  clef_head.weights.option_context_projection_weight.assign(8 * 8, 0.1f);
  clef_head.weights.option_lexical_projection_weight.assign(8 * 8, 0.1f);
  clef_head.weights.type_embedding_weight.assign(3 * 8, 0.05f);
  clef_head.weights.evidence_layers.resize(1);
  clef_head.weights.evidence_layers[0].query_norm_weight.assign(8, 1.0f);
  clef_head.weights.evidence_layers[0].query_norm_bias.assign(8, 0.0f);
  clef_head.weights.evidence_layers[0].memory_norm_weight.assign(8, 1.0f);
  clef_head.weights.evidence_layers[0].memory_norm_bias.assign(8, 0.0f);
  clef_head.weights.evidence_layers[0].attention_in_proj_weight.assign(24 * 8, 0.05f);
  clef_head.weights.evidence_layers[0].attention_in_proj_bias.assign(24, 0.0f);
  clef_head.weights.evidence_layers[0].attention_out_proj_weight.assign(8 * 8, 0.05f);
  clef_head.weights.evidence_layers[0].attention_out_proj_bias.assign(8, 0.0f);
  clef_head.weights.evidence_layers[0].feedforward_norm_weight.assign(8, 1.0f);
  clef_head.weights.evidence_layers[0].feedforward_norm_bias.assign(8, 0.0f);
  clef_head.weights.evidence_layers[0].feedforward_0_weight.assign(16 * 8, 0.05f);
  clef_head.weights.evidence_layers[0].feedforward_0_bias.assign(16, 0.0f);
  clef_head.weights.evidence_layers[0].feedforward_3_weight.assign(8 * 16, 0.05f);
  clef_head.weights.evidence_layers[0].feedforward_3_bias.assign(8, 0.0f);
  clef_head.weights.option_summary_norm_weight.assign(8, 1.0f);
  clef_head.weights.option_summary_norm_bias.assign(8, 0.0f);
  clef_head.weights.layers.resize(1);
  clef_head.weights.layers[0].norm1_weight.assign(8, 1.0f);
  clef_head.weights.layers[0].norm1_bias.assign(8, 0.0f);
  clef_head.weights.layers[0].self_attn_in_proj_weight.assign(24 * 8, 0.05f);
  clef_head.weights.layers[0].self_attn_in_proj_bias.assign(24, 0.0f);
  clef_head.weights.layers[0].self_attn_out_proj_weight.assign(8 * 8, 0.05f);
  clef_head.weights.layers[0].self_attn_out_proj_bias.assign(8, 0.0f);
  clef_head.weights.layers[0].norm2_weight.assign(8, 1.0f);
  clef_head.weights.layers[0].norm2_bias.assign(8, 0.0f);
  clef_head.weights.layers[0].multihead_attn_in_proj_weight.assign(24 * 8, 0.05f);
  clef_head.weights.layers[0].multihead_attn_in_proj_bias.assign(24, 0.0f);
  clef_head.weights.layers[0].multihead_attn_out_proj_weight.assign(8 * 8, 0.05f);
  clef_head.weights.layers[0].multihead_attn_out_proj_bias.assign(8, 0.0f);
  clef_head.weights.layers[0].norm3_weight.assign(8, 1.0f);
  clef_head.weights.layers[0].norm3_bias.assign(8, 0.0f);
  clef_head.weights.layers[0].linear1_weight.assign(16 * 8, 0.05f);
  clef_head.weights.layers[0].linear1_bias.assign(16, 0.0f);
  clef_head.weights.layers[0].linear2_weight.assign(8 * 16, 0.05f);
  clef_head.weights.layers[0].linear2_bias.assign(8, 0.0f);
  clef_head.weights.field_norm_weight.assign(8, 1.0f);
  clef_head.weights.field_norm_bias.assign(8, 0.0f);
  clef_head.weights.option_norm_weight.assign(8, 1.0f);
  clef_head.weights.option_norm_bias.assign(8, 0.0f);
  clef_head.weights.residual_scorer_0_weight.assign(8 * 32, 0.05f);
  clef_head.weights.residual_scorer_0_bias.assign(8, 0.0f);
  clef_head.weights.residual_scorer_3_weight.assign(8, 0.1f);
  clef_head.weights.residual_scorer_3_bias.assign(1, 0.0f);
  clef_head.weights.prior_logit_scale = 0.0f;
  clef_head.weights.joint_logit_scale = 0.0f;
  clef_head.weights.residual_gate = 0.5f;
  clef_head.extract_hidden_states =
      [&head](
          std::span<const std::int32_t> tokens) -> std::expected<std::vector<float>, std::string> {
    std::vector<float> hidden(tokens.size() * 8, 0.25f);
    for (std::size_t t = 0; t < tokens.size(); ++t) {
      hidden[t * 8 + (t % 8)] += 0.1f * static_cast<float>((tokens[t] % 5) + 1);
    }
    if (!head.empty()) hidden[0] += head[0] * 0.01f;
    return hidden;
  };
  llm_->SetClefDecisionHead(std::move(clef_head));
  ASSERT_NE(llm_->clef_decision_head(), nullptr);
  ASSERT_TRUE(static_cast<bool>(llm_->clef_decision_head()->extract_hidden_states));

  const auto* bound_clef = llm_->clef_decision_head();
  const llmp::model::ClefTokenizeFn tok_fn =
      [](std::string_view text) -> std::vector<std::int32_t> {
    std::vector<std::int32_t> ids;
    ids.reserve(text.size());
    for (const char ch : text) {
      const auto c = static_cast<unsigned char>(ch);
      ids.push_back(static_cast<std::int32_t>(c % 16));
    }
    return ids;
  };
  llmp::model::ClefQuestionSpec spec_q;
  spec_q.question_id = q_choice.id;
  spec_q.instructions = q_choice.prompt;
  spec_q.type = llmp::model::ClefQuestionType::kChoice;
  const std::array<std::pair<std::string_view, std::string_view>, 2> choice_pairs{
      std::pair<std::string_view, std::string_view>{"yes", "yes"},
      std::pair<std::string_view, std::string_view>{"no", "no"}};
  spec_q.options = llmp::model::BuildClefChoiceOptions(choice_pairs);
  const std::array<llmp::model::ClefQuestionSpec, 1> specs{spec_q};
  auto encoded_rec =
      llmp::model::EncodeClefRecord(tok_fn, "req_1", "Patient state", specs, 0, 0, 512);
  ASSERT_TRUE(encoded_rec.has_value()) << encoded_rec.error();

  auto extracted = bound_clef->extract_hidden_states(encoded_rec->input_ids);
  ASSERT_TRUE(extracted.has_value()) << extracted.error();
  EXPECT_EQ(extracted->size(), encoded_rec->input_ids.size() * 8U);

  const auto seq_len = static_cast<std::uint32_t>(encoded_rec->input_ids.size());
  const std::uint64_t hidden_bytes =
      static_cast<std::uint64_t>(seq_len) * bound_clef->config.hidden_size * sizeof(float);
  const std::uint64_t workspace_bytes =
      llmp::model::ClefEvaluationWorkspaceBytes(bound_clef->config, seq_len, *encoded_rec);
  EXPECT_GT(workspace_bytes, hidden_bytes);
  {
    rt::RequestMemory underfunded(hidden_bytes + 64, hidden_bytes + 64);
    rt::MemoryCharge charge_underfunded;
    EXPECT_FALSE(charge_underfunded.Add(underfunded, hidden_bytes + workspace_bytes));

    rt::RequestMemory funded(hidden_bytes + workspace_bytes, hidden_bytes + workspace_bytes);
    rt::MemoryCharge charge_funded;
    EXPECT_TRUE(charge_funded.Add(funded, hidden_bytes + workspace_bytes));
  }

  auto eval_res = llmp::model::ExecuteClefJointHeadGraph(
      bound_clef->weights, bound_clef->config, *extracted, seq_len, encoded_rec->input_ids,
      *encoded_rec, bound_clef->output_embedding_table, bound_clef->vocab_size);
  ASSERT_TRUE(eval_res.has_value()) << eval_res.error();
  ASSERT_EQ(eval_res->questions.size(), 1U);
  ASSERT_EQ(eval_res->questions[0].logits.size(), 2U);
  const std::vector<double> option_logits(eval_res->questions[0].logits.begin(),
                                          eval_res->questions[0].logits.end());
  auto bound_ans = rt::api::EvaluateSystemOneQuestion(q_choice, option_logits);
  EXPECT_EQ(bound_ans.question_id, "q_dept");
  EXPECT_GE(bound_ans.confidence, 0.0);
  EXPECT_LE(bound_ans.confidence, 1.0);

  Close();
  Stop();
}

TEST_F(LlmServingTest, PrefixKeyActiveTransferBlocksExpiryAndFollowerSharesLeaderPrefixState) {
  // 1. Verify SharedPrefixTransfers keeps ticket alive while active follower holds it
  {
    rt::SharedPrefixTransfers transfers;
    const rt::PrefixDomain domain{
        .artifact_id = "art", .plan_id = "plan", .caller_scope = "scope-a", .conditioning = {}};
    const std::vector<std::int32_t> tokens(64, 7);
    const auto key = rt::ComputePrefixEndpointKey(domain, tokens, 64);
    const auto lead = transfers.Acquire(key.endpoint_digest);
    EXPECT_TRUE(lead.is_leader);
    const auto follow = transfers.Acquire(key.endpoint_digest);
    EXPECT_FALSE(follow.is_leader);
    EXPECT_EQ(follow.ticket_id, lead.ticket_id);

    EXPECT_TRUE(transfers.Complete(lead.ticket_id, /*succeeded=*/true, /*source_slot=*/0));
    std::optional<std::uint32_t> src_slot;
    EXPECT_TRUE(transfers.Join(follow.ticket_id, &src_slot));
    ASSERT_TRUE(src_slot.has_value());
    EXPECT_EQ(*src_slot, 0U);
    // Ticket remains tracked until ReleaseFollower is called
    EXPECT_TRUE(transfers.HasPendingWaiters());
    transfers.ReleaseFollower(follow.ticket_id);
    EXPECT_FALSE(transfers.HasPendingWaiters());

    const auto fail_lead = transfers.Acquire(key.endpoint_digest);
    EXPECT_TRUE(fail_lead.is_leader);
    const auto fail_follow = transfers.Acquire(key.endpoint_digest);
    EXPECT_FALSE(fail_follow.is_leader);
    // Non-blocking Join while leader is still in-flight must return false immediately without
    // deadlocking on the single driver thread (B-3).
    std::optional<std::uint32_t> inflight_slot = 9U;
    EXPECT_FALSE(transfers.Join(fail_follow.ticket_id, &inflight_slot));
    EXPECT_FALSE(inflight_slot.has_value());
    EXPECT_TRUE(transfers.Fail(fail_lead.ticket_id));
    EXPECT_FALSE(transfers.HasPendingWaiters());
  }

  // 2. Verify full shared-prefix state capture on leader branch, per-checkpoint active-transfer
  // trimming protection (V2-M5), and restore onto follower branch.
  cell_bytes_ = 4096;
  Start(false, false);
  const auto prefix_inactive = Prompt(128, 41);
  auto prompt_inactive = prefix_inactive;
  const auto suffix_inactive = Prompt(32, 43);
  prompt_inactive.insert(prompt_inactive.end(), suffix_inactive.begin(), suffix_inactive.end());

  const auto prefix = Prompt(640, 19);
  auto prompt_leader = prefix;
  const auto suffix_leader = Prompt(64, 29);
  prompt_leader.insert(prompt_leader.end(), suffix_leader.begin(), suffix_leader.end());

  auto prompt_follower = prefix;
  const auto suffix_follower = Prompt(64, 37);
  prompt_follower.insert(prompt_follower.end(), suffix_follower.begin(), suffix_follower.end());

  Open({&BranchAt(0), &BranchAt(1)});
  std::vector<float> head_inactive;
  std::uint32_t reused_inactive = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_inactive, 0, head_inactive, reused_inactive, {},
                                        nullptr, /*fresh=*/false, /*state_only=*/false,
                                        /*prefix_boundary=*/128, "follower-share-scope"));
  ASSERT_TRUE(BranchAt(0).Clear().has_value());

  std::vector<float> head_leader;
  std::uint32_t reused_leader = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_leader, 0, head_leader, reused_leader, {}, nullptr,
                                        /*fresh=*/false, /*state_only=*/false,
                                        /*prefix_boundary=*/640, "follower-share-scope"));
  EXPECT_EQ(reused_leader, 0U);
  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 2U);

  // Follower on Branch 1 restores the 640-token shared prefix while the 128-token checkpoint is
  // inactive. During the restore's go_on callback, verify that held_only bytes count only the
  // active checkpoint and DropOldestSharedPrefixCheckpoint drops only the inactive checkpoint.
  bool trimmed_during_transfer = false;
  const rt::PrefillGoOn go_on = [&](std::uint32_t) {
    if (!trimmed_during_transfer && llm_->shared_prefix_transfers_active()) {
      trimmed_during_transfer = true;
      const auto held_bytes = llm_->shared_prefix_checkpoint_bytes(/*held_only=*/true);
      const auto total_bytes = llm_->shared_prefix_checkpoint_bytes(/*held_only=*/false);
      EXPECT_GT(held_bytes, 0U);
      EXPECT_LT(held_bytes, total_bytes);
      EXPECT_GT(llm_->DropOldestSharedPrefixCheckpoint(), 0U);
      EXPECT_EQ(llm_->shared_prefix_checkpoints(), 1U);
      EXPECT_EQ(llm_->DropOldestSharedPrefixCheckpoint(), 0U);
    }
    return true;
  };
  std::vector<float> head_follower;
  std::uint32_t reused_follower = 0;
  ASSERT_TRUE(BranchAt(1).PreparePrompt(prompt_follower, 0, head_follower, reused_follower, go_on,
                                        nullptr, /*fresh=*/false, /*state_only=*/false,
                                        /*prefix_boundary=*/640, "follower-share-scope"));
  EXPECT_TRUE(trimmed_during_transfer);
  EXPECT_EQ(reused_follower, 640U);
  EXPECT_TRUE(llm_->HasSharedPrefixCheckpoint(prefix, "follower-share-scope"));
  EXPECT_FALSE(llm_->HasSharedPrefixCheckpoint(prefix_inactive, "follower-share-scope"));
  Close();

  // Compare with fresh prefill of prompt_follower
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).Clear().has_value());
  std::vector<float> head_fresh;
  std::uint32_t reused_fresh = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_follower, 0, head_fresh, reused_fresh, {}, nullptr,
                                        /*fresh=*/true));
  Close();

  EXPECT_EQ(head_follower, head_fresh);
  Stop();
}

TEST_F(LlmServingTest, IdlePeerCopyOnForkAndShortContextStageCheckpointRestore) {
  // Configure stage 1 (kMtp) with a shorter context (256 < context_rows_ = 1024) to exercise
  // PrepareRestore / ValidateFootprint clamping on a short-context stage (B-13), and exercise the
  // real Llm idle-peer copy-on-fork path across two conversations in the same caller_scope (B-2).
  cell_bytes_ = 4096;
  auto custom_build =
      [this](const rt::ModelSettings& settings) -> std::expected<rt::LlmBuildParts, std::string> {
    auto parts = Build(/*drafters=*/true)(settings);
    if (!parts) return parts;
    const Layers short_mtp = {
        {0,
         {.tensors = {C{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 256},
                      C{.name = "streams",
                        .kind = md::StateKind::kFeatures,
                        .encoding = md::Encoding::kF32,
                        .cell_bytes = 256,
                        .cells = md::CellRule::kPositionRing,
                        .fixed_cells = 64,
                        .rollback = md::Rollback::kSnapshot,
                        .target_writes = true}}}}};
    const auto short_layout = md::Layout(short_mtp, /*context=*/256, chunk_rows_).value();
    parts->config.slots.stages[kMtp].layout = short_layout;
    source_->options().layouts[kMtp] = short_layout;
    for (auto& shape : parts->config.setup_shapes) {
      if (shape.stage == kMtp) {
        for (auto& seg : shape.segments) {
          seg.past = 256 - seg.rows;
          seg.read_cells = 256;
        }
      }
    }
    return parts;
  };

  node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
      .compute_streams = compute_streams_, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();
  llm_ = std::make_unique<rt::Llm>(*node_, entry_, Settings(/*speculate=*/false), roles_, 0,
                                   custom_build);
  llm_->set_turn_checkpoints(true);
  ASSERT_TRUE(llm_->Setup());
  ASSERT_TRUE(
      node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
  ASSERT_TRUE(node_->Start(Bytes(fixed + (128 * kExtent))));
  ASSERT_TRUE(llm_->Register());
  node_->Run();
  ASSERT_TRUE(llm_->Bind());

  // 1. Prefill 384 tokens (> short stage context 256) on Branch 0 with a turn checkpoint at 320
  // tokens (> 256), with prefix_boundary = 0 so shared_prefix_checkpoints_ stays empty.
  const auto shared_prefix = Prompt(384, 11);
  Open({&BranchAt(0)});
  std::vector<float> head_peer;
  std::uint32_t reused_peer = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(shared_prefix, /*checkpoint=*/320, head_peer, reused_peer,
                                        {}, nullptr, /*fresh=*/false, /*state_only=*/false,
                                        /*prefix_boundary=*/0, "fork-scope"));
  EXPECT_EQ(reused_peer, 0U);
  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 0U);
  Close();

  // 2. Branch 1 does not fork across different caller_scopes ("other-scope"), then forks from idle
  // Branch 0's live 384-token prefix in the same caller_scope ("fork-scope", B-2).
  auto forked_prompt = shared_prefix;
  const auto suffix = Prompt(64, 23);
  forked_prompt.insert(forked_prompt.end(), suffix.begin(), suffix.end());
  Open({&BranchAt(1)});
  std::vector<float> head_other_scope;
  std::uint32_t reused_other_scope = 0;
  ASSERT_TRUE(BranchAt(1).PreparePrompt(forked_prompt, /*checkpoint=*/0, head_other_scope,
                                        reused_other_scope, {}, nullptr, /*fresh=*/false,
                                        /*state_only=*/false, /*prefix_boundary=*/0,
                                        "other-scope"));
  EXPECT_EQ(reused_other_scope, 0U);
  ASSERT_TRUE(BranchAt(1).Clear().has_value());

  std::vector<float> head_forked;
  std::uint32_t reused_forked = 0;
  ASSERT_TRUE(BranchAt(1).PreparePrompt(forked_prompt, /*checkpoint=*/0, head_forked, reused_forked,
                                        {}, nullptr, /*fresh=*/false, /*state_only=*/false,
                                        /*prefix_boundary=*/0, "fork-scope"));
  EXPECT_EQ(reused_forked, 384U);
  Close();

  // 3. Branch 0 rewinds to its 320-token turn checkpoint (> short stage context 256), exercising
  // PrepareRestore / ValidateFootprint clamping on the 256-token stage (B-13).
  auto rewind_prompt =
      std::vector<std::int32_t>(shared_prefix.begin(), shared_prefix.begin() + 320);
  const auto rewind_suffix = Prompt(64, 53);
  rewind_prompt.insert(rewind_prompt.end(), rewind_suffix.begin(), rewind_suffix.end());
  Open({&BranchAt(0)});
  std::vector<float> head_rewound;
  std::uint32_t reused_rewound = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(rewind_prompt, /*checkpoint=*/0, head_rewound,
                                        reused_rewound, {}, nullptr, /*fresh=*/false,
                                        /*state_only=*/false, /*prefix_boundary=*/0, "fork-scope"));
  EXPECT_EQ(reused_rewound, 320U);
  Close();

  // Verify both forked and rewound heads match fresh prefills.
  Open({&BranchAt(0), &BranchAt(1)});
  ASSERT_TRUE(BranchAt(0).Clear().has_value());
  ASSERT_TRUE(BranchAt(1).Clear().has_value());
  std::vector<float> head_forked_fresh;
  std::uint32_t reused_fresh_1 = 0;
  ASSERT_TRUE(BranchAt(1).PreparePrompt(forked_prompt, 0, head_forked_fresh, reused_fresh_1, {},
                                        nullptr, /*fresh=*/true));
  std::vector<float> head_rewound_fresh;
  std::uint32_t reused_fresh_0 = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(rewind_prompt, 0, head_rewound_fresh, reused_fresh_0, {},
                                        nullptr, /*fresh=*/true));
  Close();

  EXPECT_EQ(head_forked, head_forked_fresh);
  EXPECT_EQ(head_rewound, head_rewound_fresh);
  Stop();
}

TEST_F(LlmServingTest, MessagePrefixAndReplyDivergenceBoundariesRoundTrip) {
  llmp::tokenizer::TokenizerSpec spec;
  char32_t next = 256;
  for (unsigned b = 0; b < 256; ++b) {
    const bool printable = (b >= 0x21 && b <= 0x7e) || (b >= 0xa1 && b <= 0xac) || b >= 0xae;
    std::string text;
    llmp::tokenizer::unicode::AppendUtf8(printable ? static_cast<char32_t>(b) : next++, text);
    spec.tokens.push_back(text);
    spec.kinds.push_back(llmp::tokenizer::TokenKind::kNormal);
  }
  for (const auto* ct : {"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"}) {
    spec.tokens.emplace_back(ct);
    spec.kinds.push_back(llmp::tokenizer::TokenKind::kControl);
  }
  spec.split_expressions = {R"([\p{L}\P{L}]+)"};
  auto tok = llmp::tokenizer::Tokenizer::Create(std::move(spec));
  ASSERT_TRUE(tok.has_value());

  llmp::chat::TokenFacts facts;
  facts.eos = "<|im_end|>";
  facts.control = {"<|im_start|>", "<|im_end|>", "<|endoftext|>"};
  const auto chat_template = llmp::chat::ChatTemplate::ForText(
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
      "{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
      facts);
  ASSERT_TRUE(chat_template.has_value()) << chat_template.error();
  llmp::chat::Conversation conv;
  conv.enable_thinking = false;
  conv.messages = {
      {.role = llmp::chat::Role::kSystem, .content = "system prompt"},
      {.role = llmp::chat::Role::kUser, .content = "first question"},
      {.role = llmp::chat::Role::kAssistant, .content = "first answer"},
      {.role = llmp::chat::Role::kUser, .content = "second question"},
  };
  conv.add_generation_prompt = true;
  const auto full_rendered = chat_template->Render(conv);
  ASSERT_TRUE(full_rendered.has_value()) << full_rendered.error().ToString();
  std::vector<llmp::tokenizer::TokenId> full_ids;
  ASSERT_TRUE(tok->EncodeMarked(full_rendered->text, full_rendered->specials, {}, full_ids));

  const llmp::runtime::PrefixDomain domain{
      .artifact_id = "test-artifact",
      .plan_id = "test-plan",
      .caller_scope = {},
      .conditioning = {},
  };
  const auto boundaries =
      llmp::runtime::DiscoverMessagePrefixBoundaries(domain, conv, *chat_template, *tok, full_ids);
  ASSERT_TRUE(boundaries.has_value()) << boundaries.error();
  EXPECT_FALSE(boundaries->empty());

  llmp::chat::Conversation open_turn = conv;
  open_turn.messages.resize(2);
  open_turn.add_generation_prompt = true;
  const auto open_rendered = chat_template->Render(open_turn);
  ASSERT_TRUE(open_rendered.has_value()) << open_rendered.error().ToString();
  std::vector<llmp::tokenizer::TokenId> open_ids;
  ASSERT_TRUE(tok->EncodeMarked(open_rendered->text, open_rendered->specials, {}, open_ids));

  llmp::chat::Conversation completed_turn = conv;
  completed_turn.messages.resize(3);
  const auto div = llmp::runtime::DiscoverReplyDivergenceBoundary(completed_turn, *chat_template,
                                                                  *tok, open_ids);
  ASSERT_TRUE(div.has_value()) << div.error();
  EXPECT_EQ(div->open_turn_tokens, open_ids.size());
}

}  // namespace
