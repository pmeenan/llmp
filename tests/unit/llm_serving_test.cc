// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Unit tests for cross-conversation shared-prefix reuse, prefill launch hit
// verification, independent retention (T_prefix), and domain separation
// (runtime/serving.h, runtime/llm.cc, runtime/prefill.h).

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "chat/chat.h"
#include "execution/registry.h"
#include "llm_fixture.h"
#include "llm_test_access.h"
#include "planner/policy.h"
#include "planner/select.h"
#include "runtime/api.h"
#include "runtime/kernel_autotune.h"
#include "runtime/model_settings.h"
#include "runtime/prefix_key.h"
#include "runtime/serving_support.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/unicode.h"

namespace {
using namespace llmp::test_support::llm_fixture;
class LlmServingTest : public LlmFixture {};

// A shared-prefix checkpoint passes the spill write budget's value gate
// like every spill write: asked with the conversation it is cut from (its
// history the prefix, whose recompute the gate weighs) and the file's
// bytes, and one the gate refuses (cheap to recompute) is not made, nor
// room made for it.
TEST_F(LlmServingTest, ASharedPrefixCheckpointTheValueGateRefusesIsNotMade) {
  Start(false, false);
  std::vector<std::size_t> histories;
  std::size_t charged = 0;
  std::size_t admitted = 0;
  llm_->set_spill_writes(
      {.charge =
           [&](const rt::Llm::Branch&, std::uint64_t, std::uint64_t) {
             ++charged;
             return true;
           },
       .admits =
           [&](const rt::Llm::Branch& branch, std::uint64_t bytes, std::uint64_t restore) {
             EXPECT_GT(bytes, 0U);
             EXPECT_EQ(restore, bytes);
             histories.push_back(branch.history().size());
             return false;  // its 128 tokens recompute for less than writing them
           },
       .wrote = {},
       .pressure = {}});
  llm_->set_checkpoint_admission([&](std::uint64_t) {
    ++admitted;
    return true;
  });
  auto prompt = Prompt(128, 7);
  const auto suffix = Prompt(64, 13);
  prompt.insert(prompt.end(), suffix.begin(), suffix.end());
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  rt::PrefillRun run;
  auto prepared = BranchAt(0).PreparePrompt(prompt, 0, head, reused, {}, &run, /*fresh=*/false,
                                            /*state_only=*/false, /*prefix_boundary=*/128);
  ASSERT_TRUE(prepared) << Why(prepared);
  Close();
  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 0U);
  EXPECT_EQ(histories, std::vector<std::size_t>{128});
  EXPECT_EQ(charged, 0U);
  EXPECT_EQ(admitted, 0U);
}

// A shared-prefix checkpoint is a reuse cache: written only under memory
// pressure (D-055 as amended 2026-12-17), and once there is some.
TEST_F(LlmServingTest, ASharedPrefixCheckpointWaitsForMemoryPressure) {
  Start(false, false);
  bool pressure = false;
  llm_->set_spill_writes(
      {.charge = {}, .admits = {}, .wrote = {}, .pressure = [&] { return pressure; }});
  for (const std::size_t slot : {std::size_t{0}, std::size_t{1}}) {
    auto prompt = Prompt(128, 7);
    const auto suffix = Prompt(64, slot == 0 ? 13 : 29);
    prompt.insert(prompt.end(), suffix.begin(), suffix.end());
    Open({&BranchAt(slot)});
    std::vector<float> head;
    std::uint32_t reused = 0;
    rt::PrefillRun run;
    auto prepared = BranchAt(slot).PreparePrompt(prompt, 0, head, reused, {}, &run,
                                                 /*fresh=*/false, /*state_only=*/false,
                                                 /*prefix_boundary=*/128);
    ASSERT_TRUE(prepared) << Why(prepared);
    Close();
    EXPECT_EQ(llm_->shared_prefix_checkpoints(), slot == 0 ? 0U : 1U);
    pressure = true;  // the server reclaimed persistable state since
  }
}

TEST_F(LlmServingTest, CrossConversationSharedPrefixReuseAndHitLaunches) {
  Start(false, false);

  const auto prefix = Prompt(128, 7);
  auto prompt_a = prefix;
  const auto suffix_a = Prompt(64, 13);
  prompt_a.insert(prompt_a.end(), suffix_a.begin(), suffix_a.end());

  auto prompt_b = prefix;
  const auto suffix_b = Prompt(64, 29);
  prompt_b.insert(prompt_b.end(), suffix_b.begin(), suffix_b.end());

  // Conversation A on slot 0: captures SharedPrefixCheckpoint at prefix_boundary=128
  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 0U);
  EXPECT_EQ(llm_->shared_prefix_reuses(), 0U);

  Open({&BranchAt(0)});
  std::vector<float> head_a;
  std::uint32_t reused_a = 0;
  rt::PrefillRun run_a;
  auto prep_a = BranchAt(0).PreparePrompt(prompt_a, 0, head_a, reused_a, {}, &run_a,
                                          /*fresh=*/false, /*state_only=*/false,
                                          /*prefix_boundary=*/128);
  ASSERT_TRUE(prep_a) << Why(prep_a);
  EXPECT_EQ(reused_a, 0U);
  EXPECT_TRUE(run_a.hit_launches_verified);
  EXPECT_EQ(run_a.chunks, run_a.expected_chunks);
  Close();

  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 1U);
  EXPECT_EQ(llm_->shared_prefix_reuses(), 0U);
  EXPECT_GT(llm_->shared_prefix_checkpoint_bytes(), 0U);
  EXPECT_TRUE(llm_->HasSharedPrefixCheckpoint(prefix));

  // Conversation B on slot 1: reuses the 128 prefix tokens
  Open({&BranchAt(1)});
  std::vector<float> head_b;
  std::uint32_t reused_b = 0;
  rt::PrefillRun run_b;
  auto prep_b = BranchAt(1).PreparePrompt(prompt_b, 0, head_b, reused_b, {}, &run_b,
                                          /*fresh=*/false, /*state_only=*/false,
                                          /*prefix_boundary=*/128);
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
                                          /*prefix_boundary=*/128);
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

  // Conversation A captures checkpoint
  Open({&BranchAt(0)});
  std::vector<float> head_a;
  std::uint32_t reused_a = 0;
  ASSERT_TRUE(
      BranchAt(0).PreparePrompt(prompt_a, 0, head_a, reused_a, {}, nullptr, false, false, 128));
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
                                        false, false, 0));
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
  ASSERT_TRUE(
      BranchAt(0).PreparePrompt(prompt_b, 0, head_b, reused_b, {}, nullptr, false, false, 128));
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

// A shared prefix is node-wide per model (owner, 2026-11-13; D-055): no
// caller identity enters it, so requests from different callers (here two
// conversations on different branches, and a third after a clear) reuse one
// entry and get exactly what an uncached prefill gives. Every other part of
// the identity stays exact: one other token misses.
TEST_F(LlmServingTest, SharedPrefixIsNodeWideAndExactInIdentity) {
  Start(false, false);

  const auto prefix = Prompt(128, 4);
  auto prompt_a = prefix;
  const auto suffix_a = Prompt(64, 8);
  prompt_a.insert(prompt_a.end(), suffix_a.begin(), suffix_a.end());
  auto prompt_b = prefix;
  const auto suffix_b = Prompt(64, 12);
  prompt_b.insert(prompt_b.end(), suffix_b.begin(), suffix_b.end());
  constexpr std::size_t kGenerated = 6;

  // The first caller's conversation captures the entry.
  Open({&BranchAt(0)});
  std::vector<float> head_a;
  std::uint32_t reused_a = 0;
  ASSERT_TRUE(
      BranchAt(0).PreparePrompt(prompt_a, 0, head_a, reused_a, {}, nullptr, false, false, 128));
  EXPECT_EQ(reused_a, 0U);
  Close();
  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 1U);
  EXPECT_EQ(llm_->shared_prefix_reuses(), 0U);
  EXPECT_TRUE(llm_->HasSharedPrefixCheckpoint(prefix));

  // Its control: prompt_b prefilled whole, then its continuation.
  Open({&BranchAt(1)});
  std::vector<float> head_fresh;
  std::uint32_t reused_fresh = 0;
  ASSERT_TRUE(BranchAt(1).PreparePrompt(prompt_b, 0, head_fresh, reused_fresh, {}, nullptr,
                                        /*fresh=*/true));
  EXPECT_EQ(reused_fresh, 0U);
  rt::GenerateOptions options;
  options.max_tokens = kGenerated;
  rt::Generation out_fresh;
  ASSERT_TRUE(BranchAt(1).Generate(head_fresh, options, out_fresh));
  EXPECT_EQ(out_fresh.tokens, Chain(prompt_b, kGenerated));
  ASSERT_TRUE(BranchAt(1).Clear().has_value());
  Close();
  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 1U);

  // A second caller, on the other branch, reuses the first one's entry.
  Open({&BranchAt(1)});
  std::vector<float> head_b;
  std::uint32_t reused_b = 0;
  rt::PrefillRun run_b;
  ASSERT_TRUE(
      BranchAt(1).PreparePrompt(prompt_b, 0, head_b, reused_b, {}, &run_b, false, false, 128));
  EXPECT_EQ(reused_b, 128U);
  EXPECT_TRUE(run_b.hit_launches_verified);
  EXPECT_EQ(BranchAt(1).history(), prompt_b);
  rt::Generation out_b;
  ASSERT_TRUE(BranchAt(1).Generate(head_b, options, out_b));
  Close();
  EXPECT_EQ(head_b, head_fresh);
  EXPECT_EQ(out_b.tokens, out_fresh.tokens);

  // A third, on the first caller's branch after a clear, reuses it again.
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).Clear().has_value());
  std::vector<float> head_c;
  std::uint32_t reused_c = 0;
  ASSERT_TRUE(
      BranchAt(0).PreparePrompt(prompt_b, 0, head_c, reused_c, {}, nullptr, false, false, 128));
  EXPECT_EQ(reused_c, 128U);
  rt::Generation out_c;
  ASSERT_TRUE(BranchAt(0).Generate(head_c, options, out_c));
  Close();
  EXPECT_EQ(head_c, head_fresh);
  EXPECT_EQ(out_c.tokens, out_fresh.tokens);
  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 1U);
  EXPECT_EQ(llm_->shared_prefix_reuses(), 2U);

  // One other token inside the prefix misses the entry.
  auto prompt_d = prompt_b;
  prompt_d[5] = prompt_d[5] == 7 ? 8 : 7;
  EXPECT_FALSE(llm_->HasSharedPrefixCheckpoint(std::span(prompt_d).first(128)));
  Open({&BranchAt(1)});
  ASSERT_TRUE(BranchAt(1).Clear().has_value());
  std::vector<float> head_d;
  std::uint32_t reused_d = 0;
  ASSERT_TRUE(
      BranchAt(1).PreparePrompt(prompt_d, 0, head_d, reused_d, {}, nullptr, false, false, 128));
  EXPECT_EQ(reused_d, 0U);
  Close();
  EXPECT_EQ(llm_->shared_prefix_reuses(), 2U);
  Stop();
}

// The rest of the identity, at the index: another artifact, another
// state-producing plan or layout, other non-text conditioning or other
// tokens find nothing. (A media model's media are keyed in its tokens,
// Llm::MediaKey, so other media are other tokens.)
TEST(LlmServingIdentityTest, SharedPrefixIndexMissesOnEveryOtherIdentity) {
  const rt::PrefixDomain domain{.artifact_id = "art", .plan_id = "layout-1", .conditioning = {}};
  std::vector<std::int32_t> prompt(192);
  for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<std::int32_t>(100 + i);
  const auto now = std::chrono::steady_clock::now();
  rt::PrefixBucketTable table;
  table.Insert(rt::ComputePrefixEndpointKey(domain, prompt, 128), /*handle=*/1, now);

  const auto hit = table.FindLongest(domain, prompt, now);
  ASSERT_TRUE(hit.has_value());
  EXPECT_EQ(hit->handle, 1U);
  EXPECT_EQ(hit->key.token_count, 128U);

  auto artifact = domain;
  artifact.artifact_id = "art-other";
  EXPECT_FALSE(table.FindLongest(artifact, prompt, now).has_value());
  auto plan = domain;
  plan.plan_id = "layout-2";
  EXPECT_FALSE(table.FindLongest(plan, prompt, now).has_value());
  auto conditioned = domain;
  conditioned.conditioning = {{.position = 3, .digest = "image-1"}};
  EXPECT_FALSE(table.FindLongest(conditioned, prompt, now).has_value());
  auto tokens = prompt;
  tokens[127] += 1;
  EXPECT_FALSE(table.FindLongest(domain, tokens, now).has_value());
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

  // Capture with drafter taps active
  Open({&BranchAt(0)});
  std::vector<float> head_a;
  std::uint32_t reused_a = 0;
  ASSERT_TRUE(
      BranchAt(0).PreparePrompt(prompt_a, 0, head_a, reused_a, {}, nullptr, false, false, 128));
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
  ASSERT_TRUE(
      BranchAt(0).PreparePrompt(prompt_b, 0, head_b, reused_b, {}, &run_b, false, false, 128));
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
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prefix_1, 0, head, reused, {}, nullptr, false, false, 64));
  Close();

  Open({&BranchAt(1)});
  ASSERT_TRUE(BranchAt(1).PreparePrompt(prefix_2, 0, head, reused, {}, nullptr, false, false, 64));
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

  // Conversation A on slot 0: captures SharedPrefixCheckpoint at prefix_boundary=640
  Open({&BranchAt(0)});
  std::vector<float> head_a;
  std::uint32_t reused_a = 0;
  rt::PrefillRun run_a;
  auto prep_a = BranchAt(0).PreparePrompt(prompt_a, 0, head_a, reused_a, {}, &run_a,
                                          /*fresh=*/false, /*state_only=*/false,
                                          /*prefix_boundary=*/640);
  ASSERT_TRUE(prep_a) << Why(prep_a);
  EXPECT_EQ(reused_a, 0U);
  EXPECT_TRUE(run_a.hit_launches_verified);
  EXPECT_EQ(run_a.chunks, run_a.expected_chunks);
  Close();

  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 1U);
  EXPECT_EQ(llm_->shared_prefix_reuses(), 0U);
  EXPECT_TRUE(llm_->HasSharedPrefixCheckpoint(prefix));

  // Conversation B on slot 1: cross-branch restore of the 640 prefix tokens
  Open({&BranchAt(1)});
  std::vector<float> head_b;
  std::uint32_t reused_b = 0;
  rt::PrefillRun run_b;
  auto prep_b = BranchAt(1).PreparePrompt(prompt_b, 0, head_b, reused_b, {}, &run_b,
                                          /*fresh=*/false, /*state_only=*/false,
                                          /*prefix_boundary=*/640);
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
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt, 0, head, reused, {}, &run, false, false, 0));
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

  Close();
  Stop();
}

TEST_F(LlmServingTest, PrefixKeyActiveTransferBlocksExpiryAndFollowerSharesLeaderPrefixState) {
  // 1. Verify SharedPrefixTransfers keeps ticket alive while active follower holds it
  {
    rt::SharedPrefixTransfers transfers;
    const rt::PrefixDomain domain{.artifact_id = "art", .plan_id = "plan", .conditioning = {}};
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
                                        /*prefix_boundary=*/128));
  ASSERT_TRUE(BranchAt(0).Clear().has_value());

  std::vector<float> head_leader;
  std::uint32_t reused_leader = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_leader, 0, head_leader, reused_leader, {}, nullptr,
                                        /*fresh=*/false, /*state_only=*/false,
                                        /*prefix_boundary=*/640));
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
                                        /*prefix_boundary=*/640));
  EXPECT_TRUE(trimmed_during_transfer);
  EXPECT_EQ(reused_follower, 640U);
  EXPECT_TRUE(llm_->HasSharedPrefixCheckpoint(prefix));
  EXPECT_FALSE(llm_->HasSharedPrefixCheckpoint(prefix_inactive));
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
  // real Llm idle-peer copy-on-fork path across two conversations (B-2).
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
                                        /*prefix_boundary=*/0));
  EXPECT_EQ(reused_peer, 0U);
  EXPECT_EQ(llm_->shared_prefix_checkpoints(), 0U);
  Close();

  // 2. Branch 1 forks from idle Branch 0's live 384-token prefix (B-2).
  auto forked_prompt = shared_prefix;
  const auto suffix = Prompt(64, 23);
  forked_prompt.insert(forked_prompt.end(), suffix.begin(), suffix.end());
  Open({&BranchAt(1)});
  std::vector<float> head_forked;
  std::uint32_t reused_forked = 0;
  ASSERT_TRUE(BranchAt(1).PreparePrompt(forked_prompt, /*checkpoint=*/0, head_forked, reused_forked,
                                        {}, nullptr, /*fresh=*/false, /*state_only=*/false,
                                        /*prefix_boundary=*/0));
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
                                        /*state_only=*/false, /*prefix_boundary=*/0));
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

// D-146 (R3e1): an idle peer's pages forked over state blocks. KV of 8 KiB
// a position laid out by extent: 256 positions an extent, so a fork of a
// 384-token peer maps its first extent and copies the rest. The forked
// branch's head is a fresh prefill's; a new conversation on the peer then
// grows over the offsets its sharer mapped (the sharer copies them on
// write first), and the sharer's continued turn is still exact.
TEST_F(LlmServingTest, AnIdlePeersForkMapsItsBlocksAndStaysExact) {
  cell_bytes_ = 8192;
  extent_layouts_ = true;
  Start(/*drafters=*/false, /*speculate=*/false);
  const auto peer_prompt = Prompt(384, 11);
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(
      BranchAt(0).PreparePrompt(peer_prompt, 0, head, reused, {}, nullptr, false, false, 0));
  Close();

  auto forked_prompt = peer_prompt;
  const auto suffix = Prompt(64, 23);
  forked_prompt.insert(forked_prompt.end(), suffix.begin(), suffix.end());
  Open({&BranchAt(1)});
  std::vector<float> head_forked;
  ASSERT_TRUE(BranchAt(1).PreparePrompt(forked_prompt, 0, head_forked, reused, {}, nullptr, false,
                                        false, 0));
  EXPECT_EQ(reused, 384U);
  Close();
  const auto& slots = llm_->runner().slots();
  std::size_t mapped = 0;
  for (const auto id : slots.live(1, 0).extents()) mapped += slots.live(1, 0).Maps(id) ? 1 : 0;
  EXPECT_EQ(mapped, 1U) << "positions 0 to 255";

  // A new conversation on the peer: it moves to another region (R3e2) and
  // its sharer keeps mapping the block, uncopied.
  const std::uint64_t peer_base = slots.live(0, 0).base(0);
  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).PreparePrompt(Prompt(512, 31), 0, head, reused, {}, nullptr,
                                        /*fresh=*/true));
  Close();
  EXPECT_TRUE(slots.live(1, 0).aliased());
  EXPECT_NE(slots.live(0, 0).base(0), peer_base);

  auto continued = forked_prompt;
  const auto more = Prompt(32, 41);
  continued.insert(continued.end(), more.begin(), more.end());
  Open({&BranchAt(1)});
  std::vector<float> head_continued;
  ASSERT_TRUE(BranchAt(1).PreparePrompt(continued, 0, head_continued, reused, {}, nullptr, false,
                                        false, 0));
  EXPECT_EQ(reused, forked_prompt.size()) << "its live history";
  Close();

  Open({&BranchAt(0), &BranchAt(1)});
  ASSERT_TRUE(BranchAt(0).Clear().has_value());
  ASSERT_TRUE(BranchAt(1).Clear().has_value());
  std::vector<float> fresh_forked;
  std::vector<float> fresh_continued;
  ASSERT_TRUE(BranchAt(1).PreparePrompt(forked_prompt, 0, fresh_forked, reused, {}, nullptr, true));
  ASSERT_TRUE(BranchAt(0).PreparePrompt(continued, 0, fresh_continued, reused, {}, nullptr, true));
  Close();
  EXPECT_EQ(head_forked, fresh_forked);
  EXPECT_EQ(head_continued, fresh_continued);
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

TEST_F(LlmServingTest, SharedPrefixEligibilityIsDeterministicAcrossClearedAndRetainedCohorts) {
  Start(false, false);

  const auto prefix = Prompt(64, 5);
  auto prompt_a = prefix;
  const auto suffix_a = Prompt(96, 17);
  prompt_a.insert(prompt_a.end(), suffix_a.begin(), suffix_a.end());

  auto prompt_b = prefix;
  const auto suffix_b = Prompt(96, 31);
  prompt_b.insert(prompt_b.end(), suffix_b.begin(), suffix_b.end());

  // Seed one shared-prefix checkpoint at 64 tokens.
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_a, /*stable_boundary=*/0, head, reused, {}, nullptr,
                                        /*fresh=*/false, /*resume=*/false, /*prefix_boundary=*/64));
  EXPECT_EQ(reused, 0U);
  Close();
  ASSERT_EQ(llm_->shared_prefix_checkpoints(), 1U);
  ASSERT_EQ(llm_->shared_prefix_reuses(), 0U);

  // Repeated cohorts starting from cleared branches deterministically reuse the
  // shared-prefix checkpoint on every cohort (cohorts 1, 2, 3), even while each
  // branch also captures a longer turn checkpoint at 128 tokens.
  for (int cohort = 1; cohort <= 3; ++cohort) {
    Open({&BranchAt(0), &BranchAt(1)});
    ASSERT_TRUE(BranchAt(0).Clear().has_value());
    ASSERT_TRUE(BranchAt(1).Clear().has_value());
    EXPECT_EQ(llm_->ReusableSharedPrefix(prompt_a), 64U);
    EXPECT_EQ(llm_->ReusableSharedPrefix(prompt_b), 64U);
    const std::uint64_t before = llm_->shared_prefix_reuses();
    std::vector<float> ha, hb;
    std::uint32_t ra = 0, rb = 0;
    ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_a, /*stable_boundary=*/128, ha, ra, {}, nullptr,
                                          /*fresh=*/false, /*resume=*/false,
                                          /*prefix_boundary=*/64));
    ASSERT_TRUE(BranchAt(1).PreparePrompt(prompt_b, /*stable_boundary=*/128, hb, rb, {}, nullptr,
                                          /*fresh=*/false, /*resume=*/false,
                                          /*prefix_boundary=*/64));
    EXPECT_EQ(ra, 64U) << "cohort " << cohort;
    EXPECT_EQ(rb, 64U) << "cohort " << cohort;
    EXPECT_EQ(llm_->shared_prefix_reuses() - before, 2U) << "cohort " << cohort;
    Close();
  }

  // Without clearing branches, each branch retains its 128-token turn checkpoint,
  // which is strictly longer than the 64-token shared-prefix checkpoint and takes
  // precedence deterministically (0 shared-prefix reuses, 128 tokens reused).
  {
    Open({&BranchAt(0), &BranchAt(1)});
    const std::uint64_t before = llm_->shared_prefix_reuses();
    std::vector<float> ha, hb;
    std::uint32_t ra = 0, rb = 0;
    ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_a, /*stable_boundary=*/128, ha, ra, {}, nullptr,
                                          /*fresh=*/false, /*resume=*/false,
                                          /*prefix_boundary=*/64));
    ASSERT_TRUE(BranchAt(1).PreparePrompt(prompt_b, /*stable_boundary=*/128, hb, rb, {}, nullptr,
                                          /*fresh=*/false, /*resume=*/false,
                                          /*prefix_boundary=*/64));
    EXPECT_EQ(ra, 128U);
    EXPECT_EQ(rb, 128U);
    EXPECT_EQ(llm_->shared_prefix_reuses() - before, 0U);
    Close();
  }

  // Clearing branches again restores shared-prefix eligibility immediately.
  {
    Open({&BranchAt(0), &BranchAt(1)});
    ASSERT_TRUE(BranchAt(0).Clear().has_value());
    ASSERT_TRUE(BranchAt(1).Clear().has_value());
    const std::uint64_t before = llm_->shared_prefix_reuses();
    std::vector<float> ha, hb;
    std::uint32_t ra = 0, rb = 0;
    ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_a, /*stable_boundary=*/128, ha, ra, {}, nullptr,
                                          /*fresh=*/false, /*resume=*/false,
                                          /*prefix_boundary=*/64));
    ASSERT_TRUE(BranchAt(1).PreparePrompt(prompt_b, /*stable_boundary=*/128, hb, rb, {}, nullptr,
                                          /*fresh=*/false, /*resume=*/false,
                                          /*prefix_boundary=*/64));
    EXPECT_EQ(ra, 64U);
    EXPECT_EQ(rb, 64U);
    EXPECT_EQ(llm_->shared_prefix_reuses() - before, 2U);
    Close();
  }

  Stop();
}

TEST_F(LlmServingTest, AdaptivePrefillChunkCanGrowOrdinaryTextAlias) {
  // Build an ordinary text alias with context = 8192 and initial prefill_chunk
  // = 2048 (not overridden), where the slot layout leaves 2x adaptive headroom
  // (4096 rows, matching component_build.cc's layout sizing).
  context_rows_ = 8192;
  chunk_rows_ = 2048;
  auto build_with_headroom = [this](const rt::ModelSettings& settings)
      -> std::expected<rt::LlmBuildParts, std::string> {
    auto base = Build(/*drafters=*/false)(settings);
    if (!base) return base;
    base->config.slots.stages[0].layout.max_rows = 4096;
    return base;
  };
  node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
      .compute_streams = compute_streams_, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();
  auto s = Settings(/*speculate=*/false);
  s.context.value = 8192;
  s.prefill_chunk.value = 2048;
  ASSERT_NE(s.prefill_chunk.source, rt::SettingSource::kOverride);
  llm_ = std::make_unique<rt::Llm>(*node_, entry_, s, roles_, 0, build_with_headroom);
  ASSERT_TRUE(llm_->Setup()) << "Llm::Setup failed";
  ASSERT_TRUE(
      node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
  // Give >= 4 GiB free VRAM headroom so adaptive chunk step-up is admitted.
  ASSERT_TRUE(node_->Start(Bytes(fixed + (std::uint64_t{4} << 30U))));
  ASSERT_TRUE(llm_->Register());
  node_->Run();
  ASSERT_TRUE(llm_->Bind());
  EXPECT_EQ(llm_->max_rows(), 2048U);

  // Two baseline long prefills (>= 2048 tokens) at 2048-row chunk trigger a
  // step-up probe to 4096 rows when free VRAM headroom is sufficient.
  llm_->ObservePrefillTelemetry(2048, 0.20, /*full_prompt=*/true);
  EXPECT_EQ(llm_->max_rows(), 2048U);
  llm_->ObservePrefillTelemetry(2048, 0.20, /*full_prompt=*/true);
  EXPECT_EQ(llm_->max_rows(), 4096U);
  EXPECT_EQ(llm_->settings().prefill_chunk.value, 4096U);

  // Confirming a >= 1.03x faster prefill at 4096 keeps 4096 as the winner.
  llm_->ObservePrefillTelemetry(4096, 0.25, /*full_prompt=*/true);
  EXPECT_EQ(llm_->max_rows(), 4096U);

  Stop();
}

TEST(LlmServingFp8GatingTest, AdaSm89ReceivesDeclaredFp8InputsByDefaultAndOmitsWhenBf16) {
  namespace ex = llmp::execution;
  namespace pl = llmp::planner;
  namespace fmt = llmp::format;
  namespace ir = llmp::ir;

  // Ada sm_89 has kHwFp8 without Hopper/Blackwell kTma or kBlockScaledMma.
  pl::DeviceFacts sm89{};
  sm89.device_class = "sm_89";
  sm89.arch = 89;
  sm89.features = ex::kF16Mma | ex::kBf16Mma | ex::kInt8Mma | ex::kHwFp8;
  ASSERT_EQ(sm89.features & (ex::kTma | ex::kBlockScaledMma), 0U);
  const bool fp8_device = (sm89.features & ex::kHwFp8) != 0;
  ASSERT_TRUE(fp8_device);

  rt::ModelSettings default_settings{};
  rt::ModelSettings bf16_settings{};
  bf16_settings.fp8_activation_encoding.value = "bf16";

  EXPECT_TRUE(rt::DeclaredFp8Inputs(default_settings.fp8_activation_encoding,
                                    /*declared_fp8=*/true, fp8_device));
  EXPECT_FALSE(rt::DeclaredFp8Inputs(bf16_settings.fp8_activation_encoding,
                                     /*declared_fp8=*/true, fp8_device));

  std::vector<ex::Implementation> impls;
  ex::Implementation w8a8{};
  w8a8.name = "test.fp8_w8a8";
  w8a8.operation = ir::Primitive(ir::Op::kMatMul);
  w8a8.source = "test";
  w8a8.revision = "1";
  w8a8.build = "test";
  w8a8.variant = "w8a8";
  w8a8.version = 1;
  ex::Capability cap{};
  cap.op = ir::Primitive(ir::Op::kMatMul);
  cap.device.needs = ex::kHwFp8;
  cap.rung = ex::Rung::kNative;
  cap.priority = 100;
  cap.accepts = [](const ex::CapabilityQuery& q) {
    return q.policy.options &&
           std::ranges::contains(*q.policy.options, ex::kDeclaredFp8Inputs);
  };
  w8a8.capability = cap;
  impls.push_back(std::move(w8a8));
  auto reg = ex::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value());

  ir::TensorDesc w{};
  w.role = ir::Role::kWeight;
  w.format = {.encoding = fmt::Encoding::kF8E4M3,
              .layout = fmt::Layout::kDense,
              .shape = fmt::Shape{.ne = {4096, 4096, 1, 1}, .rank = 2}};
  ir::TensorDesc x{};
  x.role = ir::Role::kActivation;
  x.format = {.encoding = fmt::Encoding::kBF16,
              .layout = fmt::Layout::kDense,
              .shape = fmt::Shape{.ne = {4096, 32, 1, 1}, .rank = 2}};
  ir::TensorDesc y{};
  y.role = ir::Role::kActivation;
  y.format = {.encoding = fmt::Encoding::kBF16,
              .layout = fmt::Layout::kDense,
              .shape = fmt::Shape{.ne = {4096, 32, 1, 1}, .rank = 2}};
  const std::array<const ir::TensorDesc*, 2> srcs = {&w, &x};
  const std::array<const ir::TensorDesc*, 1> outs = {&y};

  pl::Policy default_policy{};
  default_policy.products.declared_fp8_inputs =
      rt::DeclaredFp8Inputs(default_settings.fp8_activation_encoding, true, fp8_device);
  const pl::SelectionView default_view(*reg, sm89, default_policy, false, false);
  const auto default_cands = default_view.Candidates(ir::Primitive(ir::Op::kMatMul), srcs, outs);
  ASSERT_EQ(default_cands.size(), 1U);
  EXPECT_EQ(reg->at(default_cands[0]).name, "test.fp8_w8a8");

  pl::Policy bf16_policy{};
  bf16_policy.products.declared_fp8_inputs =
      rt::DeclaredFp8Inputs(bf16_settings.fp8_activation_encoding, true, fp8_device);
  const pl::SelectionView bf16_view(*reg, sm89, bf16_policy, false, false);
  const auto bf16_cands = bf16_view.Candidates(ir::Primitive(ir::Op::kMatMul), srcs, outs);
  EXPECT_TRUE(bf16_cands.empty());
}

TEST(LlmServingStartupCapTest, SequentialAutotuneScratchAndMetadataNeverExceedCap) {
  llmp::engine::PagedNode node(llmp::engine::NodeSettings{});
  ASSERT_TRUE(node.Open().has_value());
  ASSERT_TRUE(node.open_for_setup());
  ASSERT_EQ(node.budget().value(), 0U);

  // 1. Admit initial execution metadata allowance.
  const std::uint64_t base_occ = node.catalog().OccupancyOf(node.domain()).Total().value();
  const std::uint64_t kCap = base_occ + (std::uint64_t{69} << 20U);
  const auto effective_cap = [&] {
    return rt::EffectiveStartupMetadataCap(kCap, node.open_for_setup(), node.host_counted(),
                                           node.token_charged(), node.request_charged());
  };

  auto metadata = rt::serving_support::AdmitExecutionMetadata(
      node, llmp::engine::ExecutionMetadataAllowance::OverheadBytes() + 1, effective_cap());
  ASSERT_TRUE(metadata.has_value()) << metadata.error();

  // 2. Reserve 40 MiB of autotune scratch through TryReserveStartupAutotuneBudget -> TryChargeHost.
  constexpr std::uint64_t kAutotuneBytes = std::uint64_t{40} << 20U;
  ASSERT_TRUE(rt::TryReserveStartupAutotuneBudget(
      node.budget().value(), kCap, node.catalog().OccupancyOf(node.domain()).Total().value(),
      node.host_counted(), node.token_charged(), node.request_charged(), kAutotuneBytes,
      [&node](std::uint64_t n) { return node.TryChargeHost(n); }));
  EXPECT_EQ(node.host_counted(), kAutotuneBytes);

  // 3. Subsequent metadata growth of 30 MiB would push total past kCap and MUST be refused.
  EXPECT_FALSE(rt::serving_support::ChargeExecutionMetadata(*metadata, std::uint64_t{30} << 20U,
                                                            &node, effective_cap()));
  EXPECT_LE(node.catalog().OccupancyOf(node.domain()).Total().value() + node.host_counted(), kCap);

  // 4. Growth that fits inside the unified remaining headroom (20 MiB) succeeds,
  // and total admitted bytes never exceed kCap.
  EXPECT_TRUE(rt::serving_support::ChargeExecutionMetadata(*metadata, std::uint64_t{20} << 20U,
                                                           &node, effective_cap()));
  EXPECT_LE(node.catalog().OccupancyOf(node.domain()).Total().value() + node.host_counted(), kCap);

  node.UnchargeHost(kAutotuneBytes);
  (*metadata).reset();
  EXPECT_TRUE(node.TearDown({}).has_value());
}

TEST_F(LlmServingTest, ImmediateDoubledPrefillChunkOnGenerousFreeVramFirstLongPrompt) {
  chunk_rows_ = 8192;
  context_rows_ = 16384;
  slot_count_ = 1;
  rt::ModelSettings s = Settings(false);
  s.prefill_chunk.value = 4096;
  ASSERT_NE(s.prefill_chunk.source, rt::SettingSource::kOverride);

  // Tight 4 GiB headroom keeps 2-sample baseline wait even for an 8,225-token telemetry prompt.
  node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
      .compute_streams = compute_streams_, .slots = 1, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();
  llm_ = std::make_unique<rt::Llm>(*node_, entry_, s, roles_, 0, Build(false));
  ASSERT_TRUE(llm_->Setup());
  ASSERT_TRUE(
      node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
  ASSERT_TRUE(node_->Start(Bytes(fixed + (std::uint64_t{4} << 30U))));
  ASSERT_TRUE(llm_->Register());
  node_->Run();
  ASSERT_TRUE(llm_->Bind());
  ASSERT_TRUE(llm_->Prewarm());
  EXPECT_EQ(llm_->max_rows(), 4096U);
  llm_->ObservePrefillTelemetry(8225, 0.40, /*full_prompt=*/true);
  EXPECT_EQ(llm_->max_rows(), 4096U);
  Stop();

  // Generous >= 8 GiB free VRAM immediately admits doubled 8,192 chunk on the first
  // 8,225-token prefill (8192 + 33 = 2 chunks, not 4096 + 4096 + 33 = 3 chunks).
  node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
      .compute_streams = compute_streams_, .slots = 1, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  const std::uint64_t fixed_generous =
      node_->catalog().OccupancyOf(node_->domain()).Total().value();
  llm_ = std::make_unique<rt::Llm>(*node_, entry_, s, roles_, 0, Build(false));
  ASSERT_TRUE(llm_->Setup());
  ASSERT_TRUE(
      node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
  ASSERT_TRUE(node_->Start(Bytes(fixed_generous + (std::uint64_t{9} << 30U))));
  ASSERT_TRUE(llm_->Register());
  node_->Run();
  ASSERT_TRUE(llm_->Bind());
  ASSERT_TRUE(llm_->Prewarm());
  EXPECT_EQ(llm_->max_rows(), 4096U);

  auto& branch = BranchAt(0);
  const auto prompt = Prompt(8225, 11);
  rt::Llm::GenerationSession::Step step{};
  step.all = prompt;
  step.position = 0;
  std::vector<float> logits;
  const auto before_chunks = llm_->counts().prefill_chunks;
  auto exec = rt::LlmTestAccess::ExecuteChunk(*llm_, branch, step, logits);
  ASSERT_TRUE(exec) << Why(exec);
  EXPECT_EQ(llm_->counts().prefill_chunks - before_chunks, 2U);
  EXPECT_EQ(llm_->max_rows(), 8192U);
  EXPECT_EQ(llm_->settings().prefill_chunk.value, 8192U);
}

TEST_F(LlmServingTest, BeginPromptAndPrefillImmediatelyDoubleFirstLongPromptAndRespectProbedMax) {
  chunk_rows_ = 8192;
  context_rows_ = 16384;
  slot_count_ = 1;
  rt::ModelSettings s = Settings(false);
  s.prefill_chunk.value = 4096;
  ASSERT_NE(s.prefill_chunk.source, rt::SettingSource::kOverride);

  // 1) BeginPrompt -> NextUnit -> Advance (the HTTP serving path) doubles Chunk 0
  //    upfront to 8192 on >= 5120 remaining tokens with >= 8 GiB free VRAM, completes
  //    in 2 chunks, and keeps hit_launches_verified true even across telemetry updates.
  node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
      .compute_streams = compute_streams_, .slots = 1, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();
  llm_ = std::make_unique<rt::Llm>(*node_, entry_, s, roles_, 0, Build(false));
  ASSERT_TRUE(llm_->Setup());
  ASSERT_TRUE(
      node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
  ASSERT_TRUE(node_->Start(Bytes(fixed + (std::uint64_t{9} << 30U))));
  ASSERT_TRUE(llm_->Register());
  node_->Run();
  ASSERT_TRUE(llm_->Bind());
  ASSERT_TRUE(llm_->Prewarm());
  EXPECT_EQ(llm_->max_rows(), 4096U);

  {
    auto& branch = BranchAt(0);
    const auto prompt = Prompt(8225, 17);
    auto begun = branch.BeginPrompt(prompt);
    ASSERT_TRUE(begun) << (begun ? "" : begun.error());
    auto session = std::move(*begun);
    // Admitted before NextUnit() ever runs.
    EXPECT_EQ(llm_->max_rows(), 8192U);

    bool saw_chunk0 = false;
    while (!session->done()) {
      auto unit = session->NextUnit();
      ASSERT_TRUE(unit) << (unit ? "" : unit.error());
      if (unit->phase == rt::Llm::PromptSession::Phase::kChunk && !saw_chunk0) {
        EXPECT_EQ(unit->rows, 8192U);
        saw_chunk0 = true;
      }
      auto adv = session->Advance({});
      ASSERT_TRUE(adv) << Why(adv);
    }
    EXPECT_TRUE(saw_chunk0);
    EXPECT_EQ(session->run().chunks, 2U);
    EXPECT_EQ(session->run().expected_chunks, 2U);
    EXPECT_TRUE(session->run().hit_launches_verified);
    ASSERT_TRUE(session->Finish());
  }

  // 2) If runtime telemetry already observed fast 4096 chunks and then evaluated
  //    8192 as slower (reverting max_rows_ -> 4096 with prefill_chunk_probed_max = 8192),
  //    a subsequent long BeginPrompt respects prefill_chunk_probed_max and stays at 4096.
  Stop();
  std::filesystem::remove_all(roles_.state);
  std::filesystem::create_directories(roles_.state);

  node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
      .compute_streams = compute_streams_, .slots = 1, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  const std::uint64_t fixed_revert = node_->catalog().OccupancyOf(node_->domain()).Total().value();
  llm_ = std::make_unique<rt::Llm>(*node_, entry_, s, roles_, 0, Build(false));
  ASSERT_TRUE(llm_->Setup());
  ASSERT_TRUE(
      node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
  ASSERT_TRUE(node_->Start(Bytes(fixed_revert + (std::uint64_t{9} << 30U))));
  ASSERT_TRUE(llm_->Register());
  node_->Run();
  ASSERT_TRUE(llm_->Bind());
  ASSERT_TRUE(llm_->Prewarm());
  // Seed 4096 baseline at unrealistically high tok/s (2.048B tok/s) so the
  // subsequent 8192 first-prompt probe reverts back to 4096 at prompt end.
  llm_->ObservePrefillTelemetry(2048U, 1e-6, /*full_prompt=*/true);
  EXPECT_EQ(llm_->max_rows(), 4096U);
  {
    auto& branch = BranchAt(0);
    const auto prompt = Prompt(8225, 23);
    auto begun = branch.BeginPrompt(prompt);
    ASSERT_TRUE(begun) << (begun ? "" : begun.error());
    auto session = std::move(*begun);
    EXPECT_EQ(llm_->max_rows(), 8192U);
    while (!session->done()) {
      auto unit = session->NextUnit();
      ASSERT_TRUE(unit) << (unit ? "" : unit.error());
      auto adv = session->Advance({});
      ASSERT_TRUE(adv) << Why(adv);
    }
    // End-of-prompt telemetry reverted max_rows_ back to 4096, yet the
    // session's latched chunk_rows keeps hit_launches_verified true.
    EXPECT_EQ(llm_->max_rows(), 4096U);
    EXPECT_EQ(llm_->tuning_tracker().record().prefill_chunk_probed_max, 8192U);
    EXPECT_EQ(session->run().chunks, 2U);
    EXPECT_TRUE(session->run().hit_launches_verified);
    ASSERT_TRUE(session->Finish());

    // Next long BeginPrompt must NOT re-force 8192 (Chunk 0 stays 4096 -> 3 chunks).
    ASSERT_TRUE(branch.Clear());
    auto begun2 = branch.BeginPrompt(Prompt(8225, 25));
    ASSERT_TRUE(begun2) << (begun2 ? "" : begun2.error());
    auto session2 = std::move(*begun2);
    EXPECT_EQ(llm_->max_rows(), 4096U);
    auto unit2 = session2->NextUnit();
    ASSERT_TRUE(unit2) << (unit2 ? "" : unit2.error());
    EXPECT_EQ(unit2->phase, rt::Llm::PromptSession::Phase::kReuse);
    ASSERT_TRUE(session2->Advance({}));
    unit2 = session2->NextUnit();
    ASSERT_TRUE(unit2) << (unit2 ? "" : unit2.error());
    EXPECT_EQ(unit2->phase, rt::Llm::PromptSession::Phase::kChunk);
    EXPECT_EQ(unit2->rows, 4096U);
    while (!session2->done()) {
      ASSERT_TRUE(session2->Advance({}));
    }
    EXPECT_EQ(session2->run().chunks, 3U);
    EXPECT_TRUE(session2->run().hit_launches_verified);
    ASSERT_TRUE(session2->Finish());
  }
  Stop();
  std::filesystem::remove_all(roles_.state);
  std::filesystem::create_directories(roles_.state);

  // Verify Branch::Prefill path also doubles upfront from 4096 to 8192 on first 8K prompt.
  node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
      .compute_streams = compute_streams_, .slots = 1, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  const std::uint64_t fixed2 = node_->catalog().OccupancyOf(node_->domain()).Total().value();
  llm_ = std::make_unique<rt::Llm>(*node_, entry_, s, roles_, 0, Build(false));
  ASSERT_TRUE(llm_->Setup());
  ASSERT_TRUE(
      node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
  ASSERT_TRUE(node_->Start(Bytes(fixed2 + (std::uint64_t{9} << 30U))));
  ASSERT_TRUE(llm_->Register());
  node_->Run();
  ASSERT_TRUE(llm_->Bind());
  ASSERT_TRUE(llm_->Prewarm());
  {
    auto& branch = BranchAt(0);
    const auto prompt = Prompt(8225, 29);
    std::vector<float> last;
    rt::PrefillRun run{};
    const auto before_chunks = llm_->counts().prefill_chunks;
    auto filled = branch.Prefill(prompt, last, {}, &run);
    ASSERT_TRUE(filled) << Why(filled);
    EXPECT_EQ(llm_->counts().prefill_chunks - before_chunks, 2U);
    EXPECT_EQ(run.chunks, 2U);
    EXPECT_EQ(run.end, 8225U);
    EXPECT_FALSE(run.stopped);
    EXPECT_EQ(llm_->max_rows(), 8192U);
  }
}

}  // namespace
